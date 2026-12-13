"""Phase 1b report: raw-file coverage, format checks and the eye check.

Writes a Phase 1b section into docs/data_audit.md between markers, so that
rerunning `python -m src.audit` (which regenerates the Phase 1 part) keeps it.
Side-by-side check images go to docs/samples/match/ (git-ignored).

Usage: python -m src.raw_report
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.audit import compress_ids, md_table
from src.labels import LABEL3
from src.raw_index import NMI_MIN, PLAUSIBLE_C, read_grid
from src.render import raw_copy_path
from src.utils import REPO_ROOT, load_config

START, END = "<!-- phase1b:start -->", "<!-- phase1b:end -->"
STOP_FRACTION = 0.05   # *default*: stop before copying if more than 5% of images are unmatched


def write_section(report: Path, text: str) -> None:
    body = report.read_text() if report.exists() else ""
    block = f"{START}\n{text}\n{END}\n"
    if START in body and END in body:
        pre, rest = body.split(START, 1)
        _, post = rest.split(END, 1)
        body = pre + block + post.lstrip("\n")
    else:
        body = body.rstrip("\n") + "\n\n" + block
    report.write_text(body)


def eye_check(m: pd.DataFrame, data_root: Path, raw_txt_dir: Path, out_dir: Path, per_class: int = 5) -> pd.DataFrame:
    """BC3 PNG next to a plain grayscale render of its matched grid, for 5 patients per class."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    matched = m[m.source == "raw"]
    for label in LABEL3:
        pids = sorted(matched[matched.label3 == label].patient_id.unique())
        rng = np.random.default_rng(0)
        for pid in rng.choice(pids, size=min(per_class, len(pids)), replace=False):
            r = matched[matched.patient_id == pid].sort_values("image_index").iloc[0]
            grid = read_grid(raw_copy_path(raw_txt_dir, r))
            lo, hi = np.percentile(grid, [0.5, 99.5])
            g = (np.clip((grid - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            left = Image.open(data_root / r.path).convert("RGB").resize((320, 240))
            right = Image.fromarray(g).convert("RGB").resize((320, 240))
            pair = Image.new("RGB", (650, 240), "white")
            pair.paste(left, (0, 0))
            pair.paste(right, (330, 0))
            name = f"{label}_p{pid}_{Path(r.path).stem.replace(' ', '')}.jpg"
            pair.save(out_dir / name, quality=88)
            rows.append({"class": label, "patient": int(pid), "BC3 file": f"`{Path(r.path).name}`",
                         "raw file": f"`{r.raw_path}`", "NMI": r.nmi_named, "check image": f"`{name}`"})
    return pd.DataFrame(rows)


def jet_scaling_check(m: pd.DataFrame, data_root: Path, raw_txt_dir: Path) -> pd.DataFrame:
    """For jet PNGs with a matched grid: fit T = a + b * (position on jet) and compare the
    temperatures at the two ends of the colour scale with the grid's own min and max."""
    from matplotlib import colormaps
    jet = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
    rows = []
    for _, r in m[(m.source == "raw") & (m.palette == "jet")].iterrows():
        grid = read_grid(raw_copy_path(raw_txt_dir, r)).ravel()
        a = np.asarray(Image.open(data_root / r.path).convert("RGB").resize((640, 480), Image.NEAREST))
        a = a.reshape(-1, 3).astype(np.float32)
        cols, inv = np.unique(a, axis=0, return_inverse=True)
        pos = (np.argmin(((cols[:, None, :] - jet[None]) ** 2).sum(-1), 1) / 255.0)[inv.ravel()]
        slope, icept = np.polyfit(pos, grid, 1)
        rows.append({"patient": r.patient_id, "corr": np.corrcoef(pos, grid)[0, 1],
                     "blue_end_minus_grid_min": icept - grid.min(),
                     "red_end_minus_grid_max": icept + slope - grid.max(),
                     "grid_min": grid.min(), "grid_max": grid.max()})
    return pd.DataFrame(rows)


def v2_summary() -> str:
    v2_path = REPO_ROOT / "data" / "splits" / "v2_patient.csv"
    if not v2_path.exists():
        return "`data/splits/v2_patient.csv` not built yet.\n"
    v2 = pd.read_csv(v2_path, keep_default_na=False)
    pts = v2.pivot_table(index="split", columns="label3", values="patient_id", aggfunc="nunique").reindex(
        ["Training", "Validation", "Testing"])[LABEL3]
    imgs = v2.pivot_table(index="split", columns="label3", values="path", aggfunc="count").reindex(
        ["Training", "Validation", "Testing"])[LABEL3]
    tab = pts.astype(str) + " (" + imgs.astype(str) + ")"
    tab["Total"] = pts.sum(axis=1).astype(str) + " (" + imgs.sum(axis=1).astype(str) + ")"
    return ("Built with `python -m src.split`: the 34 exact duplicates dropped (listed in "
            "`data/splits/v2_dropped_duplicates.csv`), then `StratifiedGroupKFold` by patient, stratified on `label3` "
            "(which also balances Healthy vs Sick, so one split serves Phases 3 and 4), seed 0. "
            f"{len(v2)} images. Patients (images) per split:\n\n" + md_table(tab) +
            "\n\nTest patients (images): " + "; ".join(
                f"{lab} " + ", ".join(f"{pid} ({n})" for pid, n in
                                      v2[(v2.split == 'Testing') & (v2.label3 == lab)].groupby('patient_id').size().items())
                for lab in LABEL3) +
            ". After the split was made, `pasien_30_Healthy_15` was left out (no raw grid in either source; "
            "`data/splits/v2_excluded.csv`), so no other image changed split. The leakage checks pass on it (`tests/test_split.py`). If Hafiz drops or adds patients after this "
            "section, the split is rebuilt.\n")


def _load_json(name: str) -> dict | None:
    import json
    f = REPO_ROOT / "data" / name
    return json.loads(f.read_text()) if f.exists() else None


def continued_section(m: pd.DataFrame) -> str:
    """DMR-IR, overlap check, scale, rendering and shortcut checks (each only if its output exists)."""
    L = []
    w = L.append
    cfg = load_config()
    idx_path = REPO_ROOT / "data" / "dmrir_index.csv"
    if idx_path.exists():
        idx = pd.read_csv(idx_path)
        d = m[m.source == "dmrir"].copy()
        d["dmrir_nmi"] = pd.to_numeric(d.dmrir_nmi)
        used = idx[idx.dmrir_path.isin(d.dmrir_path)]
        w("### Second raw source: DMR-IR\n")
        w(f"[DMR-IR](https://huggingface.co/datasets/{cfg['dmrir']['repo_id']}) (Hugging Face, revision "
          f"`{cfg['dmrir']['revision'][:10]}`) stores DMR's temperature matrices as 640 × 480 float32 TIFFs in °C, keyed "
          "by the same DMR patient numbers as BC3. 91 of the 95 BC3 patients are in it, including all 33 Healthy patients "
          "with no `.txt` on the drive (absent: 138, 275, 280 Benign and 198 Malignant, all of which have `.txt` files). "
          "Its `benign`/`malignant` labels are DMR's Healthy/Sick: all 38 BC3 Healthy patients are `benign`, all 53 BC3 "
          "Sick patients `malignant`.\n")
        w("**No licence is given for DMR-IR.** Its TIFFs are cached only in `data/dmrir/` (git-ignored) and nothing from "
          "it is published, uploaded (including to Kaggle) or committed. Only the parquet row groups holding the needed "
          f"patients were read ({idx.patient_id.nunique()} patients, {len(idx)} TIFFs, `python -m src.dmrir fetch`).\n")
        w(f"**Matching.** BC3 images were matched to their patient's TIFFs by content, the same way as the second pass "
          f"above: NMI between PNG colours and temperatures, one-to-one by the Hungarian algorithm, NMI ≥ {NMI_MIN:g}. "
          f"{len(d)} images matched (median NMI {d.dmrir_nmi.median():.2f}, lowest {d.dmrir_nmi.min():.2f}), all frontal "
          f"views ({int((used.protocol == 'Static').sum())} static, {int((used.protocol != 'Static').sum())} dynamic).\n")
        fb = m[m.source == "fallback"]
        if len(fb):
            w(f"Still without any grid: {len(fb)} image(s): " + ", ".join(f"`{Path(p).name}`" for p in fb.path) +
              ". For patient 30, BC3 has 21 frontal frames and DMR-IR 20: BC3 frame 15 sits between frames 14 and 16 "
              "(TIFFs 019 and 020) and has no TIFF. It uses the PLAN step 13 fallback: its jet PNG turned back into 0–1, "
              "which is scaled per image, not on the °C scale. **Hafiz dropped it from v2 (Phases 3 and 4) on Dec 13**, "
              "listed in `data/splits/v2_excluded.csv`. It is still rendered so the manifest stays complete, and it was "
              "never part of the temperature-scale calculation.\n")
        eye = REPO_ROOT / "data" / "dmrir_eye_check.csv"
        if eye.exists():
            w("**Eye check** (BC3 PNG next to its TIFF, `docs/samples/match_dmrir/`, for Hafiz only; each patient's weakest "
              "match):\n")
            e = pd.read_csv(eye)
            for c in [c for c in e.columns if "DMR-IR" in c or "dmrir" in c.lower()]:
                e[c] = "DMR-IR frame"          # DMR-IR states no licence: its file names stay out of the report
            w(md_table(e, index=False))
            w("\n**Verdict:** body outline, pose, the square marker and vessel patterns agree in all 5 (checked by Claude "
              "Code on Dec 13).\n")
    if "overlap_max_diff" in m.columns:
        o = m[pd.to_numeric(m.overlap_max_diff, errors="coerce").notna()].copy()
        o["overlap_max_diff"] = pd.to_numeric(o.overlap_max_diff)
        same = int((o.overlap_max_diff < 0.005).sum())
        w("### Do the two sources agree?\n")
        w("Mixing sources is safe only if the values are the same; otherwise the source itself (almost all DMR-IR images "
          "are Healthy) becomes a clue. For 11 patients with both (Healthy 2, 4, 7, 15, 272; Benign 204, 209, 322; "
          "Malignant 320, 330, 342), every BC3 image was matched to a drive `.txt` and, independently, to a TIFF. Both "
          f"were rounded to 0.01 °C and compared pixel by pixel. **{same} of {len(o)} images are identical**; the largest "
          f"difference anywhere is {o.overlap_max_diff.max():.4f} °C.\n")
        if same < len(o):
            bad = o[o.overlap_max_diff >= 0.005]
            w(md_table(bad[["path", "raw_path", "overlap_max_diff", "overlap_frac_diff"]].head(15),
                       index=False) + "\n")
    w("### Two file formats, one precision\n")
    w("Drive files of patients ≤ 287 (every Healthy patient) have 2 decimals; patients ≥ 312 (Sick only) have 5. Left "
      "as they are, finer value steps would mark Sick images. Every grid, from either source, is rounded to 0.01 °C "
      "before rendering (`src/render.py`, tested in `tests/test_render.py`).\n")
    scale = _load_json("render_scale.json")
    if scale:
        w("### Fixed temperature scale\n")
        w(f"From every temperature in the {scale['n_images']} v2 Training images ({scale['n_patients']} patients; "
          f"validation and test not used): 0.5th percentile {scale['pct_lo_c']} °C, 99.5th percentile "
          f"{scale['pct_hi_c']} °C, rounded outward: **`temp_min` = {scale['temp_min']:g} °C, `temp_max` = "
          f"{scale['temp_max']:g} °C**, saved in `configs/base.yaml`. Every grid is clipped to this range and scaled to "
          "0–1; no image is scaled by its own minimum and maximum (except the fallback above).\n")
    if "rendered_path" in m.columns and (m.rendered_path != "").all():
        w("### Rendered images\n")
        w(f"`python -m src.render render`: all {len(m)} BC3 images, 480 × 640, as float16 `.npy` in "
          "`data/rendered/npy/` (for training) and 8-bit grayscale PNG in `data/rendered/png/` (for viewing), no colour "
          "map. `manifest.csv` gains `source` (drive `.txt`, DMR-IR or fallback) and `rendered_path`. Images used in "
          "Phases 3 and 4: the v2 split (duplicates dropped).\n")
        w(md_table(m.groupby(["label3", "source"]).size().unstack(fill_value=0).reindex(LABEL3)
                   .reindex(columns=["raw", "dmrir", "fallback"], fill_value=0)
                   .rename(columns={"raw": "drive .txt", "dmrir": "DMR-IR"})))
        w("")
    chk = _load_json("shortcut_checks.json")
    if chk:
        w("### Shortcut checks on the redrawn images (PLAN step 14)\n")
        w("Balanced accuracy for Healthy vs Sick on v2 Validation (0.5 = chance):\n")
        rows = [
            {"rule": "jet palette ⇒ Healthy", "original BC3 PNGs": chk["jet_rule_bal_acc_original"],
             "redrawn images": chk["jet_rule_bal_acc_rendered"]},
            {"rule": "724 × 543 size ⇒ Sick", "original BC3 PNGs": chk["size_rule_bal_acc_original"],
             "redrawn images": chk["size_rule_bal_acc_rendered"]},
            {"rule": "source is drive `.txt` ⇒ Sick", "original BC3 PNGs": "–",
             "redrawn images": chk["source_rule_bal_acc_val"]},
        ]
        w(md_table(pd.DataFrame(rows), index=False))
        w(f"\n- Redrawn images classed as jet by the Phase 1 palette rule: {chk['rendered_jet_images']}. Every redrawn "
          f"image is {' / '.join('×'.join(map(str, s)) for s in chk['rendered_sizes'])}."
          + (" The size rule already scores 0.5 on the original PNGs here only because no 724 × 543 image falls in v2 "
             "validation; on the redrawn images every size is the same, so it cannot work anywhere."
             if chk["size_rule_bal_acc_original"] == 0.5 else ""))
        n_v2 = sum(sum(d.values()) for d in chk["source_by_class"].values())
        w(f"- Source by class ({n_v2:,} v2 images): " + "; ".join(
            f"{lab}: " + ", ".join(f"{k} {v}" for k, v in d.items() if v) for lab, d in chk["source_by_class"].items()) +
          ". The source is still almost entirely one class, so the rule above scores well; that is harmless only "
          "because the values are identical where both sources exist (previous section) and the rendering is the same.")
        nu = chk["n_unique_by_class"]
        w("- Distinct values per redrawn image (float16; similar in both classes, so value precision is not a clue): " + "; ".join(
            f"{lab} mean {v['mean']:.0f} (range {v['min']:.0f}–{v['max']:.0f})" for lab, v in nu.items()) + ".")
        cm = chk["corner_mean_by_class"]
        w(f"- **For information, not a shortcut to remove:** a logistic regression on 8 global temperature statistics "
          f"(mean, spread, percentiles, top-corner background, clipped fractions; trained on v2 Training) gets "
          f"{chk['global_stats_bal_acc_val']} on validation. The top-corner background alone gets "
          f"{chk['corner_only_bal_acc_val']} (Healthy {cm['Healthy']['mean']} ± {cm['Healthy']['std']} °C, Sick "
          f"{cm['Sick']['mean']} ± {cm['Sick']['std']} °C), so room temperature is not what separates the classes. "
          "Overall body temperature does, to a fair degree. That may be real, or partly how and when the Healthy and "
          "Sick patients were recorded (different patient-number ranges, so different periods); this data cannot tell "
          "which. Phase 3 should report this 8-number baseline next to the CNNs, so it is visible how much a CNN adds "
          "beyond overall temperature.\n")
    w("### Status\n")
    done = chk is not None
    w(("Phase 1b is complete: every image used in Phases 3 and 4 is redrawn from °C values on one fixed scale; the only fallback image is excluded from v2. " if done
       else "Phase 1b is not finished: see the sections above for what has run. ") +
      "Stopped here, before Phase 2, for Hafiz to read.\n")
    return "\n".join(L)


def build_section(m: pd.DataFrame, index: pd.DataFrame, eye: pd.DataFrame, raw_root: Path,
                  jet: pd.DataFrame, eye_verdict: str = "not yet checked by eye.") -> str:
    grids = index[index.kind == "grid"]
    n = len(m)
    n_raw = int((m.source == "raw").sum())
    unmatched = m[m.source != "raw"]          # no .txt on the drive (DMR-IR or fallback)
    frac = len(unmatched) / n
    L = []
    w = L.append
    w("## Phase 1b: raw temperature files\n")
    w(f"Generated by `python -m src.raw_report` on {date.today().isoformat()}. Raw folder (read only): "
      "`raw_root` (set in `configs/local.yaml`).\n")

    w("### What the raw folder holds\n")
    by_class = index.assign(kind=index.kind.replace({"grid": "temperature grid", "info": "Info.txt (clinical notes)"}))\
        .groupby(["class_dir", "kind"]).agg(files=("raw_path", "size"),
                                             patients=("folder_pid", "nunique"))
    w(md_table(by_class))
    fmt = grids.groupby("fmt").agg(files=("raw_path", "size"), patients=("folder_pid", "nunique"),
                                   lowest_id=("folder_pid", "min"), highest_id=("folder_pid", "max"),
                                   median_temp=("t_p50", "median"))
    w("\nTwo file formats, both 480 rows × 640 values (rows = image height):\n")
    w(md_table(fmt.round(2)))
    w("\n`space` files have 2 decimals; `semicolon` files have 5 and belong to every patient numbered 312 or higher. "
      "They may come from a later acquisition setup; if so, that is a possible clue of its own, because those patients "
      "are all Sick. The step 14 shortcut checks should include it (for example: can the image's background temperature "
      "alone tell Healthy from Sick?).\n")

    w("### Format and range checks\n")
    bad_shape = grids[~grids.grid_ok]
    bad_range = grids[grids.grid_ok & ~grids.range_ok]
    w(f"- {len(grids)} grids; {len(bad_shape)} fail the 480 × 640 numeric check"
      + (": " + ", ".join(f"`{p}`" for p in bad_shape.raw_path.head(10)) if len(bad_shape) else "") + ".")
    w(f"- {len(bad_range)} grids fall outside {PLAUSIBLE_C[0]:g}–{PLAUSIBLE_C[1]:g} °C"
      + (": " + ", ".join(f"`{p}` ({r.t_min:.1f}–{r.t_max:.1f})" for p, r in
                          bad_range.set_index('raw_path').head(10).iterrows()) if len(bad_range) else "") + ".")
    other = index[index.kind == "other"]
    if len(other):
        w(f"- {len(other)} file(s) with no image number, not used: " + ", ".join(f"`{p}`" for p in other.raw_path) + ".")
    w(f"- Over all grids: lowest {grids.t_min.min():.2f} °C, highest {grids.t_max.max():.2f} °C.\n")

    w("### Matching BC3 images to raw files\n")
    w("Each BC3 file name gives the patient and image number (`138(5)txt.png` → `138 (5).txt`; `330_ (7)txt.png` → "
      "`330_ (7).txt`). `pasien_<id>_Healthy_<n>` is `<id> (<n>).txt` for n ≥ 1, and n = 0 is `<id> (21).txt` "
      "(found by content). Every name match is then checked by content: normalised mutual information (NMI) between "
      "the PNG's colours and the grid's temperatures, which works whatever the palette. A match needs NMI ≥ "
      f"{NMI_MIN:g} and a grid that passes the checks above.\n")
    cov = m.groupby(["label3", "source"]).size().unstack(fill_value=0).reindex(LABEL3)
    for c in ["raw", "dmrir", "fallback"]:
        if c not in cov:
            cov[c] = 0
    cov = cov[["raw", "dmrir", "fallback"]].rename(columns={"raw": "drive .txt", "dmrir": "DMR-IR"})
    w(md_table(cov))
    w(f"\n**{n_raw} of {n} BC3 images ({100 * n_raw / n:.1f}%) have a matching `.txt` grid on the drive; "
      f"{len(unmatched)} ({100 * frac:.1f}%) do not**, above the {100 * STOP_FRACTION:.0f}% stop line in PLAN.md (step 6), "
      "so Phase 1b stopped there on Dec 13. A read-only search of the whole drive found no `.txt` files for the missing "
      "Healthy patients, and DMR's own site could not be logged into. The `DMR-IR` column is the second source, "
      "described in *Second raw source: DMR-IR* below.\n")
    ok = m[m.source == "raw"]
    w(f"Content check on the matched images: median NMI {ok.nmi_named.median():.2f} (min {ok.nmi_named.min():.2f}); "
      f"the name-matched grid is the best-scoring grid of that patient for {int(ok.named_is_best.sum())} of {len(ok)}. "
      "Consecutive frames of one sequence look alike, so a neighbouring frame scoring slightly higher is not a "
      "mismatch by itself.\n")
    content = m[m.match_method == "content"].copy()
    if len(content):
        w(f"**Second pass, by content.** For some patients the BC3 numbering does not line up with the raw file names. "
          f"Where more than half of a patient's name matches failed, all of that patient's images were assigned "
          f"one-to-one to its grids by NMI (Hungarian algorithm); {len(content)} images were matched this way:\n")
        content["raw n"] = content.raw_path.str.extract(r"\((\d+)\)\.txt$")[0].fillna("DMR file")
        rows = []
        for (pid, tag), g in content.groupby(["patient_id", "name_tag"]):
            g = g.sort_values("image_index")
            pairs = [f"{a}→{b}" for a, b in zip(g.image_index, g["raw n"])]
            rows.append({"patient": pid, "BC3 name form": tag or "(plain)", "images": len(g),
                         "median NMI": round(pd.to_numeric(g.nmi_named).median(), 2),
                         "BC3 n → raw n": ", ".join(pairs[:8]) + (" …" if len(pairs) > 8 else "")})
        w(md_table(pd.DataFrame(rows), index=False))
        w("\nThe offsets are mostly constant within a sequence (for example 386 and 389: n → n−5, with frames 1 and 2 at "
          "the end). Neighbouring frames are nearly identical, so a few pairs may be off by a frame or two, which "
          "changes almost nothing in the rendered image.\n")
    weak = m[(m.raw_path != "") & (m.nmi_named < NMI_MIN)]
    if len(weak):
        w(f"{len(weak)} name matches score below {NMI_MIN:g} and are treated as unmatched: "
          + ", ".join(f"`{Path(p).name}`" for p in weak.path.head(15)) + "\n")
    multi = m[m.raw_candidates > 1]
    w(f"Images matching more than one raw file: {len(multi)}"
      + (" — " + ", ".join(f"`{Path(p).name}`" for p in multi.path.head(10)) if len(multi) else "") + ".\n")

    w("BC3 patients with **no `.txt` grid on the drive**:\n")
    pat = m.groupby(["patient_id", "label3", "split"]).agg(images=("path", "size"),
                                                           matched=("source", lambda s: int((s == "raw").sum())))
    pat = pat.reset_index()
    none = pat.groupby(["patient_id", "label3"]).matched.sum()
    none = none[none == 0].reset_index()
    for lab in LABEL3:
        ids = none[none.label3 == lab].patient_id
        n_img = int(m[m.patient_id.isin(ids)].shape[0])
        w(f"- {lab}: {len(ids)} patients, {n_img} images" + (f": {compress_ids(ids)}" if len(ids) else ""))
    partial = pat.groupby(["patient_id", "label3"]).agg(images=("images", "sum"), matched=("matched", "sum")).reset_index()
    partial = partial[(partial.matched > 0) & (partial.matched < partial.images)]
    if len(partial):
        w("\nPatients with only some images matched:\n")
        w(md_table(partial, index=False))
    w("")

    w("### Eye check\n")
    w("Each check image shows the BC3 PNG (left) next to a plain grayscale render of its matched grid (right), saved "
      "to `docs/samples/match/` for Hafiz only. Body outline and pose must agree.\n")
    w(md_table(eye, index=False))
    w(f"\n**Verdict:** {eye_verdict}\n")
    w("### How the jet Healthy PNGs were drawn\n")
    if len(jet):
        w(f"For the {len(jet)} jet PNGs that have a matched grid (patients {compress_ids(jet.patient.unique())}), "
          "temperature against position on the jet scale is a straight line (median correlation "
          f"{jet['corr'].median():.3f}), and the two ends of the colour scale sit at the grid's own coldest and hottest "
          f"values (median gaps {jet.blue_end_minus_grid_min.abs().median():.2f} °C and "
          f"{jet.red_end_minus_grid_max.abs().median():.2f} °C). So each jet PNG was scaled to **its own minimum and "
          "maximum**; the °C range behind any jet PNG without a raw file is unknown.\n")
    w("This matters for the fallback (PLAN step 13). A fallback image can only be turned back into 0–1 *per image*, "
      "never onto the fixed °C scale. With 544 Healthy images on the fallback, \"scaled per image\" would have become "
      "the new Healthy-vs-Sick clue, which is why a second raw source was found instead (below); one image still uses "
      "the fallback.\n")
    w("### The v2 patient split\n")
    w(v2_summary())
    w(continued_section(m))
    return "\n".join(L)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eye-verdict", default="not yet checked by eye.",
                    help="result of looking at docs/samples/match/, written into the report")
    args = ap.parse_args()
    cfg = load_config()
    raw_root = Path(cfg["paths"]["raw_root"])
    data_root = REPO_ROOT / cfg["paths"]["data_root"]
    m = pd.read_csv(REPO_ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    m["nmi_named"] = pd.to_numeric(m["nmi_named"], errors="coerce")
    m["named_is_best"] = m["named_is_best"].astype(str) == "True"
    m["raw_candidates"] = pd.to_numeric(m["raw_candidates"])
    index = pd.read_csv(REPO_ROOT / "data" / "raw_index.csv", keep_default_na=False,
                        na_values={"t_min": [""], "t_max": [""], "t_p50": [""], "folder_pid": [""]})
    for col in ["grid_ok", "range_ok"]:
        index[col] = index[col].astype(str) == "True"
    raw_txt_dir = REPO_ROOT / cfg["paths"]["raw_txt_dir"]   # local copies: the drive is not needed here
    eye = eye_check(m, data_root, raw_txt_dir, REPO_ROOT / "docs" / "samples" / "match")
    jet = jet_scaling_check(m, data_root, raw_txt_dir)
    write_section(REPO_ROOT / "docs" / "data_audit.md", build_section(m, index, eye, raw_root, jet, args.eye_verdict))
    print("Phase 1b section written to docs/data_audit.md")


if __name__ == "__main__":
    main()
