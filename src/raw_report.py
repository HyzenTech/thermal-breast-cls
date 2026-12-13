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


def eye_check(m: pd.DataFrame, data_root: Path, raw_root: Path, out_dir: Path, per_class: int = 5) -> pd.DataFrame:
    """BC3 PNG next to a plain grayscale render of its matched grid, for 5 patients per class."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    matched = m[m.source == "raw"]
    for label in LABEL3:
        pids = sorted(matched[matched.label3 == label].patient_id.unique())
        rng = np.random.default_rng(0)
        for pid in rng.choice(pids, size=min(per_class, len(pids)), replace=False):
            r = matched[matched.patient_id == pid].sort_values("image_index").iloc[0]
            grid = read_grid(raw_root / r.raw_path)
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


def jet_scaling_check(m: pd.DataFrame, data_root: Path, raw_root: Path) -> pd.DataFrame:
    """For jet PNGs with a matched grid: fit T = a + b * (position on jet) and compare the
    temperatures at the two ends of the colour scale with the grid's own min and max."""
    from matplotlib import colormaps
    jet = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
    rows = []
    for _, r in m[(m.source == "raw") & (m.palette == "jet")].iterrows():
        grid = read_grid(raw_root / r.raw_path).ravel()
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
            ". The leakage checks pass on it (`tests/test_split.py`). If Hafiz drops or adds patients after this "
            "section, the split is rebuilt.\n")


def build_section(m: pd.DataFrame, index: pd.DataFrame, eye: pd.DataFrame, raw_root: Path,
                  jet: pd.DataFrame, eye_verdict: str = "not yet checked by eye.") -> str:
    grids = index[index.kind == "grid"]
    n = len(m)
    n_raw = int((m.source == "raw").sum())
    unmatched = m[m.source == "fallback"]
    frac = len(unmatched) / n
    L = []
    w = L.append
    w("## Phase 1b: raw temperature files\n")
    w(f"Generated by `python -m src.raw_report` on {date.today().isoformat()}. Raw folder (read only): "
      f"`{raw_root}`.\n")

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
    for c in ["raw", "fallback"]:
        if c not in cov:
            cov[c] = 0
    cov = cov[["raw", "fallback"]]
    cov["fallback %"] = (100 * cov.fallback / cov.sum(axis=1)).round(1)
    w(md_table(cov))
    w(f"\n**{n_raw} of {n} BC3 images ({100 * n_raw / n:.1f}%) have a matching raw grid; "
      f"{len(unmatched)} ({100 * frac:.1f}%) do not.**\n")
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

    w("BC3 patients with **no raw grid at all**:\n")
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
      "never onto the fixed °C scale the raw images use. Because the fallback images are nearly all Healthy, "
      "\"scaled per image\" would become the new Healthy-vs-Sick clue: the same problem as the palette, in another "
      "form.\n")
    w("### The v2 patient split\n")
    w(v2_summary())
    w("### Status: stopped before copying\n")
    if frac > STOP_FRACTION:
        w(f"{100 * frac:.1f}% of images are unmatched, above the {100 * STOP_FRACTION:.0f}% stop line in PLAN.md "
          f"(Phase 1b step 6), and {'all' if (unmatched.label2 == 'Healthy').all() else 'almost all'} of them are Healthy. Nothing has been copied from the drive, "
          "no temperature scale has been chosen and nothing has been rendered. Hafiz decides the next step:\n")
        w("1. **Find the missing Healthy `.txt` files** (recommended). `Healthy/fullset_healthy/` holds 3,427 jet PNGs "
          "named `pasien_<id>_Healthy_<n>.txt.png`, so `.txt` files for those patients existed when they were drawn; "
          "they may be elsewhere on the drive or in the original DMR download, or can be downloaded again from DMR by "
          "patient ID. Then rerun `python -m src.raw_index` and continue Phase 1b unchanged.")
        w("2. **Keep only patients with raw files.** Healthy would shrink to "
          f"{int(m[(m.label3 == 'Healthy') & (m.source == 'raw')].patient_id.nunique())} patients: too few for a split.")
        w("3. **Fallback for the unmatched Healthy images, and draw *every* image per-image min–max**, raw ones "
          "included, so that both sources are scaled the same way. This removes the scaling clue but loses absolute "
          "temperature, against PLAN step 11, and the fallback images keep the jet PNG's 253 grey levels, a fainter "
          "clue that the shortcut checks would have to rule out.\n")
    else:
        w(f"{100 * frac:.1f}% of images are unmatched, below the {100 * STOP_FRACTION:.0f}% stop line.\n")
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
    eye = eye_check(m, data_root, raw_root, REPO_ROOT / "docs" / "samples" / "match")
    jet = jet_scaling_check(m, data_root, raw_root)
    write_section(REPO_ROOT / "docs" / "data_audit.md", build_section(m, index, eye, raw_root, jet, args.eye_verdict))
    print("Phase 1b section written to docs/data_audit.md")


if __name__ == "__main__":
    main()
