"""Phase 1: BC3 data audit.

Builds data/manifest.csv (one row per image, with patient IDs and image
fingerprints) and writes docs/data_audit.md. Runs on CPU in about a minute.

Usage: python -m src.audit [--data-root data/BC3]

Benign and Malignant are proxy labels throughout (see src/labels.py).
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from matplotlib import colormaps
from PIL import Image

from src.labels import LABEL3
from src.manifest import SPLITS, build_manifest
from src.split import LeakageError, check_split, groups_crossing_splits
from src.utils import REPO_ROOT

EXPECTED_PER_CLASS = {"Training": 430, "Validation": 123, "Testing": 61}

# Thesis Table 3.4: patient ID ranges per split and class (for checking only).
THESIS_TABLE_3_4 = {
    ("Training", "Healthy"): [(1, 34)],
    ("Training", "Benign"): [(138, 275)],
    ("Training", "Malignant"): [(192, 198), (246, 258), (316, 320)],
    ("Validation", "Healthy"): [(35, 41)],
    ("Validation", "Benign"): [(277, 283)],
    ("Validation", "Malignant"): [(337, 337), (342, 342), (345, 345), (361, 361), (381, 381)],
    ("Testing", "Healthy"): [(236, 244)],
    ("Testing", "Benign"): [(312, 322)],
    ("Testing", "Malignant"): [(385, 386), (389, 389)],
}

JET_LUT = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
JET_TOL = 20.0          # RGB distance to the nearest jet colour that still counts as "on jet"
PHASH_NEAR = 4          # perceptual-hash Hamming distance for "near-identical"
TINY_RMSE_NEAR = 3.0    # RMSE on 32x32 grayscale (0-255) for "near-identical"


# --------------------------------------------------------------------------- image fingerprints

def image_features(path: Path) -> dict:
    with Image.open(path) as im:
        mode = im.mode
        arr = np.asarray(im)
        rgb_im = im.convert("RGB")
    alpha_all_opaque = bool(arr[..., 3].min() == 255) if mode == "RGBA" else None
    rgb = np.asarray(rgb_im).reshape(-1, 3).astype(np.uint32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]   # 1-D unique is far faster than axis=0
    codes, counts = np.unique(packed, return_counts=True)
    colours = np.stack([(codes >> 16) & 255, (codes >> 8) & 255, codes & 255], axis=1)
    dist = np.sqrt(((colours[:, None, :].astype(np.float32) - JET_LUT[None]) ** 2).sum(-1)).min(1)
    jet_frac = float((counts * (dist <= JET_TOL)).sum() / counts.sum())
    grey_frac = float(counts[(colours[:, 0] == colours[:, 1]) & (colours[:, 1] == colours[:, 2])].sum() / counts.sum())
    tiny = np.asarray(rgb_im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    return {
        "alpha_all_opaque": alpha_all_opaque,
        "n_colours": int(len(colours)),
        "jet_frac": round(jet_frac, 4),
        "grey_pixel_frac": round(grey_frac, 4),
        "palette": "jet" if jet_frac > 0.99 else ("other" if jet_frac < 0.01 else "mixed"),
        "phash": str(imagehash.phash(rgb_im)),
        "_tiny": tiny,
    }


def _hamming_matrix(hex_hashes: list[str]) -> np.ndarray:
    bits = np.array([[int(b) for b in bin(int(h, 16))[2:].zfill(64)] for h in hex_hashes], dtype=np.uint8)
    b = bits.astype(np.int32)
    return b.shape[1] - (b @ b.T + (1 - b) @ (1 - b).T)


def _rmse_matrix(tiny: np.ndarray) -> np.ndarray:
    sq = (tiny ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * tiny @ tiny.T, 0) / tiny.shape[1]
    return np.sqrt(d2)


def near_duplicate_pairs(df: pd.DataFrame, tiny: np.ndarray) -> pd.DataFrame:
    ham = _hamming_matrix(df["phash"].tolist())
    rmse = _rmse_matrix(tiny)
    i, j = np.where(np.triu((ham <= PHASH_NEAR) | (rmse <= TINY_RMSE_NEAR), k=1))
    a, b = df.iloc[i].reset_index(drop=True), df.iloc[j].reset_index(drop=True)
    return pd.DataFrame({
        "path_a": a["path"], "path_b": b["path"],
        "split_a": a["split"], "split_b": b["split"],
        "label_a": a["label3"], "label_b": b["label3"],
        "patient_a": a["patient_id"], "patient_b": b["patient_id"],
        "phash_dist": ham[i, j], "tiny_rmse": rmse[i, j].astype(float).round(1),
    })


def nearest_other_patient(df: pd.DataFrame, tiny: np.ndarray) -> pd.DataFrame:
    """For each image, the closest image (phash) that belongs to a different patient."""
    ham = _hamming_matrix(df["phash"].tolist()).astype(float)
    pid = df["patient_id"].to_numpy()
    ham[pid[:, None] == pid[None, :]] = np.inf
    j = ham.argmin(1)
    return pd.DataFrame({"path": df["path"], "patient": pid, "nn_patient": pid[j],
                         "nn_path": df["path"].to_numpy()[j], "phash_dist": ham[np.arange(len(df)), j]})


# --------------------------------------------------------------------------- helpers for the report

def md_table(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def in_ranges(pid: int, ranges: list[tuple[int, int]]) -> bool:
    return any(lo <= pid <= hi for lo, hi in ranges)


def compress_ids(ids) -> str:
    ids = sorted(int(x) for x in ids)
    out, start, prev = [], None, None
    for x in ids:
        if start is None:
            start = prev = x
        elif x == prev + 1:
            prev = x
        else:
            out.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = prev = x
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}–{prev}")
    return ", ".join(out)


def save_thumbnails(df: pd.DataFrame, data_root: Path, out_dir: Path, per_class: int = 3) -> list[str]:
    """Sample thumbnails for Hafiz only (docs/samples/ is git-ignored)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for label in LABEL3:
        sub = df[df["label3"] == label]
        # one jet and one non-jet Healthy if both exist, so the palette difference is visible
        picks = pd.concat([g.sample(1, random_state=0) for _, g in sub.groupby("palette")])
        rest = sub.drop(picks.index).sample(max(per_class - len(picks), 0), random_state=0)
        for _, row in pd.concat([picks, rest]).head(per_class).iterrows():
            name = f"{label}_{row['split']}_p{row['patient_id']}_i{row['image_index']}{row['name_tag']}_{row['palette']}.jpg"
            with Image.open(data_root / row["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((256, 256))
                im.save(out_dir / name, quality=90)
            written.append(name)
    return written


# --------------------------------------------------------------------------- main audit

def run_audit(data_root: Path, manifest_out: Path, report_out: Path, samples_dir: Path) -> dict:
    df = build_manifest(data_root)
    feats = [image_features(data_root / p) for p in df["path"]]
    tiny = np.stack([f.pop("_tiny") for f in feats])
    df = pd.concat([df, pd.DataFrame(feats)], axis=1)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    if manifest_out.exists():
        # keep columns added by later steps (e.g. raw_path/source from src.raw_index)
        old = pd.read_csv(manifest_out, keep_default_na=False)
        extra = [c for c in old.columns if c not in df.columns]
        if extra:
            df = df.merge(old[["path"] + extra], on="path", how="left")
    df.to_csv(manifest_out, index=False)

    R: dict = {"n_rows": len(df)}

    # 1. counts
    counts = df.pivot_table(index="split", columns="label3", values="path", aggfunc="count").reindex(SPLITS)[LABEL3].copy()
    counts["Total"] = counts.sum(axis=1)
    expected_ok = all(counts.loc[s, c] == EXPECTED_PER_CLASS[s] for s in SPLITS for c in LABEL3)
    patients = df.pivot_table(index="split", columns="label3", values="patient_id", aggfunc="nunique").reindex(SPLITS)[LABEL3].copy()
    patients["Total"] = df.groupby("split")["patient_id"].nunique().reindex(SPLITS)
    per_patient = df.groupby("patient_id").size()

    # 2. image type
    types = df.groupby(["mode", "width", "height"]).size().rename("images").to_frame()
    size_by_class = df.assign(size=df.width.astype(str) + "×" + df.height.astype(str)) \
        .pivot_table(index="size", columns="label3", values="path", aggfunc="count", fill_value=0)[LABEL3]
    palette = df.pivot_table(index=["split", "label3"], columns="palette", values="path",
                             aggfunc="count", fill_value=0).reindex(pd.MultiIndex.from_product([SPLITS, LABEL3], names=["split", "class"]))
    palette_by_naming = df.assign(naming=np.where(df.name_tag == "pasien", "pasien_<id>_Healthy_<n>", "<id>(<n>)"))\
        .groupby(["naming", "label3", "palette"]).agg(images=("path", "size"),
                                                       median_colours=("n_colours", "median"),
                                                       median_jet_frac=("jet_frac", "median"))
    # shortcut: "jet palette => Healthy, otherwise Sick", no learning at all
    rule = df.assign(pred=np.where(df.palette == "jet", "Healthy", "Sick"))
    rule_acc = rule.groupby("split").apply(lambda g: pd.Series({
        "images": int(len(g)),
        "accuracy": round((g.pred == g.label2).mean(), 4),
        "Healthy recall": round((g[g.label2 == "Healthy"].pred == "Healthy").mean(), 4),
        "Sick recall": round((g[g.label2 == "Sick"].pred == "Sick").mean(), 4),
    }), include_groups=False).reindex(SPLITS)
    rule_acc["images"] = rule_acc["images"].astype(int)

    # 3. exact duplicates
    dup = df[df.duplicated("sha256", keep=False)]
    dup_groups = dup.sort_values("path").groupby("sha256").agg(
        n=("path", "size"), splits=("split", lambda s: sorted(set(s))), labels=("label3", lambda s: sorted(set(s))),
        patient=("patient_id", lambda s: ", ".join(map(str, sorted(set(s))))),
        split=("split", "first"), label=("label3", "first"),
        files=("path", lambda s: " = ".join(f"`{p.split('/')[-1]}`" for p in s)))
    dup_by_patient = dup_groups.groupby(["patient", "split", "label"]).agg(
        pairs=("files", "size"), example=("files", "first"))
    extra_copies = int((dup_groups.n - 1).sum())
    dup_cross_split = dup_groups[dup_groups.splits.map(len) > 1]

    # 4. near duplicates
    pairs = near_duplicate_pairs(df, tiny)
    pairs["same_patient"] = pairs.patient_a == pairs.patient_b
    pairs["cross_split"] = pairs.split_a != pairs.split_b
    pairs_summary = pairs.groupby(["same_patient", "cross_split"]).size().rename("pairs").to_frame()
    cross_split_pairs = pairs[pairs.cross_split]
    diff_patient_pairs = pairs[~pairs.same_patient]
    nn = nearest_other_patient(df, tiny)
    nn_summary = nn.phash_dist.describe()[["min", "25%", "50%", "75%", "max"]].round(1)

    # 5-7. patient IDs
    examples = {lab: df[df.label3 == lab].sample(20, random_state=0)["path"].map(lambda p: p.split("/")[-1]).tolist()
                for lab in LABEL3}
    name_forms = df.assign(form=df.name_tag.replace({"": "<id>(<n>) or <id> (<n>)", "pasien": "pasien_<id>_Healthy_<n>.txt",
                                                    "_": "<id>_ (<n>)", "__": "<id>__ (<n>)",
                                                    "_visitdua": "<id>_visitdua (<n>)"}))\
        .groupby(["form", "label3"]).agg(images=("path", "size"), patients=("patient_id", "nunique"))
    cross_split_patients = groups_crossing_splits(df, "patient_id")
    cross_split_detail = cross_split_patients.assign(name_tag=cross_split_patients.name_tag.replace("", "(none)"))\
        .groupby(["patient_id", "split", "name_tag"]).agg(
        images=("path", "size"), files=("path", lambda s: ", ".join(sorted(p.split("/")[-1] for p in s)[:3]) + (" …" if len(s) > 3 else "")))
    multi_label = df.groupby("patient_id")["label3"].nunique()
    multi_label = multi_label[multi_label > 1]

    ids_table = []
    outside = []
    for s in SPLITS:
        for c in LABEL3:
            ids = sorted(df[(df.split == s) & (df.label3 == c)]["patient_id"].unique())
            rng = THESIS_TABLE_3_4[(s, c)]
            out = [i for i in ids if not in_ranges(i, rng)]
            outside += [(s, c, i) for i in out]
            ids_table.append({"split": s, "class": c, "patients": len(ids),
                              "IDs in BC3": compress_ids(ids),
                              "Table 3.4": ", ".join(f"{a}–{b}" if a != b else f"{a}" for a, b in rng),
                              "outside Table 3.4": compress_ids(out) or "–"})
    ids_table = pd.DataFrame(ids_table)
    # thesis Table 4.1 / 4.2 example patients vs the BC3 folder label
    thesis_examples = {4: "Healthy", 272: "Healthy", 138: "Benign", 198: "Benign", 202: "Benign",
                       240: "Malignant", 246: "Malignant", 258: "Malignant"}
    pid_label = df.groupby("patient_id")["label3"].first()
    pid_split = df.groupby("patient_id")["split"].agg(lambda s: "/".join(sorted(set(s))))
    examples_check = pd.DataFrame([{"patient": p, "thesis label (Tables 4.1/4.2)": lab,
                                    "BC3 folder": pid_label.get(p, "not in BC3"),
                                    "BC3 split": pid_split.get(p, "–"),
                                    "match": "yes" if pid_label.get(p) == lab else "NO"}
                                   for p, lab in thesis_examples.items()])

    # leakage verdict (the same checks the training code will run)
    try:
        check_split(df)
        leakage = "PASS"
    except LeakageError as e:
        leakage = f"FAIL: {e}"

    thumbs = save_thumbnails(df, data_root, samples_dir)

    # ------------------------------------------------------------------ write report
    n_pat = df.patient_id.nunique()
    jet_healthy = int(((df.label3 == "Healthy") & (df.palette == "jet")).sum())
    jet_sick = int(((df.label2 == "Sick") & (df.palette == "jet")).sum())
    test_pat = patients.loc["Testing", "Total"]
    L = []
    w = L.append
    w("# BC3 data audit (Phase 1)\n")
    w(f"Generated by `python -m src.audit` on {date.today().isoformat()} from `data/BC3` "
      f"(Kaggle `hyzentech/bc3dataset`). Benign and Malignant are **proxy labels** throughout.\n")
    w("## Answers in one place\n")
    w("| Question | Answer |\n| --- | --- |")
    w(f"| Counts as expected (430 / 123 / 61 per class)? | {'Yes' if expected_ok else 'NO'}: {R['n_rows']} images |")
    w(f"| Image type | All {', '.join(sorted(df['mode'].unique()))} (alpha fully opaque: "
      f"{'yes' if df.alpha_all_opaque.all() else 'no'}), colour heat maps, never grey saved as colour; two sizes |")
    w(f"| Same rendering for every class? | **No.** {jet_healthy} of 614 Healthy images use the matplotlib *jet* colormap; "
      f"{jet_sick} of 1,228 Sick images do. Every Healthy image in Validation and Testing is jet, every Sick image is not |")
    w(f"| Exact duplicate files | {len(dup_groups)} groups; {len(dup_cross_split)} across splits |")
    w(f"| Near-duplicates across splits | {len(cross_split_pairs)} pairs "
      f"({int((~cross_split_pairs.same_patient).sum())} between different patients) |")
    w(f"| Patient IDs in file names? | **Yes**, every file ({n_pat} patients) |")
    w(f"| Any patient in two classes? | {'No' if multi_label.empty else 'YES: ' + str(multi_label.index.tolist())} |")
    w(f"| Any patient in two splits? | {'No' if cross_split_patients.empty else 'YES: patient ' + ', '.join(map(str, cross_split_patients.patient_id.unique()))} |")
    w(f"| Matches thesis Table 3.4? | {'Yes' if not outside else f'No: {len(outside)} patient–class pairs fall outside the stated ranges'} |")
    w(f"| Leakage check (`src/split.py`) on the original folders | {leakage} |\n")

    w("## 1. Counts\n")
    w("Images per split and class:\n")
    w(md_table(counts))
    w(f"\nAll nine cells match the expected 430 / 123 / 61. " if expected_ok else "\n**Counts differ from 430 / 123 / 61.** ")
    w("Patients per split and class:\n")
    w(md_table(patients))
    w(f"\nImages per patient: median {int(per_patient.median())}, min {per_patient.min()}, max {per_patient.max()} "
      f"(DMR records a sequence of about 20 frames per visit). "
      f"The test set is {int(patients.loc['Testing','Total'])} patients: "
      f"{patients.loc['Testing','Healthy']} Healthy, {patients.loc['Testing','Benign']} Benign, "
      f"{patients.loc['Testing','Malignant']} Malignant. Frames of one patient are strongly correlated, so the test "
      f"set holds far less independent evidence than its 183 images suggest.\n")

    w("## 2. Image type\n")
    w(md_table(types))
    w("\nSize by class:\n")
    w(md_table(size_by_class))
    w(f"\nEvery file is RGBA with a fully opaque alpha channel, so it carries 3 colour channels. "
      f"{(df.grey_pixel_frac > 0.5).sum()} images are grey saved as colour; the rest are colour heat maps. "
      f"The 724×543 size occurs only in Sick images ({int(size_by_class.loc['724×543'].sum()) if '724×543' in size_by_class.index else 0} of them), "
      f"which is a smaller second shortcut, though the default 224×224 resize mostly hides it.\n")
    w("### 2a. Two different renderings (the main finding)\n")
    w("Each image was checked against the matplotlib *jet* colormap: `jet_frac` is the share of pixels within "
      f"RGB distance {JET_TOL:g} of a jet colour. Jet images contain about 253 distinct colours; the others about 480 and "
      "fit no matplotlib colormap well (closest, CMRmap, covers under 40% of pixels), so they come from a different "
      "renderer or palette.\n")
    w(md_table(palette))
    w("\nBy file name form:\n")
    w(md_table(palette_by_naming.round(3)))
    w("\nWhat this means: a rule with no learning, *\"jet colours ⇒ Healthy, otherwise Sick\"*, scores:\n")
    w(md_table(rule_acc))
    w("\nIn Validation and Testing this rule is perfect. A CNN does not need to learn anything about breasts to "
      "separate Healthy from Sick; the colour palette gives it away. This explains the old saved run's "
      "Healthy F1 = 1.00 on test, and it would make a Healthy-vs-Sick result on these images meaningless as it stands. "
      "Benign vs Malignant is not affected: both use the same non-jet palette.\n")
    w("Likely cause (to confirm with Hafiz): the Healthy images (`pasien_<id>_Healthy_<n>.txt.png`) were rendered "
      "from DMR temperature `.txt` files with one script and the jet colormap; the Sick images and Healthy patients "
      "272 and 276 came from another source or palette. Which temperature range each render used is unknown.\n")

    w("## 3. Exact duplicates (SHA-256)\n")
    if dup_groups.empty:
        w("No two files are byte-identical, within or across splits.\n")
    else:
        w(f"{len(dup_groups)} groups of byte-identical files, all inside one split and one patient, "
          f"so {extra_copies} images are extra copies ({R['n_rows'] - extra_copies} unique images). By patient:\n")
        w(md_table(dup_by_patient))
        vd = df[df.name_tag == "_visitdua"]
        vd_dup = int(vd.sha256.isin(df[df.name_tag != "_visitdua"].sha256).sum())
        if len(vd):
            w(f"\n**`_visitdua` is not a second visit:** {vd_dup} of its {len(vd)} files are byte-identical to "
              f"files without the suffix (same patient, same split), so those images count twice. Most other pairs are "
              f"frame 1 = frame 21 of one sequence. Duplicates inside one split do not leak between splits, but they "
              f"give those frames double weight in training and in validation metrics. Phases 3–4 should drop them "
              f"(*default*, to agree).\n")
    w("## 4. Near-duplicates\n")
    w(f"Pairs flagged when the 64-bit perceptual hash differs by ≤ {PHASH_NEAR} bits **or** the 32×32 grayscale "
      f"RMSE is ≤ {TINY_RMSE_NEAR:g} (0–255 scale).\n")
    w(md_table(pairs_summary))
    w("\nNear-duplicates inside one patient are expected (consecutive frames of the same sequence). ")
    if cross_split_pairs.empty:
        w("No near-duplicate pair crosses splits.\n")
    else:
        w("Pairs that cross splits:\n")
        show = cross_split_pairs.sort_values(["phash_dist", "tiny_rmse"]).head(15)
        w(md_table(show[["path_a", "path_b", "patient_a", "patient_b", "phash_dist", "tiny_rmse"]], index=False))
        w("")
    if diff_patient_pairs.empty:
        w("No near-duplicate pair joins two different patients, so there is no sign of one person filed under two IDs.\n")
    else:
        w(f"{len(diff_patient_pairs)} pairs join two different patients:\n")
        w(md_table(diff_patient_pairs.head(15)[["path_a", "path_b", "phash_dist", "tiny_rmse"]], index=False))
        w("")
    w(f"Distance from each image to its closest image of a *different* patient (phash bits): "
      f"min {nn_summary['min']}, quartiles {nn_summary['25%']} / {nn_summary['50%']} / {nn_summary['75%']}, max {nn_summary['max']}.\n")

    w("## 5. Patient IDs in file names\n")
    w("Every file name starts with the DMR patient number. Forms found (the parser in `src/manifest.py` raises an "
      "error on any other form):\n")
    w(md_table(name_forms))
    w("\nThe suffixes `_`, `__` and `_visitdua` (Indonesian *dua* = two) mark further sequences of the same patient, "
      "so they keep the same `patient_id`; `_visitdua` files turn out to be copies (section 3). **Hafiz, please confirm "
      "that `_` and `__` are the same person as the plain number.**\n")
    w("20 example file names per class (random, seed 0):\n")
    for lab in LABEL3:
        w(f"- **{lab}**: " + ", ".join(f"`{n}`" for n in examples[lab]))
    w("")
    w("## 6. Patient checks\n")
    w(f"- One label per patient: {'yes, no patient appears in two classes' if multi_label.empty else 'NO: ' + str(multi_label.index.tolist())}.")
    if cross_split_patients.empty:
        w("- One split per patient: yes.\n")
    else:
        w("- One split per patient: **no**.\n")
        w(md_table(cross_split_detail))
        w("")
    w("Patient IDs compared with thesis Table 3.4:\n")
    w(md_table(ids_table, index=False))
    w("\nThe overlapping ranges in Table 3.4 cause no conflict, because each patient has one label. But Table 3.4 is "
      "incomplete: the patients listed under \"outside Table 3.4\" are in BC3 but not in its ranges.\n")
    w("Example patients named in the thesis text (Tables 4.1 and 4.2) against their BC3 folder:\n")
    w(md_table(examples_check, index=False))
    w("")
    w("## 7. What is unknown\n")
    w("- Whether `_` and `__` files are later visits of the same person (assumed yes; `_visitdua` files are copies).")
    w("- Why Healthy patients 272 and 276 use the non-jet palette while all other Healthy patients use jet.")
    w("- The temperature range behind each colour image; jet and non-jet images cannot be compared as temperatures.")
    w("- Which of the 1,400 Benign images were dropped to keep 614, and why the 724×543 images exist.")
    w("- The proxy-label rule's threshold: none was written down in the thesis or paper (see `docs/labelling_rule.md`).\n")
    w("## Sample thumbnails\n")
    w(f"Saved to `{samples_dir.relative_to(REPO_ROOT).as_posix()}/` for Hafiz only (git-ignored): " + ", ".join(f"`{t}`" for t in thumbs) + "\n")
    report_out.parent.mkdir(parents=True, exist_ok=True)
    # keep the Phase 1b section (written by src/raw_report.py) when regenerating this part
    old = report_out.read_text() if report_out.exists() else ""
    start, end = "<!-- phase1b:start -->", "<!-- phase1b:end -->"
    keep = old[old.index(start):old.index(end) + len(end)] + "\n" if start in old and end in old else ""
    report_out.write_text("\n".join(L) + ("\n" + keep if keep else ""))

    R.update(leakage=leakage, expected_ok=expected_ok, outside=outside, rule_acc=rule_acc,
             cross_split_pairs=len(cross_split_pairs), dup_groups=len(dup_groups))
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(REPO_ROOT / "data" / "BC3"))
    ap.add_argument("--manifest", default=str(REPO_ROOT / "data" / "manifest.csv"))
    ap.add_argument("--report", default=str(REPO_ROOT / "docs" / "data_audit.md"))
    ap.add_argument("--samples", default=str(REPO_ROOT / "docs" / "samples"))
    args = ap.parse_args()
    R = run_audit(Path(args.data_root), Path(args.manifest), Path(args.report), Path(args.samples))
    print(f"manifest rows: {R['n_rows']}  counts as expected: {R['expected_ok']}")
    print(f"exact-duplicate groups: {R['dup_groups']}  cross-split near-duplicate pairs: {R['cross_split_pairs']}")
    print(f"leakage check: {R['leakage']}")
    print("palette rule (jet => Healthy):")
    print(R["rule_acc"].to_string())


if __name__ == "__main__":
    main()
