"""DMR-IR on Hugging Face (SemilleroCV/DMR-IR) as a second source of raw temperature grids.

Phase 1b found no raw .txt files for 33 Healthy patients on Hafiz's drive. DMR-IR stores
DMR's temperature matrices as float32 TIFFs (°C), keyed by the same DMR patient numbers.

- No licence is given for DMR-IR: TIFFs are cached under data/dmrir/ (git-ignored) and
  nothing from it is ever published or uploaded.
- The dataset is not locked, so every read is pinned to one revision (configs/base.yaml).
- Its labels are DMR's Healthy/Sick under the names benign/malignant (checked Dec 13:
  all 38 BC3 Healthy patients are "benign", all 53 BC3 Sick patients "malignant").
- Only the parquet row groups that hold the requested patients are read, and only the
  columns needed; segmentation masks and text embeddings are never downloaded.

    python -m src.dmrir fetch --patients 1 5 6 ...
    python -m src.dmrir match
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import normalized_mutual_info_score

from src.raw_index import NMI_MIN, _colour_ids, _temp_bins
from src.utils import REPO_ROOT, load_config

REPO_ID = "SemilleroCV/DMR-IR"
SUBDIR = "with_mastectomy"
VIEWS = ["Frontal", "Right 45", "Right 90", "Left 45", "Left 90", "Unknown"]
LABELS = {0: "Healthy", 1: "Sick"}   # DMR-IR's "benign" / "malignant"
PREFIX = "dmrir:"                    # marks a DMR-IR path in manifest columns


def _fs():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def _shards(fs, revision: str) -> list[str]:
    return sorted(fs.glob(f"datasets/{REPO_ID}@{revision}/{SUBDIR}/*.parquet"))


def layout(revision: str) -> pd.DataFrame:
    """One row per (shard, row group, patient): reads only the patient_id column."""
    import pyarrow.parquet as pq
    fs = _fs()
    rows = []
    for shard in _shards(fs, revision):
        pf = pq.ParquetFile(fs.open(shard, "rb", block_size=2**20))
        for g in range(pf.num_row_groups):
            pids = pd.Series(pf.read_row_group(g, columns=["patient_id"]).column(0).to_pylist())
            nbytes = pf.metadata.row_group(g).total_byte_size
            for pid, n in pids.value_counts().items():
                rows.append({"shard": shard.rsplit("/", 1)[-1], "row_group": g, "patient_id": int(pid),
                             "rows": int(n), "group_rows": len(pids), "group_bytes": nbytes})
    return pd.DataFrame(rows)


def read_tiff(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path), dtype=np.float32)
    if a.shape != (480, 640):
        raise ValueError(f"{path}: shape {a.shape}")
    return a


def fetch(patients: list[int], out_dir: Path, revision: str, lay: pd.DataFrame) -> pd.DataFrame:
    """Write every image of the given patients to out_dir/<pid>/<name>.tiff; return their index rows."""
    import pyarrow.parquet as pq
    fs = _fs()
    want = lay[lay.patient_id.isin(patients)]
    rows = []
    for shard, groups in want.groupby("shard"):
        pf = pq.ParquetFile(fs.open(f"datasets/{REPO_ID}@{revision}/{SUBDIR}/{shard}", "rb", block_size=2**20))
        for g in sorted(groups.row_group.unique()):
            t = pf.read_row_group(int(g), columns=["patient_id", "label", "view", "protocol", "image"]).to_pandas()
            t = t[t.patient_id.astype(int).isin(patients)]
            for _, r in t.iterrows():
                raw, name = r.image["bytes"], Path(r.image["path"]).name
                dest = out_dir / str(int(r.patient_id)) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw)
                a = read_tiff(dest)
                rows.append({"dmrir_path": f"{int(r.patient_id)}/{name}", "patient_id": int(r.patient_id),
                             "label2": LABELS[int(r.label)], "view": VIEWS[int(r.view)], "protocol": r.protocol,
                             "shard": shard, "row_group": int(g), "sha256": hashlib.sha256(raw).hexdigest(),
                             "t_min": float(a.min()), "t_max": float(a.max()), "t_p50": float(np.median(a))})
    return pd.DataFrame(rows)


def _nmi_matrix(args):
    data_root, dmr_root, pid, paths, tiffs = args
    bins = {t: _temp_bins(read_tiff(Path(dmr_root) / t)) for t in tiffs}
    mat = np.array([[normalized_mutual_info_score(_colour_ids(Path(data_root) / p), bins[t]) for t in tiffs]
                    for p in paths])
    return pid, paths, tiffs, mat


def match(manifest: pd.DataFrame, dmr_index: pd.DataFrame, data_root: Path, dmr_root: Path,
          workers: int = 8) -> pd.DataFrame:
    """Assign each BC3 image of a cached patient to one of that patient's TIFFs, one-to-one,
    maximising total NMI (Hungarian). All of the patient's BC3 images take part, including ones
    already matched to a D: .txt, so the two sources can be compared where they overlap.
    Adds dmrir_path and dmrir_nmi; pairs below NMI_MIN stay unmatched."""
    from scipy.optimize import linear_sum_assignment
    m = manifest.copy()
    m["dmrir_path"], m["dmrir_nmi"] = "", np.nan
    jobs = []
    for pid, g in m[m.patient_id.isin(dmr_index.patient_id.unique())].groupby("patient_id"):
        tiffs = sorted(dmr_index[dmr_index.patient_id == pid].dmrir_path)
        jobs.append((str(data_root), str(dmr_root), int(pid), g.path.tolist(), tiffs))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_nmi_matrix, jobs))
    pos = {p: i for i, p in enumerate(m.path)}
    for _pid, paths, tiffs, mat in results:
        r_idx, c_idx = linear_sum_assignment(-mat)
        for r, c in zip(r_idx, c_idx):
            if mat[r, c] >= NMI_MIN:
                m.loc[pos[paths[r]], ["dmrir_path", "dmrir_nmi"]] = [tiffs[c], round(float(mat[r, c]), 3)]
    return m


def choose_source(m: pd.DataFrame) -> pd.DataFrame:
    """D: .txt first (Hafiz's own files); DMR-IR where there is none; fallback last."""
    m = m.copy()
    has_dmr = m.dmrir_path.fillna("").astype(str) != ""
    m["source"] = np.select([m.match_ok.astype(str) == "True", has_dmr], ["raw", "dmrir"], "fallback")
    return m


def eye_check(m: pd.DataFrame, data_root: Path, dmr_root: Path, out_dir: Path, n: int = 5) -> pd.DataFrame:
    """BC3 PNG next to a grayscale render of its DMR-IR TIFF, for n patients that use DMR-IR.
    Saved to docs/samples/ (git-ignored, never published: DMR-IR has no licence)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    use = m[m.source == "dmrir"]
    rng = np.random.default_rng(0)
    rows = []
    for pid in sorted(rng.choice(sorted(use.patient_id.unique()), size=min(n, use.patient_id.nunique()), replace=False)):
        g = use[use.patient_id == pid]
        r = g.loc[g.dmrir_nmi.astype(float).idxmin()]          # the patient's weakest match
        a = read_tiff(dmr_root / r.dmrir_path)
        lo, hi = np.percentile(a, [0.5, 99.5])
        right = Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).convert("RGB")
        pair = Image.new("RGB", (650, 240), "white")
        pair.paste(Image.open(data_root / r.path).convert("RGB").resize((320, 240)), (0, 0))
        pair.paste(right.resize((320, 240)), (330, 0))
        name = f"dmrir_p{pid}_{Path(r.path).stem.replace(' ', '')}.jpg"
        pair.save(out_dir / name, quality=88)
        rows.append({"class": r.label3, "patient": int(pid), "BC3 file": f"`{Path(r.path).name}`",
                     "DMR-IR file": f"`{r.dmrir_path}`", "NMI": r.dmrir_nmi, "check image": f"`{name}`"})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    p = cfg["paths"]
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layout", "fetch", "match", "eye"])
    ap.add_argument("--patients", type=int, nargs="*", default=[])
    ap.add_argument("--revision", default=cfg["dmrir"]["revision"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    dmr_root = REPO_ROOT / p["dmrir_dir"]
    lay_path, idx_path = REPO_ROOT / "data" / "dmrir_layout.csv", REPO_ROOT / "data" / "dmrir_index.csv"

    if args.cmd == "layout" or not lay_path.exists():
        lay = layout(args.revision)
        lay.to_csv(lay_path, index=False)
        print(f"{lay.patient_id.nunique()} patients in {len(lay.groupby(['shard', 'row_group']))} row groups -> {lay_path}")
    lay = pd.read_csv(lay_path)
    if args.cmd == "fetch":
        new = fetch(args.patients, dmr_root, args.revision, lay)
        old = pd.read_csv(idx_path) if idx_path.exists() else new.iloc[:0]
        idx = pd.concat([old[~old.dmrir_path.isin(new.dmrir_path)], new]).sort_values("dmrir_path")
        idx.to_csv(idx_path, index=False)
        print(f"cached {len(new)} TIFFs for {new.patient_id.nunique()} patients -> {dmr_root} ({len(idx)} in index)")
    if args.cmd == "match":
        manifest = pd.read_csv(REPO_ROOT / p["manifest"], keep_default_na=False)
        manifest = manifest.drop(columns=[c for c in ["dmrir_path", "dmrir_nmi"] if c in manifest.columns])
        m = choose_source(match(manifest, pd.read_csv(idx_path), REPO_ROOT / p["data_root"], dmr_root, args.workers))
        m.to_csv(REPO_ROOT / p["manifest"], index=False)
        print(m.groupby(["label3", "source"]).size().unstack(fill_value=0).to_string())
    if args.cmd == "eye":
        manifest = pd.read_csv(REPO_ROOT / p["manifest"], keep_default_na=False)
        eye = eye_check(manifest, REPO_ROOT / p["data_root"], dmr_root, REPO_ROOT / "docs" / "samples" / "match_dmrir")
        eye.to_csv(REPO_ROOT / "data" / "dmrir_eye_check.csv", index=False)
        print(eye.to_string(index=False))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
