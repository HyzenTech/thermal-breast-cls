"""Phase 1b, steps 4-7: index DMR raw temperature files and match them to BC3 images.

The raw folder (Hafiz's external drive) is READ-ONLY: this module only opens
files for reading. It never writes, renames, moves or deletes anything there.

Usage: python -m src.raw_index [--raw-root PATH] [--workers 8]

Outputs:
  data/raw_index.csv   one row per .txt under raw_root
  data/manifest.csv    gains raw_path, source (raw/fallback) and match checks
"""

from __future__ import annotations

import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import normalized_mutual_info_score

from src.utils import REPO_ROOT, load_config

GRID_ROWS, GRID_COLS = 480, 640
PLAUSIBLE_C = (15.0, 45.0)        # *default* plausible range for body/background °C
MATCH_SHAPE = (160, 120)          # (width, height) for content checks
NMI_MIN = 0.5                     # below this a name match is flagged as doubtful

# Raw folder names: "138", "330 visit 2"
_FOLDER = re.compile(r"^(?P<pid>\d+)(?: visit (?P<visit>\d+))?$")
# Raw file names: "138 (1).txt", "330_ (5).txt", "337__ (3).txt", "361_visitdua (13).txt"
_RAW_NUMBERED = re.compile(r"^(?P<pid>\d+)(?P<tag>_visitdua|_+)?\s?\((?P<idx>\d+)\)\.txt$")
# DMR's own naming: "T0002.1.1.S.2012-10-08.00.txt"
_RAW_DMR = re.compile(r"^T(?P<pid>\d+)\.\d+\.\d+\.[SD]\.[\d-]+\.\d+\.txt$")


def parse_raw_path(rel: str) -> dict:
    parts = rel.split("/")
    out = {"class_dir": parts[0], "folder_pid": None, "visit": None,
           "name_pid": None, "name_tag": None, "image_index": None, "kind": "other"}
    if len(parts) >= 3:
        m = _FOLDER.match(parts[1])
        if m:
            out["folder_pid"] = int(m["pid"])
            out["visit"] = int(m["visit"] or 1)
    name = parts[-1]
    if name.lower() == "info.txt":
        out["kind"] = "info"
        return out
    m = _RAW_NUMBERED.match(name)
    if m:
        out.update(kind="grid", name_pid=int(m["pid"]), name_tag=m["tag"] or "", image_index=int(m["idx"]))
        return out
    m = _RAW_DMR.match(name)
    if m:
        out.update(kind="grid", name_pid=int(m["pid"]), name_tag="dmr", image_index=None)
    return out


def read_grid(path: Path) -> np.ndarray:
    """Parse a raw file into a 480 x 640 float32 grid (space- or ';'-separated)."""
    text = path.read_text().replace(";", " ")
    values = np.array(text.split(), dtype=np.float32)
    return values.reshape(GRID_ROWS, GRID_COLS)


def _inspect(args: tuple[str, str]) -> dict:
    raw_root, rel = args
    path = Path(raw_root) / rel
    data = path.read_bytes()
    row = {"raw_path": rel, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if not rel.lower().endswith("info.txt"):
        text = data.decode("ascii", errors="replace")
        first = text.split("\n", 1)[0]
        row["fmt"] = "semicolon" if ";" in first else "space"
        lines = [ln for ln in text.replace(";", " ").splitlines() if ln.strip()]
        row["rows"] = len(lines)
        row["cols"] = len(lines[0].split()) if lines else 0
        try:
            vals = np.array(" ".join(lines).split(), dtype=np.float32)
            row["numeric_ok"] = bool(np.isfinite(vals).all())
            row["t_min"] = float(vals.min())
            row["t_max"] = float(vals.max())
            row["t_p50"] = float(np.median(vals))
        except ValueError:
            row["numeric_ok"] = False
    return row


def index_raw(raw_root: Path, workers: int = 8) -> pd.DataFrame:
    rels = sorted(p.relative_to(raw_root).as_posix() for p in raw_root.rglob("*.txt"))
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_inspect, [(str(raw_root), r) for r in rels], chunksize=8))
    df = pd.DataFrame(rows)
    parsed = pd.DataFrame([parse_raw_path(r) for r in df["raw_path"]])
    df = pd.concat([df, parsed], axis=1)
    df["grid_ok"] = (df.kind == "grid") & (df.rows == GRID_ROWS) & (df.cols == GRID_COLS) & df.numeric_ok.fillna(False).astype(bool)
    df["range_ok"] = df.grid_ok & (df.t_min >= PLAUSIBLE_C[0]) & (df.t_max <= PLAUSIBLE_C[1])
    return df


# --------------------------------------------------------------------------- matching

def expected_key(row: pd.Series) -> tuple[int, str, int | None]:
    """(patient, tag, image number) of the raw file a BC3 image should come from."""
    if row["name_tag"] == "pasien":
        # pasien_<id>_Healthy_<n>: n >= 1 is "<id> (n).txt"; n = 0 was found (by content) to be "<id> (21).txt"
        n = int(row["image_index"])
        return int(row["patient_id"]), "", (n if n >= 1 else 21)
    return int(row["patient_id"]), row["name_tag"] or "", int(row["image_index"])


def _colour_ids(png: Path) -> np.ndarray:
    a = np.asarray(Image.open(png).convert("RGB").resize(MATCH_SHAPE, Image.NEAREST)).reshape(-1, 3).astype(np.int64)
    return a[:, 0] * 65536 + a[:, 1] * 256 + a[:, 2]


def _temp_bins(grid: np.ndarray, bins: int = 64) -> np.ndarray:
    t = np.asarray(Image.fromarray(grid).resize(MATCH_SHAPE, Image.BILINEAR)).ravel()
    return np.digitize(t, np.quantile(t, np.linspace(0, 1, bins + 1)[1:-1]))


def _verify_patient(args) -> list[dict]:
    """Content check for one patient: NMI of each BC3 image against every raw grid of that patient."""
    data_root, raw_root, rows, raw_paths = args
    bins = {}
    for rp in raw_paths:
        try:
            bins[rp] = _temp_bins(read_grid(Path(raw_root) / rp))
        except ValueError:
            pass
    out = []
    for r in rows:
        ids = _colour_ids(Path(data_root) / r["path"])
        scores = {rp: normalized_mutual_info_score(ids, b) for rp, b in bins.items()}
        best = max(scores, key=scores.get) if scores else None
        named = r["raw_path"]
        out.append({
            "path": r["path"],
            "nmi_named": round(scores.get(named, np.nan), 3) if named else np.nan,
            "nmi_best": round(scores[best], 3) if best else np.nan,
            "best_raw_path": best or "",
            "named_is_best": bool(named) and named == best,
        })
    return out


def match_manifest(manifest: pd.DataFrame, index: pd.DataFrame, data_root: Path, raw_root: Path,
                   workers: int = 8) -> pd.DataFrame:
    grids = index[index.kind == "grid"].copy()
    key_to_paths: dict[tuple, list[str]] = {}
    for _, g in grids.iterrows():
        if g["name_tag"] == "dmr":
            continue
        key_to_paths.setdefault((g["name_pid"], g["name_tag"], g["image_index"]), []).append(g["raw_path"])

    m = manifest.copy()
    keys = m.apply(expected_key, axis=1)
    m["raw_candidates"] = [len(key_to_paths.get(k, [])) for k in keys]
    m["raw_path"] = [key_to_paths[k][0] if len(key_to_paths.get(k, [])) == 1 else "" for k in keys]

    # content check, per patient, against every grid that patient has (folder or name)
    jobs = []
    for pid, g in m.groupby("patient_id"):
        cand = grids[(grids.folder_pid == pid) | (grids.name_pid == pid)]["raw_path"].tolist()
        if cand:
            jobs.append((str(data_root), str(raw_root), g[["path", "raw_path"]].to_dict("records"), cand))
    with ProcessPoolExecutor(workers) as ex:
        checks = [r for chunk in ex.map(_verify_patient, jobs) for r in chunk]
    m = m.merge(pd.DataFrame(checks, columns=["path", "nmi_named", "nmi_best", "best_raw_path", "named_is_best"]),
                on="path", how="left")
    m["named_is_best"] = m["named_is_best"].fillna(False).astype(bool)

    m["match_method"] = np.where(m.raw_path != "", "name", "")
    return finalise(m, index)


def finalise(m: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    raw_ok = index.set_index("raw_path")["range_ok"].astype(str) == "True"
    m["raw_grid_ok"] = m["raw_path"].map(raw_ok).fillna(False).astype(bool)
    m["match_ok"] = (m.raw_path != "") & m.raw_grid_ok & (pd.to_numeric(m.nmi_named, errors="coerce") >= NMI_MIN)
    m["source"] = np.where(m.match_ok, "raw", "fallback")
    return m


def _nmi_matrix(args) -> tuple[int, list[str], list[str], np.ndarray]:
    data_root, raw_root, pid, paths, raw_paths = args
    bins = {}
    for rp in raw_paths:
        try:
            bins[rp] = _temp_bins(read_grid(Path(raw_root) / rp))
        except ValueError:
            pass
    rps = list(bins)
    mat = np.array([[normalized_mutual_info_score(_colour_ids(Path(data_root) / p), bins[rp]) for rp in rps]
                    for p in paths])
    return pid, paths, rps, mat


def reassign_by_content(m: pd.DataFrame, index: pd.DataFrame, data_root: Path, raw_root: Path,
                        workers: int = 8) -> pd.DataFrame:
    """Second pass for patients whose file numbering does not line up with the raw files.

    For every patient with raw grids but at least one image failing the name match,
    the patient's images that failed are assigned one-to-one to that patient's grids
    not already used, maximising total NMI (Hungarian algorithm). Pairs below NMI_MIN
    stay unmatched. match_method = "content" marks these.
    """
    from scipy.optimize import linear_sum_assignment

    m = m.copy()
    grids = index[(index.kind == "grid") & (index.range_ok.astype(str) == "True")]
    jobs = []
    for pid, g in m.groupby("patient_id"):
        if (~g.match_ok).mean() > 0.5:
            # numbering does not line up for this patient: borderline name matches are
            # probably wrong too, so match every image of the patient by content
            m.loc[g.index, ["raw_path", "match_method"]] = ["", ""]
            m.loc[g.index, "match_ok"] = False
            g = m.loc[g.index]
        failing = g[~g.match_ok]
        cand = grids[(grids.folder_pid == pid) | (grids.name_pid == pid)]["raw_path"]
        unused = sorted(set(cand) - set(g[g.match_ok].raw_path))
        if len(failing) and unused:
            jobs.append((str(data_root), str(raw_root), int(pid), failing.path.tolist(), unused))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_nmi_matrix, jobs))
    pos = {p: i for i, p in enumerate(m.path)}
    for pid, paths, rps, mat in results:
        rows, cols = linear_sum_assignment(-mat)
        for r, c in zip(rows, cols):
            if mat[r, c] >= NMI_MIN:
                i = pos[paths[r]]
                m.loc[i, ["raw_path", "nmi_named", "match_method"]] = [rps[c], round(float(mat[r, c]), 3), "content"]
    return finalise(m, index)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default=cfg["paths"]["raw_root"])
    ap.add_argument("--data-root", default=str(REPO_ROOT / cfg["paths"]["data_root"]))
    ap.add_argument("--manifest", default=str(REPO_ROOT / cfg["paths"]["manifest"]))
    ap.add_argument("--index-out", default=str(REPO_ROOT / "data" / "raw_index.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse", action="store_true",
                    help="reuse data/raw_index.csv instead of re-reading every file on the drive")
    args = ap.parse_args()
    raw_root = Path(args.raw_root)
    if not raw_root.is_dir():
        raise SystemExit(f"raw_root not found: {raw_root} (is the external drive plugged in?)")

    if args.reuse and Path(args.index_out).exists():
        # skip the slow indexing pass over the drive; the content checks below still run fresh
        index = pd.read_csv(args.index_out, keep_default_na=False)
        for col in ["folder_pid", "name_pid", "image_index"]:
            index[col] = pd.to_numeric(index[col], errors="coerce")
        index["name_tag"] = index["name_tag"].astype(str)
    else:
        index = index_raw(raw_root, args.workers)
        index.to_csv(args.index_out, index=False)
        print(f"indexed {len(index)} .txt files ({(index.kind == 'grid').sum()} grids) -> {args.index_out}")
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    drop = [c for c in ["raw_candidates", "raw_path", "nmi_named", "nmi_best", "best_raw_path", "named_is_best",
                        "raw_grid_ok", "match_ok", "source", "match_method"] if c in manifest.columns]
    m = match_manifest(manifest.drop(columns=drop), index, Path(args.data_root), raw_root, args.workers)
    m = reassign_by_content(m, index, Path(args.data_root), raw_root, args.workers)
    m.to_csv(args.manifest, index=False)
    n_raw = int((m.source == "raw").sum())
    print(f"matched {n_raw}/{len(m)} BC3 images to raw grids ({len(m) - n_raw} fallback) -> {args.manifest}")


if __name__ == "__main__":
    main()
