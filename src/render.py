"""Phase 1b: redraw every BC3 image from raw °C values on one fixed temperature scale.

Steps (each a subcommand, run in this order):

    python -m src.render copy      copy matched .txt files from the drive (read-only) to data/raw_txt/
    python -m src.render overlap   compare D: .txt and DMR-IR values where both exist for one image
    python -m src.render scale     temp_min/temp_max from v2 training images -> configs/base.yaml
    python -m src.render render    data/rendered/{npy,png}/ and manifest.rendered_path
    python -m src.render checks    shortcut checks -> data/shortcut_checks.json

Every grid is rounded to 0.01 °C before use. The drive holds two file formats: 2 decimals
(patients <= 287, which includes every Healthy patient) and 5 decimals (patients >= 312, Sick
only). Without rounding, the precision of the values alone could separate the classes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.dmrir import read_tiff
from src.raw_index import read_grid
from src.utils import REPO_ROOT, load_config

GRID_SHAPE = (480, 640)
DECIMALS = 2                       # every grid is rounded to 0.01 °C
SCALE_PCT = (0.5, 99.5)            # *default*: percentiles of training temperatures
HIST_EDGES = np.arange(0.0, 60.0001, 0.01)


def _paths():
    cfg = load_config()
    p = cfg["paths"]
    return cfg, {k: (Path(v) if k == "raw_root" else REPO_ROOT / v) for k, v in p.items()}


def raw_copy_path(raw_txt_dir: Path, row) -> Path:
    return raw_txt_dir / str(int(row["patient_id"])) / Path(row["raw_path"]).name


def load_grid(row, P: dict) -> np.ndarray | None:
    """°C grid for one manifest row from its chosen source, rounded to 0.01 °C; None for fallback."""
    if row["source"] == "raw":
        g = read_grid(raw_copy_path(P["raw_txt_dir"], row))
    elif row["source"] == "dmrir":
        g = read_tiff(P["dmrir_dir"] / row["dmrir_path"])
    else:
        return None
    if g.shape != GRID_SHAPE:
        raise ValueError(f"{row['path']}: grid shape {g.shape}")
    return np.round(g.astype(np.float64), DECIMALS)


# --------------------------------------------------------------------------- copy

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_raw(m: pd.DataFrame, index: pd.DataFrame, P: dict) -> pd.DataFrame:
    """Copy every .txt that a manifest row is matched to (source raw). Reads the drive, never writes it.
    Each copy is checked against the SHA-256 recorded in data/raw_index.csv."""
    want = m[m.match_ok.astype(str) == "True"]
    need = sum(int(s) for s in index.set_index("raw_path").loc[want.raw_path, "size"])
    free = shutil.disk_usage(P["raw_txt_dir"].parent).free
    if need > 0.5 * free:
        raise SystemExit(f"need {need / 1e9:.1f} GB, only {free / 1e9:.1f} GB free")
    sha = index.set_index("raw_path")["sha256"]
    rows = []
    for _, r in want.iterrows():
        src, dst = P["raw_root"] / r.raw_path, raw_copy_path(P["raw_txt_dir"], r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and _sha256(dst) == sha[r.raw_path]):
            shutil.copyfile(src, dst)
        rows.append({"path": r.path, "copy_ok": _sha256(dst) == sha[r.raw_path]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- overlap

def _overlap_one(args):
    row, P = args
    a = np.round(read_grid(raw_copy_path(P["raw_txt_dir"], row)).astype(np.float64), DECIMALS)
    b = np.round(read_tiff(P["dmrir_dir"] / row["dmrir_path"]).astype(np.float64), DECIMALS)
    d = np.abs(a - b)
    return {"path": row["path"], "overlap_max_diff": float(d.max()),
            "overlap_frac_diff": float((d > 0.005).mean())}


def overlap(m: pd.DataFrame, P: dict, workers: int = 8) -> pd.DataFrame:
    both = m[(m.match_ok.astype(str) == "True") & (m.dmrir_path.fillna("").astype(str) != "")]
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_overlap_one, [(r, P) for r in both.to_dict("records")])))


# --------------------------------------------------------------------------- scale

def _hist_one(args):
    row, P = args
    g = load_grid(row, P)
    return np.histogram(g, HIST_EDGES)[0]


def choose_scale(m: pd.DataFrame, split: pd.DataFrame, P: dict, workers: int = 8) -> dict:
    """0.5th/99.5th percentiles of every temperature in v2 training images, rounded outward to whole °C."""
    train = m[m.path.isin(split[split.split == "Training"].path) & (m.source != "fallback")]
    with ProcessPoolExecutor(workers) as ex:
        hist = sum(ex.map(_hist_one, [(r, P) for r in train.to_dict("records")]))
    cdf = np.cumsum(hist) / hist.sum()
    lo = HIST_EDGES[np.searchsorted(cdf, SCALE_PCT[0] / 100)]
    hi = HIST_EDGES[np.searchsorted(cdf, SCALE_PCT[1] / 100) + 1]
    return {"temp_min": float(np.floor(lo)), "temp_max": float(np.ceil(hi)),
            "pct_lo_c": round(float(lo), 2), "pct_hi_c": round(float(hi), 2),
            "n_images": int(len(train)), "n_patients": int(train.patient_id.nunique())}


def write_scale(cfg_path: Path, scale: dict) -> None:
    text = cfg_path.read_text()
    block = (f"\n# Phase 1b fixed temperature scale: {SCALE_PCT[0]}th-{SCALE_PCT[1]}th percentiles of all v2 training\n"
             f"# temperatures ({scale['pct_lo_c']}-{scale['pct_hi_c']} °C over {scale['n_images']} images), rounded outward.\n"
             f"render:\n  temp_min: {scale['temp_min']}\n  temp_max: {scale['temp_max']}\n")
    text = re.sub(r"\n# Phase 1b fixed temperature scale:.*?\nrender:\n(?:  .*\n)+", "", text, flags=re.S)
    cfg_path.write_text(text.rstrip("\n") + "\n" + block)


# --------------------------------------------------------------------------- fallback

def fallback_unit(png: Path) -> np.ndarray:
    """0-1 grayscale for a BC3 PNG with no raw grid: each pixel's position on the matplotlib jet
    colour map (nearest colour). Only jet PNGs can be inverted this way; anything else raises.
    Jet PNGs were scaled per image (min -> max), so these values are NOT on the fixed °C scale."""
    from matplotlib import colormaps
    lut = (colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.float32)
    rgb = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32)
    d = ((rgb[..., None, :] - lut[None, None]) ** 2).sum(-1)
    if np.sqrt(d.min(-1)).mean() > 12:
        raise ValueError(f"{png}: not a jet image, cannot invert its palette")
    u = d.argmin(-1) / 255.0
    return np.asarray(Image.fromarray(u.astype(np.float32)).resize(GRID_SHAPE[::-1], Image.BILINEAR))


# --------------------------------------------------------------------------- render

def rendered_stem(path: str) -> str:
    return re.sub(r"\.png$", "", path).replace("/", "__").replace(" ", "_")


def _render_one(args):
    row, P, tmin, tmax = args
    g = load_grid(row, P)
    if g is None:
        # same value step as a 0.01 °C grid on this scale, so the fallback's precision does not stand out
        steps = round((tmax - tmin) / 10 ** -DECIMALS)
        u = np.round(fallback_unit(P["data_root"] / row["path"]) * steps) / steps
    else:
        u = np.clip((g - tmin) / (tmax - tmin), 0, 1)
    stem = rendered_stem(row["path"])
    np.save(P["rendered_dir"] / "npy" / f"{stem}.npy", u.astype(np.float16))
    Image.fromarray(np.round(u * 255).astype(np.uint8), mode="L").save(P["rendered_dir"] / "png" / f"{stem}.png")
    stats = {} if g is None else {"t_mean": float(g.mean()), "t_std": float(g.std()), "t_p01": float(np.percentile(g, 1)),
                                  "t_p50": float(np.median(g)), "t_p99": float(np.percentile(g, 99)),
                                  "corner_mean": float(np.mean([g[:40, :40].mean(), g[:40, -40:].mean()])),
                                  "frac_low": float((g <= tmin).mean()), "frac_high": float((g >= tmax).mean())}
    return {"path": row["path"], "rendered_path": f"npy/{stem}.npy", "n_unique": int(np.unique(u.astype(np.float16)).size),
            **stats}


def render(m: pd.DataFrame, P: dict, tmin: float, tmax: float, workers: int = 8) -> pd.DataFrame:
    for sub in ["npy", "png"]:
        (P["rendered_dir"] / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_render_one, [(r, P, tmin, tmax) for r in m.to_dict("records")])))


# --------------------------------------------------------------------------- shortcut checks

def _balanced_acc(y_true, y_pred) -> float:
    from sklearn.metrics import balanced_accuracy_score
    return round(float(balanced_accuracy_score(y_true, y_pred)), 3)


def shortcut_checks(m: pd.DataFrame, split: pd.DataFrame, P: dict) -> dict:
    """The Phase 1 shortcuts (jet palette, image size) re-run on the redrawn images, on v2 validation."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.audit import image_features  # same palette rule as the Phase 1 audit

    feats = ["t_mean", "t_std", "t_p01", "t_p50", "t_p99", "corner_mean", "frac_low", "frac_high"]
    m = m.copy()
    for c in feats + ["n_unique", "width"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")    # blank for the fallback image
    v = m.merge(split[["path", "split"]].rename(columns={"split": "v2"}), on="path")
    out = {"source_by_class": v.groupby(["label2", "source"]).size().unstack(fill_value=0).to_dict("index")}
    val = v[v.v2 == "Validation"]
    sick = (val.label2 == "Sick").astype(int)

    # 1. jet rule ("jet palette => Healthy"): on the original PNGs vs on the redrawn PNGs
    def jet_rule(paths, root):
        return np.array([0 if image_features(root / p)["palette"] == "jet" else 1 for p in paths])
    out["jet_rule_bal_acc_original"] = _balanced_acc(sick, jet_rule(val.path, P["data_root"]))
    red = jet_rule([f"png/{Path(r).stem}.png" for r in val.rendered_path], P["rendered_dir"])
    out["jet_rule_bal_acc_rendered"] = _balanced_acc(sick, red)
    out["rendered_jet_images"] = int((red == 0).sum())

    # 2. image size: original sizes vs rendered sizes
    big = (val.width.astype(int) == 724).astype(int)       # 724x543 occurred only in Sick
    out["size_rule_bal_acc_original"] = _balanced_acc(sick, big)
    sizes = {np.load(P["rendered_dir"] / r, mmap_mode="r").shape for r in v.rendered_path}
    out["rendered_sizes"] = sorted(map(list, sizes))
    out["size_rule_bal_acc_rendered"] = 0.5 if len(sizes) == 1 else None

    # 3. value precision: distinct values per image, by class (5-decimal files would stand out)
    out["n_unique_by_class"] = v.groupby("label2").n_unique.describe()[["mean", "min", "max"]].round(0).to_dict("index")

    # 4. for information: global temperature statistics alone, train on v2 Training, score on Validation.
    #    Not a shortcut to remove: it is real temperature, but it can also carry acquisition differences
    #    (room, date, camera settings) between the Healthy and Sick sessions.
    tr = v[(v.v2 == "Training") & v.t_mean.notna()]
    va = val[val.t_mean.notna()]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(tr[feats], tr.label2 == "Sick")
    out["global_stats_bal_acc_val"] = _balanced_acc(va.label2 == "Sick", clf.predict(va[feats]))
    clf.fit(tr[["corner_mean"]], tr.label2 == "Sick")
    out["corner_only_bal_acc_val"] = _balanced_acc(va.label2 == "Sick", clf.predict(va[["corner_mean"]]))
    out["corner_mean_by_class"] = v.groupby("label2").corner_mean.describe()[["mean", "std"]].round(2).to_dict("index")
    out["source_rule_bal_acc_val"] = _balanced_acc(sick, (val.source == "raw").astype(int))
    return out


# --------------------------------------------------------------------------- CLI

def main() -> None:
    cfg, P = _paths()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["copy", "overlap", "scale", "render", "checks"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    mpath = P["manifest"]
    m = pd.read_csv(mpath, keep_default_na=False)
    split = pd.read_csv(P["splits_dir"] / "v2_patient.csv")

    def save(new: pd.DataFrame, cols: list[str]):
        out = m.drop(columns=[c for c in cols if c in m.columns]).merge(new, on="path", how="left")
        out.to_csv(mpath, index=False)
        return out

    if args.cmd == "copy":
        if not P["raw_root"].is_dir():
            raise SystemExit(f"raw_root not readable: {P['raw_root']} (remount the external drive)")
        index = pd.read_csv(REPO_ROOT / "data" / "raw_index.csv", keep_default_na=False)
        res = copy_raw(m, index, P)
        save(res, ["copy_ok"])
        print(f"copied {len(res)} files, {int(res.copy_ok.sum())} verified by SHA-256 -> {P['raw_txt_dir']}")
    elif args.cmd == "overlap":
        res = overlap(m, P, args.workers)
        save(res, ["overlap_max_diff", "overlap_frac_diff"])
        print(f"{len(res)} images have both sources; max |diff| over all: {res.overlap_max_diff.max():.4f} °C; "
              f"identical after rounding: {int((res.overlap_max_diff < 0.005).sum())}")
    elif args.cmd == "scale":
        scale = choose_scale(m, split, P, args.workers)
        write_scale(REPO_ROOT / "configs" / "base.yaml", scale)
        (REPO_ROOT / "data" / "render_scale.json").write_text(json.dumps(scale, indent=2))
        print(scale)
    elif args.cmd == "render":
        r = cfg["render"]
        res = render(m, P, float(r["temp_min"]), float(r["temp_max"]), args.workers)
        save(res, [c for c in res.columns if c != "path"])
        print(f"rendered {len(res)} images -> {P['rendered_dir']}")
    elif args.cmd == "checks":
        out = shortcut_checks(m, split, P)
        (REPO_ROOT / "data" / "shortcut_checks.json").write_text(json.dumps(out, indent=2, default=str))
        print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
