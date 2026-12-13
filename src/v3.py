"""v3_period: the v2 split plus DMR-IR Healthy patients numbered 150-250 (results/period_check.md).

    python -m src.v3 render     # frontal TIFFs of the added patients -> data/rendered, data/manifest_v3_extra.csv
    python -m src.v3 split      # data/splits/v3_period.csv
    python -m src.v3 split4     # data/splits/v4_late.csv: v3 patients numbered 150-300 only

In v2, Healthy patients are almost all numbered 1-50 and Sick ones 138-389, and the recording setup
changed over that range, so a model could learn the period. v3 adds the DMR-IR Healthy patients
numbered 150-250 that v2 does not have (frontal views only, like every v2 Healthy image), rendered on
the same fixed temperature scale. Every v2 patient keeps its v2 split, so v3 stays comparable with
Phase 3; the added patients go 60/20/20 to Training/Validation/Testing within each number band.
DMR-IR has no licence: everything stays in data/ (git-ignored) and is never published.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data import EXTRA_MANIFEST
from src.render import _paths, _render_one
from src.utils import REPO_ROOT

RANGE = (150, 250)
BANDS = [150, 190, 251]
FRACTIONS = {"Training": 0.6, "Validation": 0.2, "Testing": 0.2}


def added_patients(cfg) -> list[int]:
    dm = pd.read_csv(REPO_ROOT / "data" / "dmrir_patients.csv")
    v2 = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / "v2_patient.csv")
    sel = (dm.label2 == "Healthy") & dm.patient_id.between(*RANGE) & ~dm.patient_id.isin(v2.patient_id)
    return sorted(dm.patient_id[sel].astype(int))


def render_added(workers: int = 8) -> pd.DataFrame:
    cfg, P = _paths()
    pids = added_patients(cfg)
    idx = pd.read_csv(REPO_ROOT / "data" / "dmrir_index.csv")
    got = idx[idx.patient_id.isin(pids)]
    if got.patient_id.nunique() != len(pids):
        raise ValueError(f"fetched {got.patient_id.nunique()} of {len(pids)} patients: run src.dmrir fetch first")
    rows = got[got.view == "Frontal"].copy()
    no_front = sorted(set(pids) - set(rows.patient_id))
    if no_front:
        print(f"no frontal images, left out: patients {no_front}")
    rows = rows.drop_duplicates("sha256")                       # exact copies, as for v2
    rows["path"] = "DMRIR/Healthy/" + rows.dmrir_path.str.replace(".tiff", "")
    rows["source"] = "dmrir"
    r = cfg["render"]
    out = _render_many(rows, P, float(r["temp_min"]), float(r["temp_max"]), workers)
    m = rows[["path", "patient_id", "label2", "dmrir_path", "protocol", "sha256", "source"]].merge(out, on="path")
    m.insert(2, "label3", "Healthy")
    m.to_csv(REPO_ROOT / EXTRA_MANIFEST, index=False)
    print(f"{len(m)} images of {m.patient_id.nunique()} patients -> {EXTRA_MANIFEST}")
    return m


def _render_many(rows, P, tmin, tmax, workers):
    from concurrent.futures import ProcessPoolExecutor
    for sub in ["npy", "png"]:
        (P["rendered_dir"] / sub).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_render_one, [(r, P, tmin, tmax) for r in rows.to_dict("records")])))


def assign(pids: list[int], seed: int = 0) -> dict[int, str]:
    """60/20/20 within each number band, by a seeded shuffle of the patients."""
    rng = np.random.default_rng(seed)
    out = {}
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        band = [p for p in pids if lo <= p < hi]
        band = [band[i] for i in rng.permutation(len(band))]
        n_te = round(len(band) * FRACTIONS["Testing"])
        n_va = round(len(band) * FRACTIONS["Validation"])
        for i, p in enumerate(band):
            out[p] = "Testing" if i < n_te else "Validation" if i < n_te + n_va else "Training"
    return out


def build_split(cfg) -> pd.DataFrame:
    v2 = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / "v2_patient.csv")
    extra = pd.read_csv(REPO_ROOT / EXTRA_MANIFEST)
    where = assign(sorted(extra.patient_id.unique()))
    add = extra[["path", "patient_id", "label3", "label2", "sha256"]].assign(split=extra.patient_id.map(where))
    clash = set(add.sha256) & set(v2.sha256)
    if clash:
        raise ValueError(f"{len(clash)} added images are copies of v2 images")
    v3 = pd.concat([v2, add[v2.columns]], ignore_index=True)
    if v3.groupby("patient_id").split.nunique().max() != 1:
        raise ValueError("a patient is in two splits")
    v3.to_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / "v3_period.csv", index=False)
    print(v3.groupby(["split", "label2"]).agg(images=("path", "size"), patients=("patient_id", "nunique")))
    return v3


V4_RANGE = (150, 300)   # Healthy patients end at 276; above 300 every patient is Sick (and from 312 on the
                        # raw files have another format, docs/data_audit.md), so that range is cut too


def build_v4(cfg) -> pd.DataFrame:
    """v3 restricted to patients numbered 150-300, each keeping its v3 split: early Healthy patients (1-50)
    and the Sick-only top range go, so far less of the recording period separates the classes."""
    v3 = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / "v3_period.csv")
    v4 = v3[v3.patient_id.between(*V4_RANGE)].reset_index(drop=True)
    v4.to_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / "v4_late.csv", index=False)
    print(v4.groupby(["split", "label2"]).agg(images=("path", "size"), patients=("patient_id", "nunique")))
    return v4


def main() -> None:
    from src.utils import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "split", "split4"])
    args = ap.parse_args()
    if args.cmd == "render":
        render_added()
    elif args.cmd == "split":
        build_split(load_config())
    else:
        build_v4(load_config())


if __name__ == "__main__":
    main()
