"""Phase 4 extras: how the proxy labels relate to image temperature and to patient number.

    python -m src.proxy lr          # left-right temperature difference per Sick image -> results/proxy3/lr.csv
    python -m src.proxy report      # results/proxy3.md

The thesis assigned Benign or Malignant to DMR's Sick patients partly from the mean left-right breast
temperature difference (docs/labelling_rule.md). The raw grids are here, so that difference can be
recomputed and set against the labels. The measure is simple on purpose: chest band (rows 45-90% of
the image), split at the middle column, the warmer half of each side's pixels (each side's own
median), mean of each side. The thesis worked from image histograms, so values will not match it exactly.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.utils import REPO_ROOT, load_config

OUT = REPO_ROOT / "results" / "proxy3"


def lr_difference(g: np.ndarray) -> tuple[float, float]:
    """(left mean - right mean, in °C) over the warm pixels of the chest band, image left/right."""
    h, w = g.shape
    band = g[int(0.45 * h):int(0.90 * h)]
    left, right = band[:, : w // 2], band[:, w // 2:]
    # warm pixels of each half by that half's own median, so a much warmer side cannot empty the other
    lm, rm = left[left >= np.median(left)].mean(), right[right >= np.median(right)].mean()
    return float(lm - rm), float(abs(lm - rm))


def compute_lr(cfg) -> pd.DataFrame:
    from src.render import _paths, load_grid
    _, P = _paths()
    split = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / f"{cfg['data']['split_version']}.csv")
    man = pd.read_csv(REPO_ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    rows = man[man.path.isin(split[split.label2 == "Sick"].path)]
    out = []
    for r in rows.to_dict("records"):
        if r["source"] != "raw":
            continue
        d, a = lr_difference(load_grid(r, P))
        out.append({"path": r["path"], "patient_id": int(r["patient_id"]), "label3": r["label3"], "lr_diff": d,
                    "lr_abs": a})
    df = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "lr.csv", index=False)
    print(f"{len(df)} images, {df.patient_id.nunique()} patients -> {OUT / 'lr.csv'}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lr", "report"])
    args = ap.parse_args()
    cfg = load_config("proxy3")
    if args.cmd == "lr":
        compute_lr(cfg)
    else:
        from src.proxy_report import write_report
        write_report(cfg)


if __name__ == "__main__":
    main()
