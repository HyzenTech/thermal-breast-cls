"""Phase 3/4 data: the redrawn one-channel images (data/rendered) on the v2 patient split.

Images are held in memory as N x 1 x 224 x 224 float32 in [0, 1] (1,807 images, about 360 MB).
Augmentation runs on the GPU, per sample, training images only: horizontal flip, rotation,
small shift and scale, mild brightness; no colour jitter (the value encodes temperature).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.labels import LABEL2, LABEL3
from src.utils import REPO_ROOT

SPLITS = ["Training", "Validation", "Testing"]


EXTRA_MANIFEST = "data/manifest_v3_extra.csv"   # DMR-IR patients added for v3 (src/v3.py); not BC3 images


def read_manifest(cfg, cols: list[str]) -> pd.DataFrame:
    """Phase 1b manifest plus, when it exists, the v3 extra manifest (same columns for what both have)."""
    man = pd.read_csv(REPO_ROOT / cfg["paths"]["manifest"], usecols=cols)
    extra = REPO_ROOT / EXTRA_MANIFEST
    if extra.exists():
        man = pd.concat([man, pd.read_csv(extra, usecols=cols)], ignore_index=True)
    return man


def load_table(cfg) -> pd.DataFrame:
    """Split rows with their rendered file and integer label (Sick = 1 for label2)."""
    split = pd.read_csv(REPO_ROOT / cfg["paths"]["splits_dir"] / f"{cfg['data']['split_version']}.csv")
    man = read_manifest(cfg, ["path", "rendered_path", "source"])
    df = split.merge(man, on="path", how="left", validate="one_to_one")
    if df.rendered_path.isna().any() or (df.source == "fallback").any():
        raise ValueError("every v2 image needs a rendered raw grid (run Phase 1b)")
    classes = LABEL2 if cfg["data"]["label_col"] == "label2" else LABEL3
    df["y"] = df[cfg["data"]["label_col"]].map({c: i for i, c in enumerate(classes)})
    return df


def classes_of(cfg) -> list[str]:
    return LABEL2 if cfg["data"]["label_col"] == "label2" else LABEL3


def load_images(df: pd.DataFrame, cfg) -> torch.Tensor:
    """N x 1 x S x S float32 in [0, 1]: 480 x 640 float16 grids, resized with antialiasing."""
    root, size = REPO_ROOT / cfg["paths"]["rendered_dir"], cfg["data"]["image_size"]
    out = torch.empty(len(df), 1, size, size)
    for i, p in enumerate(df.rendered_path):
        t = torch.from_numpy(np.load(root / p).astype(np.float32))[None, None]
        out[i] = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)[0]
    return out


def norm_stats(train_images: torch.Tensor) -> tuple[float, float]:
    return float(train_images.mean()), float(train_images.std())


def to_input(x: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """N x 1 x S x S in [0, 1] -> normalised and repeated to 3 channels for an ImageNet CNN."""
    return ((x - mean) / std).expand(-1, 3, -1, -1)


def augment(x: torch.Tensor, aug: dict, gen: torch.Generator) -> torch.Tensor:
    """Per-sample random affine (rotation, shift, isotropic scale), horizontal flip and brightness."""
    n, dev = x.shape[0], x.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen, device="cpu").to(dev)  # noqa: E731
    th = torch.deg2rad(u(-aug["rotation_deg"], aug["rotation_deg"]))
    s = u(*aug["scale"])
    tx, ty = u(-aug["translate"], aug["translate"]) * 2, u(-aug["translate"], aug["translate"]) * 2
    flip = torch.where(torch.rand(n, generator=gen).to(dev) < (0.5 if aug["hflip"] else 0.0), -1.0, 1.0)
    cos, sin = torch.cos(th) / s, torch.sin(th) / s
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = u(1 - aug["brightness"], 1 + aug["brightness"]).view(n, 1, 1, 1)
    return (out * b).clamp(0, 1)
