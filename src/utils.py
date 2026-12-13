"""Seeding, config loading and run logging shared by every phase."""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_CSV = REPO_ROOT / "results" / "runs.csv"

RUN_FIELDS = [
    "timestamp",
    "experiment",
    "model",
    "seed",
    "split_version",
    "git_commit",
    "metrics",
    "notes",
]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and make cuDNN deterministic."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # the audit runs without torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(experiment: str | Path | None = None) -> dict:
    """Load configs/base.yaml (plus configs/local.yaml if present) and merge an experiment config over it.

    `experiment` is a name ("binary") or a path to a YAML file. None gives base only.
    """
    with open(CONFIG_DIR / "base.yaml") as f:
        cfg = yaml.safe_load(f) or {}
    local = CONFIG_DIR / "local.yaml"          # machine-specific paths, git-ignored
    if local.exists():
        with open(local) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    if experiment is None:
        return cfg
    path = Path(experiment)
    if not path.suffix:
        path = CONFIG_DIR / f"{experiment}.yaml"
    with open(path) as f:
        override = yaml.safe_load(f) or {}
    return _deep_merge(cfg, override)


def git_commit() -> str:
    """Short hash of HEAD, with '-dirty' if there are uncommitted changes; 'unknown' outside git."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def log_run(
    experiment: str,
    model: str,
    seed: int,
    split_version: str,
    metrics: dict,
    notes: str = "",
    runs_csv: str | Path = RUNS_CSV,
) -> dict:
    """Append one run to results/runs.csv. Metrics are stored as a JSON string."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": experiment,
        "model": model,
        "seed": seed,
        "split_version": split_version,
        "git_commit": git_commit(),
        "metrics": json.dumps(metrics, sort_keys=True),
        "notes": notes,
    }
    runs_csv = Path(runs_csv)
    runs_csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not runs_csv.exists()
    with open(runs_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row
