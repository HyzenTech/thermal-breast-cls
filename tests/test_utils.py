import csv
import json

import numpy as np

from src.utils import load_config, log_run, set_seed


def test_set_seed_repeats_numpy():
    set_seed(0)
    a = np.random.rand(3)
    set_seed(0)
    assert np.allclose(a, np.random.rand(3))


def test_base_config_defaults():
    cfg = load_config()
    assert cfg["data"]["image_size"] == 224
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["train"]["batch_size"] == 32


def test_experiment_config_overrides_base(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text("train:\n  batch_size: 8\n")
    cfg = load_config(exp)
    assert cfg["train"]["batch_size"] == 8
    assert cfg["train"]["optimizer"] == "adamw"  # untouched keys survive


def test_log_run_appends(tmp_path):
    out = tmp_path / "runs.csv"
    log_run("demo", "m", 0, "v1_original", {"macro_f1": 0.5}, runs_csv=out)
    log_run("demo", "m", 1, "v1_original", {"macro_f1": 0.6}, runs_csv=out)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 2
    assert json.loads(rows[1]["metrics"])["macro_f1"] == 0.6
