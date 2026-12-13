"""Phase 3 extras: B0 (the old method on the redrawn images) and the temperature-statistics baseline.

    python -m src.binary b0 --seed 0     # frozen ResNet50 flattened + XGBoost (Phase 2 settings)
    python -m src.binary stats           # logistic regression on 8 global temperature numbers

B0 keeps the 2024 recipe: one Keras-style augmented pass over training images, the last conv
block flattened (100,352 numbers), the notebook's XGBoost settings, now on 2 classes. The only
change is the input: the redrawn one-channel image, normalised like every Phase 3 model.
The stats baseline shows how much overall temperature alone separates the classes
(docs/data_audit.md, shortcut checks); a CNN should be judged against it.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from src.data import load_images, load_table, norm_stats, read_manifest
from src.train import finish_run
from src.utils import REPO_ROOT, load_config, set_seed
from src.xgb import backbone, keras_params, keras_transform

STATS = ["t_mean", "t_std", "t_p01", "t_p50", "t_p99", "corner_mean", "frac_low", "frac_high"]


@torch.no_grad()
def flat_features(net, x01: np.ndarray, mean: float, std: float, device: str, bs: int = 32) -> np.ndarray:
    """x01: N x S x S x 3 in [0, 1] -> N x 100,352 (channels last, like Keras)."""
    out = []
    for i in range(0, len(x01), bs):
        t = torch.from_numpy(np.ascontiguousarray(x01[i:i + bs])).permute(0, 3, 1, 2).float()
        t = ((t - mean) / std).to(device)
        out.append(net(t).permute(0, 2, 3, 1).flatten(1).float().cpu().numpy())
    return np.concatenate(out)


def run_b0(cfg, seed: int) -> dict:
    import xgboost
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_table(cfg)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ["Training", "Validation", "Testing"]}
    imgs = {s: load_images(d, cfg)[:, 0].numpy() for s, d in parts.items()}         # N x S x S in [0, 1]
    mean, std = norm_stats(torch.from_numpy(imgs["Training"]))
    net = backbone(cfg["b0"]["backbone"], cfg["b0"]["weights"], device)
    rng = np.random.default_rng(seed)
    size = cfg["data"]["image_size"]
    # augment and extract in chunks, so the augmented images never sit in memory all at once
    # (same random draws in the same order as one big pass)
    train = None
    for i in range(0, len(imgs["Training"]), 64):
        aug = np.stack([keras_transform(np.repeat(im[..., None] * 255, 3, -1).astype(np.float32),
                                        keras_params(rng, cfg["b0"]["augment"], size, size)) / 255.0
                        for im in imgs["Training"][i:i + 64]])
        f = flat_features(net, aug, mean, std, device)
        if train is None:                                   # one array, filled in place (no second copy)
            train = np.empty((len(imgs["Training"]), f.shape[1]), dtype=np.float32)
        train[i:i + len(f)] = f
    feats = {"Training": train}
    del train, aug, f
    for s in ["Validation", "Testing"]:
        feats[s] = flat_features(net, np.repeat(imgs[s][..., None], 3, -1), mean, std, device)
    del net, imgs
    torch.cuda.empty_cache()
    x = dict(cfg["b0"]["xgb"])
    params = {"objective": "binary:logistic", "eta": x.pop("learning_rate"), "alpha": x.pop("reg_alpha"),
              "lambda": x.pop("reg_lambda"), "seed": seed, "eval_metric": ["logloss", "error"],
              "device": device, **{k: v for k, v in x.items() if k != "n_estimators"}}
    d_tr = xgboost.DMatrix(feats.pop("Training"), parts["Training"].y.values)  # plain DMatrix: GPU sketch, low RAM
    booster = xgboost.train(params, d_tr, num_boost_round=x["n_estimators"], verbose_eval=False)
    train_acc = float(((booster.predict(d_tr) >= 0.5).astype(int) == parts["Training"].y.values).mean())
    del d_tr
    # test is opened once, after the model is fixed (nothing is tuned: the 2024 settings are kept)
    out = {}
    for s in ["Validation", "Testing"]:
        p = booster.predict(xgboost.DMatrix(feats[s]))
        out[s] = (parts[s], np.stack([1 - p, p], 1))
    return finish_run(cfg, "b0_resnet50flat_xgb", seed, out, {"train_accuracy": train_acc},
                      "2024 method (frozen ResNet50 flattened, Keras-style augmentation, notebook XGBoost "
                      "settings) on the redrawn images, 2 classes")


def run_stats(cfg) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df = load_table(cfg)
    man = read_manifest(cfg, ["path"] + STATS)
    df = df.merge(man, on="path", how="left")
    tr = df[df.split == "Training"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(tr[STATS], tr.y)
    out = {s: (df[df.split == s].reset_index(drop=True), clf.predict_proba(df[df.split == s][STATS]))
           for s in ["Validation", "Testing"]}
    return finish_run(cfg, "stats_logreg", 0, out, {"features": STATS},
                      "logistic regression on 8 global temperature statistics per image; deterministic")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["b0", "stats", "report"])
    ap.add_argument("--config", default="binary")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.cmd == "b0":
        m = run_b0(cfg, args.seed)
        print(f"B0 seed {args.seed}: train acc {m['train_accuracy']:.3f} | val macro-F1 {m['val']['macro_f1']:.3f} | "
              f"test macro-F1 {m['test']['macro_f1']:.3f} sens {m['test']['sensitivity']:.3f} "
              f"spec {m['test']['specificity']:.3f}")
    elif args.cmd == "stats":
        m = run_stats(cfg)
        print(f"stats: val macro-F1 {m['val']['macro_f1']:.3f} | test macro-F1 {m['test']['macro_f1']:.3f} "
              f"sens {m['test']['sensitivity']:.3f} spec {m['test']['specificity']:.3f}")
    else:
        from src.binary_report import write_report
        write_report(cfg)


if __name__ == "__main__":
    main()
