"""Phase 3/4 training: B1 (ResNet50 fine-tuned) and B2 (B1's pooled features + XGBoost).

    python -m src.train --config binary --seed 0        # B1 then B2 for one seed

B1: AdamW (backbone 1e-4, head 1e-3, weight decay 1e-4), cosine schedule, mixed precision,
class-weighted cross-entropy, early stopping on validation macro-F1, best checkpoint kept.
B2: B1's best network frozen; 2,048 pooled features to XGBoost; depth, learning rate and the
number of trees chosen on validation only. Test is scored once per model, after it is fixed.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.data import augment, classes_of, load_images, load_table, norm_stats, to_input
from src.evaluate import bootstrap_macro_f1, score
from src.models import backbone_params, head_params, pooled_features, resnet50_classifier
from src.utils import REPO_ROOT, load_config, log_run, set_seed


# --------------------------------------------------------------------------- shared

def predict_labels(proba: np.ndarray, threshold: float) -> np.ndarray:
    """2 classes: Sick if p(Sick) >= threshold; more classes: argmax."""
    return (proba[:, 1] >= threshold).astype(int) if proba.shape[1] == 2 else proba.argmax(1)


def finish_run(cfg, model_name: str, seed: int, parts: dict, extra: dict | None = None, notes: str = "") -> dict:
    """Score val and test, save predictions, append to results/runs.csv.
    parts: {"Validation": (df, proba), "Testing": (df, proba)}."""
    classes = classes_of(cfg)
    thr = cfg.get("threshold", 0.5)
    metrics = dict(extra or {})
    pred_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for part, (d, proba) in parts.items():
        pred = predict_labels(proba, thr)
        m = score(d.y.values, pred, proba, classes)
        if part == "Testing":
            m["macro_f1_ci95"] = bootstrap_macro_f1(d.y.values, pred, d.patient_id.values, len(classes),
                                                    cfg["eval"]["bootstrap_draws"], cfg["eval"]["bootstrap_ci"], seed)
        metrics["val" if part == "Validation" else "test"] = m
        pd.DataFrame({"path": d.path.values, "patient_id": d.patient_id.values, "true": [classes[i] for i in d.y],
                      "pred": [classes[i] for i in pred], **{f"p_{c}": proba[:, i] for i, c in enumerate(classes)}}
                     ).to_csv(pred_dir / f"{cfg['experiment']}_{model_name}_seed{seed}_{part}.csv", index=False)
    log_run(cfg["experiment"], model_name, seed, cfg["data"]["split_version"], metrics, notes=notes,
            runs_csv=REPO_ROOT / cfg["paths"]["results_dir"] / "runs.csv")
    return metrics


def class_weights(y: np.ndarray, k: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=k)
    return torch.tensor(len(y) / (k * counts), dtype=torch.float32)


# --------------------------------------------------------------------------- B1

@torch.no_grad()
def predict_proba(model, x: torch.Tensor, mean: float, std: float, bs: int, device: str) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(F.softmax(model(to_input(x[i:i + bs].to(device), mean, std)).float(), 1).cpu())
    return torch.cat(out).numpy()


def train_b1(cfg, seed: int, data: dict, mean: float, std: float, device: str):
    """Returns the best model (by val macro-F1) and its training history."""
    from sklearn.metrics import f1_score
    tc, k = cfg["train"], len(classes_of(cfg))
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = resnet50_classifier(k, cfg["b1"]["weights"]).to(device)
    opt = torch.optim.AdamW([{"params": backbone_params(model), "lr": tc["lr_backbone"]},
                             {"params": head_params(model), "lr": tc["lr_head"]}], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and tc["mixed_precision"])
    (d_tr, x_tr), (d_va, x_va) = data["Training"], data["Validation"]
    y_tr = torch.tensor(d_tr.y.values)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(d_tr.y.values, k).to(device))
    bs = tc["batch_size"]
    best, best_f1, bad, hist = None, -1.0, 0, []
    for epoch in range(tc["epochs"]):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(x_tr), generator=gen)
        total = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            if len(idx) < 2:
                continue                       # BatchNorm needs 2 or more samples
            xb = augment(x_tr[idx].to(device), cfg["augment"], gen)
            with torch.autocast(device, dtype=torch.float16, enabled=scaler.is_enabled()):
                loss = loss_fn(model(to_input(xb, mean, std)), y_tr[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(idx)
        sched.step()
        p_va = predict_proba(model, x_va, mean, std, bs * 2, device)
        f1 = f1_score(d_va.y.values, predict_labels(p_va, cfg.get("threshold", 0.5)), average="macro")
        hist.append({"epoch": epoch + 1, "train_loss": total / len(order), "val_macro_f1": float(f1),
                     "seconds": round(time.time() - t0, 1)})
        print(f"  epoch {epoch + 1:2d} loss {hist[-1]['train_loss']:.4f} val macro-F1 {f1:.4f} "
              f"({hist[-1]['seconds']} s)", flush=True)
        if f1 > best_f1:
            best_f1, bad, best = float(f1), 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= tc["early_stop_patience"]:
                break
    model.load_state_dict(best)
    return model, hist


# --------------------------------------------------------------------------- B2

@torch.no_grad()
def features(model, x, mean, std, bs, device) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(pooled_features(model, to_input(x[i:i + bs].to(device), mean, std)).float().cpu())
    return torch.cat(out).numpy()


def fit_b2(cfg, seed: int, f_tr, y_tr, f_va, y_va):
    """Grid over depth and learning rate; trees by early stopping on val log-loss; pick by val macro-F1."""
    import xgboost
    from sklearn.metrics import f1_score
    c, k = cfg["b2"], len(classes_of(cfg))
    w = class_weights(y_tr, k).numpy()[y_tr]
    d_tr, d_va = xgboost.DMatrix(f_tr, y_tr, weight=w), xgboost.DMatrix(f_va, y_va)
    obj = ({"objective": "binary:logistic", "eval_metric": "logloss"} if k == 2 else
           {"objective": "multi:softprob", "num_class": k, "eval_metric": "mlogloss"})
    best = None
    for depth, lr in itertools.product(c["max_depth"], c["learning_rate"]):
        params = {**obj, "max_depth": depth, "eta": lr, "subsample": c["subsample"],
                  "colsample_bytree": c["colsample_bytree"], "tree_method": c["tree_method"], "seed": seed,
                  "device": "cuda" if torch.cuda.is_available() else "cpu"}
        b = xgboost.train(params, d_tr, c["n_estimators"], evals=[(d_va, "val")],
                          early_stopping_rounds=c["early_stopping_rounds"], verbose_eval=False)
        p = b.predict(d_va, iteration_range=(0, b.best_iteration + 1))
        p = np.stack([1 - p, p], 1) if k == 2 else p
        f1 = f1_score(y_va, predict_labels(p, cfg.get("threshold", 0.5)), average="macro")
        if best is None or (f1, -b.best_score) > (best[0], -best[1].best_score):
            best = (f1, b, {"max_depth": depth, "learning_rate": lr, "n_trees": b.best_iteration + 1})
    return best[1], best[2]


def b2_proba(booster, f, k: int) -> np.ndarray:
    import xgboost
    p = booster.predict(xgboost.DMatrix(f), iteration_range=(0, booster.best_iteration + 1))
    return np.stack([1 - p, p], 1) if k == 2 else p


# --------------------------------------------------------------------------- main

def run_seed(cfg, seed: int) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_table(cfg)
    data = {s: (df[df.split == s].reset_index(drop=True), None) for s in ["Training", "Validation", "Testing"]}
    data = {s: (d, load_images(d, cfg)) for s, (d, _) in data.items()}
    mean, std = norm_stats(data["Training"][1])
    k, bs = len(classes_of(cfg)), cfg["train"]["batch_size"]
    print(f"seed {seed}: {', '.join(f'{s} {len(d)}' for s, (d, _) in data.items())}; norm mean {mean:.4f} std {std:.4f}",
          flush=True)

    model, hist = train_b1(cfg, seed, data, mean, std, device)
    ck = REPO_ROOT / cfg["paths"]["checkpoints_dir"] / cfg["experiment"]
    ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "history": hist},
               ck / f"b1_resnet50_seed{seed}.pt")
    best_epoch = int(np.argmax([h["val_macro_f1"] for h in hist])) + 1
    note = "ImageNet ResNet50 fine-tuned on redrawn one-channel images"
    # test is opened here, once, after early stopping has fixed the model
    parts = {s: (data[s][0], predict_proba(model, data[s][1], mean, std, bs * 2, device))
             for s in ["Validation", "Testing"]}
    m = finish_run(cfg, "b1_resnet50", seed, parts,
                   {"best_epoch": best_epoch, "epochs_run": len(hist), "norm_mean": mean, "norm_std": std}, note)
    print(f"B1 seed {seed}: val macro-F1 {m['val']['macro_f1']:.3f} | test macro-F1 {m['test']['macro_f1']:.3f} "
          f"sens {m['test'].get('sensitivity', float('nan')):.3f} spec {m['test'].get('specificity', float('nan')):.3f}",
          flush=True)
    (REPO_ROOT / cfg["paths"]["results_dir"] / "predictions" /
     f"{cfg['experiment']}_b1_resnet50_seed{seed}_history.json").write_text(json.dumps(hist))

    f = {s: features(model, data[s][1], mean, std, bs * 2, device) for s in data}
    y = {s: data[s][0].y.values for s in data}
    booster, chosen = fit_b2(cfg, seed, f["Training"], y["Training"], f["Validation"], y["Validation"])
    parts = {s: (data[s][0], b2_proba(booster, f[s], k)) for s in ["Validation", "Testing"]}
    m = finish_run(cfg, "b2_resnet50_xgb", seed, parts, {"chosen_on_val": chosen},
                   "B1's network frozen, 2,048 pooled features, XGBoost tuned on val")
    print(f"B2 seed {seed}: {chosen} val macro-F1 {m['val']['macro_f1']:.3f} | test macro-F1 "
          f"{m['test']['macro_f1']:.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="binary")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, help="override, for smoke tests only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs:                    # smoke test: nothing goes into results/ or checkpoints/
        cfg["train"]["epochs"] = args.epochs
        cfg["experiment"] = "smoke"
        cfg["paths"]["results_dir"] = "results/private/smoke"
        cfg["paths"]["checkpoints_dir"] = "results/private/smoke/checkpoints"
    run_seed(cfg, args.seed)


if __name__ == "__main__":
    main()
