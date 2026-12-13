"""One scorer for every model (PLAN "Metrics and evaluation").

score() gives macro-F1 (the headline), per-class F1, accuracy, AUC and the confusion
matrix; for 2 classes also sensitivity and specificity for the positive class (Sick).
bootstrap_macro_f1() gives a 95% interval by resampling test patients.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def score(y_true, y_pred, proba, classes: list[str]) -> dict:
    """Metrics for integer labels 0..k-1 in the order of `classes`. proba: (n, k) or None."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(classes)
    labels = list(range(k))
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1": {c: float(f) for c, f in zip(classes, f1_score(y_true, y_pred, labels=labels, average=None,
                                                            zero_division=0))},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),   # rows = true, cols = predicted
    }
    if proba is not None and len(np.unique(y_true)) == k:
        proba = np.asarray(proba)
        out["auc"] = float(roc_auc_score(y_true, proba[:, 1]) if k == 2 else
                           roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels))
    if k == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
        out["sensitivity"] = float(tp / (tp + fn)) if tp + fn else float("nan")
        out["specificity"] = float(tn / (tn + fp)) if tn + fp else float("nan")
    return out


def bootstrap_macro_f1(y_true, y_pred, groups, k: int, draws: int = 1000, ci: float = 0.95,
                       seed: int = 0) -> tuple[float, float]:
    """Percentile interval for macro-F1, resampling whole groups (patients) with replacement."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    ids = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ids}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        idx = np.concatenate([members[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        stats.append(f1_score(y_true[idx], y_pred[idx], labels=list(range(k)), average="macro", zero_division=0))
    a = (1 - ci) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))
