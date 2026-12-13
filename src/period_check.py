"""Does recording period (patient number) stand in for Healthy vs Sick? (Phase 3 follow-up)

    python -m src.period_check probe            # can images tell early from late patients within one class?
    python -m src.period_check cv               # B1 recipe, 5 patient-grouped folds over all v2 patients
    python -m src.period_check dmrir            # label of every DMR-IR patient -> data/dmrir_patients.csv
    python -m src.period_check report           # results/period_check.md

DMR patient numbers are assigned in recording order; in this subset Healthy patients are mostly
numbered 1-50 and Sick ones 138-389. If the recording setup drifted, a model can learn the period.
The probe uses frozen ImageNet ResNet50 features (no training on the label). The cross-validation
pools train, val and test patients (it is a diagnostic, not a new headline number) so that all 5
late-numbered Healthy patients are held out once.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.data import load_images, load_table, norm_stats, read_manifest
from src.utils import REPO_ROOT, load_config, set_seed

LATE = 150            # Healthy patients numbered >= 150 are the late ones (v2: 236, 243, 244, 272, 276)


def late_cut(cfg) -> int:
    """Early/late split for Healthy patients: 150 unless the config says otherwise (v4 has none below 150)."""
    return int(cfg.get("period", {}).get("late_cut", LATE))
OUT_ROOT = REPO_ROOT / "results" / "period_check"


def out_dir(cfg):
    return OUT_ROOT / cfg["data"]["split_version"]


def _pooled(x: torch.Tensor, mean: float, std: float, device: str) -> np.ndarray:
    import torchvision.models as tvm
    net = tvm.resnet50(weights="IMAGENET1K_V1")
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            xb = ((x[i:i + 64] - mean) / std).expand(-1, 3, -1, -1).to(device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                out.append(net(xb).float().cpu().numpy())
    return np.concatenate(out)


def _grouped_auc(feats, y, groups, seed=0) -> tuple[float, pd.Series]:
    """Patient-level out-of-fold AUC of a logistic regression (5 grouped folds, mean prob per patient)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(feats, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced"))
        clf.fit(feats[tr], y[tr])
        oof[te] = clf.predict_proba(feats[te])[:, 1]
    pp = pd.DataFrame({"g": groups, "y": y, "p": oof}).groupby("g").mean()
    return float(roc_auc_score(pp.y, pp.p)), pp.p


def probe(cfg) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_table(cfg)
    x = load_images(df, cfg)
    mean, std = norm_stats(x)
    man = read_manifest(cfg, ["path", "t_mean", "t_std", "t_p01", "t_p50", "t_p99", "corner_mean"])
    stats = df[["path"]].merge(man, on="path", how="left").drop(columns="path").to_numpy()
    res = {}
    for variant, xi in [("full image", x)]:
        feats = _pooled(xi, mean, std, device)
        for cls, cut, name in [("Sick", None, "Sick: numbers below vs above the Sick median"),
                               ("Healthy", late_cut(cfg), f"Healthy: numbers below vs from {late_cut(cfg)}")]:
            sel = (df.label2 == cls).values
            pid = df.patient_id.values[sel]
            c = cut if cut is not None else float(np.median(np.unique(pid)))
            y = (pid >= c).astype(int)
            auc_img, _ = _grouped_auc(feats[sel], y, pid)
            entry = res.setdefault(name, {"cut": c, "patients": [int((np.unique(pid) < c).sum()),
                                                                    int((np.unique(pid) >= c).sum())]})
            entry[f"AUC, CNN features, {variant}"] = auc_img
            if variant == "full image":
                entry["AUC, 6 temperature numbers"] = _grouped_auc(stats[sel], y, pid)[0]
    out_dir(cfg).mkdir(parents=True, exist_ok=True)
    (out_dir(cfg) / "probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def cv(cfg, epochs: int = 8, seed: int = 0) -> pd.DataFrame:
    """B1 recipe (fixed epochs: no validation set to stop on) in 5 patient-grouped folds."""
    from sklearn.model_selection import StratifiedGroupKFold
    from src.train import predict_proba, train_b1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    df = load_table(cfg)
    x = load_images(df, cfg)
    cfg = json.loads(json.dumps(cfg))
    cfg["train"]["epochs"], cfg["train"]["early_stop_patience"] = epochs, epochs + 1
    oof = np.zeros(len(df))
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, df.y, df.patient_id)
    for k, (tr, te) in enumerate(folds):
        d_tr, d_te = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        mean, std = norm_stats(x[tr])
        # train_b1 keeps the epoch with the best "validation" macro-F1; give it the training fold itself
        # so it simply keeps a late epoch and never looks at the held-out patients
        data = {"Training": (d_tr, x[tr]), "Validation": (d_tr.iloc[::7].reset_index(drop=True), x[tr][::7])}
        model, _ = train_b1(cfg, seed + k, data, mean, std, device)
        oof[te] = predict_proba(model, x[te], mean, std, 64, device)[:, 1]
        print(f"fold {k}: {d_te.patient_id.nunique()} patients held out", flush=True)
        del model
        torch.cuda.empty_cache()
    out = df[["path", "patient_id", "label2", "split"]].assign(p_sick=oof)
    out_dir(cfg).mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir(cfg) / "cv.csv", index=False)
    return out


def dmrir_patients(cfg) -> pd.DataFrame:
    """Label and image counts of every DMR-IR patient. Reads only the small label columns (no images),
    at the pinned revision; the table stays in data/ (git-ignored): DMR-IR has no licence."""
    import pyarrow.parquet as pq
    from src import dmrir
    lay = pd.read_csv(REPO_ROOT / "data" / "dmrir_layout.csv")
    fs, rev = dmrir._fs(), cfg["dmrir"]["revision"]
    parts = []
    for shard in lay.shard.unique():
        pf = pq.ParquetFile(fs.open(f"datasets/{dmrir.REPO_ID}@{rev}/{dmrir.SUBDIR}/{shard}", "rb", block_size=2**20))
        parts.append(pf.read(columns=["patient_id", "label", "protocol", "view"]).to_pandas())
    d = pd.concat(parts)
    d["patient_id"] = d.patient_id.astype(int)
    d["label2"] = d.label.map(dmrir.LABELS)
    out = d.groupby("patient_id").agg(label2=("label2", "first"), n_labels=("label2", "nunique"),
                                      images=("label", "size"),
                                      dynamic=("protocol", lambda v: int((v == "Dinamic").sum()))).reset_index()
    if (out.n_labels > 1).any():
        raise ValueError("a DMR-IR patient has two labels")
    out.drop(columns="n_labels").to_csv(REPO_ROOT / "data" / "dmrir_patients.csv", index=False)
    print(out.groupby("label2").size().to_dict())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "cv", "dmrir", "report"])
    ap.add_argument("--config", default="binary")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.cmd == "probe":
        probe(cfg)
    elif args.cmd == "cv":
        cv(cfg)
    elif args.cmd == "dmrir":
        dmrir_patients(cfg)
    else:
        from src.period_report import write_report
        write_report(cfg)


if __name__ == "__main__":
    main()
