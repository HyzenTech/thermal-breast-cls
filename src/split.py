"""Split definitions and leakage checks.

Leakage checks raise LeakageError: a run that would train and test on the same
patient or the same image must stop, not continue with a warning.
"""

from __future__ import annotations

import pandas as pd

SPLIT_ORDER = ["Training", "Validation", "Testing"]


class LeakageError(RuntimeError):
    """Raised when a split puts the same patient or image in two places."""


def groups_crossing_splits(df: pd.DataFrame, group_col: str, split_col: str = "split") -> pd.DataFrame:
    """Rows for every group (patient, hash) found in more than one split."""
    valid = df[df[group_col].notna() & (df[group_col].astype(str) != "")]
    n_splits = valid.groupby(group_col)[split_col].nunique()
    bad = n_splits[n_splits > 1].index
    return valid[valid[group_col].isin(bad)].sort_values([group_col, split_col])


def check_no_patient_crosses_splits(df: pd.DataFrame, split_col: str = "split") -> None:
    bad = groups_crossing_splits(df, "patient_id", split_col)
    if len(bad):
        summary = bad.groupby("patient_id")[split_col].value_counts().to_dict()
        raise LeakageError(f"Patients in more than one split (patient, split) -> images: {summary}")


def check_no_hash_crosses_splits(df: pd.DataFrame, split_col: str = "split") -> None:
    bad = groups_crossing_splits(df, "sha256", split_col)
    if len(bad):
        raise LeakageError(
            f"{bad['sha256'].nunique()} identical files in more than one split, "
            f"e.g. {bad['path'].head(4).tolist()}"
        )


def check_one_label_per_patient(df: pd.DataFrame, label_col: str = "label3") -> None:
    valid = df[df["patient_id"].notna() & (df["patient_id"].astype(str) != "")]
    n_labels = valid.groupby("patient_id")[label_col].nunique()
    bad = n_labels[n_labels > 1]
    if len(bad):
        raise LeakageError(f"Patients with more than one {label_col}: {bad.index.tolist()}")


def check_split(df: pd.DataFrame, split_col: str = "split") -> None:
    """Run every leakage check; raise on the first problem."""
    check_one_label_per_patient(df)
    check_no_hash_crosses_splits(df, split_col)
    check_no_patient_crosses_splits(df, split_col)


# --------------------------------------------------------------------------- v2_patient

# Images left out of v2 (Phases 3 and 4) after the split is made, so no other image moves.
EXCLUDED = {
    "Training/Healthy/pasien_30_Healthy_15.txt.png":
        "no raw grid in either source (frame missing in DMR-IR); would only be a per-image-scaled "
        "fallback, not on the fixed °C scale. Dropped by Hafiz, Dec 13.",
}

def drop_exact_duplicates(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one file per SHA-256. The kept copy is the plain-named, lowest-numbered file,
    so `361_visitdua (13)` gives way to `361 (23)` and `138 (21)` to `138 (1)`."""
    order = manifest.assign(_tagged=manifest["name_tag"].isin(["_visitdua"]).astype(int)) \
        .sort_values(["sha256", "_tagged", "image_index", "path"])
    keep = ~order.duplicated("sha256", keep="first")
    kept = order[keep].drop(columns="_tagged").sort_values("path")
    dropped = order[~keep].drop(columns="_tagged").sort_values("path")
    return kept, dropped


def make_v2_patient_split(manifest: pd.DataFrame, test_frac: float = 0.15, val_frac: float = 0.15,
                          stratify_col: str = "label3", seed: int = 0) -> pd.DataFrame:
    """Patient-level split, about 70/15/15, with exact duplicates dropped first.

    Stratified on label3 (proxy labels included), which also balances label2, so one
    split serves Phase 3 (Healthy vs Sick) and Phase 4 (3 classes) alike.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df, _ = drop_exact_duplicates(manifest)
    df = df.reset_index(drop=True)
    y, groups = df[stratify_col].to_numpy(), df["patient_id"].to_numpy()

    outer = StratifiedGroupKFold(n_splits=round(1 / test_frac), shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, y, groups))
    rest = df.iloc[trainval_idx]
    inner = StratifiedGroupKFold(n_splits=round((1 - test_frac) / val_frac), shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, rest[stratify_col].to_numpy(), rest["patient_id"].to_numpy()))

    split = pd.Series("Training", index=df.index)
    split.iloc[test_idx] = "Testing"
    split.loc[rest.index[va]] = "Validation"
    out = df[["path", "patient_id", "label3", "label2", "sha256"]].assign(split=split.to_numpy())
    out = out[~out.path.isin(EXCLUDED)].reset_index(drop=True)
    check_split(out)
    return out


def main() -> None:
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Build data/splits/v2_patient.csv")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out-dir", default="data/splits")
    args = ap.parse_args()
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2 = make_v2_patient_split(manifest)
    v2.to_csv(out_dir / "v2_patient.csv", index=False)
    _, dropped = drop_exact_duplicates(manifest)
    dropped[["path", "patient_id", "sha256"]].to_csv(out_dir / "v2_dropped_duplicates.csv", index=False)
    excl = manifest[manifest.path.isin(EXCLUDED)][["path", "patient_id", "label3"]]
    excl.assign(reason=excl.path.map(EXCLUDED)).to_csv(out_dir / "v2_excluded.csv", index=False)
    v1 = manifest[["path", "patient_id", "label3", "label2", "sha256", "split"]]
    v1.to_csv(out_dir / "v1_original.csv", index=False)
    print(v2.pivot_table(index="split", columns="label3", values="patient_id", aggfunc="nunique"))
    print(v2.pivot_table(index="split", columns="label3", values="path", aggfunc="count"))


if __name__ == "__main__":
    main()
