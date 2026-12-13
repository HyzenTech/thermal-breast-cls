"""The patients' Info.txt notes (copied by Hafiz from the drive into data/dmr_info/, git-ignored).

    python -m src.dmr_info parse      # -> data/dmr_info_parsed.csv (per patient: stays in data/)
    python -m src.dmr_info summary    # -> results/proxy3/info_summary.json (counts only)

Each note holds an ID, the average left and right breast temperature and a medical-history list
("Rekam medik"). They hold no dates. Per-patient content stays in data/; only counts and summary
statistics leave it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.utils import REPO_ROOT

INFO_DIR = REPO_ROOT / "data" / "dmr_info"
PARSED = REPO_ROOT / "data" / "dmr_info_parsed.csv"
CATEGORIES = {  # history category -> pattern (notes mix English and Indonesian)
    "mammography": r"mammogra",
    "biopsy": r"biops",
    "radiotherapy": r"radio",
    "chemotherapy": r"kemo|chemo",
    "plastic surgery or prosthesis": r"plastic|prosthe",
    "bleeding or breast fluid": r"pendarahan|fluid|cairan",
    "nipple changes": r"nipple",
    "breast pain": r"pain|nyeri",
    "wart sign": r"wart",
    "hormone replacement": r"hormone",
    "diabetes (own)": r"^diabetes$",
    "family history": r"family",
}
RULE_FLAGS = ["chemotherapy", "plastic surgery or prosthesis", "bleeding or breast fluid"]   # PLAN: Malignant-only


def _temp(lines: list[str], side: str) -> float | None:
    for line in lines:
        m = re.search(r"(\d+[.,]\d+)", line)
        if side in line.lower() and m:
            return float(m.group(1).replace(",", "."))
    return None


def parse() -> pd.DataFrame:
    rows = []
    for f in sorted(INFO_DIR.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(INFO_DIR).parts
        lines = [x.strip() for x in f.read_text(encoding="utf-8", errors="replace").replace("\r", "").split("\n")
                 if x.strip()]
        i = next((k for k, x in enumerate(lines) if x.lower().startswith("rekam")), None)
        rows.append({"cls": rel[0], "folder": rel[1] if len(rel) > 2 else "",
                     "id_field": next((re.sub(r"\D", "", x) for x in lines if x.upper().startswith("ID")), ""),
                     "t_left": _temp(lines, "left"), "t_right": _temp(lines, "right"),
                     "history": " | ".join(lines[i + 1:]) if i is not None else ""})
    d = pd.DataFrame(rows)
    d.to_csv(PARSED, index=False)
    print(f"{len(d)} notes -> {PARSED}")
    return d


def first_visit_sick(split_csv: Path) -> pd.DataFrame:
    """Sick patients' first-visit notes joined to their proxy label, with history categories as columns."""
    d = pd.read_csv(PARSED, dtype={"folder": str, "id_field": str}, keep_default_na=False)
    d = d[(d.cls == "Sick") & ~d.folder.str.contains("visit")].copy()
    d["patient_id"] = d.folder.astype(int)
    lab = pd.read_csv(split_csv).drop_duplicates("patient_id")[["patient_id", "label3"]]
    d = d.merge(lab, on="patient_id")
    d["dT"] = (d.t_left - d.t_right).abs()
    h = d.history.str.lower().str.split(r" \| ")
    for c, pat in CATEGORIES.items():
        d[c] = h.map(lambda items, pat=pat: any(re.search(pat, x) for x in items))
    return d


def summary(split_csv: Path) -> dict:
    allnotes = pd.read_csv(PARSED, dtype={"folder": str, "id_field": str}, keep_default_na=False)
    d = first_visit_sick(split_csv)
    y = d.label3 == "Malignant"
    flag = d[RULE_FLAGS].any(axis=1)
    rule = {f"{t:.2f}": float((((d.dT > t) | flag) == y).mean()) for t in np.arange(0.5, 3.01, 0.25)}
    flag_r = d[RULE_FLAGS + ["radiotherapy"]].any(axis=1)
    rule_r = {f"{t:.2f}": float((((d.dT > t) | flag_r) == y).mean()) for t in np.arange(0.5, 3.01, 0.25)}
    out = {
        "notes": {"files": len(allnotes), "healthy_files": int((allnotes.cls == "Healthy").sum()),
                  "healthy_files_identical": bool(allnotes[allnotes.cls == "Healthy"]
                                                  .duplicated(["t_left", "t_right", "history"], keep=False).all()),
                  "id_field_differs_from_folder": int((allnotes.id_field != allnotes.folder.str.extract(r"^(\d+)")[0])
                                                      .sum()),
                  "dates": "none"},
        "labelled_sick_patients": {"Benign": int((~y).sum()), "Malignant": int(y.sum())},
        "history_by_label": {c: {"Benign": int(d.loc[~y, c].sum()), "Malignant": int(d.loc[y, c].sum())}
                             for c in CATEGORIES},
        "note_dT": {"median_Benign": float(d.loc[~y, "dT"].median()), "median_Malignant": float(d.loc[y, "dT"].median()),
                    "auc_malignant": float(roc_auc_score(y, d.dT))},
        "rule_agreement_by_threshold": rule,
        "best_rule": max(rule.items(), key=lambda kv: kv[1]),
        "best_rule_with_radiotherapy": max(rule_r.items(), key=lambda kv: kv[1]),
        "history_flags_alone": float((flag == y).mean()),
        # the only figures the thesis cites (Borchartt et al. 2013), tried as left-right cut-offs
        "cited_cutoffs": {str(c): {"agreement": float(((d.dT > c) == y).mean()), "called_malignant": float((d.dT > c).mean())}
                          for c in (0.51, 0.85)},
        "temperature_alone_best": max(((f"{c:.2f}", float(((d.dT > c) == y).mean())) for c in np.unique(d.dT)),
                                      key=lambda kv: kv[1]),
        "majority_class": float(max(y.mean(), 1 - y.mean())),
    }
    path = REPO_ROOT / "results" / "proxy3" / "info_summary.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    from src.utils import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "summary"])
    args = ap.parse_args()
    if args.cmd == "parse":
        parse()
    else:
        cfg = load_config("proxy3")
        summary(REPO_ROOT / cfg["paths"]["splits_dir"] / f"{cfg['data']['split_version']}.csv")


if __name__ == "__main__":
    main()
