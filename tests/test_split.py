from pathlib import Path

import pandas as pd
import pytest

from src.split import (
    LeakageError,
    check_no_hash_crosses_splits,
    check_no_patient_crosses_splits,
    check_one_label_per_patient,
    check_split,
)

MANIFEST = Path(__file__).resolve().parent.parent / "data" / "manifest.csv"


def _frame(rows):
    return pd.DataFrame(rows, columns=["path", "split", "label3", "patient_id", "sha256"])


CLEAN = _frame(
    [
        ("a1", "Training", "Healthy", 1, "h1"),
        ("a2", "Training", "Healthy", 1, "h2"),
        ("b1", "Validation", "Benign", 2, "h3"),
        ("c1", "Testing", "Malignant", 3, "h4"),
    ]
)


def test_clean_split_passes():
    check_split(CLEAN)


def test_patient_in_two_splits_fails():
    df = pd.concat([CLEAN, _frame([("a3", "Testing", "Healthy", 1, "h5")])])
    with pytest.raises(LeakageError, match="Patients in more than one split"):
        check_no_patient_crosses_splits(df)


def test_same_file_in_two_splits_fails():
    df = pd.concat([CLEAN, _frame([("x", "Testing", "Malignant", 3, "h1")])])
    with pytest.raises(LeakageError, match="identical files"):
        check_no_hash_crosses_splits(df)


def test_patient_with_two_labels_fails():
    df = pd.concat([CLEAN, _frame([("b2", "Validation", "Malignant", 2, "h6")])])
    with pytest.raises(LeakageError, match="more than one label3"):
        check_one_label_per_patient(df)


@pytest.mark.skipif(not MANIFEST.exists(), reason="data/manifest.csv not built")
@pytest.mark.xfail(
    strict=True,
    raises=LeakageError,
    reason="v1_original (BC3 folders) is known to leak: patient 337 has 60 Training "
    "and 2 Validation images. See docs/data_audit.md. strict=True: if this ever "
    "passes, the data changed and the audit must be rerun.",
)
def test_v1_original_split_is_clean():
    check_split(pd.read_csv(MANIFEST, keep_default_na=False))


def _toy_manifest():
    rows = []
    for pid, label in [(p, "Healthy") for p in range(1, 15)] + [(p, "Benign") for p in range(100, 114)] \
            + [(p, "Malignant") for p in range(200, 214)]:
        for i in range(1, 6):
            rows.append({"path": f"{label}/{pid}({i}).png", "patient_id": pid, "label3": label,
                         "label2": "Healthy" if label == "Healthy" else "Sick",
                         "sha256": f"{pid}-{i}", "name_tag": "", "image_index": i})
    # an exact copy, as with 138(1) = 138(21)
    rows.append({**rows[0], "path": "Healthy/1(21).png", "image_index": 21})
    return pd.DataFrame(rows)


def test_drop_exact_duplicates_keeps_lowest_number():
    from src.split import drop_exact_duplicates
    kept, dropped = drop_exact_duplicates(_toy_manifest())
    assert dropped.path.tolist() == ["Healthy/1(21).png"]
    assert kept.sha256.is_unique


def test_v2_split_is_clean_and_by_patient():
    from src.split import make_v2_patient_split
    v2 = make_v2_patient_split(_toy_manifest())
    check_split(v2)  # raises on leakage
    assert set(v2.split) == {"Training", "Validation", "Testing"}
    assert v2.groupby("patient_id").split.nunique().max() == 1
    assert set(v2.label3[v2.split == "Testing"]) == {"Healthy", "Benign", "Malignant"}


V2 = MANIFEST.parent / "splits" / "v2_patient.csv"


@pytest.mark.skipif(not V2.exists(), reason="data/splits/v2_patient.csv not built")
def test_v2_patient_split_on_disk_is_clean():
    check_split(pd.read_csv(V2, keep_default_na=False))


@pytest.mark.skipif(not (V2.exists() and MANIFEST.exists()), reason="v2 split or manifest not built")
def test_v2_has_no_excluded_or_fallback_images():
    from src.split import EXCLUDED
    v2 = pd.read_csv(V2, keep_default_na=False)
    assert not v2.path.isin(EXCLUDED).any()
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    if "source" in m.columns:
        sources = set(m[m.path.isin(v2.path)].source)
        assert "fallback" not in sources, "a v2 image has no raw grid"


def test_exclusion_is_applied_after_the_split(monkeypatch):
    import src.split as split
    rows = [{"path": f"p{p}_{i}.png", "patient_id": p, "label3": lab, "label2": lab, "sha256": f"{p}-{i}",
             "name_tag": "", "image_index": i}
            for p, lab in [(k, ["Healthy", "Benign", "Malignant"][k % 3]) for k in range(30)] for i in range(3)]
    df = pd.DataFrame(rows)
    before = split.make_v2_patient_split(df).set_index("path").split
    monkeypatch.setattr(split, "EXCLUDED", {"p4_1.png": "test"})
    after = split.make_v2_patient_split(df).set_index("path").split
    assert "p4_1.png" not in after.index
    assert after.equals(before.drop("p4_1.png"))          # nobody else moved
