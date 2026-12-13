"""Label maps.

DMR, the source dataset, labels each patient only Healthy or Sick. Benign and
Malignant are PROXY LABELS that Hafiz assigned to Sick patients himself (from
left-right temperature asymmetry and medical history, without biopsy results).
They are not diagnoses. The rule is written down in docs/labelling_rule.md.
"""

# BC3 folder name -> 3-class label. Benign and Malignant are proxy labels.
LABEL3 = ["Healthy", "Benign", "Malignant"]
LABEL3_TO_IDX = {name: i for i, name in enumerate(LABEL3)}

# 2-class label: DMR's own labels. Benign + Malignant merge back into Sick.
LABEL2 = ["Healthy", "Sick"]
LABEL2_TO_IDX = {name: i for i, name in enumerate(LABEL2)}
LABEL3_TO_LABEL2 = {"Healthy": "Healthy", "Benign": "Sick", "Malignant": "Sick"}

PROXY_LABELS = {"Benign", "Malignant"}
