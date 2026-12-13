# Thermal breast classifier: reproduce, audit, fix

A PyTorch rebuild and audit of my 2024 CNN-XGBoost breast thermal classifier (IEEE CENIM 2024) on the [BC3 dataset](https://www.kaggle.com/datasets/hyzentech/bc3dataset), drawn from DMR (Database for Mastology Research). **Main result: Healthy vs Sick, split by patient, with the recording-period shortcut mostly removed, reaches test macro-F1 0.79 ± 0.04 (the 2024 method, B0) and 0.73 ± 0.03 (fine-tuned ResNet50, B1) on 18 test patients; their confidence intervals overlap almost entirely.**

## Main result: Healthy vs Sick (DMR's own labels)

Split `v4_late` (patients numbered 150–300), redrawn temperature images, test scored once per run, mean ± sd over seeds 0, 1, 2. Test set: 12 Healthy and 6 Sick patients (351 images).

| model | val macro-F1 | test macro-F1 | test sensitivity (Sick) | test specificity | test AUC |
| --- | --- | --- | --- | --- | --- |
| Stats: logistic regression on 8 temperature numbers | 0.54 | 0.61 | 0.66 | 0.61 | 0.68 |
| **B0**: 2024 method (frozen ResNet50 + XGBoost) | 0.82 ± 0.02 | **0.79 ± 0.04** | 0.54 ± 0.07 | 0.99 ± 0.01 | 0.90 ± 0.04 |
| **B1**: ResNet50 fine-tuned | 0.80 ± 0.03 | 0.73 ± 0.03 | 0.62 ± 0.02 | 0.83 ± 0.03 | 0.77 ± 0.08 |
| B2: B1 features + XGBoost | 0.69 ± 0.10 | 0.61 ± 0.05 | 0.72 ± 0.06 | 0.58 ± 0.12 | 0.70 ± 0.08 |

Patient-level 95% bootstrap intervals for test macro-F1: B0 0.46–0.98, B1 0.46–0.94 (across seeds). With 18 test patients, no model is clearly better than another, and B0 misses about half of the Sick images, the wrong way round for screening. Details: [`results/binary_v4.md`](results/binary_v4.md).

**Second result** on the larger `v3_period` split (all patients, 24 test patients): B1 0.767 ± 0.066, B0 0.765 ± 0.057, B2 0.707 ± 0.040, stats 0.613 ([`results/binary_v3.md`](results/binary_v3.md)). The first patient split, `v2_patient`, gave B1 0.86, but that number is optimistic because of the recording-period shortcut below ([`results/binary.md`](results/binary.md)).

## What changed from the 2024 paper

In 2024 I published a three-class model (Normal, Benign, Malignant) with 85.63% validation accuracy. Rebuilding it, I checked the labels and the test score. The source dataset only labels patients Healthy or Sick; I created Benign and Malignant myself from temperature asymmetry and medical history, without biopsy results, so they are proxy labels. On the held-out test set the original model reached about 61–72%, well below validation, and the BC3 images let a model tell Healthy from Sick by colour palette alone. This repo therefore redraws every image from the raw temperatures, reports Healthy vs Sick split by patient as the main result, and keeps three classes as an experiment on proxy labels.

## What the audit found

- **Colour palette shortcut.** 572 of 614 Healthy BC3 PNGs use the jet palette and no Sick PNG does, so colour alone separates Healthy from Sick. Image size (724 × 543 only in Sick images) is a second, smaller clue. Fixed by redrawing every image from DMR's raw °C grids on one fixed 19–35 °C scale ([`docs/data_audit.md`](docs/data_audit.md)).
- **Split problems.** The original split puts patient 337 in both Training and Validation, holds 34 exact duplicate files, and has 10 test patients. Replaced by patient-level splits.
- **Recording-period shortcut.** In the 2024 subset, Healthy patients are mostly numbered 1–50 and Sick ones 138–389, and the recording setup (marker, framing) changed with the patient number. A model trained on it called late-numbered Healthy patients Sick far more often (3 of 5) than early ones (3 of 33; Fisher p = 0.021). Splits v3 (adds 55 later Healthy patients from DMR-IR) and v4 (patients 150–300 only) reduce it; it is reduced, not gone ([`results/period_check_v4.md`](results/period_check_v4.md)). The DMR notes carry no dates, so the patient number stands in for recording order.
- **Validation overstates.** In every phase, validation beats test: 2024 86% vs 61–72%; rebuild 84% vs 73%; 3-class proxy macro-F1 0.68 vs 0.50.

## Secondary results

| experiment | split | model | val | test |
| --- | --- | --- | --- | --- |
| Reproduction of 2024 (3 classes, accuracy) | original BC3 folders | ResNet50 + XGBoost | 83.8 ± 6.7% | 73.4 ± 11.7% |
| | | VGG16 + XGBoost | 63.9 ± 6.4% | 51.4 ± 10.5% |
| 3 classes on proxy labels (macro-F1) | `v3_period` | B1 | 0.68 ± 0.04 | 0.50 ± 0.14 |
| | | B2 | 0.70 ± 0.06 | 0.52 ± 0.12 |

- **Reproduction** ([`results/reproduce.md`](results/reproduce.md)): close to the thesis's 72.13% test. Healthy is nearly always right because of the palette; Benign vs Malignant swings with the seed (test macro-F1 0.87 for one seed, 0.56–0.57 for the others).
- **3 classes on proxy labels** ([`results/proxy3.md`](results/proxy3.md)): Benign vs Malignant is barely learned (patient-level AUC 0.33–0.87 by seed). The left-right temperature difference alone separates the test patients better (AUC 0.93) than any model.
- **Why the proxy labels can't be reproduced** ([`docs/labelling_rule.md`](docs/labelling_rule.md)): neither the thesis nor the paper gives a threshold. The temperatures and history came from DMR's per-patient notes, yet the best rule built from them matches the labels for at most 82–84% of patients. History entries alone match 75%, more than any temperature cut-off (65%), though the paper calls temperature primary.

## Data

- **BC3** (public on Kaggle): 1,842 PNGs, 614 per class, 95 patients. Benign and Malignant are proxy labels; merged back into Sick for the main result.
- **Raw temperatures**: DMR's 640 × 480 °C grids, from my external drive (not public) and, for 33 Healthy patients without `.txt` files, from [DMR-IR](https://huggingface.co/datasets/SemilleroCV/DMR-IR) on Hugging Face (pinned revision). DMR-IR states no licence: its files stay in the git-ignored `data/` and are never published.
- **Splits**: `v1_original` (BC3 folders, Phase 2 only), `v2_patient` (by patient, 70/15/15), `v3_period` (v2 + DMR-IR Healthy patients 150–250), `v4_late` (v3 patients 150–300). Every patient sits in one split; checks fail loudly (`tests/test_split.py`).
- **Known limit**: the Sick images are the 1,228 chosen in 2024 for the 3-class balance, not all 2,014 DMR Sick images.

## Method

- Images redrawn from raw °C on one fixed scale, one channel, 224 × 224, repeated to 3 channels, normalised on training images.
- B0: frozen ImageNet ResNet50, last block flattened (100,352 numbers), one augmented pass, XGBoost with the 2024 notebook's settings.
- B1: ImageNet ResNet50 fine-tuned (AdamW, cosine, mixed precision, class-weighted loss, early stopping on validation macro-F1).
- B2: B1's pooled features to XGBoost, tuned on validation only.
- Seeds 0, 1, 2; test opened once per run; macro-F1 headline; patient-level bootstrap intervals; every run logged to `results/runs.csv`.

## How to rerun

Python 3.10+ (used: 3.13), an NVIDIA GPU (used: RTX 4050, 6 GB).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
```

```bash
scripts/run_all.sh reports
```

```bash
scripts/run_all.sh models
```

```bash
scripts/run_all.sh prep
```

- `reports` rebuilds every `results/*.md` from `results/runs.csv` and the saved per-image predictions in about a minute; it needs `data/` and those predictions (git-ignored) in place (tested: it reproduces the committed reports exactly).
- `models` reruns every model (hours); new runs are appended to `runs.csv`, and the reports take the latest per model and seed. Each job runs alone under a 6 GB memory watchdog.
- `prep` rebuilds `data/` from scratch. It needs the Kaggle CLI, my external drive with DMR's raw files (path in `configs/base.yaml`) and internet for DMR-IR; its steps were run one by one in this order, never as one batch.
- `DRY_RUN=1 scripts/run_all.sh <stage>` lists the commands. `pytest` runs the unit tests (split, leakage, rendering, metrics).
- Not done: the Kaggle notebook from `PLAN.md` Phase 5. The redrawn images would have to be uploaded as a private Kaggle dataset first, and part of them come from DMR-IR, which has no licence.

## Limits

- Proxy labels: Benign and Malignant are not diagnoses.
- Small test sets: 18 test patients in v4, 24 in v3; intervals are wide.
- Recording period: reduced by v3/v4, not removed; patient number is only a stand-in for recording date.
- One source: DMR, one hospital and camera setup; no external test set.
- Sick subset: the 2024 selection, not all DMR Sick images.

## Next steps

- Choose the decision threshold on validation (B0 trades sensitivity for specificity at 0.5).
- Weight or crop images so the recording period cannot help (breast-region crop, patient-number reweighting).
- An external test set from another source, a Vision Transformer, speed tests on a small device.

## Before publishing this repo

- `git ls-files | grep -E '^(refs|data)/'` must print nothing (`refs/` holds the IEEE-copyrighted paper and the thesis).
- Kept out of git on purpose (git-ignored, on my computer only): `data/` (BC3, DMR raw files, DMR-IR files, the patients' `Info.txt` notes), model checkpoints, and the per-image and per-patient result tables (`results/predictions/`, `results/period_check/*/cv.csv`, `results/proxy3/lr.csv`). The reports in `results/*.md` are built from those tables, so `scripts/run_all.sh reports` needs them in place.
- The reports and `docs/data_audit.md` still name DMR patient numbers (as BC3's public file names do) and per-patient test predictions; DMR-IR states no licence, so check these before making the repo public.
- The GitHub repo is private; making it public is a separate decision.
