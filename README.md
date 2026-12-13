# Breast thermal image classification: reproduce, audit, fix

A PyTorch rebuild and audit of my IEEE CENIM 2024 study, which used CNN features and XGBoost to classify breast thermal images. It is an experimental study, not a clinically validated diagnostic tool.

**In short:** the 2024 score was inflated by shortcuts in the data, and two of its three classes were labels I had made myself. With the shortcuts reduced and only the dataset's own labels (Healthy vs Sick), the best model reaches **84% test accuracy (macro-F1 0.79)** on patients it has never seen. That number is more honest but still uncertain: the test set holds only 18 patients.

## What is this?

In 2024 I classified breast thermal images from DMR (Database for Mastology Research) into three classes: Normal, Benign and Malignant. ResNet50 and VGG16 extracted features, and XGBoost classified them. The paper reported 85.63% validation accuracy and no test accuracy.

This repository goes back to that study with three questions. Can I reproduce it? What in the data could have produced that score? And what remains once those problems are fixed?

## 2024 result vs this rebuild

| | task | split | validation | test |
| --- | --- | --- | --- | --- |
| CENIM 2024 paper | 3 classes | original BC3 folders | 85.63% * | not reported |
| 2024 notebook, saved run | 3 classes | original BC3 folders | 86.2% | 61.2% |
| 2024 thesis | 3 classes | original BC3 folders | not reported | 72.13% |
| My rebuild of the 2024 method | 3 classes | original BC3 folders | 83.8 ± 6.7% | 73.4 ± 11.7% |
| **Corrected: 2024 method (B0)** | **Healthy vs Sick** | **by patient, shortcuts reduced (v4)** | **84.1 ± 2.7%** | **84.4 ± 2.3%** |
| Corrected: fine-tuned ResNet50 (B1) | Healthy vs Sick | by patient, shortcuts reduced (v4) | 82.5 ± 3.2% | 75.9 ± 2.5% |
| Corrected: 3 classes, fine-tuned ResNet50 | 3 classes (proxy labels) | by patient (v3) | 75.6 ± 4.8% | 60.8 ± 6.7% |

Accuracy, mean ± standard deviation over 3 seeds; the rebuild and corrected rows come from `results/runs.csv`. \* The paper's body reports 85.63%, and its abstract reports 73.17%. Accuracy is shown here only so the rows can be compared with 2024. Below, the main metric is macro-F1, which weights each class equally.

The corrected accuracy looks as high as the 2024 one, but it answers a different question: two classes on DMR's own labels, every test patient unseen, and the main shortcuts removed. The 3-class row shows the original question under the same clean pipeline: test accuracy drops to about 61%.

## The problem

A validation score says little if the data lets a model take shortcuts. Rebuilding the study, I found five problems:

1. **Benign and Malignant are proxy labels.** DMR labels patients only Healthy or Sick and gives no biopsy results. In 2024 I split the Sick patients into Benign and Malignant myself, mainly from the left-right breast temperature difference plus medical history, without a medical expert. No written threshold exists, and the best rule I can rebuild from the patients' records matches my old labels for only about 82% of patients ([`docs/labelling_rule.md`](docs/labelling_rule.md)).
2. **The colour palette gave the answer away.** In the BC3 images, 572 of 614 Healthy images use the "jet" colour map and no Sick image does, so colour alone separates Healthy from Sick. Image size was a second, smaller clue (724 × 543 only in Sick images).
3. **The original split leaked.** One patient sat in both training and validation, 34 files were exact duplicates, and the test set had only 10 patients.
4. **Recording period was a second shortcut.** In this subset, Healthy patients are mostly numbered 1–50 and Sick patients 138–389, and DMR's recording setup (marker, framing) changed over time. A model learned part of that: it called later Healthy patients Sick far more often (3 of 5) than early ones (3 of 33; one-sided Fisher p = 0.021). Patient number is my stand-in for recording date, since the data has no dates.
5. **Validation overstated the result every time.** 2024: 86% validation, 61–72% test. My rebuild: 84% vs 73%. Three classes on the clean pipeline: macro-F1 0.68 vs 0.50.

Full details: [`docs/data_audit.md`](docs/data_audit.md) and [`results/period_check.md`](results/period_check.md).

## Approach

- **I redrew every image from raw temperatures.** DMR provides each thermal image as a 640 × 480 grid of °C values. I redrew all images from these grids on one fixed 19–35 °C grey scale, so the palette and image size can no longer give the class away.
- **I used DMR's own labels.** The main task is Healthy vs Sick. Benign/Malignant stays only as a clearly labelled side experiment.
- **I split by patient.** Every patient's images are in exactly one of training, validation or test, and automatic checks fail if that is ever broken.
- **I reduced the recording-period shortcut.** Split v3 adds 55 Healthy patients recorded in the same period as the Sick ones (from DMR-IR, a public copy of DMR's temperature grids). Split v4 keeps only patients numbered 150–300, where both classes were recorded.
- **I compared three models on the same split:**
  - **B0**, the 2024 method: frozen ImageNet ResNet50, last convolutional block flattened to 100,352 features, one augmented pass, XGBoost with the 2024 settings.
  - **B1**: ResNet50 fine-tuned end to end (AdamW, cosine schedule, mixed precision, class-weighted loss, mild augmentation, early stopping on validation macro-F1).
  - **B2**: B1's 2,048 pooled features fed to XGBoost, tuned on validation only.

  A logistic regression on 8 overall temperature statistics serves as a floor.
- **Evaluation:** seeds 0, 1 and 2; the test set is scored once per run; macro-F1 with patient-level 95% bootstrap intervals; validation is always shown next to test. Every run is logged to `results/runs.csv`.

## Data

- **BC3** ([Kaggle](https://www.kaggle.com/datasets/hyzentech/bc3dataset)): the 2024 dataset, 1,842 images from 95 DMR patients, 614 per class.
- **DMR raw temperature grids**: the original per-image °C files. For 33 Healthy patients without these files, and for the 55 patients added in v3, I used [DMR-IR](https://huggingface.co/datasets/SemilleroCV/DMR-IR) on Hugging Face at a pinned revision.
- This repository contains no images, temperature files, patient records or per-image predictions. DMR-IR states no licence, so none of its files are redistributed here; `prep` fetches them.
- Known limit: the Sick images are the 1,228 selected in 2024 for the 3-class balance, not all 2,014 Sick images in DMR.

## Results

### Main result: Healthy vs Sick

Split v4 (patients 150–300). Test set: 12 Healthy and 6 Sick patients, 351 images. Macro-F1, mean ± sd over 3 seeds.

| model | validation macro-F1 | test macro-F1 | test sensitivity (Sick) | test specificity | test AUC |
| --- | --- | --- | --- | --- | --- |
| Floor: 8 temperature statistics + logistic regression | 0.54 | 0.61 | 0.66 | 0.61 | 0.68 |
| **B0**: 2024 method (frozen ResNet50 + XGBoost) | 0.82 ± 0.02 | **0.79 ± 0.04** | 0.54 ± 0.07 | 0.99 ± 0.01 | 0.90 ± 0.04 |
| **B1**: ResNet50, fine-tuned | 0.80 ± 0.03 | 0.73 ± 0.03 | 0.62 ± 0.02 | 0.83 ± 0.03 | 0.77 ± 0.08 |
| B2: B1's features + XGBoost | 0.69 ± 0.10 | 0.61 ± 0.05 | 0.72 ± 0.06 | 0.58 ± 0.12 | 0.70 ± 0.08 |

- **B0 and B1 are not clearly different.** Their patient-level 95% intervals overlap almost entirely (B0 0.46–0.98, B1 0.46–0.94 across seeds). With 18 test patients, one patient more or less moves the score a lot.
- **B0 is cautious in the wrong direction.** It almost never calls a Healthy patient Sick (specificity 0.99), but it misses about half of the Sick images (sensitivity 0.54). Screening needs the opposite trade-off.
- **B0 and B1 beat the temperature-statistics floor** (macro-F1 0.61), so they use more than overall body temperature. B2 does not.

**Second result, larger split v3** (all patients, 24 in test): B1 0.767 ± 0.066, B0 0.765 ± 0.057, B2 0.707 ± 0.040, floor 0.613. On my first patient split (v2), B1 reached 0.86, but that number still benefits from the recording-period shortcut.

Per-model details: [`results/binary_v4.md`](results/binary_v4.md), [`results/binary_v3.md`](results/binary_v3.md), [`results/binary.md`](results/binary.md).

### Side experiment: three classes on proxy labels

The same pipeline with a 3-class head, on split v3 (5 Benign and 3 Malignant test patients):

| model | validation macro-F1 | test macro-F1 |
| --- | --- | --- |
| B1 | 0.68 ± 0.04 | 0.50 ± 0.14 |
| B2 | 0.70 ± 0.06 | 0.52 ± 0.12 |

The models recognise Healthy reasonably well but not Benign vs Malignant. Benign vs Malignant patient-level AUC ranges from 0.33 to 0.87 depending on the seed. The left-right temperature difference alone, which my labelling rule was based on, separates the same test patients better (AUC 0.93). The models are guessing a labelling rule, not finding disease. Details: [`results/proxy3.md`](results/proxy3.md).

### Reproduction of the 2024 method

On the original BC3 folders my rebuild reaches 73.4% test accuracy, close to the thesis's 72.13%. Healthy is almost always right because of the palette, while Benign vs Malignant swings strongly between seeds. Details: [`results/reproduce.md`](results/reproduce.md).

## Limitations

- Benign and Malignant are proxy labels, not diagnoses.
- Test sets are small (18 patients in v4, 24 in v3), so intervals are wide.
- The recording-period shortcut is reduced, not removed, and patient number only stands in for recording date.
- All data come from one source (DMR), with one hospital and one camera setup. There is no external test set.
- None of this establishes clinical sensitivity or a screening tool.

## What I learned

- A validation score is only as good as the split and the labels behind it. Checking the data found more than tuning the model would have.
- A shortcut can hide in how and when data was collected, not only in the images themselves.
- Reporting test results, seeds and intervals next to validation is part of the result, not an extra.

## What's next

- Choose the decision threshold on validation, to trade some specificity for sensitivity.
- Crop to the breast region, or reweight patients, so the recording setup cannot help the model.
- Test on thermal images from another source.

## Reproduce

Requirements: Python 3.10+ and an NVIDIA GPU. I used Python 3.13 and an RTX 4050 with 6 GB.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.lock.txt
```

```bash
scripts/run_all.sh prep
```

```bash
scripts/run_all.sh models
```

```bash
scripts/run_all.sh reports
```

- **`prep`** builds `data/`: it downloads BC3, runs the audit, matches every image to its raw temperature file, redraws the images and builds the splits. It needs the Kaggle CLI, DMR's raw `.txt` files (set `paths: raw_root:` in a git-ignored `configs/local.yaml`), and internet access for DMR-IR.
- **`models`** trains every model, which takes several hours on a 6 GB GPU. Each job runs alone under a 6 GB memory limit.
- **`reports`** rebuilds every `results/*.md` file from `results/runs.csv` and the per-image predictions that `models` saves (kept out of git).
- **Checks:** `DRY_RUN=1 scripts/run_all.sh <stage>` lists the commands without running them; `pytest` runs the unit tests for splits, leakage checks, rendering and metrics.

## Repository layout

```
configs/    one YAML per experiment, over base.yaml
src/        audit, raw-file matching, rendering, splits, models, training, reports
scripts/    run_all.sh and a memory watchdog
tests/      pytest: splits, leakage, rendering, metrics
docs/       data audit and the proxy-labelling rule
results/    reports (*.md), run log (runs.csv), aggregate summaries
```

## Publication

M. Hafiz, K. Saddami, E. Harnelly and R. Roslidar, "Breast Thermal Images Classification into Three Classes using Statistical Approach and CNN-XGBoost," IEEE CENIM 2024. [IEEE Xplore](https://ieeexplore.ieee.org/document/10882662)

Data: L. F. Silva et al., "A new database for breast research with infrared image," *Journal of Medical Imaging and Health Informatics*, 4(1), 2014 (DMR).
