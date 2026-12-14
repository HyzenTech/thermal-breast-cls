# Handoff

Short status for whoever picks this project up next (ChatGPT, Claude Duet, Claude Code or Codex). The README is the full write-up; this file says where the work stands. Hafiz decides what happens next on this project.

- **Last updated:** 2026-12-14, by Claude Duet
- **Shared status:** SOC-T002 in the Shared Operating Context tab of Hafiz's Second Brain sheet
- **Status:** finished. Hafiz decided on 2026-12-13 to stop after publishing the portfolio pages (the data is hard to get). Nothing is in progress.

## Goal

Reproduce Hafiz's IEEE CENIM 2024 breast thermal image study (ResNet50/VGG16 features + XGBoost, 3 classes), audit what in the data drove its score, and report a corrected, leakage-aware result. Main task: Healthy vs Sick on DMR's own labels, split by patient. Benign vs Malignant stays a side experiment, because those labels are proxy labels Hafiz made himself.

## Where it stands

- **Code:** branch `main` (the only branch). The latest commit at the time of writing is `374ee0b` (2026-12-13), before this file was added.
- **Published:** the repository is public. Portfolio pages are live on hyzentech.github.io under `/work/thermal-classifier-audit/` and `/writing/thermal-classifier-audit/` (site repo `HyzenTech/hyzentech.github.io`, `main` at `1e6c1cd`, deploy passed on 2026-12-14).
- **Private history:** older commits are kept in a separate private repository; Hafiz may delete it. Nothing there is needed to use this one.

## Results (from `results/runs.csv`, 3 seeds, mean ± sd)

| result | split | test accuracy | test macro-F1 |
| --- | --- | --- | --- |
| Main: 2024 method, frozen ResNet50 + XGBoost (B0) | v4, 18 test patients | 84.4 ± 2.3% | 0.79 ± 0.04 |
| Fine-tuned ResNet50 (B1) | v4 | 75.9 ± 2.5% | 0.73 ± 0.03 |
| Second result, B1 / B0 | v3, 24 test patients | | 0.767 / 0.765 |
| Side experiment: 3 classes on proxy labels (B1) | v3 | 60.8 ± 6.7% | 0.50 ± 0.14 |
| Reproduction of the 2024 method | original BC3 folders | 73.4 ± 11.7% | |

B0 and B1 are not clearly different on v4 (overlapping intervals, 18 test patients). B0 misses about half of the Sick images (sensitivity 0.54, specificity 0.99). Details are in the README and `results/*.md`.

## Decisions already made

- Main result is Healthy vs Sick on split v4 (patients recorded in the same period for both classes); v3 is reported as a second result.
- Every image is redrawn from raw temperatures on one fixed grey scale, so palette and image size can't give the class away.
- Splits are by patient; tests fail if a patient appears in more than one split.
- No new models or datasets were added (MedSigLIP, an external test set and others were discussed and set aside). Hafiz asked to keep to "reproduce, audit, fix".
- The labelling rule for Benign and Malignant is documented and confirmed by Hafiz in `docs/labelling_rule.md`; no threshold exists on record.

## How to reproduce

See the README's Reproduce section. In short: `pip install -r requirements.lock.txt`, then `scripts/run_all.sh prep`, `models`, `reports`. `prep` needs the Kaggle CLI, DMR's raw temperature files (path set in a git-ignored `configs/local.yaml`) and internet access for DMR-IR. `pytest` runs the unit tests. `DRY_RUN=1 scripts/run_all.sh <stage>` lists the commands without running them.

## Not done or not verified

- The full `prep` stage was run step by step, never as one batch, and has not been rerun end to end.
- No Kaggle notebook version of the pipeline was made.
- The survey cited for the labelling thresholds (Borchartt et al. 2013) was not read.
- Raw data, per-patient tables, predictions and weights stay on Hafiz's laptop and are git-ignored.

## Next steps, if Hafiz reopens it

1. Choose the decision threshold on validation, to trade some specificity for sensitivity.
2. Crop to the breast region or reweight patients, so the recording setup can't help the model.
3. Test on thermal images from another source.

## Rules for anyone pushing here

The repository is public. Never commit `data/`, the thesis or other PDFs, model weights, keys, per-patient tables or predictions, email addresses or local drive paths. Update this file and SOC-T002 after any work session.
