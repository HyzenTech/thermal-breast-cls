# How the Benign and Malignant labels were made

**Status: draft, written from `PLAN.md` (which summarises the 2024 thesis). Hafiz checks it against the thesis and fills in the open points below.** `src/labels.py` points here.

## The rule

1. DMR labels each patient only **Healthy** or **Sick**. Healthy stays Healthy.
2. Hafiz assigned each Sick patient **Benign** or **Malignant**, using:
   - the mean left-right breast temperature difference, read from image histograms;
   - medical history from DMR's records: mammography, biopsy, pain, nipple changes and others. Most of these appear in both classes; only plastic surgery, breast fluid and chemotherapy were marked Malignant only.
3. DMR has no biopsy result, so **Benign and Malignant are proxy labels, not diagnoses.** Every result that uses them says so.
4. Known example from the thesis: Benign patient 202 has a 0.04 °C left-right difference.
5. From 2,014 Sick images this gave 1,400 Benign and 614 Malignant; 614 of each were kept for the 3-class balance of BC3.

## What the data shows about the rule (Phase 4)

Recomputed from the raw temperature grids (`python -m src.proxy lr`; details in `results/proxy3.md`):

- Malignant patients have a larger left-right difference than Benign ones (median of patient means 1.05 °C against 0.37 °C). On its own it separates the two with patient-level AUC 0.74. A model that scores well on Benign vs Malignant may therefore be re-deriving this part of the rule, not finding disease.
- The simple measure used here does not reproduce the thesis example: patient 202 comes out at 0.58 °C, not 0.04 °C. The thesis definition (which pixels, which histogram statistic) is needed to recompute it properly.
- The labels also follow patient number (recording order) in part: patient number alone separates Malignant from Benign with AUC 0.67, and all 6 patients numbered above 350 are Malignant.

## Open points for Hafiz

1. Is the rule above right and complete?
2. The left-right threshold: what value split Benign from Malignant, and how exactly was the difference measured (whole breast region, histogram mean, absolute value)?
3. How the two parts were combined: did medical history override the temperature difference, or the other way round?
4. Which DMR records were used for the medical history: the `Info.txt` file in each patient folder on the drive (100 files, 95 patients, never read in this project), or DMR's website?
