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

## What the patients' notes show (`Info.txt`)

Hafiz copied the `Info.txt` note from each patient folder into `data/dmr_info/` (git-ignored; per-patient content stays there, `python -m src.dmr_info`). Counts only:

- 100 notes: 97 Sick (some for later visits), 3 Healthy. The 3 Healthy notes are identical copies of one note for another patient, so they carry nothing. In 5 notes the ID line differs from the folder (including those 3).
- Each note gives an average left and right breast temperature and a medical-history list. **No dates**, so recording order still rests on the patient number.
- History by proxy label, first-visit notes of the 57 Sick patients in BC3 (31 Benign, 26 Malignant), patients with each entry:

| entry | Benign | Malignant |
| --- | --- | --- |
| mammography | 24 | 21 |
| biopsy | 20 | 21 |
| nipple changes | 6 | 12 |
| radiotherapy | 2 | 9 |
| plastic surgery or prosthesis | 1 | 8 |
| chemotherapy | 0 | 5 |
| bleeding or breast fluid | 0 | 1 |
| breast pain | 3 | 0 |
| family history | 8 | 4 |

- The rule's "Malignant only" entries hold mostly: chemotherapy and bleeding only in Malignant patients; plastic surgery or prosthesis in one Benign patient too. Radiotherapy, not on the list, leans strongly Malignant as well.
- The notes' left-right temperature difference separates the labels less well than the one recomputed from the raw grids (AUC 0.68 against 0.74; medians 1.19 °C Benign, 1.49 °C Malignant), and the two measures agree only loosely (rank correlation 0.37). The notes do not give the thesis example's 0.04 °C either.
- **Reconstructing the rule:** "Malignant if the notes' temperature difference is above a threshold, or chemotherapy, plastic surgery/prosthesis or bleeding is listed" agrees with the labels for at most 82% of patients (best threshold 2.25 °C), 84% with radiotherapy added (3.00 °C). The history entries alone, without temperature, agree for 75%. The thresholds are fitted here, so these are upper bounds: part of the labelling is not in the notes.

## Open points for Hafiz

1. Is the rule above right and complete?
2. The left-right threshold: what value split Benign from Malignant, and how exactly was the difference measured (whole breast region, histogram mean, absolute value)?
3. How the two parts were combined: did medical history override the temperature difference, or the other way round?
4. Were the `Info.txt` notes (now read, see above) what the medical history came from? If so, what else decided the patients the notes and temperature cannot explain (about 1 in 5)?
