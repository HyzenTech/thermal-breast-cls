# How the Benign and Malignant labels were made

**Status: checked against the thesis (`refs/`, TA 2, read with pypdf) and the CENIM 2024 paper, and confirmed by Hafiz (December 2026: the rule is right; he no longer remembers the threshold or the history source). The cited reference itself is not on this computer.** `src/labels.py` points here.

## The rule

1. DMR labels each patient only **Healthy** or **Sick**. Healthy stays Healthy.
2. Hafiz assigned each Sick patient **Benign** or **Malignant** by hand, using:
   - **mainly** the mean left-right breast temperature difference, read from image histograms (thesis p. 27 and p. 33, Table 4.1; paper section II.A: "the temperature data remained the primary basis");
   - **as support** the medical history in DMR's records: mammography, biopsy, pain, wart sign, nipple changes, radiotherapy and family history may appear in either class; plastic surgery, breast fluid and chemotherapy only in Malignant (thesis Table 3.1, paper Table I). The paper says history was used "only as supplementary information ... where necessary"; Hafiz says it was used to make the split more convincing.
3. No medical expert was involved (paper section II.A). DMR has no biopsy result, so **Benign and Malignant are proxy labels, not diagnoses.** Every result that uses them says so.
4. **No threshold is written down**, in the thesis or the paper. The only figures given are from Borchartt et al. 2013 (thesis ref. [6], a survey in *Signal Processing* 93(10)): a mean temperature deviation of 0.51 °C between cancerous and benign tissue and 0.85 °C between cancerous and normal tissue (paper's wording). These describe tissue differences, not a left-right cut-off.
5. Known example from the thesis: Benign patient 202 has a 0.04 °C left-right difference.
6. From 2,014 Sick images this gave 1,400 Benign and 614 Malignant; 614 of each were kept for the 3-class balance of BC3.

## What the thesis's own examples show

Thesis Table 4.1 lists six Sick patients with left and right mean temperatures and their class.

- **No single threshold fits them.** Two Benign examples have larger left-right differences (1.41 and 1.87 °C) than two Malignant ones (1.30 and 1.49 °C). So the labels were not one cut-off on this difference, even in the thesis's own examples.
- **The temperatures are the notes' numbers.** Five of the six pairs are exactly the "Average temp Left/Right Breast" values in the patients' `Info.txt` notes (two with left and right swapped); only patient 202's 0.04 °C does not match its note. The "histogram mean" was in practice read from the notes.
- **One example disagrees with BC3:** patient 198 is Benign in the thesis table but Malignant in the BC3 labels used here. The data audit found this too (`docs/data_audit.md`, section 6).

## What the data shows about the rule (Phase 4)

Recomputed from the raw temperature grids (`python -m src.proxy lr`; details in `results/proxy3.md`):

- Malignant patients have a larger left-right difference than Benign ones (median of patient means 1.05 °C against 0.37 °C). On its own it separates the two with patient-level AUC 0.74. A model that scores well on Benign vs Malignant may therefore be re-deriving this part of the rule, not finding disease.
- The simple measure used here does not reproduce the thesis example: patient 202 comes out at 0.58 °C, not 0.04 °C. The thesis took its temperatures from the patients' notes (below), not from a pixel measure, so an exact match is not expected.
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


## The four open points, answered

1. **Is the rule right and complete?** Yes, as written above (Hafiz confirms; it matches the thesis and paper). It is incomplete in one way: the thesis gives no threshold and no tie-break.
2. **The threshold and how the difference was measured.** Not in the thesis or the paper. The difference is left mean minus right mean breast temperature, in practice the values in each patient's `Info.txt` note (see above). The cited Borchartt figures do not work as a cut-off: "Malignant if the notes' difference is above 0.51 °C" agrees with the labels for 56% of the 57 BC3 Sick patients, above 0.85 °C for 61%, against 54% for calling everyone Benign. The best possible cut-off, fitted to the labels, reaches 65% (2.22 °C). Reading the survey itself would need a download, so it has not been checked here.
3. **How temperature and history were combined.** The paper says temperature first, history as support. The data say the opposite: the three Malignant-only history entries alone agree with the labels for 75% of patients, more than any temperature cut-off (65%); both together reach at most 82%. So history weighed more than the write-up says, and about 1 patient in 5 was decided by judgement that neither records.
4. **Where the medical history came from.** The `Info.txt` notes: the thesis's history entries use the notes' own wording (for example "Kemoterapi", "Plastic Surgery", "Signal of wart"), its one worked history example matches that patient's note, and its temperatures are the notes' numbers. Hafiz does not remember; this is inferred from the match.

**What this means for the project:** the 2024 labels cannot be reproduced exactly from anything on record. They are part temperature asymmetry, part history, part judgement, and (via the patient numbers) part recording period. Results on them (`results/proxy3.md`) measure how well a model guesses that labelling. Healthy vs Sick on DMR's own labels stays the main result.
