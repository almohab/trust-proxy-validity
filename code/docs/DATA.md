# Data: sources, licences, identifiers and splits (verified 14 December 2026)

No dataset file is included in this package. Each notebook downloads the data from the official source,
checks it, and stores the prepared arrays only in your **private** Kaggle datasets.

## Access and licence checklist

| Dataset | Source and version (pinned) | Integrity check in code | Licence (as stated by the source) | Size | Identifiers | Role |
| --- | --- | --- | --- | --- | --- | --- |
| HAM10000 + lesion masks | Harvard Dataverse doi:10.7910/DVN/DBW86T; files 3172585, 3172584, 4338392, 3838943 | MD5 of every file; 10,015 images; >= 9,000 masks | CC BY-NC 4.0 | 10,015 images | `lesion_id`; **no patient ID** | Source (training, ID test): Vienna and Queensland |
| BCN20000 | ISIC Archive API v2, collection 249 | all listed images downloaded; dermoscopic only | CC BY-NC per image (licence recorded per image in `prep_report.json`); cite ISIC IDs and "Hospital Clinic de Barcelona" | 18,946 images, 5,440 lesions (ISIC listing) | `lesion_id`; **no patient ID** | External, primary dermoscopy site |
| PAD-UFES-20 | Mendeley Data doi:10.17632/zr7vgbcyr2.1 (version 1) | SHA-256 of every file; >= 2,000 images matched to metadata | CC BY 4.0 | 2,298 images, 1,641 lesions, 1,373 patients (data paper) | `patient_id`, `lesion_id` | External, secondary site (P2) |
| Camelyon17-WILDS | Hugging Face `wltjr1007/Camelyon17-WILDS` at revision d784d534 (mirror of WILDS v1.0) | official WILDS split sizes 302,436 / 68,464 / 85,054 | conflicting statements (below); handled as CC BY-NC-ND 4.0 | 455,954 patches | patient, slide, hospital | Source: hospitals 0, 3, 4; external: hospitals 1, 2 |

All four are public, de-identified research datasets released with their own ethics approvals; this study
collects no new human data.

## Licence policy (approved decision P4)

- **Camelyon17.** The CAMELYON17 challenge Data page states CC0, its Download page states CC BY-NC-ND 4.0,
  the WILDS dataset page states CC0 (public domain), and the Hugging Face mirror lists "other". Until the
  organisers resolve this, the study follows the most restrictive statement: non-commercial research use,
  attribution to the CAMELYON17 organisers and WILDS, no redistribution of the prepared patches (Kaggle
  datasets stay private; the released code downloads the data itself), and no patch images in any figure.
  Suggested step for you (optional): e-mail the CAMELYON17 organisers to ask which licence applies.
- **HAM10000, BCN20000 (non-commercial).** Used for non-commercial research only; attributed as required;
  not redistributed; no images in figures.
- **PAD-UFES-20 (CC BY 4.0).** Attributed; not redistributed (no need to, the code downloads it).
- **Figures.** No figure shows any dataset image, patch or mask (`src/tpv/analysis/figures.py` draws only
  numbers), so the article licence chosen at Array (CC BY or CC BY-NC) is not constrained by the data licences.
- **Notebook 01** shows near-duplicate image pairs for quality control inside your private Kaggle session:
  keep that notebook private.

## PAD-UFES-20: provenance and description (P2)

The images were taken with smartphones through a study app during appointments of the Dermatological
and Surgical Assistance Program (PAD) of the Federal University of Espírito Santo, a free outreach programme
in 11 countryside cities of Espírito Santo state, Brazil, in 2018-2019. They are **clinical photographs, not
dermoscopy**, and the dataset is **not from a single hospital**. In the manuscript it is described as
"a smartphone clinical-image dataset from a university dermatology outreach programme in Brazil".
All BCC, SCC and melanoma diagnoses are biopsy-proven; about 58% of all lesions are.

- Primary dermoscopy estimate: BCN20000 only. PAD-UFES-20 is reported separately and pooled with
  BCN20000 only in sensitivity analysis S3b.
- File matching: metadata `img_id` is matched to image files by file stem, so values with or without
  ".png" both work; unmatched rows are counted and reported; fewer than 2,000 matches stop the run.
- Identifiers: clustering for the bootstrap uses `patient_id`. The ISIC listing of PAD-UFES-20 counts
  1,891 lesions against 1,641 in the data paper, so lesion numbers are made patient-specific
  (`patient_lesion`) and only reported; `prep_report.json` lists images per patient, lesion ids shared by
  several patients, and missing images.
- Overlap with the training data: PAD-UFES-20 (Brazil, smartphone) and HAM10000 (Austria and Australia,
  dermoscopy) come from different institutions and countries; every external image is also screened against
  all source images by perceptual hash with correlation confirmation, and duplicates are removed without
  looking at labels.

## Identifiers, leakage and splits

- **HAM10000.** Labels mapped (`configs/label_mapping.yaml`); actinic keratosis excluded. Near-duplicate
  images across lesions (pHash <= 6 bits, confirmed by thumbnail correlation >= 0.95) merge lesion groups.
  Groups are split 70/10/20 into train / validation / ID test, stratified by label; the code asserts that no
  group crosses splits and reports lesions, images per lesion and missing metadata. **Limitation:** HAM10000
  has no patient identifier, so two different lesions of one patient can fall in different splits. This can
  only make the ID test slightly easier (an in-distribution leak); it cannot leak into any external site.
  It is stated as a limitation.
- **Camelyon17.** ID test = whole patients drawn at random per source hospital until >= 20% of that
  hospital's patches and both classes are covered. Validation = held-out slides of the remaining patients
  (used only for early stopping, temperature scaling and the threshold). The code asserts: no patient in
  two splits of the source; no patient or slide in two hospitals; no source patient in an external hospital.
- **External sites.** Never used for any choice. Duplicates of source images removed label-blind.
  Camelyon external patches sampled per slide, label-blind. Labels encrypted on download.
- **Hospital separation.** Every source-external pair comes from different institutions: Vienna /
  Queensland -> Barcelona; Vienna / Queensland -> PAD-UFES outreach programme (Brazil); three Dutch
  hospitals -> two other Dutch hospitals.

## Tasks and label compatibility

| Task | HAM10000 | BCN20000 | PAD-UFES-20 |
| --- | --- | --- | --- |
| Primary: malignant (1) | mel, bcc | diagnosis_1 = Malignant | MEL, BCC, SCC |
| Primary: benign (0) | nv, bkl, df, vasc | diagnosis_1 = Benign | NEV, SEK |
| Excluded | akiec | Indeterminate; diagnosis_3 containing "Actinic keratosis" | ACK |
| Secondary: melanoma vs nevus | mel vs nv | diagnosis_3 contains Melanoma vs Nevus | MEL vs NEV |
| P6 subset (secondary) | - | diagnosis_confirm_type = histopathology | biopsed = True |

Known asymmetry (limitation): HAM10000 has no squamous cell carcinoma class, BCN20000 and PAD-UFES-20
include it among malignant lesions. The melanoma-vs-nevus task avoids it.

## Histopathology-confirmed subset (approved decision P6, secondary)

- Eligibility: BCN20000 `diagnosis_confirm_type` equal to "histopathology" (case-insensitive); PAD-UFES-20
  `biopsed` true. These fields are sealed with the labels, so nobody sees them before unsealing.
- A site is analysed only with >= 30 eligible positive and >= 30 eligible negative images; otherwise it is
  reported as not estimable.
- Reported per site: eligible images, positives, negatives, patient or lesion clusters, and images excluded
  because the diagnosis was not confirmed.
- Limitation (verification bias): cancers are almost always biopsied, benign lesions only when suspicious,
  so confirmed benign lesions are few and atypical. From the PAD-UFES-20 data paper, about a quarter of
  nevi and few seborrhoeic keratoses were biopsied.
- The full pre-specified analysis is repeated on the subset and shown beside the primary estimates;
  it never changes the primary design or H2.
