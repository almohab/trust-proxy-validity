# Change log

No version of this package has been run on real data. All test results come from synthetic data.

## v1.2 (14 December 2026): approved decisions P1-P6 implemented

Protocol version 1.2.0 (`configs/study.yaml`). Approved by the investigator on 14 Dec 2026: P1-P6.

### P1: TRAX aligned with the authors' reference code
- Primary TRAX: true-label target; Grad-CAM for stability and faithfulness; 10% deletion filled with the
  mean colour (zero in normalised space); full-resolution comparison; IG 32 steps, Gauss-Legendre,
  mean-colour baseline, map = sum of |attribution|; run-level weighted geometric mean; per-image clipping;
  perturbations in normalised space with the reference formula (`src/tpv/xai/trax.py`, `attributions.py`).
- Secondary scores: `trax_refexact_screening` (S16, reference pixel-level handling) and
  `trax_v1style_screening` (S14, v1 settings); multiverse widened to 72 specifications.
- `docs/TRAX_COMPARISON.md`; tests against reference formulas and Captum.
- Correction: the v1.1 audit document wrongly said pixel-space perturbations had the reference magnitudes.

### P2: PAD-UFES-20 as an independent, secondary external dataset
- Analysis plan: primary sites (dermoscopy: BCN20000; histopathology: centres 1, 2); PAD-UFES-20 reported
  separately; pooled with BCN20000 only in S3b (`stats.py: _pool`).
- PAD-UFES-20 loading moved to `load_pad_tables` (stem matching, identifier report, patient-specific lesion
  ids); unit test. Provenance described as an outreach programme, not a hospital (`docs/DATA.md`).

### P3: private timestamp and freeze
- `scripts/timestamp_freeze.py` rewritten (pure Python, `rfc3161ng`; works on Windows/macOS; verifies the token).
- Unseal gate verifies the token's message imprint and signature against `FREEZE_DIGEST.txt`; logs the time.
- Freeze stores a byte-reproducible `code_snapshot.zip`; the gate checks it against the frozen hashes.
- Unsealing designed to run on the investigator's computer (`--private-key`, passphrase prompt); the Kaggle
  Secrets route is kept only as an alternative.

### P4: conservative licensing
- Camelyon17 handled as CC BY-NC-ND 4.0; no images in figures (stated in `figures.py`); licence checklist
  in `docs/DATA.md`.

### P5: wider corruption sensitivity analysis
- New families: illumination (dermoscopy vignetting; histopathology gradient), white balance (dermoscopy);
  pre-specified severities; widened non-augmentation set; per-family proxies; Holm within P5
  (`corruptions.py`, `run.py`, `stats.py: corruption_sensitivity`, `docs/CORRUPTIONS.md`).

### P6: histopathology-confirmed external lesions (secondary)
- New task `primary_histoconfirmed` (BCN20000 `diagnosis_confirm_type`; PAD-UFES-20 `biopsed`), minimum 30
  per class per site, counts logged, full analysis repeated in `results/secondary_histoconfirmed/`.

### Other corrections found while making v1.2
- `target_class: true` would have been read by YAML as a boolean and silently explained the predicted class;
  value renamed `true_label`, code accepts both, test added (caught before release).
- Code hash judged the absolute path, so a package inside a folder such as `~/.local` would hash no files;
  fixed (relative path).
- The commitment file was only hashed, never verified; now verified (P3).
- Analysis plan text gave the within-configuration df as n - k - 1; the code's n - k - 2 is correct; text fixed.
- Notebook 00 could run without the prepared data; now requires them.
- Notebook 03 extended: longer ResNet-18 pilot runs (convergence), checkpoint reload, label-free prediction
  files, repeat run with test and proxy differences.
- Forest plot would have shown BCN20000 twice under the primary-site rule; fixed.
- Guide: incorrect statement that finished downloads are skipped in a new Kaggle session; corrected.
- Versions bumped to 1.2.0; `requirements-local.txt` (pinned) added; `rfc3161ng` added to requirements.

## v1.1 (14 December 2026): audit of v1.0
22 defects corrected (`docs/AUDIT_REPORT.md`, part 2), including the Camelyon ID-test selection, PAD-UFES-20
file matching, top-k ties, pilot runs entering the study, sensitivity analyses on the full design, the 12-hour
time guard and the public-URL requirement.

## v1.0 (Stage 6 package)
First complete package: data preparation, training, proxies, freeze/unseal, statistics, figures, notebooks,
synthetic test.

## 1.3.0 (14 Dec 2026)

Protocol deviation D1 (docs/DEVIATIONS.md), approved by the investigator before any full-protocol run:
design `arch8s3_half` (8 architectures x 2 augmentations x 3 seeds), maximum epochs halved, multiverse and
v1-style TRAX on a 100-image stratified subset of the 500 XAI images. Primary TRAX unchanged and still on all
500 images.

- `xai/trax.py`: primary-only path (`trax_batch(..., full=False)`) with the same keys and values as the full
  path for the primary factors, S16 and plausibility; `summarise` uses the secondary subset for the multiverse
  and S14, and reports `n_xai_primary` and `n_xai_secondary`.
- `run.py`: the secondary subset is processed first; `xai_per_image.npz` stores `n_secondary`.
- `data/download.py`: PAD-UFES-20 falls back to Mendeley's "Download All" archive of the same version when
  per-file links are refused (HTTP 403 from Kaggle); SHA-256 checks unchanged.
- `configs/study.yaml`: protocol 1.3.0; ladder steps 4-5; max_epochs 10 / 3; `n_xai_secondary: 100`.
- `tests/test_xai_split.py`: new test; `docs/TRAX_COMPARISON.md` note B corrected.

## 1.3.1 (14 Dec 2026): Windows-safe code hashing for the local unseal

- `tpv.utils.code_tree_hash` and the freeze manifest key files by POSIX paths (`as_posix()`), so the unseal
  gate computes the same code tree on Windows as on Kaggle's Linux. Before this change the gate would have
  refused to unseal on Windows (backslash paths give a different tree hash), although no code differed.
- No computation changed. The full synthetic suite passed (11 min; 10/10 tampering refusals; unseal; statistics).
- Training (notebook 04) ran with v1.3.0 (code tree 86f546bdf0baae5d); freeze, unsealing and analysis use
  v1.3.1. Execution note E1 in docs/DEVIATIONS.md.
