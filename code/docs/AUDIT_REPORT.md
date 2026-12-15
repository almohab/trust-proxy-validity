# Stage 6 audit report

Part A covers package v1.2, which implements the approved decisions P1-P6. Part B is the v1.1 audit of v1.0,
kept unchanged for the record. No real data have been processed; every test result below comes from
synthetic data and is not a study result.

# Part A. Package v1.2 (14 December 2026)

## A1. Scope of the inspection

- Every file of v1.1 was inspected before changes: 3 configuration files, 24 Python modules, 8 notebooks,
  4 scripts, the test suite and 10 documents. The v1.1 zip was unpacked and confirmed identical to the
  working copy before editing.
- TRAX reference code re-read in full (github.com/pisarcika/trax, `run_trax.py`, `config/trax_med_v1.yaml`,
  commit b7a2b05). Comparison: `docs/TRAX_COMPARISON.md`.
- Dataset sources re-checked on 14 Dec 2026: PAD-UFES-20 data paper and Mendeley page; ISIC collection
  pages for BCN20000 and PAD-UFES-20; CAMELYON17 Data and Download pages; WILDS dataset page.

## A2. Verification of the approved decisions

| Decision | What was implemented | Where | How it was verified |
| --- | --- | --- | --- |
| P1 TRAX alignment | Primary TRAX follows the reference methodology in all 8 listed elements, plus perturbations in normalised space; v1 settings kept as S14; reference pixel-level handling as S16; multiverse 72 specifications | `xai/trax.py`, `xai/attributions.py`, `configs/study.yaml`, `analysis/stats.py` | `test_trax_fidelity.py` (formulas, ties, perturbation formula, true-label target, 72 specs); `test_captum_crosscheck.py` (IG difference 3e-7; Grad-CAM rank correlation > 0.9999); end-to-end test |
| P2 PAD-UFES-20 | Independent secondary external dataset; primary dermoscopy estimate = BCN20000; S3b pools both; provenance described as an outreach programme, not a hospital; file matching and identifier report | `analysis_plan.yaml` (`sites`), `stats.py` (`_pool`), `data/prepare_derm.py` (`load_pad_tables`), `docs/DATA.md` | `test_pad_matching.py`; end-to-end test asserts the dermoscopy primary estimate equals BCN20000 alone and S3b exists |
| P3 Private timestamp and freeze | RFC 3161 token made on your computer (only a hash sent); the gate verifies imprint and signature; byte-exact code snapshot in the freeze; unsealing on your computer with a passphrase prompt | `scripts/timestamp_freeze.py`, `unseal.py`, `freeze.py`, `docs/LOCK_CHECKLIST.md` | Local test authority; 10 gate refusals (A4); timestamp time logged |
| P4 Licensing | Camelyon17 under CC BY-NC-ND 4.0 until resolved; no redistribution; no dataset images in figures; licence checklist | `docs/DATA.md`, `analysis/figures.py` | Figures draw only numbers (code inspection); prepared data only in private datasets |
| P5 Corruptions | Two new families (illumination, white balance) with pre-specified severities; widened non-augmentation proxy; v1 proxy kept; each family as its own proxy; Holm within P5; primary corruption proxy unchanged | `corruptions.py`, `run.py`, `stats.py` (`corruption_sensitivity`), `docs/CORRUPTIONS.md` | `test_corruptions.py` (range, determinism, monotone severity for 9 families); end-to-end test |
| P6 Histopathology-confirmed | Task `primary_histoconfirmed`; eligibility from sealed fields; >= 30 per class per site; counts logged; full analysis repeated as a secondary analysis | `label_mapping.yaml`, `unseal.py`, `stats.py`, `analysis_plan.yaml` | End-to-end test: one site estimable, one not estimable (both paths exercised) |

## A3. Defects and risks found while making v1.2 (all corrected)

| # | Severity | Problem | Correction |
| --- | --- | --- | --- |
| C1 | Critical (caught before release) | `target_class: true` in YAML is read as a boolean, so the code would have silently explained the predicted class | Value `true_label`; code accepts both; test asserts the explained class equals the label |
| C2 | High | v1.1 document said pixel-space perturbations had the reference magnitudes; the reference applies them in normalised units (its noise is about 4 times smaller) | Perturbations now in normalised space as in the reference; statement corrected |
| C3 | High | The commitment file was hashed but never verified, so any file would have passed | RFC 3161 verification of imprint and signature |
| C4 | High | The freeze kept hashes of the code but not the code itself | `code_snapshot.zip` in the freeze, checked by the gate |
| C5 | High | Code hash looked at the absolute path; a package placed under a folder such as `~/.local` would hash no files, and a local unseal would be refused | Only the path inside the package is examined |
| C6 | Medium | Unsealing was designed around Kaggle Secrets, putting the private key online | Local unseal with `--private-key` and a passphrase prompt; notebook 06 only as an alternative |
| C7 | Medium | PAD-UFES-20 lesion ids are not unique across patients (ISIC lists 1,891 lesions, the data paper 1,641) | Patient-specific lesion ids; clustering stays on patients |
| C8 | Medium | The pilot could not show convergence, checkpoint reload or label-free prediction files | Notebook 03 extended |
| C9 | Medium | Notebook 00 could run without the prepared data | It now requires both data sets |
| C10 | Low | Analysis plan text gave the within-configuration df as n - k - 1; the code's n - k - 2 is correct | Text corrected |
| C11 | Low | Under the primary-site rule the forest plot would show BCN20000 twice | Fixed; primary site labelled |
| C12 | Low | Guide said finished downloads are skipped in a new Kaggle session (they are not) | Corrected |
| C13 | Low | Package version still 1.0.0; no pinned dependencies for your computer | 1.2.0; `requirements-local.txt` |
| C14 | Low | Statistics output rows came out in a different order in each process (Python set order); values were identical | Rows sorted; byte-identical across processes (A5) |

## A4. Synthetic-data test results (not study results)

Command: `bash tests/run_synthetic_test.sh` (2 CPU cores, about 8 minutes; untrained networks on synthetic
images, 5 architectures x 2 augmentations x 3 seeds per modality). Final run on the delivered code: ALL CHECKS PASSED (8 min 19 s); three complete runs in total, all passing, outputs byte-identical across them (A5).

| Stage | Result |
| --- | --- |
| Unit checks | TRAX fidelity passed; PAD-UFES-20 matching passed; 9 corruption families x 5 severities passed; Captum cross-check: IG max difference 3.0e-7, Grad-CAM rank correlation 0.99996 (nearest-neighbour Captum maps: 0.87, for information) |
| Data preparation | both modalities prepared; planted duplicate removed from the BCN20000-like set; data checks `"ok": true` |
| Training and proxies | 30 of 30 runs per modality complete, no errors; run-completeness check passed |
| Freeze and timestamp | freeze with code snapshot; RFC 3161 token from a local test authority verified |
| Gate refusals (10 of 10) | second freeze in the same folder; no timestamp; changed frozen file; changed configuration; wrong passphrase; direct label access; synthetic-test freeze; timestamp of another digest; another authority's certificate; modified code snapshot. No outcome file was written by any refused attempt |
| Unseal | timestamp verified and its time logged; outcomes for 3 dermoscopy tasks and 1 histopathology task |
| P6 paths | BCN20000-like site estimable (75 eligible: 42 positive, 33 negative); PAD-like site not estimable (7 eligible negatives < 10, the test threshold) |
| Statistics and figures | all outputs written; dermoscopy primary estimate equals BCN20000 alone (P2); S3b, P5 with Holm, S14, S16 and the P6 analysis present; 72 multiverse specifications; 14 figures, none containing images |

These numbers describe the test data only. They say nothing about the study's results.

## A5. Reproducibility

- **Two complete runs of the test suite** were compared file by file:

| Output | Byte-identical |
| --- | --- |
| Prepared arrays, manifests, subsets | 18 of 18 |
| Validation, test and external predictions | 240 of 240 |
| Corruption results | 60 of 60 |
| TRAX per-image values and multiverse | 120 of 120 |
| Freeze logits and multiverse tables | 10 of 10 (the two proxy tables differ only in their run-time columns) |
| Unsealed outcomes, labels, bootstrap replicates | 16 of 16 |
| Proxy values in all 60 result files | identical (largest difference 0) |
| Statistics | identical values; the row order of 4 files differed because Python's set order changes between processes. Fixed by sorting; afterwards the statistics were byte-identical across two processes with different hash seeds |

- **On Kaggle GPUs** bit-identical results are not guaranteed (some cuDNN kernels are non-deterministic).
  Notebook 03 repeats one run and reports the largest logit and proxy differences; the approval criteria
  accept up to 1e-3 as reproducible and up to 0.05 as reported GPU non-determinism.
- Every run records the environment (Python, PyTorch, timm, CUDA, GPU), the code-tree hash and its limits.
- Package integrity: `SHA256SUMS` lists every file; `CHECKSUMS.md` gives the code-tree hash that each
  notebook prints in its first cell.

## A6. Notebook execution order and dependencies (checked against the notebooks)

| Order | Notebook | Inputs it looks for | Output | Phase |
| --- | --- | --- | --- | --- |
| 1 | 01_prepare_dermoscopy | `tpv-code`, `public_key.pem` | `tpv-derm-data` | pilot |
| 2 | 02_prepare_histopathology | `tpv-code`, `public_key.pem` | `tpv-histo-data` | pilot |
| 3 | 00_gpu_timing_pilot | `tpv-code`, both data sets (asserted) | `pilot/*` (sent to me) | pilot |
| 4 | 03_pilot_real_runs | `tpv-code`, both data sets | pilot outputs (sent to me) | pilot |
| 5 | 04_train_and_proxies | `tpv-code`, `design.json`, `pilot_per_arch.csv`, data set, earlier run sets | `tpv-runs-*` | after your approval |
| 6 | 05_freeze | `tpv-code`, `design.json`, data sets, all run sets | `tpv-freeze` | after 04 |
| 7 | timestamp (your computer) | `FREEZE_DIGEST.txt` | `.tsr`, `tsa.crt`, receipt | after 05 |
| 8 | unseal (your computer; 06 as alternative) | `tpv-freeze`, token, certificate, private key | `unsealed/` | after 7 |
| 9 | 07_analysis_and_figures | `tpv-code`, `tpv-freeze`, unsealed outputs | `results/`, `figures/` | after 8 |

Datasets are found by their content (file markers), not by name, and each notebook stops with a clear
message if an input is missing or attached twice. All notebook cells parse; the shared setup cell was run on
a simulated Kaggle folder layout with the zip left unextracted.

## A7. Remaining limitations

- No real data processed; real download behaviour, file formats, class balance, GPU memory, speed and
  convergence are unknown until the pilot.
- Compute: P1 roughly doubles the explanation cost; the earlier 90-140 GPU-hour estimate is not assumed. If
  the full design does not fit, the pre-specified fallback (3 seeds, then 12 architectures) reduces power
  (simulated power for rho = 0.5: 0.73-0.82 with 32 configurations; 0.61-0.66 with 24).
- The TRAX re-implementation was checked against independently written reference formulas and Captum, not
  by running the reference repository's own functions: executing code from that unlicensed third-party
  repository was blocked in this environment. It follows the reference methodology; it is not an exact
  replication (models, data, random draws and pixel-level details differ; S16 reports the latter).
- HAM10000 and BCN20000 have no patient identifiers: lesion-level grouping and clustering only.
- PAD-UFES-20 is a different imaging modality (smartphone photographs), so it measures a larger shift and is
  analysed separately.
- P6 subset: verification bias; few confirmed benign lesions (PAD-UFES-20 may be not estimable).
- The lock is procedural, not blinding: the labels are public elsewhere.
- Camelyon17 licence statements conflict; the most restrictive one is applied until the organisers clarify.
- Overlap with your earlier publications is not yet checked: it needs their DOIs or PDFs.

---

# Part B. Audit of v1.0 -> v1.1 (14 December 2026, unchanged)

Correction note (v1.2): the P1 table below says pixel-space perturbations have "same magnitudes" as the
reference; that was wrong (see A3, C2). Decisions P1-P6 were approved on 14 Dec 2026 and are implemented in v1.2.

Scope: every file of the package (configs, `src/`, notebooks, scripts, tests, docs), the methodology, the
four datasets, and the TRAX reference code (github.com/pisarcika/trax, `run_trax.py` and
`config/trax_med_v1.yaml`, read in full; the repository has no licence, so nothing was copied from it).

## 1. Summary

- **22 problems were found in v1.0.** All defects that broke the intended design are fixed in v1.1 (list in §2).
  Four were critical: they would have produced a wrong ID test set, lost the PAD-UFES-20 site, distorted the
  TRAX scores, or let pilot runs enter the study.
- **6 changes to the research design are proposed and not implemented** (§4, P1–P6). Each needs your
  decision. The code has switches for P1 so that approving it is a configuration change.
- The synthetic end-to-end test passes after all fixes, including new tests (TRAX formula fidelity, data
  checks, the private-timestamp commitment, refusal of synthetic-test freezes, refusal of pilot runs).
- The synthetic test **cannot** reveal: real download behaviour and metadata formats, real class balance,
  Camelyon patient structure, GPU memory and speed, pretrained-weight download, Kaggle paths and zip
  handling, and behaviour at the 12-hour limit. The pilot (notebooks 00–03) is designed to test exactly these.

## 2. Defects found and corrected in v1.1

| # | Severity | File | Problem | Correction |
| --- | --- | --- | --- | --- |
| B1 | Critical | `prepare_histo.py` | ID test set = **one patient per hospital**: a few hundred patches, possibly one class | Whole patients drawn until ≥ 20% of each hospital's patches and both classes; leakage assertions |
| B2 | Critical | `prepare_derm.py` | PAD-UFES-20 metadata matched to files by name incl. `.png`; if `img_id` lacks the extension, **every PAD image is dropped silently** | Match on file stem; column check; stop if < 2,000 images match |
| B3 | Critical | `xai/trax.py` | Top-10% regions and deletion masks used `value ≥ threshold`; Grad-CAM after ReLU has many exact zeros, so the "top 10%" could cover most of the image | Exactly k pixels; zeros ordered by the signed (pre-ReLU) Grad-CAM; energy changes < 0.01% |
| B4 | Critical | `run.py`, `freeze.py`, notebooks | 1-epoch pilot runs carry the same run IDs as study runs and **could be counted as study runs** if their folder were attached | A run counts only if its `result.json` shows the full protocol; pilot folders excluded from discovery; freeze lists rejected runs |
| B5 | High | `analysis/stats.py` | Sensitivity analyses S1, S5, S6, S7, S10 were computed only within subsets, never on the full design | Full-design variant `S0_full_design` added |
| B6 | High | `run.py` | Time limit checked only between runs: a long run could be killed at Kaggle's 12 h limit, losing the session's outputs | Per-run estimate from the pilot × 1.3 safety factor; runs that do not fit are not started |
| B7 | High | `unseal.py`, docs | Unsealing required a **public URL**, contrary to your no-public-upload instruction | Commitment may be a private RFC 3161 timestamp token (`--commitment-file`); method chosen by you (P3) |
| B8 | High | `unseal.py` | A freeze made in synthetic-test mode could in principle be unsealed | Test-mode freezes are refused outside the test |
| B9 | Medium | `run.py` | `best_state` stays empty if validation AUROC is never finite → crash with an unclear error | Explicit error naming the cause |
| B10 | Medium | notebooks | `pip install` failure stopped CPU notebooks with Internet off | Install failure tolerated when the needed packages are present; timm version asserted in GPU notebooks |
| B11 | Medium | notebooks | Datasets found by name fragments (`tpv-runs`, `tpv-derm-data`) | Found by content (`prep_report.json` with a `modality` field, file markers) |
| B12 | Medium | notebooks | Kaggle may keep an uploaded zip unextracted | Zip detected and extracted to scratch |
| B13 | Medium | notebook 00 | Told you to create `tpv-pilot` before the design was approved | Dataset created only after approval |
| B14 | Medium | `utils.py` | Code-tree hash omitted notebooks, shell scripts, `requirements.txt`, `pyproject.toml` | Included |
| B15 | Medium | `run.py` | Corrupted images recomputed on CPU for every model | Computed once per session, cached as uint8, identical for all models |
| B16 | Medium | — | No automated check that external manifests carry no labels | `python -m tpv.check data` (also catches a planted label column in the test) |
| B17 | Medium | — | No run-completeness check across sessions | `python -m tpv.check runs` |
| B18 | Low | notebook 03 | No determinism check | Repeats one run and reports the largest logit difference |
| B19 | Low | `run.py` | GPU peak memory not recorded | Recorded per run |
| B20 | Low | `prepare_derm.py` | No schema or count checks on HAM10000 | Image count, mask count and columns checked |
| B21 | Low | `prepare_histo.py` | Patients and slides per split not reported | Reported in `prep_report.json` |
| B22 | Low | `xai/trax.py` | k = round(10% × n) vs floor in the TRAX code | Floor, as in TRAX |

## 3. Methodology audit: points an Array reviewer could raise

| Risk | Assessment | Handling |
| --- | --- | --- |
| **TRAX fidelity.** The study claims to evaluate TRAX; the TRAX authors publish in Array | v1.0 differs from the TRAX reference code in 8 respects (table in P1) | P1 |
| Unit of inference | Correct: 32 configurations; seeds averaged; within-configuration analysis secondary | None |
| Power | 32 configurations: power 0.73–0.82 for ρ = 0.5; adjusted effects are usually smaller than raw ones; a 95% CI for a Spearman ρ near 0 with n = 32 is about ±0.35, so equivalence within ±0.30 will rarely be shown | Report three outcomes honestly: predictive, equivalent to no added value, or inconclusive |
| Seeds share pretrained weights | Seed variance reflects head initialisation, data order and augmentation only | State in methods; ICC interpreted accordingly |
| Architectures are not independent | Families (ResNet, ViT, …) share inductive biases | S8 leave-one-family-out already pre-specified |
| No patient ID in HAM10000 and BCN20000 | Lesion-level grouping and clustering only | Limitation; patient-level where available (PAD, Camelyon) |
| PAD-UFES-20 is smartphone photography, not dermoscopy | Pooling it with BCN20000 mixes two kinds of shift | P2 |
| External label quality | Not all BCN20000 diagnoses are histopathology-confirmed; PAD records `biopsed` | P6 |
| Corruption robustness vs strong augmentation | "Strong" colour jitter overlaps the contrast and gamma corruptions; the non-augmentation sensitivity analysis excludes only blur, noise and stain | P5 |
| "Blinded" external evaluation | Public data cannot be blinded | Described as an auditable procedural lock (LOCK_CHECKLIST) |
| Licences | CC BY-NC (HAM, BCN) and conflicting Camelyon statements constrain figures and redistribution | P4 |
| Multiverse (48 specifications) | Sound; Kendall's W and the specification curve are pre-specified | Adjusted under P1 (72 specifications) |

## 4. Proposed design changes (not implemented; your decision)

**P1. Align the primary TRAX score with the TRAX reference code (recommended).**

| Element | TRAX reference code | v1 (current) | Proposed primary |
| --- | --- | --- | --- |
| Explained class | true label | predicted class | true label (ID labels only) |
| Map for stability and faithfulness | Grad-CAM | mean of Grad-CAM and IG | Grad-CAM |
| Deleted fraction | 10% | 15% | 10% |
| Deletion fill | 0 in normalised space (mean colour) | black | mean colour |
| Map comparison | full resolution | 56 × 56 | full resolution |
| IG | 32 steps, mean-colour baseline | 16 steps, black | 32 steps, mean colour |
| Aggregation | weighted geometric mean of factor means per model | per-image geometric mean, averaged | as TRAX |
| Per-image clipping of stability, consistency | yes | no | yes |
| Perturbations | applied in normalised space | applied in pixel space | keep pixel space (equivalent magnitudes; documented) |
| Images per model | 300 | 500 | keep 500 (more precise) |

The current settings become multiverse dimensions (deletion fill mean/zero/blur; fractions 5/10/30%;
4 methods; 2 perturbation scales: 72 specifications). Cost: IG doubles; the pilot measures it.

**P2. PAD-UFES-20 as a separate far-shift site.** Primary dermoscopy estimate from BCN20000 alone;
PAD-UFES-20 reported separately and in a sensitivity analysis pooled with BCN20000.

**P3. Commitment for the freeze digest.** Proposed: private RFC 3161 timestamp token (only a hash leaves
your computer). Alternatives: embargoed OSF registration, dated e-mail to a co-author, public post.

**P4. Licence policy.** Treat Camelyon17 under CC BY-NC-ND 4.0 (the most restrictive statement); keep all
prepared data private; show **no dataset images** in any figure, so the article's licence (CC BY or
CC BY-NC) is not constrained by the non-commercial data licences.

**P5. Extend the "non-augmentation corruptions" sensitivity analysis** to exclude contrast and gamma
(overlap with colour jitter), in addition to blur, noise and stain.

**P6. New sensitivity analysis S13:** external outcomes restricted to histopathology-confirmed lesions
(BCN20000 `diagnosis_confirm_type`; PAD-UFES-20 `biopsed`). These fields are already sealed with the labels.

## 5. Dataset verification

See `docs/DATA.md` and the dataset checklist in the Stage 6 audit document. All four datasets are reachable
without a login; checksums or official counts are verified in code before use.
