# Trust-proxy validity study — Stage 6 implementation package (v1.2)

**Question.** When a team chooses among candidate medical image classifiers before deployment, do
trustworthiness measurements computed on training-site data (TRAX explanation trust, calibration,
synthetic-corruption robustness, attribution plausibility, confidence ranking) predict which models
generalise to unseen datasets, beyond what in-distribution AUROC already tells them? And are these
measurements reliable enough across seeds and evaluation settings to rank models at all?

**Design.** Two modalities: dermoscopy (HAM10000 -> BCN20000 [primary external site] and PAD-UFES-20
[secondary, smartphone images]) and histopathology (Camelyon17-WILDS hospitals {0,3,4} -> {1}, {2});
16 architectures x 2 augmentation regimes = 32 configurations per modality; 5 seeds per configuration
(pre-specified label-blind fallback to 3). The configuration is the unit of inference; seeds are averaged
within configurations, and seed-to-seed variation is a secondary analysis. External labels are encrypted on
arrival and can only be decrypted after a hashed freeze of all predictions, proxies, code, configuration and
the analysis plan, privately timestamped (RFC 3161). This is an auditable procedural lock, not blinding: the
datasets are public.

**Status.** No real data have been processed and no experiment has been run. All test outputs are synthetic.

## Package contents

| Path | What it is |
| --- | --- |
| `configs/study.yaml` | Architectures, training recipe, data sampling, proxies (TRAX aligned with the reference code), multiverse, corruptions, design rule |
| `configs/label_mapping.yaml` | Label mapping, exclusions, histopathology-confirmed subset (frozen before unsealing) |
| `configs/analysis_plan.yaml` | Pre-registered hypotheses, primary and secondary sites, estimands, bootstrap, sensitivity and secondary analyses |
| `src/tpv/data/` | Downloads with checksums, preparation, grouped splits, deduplication, identifier checks, label sealing |
| `src/tpv/run.py` | Train one model; ID predictions; all ID proxies; unlabelled external inference; checkpoint |
| `src/tpv/xai/` | Grad-CAM, Grad-CAM++, Integrated Gradients; TRAX (primary, reference-exact, v1-style); multiverse; plausibility |
| `src/tpv/corruptions.py` | 9 corruption families x 5 pre-specified severities |
| `src/tpv/pilot.py` | GPU timing pilot and label-blind design decision |
| `src/tpv/freeze.py` | Freeze manifest and code snapshot |
| `src/tpv/unseal.py` | Verification gate (files, code, timestamp), decryption, external outcomes, bootstrap replicates |
| `src/tpv/analysis/stats.py` | H1-H5, comparison with ID AUROC alone, reliability, multiverse, sensitivity and secondary analyses |
| `src/tpv/analysis/figures.py` | Figures from saved outputs only (no dataset images) |
| `src/tpv/check.py` | Data checks (schema, counts, no external labels) and run-completeness checks |
| `notebooks/00-07` | Kaggle notebooks (pilot order: 01, 02, 00, 03) |
| `scripts/make_keys.py` | Key pair generation, on your own computer |
| `scripts/timestamp_freeze.py` | Private RFC 3161 timestamp of the freeze digest, on your own computer |
| `scripts/build_notebooks.py`, `scripts/power_simulation.py` | Notebook generator; simulation-based power analysis |
| `tests/` | Synthetic end-to-end test and unit tests (`bash tests/run_synthetic_test.sh`) |
| `docs/` | Guides, audit, TRAX comparison, data and licences, corruptions, lock checklist, power, compute, outputs, novelty |
| `requirements.txt`, `requirements-local.txt` | Kaggle dependencies; pinned dependencies for your own computer |
| `CHANGELOG.md`, `CHECKSUMS.md`, `SHA256SUMS` | Change log; code-tree hash; SHA-256 of every file |

## Start here

1. `docs/EXECUTION_GUIDE.md`: Kaggle setup, the exact pilot order (01, 02, 00, 03), what to send back,
   troubleshooting.
2. `docs/AUDIT_REPORT.md`: what was checked, corrected and verified (v1.2 first, then v1.1).
3. `docs/PILOT_APPROVAL_CRITERIA.md`: what the pilot must show before full training.
4. `docs/TRAX_COMPARISON.md`, `docs/DATA.md`, `docs/CORRUPTIONS.md`, `docs/LOCK_CHECKLIST.md`.

## Verification done before delivery (synthetic data only)

`bash tests/run_synthetic_test.sh` runs unit checks (TRAX formulas, ties, normalised perturbations,
true-label target, 72 multiverse specifications; PAD-UFES-20 file matching; all corruption families),
then data preparation -> timing pilot -> 60 training runs -> freeze -> private RFC 3161 timestamp from a local
test authority -> 10 refusals by the unseal gate -> unseal -> statistics -> figures, and checks that the P2,
P5, P6 and S14 outputs exist. `tests/test_captum_crosscheck.py` compares Integrated Gradients and Grad-CAM with
Captum. Results of the last run are in `docs/AUDIT_REPORT.md`.
