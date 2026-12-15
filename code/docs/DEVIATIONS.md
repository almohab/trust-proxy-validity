# Protocol deviations

## D1 (v1.3.0, 14 Dec 2026): compute budget

**Approved by the investigator on 14 Dec 2026, before any external label was decrypted and before any
full-protocol training run.** Only data preparation and the two pilots (notebooks 00 and 03) had run.

**Why.** About 14.7 Kaggle GPU-hours remained in the week. The timing pilot (notebook 00, Kaggle T4 x2,
PyTorch 2.11.0+cu130) projected 54.7 single-GPU hours for the smallest pre-specified design (12 architectures
x 3 seeds) and 29.6 for 8 architectures x 3 seeds with halved epochs. The first real pilot run (dermoscopy
ResNet-18, 3 epochs) took 17.2 min against 12.5 min projected (factor 1.38). 73% of the projected cost was the
explanation step, and profiling showed that the primary TRAX score, its factors and S16 need 15-16% of that
cost; the rest is the 72-specification multiverse and the v1-style score, which apply Integrated Gradients to
every perturbed image.

**What changed.**

1. Design: budget-ladder step 5, `arch8s3_half`: 8 architectures (ResNet-18, ResNet-50, DenseNet-121,
   EfficientNet-B0, MobileNetV3-Large, RegNetY-1.6GF, GhostNet, ViT-Tiny) x 2 augmentation regimes x 3 seeds
   = 16 configurations per modality. Steps 4-5 of the ladder were approved before the pilot results.
2. Training: maximum epochs halved (dermoscopy 20 -> 10, histopathology 6 -> 3), set in `configs/study.yaml`.
3. Explanations: the multiverse (S12; Kendall W in H4) and the v1-style score (S14) are computed on a fixed,
   label-stratified subset of 100 of the 500 XAI images (`proxies.n_xai_secondary`, seed 20261214). The
   primary TRAX score, its four factors, the reference-exact score S16 and plausibility are still computed on
   all 500 images, with identical operations (tests/test_xai_split.py).

**Estimated cost after the change:** 18.4 single-GPU hours, about 9.2 Kaggle session-hours on T4 x2.

**What did not change.** Hypotheses, outcomes, the primary proxy and its definition, sites, the statistical
analysis plan and all sensitivity analyses. With 16 configurations per modality the analysis has less power;
results are reported as estimates with confidence intervals.

## Execution notes (no effect on any result)

**E1 (v1.3.1, 14 Dec 2026): code hashing on Windows.** The external labels are unsealed on the investigator's
Windows computer, so that the private key never leaves it. `code_tree_hash` keyed files by the operating
system's path form, so on Windows the unseal gate would have computed a different code tree and refused,
although no file differed. v1.3.1 keys files by POSIX paths in `code_tree_hash` and in the freeze manifest.
Only `src/tpv/utils.py`, `src/tpv/freeze.py` and the version strings changed; no computation changed.
Training ran with v1.3.0 (code tree 86f546bdf0baae5d, recorded in every run's result.json); the freeze,
unsealing and analysis use v1.3.1. Made before the freeze and before any external label was decrypted.

**E2 (14 Dec 2026): training session lost and restarted; wall-clock cap.** An interactive Kaggle session that
was training histopathology (04) was ended by the platform after about 2 h with its working files unsaved;
none of its runs is used. Both modalities were restarted from the beginning as unattended batch jobs with the
same code (v1.3.0), design and inputs. The per-modality wall-clock cap (`HOURS` in the runner) was lowered
from 5.5 to 4.75 h so that both fit the 10 h 40 min of GPU quota left; a run starts only if its pilot-based
estimate fits before the cap. Runs not started because of the cap, if any, are listed by the freeze and
reported in the manuscript.
