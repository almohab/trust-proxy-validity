# Criteria for approving full training (after the pilot: notebooks 01, 02, 00, 03) — v1.2

Full training (notebook 04) starts only when every gate below passes and you approve it in writing. All
checks use label-free or in-distribution outputs only; no external label exists in plain text at this stage.
Pilot numbers are reported as pilot results, never as study results.

## Gate 1. Data (01, 02): loading, image matching, integrity, splits, leakage, missing data, classes

| Check | Pass condition | If it fails |
| --- | --- | --- |
| Data check (`tpv.check data`) | `"ok": true` for both modalities | Stop; send the output |
| HAM10000 | 10,015 images; >= 9,000 masks; checksums matched; no lesion group in two splits; `largest_merged_group` <= 10 | Review the near-duplicate pairs before going on |
| HAM10000 classes | both classes in every split; class counts reported | Stop |
| BCN20000 | all dermoscopic images downloaded; per-image licences all non-commercial CC; < 5% removed as duplicates of source images | Above 5%: review pairs |
| PAD-UFES-20 | 2,298 images matched (`pad_metadata_rows_without_image` = 0); patients and lesion ids reported | Stop |
| Camelyon17 | official split sizes matched; ID test >= 20% of each source hospital's patches with both classes; no patient in two hospitals; no source patient in an external hospital | Stop |
| External labels | one encrypted seal record per external site; no label column in any external manifest | Stop |

## Gate 2. Compute (00 and 03): GPU function, execution time, budget

| Check | Pass condition | If it fails |
| --- | --- | --- |
| GPU | All 16 architectures x 2 modalities benchmarked without out-of-memory errors; GPU peak <= 14 GiB in 03 | Smaller batch for that architecture (needs your approval) |
| Budget | Projected GPU-hours of the design, re-estimated with the measured times of 03, within the budget you set. The earlier 90-140 GPU-hour figure is **not** assumed: v1.2 explanations (IG with 32 steps on every perturbed image, full-resolution comparison) cost more than v1 | If the full design does not fit, I explain the pre-specified fallback (3 seeds, then 12 architectures x 3 seeds) and its effect on power, and ask for your approval before anything runs |
| Storage | Projected output per 10.5 h session < 15 GB | Skip checkpoints of the largest models (needs your approval) |

## Gate 3. Pipeline on real data (03): convergence, checkpoints, reproducibility, protection

| Check | Pass condition | If it fails |
| --- | --- | --- |
| Pipeline | `PILOT OK`: 4 of 4 runs finished, no error file | Fix and repeat the pilot |
| Convergence (sanity) | ResNet-18 validation AUROC rises over its 3 (dermoscopy) / 2 (histopathology) epochs and training loss falls; ID AUROC >= 0.65 dermoscopy, >= 0.80 histopathology | Investigate the data and label pipeline (these are sanity floors, not performance targets) |
| Checkpoints | `checkpoint_fp16.pt` written and reloads for every run | Investigate storage and paths |
| Proxies | all finite; TRAX factors in [0, 1]; faithfulness not all 0; stability not all 1; reference-exact and v1-style scores present | Investigate the explanation code for that architecture |
| Corruptions | mean AUROC does not rise with severity (all 9 families) | Investigate the corruption code |
| Reproducibility | largest logit difference between two identical runs < 1e-3 | Up to 0.05 acceptable and reported as GPU non-determinism (absorbed by seed variation); larger: investigate |
| External-label protection | prediction files hold only `idx` and `logits`; data check still label-free after the runs | Stop |

## Fixed before notebook 04, after your written approval

1. The design (full, 3 seeds, or 12 architectures x 3 seeds), chosen by the pre-specified rule with the
   measured times.
2. The final code version; its `code tree` hash must not change until unsealing.
3. Any deviation from the pre-specified design, with date, reason and your approval.
