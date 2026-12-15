# Computational requirements

These are planning estimates. Notebook 00 replaces them with measured throughput on Kaggle's GPUs, and
notebook 03 with measured wall-clock time on real data. The design is then fixed by the rule in
`configs/study.yaml` before any external label is decrypted.

## Workload per run

| Step | Dermoscopy | Histopathology |
| --- | --- | --- |
| Training images per epoch | ~6,800 (224 px) | 30,000 (96 px upsampled to 224) |
| Epochs | max 20, early stopping (patience 4) | max 6 (patience 2) |
| Inference | ~2,900 ID + ~21,200 external | 15,000 ID + 20,000 external |
| Corruption evaluation | 1,000 images × 41 passes (8 families × 5 + clean) | 1,000 × 41 passes (8 families) |
| TRAX + multiverse (v1.2) | 500 images: 7 attribution sets per image (clean + 3 perturbations × 2 scales), each Grad-CAM/Grad-CAM++ (1 backward) + IG 32 steps (32 backward); ~39 masked forward passes; full-resolution map comparison on CPU | same |

**v1.2 note.** Aligning TRAX with the reference code (P1) doubles the IG steps (16 → 32) and compares maps
at full resolution, so explanation cost per run is roughly twice that of v1. The planning totals below
were made for v1 and are **not** assumed for v1.2: the pilot (00 and 03) measures the actual cost, and the
design is then chosen by the pre-specified rule. If the full design does not fit, the fallback and its
consequences are put to the investigator before any training run.

## Planning totals (v1 estimates, superseded by the pilot measurements)

| Design | Configurations / modality | Runs total | Single-GPU hours (planning range) |
| --- | --- | --- | --- |
| full (16 archs × 2 aug × 5 seeds) | 32 | 320 | 90–140 |
| seeds3 (16 × 2 × 3) | 32 | 192 | 55–85 |
| arch12s3 (12 × 2 × 3) | 24 | 144 | 35–55 |

On Kaggle "GPU T4 x2" two workers run in parallel, so one session hour gives about two GPU-hours.
If the weekly quota is ~30 session hours, the full design needs roughly 2–3 weeks; seeds3 about 1–2 weeks.
Check your current quota on Kaggle; it changes over time.

## Storage

| Item | Size |
| --- | --- |
| tpv-derm-data | ~6 GB |
| tpv-histo-data | ~2 GB |
| Checkpoints (fp16), full design | ~7 GB per modality (VGG16-BN alone is ~270 MB per run) |
| Other run outputs | ~5 MB per run |
| Freeze + unsealed + results | < 2 GB |

## Analysis (CPU)

Statistics with B = 2,000 two-way bootstrap replicates and the sensitivity analyses: roughly 30–90 minutes
on a Kaggle CPU session.

## Reproducibility settings

Fixed seeds (Python, NumPy, PyTorch, data loader generator), `cudnn.deterministic = True`,
`cudnn.benchmark = False`. Some CUDA kernels remain non-deterministic, so reruns can differ in the last
digits; the seed-level analysis treats this as part of seed variance. Every `result.json` records the
library versions, GPU, driver and the hash of the full code tree.
