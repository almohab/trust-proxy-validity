# Corruption families and severities (pre-specified; approved decision P5, 14 Dec 2026)

Every model is evaluated on the same 1,000 ID-test images under every family x severity. Draws are fixed
per image (SHA-256 seed), so every model sees identical corrupted images; corrupted images are cached as
8-bit images. Retained AUROC = AUROC on corrupted images / AUROC on clean images.

## Families and severity levels 1-5

| Family | Modality | What it imitates | Levels 1-5 | Used in |
| --- | --- | --- | --- | --- |
| gaussian_noise | both | sensor noise, low light | sigma 0.02, 0.04, 0.06, 0.08, 0.10 ([0, 1] units) | primary proxy |
| gaussian_blur | both | defocus, scanner out of focus | sigma 0.5, 1.0, 1.5, 2.0, 3.0 px at 224 px | primary proxy |
| jpeg | both | compression in archives and scanners | quality 80, 60, 40, 25, 10 | primary proxy |
| contrast | both | exposure and display differences | contrast factor 0.85, 0.70, 0.55, 0.40, 0.25 | primary proxy |
| gamma | both | non-linear brightness response | gamma 1.2, 1.4, 1.7, 2.0, 2.5 | primary proxy |
| downsample | both | lower camera or scan resolution | scale 0.8, 0.6, 0.5, 0.4, 0.25, then back up | primary proxy |
| stain_jitter | histopathology | staining protocol differences | HED shift 0.02-0.10 | primary proxy (histopathology) |
| illumination | dermoscopy | light fall-off towards the edge of dermatoscopes and phone lenses (radial vignetting) | brightness lost at the corners 10, 20, 30, 45, 60% | P5 only (new in v1.2) |
| illumination | histopathology | uneven illumination across a scanned tile (linear gradient, random direction per image) | brightness lost at the darker edge 10, 20, 30, 45, 60% | P5 only (new in v1.2) |
| white_balance | dermoscopy | camera white-balance error (warm or cool cast, per image) | channel gain t = 0.05, 0.10, 0.15, 0.20, 0.30 | P5 only (new in v1.2) |

## Overlap with the augmentation regimes

Both regimes apply ColorJitter (brightness, contrast, saturation; strong regime also hue); the strong
regime adds Gaussian blur, Gaussian noise and (histopathology) HED stain jitter. A model trained with an
operation can look robust to the matching corruption for that reason alone.

| Family | Overlaps an augmentation? |
| --- | --- |
| gaussian_noise, gaussian_blur, stain_jitter | yes (strong regime) |
| contrast, gamma | yes (ColorJitter, both regimes) |
| white_balance | yes (ColorJitter saturation and hue) |
| jpeg, downsample, illumination | no |

## Pre-specified proxies and analyses

| Proxy | Families | Role |
| --- | --- | --- |
| `corruption_retained_auroc` | 6 primary families (+ stain_jitter for histopathology) | H3 candidate (unchanged since v1) |
| `corruption_retained_auroc_nonaug` | jpeg, downsample, illumination | S10, widened in v1.2 (P5) |
| `corruption_retained_auroc_nonaug_v1` | primary families minus noise, blur, stain | S10 as defined in v1 (reported too) |
| `corruption_retained_auroc_all_families` | all families of the modality | S15 |
| `corruption_retained_<family>` | each family on its own | S15 |

All are analysed with the same adjusted predictiveness (two-way bootstrap, per site and averaged over the
primary sites). Holm correction is applied within this family of corruption analyses. None of them enters
the confirmatory hypothesis H2, and all pre-specified outcomes are reported.
