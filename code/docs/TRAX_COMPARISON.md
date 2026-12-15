# TRAX: reference code vs this study's implementation (v1.2)

**Reference:** the TRAX authors' public code, github.com/pisarcika/trax, `run_trax.py` and
`config/trax_med_v1.yaml`, commit `b7a2b05559bb69030de9ac355f1d285cf0352fbb` (21 Jul 2026), read in full
on 14 Dec 2026. The repository has no licence, so nothing was copied; `src/tpv/xai/trax.py` is an
independent re-implementation. TRAX paper: Pisarcik et al., Array 2026, doi:10.1016/j.array.2026.101234.

**Claim this study can make:** the primary TRAX score follows the reference code's *methodology* (every
choice that defines what is measured). It is **not** an exact replication: the models, data, random
perturbation draws, attribution library and several pixel-level details differ, as listed below. A
secondary score (S16) reproduces the reference code's pixel-level handling as well.

## Element-by-element comparison

| # | Element | Reference code | v1.0/v1.1 (pre-specified) | v1.2 primary | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | Explained class | true label | predicted class | true label | Aligned (P1) |
| 2 | Map for stability and faithfulness | Grad-CAM | mean of Grad-CAM and IG factors | Grad-CAM | Aligned (P1) |
| 3 | Deleted fraction | 10% | 15% | 10% | Aligned (P1) |
| 4 | Fill for deleted pixels | 0 in normalised space (= mean colour) | black | mean colour | Aligned (P1) |
| 5 | Map comparison resolution | full input resolution | 56 x 56 | full resolution | Aligned (P1) |
| 6 | Integrated Gradients | Captum: 32 steps, Gauss-Legendre, baseline 0 in normalised space, map = sum over channels of abs | 16 steps, midpoint rule, black baseline, abs of channel sum | as reference | Aligned (P1); equals Captum to < 1e-6 (test) |
| 7 | Model-level score | weighted geometric mean of factor means | mean of per-image geometric means | as reference | Aligned (P1) |
| 8 | Per-image clipping of stability and consistency | yes, to [0, 1] | no | yes | Aligned (P1) |
| 9 | Perturbation space and magnitudes | normalised tensor: rotation U(-3,3) deg; translation int(U(-4,4)) px; x * U(0.95,1.05) + (U(0.95,1.05) - 1); noise N(0, 0.02^2), all in normalised units | pixel space, multiplicative brightness, contrast about mean grey, noise 0.02 in [0,1] units (about 4 x larger) | as reference | Aligned in v1.2 (see note A) |
| 10 | Perturbations per image | 3 | 3 | 3 | Same |
| 11 | Robustness | 1 - mean abs change of target-class probability, clipped | same | same | Same |
| 12 | Similarity | 0.5 IoU of top-10% + 0.5 Spearman | same | same | Same |
| 13 | Weight profiles | screening, decision, research | same | same | Same |
| 14 | Images per model | 300 random test images | 500 fixed ID-test images | 500, identical for all models | Kept (approved): more precise; same images for every model |
| 15 | Grad-CAM upsampling | nearest neighbour (Captum default), signed map, min-max scaled | bilinear, ReLU | bilinear; ReLU plus a 1e-4 signed tie-breaker (same pixel order as the signed map, rank correlation with Captum > 0.9999) | Deliberate difference (note B); reference handling in S16 |
| 16 | Ties at the top-10% threshold | all tied pixels included (region can exceed 10%) | inclusive | exactly k pixels | Deliberate difference (note B); reference handling in S16 |
| 17 | Spearman ranks | double argsort (tied values ordered by position) | average ranks | average ranks | Deliberate difference (note B); reference handling in S16 |
| 18 | Grad-CAM layer | last convolutional block (ResNet-50: layer4[-1]; DenseNet: features) | output of `forward_features` (CNN), last block norm (ViT), permuted feature map (Swin) | same as v1 | Architecture coverage beyond the reference (5 CNNs there, 16 architectures here) |
| 19 | Attribution library | Captum | own implementation | own implementation, cross-checked against Captum (test) | Equivalent where tested |
| 20 | Random draws for perturbations | `np.random.RandomState(seed*1000 + idx*10 + j)` | per-image SHA-256 seed, identical for all models | same as v1 | Different draws, same distribution |
| 21 | Patch size for histopathology | (not applicable; MedMNIST at 224 px) | perturbation and maps at the stored 96 px, model input 224 px | same | Documented; translation scaled to 96 px |

**Note A.** The v1.1 audit document stated that pixel-space perturbations had the same magnitudes as the
reference. Re-reading the reference code for v1.2 showed this was wrong (the reference applies them in
normalised units; its noise is about 4 times smaller in pixel terms). v1.2 therefore applies them in
normalised space, as the reference does. This corrects the earlier statement.

**Note B.** Nearest-neighbour upsampling of a 7 x 7 Grad-CAM produces blocks of 32 x 32 identical values,
so with an inclusive threshold and position-ordered ranks some of the reference measure depends on pixel
position within tied blocks. A simulation on random heatmaps (14 Dec 2026) found this effect to be small:
the similarity of unrelated maps was about the same under both handlings (0.027 vs 0.026 at 7 x 7; 0.029 vs
0.029 at 14 x 14), the inclusive top-10% region averaged 10.2% of pixels, the two handlings ranked map
pairs almost identically (Spearman 0.968 at 7 x 7, 0.988 at 14 x 14), and agreement with the true relatedness
was slightly higher for the primary handling (0.924 vs 0.900 at 7 x 7; 0.973 vs 0.970 at 14 x 14). The
primary score keeps bilinear upsampling, exact-k regions and average ranks; secondary score S16
(`trax_refexact_screening`) applies the reference handling to the same explanations, so the effect on real
models is reported, not assumed. In the Captum cross-check (untrained ResNet-18, random images) bilinear and
nearest-neighbour Grad-CAM maps had a mean rank correlation of 0.87.

## Secondary scores kept as sensitivity analyses

| Score | Definition | Analysis |
| --- | --- | --- |
| `trax_screening` | v1.2 primary (this table, column "v1.2 primary") | H2 (confirmatory) |
| `trax_refexact_screening` | primary + reference pixel-level handling (rows 15-17) | S16 |
| `trax_v1style_screening` | v1 settings: Grad-CAM and IG factors averaged, 15% deletion filled black, 56 x 56, no clipping, per-image aggregation. Shares the explained class, perturbations and IG of the primary run | S14 |
| multiverse (72 specifications) | 4 maps (Grad-CAM, Grad-CAM++, IG, mean) x deletion 5/10/30% x fill mean/black/blur x perturbation scale 1/2 | H4 (Kendall's W), S12 |

## How the alignment was verified

| Check | Result | Where |
| --- | --- | --- |
| Similarity, deletion and aggregation formulas vs independently written reference formulas | equal to 1e-6 (continuous maps) | `tests/test_trax_fidelity.py` |
| Reference-exact helpers vs reference formulas on maps with many ties | equal to 1e-6 | `tests/test_trax_fidelity.py` |
| Normalised-space perturbation vs the reference formula | equal to 1e-5 | `tests/test_trax_fidelity.py` |
| Explained class is the true label with the study configuration | passed (a YAML reading of `true` as a boolean was caught and fixed) | `tests/test_trax_fidelity.py` |
| Integrated Gradients vs Captum (32 steps, Gauss-Legendre, zero baseline in normalised space) | max difference 3e-7 | `tests/test_captum_crosscheck.py` (needs Captum) |
| Grad-CAM pixel order vs Captum LayerGradCam (bilinear) | rank correlation > 0.9999 | `tests/test_captum_crosscheck.py` |
| Running the reference code's own functions side by side | **not done**: executing code from the unlicensed third-party repository was blocked in this environment; the comparison above uses independently written formulas and Captum | limitation |
| Reproducing the TRAX paper's published numbers | not attempted (different datasets and models) | limitation |
