"""Cross-check of our attribution code against Captum, the library used by the TRAX reference code.
Skipped when Captum is not installed (it is not needed to run the study).

1. Integrated Gradients (Gauss-Legendre, 32 steps, baseline = zero in normalised space, map = sum over
   channels of |attribution|): our map equals Captum's on the normalised input.
2. Grad-CAM: our map orders pixels exactly as Captum's signed LayerGradCam (bilinear upsampling), so every
   top-k region, rank and deletion mask is the same. Captum's default nearest-neighbour upsampling (used by
   the reference code) is reported for information; it creates large blocks of tied values.
"""
import importlib.util
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

if importlib.util.find_spec("captum") is None:
    print("captum not installed: cross-check skipped")
    sys.exit(0)
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam

from tpv.models import create
from tpv.utils import load_study
from tpv.xai.attributions import gradcam_pair, integrated_gradients

torch.manual_seed(0)
st = load_study()
arch = [a for a in st["architectures"] if a["short"] == "resnet18"][0]
m = create(arch, pretrained=False, img_size=64).eval()
x01 = torch.rand(3, 3, 64, 64)
y = torch.tensor([0, 1, 1])
mean = torch.as_tensor(m.tpv_mean).reshape(1, 3, 1, 1)
std = torch.as_tensor(m.tpv_std).reshape(1, 3, 1, 1)
xn = (x01 - mean) / std

# 1. IG
ours = integrated_gradients(m, x01, 64, y, steps=32, baseline="mean", method="gausslegendre", reduction="sum_of_abs")
cap = IntegratedGradients(m).attribute(xn, target=y, n_steps=32).abs().sum(1)
cap = cap / cap.flatten(1).max(1).values[:, None, None]
d_ig = float((ours - cap).abs().max())
assert d_ig < 1e-3, d_ig

# 2. Grad-CAM
gc, _, _ = gradcam_pair(m, x01, 64, y)
lg = LayerGradCam(m, m.layer4).attribute(xn, target=y)
rhos = [spearmanr(gc[i].flatten(), LayerAttribution.interpolate(lg, (64, 64), interpolate_mode="bilinear")[i, 0].detach().flatten()).statistic
        for i in range(3)]
near = [spearmanr(gc[i].flatten(), LayerAttribution.interpolate(lg, (64, 64))[i, 0].detach().flatten()).statistic for i in range(3)]
assert min(rhos) > 0.9999, rhos
print(f"Captum cross-check passed: IG max |difference| {d_ig:.2e}; Grad-CAM rank correlation with Captum "
      f"(bilinear) {min(rhos):.6f}; with Captum default nearest upsampling {np.mean(near):.3f} (information)")
