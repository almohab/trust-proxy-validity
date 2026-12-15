"""Synthetic corruptions with fixed, per-image random draws (identical across models).

Severity levels 1-5 are pre-specified below (docs/CORRUPTIONS.md gives the rationale for each family).
Primary proxy families: gaussian_noise, gaussian_blur, jpeg, contrast, gamma, downsample (+ stain_jitter
for histopathology). Families added in v1.2 for the secondary sensitivity analysis (P5):
  illumination  - dermoscopy: radial vignetting (dermatoscope / phone-lens light fall-off);
                  histopathology: linear illumination gradient across the tile (uneven scanner illumination)
  white_balance - dermoscopy only: warm or cool colour cast (camera white-balance error)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms.v2 import functional as TF

from .utils import rng_for

SEVERITY = {
    "gaussian_noise": [0.02, 0.04, 0.06, 0.08, 0.10],
    "gaussian_blur": [0.5, 1.0, 1.5, 2.0, 3.0],          # sigma in pixels at 224 px, scaled to image size
    "jpeg": [80, 60, 40, 25, 10],
    "contrast": [0.85, 0.70, 0.55, 0.40, 0.25],
    "gamma": [1.2, 1.4, 1.7, 2.0, 2.5],
    "downsample": [0.8, 0.6, 0.5, 0.4, 0.25],
    "stain_jitter": [0.02, 0.04, 0.06, 0.08, 0.10],
    # v1.2 (P5). illumination: relative brightness lost at the darkest point (corner / tile edge)
    "illumination": [0.10, 0.20, 0.30, 0.45, 0.60],
    # v1.2 (P5). white_balance: channel gain t, image * (1 + t, 1, 1 - t) for warm or (1 - t, 1, 1 + t) for cool
    "white_balance": [0.05, 0.10, 0.15, 0.20, 0.30],
}

_RGB2HED = torch.tensor([[1.88, -0.07, -0.60], [-1.02, 1.13, -0.48], [-0.55, -0.13, 1.57]])
_HED2RGB = torch.linalg.inv(_RGB2HED)


def corrupt(x: torch.Tensor, family: str, severity: int, image_ids: np.ndarray, modality: str = "derm") -> torch.Tensor:
    """x: float (B,3,H,W) in [0,1] on CPU; severity in 1..5."""
    lvl = SEVERITY[family][severity - 1]
    out = x.clone()
    H = x.shape[-1]
    for i in range(x.shape[0]):
        g = rng_for("corrupt", family, severity, int(image_ids[i]))
        xi = out[i]
        if family == "gaussian_noise":
            noise = torch.from_numpy(g.standard_normal(xi.shape).astype(np.float32))
            xi = (xi + lvl * noise).clamp(0, 1)
        elif family == "gaussian_blur":
            sigma = lvl * H / 224
            k = int(2 * round(3 * sigma) + 1)
            xi = TF.gaussian_blur(xi.unsqueeze(0), kernel_size=[k, k], sigma=[sigma, sigma])[0]
        elif family == "jpeg":
            u8 = (xi * 255).round().clamp(0, 255).to(torch.uint8)
            xi = decode_jpeg(encode_jpeg(u8, quality=int(lvl))).float() / 255
        elif family == "contrast":
            m = xi.mean()
            xi = (m + lvl * (xi - m)).clamp(0, 1)
        elif family == "gamma":
            xi = xi.clamp(1e-6, 1) ** lvl
        elif family == "downsample":
            s = max(8, int(round(H * lvl)))
            xi = F.interpolate(F.interpolate(xi[None], size=(s, s), mode="bilinear", antialias=True),
                               size=(H, H), mode="bilinear")[0].clamp(0, 1)
        elif family == "stain_jitter":
            od = -torch.log(xi.clamp(1e-6, 1))
            hed = torch.einsum("chw,cd->dhw", od, _RGB2HED)
            sign = torch.from_numpy(g.choice([-1.0, 1.0], size=3).astype(np.float32))
            hed = hed * (1 + sign[:, None, None] * lvl) + sign[:, None, None] * lvl
            xi = torch.exp(-torch.einsum("dhw,dc->chw", hed, _HED2RGB)).clamp(0, 1)
        elif family == "illumination":
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, xi.shape[-1]), indexing="ij")
            if modality == "derm":      # radial fall-off, 1 at the centre, 1 - lvl at the corners
                fac = 1 - lvl * (xx ** 2 + yy ** 2) / 2
            else:                       # linear gradient in a per-image random direction, 1 .. 1 - lvl
                th = float(g.uniform(0, 2 * np.pi))
                proj = (np.cos(th) * xx + np.sin(th) * yy) / (abs(np.cos(th)) + abs(np.sin(th)))
                fac = 1 - lvl * (proj + 1) / 2
            xi = (xi * fac).clamp(0, 1)
        elif family == "white_balance":
            s = float(g.choice([-1.0, 1.0]))
            gain = torch.tensor([1 + s * lvl, 1.0, 1 - s * lvl]).view(3, 1, 1)
            xi = (xi * gain).clamp(0, 1)
        else:
            raise ValueError(family)
        out[i] = xi
    return out
