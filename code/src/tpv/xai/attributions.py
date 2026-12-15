"""Attribution maps: Grad-CAM, Grad-CAM++, Integrated Gradients.

All functions take x01: float (B,3,H,W) in [0,1] on the model device, the model input size,
and the target classes; they return non-negative maps (B,H,W) scaled to [0,1] per image.
Computation is in float32 (gradients in fp16 can underflow).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..models import CamProbe, model_input


def _norm01(m: torch.Tensor) -> torch.Tensor:
    m = m.clamp_min(0)
    mx = m.flatten(1).max(1).values.clamp_min(1e-12)
    return m / mx[:, None, None]


def _minmax(m: torch.Tensor) -> torch.Tensor:
    f = m.flatten(1)
    lo, hi = f.min(1).values[:, None, None], f.max(1).values[:, None, None]
    return (m - lo) / (hi - lo).clamp_min(1e-12)


TIE_EPS = 1e-4


def _cam_map(signed: torch.Tensor) -> torch.Tensor:
    """ReLU-ed, max-normalised CAM plus TIE_EPS x the min-max-normalised signed CAM. The ReLU leaves many
    pixels at exactly 0; the small signed term orders them by their (negative) evidence, so top-k regions,
    ranks and deletion masks are well defined (no ties), while the attribution energy changes < 0.01%."""
    return _norm01(signed) + TIE_EPS * _minmax(signed)


def gradcam_pair(model, x01: torch.Tensor, input_size: int, target: torch.Tensor, with_nearest: bool = False):
    """One forward/backward; returns (gradcam, gradcam++, logits) and, with_nearest=True, also the signed
    Grad-CAM upsampled by nearest neighbour and min-max scaled, exactly as Captum's LayerGradCam +
    LayerAttribution.interpolate defaults used by the TRAX reference code (for the reference-exact variant)."""
    probe = CamProbe(model)
    try:
        x = model_input(model, x01, input_size).requires_grad_(False)
        with torch.enable_grad():
            logits = probe(x)
            sel = logits.gather(1, target[:, None]).sum()
            model.zero_grad(set_to_none=True)
            sel.backward()
        A, G = probe.act_grad()
    finally:
        probe.close()
    A, G = A.float(), G.float()
    H, W = x01.shape[-2:]
    w = G.mean(dim=(2, 3), keepdim=True)
    cam = (w * A).sum(1, keepdim=True)            # signed; ReLU applied in _cam_map
    g2, g3 = G ** 2, G ** 3
    denom = 2 * g2 + A.sum(dim=(2, 3), keepdim=True) * g3
    alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
    wpp = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
    campp = (wpp * A).sum(1, keepdim=True)
    up = lambda c: F.interpolate(c, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    if with_nearest:
        nearest = _minmax(F.interpolate(cam, size=(H, W), mode="nearest")[:, 0])
        return _cam_map(up(cam)), _cam_map(up(campp)), logits.detach(), nearest
    return _cam_map(up(cam)), _cam_map(up(campp)), logits.detach()


def _ig_nodes(steps: int, method: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Path positions alpha in (0, 1) and their quadrature weights (summing to 1)."""
    if method == "riemann_middle":
        a = (torch.arange(steps, dtype=torch.float64) + 0.5) / steps
        w = torch.full((steps,), 1.0 / steps, dtype=torch.float64)
    elif method == "gausslegendre":     # Captum's default IG method, used by the TRAX reference code
        x, wt = np.polynomial.legendre.leggauss(steps)
        a, w = torch.from_numpy(0.5 * (x + 1)), torch.from_numpy(0.5 * wt)
    else:
        raise ValueError(method)
    return a.float().to(device), w.float().to(device)


def integrated_gradients(model, x01: torch.Tensor, input_size: int, target: torch.Tensor, steps: int = 16,
                         chunk: int = 64, baseline: str = "black", method: str = "riemann_middle",
                         reduction: str = "abs_of_sum") -> torch.Tensor:
    """Integrated Gradients along the straight path from a baseline to the image.

    baseline : "black" (pixel 0) or "mean" (the model's normalisation mean colour = zero in normalised
               space, Captum's default as used by TRAX). Gradients are taken w.r.t. the [0, 1] image; with
               the "mean" baseline the attribution equals Captum's on the normalised input exactly, because
               normalisation is a per-channel affine map.
    method   : "riemann_middle" or "gausslegendre" (Captum default).
    reduction: map = |sum over channels| ("abs_of_sum") or sum over channels of |attribution| ("sum_of_abs",
               the TRAX reference code)."""
    if baseline == "black":
        base = torch.zeros_like(x01)
    elif baseline == "mean":
        base = torch.as_tensor(model.tpv_mean, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1).expand_as(x01)
    else:
        raise ValueError(baseline)
    B = x01.shape[0]
    alphas, wts = _ig_nodes(steps, method, x01.device)
    total = torch.zeros_like(x01)
    # interleave (image, alpha) pairs into chunks
    pairs = [(b, a) for b in range(B) for a in range(steps)]
    for i in range(0, len(pairs), chunk):
        sub = pairs[i:i + chunk]
        bi = torch.tensor([p[0] for p in sub], device=x01.device)
        si = torch.tensor([p[1] for p in sub], device=x01.device)
        ai = alphas[si]
        xin = (base[bi] + ai[:, None, None, None] * (x01[bi] - base[bi])).detach().requires_grad_(True)
        with torch.enable_grad():
            logits = model(model_input(model, xin, input_size))
            sel = logits.gather(1, target[bi][:, None]).sum()
            g, = torch.autograd.grad(sel, xin)
        total.index_add_(0, bi, g.float() * wts[si][:, None, None, None])
    attr = (x01 - base) * total
    attr = attr.sum(1).abs() if reduction == "abs_of_sum" else attr.abs().sum(1)
    return _norm01(attr)


def maps_for(model, x01, input_size, target, ig_steps, ig_baseline="black", ig_method="riemann_middle",
             ig_reduction="abs_of_sum") -> dict:
    gc, gcpp, _, gcn = gradcam_pair(model, x01, input_size, target, with_nearest=True)
    ig = integrated_gradients(model, x01, input_size, target, steps=ig_steps, baseline=ig_baseline,
                              method=ig_method, reduction=ig_reduction)
    # "gradcam_refexact" is used only by the reference-exact secondary score, never by the multiverse
    return {"gradcam": gc, "gradcampp": gcpp, "ig": ig, "mean_gradcam_ig": _norm01((gc + ig) / 2),
            "gradcam_refexact": gcn}
