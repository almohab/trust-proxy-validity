"""Model creation and a uniform activation/gradient probe for CAM methods."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import timm


def create(arch: dict, num_classes: int = 2, pretrained: bool = True, img_size: int | None = None):
    kw = {}
    if img_size is not None and arch["family"] in ("vit", "swin"):
        kw["img_size"] = img_size
    m = timm.create_model(arch["name"], pretrained=pretrained, num_classes=num_classes, **kw)
    cfg = timm.data.resolve_data_config({}, model=m)
    m.tpv_mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
    m.tpv_std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
    m.tpv_family = arch["family"]
    return m


def model_input(model, x01: torch.Tensor, input_size: int) -> torch.Tensor:
    """x01: (B,3,H,W) in [0,1] on the model device -> resized (bilinear) and normalised."""
    if x01.shape[-1] != input_size or x01.shape[-2] != input_size:
        x01 = F.interpolate(x01, size=(input_size, input_size), mode="bilinear", align_corners=False,
                            antialias=bool(x01.shape[-1] > input_size))
    mean = model.tpv_mean.to(x01.device, x01.dtype)
    std = model.tpv_std.to(x01.device, x01.dtype)
    return (x01 - mean) / std


class CamProbe:
    """Captures the activations of the last spatial representation and their gradients.

    cnn : output of forward_features (B,C,H,W)
    swin: output of forward_features (B,H,W,C) -> permuted
    vit : output of the last block's norm1 (B,N,C), prefix tokens dropped, reshaped to the patch
          grid (the class token is pooled by the head, so the final token map has no gradient).
    """

    def __init__(self, model):
        self.model = model
        self.fam = model.tpv_family
        self.act = None
        self.handle = None
        if self.fam == "vit":
            self.handle = model.blocks[-1].norm1.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if out.requires_grad:
            out.retain_grad()
        self.act = out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        if self.fam == "vit":
            return m(x)
        feats = m.forward_features(x)
        if feats.requires_grad:
            feats.retain_grad()
        self.act = feats
        return m.forward_head(feats)

    def _to_map(self, t: torch.Tensor) -> torch.Tensor:
        if self.fam == "cnn":
            return t
        if self.fam == "swin":
            return t.permute(0, 3, 1, 2)
        npt = getattr(self.model, "num_prefix_tokens", 1)
        tok = t[:, npt:, :]
        gh, gw = self.model.patch_embed.grid_size
        return tok.reshape(tok.shape[0], gh, gw, tok.shape[-1]).permute(0, 3, 1, 2)

    def act_grad(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.act is None or self.act.grad is None:
            raise RuntimeError("call backward on the selected logits first")
        return self._to_map(self.act.detach()), self._to_map(self.act.grad.detach())

    def close(self):
        if self.handle is not None:
            self.handle.remove()
