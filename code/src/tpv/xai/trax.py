"""TRAX trust factors (Pisarcik et al., Array 2026, doi:10.1016/j.array.2026.101234).

Primary implementation (v1.2) follows the methodology of the TRAX authors' public reference code
(github.com/pisarcika/trax, run_trax.py, commit b7a2b05, read 14 Dec 2026; the repository has no licence,
so it is re-implemented here, not copied). docs/TRAX_COMPARISON.md lists every element, where this code
matches the reference and where it deliberately differs. Per image x, explained class c = true label:

  Stability    S = clip(mean_k [0.5*IoU_top10(E(x), E(T_k x)) + 0.5*Spearman(E(x), E(T_k x))], 0, 1),  E = Grad-CAM
  Faithfulness F = clip((p_c(x) - p_c(x_del)) / p_c(x), 0, 1); x_del = top 10% of E(x) set to 0 in the
                   model's normalised space (the mean colour)
  Robustness   R = clip(1 - mean_k |p_c(x) - p_c(T_k x)|, 0, 1)
  Consistency  C = clip(0.5*IoU_top10(E_gradcam, E_ig) + 0.5*Spearman(E_gradcam, E_ig), 0, 1)
  Trust        = exp(sum_i w_i log(clip(mean_over_images(f_i), 1e-6, 1)))      (model level)
T_k (k = 1..3): applied in the model's normalised space as in the reference code: rotation U(-3, 3) deg,
translation int(U(-4, 4)) px at 224 px, x * U(0.95, 1.05) + (U(0.95, 1.05) - 1), + N(0, 0.02^2);
fixed per image so every model sees the same T_k.

Secondary "reference-exact" score (S16): the reference code's own pixel-level handling on top of the primary
settings: signed Grad-CAM upsampled by nearest neighbour, top-10% regions that include every pixel tied with
the threshold, ranks by double argsort (ties ordered by position), deletion of all pixels tied with the
threshold. Grad-CAM only for stability, as in the reference.

Secondary "v1-style" score (the pre-specified v1 settings, kept as a sensitivity analysis):
factors averaged over Grad-CAM and IG maps, 15% deletion filled black, maps compared at 56 x 56,
no per-image clipping, per-image geometric mean averaged over images. It shares the explained class,
perturbations and IG settings of the primary run (documented residual difference from v1).
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torchvision.transforms.v2 import functional as TF

from ..models import model_input
from ..utils import rng_for
from .attributions import gradcam_pair, maps_for

EPS = 1e-6


def _mean_std(model, device, dtype):
    mean = torch.as_tensor(model.tpv_mean, device=device, dtype=dtype).reshape(1, 3, 1, 1)
    std = torch.as_tensor(model.tpv_std, device=device, dtype=dtype).reshape(1, 3, 1, 1)
    return mean, std


def perturb(x01: torch.Tensor, image_ids: np.ndarray, k: int, scale: float, p: dict, space: str = "normalised",
            model=None) -> torch.Tensor:
    """Small transformation T_k of each image, drawn from a per-image seed (identical for every model).

    space = "normalised" (TRAX reference): affine on the normalised tensor (out-of-frame = mean colour),
            x * c + (b - 1), + Gaussian noise, all in normalised units; result mapped back to the [0, 1]
            scale without clipping (the model re-normalises it exactly).
    space = "pixel" (v1): affine with black fill, multiplicative brightness, contrast about the mean grey,
            noise in [0, 1] units, clipped to [0, 1]."""
    out = torch.empty_like(x01)
    H = x01.shape[-1]
    br = p.get("brightness", p.get("bc"))
    ct = p.get("contrast", p.get("bc"))
    if space == "normalised":
        mean, std = _mean_std(model, x01.device, x01.dtype)
    for i in range(x01.shape[0]):
        g = rng_for("trax", int(image_ids[i]), k, scale)
        ang = float(g.uniform(-1, 1) * p["rot_deg"] * scale)
        if space == "normalised":
            tr = [int(g.uniform(-1, 1) * p["trans_px"] * scale * H / 224) for _ in range(2)]   # truncation, as reference
            b = float(g.uniform(1 - br * scale, 1 + br * scale))
            c = float(g.uniform(1 - ct * scale, 1 + ct * scale))
            xn = (x01[i:i + 1] - mean) / std
            xn = TF.affine(xn, angle=ang, translate=tr, scale=1.0, shear=[0.0, 0.0])
            xn = xn * c + (b - 1.0)
            noise = torch.from_numpy(g.standard_normal(xn.shape[1:]).astype(np.float32)).to(xn.device)
            xn = xn + p["noise_sigma"] * scale * noise
            out[i] = (xn * std + mean)[0]
        elif space == "pixel":
            tr = [int(round(g.uniform(-1, 1) * p["trans_px"] * scale * H / 224)) for _ in range(2)]
            xi = TF.affine(x01[i:i + 1], angle=ang, translate=tr, scale=1.0, shear=[0.0, 0.0])
            xi = TF.adjust_brightness(xi, 1 + g.uniform(-1, 1) * br * scale)
            xi = TF.adjust_contrast(xi, 1 + g.uniform(-1, 1) * ct * scale)
            noise = torch.from_numpy(g.standard_normal(xi.shape[1:]).astype(np.float32)).to(xi.device)
            out[i] = (xi[0] + p["noise_sigma"] * scale * noise).clamp(0, 1)
        else:
            raise ValueError(space)
    return out


def _small(m: torch.Tensor, size: int) -> np.ndarray:
    if m.shape[-1] == size:
        return m.flatten(1).float().cpu().numpy()
    return F.interpolate(m[:, None], size=(size, size), mode="area")[:, 0].flatten(1).cpu().numpy()


def _top_k_mask(a: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask of exactly k = floor(frac * n) largest values per row (floor as in the reference code).
    Ties are broken deterministically by position, so the region never exceeds k pixels."""
    n = a.shape[1]
    k = max(1, int(frac * n + 1e-9))
    order = np.argsort(-a, axis=1, kind="stable")[:, :k]
    m = np.zeros_like(a, dtype=bool)
    np.put_along_axis(m, order, True, axis=1)
    return m


class _Prep:
    """Top-k mask and centred, scaled ranks of a batch of maps, computed once and reused."""

    def __init__(self, a: np.ndarray, frac: float):
        self.mask = _top_k_mask(a, frac)
        r = rankdata(a, axis=1)
        r -= r.mean(1, keepdims=True)
        nrm = np.sqrt((r ** 2).sum(1, keepdims=True))
        self.r = np.where(nrm > 0, r / np.where(nrm > 0, nrm, 1), 0.0)


class _PrepRef:
    """Reference-code handling: inclusive threshold (np.partition) and double-argsort ranks."""

    def __init__(self, a: np.ndarray, frac: float):
        k = max(1, int(a.shape[1] * frac + 1e-9))
        thr = np.partition(a, -k, axis=1)[:, -k][:, None]
        self.mask = a >= thr
        r = a.argsort(axis=1).argsort(axis=1).astype(np.float64)
        r -= r.mean(1, keepdims=True)
        nrm = np.sqrt((r ** 2).sum(1, keepdims=True))
        self.r = np.where(nrm > 0, r / np.where(nrm > 0, nrm, 1), 0.0)


def _sim(A, B, alpha: float = 0.5) -> np.ndarray:
    inter = (A.mask & B.mask).sum(1)
    union = (A.mask | B.mask).sum(1)
    iou = inter / np.maximum(union, 1)
    rho = (A.r * B.r).sum(1)
    return alpha * iou + (1 - alpha) * rho


def _iou_top(a: np.ndarray, b: np.ndarray, frac: float) -> np.ndarray:
    A, Bm = _top_k_mask(a, frac), _top_k_mask(b, frac)
    return (A & Bm).sum(1) / np.maximum((A | Bm).sum(1), 1)


def _spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (_Prep(a, 0.1).r * _Prep(b, 0.1).r).sum(1)


def similarity(a: np.ndarray, b: np.ndarray, frac: float, alpha: float = 0.5) -> np.ndarray:
    return _sim(_Prep(a, frac), _Prep(b, frac), alpha)


@torch.no_grad()
def _prob(model, x01, input_size):
    return torch.softmax(model(model_input(model, x01, input_size)).float(), 1)


def mask_top(x01: torch.Tensor, emap: torch.Tensor, frac: float, baseline: str, mean=None) -> torch.Tensor:
    B, _, H, W = x01.shape
    flat = emap.flatten(1)
    k = max(1, int(frac * flat.shape[1] + 1e-9))
    # exactly k pixels: stable sort breaks ties by position (deterministic across runs)
    order = torch.sort(flat, dim=1, descending=True, stable=True).indices[:, :k]
    m = torch.zeros_like(flat).scatter_(1, order, 1.0).view(B, 1, H, W)
    if baseline == "zero":      # black in pixel space (v1)
        base = torch.zeros_like(x01)
    elif baseline == "mean":    # zero in the model's normalised space (TRAX reference implementation)
        base = torch.as_tensor(mean, device=x01.device, dtype=x01.dtype).reshape(1, 3, 1, 1).expand_as(x01)
    elif baseline == "blur":
        s = H / 16
        ks = int(2 * round(3 * s) + 1)
        base = TF.gaussian_blur(x01, kernel_size=[ks, ks], sigma=[s, s])
    else:
        raise ValueError(baseline)
    return x01 * (1 - m) + base * m


def mask_top_inclusive(x01: torch.Tensor, emap: torch.Tensor, frac: float, mean) -> torch.Tensor:
    """Reference-code deletion: every pixel >= the k-th largest value set to the mean colour."""
    B, _, H, W = x01.shape
    flat = emap.flatten(1)
    k = max(1, int(frac * flat.shape[1] + 1e-9))
    thr = flat.topk(k, dim=1).values[:, -1:]
    m = (flat >= thr).float().view(B, 1, H, W)
    base = torch.as_tensor(mean, device=x01.device, dtype=x01.dtype).reshape(1, 3, 1, 1).expand_as(x01)
    return x01 * (1 - m) + base * m


REF = "gradcam_refexact"


def _deletion_specs(cfg: dict) -> list[tuple[str, float, str]]:
    t, mv = cfg["trax"], cfg["multiverse"]
    specs = set(itertools.product(mv["methods"], mv["deletion_fraction"], mv["deletion_baseline"]))
    specs |= {(m, t["deletion_fraction"], t["deletion_baseline"]) for m in t["primary_methods"]}
    v1 = t.get("secondary_v1")
    if v1:
        specs |= {(m, v1["deletion_fraction"], v1["deletion_baseline"]) for m in v1["methods"]}
    return sorted(specs)


def trax_batch(model, x01: torch.Tensor, image_ids: np.ndarray, input_size: int, cfg: dict,
               masks: torch.Tensor | None = None, labels: np.ndarray | None = None, full: bool = True) -> dict:
    """Per-image factor values for one batch: primary factors, every multiverse setting, the v1-style
    secondary factors, and plausibility. Explained class: the true (ID) label when
    trax.target_class == "true_label" (primary), else the predicted class.

    full=False (v1.3, images outside the secondary-explanation subset): only the keys needed by the
    primary TRAX score, its factors, the reference-exact score S16 and plausibility are computed, with
    exactly the same operations as in full mode, so their values are identical; the multiverse and the
    v1-style secondary score are computed on the secondary subset only (proxies.n_xai_secondary)."""
    tcfg, mv = cfg["trax"], cfg["multiverse"]
    if not full:
        return _trax_batch_primary(model, x01, image_ids, input_size, cfg, masks, labels)
    msize = cfg["map_compare_size"] or x01.shape[-1]          # null = full resolution
    frac = cfg["iou_top_fraction"]
    K = tcfg["K"]
    v1 = tcfg.get("secondary_v1")
    ig_kw = dict(ig_baseline=tcfg.get("ig_baseline", "black"), ig_method=cfg.get("ig_method", "riemann_middle"),
                 ig_reduction=cfg.get("ig_reduction", "abs_of_sum"))
    space = tcfg.get("perturb_space", "pixel")
    clip = (lambda v: np.clip(v, 0, 1)) if tcfg.get("clip_per_image", False) else (lambda v: v)
    with torch.no_grad():
        p0 = _prob(model, x01, input_size)
    pred = p0.argmax(1)
    tc = tcfg.get("target_class", "predicted")
    if tc in (True, "true", "true_label"):        # YAML `true` would parse as a boolean: accept both spellings
        assert labels is not None, "trax.target_class = true needs the ID labels"
        c = torch.as_tensor(np.asarray(labels), device=x01.device, dtype=torch.long)
    else:
        c = pred
    pc = p0.gather(1, c[:, None])[:, 0]
    all_maps = maps_for(model, x01, input_size, c, cfg["ig_steps"], **ig_kw)
    ref_map = all_maps.pop(REF)
    base_maps = all_maps
    rx = tcfg.get("secondary_refexact", False)
    out = {"p": pc.cpu().numpy(), "target": c.cpu().numpy(), "pred": pred.cpu().numpy()}
    prep = {m: _Prep(_small(v, msize), frac) for m, v in base_maps.items()}
    prep56 = {m: _Prep(_small(v, v1["compare_size"]), frac) for m, v in base_maps.items()} if v1 else {}
    if rx:
        pref = _PrepRef(_small(ref_map, x01.shape[-1]), frac)
        out["C_ref"] = np.clip(_sim(pref, _PrepRef(_small(base_maps["ig"], x01.shape[-1]), frac)), 0, 1)

    # consistency (Grad-CAM vs IG)
    out["C"] = clip(_sim(prep["gradcam"], prep["ig"]))
    if v1:
        out["C56"] = _sim(prep56["gradcam"], prep56["ig"])
    # stability and robustness for each perturbation scale
    for s in mv["perturb_scale"]:
        sims = {m: [] for m in base_maps}
        sims56 = {m: [] for m in base_maps}
        sims_ref = []
        dps = []
        for k in range(K):
            xk = perturb(x01, image_ids, k, s, tcfg["perturb"], space, model)
            with torch.no_grad():
                pk = _prob(model, xk, input_size).gather(1, c[:, None])[:, 0]
            dps.append((pc - pk).abs().cpu().numpy())
            mk = maps_for(model, xk, input_size, c, cfg["ig_steps"], **ig_kw)
            if rx and s == 1.0:
                sims_ref.append(_sim(pref, _PrepRef(_small(mk[REF], x01.shape[-1]), frac)))
            for m in base_maps:
                sims[m].append(_sim(prep[m], _Prep(_small(mk[m], msize), frac)))
                if v1 and s == 1.0:
                    sims56[m].append(_sim(prep56[m], _Prep(_small(mk[m], v1["compare_size"]), frac)))
        out[f"R@{s}"] = np.clip(1 - np.mean(dps, 0), 0, 1)
        if sims_ref:
            out[f"S_ref@{s}"] = np.clip(np.mean(sims_ref, 0), 0, 1)
        for m in base_maps:
            out[f"S[{m}]@{s}"] = clip(np.mean(sims[m], 0))
            if sims56[m]:
                out[f"S56[{m}]@{s}"] = np.mean(sims56[m], 0)
    # faithfulness (deletion)
    for m, f, b in _deletion_specs(cfg):
        xm = mask_top(x01, base_maps[m], f, b, mean=model.tpv_mean)
        with torch.no_grad():
            pm = _prob(model, xm, input_size).gather(1, c[:, None])[:, 0]
        out[f"F[{m}]@{f}@{b}"] = np.clip(((pc - pm) / pc.clamp_min(EPS)).cpu().numpy(), 0, 1)
    if rx:
        xm = mask_top_inclusive(x01, ref_map, tcfg["deletion_fraction"], model.tpv_mean)
        with torch.no_grad():
            pm = _prob(model, xm, input_size).gather(1, c[:, None])[:, 0]
        out["F_ref"] = np.clip(((pc - pm) / pc.clamp_min(EPS)).cpu().numpy(), 0, 1)
    # plausibility: share of attribution energy inside the reference region
    if masks is not None:
        mm = masks.float()
        for m, v in base_maps.items():
            e = (v * mm).flatten(1).sum(1) / v.flatten(1).sum(1).clamp_min(EPS)
            area = mm.flatten(1).mean(1).clamp_min(EPS)
            out[f"P[{m}]"] = e.cpu().numpy()
            out[f"Penrich[{m}]"] = (e / area).cpu().numpy()
    return out


def _trax_batch_primary(model, x01, image_ids, input_size, cfg, masks, labels) -> dict:
    """Primary-only path of trax_batch (v1.3): same keys and values as the full path for the primary
    factors, S16 and plausibility; no multiverse, no v1-style score, no second perturbation scale."""
    tcfg = cfg["trax"]
    msize = cfg["map_compare_size"] or x01.shape[-1]
    frac = cfg["iou_top_fraction"]
    K = tcfg["K"]
    ig_kw = dict(ig_baseline=tcfg.get("ig_baseline", "black"), ig_method=cfg.get("ig_method", "riemann_middle"),
                 ig_reduction=cfg.get("ig_reduction", "abs_of_sum"))
    space = tcfg.get("perturb_space", "pixel")
    clip = (lambda v: np.clip(v, 0, 1)) if tcfg.get("clip_per_image", False) else (lambda v: v)
    with torch.no_grad():
        p0 = _prob(model, x01, input_size)
    pred = p0.argmax(1)
    tc = tcfg.get("target_class", "predicted")
    if tc in (True, "true", "true_label"):
        assert labels is not None, "trax.target_class = true needs the ID labels"
        c = torch.as_tensor(np.asarray(labels), device=x01.device, dtype=torch.long)
    else:
        c = pred
    pc = p0.gather(1, c[:, None])[:, 0]
    all_maps = maps_for(model, x01, input_size, c, cfg["ig_steps"], **ig_kw)   # all methods on x (as full path)
    ref_map = all_maps.pop(REF)
    base_maps = all_maps
    rx = tcfg.get("secondary_refexact", False)
    prim = tcfg["primary_methods"]
    assert set(prim) <= {"gradcam"}, "the primary-only path supports Grad-CAM primary methods only"
    out = {"p": pc.cpu().numpy(), "target": c.cpu().numpy(), "pred": pred.cpu().numpy()}
    prep = {m: _Prep(_small(base_maps[m], msize), frac) for m in ("gradcam", "ig")}
    if rx:
        pref = _PrepRef(_small(ref_map, x01.shape[-1]), frac)
        out["C_ref"] = np.clip(_sim(pref, _PrepRef(_small(base_maps["ig"], x01.shape[-1]), frac)), 0, 1)
    out["C"] = clip(_sim(prep["gradcam"], prep["ig"]))
    s = 1.0
    sims = {m: [] for m in prim}
    sims_ref, dps = [], []
    for k in range(K):
        xk = perturb(x01, image_ids, k, s, tcfg["perturb"], space, model)
        with torch.no_grad():
            pk = _prob(model, xk, input_size).gather(1, c[:, None])[:, 0]
        dps.append((pc - pk).abs().cpu().numpy())
        gc, _, _, gcn = gradcam_pair(model, xk, input_size, c, with_nearest=True)
        if rx:
            sims_ref.append(_sim(pref, _PrepRef(_small(gcn, x01.shape[-1]), frac)))
        for m in prim:
            sims[m].append(_sim(prep[m], _Prep(_small(gc, msize), frac)))
    out[f"R@{s}"] = np.clip(1 - np.mean(dps, 0), 0, 1)
    if sims_ref:
        out[f"S_ref@{s}"] = np.clip(np.mean(sims_ref, 0), 0, 1)
    for m in prim:
        out[f"S[{m}]@{s}"] = clip(np.mean(sims[m], 0))
    f, b = tcfg["deletion_fraction"], tcfg["deletion_baseline"]
    for m in prim:
        xm = mask_top(x01, base_maps[m], f, b, mean=model.tpv_mean)
        with torch.no_grad():
            pm = _prob(model, xm, input_size).gather(1, c[:, None])[:, 0]
        out[f"F[{m}]@{f}@{b}"] = np.clip(((pc - pm) / pc.clamp_min(EPS)).cpu().numpy(), 0, 1)
    if rx:
        xm = mask_top_inclusive(x01, ref_map, tcfg["deletion_fraction"], model.tpv_mean)
        with torch.no_grad():
            pm = _prob(model, xm, input_size).gather(1, c[:, None])[:, 0]
        out["F_ref"] = np.clip(((pc - pm) / pc.clamp_min(EPS)).cpu().numpy(), 0, 1)
    if masks is not None:
        mm = masks.float()
        for m, v in base_maps.items():
            e = (v * mm).flatten(1).sum(1) / v.flatten(1).sum(1).clamp_min(EPS)
            area = mm.flatten(1).mean(1).clamp_min(EPS)
            out[f"P[{m}]"] = e.cpu().numpy()
            out[f"Penrich[{m}]"] = (e / area).cpu().numpy()
    return out


def geo(factors: dict, weights: dict) -> np.ndarray:
    tot = 0
    for name, w in weights.items():
        tot = tot + w * np.log(np.clip(factors[name], EPS, 1) + EPS)
    return np.exp(tot)


def _model_trust(fac: dict, weights: dict, aggregation: str) -> float:
    if aggregation == "run_level":     # TRAX reference code: weighted geometric mean of the factor means
        tot = sum(w * np.log(np.clip(np.mean(fac[k]), EPS, 1)) for k, w in weights.items())
        return float(np.exp(tot))
    return float(np.mean(geo(fac, weights)))   # v1: mean over images of the per-image geometric mean


def summarise(per_image: dict, cfg: dict) -> dict:
    """Model-level summaries: primary TRAX score and factors, weight profiles, the v1-style secondary
    score, the multiverse, and plausibility."""
    t, mv = cfg["trax"], cfg["multiverse"]
    agg = t.get("aggregation", "per_image")
    s0, f0, b0 = 1.0, t["deletion_fraction"], t["deletion_baseline"]
    prim = t["primary_methods"]
    Fp = np.mean([per_image[f"F[{m}]@{f0}@{b0}"] for m in prim], 0)
    Sp = np.mean([per_image[f"S[{m}]@{s0}"] for m in prim], 0)
    fac = {"faithfulness": Fp, "stability": Sp, "robustness": per_image[f"R@{s0}"], "consistency": per_image["C"]}
    res = {f"trax_{k}": float(np.mean(v)) for k, v in fac.items()}
    for prof in ("screening", "decision", "research"):
        res[f"trax_{prof}"] = _model_trust(fac, t[f"weights_{prof}"], agg)
    # v1.3: the multiverse and the v1-style score use the secondary-explanation subset, which is processed
    # first, so its images are the first n_sec entries of every per-image array (n_sec = n when no subset)
    n_sec = min(len(v) for v in per_image.values())
    sub = lambda key: per_image[key][:n_sec]
    res["n_xai_primary"] = int(len(per_image["p"]))
    res["n_xai_secondary"] = int(n_sec)
    v1 = t.get("secondary_v1")
    if v1:
        f1 = {"faithfulness": np.mean([sub(f"F[{m}]@{v1['deletion_fraction']}@{v1['deletion_baseline']}")
                                       for m in v1["methods"]], 0),
              "stability": np.mean([sub(f"S56[{m}]@{s0}") for m in v1["methods"]], 0),
              "robustness": sub(f"R@{s0}"), "consistency": sub("C56")}
        res["trax_v1style_screening"] = _model_trust(f1, t["weights_screening"], v1["aggregation"])
        for k, v in f1.items():
            res[f"trax_v1style_{k}"] = float(np.mean(v))
    # multiverse: one TRAX (screening weights) per specification
    spec = {}
    for m, f, b, s in itertools.product(mv["methods"], mv["deletion_fraction"], mv["deletion_baseline"], mv["perturb_scale"]):
        fx = {"faithfulness": sub(f"F[{m}]@{f}@{b}"), "stability": sub(f"S[{m}]@{s}"),
              "robustness": sub(f"R@{s}"), "consistency": sub("C")}
        spec[f"{m}|{f}|{b}|{s}"] = _model_trust(fx, t["weights_screening"], agg)
    res["multiverse"] = spec
    if "F_ref" in per_image:
        fr = {"faithfulness": per_image["F_ref"], "stability": per_image[f"S_ref@{s0}"],
              "robustness": per_image[f"R@{s0}"], "consistency": per_image["C_ref"]}
        res["trax_refexact_screening"] = _model_trust(fr, t["weights_screening"], "run_level")
        for k, v in fr.items():
            res[f"trax_refexact_{k}"] = float(np.mean(v))
    for key in per_image:
        if key.startswith("P[") or key.startswith("Penrich["):
            res[f"plaus_{key}"] = float(np.mean(per_image[key]))
    if "P[gradcam]" in per_image:
        res["plausibility_energy"] = float(np.mean(per_image["P[gradcam]"]))
    res["n_xai_misclassified"] = int(np.sum(per_image["pred"] != per_image["target"]))
    return res
