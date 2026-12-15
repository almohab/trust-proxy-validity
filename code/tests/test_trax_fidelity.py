"""Checks the TRAX building blocks against the formulas of the TRAX authors' reference code
(github.com/pisarcika/trax, run_trax.py, commit b7a2b05). The reference functions below are written
independently from the description of that code (the repository has no licence, nothing is copied).

1. similarity (IoU of top-10% regions + Spearman), deletion faithfulness, run-level aggregation;
2. the reference-exact helpers reproduce the reference handling of ties (inclusive threshold, argsort ranks);
3. perturbations in normalised space follow the reference formula x * c + (b - 1) + noise;
4. with the study configuration, the explained class is the true label (guards against YAML reading `true`
   as a boolean), and every primary, secondary and multiverse key is produced.
"""
import copy

import numpy as np
import torch

from tpv.models import create
from tpv.utils import load_study, rng_for
from tpv.xai.trax import (_iou_top, _model_trust, _Prep, _PrepRef, _sim, _spearman, mask_top, mask_top_inclusive,
                          perturb, summarise, trax_batch)

rng = np.random.default_rng(0)


def ref_spearman(a, b):            # double argsort ranks, then Pearson (reference)
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return (ra * rb).mean() / (np.sqrt((ra ** 2).mean()) * np.sqrt((rb ** 2).mean()) + 1e-8)


def ref_iou(a, b, pct):            # inclusive threshold at the k-th largest value (reference)
    k = max(1, int(len(a) * pct / 100)); ta, tb = np.partition(a, -k)[-k], np.partition(b, -k)[-k]
    A, B = a >= ta, b >= tb
    return (A & B).sum() / ((A | B).sum() + 1e-8)


# 1. continuous maps (no ties): primary helpers equal the reference formulas
a, b = rng.random((5, 224 * 224)), rng.random((5, 224 * 224))
for i in range(5):
    assert abs(_spearman(a[i:i + 1], b[i:i + 1])[0] - ref_spearman(a[i], b[i])) < 1e-6
    assert abs(_iou_top(a[i:i + 1], b[i:i + 1], 0.10)[0] - ref_iou(a[i], b[i], 10)) < 1e-6
x = torch.rand(2, 3, 224, 224); e = torch.rand(2, 224, 224); mean = (0.485, 0.456, 0.406)
xm = mask_top(x, e, 0.10, "mean", mean=mean)
assert torch.allclose((xm != x).any(1).float().mean((1, 2)), torch.full((2,), 0.10), atol=1e-4)
norm = (xm - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
assert float(norm.abs()[(xm != x)].max()) < 1e-6        # deleted pixels are exactly zero after normalisation
fac = {k: rng.random(300) for k in ("faithfulness", "stability", "robustness", "consistency")}
w = {"faithfulness": 0.35, "stability": 0.25, "robustness": 0.25, "consistency": 0.15}
ref = np.exp(sum(w[k] * np.log(np.clip(fac[k].mean(), 1e-6, 1)) for k in w))
assert abs(_model_trust(fac, w, "run_level") - ref) < 1e-9

# 2. blocky maps with many ties (nearest-neighbour upsampled 7 x 7): reference-exact helpers = reference
blk = lambda: np.kron(rng.random((7, 7)), np.ones((32, 32))).ravel()
for _ in range(3):
    p, q = blk(), blk()
    sim = _sim(_PrepRef(p[None], 0.10), _PrepRef(q[None], 0.10))[0]
    assert abs(sim - (0.5 * ref_iou(p, q, 10) + 0.5 * ref_spearman(p, q))) < 1e-6
xm2 = mask_top_inclusive(x[:1], torch.from_numpy(p.reshape(1, 224, 224)).float(), 0.10, mean)
thr = np.partition(p, -int(len(p) * 0.1))[-int(len(p) * 0.1)]
assert int((xm2 != x[:1]).any(1).sum()) == int((p >= thr).sum())      # every tied pixel is deleted

# 3. perturbation in normalised space
class Stub:
    tpv_mean, tpv_std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
pz = {"rot_deg": 0.0, "trans_px": 0, "brightness": 0.05, "contrast": 0.05, "noise_sigma": 0.02}
x1 = torch.rand(1, 3, 32, 32)
got = perturb(x1, np.array([7]), 0, 1.0, pz, "normalised", Stub)
g = rng_for("trax", 7, 0, 1.0); g.uniform(-1, 1); [g.uniform(-1, 1) for _ in range(2)]
bb, cc = g.uniform(0.95, 1.05), g.uniform(0.95, 1.05)
nz = torch.from_numpy(g.standard_normal((3, 32, 32)).astype(np.float32))
m_, s_ = Stub.tpv_mean.view(1, 3, 1, 1), Stub.tpv_std.view(1, 3, 1, 1)
want = (((x1 - m_) / s_) * cc + (bb - 1) + 0.02 * nz) * s_ + m_
assert torch.allclose(got, want, atol=1e-5)

# 4. study configuration: true-label target, all keys present
st = load_study()
P = copy.deepcopy(st["proxies"]); P["ig_steps"] = 4
assert P["trax"]["target_class"] == "true_label"
arch = [a for a in st["architectures"] if a["short"] == "resnet18"][0]
m = create(arch, pretrained=False, img_size=64).eval()
xb = torch.rand(4, 3, 64, 64); lab = np.array([1, 0, 1, 0])
out = trax_batch(m, xb, np.arange(4), 64, P, masks=torch.ones(4, 64, 64, dtype=torch.bool), labels=lab)
assert np.array_equal(out["target"], lab)
sm = summarise(out, P)
for k in ("trax_screening", "trax_v1style_screening", "trax_refexact_screening", "plausibility_energy"):
    assert np.isfinite(sm[k]), k
mv = P["multiverse"]
assert len(sm["multiverse"]) == len(mv["methods"]) * len(mv["deletion_fraction"]) * len(mv["deletion_baseline"]) * len(mv["perturb_scale"]) == 72
print("TRAX fidelity checks passed (reference formulas, ties, normalised perturbation, true-label target, 72 specs)")
