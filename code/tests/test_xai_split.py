"""v1.3 check: the primary-only explanation path (images outside the secondary subset) gives exactly the
same primary per-image values as the full path, and summarise() handles a secondary subset.
Synthetic images and a randomly initialised model: never a study result."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("TPV_CONFIG_DIR", os.path.join(os.path.dirname(__file__), "configs"))

from tpv.models import create  # noqa: E402
from tpv.utils import load_study  # noqa: E402
from tpv.xai.trax import summarise, trax_batch  # noqa: E402

torch.manual_seed(0)
study = load_study()
cfg = study["proxies"]
arch = [a for a in study["architectures"] if a["short"] == "resnet18"][0]
model = create(arch, pretrained=False).eval()
n, H = 6, 64
g = torch.Generator().manual_seed(1)
x = torch.rand(n, 3, H, H, generator=g)
ids = np.arange(100, 100 + n)
labels = np.array([0, 1, 0, 1, 1, 0])
masks = torch.zeros(n, H, H, dtype=torch.bool)
masks[:, 16:48, 16:48] = True

full = trax_batch(model, x, ids, 224, cfg, masks=masks, labels=labels, full=True)
prim = trax_batch(model, x, ids, 224, cfg, masks=masks, labels=labels, full=False)
shared = set(prim)
assert shared <= set(full), f"primary path has keys the full path lacks: {shared - set(full)}"
for k in sorted(shared):
    a, b = np.asarray(full[k], dtype=float), np.asarray(prim[k], dtype=float)
    assert a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-6), (k, float(np.abs(a - b).max()))
needed = {"C", "R@1.0", "S[gradcam]@1.0", f"F[gradcam]@{cfg['trax']['deletion_fraction']}@{cfg['trax']['deletion_baseline']}"}
assert needed <= shared, needed - shared
print(f"  primary-only path: {len(shared)} keys identical to the full path (max |diff| <= 1e-6)")

# summarise: first 3 images with the full path (secondary subset), last 3 primary-only
f3 = trax_batch(model, x[:3], ids[:3], 224, cfg, masks=masks[:3], labels=labels[:3], full=True)
p3 = trax_batch(model, x[3:], ids[3:], 224, cfg, masks=masks[3:], labels=labels[3:], full=False)
per = {}
for r in (f3, p3):
    for k, v in r.items():
        per.setdefault(k, []).append(np.asarray(v))
per = {k: np.concatenate(v) for k, v in per.items()}
res = summarise(per, cfg)
ref = summarise({k: np.asarray(v) for k, v in full.items()}, cfg)
assert res["n_xai_primary"] == 6 and res["n_xai_secondary"] == 3, (res["n_xai_primary"], res["n_xai_secondary"])
for k in ("trax_screening", "trax_faithfulness", "trax_stability", "trax_robustness", "trax_consistency",
          "trax_refexact_screening", "plausibility_energy"):
    assert abs(res[k] - ref[k]) < 1e-6, (k, res[k], ref[k])
assert len(res["multiverse"]) == len(ref["multiverse"]) and np.isfinite(list(res["multiverse"].values())).all()
assert np.isfinite(res["trax_v1style_screening"])
print("  summarise: primary scores equal to the all-image computation; multiverse and S14 on the 3-image subset")
print("XAI SPLIT TEST PASSED")
