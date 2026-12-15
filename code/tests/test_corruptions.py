"""Every corruption family x severity: output in [0, 1], same shape, identical on repeat (per-image seeds),
and the mean change from the clean image grows with severity (pre-specified levels in SEVERITY)."""
import numpy as np
import torch

from tpv.corruptions import SEVERITY, corrupt

g = torch.Generator().manual_seed(0)
x = torch.rand(6, 3, 64, 64, generator=g) * 0.6 + 0.2
ids = np.arange(6)
for fam in SEVERITY:
    for mod in (["derm", "histo"] if fam == "illumination" else ["derm"]):
        change = []
        for sev in range(1, 6):
            a = corrupt(x, fam, sev, ids, mod)
            b = corrupt(x, fam, sev, ids, mod)
            assert a.shape == x.shape and torch.equal(a, b), (fam, sev)
            assert float(a.min()) >= 0 and float(a.max()) <= 1, (fam, sev)
            change.append(float((a - x).abs().mean()))
        assert all(c2 >= c1 - 1e-4 for c1, c2 in zip(change, change[1:])), (fam, mod, change)
        assert change[-1] > 0, (fam, mod)
print("corruption checks passed:", len(SEVERITY), "families x 5 severities")
