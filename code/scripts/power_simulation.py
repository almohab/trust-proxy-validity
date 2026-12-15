"""Simulation-based power for the configuration-level (between) and within-configuration analyses.

  python scripts/power_simulation.py  -> docs/power_simulation_results.csv

Model: configuration-level true proxy P_c and external-residual Y_c correlate with rho (between).
Seed-level observations add noise; ICC = share of variance between configurations. Seed noise of
proxy and outcome correlate with rho_w (set equal to rho here). Between test: Spearman of
configuration means; within test: correlation of seed deviations from configuration means.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as tdist

rng = np.random.default_rng(20261214)


def sim(C, S, rho_b, icc_y, icc_p=0.7, rho_w=0.0, nsim=1500):
    hb = hw = 0
    for _ in range(nsim):
        z = rng.multivariate_normal([0, 0], [[1, rho_b], [rho_b, 1]], size=C)
        Pc, Yc = np.sqrt(icc_p) * z[:, 0], np.sqrt(icc_y) * z[:, 1]
        e = rng.multivariate_normal([0, 0], [[1, rho_w], [rho_w, 1]], size=(C, S))
        P = Pc[:, None] + np.sqrt(1 - icc_p) * e[..., 0]
        Y = Yc[:, None] + np.sqrt(1 - icc_y) * e[..., 1]
        hb += spearmanr(P.mean(1), Y.mean(1)).pvalue < 0.05
        dp = (P - P.mean(1, keepdims=True)).ravel(); dy = (Y - Y.mean(1, keepdims=True)).ravel()
        r = np.corrcoef(dp, dy)[0, 1]; df = C * (S - 1) - 1
        hw += 2 * tdist.sf(abs(r * np.sqrt(df / (1 - r ** 2))), df) < 0.05
    return hb / nsim, hw / nsim


rows = []
for C in (16, 24, 32):
    for S in (3, 5):
        for icc_y in (0.3, 0.7):
            for rho in (0.3, 0.5, 0.7):
                pb, pw = sim(C, S, rho, icc_y, rho_w=rho)
                rows.append((C, S, icc_y, rho, round(pb, 2), round(pw, 2)))
df = pd.DataFrame(rows, columns=["configs", "seeds", "ICC_external", "rho", "power_between", "power_within"])
out = Path(__file__).resolve().parents[1] / "docs" / "power_simulation_results.csv"
df.to_csv(out, index=False)
print(df.to_string(index=False))
