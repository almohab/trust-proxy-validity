"""Figures generated only from saved outputs (freeze + unsealed + results).

Licence policy (approved decision P4): no figure shows any dataset image, patch or mask; figures contain
only numbers derived from model outputs, so the article licence is not constrained by the data licences.

  python -m tpv.analysis.figures --freeze F --unsealed U --results R --out figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import metrics as M
from .stats import Study, config_means, logit

OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "figure.dpi": 120, "font.family": "DejaVu Sans"})
PROXY_LABEL = {"trax_screening": "TRAX trust (screening)", "trax_faithfulness": "TRAX faithfulness",
               "trax_stability": "TRAX stability", "trax_robustness": "TRAX robustness",
               "trax_consistency": "TRAX consistency", "id_ece": "ID ECE", "id_brier": "ID Brier", "id_nll": "ID NLL",
               "corruption_retained_auroc": "Corruption robustness", "plausibility_energy": "Plausibility (energy in region)",
               "id_aurc": "ID AURC"}


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def accuracy_on_the_line(st: Study, out: Path):
    for mod in st.mods:
        sites = st.sites(mod)
        fig, axes = plt.subplots(1, len(sites), figsize=(3.4 * len(sites), 3.2), squeeze=False)
        for ax, s in zip(axes[0], sites):
            d = st.run_table(mod, s)
            C = config_means(d, ["id_auroc", "ext_auroc"])
            fam = d.groupby("config")["family"].first().reindex(C.index)
            for k, f in enumerate(sorted(fam.unique())):
                m = (fam == f).to_numpy()
                ax.scatter(C["id_auroc"][m], C["ext_auroc"][m], s=22, color=OKABE[k], label=f, edgecolor="white", lw=0.5)
            x = C["id_auroc"].to_numpy(); y = C["ext_auroc"].to_numpy()
            b = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(b, xs), color="0.4", lw=1)
            cand = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995])
            for setter, lab, v in ((ax.set_xticks, ax.set_xticklabels, x), (ax.set_yticks, ax.set_yticklabels, y)):
                lo, hi = 1 / (1 + np.exp(-v.min())), 1 / (1 + np.exp(-v.max()))
                t = cand[(cand >= lo - 0.05) & (cand <= hi + 0.02)]
                setter(logit(t)); lab([f"{q:g}" for q in t])
            ax.set_xlabel("ID AUROC (logit axis)"); ax.set_ylabel(f"External AUROC, {s}")
            ax.set_title(f"{mod}: {s}", fontsize=9)
        axes[0][0].legend(frameon=False, fontsize=7)
        _save(fig, out, f"fig_accuracy_on_the_line_{mod}")


def ap_forest(results: Path, out: Path):
    ap = pd.read_csv(results / "H2_H3_adjusted_predictiveness.csv")
    ap = ap[(ap["kind"] == "AP") & (ap["outcome"] == "ext_auroc")]
    summ = json.loads((results / "summary.json").read_text()) if (results / "summary.json").exists() else None
    for mod, g in ap.groupby("modality"):
        prim = (summ["modalities"].get(mod, {}).get("primary_sites") if summ is not None else None) or []
        if len(prim) == 1:      # 'pooled' would only repeat the single primary site
            g = g[g["site"] != "pooled"]
        sites = sorted(g["site"].unique(), key=lambda s: (s.startswith("pooled"), s))
        prox = [p for p in PROXY_LABEL if p in set(g["proxy"])]
        fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(prox) * len(sites) + 1))
        y = 0; yt, yl = [], []
        for p in prox:
            for k, s in enumerate(sites):
                r = g[(g["proxy"] == p) & (g["site"] == s)].iloc[0]
                c = "black" if s == "pooled" else OKABE[k]
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, lw=1.2)
                ax.plot(r["estimate"], y, "o", color=c, ms=4)
                lab = {"pooled": "mean of primary sites", "pooled_all_sites": "all sites (S3b)"}.get(s, s)
                if len(prim) == 1 and s == prim[0]:
                    lab = f"{s}, primary"
                yt.append(y); yl.append(f"{PROXY_LABEL[p]} [{lab}]"); y -= 1
            y -= 0.6
        ax.axvline(0, color="0.5", lw=0.8)
        for v in (-0.3, 0.3):
            ax.axvline(v, color="0.75", lw=0.8, ls="--")
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7)
        ax.set_xlabel("Adjusted predictiveness: Spearman rho with residual external AUROC\n(after in-distribution AUROC); 95% two-way bootstrap CI")
        _save(fig, out, f"fig_adjusted_predictiveness_{mod}")


def icc_forest(results: Path, out: Path):
    for f in sorted(results.glob("H4_reliability_*.csv")):
        d = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(4.6, 0.28 * len(d) + 0.8))
        ys = np.arange(len(d))[::-1]
        ax.errorbar(d["icc1"], ys, xerr=[d["icc1"] - d["ci_low"], d["ci_high"] - d["icc1"]], fmt="o", ms=3, color=OKABE[0], lw=1)
        ax.axvline(0.75, color="0.6", ls="--", lw=0.8)
        ax.set_yticks(ys); ax.set_yticklabels(d["measure"], fontsize=7)
        ax.set_xlabel("ICC(1) across seeds (configurations as targets)")
        _save(fig, out, f"fig_reliability_{f.stem.split('_')[-1]}")


def spec_curve(results: Path, out: Path):
    for f in sorted(results.glob("spec_curve_*.csv")):
        d = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(5.5, 2.6))
        for k, (s, g) in enumerate(d.groupby("site")):
            g = g.sort_values("ap")
            ax.plot(np.arange(len(g)), g["ap"], "o", ms=2.5, color=OKABE[k], label=s)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("Evaluation setting (sorted)"); ax.set_ylabel("Adjusted predictiveness")
        ax.legend(frameon=False, fontsize=7)
        _save(fig, out, f"fig_specification_curve_{f.stem.split('_')[-1]}")


def regret_bars(results: Path, out: Path):
    d = pd.read_csv(results / "H5_selection_regret.csv")
    for mod, g in d.groupby("modality"):
        sites = sorted(g["site"].unique())
        prox = [p for p in PROXY_LABEL if p in set(g["proxy"])]
        fig, ax = plt.subplots(figsize=(5.2, 0.3 * len(prox) * len(sites) + 1))
        y = 0; yt, yl = [], []
        for p in prox:
            for k, s in enumerate(sites):
                r = g[(g["proxy"] == p) & (g["site"] == s)].iloc[0]
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=OKABE[k], lw=1.2)
                ax.plot(r["delta_regret_vs_id"], y, "o", color=OKABE[k], ms=4)
                lab = {"pooled": "mean of primary sites", "pooled_all_sites": "all sites (S3b)"}.get(s, s)
                yt.append(y); yl.append(f"{PROXY_LABEL[p]} [{lab}]"); y -= 1
            y -= 0.5
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7)
        ax.set_xlabel("Regret difference vs selection by ID AUROC (external AUROC; <0 = proxy better)")
        _save(fig, out, f"fig_selection_regret_{mod}")


def reliability_diagrams(freeze: Path, unsealed: Path, out: Path, n_bins=10):
    for lf in sorted(unsealed.glob("labels_*_primary.npz")):
        _, mod, site, _ = lf.stem.split("_", 3)
        lab = np.load(lf)
        z = np.load(freeze / mod / f"ext_logits_{site}.npz")
        pos = {int(i): k for k, i in enumerate(z["idx"])}
        rows = np.array([pos[int(i)] for i in lab["idx"]])
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        P = np.stack([M.probs(z["logits"][r][rows])[:, 1] for r in range(len(z["run_ids"]))])
        y = lab["y"]
        for r in range(len(P)):
            q = np.quantile(P[r], np.linspace(0, 1, n_bins + 1))
            b = np.clip(np.digitize(P[r], q[1:-1]), 0, n_bins - 1)
            px = [P[r][b == k].mean() for k in range(n_bins) if (b == k).any()]
            py = [y[b == k].mean() for k in range(n_bins) if (b == k).any()]
            ax.plot(px, py, color=OKABE[0], alpha=0.15, lw=0.8)
        ax.plot([0, 1], [0, 1], color="0.4", ls="--", lw=0.8)
        ax.set_xlabel("Predicted P(positive)"); ax.set_ylabel("Observed frequency")
        ax.set_title(f"{mod}: {site} (one line per model)", fontsize=9)
        _save(fig, out, f"fig_reliability_diagram_{mod}_{site}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--unsealed", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    F, U, R, O = map(Path, (a.freeze, a.unsealed, a.results, a.out))
    st = Study(F, U)
    accuracy_on_the_line(st, O)
    ap_forest(R, O)
    icc_forest(R, O)
    spec_curve(R, O)
    regret_bars(R, O)
    reliability_diagrams(F, U, O)
    print("figures written to", O)


if __name__ == "__main__":
    main()
