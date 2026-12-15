"""Pre-registered analysis (configs/analysis_plan.yaml).

  python -m tpv.analysis.stats --freeze /kaggle/input/tpv-freeze --unsealed /kaggle/input/tpv-unsealed --out results

Unit of inference = configuration (architecture x augmentation). Seeds are averaged within a
configuration on the analysis scale (logit for AUROC). Uncertainty = two-way bootstrap:
configurations resampled with their seeds, AND external clusters (lesions / patients)
resampled, the same cluster resample shared by all runs in a replicate.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr
from scipy.stats import t as tdist

from ..utils import load_analysis_plan, write_json

# +1: higher proxy = more trustworthy; -1: lower = more trustworthy
DIRECTION = {
    "id_auroc": 1, "trax_screening": 1, "trax_decision": 1, "trax_research": 1, "trax_faithfulness": 1,
    "trax_stability": 1, "trax_robustness": 1, "trax_consistency": 1, "id_ece": -1, "id_ece_ts": -1,
    "id_brier": -1, "id_brier_ts": -1, "id_nll": -1, "id_nll_ts": -1, "id_aurc": -1,
    "corruption_retained_auroc": 1, "corruption_retained_auroc_nonaug": 1, "plausibility_energy": 1,
    "corruption_retained_auroc_nonaug_v1": 1, "corruption_retained_auroc_all_families": 1,
    "trax_v1style_screening": 1, "trax_refexact_screening": 1,
}


def direction(col: str) -> int | None:
    if col in DIRECTION:
        return DIRECTION[col]
    if col.startswith("corruption_retained_"):      # every per-family retained AUROC (P5)
        return 1
    return None
EPS = 1e-4


def logit(a):
    a = np.clip(np.asarray(a, dtype=float), EPS, 1 - EPS)
    return np.log(a / (1 - a))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(kendalltau(a[ok], b[ok]).statistic) if ok.sum() >= 4 else np.nan


def ols_resid(y, x):
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


# ----------------------------------------------------------------------------- data assembly
class Study:
    def __init__(self, freeze: Path, unsealed: Path, task: str = "primary", plan: dict | None = None):
        self.plan = plan or load_analysis_plan()
        self.out = pd.read_csv(unsealed / "outcomes_table.csv")
        self.out = self.out[self.out["task"] == task]
        self.task = task
        self.mods = sorted(self.out["modality"].unique())
        self.prox, self.mv, self.boot = {}, {}, {}
        for mod in self.mods:
            p = pd.read_csv(freeze / mod / "proxies_table.csv")
            self.prox[mod] = p
            mvf = freeze / mod / "multiverse_table.csv"
            self.mv[mod] = pd.read_csv(mvf) if mvf.exists() else None
            for site in sorted(self.out.loc[self.out["modality"] == mod, "site"].unique()):
                z = np.load(unsealed / f"boot_auroc_{mod}_{site}_{task}.npz")
                self.boot[(mod, site)] = (z["boot"], [str(r) for r in z["run_ids"]])

    def sites(self, mod):
        return sorted(self.out.loc[self.out["modality"] == mod, "site"].unique())

    def primary_sites(self, mod):
        """P2: the confirmatory per-modality estimate averages the primary sites only."""
        want = self.plan.get("sites", {}).get(mod, {}).get("primary")
        have = self.sites(mod)
        return [s for s in have if s in want] if want else have

    def run_table(self, mod, site, filt=None):
        p = self.prox[mod].copy()
        o = self.out[(self.out["modality"] == mod) & (self.out["site"] == site)]
        d = p.merge(o, on="run_id", suffixes=("", "_o"))
        if filt is not None:
            d = d[filt(d)]
        return d.reset_index(drop=True)


def config_means(d: pd.DataFrame, cols: list[str], logit_cols=("id_auroc", "ext_auroc")) -> pd.DataFrame:
    e = d[["config"] + cols].copy()
    for c in cols:
        if c in logit_cols:
            e[c] = logit(e[c])
    return e.groupby("config").mean(numeric_only=True)


# ----------------------------------------------------------------------------- estimators
def adjusted_predictiveness(C: pd.DataFrame, proxy: str, outcome: str = "ext_auroc", rank=spearman, raw_scale=False):
    y, x = C[outcome].to_numpy(), C["id_auroc"].to_numpy()
    if raw_scale:
        y, x = 1 / (1 + np.exp(-y)), 1 / (1 + np.exp(-x))
    r = ols_resid(y, x) if outcome != "id_auroc" else y
    return rank(C[proxy].to_numpy(), r)


def loco_delta_rmse(C: pd.DataFrame, proxy: str, outcome="ext_auroc") -> float:
    y, x = C[outcome].to_numpy(), C["id_auroc"].to_numpy()
    z = C[proxy].to_numpy()
    z = (z - z.mean()) / (z.std() + 1e-12)
    n = len(y)
    e0, e1 = np.empty(n), np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        X0 = np.column_stack([np.ones(m.sum()), x[m]])
        X1 = np.column_stack([X0, z[m]])
        b0, *_ = np.linalg.lstsq(X0, y[m], rcond=None)
        b1, *_ = np.linalg.lstsq(X1, y[m], rcond=None)
        e0[i] = y[i] - np.array([1, x[i]]) @ b0
        e1[i] = y[i] - np.array([1, x[i], z[i]]) @ b1
    return float(np.sqrt(np.mean(e1 ** 2)) - np.sqrt(np.mean(e0 ** 2)))


def selection_regret(C: pd.DataFrame, proxy: str, k=5, n=10000, seed=0, outcome="ext_auroc") -> float:
    rng = np.random.default_rng(seed)
    y = 1 / (1 + np.exp(-C[outcome].to_numpy()))           # regret on the AUROC scale
    s = (direction(proxy) or 1) * C[proxy].to_numpy()
    m = len(y)
    if m < k:
        return np.nan
    picks = np.argsort(rng.random((n, m)), axis=1)[:, :k]
    chosen = picks[np.arange(n), np.argmax(s[picks], axis=1)]
    return float(np.mean(y[picks].max(1) - y[chosen]))


def icc1(values: pd.DataFrame, col: str) -> float:
    """One-way random ICC(1) across seeds, configurations as targets (unbalanced k0 form)."""
    g = values.groupby("config")[col]
    n_i = g.count().to_numpy()
    if len(n_i) < 3:
        return np.nan
    means = g.mean().to_numpy()
    grand = values[col].mean()
    N, a = n_i.sum(), len(n_i)
    msb = np.sum(n_i * (means - grand) ** 2) / (a - 1)
    msw = np.sum((values[col] - g.transform("mean")) ** 2) / (N - a)
    k0 = (N - np.sum(n_i ** 2) / N) / (a - 1)
    return float((msb - msw) / (msb + (k0 - 1) * msw))


def kendall_w(rank_matrix: np.ndarray) -> float:
    """rank_matrix: (m specifications, n configurations)."""
    R = np.apply_along_axis(rankdata, 1, rank_matrix)
    m, n = R.shape
    S = np.sum((R.sum(0) - m * (n + 1) / 2) ** 2)
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


def within_config(d: pd.DataFrame, proxy: str) -> dict:
    e = d[["config", "id_auroc", "ext_auroc", proxy]].copy()
    e["id_auroc"], e["ext_auroc"] = logit(e["id_auroc"]), logit(e["ext_auroc"])
    for c in ("id_auroc", "ext_auroc", proxy):
        e[c] = e[c] - e.groupby("config")[c].transform("mean")
    r_ext = ols_resid(e["ext_auroc"].to_numpy(), e["id_auroc"].to_numpy())
    rho = spearman(e[proxy].to_numpy(), r_ext)
    df = len(e) - e["config"].nunique() - 2
    tval = rho * np.sqrt(df / max(1e-12, 1 - rho ** 2)) if np.isfinite(rho) and df > 0 else np.nan
    return {"rho_within": rho, "df": df, "p": float(2 * tdist.sf(abs(tval), df)) if np.isfinite(tval) else np.nan}


# ----------------------------------------------------------------------------- two-way bootstrap engine
def bootstrap_stat(st: Study, mod: str, stat_fn, B: int, seed: int, filt=None, cols=None):
    """stat_fn(C_by_site: dict[site, DataFrame]) -> dict[name, float]. Returns point estimates and a
    (B, n_stats) array of replicates. Each replicate resamples configurations once (shared by all
    sites) and uses the external-cluster replicate b for external AUROC."""
    sites = st.sites(mod)
    tabs = {s: st.run_table(mod, s, filt) for s in sites}
    cols = cols or [c for c in tabs[sites[0]].columns if direction(c) is not None or c == "ext_auroc" or c.startswith("ext_")]
    point = stat_fn({s: config_means(tabs[s], cols) for s in sites})
    names = list(point)
    configs = sorted(tabs[sites[0]]["config"].unique())
    rng = np.random.default_rng(seed)
    reps = np.full((B, len(names)), np.nan)
    for b in range(B):
        pick = rng.choice(configs, size=len(configs), replace=True)
        Cb = {}
        for s in sites:
            boot, rids = st.boot[(mod, s)]
            bmap = dict(zip(rids, boot[b % len(boot)]))
            t = tabs[s].copy()
            t["ext_auroc"] = t["run_id"].map(bmap)
            cm = config_means(t, cols)
            # resampled configurations keep their seeds; duplicates get distinct labels
            sub = cm.iloc[cm.index.get_indexer(pick)].copy()
            sub.index = [f"{c}#{i}" for i, c in enumerate(pick)]
            Cb[s] = sub
        try:
            vals = stat_fn(Cb)
            reps[b] = [vals[n] for n in names]
        except Exception:
            pass
    return point, names, reps


def summarise_boot(point, names, reps, null=0.0, sesoi=None):
    rows = []
    for j, n in enumerate(names):
        r = reps[:, j][np.isfinite(reps[:, j])]
        if len(r) < 10:
            rows.append({"stat": n, "estimate": point[n]})
            continue
        lo, hi = np.percentile(r, [2.5, 97.5])
        lo90, hi90 = np.percentile(r, [5, 95])
        p = float(min(1.0, 2 * min(np.mean(r <= null), np.mean(r >= null))))
        row = {"stat": n, "estimate": point[n], "ci_low": lo, "ci_high": hi, "ci90_low": lo90, "ci90_high": hi90,
               "p_boot": p, "n_rep": len(r)}
        if sesoi is not None:
            row["equivalent_within_sesoi"] = bool(lo90 > -sesoi and hi90 < sesoi)
        rows.append(row)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[ok][idx]))
    tmp = np.empty(m); tmp[idx] = adj
    out[ok] = tmp
    return out


def _pool(res: dict, Cs, prim: list[str]) -> None:
    """Adds '<stat>|pooled' (mean over primary sites, P2) and, when other sites exist,
    '<stat>|pooled_all_sites' (sensitivity analysis S3b) to res, in place."""
    keys = sorted({k.rsplit("|", 1)[0] for k in res})   # sorted: set order varies between processes
    allsites = list(Cs)
    for key in keys:
        vp = [res[f"{key}|{s}"] for s in prim if f"{key}|{s}" in res]
        res[f"{key}|pooled"] = float(np.nanmean(vp)) if np.isfinite(vp).any() else np.nan
        if len(allsites) > len(prim):
            va = [res[f"{key}|{s}"] for s in allsites]
            res[f"{key}|pooled_all_sites"] = float(np.nanmean(va)) if np.isfinite(va).any() else np.nan


# ----------------------------------------------------------------------------- main analysis
def analyse(freeze: Path, unsealed: Path, outdir: Path, B: int | None = None, task: str = "primary", quick=False) -> dict:
    plan = load_analysis_plan()
    B = B or plan["bootstrap"]["B"]
    seed = plan["bootstrap"]["seed"]
    sesoi = plan["hypotheses"]["H2_primary"]["smallest_effect_of_interest"]
    st = Study(freeze, unsealed, task, plan)
    outdir.mkdir(parents=True, exist_ok=True)
    proxies = [p for p in plan["proxies"]["candidates"] if p in st.prox[st.mods[0]].columns]
    summary = {"task": task, "B": B, "modalities": {}}
    all_ap, all_h1, all_loco, all_regret = [], [], [], []

    for mod in st.mods:
        sites = st.sites(mod)
        prim = st.primary_sites(mod)

        def stat(Cs):
            res = {}
            for s, C in Cs.items():
                res[f"H1|{s}"] = spearman(C["id_auroc"].to_numpy(), C["ext_auroc"].to_numpy())
                for p in proxies:
                    res[f"AP|ext_auroc|{p}|{s}"] = adjusted_predictiveness(C, p)
                    if "ext_ece" in C:
                        res[f"RHO|ext_ece|{p}|{s}"] = spearman(C[p].to_numpy(), C["ext_ece"].to_numpy())
                    res[f"LOCO|{p}|{s}"] = loco_delta_rmse(C, p)
            _pool(res, Cs, prim)
            return res

        point, names, reps = bootstrap_stat(st, mod, stat, B, seed)
        tab = summarise_boot(point, names, reps, sesoi=sesoi)
        tab.insert(0, "modality", mod)
        parts = tab["stat"].str.split("|", expand=True)
        tab["kind"], tab["site"] = parts[0], tab["stat"].str.split("|").str[-1]
        h1 = tab[tab["kind"] == "H1"]
        ap = tab[tab["kind"].isin(["AP", "RHO"])].copy()
        ap["outcome"], ap["proxy"] = parts.loc[ap.index, 1], parts.loc[ap.index, 2]
        loco = tab[tab["kind"] == "LOCO"].copy()
        loco["proxy"] = parts.loc[loco.index, 1]
        all_h1.append(h1); all_ap.append(ap); all_loco.append(loco)

        # H5 regret (point estimate with many shortlists; CI from fewer shortlists per replicate)
        tabs = {s: st.run_table(mod, s) for s in sites}
        cols = ["id_auroc", "ext_auroc"] + proxies
        reg_rows = []
        for s in sites:
            C = config_means(tabs[s], cols)
            base = selection_regret(C, "id_auroc", seed=seed)
            for p in proxies:
                reg_rows.append({"modality": mod, "site": s, "proxy": p, "regret": selection_regret(C, p, seed=seed),
                                 "regret_id_auroc": base})
        regret_df = pd.DataFrame(reg_rows)

        def rstat(Cs):
            res = {}
            for s, C in Cs.items():
                b0 = selection_regret(C, "id_auroc", n=2000, seed=1)
                for p in proxies:
                    res[f"{p}|{s}"] = selection_regret(C, p, n=2000, seed=1) - b0
            return res
        Bh5 = max(50, B // 4)
        pt, nm, rp = bootstrap_stat(st, mod, rstat, Bh5, seed + 5)
        rt = summarise_boot(pt, nm, rp)
        rt[["proxy", "site"]] = rt["stat"].str.split("|", expand=True)
        regret_df = regret_df.merge(rt.rename(columns={"estimate": "delta_regret_vs_id"})[
            ["proxy", "site", "delta_regret_vs_id", "ci_low", "ci_high", "p_boot"]], on=["proxy", "site"], how="left")
        all_regret.append(regret_df)

        # H4 reliability across seeds (configurations as targets), and within-configuration association
        rel, within = [], []
        d0 = st.run_table(mod, sites[0])
        measures = [(p, d0, p) for p in proxies]
        for s in sites:
            ds = st.run_table(mod, s)
            ds = ds.assign(ext_auroc=logit(ds["ext_auroc"]))
            measures.append((f"ext_auroc|{s}", ds, "ext_auroc"))
        rng = np.random.default_rng(seed + 7)
        cfgs = d0["config"].unique()
        for name, dsrc, col in measures:
            bs = []
            for _ in range(max(200, B // 10)):
                pick = rng.choice(cfgs, len(cfgs))
                dd = pd.concat([dsrc[dsrc["config"] == c].assign(config=f"{c}#{i}") for i, c in enumerate(pick)])
                bs.append(icc1(dd, col))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rel.append({"modality": mod, "measure": name, "icc1": icc1(dsrc, col), "ci_low": lo, "ci_high": hi})
        for s in sites:
            ds = st.run_table(mod, s)
            for p in proxies:
                within.append({"modality": mod, "site": s, "proxy": p, **within_config(ds, p)})

        # multiverse: Kendall W of configuration rankings + specification curve of the H2 estimate
        mvres = {}
        if st.mv[mod] is not None:
            mvt = st.mv[mod].merge(d0[["run_id", "config"]], on="run_id")
            specs = [c for c in mvt.columns if c not in ("run_id", "config")]
            cm = mvt.groupby("config")[specs].mean()
            mvres["kendall_w"] = kendall_w(cm.T.to_numpy())
            curve = []
            for s in sites:
                C = config_means(st.run_table(mod, s), ["id_auroc", "ext_auroc"]).join(cm)
                for sp in specs:
                    curve.append({"modality": mod, "site": s, "spec": sp, "ap": adjusted_predictiveness(C, sp)})
            pd.DataFrame(curve).to_csv(outdir / f"spec_curve_{mod}.csv", index=False)
        pd.DataFrame(rel).to_csv(outdir / f"H4_reliability_{mod}.csv", index=False)
        pd.DataFrame(within).to_csv(outdir / f"within_config_{mod}.csv", index=False)
        summary["modalities"][mod] = {"sites": sites, "primary_sites": prim,
                                      "n_configs": int(d0["config"].nunique()), "n_runs": int(len(d0)),
                                      **mvres}

    H1 = pd.concat(all_h1); AP = pd.concat(all_ap); LOCO = pd.concat(all_loco); REG = pd.concat(all_regret)
    # Holm within H3 family (secondary proxies, pooled estimates), H2 primary reported unadjusted
    fam = (AP["kind"] == "AP") & (AP["site"] == "pooled") & (AP["proxy"] != "trax_screening")
    AP.loc[fam, "p_holm"] = holm(AP.loc[fam, "p_boot"].to_numpy())
    # across-modality fixed-effect pooling (Fisher z) for the pooled AP estimates
    pooled = []
    for (kind, outc, prox), g in AP[(AP["site"] == "pooled")].groupby(["kind", "outcome", "proxy"]):
        z = np.arctanh(np.clip(g["estimate"].to_numpy(), -0.999, 0.999))
        se = (np.arctanh(np.clip(g["ci_high"].to_numpy(), -0.999, 0.999)) - np.arctanh(np.clip(g["ci_low"].to_numpy(), -0.999, 0.999))) / (2 * 1.96)
        w = 1 / np.maximum(se, 1e-6) ** 2
        zbar = np.sum(w * z) / np.sum(w); sez = np.sqrt(1 / np.sum(w))
        pooled.append({"kind": kind, "outcome": outc, "proxy": prox, "estimate": np.tanh(zbar),
                       "ci_low": np.tanh(zbar - 1.96 * sez), "ci_high": np.tanh(zbar + 1.96 * sez), "n_modalities": len(g)})
    H1.to_csv(outdir / "H1_accuracy_on_the_line.csv", index=False)
    AP.to_csv(outdir / "H2_H3_adjusted_predictiveness.csv", index=False)
    pd.DataFrame(pooled).to_csv(outdir / "H2_H3_pooled_across_modalities.csv", index=False)
    LOCO.to_csv(outdir / "comparison_loco_delta_rmse.csv", index=False)
    REG.to_csv(outdir / "H5_selection_regret.csv", index=False)
    write_json(summary, outdir / "summary.json")
    return summary


SENSITIVITY = {
    "S2_cnn_only": lambda d: d["family"] == "cnn",
    "S4_three_seeds_subset": lambda d: d["seed"].isin([0, 1, 2]),
    "S11_standard_aug_only": lambda d: d["aug"] == "standard",
    "S11_strong_aug_only": lambda d: d["aug"] == "strong",
}


def sensitivity(freeze: Path, unsealed: Path, outdir: Path, B: int = 500) -> pd.DataFrame:
    plan = load_analysis_plan()
    st = Study(freeze, unsealed, "primary", plan)
    rows = []
    focus = ["trax_screening", "id_ece", "corruption_retained_auroc", "plausibility_energy"]
    extra = ["trax_decision", "trax_research", "id_ece_ts", "trax_v1style_screening",        # S6, S7, S14
             "trax_refexact_screening",                                                     # S16
             "corruption_retained_auroc_nonaug", "corruption_retained_auroc_nonaug_v1"]     # S10
    variants = {"S0_full_design": None, **SENSITIVITY}   # S1, S5, S6, S7, S10 are computed within every variant
    for mod in st.mods:
        prim = st.primary_sites(mod)
        fams = st.prox[mod]["family"].unique()
        for f in fams:
            variants[f"S8_without_{f}"] = (lambda ff: (lambda d: d["family"] != ff))(f)
        for name, filt in variants.items():
            def stat(Cs):
                res = {}
                for s, C in Cs.items():
                    for p in focus + extra:
                        if p in C:
                            res[f"{p}|{s}"] = adjusted_predictiveness(C, p)
                            res[f"{p}|kendall|{s}"] = adjusted_predictiveness(C, p, rank=kendall)
                            res[f"{p}|raw|{s}"] = adjusted_predictiveness(C, p, raw_scale=True)
                _pool(res, Cs, prim)
                return res
            try:
                pt, nm, rp = bootstrap_stat(st, mod, stat, B, plan["bootstrap"]["seed"] + 11, filt=filt)
            except Exception as e:
                rows.append({"modality": mod, "analysis": name, "error": str(e)})
                continue
            t = summarise_boot(pt, nm, rp)
            t.insert(0, "analysis", name); t.insert(0, "modality", mod)
            rows.append(t)
    out = pd.concat([r if isinstance(r, pd.DataFrame) else pd.DataFrame([r]) for r in rows], ignore_index=True)
    out.to_csv(outdir / "sensitivity_analyses.csv", index=False)
    return out


def corruption_sensitivity(freeze: Path, unsealed: Path, outdir: Path, B: int = 500) -> pd.DataFrame:
    """P5 / S15: adjusted predictiveness of every pre-specified corruption proxy (each family, the widened and
    the v1 non-augmentation sets, all families), per site and pooled over primary sites; Holm within the family."""
    plan = load_analysis_plan()
    st = Study(freeze, unsealed, "primary", plan)
    tabs = []
    for mod in st.mods:
        prim = st.primary_sites(mod)
        props = [c for c in st.prox[mod].columns if c.startswith("corruption_retained_")]

        def stat(Cs):
            res = {}
            for s, C in Cs.items():
                for p in props:
                    res[f"{p}|{s}"] = adjusted_predictiveness(C, p)
            _pool(res, Cs, prim)
            return res
        pt, nm, rp = bootstrap_stat(st, mod, stat, B, plan["bootstrap"]["seed"] + 13)
        t = summarise_boot(pt, nm, rp)
        t["proxy"] = t["stat"].str.split("|").str[0]
        t["site"] = t["stat"].str.split("|").str[-1]
        fam = t["site"] == "pooled"
        t.loc[fam, "p_holm_within_P5"] = holm(t.loc[fam, "p_boot"].to_numpy())
        t.insert(0, "modality", mod)
        tabs.append(t)
    out = pd.concat(tabs, ignore_index=True)
    out.to_csv(outdir / "P5_corruption_sensitivity.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--unsealed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--B-sensitivity", type=int, default=500)
    args = ap.parse_args(argv)
    out = Path(args.out)
    s = analyse(Path(args.freeze), Path(args.unsealed), out, args.B, "primary")
    try:
        analyse(Path(args.freeze), Path(args.unsealed), out / "secondary_mel_vs_nev", args.B, "secondary_mel_vs_nev")
    except Exception as e:
        print("secondary task skipped:", e)
    # P6 / S13: the full analysis on histopathology-confirmed external lesions (secondary)
    try:
        analyse(Path(args.freeze), Path(args.unsealed), out / "secondary_histoconfirmed", args.B, "primary_histoconfirmed")
    except Exception as e:
        print("histopathology-confirmed analysis not estimable:", e)
        (out / "secondary_histoconfirmed").mkdir(parents=True, exist_ok=True)
        write_json({"estimable": False, "reason": str(e)}, out / "secondary_histoconfirmed" / "summary.json")
    sensitivity(Path(args.freeze), Path(args.unsealed), out, args.B_sensitivity)
    corruption_sensitivity(Path(args.freeze), Path(args.unsealed), out, args.B_sensitivity)
    print("analysis complete:", s)


if __name__ == "__main__":
    main()
