"""Descriptive summaries for the manuscript (no inference). Inputs: frozen proxies tables and unsealed outcomes.
Configuration mean = mean over its 3 seeds on the raw scale."""
import pandas as pd, numpy as np, json, sys
F, U, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
out = pd.read_csv(f"{U}/outcomes_table.csv")
for mod in ["derm", "histo"]:
    p = pd.read_csv(f"{F}/{mod}/proxies_table.csv")
    p["config"] = p["run_id"].str.rsplit("__", n=1).str[0]
    cm = p.groupby("config")[["id_auroc", "trax_screening", "id_ece", "corruption_retained_auroc"]].mean()
    for c in cm.columns:
        rows.append({"modality": mod, "quantity": f"config_mean_{c}", "site": "", "task": "", "min": cm[c].min(), "max": cm[c].max(),
                     "argmin": cm[c].idxmin(), "argmax": cm[c].idxmax(), "n_configs": len(cm), "n_runs": len(p)})
    o = out[(out.modality == mod)].copy()
    o["config"] = o["run_id"].str.rsplit("__", n=1).str[0]
    for (site, task), g in o.groupby(["site", "task"]):
        m = g.groupby("config")["ext_auroc"].mean()
        rows.append({"modality": mod, "quantity": "config_mean_ext_auroc", "site": site, "task": task, "min": m.min(), "max": m.max(),
                     "argmin": m.idxmin(), "argmax": m.idxmax(), "n_configs": len(m), "n_runs": len(g)})
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).round(4).to_string())

# Table 2: configuration-level median and range of every training-site score (raw-scale seed means)
cols = ["id_auroc","id_ece","id_brier","id_nll","id_aurc","corruption_retained_auroc","trax_screening","trax_faithfulness","trax_stability","trax_robustness","trax_consistency","plausibility_energy"]
t2 = []
for mod in ["derm", "histo"]:
    p = pd.read_csv(f"{F}/{mod}/proxies_table.csv"); p["config"] = p["run_id"].str.rsplit("__", n=1).str[0]
    cm = p.groupby("config")[[c for c in cols if c in p]].mean()
    for c in cm.columns:
        t2.append({"modality": mod, "score": c, "median": cm[c].median(), "min": cm[c].min(), "max": cm[c].max()})
pd.DataFrame(t2).to_csv(OUT.replace(".csv", "_table2.csv"), index=False)
print(pd.DataFrame(t2).round(4).to_string())
