"""Holm adjustment over the H3 family exactly as worded in configs/analysis_plan.yaml
(id_ece, id_brier, corruption_retained_auroc x outcomes ext_auroc [adjusted] and ext_ece, pooled primary sites,
both modalities = 12 tests), applied to the p_boot values in results/H2_H3_adjusted_predictiveness.csv.
Post-unsealing check of a plan/code mismatch; reported as a deviation. Uses the frozen holm() function."""
import sys, pandas as pd
sys.path.insert(0, sys.argv[3])
from tpv.analysis.stats import holm
d = pd.read_csv(sys.argv[1])
f = d[(d.site == "pooled") & d.proxy.isin(["id_ece", "id_brier", "corruption_retained_auroc"])].copy()
f["p_holm_plan_family"] = holm(f["p_boot"].to_numpy())
f = f[["modality", "kind", "outcome", "proxy", "estimate", "ci_low", "ci_high", "p_boot", "p_holm", "p_holm_plan_family"]]
f.to_csv(sys.argv[2], index=False); print(f.round(3).to_string()); print("n tests", len(f))
