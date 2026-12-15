"""Markdown tables for the manuscript, generated only from analysis output files."""
import pandas as pd, sys
R = sys.argv[1]; D = sys.argv[2]
f = lambda x: ("−" if round(x, 2) < 0 else "") + f"{abs(round(x, 2)) + 0.0:.2f}"
ci = lambda r: f"{f(r.estimate)} ({f(r.ci_low)} to {f(r.ci_high)})"
NAME = {"trax_screening": "TRAX screening score (primary, H2)", "trax_faithfulness": "TRAX faithfulness", "trax_stability": "TRAX stability",
        "trax_robustness": "TRAX robustness", "trax_consistency": "TRAX consistency", "id_ece": "ID ECE", "id_brier": "ID Brier score",
        "id_nll": "ID NLL", "id_aurc": "ID AURC", "corruption_retained_auroc": "Corruption-retained AUROC", "plausibility_energy": "Plausibility (energy in lesion/region)",
        "id_auroc": "ID AUROC"}
order = list(NAME)[:11]
a = pd.read_csv(f"{R}/H2_H3_adjusted_predictiveness.csv"); pl = pd.read_csv(f"{R}/H2_H3_pooled_across_modalities.csv")
rows = ["| Score | Dermoscopy AP, BCN20000 | Histopathology AP, hospitals 1–2 | AP pooled across modalities | Dermoscopy ρ with external ECE | Histopathology ρ with external ECE |", "|---|---|---|---|---|---|"]
for p in order:
    g = lambda mod, kind: a[(a.modality == mod) & (a.kind == kind) & (a.site == "pooled") & (a.proxy == p)].iloc[0]
    q = pl[(pl.kind == "AP") & (pl.proxy == p)].iloc[0]
    rows.append(f"| {NAME[p]} | {ci(g('derm','AP'))} | {ci(g('histo','AP'))} | {ci(q)} | {ci(g('derm','RHO'))} | {ci(g('histo','RHO'))} |")
open(f"{D}/table3.md", "w").write("\n".join(rows)); print("\n".join(rows))
t2 = pd.read_csv(f"{D}/descriptives_table2.csv")
fmt = lambda v: f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"
rows = ["| Score | Dermoscopy median (range) | Histopathology median (range) |", "|---|---|---|"]
for p in ["id_auroc"] + order:
    d = t2[(t2.modality == "derm") & (t2.score == p)].iloc[0]; h = t2[(t2.modality == "histo") & (t2.score == p)].iloc[0]
    rows.append(f"| {NAME[p]} | {fmt(d['median'])} ({fmt(d['min'])}–{fmt(d['max'])}) | {fmt(h['median'])} ({fmt(h['min'])}–{fmt(h['max'])}) |")
open(f"{D}/table2.md", "w").write("\n".join(rows)); print("\n".join(rows))
s = pd.read_csv(f"{R}/sensitivity_analyses.csv")
LAB = {"S0_full_design": "Primary design (B = 500)", "S2_cnn_only": "S2 CNN only (S8 without ViT is identical)", "S4_three_seeds_subset": "S4 three-seed subset (identical: all configurations have three seeds)",
       "S11_standard_aug_only": "S11 standard augmentation only", "S11_strong_aug_only": "S11 strong augmentation only", "S8_without_cnn": "S8 without CNNs"}
rows = ["| Analysis | Score variant | Dermoscopy (BCN20000) | Histopathology (hospitals 1–2) |", "|---|---|---|---|"]
var = [("trax_screening|pooled", "TRAX screening, Spearman"), ("trax_screening|kendall|pooled", "S1 Kendall τ"), ("trax_screening|raw|pooled", "S5 raw AUROC scale"),
       ("trax_decision|pooled", "S7 decision weights"), ("trax_research|pooled", "S7 research weights"), ("trax_v1style_screening|pooled", "S14 v1 settings"),
       ("trax_refexact_screening|pooled", "S16 reference-exact pixel handling"), ("trax_screening|pooled_all_sites", "S3b BCN20000 + PAD-UFES-20")]
def cell(mod, an, st):
    x = s[(s.modality == mod) & (s.analysis == an) & (s.stat == st)]
    if not len(x): return "—"
    r = x.iloc[0]
    return "not estimable" if pd.isna(r.estimate) else ci(r)
for an in ["S0_full_design", "S2_cnn_only", "S11_standard_aug_only", "S11_strong_aug_only", "S8_without_cnn"]:
    for st, lab in (var if an == "S0_full_design" else var[:1]):
        rows.append(f"| {LAB[an]} | {lab} | {cell('derm', an, st)} | {cell('histo', an, st)} |")
open(f"{D}/table4.md", "w").write("\n".join(rows)); print("\n".join(rows))
