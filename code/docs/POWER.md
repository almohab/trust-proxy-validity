# Statistical power and clustering

**Unit of inference.** The configuration (architecture × augmentation). Seeds of one configuration are
replicates and are never counted as separate configurations. Configuration-level values are seed means on the
analysis scale (logit for AUROC).

**Two questions, two analyses.**
1. *Between configurations* (the model-selection question, primary): does a configuration with a higher
   proxy generalise better than ID AUROC predicts? n = number of configurations.
2. *Within configurations* (secondary): among seeds of the same configuration, does a seed with a higher
   proxy generalise better? Fixed effects for configuration; df = runs − configurations − 2.

**Simulation** (`scripts/power_simulation.py`, `docs/power_simulation_results.csv`; 1,500 simulations per
cell, alpha 0.05, two-sided). Power of the between-configuration test:

| Configurations | Seeds | rho = 0.3 | rho = 0.5 | rho = 0.7 |
| --- | --- | --- | --- | --- |
| 16 | 3 | 0.17 | 0.40–0.47 | 0.76–0.84 |
| 24 | 3 | 0.25–0.28 | 0.61–0.65 | 0.92–0.96 |
| 24 | 5 | 0.26 | 0.61–0.66 | 0.94–0.96 |
| 32 | 3 | 0.31–0.36 | 0.73–0.81 | 0.98–0.99 |
| 32 | 5 | 0.32–0.38 | 0.76–0.82 | 0.98–0.99 |

Ranges span an external-outcome ICC of 0.3 to 0.7 (Camelyon17 has large seed-to-seed variance in external
accuracy, per Miller et al., ICML 2021). Power of the within-configuration test with 32 × 5 is 0.94 at rho = 0.3.

**Consequences for the design.**
- Configurations, not seeds, drive power for the primary question, so the design keeps 32 configurations per
  modality and drops seeds first if compute is short.
- Five seeds still matter: they reduce noise in configuration means, power the within-configuration analysis
  and the reliability (ICC) analysis.
- Even with 32 configurations, only a large incremental association (|rho| ≥ ~0.5) is likely to be detected,
  and an equivalence conclusion at ±0.30 is unlikely. The primary result is therefore reported as an estimate
  with a two-way bootstrap interval; pooling across sites within a modality and across the two independent
  modalities narrows it.
- The simulation tests the raw association; the actual estimand is the association with the residual after
  ID AUROC, which has slightly fewer degrees of freedom.

**Bootstrap.** Two-way: configurations are resampled with their seeds, and external clusters (lesions,
patients) are resampled with one cluster resample shared by all runs in a replicate. B = 2,000, percentile
intervals. Per-model metrics use lesion-, patient- or slide-level cluster bootstrap, never image-level.
