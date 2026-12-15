# Output structure

```
tpv-public-key/            public_key.pem                         (step 0)
tpv-pilot/pilot/           pilot_timing.json, pilot_per_arch.csv, design.json   (dataset made only after design approval)
pilot outputs (notebook 03, downloaded, never a dataset):
  pilot_summary.csv, determinism.json (val/test logit and proxy differences of a repeated run),
  pilot_runs/<run_id>/{result.json, train_log.csv, checkpoint_fp16.pt, ...}, pilot_repeat/...
tpv-derm-data/data_derm/
  arrays/source.u8.npy               (N,256,256,3) HAM10000, primary-task images
  arrays/source_masks.u8.npy         (N,256,256)   lesion masks
  arrays/ext_bcn20000.u8.npy, arrays/ext_padufes20.u8.npy
  manifests/source.csv               idx, image_id, lesion_id, group_id, site, dx, label, label_secondary, split, ...
                                     (ID labels: the source dataset is used for training, so its labels are open)
  manifests/source_near_duplicate_pairs.csv
  manifests/ext_<site>.csv           idx, image_id, lesion_id, patient_id, dedup_min_hamming, dedup_nearest_source, keep
  sealed/ext_<site>.sealed.json      encrypted labels + plaintext SHA-256
  subsets/xai.npy, subsets/corruption.npy
  prep_report.json                   counts, identifiers (source_identifiers; provenance.padufes20.pad_identifiers),
                                     licences per image (BCN20000), checksums, seal records - no external labels
tpv-histo-data/data_histo/           same layout (96 px patches; no masks; external sites center1, center2);
                                     prep_report.json adds `separation` (patients/slides per hospital checks)
tpv-runs-<modality>-<n>/runs/<run_id>/      run_id = <modality>__<arch>__<aug>__s<seed>
  result.json                        all ID proxies, training info, timing, GPU peak memory, limits, environment, code-tree hash
  train_log.csv                      epoch, train_loss, val_auroc, seconds
  preds_val.npz, preds_test.npz      logits + indices (ID)
  preds_ext_<site>.npz               logits + indices (external, no labels)
  corruption.json                    AUROC per corruption family (primary + P5 families) and severity
  xai_per_image.npz                  per-image TRAX factors: primary, reference-exact (*_ref), v1-style (S56, C56),
                                     every multiverse setting, plausibility, explained and predicted class
  xai_multiverse.json                model-level TRAX score per specification (72)
  checkpoint_fp16.pt                 best-epoch weights (fp16)
  DONE | ERROR_attempt<k>.txt
tpv-freeze/freeze/
  FREEZE_MANIFEST.json, FREEZE_DIGEST.txt, code_snapshot.zip (byte-exact code, configs, notebooks)
  <modality>/proxies_table.csv, multiverse_table.csv, ext_logits_<site>.npz, id_logits_{val,test}.npz, data/...
your computer (P3):        FREEZE_DIGEST.tsr (RFC 3161 token), tsa.crt, TIMESTAMP_RECEIPT.json
tpv-unsealed/unsealed/
  UNSEAL_LOG.json, outcomes_table.csv
  boot_auroc_<modality>_<site>_<task>.npz   (B, n_runs) AUROC on shared cluster resamples
  labels_<modality>_<site>_<task>.npz        tasks: primary, secondary_mel_vs_nev, primary_histoconfirmed (P6)
results/
  H1_accuracy_on_the_line.csv
  H2_H3_adjusted_predictiveness.csv          per site; "pooled" = mean of primary sites (P2); "pooled_all_sites" = S3b;
                                             CI, 90% CI, p, Holm, equivalence flag
  H2_H3_pooled_across_modalities.csv
  comparison_loco_delta_rmse.csv             ID AUROC alone vs ID AUROC + proxy
  H5_selection_regret.csv
  H4_reliability_<modality>.csv              ICC(1) across seeds with CIs
  within_config_<modality>.csv
  spec_curve_<modality>.csv
  sensitivity_analyses.csv                   S0 full design, S1, S2, S4-S8, S10, S11, S14, S16 (per site and pooled)
  P5_corruption_sensitivity.csv              every corruption proxy, Holm within P5
  secondary_mel_vs_nev/...
  secondary_histoconfirmed/...               P6 (or summary.json with estimable: false)
  summary.json                               includes Kendall W per modality
figures/   fig_*.png and fig_*.pdf (300 dpi)
```
