# CellGemma MS Reproducibility and Repurposing Evaluation Report

## 1. Phase 1: PBMC Cytokine Benchmarks (GSE327907)

### Run `pilot_v5` Overall Summary

| model | n_evals | mean_pearson_delta | mean_sign_accuracy | mean_topk_directional_precision | mean_topk_jaccard |
| --- | --- | --- | --- | --- | --- |
| cellgemma | 54 | +0.2511 | 0.5461 | 0.7778 | 0.0754 |
| mean_shift | 54 | +0.1740 | 0.5464 | 0.6278 | 0.0193 |
| ridge_linear | 54 | +0.3055 | 0.6114 | 0.6889 | 0.0362 |

### Run `ms_panel_v6` Overall Summary

| model | n_evals | mean_pearson_delta | mean_sign_accuracy | mean_topk_directional_precision | mean_topk_jaccard |
| --- | --- | --- | --- | --- | --- |
| cellgemma | 96 | +0.0842 | 0.5292 | 0.5448 | 0.0321 |
| mean_shift | 96 | -0.0349 | 0.5277 | 0.3104 | 0.1027 |
| ridge_linear | 96 | +0.3165 | 0.6407 | 0.6740 | 0.1847 |

### Run-Preserving Cross-Run Coverage

- Total model-run-condition-donor rows loaded: 450
- Unique `(run_label, cell_type, treatment)` conditions: 25
- Unique `(run_label, cell_type, treatment, donor)` evaluations: 150

### Per-Cytokine Performance (Per Run, Order-Independent)

| run_label | treatment | n_evals | cellgemma_pearson | mean_shift_pearson | ridge_pearson | delta_pearson_vs_mean_shift | delta_pearson_vs_ridge | cellgemma_topk_dir | mean_shift_topk_dir | ridge_topk_dir |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms_panel_v6 | IFNa | 24 | 0.1417 | -0.2561 | -0.1209 | +0.3977 | +0.2625 | 0.8750 | 0.1417 | 0.2792 |
| pilot_v5 | IFNa | 18 | 0.4233 | 0.1965 | 0.1940 | +0.2268 | +0.2294 | 0.9556 | 0.7444 | 0.7111 |
| pilot_v5 | IL2 | 18 | 0.2613 | 0.2545 | 0.3616 | +0.0068 | -0.1003 | 0.8611 | 0.7778 | 0.7222 |
| pilot_v5 | TNFa | 18 | 0.0686 | 0.0710 | 0.3610 | -0.0024 | -0.2924 | 0.5167 | 0.3611 | 0.6333 |
| ms_panel_v6 | IL1B | 24 | 0.1179 | 0.1198 | 0.4788 | -0.0019 | -0.3609 | 0.5833 | 0.4917 | 0.7875 |
| ms_panel_v6 | IL10 | 24 | 0.0352 | -0.0227 | 0.4195 | +0.0579 | -0.3843 | 0.3333 | 0.2500 | 0.8208 |
| ms_panel_v6 | TGFb1 | 24 | 0.0421 | 0.0196 | 0.4886 | +0.0225 | -0.4465 | 0.3875 | 0.3583 | 0.8083 |

### Per-Condition Performance (Per Run, Order-Independent)

| run_label | cell_type | treatment | n_evals | cellgemma_pearson | mean_shift_pearson | ridge_pearson | delta_pearson_vs_mean_shift | delta_pearson_vs_ridge | cellgemma_topk_dir | ridge_topk_dir |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ms_panel_v6 | CD4_Tem | IFNa | 6 | 0.1823 | -0.2719 | -0.2168 | +0.4543 | +0.3991 | 0.9000 | 0.0833 |
| ms_panel_v6 | Treg | IFNa | 6 | 0.1590 | -0.1552 | -0.1237 | +0.3142 | +0.2827 | 0.9000 | 0.1500 |
| pilot_v5 | CD4_Tn | IFNa | 6 | 0.4656 | 0.2423 | 0.2033 | +0.2233 | +0.2623 | 0.9167 | 0.7333 |
| pilot_v5 | CD8_Tn | IFNa | 6 | 0.3602 | 0.1337 | 0.1280 | +0.2265 | +0.2322 | 0.9500 | 0.6833 |
| pilot_v5 | mono | IFNa | 6 | 0.4442 | 0.2137 | 0.2506 | +0.2305 | +0.1936 | 1.0000 | 0.7167 |
| ms_panel_v6 | B_mem | IFNa | 6 | 0.0555 | -0.2081 | -0.1296 | +0.2637 | +0.1851 | 0.7333 | 0.4167 |
| ms_panel_v6 | mono | IFNa | 6 | 0.1698 | -0.3890 | -0.0134 | +0.5588 | +0.1831 | 0.9667 | 0.4667 |
| pilot_v5 | mono | IL2 | 6 | 0.3060 | 0.2552 | 0.2481 | +0.0508 | +0.0580 | 0.8667 | 0.5833 |
| ms_panel_v6 | mono | IL10 | 6 | -0.0247 | -0.3210 | 0.0751 | +0.2964 | -0.0998 | 0.5000 | 0.5667 |
| pilot_v5 | CD4_Tn | IL2 | 6 | 0.2552 | 0.3092 | 0.3944 | -0.0540 | -0.1392 | 0.9000 | 0.7500 |
| ms_panel_v6 | mono | IL1B | 6 | 0.0472 | -0.0835 | 0.2373 | +0.1307 | -0.1901 | 0.6500 | 0.5833 |
| pilot_v5 | CD8_Tn | IL2 | 6 | 0.2227 | 0.1990 | 0.4423 | +0.0237 | -0.2196 | 0.8167 | 0.8333 |
| pilot_v5 | mono | TNFa | 6 | -0.0254 | 0.0253 | 0.2474 | -0.0508 | -0.2729 | 0.3333 | 0.4333 |
| pilot_v5 | CD8_Tn | TNFa | 6 | 0.1478 | 0.1240 | 0.4422 | +0.0238 | -0.2944 | 0.5667 | 0.7833 |
| ms_panel_v6 | mono | TGFb1 | 6 | -0.0610 | -0.2389 | 0.2455 | +0.1779 | -0.3065 | 0.4667 | 0.5500 |
| pilot_v5 | CD4_Tn | TNFa | 6 | 0.0835 | 0.0636 | 0.3935 | +0.0199 | -0.3100 | 0.6500 | 0.6833 |
| ms_panel_v6 | Treg | IL1B | 6 | 0.1826 | 0.2064 | 0.5654 | -0.0238 | -0.3828 | 0.5500 | 0.8333 |
| ms_panel_v6 | B_mem | IL1B | 6 | 0.1300 | 0.1687 | 0.5206 | -0.0386 | -0.3905 | 0.5833 | 0.8667 |
| ms_panel_v6 | Treg | IL10 | 6 | 0.1143 | 0.1064 | 0.5449 | +0.0079 | -0.4306 | 0.2833 | 0.9333 |
| ms_panel_v6 | B_mem | TGFb1 | 6 | 0.0576 | 0.0582 | 0.5107 | -0.0007 | -0.4531 | 0.3667 | 0.8167 |
| ms_panel_v6 | Treg | TGFb1 | 6 | 0.1232 | 0.1581 | 0.5833 | -0.0349 | -0.4602 | 0.4000 | 0.9167 |
| ms_panel_v6 | B_mem | IL10 | 6 | 0.0430 | 0.0782 | 0.5032 | -0.0352 | -0.4602 | 0.3500 | 0.9167 |
| ms_panel_v6 | CD4_Tem | IL1B | 6 | 0.1116 | 0.1876 | 0.5919 | -0.0760 | -0.4803 | 0.5500 | 0.8667 |
| ms_panel_v6 | CD4_Tem | IL10 | 6 | 0.0082 | 0.0455 | 0.5548 | -0.0373 | -0.5467 | 0.2000 | 0.8667 |
| ms_panel_v6 | CD4_Tem | TGFb1 | 6 | 0.0485 | 0.1009 | 0.6149 | -0.0523 | -0.5663 | 0.3167 | 0.9500 |

### Overlapping Condition Sensitivity Audit (Different Leave-One-Out Panels)

Note: Overlapping conditions were evaluated under different training-panel backgrounds and are kept separate rather than silently overwritten.

| cell_type | treatment | run_label | n_donors | cellgemma_pearson | mean_shift_pearson | ridge_pearson |
| --- | --- | --- | --- | --- | --- | --- |
| mono | IFNa | ms_panel_v6 | 6 | 0.1698 | -0.3890 | -0.0134 |
| mono | IFNa | pilot_v5 | 6 | 0.4442 | 0.2137 | 0.2506 |

### Stage 1 Token Reproducibility Across Donors

| run_label | cell_type | treatment | n_donors | top_recurrent_tokens |
| --- | --- | --- | --- | --- |
| ms_panel_v6 | B_mem | IFNa | 6 | +IPO4 (6/6), +LMNB1 (6/6), +MBD6 (6/6), +MT-ND6 (6/6), +RSC1A1 (6/6) |
| ms_panel_v6 | B_mem | IL10 | 6 | -HLA-B (6/6), -TPT1 (6/6), +ANKRD30BL (5/6), -RPL34 (5/6), -RPS27 (5/6) |
| ms_panel_v6 | B_mem | IL1B | 6 | +HFM1 (6/6), -TPT1 (6/6), +ANKRD30BL (5/6), -HLA-B (5/6), -MT-ATP8 (5/6) |
| ms_panel_v6 | B_mem | TGFb1 | 6 | -MT-ATP8 (6/6), -MT-ND4 (6/6), -PTMA (6/6), -RPL19 (6/6), -RPL34 (6/6) |
| ms_panel_v6 | CD4_Tem | IFNa | 6 | +TRANK1 (6/6), -MT-CO1 (6/6), -MT-ND4 (6/6), -RPS6 (6/6), -TPT1 (6/6) |
| ms_panel_v6 | CD4_Tem | IL10 | 6 | -MT-ND4 (6/6), -RPL34 (6/6), -RPLP1 (6/6), -RPS6 (6/6), -TPT1 (6/6) |
| ms_panel_v6 | CD4_Tem | IL1B | 6 | +NPIPB8 (6/6), -HLA-B (6/6), -MT-ND4 (6/6), -PTMA (6/6), -RPL19 (6/6) |
| ms_panel_v6 | CD4_Tem | TGFb1 | 6 | +KCNH7 (5/6), -RPS27 (5/6), +BMAL2 (4/6), +CASP1 (4/6), +ETV7 (4/6) |
| ms_panel_v6 | Treg | IFNa | 6 | -MT-CO1 (6/6), -MT-ND4 (6/6), -RPS6 (6/6), -TPT1 (6/6), +ADAR (5/6) |
| ms_panel_v6 | Treg | IL10 | 6 | +B3GLCT (2/6), +CCDC73 (2/6), +FOSB (2/6), +HLA-G (2/6), +ICAM1 (2/6) |
| ms_panel_v6 | Treg | IL1B | 6 | -RPS6 (4/6), -TPT1 (4/6), +APOL2 (3/6), +DTX3L (3/6), +EPSTI1 (3/6) |
| ms_panel_v6 | Treg | TGFb1 | 6 | +FAM81A (4/6), -AHNAK (4/6), -MT-ND4 (4/6), -RPL11 (4/6), -RPL19 (4/6) |
| ms_panel_v6 | mono | IFNa | 6 | +ABTB2 (6/6), +ANKRD22 (6/6), +CD274 (6/6), +CD38 (6/6), +CXCL11 (6/6) |
| ms_panel_v6 | mono | IL10 | 6 | -CD14 (6/6), -LRRC25 (6/6), -S100A8 (6/6), -S100A9 (6/6), -SRRM2 (6/6) |
| ms_panel_v6 | mono | IL1B | 6 | -CD14 (6/6), -SQSTM1 (6/6), +LRRK2 (5/6), -AHNAK (5/6), -ANPEP (5/6) |
| ms_panel_v6 | mono | TGFb1 | 6 | -CD14 (6/6), +CD274 (5/6), +GLS (5/6), -C5AR1 (5/6), -GPX1 (5/6) |
| pilot_v5 | CD4_Tn | IFNa | 6 | +ADAR (6/6), +APOL6 (6/6), +BCL2L14 (6/6), +CMPK2 (6/6), +DDX60 (6/6) |
| pilot_v5 | CD4_Tn | IL2 | 6 | +ACTR3 (6/6), +ADGRE5 (6/6), +ADTRP (6/6), +AFF1 (6/6), +ALPK1 (6/6) |
| pilot_v5 | CD4_Tn | TNFa | 6 | +ACTB (6/6), +B2M (6/6), +PNRC1 (6/6), +RPL31 (6/6), +RPS12 (6/6) |
| pilot_v5 | CD8_Tn | IFNa | 6 | +DTX3L (6/6), +GBP5 (6/6), +HLA-E (6/6), +TRANK1 (6/6), +UBA7 (6/6) |
| pilot_v5 | CD8_Tn | IL2 | 6 | +ACTR3 (6/6), +ALPK1 (6/6), +APOL1 (6/6), +APOL6 (6/6), +ARAP2 (6/6) |
| pilot_v5 | CD8_Tn | TNFa | 6 | +ACTB (6/6), -HLA-C (6/6), -LENG8 (6/6), -MYH9 (6/6), -OAS2 (6/6) |
| pilot_v5 | mono | IFNa | 6 | +ABI1 (6/6), +ANKRD22 (6/6), +APOL2 (6/6), +ARHGAP25 (6/6), +ATF3 (6/6) |
| pilot_v5 | mono | IL2 | 6 | +ACTR3 (6/6), +APOL4 (6/6), +ATP1B3 (6/6), +BATF3 (6/6), +BCL2L1 (6/6) |
| pilot_v5 | mono | TNFa | 6 | +ACTB (6/6), +ACTR3 (6/6), +B2M (6/6), +CYBB (6/6), +FAR1 (6/6) |

### Framework Decision Boundary

- CellGemma beats the global `mean_shift` baseline on Pearson delta in 15/25 evaluated `(run_label, cell_type, treatment)` conditions, and beats `ridge_linear` in 8/25 conditions.
- Strongest relative CellGemma advantage over `ridge_linear`: `ms_panel_v6 / CD4_Tem / IFNa` (CellGemma Pearson=0.1823, Ridge=-0.2168, delta=+0.3991, CellGemma top-k dir prec=0.9000).
- Largest CellGemma deficit vs `ridge_linear`: `ms_panel_v6 / CD4_Tem / TGFb1` (CellGemma Pearson=0.0485, Ridge=0.6149, delta=-0.5663).
- Methodological note on Phase 1 runs: `IFNa` evaluations came from batch-A donors (`464-479`), whereas `IL1B`, `IL10`, and `TGFb1` evaluations came from batch-B donors (`640-645`); `pilot_v5` ran without the `max_new_tokens=768` limit enforced in `ms_panel_v6`.
- Operational rule for MS target screening: treat CellGemma as informative primarily on `IFNa` interferon-stimulated modules (`MX1`, `OAS2`, `ISG15` appeared in 17/18 `pilot_v5` and 20/24 `ms_panel_v6` `IFNa` Stage 1 outputs for `+MX1`), treat `IL2` separately (where `ridge_linear` beats CellGemma at `0.3616` vs `0.2613`), always calibrate against `mean_shift` via `delta_pearson_vs_mean_shift` (`delta_vs_mean_shift` in Phase 2), and do not rely on raw Stage 1 scores alone for pleiotropic cytokines (`TNFa`, `IL10`, `IL1B`, `TGFb1`) where `ridge_linear` is stronger.

## 2. Phase 2: Human MS Disease-Reversal Screen

All Phase 2 hits are **computational hypotheses only** requiring wet-lab validation before clinical interpretation. Note: across all 17 Panel A drugs, `0/17` passed `safety_gate_pass` (every consensus `mean_delta_vs_mean_shift <= -0.0151`, negative across compartments), and the pyroptosis positive-control probe `Clemastine` ranked `#1` without triggering `pyroptosis_flag` (`False` in all 7 compartments), showing that weak positive or safety-negative scores in uncalibrated zero-shot screens require negative-control validation. Also note Phase 2 used the `tahoe` decoder rather than the `parse` decoder tested in Phase 1.

### Cross-Cohort Consensus Ranking (MS Safety Gate Applied)

| drug_name | category | n_compartments | n_positive_delta_ms | mean_reversal_pearson | min_reversal_pearson | mean_delta_vs_mean_shift | any_pyroptosis_flag | any_tnf_suppression_flag | safety_gate_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clemastine | safety_probe_pyroptosis | 7 | 4 | 0.0248 | -0.0505 | -0.0151 | False | False | False |
| Sirolimus | neuroimmune_repurposing | 7 | 2 | -0.0100 | -0.1974 | -0.0499 | False | False | False |
| Siponimod | approved_ms | 7 | 4 | -0.0538 | -0.3566 | -0.0936 | False | False | False |
| Evobrutinib | cns_btk_inhibitor | 7 | 3 | -0.0731 | -0.2676 | -0.1130 | False | False | False |
| Fingolimod | approved_ms | 7 | 3 | -0.0883 | -0.2409 | -0.1281 | False | False | False |
| Lenalidomide | safety_probe_tnf | 7 | 2 | -0.0896 | -0.2334 | -0.1295 | False | False | False |
| Cladribine | approved_ms | 7 | 2 | -0.0934 | -0.3422 | -0.1333 | False | False | False |
| Minocycline | neuroimmune_repurposing | 7 | 2 | -0.1013 | -0.3790 | -0.1411 | False | False | False |
| Pioglitazone | neuroimmune_repurposing | 7 | 2 | -0.1125 | -0.2742 | -0.1524 | False | False | False |
| Simvastatin | neuroimmune_repurposing | 7 | 2 | -0.1181 | -0.4154 | -0.1580 | False | False | False |
| Tolebrutinib | cns_btk_inhibitor | 7 | 1 | -0.1225 | -0.2376 | -0.1624 | False | False | False |
| Metformin | neuroimmune_repurposing | 7 | 3 | -0.1329 | -0.3751 | -0.1727 | False | False | False |
| Ibudilast | neuroimmune_repurposing | 7 | 2 | -0.1370 | -0.3979 | -0.1768 | False | True | False |
| Teriflunomide | approved_ms | 7 | 3 | -0.1374 | -0.4610 | -0.1773 | False | False | False |
| Monomethyl fumarate | approved_ms | 7 | 2 | -0.1401 | -0.3015 | -0.1799 | False | False | False |
| Baricitinib | jak_inhibitor | 7 | 2 | -0.1568 | -0.3273 | -0.1967 | False | False | False |
| Dimethyl fumarate | approved_ms | 7 | 3 | -0.1884 | -0.4359 | -0.2283 | False | False | False |

### MS Safety Probe Audit (Clemastine & Lenalidomide)

| cohort_label | compartment | drug_name | reversal_pearson | delta_vs_mean_shift | pyroptosis_flag | tnf_suppression_flag |
| --- | --- | --- | --- | --- | --- | --- |
| brain | brain_lesion_macrophage | Clemastine | -0.0505 | +0.0204 | False | False |
| brain | brain_nawm_macrophage | Clemastine | -0.0332 | +0.0029 | False | False |
| csf | B | Clemastine | 0.0336 | -0.0933 | False | False |
| csf | CD4 T | Clemastine | -0.0135 | -0.1687 | False | False |
| csf | CD8 T | Clemastine | 0.0461 | -0.1026 | False | False |
| csf | DC | Clemastine | 0.1097 | +0.0585 | False | False |
| csf | Mono | Clemastine | 0.0812 | +0.1775 | False | False |
| brain | brain_lesion_macrophage | Lenalidomide | -0.0588 | +0.0120 | False | False |
| brain | brain_nawm_macrophage | Lenalidomide | -0.0412 | -0.0051 | False | False |
| csf | B | Lenalidomide | -0.2081 | -0.3350 | False | False |
| csf | CD4 T | Lenalidomide | -0.2334 | -0.3885 | False | False |
| csf | CD8 T | Lenalidomide | -0.1580 | -0.3068 | False | False |
| csf | DC | Lenalidomide | -0.1032 | -0.1545 | False | False |
| csf | Mono | Lenalidomide | 0.1753 | +0.2716 | False | False |

### Cohort `brain` Compartment Breakdown

| compartment | drug_name | category | reversal_pearson | delta_vs_mean_shift | pyroptosis_flag | tnf_suppression_flag |
| --- | --- | --- | --- | --- | --- | --- |
| brain_lesion_macrophage | Ibudilast | neuroimmune_repurposing | -0.0119 | +0.0589 | False | True |
| brain_lesion_macrophage | Evobrutinib | cns_btk_inhibitor | -0.0132 | +0.0576 | False | False |
| brain_lesion_macrophage | Siponimod | approved_ms | -0.0352 | +0.0356 | False | False |
| brain_lesion_macrophage | Fingolimod | approved_ms | -0.0365 | +0.0344 | False | False |
| brain_lesion_macrophage | Simvastatin | neuroimmune_repurposing | -0.0398 | +0.0310 | False | False |
| brain_lesion_macrophage | Monomethyl fumarate | approved_ms | -0.0457 | +0.0251 | False | False |
| brain_lesion_macrophage | Clemastine | safety_probe_pyroptosis | -0.0505 | +0.0204 | False | False |
| brain_lesion_macrophage | Dimethyl fumarate | approved_ms | -0.0511 | +0.0197 | False | False |
| brain_lesion_macrophage | Lenalidomide | safety_probe_tnf | -0.0588 | +0.0120 | False | False |
| brain_lesion_macrophage | Cladribine | approved_ms | -0.0639 | +0.0069 | False | False |
| brain_lesion_macrophage | Teriflunomide | approved_ms | -0.0646 | +0.0062 | False | False |
| brain_lesion_macrophage | Metformin | neuroimmune_repurposing | -0.0682 | +0.0026 | False | False |
| brain_lesion_macrophage | Pioglitazone | neuroimmune_repurposing | -0.0688 | +0.0020 | False | False |
| brain_lesion_macrophage | Minocycline | neuroimmune_repurposing | -0.0785 | -0.0077 | False | False |
| brain_lesion_macrophage | Tolebrutinib | cns_btk_inhibitor | -0.0879 | -0.0171 | False | False |
| brain_lesion_macrophage | Sirolimus | neuroimmune_repurposing | -0.1096 | -0.0388 | False | False |
| brain_lesion_macrophage | Baricitinib | jak_inhibitor | -0.1324 | -0.0616 | False | False |
| brain_nawm_macrophage | Dimethyl fumarate | approved_ms | 0.0023 | +0.0384 | False | False |
| brain_nawm_macrophage | Evobrutinib | cns_btk_inhibitor | -0.0093 | +0.0268 | False | False |
| brain_nawm_macrophage | Fingolimod | approved_ms | -0.0133 | +0.0228 | False | False |
| brain_nawm_macrophage | Baricitinib | jak_inhibitor | -0.0137 | +0.0223 | False | False |
| brain_nawm_macrophage | Metformin | neuroimmune_repurposing | -0.0152 | +0.0209 | False | False |
| brain_nawm_macrophage | Siponimod | approved_ms | -0.0184 | +0.0176 | False | False |
| brain_nawm_macrophage | Minocycline | neuroimmune_repurposing | -0.0210 | +0.0151 | False | False |
| brain_nawm_macrophage | Teriflunomide | approved_ms | -0.0259 | +0.0102 | False | False |
| brain_nawm_macrophage | Clemastine | safety_probe_pyroptosis | -0.0332 | +0.0029 | False | False |
| brain_nawm_macrophage | Simvastatin | neuroimmune_repurposing | -0.0365 | -0.0004 | False | False |
| brain_nawm_macrophage | Ibudilast | neuroimmune_repurposing | -0.0367 | -0.0006 | False | False |
| brain_nawm_macrophage | Lenalidomide | safety_probe_tnf | -0.0412 | -0.0051 | False | False |
| brain_nawm_macrophage | Tolebrutinib | cns_btk_inhibitor | -0.0415 | -0.0054 | False | False |
| brain_nawm_macrophage | Cladribine | approved_ms | -0.0475 | -0.0114 | False | False |
| brain_nawm_macrophage | Pioglitazone | neuroimmune_repurposing | -0.0533 | -0.0172 | False | False |
| brain_nawm_macrophage | Sirolimus | neuroimmune_repurposing | -0.0787 | -0.0427 | False | False |
| brain_nawm_macrophage | Monomethyl fumarate | approved_ms | -0.1144 | -0.0783 | False | False |

### Cohort `csf` Compartment Breakdown

| compartment | drug_name | category | reversal_pearson | delta_vs_mean_shift | pyroptosis_flag | tnf_suppression_flag |
| --- | --- | --- | --- | --- | --- | --- |
| B | Clemastine | safety_probe_pyroptosis | 0.0336 | -0.0933 | False | False |
| B | Evobrutinib | cns_btk_inhibitor | -0.0630 | -0.1899 | False | False |
| B | Cladribine | approved_ms | -0.1124 | -0.2392 | False | False |
| B | Metformin | neuroimmune_repurposing | -0.1717 | -0.2985 | False | False |
| B | Sirolimus | neuroimmune_repurposing | -0.1974 | -0.3243 | False | False |
| B | Lenalidomide | safety_probe_tnf | -0.2081 | -0.3350 | False | False |
| B | Fingolimod | approved_ms | -0.2365 | -0.3634 | False | False |
| B | Tolebrutinib | cns_btk_inhibitor | -0.2376 | -0.3645 | False | False |
| B | Baricitinib | jak_inhibitor | -0.2597 | -0.3866 | False | False |
| B | Teriflunomide | approved_ms | -0.2648 | -0.3917 | False | False |
| B | Pioglitazone | neuroimmune_repurposing | -0.2742 | -0.4011 | False | False |
| B | Monomethyl fumarate | approved_ms | -0.3015 | -0.4284 | False | False |
| B | Dimethyl fumarate | approved_ms | -0.3074 | -0.4343 | False | False |
| B | Siponimod | approved_ms | -0.3566 | -0.4834 | False | False |
| B | Minocycline | neuroimmune_repurposing | -0.3790 | -0.5059 | False | False |
| B | Ibudilast | neuroimmune_repurposing | -0.3979 | -0.5247 | False | False |
| B | Simvastatin | neuroimmune_repurposing | -0.4154 | -0.5423 | False | False |
| CD4 T | Sirolimus | neuroimmune_repurposing | 0.0202 | -0.1350 | False | False |
| CD4 T | Clemastine | safety_probe_pyroptosis | -0.0135 | -0.1687 | False | False |
| CD4 T | Simvastatin | neuroimmune_repurposing | -0.0534 | -0.2086 | False | False |
| CD4 T | Pioglitazone | neuroimmune_repurposing | -0.0545 | -0.2096 | False | False |
| CD4 T | Ibudilast | neuroimmune_repurposing | -0.1293 | -0.2845 | False | False |
| CD4 T | Minocycline | neuroimmune_repurposing | -0.1336 | -0.2887 | False | False |
| CD4 T | Siponimod | approved_ms | -0.1563 | -0.3115 | False | False |
| CD4 T | Tolebrutinib | cns_btk_inhibitor | -0.2021 | -0.3573 | False | False |
| CD4 T | Lenalidomide | safety_probe_tnf | -0.2334 | -0.3885 | False | False |
| CD4 T | Fingolimod | approved_ms | -0.2409 | -0.3960 | False | False |
| CD4 T | Evobrutinib | cns_btk_inhibitor | -0.2676 | -0.4228 | False | False |
| CD4 T | Monomethyl fumarate | approved_ms | -0.2824 | -0.4375 | False | False |
| CD4 T | Baricitinib | jak_inhibitor | -0.3273 | -0.4824 | False | False |
| CD4 T | Cladribine | approved_ms | -0.3422 | -0.4973 | False | False |
| CD4 T | Metformin | neuroimmune_repurposing | -0.3751 | -0.5302 | False | False |
| CD4 T | Dimethyl fumarate | approved_ms | -0.3936 | -0.5487 | False | False |
| CD4 T | Teriflunomide | approved_ms | -0.4610 | -0.6161 | False | False |
| CD8 T | Sirolimus | neuroimmune_repurposing | 0.2688 | +0.1200 | False | False |
| CD8 T | Clemastine | safety_probe_pyroptosis | 0.0461 | -0.1026 | False | False |
| CD8 T | Minocycline | neuroimmune_repurposing | 0.0174 | -0.1314 | False | False |
| CD8 T | Cladribine | approved_ms | -0.0035 | -0.1523 | False | False |
| CD8 T | Siponimod | approved_ms | -0.0446 | -0.1934 | False | False |
| CD8 T | Evobrutinib | cns_btk_inhibitor | -0.0586 | -0.2073 | False | False |
| CD8 T | Teriflunomide | approved_ms | -0.0593 | -0.2080 | False | False |
| CD8 T | Fingolimod | approved_ms | -0.1393 | -0.2881 | False | False |
| CD8 T | Simvastatin | neuroimmune_repurposing | -0.1464 | -0.2952 | False | False |
| CD8 T | Baricitinib | jak_inhibitor | -0.1506 | -0.2994 | False | False |
| CD8 T | Lenalidomide | safety_probe_tnf | -0.1580 | -0.3068 | False | False |
| CD8 T | Tolebrutinib | cns_btk_inhibitor | -0.1637 | -0.3125 | False | False |
| CD8 T | Pioglitazone | neuroimmune_repurposing | -0.2053 | -0.3541 | False | False |
| CD8 T | Metformin | neuroimmune_repurposing | -0.2331 | -0.3819 | False | False |
| CD8 T | Monomethyl fumarate | approved_ms | -0.2628 | -0.4116 | False | False |
| CD8 T | Ibudilast | neuroimmune_repurposing | -0.2661 | -0.4149 | False | False |
| CD8 T | Dimethyl fumarate | approved_ms | -0.4359 | -0.5847 | False | False |
| DC | Clemastine | safety_probe_pyroptosis | 0.1097 | +0.0585 | False | False |
| DC | Siponimod | approved_ms | 0.1065 | +0.0552 | False | False |
| DC | Fingolimod | approved_ms | -0.0690 | -0.1203 | False | False |
| DC | Lenalidomide | safety_probe_tnf | -0.1032 | -0.1545 | False | False |
| DC | Sirolimus | neuroimmune_repurposing | -0.1685 | -0.2197 | False | False |
| DC | Monomethyl fumarate | approved_ms | -0.1747 | -0.2260 | False | False |
| DC | Teriflunomide | approved_ms | -0.2053 | -0.2566 | False | False |
| DC | Tolebrutinib | cns_btk_inhibitor | -0.2066 | -0.2579 | False | False |
| DC | Pioglitazone | neuroimmune_repurposing | -0.2135 | -0.2648 | False | False |
| DC | Dimethyl fumarate | approved_ms | -0.2174 | -0.2687 | False | False |
| DC | Evobrutinib | cns_btk_inhibitor | -0.2401 | -0.2914 | False | False |
| DC | Ibudilast | neuroimmune_repurposing | -0.2403 | -0.2916 | False | False |
| DC | Simvastatin | neuroimmune_repurposing | -0.2554 | -0.3067 | False | False |
| DC | Cladribine | approved_ms | -0.2588 | -0.3101 | False | False |
| DC | Metformin | neuroimmune_repurposing | -0.2622 | -0.3135 | False | False |
| DC | Baricitinib | jak_inhibitor | -0.2841 | -0.3354 | False | False |
| DC | Minocycline | neuroimmune_repurposing | -0.3125 | -0.3638 | False | False |
| Mono | Monomethyl fumarate | approved_ms | 0.2008 | +0.2971 | False | False |
| Mono | Minocycline | neuroimmune_repurposing | 0.1983 | +0.2945 | False | False |
| Mono | Metformin | neuroimmune_repurposing | 0.1953 | +0.2916 | False | False |
| Mono | Sirolimus | neuroimmune_repurposing | 0.1951 | +0.2913 | False | False |
| Mono | Lenalidomide | safety_probe_tnf | 0.1753 | +0.2716 | False | False |
| Mono | Cladribine | approved_ms | 0.1744 | +0.2707 | False | False |
| Mono | Evobrutinib | cns_btk_inhibitor | 0.1401 | +0.2364 | False | False |
| Mono | Siponimod | approved_ms | 0.1282 | +0.2245 | False | False |
| Mono | Ibudilast | neuroimmune_repurposing | 0.1234 | +0.2197 | False | False |
| Mono | Simvastatin | neuroimmune_repurposing | 0.1200 | +0.2163 | False | False |
| Mono | Teriflunomide | approved_ms | 0.1190 | +0.2153 | False | False |
| Mono | Fingolimod | approved_ms | 0.1174 | +0.2137 | False | False |
| Mono | Dimethyl fumarate | approved_ms | 0.0840 | +0.1803 | False | False |
| Mono | Pioglitazone | neuroimmune_repurposing | 0.0819 | +0.1782 | False | False |
| Mono | Tolebrutinib | cns_btk_inhibitor | 0.0816 | +0.1779 | False | False |
| Mono | Clemastine | safety_probe_pyroptosis | 0.0812 | +0.1775 | False | False |
| Mono | Baricitinib | jak_inhibitor | 0.0700 | +0.1662 | False | False |

## 3. Stage 5: Anchored Negative-Control Validation on GSE163005 CSF (52 Real GPU Evals)

To test whether `google/cellgemma-e4b` actually separates genuine MS/CNS drugs from everyday non-MS compounds, we evaluated `panel_b_anchored` (`26` compounds = `4` top Panel A CSF anchors + `5` negative controls + `17` frontier CNS/MS molecules) on raw 10x UMI counts from human CSF cohort `GSE163005` (`MS` vs `IIH` controls; `GSE163005` is one of the underlying cohorts integrated into `Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad`, reprocessed here directly from raw counts with `MS`/`IIH` labels and `mono1`/`CD8` clustering instead of `X:precomputed_log1p_mean`) via `run_ms_phase2_panelb_gse163005_gpu` Version 2 (`GPU T4 x2`, `--load-in-4bit --dtype float32 --max-new-tokens 768`). After excluding `COVID`, `VE`, and unannotated barcodes and subsetting to `--cell-types mono1,CD8` (`85,418` matrix columns / `80,919` annotated barcodes -> `15,765` retained `mono1`+`CD8` cells; `92,163,693` total MatrixMarket entries scanned across the full `85,418`-column matrix; `19,061 / 19,720` decoder genes matched), compartment sizes were `mono1` (`2,359 MS` / `2,750 IIH`, `mean_shift_pearson = -0.0799`) and `CD8` (`5,730 MS` / `4,926 IIH`, `mean_shift_pearson = -0.0586`). Script execution completed in `5,698.6s` with all 52 predictions and metrics saved cleanly (a final notebook display cell failed on `In [5]` due to `sys.path` after all CSV/JSON/JSONL artifacts were written).

### 3.1 Negative-Control Separation Summary

| Compartment | Group (n) | Mean `reversal_pearson` | Beat Neg Mean | Beat Neg Max | Mann-Whitney vs Neg (`two-sided p`) | Interpretation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `mono1` | Negative controls (`5`) | `0.0928` (`std 0.0301`, max `0.1278`) | - | - | - | High false-positive baseline |
| `mono1` | Panel A anchors (`4`) | `0.0993` | `2/4` | `1/4` | `U=11.0`, `p=0.9048` | No separation from controls |
| `mono1` | Frontier CNS/MS (`17`) | `0.0747` | `7/17` | `2/17` | `U=36.0`, `p=0.6486` | No separation (`All 21`: `p=0.7526`) |
| `CD8` | Negative controls (`5`) | `-0.0976` (`std 0.0342`, max `-0.0694`) | - | - | - | Below-zero baseline |
| `CD8` | Panel A anchors (`4`) | `-0.0862` | `3/4` | `1/4` | `U=12.0`, `p=0.7302` | `Sirolimus` collapsed (`14` genes) |
| `CD8` | Frontier CNS/MS (`17`) | `-0.0645` | `14/17` | `11/17` | `U=67.0`, `p=0.0583` (`p_greater=0.0292`) | Borderline shift, all `r < 0` |

Key negative findings:
1. **`mono1` fails negative-control specificity (`p = 0.7526`):** All `26` drugs beat `mean_shift_pearson` (`delta_vs_mean_shift` `+0.0396` to `+0.2445`), including all 5 negative controls. `Caffeine` ranked `#4` (`r = 0.1278`), ahead of `Monomethyl fumarate` (`#9`, `r = 0.1040`), `Minocycline` (`#15`, `r = 0.0814`), and `Sirolimus` (`#18`, `r = 0.0639`). Overall `complement_c1q_mean_lfc` did not separate the `21` test compounds (`-0.1940`) from the `5` negative controls (`-0.2100`, `U=60.5`, `two-sided p = 0.6154`, one-sided `p_less = 0.7154`), though `5/21` test compounds (`Omaveloxolone -0.5332`, `Sulforaphane -0.5305`, `Monomethyl fumarate -0.5271`, `Masitinib -0.5108`, `Pexidartinib -0.5045`) vs `0/5` negative controls reached `complement_c1q_mean_lfc < -0.50` and were the only `mono1` compounds emitting all three `-C1QA`, `-C1QB`, and `-C1QC` tokens. Safety-gate note: in `mono1`, `Omaveloxolone` failed the TNF-suppression safety gate (`tnf_suppression_flag = True`, `tnf_axis_mean_lfc = -0.0680`), and `Everolimus` failed the pyroptosis safety gate (`pyroptosis_flag = True`, `pyroptosis_mean_lfc = +0.0532`).
2. **`CD8` yields zero positive reversal (`r < 0`; max `-0.0010`, unrounded `-0.000955`):** While `17` frontier compounds shifted higher than the `5` negative controls (`Mann-Whitney U = 67.0`, `two-sided p = 0.0583`, `p_greater = 0.0292`) and `11/17` scored above `Omeprazole` (`-0.0694`), every compound stayed negative (`Torin 1 -0.0010`, `Sulforaphane -0.0255`, `Remibrutinib -0.0304`), and `Sirolimus` dropped from `r = +0.2688` (Muenster `CD8 T`) to `r = -0.0537` (`14` emitted genes).
3. **Weak pipeline consistency against Muenster integration and shared baseline tokens:** Across the 4 shared Panel A anchors between integrated Muenster CSF (`X:precomputed_log1p_mean`) and raw-count `GSE163005` reprocessing (`14,302` vs `19,061` matched genes), correlation was non-significant (`Mono`/`mono1` `Spearman r = 0.4000`, `p = 0.6000`, `Pearson r = -0.0594`, `p = 0.9406`, partly reflecting compressed Muenster `Mono` anchor variance `[0.1951, 0.2008]`; `CD8 T`/`CD8` `Spearman r = 0.2000`, `p = 0.8000`; note `n = 4` has zero power at `alpha = 0.05` since minimum two-sided Spearman `p = 2/4! = 0.0833`). In `mono1`, all 5 negative controls shared `64` gene symbols (`61` with identical `+/-` sign) and all 26 drugs shared `10` MHC/ribosomal/housekeeping gene symbols (`9` with identical `+/-` sign: `+B2M`, `+HLA-A`, `+HLA-B`, `+HLA-C`, `-RPL21`, `-RPL26`, `-RPL36A`, `-RPL41`, `-RPS29`; `ACTB` was `+ACTB` in 25 drugs and `-ACTB` in `Valproic acid`), explaining why unrelated drugs appear to "reverse" MS monocyte profiles relative to a naive `mean_shift` baseline.

Conclusion: In `GSE163005`, zero-shot `google/cellgemma-e4b` fails the negative-control benchmark for MS target prioritization. It is a useful benchmark object demonstrating why naive `mean_shift` baselines and uncalibrated transcriptomic reversal scores produce false positives, rather than a standalone therapy discovery filter.

### 3.2 Full `GSE163005` Anchored Panel B Table (`52` Evals)

| Compartment | Rank | Drug | Role | `reversal_pearson` | `delta_vs_mean_shift` | `complement_c1q_mean_lfc` | `pyroptosis_flag` | `tnf_suppression_flag` |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `mono1` | 1 | Masitinib | frontier (`progressive_ms_frontier`) | 0.1647 | +0.2445 | -0.5108 | False | False |
| `mono1` | 2 | Sulforaphane | frontier (`nrf2_activator`) | 0.1479 | +0.2278 | -0.5305 | False | False |
| `mono1` | 3 | Metformin | anchor (`neuroimmune_repurposing`) | 0.1479 | +0.2277 | -0.3596 | False | False |
| `mono1` | 4 | Caffeine | `negative_control` | 0.1278 | +0.2077 | -0.3591 | False | False |
| `mono1` | 5 | Pexidartinib | frontier (`progressive_ms_frontier`) | 0.1216 | +0.2014 | -0.5045 | False | False |
| `mono1` | 6 | Torin 1 | frontier (`mtor_rapalog`) | 0.1157 | +0.1955 | -0.1430 | False | False |
| `mono1` | 7 | Alpha-lipoic acid | frontier (`neuroprotection_repurposing`) | 0.1087 | +0.1885 | -0.1732 | False | False |
| `mono1` | 8 | Ruxolitinib | frontier (`tyk2_jak_ifn`) | 0.1044 | +0.1843 | -0.1510 | False | False |
| `mono1` | 9 | Monomethyl fumarate | anchor (`approved_ms`) | 0.1040 | +0.1839 | -0.5271 | False | False |
| `mono1` | 10 | Acetaminophen | `negative_control` | 0.1031 | +0.1829 | -0.1743 | False | False |
| `mono1` | 11 | Omaveloxolone | frontier (`nrf2_activator`) | 0.0988 | +0.1787 | -0.5332 | False | True |
| `mono1` | 12 | Aspirin | `negative_control` | 0.0984 | +0.1783 | 0.0000 | False | False |
| `mono1` | 13 | Fenebrutinib | frontier (`cns_btk_inhibitor`) | 0.0908 | +0.1706 | -0.3269 | False | False |
| `mono1` | 14 | Omeprazole | `negative_control` | 0.0894 | +0.1692 | -0.1753 | False | False |
| `mono1` | 15 | Minocycline | anchor (`neuroimmune_repurposing`) | 0.0814 | +0.1613 | 0.0000 | False | False |
| `mono1` | 16 | Everolimus | frontier (`mtor_rapalog`) | 0.0800 | +0.1598 | 0.0000 | True | False |
| `mono1` | 17 | Bexarotene | frontier (`neuroprotection_repurposing`) | 0.0642 | +0.1441 | -0.1815 | False | False |
| `mono1` | 18 | Sirolimus | anchor (`neuroimmune_repurposing`) | 0.0639 | +0.1438 | 0.0000 | False | False |
| `mono1` | 19 | Tofacitinib | frontier (`tyk2_jak_ifn`) | 0.0526 | +0.1325 | 0.0000 | False | False |
| `mono1` | 20 | Remibrutinib | frontier (`cns_btk_inhibitor`) | 0.0466 | +0.1265 | 0.0000 | False | False |
| `mono1` | 21 | Deucravacitinib | frontier (`tyk2_jak_ifn`) | 0.0457 | +0.1256 | 0.0000 | False | False |
| `mono1` | 22 | Atenolol | `negative_control` | 0.0453 | +0.1252 | -0.3414 | False | False |
| `mono1` | 23 | Valproic acid | frontier (`neuroprotection_repurposing`) | 0.0417 | +0.1216 | -0.1328 | False | False |
| `mono1` | 24 | Necrostatin-1 | frontier (`progressive_ms_frontier`) | 0.0280 | +0.1079 | 0.0000 | False | False |
| `mono1` | 25 | MCC950 | frontier (`progressive_ms_frontier`) | -0.0009 | +0.0790 | 0.0000 | False | False |
| `mono1` | 26 | Temsirolimus | frontier (`mtor_rapalog`) | -0.0402 | +0.0396 | 0.0000 | False | False |
| `CD8` | 1 | Torin 1 | frontier (`mtor_rapalog`) | -0.0010 | +0.0576 | -0.0088 | False | False |
| `CD8` | 2 | Sulforaphane | frontier (`nrf2_activator`) | -0.0255 | +0.0331 | +0.1009 | False | False |
| `CD8` | 3 | Remibrutinib | frontier (`cns_btk_inhibitor`) | -0.0304 | +0.0282 | 0.0000 | False | False |
| `CD8` | 4 | Ruxolitinib | frontier (`tyk2_jak_ifn`) | -0.0527 | +0.0059 | 0.0000 | False | False |
| `CD8` | 5 | Deucravacitinib | frontier (`tyk2_jak_ifn`) | -0.0528 | +0.0058 | 0.0000 | False | False |
| `CD8` | 6 | Sirolimus | anchor (`neuroimmune_repurposing`) | -0.0537 | +0.0049 | 0.0000 | False | False |
| `CD8` | 7 | Alpha-lipoic acid | frontier (`neuroprotection_repurposing`) | -0.0562 | +0.0024 | 0.0000 | False | False |
| `CD8` | 8 | Pexidartinib | frontier (`progressive_ms_frontier`) | -0.0562 | +0.0024 | 0.0000 | False | False |
| `CD8` | 9 | Tofacitinib | frontier (`tyk2_jak_ifn`) | -0.0567 | +0.0019 | 0.0000 | False | False |
| `CD8` | 10 | Masitinib | frontier (`progressive_ms_frontier`) | -0.0572 | +0.0014 | 0.0000 | False | False |
| `CD8` | 11 | MCC950 | frontier (`progressive_ms_frontier`) | -0.0594 | -0.0008 | 0.0000 | False | False |
| `CD8` | 12 | Fenebrutinib | frontier (`cns_btk_inhibitor`) | -0.0602 | -0.0016 | 0.0000 | False | False |
| `CD8` | 13 | Omeprazole | `negative_control` | -0.0694 | -0.0108 | 0.0000 | False | False |
| `CD8` | 14 | Monomethyl fumarate | anchor (`approved_ms`) | -0.0695 | -0.0109 | 0.0000 | False | False |
| `CD8` | 15 | Aspirin | `negative_control` | -0.0708 | -0.0122 | +0.0480 | False | False |
| `CD8` | 16 | Everolimus | frontier (`mtor_rapalog`) | -0.0769 | -0.0183 | 0.0000 | False | False |
| `CD8` | 17 | Bexarotene | frontier (`neuroprotection_repurposing`) | -0.0772 | -0.0186 | 0.0000 | False | False |
| `CD8` | 18 | Omaveloxolone | frontier (`nrf2_activator`) | -0.0806 | -0.0220 | 0.0000 | False | False |
| `CD8` | 19 | Caffeine | `negative_control` | -0.0878 | -0.0292 | 0.0000 | False | False |
| `CD8` | 20 | Metformin | anchor (`neuroimmune_repurposing`) | -0.0916 | -0.0330 | 0.0000 | False | False |
| `CD8` | 21 | Acetaminophen | `negative_control` | -0.1081 | -0.0495 | 0.0000 | False | False |
| `CD8` | 22 | Valproic acid | frontier (`neuroprotection_repurposing`) | -0.1113 | -0.0527 | 0.0000 | False | False |
| `CD8` | 23 | Necrostatin-1 | frontier (`progressive_ms_frontier`) | -0.1135 | -0.0548 | 0.0000 | False | False |
| `CD8` | 24 | Temsirolimus | frontier (`mtor_rapalog`) | -0.1295 | -0.0709 | +0.0124 | False | False |
| `CD8` | 25 | Minocycline | anchor (`neuroimmune_repurposing`) | -0.1300 | -0.0714 | +0.0524 | False | False |
| `CD8` | 26 | Atenolol | `negative_control` | -0.1520 | -0.0934 | +0.0721 | False | False |

---

## 4. Stage 6-7: Precision (`float32` vs. `4-bit`), Contrastive Calibration, Donor Bootstrap, and Full `26`-Drug `4`-Seed Ablations (`GSE163005`, `180` GPU Evals)

1. **LOO Contrastive Negative-Control Calibration (`contrastive_52`, CPU rescoring on all `52` Stage 5 LFCs):**
   - Test drugs subtract the full `5`-drug negative-control LFC centroid; negative controls subtract the `4`-drug leave-one-out centroid (`compute_contrastive_reversal_scores`).
   - `mono1`: `AUC = 0.4190` (`U = 44.0`, two-sided `p = 0.6134`); top ranked were `Masitinib` (`+0.0912`), `Caffeine` (`+0.0628`, `#2`), `Metformin` (`+0.0609`), and `Sulforaphane` (`+0.0466`).
   - `CD8`: `AUC = 0.6857` (`U = 72.0`, two-sided `p = 0.2242`), flipping top candidates positive (`Sirolimus` `+0.1073` `#1`, `Remibrutinib` `+0.1071`, `Torin 1` `+0.1008`, `Deucravacitinib` `+0.1004`, `Sulforaphane` `+0.0999`, `Ruxolitinib` `+0.0934`), above `Caffeine` (`+0.0523`) and `Acetaminophen` (`-0.0328`).
2. **Stratified Patient-Level Bootstraps (`patient_bootstrap.json` & `patient_bootstrap_4seed.json`, `1,000` resamples across `9` MS vs. `9` IIH patients):**
   - **Stage 5 (`1`-seed) `mono1`** (`2,359` MS [`12` to `1,788`/p], `2,750` IIH [`1` to `676`/p]): raw `AUC = 0.438` (`95% CI 0.352-0.590`), contrastive `AUC = 0.438` (`95% CI 0.352-0.590`); `0/26` drugs cleared zero (`95%` CI). `Caffeine` beat `MMF` in `83.9%` raw (`84.2%` contr), `Minocycline` in `87.6%` (`84.7%`), `Metformin` in `28.1%` (`51.6%`), and `Sirolimus` in `87.1%` (`86.3%`).
   - **Stage 5 (`1`-seed) `CD8`** (`5,730` MS [`307` to `1,605`/p], `4,926` IIH [`90` to `2,474`/p]): raw `AUC = 0.657` (`95% CI 0.486-0.810`), contrastive `AUC = 0.638` (`95% CI 0.476-0.752`). Six test drugs (`Remibrutinib` `[+0.0156, +0.1234]`, `Torin 1` `[+0.0142, +0.1191]`, `Deucravacitinib` `[+0.0007, +0.1318]`, `Ruxolitinib` `[+0.0130, +0.1214]`, `Pexidartinib` `[+0.0134, +0.0684]`, `Monomethyl fumarate` `[+0.0180, +0.0568]`) plus `Caffeine` (`[+0.0211, +0.0590]`) cleared zero (`95%` contrastive CI). Raw `Caffeine` beat `MMF` in `2.6%` and `Sirolimus` in `24.3%`; contrastive `Caffeine` beat `MMF` in `63.6%`, `Metformin` in `99.2%`, `Minocycline` in `89.1%`, and `Sirolimus` in `17.6%`.
   - **`4`-Seed LFC-Averaged Ensemble (`ensemble_4seed` -> `patient_bootstrap_4seed.json`, `n=26`):**
     - `mono1`: point `raw AUC = 0.5238` (`p = 0.8998`), point `contr AUC = 0.5048` (`p = 1.0000`); donor boot `raw AUC = 0.543` (`[0.371, 0.686]`), `contr AUC = 0.543` (`[0.352, 0.695]`); `0/26` drugs cleared zero (`95%` CI). Top contrastive: `Metformin` (`+0.1067`, `[-0.0560, +0.1525]`), `Torin 1` (`+0.1041`, `[-0.0534, +0.1895]`), `MMF` (`+0.0794`, `[-0.0706, +0.1113]`), `Masitinib` (`+0.0641`), `Everolimus` (`+0.0638`), `Caffeine` (`+0.0448`). Contrastive `Caffeine` beat `MMF` `25.4%`, `Minocycline` `71.1%`, `Metformin` `15.6%`, `Sirolimus` `79.1%`.
     - `CD8`: point `raw AUC = 0.6000` (`p = 0.5270`), point `contr AUC = 0.6286` (`p = 0.4095`); donor boot `raw AUC = 0.581` (`[0.476, 0.648]`), `contr AUC = 0.600` (`[0.505, 0.686]`). Sole drug clearing zero (`95%` contrastive CI): `Torin 1` (`+0.1133`, `[+0.0203, +0.1427]`), ahead of `Masitinib` (`+0.1120`, `[-0.0104, +0.1546]`), `Fenebrutinib` (`+0.1111`), and `Omeprazole [NC]` (`+0.0984`). Contrastive `Caffeine` beat `MMF` `49.9%`, `Metformin` `97.3%`, `Minocycline` `73.4%`, `Sirolimus` `17.5%`.
3. **Unquantized Full `float32` vs. `4-bit` NF4 Greedy (`T = 0.0`, `11` Core `mono1` + `CD8` `Sirolimus`, `24` GPU Evals):**
   - Moving `Gemma4TextScaledWordEmbedding`'s non-persistent `embed_scale` buffer to CPU alongside offloaded `embed_tokens_per_layer` (`ple_exec_device=cpu`, `vram=[gpu0=9.86GB gpu1=8.92GB]`) enabled clean full-`float32` execution on `2x T4`.
   - Full `float32` yielded `mono1` `raw AUC = 0.5000` (`p = 1.0000`), `contr AUC = 0.5667` (`p = 0.7922`), ranking negative controls `Caffeine` `#1` (`+0.1582` raw / `+0.1278` contr) and `Atenolol` `#3` (`+0.1129` / `+0.1030`), with `CD8` `Sirolimus` at `-0.0545` (vs. `4-bit` `-0.0521`). Greedy `FP32` vs. `4-bit` rankings diverged (`Pearson r = -0.2837`, `Spearman rho = -0.0727` raw; `r = -0.4179`, `rho = -0.1455` contr) due to C1q token-branch flips (`Caffeine` `-0.5365` in `FP32` vs. `-0.1759` in `4-bit`; `Acetaminophen` `0.0000` in `FP32` vs. `-0.5374` in `4-bit`).

| Drug (`mono1`, `n=11`) | Category | `FP32` Raw (`T=0`) | `4-bit` Raw (`T=0`) | `FP32` Contr | `4-bit` Contr | `FP32` C1Q | `4-bit` C1Q |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Caffeine | `negative_control` | +0.1582 | +0.0867 | +0.1278 | +0.0215 | -0.5365 | -0.1759 |
| Metformin | `neuroimmune_repurposing` | +0.1469 | +0.0836 | +0.1208 | -0.0129 | 0.0000 | -0.5357 |
| Atenolol | `negative_control` | +0.1129 | -0.0135 | +0.1030 | -0.1526 | -0.5376 | 0.0000 |
| Sulforaphane | `nrf2_activator` | +0.0540 | +0.0910 | +0.0004 | +0.0236 | -0.5328 | -0.1810 |
| Monomethyl fumarate | `approved_ms` | +0.0392 | +0.0760 | -0.0224 | -0.0014 | -0.5336 | -0.3541 |
| Aspirin | `negative_control` | +0.0361 | +0.1173 | -0.0408 | +0.0690 | +0.2669 | -0.1785 |
| Masitinib | `progressive_ms_frontier` | +0.0296 | +0.1303 | -0.0273 | +0.0662 | 0.0000 | -0.5360 |
| Minocycline | `neuroimmune_repurposing` | +0.0287 | +0.0532 | -0.0292 | -0.0325 | 0.0000 | -0.1280 |
| Omeprazole | `negative_control` | -0.0033 | +0.0563 | -0.0735 | -0.0347 | -0.5335 | -0.1614 |
| Sirolimus | `neuroimmune_repurposing` | -0.0150 | +0.0396 | -0.0785 | -0.0489 | -0.1968 | -0.3280 |
| Acetaminophen | `negative_control` | -0.0368 | +0.1565 | -0.1354 | +0.0977 | 0.0000 | -0.5374 |

4. **Full `26`-Drug `4`-Seed Sampling (`Stage 5` + `seed_101_full`, `seed_202_full`, `seed_303_full`, `120` New Prompts -> `501` Total GPU Evals):**
   - Expanding from the initial `n = 11` core slice (`4`-seed score-avg `AUC = 0.7000` raw / `0.7667` contr, `p = 0.1775`) to all `26` compounds across both compartments showed weak single-seed rank consistency (`mono1` mean pairwise `rho = 0.3305` raw [`0.1118` to `0.5350`] / `0.2859` contr; `CD8` mean `rho = 0.1054` raw [`-0.0899` to `+0.3880`] / `0.0027` contr) and null `mono1` `4`-seed separation.

| Run (`n=26` Full Panel) | `mono1` `#1` Raw (`r`) | `mono1` Raw `AUC` (`p`) | `mono1` Contr `AUC` (`p`) | `CD8` `#1` Contr (`r`) | `CD8` Raw `AUC` (`p`) | `CD8` Contr `AUC` (`p`) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `Stage 5` (`T=0.7`) | `Masitinib` (`+0.1647`) | `0.4476` (`0.7526`) | `0.4190` (`0.6134`) | `Sirolimus` (`+0.1073`) | `0.7524` (`0.0913`) | `0.6857` (`0.2242`) |
| `seed_101_full` (`T=0.7`) | `Torin 1` (`+0.1729`) | `0.4667` (`0.8501`) | `0.5143` (`0.9498`) | `Torin 1` (`+0.1317`) | `0.5810` (`0.6134`) | `0.5333` (`0.8501`) |
| `seed_202_full` (`T=0.7`) | `Remibrutinib` (`+0.1575`) | `0.4952` (`1.0000`) | `0.4667` (`0.8501`) | `Caffeine` (`+0.0770`) | `0.3905` (`0.4861`) | `0.3238` (`0.2503`) |
| `seed_303_full` (`T=0.7`) | `Pexidartinib` (`+0.1628`) | `0.6571` (`0.3083`) | `0.6286` (`0.4095`) | `Atenolol` (`+0.1387`) | `0.6381` (`0.3739`) | `0.6286` (`0.4095`) |
| `4`-Seed Score-Avg (`T=0.7`) | `Torin 1` (`+0.1424`) | `0.4762` (`0.8998`) | `0.5143` (`0.9498`) | `Torin 1` (`+0.0792`) | `0.6190` (`0.4469`) | `0.6286` (`0.4095`) |
| `4`-Seed LFC Ensemble | `Torin 1` (`+0.1658`) | `0.5238` (`0.8998`) | `0.5048` (`1.0000`) | `Torin 1` (`+0.1133`) | `0.6000` (`0.5270`) | `0.6286` (`0.4095`) |

---

## 5. Multi-Cohort Expansion, Prompt Ablation, Cross-Decoder Audit, and Wet-Lab LINCS L1000 Comparator (`148` Additional GPU Evals -> `649` Total)

To resolve whether small cohort size (`18` CSF donors), prompt SMILES vs. name conditioning, `tahoe` decoder specialization, or model-wide virtual-cell limits explained the `GSE163005` negative-control failures, we ran two additional Kaggle `GPU T4 x2` jobs (`run-ms-upgrades-a-gpu` [`96` GPU evals] and `run-ms-upgrades-b-gpu` [`52` GPU evals], `--load-in-4bit --dtype float32 --temperature 0.0`) plus the wet-lab `LINCS L1000` (`l1000_mean_cp`) comparator (`scripts/run_l1000_comparator.py`).

### 5.1 Prompt Ablation (`GSE163005` `mono1`, `11` Core Compounds, `T=0.0`, `tahoe`)

- **`smiles_only` (`Compound_01..11` + real SMILES):** `mean LFC cosine = 0.7394` vs. `full` (`raw AUC = 0.2667`, `p = 0.2468`; `contr AUC = 0.2333`, `p = 0.1775`; `Spearman rho vs full = 0.3364`, `p = 0.3118`; `offdiag cosine = 0.5997`).
- **`swapped_smiles` (real names + cyclically shifted SMILES):** Predicted LFCs tracked the **SMILES donor drug** (`mean cosine = 0.6821`) more strongly than the original name (`mean cosine = 0.4885`), scrambling rank correlation against `full` (`rho = -0.0091`, `p = 0.9788`; `AUC = 0.5000`, `p = 1.0000`). Distinct drugs inside `full` already shared high background similarity (`offdiag cosine = 0.5553`).

### 5.2 Cross-Decoder & Wet-Lab `LINCS L1000` Audit (`GSE163005` `mono1`, `T=0.0`)

| Model / Decoder | Matched Drugs (`Active` vs `NC`) | `#1` Ranked Drug (`Raw`) | `Caffeine` Rank (`Raw` / `Contr`) | Raw `AUC` (`p`) | `Spearman rho` vs Wet-Lab `L1000` (`p`, `n=10`) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `CellGemma (tahoe, 19,061g)` | `11` (`6` vs `5`) | `Acetaminophen [NC]` (`+0.1565`) | `#5` / `#5` | `0.4333` (`0.7922`) | `-0.5636` (`0.0897`) |
| `CellGemma (l1000, 11,866g)` | `11` (`6` vs `5`) | `Acetaminophen [NC]` (`+0.0674`) | `#3` / `#3` | `0.3000` (`0.3290`) | `-0.2000` (`0.5796`) |
| `CellGemma (sciplex, 18,859g)` | `11` (`6` vs `5`) | `Acetaminophen [NC]` (`+0.2406`) | `#9` / `#8` | `0.8000` (`0.1255`) | `-0.1758` (`0.6272`) |
| Wet-Lab `LINCS L1000` (`10`-drug overlap) | `10` (`5` vs `5`) | `Sirolimus` (`z = +2.68`) | `#3` (`#6` in `18`-drug panel) | `0.6800` (`0.4206`) | `1.0000` (Reference) |

### 5.3 Multi-Cohort Generalization (`347` Donors/Samples) vs. Wet-Lab `LINCS L1000` (`l1000_mean_cp`)

- **`GSE179427` (`68` human MS/control brain samples; `52` GPU evals + `1,000`-sample bootstrap):**
  - `brain_lesion_macrophage` (`11` Lesion vs. `26` Control): `raw point AUC = 0.2000` (`p = 0.0409`), boot `0.219 [0.190, 0.267]`; `contr point AUC = 0.2762` (`p = 0.1381`), boot `0.286 [0.238, 0.333]`. `Acetaminophen` ranked `#1` (`+0.0658` contr) and `Caffeine` `#2` (`+0.0394` contr; beating `MMF`, `Minocycline`, and `Sirolimus` in `100.0%` of resamples, `Metformin` `99.5%`).
  - `brain_nawm_macrophage` (`31` NAWM vs. `26` Control): `raw AUC` boot `0.486 [0.362, 0.600]`, `contr AUC` boot `0.486 [0.410, 0.571]`.
- **`GSE174188` (`261` SLE/healthy PBMC donors, `556,356` cells retained; `52` GPU evals + `1,000`-donor bootstrap):**
  - `classical monocyte` (`162` SLE [`221,222` cells] vs. `99` Control [`86,207` cells]): `raw point AUC = 0.7143` (`p = 0.1570`), boot `0.724 [0.686, 0.743]`; `contr point AUC = 0.7048` (`p = 0.1776`), boot `0.705 [0.676, 0.733]`. Top contrastive hits (`95%` donor CI > 0): `Torin 1` (`+0.1465 [+0.1289, +0.1588]`), `Pexidartinib` (`+0.1445`), `Bexarotene` (`+0.1192`), `Valproic acid` (`+0.1104`), `Sirolimus` (`+0.0951`), `Tofacitinib` (`+0.0744`); `Caffeine` ranked `#20/26` (`-0.0143 [-0.0283, -0.0023]`), beating `Sirolimus` `0.0%`, `Metformin` `0.1%`, `MMF` `6.4%`, `Minocycline` `86.3%`. Note: raw correlations remained negative for `19/21` active drugs, and JAK inhibitor `Ruxolitinib` ranked `#26/26` (`-0.0665` contr).
  - `CD8-positive, alpha-beta T cell` (`162` SLE [`160,146` cells] vs. `99` Control [`88,781` cells]): `raw AUC` boot `0.629 [0.600, 0.648]`, `contr AUC` boot `0.571 [0.543, 0.590]`; `Caffeine` ranked `#6/26` (`+0.1574 [+0.1347, +0.1745]`), beating `MMF`, `Minocycline`, and `Metformin` in `100.0%` of resamples.
- **Wet-Lab `LINCS L1000` (`18/26` matched drugs across `33,608` consensus signatures):** `GSE163005 mono1` `AUC = 0.7231` (`p = 0.1734`; top 5: `Everolimus`, `Torin 1`, `Temsirolimus`, `Sirolimus`, `Minocycline`), `GSE163005 CD8` `AUC = 0.5846` (`p = 0.6331`; `#1 Torin 1` `z = +11.24`), `GSE174188` `classical monocyte` `AUC = 0.4923` (`#1 Torin 1` `+11.99`, `#2 Ruxolitinib` `+11.65`, `#3 Caffeine` `+7.03`), `GSE174188 CD8` `AUC = 0.4154`, `GSE179427` Lesion `AUC = 0.4000`, `NAWM` `AUC = 0.2462`. Cross-method Spearman `rho` between `CellGemma` contrastive scores and `LINCS L1000` ranged from `-0.294` to `+0.197` (all `p >= 0.236`).

Diagnostic figures generated by [scripts/make_figures.py](../scripts/make_figures.py): [fig1_phase1_cytokines.png](figures/fig1_phase1_cytokines.png), [fig2_gse163005_raw_vs_contrastive.png](figures/fig2_gse163005_raw_vs_contrastive.png), [fig3_decoding_and_seed_stability.png](figures/fig3_decoding_and_seed_stability.png), [fig4_pathway_complement_c1q.png](figures/fig4_pathway_complement_c1q.png), [fig5_cohorts_and_l1000.png](figures/fig5_cohorts_and_l1000.png), and [fig6_prompt_ablation_and_decoders.png](figures/fig6_prompt_ablation_and_decoders.png).
