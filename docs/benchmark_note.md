# Negative-Control Calibration, Quantization, Donor Uncertainty, and Multi-Seed Stability of Zero-Shot CellGemma Perturbation Screens

> **Scope and Disclaimer:** This manuscript reports a strictly computational audit of `google/cellgemma-e4b` across `501` zero-cost GPU evaluations (`4-bit` NF4 and unquantized `float32`), leave-one-out (LOO) contrastive calibration, four-seed LFC averaging, and `1,000`-resample donor-level bootstrap intervals. It does **not** make clinical claims or nominate any compound for therapeutic use.

## Abstract

Foundation models for single-cell perturbation biology promise zero-shot prioritization of cytokines and candidate therapeutics directly from expression profiles. Before trusting zero-shot predictions to rank repurposing candidates for multiple sclerosis (MS), we audited `google/cellgemma-e4b` across **501 free-tier Kaggle `GPU T4 x2` runs** spanning (1) leave-one-perturbation-out cytokine benchmarks in healthy human peripheral blood mononuclear cells (`GSE327907`, `150` evaluations), (2) an exploratory `17`-drug MS disease-reversal screen across human CSF and brain macrophages (`119` evaluations), (3) an anchored `26`-compound benchmark with `5` everyday negative controls on raw 10x counts from MS vs. idiopathic intracranial hypertension (`IIH`) CSF (`GSE163005`, `52` evaluations), (4) deterministic greedy ablations comparing `4-bit` NF4 quantization against **unquantized full `float32`** (`24` evaluations across `12` core prompts), and (5) a complete `4`-seed sampling ensemble (`T = 0.7`, `156` additional evaluations spanning all `26` compounds across both `mono1` and `CD8`) paired with `1,000`-resample patient-level bootstrap intervals (`9` MS vs. `9` IIH donors).

In PBMCs, `CellGemma` surpassed centered `ridge_linear` on canonical `IFNa` (`r = 0.4233` vs. `0.1940` in `pilot_v5`; `0.1417` vs. `-0.1209` in `ms_panel_v6`) but trailed `ridge_linear` in `17/25` conditions across five other cytokines (`IL2`, `TNFa`, `IL1B`, `IL10`, `TGFb1`). In `GSE163005` CSF monocytes (`mono1`), every Stage 5 compound (`26/26`), including all `5` negative controls (`Caffeine`, `Acetaminophen`, `Aspirin`, `Omeprazole`, `Atenolol`), outperformed the naive `mean_shift` baseline (`delta_vs_mean_shift = +0.0396` to `+0.2445`), failing negative-control separation (`AUC = 0.4476`, two-sided `p = 0.7526`), with `Caffeine` ranking `#4` (`r = 0.1278`). Running **unquantized `float32` (`T = 0.0`)** did not rescue specificity (`mono1` `raw AUC = 0.5000`, `p = 1.0000`; `contrastive AUC = 0.5667`, `p = 0.7922`; `Caffeine` ranked `#1` at `+0.1582` raw / `+0.1278` contrastive; `Atenolol` `#3` at `+0.1129`; `CD8` `Sirolimus` `-0.0545` vs. `4-bit` `-0.0521`), and greedy trajectories diverged across precision (`Spearman rho = -0.0727`). Across all `26` compounds and four `T = 0.7` seeds, single-seed rankings were unstable (`mono1` mean pairwise `rho = 0.3305` raw / `0.2859` contrastive; `CD8` mean `rho = 0.1054` raw / `0.0027` contrastive), refuting an apparent `n = 11` subset signal when evaluated across the full panel (`mono1` `4`-seed LFC-averaged `point AUC = 0.5238` raw, `0.5048` contrastive; donor bootstrap `AUC = 0.543 [0.352, 0.695]`, `0/26` drugs clearing `0` at `95%` CI). In `CD8`, LOO contrastive calibration lifted `Torin 1` above zero (`+0.1133`, `4`-seed donor CI `[+0.0203, +0.1427]`), while overall `4`-seed contrastive `CD8` `AUC` stayed modest (`0.600 [0.505, 0.686]`, point `0.6286`, `p = 0.4095`). Mechanistically, shared baseline stress/MHC tokens and stochastic emission of complement `C1QA`/`C1QB`/`C1QC` suppression (`r = -0.6669`, `p = 1.99e-4`) drove raw false positives in both `4-bit` and full `float32`.

---

## 1. Introduction

Transcriptomic disease-reversal screening ranks candidate drugs by testing whether a compound's predicted gene-expression shift inversely correlates with a disease-state signature (`control - disease`). With single-cell text-and-expression models such as `google/cellgemma-e4b`, investigators can query unmeasured `(cell_state, drug)` pairs zero-shot without retraining on target cohorts. However, zero-shot drug rankings face four major pitfalls that rarely appear in standard benchmark tables:

1. **Weak baselines create illusory specificity:** Comparing reversal correlations solely against a decoder's global mean shift (`mean_delta_global`) rewards any generic anti-inflammatory or stress-response shift shared across drugs.
2. **Quantization vs. decoding chaos:** Without running unquantized weights on the same prompts, negative-control failures are easily dismissed as `4-bit` quantization artifacts.
3. **Cell-level pooling hides donor variance:** Pseudobulking `15,765` single cells across `18` CSF donors collapses patient-level heterogeneity, yielding deceptive rankings unless uncertainty is propagated at the donor level.
4. **Decoding stochastics modulate pathway scores:** Temperature sampling (`T = 0.7`) toggles key gene tokens across runs, while subsetting small drug panels (`n = 11`) can inflate apparent multi-seed gains that vanish on full `26`-drug evaluation.

To test all four failure modes systematically at zero financial cost, we built `cellgemma-bench` - a contamination-free, MIT-licensed evaluation harness - and audited `google/cellgemma-e4b` across `501` free-tier GPU evaluations.

---

## 2. Methods

### 2.1 Datasets and Zero-Leakage Preprocessing

All single-cell matrices were processed in Python/R (`scripts/export_seurat_v5.R`, `scripts/run_benchmark.py`, `scripts/run_ms_phase2.py`) without using ground-truth perturbation responses in input prompts:

| Stage | Dataset / Cohort | Scope | Decoder | Normalization | GPU Evals |
| :--- | :--- | :--- | :--- | :--- | ---: |
| Phase 1 (`pilot_v5`) | `GSE327907` PBMC (`PMC13651199`) | `3` cytokines (`IFNa`, `IL2`, `TNFa`) x `3` cell types x `6` donors | `parse` | Raw counts -> CP10k + `log1p` | `54` |
| Phase 1 (`ms_panel_v6`) | `GSE327907` PBMC (`PMC13651199`) | `4` cytokines (`IFNa`, `IL1B`, `IL10`, `TGFb1`) x `4` cell types x `6` donors | `parse` | Raw counts -> CP10k + `log1p` | `96` |
| Phase 2 Panel A | `GSE179427` Brain (`PMC8796391`, `68` samples) | `17` drugs x `2` compartments (`brain_lesion_macrophage`, `brain_nawm_macrophage`; `17,086` genes) | `tahoe` | Raw counts -> CP10k + `log1p` | `34` |
| Phase 2 Panel A | Muenster CSF `.h5ad` (`PMC9764586`, `88,949` cells) | `17` drugs x `5` compartments (`B`, `CD4 T`, `CD8 T`, `DC`, `Mono`; `14,302` genes) | `tahoe` | `X:precomputed_log1p_mean` | `85` |
| Stage 5 Anchored Panel B | `GSE163005` CSF (`MS` vs. `IIH`; raw 10x counts) | `26` compounds (`4` anchors + `5` neg controls + `17` frontier) x `2` clusters (`mono1`, `CD8`; `19,061` genes) | `tahoe` | Raw counts -> CP10k + `log1p` | `52` |
| Stage 6 Precision & Core Seeds | `GSE163005` (`11` `mono1` + `CD8` `Sirolimus`) | Greedy `4-bit` (`T=0.0`, `12`) + **Unquantized `float32`** (`T=0.0`, `12`) + `3` seeds (`101, 202, 303`, `36`) | `tahoe` | Raw counts -> CP10k + `log1p` | `60` |
| Stage 7 Full 4-Seed Extension | `GSE163005` (`26` drugs x `2` clusters, remaining prompts) | Remaining `40` prompts/seed across seeds `101, 202, 303` (`156` total prompts when merged with `36` saved core prompts) | `tahoe` | Raw counts -> CP10k + `log1p` | `120` |

In Phase 1 (`GSE327907`), leave-one-perturbation-out baselines (`mean_shift`, centered `ridge_linear`) were fit strictly on held-out perturbations (`src/cellgemma_bench/baselines.py`). In `GSE163005`, `COVID`, viral encephalitis (`VE`), and unannotated barcodes (`85,418` total columns; `80,919` annotated) were excluded, leaving `mono1` (`2,359 MS` vs. `2,750 IIH`) and `CD8` (`5,730 MS` vs. `4,926 IIH`; `15,765` cells total across `9 MS` and `9 IIH` patients).

### 2.2 Stage 1 / Stage 2 Inference and Safety Gates

Prompting (`src/cellgemma_bench/prompting.py`) formats top-expressed baseline genes for each compartment alongside perturbation descriptors (`Drug name / Drug SMILES / Concentration`). Stage 1 text outputs (`+/-GENE` directional tokens, `--max-new-tokens 768`) are decoded into genome-wide log fold-change (`LFC`) vectors via `google/cellgemma-e4b`'s official `ExpressionDecoder` (`parse` for cytokines, `tahoe` for small molecules) strictly in `.eval()` mode (`src/cellgemma_bench/decoder.py`). For `GSE163005`, disease reversal targets `r_target = control_IIH - inflamed_MS` were scored via `reversal_pearson`, improvement over `mean_delta_global` (`delta_vs_mean_shift`), and MS pathway/safety markers: complement C1q (`C1QA`, `C1QB`, `C1QC`), pyroptosis (`NLRP3`, `CASP1`, `GSDMD`, `IL1B`, `IL18`), and TNF-axis suppression.

### 2.3 Contrastive Calibration, Donor Bootstrap, and Unquantized `float32` Execution

1. **LOO Contrastive Calibration (`compute_contrastive_reversal_scores`):** Given a compartment's predicted LFC vectors `v_d` across drugs `d` and negative controls `C = {Acetaminophen, Aspirin, Atenolol, Caffeine, Omeprazole}`, we compute:
   - Test drugs (`d not in C`): `v_d_contr = v_d - mean_{c in C} v_c`.
   - Negative controls (`c in C`): leave-one-out centroid `v_c_contr = v_c - mean_{c' in C \ {c}} v_{c'}` so controls are not deflated artificially. Zero-norm vectors return explicit `NaN`.
2. **Stratified Patient-Level Bootstrap (`scripts/gse163005_patient_bootstrap.py`):** Using `GSE163005_annotation_patients.csv.gz`, we drew `1,000` stratified bootstrap resamples (`seed=0`), sampling `9` MS and `9` IIH patients with replacement per compartment, recomputing CP10k + `log1p` targets `control - MS`, and evaluating both Stage 5 (`patient_bootstrap.json`) and the `4`-seed LFC-averaged ensemble (`ensemble_4seed` -> `patient_bootstrap_4seed.json`).
3. **Unquantized Full `float32` Execution on Dual `T4` GPUs (`src/cellgemma_bench/inference.py`):** Because `google/cellgemma-e4b` overflows `float16` on pre-Ampere `sm_75` T4 GPUs, all `4-bit` runs used `--load-in-4bit --dtype float32`. To verify whether quantization caused the negative-control failure without requiring an A100, we ran unquantized `float32` greedy (`T = 0.0`, `12` core prompts) by splitting transformer blocks `0..17` / `18..41` across `GPU 0` / `GPU 1` (`vram=[gpu0=9.86GB gpu1=8.92GB]`), offloading the `11.31 GiB` per-layer embedding (PLE) table `model.embed_tokens_per_layer` to CPU RAM, retargeting `accelerate`'s `AlignDevicesHook.execution_device` to `cpu` (`ple_exec_device=cpu`), and aligning non-persistent `Gemma4TextScaledWordEmbedding` `embed_scale` buffers onto CPU (`attach_ple_device_hook`).
4. **Full `26`-Drug `4`-Seed Ensemble (`notebooks/run_ms_phase2_ablations_kaggle.ipynb`):** We generated all `40` remaining prompts per seed (`101`, `202`, `303`) at `T = 0.7` (`4-bit`), merged them with Stage 5 (`52` predictions per seed x `4` seeds = `208` predictions), and evaluated both score-averaged and LFC-averaged `4`-seed ensembles.

---

## 3. Results

### 3.1 Phase 1 PBMC Cytokines vs. Linear Baselines (`150` Evals)

![Phase 1 PBMC Cytokine Benchmarks](figures/fig1_phase1_cytokines.png)

**Figure 1. Phase 1 (`GSE327907`) zero-shot `CellGemma` vs. leave-one-perturbation-out baselines (`n = 150` evaluations).** **A.** Mean `pearson_delta` (+/- SEM) across all seven cytokines in `pilot_v5` (`54` evals) and `ms_panel_v6` (`96` evals). **B.** Condition-level gap (`CellGemma - Ridge Linear`) across all `25` `(cohort, cell_type, treatment)` strata.

Across `25` conditions, `CellGemma` outperformed `mean_shift` in `15/25` conditions and centered `ridge_linear` in `8/25` (**Figure 1**):
- **Strong canonical interferon response (`IFNa`):** In `pilot_v5`, `CellGemma` achieved mean `pearson_delta = 0.4233` vs. `mean_shift = 0.1965` and `ridge_linear = 0.1940` (`topk_directional_precision = 0.9556`). In `ms_panel_v6`, `CellGemma` scored `0.1417` vs. `mean_shift = -0.2561` and `ridge_linear = -0.1209`, emitting `+MX1` in `17/18` `pilot_v5` and `20/24` `ms_panel_v6` `IFNa` predictions.
- **Trailed linear baselines on five cytokines:** `ridge_linear` outperformed `CellGemma` on `IL2` (`0.3616` vs. `0.2613`), `TNFa` (`0.3610` vs. `0.0686`), `IL1B` (`0.4788` vs. `0.1179`), `IL10` (`0.4195` vs. `0.0352`), and `TGFb1` (`0.4886` vs. `0.0421`). Largest win: `ms_panel_v6 / CD4_Tem / IFNa` (`+0.3991`); largest deficit: `ms_panel_v6 / CD4_Tem / TGFb1` (`-0.5663`).

### 3.2 Exploratory MS Screen and Stage 5 Negative-Control Failure (`GSE163005`)

In exploratory Phase 2 (`119` Evals across Muenster CSF `.h5ad` and `GSE179427` brain macrophages), `0/17` compounds passed the consensus safety gate (`mean_delta_vs_mean_shift <= -0.0151`), and the pyroptosis probe `Clemastine` ranked `#1` (`0.0248`) with `pyroptosis_flag = False` everywhere, while all `17` drugs beat `mean_shift` inside Muenster `Mono` (`r = 0.0700` to `0.2008` vs. `mean_shift = -0.0963`).

Testing raw 10x counts in `GSE163005` (`52` Evals) with `5` embedded negative controls revealed why:
- In `mono1`, **every Stage 5 compound (`26/26`) beat `mean_shift_pearson` (`-0.0799`)**, including all `5` negative controls (`mean r = 0.0928`, `std = 0.0301`). `Caffeine` ranked `#4` (`r = 0.1278`), ahead of approved `Monomethyl fumarate` (`#9`, `0.1040`), `Minocycline` (`#15`, `0.0814`), and `Sirolimus` (`#18`, `0.0639`). Active test compounds (`n = 21`) did not separate from negative controls (`U = 47.0`, `AUC = 0.4476`, two-sided `p = 0.7526`).
- In `CD8`, **no Stage 5 compound (`0/26`) achieved positive raw reversal (`r < 0`)**, peaking at `Torin 1` (`-0.0010`), while all `21` vs. `5` controls yielded `U = 79.0` (`AUC = 0.7524`, `p = 0.0913`).

### 3.3 Contrastive Calibration and Donor Bootstrap Uncertainty (Single-Seed vs. 4-Seed Ensemble)

![GSE163005 Raw vs Contrastive Reversal Pearson and Patient Bootstrap CIs](figures/fig2_gse163005_raw_vs_contrastive.png)

**Figure 2. Four-seed LFC-averaged raw vs. LOO contrastive reversal scores in `GSE163005` with `1,000`-resample patient-level bootstrap 95% confidence intervals (`9` MS vs. `9` IIH donors).** Hollow circles show raw Pearson `r`; filled diamonds (test compounds) and squares (negative controls `[NC]`) show LOO contrastive Pearson `r` with horizontal `95%` donor-bootstrap CIs.

| Compartment | Estimator | Point `AUC` (`21` vs. `5`, `p`) | Donor-Bootstrap `AUC` Median (`95% CI`) | Top Contrastive Drug (`r`, `95% Donor CI`) | Contrastive `Caffeine` > Anchors (`boot %`) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `mono1` | Stage 5 Raw (`1`-seed) | `0.4476` (`0.7526`) | `0.438` (`[0.352, 0.590]`) | - | Raw: `MMF 83.9%`, `Mino 87.6%`, `Sir 87.1%` |
| `mono1` | Stage 5 Contrastive (`1`-seed) | `0.4190` (`0.6134`) | `0.438` (`[0.352, 0.590]`) | `Masitinib` (`+0.0912`, `[-0.0395, +0.1267]`) | `MMF 84.2%`, `Mino 84.7%`, `Met 51.6%`, `Sir 86.3%` |
| `mono1` | `4`-Seed LFC Raw | `0.5238` (`0.8998`) | `0.543` (`[0.371, 0.686]`) | - | Raw: `MMF 21.1%`, `Mino 71.9%`, `Met 15.9%`, `Sir 86.4%` |
| `mono1` | `4`-Seed LFC Contrastive | `0.5048` (`1.0000`) | `0.543` (`[0.352, 0.695]`) | `Metformin` (`+0.1067`, `[-0.0560, +0.1525]`) | `MMF 25.4%`, `Mino 71.1%`, `Met 15.6%`, `Sir 79.1%` |
| `CD8` | Stage 5 Raw (`1`-seed) | `0.7524` (`0.0913`) | `0.657` (`[0.486, 0.810]`) | - | Raw: `MMF 2.6%`, `Mino 81.6%`, `Met 68.3%`, `Sir 24.3%` |
| `CD8` | Stage 5 Contrastive (`1`-seed) | `0.6857` (`0.2242`) | `0.638` (`[0.476, 0.752]`) | `Sirolimus` (`+0.1073`, `[-0.0360, +0.1602]`) | `MMF 63.6%`, `Mino 89.1%`, `Met 99.2%`, `Sir 17.6%` |
| `CD8` | `4`-Seed LFC Raw | `0.6000` (`0.5270`) | `0.581` (`[0.476, 0.648]`) | - | Raw: `MMF 24.8%`, `Mino 58.6%`, `Met 58.1%`, `Sir 40.2%` |
| `CD8` | `4`-Seed LFC Contrastive | `0.6286` (`0.4095`) | `0.600` (`[0.505, 0.686]`) | `Torin 1` (`+0.1133`, `[+0.0203, +0.1427]`) | `MMF 49.9%`, `Mino 73.4%`, `Met 97.3%`, `Sir 17.5%` |

- **In `mono1`, neither contrastive subtraction nor `4`-seed LFC averaging rescues `AUC` or clears donor noise:** Across all `26` compounds, `mono1` `4`-seed LFC `AUC` remains near chance (`0.5238` raw, `0.5048` contrastive; donor boot `0.543 [0.352, 0.695]`), and **`0/26` compounds achieve a strictly positive `95%` donor CI** (under either Stage 5 or `4`-seed LFC averaging), reflecting extreme donor cell-count skew (`12` to `1,788` cells/MS patient; `1` to `676` cells/IIH patient). While `Metformin` (`+0.1067`), `Torin 1` (`+0.1041`), `Monomethyl fumarate` (`+0.0794`), `Masitinib` (`+0.0641`), and `Everolimus` (`+0.0638`) rank `#1`-`#5` ahead of `Caffeine` (`#6`, `+0.0448`) under `4`-seed LFC contrastive scoring, `Caffeine` still beat `Monomethyl fumarate` in `25.4%`, `Minocycline` in `71.1%`, and `Sirolimus` in `79.1%` of `4`-seed resamples.
- **In `CD8`, `Torin 1` persists across `4` seeds while single-seed hits regress:** In Stage 5 alone, six test drugs (`Remibrutinib`, `Torin 1`, `Deucravacitinib`, `Ruxolitinib`, `Pexidartinib`, `Monomethyl fumarate`) and negative control `Caffeine` (`+0.0523`, `[+0.0211, +0.0590]`) had positive `95%` contrastive donor CIs, and contrastive `Caffeine` beat `Monomethyl fumarate` in `63.6%` (`Metformin` `99.2%`) of resamples. After averaging LFCs across all `4` seeds (**Figure 2B**), only `Torin 1` (`+0.1133`, `95% CI [+0.0203, +0.1427]`) retained a strictly positive `95%` donor interval, `CD8` `4`-seed contrastive `AUC` was `0.6286` (`p = 0.4095`; donor boot `0.600 [0.505, 0.686]`), and `Omeprazole [NC]` still placed `#4` (`+0.0984`, `[-0.0633, +0.1682]`).

### 3.4 Unquantized `float32` vs. `4-bit` Greedy and Full `26`-Drug `4`-Seed Stability

![Unquantized FP32 vs 4-bit Greedy and 26-Drug 4-Seed Rank Correlation](figures/fig3_decoding_and_seed_stability.png)

**Figure 3. Gap 1 (unquantized `float32` vs. `4-bit` NF4 greedy decoding) and Gap 2 (full `26`-drug `4`-seed rank stability).** **A.** `11` core `mono1` compounds under deterministic (`T = 0.0`) full `float32` (filled markers) vs. `4-bit` (hollow circles). **B, C.** Pairwise `4x4` Spearman rank correlations across all `26` compounds in `mono1` and `CD8` (`T = 0.7`, `Stage 5` + seeds `101, 202, 303`).

1. **Unquantized `float32` fails negative-control calibration identically to `4-bit` (`Figure 3A`):** Running `google/cellgemma-e4b` without `bitsandbytes` quantization (`greedy_fp32`, `T = 0.0`) placed negative controls **`Caffeine` `#1` (`+0.1582` raw, `+0.1278` contrastive)** and **`Atenolol` `#3` (`+0.1129` raw, `+0.1030` contrastive)** ahead of `Sulforaphane` (`+0.0540`), `Monomethyl fumarate` (`+0.0392`), `Masitinib` (`+0.0296`), `Minocycline` (`+0.0287`), and `Sirolimus` (`-0.0150`), yielding `mono1` `raw AUC = 0.5000` (`p = 1.0000`) and `contrastive AUC = 0.5667` (`p = 0.7922`; vs. `4-bit` greedy `0.4333`, `p = 0.7922`). In `CD8`, `Sirolimus` remained negative in full `float32` (`-0.0545` vs. `4-bit` `-0.0521`). Crucially, `FP32` and `4-bit` greedy runs were uncorrelated (`Pearson r = -0.2837`, `Spearman rho = -0.0727` raw; `r = -0.4179`, `rho = -0.1455` contrastive): `Acetaminophen` flipped from `#1` (`+0.1565`) in `4-bit` to `#11` (`-0.0368`) in `FP32`, while `Caffeine` (`+0.0867` -> `+0.1582`) and `Atenolol` (`-0.0135` -> `+0.1129`) jumped to the top in `FP32` due to greedy token-branch divergence.
2. **Expanding to all `26` drugs refutes the `n = 11` multi-seed signal (`Figure 3B-C`):** On the smaller `11`-drug subset, `4`-seed score averaging initially gave `AUC = 0.7000` raw (`p = 0.3290`) and `0.7667` contrastive (`p = 0.1775`). Evaluating all `26` compounds across all `4` seeds showed that apparent gain came from omitting weak frontier drugs (`Deucravacitinib`, `Temsirolimus`, `Omaveloxolone`, `MCC950`, `Necrostatin-1`, `Tofacitinib`): across `n = 26`, single-seed `mono1` raw `AUCs` were `0.4476` (`Stage 5`), `0.4667` (`seed_101`), `0.4952` (`seed_202`), and `0.6571` (`seed_303`), with `4`-seed score-averaged `AUC = 0.4762` raw (`p = 0.8998`) and `0.5143` contrastive (`p = 0.9498`). In `CD8` (`n = 26`), single-seed contrastive `AUCs` swung across `0.6857` (`Stage 5`, `#1 Sirolimus`), `0.5333` (`seed_101`, `#1 Torin 1`), `0.3238` (`seed_202`, `#1 Caffeine`), and `0.6286` (`seed_303`, `#1 Atenolol`), with `4`-seed score-averaged contrastive `AUC = 0.6286` (`p = 0.4095`). Pairwise cross-seed rank correlations across `n = 26` were weak in `mono1` (mean `rho = 0.3305` raw, range `0.1118` to `0.5350`; `0.2859` contrastive) and collapsed in `CD8` (mean `rho = 0.1054` raw, range `-0.0899` to `+0.3880`; `0.0027` contrastive).

### 3.5 Pathway Mechanism: Shared Stress Tokens and Stochastic C1q Emission

![Complement C1Q Suppression Drives Raw Reversal Scores and Toggles Across Seeds and FP32](figures/fig4_pathway_complement_c1q.png)

**Figure 4. Complement C1q suppression (`C1QA`, `C1QB`, `C1QC`) explains raw `mono1` reversal variance and toggles stochastically across seeds and precisions.** **A.** Raw `reversal_pearson` vs. `complement_c1q_mean_lfc` (`n = 26` `mono1`). **B.** Predicted `complement_c1q_mean_lfc` across `11` core compounds and all `6` runs (`Stage 5`, `4-bit` greedy, `FP32` greedy, and seeds `101, 202, 303`).

Inspecting Stage 1 residual tokens revealed two concrete mechanisms behind `mono1` false positives (**Figure 4**):
1. **Drug-agnostic stress/MHC background:** All `5` negative controls in Stage 5 `mono1` shared `64` identical gene symbols (`61` same-sign), and all `26` compounds shared `10` MHC/ribosomal/housekeeping symbols (`9` same-sign: `+B2M`, `+HLA-A`, `+HLA-B`, `+HLA-C`, `-RPL21`, `-RPL26`, `-RPL36A`, `-RPL41`, `-RPS29`; `+ACTB` in `25/26`).
2. **Stochastic and precision-sensitive C1q gating:** Because MS CSF monocytes upregulate `C1QA`/`C1QB`/`C1QC`, emitting negative C1q tokens strongly increased raw `reversal_pearson` (`Pearson r = -0.6669`, `p = 1.99e-4`; `Spearman rho = -0.6972`, `p = 7.55e-5` across `n = 26`). Across the `6` runs (**Figure 4B**), `-C1QA/-C1QB/-C1QC` emission toggled onto arbitrary compounds: in `4-bit` greedy, `Acetaminophen [NC]` emitted `-0.5374` while `Atenolol [NC]` emitted `0.0000`; in unquantized `FP32` greedy, `Acetaminophen [NC]` emitted `0.0000` while **`Caffeine [NC]` (`-0.5365`), `Atenolol [NC]` (`-0.5376`), and `Omeprazole [NC]` (`-0.5335`)** all triggered full C1q suppression. Across Stage 5 (`n = 26`), mean `complement_c1q_mean_lfc` did not separate test compounds (`-0.1940`) from negative controls (`-0.2100`, `U = 60.5`, `p = 0.6154`).

---

## 4. Discussion and Practical Benchmark Design Recommendations

Our `501`-evaluation audit shows that negative-control failure on `GSE163005` is **not** an artifact of `4-bit` quantization or single-seed stochasticity alone, and motivates four concrete standards for zero-shot perturbation benchmarks:

1. **Always include unrelated negative-control compounds:** Without `Caffeine`, `Acetaminophen`, `Aspirin`, `Omeprazole`, and `Atenolol`, `Stage 5 mono1` would have reported `19/21` positive drug correlations (all `21/21` beating `mean_shift`), and unquantized `FP32` would still have hidden generic `C1Q` false positives.
2. **Report donor-level bootstrap uncertainty alongside cell-pooled targets:** Pseudobulk point estimates mask extreme donor skew (`12` to `1,788` `mono1` cells/patient in `GSE163005`). Donor bootstrapping immediately flags when `0/26` drugs clear zero (`mono1`) or when `6/7` initial single-seed `CD8` hits collapse upon multi-seed averaging.
3. **Evaluate multi-seed ensembles over full panels, never unverified subsets:** Single-seed `T = 0.7` rankings exhibit near-zero rank stability in `CD8` (`mean rho = 0.1054` raw, `0.0027` contrastive), and promising small-subset multi-seed AUCs (`n = 11`, `0.7667`) vanished when evaluated across all `26` compounds (`0.5048` LFC-avg).
4. **Calibrate against negative-control centroids and verify robustness:** LOO contrastive subtraction isolates candidate signals hidden below negative raw baselines (preserving `CD8` `Torin 1` at `+0.1133`, `4`-seed donor CI `[+0.0203, +0.1427]`) while clarifying when bulk compartments (`mono1`) carry zero net specificity (`AUC = 0.5048`).

### Limitations

1. **Unquantized `float32` vs. native `bfloat16`:** Unquantized verification ran in full `float32` (`T = 0.0`) on `12` core prompts via `2x T4` CPU-PLE offloading rather than native `bfloat16` across all `52` prompts on an Ampere+ (`>=24 GB` VRAM) GPU.
2. **Single disease cohort & model:** Testing whether donor-variance and negative-control dominance generalize across other single-cell perturbation models and additional raw-count disease cohorts remains open.
3. **Disease control group (`IIH`) & atlas normalization:** `GSE163005` uses non-inflammatory `IIH` rather than healthy donor CSF. Meanwhile, integrated Muenster CSF `.h5ad` carried `X:precomputed_log1p_mean` and did not match raw-count `GSE163005` across `4` shared anchors (`Mono`/`mono1` `Spearman r = 0.4000`, `p = 0.6000`; `CD8 T`/`CD8` `r = 0.2000`, `p = 0.8000`).
4. **Phase 1 batch confounding:** In `GSE327907`, `IFNa` runs used batch-A donors (`464-479`) whereas `IL1B`/`IL10`/`TGFb1` used batch-B (`640-645`), and `pilot_v5` omitted the `768`-token cap enforced later.

---

## 5. Reproducibility and Data Availability

- Codebase, tests (`41` unit/integration tests), Kaggle notebooks, and figure generator: [scripts/run_benchmark.py](../scripts/run_benchmark.py), [scripts/run_ms_phase2.py](../scripts/run_ms_phase2.py), [scripts/gse163005_patient_bootstrap.py](../scripts/gse163005_patient_bootstrap.py), [scripts/make_figures.py](../scripts/make_figures.py), and [docs/evaluation_report.md](evaluation_report.md).
- Model weights: `google/cellgemma-e4b` (`parse` and `tahoe` `ExpressionDecoder` heads).
- Public datasets: `GSE327907` (`PMC13651199`), `GSE179427` (`PMC8796391`), Muenster CSF (`PMC9764586`, Zenodo `10.5281/zenodo.6910635`), and `GSE163005` (raw 10x counts + `GSE163005_annotation_patients.csv.gz`).
