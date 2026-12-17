# Ready-to-Use Expert Vetting Templates

Replace `[REPO_URL]`, `[NOTE_URL]`, and `[YOUR_NAME]` with your public GitHub repository URL, direct link to `docs/benchmark_note.md`, and name before posting or sending.

---

## Template A: Hugging Face Model Discussion (`https://huggingface.co/google/cellgemma-e4b/discussions`)

**Title:** Benchmark audit of `google/cellgemma-e4b` on `GSE327907` PBMCs (`150` evals) and MS CSF negative controls (`52` evals)

Hi CellGemma team and community,

I built an open, contamination-free evaluation harness (`cellgemma-bench`, MIT licensed) to benchmark `google/cellgemma-e4b` across `501` zero-shot GPU inference runs on Kaggle `GPU T4 x2` (using the official `parse` and `tahoe` `ExpressionDecoder` heads), leave-one-out contrastive calibration, `1,000`-resample donor-level bootstrap intervals, **unquantized full `float32`** vs. `4-bit` greedy decoding, and a full `26`-compound `4`-seed sampling ensemble: [REPO_URL] (full manuscript & figures: [NOTE_URL]).

A concise summary of what we observed:
1. **Phase 1 (`GSE327907` PBMCs, `150` evals, `parse` decoder):** CellGemma is strong on `IFNa` (`pilot_v5` mean Pearson `0.4233` vs. Ridge `0.1940`; `ms_panel_v6` `0.1417` vs. Ridge `-0.1209`), beating `mean_shift` in `15/25` conditions and centered `ridge_linear` in `8/25`. However, `ridge_linear` outperforms CellGemma on `IL2`, `TNFa`, `IL1B`, `IL10`, and `TGFb1` (e.g., `TGFb1` Ridge `0.4886` vs. CellGemma `0.0421`).
2. **Phase 2 MS CSF negative-control test (`GSE163005`, `52` evals + `180` ablation evals, `tahoe` decoder):** Testing `26` compounds (`4` prior MS/CNS anchors, `5` everyday negative controls: `Caffeine`, `Acetaminophen`, `Aspirin`, `Omeprazole`, `Atenolol`, and `17` CNS/MS candidates) in human CSF `mono1` (`2,359 MS` vs `2,750 IIH`) showed **no separation between test drugs and negative controls** (`AUC = 0.4476`, Mann-Whitney `U = 47.0`, `two-sided p = 0.7526`), with `Caffeine` ranking `#4` (`r = 0.1278`). Running **unquantized `float32` (`T = 0.0`)** on `12` core prompts (`11` `mono1` + `CD8` `Sirolimus`) did not fix specificity (`mono1` `raw AUC = 0.5000`, `p = 1.0000`; `Caffeine` `#1` at `+0.1582`, `Atenolol` `#3` at `+0.1129`; `CD8` `Sirolimus` `-0.0545` vs. `4-bit` `-0.0521`). Extending `4` `T = 0.7` seeds across all `26` compounds in both `mono1` and `CD8` showed weak single-seed rank stability (`mono1` mean `rho = 0.3305`, `CD8` mean `rho = 0.1054` raw / `0.0027` contrastive) and `mono1` `4`-seed LFC-averaged `AUC = 0.5048` contrastive (`p = 1.0000`; donor boot `0.543 [0.352, 0.695]`, `0/26` drugs clearing `0` at `95%` CI). In `CD8`, `4`-seed LFC contrastive `AUC` was `0.6286` (`p = 0.4095`; donor boot `0.600 [0.505, 0.686]`), with `Torin 1` retaining a positive `95%` donor CI (`+0.1133 [+0.0203, +0.1427]`).

Questions for the model authors / community:
- In unquantized `float32` (`embed_tokens_per_layer` on CPU) as well as `4-bit` NF4, greedy decoding flipped C1q suppression arbitrarily across negative controls (`Caffeine` `#1` in `FP32` vs. `Acetaminophen` `#1` in `4-bit`). Is there an expected normalization or temperature-averaging recipe for small-molecule `tahoe` prompts?
- Even with LOO contrastive calibration and `4`-seed LFC averaging across `26` compounds, `mono1` remained indistinguishable from negative controls; do you recommend restricting zero-shot screening strictly to pathway-coherent modules (such as `IFNa` / `Torin 1` in `CD8`)?

All Stage 1 JSONL outputs, scripts, `4` diagnostic figures, and `41` unit tests are included in the repo. Thanks in advance for any technical feedback!

[YOUR_NAME]

---

## Template B: Open Problems in Single-Cell Analysis / `scverse` Discourse Post

**Title:** Negative-control calibration failure for zero-shot perturbation ranking (`google/cellgemma-e4b` on `GSE327907` and `GSE163005`)

Hi everyone,

Sharing a reproducible negative-control benchmark we ran while testing whether zero-shot single-cell foundation model predictions (`google/cellgemma-e4b`) can rank MS drug-reversal hypotheses without wet-lab labels: [NOTE_URL] (code & full artifacts: [REPO_URL]).

Two lessons stood out that might be relevant to single-cell perturbation benchmarking discussions:
1. **Linear baselines vs. foundation model on `GSE327907` (`150` evals):** Leave-one-perturbation-out centered `ridge_linear` beats zero-shot CellGemma in `17/25` conditions (`IL2`, `TNFa`, `IL1B`, `IL10`, `TGFb1`), while CellGemma wins clearly on `IFNa` (`0.4233` vs `0.1940` in `pilot_v5`; `0.1417` vs `-0.1209` in `ms_panel_v6`).
2. **`mean_shift` alone is an unsafe bar in `GSE163005` CSF monocytes:** In `mono1` (`2,359 MS` vs `2,750 IIH`), **all `26/26` compounds** beat `mean_shift_pearson` (`-0.0799`), including all `5` unrelated negative controls (`Caffeine` ranked `#4` at `r = 0.1278`, beating `Monomethyl fumarate` at `0.1040` and `Sirolimus` at `0.0639`; Mann-Whitney `two-sided p = 0.7526`). Inspecting raw generated tokens showed `64` shared gene symbols (`61` same-sign) across all `5` negative controls - essentially a generic monocyte baseline response triggered by any drug token.

I do not have a medical/wet-lab background and built this purely as a benchmark check so others do not mistake `delta_vs_mean_shift > 0` for biological specificity. I would really appreciate expert feedback from computational biologists here on two things:
- Is subtracting a negative-control drug centroid a standard way people rescue specificity in perturbation-reversal screens, or does zero-shot single-perturbation prompting fundamentally lack chemical contrast?
- Are there any biological caveats we missed in pairing `MS` vs. `IIH` controls in `GSE163005`?

Thank you!

[YOUR_NAME]

---

## Template C: Short Outreach Email to Dataset / Benchmark Authors

**Subject:** Reproducible negative-control benchmark using GSE163005 / Muenster MS CSF data (request for brief sanity check)

Dear Dr. [LAST_NAME],

First, thank you and your co-authors for making your human MS single-cell datasets publicly accessible (`GSE163005` / `PMC9764586`). Your open data allowed an independent contributor without wet-lab access to run a structured reproducibility study.

I am a software engineer benchmarking Google's recent `CellGemma` (`google/cellgemma-e4b`) single-cell foundation model against simple linear baselines and negative controls, with the goal of understanding whether zero-shot perturbation models are actually reliable before trusting any MS candidate ranking. Across `501` GPU runs (`GSE327907` PBMCs, `GSE179427` brain macrophages, Muenster CSF, raw 10x counts from `GSE163005`, unquantized `float32` vs. `4-bit` greedy decoding, and a full `26`-drug `4`-seed ensemble) plus `1,000`-resample MS vs. IIH donor bootstraps, our central finding is **cautionary**: even in unquantized `float32`, unrelated negative controls (`Caffeine` `#1` in `FP32`, `Acetaminophen` `#1` in `4-bit`) match MS drugs in `GSE163005` `mono1` (`4`-seed LFC `AUC = 0.5048` contrastive, donor boot `0.543 [0.352, 0.695]`), and single-seed `T = 0.7` rankings are unstable across seeds (`mono1` mean `rho = 0.3305`, `CD8` mean `rho = 0.1054`).

Because I have a computational rather than clinical background, I want to make sure our framing of `GSE163005` (`MS` vs `IIH` non-inflammatory controls, `mono1` and `CD8` pseudobulk log1p CP10k) does not misstate any biological nuance before we share the benchmark note publicly (`[NOTE_URL]`, repo: `[REPO_URL]`). If you have 5 minutes to glance at Section 1 and Section 3 of the 2-page note, any quick comment or red flag would be hugely appreciated.

Best regards,
[YOUR_NAME]
