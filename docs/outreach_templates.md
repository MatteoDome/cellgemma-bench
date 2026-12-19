# Ready-to-Use Expert Vetting Templates

Replace `[REPO_URL]`, `[NOTE_URL]`, and `[YOUR_NAME]` with your public GitHub repository URL, direct link to `docs/benchmark_note.md`, and name before posting or sending.

---

## Template A: Hugging Face Model Discussion (`https://huggingface.co/google/cellgemma-e4b/discussions`)

**Title:** Multi-cohort negative-control & prompt-ablation audit of `google/cellgemma-e4b` (`649` evals across `3` human cohorts)

Hi CellGemma team and community,

I built an open, contamination-free evaluation harness (`cellgemma-bench`, MIT licensed) to benchmark `google/cellgemma-e4b` across `649` zero-cost GPU inference runs on Kaggle `GPU T4 x2` (`parse`, `tahoe`, `l1000`, and `sciplex` `ExpressionDecoder` heads), leave-one-out contrastive calibration, `1,000`-resample donor/sample bootstraps across **`3` human cohorts (`347` donors/samples)**, prompt ablations (`smiles_only` vs. `swapped_smiles`), **unquantized full `float32`**, a `26`-compound `4`-seed ensemble, and an experimental wet-lab `LINCS L1000` (`l1000_mean_cp`) comparator: [REPO_URL] (full manuscript & figures: [NOTE_URL]).

A concise summary of what we observed:
1. **Phase 1 (`GSE327907` PBMCs, `150` evals, `parse` decoder):** CellGemma is strong on `IFNa` (`pilot_v5` mean Pearson `0.4233` vs. Ridge `0.1940`; `ms_panel_v6` `0.1417` vs. Ridge `-0.1209`), beating `mean_shift` in `15/25` conditions and centered `ridge_linear` in `8/25`, while `ridge_linear` outperforms CellGemma on `IL2`, `TNFa`, `IL1B`, `IL10`, and `TGFb1` (e.g., `TGFb1` Ridge `0.4886` vs. CellGemma `0.0421`).
2. **Multi-cohort MS vs. SLE negative-control specificity (`26` drugs incl. `5` controls, `347` donors/samples, `tahoe` decoder):**
   - `GSE163005` MS CSF (`18` donors): `mono1` `4`-seed LFC `AUC = 0.5048` contrastive (donor boot `0.543 [0.352, 0.695]`, `0/26` clearing `0`); unquantized `float32` (`T = 0.0`) still placed `Caffeine` `#1` (`+0.1582` raw). In `CD8`, `Torin 1` retained `+0.1133 [+0.0203, +0.1427]` while `AUC = 0.6286` (`p = 0.4095`).
   - `GSE179427` MS Brain (`68` samples): `brain_lesion_macrophage` contrastive boot **`AUC = 0.286 [0.238, 0.333]`**, placing `Acetaminophen` `#1` and `Caffeine` `#2` (`Caffeine` > `MMF`, `Minocycline`, `Sirolimus` `100%` of resamples); `NAWM` `AUC = 0.486 [0.410, 0.571]`.
   - `GSE174188` SLE Blood (`261` donors, `556k` cells): `classical monocyte` specificity rose to `AUC = 0.705 [0.676, 0.733]` (`Caffeine` `#20/26`), though raw scores stayed mostly negative and JAK inhibitor `Ruxolitinib` ranked `#26/26` (`#2` in wet-lab `LINCS L1000`).
3. **Prompt ablation & cross-decoder audit (`GSE163005` `mono1`, `T = 0.0`):** Swapping SMILES shifted LFC vectors closer to the SMILES donor (`cos = 0.6821`) than the drug name (`0.4885`, `rho = -0.0091`), over a high shared background (`within-Full cos = 0.5553`). `Acetaminophen` ranked `#1` across **all three** CellGemma drug decoders (`tahoe` `AUC=0.433`, `l1000` `0.300`, `sciplex` `0.800`), and all three correlated negatively with wet-lab `LINCS L1000` (`rho = -0.56`, `-0.20`, `-0.18`; wet-lab `L1000` `AUC = 0.7231` across `18` drugs in `GSE163005 mono1`).

Questions for the model authors / community:
- Why does `CellGemma` shift predictions with SMILES (`cos = 0.6821`) while maintaining `0.5553` distinct-drug similarity and ranking `Acetaminophen` `#1` across `tahoe`, `l1000`, and `sciplex` in MS monocytes?
- Are there recommended calibration or fine-tuning recipes when transferring cancer-trained small-molecule decoders (`tahoe`, `l1000`, `sciplex`) to primary CNS macrophages vs. interferon-high blood monocytes (`GSE174188`)?

All Stage 1 JSONL outputs, scripts, `6` diagnostic figures, and `50` unit tests are included in the repo. Thanks in advance for any technical feedback!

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

I am a software engineer benchmarking Google's recent `CellGemma` (`google/cellgemma-e4b`) single-cell foundation model against simple linear baselines, negative controls, and experimental `LINCS L1000` signatures across `649` zero-cost GPU runs (`347` human donors/samples spanning `GSE163005` CSF, `GSE179427` brain macrophages, and `GSE174188` lupus PBMCs), plus `1,000`-resample donor/sample bootstraps. Our central finding in MS is **cautionary**: even across `68` brain samples (`GSE179427`, lesion `AUC = 0.286 [0.238, 0.333]`) and `4`-seed CSF ensembles (`mono1` `AUC = 0.5048`), unrelated controls (`Caffeine`, `Acetaminophen`) match or outrank MS drugs, whereas blood monocytes in systemic lupus (`GSE174188`, `261` donors) reach `0.705 [0.676, 0.733]` with tight CIs.

Because I have a computational rather than clinical background, I want to make sure our framing of `GSE163005` (`MS` vs `IIH` non-inflammatory controls, `mono1` and `CD8` pseudobulk log1p CP10k) does not misstate any biological nuance before we share the benchmark note publicly (`[NOTE_URL]`, repo: `[REPO_URL]`). If you have 5 minutes to glance at Section 1 and Section 3 of the 2-page note, any quick comment or red flag would be hugely appreciated.

Best regards,
[YOUR_NAME]
