# Phase 2: Human Multiple Sclerosis (MS) Brain & CSF Datasets

> **Europe PMC Terms & Licensing Notice:** Literature metadata and full-text citations below were retrieved via [Europe PMC](https://europepmc.org/). Review the terms at https://europepmc.org/ and check the license of each paper and repository dataset before redistribution or model fine-tuning.

Phase 1 (`GSE327907`) tests whether `google/cellgemma-e4b` beats simple baselines (`mean_shift`, `ridge_linear`) on primary human immune cells outside its training pool. Once Phase 1 establishes where CellGemma predictions are reliable, Phase 2 targets the two main compartments of progressive ("smoldering") MS where large anti-CD20 antibodies like ocrelizumab have limited CNS penetration: **brain microglia in white-matter lesions** and **cerebrospinal fluid (CSF) lymphocytes/myeloid cells**.

---

## 1. Verified Open-Access Human MS Datasets

### A. MS CSF Immune Cells (Ready-to-Load `.h5ad` in Python)
- **Paper:** *Integrated single-cell transcriptomics of cerebrospinal fluid cells in treatment-naive multiple sclerosis* (2022, *Journal of Neuroinflammation*)
- **Identifiers:** `PMID: 36536441` | `PMCID: PMC9764586` | `DOI: 10.1186/s12974-022-02667-9`
- **Europe PMC URL:** https://europepmc.org/article/PMC/PMC9764586
- **Combined Processed Dataset (Zenodo):** https://doi.org/10.5281/zenodo.6910635
  - File: `Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad` (**792.06 MiB**, HTTP 200)
  - Format advantage: Direct Python `AnnData` `.h5ad` file (no R/Seurat conversion needed).
- **Underlying GEO Cohorts Integrated:**
  - `GSE138266` (*Integrated single cell analysis of blood and cerebrospinal fluid leukocytes in multiple sclerosis*, `PMID: 31937773`, 22 human samples, `GSE138266_RAW.tar` 251.83 MiB): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE138266
  - `GSE163005` (`38` human CSF samples, `GSE163005_matrix.mtx.gz` 343.70 MiB + cluster/diagnosis/patient CSV metadata): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE163005
  - `GSE133028` (`PRJNA549712`)
- **Why it fits Phase 2:** Captures treatment-naive relapsing-remitting MS vs. control CSF across B-lineage, NK, cytotoxic T-cell, and myeloid populations without treatment confounding.

### B. MS Brain Macrophages & Microglia Across Lesion Stages
- **Paper:** *Brain macrophages acquire distinct transcriptomes in multiple sclerosis lesions and normal appearing white matter* (2022, *Acta Neuropathologica Communications*)
- **Identifiers:** `PMID: 35090578` | `PMCID: PMC8796391` | `DOI: 10.1186/s40478-021-01306-3`
- **Europe PMC URL:** https://europepmc.org/article/PMC/PMC8796391
- **GEO Accession:** `GSE179427` - https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE179427
- **Downloadable Files:**
  - `GSE179427_countmtx.csv.gz` (**1.73 MiB**, HTTP 200)
  - `GSE179427_RAW.tar` (**374.77 MiB**, HTTP 200, 87 samples)
- **Important Caveat:** `GSE179427` contains both `Homo sapiens` and `Mus musculus` samples. Because CellGemma uses human protein-coding gene tokens, any analysis must filter strictly to `Homo sapiens` samples before preprocessing.
- **Why it fits Phase 2:** Contrasts homeostatic microglia, stress-response microglia in normal-appearing white matter (NAWM), and phagocytic/activated microglia and CNS-associated macrophages (CAMs) across MS demyelinating lesion stages.

### C. Cross-Disease Human Brain Microglia Reference Atlas (HuMicA)
- **Paper:** *The Human Microglia Atlas (HuMicA) unravels changes in disease-associated microglia subsets across neurodegenerative conditions* (2025, *Nature Communications*)
- **Identifiers:** `PMID: 39820004` | `PMCID: PMC11739505` | `DOI: 10.1038/s41467-025-56124-1`
- **Europe PMC URL:** https://europepmc.org/article/PMC/PMC11739505
- **Code & Integration Archive:** https://github.com/RicardoMartins-Ferreira/HuMicA and Zenodo `10.5281/zenodo.14539369` (`RicardoMartins-Ferreira/HuMicA-v2.0.0.zip`, 11.16 MiB)
- **Scale:** Integrates 19 human brain snRNA-seq/scRNA-seq datasets (241 samples, 90,716 nuclei/cells, 9 microglia/macrophage subpopulations), including MS datasets such as `GSE118257` (Jakel et al.) and Schirmer et al. (`https://cells.ucsc.edu/?ds=ms`). Highlights a `GPNMB-high` disease-associated microglia subset expanded in MS and Alzheimer's disease.

---

## 2. Phase 2 Research Protocol (In-Silico Hypothesis Generation)

1. **Gate on Phase 1 calibration:** Check on `GSE327907` which immune cell types and perturbations CellGemma predicts accurately vs. where linear baselines win. Do not treat blind drug screens on uncalibrated compartments or decoders (such as the exploratory `tahoe` decoder screens in Phase 2 across CSF/brain subsets) as validated without negative controls.
2. **Define the disease-reversal axis:**
   - Compute pseudobulk log1p gene profiles:
     - Raw count cohorts (`GSE179427` human subset, `GSE163005` raw 10x counts, or raw-count `.h5ad` files) use `cellgemma_bench.preprocessing.pseudobulk_and_normalize` (`sum -> CP10k -> log1p`).
     - Pre-normalized `.h5ad` inputs without integer counts (such as `Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad` `.X`) fall back explicitly to arithmetic averaging per group and record `normalization_mode = "X:precomputed_log1p_mean"`.
   - Record the target "reversal vector" (`homeostatic_expr - ms_inflamed_expr`).
3. **Screen BBB-penetrant small molecules:**
   - Format candidate small molecules (FDA-approved CNS-penetrant drugs plus MS small molecules such as dimethyl fumarate, BTK inhibitors, and S1P modulators) using CellGemma's small-molecule template (`Drug name:`, `Drug SMILES:`, `Concentration:`).
   - Rank candidates by cosine / Pearson alignment between CellGemma's predicted delta and the disease-reversal vector, **and** compare against a mean-shift baseline so generic stress responses do not masquerade as disease reversal.
4. **Apply MS-specific clinical safety filters:**
   - **TNF-alpha paradox:** Exclude compounds that mimic systemic anti-TNF-alpha suppression (TNF blockade exacerbated MS in clinical trials).
   - **Pyroptosis / inflammasome flag:** Recent progressive MS trial evidence (`PMID: 40371642`, *JCI* 2025, `PMC12077908`) showed clemastine fumarate accelerated disability progression in progressive MS while enhancing pyroptosis. Monitor inflammasome/pyroptosis markers (`NLRP3`, `CASP1`, `GSDMD`, `IL1B`, `IL18`) in predicted shifts.
   - **Strictly computational output:** Report ranked hits as falsifiable hypotheses for wet-lab neuroimmunology validation, never as clinical recommendations.
