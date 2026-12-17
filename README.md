# cellgemma-bench

Contamination-free evaluation harness for **CellGemma** (`google/cellgemma-e4b`) on Phase 1 human PBMC perturbations (**GSE327907**, `PMC13651199`, *Genome Medicine* 2026) and Phase 2 human multiple sclerosis (MS) brain/CSF disease-reversal screens (**Muenster CSF**, **GSE179427**, **GSE163005**).

## Keeping Everything Free ($0 GPU Options)

Running `google/cellgemma-e4b` weights (~14.4 GiB) and converting `GSE327907_seurat_v5_object.rds` (~1.81 GiB) exceeds a 16 GB laptop, so heavy GPU inference runs on free cloud GPUs:

- **Free Kaggle Notebooks (Recommended - 2x T4, 30 GB VRAM total, 30 GB CPU RAM, 30 free GPU hrs/week):**
  - Phase 1 (`GSE327907`): [notebooks/run_gse327907_kaggle.ipynb](notebooks/run_gse327907_kaggle.ipynb)
  - Phase 2 Panel A (Muenster CSF `.h5ad` + `GSE179427` brain): [notebooks/run_ms_phase2_kaggle.ipynb](notebooks/run_ms_phase2_kaggle.ipynb)
  - Phase 2 Panel B Anchored + Negative Controls (`GSE163005` CSF): [notebooks/run_ms_phase2_panelb_kaggle.ipynb](notebooks/run_ms_phase2_panelb_kaggle.ipynb)
  - Stage 6-7 Ablations (Contrastive, Donor Bootstrap, Unquantized `float32`, Full `26`-Drug `4`-Seed Ensemble): [notebooks/run_ms_phase2_ablations_kaggle.ipynb](notebooks/run_ms_phase2_ablations_kaggle.ipynb)
  - Use `--load-in-4bit --dtype float32` on T4 GPUs (avoid `float16` overflow on pre-Ampere `sm_75` GPUs).
- **Free Google Colab (T4, 15 GB VRAM, 12.7 GB CPU RAM):** Use [notebooks/run_gse327907_colab.ipynb](notebooks/run_gse327907_colab.ipynb) with `--load-in-4bit --dtype float32` (`bitsandbytes` 4-bit NF4 quantization). Colab's 12.7 GB CPU RAM ceiling is tight when decompressing `GSE327907_seurat_v5_object.rds`.
- **Resumable checkpoints:** Stage 1 generations flush incrementally to `<output-dir>/stage1_predictions.jsonl` (Phase 1) or `<output-dir>/stage1_drug_predictions.jsonl` (Phase 2) so interrupted sessions resume from saved `run_signature` entries.

## Datasets, CLI Entrypoints, and Reports

- **Phase 1 (`scripts/run_benchmark.py`):** Evaluates 7 cytokines (`IFNa`, `TNFa`, `IL1B`, `IL2`, `IL4`, `IL10`, `TGFb1`) and complex stimuli (`LPS`, `CD3`, `Cytostim`, `BCS`) from `GSE327907` using leave-one-perturbation-out `mean_shift` and `ridge_linear` baselines.
- **Phase 2 (`scripts/run_ms_phase2.py`):** Evaluates MS disease-reversal drug panels (`panel_a`, `panel_b`, `panel_b_anchored`, `all`) and LOO contrastive negative-control scores against `--h5ad`, `--compartments-npz`, `--gse179427-*`, or `--gse163005-dir` cohorts.
- **Donor Bootstrap (`scripts/gse163005_patient_bootstrap.py`):** Computes `1,000`-resample stratified MS vs. IIH patient-level bootstrap CIs using `GSE163005_annotation_patients.csv.gz` and `--save-lfc-npz` outputs.
- **Figures (`scripts/make_figures.py`):** Generates four 300 DPI PNG + vector PDF figures under `docs/figures/`.
- **Analysis (`scripts/analyze_results.py`):** Validates CSV/JSON/JSONL artifacts and generates summary Markdown reports.
- **Documentation & Results:**
  - Workshop / bioRxiv-style benchmark manuscript + Figures 1-4: [docs/benchmark_note.md](docs/benchmark_note.md)
  - Full `501`-evaluation report and ablation tables: [docs/evaluation_report.md](docs/evaluation_report.md)
  - Cohort sources and MS safety filter protocol: [docs/ms_phase2_datasets.md](docs/ms_phase2_datasets.md)
  - Ready-to-use community & author vetting templates: [docs/outreach_templates.md](docs/outreach_templates.md)

## Local Development, Extras, and Packaging

Optional dependency extras in `pyproject.toml`:
- `.[inference]`: Hugging Face `transformers>=5.0.0`, `accelerate>=1.1.0`, `bitsandbytes>=0.45.0` (GPU hosts)
- `.[phase2]`: `anndata>=0.10.0` (for `.h5ad` inputs)
- `.[viz]`: `matplotlib>=3.9.0` (for `scripts/make_figures.py`)

```bash
uv sync --extra viz
uv run pytest -v
uv run ruff check .
uv run mypy src tests scripts
uv run python scripts/make_figures.py
uv run python scripts/run_benchmark.py --synthetic-smoke --output-dir /tmp/cellgemma_smoke
uv run python scripts/run_ms_phase2.py --synthetic-smoke --drug-panel panel_b_anchored --output-dir /tmp/ms_smoke
```

To package a minimal source archive (`dist/cellgemma_bench.zip`, excluding `data/` and `outputs/`) for Kaggle upload:

```bash
python -c "import pathlib, zipfile; r=pathlib.Path('.'); z=zipfile.ZipFile('dist/cellgemma_bench.zip','w',zipfile.ZIP_DEFLATED); [z.write(p,p.relative_to(r)) for p in sorted([*r.glob('*.toml'),*r.glob('*.md'),*r.glob('src/**/*.py'),*r.glob('scripts/*.py'),*r.glob('scripts/*.R'),*r.glob('tests/**/*'),*r.glob('notebooks/*.ipynb'),*r.glob('docs/*.md')]) if p.is_file() and '__pycache__' not in p.parts]"
```
