# Repository Engineering Conventions

## Commands
- Install/sync dev environment: `uv sync`
- Run test suite: `uv run pytest -v`
- Run linter: `uv run ruff check .`
- Run strict type checker: `uv run mypy src tests scripts`
- Run offline smoke benchmark: `uv run python scripts/run_benchmark.py --synthetic-smoke --output-dir /tmp/cellgemma_smoke`

## Guardrails
- Keep heavy data and model weights (`*.rds`, `*.h5ad`, `*.safetensors`, `data/`, `outputs/`) out of git and off low-disk local machines.
- Use strict ASCII punctuation only (`-`, straight quotes) in all code, comments, docs, and tests.
- Never silently mask missing columns, keys, or zero denominators; validate and raise explicit `ValueError` or `KeyError`.
- Always put `ExpressionDecoder` into `.eval()` mode before inference.
- Never run `google/cellgemma-e4b` in `float16` on pre-Ampere GPUs (`sm_75` T4); use `bfloat16` on Ampere+ (`sm_80+`) or `--load-in-4bit --dtype float32` on T4.
