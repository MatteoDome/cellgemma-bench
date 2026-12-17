from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import safetensors.torch
import torch
from scipy import io as scipy_io
from scipy import sparse

from cellgemma_bench.baselines import leave_one_perturbation_out_mean_shift
from cellgemma_bench.decoder import (
    ExpressionDecoder,
    load_decoder_from_files,
    reconstruct_expression,
)
from cellgemma_bench.inference import (
    attach_ple_device_hook,
    build_stage1_device_map,
    generate_stage1_residuals,
    load_predictions_jsonl,
    resolve_torch_dtype,
    split_csv_arg,
)
from cellgemma_bench.metrics import evaluate_predictions


def test_cli_synthetic_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_benchmark.py"
    out_dir = tmp_path / "smoke_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    summary_csv = out_dir / "benchmark_summary.csv"
    results_json = out_dir / "benchmark_results.json"
    assert summary_csv.exists()
    assert results_json.exists()

    summary_df = pd.read_csv(summary_csv)
    assert len(summary_df) == 3
    assert set(summary_df["model"]) == {"cellgemma", "mean_shift", "ridge_linear"}
    assert summary_df["mean_pearson_delta"].notna().all()

    payload = json.loads(results_json.read_text(encoding="utf-8"))
    assert len(payload["rows"]) > 0


def _write_exported_fixture(
    root: Path, *, compress_mtx: bool = False
) -> tuple[Path, Path, Path]:
    """Create a minimal Matrix Market export with GSE327907 Seurat column names."""
    input_dir = root / "exported"
    decoder_dir = root / "decoder"
    input_dir.mkdir(parents=True, exist_ok=True)
    decoder_dir.mkdir(parents=True, exist_ok=True)

    genes = ["IFNG", "STAT1", "CXCL10", "CD14", "IL2RA", "TNF"]
    donors = ["464", "467"]
    cell_types = ["mono", "CD4_Tn"]
    stims = ["Baseline", "IFNa", "TNFa", "IL2"]

    rng = np.random.default_rng(123)
    rows: list[np.ndarray] = []
    meta_rows: list[dict[str, str]] = []
    cell_idx = 0
    for d in donors:
        for ct in cell_types:
            for st in stims:
                for _ in range(2):
                    rows.append(rng.integers(1, 20, size=len(genes)).astype(np.float32))
                    meta_rows.append(
                        {
                            "cell_barcode": f"cell_{cell_idx}",
                            "donor": d,
                            "minor_label_short": ct,
                            "stim": st,
                        }
                    )
                    cell_idx += 1

    counts = sparse.csr_matrix(np.vstack(rows))
    mtx_plain = input_dir / "counts.mtx"
    scipy_io.mmwrite(str(mtx_plain), counts)
    if compress_mtx:
        (input_dir / "counts.mtx.gz").write_bytes(gzip.compress(mtx_plain.read_bytes()))
        mtx_plain.unlink()
    pd.DataFrame({"gene_symbol": genes}).to_csv(
        input_dir / "genes.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    pd.DataFrame(meta_rows).to_csv(
        input_dir / "cells.tsv.gz", sep="\t", index=False, compression="gzip"
    )

    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[8, 8]).eval()
    (decoder_dir / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [8, 8]}), encoding="utf-8"
    )
    (decoder_dir / "mean_delta_global.json").write_text(
        json.dumps(dict.fromkeys(genes, 0.0)), encoding="utf-8"
    )
    cloned = {k: v.clone() for k, v in decoder.state_dict().items()}
    safetensors.torch.save_file(cloned, str(decoder_dir / "model.safetensors"))

    kg_path = root / "kg_sentences.json"
    kg_path.write_text(
        json.dumps(
            {
                "IFNA1": "Type I interferon.",
                "TNF": "Tumor necrosis factor.",
                "IL2": "Interleukin 2.",
            }
        ),
        encoding="utf-8",
    )
    return input_dir, decoder_dir, kg_path


def test_cli_gse327907_columns_filters_and_missing_column_fails(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_benchmark.py"
    input_dir, decoder_dir, kg_path = _write_exported_fixture(tmp_path, compress_mtx=True)

    preds_path = tmp_path / "preds.jsonl"
    pred_lines = [
        json.dumps(
            {
                "cell_type": "mono",
                "treatment": trt,
                "donor": d,
                "residual_text": "+STAT1 -CD14",
            }
        )
        for trt in ("IFNa", "TNFa")
        for d in ("464", "467")
    ]
    preds_path.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input-dir",
            str(input_dir),
            "--decoder-dir",
            str(decoder_dir),
            "--kg-sentences-json",
            str(kg_path),
            "--predictions-jsonl",
            str(preds_path),
            "--donor-col",
            "donor",
            "--cell-type-col",
            "minor_label_short",
            "--treatment-col",
            "stim",
            "--treatments",
            "IFNa,TNFa",
            "--cell-types",
            "mono",
            "--top-k",
            "3",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    payload = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    rows = payload["rows"]
    assert len(rows) > 0
    assert {r["cell_type"] for r in rows} == {"mono"}
    assert {r["treatment"] for r in rows} == {"IFNa", "TNFa"}

    # Missing column must fail fast with non-zero exit code.
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input-dir",
            str(input_dir),
            "--decoder-dir",
            str(decoder_dir),
            "--predictions-jsonl",
            str(preds_path),
            "--cell-type-col",
            "nonexistent_col",
            "--output-dir",
            str(tmp_path / "bad_out"),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
    assert "nonexistent_col" in bad_proc.stderr


def test_na_sentinels_duplicate_cols_and_unknown_filters_raise(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import run_benchmark as rb

    input_dir, _, _ = _write_exported_fixture(tmp_path)

    # Duplicate column flags fail fast.
    with pytest.raises(ValueError, match="distinct"):
        rb._load_exported_dataset(
            input_dir,
            protein_coding_genes=None,
            donor_col="donor",
            cell_type_col="donor",
            treatment_col="stim",
        )

    # Comma-only filter raises ValueError.
    with pytest.raises(ValueError, match="Filter argument"):
        split_csv_arg(",")

    # Valid dataset loaded, then unknown treatment/cell-type filters fail fast.
    pb = rb._load_exported_dataset(
        input_dir,
        protein_coding_genes=None,
        donor_col="donor",
        cell_type_col="minor_label_short",
        treatment_col="stim",
    )
    with pytest.raises(ValueError, match="Requested --treatments not found"):
        rb._pair_controls_and_deltas(pb, allowed_treatments=["IFNa", "TYPO_TRT"])
    with pytest.raises(ValueError, match="Requested --cell-types not found"):
        rb._pair_controls_and_deltas(pb, allowed_cell_types=["mono", "TYPO_CT"])

    # R literal NA in genes.tsv.gz raises ValueError (not AttributeError).
    genes_df = pd.read_csv(input_dir / "genes.tsv.gz", sep="\t", dtype=str, keep_default_na=False)
    genes_df.loc[0, "gene_symbol"] = "NA"
    genes_df.to_csv(input_dir / "genes.tsv.gz", sep="\t", index=False, compression="gzip")
    with pytest.raises(ValueError, match="Missing or sentinel values"):
        rb._load_exported_dataset(
            input_dir,
            protein_coding_genes=None,
            donor_col="donor",
            cell_type_col="minor_label_short",
            treatment_col="stim",
        )

    # Restore valid gene_symbol and test NA sentinel in cells.tsv.gz.
    genes_df.loc[0, "gene_symbol"] = "IFNG"
    genes_df.to_csv(input_dir / "genes.tsv.gz", sep="\t", index=False, compression="gzip")
    cells_df = pd.read_csv(input_dir / "cells.tsv.gz", sep="\t", dtype=str, keep_default_na=False)
    cells_df.loc[0, "minor_label_short"] = "NA"
    cells_df.to_csv(input_dir / "cells.tsv.gz", sep="\t", index=False, compression="gzip")
    with pytest.raises(ValueError, match="Missing or sentinel values"):
        rb._load_exported_dataset(
            input_dir,
            protein_coding_genes=None,
            donor_col="donor",
            cell_type_col="minor_label_short",
            treatment_col="stim",
        )


def test_stage1_checkpoint_resume_skips_completed_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import run_benchmark as rb

    input_dir, decoder_dir, kg_path = _write_exported_fixture(tmp_path)
    pb = rb._load_exported_dataset(
        input_dir,
        protein_coding_genes=["IFNG", "STAT1", "CXCL10", "CD14", "IL2RA", "TNF"],
        donor_col="donor",
        cell_type_col="minor_label_short",
        treatment_col="stim",
    )
    decoder, _ = load_decoder_from_files(decoder_dir)
    kg = json.loads(kg_path.read_text(encoding="utf-8"))
    out_dir = tmp_path / "ckpt_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate 1 completed key in stage1_predictions.jsonl.
    expected_sig = {
        "model_id": "google/cellgemma-e4b",
        "decoder_dataset": "parse",
        "decoder_dir": None,
        "load_in_4bit": False,
        "dtype": "auto",
        "max_new_tokens": 2048,
        "treatments": ["IFNa", "TNFa"],
        "cell_types": ["mono"],
    }
    ckpt_file = out_dir / "stage1_predictions.jsonl"
    ckpt_file.write_text(
        json.dumps(
            {
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "464",
                "residual_text": "+CXCL10",
                "run_signature": expected_sig,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    seen_keys: list[tuple[str, str, str]] = []

    def fake_generate(
        prompts_with_keys: list[tuple[tuple[str, str, str], str]],
        **kwargs: object,
    ) -> dict[tuple[str, str, str], str]:
        out: dict[tuple[str, str, str], str] = {}
        on_item = kwargs.get("on_item")
        for key, _prompt in prompts_with_keys:
            seen_keys.append(key)
            val = "+STAT1"
            out[key] = val
            if callable(on_item):
                on_item(key, val)
        return out

    monkeypatch.setattr("cellgemma_bench.inference.generate_stage1_residuals", fake_generate)
    rb.run_benchmark(
        pb=pb,
        kg_sentences=kg,
        decoder=decoder,
        output_dir=out_dir,
        synthetic_smoke=False,
        run_model=True,
        allowed_treatments=["IFNa", "TNFa"],
        allowed_cell_types=["mono"],
        top_k_metric=3,
    )

    assert ("mono", "IFNa", "464") not in seen_keys
    assert set(seen_keys) == {
        ("mono", "IFNa", "467"),
        ("mono", "TNFa", "464"),
        ("mono", "TNFa", "467"),
    }
    saved_lines = [json.loads(line) for line in ckpt_file.read_text(encoding="utf-8").splitlines()]
    assert len(saved_lines) == 4

    # Verify the pre-populated +CXCL10 residual actually scored the ("mono", "IFNa", "464") row.
    paired = rb._pair_controls_and_deltas(
        pb, allowed_treatments=["IFNa", "TNFa"], allowed_cell_types=["mono"]
    )
    deltas_by_trt = {
        trt: np.vstack([pair[1] for pair in dmap.values()])
        for trt, dmap in paired["mono"].items()
    }
    mean_shift = leave_one_perturbation_out_mean_shift(deltas_by_trt, "IFNa")
    ctrl_464, true_464 = paired["mono"]["IFNa"]["464"]
    baseline_464 = np.maximum(0.0, ctrl_464 + mean_shift).astype(np.float32)
    _, expected_lfc = reconstruct_expression(
        "+CXCL10", pb.genes, ctrl_464, baseline_464, decoder
    )
    expected_r = evaluate_predictions(
        [
            {
                "model": "cellgemma",
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "464",
                "pred_delta": expected_lfc,
                "true_delta": true_464,
            }
        ],
        top_k=3,
    )["pearson_delta"].iloc[0]
    res_payload = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    actual_row = [
        r
        for r in res_payload["rows"]
        if r["model"] == "cellgemma" and r["treatment"] == "IFNa" and r["donor"] == "464"
    ][0]
    assert actual_row["pearson_delta"] == pytest.approx(expected_r)

    # Resuming with a mismatched --treatments filter must fail fast on run_signature mismatch.
    with pytest.raises(ValueError, match="run_signature"):
        rb.run_benchmark(
            pb=pb,
            kg_sentences=kg,
            decoder=decoder,
            output_dir=out_dir,
            synthetic_smoke=False,
            run_model=True,
            allowed_treatments=["IFNa", "IL2"],
            allowed_cell_types=["mono"],
            top_k_metric=3,
        )

    # Truncated JSONL line must raise descriptive ValueError with line number.
    bad_jsonl = tmp_path / "truncated.jsonl"
    bad_jsonl.write_text('{"cell_type": "mono", "treatment":\n', encoding="utf-8")
    with pytest.raises(ValueError, match="at line 1"):
        load_predictions_jsonl(bad_jsonl, ("cell_type", "treatment", "donor"))


def test_resolve_torch_dtype_and_quantization_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import run_benchmark as rb

    args = rb.parse_args(
        [
            "--synthetic-smoke",
            "--output-dir",
            "/tmp/test",
            "--load-in-4bit",
            "--dtype",
            "float16",
        ]
    )
    assert args.load_in_4bit is True
    assert args.dtype == "float16"
    assert args.max_new_tokens == 2048

    custom_tokens_args = rb.parse_args(
        ["--synthetic-smoke", "--output-dir", "/tmp/test", "--max-new-tokens", "1024"]
    )
    assert custom_tokens_args.max_new_tokens == 1024

    assert resolve_torch_dtype("float16") == torch.float16
    assert resolve_torch_dtype("bfloat16") == torch.bfloat16
    assert resolve_torch_dtype("float32") == torch.float32
    with pytest.raises(ValueError, match="Unsupported dtype"):
        resolve_torch_dtype("float8")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (7, 5))
    assert resolve_torch_dtype("auto") == torch.float32
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 0))
    assert resolve_torch_dtype("auto") == torch.bfloat16


def test_colab_notebook_structure_and_ascii() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "run_gse327907_colab.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert raw.isascii()
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert all(isinstance(c.get("id"), str) and c["id"] for c in cells)
    assert len({c["id"] for c in cells}) == len(cells)
    cell_types = {c["cell_type"] for c in cells}
    assert {"markdown", "code"}.issubset(cell_types)
    full_source = "\n".join("".join(c["source"]) for c in cells)
    assert "--cell-type-col minor_label_short" in full_source
    assert "--treatment-col stim" in full_source
    assert "--load-in-4bit" in full_source
    assert "--dtype float32" in full_source
    assert "SeuratObject" in full_source
    assert "curl -fL" in full_source


def test_kaggle_notebook_structure_and_ascii(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "run_gse327907_kaggle.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert raw.isascii()
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert all(isinstance(c.get("id"), str) and c["id"] for c in cells)
    assert len({c["id"] for c in cells}) == len(cells)
    cell_types = {c["cell_type"] for c in cells}
    assert {"markdown", "code"}.issubset(cell_types)
    full_source = "\n".join("".join(c["source"]) for c in cells)
    assert "/kaggle/working/cellgemma-bench" in full_source
    assert "--cell-type-col" in full_source and "minor_label_short" in full_source
    assert "--treatment-col" in full_source and "stim" in full_source
    assert "--load-in-4bit" in full_source
    assert "float32" in full_source
    assert "SeuratObject" in full_source
    assert "curl -fL" in full_source
    assert "if p.exists()" in full_source
    assert "export CODENAME" in full_source
    assert "RUN_PILOT = False" in full_source
    assert "RUN_MS_PANEL = True" in full_source
    assert "outputs/ms_panel" in full_source
    assert "RUN_FULL = False" in full_source
    assert "--max-new-tokens" in full_source

    # Behavioral regression check: Cell 1 must fall through to unpacked /kaggle/input
    # directory when no zip exists on disk.
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    cell1_lines = [
        line
        for line in "".join(code_cells[0]["source"]).splitlines()
        if not line.lstrip().startswith("!")
    ]
    fake_working = tmp_path / "working"
    fake_input = tmp_path / "input"
    fake_working.mkdir()
    dataset_dir = fake_input / "cellgemma-bench"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "pyproject.toml").write_text('[project]\nname = "cellgemma-bench"\n', "utf-8")

    patched_cell1 = "\n".join(cell1_lines)
    patched_cell1 = patched_cell1.replace("/kaggle/working", str(fake_working))
    patched_cell1 = patched_cell1.replace("/kaggle/input", str(fake_input))

    monkeypatch.chdir(tmp_path)
    exec(compile(patched_cell1, "<kaggle_cell_1>", "exec"), {})
    assert Path.cwd().resolve() == (fake_working / "cellgemma-bench").resolve()
    assert (fake_working / "cellgemma-bench" / "pyproject.toml").exists()


def test_kaggle_phase2_notebook_structure_and_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "run_ms_phase2_kaggle.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert raw.isascii()
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert all(isinstance(c.get("id"), str) and c["id"] for c in cells)
    assert len({c["id"] for c in cells}) == len(cells)
    assert {"markdown", "code"}.issubset({c["cell_type"] for c in cells})
    full_source = "\n".join("".join(c["source"]) for c in cells)
    assert "Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad" in full_source
    assert "zenodo.org/records/6910635" in full_source
    assert "--load-in-4bit" in full_source
    assert "float32" in full_source
    assert "run_ms_phase2.py" in full_source

    code_cells = [c for c in cells if c["cell_type"] == "code"]
    cell1_lines = [
        line
        for line in "".join(code_cells[0]["source"]).splitlines()
        if not line.lstrip().startswith("!")
    ]
    fake_working = tmp_path / "working_p2"
    fake_input = tmp_path / "input_p2"
    fake_working.mkdir()
    dataset_dir = fake_input / "cellgemma-bench"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "pyproject.toml").write_text('[project]\nname = "cellgemma-bench"\n', "utf-8")

    patched_cell1 = "\n".join(cell1_lines)
    patched_cell1 = patched_cell1.replace("/kaggle/working", str(fake_working))
    patched_cell1 = patched_cell1.replace("/kaggle/input", str(fake_input))

    monkeypatch.chdir(tmp_path)
    exec(compile(patched_cell1, "<kaggle_phase2_cell_1>", "exec"), {})
    assert Path.cwd().resolve() == (fake_working / "cellgemma-bench").resolve()
    assert (fake_working / "cellgemma-bench" / "pyproject.toml").exists()


def test_stage1_device_map_and_ple_hook() -> None:
    import types
    from typing import Any, cast

    dmap_2gpu, offload_2gpu = build_stage1_device_map(
        has_per_layer_embeddings=True,
        load_in_4bit=True,
        compute_dtype=torch.float32,
        gpu_count=2,
    )
    assert isinstance(dmap_2gpu, dict)
    assert dmap_2gpu["model.embed_tokens_per_layer"] == 1
    assert dmap_2gpu["model.embed_tokens"] == 0
    assert dmap_2gpu["model.layers"] == 0
    assert offload_2gpu is False

    dmap_1gpu, offload_1gpu = build_stage1_device_map(
        has_per_layer_embeddings=True,
        load_in_4bit=True,
        compute_dtype=torch.float32,
        gpu_count=1,
    )
    assert isinstance(dmap_1gpu, dict)
    assert dmap_1gpu["model.embed_tokens_per_layer"] == "cpu"
    assert offload_1gpu is True

    assert build_stage1_device_map(False, True, torch.float32, 2) == ("auto", False)
    assert build_stage1_device_map(True, True, torch.bfloat16, 2) == ("auto", False)

    class _FakeBase(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens: torch.nn.Module = torch.nn.Embedding(4, 3)
            self.embed_tokens_per_layer: torch.nn.Module = torch.nn.Embedding(4, 2)

    class _FakeWrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeBase()

    wrapper = _FakeWrapper()
    assert attach_ple_device_hook(wrapper) is False

    transferred: list[torch.device] = []

    class _FakeOutput:
        def to(self, device: torch.device) -> str:
            transferred.append(device)
            return f"moved_to_{device}"

    class _CrossDevicePle(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)

        def forward(self, _x: torch.Tensor) -> _FakeOutput:
            return _FakeOutput()

    wrapper.model.embed_tokens_per_layer = _CrossDevicePle()
    assert attach_ple_device_hook(wrapper) is True
    hook_result = wrapper.model.embed_tokens_per_layer(torch.tensor([0]))
    assert hook_result == "moved_to_cpu"
    assert transferred == [torch.device("cpu")]

    # Single AlignDevicesHook-like stub with offload=True retargets execution_device to CPU
    class _OffloadHookStub:
        def __init__(self, execution_device: object, offload: bool = True) -> None:
            self.execution_device = execution_device
            self.offload = offload

    hook_single = _OffloadHookStub(execution_device=0, offload=True)
    ple_single = _CrossDevicePle()
    object.__setattr__(ple_single, "_hf_hook", hook_single)
    wrapper.model.embed_tokens_per_layer = ple_single
    assert attach_ple_device_hook(wrapper) is True
    assert hook_single.execution_device == torch.device("cpu")

    # Nested SequentialHook-like stub retargets inner offload hook to CPU
    class _SeqHookStub:
        def __init__(self, hooks: list[object]) -> None:
            self.hooks = hooks

    inner_offload = _OffloadHookStub(execution_device=0, offload=True)
    inner_non_offload = _OffloadHookStub(execution_device=1, offload=False)
    ple_seq = _CrossDevicePle()
    object.__setattr__(ple_seq, "_hf_hook", _SeqHookStub([inner_non_offload, inner_offload]))
    wrapper.model.embed_tokens_per_layer = ple_seq
    assert attach_ple_device_hook(wrapper) is True
    assert inner_offload.execution_device == torch.device("cpu")
    assert inner_non_offload.execution_device == 1

    # Non-offloaded 2x T4 4-bit stub keeps execution_device=1 untouched
    hook_4bit = _OffloadHookStub(execution_device=1, offload=False)
    ple_4bit = _CrossDevicePle()
    object.__setattr__(ple_4bit, "_hf_hook", hook_4bit)
    wrapper.model.embed_tokens_per_layer = ple_4bit
    assert attach_ple_device_hook(wrapper) is True
    assert hook_4bit.execution_device == 1

    # No _hf_hook + non-meta cross-device PLE registers pre_hook and post_hook
    class _FakeTensor:
        def __init__(self, dev: str) -> None:
            self.dev = dev

        def to(self, device: object) -> _FakeTensor:
            return _FakeTensor(str(device))

    seen_input_devs: list[str] = []

    class _CpuPleNonMeta(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(2, 2, device="cpu"), requires_grad=False)

        def forward(self, x: _FakeTensor) -> _FakeOutput:
            seen_input_devs.append(x.dev)
            return _FakeOutput()

    class _MetaEmb(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(2, 2, device="meta"), requires_grad=False)

    transferred.clear()
    wrapper_cross = _FakeWrapper()
    wrapper_cross.model.embed_tokens = _MetaEmb()
    wrapper_cross.model.embed_tokens_per_layer = _CpuPleNonMeta()
    assert attach_ple_device_hook(wrapper_cross) is True
    out_cross = wrapper_cross.model.embed_tokens_per_layer(_FakeTensor("meta"))
    assert seen_input_devs == ["cpu"]
    assert out_cross == "moved_to_meta"
    assert transferred == [torch.device("meta")]

    # Gemma4TextScaledWordEmbedding non-persistent embed_scale buffer + base buffer alignment
    class _TrackedBuffer:
        def __init__(self, dev_type: str) -> None:
            self.device: Any = types.SimpleNamespace(type=dev_type)
            self.moved_to: list[torch.device] = []

        def to(self, device: torch.device) -> _TrackedBuffer:
            self.moved_to.append(device)
            self.device = device
            return self

    ple_buf = _CrossDevicePle()
    ple_scale = _TrackedBuffer("cuda")
    ple_buf._buffers["embed_scale"] = cast(torch.Tensor, ple_scale)
    object.__setattr__(ple_buf, "_hf_hook", _OffloadHookStub(execution_device=0, offload=True))

    base_buf = _TrackedBuffer("cpu")
    wrapper_buf = _FakeWrapper()
    wrapper_buf.model.embed_tokens = _MetaEmb()
    wrapper_buf.model.embed_tokens_per_layer = ple_buf
    wrapper_buf.model._buffers["direct_scale"] = cast(torch.Tensor, base_buf)
    assert attach_ple_device_hook(wrapper_buf) is True
    assert ple_scale.moved_to == [torch.device("cpu")]
    assert base_buf.moved_to == [torch.device("meta")]


def test_generate_stage1_residuals_wrappers_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    from cellgemma_bench.inference import build_stage1_device_map

    with pytest.raises(ValueError, match="temperature"):
        generate_stage1_residuals([(("a",), "p")], "m", temperature=-0.1, max_new_tokens=16)
    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_stage1_residuals([(("a",), "p")], "m", temperature=0.7, max_new_tokens=0)

    captured_prompts: list[str] = []
    captured_eos: list[list[int] | None] = []
    callback_items: list[tuple[tuple[str, str], str]] = []

    class _Batch(dict[str, torch.Tensor]):
        def to(self, _device: object) -> _Batch:
            return self

    class _FakeTokenizer:
        eos_token_id = 1
        pad_token_id = 0
        unk_token_id = 3

        @classmethod
        def from_pretrained(cls, _model_id: str) -> _FakeTokenizer:
            return cls()

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 106 if tok == "<turn|>" else self.unk_token_id

        def __call__(
            self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True
        ) -> _Batch:
            assert return_tensors == "pt"
            assert add_special_tokens is False
            captured_prompts.append(text)
            return _Batch({"input_ids": torch.tensor([[2, 10, 11]], dtype=torch.long)})

        def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = False) -> str:
            assert skip_special_tokens is True
            assert token_ids.tolist() == [50, 51]
            return "  +MX1 -MT-CO1  "

    class _FakeCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(16, 4)

        @property
        def device(self) -> torch.device:
            return torch.device("cpu")

        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: object) -> _FakeCausalLM:
            return cls()

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.emb

        def generate(self, **kwargs: object) -> torch.Tensor:
            captured_gen_kwargs.append(dict(kwargs))
            eos_arg = kwargs.get("eos_token_id")
            captured_eos.append(list(eos_arg) if isinstance(eos_arg, list) else None)
            input_ids = kwargs["input_ids"]
            assert isinstance(input_ids, torch.Tensor)
            return torch.cat([input_ids, torch.tensor([[50, 51]], dtype=torch.long)], dim=1)

    class _FakeConfig:
        hidden_size_per_layer_input = 256
        num_hidden_layers = 10

        @classmethod
        def from_pretrained(cls, _model_id: str) -> _FakeConfig:
            return cls()

    captured_gen_kwargs: list[dict[str, object]] = []
    fake_tf = types.SimpleNamespace(
        AutoConfig=_FakeConfig,
        AutoTokenizer=_FakeTokenizer,
        AutoModelForCausalLM=_FakeCausalLM,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    res = generate_stage1_residuals(
        [(("mono", "IFNa"), "hello prompt")],
        model_id="fake/cellgemma",
        temperature=0.7,
        max_new_tokens=64,
        load_in_4bit=False,
        dtype_name="float32",
        seed=42,
        on_item=lambda k, v: callback_items.append((k, v)),
    )
    assert res == {("mono", "IFNa"): "+MX1 -MT-CO1"}
    assert callback_items == [(("mono", "IFNa"), "+MX1 -MT-CO1")]
    assert captured_prompts[0].startswith("<bos><|turn>user\nhello prompt<turn|>\n<|turn>model\n")
    assert captured_eos == [[1, 106]]
    assert captured_gen_kwargs[0]["do_sample"] is True
    assert captured_gen_kwargs[0]["temperature"] == 0.7

    # Greedy temperature=0.0 must set do_sample=False and omit temperature kwarg
    generate_stage1_residuals(
        [(("mono", "IFNa"), "hello prompt")],
        model_id="fake/cellgemma",
        temperature=0.0,
        max_new_tokens=64,
        load_in_4bit=False,
        dtype_name="float32",
    )
    assert captured_gen_kwargs[-1]["do_sample"] is False
    assert "temperature" not in captured_gen_kwargs[-1]

    with pytest.raises(ValueError, match="temperature"):
        generate_stage1_residuals(
            [(("mono", "IFNa"), "hello")],
            model_id="fake/cellgemma",
            temperature=-0.1,
            max_new_tokens=64,
        )

    # Unquantized FP32 multi-GPU map offloads PLE to CPU and splits layers 45/55 across GPUs
    fp32_map, cpu_offload = build_stage1_device_map(
        has_per_layer_embeddings=True,
        load_in_4bit=False,
        compute_dtype=torch.float32,
        gpu_count=2,
        num_hidden_layers=42,
    )
    assert cpu_offload is True
    assert isinstance(fp32_map, dict)
    assert fp32_map["model.embed_tokens_per_layer"] == "cpu"
    assert fp32_map["model.embed_tokens"] == 0
    assert fp32_map["lm_head"] == 0
    assert fp32_map["model.layers.0"] == 0
    assert fp32_map["model.layers.17"] == 0
    assert fp32_map["model.layers.18"] == 1
    assert fp32_map["model.layers.41"] == 1
    assert fp32_map["model.norm"] == 1


def test_phase1_checkpoint_and_cli_guards(tmp_path: Path) -> None:
    from cellgemma_bench.inference import load_predictions_jsonl

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_benchmark as rb

    nosig_jsonl = tmp_path / "nosig.jsonl"
    nosig_row = {
        "cell_type": "mono",
        "treatment": "IFNa",
        "donor": "464",
        "residual_text": "+A",
    }
    nosig_jsonl.write_text(json.dumps(nosig_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required 'run_signature'"):
        load_predictions_jsonl(
            nosig_jsonl,
            ("cell_type", "treatment", "donor"),
            expected_signature={"k": 1},
            require_signature=True,
        )
    null_res_jsonl = tmp_path / "null_res.jsonl"
    null_row = {
        "cell_type": "mono",
        "treatment": "IFNa",
        "donor": "464",
        "residual_text": None,
    }
    null_res_jsonl.write_text(json.dumps(null_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'residual_text' must be a string"):
        load_predictions_jsonl(null_res_jsonl, ("cell_type", "treatment", "donor"))

    with pytest.raises(ValueError, match="--synthetic-smoke cannot be combined"):
        rb.main(
            [
                "--synthetic-smoke",
                "--input-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )

    input_dir, decoder_dir, kg_path = _write_exported_fixture(tmp_path)
    pb = rb._load_exported_dataset(
        input_dir,
        protein_coding_genes=["IFNG", "STAT1", "CXCL10", "CD14", "IL2RA", "TNF"],
        donor_col="donor",
        cell_type_col="minor_label_short",
        treatment_col="stim",
    )
    dec, _ = load_decoder_from_files(decoder_dir)
    kg = json.loads(kg_path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="paired treatment"):
        rb.run_benchmark(
            pb=pb,
            kg_sentences=kg,
            decoder=dec,
            output_dir=tmp_path / "lt2",
            synthetic_smoke=True,
            allowed_treatments=["IFNa"],
            allowed_cell_types=["mono"],
        )
