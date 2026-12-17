from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch

from cellgemma_bench.decoder import (
    ExpressionDecoder,
    load_decoder_from_files,
    reconstruct_expression,
)


def test_expression_decoder_nonnegative_invariant_under_extreme_negative_output() -> None:
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32], max_exp_arg=88.0)
    with torch.no_grad():
        final_linear = decoder.mlp[-1]
        assert isinstance(final_linear, torch.nn.Linear)
        final_linear.weight.zero_()
        final_linear.bias.fill_(-1000.0)
    decoder.eval()

    features = torch.zeros((4, 12), dtype=torch.float32)
    baseline = torch.tensor([0.0, 0.5, 2.0, 10.0], dtype=torch.float32)
    with torch.no_grad():
        deltas = decoder(features, baseline)

    assert torch.isfinite(deltas).all()
    post_expr = baseline + deltas.view(-1)
    assert (post_expr >= 0.0).all()


def test_safetensors_roundtrip_and_rank_order(tmp_path: Path) -> None:
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16]).eval()
    cfg = {"input_dim": 12, "hidden_dims": [16, 16]}
    mean_deltas = {"GENE_A": 0.5, "GENE_B": -0.2, "GENE_C": 0.0}

    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "mean_delta_global.json").write_text(
        json.dumps(mean_deltas), encoding="utf-8"
    )
    cloned_state = {k: v.clone() for k, v in decoder.state_dict().items()}
    safetensors.torch.save_file(cloned_state, str(tmp_path / "model.safetensors"))

    loaded_decoder, loaded_means = load_decoder_from_files(tmp_path)
    assert loaded_means == mean_deltas

    genes = ["GENE_A", "GENE_B", "GENE_C"]
    ctrl = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    mean_vec = np.array([loaded_means[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl + mean_vec)

    pred_expr, pred_lfc = reconstruct_expression(
        text="+GENE_A -GENE_B",
        genes=genes,
        ctrl_expr=ctrl,
        baseline=baseline,
        decoder=loaded_decoder,
    )
    assert pred_expr.shape == (3,)
    assert pred_lfc.shape == (3,)
    np.testing.assert_allclose(pred_lfc, pred_expr - ctrl, rtol=1e-6)
    # GENE_C was not predicted in residuals so it stays at baseline.
    np.testing.assert_allclose(pred_expr[2], baseline[2], rtol=1e-6)

    # Single-gene prediction (batch_size=1) verifies .eval() BatchNorm safety and non-finite checks
    expr_1, _ = reconstruct_expression(
        text="+GENE_A",
        genes=genes,
        ctrl_expr=ctrl,
        baseline=baseline,
        decoder=loaded_decoder,
    )
    assert np.isfinite(expr_1).all()
    with pytest.raises(ValueError, match="finite"):
        bad_ctrl = ctrl.copy()
        bad_ctrl[0] = np.nan
        reconstruct_expression("+GENE_A", genes, bad_ctrl, baseline, loaded_decoder)
    with pytest.raises(ValueError, match="1D arrays"):
        reconstruct_expression(
            "+GENE_A",
            genes,
            ctrl.reshape(1, -1),
            baseline,
            loaded_decoder,
        )
