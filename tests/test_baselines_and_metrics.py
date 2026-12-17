from __future__ import annotations

import numpy as np
import pytest

from cellgemma_bench.baselines import (
    fit_and_predict_ridge_baseline,
    leave_one_perturbation_out_mean_shift,
)
from cellgemma_bench.metrics import evaluate_predictions, pearson_delta, top_k_deg_metrics


def test_lopo_mean_shift_excludes_held_out_perturbation() -> None:
    deltas_by_treatment = {
        "IFNa": np.array([[100.0, 100.0]], dtype=np.float32),
        "IL2": np.array([[1.0, 3.0], [3.0, 5.0]], dtype=np.float32),
        "TNFa": np.array([[5.0, 1.0]], dtype=np.float32),
    }
    mean_shift = leave_one_perturbation_out_mean_shift(
        deltas_by_treatment=deltas_by_treatment,
        held_out_treatment="IFNa",
    )
    # Average across IL2 and TNFa samples: ([1,3] + [3,5] + [5,1]) / 3 = [3, 3]
    np.testing.assert_allclose(mean_shift, np.array([3.0, 3.0], dtype=np.float32), rtol=1e-6)

    with pytest.raises(ValueError, match="At least one training perturbation"):
        leave_one_perturbation_out_mean_shift({"IFNa": deltas_by_treatment["IFNa"]}, "IFNa")


def test_ridge_linear_baseline_recovers_linear_shift() -> None:
    rng = np.random.default_rng(42)
    n_train, n_genes = 40, 12
    true_w = rng.normal(0.0, 0.3, size=(n_genes, n_genes)).astype(np.float32)
    train_ctrl = rng.uniform(0.0, 3.0, size=(n_train, n_genes)).astype(np.float32)
    train_delta = train_ctrl @ true_w + rng.normal(0.0, 0.01, size=(n_train, n_genes)).astype(
        np.float32
    )

    eval_ctrl = rng.uniform(0.0, 3.0, size=(n_genes,)).astype(np.float32)
    expected_delta = eval_ctrl @ true_w
    pred_delta = fit_and_predict_ridge_baseline(
        train_controls=train_ctrl,
        train_deltas=train_delta,
        eval_control=eval_ctrl,
        alpha=0.1,
    )
    assert pearson_delta(pred_delta, expected_delta) > 0.95

    with pytest.raises(ValueError, match="alpha"):
        fit_and_predict_ridge_baseline(train_ctrl, train_delta, eval_ctrl, alpha=0.0)


def test_ridge_dual_path_when_samples_fewer_than_genes() -> None:
    rng = np.random.default_rng(99)
    n_train, n_genes = 8, 120
    x_train = rng.normal(size=(n_train, n_genes)).astype(np.float32)
    y_train = (2.0 * x_train).astype(np.float32)
    x_eval = rng.normal(size=(3, n_genes)).astype(np.float32)
    preds = fit_and_predict_ridge_baseline(x_train, y_train, x_eval, alpha=1e-2)
    assert preds.shape == (3, n_genes)
    assert np.isfinite(preds).all()

    # Exact parity against direct primal linear solve on float64 centered inputs
    x64 = x_train.astype(np.float64)
    y64 = y_train.astype(np.float64)
    xe64 = x_eval.astype(np.float64)
    xm, ym = x64.mean(axis=0, keepdims=True), y64.mean(axis=0, keepdims=True)
    xc, yc = x64 - xm, y64 - ym
    w_primal = np.linalg.solve(xc.T @ xc + 1e-2 * np.eye(n_genes), xc.T @ yc)
    expected = ((xe64 - xm) @ w_primal + ym).astype(np.float32)
    np.testing.assert_allclose(preds, expected, rtol=1e-4, atol=1e-4)

    with pytest.raises(ValueError, match="finite"):
        fit_and_predict_ridge_baseline(x_train, y_train, x_eval, alpha=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        bad_x = x_train.copy()
        bad_x[0, 0] = np.nan
        fit_and_predict_ridge_baseline(bad_x, y_train, x_eval, alpha=1.0)


def test_pearson_delta_and_topk_deg_metrics() -> None:
    a = np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float32)
    assert pearson_delta(a, a) == pytest.approx(1.0)
    assert pearson_delta(a, -a) == pytest.approx(-1.0)
    assert np.isnan(pearson_delta(np.ones(4, dtype=np.float32), a))

    with pytest.raises(ValueError, match="Shape mismatch"):
        pearson_delta(a, np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="Shape mismatch"):
        pearson_delta(np.ones((2, 3), dtype=np.float32), np.ones((3, 2), dtype=np.float32))

    deg = top_k_deg_metrics(pred_delta=a, true_delta=a, k=2)
    assert deg["sign_accuracy"] == pytest.approx(1.0)
    assert deg["topk_directional_precision"] == pytest.approx(1.0)
    assert deg["topk_jaccard"] == pytest.approx(1.0)

    zero_deg = top_k_deg_metrics(pred_delta=np.zeros_like(a), true_delta=a, k=2)
    assert zero_deg["topk_jaccard"] == pytest.approx(0.0)
    assert zero_deg["topk_directional_precision"] == pytest.approx(0.0)


def test_evaluate_predictions_returns_expected_dataframe() -> None:
    true_d = np.array([2.0, -1.5, 0.5, -0.2, 3.0], dtype=np.float32)
    records = [
        {
            "model": "cellgemma",
            "cell_type": "mono",
            "treatment": "IFNa",
            "donor": "464",
            "pred_delta": true_d * 0.9,
            "true_delta": true_d,
        },
        {
            "model": "mean_shift",
            "cell_type": "mono",
            "treatment": "IFNa",
            "donor": "464",
            "pred_delta": np.ones_like(true_d),
            "true_delta": true_d,
        },
    ]
    df = evaluate_predictions(records, top_k=3)
    assert len(df) == 2
    for col in [
        "model",
        "cell_type",
        "treatment",
        "donor",
        "pearson_delta",
        "sign_accuracy",
        "topk_directional_precision",
        "topk_jaccard",
    ]:
        assert col in df.columns

    # Non-finite metrics rejection and stable tie-breaking
    with pytest.raises(ValueError, match="finite"):
        pearson_delta(
            np.array([np.nan, 1.0, 2.0], dtype=np.float32),
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
        )
    with pytest.raises(ValueError, match="finite"):
        top_k_deg_metrics(
            np.array([np.nan, 1.0, -2.0], dtype=np.float32),
            np.array([1.0, 2.0, -2.0], dtype=np.float32),
            k=2,
        )
    tied = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    tied_true = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    tied_res = top_k_deg_metrics(tied, tied_true, k=1)
    assert tied_res["topk_jaccard"] == pytest.approx(1.0)
