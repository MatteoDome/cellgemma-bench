"""Evaluation metrics for Stage 1 ranked DEGs and Stage 2 continuous LFCs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd


def pearson_delta(
    pred_delta: npt.NDArray[np.float32],
    true_delta: npt.NDArray[np.float32],
) -> float:
    """Compute Pearson correlation between predicted and observed expression deltas."""
    pred_arr = np.asarray(pred_delta, dtype=np.float64)
    true_arr = np.asarray(true_delta, dtype=np.float64)
    if pred_arr.shape != true_arr.shape or pred_arr.size == 0:
        raise ValueError(
            f"Shape mismatch or empty arrays: pred {pred_arr.shape} vs true {true_arr.shape}"
        )
    pred = pred_arr.reshape(-1)
    true = true_arr.reshape(-1)
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(true))):
        raise ValueError("Input arrays must be finite")

    pred_c = pred - pred.mean()
    true_c = true - true.mean()
    denom = float(np.sqrt(np.sum(pred_c * pred_c) * np.sum(true_c * true_c)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(pred_c * true_c) / denom)


def top_k_deg_metrics(
    pred_delta: npt.NDArray[np.float32],
    true_delta: npt.NDArray[np.float32],
    k: int = 20,
) -> dict[str, float]:
    """Compute sign accuracy, top-k directional precision, and top-k Jaccard index."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    pred_arr = np.asarray(pred_delta, dtype=np.float64)
    true_arr = np.asarray(true_delta, dtype=np.float64)
    if pred_arr.shape != true_arr.shape or pred_arr.size == 0:
        raise ValueError(
            f"Shape mismatch or empty arrays: pred {pred_arr.shape} vs true {true_arr.shape}"
        )
    pred = pred_arr.reshape(-1)
    true = true_arr.reshape(-1)
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(true))):
        raise ValueError("Input arrays must be finite")

    k_eff = min(k, pred.size)
    pred_sign = np.sign(pred)
    true_sign = np.sign(true)
    nonzero_true = true != 0.0
    if np.any(nonzero_true):
        sign_accuracy = float(np.mean(pred_sign[nonzero_true] == true_sign[nonzero_true]))
    else:
        sign_accuracy = float("nan")

    pred_nonzero_ranked = [
        int(i) for i in np.argsort(-np.abs(pred), kind="stable") if abs(float(pred[i])) > 0.0
    ][:k_eff]
    pred_top_idx = set(pred_nonzero_ranked)
    true_nonzero_ranked = [
        int(i) for i in np.argsort(-np.abs(true), kind="stable") if abs(float(true[i])) > 0.0
    ][:k_eff]
    true_top_idx = set(true_nonzero_ranked)

    union = pred_top_idx | true_top_idx
    topk_jaccard = float(len(pred_top_idx & true_top_idx) / len(union)) if union else 0.0

    # Directional precision: fraction of predicted top-k genes with matching nonzero sign.
    dir_matches = [
        1.0 if (pred_sign[i] != 0.0 and pred_sign[i] == true_sign[i]) else 0.0
        for i in pred_top_idx
    ]
    topk_directional_precision = float(np.mean(dir_matches)) if dir_matches else 0.0

    return {
        "sign_accuracy": sign_accuracy,
        "topk_directional_precision": topk_directional_precision,
        "topk_jaccard": topk_jaccard,
    }


def evaluate_predictions(
    records: Sequence[Mapping[str, Any]],
    top_k: int = 20,
) -> pd.DataFrame:
    """Evaluate a sequence of prediction records into a structured DataFrame."""
    if not records:
        raise ValueError("records must be non-empty")

    required_keys = ("model", "cell_type", "treatment", "donor", "pred_delta", "true_delta")
    rows: list[dict[str, Any]] = []
    for rec in records:
        missing = [key for key in required_keys if key not in rec]
        if missing:
            raise KeyError(f"Prediction record missing required keys: {missing}")
        pred_delta = np.asarray(rec["pred_delta"], dtype=np.float32)
        true_delta = np.asarray(rec["true_delta"], dtype=np.float32)
        r_val = pearson_delta(pred_delta, true_delta)
        deg = top_k_deg_metrics(pred_delta, true_delta, k=top_k)
        rows.append(
            {
                "model": str(rec["model"]),
                "cell_type": str(rec["cell_type"]),
                "treatment": str(rec["treatment"]),
                "donor": str(rec["donor"]),
                "pearson_delta": r_val,
                "sign_accuracy": deg["sign_accuracy"],
                "topk_directional_precision": deg["topk_directional_precision"],
                "topk_jaccard": deg["topk_jaccard"],
            }
        )
    return pd.DataFrame(rows)
