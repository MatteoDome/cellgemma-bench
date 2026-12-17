"""Leakage-free perturbation baselines for benchmarking CellGemma."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt


def leave_one_perturbation_out_mean_shift(
    deltas_by_treatment: Mapping[str, npt.NDArray[np.float32]],
    held_out_treatment: str,
) -> npt.NDArray[np.float32]:
    """Compute mean delta vector across all perturbations except `held_out_treatment`."""
    train_blocks: list[npt.NDArray[np.float32]] = []
    for treatment, deltas in deltas_by_treatment.items():
        if treatment == held_out_treatment:
            continue
        arr = np.asarray(deltas, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] > 0:
            train_blocks.append(arr)

    if not train_blocks:
        raise ValueError(
            "At least one training perturbation is required after holding out "
            f"'{held_out_treatment}'"
        )

    stacked = np.vstack(train_blocks)
    return np.mean(stacked, axis=0, dtype=np.float32)


def fit_and_predict_ridge_baseline(
    train_controls: npt.NDArray[np.float32],
    train_deltas: npt.NDArray[np.float32],
    eval_control: npt.NDArray[np.float32],
    alpha: float = 1.0,
) -> npt.NDArray[np.float32]:
    """Fit multi-output ridge regression from baseline expression to delta and predict."""
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"alpha must be finite and strictly positive, got {alpha}")

    x_train = np.asarray(train_controls, dtype=np.float64)
    y_train = np.asarray(train_deltas, dtype=np.float64)
    x_eval = np.asarray(eval_control, dtype=np.float64)

    if x_train.ndim != 2 or y_train.ndim != 2:
        raise ValueError("train_controls and train_deltas must be 2D arrays")
    if x_train.shape != y_train.shape:
        raise ValueError(
            f"Shape mismatch: train_controls {x_train.shape} vs train_deltas {y_train.shape}"
        )
    if x_train.shape[0] == 0 or x_train.shape[1] == 0:
        raise ValueError("train_controls must contain at least one sample and one feature")

    n_genes = x_train.shape[1]
    single_eval = x_eval.ndim == 1
    if single_eval:
        x_eval_2d = x_eval.reshape(1, -1)
    elif x_eval.ndim == 2:
        x_eval_2d = x_eval
    else:
        raise ValueError(f"eval_control must be 1D or 2D, got {x_eval.ndim}D")

    if x_eval_2d.shape[1] != n_genes:
        raise ValueError(
            f"Feature dimension mismatch: expected {n_genes}, got {x_eval_2d.shape[1]}"
        )
    if not (
        np.all(np.isfinite(x_train))
        and np.all(np.isfinite(y_train))
        and np.all(np.isfinite(x_eval_2d))
    ):
        raise ValueError("Ridge baseline inputs must be finite")

    x_mean = x_train.mean(axis=0, keepdims=True)
    y_mean = y_train.mean(axis=0, keepdims=True)
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean
    x_eval_centered = x_eval_2d - x_mean

    n_samples = x_train.shape[0]
    if n_samples < n_genes:
        # Dual ridge formulation: O(n_samples^3) instead of O(n_genes^3).
        kernel = x_centered @ x_centered.T + alpha * np.eye(n_samples, dtype=np.float64)
        dual_coef = np.linalg.solve(kernel, y_centered)
        preds = (x_eval_centered @ x_centered.T) @ dual_coef + y_mean
    else:
        # Primal ridge formulation: (X^T X + alpha I) W = X^T Y.
        gram = x_centered.T @ x_centered + alpha * np.eye(n_genes, dtype=np.float64)
        rhs = x_centered.T @ y_centered
        weights = np.linalg.solve(gram, rhs)
        preds = x_eval_centered @ weights + y_mean

    if single_eval:
        return preds.reshape(-1).astype(np.float32)
    return preds.astype(np.float32)
