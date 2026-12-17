"""Stage 2 ExpressionDecoder compatible with google/cellgemma-e4b checkpoints."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import safetensors.torch
import torch
from torch import nn

from cellgemma_bench.prompting import parse_residual_tokens


class ExpressionDecoder(nn.Module):
    """MLP decoder predicting post-perturbation expression deltas relative to baseline.

    Matches the exact module attribute layout (`bn0`, `mlp`) of
    `google/cellgemma-e4b` so published `decoders/<dataset>/model.safetensors`
    files load directly with `strict=True`.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        max_exp_arg: float = 88.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        dim = input_dim + 1
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(dim, hidden_dim), nn.ReLU()])
            dim = hidden_dim
        self.mlp = nn.Sequential(*layers, nn.Linear(dim, 1))

    def forward(
        self,
        features: torch.Tensor,
        control_expression: torch.Tensor,
    ) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        denom = torch.where(ctrl_safe == 0.0, torch.ones_like(ctrl_safe), ctrl_safe)
        exp_term = (x / denom).clamp(max=self.max_exp_arg)
        raw_neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        neg_delta = torch.where(ctrl_safe == 0.0, torch.zeros_like(ctrl), raw_neg_delta)
        return torch.where(x > 0, x, neg_delta) + eps


def _build_decoder_from_paths(
    cfg_path: Path,
    weights_path: Path,
    mean_path: Path,
) -> tuple[ExpressionDecoder, dict[str, float]]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    decoder = ExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=[int(h) for h in cfg["hidden_dims"]],
        max_exp_arg=float(cfg.get("max_exp_arg", 88.0)),
    )
    decoder.load_state_dict(safetensors.torch.load_file(str(weights_path)), strict=True)
    decoder.eval()

    raw_means = json.loads(mean_path.read_text(encoding="utf-8"))
    mean_deltas = {str(k).upper(): float(v) for k, v in raw_means.items()}
    return decoder, mean_deltas


def load_decoder_from_files(
    decoder_dir: str | Path,
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load an ExpressionDecoder and global mean deltas from a local directory."""
    root = Path(decoder_dir)
    return _build_decoder_from_paths(
        cfg_path=root / "config.json",
        weights_path=root / "model.safetensors",
        mean_path=root / "mean_delta_global.json",
    )


def load_decoder_from_hf(
    dataset_name: str,
    model_id: str = "google/cellgemma-e4b",
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Download and load a published ExpressionDecoder from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    return _build_decoder_from_paths(
        cfg_path=Path(hf_hub_download(model_id, f"decoders/{dataset_name}/config.json")),
        weights_path=Path(
            hf_hub_download(model_id, f"decoders/{dataset_name}/model.safetensors")
        ),
        mean_path=Path(
            hf_hub_download(model_id, f"decoders/{dataset_name}/mean_delta_global.json")
        ),
    )


def load_decoder(
    decoder_dir: Path | None,
    decoder_dataset: str,
    model_id: str = "google/cellgemma-e4b",
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load an ExpressionDecoder from a local directory or Hugging Face Hub."""
    if decoder_dir is not None:
        return load_decoder_from_files(decoder_dir)
    return load_decoder_from_hf(decoder_dataset, model_id=model_id)


def reconstruct_expression(
    text: str,
    genes: Sequence[str],
    ctrl_expr: npt.NDArray[np.float32],
    baseline: npt.NDArray[np.float32],
    decoder: ExpressionDecoder,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Reconstruct continuous post-perturbation expression and LFC from Stage 1 tokens."""
    ctrl_arr = np.asarray(ctrl_expr, dtype=np.float32)
    base_arr = np.asarray(baseline, dtype=np.float32)
    if ctrl_arr.ndim != 1 or base_arr.ndim != 1:
        raise ValueError("ctrl_expr and baseline must be 1D arrays")
    if len(genes) != len(ctrl_arr) or len(genes) != len(base_arr):
        raise ValueError("genes, ctrl_expr, and baseline must have identical length")
    if not (np.all(np.isfinite(ctrl_arr)) and np.all(np.isfinite(base_arr))):
        raise ValueError("ctrl_expr and baseline must be finite")
    if np.any(ctrl_arr < 0.0) or np.any(base_arr < 0.0):
        raise ValueError("ctrl_expr and baseline must be non-negative")

    gene_to_idx: dict[str, int] = {}
    for idx, g in enumerate(genes):
        sym = str(g).upper()
        if sym not in gene_to_idx:
            gene_to_idx[sym] = idx
    up, down = parse_residual_tokens(text, gene_to_idx)
    residual_vec = np.zeros_like(base_arr, dtype=np.float32)

    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        for is_up, gene_list in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(gene_list):
                idx = gene_to_idx[gene]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down)), *task_oh]
                )
                ctrl_vals.append(float(base_arr[idx]))
                idxs.append(idx)

        decoder.eval()
        param = next(decoder.parameters(), None)
        target_device = param.device if param is not None else torch.device("cpu")
        with torch.no_grad():
            feat_tensor = torch.tensor(feats, dtype=torch.float32, device=target_device)
            ctrl_tensor = torch.tensor(ctrl_vals, dtype=torch.float32, device=target_device)
            deltas = decoder(feat_tensor, ctrl_tensor).cpu().numpy().reshape(-1)
        residual_vec[idxs] = deltas.astype(np.float32)

    predicted_expr = np.maximum(0.0, base_arr + residual_vec).astype(np.float32)
    predicted_lfc = (predicted_expr - ctrl_arr).astype(np.float32)
    return predicted_expr, predicted_lfc
