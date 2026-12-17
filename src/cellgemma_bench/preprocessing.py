"""Preprocessing utilities for GSE327907 PBMC scRNA-seq data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

REQUIRED_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "sample_name",
    "donor",
    "treatment",
    "batch",
)

REQUIRED_CELL_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "donor",
    "cell_type",
    "treatment",
)

# Direct single-cytokine stimuli in GSE327907 mapped to HGNC symbols.
CYTOKINE_TO_HGNC: Final[dict[str, str]] = {
    "IFNa": "IFNA1",
    "TNFa": "TNF",
    "IL1B": "IL1B",
    "IL2": "IL2",
    "IL4": "IL4",
    "IL10": "IL10",
    "TGFb1": "TGFB1",
}

# Non-cytokine or multi-signal stimuli in GSE327907.
NON_CYTOKINE_STIMULI: Final[tuple[str, ...]] = (
    "LPS",
    "CD3",
    "Cytostim",
    "BCS",
)


@dataclass(frozen=True)
class PseudobulkTable:
    """Library-normalized, log1p-transformed pseudobulk expression matrix."""

    expression: npt.NDArray[np.float32]
    genes: list[str]
    obs: pd.DataFrame


def parse_sample_metadata(path: str | Path) -> pd.DataFrame:
    """Load GSE327907 sample metadata TSV(.gz) and deduplicate multi-well entries."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [col for col in REQUIRED_METADATA_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required metadata columns: {missing}")

    for col in REQUIRED_METADATA_COLUMNS:
        cleaned = df[col].astype(str).str.strip()
        if (cleaned == "").any() or (cleaned.str.upper().isin({"NA", "NAN", "NULL", "NONE"})).any():
            raise ValueError(f"Missing or sentinel values in metadata column {col!r}")
        df[col] = cleaned

    dedup = df.drop_duplicates(subset=list(REQUIRED_METADATA_COLUMNS)).reset_index(drop=True)
    if not dedup["sample_name"].is_unique:
        raise ValueError("Duplicate sample_name entries remain with conflicting metadata.")
    return dedup


def _to_dense_row_sum(matrix: npt.NDArray[np.float32] | sparse.spmatrix) -> npt.NDArray[np.float64]:
    summed = np.asarray(matrix.sum(axis=0), dtype=np.float64).reshape(-1)
    return summed


def pseudobulk_and_normalize(
    counts: npt.NDArray[np.float32] | sparse.spmatrix,
    cell_metadata: pd.DataFrame,
    gene_names: Sequence[str],
    protein_coding_genes: Sequence[str] | None = None,
    target_sum: float = 1e4,
) -> PseudobulkTable:
    """Aggregate raw cell counts into normalized log1p pseudobulk profiles.

    Follows CellGemma preprocessing: sum raw counts per (donor, cell_type, treatment),
    subset to uppercase protein-coding HGNC symbols, normalize to library size
    `target_sum`, and apply `log1p`.
    """
    if not math.isfinite(target_sum) or target_sum <= 0.0:
        raise ValueError(f"target_sum must be finite and positive, got {target_sum}")

    missing = [col for col in REQUIRED_CELL_METADATA_COLUMNS if col not in cell_metadata.columns]
    if missing:
        raise ValueError(f"Missing required cell metadata columns: {missing}")

    if counts.ndim != 2:
        raise ValueError(f"counts must be a 2D matrix, got {counts.ndim}D")
    n_cells, n_genes = counts.shape
    if n_cells != len(cell_metadata):
        raise ValueError(
            f"Row count mismatch: counts has {n_cells} cells, metadata has {len(cell_metadata)}"
        )
    if n_genes != len(gene_names):
        raise ValueError(
            f"Gene count mismatch: counts has {n_genes} genes, gene_names has {len(gene_names)}"
        )

    upper_gene_to_idx: dict[str, int] = {}
    for idx, raw_name in enumerate(gene_names):
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Invalid or empty gene name at index {idx}: {raw_name!r}")
        symbol = raw_name.strip().upper()
        if symbol not in upper_gene_to_idx:
            upper_gene_to_idx[symbol] = idx

    if protein_coding_genes is not None:
        cleaned_pc: list[str] = []
        seen_pc: set[str] = set()
        for g in protein_coding_genes:
            if not isinstance(g, str) or not g.strip():
                raise ValueError(f"Invalid or empty protein_coding_genes entry: {g!r}")
            sym = g.strip().upper()
            if sym not in seen_pc:
                seen_pc.add(sym)
                cleaned_pc.append(sym)
        selected_genes = cleaned_pc
    else:
        selected_genes = list(upper_gene_to_idx.keys())

    missing_genes = [g for g in selected_genes if g not in upper_gene_to_idx]
    if missing_genes:
        raise KeyError(f"Requested protein-coding genes missing from matrix: {missing_genes[:5]}")

    col_indices = [upper_gene_to_idx[g] for g in selected_genes]
    matrix_2d: npt.NDArray[np.float32] | sparse.spmatrix = (
        counts.tocsr()
        if isinstance(counts, sparse.spmatrix)
        and not isinstance(counts, sparse.csr_matrix | sparse.csc_matrix)
        else counts
    )
    subset_counts = matrix_2d[:, col_indices]
    if isinstance(subset_counts, sparse.spmatrix):
        data_arr = np.asarray(subset_counts.data, dtype=np.float64)
        if data_arr.size and (not np.all(np.isfinite(data_arr)) or np.any(data_arr < 0.0)):
            raise ValueError("counts contains non-finite or negative values")
    else:
        arr_check = np.asarray(subset_counts, dtype=np.float64)
        if not np.all(np.isfinite(arr_check)) or np.any(arr_check < 0.0):
            raise ValueError("counts contains non-finite or negative values")

    meta = cell_metadata.reset_index(drop=True)
    for col in REQUIRED_CELL_METADATA_COLUMNS:
        if meta[col].isna().any():
            raise ValueError(f"Cell metadata column {col!r} contains missing values")
    grouped = meta.groupby(
        ["donor", "cell_type", "treatment"], sort=True, observed=True, dropna=False
    )

    obs_rows: list[dict[str, str]] = []
    expr_rows: list[npt.NDArray[np.float32]] = []

    for group_key, group_df in grouped:
        if not isinstance(group_key, tuple) or len(group_key) != 3:
            raise ValueError(f"Unexpected groupby key: {group_key!r}")
        donor, cell_type, treatment = (str(x) for x in group_key)
        row_idx = group_df.index.to_numpy(dtype=np.int64)
        summed = _to_dense_row_sum(subset_counts[row_idx])
        lib_size = float(summed.sum())
        if not np.isfinite(lib_size) or lib_size <= 0.0 or np.any(summed < 0.0):
            raise ValueError(
                f"Pseudobulk group {(donor, cell_type, treatment)} has zero or non-finite "
                "total counts"
            )
        normed = np.log1p(summed * (float(target_sum) / lib_size))
        if not np.all(np.isfinite(normed)):
            raise ValueError(
                f"Pseudobulk group {(donor, cell_type, treatment)} produced non-finite values"
            )
        expr_rows.append(normed.astype(np.float32))
        obs_rows.append(
            {
                "donor": donor,
                "cell_type": cell_type,
                "treatment": treatment,
            }
        )

    if not expr_rows:
        raise ValueError("No pseudobulk groups produced from empty input")

    expression = np.vstack(expr_rows).astype(np.float32)
    obs_df = pd.DataFrame(obs_rows)
    return PseudobulkTable(expression=expression, genes=selected_genes, obs=obs_df)
