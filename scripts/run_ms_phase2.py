#!/usr/bin/env python3
"""Phase 2 MS CSF / microglia disease-reversal small-molecule screen via CellGemma."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

from cellgemma_bench.decoder import (
    ExpressionDecoder,
    load_decoder,
    reconstruct_expression,
)
from cellgemma_bench.inference import (
    MISSING_SENTINELS,
    generate_and_checkpoint_residuals,
    load_predictions_jsonl,
    sanitize_json_value,
    split_csv_arg,
)
from cellgemma_bench.ms_screen import (
    COMPLEMENT_C1Q_GENES,
    DAM_GPNMB_GENES,
    DRUG_PANELS,
    HOMEOSTATIC_MICROGLIA_GENES,
    PYROPTOSIS_GENES,
    TNF_AXIS_GENES,
    DrugCandidate,
    compute_contrastive_reversal_scores,
    compute_reversal_axis,
    score_drug_reversal,
)
from cellgemma_bench.preprocessing import pseudobulk_and_normalize
from cellgemma_bench.prompting import (
    VALID_PROMPT_ABLATIONS,
    ablate_drug_prompt_inputs,
    build_prompt,
    format_drug_perturbation,
)

MAX_LOG1P_BOUND = 30.0
_CHECKPOINT_KEYS = ("compartment", "drug_name")


def _compute_array_stats(raw_vals: npt.NDArray[np.float64]) -> dict[str, Any]:
    finite_vals = raw_vals[np.isfinite(raw_vals)]
    all_finite = bool(finite_vals.size == raw_vals.size)
    all_nonneg = bool(np.all(raw_vals >= 0.0)) if raw_vals.size else True
    is_int_like = (
        bool(all_finite and np.allclose(raw_vals, np.round(raw_vals), atol=1e-5))
        if raw_vals.size
        else True
    )
    vmin = float(np.min(finite_vals)) if finite_vals.size else 0.0
    vmax = float(np.max(finite_vals)) if finite_vals.size else 0.0
    return {
        "min": vmin,
        "max": vmax,
        "all_finite": all_finite,
        "non_negative": all_nonneg,
        "integer_like": is_int_like,
    }


def _sample_matrix_stats(mat: Any, max_rows: int = 1000) -> dict[str, Any]:
    n_rows = min(int(mat.shape[0]), max_rows)
    sample = mat[:n_rows]
    vals = np.asarray(sample.data if sparse.issparse(sample) else sample, dtype=np.float64)
    return {"rows_checked": n_rows, **_compute_array_stats(vals)}


def _dedup_upper_genes(genes: Sequence[str]) -> list[str]:
    """Return unique stripped uppercase gene symbols preserving order."""
    ordered: list[str] = []
    seen: set[str] = set()
    for gene in genes:
        sym = str(gene).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            ordered.append(sym)
    return ordered


def _inspect_h5ad(
    h5ad_path: Path,
    protein_coding_genes: Sequence[str] | None = None,
) -> None:
    import anndata

    adata = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        print(f"File: {h5ad_path}")
        print(f"Shape: {adata.n_obs} cells x {adata.n_vars} genes")
        print(f"obs columns ({len(adata.obs.columns)}): {list(adata.obs.columns)}")
        for col in adata.obs.columns:
            series = adata.obs[col].astype(str)
            n_uniq = int(series.nunique(dropna=False))
            if n_uniq <= 50:
                counts = series.value_counts(dropna=False).head(15).to_dict()
                print(f"  {col} (n_unique={n_uniq}): {counts}")
            else:
                print(f"  {col} (n_unique={n_uniq}): sample={series.head(3).tolist()}")
        print(f"var_names[:10]: {[str(v) for v in adata.var_names[:10]]}")
        if protein_coding_genes is not None:
            adata_genes = {str(v).strip().upper() for v in adata.var_names if str(v).strip()}
            dec_genes = {str(g).strip().upper() for g in protein_coding_genes if str(g).strip()}
            overlap = len(adata_genes & dec_genes)
            print(
                f"decoder gene overlap (.var_names): {overlap} / {len(dec_genes)} "
                f"(adata unique genes={len(adata_genes)})"
            )
            if adata.raw is not None:
                raw_genes = {
                    str(v).strip().upper() for v in adata.raw.var_names if str(v).strip()
                }
                raw_overlap = len(raw_genes & dec_genes)
                print(
                    f"decoder gene overlap (raw.var_names): {raw_overlap} / {len(dec_genes)} "
                    f"(raw unique genes={len(raw_genes)})"
                )
        layer_names = list(adata.layers.keys())
        print(f"layers: {layer_names}")
        for layer_name in layer_names:
            layer_stats = _sample_matrix_stats(adata.layers[layer_name])
            print(f"  layers[{layer_name!r}] stats: {layer_stats}")
        print(f"has raw: {adata.raw is not None}")
        if adata.raw is not None:
            raw_stats = _sample_matrix_stats(adata.raw.X) if adata.raw.X is not None else None
            print(f"  raw.n_vars={adata.raw.n_vars}, raw.X stats: {raw_stats}")
        if adata.X is not None:
            print(f"X stats: {_sample_matrix_stats(adata.X)}")
    finally:
        if adata.isbacked and adata.file is not None:
            adata.file.close()


def _classify_matrix_scale(
    mat: Any,
    gene_names: list[str],
    source_name: str,
) -> tuple[Any, list[str], str, bool]:
    stats = _sample_matrix_stats(mat)
    if not stats["all_finite"] or not stats["non_negative"]:
        raise ValueError(
            f"adata.{source_name} must contain finite non-negative counts or log1p expression "
            f"(no scaled negative values); got {stats}"
        )
    if stats["integer_like"]:
        return mat, gene_names, source_name, True
    if stats["max"] <= MAX_LOG1P_BOUND:
        return mat, gene_names, source_name, False
    raise ValueError(
        f"adata.{source_name} has un-logged non-integer values up to {stats['max']:.2f} "
        f"(> {MAX_LOG1P_BOUND}); supply raw integer counts or log1p-normalized expression."
    )


def _select_expression_matrix(
    adata: Any,
) -> tuple[Any, list[str], str, bool]:
    """Select counts or log1p matrix cleanly across Scanpy / SeuratDisk .h5ad layouts."""
    if "counts" in adata.layers:
        counts_mat = adata.layers["counts"]
        stats = _sample_matrix_stats(counts_mat)
        if not (stats["all_finite"] and stats["non_negative"] and stats["integer_like"]):
            raise ValueError(
                f"adata.layers['counts'] must contain finite non-negative integer counts; "
                f"got {stats}"
            )
        return counts_mat, [str(v) for v in adata.var_names], "layers['counts']", True

    if adata.raw is not None and adata.raw.X is not None:
        raw_stats = _sample_matrix_stats(adata.raw.X)
        if raw_stats["all_finite"] and raw_stats["non_negative"]:
            return _classify_matrix_scale(
                adata.raw.X,
                [str(v) for v in adata.raw.var_names],
                "raw.X",
            )

    if adata.X is None:
        raise ValueError("AnnData object has no X matrix, raw.X, or layers['counts']")
    return _classify_matrix_scale(adata.X, [str(v) for v in adata.var_names], "X")


def _mean_dense_rows(
    mat: Any,
    row_indices: npt.NDArray[np.int64],
    col_indices: Sequence[int],
) -> npt.NDArray[np.float32]:
    if len(row_indices) == 0:
        raise ValueError("Cannot average zero cells")
    sub = mat[row_indices][:, col_indices]
    if sparse.issparse(sub):
        if sub.nnz and (
            not np.all(np.isfinite(sub.data))
            or np.any(sub.data < 0.0)
            or np.any(sub.data > MAX_LOG1P_BOUND)
        ):
            raise ValueError(
                "Pre-normalized sparse expression contains out-of-range or non-finite values"
            )
        summed = np.asarray(sub.sum(axis=0), dtype=np.float64).reshape(-1)
        out = (summed / float(len(row_indices))).astype(np.float32)
    else:
        arr = np.asarray(sub, dtype=np.float64)
        if (
            not np.all(np.isfinite(arr))
            or np.any(arr < 0.0)
            or np.any(arr > MAX_LOG1P_BOUND)
        ):
            raise ValueError(
                "Pre-normalized dense expression contains out-of-range or non-finite values"
            )
        out = np.mean(arr, axis=0).astype(np.float32)
    if not np.all(np.isfinite(out)) or np.any(out < 0.0):
        raise ValueError("Pre-normalized expression must be finite and non-negative")
    return out


def _clean_obs_strings(series: Any) -> npt.NDArray[Any]:
    return np.array(
        ["" if bool(pd.isna(val)) else str(val).strip() for val in series],
        dtype=object,
    )


def _load_h5ad_compartments(
    h5ad_path: Path,
    diagnosis_col: str,
    ms_values: Sequence[str],
    control_values: Sequence[str],
    protein_coding_genes: Sequence[str],
    cell_type_col: str | None = None,
    allowed_cell_types: Sequence[str] | None = None,
    min_cells_per_group: int = 20,
    min_matched_genes: int = 500,
) -> tuple[
    dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    list[str],
    dict[str, Any],
]:
    """Load MS vs Control compartment pseudobulk pairs from a human CSF/brain .h5ad."""
    if min_cells_per_group <= 0:
        raise ValueError(f"min_cells_per_group must be positive, got {min_cells_per_group}")
    if cell_type_col is not None and cell_type_col == diagnosis_col:
        raise ValueError(f"diagnosis_col and cell_type_col must differ (both {diagnosis_col!r})")

    import anndata

    adata = anndata.read_h5ad(h5ad_path)
    if diagnosis_col not in adata.obs.columns:
        raise KeyError(
            f"Missing diagnosis column {diagnosis_col!r}; available: {list(adata.obs.columns)}"
        )
    if cell_type_col is not None and cell_type_col not in adata.obs.columns:
        raise KeyError(
            f"Missing cell-type column {cell_type_col!r}; available: {list(adata.obs.columns)}"
        )

    diag_vals = _clean_obs_strings(adata.obs[diagnosis_col])
    ms_set = {v.strip() for v in ms_values}
    ctrl_set = {v.strip() for v in control_values}
    overlap = ms_set & ctrl_set
    if overlap:
        raise ValueError(f"MS and Control diagnosis values overlap: {sorted(overlap)}")

    diag_state = np.full(len(adata.obs), "", dtype=object)
    diag_is_valid = np.array([str(v).upper() not in MISSING_SENTINELS for v in diag_vals])
    diag_state[diag_is_valid & np.isin(diag_vals, list(ms_set))] = "MS"
    diag_state[diag_is_valid & np.isin(diag_vals, list(ctrl_set))] = "Control"
    keep_mask = diag_state != ""
    if not np.any(keep_mask):
        observed = pd.Series(diag_vals).value_counts().head(15).to_dict()
        raise ValueError(
            f"No cells matched MS={sorted(ms_set)} or Control={sorted(ctrl_set)} in "
            f"{diagnosis_col!r}. Observed values: {observed}"
        )

    if cell_type_col is not None:
        raw_ct = _clean_obs_strings(adata.obs[cell_type_col])
        ct_valid = np.array([str(v).upper() not in MISSING_SENTINELS for v in raw_ct])
        keep_mask = keep_mask & ct_valid
    else:
        raw_ct = np.full(len(adata.obs), "all_cells", dtype=object)

    if not np.any(keep_mask):
        raise ValueError("No valid cells remain after excluding missing cell_type sentinels.")

    if allowed_cell_types is not None:
        allowed_set = {v.strip() for v in allowed_cell_types}
        present_ct = {str(x) for x in raw_ct[keep_mask]}
        unknown = allowed_set - present_ct
        if unknown:
            raise ValueError(
                f"Requested --cell-types {sorted(unknown)} not found; available: "
                f"{sorted(present_ct)}"
            )
        keep_mask = keep_mask & np.isin(raw_ct, list(allowed_set))

    sub_adata = adata[keep_mask]
    sub_diag = diag_state[keep_mask]
    sub_ct = raw_ct[keep_mask]

    mat, raw_gene_names, matrix_source, is_raw_counts = _select_expression_matrix(sub_adata)
    upper_gene_to_idx: dict[str, int] = {}
    for idx, g_name in enumerate(raw_gene_names):
        sym = g_name.strip().upper()
        if sym and sym not in upper_gene_to_idx:
            upper_gene_to_idx[sym] = idx

    common_genes = [
        g for g in _dedup_upper_genes(protein_coding_genes) if g in upper_gene_to_idx
    ]
    if len(common_genes) < min_matched_genes:
        raise ValueError(
            f"Too few decoder genes matched .h5ad var_names ({len(common_genes)} matched); "
            f"sample var_names={raw_gene_names[:5]}"
        )

    obs_df = pd.DataFrame(
        {
            "donor": ["cohort"] * int(sub_adata.n_obs),
            "cell_type": [str(x) for x in sub_ct],
            "treatment": [str(x) for x in sub_diag],
        }
    )

    comp_counts: dict[str, dict[str, int]] = {}
    under_min: list[tuple[str, int, int]] = []
    for ct_val in sorted(set(obs_df["cell_type"])):
        n_ms = int(((obs_df["cell_type"] == ct_val) & (obs_df["treatment"] == "MS")).sum())
        n_ctrl = int(((obs_df["cell_type"] == ct_val) & (obs_df["treatment"] == "Control")).sum())
        if n_ms >= min_cells_per_group and n_ctrl >= min_cells_per_group:
            comp_counts[ct_val] = {"MS": n_ms, "Control": n_ctrl}
        else:
            under_min.append((ct_val, n_ms, n_ctrl))

    if allowed_cell_types is not None and under_min:
        raise ValueError(
            f"Requested compartments below min_cells_per_group={min_cells_per_group}: {under_min}"
        )

    if not comp_counts:
        raise ValueError(
            f"No compartments have >= {min_cells_per_group} cells in both MS and Control."
        )

    valid_mask = obs_df["cell_type"].isin(list(comp_counts.keys())).to_numpy()
    valid_obs = obs_df.loc[valid_mask].reset_index(drop=True)
    valid_mat = mat[valid_mask]

    compartments: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
    if is_raw_counts:
        full_stats = _sample_matrix_stats(valid_mat, max_rows=int(valid_mat.shape[0]))
        if not (
            full_stats["all_finite"]
            and full_stats["non_negative"]
            and full_stats["integer_like"]
        ):
            raise ValueError(
                f"Full {matrix_source} matrix contains non-finite, negative, or "
                f"non-integer counts past preview window: {full_stats}"
            )
        norm_mode = f"{matrix_source}:raw_counts_to_log1p_1e4"
        pb = pseudobulk_and_normalize(
            counts=valid_mat,
            cell_metadata=valid_obs,
            gene_names=raw_gene_names,
            protein_coding_genes=common_genes,
        )
        if not np.all(np.isfinite(pb.expression)) or np.any(pb.expression < 0.0):
            raise ValueError(
                "Pseudobulk normalized expression contains non-finite or negative data"
            )
        for comp in sorted(comp_counts.keys()):
            ms_idx = pb.obs.index[
                (pb.obs["cell_type"] == comp) & (pb.obs["treatment"] == "MS")
            ].tolist()
            ctrl_idx = pb.obs.index[
                (pb.obs["cell_type"] == comp) & (pb.obs["treatment"] == "Control")
            ].tolist()
            compartments[comp] = (pb.expression[ms_idx[0]], pb.expression[ctrl_idx[0]])
        genes_out = pb.genes
    else:
        norm_mode = f"{matrix_source}:precomputed_log1p_mean"
        col_indices = [upper_gene_to_idx[g] for g in common_genes]
        for comp in sorted(comp_counts.keys()):
            ms_rows = valid_obs.index[
                (valid_obs["cell_type"] == comp) & (valid_obs["treatment"] == "MS")
            ].to_numpy(dtype=np.int64)
            ctrl_rows = valid_obs.index[
                (valid_obs["cell_type"] == comp) & (valid_obs["treatment"] == "Control")
            ].to_numpy(dtype=np.int64)
            ms_expr = _mean_dense_rows(valid_mat, ms_rows, col_indices)
            ctrl_expr = _mean_dense_rows(valid_mat, ctrl_rows, col_indices)
            compartments[comp] = (ms_expr, ctrl_expr)
        genes_out = common_genes

    info: dict[str, Any] = {
        "n_cells_matched": int(valid_mask.sum()),
        "normalization_mode": norm_mode,
        "matched_genes": len(genes_out),
        "requested_decoder_genes": len(protein_coding_genes),
        "compartments": comp_counts,
        "ms_values": sorted(ms_set),
        "control_values": sorted(ctrl_set),
    }
    return compartments, genes_out, info


COHORT2_COMPARTMENTS: dict[str, str] = {
    "Lesion": "brain_lesion_macrophage",
    "NAWM": "brain_nawm_macrophage",
}


def _open_text_auto(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def _normalize_gse179427_group(raw_val: str) -> str:
    cleaned = raw_val.strip()
    lower = cleaned.lower()
    canonical = {
        "control": "Control",
        "lesion": "Lesion",
        "nawm": "NAWM",
        "nagm": "NAGM",
    }
    return canonical.get(lower, cleaned)


def _parse_hgnc_ensembl_map(hgnc_tsv: Path) -> dict[str, str]:
    """Parse HGNC complete set TSV into {ENSEMBL_GENE_ID: UPPER_SYMBOL}."""
    mapping: dict[str, str] = {}
    with _open_text_auto(hgnc_tsv) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or (
            "ensembl_gene_id" not in reader.fieldnames or "symbol" not in reader.fieldnames
        ):
            raise KeyError(
                f"HGNC TSV {hgnc_tsv} must contain 'ensembl_gene_id' and 'symbol'; "
                f"got {reader.fieldnames}"
            )
        for row in reader:
            raw_ens = row["ensembl_gene_id"]
            raw_sym = row["symbol"]
            ens = "" if raw_ens is None else str(raw_ens).strip().split(".")[0].upper()
            sym = "" if raw_sym is None else str(raw_sym).strip().upper()
            if not ens or not sym or ens in MISSING_SENTINELS or sym in MISSING_SENTINELS:
                continue
            if ens not in mapping:
                mapping[ens] = sym
    if not mapping:
        raise ValueError(f"No Ensembl->HGNC mappings parsed from {hgnc_tsv}")
    return mapping


def _parse_gse179427_human_metadata(series_matrix_gz: Path) -> dict[str, str]:
    """Parse GEO series_matrix for Homo sapiens sample titles and canonical disease groups."""
    titles: list[str] | None = None
    organisms: list[str] | None = None
    groups: list[str] | None = None

    with _open_text_auto(series_matrix_gz) as fh:
        for line in fh:
            if line.startswith("!Sample_title"):
                row = next(csv.reader([line], delimiter="\t"))
                titles = [cell.strip() for cell in row[1:]]
            elif line.startswith("!Sample_organism_ch1"):
                row = next(csv.reader([line], delimiter="\t"))
                organisms = [cell.strip() for cell in row[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                row = next(csv.reader([line], delimiter="\t"))
                cells = [cell.strip() for cell in row[1:]]
                if any(c.lower().startswith("group:") for c in cells if c):
                    if groups is None:
                        groups = [""] * len(cells)
                    elif len(groups) != len(cells):
                        raise ValueError(
                            f"Series matrix {series_matrix_gz} mismatched group row length: "
                            f"{len(cells)} != {len(groups)}"
                        )
                    for idx, cell in enumerate(cells):
                        if not cell.lower().startswith("group:"):
                            continue
                        grp_val = cell.split(":", 1)[1].strip()
                        if (
                            groups[idx]
                            and groups[idx].lower() != grp_val.lower()
                        ):
                            raise ValueError(
                                f"Conflicting group annotations at column {idx}: "
                                f"{groups[idx]!r} vs {grp_val!r}"
                            )
                        groups[idx] = grp_val

    if titles is None or organisms is None or groups is None:
        raise ValueError(
            f"Series matrix {series_matrix_gz} missing !Sample_title, "
            "!Sample_organism_ch1, or group characteristics row"
        )
    if not titles or not (len(titles) == len(organisms) == len(groups)):
        raise ValueError(
            f"Series matrix {series_matrix_gz} sample column length mismatch: "
            f"titles={len(titles)}, organisms={len(organisms)}, groups={len(groups)}"
        )

    human_meta: dict[str, str] = {}
    for title, org, raw_grp in zip(titles, organisms, groups, strict=True):
        if org.strip().lower() != "homo sapiens":
            continue
        if not title:
            raise ValueError(f"Empty Homo sapiens sample title in {series_matrix_gz}")
        if not raw_grp or raw_grp.strip().upper() in MISSING_SENTINELS:
            raise ValueError(f"Missing group annotation for human sample {title!r}")
        norm_grp = _normalize_gse179427_group(raw_grp)
        if title in human_meta and human_meta[title] != norm_grp:
            raise ValueError(
                f"Conflicting group annotations for {title!r}: "
                f"{human_meta[title]!r} vs {norm_grp!r}"
            )
        human_meta[title] = norm_grp

    if not human_meta:
        raise ValueError(f"No Homo sapiens samples found in {series_matrix_gz}")
    return human_meta


def _read_gse179427_counts(
    counts_csv_gz: Path,
    series_matrix_gz: Path,
    hgnc_tsv: Path,
    protein_coding_genes: Sequence[str] | None = None,
    max_malformed_rows: int = 5,
) -> tuple[
    list[str],
    list[str],
    list[str],
    npt.NDArray[np.float32],
    dict[str, Any],
]:
    if max_malformed_rows < 0:
        raise ValueError(f"max_malformed_rows must be non-negative, got {max_malformed_rows}")

    human_meta = _parse_gse179427_human_metadata(series_matrix_gz)
    ensembl_to_sym = _parse_hgnc_ensembl_map(hgnc_tsv)

    ordered_decoder = (
        _dedup_upper_genes(protein_coding_genes) if protein_coding_genes is not None else []
    )
    allowed_set: set[str] | None = (
        set(ordered_decoder) if protein_coding_genes is not None else None
    )

    total_gene_rows = 0
    malformed_rows = 0
    malformed_examples: list[str] = []
    unmapped_rows = 0
    mapped_symbols: set[str] = set()
    sym_to_counts: dict[str, npt.NDArray[np.float64]] = {}
    f32_max = float(np.finfo(np.float32).max)

    def _record_malformed(row_num: int, gene_tag: str, detail: str) -> None:
        nonlocal malformed_rows
        malformed_rows += 1
        if len(malformed_examples) < 5:
            malformed_examples.append(f"line {row_num} ({gene_tag!r}): {detail}")
        if malformed_rows > max_malformed_rows:
            raise ValueError(
                f"Too many malformed rows in {counts_csv_gz} "
                f"({malformed_rows} > {max_malformed_rows}): {malformed_examples}"
            )

    with _open_text_auto(counts_csv_gz) as fh:
        reader = csv.reader(fh, delimiter=";")
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise ValueError(f"Invalid GSE179427 header in {counts_csv_gz}: {header!r}")
        sample_cols = [col.strip() for col in header[1:]]
        if any(not col for col in sample_cols) or len(set(sample_cols)) != len(sample_cols):
            raise ValueError(f"Empty or duplicate sample column names in {counts_csv_gz}")

        unmatched_cols = [col for col in sample_cols if col not in human_meta]
        if unmatched_cols:
            raise ValueError(
                f"GSE179427 count columns missing from Homo sapiens metadata: "
                f"{unmatched_cols[:5]} (total unmatched={len(unmatched_cols)})"
            )
        sample_groups = [human_meta[col] for col in sample_cols]
        n_samples = len(sample_cols)
        expected_cols = n_samples + 1

        for row_num, row in enumerate(reader, start=2):
            total_gene_rows += 1
            gene_tag = row[0].strip() if row else ""
            if len(row) != expected_cols:
                _record_malformed(
                    row_num, gene_tag, f"cols={len(row)} != {expected_cols}"
                )
                continue

            raw_cells = row[1:]
            try:
                vals = np.array([float(cell) for cell in raw_cells], dtype=np.float64)
            except ValueError as exc:
                _record_malformed(row_num, gene_tag, str(exc))
                continue

            if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
                _record_malformed(row_num, gene_tag, "non-finite or negative count")
                continue

            if float(np.max(vals)) > f32_max:
                raise ValueError(
                    f"line {row_num} ({gene_tag!r}): count exceeds float32 max "
                    f"({float(np.max(vals))})"
                )

            ens_id = gene_tag.split(".")[0].upper()
            if ens_id not in ensembl_to_sym:
                unmapped_rows += 1
                continue
            sym = ensembl_to_sym[ens_id]
            mapped_symbols.add(sym)
            if allowed_set is not None and sym not in allowed_set:
                continue
            if sym not in sym_to_counts:
                sym_to_counts[sym] = vals
            else:
                sym_to_counts[sym] = sym_to_counts[sym] + vals

    if protein_coding_genes is not None:
        common_genes = [gene for gene in ordered_decoder if gene in sym_to_counts]
    else:
        common_genes = sorted(sym_to_counts.keys())

    if not common_genes:
        raise ValueError(f"Zero mapped HGNC genes retained from {counts_csv_gz}")

    stacked64 = np.vstack([sym_to_counts[g] for g in common_genes]).T
    if not np.all(np.isfinite(stacked64)) or float(np.max(stacked64)) > f32_max:
        raise ValueError(f"Aggregated gene counts exceed float32 range in {counts_csv_gz}")
    counts_mat = stacked64.astype(np.float32)
    series_group_counts: dict[str, int] = {}
    for grp in human_meta.values():
        series_group_counts[grp] = series_group_counts.get(grp, 0) + 1
    csv_group_counts: dict[str, int] = {}
    for grp in sample_groups:
        csv_group_counts[grp] = csv_group_counts.get(grp, 0) + 1

    stats: dict[str, Any] = {
        "total_gene_rows": total_gene_rows,
        "malformed_rows_dropped": malformed_rows,
        "malformed_row_examples": malformed_examples,
        "unmapped_ensembl_rows": unmapped_rows,
        "mapped_hgnc_genes": len(mapped_symbols),
        "matched_genes": len(common_genes),
        "requested_decoder_genes": len(ordered_decoder) if allowed_set is not None else None,
        "series_human_group_counts": series_group_counts,
        "csv_group_counts": csv_group_counts,
    }
    return sample_cols, sample_groups, common_genes, counts_mat, stats


def _inspect_gse179427(
    counts_csv_gz: Path,
    series_matrix_gz: Path,
    hgnc_tsv: Path,
    protein_coding_genes: Sequence[str] | None = None,
    max_malformed_rows: int = 5,
) -> None:
    sample_cols, _, _, _, stats = _read_gse179427_counts(
        counts_csv_gz=counts_csv_gz,
        series_matrix_gz=series_matrix_gz,
        hgnc_tsv=hgnc_tsv,
        protein_coding_genes=protein_coding_genes,
        max_malformed_rows=max_malformed_rows,
    )
    print(f"Cohort 2 GSE179427 counts: {counts_csv_gz}")
    print(f"Series matrix: {series_matrix_gz}")
    print(f"HGNC TSV: {hgnc_tsv}")
    print(f"Series Homo sapiens groups: {stats['series_human_group_counts']}")
    print(f"CSV sample columns matched: {len(sample_cols)}")
    print(f"CSV group sample counts: {stats['csv_group_counts']}")
    print(f"Total gene rows scanned: {stats['total_gene_rows']}")
    print(
        f"Malformed rows dropped: {stats['malformed_rows_dropped']} "
        f"(examples={stats['malformed_row_examples']})"
    )
    print(f"Unmapped Ensembl rows: {stats['unmapped_ensembl_rows']}")
    print(f"Mapped unique HGNC symbols: {stats['mapped_hgnc_genes']}")
    if stats["requested_decoder_genes"] is not None:
        print(
            f"Decoder gene overlap: {stats['matched_genes']} / "
            f"{stats['requested_decoder_genes']}"
        )


def _load_gse179427_compartments(
    counts_csv_gz: Path,
    series_matrix_gz: Path,
    hgnc_tsv: Path,
    protein_coding_genes: Sequence[str],
    allowed_compartments: Sequence[str] | None = None,
    min_samples_per_group: int = 1,
    max_malformed_rows: int = 5,
) -> tuple[
    dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    list[str],
    dict[str, Any],
]:
    """Load GSE179427 human brain lesion and NAWM macrophage compartments vs Control."""
    if min_samples_per_group <= 0:
        raise ValueError(
            f"min_samples_per_group must be positive, got {min_samples_per_group}"
        )

    sample_cols, sample_groups, common_genes, counts_mat, stats = _read_gse179427_counts(
        counts_csv_gz=counts_csv_gz,
        series_matrix_gz=series_matrix_gz,
        hgnc_tsv=hgnc_tsv,
        protein_coding_genes=protein_coding_genes,
        max_malformed_rows=max_malformed_rows,
    )
    group_counts: dict[str, int] = stats["csv_group_counts"]
    ctrl_count = group_counts.get("Control", 0)
    if ctrl_count < min_samples_per_group:
        raise ValueError(
            f"GSE179427 requires >= {min_samples_per_group} Control samples, got {ctrl_count}"
        )

    valid_comps = set(COHORT2_COMPARTMENTS.values())
    if allowed_compartments is not None:
        requested = {val.strip() for val in allowed_compartments if val.strip()}
        if not requested:
            raise ValueError(
                f"allowed_compartments must not be empty; available: {sorted(valid_comps)}"
            )
        unknown = requested - valid_comps
        if unknown:
            raise ValueError(
                f"Unknown GSE179427 compartments {sorted(unknown)}; "
                f"available: {sorted(valid_comps)}"
            )
    else:
        requested = valid_comps

    obs_df = pd.DataFrame(
        {
            "donor": ["cohort"] * len(sample_cols),
            "cell_type": ["brain_macrophage"] * len(sample_cols),
            "treatment": sample_groups,
        }
    )
    pb = pseudobulk_and_normalize(
        counts=counts_mat,
        cell_metadata=obs_df,
        gene_names=common_genes,
        protein_coding_genes=common_genes,
    )
    expr_by_group = {
        str(treatment): pb.expression[idx]
        for idx, treatment in enumerate(pb.obs["treatment"].tolist())
    }

    compartments: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
    comp_counts: dict[str, dict[str, int]] = {}
    for grp_name, comp_name in COHORT2_COMPARTMENTS.items():
        if comp_name not in requested:
            continue
        grp_count = group_counts.get(grp_name, 0)
        if grp_count < min_samples_per_group:
            raise ValueError(
                f"GSE179427 requires >= {min_samples_per_group} {grp_name} samples "
                f"for {comp_name}, got {grp_count}"
            )
        compartments[comp_name] = (expr_by_group[grp_name], expr_by_group["Control"])
        comp_counts[comp_name] = {"MS": grp_count, "Control": ctrl_count}

    info: dict[str, Any] = {
        "n_samples_matched": len(sample_cols),
        "normalization_mode": "gse179427:raw_counts_to_log1p_1e4",
        "matched_genes": len(pb.genes),
        "requested_decoder_genes": len(protein_coding_genes),
        "malformed_rows_dropped": stats["malformed_rows_dropped"],
        "unmapped_ensembl_rows": stats["unmapped_ensembl_rows"],
        "mapped_hgnc_genes": stats["mapped_hgnc_genes"],
        "sample_group_counts": group_counts,
        "compartments": comp_counts,
    }
    return compartments, pb.genes, info


def _load_compartments_npz(
    npz_path: Path,
    protein_coding_genes: Sequence[str],
    allowed_compartments: Sequence[str] | None = None,
) -> tuple[
    dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    list[str],
    dict[str, Any],
]:
    """Load precomputed MS vs Control compartment pseudobulk vectors from a `.npz` archive."""
    required_keys = ("genes", "compartments", "ms_expr", "ctrl_expr", "metadata_json")
    with np.load(npz_path, allow_pickle=False) as archive:
        missing = [key for key in required_keys if key not in archive.files]
        if missing:
            raise KeyError(f"NPZ {npz_path} missing required arrays: {missing}")

        genes_arr = archive["genes"]
        comps_arr = archive["compartments"]
        ms_arr = np.asarray(archive["ms_expr"], dtype=np.float32)
        ctrl_arr = np.asarray(archive["ctrl_expr"], dtype=np.float32)
        meta_arr = archive["metadata_json"]

    if genes_arr.ndim != 1 or comps_arr.ndim != 1:
        raise ValueError(
            f"NPZ {npz_path} expects 1D genes and compartments arrays; got "
            f"{genes_arr.ndim}D and {comps_arr.ndim}D"
        )
    raw_genes = [str(val).strip().upper() for val in genes_arr.tolist()]
    comp_names = [str(val).strip() for val in comps_arr.tolist()]
    if (
        not raw_genes
        or any(g in MISSING_SENTINELS for g in raw_genes)
        or len(set(raw_genes)) != len(raw_genes)
    ):
        raise ValueError(f"NPZ {npz_path} has empty, sentinel, or duplicate gene names")
    if (
        not comp_names
        or any(c.upper() in MISSING_SENTINELS for c in comp_names)
        or len(set(comp_names)) != len(comp_names)
    ):
        raise ValueError(f"NPZ {npz_path} has empty, sentinel, or duplicate compartment names")

    expected_shape = (len(comp_names), len(raw_genes))
    if ms_arr.shape != expected_shape or ctrl_arr.shape != expected_shape:
        raise ValueError(
            f"NPZ {npz_path} shape mismatch: expected {expected_shape}, "
            f"got ms_expr={ms_arr.shape}, ctrl_expr={ctrl_arr.shape}"
        )
    if not (
        np.all(np.isfinite(ms_arr))
        and np.all(np.isfinite(ctrl_arr))
        and np.all(ms_arr >= 0.0)
        and np.all(ctrl_arr >= 0.0)
        and np.all(ms_arr <= MAX_LOG1P_BOUND)
        and np.all(ctrl_arr <= MAX_LOG1P_BOUND)
    ):
        raise ValueError(
            f"NPZ {npz_path} expression must be finite, non-negative, and <= {MAX_LOG1P_BOUND}"
        )

    if meta_arr.ndim != 0:
        raise ValueError(f"NPZ {npz_path} metadata_json must be a 0D string scalar")
    meta_raw = str(meta_arr.item())
    parsed_meta = json.loads(meta_raw)
    if not isinstance(parsed_meta, dict):
        raise ValueError(f"NPZ {npz_path} metadata_json must decode to a JSON object")

    comp_to_row = {name: idx for idx, name in enumerate(comp_names)}
    if allowed_compartments is not None:
        requested = [val.strip() for val in allowed_compartments if val.strip()]
        if not requested:
            raise ValueError("allowed_compartments must not be empty")
        unknown = sorted(set(requested) - set(comp_to_row.keys()))
        if unknown:
            raise ValueError(
                f"Requested compartments {unknown} missing from {npz_path}; "
                f"available: {comp_names}"
            )
        selected_comps = requested
    else:
        selected_comps = comp_names

    gene_to_idx = {gene: idx for idx, gene in enumerate(raw_genes)}
    ordered_decoder = _dedup_upper_genes(protein_coding_genes)
    common_genes = [gene for gene in ordered_decoder if gene in gene_to_idx]
    if not common_genes:
        raise ValueError(f"Zero decoder genes matched {npz_path}")

    col_idx = np.array([gene_to_idx[g] for g in common_genes], dtype=np.int64)
    compartments_out: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
    for comp in selected_comps:
        row_idx = comp_to_row[comp]
        compartments_out[comp] = (
            ms_arr[row_idx, col_idx].astype(np.float32),
            ctrl_arr[row_idx, col_idx].astype(np.float32),
        )

    info: dict[str, Any] = dict(parsed_meta)
    info["matched_genes"] = len(common_genes)
    info["requested_decoder_genes"] = len(protein_coding_genes)
    info["source_npz"] = npz_path.name
    return compartments_out, common_genes, info


def _read_10x_barcodes_and_features(
    barcodes_gz: Path,
    features_gz: Path,
) -> tuple[list[str], list[str]]:
    """Read 10x barcodes.tsv.gz and uppercase gene symbols from features.tsv.gz."""
    with gzip.open(barcodes_gz, "rt", encoding="utf-8") as f_bc:
        barcodes = [line.strip() for line in f_bc.read().splitlines() if line.strip()]
    if not barcodes or len(set(barcodes)) != len(barcodes):
        raise ValueError(f"Empty or duplicate barcodes in {barcodes_gz}")

    feature_symbols: list[str] = []
    with gzip.open(features_gz, "rt", encoding="utf-8") as f_feat:
        for row in csv.reader(f_feat, delimiter="\t"):
            if not row:
                continue
            raw_sym = row[1].strip() if len(row) >= 2 and row[1].strip() else row[0].strip()
            sym = raw_sym.upper()
            if not sym:
                raise ValueError(f"Empty gene symbol row in {features_gz}")
            feature_symbols.append(sym)
    if not feature_symbols:
        raise ValueError(f"No features found in {features_gz}")
    return barcodes, feature_symbols


def _read_gse163005_annotations(csv_gz_path: Path, label: str) -> dict[str, str]:
    """Read two-column GSE163005 barcode annotation CSV (.csv.gz)."""
    df = pd.read_csv(csv_gz_path, dtype=str, keep_default_na=False)
    if df.shape[1] != 2 or df.empty:
        raise ValueError(
            f"Expected non-empty 2-column annotation table in {csv_gz_path}, "
            f"got shape {df.shape}"
        )
    mapping: dict[str, str] = {}
    barcodes_col = df.iloc[:, 0].tolist()
    values_col = df.iloc[:, 1].tolist()
    for raw_bc, raw_val in zip(barcodes_col, values_col, strict=True):
        bc = str(raw_bc).strip()
        if not bc or bc.upper() in MISSING_SENTINELS:
            raise ValueError(f"Empty or sentinel barcode in {csv_gz_path} ({label})")
        if bc in mapping:
            raise ValueError(f"Duplicate barcode {bc!r} in {csv_gz_path} ({label})")
        val = str(raw_val).strip()
        mapping[bc] = "" if val.upper() in MISSING_SENTINELS else val
    return mapping


def _accumulate_gse163005_mtx(
    mtx_gz_path: Path,
    n_features: int,
    n_barcodes: int,
    row_to_common_idx: Sequence[int],
    col_to_group_idx: Sequence[int],
    n_groups: int,
    n_common_genes: int,
) -> tuple[npt.NDArray[np.float32], int]:
    """Stream 10x MatrixMarket counts into (n_groups, n_common_genes) sums."""
    group_sums = np.zeros((n_groups, n_common_genes), dtype=np.float64)
    nnz_read = 0
    with gzip.open(mtx_gz_path, "rt", encoding="utf-8") as handle:
        header = handle.readline().strip()
        header_tokens = [tok.lower() for tok in header.split()]
        if (
            not header_tokens
            or header_tokens[0] != "%%matrixmarket"
            or "coordinate" not in header_tokens
            or "general" not in header_tokens
        ):
            raise ValueError(
                f"Unsupported MatrixMarket header in {mtx_gz_path} "
                f"(expected coordinate general): {header!r}"
            )

        dims_line = ""
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            dims_line = stripped
            break
        if not dims_line:
            raise ValueError(f"Missing MatrixMarket dimension line in {mtx_gz_path}")
        dim_parts = dims_line.split()
        if len(dim_parts) != 3:
            raise ValueError(
                f"Malformed MatrixMarket dimension line in {mtx_gz_path}: {dims_line!r}"
            )
        n_rows, n_cols, expected_nnz = (int(dim_parts[0]), int(dim_parts[1]), int(dim_parts[2]))
        if n_rows != n_features or n_cols != n_barcodes or expected_nnz < 0:
            raise ValueError(
                f"MatrixMarket dimension mismatch in {mtx_gz_path}: "
                f"got {(n_rows, n_cols, expected_nnz)}, expected "
                f"({n_features}, {n_barcodes}, >=0)"
            )

        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 3:
                raise ValueError(f"Malformed MatrixMarket entry in {mtx_gz_path}: {stripped!r}")
            r_idx = int(parts[0]) - 1
            c_idx = int(parts[1]) - 1
            if r_idx < 0 or r_idx >= n_features or c_idx < 0 or c_idx >= n_barcodes:
                raise ValueError(
                    f"Out-of-bounds MatrixMarket index ({r_idx + 1}, {c_idx + 1}) "
                    f"for shape ({n_features}, {n_barcodes}) in {mtx_gz_path}"
                )
            val = float(parts[2])
            rounded = float(round(val)) if math.isfinite(val) else 0.0
            if not math.isfinite(val) or val < 0.0 or val != rounded:
                raise ValueError(
                    f"Expected finite non-negative integer count in {mtx_gz_path}, "
                    f"got {parts[2]!r}"
                )
            nnz_read += 1
            g_idx = col_to_group_idx[c_idx]
            if g_idx >= 0:
                k_idx = row_to_common_idx[r_idx]
                if k_idx >= 0:
                    group_sums[g_idx, k_idx] += val

    if nnz_read != expected_nnz:
        raise ValueError(
            f"Truncated or extra entries in {mtx_gz_path}: read {nnz_read}, "
            f"header expected {expected_nnz}"
        )
    max_val = float(np.max(group_sums)) if group_sums.size else 0.0
    if max_val > float(np.finfo(np.float32).max):
        raise ValueError(f"Aggregated count sum overflows float32 ({max_val})")
    return group_sums.astype(np.float32), nnz_read


def _load_gse163005_compartments(
    gse_dir: Path,
    protein_coding_genes: Sequence[str],
    ms_values: Sequence[str] = ("MS",),
    control_values: Sequence[str] = ("IIH",),
    allowed_compartments: Sequence[str] | None = None,
    min_cells_per_group: int = 20,
) -> tuple[
    dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    list[str],
    dict[str, Any],
]:
    """Stream GSE163005 10x MTX counts into pseudobulk log1p(CP10k) MS/Control pairs."""
    if min_cells_per_group <= 0:
        raise ValueError(f"min_cells_per_group must be positive, got {min_cells_per_group}")
    ms_set = {val.strip() for val in ms_values if val.strip()}
    ctrl_set = {val.strip() for val in control_values if val.strip()}
    if not ms_set or not ctrl_set:
        raise ValueError("ms_values and control_values must be non-empty")
    if ms_set & ctrl_set:
        raise ValueError(
            f"ms_values and control_values overlap: {sorted(ms_set & ctrl_set)}"
        )

    required_files = {
        "mtx": gse_dir / "GSE163005_matrix.mtx.gz",
        "features": gse_dir / "GSE163005_features.tsv.gz",
        "barcodes": gse_dir / "GSE163005_barcodes.tsv.gz",
        "dx": gse_dir / "GSE163005_annotation_dx.csv.gz",
        "cluster": gse_dir / "GSE163005_annotation_cluster.csv.gz",
    }
    for label, path in required_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing GSE163005 {label} file: {path}")

    barcodes, feature_symbols = _read_10x_barcodes_and_features(
        required_files["barcodes"], required_files["features"]
    )

    ordered_decoder = _dedup_upper_genes(protein_coding_genes)
    feature_sym_set = set(feature_symbols)
    common_genes = [g for g in ordered_decoder if g in feature_sym_set]
    if not common_genes:
        raise ValueError(f"Zero decoder genes matched {required_files['features']}")
    common_to_col = {g: idx for idx, g in enumerate(common_genes)}
    row_to_common_idx = [common_to_col.get(sym, -1) for sym in feature_symbols]

    dx_by_bc = _read_gse163005_annotations(required_files["dx"], "dx")
    cluster_by_bc = _read_gse163005_annotations(required_files["cluster"], "cluster")

    barcode_assign: list[tuple[int, str, str]] = []
    comp_counts_all: dict[str, dict[str, int]] = {}
    for c_idx, bc in enumerate(barcodes):
        dx = dx_by_bc.get(bc, "")
        comp = cluster_by_bc.get(bc, "")
        if not dx or not comp:
            continue
        if dx in ms_set:
            trt = "MS"
        elif dx in ctrl_set:
            trt = "Control"
        else:
            continue
        barcode_assign.append((c_idx, comp, trt))
        counts_pair = comp_counts_all.setdefault(comp, {"MS": 0, "Control": 0})
        counts_pair[trt] += 1

    if not barcode_assign:
        raise ValueError(
            f"No barcodes matched MS={sorted(ms_set)} or Control={sorted(ctrl_set)} "
            f"with cluster labels in {gse_dir}"
        )

    if allowed_compartments is not None:
        requested = [val.strip() for val in allowed_compartments if val.strip()]
        if not requested:
            raise ValueError("allowed_compartments must not be empty")
        unknown = sorted(set(requested) - set(comp_counts_all.keys()))
        if unknown:
            raise ValueError(
                f"Unknown GSE163005 compartments {unknown}; "
                f"available: {sorted(comp_counts_all.keys())}"
            )
        kept_comps = list(dict.fromkeys(requested))
        under_min = [
            (c, comp_counts_all[c]["MS"], comp_counts_all[c]["Control"])
            for c in kept_comps
            if comp_counts_all[c]["MS"] < min_cells_per_group
            or comp_counts_all[c]["Control"] < min_cells_per_group
        ]
        if under_min:
            raise ValueError(
                f"Requested GSE163005 compartments below min_cells_per_group="
                f"{min_cells_per_group}: {under_min}"
            )
    else:
        kept_comps = sorted(
            c
            for c, pair in comp_counts_all.items()
            if pair["MS"] >= min_cells_per_group and pair["Control"] >= min_cells_per_group
        )
        if not kept_comps:
            raise ValueError(
                f"No GSE163005 compartments had >= {min_cells_per_group} cells in both "
                f"MS and Control: {comp_counts_all}"
            )

    groups: list[tuple[str, str]] = []
    group_to_idx: dict[tuple[str, str], int] = {}
    for comp in kept_comps:
        for trt in ("MS", "Control"):
            group_to_idx[(comp, trt)] = len(groups)
            groups.append((comp, trt))

    col_to_group_idx = [-1] * len(barcodes)
    n_cells_retained = 0
    for c_idx, comp, trt in barcode_assign:
        g_idx = group_to_idx.get((comp, trt), -1)
        if g_idx >= 0:
            col_to_group_idx[c_idx] = g_idx
            n_cells_retained += 1

    group_sums, nnz_read = _accumulate_gse163005_mtx(
        mtx_gz_path=required_files["mtx"],
        n_features=len(feature_symbols),
        n_barcodes=len(barcodes),
        row_to_common_idx=row_to_common_idx,
        col_to_group_idx=col_to_group_idx,
        n_groups=len(groups),
        n_common_genes=len(common_genes),
    )

    row_totals = group_sums.sum(axis=1)
    empty_groups = [groups[i] for i, total in enumerate(row_totals) if float(total) <= 0.0]
    if empty_groups:
        raise ValueError(f"Zero total counts for GSE163005 groups: {empty_groups}")

    obs_df = pd.DataFrame(
        {
            "donor": ["cohort"] * len(groups),
            "cell_type": [comp for comp, _ in groups],
            "treatment": [trt for _, trt in groups],
        }
    )
    pb = pseudobulk_and_normalize(
        counts=group_sums,
        cell_metadata=obs_df,
        gene_names=common_genes,
        protein_coding_genes=common_genes,
    )
    pb_lookup: dict[tuple[str, str], int] = {
        (str(ct), str(trt)): idx
        for idx, (ct, trt) in enumerate(
            zip(pb.obs["cell_type"].tolist(), pb.obs["treatment"].tolist(), strict=True)
        )
    }

    compartments_out: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]] = {}
    retained_counts: dict[str, dict[str, int]] = {}
    for comp in kept_comps:
        ms_idx = pb_lookup[(comp, "MS")]
        ctrl_idx = pb_lookup[(comp, "Control")]
        compartments_out[comp] = (
            pb.expression[ms_idx].astype(np.float32),
            pb.expression[ctrl_idx].astype(np.float32),
        )
        retained_counts[comp] = dict(comp_counts_all[comp])

    info: dict[str, Any] = {
        "cohort": "gse163005",
        "normalization_mode": "gse163005:raw_counts_to_log1p_1e4",
        "n_barcodes_matrix": len(barcodes),
        "n_annotated_dx": len(dx_by_bc),
        "n_annotated_cluster": len(cluster_by_bc),
        "n_cells_retained": n_cells_retained,
        "nnz_matrix_read": nnz_read,
        "matched_genes": len(pb.genes),
        "requested_decoder_genes": len(protein_coding_genes),
        "compartments": retained_counts,
        "ms_values": sorted(ms_set),
        "control_values": sorted(ctrl_set),
    }
    return compartments_out, pb.genes, info


def _generate_synthetic_ms_cohort(
    seed: int = 11,
) -> tuple[
    dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    list[str],
    dict[str, float],
]:
    """Build deterministic synthetic MS vs Control compartment profiles for smoke testing."""
    rng = np.random.default_rng(seed)
    marker_genes = list(
        dict.fromkeys(
            [
                *HOMEOSTATIC_MICROGLIA_GENES,
                *DAM_GPNMB_GENES,
                *COMPLEMENT_C1Q_GENES,
                *PYROPTOSIS_GENES,
                *TNF_AXIS_GENES,
            ]
        )
    )
    bg_genes = [f"GENE{i:03d}" for i in range(40)]
    genes = marker_genes + bg_genes

    ctrl_expr = rng.uniform(1.0, 4.0, size=len(genes)).astype(np.float32)
    inflamed_expr = ctrl_expr.copy()
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    for g in HOMEOSTATIC_MICROGLIA_GENES:
        inflamed_expr[gene_to_idx[g]] = max(0.1, ctrl_expr[gene_to_idx[g]] - 1.5)
    for g in DAM_GPNMB_GENES + PYROPTOSIS_GENES + TNF_AXIS_GENES:
        inflamed_expr[gene_to_idx[g]] = ctrl_expr[gene_to_idx[g]] + 1.4

    mean_deltas = {g: float(rng.normal(0.0, 0.08)) for g in genes}
    return {"myeloid_csf": (inflamed_expr, ctrl_expr)}, genes, mean_deltas


def _build_synthetic_decoder() -> ExpressionDecoder:
    """Create a sign-consistent synthetic ExpressionDecoder for --synthetic-smoke."""
    import torch

    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16])
    with torch.no_grad():
        for mod in decoder.mlp:
            if isinstance(mod, torch.nn.Linear):
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.zero_()
        first_linear = decoder.mlp[1]
        second_linear = decoder.mlp[3]
        out_linear = decoder.mlp[5]
        assert isinstance(first_linear, torch.nn.Linear)
        assert isinstance(second_linear, torch.nn.Linear)
        assert isinstance(out_linear, torch.nn.Linear)
        first_linear.weight[0, 0] = 1.0
        first_linear.bias[0] = -0.5
        first_linear.weight[1, 0] = -1.0
        first_linear.bias[1] = 0.5
        second_linear.weight[0, 0] = 1.0
        second_linear.weight[1, 1] = 1.0
        out_linear.weight[0, 0] = 1.0
        out_linear.weight[0, 1] = -1.0
    return decoder.eval()


def _synthetic_drug_residual_text(
    candidate: DrugCandidate,
    reversal_vec: npt.NDArray[np.float32],
    mean_shift_vec: npt.NDArray[np.float32],
    genes: Sequence[str],
    top_k: int = 8,
) -> str:
    """Create deterministic Stage 1 synthetic residual tokens exercising rank and safety flags."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    if candidate.category == "safety_probe_pyroptosis":
        up = [g for g in PYROPTOSIS_GENES[:4] if g in gene_to_idx]
        down = [g for g in HOMEOSTATIC_MICROGLIA_GENES[:3] if g in gene_to_idx]
    elif candidate.category == "safety_probe_tnf":
        up = [g for g in DAM_GPNMB_GENES[:3] if g in gene_to_idx]
        down = [g for g in TNF_AXIS_GENES if g in gene_to_idx]
    else:
        residual = reversal_vec - mean_shift_vec
        up_idx = np.argsort(-residual)[:top_k]
        down_idx = np.argsort(residual)[:top_k]
        up = [str(genes[i]) for i in up_idx if residual[i] > 0.0]
        down = [str(genes[i]) for i in down_idx if residual[i] < 0.0]
    tokens = [f"+{g}" for g in up] + [f"-{g}" for g in down]
    return " ".join(tokens)


def _select_drugs(
    drugs_csv: str | None,
    panel_name: str = "panel_a",
) -> list[DrugCandidate]:
    if panel_name not in DRUG_PANELS:
        raise ValueError(
            f"Unknown drug panel {panel_name!r}; available: {sorted(DRUG_PANELS.keys())}"
        )
    if drugs_csv is None:
        return list(DRUG_PANELS[panel_name])
    requested = split_csv_arg(drugs_csv)
    assert requested is not None
    by_lower = {c.name.lower(): c for c in DRUG_PANELS["all"]}
    selected: list[DrugCandidate] = []
    seen_drugs: set[str] = set()
    for raw_name in requested:
        key = raw_name.lower()
        if key not in by_lower:
            raise ValueError(
                f"Unknown drug {raw_name!r}; available: {[c.name for c in DRUG_PANELS['all']]}"
            )
        if key in seen_drugs:
            raise ValueError(f"Duplicate drug requested: {raw_name!r}")
        seen_drugs.add(key)
        selected.append(by_lower[key])
    return selected


def run_ms_screen(
    compartments: dict[str, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]],
    genes: Sequence[str],
    mean_deltas: dict[str, float],
    decoder: ExpressionDecoder,
    drugs: Sequence[DrugCandidate],
    output_dir: Path,
    synthetic_smoke: bool,
    predictions_jsonl: Path | None = None,
    run_model: bool = False,
    model_id: str = "google/cellgemma-e4b",
    load_in_4bit: bool = False,
    dtype_name: str = "auto",
    max_new_tokens: int = 768,
    top_k: int = 20,
    cohort_info: dict[str, Any] | None = None,
    decoder_dataset: str = "tahoe",
    temperature: float = 0.7,
    seed: int | None = None,
    save_lfc_npz: Path | None = None,
    prompt_ablation: str = "full",
) -> pd.DataFrame:
    """Run CellGemma disease-reversal screen across MS compartments and small molecules."""
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and non-negative, got {temperature}")
    if synthetic_smoke and run_model:
        raise ValueError("--synthetic-smoke and --run-model cannot be combined.")
    if not compartments:
        raise ValueError("compartments must be non-empty.")
    if not drugs:
        raise ValueError("drugs must be non-empty.")
    if save_lfc_npz is not None:
        safe_comps = [comp.replace("/", "_") for comp in sorted(compartments.keys())]
        if len(set(safe_comps)) != len(safe_comps):
            raise ValueError(
                "Compartment names collide after '/' -> '_' sanitization: "
                f"{sorted(compartments.keys())}"
            )
    ablated_inputs = ablate_drug_prompt_inputs(
        [(c.name, c.smiles) for c in drugs], mode=prompt_ablation
    )

    upper_means = {str(k).strip().upper(): float(v) for k, v in mean_deltas.items()}
    missing_genes = [
        str(g).strip().upper()
        for g in genes
        if str(g).strip().upper() not in upper_means
    ]
    if missing_genes:
        raise KeyError(
            f"Genes missing from decoder mean_delta_global: {missing_genes[:5]}"
        )
    mean_shift_vec = np.array(
        [upper_means[str(g).strip().upper()] for g in genes], dtype=np.float32
    )
    if float(np.linalg.norm(mean_shift_vec.astype(np.float64))) == 0.0:
        raise ValueError("Decoder mean_delta_global overlap vector has zero L2 norm")

    output_dir.mkdir(parents=True, exist_ok=True)
    run_signature: dict[str, Any] = {
        "model_id": model_id,
        "decoder_dataset": decoder_dataset,
        "cohort": str(cohort_info["cohort"]) if cohort_info and "cohort" in cohort_info else None,
        "ms_values": cohort_info.get("ms_values") if cohort_info else None,
        "control_values": cohort_info.get("control_values") if cohort_info else None,
        "n_genes": len(genes),
        "load_in_4bit": load_in_4bit,
        "dtype": dtype_name,
        "max_new_tokens": max_new_tokens,
        "temperature": float(temperature),
        "seed": seed,
        "compartments": sorted(compartments.keys()),
        "drugs": [d.name for d in drugs],
    }
    if prompt_ablation != "full":
        run_signature["prompt_ablation"] = prompt_ablation

    checkpoint_path = output_dir / "stage1_drug_predictions.jsonl"
    precomputed: dict[tuple[str, ...], str] = {}
    if (
        not synthetic_smoke
        and checkpoint_path.exists()
        and (predictions_jsonl is None or run_model)
    ):
        precomputed.update(
            load_predictions_jsonl(
                checkpoint_path,
                _CHECKPOINT_KEYS,
                expected_signature=run_signature,
                require_signature=True,
            )
        )
    if predictions_jsonl is not None:
        precomputed.update(load_predictions_jsonl(predictions_jsonl, _CHECKPOINT_KEYS))

    reversals: dict[str, npt.NDArray[np.float32]] = {}
    baselines: dict[str, npt.NDArray[np.float32]] = {}
    pending_prompts: list[tuple[tuple[str, ...], str]] = []

    for comp, (inflamed_expr, homeostatic_expr) in sorted(compartments.items()):
        reversal_vec = compute_reversal_axis(inflamed_expr, homeostatic_expr)
        baseline_vec = np.maximum(0.0, inflamed_expr + mean_shift_vec).astype(np.float32)
        reversals[comp] = reversal_vec
        baselines[comp] = baseline_vec

        for cand in drugs:
            key: tuple[str, str] = (comp, cand.name)
            if key in precomputed:
                continue
            if synthetic_smoke:
                precomputed[key] = _synthetic_drug_residual_text(
                    cand, reversal_vec, mean_shift_vec, genes
                )
            elif run_model:
                prompt_name, prompt_smiles = ablated_inputs[cand.name]
                pert_text = format_drug_perturbation(
                    prompt_name, prompt_smiles, cand.concentration
                )
                prompt = build_prompt(pert_text, genes, inflamed_expr, baseline_vec)
                pending_prompts.append((key, prompt))
            else:
                raise ValueError(
                    f"Missing prediction for {key}; pass --predictions-jsonl or --run-model."
                )

    if run_model and pending_prompts:
        generated = generate_and_checkpoint_residuals(
            checkpoint_path=checkpoint_path,
            pending_prompts=pending_prompts,
            key_fields=_CHECKPOINT_KEYS,
            run_signature=run_signature,
            model_id=model_id,
            load_in_4bit=load_in_4bit,
            dtype_name=dtype_name,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        precomputed.update(generated)

    neg_ctrl_names = [cand.name for cand in drugs if cand.category == "negative_control"]
    rows: list[dict[str, Any]] = []
    lfc_export_arrays: dict[str, npt.NDArray[np.float32]] = {}
    for comp, (inflamed_expr, _) in sorted(compartments.items()):
        reversal_vec = reversals[comp]
        baseline_vec = baselines[comp]
        comp_pred_lfcs: dict[str, npt.NDArray[np.float32]] = {}
        comp_raw_metrics: dict[str, dict[str, Any]] = {}
        for cand in drugs:
            residual_text = precomputed[(comp, cand.name)]
            _, pred_delta = reconstruct_expression(
                text=residual_text,
                genes=genes,
                ctrl_expr=inflamed_expr,
                baseline=baseline_vec,
                decoder=decoder,
            )
            comp_pred_lfcs[cand.name] = pred_delta
            comp_raw_metrics[cand.name] = score_drug_reversal(
                pred_delta=pred_delta,
                reversal_vec=reversal_vec,
                genes=genes,
                mean_shift_delta=mean_shift_vec,
                top_k=top_k,
            )

        contrastive_map: dict[str, dict[str, float | None]] = {}
        if len(neg_ctrl_names) >= 2:
            contrastive_map = compute_contrastive_reversal_scores(
                pred_lfcs_by_drug=comp_pred_lfcs,
                reversal_vec=reversal_vec,
                genes=genes,
                negative_control_names=neg_ctrl_names,
            )

        if save_lfc_npz is not None:
            safe_comp = comp.replace("/", "_")
            lfc_export_arrays[f"rev_{safe_comp}"] = reversal_vec
            lfc_export_arrays[f"lfc_{safe_comp}"] = np.vstack(
                [comp_pred_lfcs[c.name] for c in drugs]
            ).astype(np.float32)

        for cand in drugs:
            c_metrics = contrastive_map.get(
                cand.name,
                {
                    "contrastive_reversal_pearson": None,
                    "contrastive_reversal_cosine": None,
                    "contrastive_complement_c1q_mean_lfc": None,
                },
            )
            rows.append(
                {
                    "compartment": comp,
                    "drug_name": cand.name,
                    "pubchem_cid": cand.pubchem_cid,
                    "category": cand.category,
                    "concentration": cand.concentration,
                    "mechanism_note": cand.mechanism_note,
                    **comp_raw_metrics[cand.name],
                    **c_metrics,
                }
            )

    if save_lfc_npz is not None:
        save_lfc_npz.parent.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, Any] = {
            "genes": np.array(list(genes)),
            "drugs": np.array([c.name for c in drugs]),
            "compartments": np.array(sorted(compartments.keys())),
            **lfc_export_arrays,
        }
        np.savez_compressed(save_lfc_npz, **npz_payload)

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(["compartment", "reversal_pearson"], ascending=[True, False])
        .reset_index(drop=True)
    )
    summary_df.to_csv(output_dir / "ms_drug_screen_summary.csv", index=False)

    cohort_info_out = dict(cohort_info or {})
    cohort_info_out["prompt_ablation"] = prompt_ablation
    payload: dict[str, Any] = {
        "evidence_level": "computational_hypothesis_only",
        "calibration_note": (
            "Pair with Phase 1 GSE327907 benchmarks; CellGemma excels on canonical pathway "
            "effectors (e.g., IFNa) and can underperform linear baselines on complex stimuli."
        ),
        "cohort_info": cohort_info_out,
        "rows": summary_df.to_dict(orient="records"),
    }
    (output_dir / "ms_drug_screen_results.json").write_text(
        json.dumps(sanitize_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary_df


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 MS disease-reversal CellGemma screen."
    )
    parser.add_argument(
        "--synthetic-smoke", action="store_true", help="Run offline synthetic test."
    )
    parser.add_argument("--h5ad", type=Path, default=None, help="Path to Phase 2 .h5ad dataset.")
    parser.add_argument(
        "--compartments-npz",
        type=Path,
        default=None,
        help="Path to precomputed compartment pseudobulk .npz archive.",
    )
    parser.add_argument(
        "--gse163005-dir",
        type=Path,
        default=None,
        help="Directory with GSE163005 10x MTX, features, barcodes, dx, and cluster .gz files.",
    )
    parser.add_argument(
        "--gse179427-counts",
        type=Path,
        default=None,
        help="Path to Cohort 2 GSE179427_countmtx.csv.gz.",
    )
    parser.add_argument(
        "--gse179427-matrix",
        type=Path,
        default=None,
        help="Path to Cohort 2 GSE179427-GPL18573_series_matrix.txt.gz.",
    )
    parser.add_argument(
        "--hgnc-tsv",
        type=Path,
        default=None,
        help="Path to HGNC complete set TSV (ensembl_gene_id -> symbol).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Print dataset schema, counts, and matrix stats and exit.",
    )
    parser.add_argument(
        "--check-decoder-overlap",
        action="store_true",
        help="With --inspect-only, also report gene overlap with decoder genes.",
    )
    parser.add_argument("--diagnosis-col", type=str, default=None, help=".obs diagnosis column.")
    parser.add_argument("--cell-type-col", type=str, default=None, help=".obs cell-type column.")
    parser.add_argument(
        "--ms-values",
        type=str,
        default=None,
        help="Comma-separated values in --diagnosis-col representing MS samples.",
    )
    parser.add_argument(
        "--control-values",
        type=str,
        default=None,
        help="Comma-separated values in --diagnosis-col representing control samples.",
    )
    parser.add_argument(
        "--cell-types",
        type=str,
        default=None,
        help="Optional comma-separated compartments in --cell-type-col.",
    )
    parser.add_argument("--drugs", type=str, default=None, help="Optional comma-separated drugs.")
    parser.add_argument(
        "--drug-panel",
        type=str,
        choices=tuple(sorted(DRUG_PANELS.keys())),
        default="panel_a",
        help="Built-in candidate panel to evaluate when --drugs is omitted.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--decoder-dir", type=Path, default=None)
    parser.add_argument("--decoder-dataset", type=str, default="tahoe")
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--dtype",
        type=str,
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-lfc-npz", type=Path, default=None)
    parser.add_argument(
        "--prompt-ablation",
        type=str,
        choices=VALID_PROMPT_ABLATIONS,
        default="full",
        help="Prompt perturbation ablation mode (full, smiles_only, swapped_smiles).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gse_args = (args.gse179427_counts, args.gse179427_matrix, args.hgnc_tsv)
    has_any_gse = any(item is not None for item in gse_args)
    has_all_gse = all(item is not None for item in gse_args)

    n_sources = (
        int(args.synthetic_smoke)
        + int(args.h5ad is not None)
        + int(has_any_gse)
        + int(args.compartments_npz is not None)
        + int(args.gse163005_dir is not None)
    )
    if n_sources > 1:
        raise ValueError(
            "Specify only one input cohort source among --synthetic-smoke, --h5ad, "
            "--compartments-npz, --gse163005-dir, or --gse179427-* flags"
        )
    if has_any_gse and not has_all_gse:
        raise ValueError(
            "--gse179427-counts, --gse179427-matrix, and --hgnc-tsv must be "
            "provided together"
        )

    if args.inspect_only:
        if args.h5ad is None and not has_all_gse:
            raise ValueError(
                "Pass --h5ad or all Cohort 2 --gse179427-* + --hgnc-tsv flags "
                "with --inspect-only"
            )
        decoder_genes: list[str] | None = None
        if args.check_decoder_overlap:
            _, dec_means = load_decoder(
                args.decoder_dir, args.decoder_dataset, model_id=args.model_id
            )
            decoder_genes = list(dec_means.keys())
        if args.h5ad is not None:
            _inspect_h5ad(args.h5ad, protein_coding_genes=decoder_genes)
        if has_all_gse:
            assert args.gse179427_counts is not None
            assert args.gse179427_matrix is not None
            assert args.hgnc_tsv is not None
            _inspect_gse179427(
                counts_csv_gz=args.gse179427_counts,
                series_matrix_gz=args.gse179427_matrix,
                hgnc_tsv=args.hgnc_tsv,
                protein_coding_genes=decoder_genes,
            )
        return 0

    if args.top_k <= 0:
        raise ValueError(f"--top-k must be positive, got {args.top_k}")
    if args.max_new_tokens <= 0:
        raise ValueError(f"--max-new-tokens must be positive, got {args.max_new_tokens}")
    if args.synthetic_smoke and args.run_model:
        raise ValueError("--synthetic-smoke and --run-model cannot be combined.")
    if args.synthetic_smoke and (
        args.decoder_dir is not None or args.predictions_jsonl is not None
    ):
        raise ValueError(
            "--synthetic-smoke cannot be combined with --decoder-dir or --predictions-jsonl."
        )

    drugs = _select_drugs(args.drugs, panel_name=args.drug_panel)
    if args.synthetic_smoke:
        compartments, genes, mean_deltas = _generate_synthetic_ms_cohort()
        decoder = _build_synthetic_decoder()
        cohort_info: dict[str, Any] = {
            "synthetic_smoke": True,
            "n_genes": len(genes),
            "drug_panel": args.drug_panel,
        }
    elif args.compartments_npz is not None:
        decoder, mean_deltas = load_decoder(
            args.decoder_dir, args.decoder_dataset, model_id=args.model_id
        )
        compartments, genes, cohort_info = _load_compartments_npz(
            npz_path=args.compartments_npz,
            protein_coding_genes=list(mean_deltas.keys()),
            allowed_compartments=split_csv_arg(args.cell_types),
        )
        cohort_info["drug_panel"] = args.drug_panel
        min_expected = 500 if args.decoder_dir is None else 1
        if len(genes) < min_expected:
            raise ValueError(
                f"Too few decoder genes matched {args.compartments_npz} "
                f"({len(genes)} < {min_expected})"
            )
    elif args.gse163005_dir is not None:
        decoder, mean_deltas = load_decoder(
            args.decoder_dir, args.decoder_dataset, model_id=args.model_id
        )
        gse_ms_vals = split_csv_arg(args.ms_values) or ["MS"]
        gse_ctrl_vals = split_csv_arg(args.control_values) or ["IIH"]
        compartments, genes, cohort_info = _load_gse163005_compartments(
            gse_dir=args.gse163005_dir,
            protein_coding_genes=list(mean_deltas.keys()),
            ms_values=gse_ms_vals,
            control_values=gse_ctrl_vals,
            allowed_compartments=split_csv_arg(args.cell_types),
        )
        cohort_info["drug_panel"] = args.drug_panel
        min_expected = 500 if args.decoder_dir is None else 1
        if len(genes) < min_expected:
            raise ValueError(
                f"Too few decoder genes matched {args.gse163005_dir} "
                f"({len(genes)} < {min_expected})"
            )
    elif has_all_gse:
        assert args.gse179427_counts is not None
        assert args.gse179427_matrix is not None
        assert args.hgnc_tsv is not None
        decoder, mean_deltas = load_decoder(
            args.decoder_dir, args.decoder_dataset, model_id=args.model_id
        )
        compartments, genes, cohort_info = _load_gse179427_compartments(
            counts_csv_gz=args.gse179427_counts,
            series_matrix_gz=args.gse179427_matrix,
            hgnc_tsv=args.hgnc_tsv,
            protein_coding_genes=list(mean_deltas.keys()),
            allowed_compartments=split_csv_arg(args.cell_types),
        )
        cohort_info["cohort"] = "gse179427"
        cohort_info["drug_panel"] = args.drug_panel
        min_expected = 500 if args.decoder_dir is None else 1
        if len(genes) < min_expected:
            raise ValueError(
                f"Too few decoder genes matched GSE179427 ({len(genes)} < {min_expected})"
            )
    else:
        if args.h5ad is None:
            raise ValueError(
                "--h5ad, --compartments-npz, --gse163005-dir, or --gse179427-* flags "
                "required unless --synthetic-smoke is set"
            )
        if not args.diagnosis_col:
            raise ValueError("--diagnosis-col is required for .h5ad screening")
        ms_vals = split_csv_arg(args.ms_values)
        ctrl_vals = split_csv_arg(args.control_values)
        if ms_vals is None or ctrl_vals is None:
            raise ValueError("--ms-values and --control-values are required for .h5ad screening")
        decoder, mean_deltas = load_decoder(
            args.decoder_dir, args.decoder_dataset, model_id=args.model_id
        )
        compartments, genes, cohort_info = _load_h5ad_compartments(
            h5ad_path=args.h5ad,
            diagnosis_col=args.diagnosis_col,
            ms_values=ms_vals,
            control_values=ctrl_vals,
            protein_coding_genes=list(mean_deltas.keys()),
            cell_type_col=args.cell_type_col,
            allowed_cell_types=split_csv_arg(args.cell_types),
            min_matched_genes=500 if args.decoder_dir is None else 1,
        )
        cohort_info["cohort"] = args.h5ad.name
        cohort_info["drug_panel"] = args.drug_panel

    summary = run_ms_screen(
        compartments=compartments,
        genes=genes,
        mean_deltas=mean_deltas,
        decoder=decoder,
        drugs=drugs,
        output_dir=args.output_dir,
        synthetic_smoke=args.synthetic_smoke,
        predictions_jsonl=args.predictions_jsonl,
        run_model=args.run_model,
        model_id=args.model_id,
        load_in_4bit=args.load_in_4bit,
        dtype_name=args.dtype,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        cohort_info=cohort_info,
        decoder_dataset=args.decoder_dataset,
        temperature=args.temperature,
        seed=args.seed,
        save_lfc_npz=args.save_lfc_npz,
        prompt_ablation=args.prompt_ablation,
    )
    cols = [
        "compartment",
        "drug_name",
        "category",
        "reversal_pearson",
        "delta_vs_mean_shift",
        "pyroptosis_flag",
        "tnf_suppression_flag",
    ]
    print(summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
