#!/usr/bin/env python3
"""Stream a large CZ CELLxGENE .h5ad file into compact compartment and donor count archives."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

from cellgemma_bench.decoder import load_decoder
from cellgemma_bench.inference import MISSING_SENTINELS, sanitize_json_value, split_csv_arg

MAX_FLOAT32_COUNT = float(np.finfo(np.float32).max)


def _dedup_upper_genes(genes: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for gene in genes:
        sym = str(gene).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            ordered.append(sym)
    return ordered


def _resolve_h5ad_gene_symbols(
    adata: Any,
    use_raw: bool,
    n_vars: int,
) -> list[str]:
    """Extract HGNC-style gene symbols from CELLxGENE feature_name columns or var_names."""
    if use_raw:
        raw_var = adata.raw.var
        if "feature_name" in raw_var.columns:
            return [str(v).strip() for v in raw_var["feature_name"].tolist()]
        if "feature_name" in adata.var.columns and adata.n_vars == n_vars:
            return [str(v).strip() for v in adata.var["feature_name"].tolist()]
        return [str(v).strip() for v in adata.raw.var_names]
    if "feature_name" in adata.var.columns:
        return [str(v).strip() for v in adata.var["feature_name"].tolist()]
    return [str(v).strip() for v in adata.var_names]


def _validate_raw_count_values(vals: npt.NDArray[Any], source_name: str) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(
            f"Selected raw matrix {source_name} contains non-finite or negative counts"
        )
    if not np.allclose(arr, np.round(arr), atol=1e-5):
        raise ValueError(
            f"Selected raw matrix {source_name} contains non-integer expression values"
        )


def _select_backed_raw_matrix(adata: Any) -> tuple[Any, list[str], str]:
    """Select an unnormalized raw integer count matrix from an AnnData object."""
    if adata.raw is not None and adata.raw.X is not None:
        mat = adata.raw.X
        source = "raw.X"
        symbols = _resolve_h5ad_gene_symbols(adata, use_raw=True, n_vars=int(adata.raw.n_vars))
    elif "counts" in adata.layers:
        mat = adata.layers["counts"]
        source = "layers['counts']"
        symbols = _resolve_h5ad_gene_symbols(adata, use_raw=False, n_vars=int(adata.n_vars))
    elif adata.X is not None:
        mat = adata.X
        source = "X"
        symbols = _resolve_h5ad_gene_symbols(adata, use_raw=False, n_vars=int(adata.n_vars))
    else:
        raise ValueError("AnnData has no raw.X, layers['counts'], or X matrix")

    n_preview = min(250, int(adata.n_obs))
    if n_preview > 0:
        preview = mat[:n_preview]
        pvals = preview.data if sparse.issparse(preview) else np.asarray(preview)
        _validate_raw_count_values(np.asarray(pvals), source)
    return mat, symbols, source


def _normalize_counts_to_log1p(raw_sum: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
    total = float(np.sum(raw_sum))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Group raw count total must be finite and positive, got {total}")
    return np.log1p(raw_sum * (1e4 / total)).astype(np.float32)


def build_cellxgene_cohort_archives(
    h5ad_path: Path,
    protein_coding_genes: Sequence[str],
    out_compartments_npz: Path,
    out_donor_counts_npz: Path,
    out_disease_signatures_json: Path | None = None,
    diagnosis_col: str = "disease",
    disease_values: Sequence[str] = ("systemic lupus erythematosus",),
    control_values: Sequence[str] = ("normal",),
    cell_type_col: str = "cell_type",
    allowed_cell_types: Sequence[str] = (
        "classical monocyte",
        "CD8-positive, alpha-beta T cell",
    ),
    donor_col: str = "donor_id",
    chunk_size: int = 25000,
    min_cells_per_donor: int = 10,
    min_donors_per_group: int = 2,
    min_matched_genes: int = 500,
    top_n_sig_genes: int = 150,
    cohort_name: str = "gse174188",
) -> dict[str, Any]:
    """Stream raw counts from backed CELLxGENE .h5ad into compartment and donor archives."""
    import anndata

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if min_cells_per_donor <= 0:
        raise ValueError(f"min_cells_per_donor must be positive, got {min_cells_per_donor}")
    if min_donors_per_group < 2:
        raise ValueError(
            f"min_donors_per_group must be >= 2 for bootstrap, got {min_donors_per_group}"
        )
    if top_n_sig_genes <= 0:
        raise ValueError(f"top_n_sig_genes must be positive, got {top_n_sig_genes}")

    disease_set = {v.strip() for v in disease_values if v.strip()}
    ctrl_set = {v.strip() for v in control_values if v.strip()}
    if not disease_set or not ctrl_set:
        raise ValueError("disease_values and control_values must be non-empty")
    if disease_set & ctrl_set:
        raise ValueError(
            f"disease_values and control_values overlap: {sorted(disease_set & ctrl_set)}"
        )

    allowed_ct_list = [v.strip() for v in allowed_cell_types if v.strip()]
    if not allowed_ct_list:
        raise ValueError("allowed_cell_types must be non-empty")
    allowed_ct_set = set(allowed_ct_list)

    adata = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        for req_col in (diagnosis_col, cell_type_col, donor_col):
            if req_col not in adata.obs.columns:
                raise KeyError(
                    f"Missing .obs column {req_col!r} in {h5ad_path}; "
                    f"available: {list(adata.obs.columns)}"
                )

        mat, raw_gene_names, matrix_source = _select_backed_raw_matrix(adata)
        ordered_decoder = _dedup_upper_genes(protein_coding_genes)
        decoder_set = set(ordered_decoder)

        sym_to_raw_cols: dict[str, list[int]] = {}
        for col_idx, raw_name in enumerate(raw_gene_names):
            sym = raw_name.strip().upper()
            if not sym or sym in MISSING_SENTINELS:
                continue
            if sym in decoder_set:
                sym_to_raw_cols.setdefault(sym, []).append(col_idx)

        common_genes = [g for g in ordered_decoder if g in sym_to_raw_cols]
        if len(common_genes) < min_matched_genes:
            raise ValueError(
                f"Too few decoder genes matched {h5ad_path} ({len(common_genes)} < "
                f"{min_matched_genes}); sample raw genes={raw_gene_names[:5]}"
            )

        raw_col_indices: list[int] = []
        agg_rows: list[int] = []
        agg_cols: list[int] = []
        for g_idx, gene_sym in enumerate(common_genes):
            for raw_c in sym_to_raw_cols[gene_sym]:
                agg_rows.append(len(raw_col_indices))
                agg_cols.append(g_idx)
                raw_col_indices.append(raw_c)
        raw_col_arr = np.array(raw_col_indices, dtype=np.int64)
        gene_agg = sparse.csr_matrix(
            (np.ones(len(agg_rows), dtype=np.float64), (agg_rows, agg_cols)),
            shape=(len(raw_col_indices), len(common_genes)),
        )

        diag_series = [
            "" if bool(pd.isna(v)) else str(v).strip()
            for v in adata.obs[diagnosis_col].tolist()
        ]
        ct_series = [
            "" if bool(pd.isna(v)) else str(v).strip()
            for v in adata.obs[cell_type_col].tolist()
        ]
        donor_series = [
            "" if bool(pd.isna(v)) else str(v).strip()
            for v in adata.obs[donor_col].tolist()
        ]

        # First pass over lightweight obs metadata to identify valid donors and cells.
        donor_cell_counts: dict[tuple[str, str, str], int] = {}
        candidate_cells: list[tuple[int, str, str, str]] = []
        for idx, (diag, ct, donor) in enumerate(
            zip(diag_series, ct_series, donor_series, strict=True)
        ):
            if ct not in allowed_ct_set or donor.upper() in MISSING_SENTINELS or not donor:
                continue
            if diag in disease_set:
                state = "Disease"
            elif diag in ctrl_set:
                state = "Control"
            else:
                continue
            key = (ct, state, donor)
            donor_cell_counts[key] = donor_cell_counts.get(key, 0) + 1
            candidate_cells.append((idx, ct, state, donor))

        if not candidate_cells:
            raise ValueError(
                f"No cells matched diagnosis={sorted(disease_set | ctrl_set)} and "
                f"cell_types={sorted(allowed_ct_set)} in {h5ad_path}"
            )

        # Verify unambiguous disease/control status per donor before sparse-donor filtering.
        kept_keys: list[tuple[str, str, str]] = []
        dropped_sparse_donors: dict[str, int] = {}
        for comp in sorted(allowed_ct_set):
            all_donors_by_state: dict[str, set[str]] = {"Disease": set(), "Control": set()}
            comp_donors_by_state: dict[str, set[str]] = {"Disease": set(), "Control": set()}
            comp_dropped = 0
            for c_name, state, donor in donor_cell_counts:
                if c_name == comp:
                    all_donors_by_state[state].add(donor)
            overlap_donors = all_donors_by_state["Disease"] & all_donors_by_state["Control"]
            if overlap_donors:
                raise ValueError(
                    f"Donors appear in both Disease and Control for {comp!r}: "
                    f"{sorted(overlap_donors)[:5]}"
                )
            for (c_name, state, donor), n_cells in sorted(donor_cell_counts.items()):
                if c_name != comp:
                    continue
                if n_cells < min_cells_per_donor:
                    comp_dropped += 1
                    continue
                comp_donors_by_state[state].add(donor)
                kept_keys.append((c_name, state, donor))
            if (
                len(comp_donors_by_state["Disease"]) < min_donors_per_group
                or len(comp_donors_by_state["Control"]) < min_donors_per_group
            ):
                raise ValueError(
                    f"Compartment {comp!r} needs >= {min_donors_per_group} donors per arm; "
                    f"got Disease={len(comp_donors_by_state['Disease'])}, "
                    f"Control={len(comp_donors_by_state['Control'])}"
                )
            dropped_sparse_donors[comp] = comp_dropped

        group_to_idx = {k: i for i, k in enumerate(kept_keys)}
        cell_to_group = np.full(int(adata.n_obs), -1, dtype=np.int64)
        for obs_idx, ct, state, donor in candidate_cells:
            g_idx = group_to_idx.get((ct, state, donor), -1)
            if g_idx >= 0:
                cell_to_group[obs_idx] = g_idx

        n_groups = len(kept_keys)
        n_genes = len(common_genes)
        group_sums = np.zeros((n_groups, n_genes), dtype=np.float64)

        n_obs = int(adata.n_obs)
        for start in range(0, n_obs, chunk_size):
            end = min(n_obs, start + chunk_size)
            chunk_groups = cell_to_group[start:end]
            rel_rows = np.flatnonzero(chunk_groups >= 0)
            if rel_rows.size == 0:
                continue
            chunk = mat[start:end]
            sub = chunk[rel_rows][:, raw_col_arr]
            if sparse.issparse(sub):
                _validate_raw_count_values(np.asarray(sub.data), matrix_source)
                sub_csr = sub.tocsr()
            else:
                arr = np.asarray(sub, dtype=np.float64)
                _validate_raw_count_values(arr, matrix_source)
                sub_csr = sparse.csr_matrix(arr)

            ind = sparse.csr_matrix(
                (
                    np.ones(rel_rows.size, dtype=np.float64),
                    (chunk_groups[rel_rows], np.arange(rel_rows.size, dtype=np.int64)),
                ),
                shape=(n_groups, rel_rows.size),
            )
            agg_block = (ind @ sub_csr) @ gene_agg
            group_sums += np.asarray(agg_block.toarray(), dtype=np.float64)
            del chunk
    finally:
        if adata.isbacked and adata.file is not None:
            adata.file.close()

    if float(np.max(group_sums)) > MAX_FLOAT32_COUNT:
        raise ValueError("Aggregated donor raw counts exceed float32 range")
    zero_donors = [
        kept_keys[idx]
        for idx, total in enumerate(np.sum(group_sums, axis=1))
        if not np.isfinite(total) or float(total) <= 0.0
    ]
    if zero_donors:
        raise ValueError(
            f"Retained donors have zero total counts over matched genes: {zero_donors[:5]}"
        )

    kept_compartments = sorted({comp for comp, _, _ in kept_keys})
    ms_rows_list: list[npt.NDArray[np.float32]] = []
    ctrl_rows_list: list[npt.NDArray[np.float32]] = []
    comp_summary: dict[str, dict[str, Any]] = {}
    signatures_payload: dict[str, dict[str, Any]] = {}

    for comp in kept_compartments:
        dis_idx = [i for i, (c, st, _) in enumerate(kept_keys) if c == comp and st == "Disease"]
        ctl_idx = [i for i, (c, st, _) in enumerate(kept_keys) if c == comp and st == "Control"]
        dis_expr = _normalize_counts_to_log1p(np.sum(group_sums[dis_idx], axis=0))
        ctl_expr = _normalize_counts_to_log1p(np.sum(group_sums[ctl_idx], axis=0))
        ms_rows_list.append(dis_expr)
        ctrl_rows_list.append(ctl_expr)

        n_dis_cells = int(sum(donor_cell_counts[kept_keys[i]] for i in dis_idx))
        n_ctl_cells = int(sum(donor_cell_counts[kept_keys[i]] for i in ctl_idx))
        comp_summary[comp] = {
            "Disease_donors": len(dis_idx),
            "Control_donors": len(ctl_idx),
            "Disease_cells": n_dis_cells,
            "Control_cells": n_ctl_cells,
            "dropped_sparse_donors": dropped_sparse_donors[comp],
        }

        disease_minus_ctrl = dis_expr.astype(np.float64) - ctl_expr.astype(np.float64)
        up_order = np.argsort(-disease_minus_ctrl)
        dn_order = np.argsort(disease_minus_ctrl)
        up_genes = [
            common_genes[i] for i in up_order if float(disease_minus_ctrl[i]) > 0.0
        ][:top_n_sig_genes]
        dn_genes = [
            common_genes[i] for i in dn_order if float(disease_minus_ctrl[i]) < 0.0
        ][:top_n_sig_genes]
        signatures_payload[comp] = {
            "cohort": cohort_name,
            "compartment": comp,
            "n_disease_donors": len(dis_idx),
            "n_control_donors": len(ctl_idx),
            "up_genes": up_genes,
            "down_genes": dn_genes,
        }

    meta_dict: dict[str, Any] = {
        "cohort": cohort_name,
        "normalization_mode": f"{matrix_source}:raw_counts_to_log1p_1e4",
        "diagnosis_col": diagnosis_col,
        "disease_values": sorted(disease_set),
        "control_values": sorted(ctrl_set),
        "cell_type_col": cell_type_col,
        "donor_col": donor_col,
        "min_cells_per_donor": min_cells_per_donor,
        "compartments": comp_summary,
    }

    out_compartments_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_compartments_npz,
        genes=np.array(common_genes),
        compartments=np.array(kept_compartments),
        ms_expr=np.vstack(ms_rows_list).astype(np.float32),
        ctrl_expr=np.vstack(ctrl_rows_list).astype(np.float32),
        metadata_json=np.array(json.dumps(sanitize_json_value(meta_dict))),
    )

    out_donor_counts_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_donor_counts_npz,
        genes=np.array(common_genes),
        compartments=np.array(kept_compartments),
        group_compartments=np.array([k[0] for k in kept_keys]),
        group_states=np.array([k[1] for k in kept_keys]),
        group_donors=np.array([k[2] for k in kept_keys]),
        group_cell_counts=np.array(
            [donor_cell_counts[k] for k in kept_keys], dtype=np.int64
        ),
        group_raw_counts=group_sums.astype(np.float64),
        metadata_json=np.array(json.dumps(sanitize_json_value(meta_dict))),
    )

    if out_disease_signatures_json is not None:
        out_disease_signatures_json.parent.mkdir(parents=True, exist_ok=True)
        out_disease_signatures_json.write_text(
            json.dumps(sanitize_json_value(signatures_payload), indent=2, allow_nan=False),
            encoding="utf-8",
        )

    return meta_dict


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream CELLxGENE .h5ad into compartment and donor count archives."
    )
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument("--diagnosis-col", type=str, default="disease")
    parser.add_argument(
        "--disease-values",
        type=str,
        default="systemic lupus erythematosus",
    )
    parser.add_argument("--control-values", type=str, default="normal")
    parser.add_argument("--cell-type-col", type=str, default="cell_type")
    parser.add_argument(
        "--cell-type",
        action="append",
        dest="cell_types_list",
        default=None,
        help="Repeatable cell-type label in --cell-type-col (handles names with commas).",
    )
    parser.add_argument(
        "--cell-types",
        type=str,
        default=None,
        help="Optional semicolon-separated (or comma-separated) cell-type labels.",
    )
    parser.add_argument("--donor-col", type=str, default="donor_id")
    parser.add_argument("--decoder-dataset", type=str, default="tahoe")
    parser.add_argument("--decoder-dir", type=Path, default=None)
    parser.add_argument("--model-id", type=str, default="google/cellgemma-e4b")
    parser.add_argument("--chunk-size", type=int, default=25000)
    parser.add_argument("--min-cells-per-donor", type=int, default=10)
    parser.add_argument("--cohort-name", type=str, default="gse174188")
    parser.add_argument("--out-compartments-npz", type=Path, required=True)
    parser.add_argument("--out-donor-counts-npz", type=Path, required=True)
    parser.add_argument("--out-disease-signatures-json", type=Path, default=None)
    return parser.parse_args(argv)


def _resolve_cell_types(
    cell_types_list: Sequence[str] | None,
    cell_types_raw: str | None,
) -> list[str]:
    """Resolve cell-type labels from repeatable --cell-type or delimited --cell-types."""
    if cell_types_list:
        cleaned = [str(v).strip() for v in cell_types_list if str(v).strip()]
        if not cleaned:
            raise ValueError("--cell-type values must be non-empty")
        return cleaned
    if cell_types_raw is not None:
        if ";" in cell_types_raw:
            parts = [p.strip() for p in cell_types_raw.split(";") if p.strip()]
            if not parts:
                raise ValueError("--cell-types must be non-empty")
            return parts
        parsed = split_csv_arg(cell_types_raw)
        if not parsed:
            raise ValueError("--cell-types must be non-empty")
        return parsed
    return ["classical monocyte", "CD8-positive, alpha-beta T cell"]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _, mean_deltas = load_decoder(
        args.decoder_dir, args.decoder_dataset, model_id=args.model_id
    )
    disease_vals = split_csv_arg(args.disease_values)
    ctrl_vals = split_csv_arg(args.control_values)
    if not disease_vals or not ctrl_vals:
        raise ValueError("--disease-values and --control-values must be non-empty")
    cell_types = _resolve_cell_types(args.cell_types_list, args.cell_types)
    min_genes = 500 if args.decoder_dir is None else 1

    meta = build_cellxgene_cohort_archives(
        h5ad_path=args.h5ad,
        protein_coding_genes=list(mean_deltas.keys()),
        out_compartments_npz=args.out_compartments_npz,
        out_donor_counts_npz=args.out_donor_counts_npz,
        out_disease_signatures_json=args.out_disease_signatures_json,
        diagnosis_col=args.diagnosis_col,
        disease_values=disease_vals,
        control_values=ctrl_vals,
        cell_type_col=args.cell_type_col,
        allowed_cell_types=cell_types,
        donor_col=args.donor_col,
        chunk_size=args.chunk_size,
        min_cells_per_donor=args.min_cells_per_donor,
        min_matched_genes=min_genes,
        cohort_name=args.cohort_name,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
