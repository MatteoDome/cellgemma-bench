#!/usr/bin/env python3
"""Patient-level stratified bootstrap confidence intervals on GSE163005."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from cellgemma_bench.inference import sanitize_json_value
from cellgemma_bench.ms_screen import (
    compute_contrastive_lfc_matrix,
    compute_contrastive_reversal_scores,
)


def _load_patient_group_counts(
    gse_dir: Path,
    genes: Sequence[str],
    allowed_compartments: Sequence[str],
    ms_label: str = "MS",
    control_label: str = "IIH",
) -> tuple[
    list[tuple[str, str, str, int]],
    npt.NDArray[np.float64],
]:
    """Stream GSE163005 MTX counts aggregated per (compartment, diagnosis, patient)."""
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_ms_phase2 import (
        _accumulate_gse163005_mtx,
        _dedup_upper_genes,
        _read_10x_barcodes_and_features,
        _read_gse163005_annotations,
    )

    required = {
        "mtx": gse_dir / "GSE163005_matrix.mtx.gz",
        "features": gse_dir / "GSE163005_features.tsv.gz",
        "barcodes": gse_dir / "GSE163005_barcodes.tsv.gz",
        "dx": gse_dir / "GSE163005_annotation_dx.csv.gz",
        "cluster": gse_dir / "GSE163005_annotation_cluster.csv.gz",
        "patients": gse_dir / "GSE163005_annotation_patients.csv.gz",
    }
    for label, path in required.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing GSE163005 {label} file: {path}")

    barcodes, feature_symbols = _read_10x_barcodes_and_features(
        required["barcodes"], required["features"]
    )

    ordered_genes = _dedup_upper_genes(genes)
    if len(ordered_genes) != len(genes):
        raise ValueError("lfc-npz genes must be unique symbols (case-insensitive)")
    gene_to_col = {g: idx for idx, g in enumerate(ordered_genes)}
    row_to_common_idx = [gene_to_col.get(sym, -1) for sym in feature_symbols]

    dx_by_bc = _read_gse163005_annotations(required["dx"], "dx")
    cluster_by_bc = _read_gse163005_annotations(required["cluster"], "cluster")
    patient_by_bc = _read_gse163005_annotations(required["patients"], "patients")

    allowed_set = set(allowed_compartments)
    group_key_list: list[tuple[str, str, str]] = []
    group_to_idx: dict[tuple[str, str, str], int] = {}
    group_cell_counts: list[int] = []
    col_to_group_idx = [-1] * len(barcodes)

    for c_idx, bc in enumerate(barcodes):
        dx = dx_by_bc.get(bc, "")
        comp = cluster_by_bc.get(bc, "")
        patient = patient_by_bc.get(bc, "")
        if not dx or not comp or not patient or comp not in allowed_set:
            continue
        if dx == ms_label:
            trt = "MS"
        elif dx == control_label:
            trt = "Control"
        else:
            continue
        key = (comp, trt, patient)
        if key not in group_to_idx:
            group_to_idx[key] = len(group_key_list)
            group_key_list.append(key)
            group_cell_counts.append(0)
        g_idx = group_to_idx[key]
        col_to_group_idx[c_idx] = g_idx
        group_cell_counts[g_idx] += 1

    if not group_key_list:
        raise ValueError(f"No matching patient cells found in {gse_dir}")

    group_sums, _ = _accumulate_gse163005_mtx(
        mtx_gz_path=required["mtx"],
        n_features=len(feature_symbols),
        n_barcodes=len(barcodes),
        row_to_common_idx=row_to_common_idx,
        col_to_group_idx=col_to_group_idx,
        n_groups=len(group_key_list),
        n_common_genes=len(ordered_genes),
    )
    meta = [
        (comp, trt, patient, n_cells)
        for (comp, trt, patient), n_cells in zip(group_key_list, group_cell_counts, strict=True)
    ]
    return meta, group_sums.astype(np.float64)


def _normalize_counts_to_log1p(
    raw_sum: npt.NDArray[np.float64], target_sum: float = 1e4
) -> npt.NDArray[np.float32]:
    total = float(np.sum(raw_sum))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Bootstrap resampled count sum must be positive and finite, got {total}")
    return np.log1p(raw_sum * (target_sum / total)).astype(np.float32)


def _fast_pearson_matrix(
    pred_mat: npt.NDArray[np.float64], rev_vec: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Compute Pearson correlation of every row in pred_mat against rev_vec."""
    if not np.all(np.isfinite(pred_mat)) or not np.all(np.isfinite(rev_vec)):
        raise ValueError("pred_mat and rev_vec must be finite")
    rev_c = rev_vec - float(np.mean(rev_vec))
    rev_ss = float(np.sum(rev_c * rev_c))
    if rev_ss == 0.0:
        raise ValueError("Zero-variance bootstrap reversal vector")
    pred_c = pred_mat - np.mean(pred_mat, axis=1, keepdims=True)
    pred_ss = np.sum(pred_c * pred_c, axis=1)
    dots = pred_c @ rev_c
    out = np.full(pred_mat.shape[0], np.nan, dtype=np.float64)
    valid = pred_ss > 0.0
    out[valid] = dots[valid] / np.sqrt(pred_ss[valid] * rev_ss)
    return out


def _load_donor_counts_npz(
    npz_path: Path,
    genes: Sequence[str],
    allowed_compartments: Sequence[str],
) -> tuple[
    list[tuple[str, str, str, int]],
    npt.NDArray[np.float64],
]:
    """Load pre-aggregated per-(compartment, state, donor) raw counts from a .npz archive."""
    required = (
        "genes",
        "group_compartments",
        "group_states",
        "group_donors",
        "group_cell_counts",
        "group_raw_counts",
    )
    with np.load(npz_path, allow_pickle=False) as archive:
        missing = [k for k in required if k not in archive.files]
        if missing:
            raise KeyError(f"Donor counts NPZ {npz_path} missing required keys: {missing}")
        raw_genes = [str(g).strip().upper() for g in archive["genes"].tolist()]
        grp_comps = [str(c).strip() for c in archive["group_compartments"].tolist()]
        grp_states = [str(s).strip() for s in archive["group_states"].tolist()]
        grp_donors = [str(d).strip() for d in archive["group_donors"].tolist()]
        grp_cells = [int(n) for n in archive["group_cell_counts"].tolist()]
        raw_counts = np.asarray(archive["group_raw_counts"], dtype=np.float64)

    n_groups = len(grp_comps)
    if not (
        len(grp_states) == n_groups
        and len(grp_donors) == n_groups
        and len(grp_cells) == n_groups
        and raw_counts.shape == (n_groups, len(raw_genes))
    ):
        raise ValueError(
            f"Shape mismatch in {npz_path}: groups={n_groups}, counts={raw_counts.shape}"
        )
    if not np.all(np.isfinite(raw_counts)) or np.any(raw_counts < 0.0):
        raise ValueError(f"Donor counts in {npz_path} must be finite and non-negative")

    gene_to_col = {g: idx for idx, g in enumerate(raw_genes)}
    ordered_genes = [str(g).strip().upper() for g in genes]
    missing_genes = [g for g in ordered_genes if g not in gene_to_col]
    if missing_genes:
        raise KeyError(
            f"Genes in lfc_npz missing from {npz_path}: {missing_genes[:5]}"
        )
    col_idx = np.array([gene_to_col[g] for g in ordered_genes], dtype=np.int64)

    allowed_set = set(allowed_compartments)
    meta: list[tuple[str, str, str, int]] = []
    keep_rows: list[int] = []
    for row_idx, (comp, state, donor, n_cells) in enumerate(
        zip(grp_comps, grp_states, grp_donors, grp_cells, strict=True)
    ):
        if comp not in allowed_set:
            continue
        if state in ("MS", "Disease"):
            canonical_state = "MS"
        elif state == "Control":
            canonical_state = "Control"
        else:
            raise ValueError(
                f"Unexpected state {state!r} in {npz_path}; expected MS, Disease, or Control"
            )
        meta.append((comp, canonical_state, donor, n_cells))
        keep_rows.append(row_idx)

    if not meta:
        raise ValueError(
            f"No rows matched compartments {sorted(allowed_set)} in {npz_path}"
        )
    filtered_counts = raw_counts[np.array(keep_rows, dtype=np.int64)][:, col_idx]
    return meta, filtered_counts.astype(np.float64)


def _load_gse179427_sample_counts(
    counts_csv_gz: Path,
    series_matrix_gz: Path,
    hgnc_tsv: Path,
    genes: Sequence[str],
    allowed_compartments: Sequence[str],
) -> tuple[
    list[tuple[str, str, str, int]],
    npt.NDArray[np.float64],
]:
    """Load GSE179427 sample-level counts structured for stratified bootstrap."""
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from run_ms_phase2 import COHORT2_COMPARTMENTS, _read_gse179427_counts

    ordered_genes = [str(g).strip().upper() for g in genes]
    sample_cols, sample_groups, matched_genes, counts_mat, _ = _read_gse179427_counts(
        counts_csv_gz=counts_csv_gz,
        series_matrix_gz=series_matrix_gz,
        hgnc_tsv=hgnc_tsv,
        protein_coding_genes=ordered_genes,
    )
    matched_to_idx = {g: idx for idx, g in enumerate(matched_genes)}
    missing_genes = [g for g in ordered_genes if g not in matched_to_idx]
    if missing_genes:
        raise KeyError(
            f"Genes in lfc_npz missing from GSE179427 counts: {missing_genes[:5]}"
        )
    col_idx = np.array([matched_to_idx[g] for g in ordered_genes], dtype=np.int64)
    aligned_counts = counts_mat[:, col_idx].astype(np.float64)

    allowed_set = set(allowed_compartments)
    valid_comps = set(COHORT2_COMPARTMENTS.values())
    unknown = allowed_set - valid_comps
    if unknown:
        raise ValueError(
            f"Unknown GSE179427 compartments {sorted(unknown)}; "
            f"available: {sorted(valid_comps)}"
        )

    meta: list[tuple[str, str, str, int]] = []
    rows_out: list[npt.NDArray[np.float64]] = []
    for grp_name, comp_name in COHORT2_COMPARTMENTS.items():
        if comp_name not in allowed_set:
            continue
        for s_idx, (sample_id, grp) in enumerate(
            zip(sample_cols, sample_groups, strict=True)
        ):
            if grp == grp_name:
                meta.append((comp_name, "MS", sample_id, 1))
                rows_out.append(aligned_counts[s_idx])
            elif grp == "Control":
                meta.append((comp_name, "Control", sample_id, 1))
                rows_out.append(aligned_counts[s_idx])

    if not meta:
        raise ValueError("No matching GSE179427 samples found for requested compartments")
    return meta, np.vstack(rows_out).astype(np.float64)


def run_stratified_donor_bootstrap(
    meta: Sequence[tuple[str, str, str, int]],
    group_sums: npt.NDArray[np.float64],
    lfc_npz: Path,
    summary_csv: Path,
    output_json: Path,
    n_boot: int = 1000,
    seed: int = 0,
    cohort_label: str | None = None,
) -> dict[str, Any]:
    """Run stratified Disease/MS vs Control donor bootstrap from pre-grouped counts."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if group_sums.ndim != 2 or len(meta) != group_sums.shape[0]:
        raise ValueError(
            f"meta length ({len(meta)}) must match group_sums rows ({group_sums.shape})"
        )

    summary_df = pd.read_csv(
        summary_csv,
        dtype={"compartment": str, "drug_name": str, "category": str},
        keep_default_na=False,
    )
    cat_by_drug: dict[str, str] = {}
    for dname, cat in zip(
        summary_df["drug_name"].tolist(), summary_df["category"].tolist(), strict=True
    ):
        prev_cat = cat_by_drug.get(dname)
        if prev_cat is not None and prev_cat != cat:
            raise ValueError(
                f"Inconsistent category for {dname!r} in {summary_csv}: {prev_cat!r} vs {cat!r}"
            )
        cat_by_drug[dname] = cat

    with np.load(lfc_npz, allow_pickle=False) as archive:
        genes = [str(g) for g in archive["genes"].tolist()]
        drugs = [str(d) for d in archive["drugs"].tolist()]
        compartments = [str(c) for c in archive["compartments"].tolist()]
        lfc_by_comp = {
            comp: np.asarray(archive[f"lfc_{comp.replace('/', '_')}"], dtype=np.float64)
            for comp in compartments
        }

    if group_sums.shape[1] != len(genes):
        raise ValueError(
            f"group_sums gene width ({group_sums.shape[1]}) != lfc_npz genes ({len(genes)})"
        )

    neg_idx = [i for i, d in enumerate(drugs) if cat_by_drug[d] == "negative_control"]
    act_idx = [i for i, d in enumerate(drugs) if cat_by_drug[d] != "negative_control"]
    if len(neg_idx) < 2 or not act_idx:
        raise ValueError("Need >= 2 negative controls and >= 1 non-control drug for bootstrap")

    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {
        "n_boot": n_boot,
        "seed": seed,
        "compartments": {},
    }
    if cohort_label is not None:
        report["cohort"] = cohort_label

    for comp in compartments:
        lfc_mat = lfc_by_comp[comp]
        if lfc_mat.shape != (len(drugs), len(genes)):
            raise ValueError(f"Unexpected LFC shape for {comp}: {lfc_mat.shape}")

        # Build contrastive LFC matrix (LOO for negative controls, full centroid for active drugs)
        contrastive_mat = compute_contrastive_lfc_matrix(lfc_mat, neg_idx)

        ms_rows = [i for i, (c, trt, _, _) in enumerate(meta) if c == comp and trt == "MS"]
        ctrl_rows = [
            i for i, (c, trt, _, _) in enumerate(meta) if c == comp and trt == "Control"
        ]
        if len(ms_rows) < 2 or len(ctrl_rows) < 2:
            raise ValueError(
                f"Compartment {comp!r} needs >= 2 MS and >= 2 Control patients, "
                f"got {len(ms_rows)} and {len(ctrl_rows)}"
            )

        ms_patient_counts = [meta[i][3] for i in ms_rows]
        ctrl_patient_counts = [meta[i][3] for i in ctrl_rows]
        ms_patient_sums = group_sums[ms_rows]
        ctrl_patient_sums = group_sums[ctrl_rows]

        # Full-sample donor pseudobulk reference check
        full_ms_expr = _normalize_counts_to_log1p(np.sum(ms_patient_sums, axis=0))
        full_ctrl_expr = _normalize_counts_to_log1p(np.sum(ctrl_patient_sums, axis=0))
        full_rev = (full_ctrl_expr - full_ms_expr).astype(np.float64)

        full_raw_r = _fast_pearson_matrix(lfc_mat, full_rev)
        contrastive_scores = compute_contrastive_reversal_scores(
            pred_lfcs_by_drug={d: lfc_mat[i].astype(np.float32) for i, d in enumerate(drugs)},
            reversal_vec=full_rev.astype(np.float32),
            genes=genes,
            negative_control_names=[drugs[i] for i in neg_idx],
        )

        raw_boot = np.empty((n_boot, len(drugs)), dtype=np.float64)
        cont_boot = np.empty((n_boot, len(drugs)), dtype=np.float64)
        raw_p_boot = np.empty(n_boot, dtype=np.float64)
        cont_p_boot = np.empty(n_boot, dtype=np.float64)
        raw_auc_boot = np.empty(n_boot, dtype=np.float64)
        cont_auc_boot = np.empty(n_boot, dtype=np.float64)

        n_ms = len(ms_rows)
        n_ctrl = len(ctrl_rows)
        n_pairs = float(len(act_idx) * len(neg_idx))
        for b in range(n_boot):
            ms_pick = rng.integers(0, n_ms, size=n_ms)
            ctrl_pick = rng.integers(0, n_ctrl, size=n_ctrl)
            ms_expr_b = _normalize_counts_to_log1p(np.sum(ms_patient_sums[ms_pick], axis=0))
            ctrl_expr_b = _normalize_counts_to_log1p(np.sum(ctrl_patient_sums[ctrl_pick], axis=0))
            rev_b = (ctrl_expr_b - ms_expr_b).astype(np.float64)

            rr = _fast_pearson_matrix(lfc_mat, rev_b)
            cr = _fast_pearson_matrix(contrastive_mat, rev_b)
            raw_boot[b] = rr
            cont_boot[b] = cr

            if not np.all(np.isfinite(rr)):
                raise ValueError("Non-finite raw bootstrap correlations encountered")
            u_raw = stats.mannwhitneyu(
                rr[act_idx], rr[neg_idx], alternative="two-sided", nan_policy="raise"
            )
            raw_p_boot[b] = float(u_raw.pvalue)
            raw_auc_boot[b] = float(u_raw.statistic) / n_pairs

            cont_finite = np.isfinite(cr)
            if not np.any(cont_finite):
                # Uniformly zero-contrast inputs (e.g. identical synthetic smoke LFCs)
                cont_p_boot[b] = float("nan")
                cont_auc_boot[b] = float("nan")
            elif not np.all(cont_finite):
                raise ValueError("Partial NaN values encountered in contrastive bootstrap scores")
            else:
                u_cont = stats.mannwhitneyu(
                    cr[act_idx], cr[neg_idx], alternative="two-sided", nan_policy="raise"
                )
                cont_p_boot[b] = float(u_cont.pvalue)
                cont_auc_boot[b] = float(u_cont.statistic) / n_pairs

        def _ci(arr: npt.NDArray[np.float64]) -> dict[str, float | None]:
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                return {"median": None, "ci95_low": None, "ci95_high": None}
            return {
                "median": float(np.median(finite)),
                "ci95_low": float(np.percentile(finite, 2.5)),
                "ci95_high": float(np.percentile(finite, 97.5)),
            }

        per_drug: dict[str, dict[str, Any]] = {}
        for i, drug_name in enumerate(drugs):
            c_val = contrastive_scores[drug_name]["contrastive_reversal_pearson"]
            per_drug[drug_name] = {
                "category": cat_by_drug[drug_name],
                "raw_r": float(full_raw_r[i]),
                "raw_r_boot": _ci(raw_boot[:, i]),
                "contrastive_r": float(c_val) if c_val is not None else None,
                "contrastive_r_boot": _ci(cont_boot[:, i]),
            }

        def _pairwise_beat_frac(
            mat: npt.NDArray[np.float64], idx_a: int, idx_b: int
        ) -> float | None:
            col_a = mat[:, idx_a]
            col_b = mat[:, idx_b]
            valid = np.isfinite(col_a) & np.isfinite(col_b)
            if not np.any(valid):
                return None
            return float(np.mean(col_a[valid] > col_b[valid]))

        caffeine_idx = drugs.index("Caffeine") if "Caffeine" in drugs else None
        caffeine_raw_vs_anchors: dict[str, float | None] = {}
        caffeine_contr_vs_anchors: dict[str, float | None] = {}
        if caffeine_idx is not None:
            for anc_name in ("Monomethyl fumarate", "Minocycline", "Metformin", "Sirolimus"):
                if anc_name in drugs:
                    anc_i = drugs.index(anc_name)
                    key = f"p_caffeine_gt_{anc_name}"
                    caffeine_raw_vs_anchors[key] = _pairwise_beat_frac(
                        raw_boot, caffeine_idx, anc_i
                    )
                    caffeine_contr_vs_anchors[key] = _pairwise_beat_frac(
                        cont_boot, caffeine_idx, anc_i
                    )

        report["compartments"][comp] = {
            "n_ms_patients": n_ms,
            "n_control_patients": n_ctrl,
            "ms_cells_total": int(sum(ms_patient_counts)),
            "control_cells_total": int(sum(ctrl_patient_counts)),
            "ms_cells_per_patient_min_med_max": [
                int(min(ms_patient_counts)),
                float(np.median(ms_patient_counts)),
                int(max(ms_patient_counts)),
            ],
            "control_cells_per_patient_min_med_max": [
                int(min(ctrl_patient_counts)),
                float(np.median(ctrl_patient_counts)),
                int(max(ctrl_patient_counts)),
            ],
            "raw_mannwhitney_p_boot": _ci(raw_p_boot),
            "raw_auc_boot": _ci(raw_auc_boot),
            "contrastive_mannwhitney_p_boot": _ci(cont_p_boot),
            "contrastive_auc_boot": _ci(cont_auc_boot),
            "caffeine_beat_anchor_raw_frac": caffeine_raw_vs_anchors,
            "caffeine_beat_anchor_contrastive_frac": caffeine_contr_vs_anchors,
            "per_drug": per_drug,
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(sanitize_json_value(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return report


def run_patient_bootstrap(
    gse_dir: Path,
    lfc_npz: Path,
    summary_csv: Path,
    output_json: Path,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run stratified MS vs IIH donor bootstrap over GSE163005 compartments."""
    with np.load(lfc_npz, allow_pickle=False) as archive:
        genes = [str(g) for g in archive["genes"].tolist()]
        compartments = [str(c) for c in archive["compartments"].tolist()]
    meta, group_sums = _load_patient_group_counts(
        gse_dir=gse_dir,
        genes=genes,
        allowed_compartments=compartments,
    )
    return run_stratified_donor_bootstrap(
        meta=meta,
        group_sums=group_sums,
        lfc_npz=lfc_npz,
        summary_csv=summary_csv,
        output_json=output_json,
        n_boot=n_boot,
        seed=seed,
        cohort_label="gse163005",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Donor/sample-level stratified bootstrap across MS and SLE cohorts."
    )
    parser.add_argument("--gse163005-dir", type=Path, default=None)
    parser.add_argument("--donor-counts-npz", type=Path, default=None)
    parser.add_argument("--gse179427-counts", type=Path, default=None)
    parser.add_argument("--gse179427-matrix", type=Path, default=None)
    parser.add_argument("--hgnc-tsv", type=Path, default=None)
    parser.add_argument("--lfc-npz", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def _format_ci(ci: Mapping[str, float | None]) -> str:
    """Format a summary interval dict safely, rendering missing bounds as nan."""
    med = ci["median"]
    lo = ci["ci95_low"]
    hi = ci["ci95_high"]
    med_s = f"{med:.3f}" if med is not None else "nan"
    lo_s = f"{lo:.3f}" if lo is not None else "nan"
    hi_s = f"{hi:.3f}" if hi is not None else "nan"
    return f"{med_s} [{lo_s}, {hi_s}]"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gse179_args = (args.gse179427_counts, args.gse179427_matrix, args.hgnc_tsv)
    has_any_179 = any(p is not None for p in gse179_args)
    has_all_179 = all(p is not None for p in gse179_args)
    if has_any_179 and not has_all_179:
        raise ValueError(
            "--gse179427-counts, --gse179427-matrix, and --hgnc-tsv must be provided together"
        )
    n_sources = (
        int(args.gse163005_dir is not None)
        + int(args.donor_counts_npz is not None)
        + int(has_any_179)
    )
    if n_sources != 1:
        raise ValueError(
            "Specify exactly one input source among --gse163005-dir, "
            "--donor-counts-npz, or --gse179427-* flags"
        )

    if args.gse163005_dir is not None:
        report = run_patient_bootstrap(
            gse_dir=args.gse163005_dir,
            lfc_npz=args.lfc_npz,
            summary_csv=args.summary_csv,
            output_json=args.output_json,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    else:
        with np.load(args.lfc_npz, allow_pickle=False) as archive:
            genes = [str(g) for g in archive["genes"].tolist()]
            compartments = [str(c) for c in archive["compartments"].tolist()]
        if args.donor_counts_npz is not None:
            meta, group_sums = _load_donor_counts_npz(
                npz_path=args.donor_counts_npz,
                genes=genes,
                allowed_compartments=compartments,
            )
            label = args.donor_counts_npz.stem
        else:
            assert args.gse179427_counts is not None
            assert args.gse179427_matrix is not None
            assert args.hgnc_tsv is not None
            meta, group_sums = _load_gse179427_sample_counts(
                counts_csv_gz=args.gse179427_counts,
                series_matrix_gz=args.gse179427_matrix,
                hgnc_tsv=args.hgnc_tsv,
                genes=genes,
                allowed_compartments=compartments,
            )
            label = "gse179427"
        report = run_stratified_donor_bootstrap(
            meta=meta,
            group_sums=group_sums,
            lfc_npz=args.lfc_npz,
            summary_csv=args.summary_csv,
            output_json=args.output_json,
            n_boot=args.n_boot,
            seed=args.seed,
            cohort_label=label,
        )

    for comp, info in report["compartments"].items():
        print(
            f"[{comp}] Case={info['n_ms_patients']} (cells={info['ms_cells_total']}), "
            f"Control={info['n_control_patients']} (cells={info['control_cells_total']}), "
            f"raw AUC={_format_ci(info['raw_auc_boot'])}, "
            f"contrastive AUC={_format_ci(info['contrastive_auc_boot'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
