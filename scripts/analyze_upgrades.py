#!/usr/bin/env python3
"""Aggregate prompt ablation, cross-decoder, 3-cohort, and LINCS L1000 upgrade results."""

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
from scipy import stats

from cellgemma_bench.inference import sanitize_json_value


def _load_lfc_npz_single_comp(
    npz_path: Path,
    compartment: str,
) -> tuple[list[str], list[str], npt.NDArray[np.float64]]:
    with np.load(npz_path, allow_pickle=False) as archive:
        genes = [str(g) for g in archive["genes"].tolist()]
        drugs = [str(d) for d in archive["drugs"].tolist()]
        key = f"lfc_{compartment.replace('/', '_')}"
        if key not in archive.files:
            raise KeyError(f"Missing {key!r} in {npz_path}")
        mat = np.asarray(archive[key], dtype=np.float64)
    if mat.shape != (len(drugs), len(genes)):
        raise ValueError(f"Unexpected LFC matrix shape {mat.shape} in {npz_path}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"Non-finite LFC values in {npz_path}")
    return genes, drugs, mat


def _cosine_vec(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        raise ValueError("Zero-norm vector encountered in cosine similarity")
    return float(np.dot(a, b) / (na * nb))


def _pearson_vec(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    da = float(np.sum(ac * ac))
    db = float(np.sum(bc * bc))
    if da == 0.0 or db == 0.0:
        raise ValueError("Zero-variance vector encountered in Pearson correlation")
    return float(np.dot(ac, bc) / np.sqrt(da * db))


def _offdiag_mean_cosine(mat: npt.NDArray[np.float64]) -> float:
    n = mat.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 drugs for off-diagonal similarity")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Zero-norm LFC row encountered")
    normed = mat / norms
    sim = normed @ normed.T
    mask = ~np.eye(n, dtype=bool)
    return float(np.mean(sim[mask]))


def _read_comp_summary(summary_csv: Path, compartment: str) -> pd.DataFrame:
    df = pd.read_csv(
        summary_csv,
        dtype={"compartment": str, "drug_name": str, "category": str},
        keep_default_na=False,
    )
    sub = df[df["compartment"] == compartment].copy()
    if sub.empty:
        raise ValueError(f"Compartment {compartment!r} missing from {summary_csv}")
    if sub["drug_name"].duplicated().any():
        raise ValueError(f"Duplicate drug_name entries for {compartment!r} in {summary_csv}")
    return sub.set_index("drug_name", drop=False)


def _auc_and_p_from_summary(
    summary_csv: Path,
    compartment: str,
    score_col: str = "reversal_pearson",
) -> dict[str, Any]:
    sub = _read_comp_summary(summary_csv, compartment)
    sub[score_col] = pd.to_numeric(sub[score_col], errors="raise")
    neg = sub[sub["category"] == "negative_control"]
    act = sub[sub["category"] != "negative_control"]
    if neg.empty or act.empty:
        raise ValueError(
            f"Need both negative_control and active rows in {summary_csv} [{compartment}]"
        )
    u_stat, p_val = stats.mannwhitneyu(
        act[score_col].to_numpy(dtype=np.float64),
        neg[score_col].to_numpy(dtype=np.float64),
        alternative="two-sided",
        nan_policy="raise",
    )
    auc = float(u_stat) / float(len(act) * len(neg))
    ranked = sub.sort_values(score_col, ascending=False).reset_index(drop=True)
    caff = ranked[ranked["drug_name"] == "Caffeine"]
    caff_rank = int(caff.index[0]) + 1 if not caff.empty else None
    caff_score = float(caff[score_col].iloc[0]) if not caff.empty else None
    return {
        "n_total": int(len(sub)),
        "n_active": int(len(act)),
        "n_negative_control": int(len(neg)),
        "auc": auc,
        "mannwhitney_p": float(p_val),
        "caffeine_rank": caff_rank,
        "caffeine_score": caff_score,
        "top_3_drugs": ranked["drug_name"].head(3).tolist(),
    }


def analyze_prompt_ablation(
    full_dir: Path,
    smiles_only_dir: Path,
    swapped_smiles_dir: Path,
    compartment: str = "mono1",
) -> dict[str, Any]:
    """Compare Full vs SMILES-only vs Swapped-SMILES CellGemma runs on aligned drugs/genes."""
    genes_f, drugs_f, mat_f = _load_lfc_npz_single_comp(full_dir / "lfc.npz", compartment)
    genes_s, drugs_s, mat_s = _load_lfc_npz_single_comp(
        smiles_only_dir / "lfc.npz", compartment
    )
    genes_w, drugs_w, mat_w = _load_lfc_npz_single_comp(
        swapped_smiles_dir / "lfc.npz", compartment
    )
    if genes_f != genes_s or genes_f != genes_w:
        raise ValueError("Prompt ablation LFC gene axes must match identically")
    if drugs_f != drugs_s or drugs_f != drugs_w:
        raise ValueError(
            "Prompt ablation drug lists must match identically in order: "
            f"{drugs_f} vs {drugs_s} vs {drugs_w}"
        )

    n_drugs = len(drugs_f)
    per_drug_sim: list[dict[str, Any]] = []
    for i, dname in enumerate(drugs_f):
        donor_idx = (i + 1) % n_drugs
        per_drug_sim.append(
            {
                "drug_name": dname,
                "swapped_smiles_source": drugs_f[donor_idx],
                "cos_full_vs_smiles_only": _cosine_vec(mat_f[i], mat_s[i]),
                "cos_full_vs_swapped_same_name": _cosine_vec(mat_f[i], mat_w[i]),
                "cos_swapped_vs_smiles_donor": _cosine_vec(mat_w[i], mat_f[donor_idx]),
                "pearson_full_vs_smiles_only": _pearson_vec(mat_f[i], mat_s[i]),
                "pearson_full_vs_swapped_same_name": _pearson_vec(mat_f[i], mat_w[i]),
                "pearson_swapped_vs_smiles_donor": _pearson_vec(mat_w[i], mat_f[donor_idx]),
            }
        )

    def _scores_by_drug(csv_path: Path, col: str) -> list[float]:
        sub = _read_comp_summary(csv_path, compartment)
        vals = pd.to_numeric(sub[col], errors="raise")
        return [float(vals.loc[d]) for d in drugs_f]

    raw_f = _scores_by_drug(full_dir / "ms_drug_screen_summary.csv", "reversal_pearson")
    raw_s = _scores_by_drug(
        smiles_only_dir / "ms_drug_screen_summary.csv", "reversal_pearson"
    )
    raw_w = _scores_by_drug(
        swapped_smiles_dir / "ms_drug_screen_summary.csv", "reversal_pearson"
    )

    rho_fs = stats.spearmanr(raw_f, raw_s)
    rho_fw = stats.spearmanr(raw_f, raw_w)

    return {
        "compartment": compartment,
        "n_drugs": n_drugs,
        "n_genes": len(genes_f),
        "condition_metrics": {
            "full": {
                "raw": _auc_and_p_from_summary(
                    full_dir / "ms_drug_screen_summary.csv", compartment, "reversal_pearson"
                ),
                "contrastive": _auc_and_p_from_summary(
                    full_dir / "ms_drug_screen_summary.csv",
                    compartment,
                    "contrastive_reversal_pearson",
                ),
                "offdiag_mean_lfc_cosine": _offdiag_mean_cosine(mat_f),
            },
            "smiles_only": {
                "raw": _auc_and_p_from_summary(
                    smiles_only_dir / "ms_drug_screen_summary.csv",
                    compartment,
                    "reversal_pearson",
                ),
                "contrastive": _auc_and_p_from_summary(
                    smiles_only_dir / "ms_drug_screen_summary.csv",
                    compartment,
                    "contrastive_reversal_pearson",
                ),
                "offdiag_mean_lfc_cosine": _offdiag_mean_cosine(mat_s),
            },
            "swapped_smiles": {
                "raw": _auc_and_p_from_summary(
                    swapped_smiles_dir / "ms_drug_screen_summary.csv",
                    compartment,
                    "reversal_pearson",
                ),
                "contrastive": _auc_and_p_from_summary(
                    swapped_smiles_dir / "ms_drug_screen_summary.csv",
                    compartment,
                    "contrastive_reversal_pearson",
                ),
                "offdiag_mean_lfc_cosine": _offdiag_mean_cosine(mat_w),
            },
        },
        "mean_lfc_cos_full_vs_smiles_only": float(
            np.mean([r["cos_full_vs_smiles_only"] for r in per_drug_sim])
        ),
        "mean_lfc_cos_full_vs_swapped_same_name": float(
            np.mean([r["cos_full_vs_swapped_same_name"] for r in per_drug_sim])
        ),
        "mean_lfc_cos_swapped_vs_smiles_donor": float(
            np.mean([r["cos_swapped_vs_smiles_donor"] for r in per_drug_sim])
        ),
        "spearman_raw_full_vs_smiles_only": {
            "rho": float(rho_fs.statistic),
            "p": float(rho_fs.pvalue),
        },
        "spearman_raw_full_vs_swapped_smiles": {
            "rho": float(rho_fw.statistic),
            "p": float(rho_fw.pvalue),
        },
        "per_drug": per_drug_sim,
    }


def analyze_cross_decoder(
    decoder_dirs: dict[str, Path],
    l1000_results: dict[str, Any] | None = None,
    l1000_sig_key: str = "gse163005:mono1",
    compartment: str = "mono1",
) -> dict[str, Any]:
    """Compare CellGemma decoders (tahoe, l1000, sciplex) and wet-lab LINCS L1000."""
    dec_out: dict[str, Any] = {}
    raw_vectors: dict[str, pd.Series] = {}
    for dec_name, ddir in decoder_dirs.items():
        csv_path = ddir / "ms_drug_screen_summary.csv"
        sub = _read_comp_summary(csv_path, compartment)
        raw_vectors[dec_name] = pd.to_numeric(sub["reversal_pearson"], errors="raise")
        meta = json.loads((ddir / "ms_drug_screen_results.json").read_text(encoding="utf-8"))
        matched_genes = int(meta["cohort_info"]["matched_genes"])
        dec_out[dec_name] = {
            "matched_genes": matched_genes,
            "raw": _auc_and_p_from_summary(csv_path, compartment, "reversal_pearson"),
            "contrastive": _auc_and_p_from_summary(
                csv_path, compartment, "contrastive_reversal_pearson"
            ),
            "per_drug_raw": {
                str(k): float(v) for k, v in raw_vectors[dec_name].to_dict().items()
            },
        }

    pairwise_spearman: dict[str, dict[str, float]] = {}
    dec_names = list(raw_vectors.keys())
    for i in range(len(dec_names)):
        for j in range(i + 1, len(dec_names)):
            a_name, b_name = dec_names[i], dec_names[j]
            common = sorted(set(raw_vectors[a_name].index) & set(raw_vectors[b_name].index))
            if len(common) < 3:
                continue
            rho = stats.spearmanr(
                [float(raw_vectors[a_name][d]) for d in common],
                [float(raw_vectors[b_name][d]) for d in common],
            )
            pairwise_spearman[f"{a_name}_vs_{b_name}"] = {
                "n_drugs": len(common),
                "rho": float(rho.statistic),
                "p": float(rho.pvalue),
            }

    lincs_corr: dict[str, Any] = {}
    if l1000_results is not None:
        signatures = l1000_results["signatures"]
        if l1000_sig_key not in signatures:
            raise KeyError(
                f"Expected signature {l1000_sig_key!r} missing from LINCS L1000 results"
            )
        sig_res = signatures[l1000_sig_key]
        lincs_by_drug = {
            str(r["drug_name"]): float(r["reversal_z_score"]) for r in sig_res["per_drug"]
        }
        for dec_name, s in raw_vectors.items():
            common = sorted(set(s.index) & set(lincs_by_drug.keys()))
            if len(common) >= 3:
                rho = stats.spearmanr(
                    [float(s[d]) for d in common],
                    [lincs_by_drug[d] for d in common],
                )
                lincs_corr[f"{dec_name}_vs_lincs_l1000"] = {
                    "n_drugs": len(common),
                    "rho": float(rho.statistic),
                    "p": float(rho.pvalue),
                }
        # Evaluate LINCS restricted to the shared intersection across all compared decoders
        shared_drugs = set.intersection(*(set(v.index) for v in raw_vectors.values()))
        neg_sub = [
            lincs_by_drug[r["drug_name"]]
            for r in sig_res["per_drug"]
            if r["drug_name"] in shared_drugs and r["category"] == "negative_control"
        ]
        act_sub = [
            lincs_by_drug[r["drug_name"]]
            for r in sig_res["per_drug"]
            if r["drug_name"] in shared_drugs and r["category"] != "negative_control"
        ]
        if act_sub and neg_sub:
            u_sub, p_sub = stats.mannwhitneyu(
                act_sub, neg_sub, alternative="two-sided", nan_policy="raise"
            )
            ranked_sub = sorted(
                (
                    r
                    for r in sig_res["per_drug"]
                    if r["drug_name"] in shared_drugs
                ),
                key=lambda r: float(r["reversal_z_score"]),
                reverse=True,
            )
            dec_out["lincs_l1000_subset"] = {
                "n_active": len(act_sub),
                "n_negative_control": len(neg_sub),
                "auc": float(u_sub) / float(len(act_sub) * len(neg_sub)),
                "mannwhitney_p": float(p_sub),
                "top_drug": str(ranked_sub[0]["drug_name"]),
                "caffeine_rank": next(
                    (
                        i
                        for i, r in enumerate(ranked_sub, start=1)
                        if r["drug_name"] == "Caffeine"
                    ),
                    None,
                ),
            }

    return {
        "compartment": compartment,
        "decoders": dec_out,
        "pairwise_spearman": pairwise_spearman,
        "vs_lincs_l1000_spearman": lincs_corr,
    }


def analyze_cohorts(
    cohort_specs: Sequence[tuple[str, Path, Path, str]],
    l1000_results: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build unified 3-cohort comparison table across MS CSF, MS Brain, and SLE Blood."""
    rows: list[dict[str, Any]] = []
    for cohort_label, summary_csv, boot_json, lincs_prefix in cohort_specs:
        boot = json.loads(boot_json.read_text(encoding="utf-8"))
        for comp, cinfo in sorted(boot["compartments"].items()):
            raw_pt = _auc_and_p_from_summary(summary_csv, comp, "reversal_pearson")
            contr_pt = _auc_and_p_from_summary(
                summary_csv, comp, "contrastive_reversal_pearson"
            )
            lincs_entry = None
            if l1000_results is not None:
                lincs_key = f"{lincs_prefix}:{comp}"
                signatures = l1000_results["signatures"]
                if lincs_key not in signatures:
                    raise KeyError(
                        f"Expected signature {lincs_key!r} missing from LINCS L1000 results"
                    )
                lincs_entry = signatures[lincs_key]

            lincs_spearman = None
            if lincs_entry is not None:
                sub = _read_comp_summary(summary_csv, comp)
                lincs_scores = {
                    str(r["drug_name"]): float(r["reversal_z_score"])
                    for r in lincs_entry["per_drug"]
                }
                common = sorted(set(sub.index) & set(lincs_scores.keys()))
                if len(common) >= 3:
                    rho = stats.spearmanr(
                        [float(sub.loc[d, "contrastive_reversal_pearson"]) for d in common],
                        [lincs_scores[d] for d in common],
                    )
                    lincs_spearman = {
                        "n_drugs": len(common),
                        "rho": float(rho.statistic),
                        "p": float(rho.pvalue),
                    }

            rows.append(
                {
                    "cohort": cohort_label,
                    "compartment": comp,
                    "n_case_donors": int(cinfo["n_ms_patients"]),
                    "n_control_donors": int(cinfo["n_control_patients"]),
                    "case_cells": int(cinfo["ms_cells_total"]),
                    "control_cells": int(cinfo["control_cells_total"]),
                    "raw_auc_point": raw_pt["auc"],
                    "raw_p_point": raw_pt["mannwhitney_p"],
                    "raw_auc_boot": cinfo["raw_auc_boot"],
                    "contrastive_auc_point": contr_pt["auc"],
                    "contrastive_p_point": contr_pt["mannwhitney_p"],
                    "contrastive_auc_boot": cinfo["contrastive_auc_boot"],
                    "caffeine_raw_rank": raw_pt["caffeine_rank"],
                    "caffeine_contr_rank": contr_pt["caffeine_rank"],
                    "caffeine_contr_beat_frac": cinfo["caffeine_beat_anchor_contrastive_frac"],
                    "lincs_l1000_auc": (
                        lincs_entry["mannwhitney_auc"] if lincs_entry is not None else None
                    ),
                    "lincs_l1000_p": (
                        lincs_entry["mannwhitney_p"] if lincs_entry is not None else None
                    ),
                    "lincs_l1000_caffeine_rank": (
                        lincs_entry["caffeine_panel_rank"] if lincs_entry is not None else None
                    ),
                    "cellgemma_contr_vs_lincs_spearman": lincs_spearman,
                }
            )
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze CellGemma benchmark upgrades.")
    parser.add_argument("--upgrades-dir", type=Path, default=Path("outputs/upgrades"))
    parser.add_argument(
        "--gse163005-summary",
        type=Path,
        default=Path("outputs/ablations/contrastive_52/ms_drug_screen_summary.csv"),
    )
    parser.add_argument(
        "--gse163005-boot",
        type=Path,
        default=Path("outputs/ablations/patient_bootstrap.json"),
    )
    parser.add_argument(
        "--l1000-json",
        type=Path,
        default=Path("outputs/upgrades/l1000_comparator_results.json"),
    )
    parser.add_argument(
        "--skip-l1000",
        action="store_true",
        help="Explicitly skip loading --l1000-json when running without LINCS results.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/upgrades/upgrades_summary.json"),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    up = args.upgrades_dir
    if args.skip_l1000:
        l1000_results = None
    else:
        if not args.l1000_json.is_file():
            raise FileNotFoundError(
                f"Expected LINCS L1000 comparator file not found: {args.l1000_json} "
                "(pass --skip-l1000 to run without it)"
            )
        l1000_results = json.loads(args.l1000_json.read_text(encoding="utf-8"))

    prompt_ablation = analyze_prompt_ablation(
        full_dir=up / "ablation_full",
        smiles_only_dir=up / "ablation_smiles_only",
        swapped_smiles_dir=up / "ablation_swapped_smiles",
        compartment="mono1",
    )
    cross_decoder = analyze_cross_decoder(
        decoder_dirs={
            "tahoe": up / "ablation_full",
            "l1000": up / "decoder_l1000",
            "sciplex": up / "decoder_sciplex",
        },
        l1000_results=l1000_results,
        l1000_sig_key="gse163005:mono1",
        compartment="mono1",
    )
    cohorts = analyze_cohorts(
        cohort_specs=[
            ("GSE163005_MS_CSF", args.gse163005_summary, args.gse163005_boot, "gse163005"),
            (
                "GSE179427_MS_Brain",
                up / "gse179427_panelb/ms_drug_screen_summary.csv",
                up / "gse179427_bootstrap.json",
                "gse179427",
            ),
            (
                "GSE174188_SLE_Blood",
                up / "gse174188_panelb/ms_drug_screen_summary.csv",
                up / "gse174188_bootstrap.json",
                "gse174188",
            ),
        ],
        l1000_results=l1000_results,
    )

    payload = {
        "prompt_ablation": prompt_ablation,
        "cross_decoder": cross_decoder,
        "cohorts": cohorts,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(sanitize_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(sanitize_json_value(payload), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
