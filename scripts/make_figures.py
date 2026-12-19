#!/usr/bin/env python3
"""Generate publication-grade diagnostic figures (PNG + PDF) from saved CellGemma outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Okabe-Ito colorblind-safe palette
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_GREY = "#6B7280"
COL_DARK = "#1F2937"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected JSON file not found: {path}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Expected CSV file not found: {path}")
    return pd.read_csv(path)


def _cat_color(cat: str) -> str:
    if cat == "negative_control":
        return COL_ORANGE
    if cat == "approved_ms":
        return COL_GREEN
    if cat in {"neuroimmune_repurposing", "neuroprotection_repurposing"}:
        return COL_BLUE
    return COL_PURPLE


def make_fig1_phase1_cytokines(outputs_dir: Path, figures_dir: Path) -> tuple[Path, Path]:
    """Plot Phase 1 GSE327907 CellGemma vs baselines across 7 cytokines and 25 conditions."""
    pilot_df = pd.DataFrame(_load_json(outputs_dir / "pilot_v5" / "benchmark_results.json")["rows"])
    panel_df = pd.DataFrame(
        _load_json(outputs_dir / "ms_panel_v6" / "benchmark_results.json")["rows"]
    )
    pilot_df["cohort"] = "pilot_v5"
    panel_df["cohort"] = "ms_panel_v6"
    pilot_df["condition"] = pilot_df["treatment"] + "\n(pilot)"
    panel_df["condition"] = panel_df["treatment"] + "\n(MS panel)"
    combined = pd.concat([pilot_df, panel_df], ignore_index=True)

    n_pilot = int((pilot_df["model"] == "cellgemma").sum())
    n_panel = int((panel_df["model"] == "cellgemma").sum())
    n_total = n_pilot + n_panel

    cond_order = [
        "IFNa\n(pilot)",
        "IL2\n(pilot)",
        "TNFa\n(pilot)",
        "IFNa\n(MS panel)",
        "IL1B\n(MS panel)",
        "IL10\n(MS panel)",
        "TGFb1\n(MS panel)",
    ]
    models = [
        ("cellgemma", "CellGemma-e4b", COL_BLUE),
        ("ridge_linear", "Ridge Linear", COL_ORANGE),
        ("mean_shift", "Mean Shift", COL_GREY),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.8),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )

    x = np.arange(len(cond_order))
    width = 0.25
    for idx, (m_key, m_label, color) in enumerate(models):
        means = []
        sems = []
        for cond in cond_order:
            vals = combined[(combined["condition"] == cond) & (combined["model"] == m_key)][
                "pearson_delta"
            ].to_numpy(dtype=float)
            means.append(float(np.mean(vals)))
            sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        offset = (idx - 1) * width
        bars = ax1.bar(
            x + offset,
            means,
            width=width,
            yerr=sems,
            capsize=2.5,
            label=m_label,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            error_kw={"elinewidth": 0.9, "ecolor": COL_DARK},
        )
        if m_key == "cellgemma":
            for b, v, s in zip(bars, means, sems, strict=True):
                y_txt = (v + s + 0.012) if v >= 0 else (v - s - 0.015)
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    y_txt,
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.3,
                    fontweight="bold",
                    color=COL_BLUE,
                )

    ax1.axhline(0.0, color="#4B5563", linewidth=0.8, linestyle="--")
    ax1.axvline(2.5, color="#9CA3AF", linewidth=0.9, linestyle=":")
    ax1.text(1.0, 0.56, f"Pilot (n={n_pilot})", ha="center", fontsize=8.5, color="#374151")
    ax1.text(4.5, 0.56, f"MS Panel (n={n_panel})", ha="center", fontsize=8.5, color="#374151")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_order)
    ax1.set_ylim(-0.36, 0.61)
    ax1.set_ylabel("Mean Pearson r (predicted vs. true delta)")
    ax1.set_title(f"A. PBMC Cytokine Benchmarks (GSE327907, n={n_total})")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, loc="lower left", ncol=3)

    piv = (
        combined.pivot_table(
            index=["cohort", "cell_type", "treatment"],
            columns="model",
            values="pearson_delta",
            aggfunc="mean",
        )
        .reset_index()
    )
    piv["gap_vs_ridge"] = piv["cellgemma"] - piv["ridge_linear"]
    piv["label"] = (
        piv["cohort"].map({"pilot_v5": "P", "ms_panel_v6": "M"})
        + " | "
        + piv["cell_type"]
        + " | "
        + piv["treatment"]
    )
    piv = piv.sort_values("gap_vs_ridge", ascending=True).reset_index(drop=True)

    y_pos = np.arange(len(piv))
    bar_cols = [COL_BLUE if g >= 0 else COL_ORANGE for g in piv["gap_vs_ridge"]]
    ax2.barh(y_pos, piv["gap_vs_ridge"], color=bar_cols, height=0.72, alpha=0.9)
    ax2.axvline(0.0, color="#111827", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(piv["label"], fontsize=7.5)
    ax2.set_xlim(-0.68, 0.52)
    ax2.set_xlabel("CellGemma - Ridge Linear (Pearson delta gap)")
    n_wins = int((piv["gap_vs_ridge"] > 0).sum())
    ax2.set_title(f"B. Per-Condition Gap vs. Ridge ({n_wins}/{len(piv)} Wins)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(
        handles=[
            Patch(facecolor=COL_BLUE, label="CellGemma > Ridge"),
            Patch(facecolor=COL_ORANGE, label="Ridge > CellGemma"),
        ],
        frameon=False,
        loc="lower right",
        fontsize=8,
    )

    return _save_fig(fig, figures_dir, "fig1_phase1_cytokines")


def make_fig2_raw_vs_contrastive(outputs_dir: Path, figures_dir: Path) -> tuple[Path, Path]:
    """Plot 4-seed LFC-averaged raw vs LOO contrastive scores and donor-bootstrap 95% CIs."""
    boot1 = _load_json(outputs_dir / "ablations" / "patient_bootstrap.json")
    boot4 = _load_json(outputs_dir / "ablations" / "patient_bootstrap_4seed.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 7.1), constrained_layout=True)

    for ax, (panel_lbl, comp) in zip(
        axes, (("A", "mono1"), ("B", "CD8")), strict=True
    ):
        c4 = boot4["compartments"][comp]
        c1 = boot1["compartments"][comp]
        per_drug: dict[str, Any] = c4["per_drug"]

        rows = [
            {
                "drug_name": dname,
                "category": str(info["category"]),
                "raw_r": float(info["raw_r"]),
                "contr_r": float(info["contrastive_r"]),
                "ci_lo": float(info["contrastive_r_boot"]["ci95_low"]),
                "ci_hi": float(info["contrastive_r_boot"]["ci95_high"]),
            }
            for dname, info in per_drug.items()
        ]
        sub = pd.DataFrame(rows).sort_values("contr_r", ascending=True).reset_index(drop=True)

        y = np.arange(len(sub))
        for i, row in sub.iterrows():
            cat = str(row["category"])
            col = _cat_color(cat)
            raw_v = float(row["raw_r"])
            contr_v = float(row["contr_r"])
            ci_lo = float(row["ci_lo"])
            ci_hi = float(row["ci_hi"])

            ax.plot([raw_v, contr_v], [i, i], color="#D1D5DB", linewidth=1.6, zorder=1)
            ax.plot([ci_lo, ci_hi], [i, i], color=col, linewidth=1.3, alpha=0.5, zorder=2)
            ax.scatter(
                raw_v,
                i,
                marker="o",
                s=34,
                facecolors="white",
                edgecolors=col,
                linewidths=1.3,
                zorder=3,
            )
            ax.scatter(
                contr_v,
                i,
                marker="s" if cat == "negative_control" else "D",
                s=40,
                color=col,
                zorder=4,
            )

        ax.axvline(0.0, color="#374151", linewidth=0.9, linestyle="--")
        ax.set_yticks(y)
        labels = [
            f"{r['drug_name']} [NC]" if r["category"] == "negative_control" else str(r["drug_name"])
            for _, r in sub.iterrows()
        ]
        ax.set_yticklabels(labels, fontsize=8.0)
        for tick_label, (_, r) in zip(ax.get_yticklabels(), sub.iterrows(), strict=True):
            if r["category"] == "negative_control":
                tick_label.set_color(COL_ORANGE)
                tick_label.set_fontweight("bold")
            elif r["category"] == "approved_ms":
                tick_label.set_color(COL_GREEN)
                tick_label.set_fontweight("bold")

        auc1_c = c1["contrastive_auc_boot"]
        auc4_r = c4["raw_auc_boot"]
        auc4_c = c4["contrastive_auc_boot"]
        c1_ci = f"[{auc1_c['ci95_low']:.3f}, {auc1_c['ci95_high']:.3f}]"
        r4_ci = f"[{auc4_r['ci95_low']:.3f}, {auc4_r['ci95_high']:.3f}]"
        c4_ci = f"[{auc4_c['ci95_low']:.3f}, {auc4_c['ci95_high']:.3f}]"
        ax.text(
            0.02,
            0.015,
            (
                f"Donor-boot AUC ({c4['n_ms_patients']}p MS vs. {c4['n_control_patients']}p IIH):\n"
                f"  Stage 5 (1-seed) contr: {auc1_c['median']:.3f} {c1_ci}\n"
                f"  4-Seed LFC raw: {auc4_r['median']:.3f} {r4_ci}\n"
                f"  4-Seed LFC contr: {auc4_c['median']:.3f} {c4_ci}"
            ),
            transform=ax.transAxes,
            fontsize=7.7,
            va="bottom",
            ha="left",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
        )
        ax.set_xlim(-0.27, 0.24)
        ax.set_ylim(-4.3, len(sub) - 0.3)
        ax.set_xlabel("4-Seed LFC Reversal Pearson r (95% donor CI on contrastive)")
        ax.set_title(
            f"{panel_lbl}. GSE163005 {comp} "
            f"({c4['ms_cells_total']:,} MS vs. {c4['control_cells_total']:,} IIH; "
            f"{c4['n_ms_patients']}p vs. {c4['n_control_patients']}p)"
        )
        ax.grid(axis="x", alpha=0.25)

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markeredgecolor=COL_DARK,
                markerfacecolor="white",
                markersize=6.5,
                label="4-seed raw Pearson",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor=COL_DARK,
                markersize=6.5,
                label="4-seed contrastive (test)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=COL_ORANGE,
                markersize=6.5,
                label="4-seed contrastive (neg ctrl)",
            ),
            Patch(facecolor=COL_GREEN, label="Approved MS (MMF)"),
            Patch(facecolor=COL_BLUE, label="Repurposing / neuroprotection"),
            Patch(facecolor=COL_PURPLE, label="Frontier MS / BTK / JAK / mTOR"),
        ],
        frameon=False,
        loc="outside lower center",
        ncol=3,
        fontsize=8.2,
    )

    return _save_fig(fig, figures_dir, "fig2_gse163005_raw_vs_contrastive")


def _load_core_and_full_runs(
    outputs_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, pd.DataFrame],
]:
    c52 = _load_csv(outputs_dir / "ablations" / "contrastive_52" / "ms_drug_screen_summary.csv")
    greedy_4bit = _load_csv(
        outputs_dir / "ablations" / "greedy_4bit" / "ms_drug_screen_summary.csv"
    ).set_index("drug_name")
    greedy_fp32 = _load_csv(
        outputs_dir / "ablations" / "greedy_fp32" / "ms_drug_screen_summary.csv"
    ).set_index("drug_name")
    full_seeds = {
        "Stage 5": c52,
        "Seed 101": _load_csv(
            outputs_dir / "ablations" / "seed_101_full" / "ms_drug_screen_summary.csv"
        ),
        "Seed 202": _load_csv(
            outputs_dir / "ablations" / "seed_202_full" / "ms_drug_screen_summary.csv"
        ),
        "Seed 303": _load_csv(
            outputs_dir / "ablations" / "seed_303_full" / "ms_drug_screen_summary.csv"
        ),
    }
    return c52, greedy_4bit, greedy_fp32, full_seeds


def _spearman_matrix(
    runs: dict[str, pd.DataFrame], compartment: str, metric: str = "reversal_pearson"
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], float]:
    ref_drugs = sorted(
        runs["Stage 5"][runs["Stage 5"]["compartment"] == compartment]["drug_name"].tolist()
    )
    tbl = pd.DataFrame(
        {
            k: df[df["compartment"] == compartment].set_index("drug_name").reindex(ref_drugs)[
                metric
            ]
            for k, df in runs.items()
        }
    )
    names = list(runs.keys())
    mat = np.zeros((len(names), len(names)), dtype=float)
    off_diag: list[float] = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rho = float(stats.spearmanr(tbl[a], tbl[b]).statistic)
            mat[i, j] = rho
            if i < j:
                off_diag.append(rho)
    return mat, float(np.mean(off_diag))


def make_fig3_decoding_and_seeds(outputs_dir: Path, figures_dir: Path) -> tuple[Path, Path]:
    """Plot Gap 1 (unquantized FP32 vs 4-bit greedy) and Gap 2 (26-drug 4-seed correlations)."""
    _, g4, g32, full_seeds = _load_core_and_full_runs(outputs_dir)
    core_drugs = list(g4.index)

    cmp_df = pd.DataFrame(
        {
            "fp32": g32.reindex(core_drugs)["reversal_pearson"],
            "fourbit": g4.reindex(core_drugs)["reversal_pearson"],
            "cat": g4.reindex(core_drugs)["category"],
        }
    ).sort_values("fp32", ascending=True)

    nc_mask = cmp_df["cat"] == "negative_control"
    u_fp32 = stats.mannwhitneyu(
        cmp_df.loc[~nc_mask, "fp32"], cmp_df.loc[nc_mask, "fp32"], alternative="two-sided"
    )
    u_4b = stats.mannwhitneyu(
        cmp_df.loc[~nc_mask, "fourbit"], cmp_df.loc[nc_mask, "fourbit"], alternative="two-sided"
    )
    n_pairs_11 = float((~nc_mask).sum() * nc_mask.sum())
    auc_fp32 = float(u_fp32.statistic) / n_pairs_11
    auc_4b = float(u_4b.statistic) / n_pairs_11
    rho_prec = float(stats.spearmanr(cmp_df["fp32"], cmp_df["fourbit"]).statistic)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(15.4, 5.0),
        gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]},
        constrained_layout=True,
    )

    y = np.arange(len(cmp_df))
    for i, (_drug, row) in enumerate(cmp_df.iterrows()):
        is_nc = row["cat"] == "negative_control"
        col = COL_ORANGE if is_nc else COL_BLUE
        v32 = float(row["fp32"])
        v4 = float(row["fourbit"])
        ax1.plot([v4, v32], [i, i], color="#D1D5DB", linewidth=1.8, zorder=1)
        ax1.scatter(
            v4,
            i,
            marker="o",
            s=44,
            facecolors="white",
            edgecolors=col,
            linewidths=1.5,
            zorder=3,
        )
        ax1.scatter(
            v32,
            i,
            marker="s" if is_nc else "D",
            s=46,
            color=col,
            zorder=4,
        )

    ax1.axvline(0.0, color="#4B5563", linewidth=0.8, linestyle="--")
    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [
            f"{d} [NC]" if cmp_df.loc[d, "cat"] == "negative_control" else str(d)
            for d in cmp_df.index
        ],
        fontsize=8.4,
    )
    for tick_label, drug in zip(ax1.get_yticklabels(), cmp_df.index, strict=True):
        if cmp_df.loc[drug, "cat"] == "negative_control":
            tick_label.set_color(COL_ORANGE)
            tick_label.set_fontweight("bold")
    ax1.set_xlim(-0.07, 0.19)
    ax1.set_ylim(-2.6, len(cmp_df) - 0.3)
    ax1.set_xlabel("Raw Reversal Pearson r (mono1 greedy T=0.0)")
    ax1.set_title("A. Unquantized FP32 vs. 4-bit NF4 (n=11)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.text(
        0.02,
        0.02,
        (
            f"FP32 AUC={auc_fp32:.3f} (Caffeine #1)\n"
            f"4-bit AUC={auc_4b:.3f} (Acetaminophen #1)\n"
            f"FP32 vs. 4-bit rho={rho_prec:.2f}"
        ),
        transform=ax1.transAxes,
        fontsize=7.8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markeredgecolor=COL_DARK,
                markerfacecolor="white",
                markersize=6,
                label="4-bit greedy",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor=COL_BLUE,
                markersize=6,
                label="FP32 greedy (test)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=COL_ORANGE,
                markersize=6,
                label="FP32 greedy (neg ctrl)",
            ),
        ],
        frameon=False,
        loc="lower right",
        fontsize=7.7,
    )

    seed_labels = list(full_seeds.keys())
    for ax, (panel_lbl, comp) in zip(
        (ax2, ax3), (("B", "mono1"), ("C", "CD8")), strict=True
    ):
        rho_mat, mean_rho = _spearman_matrix(full_seeds, comp, "reversal_pearson")
        _, mean_contr_rho = _spearman_matrix(full_seeds, comp, "contrastive_reversal_pearson")
        im = ax.imshow(rho_mat, cmap="coolwarm", vmin=-0.3, vmax=1.0)
        ax.set_xticks(np.arange(len(seed_labels)))
        ax.set_yticks(np.arange(len(seed_labels)))
        ax.set_xticklabels(seed_labels, fontsize=8.0, rotation=20, ha="right")
        ax.set_yticklabels(seed_labels, fontsize=8.0)
        for i in range(len(seed_labels)):
            for j in range(len(seed_labels)):
                val = rho_mat[i, j]
                txt_col = "white" if val > 0.65 or val < -0.15 else "#111827"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_title(
            f"{panel_lbl}. {comp} 4-Seed Rank rho (n=26)\n"
            f"(mean raw={mean_rho:.2f}, contr={mean_contr_rho:.2f})"
        )
        if panel_lbl == "C":
            cbar = fig.colorbar(im, ax=[ax2, ax3], fraction=0.032, pad=0.02)
            cbar.set_label("Spearman rho (n=26 compounds)")

    return _save_fig(fig, figures_dir, "fig3_decoding_and_seed_stability")


def make_fig4_complement_c1q(outputs_dir: Path, figures_dir: Path) -> tuple[Path, Path]:
    """Plot C1Q suppression correlation with raw reversal scores and cross-seed/FP32 toggling."""
    c52, g4, g32, full_seeds = _load_core_and_full_runs(outputs_dir)
    mono = c52[c52["compartment"] == "mono1"].copy()
    core_drugs = list(g4.index)
    def _mono_idx(seed_key: str) -> pd.DataFrame:
        df_s = full_seeds[seed_key]
        return df_s[df_s["compartment"] == "mono1"].set_index("drug_name")

    run_map = {
        "Stage 5": mono.set_index("drug_name"),
        "4-bit\nGreedy": g4,
        "FP32\nGreedy": g32,
        "Seed 101": _mono_idx("Seed 101"),
        "Seed 202": _mono_idx("Seed 202"),
        "Seed 303": _mono_idx("Seed 303"),
    }

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.2),
        gridspec_kw={"width_ratios": [1.08, 1.05]},
        constrained_layout=True,
    )

    for _, row in mono.iterrows():
        col = _cat_color(str(row["category"]))
        marker = "s" if row["category"] == "negative_control" else "o"
        ax1.scatter(
            float(row["complement_c1q_mean_lfc"]),
            float(row["reversal_pearson"]),
            color=col,
            marker=marker,
            s=52,
            alpha=0.9,
            edgecolors="white",
            linewidth=0.6,
            zorder=3,
        )

    x_c1q = mono["complement_c1q_mean_lfc"].to_numpy(dtype=float)
    y_rev = mono["reversal_pearson"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_c1q, y_rev, 1)
    x_line = np.linspace(float(x_c1q.min()) - 0.03, 0.03, 50)
    ax1.plot(
        x_line, slope * x_line + intercept, color=COL_DARK, linestyle="--", linewidth=1.1, zorder=2
    )

    r_val, p_val = stats.pearsonr(x_c1q, y_rev)
    ax1.text(
        0.04,
        0.05,
        f"Pearson r = {r_val:.3f} (p = {p_val:.1e}, n={len(mono)})",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )

    label_positions: dict[str, tuple[float, float]] = {
        "Masitinib": (-0.495, 0.168),
        "Sulforaphane": (-0.505, 0.146),
        "Monomethyl fumarate": (-0.470, 0.088),
        "Omaveloxolone": (-0.560, 0.055),
        "Metformin": (-0.345, 0.156),
        "Caffeine": (-0.345, 0.130),
        "Acetaminophen": (-0.285, 0.118),
        "Omeprazole": (-0.295, 0.072),
        "Atenolol": (-0.325, 0.036),
        "Aspirin": (-0.075, 0.105),
        "Temsirolimus": (-0.125, -0.043),
    }
    for dname, (tx, ty) in label_positions.items():
        match = mono[mono["drug_name"] == dname]
        if not match.empty:
            r0 = match.iloc[0]
            px = float(r0["complement_c1q_mean_lfc"])
            py = float(r0["reversal_pearson"])
            is_nc = r0["category"] == "negative_control"
            ax1.annotate(
                dname,
                xy=(px, py),
                xytext=(tx, ty),
                fontsize=7.5,
                color=COL_ORANGE if is_nc else COL_DARK,
                fontweight="bold" if is_nc else "normal",
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#9CA3AF",
                    "lw": 0.65,
                    "shrinkA": 1,
                    "shrinkB": 3,
                },
            )

    ax1.axhline(0.0, color="#9CA3AF", linewidth=0.7, linestyle=":")
    ax1.axvline(0.0, color="#9CA3AF", linewidth=0.7, linestyle=":")
    ax1.set_xlim(-0.585, 0.06)
    ax1.set_ylim(-0.07, 0.19)
    ax1.set_xlabel("Predicted Complement C1Q mean LFC (C1QA/B/C)")
    ax1.set_ylabel("Raw Reversal Pearson r (mono1)")
    ax1.set_title(f"A. C1Q Suppression Drives Raw Scores (n={len(mono)})")
    ax1.grid(alpha=0.25)
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=COL_ORANGE,
                markersize=6,
                label="Negative control",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COL_GREEN,
                markersize=6,
                label="Approved MS (MMF)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COL_BLUE,
                markersize=6,
                label="Repurposing",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COL_PURPLE,
                markersize=6,
                label="Frontier MS",
            ),
        ],
        frameon=False,
        loc="upper right",
        fontsize=7.4,
    )

    c1q_mat = pd.DataFrame(
        {k: v.reindex(core_drugs)["complement_c1q_mean_lfc"] for k, v in run_map.items()}
    )
    c1q_mat["mean_c1q"] = c1q_mat.mean(axis=1)
    c1q_mat = c1q_mat.sort_values("mean_c1q", ascending=True).drop(columns=["mean_c1q"])

    im2 = ax2.imshow(
        c1q_mat.to_numpy(dtype=float), cmap="YlGnBu_r", vmin=-0.56, vmax=0.28, aspect="auto"
    )
    ax2.set_xticks(np.arange(len(c1q_mat.columns)))
    ax2.set_xticklabels(list(c1q_mat.columns), fontsize=8.0)
    ax2.set_yticks(np.arange(len(c1q_mat.index)))
    ax2.set_yticklabels(
        [
            f"{d} [NC]" if g4.loc[d, "category"] == "negative_control" else str(d)
            for d in c1q_mat.index
        ],
        fontsize=8.2,
    )
    for tick_label, dname in zip(ax2.get_yticklabels(), c1q_mat.index, strict=True):
        if g4.loc[dname, "category"] == "negative_control":
            tick_label.set_color(COL_ORANGE)
            tick_label.set_fontweight("bold")
    arr_c1q = c1q_mat.to_numpy(dtype=float)
    for i in range(arr_c1q.shape[0]):
        for j in range(arr_c1q.shape[1]):
            v = arr_c1q[i, j]
            txt_col = "white" if v < -0.32 else "#111827"
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_col, fontsize=7.8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Complement C1Q mean LFC")
    ax2.set_title("B. Stochastic C1Q Emission Across Seeds & FP32")

    return _save_fig(fig, figures_dir, "fig4_pathway_complement_c1q")


def make_fig5_cohorts_and_l1000(
    outputs_dir: Path, figures_dir: Path
) -> tuple[Path, Path]:
    """Plot 3-cohort specificity comparison (347 donors/samples) vs wet-lab LINCS L1000."""
    up = _load_json(outputs_dir / "upgrades" / "upgrades_summary.json")
    cohorts = up["cohorts"]

    label_map = {
        ("GSE163005_MS_CSF", "mono1"): "MS CSF (n=18d)\nmono1 (5.1k cells)",
        ("GSE163005_MS_CSF", "CD8"): "MS CSF (n=18d)\nCD8 (10.7k cells)",
        ("GSE179427_MS_Brain", "brain_lesion_macrophage"): "MS Brain (n=37s)\nLesion Macrophage",
        ("GSE179427_MS_Brain", "brain_nawm_macrophage"): "MS Brain (n=57s)\nNAWM Macrophage",
        (
            "GSE174188_SLE_Blood",
            "classical monocyte",
        ): "SLE Blood (n=261d)\nClass. Monocyte (307k cells)",
        (
            "GSE174188_SLE_Blood",
            "CD8-positive, alpha-beta T cell",
        ): "SLE Blood (n=261d)\nCD8 T Cell (249k cells)",
    }
    order = list(label_map.keys())
    by_key = {(c["cohort"], c["compartment"]): c for c in cohorts}
    ordered_rows = [by_key[k] for k in order]
    labels = [label_map[k] for k in order]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.0, 5.2),
        gridspec_kw={"width_ratios": [1.32, 1.0]},
        constrained_layout=True,
    )

    y_pos = np.arange(len(ordered_rows))[::-1]
    for yi, row in zip(y_pos, ordered_rows, strict=True):
        c_boot = row["contrastive_auc_boot"]
        r_boot = row["raw_auc_boot"]
        c_med = float(c_boot["median"])
        c_lo = float(c_boot["ci95_low"])
        c_hi = float(c_boot["ci95_high"])
        r_med = float(r_boot["median"])
        lincs_auc = float(row["lincs_l1000_auc"])

        ax1.errorbar(
            c_med,
            yi + 0.14,
            xerr=[[c_med - c_lo], [c_hi - c_med]],
            fmt="o",
            color=COL_BLUE,
            ecolor=COL_BLUE,
            elinewidth=1.8,
            capsize=3.5,
            markersize=7.0,
            zorder=4,
        )
        ax1.plot(
            r_med,
            yi - 0.02,
            marker="D",
            color=COL_GREY,
            markersize=5.2,
            linestyle="None",
            zorder=3,
        )
        ax1.plot(
            lincs_auc,
            yi - 0.18,
            marker="s",
            color=COL_ORANGE,
            markersize=6.2,
            linestyle="None",
            zorder=4,
        )
        ax1.text(
            max(c_hi, lincs_auc, r_med) + 0.022,
            yi + 0.02,
            f"CG={c_med:.3f} [{c_lo:.2f},{c_hi:.2f}] | L1000={lincs_auc:.3f}",
            va="center",
            ha="left",
            fontsize=7.6,
            color=COL_DARK,
        )

    ax1.axvline(0.5, color="#374151", linestyle="--", linewidth=1.0, label="Chance (AUC = 0.50)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xlim(0.12, 1.12)
    ax1.set_ylim(-1.65, len(ordered_rows) - 0.35)
    ax1.set_xlabel("Mann-Whitney Drug Selectivity AUC (Active vs. 5 Negative Controls)")
    ax1.set_title("A. Specificity Across 3 Human Cohorts (347 Donors/Samples)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color=COL_BLUE,
                markersize=6.5,
                linewidth=1.6,
                label="CellGemma Contrastive (boot 95% CI)",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor=COL_GREY,
                markersize=5.8,
                label="CellGemma Raw (boot median)",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=COL_ORANGE,
                markersize=6.0,
                label="Wet-Lab LINCS L1000 (18 drugs)",
            ),
            Line2D(
                [0],
                [0],
                color="#374151",
                linestyle="--",
                linewidth=1.0,
                label="Random chance (0.50)",
            ),
        ],
        frameon=True,
        facecolor="#F9FAFB",
        edgecolor="#E5E7EB",
        loc="lower center",
        ncol=2,
        fontsize=7.6,
    )

    rhos = [float(r["cellgemma_contr_vs_lincs_spearman"]["rho"]) for r in ordered_rows]
    caff_cg = [int(r["caffeine_contr_rank"]) for r in ordered_rows]
    caff_lincs = [int(r["lincs_l1000_caffeine_rank"]) for r in ordered_rows]
    bar_cols = [COL_BLUE if v >= 0 else COL_ORANGE for v in rhos]
    ax2.barh(y_pos, rhos, color=bar_cols, height=0.52, alpha=0.88)
    ax2.axvline(0.0, color="#111827", linewidth=0.9)
    for yi, rho, cg_r, l_r in zip(y_pos, rhos, caff_cg, caff_lincs, strict=True):
        x_txt = rho + 0.02 if rho >= 0 else rho - 0.02
        ha = "left" if rho >= 0 else "right"
        ax2.text(
            x_txt,
            yi + 0.12,
            f"rho={rho:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color=COL_DARK,
        )
        ax2.text(
            0.03 if rho < 0 else -0.03,
            yi - 0.18,
            f"Caffeine rank: CG #{cg_r}/26 | L1000 #{l_r}/18",
            va="center",
            ha="left" if rho < 0 else "right",
            fontsize=7.3,
            color="#374151",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in ordered_rows])
    ax2.set_xlim(-0.56, 0.56)
    ax2.set_ylim(-1.65, len(ordered_rows) - 0.35)
    ax2.set_xlabel("Spearman rho (CellGemma Contrastive vs. Wet-Lab LINCS L1000)")
    ax2.set_title("B. Agreement with Experimental L1000 & Caffeine Ranks")
    ax2.grid(axis="x", alpha=0.25)

    return _save_fig(fig, figures_dir, "fig5_cohorts_and_l1000")


def make_fig6_prompt_ablation_and_decoders(
    outputs_dir: Path, figures_dir: Path
) -> tuple[Path, Path]:
    """Plot prompt ablation (name vs SMILES) and cross-decoder comparison on GSE163005 mono1."""
    up = _load_json(outputs_dir / "upgrades" / "upgrades_summary.json")
    pa = up["prompt_ablation"]
    cd = up["cross_decoder"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.8, 4.9),
        gridspec_kw={"width_ratios": [1.08, 1.05]},
        constrained_layout=True,
    )

    per_drug = pa["per_drug"]
    categories = [
        ("Full vs.\nSMILES-only", "cos_full_vs_smiles_only", COL_BLUE),
        ("Swapped vs.\nSMILES donor", "cos_swapped_vs_smiles_donor", COL_GREEN),
        ("Swapped vs.\nFull (same name)", "cos_full_vs_swapped_same_name", COL_ORANGE),
    ]
    x_pos = np.arange(len(categories) + 1)
    means = [float(np.mean([r[k] for r in per_drug])) for _, k, _ in categories]
    sems = [
        float(np.std([r[k] for r in per_drug], ddof=1) / np.sqrt(len(per_drug)))
        for _, k, _ in categories
    ]
    within_full = float(pa["condition_metrics"]["full"]["offdiag_mean_lfc_cosine"])
    means.append(within_full)
    bar_cols = [c for _, _, c in categories] + [COL_GREY]
    bar_labels = [lbl for lbl, _, _ in categories] + ["Distinct drugs\nwithin Full"]

    bars = ax1.bar(
        x_pos,
        means,
        width=0.56,
        color=bar_cols,
        alpha=0.88,
        edgecolor="white",
    )
    ax1.errorbar(
        x_pos[: len(categories)],
        means[: len(categories)],
        yerr=sems,
        fmt="none",
        ecolor=COL_DARK,
        elinewidth=1.0,
        capsize=3.0,
        zorder=5,
    )
    rng = np.random.default_rng(42)
    for idx, (_, key, _) in enumerate(categories):
        vals = [float(r[key]) for r in per_drug]
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax1.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            color=COL_DARK,
            s=18,
            alpha=0.65,
            zorder=4,
        )
    for bar, m in zip(bars, means, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            0.045,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="white",
        )

    ax1.axhline(0.0, color="#6B7280", linewidth=0.7)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bar_labels, fontsize=8.3)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Predicted LFC Vector Cosine Similarity (n=19,061 genes)")
    ax1.set_title("A. Prompt Ablation: SMILES Shifts Output Above Name, Template High")
    ax1.grid(axis="y", alpha=0.25)
    auc_f = float(pa["condition_metrics"]["full"]["raw"]["auc"])
    auc_s = float(pa["condition_metrics"]["smiles_only"]["raw"]["auc"])
    auc_w = float(pa["condition_metrics"]["swapped_smiles"]["raw"]["auc"])
    rho_w = float(pa["spearman_raw_full_vs_swapped_smiles"]["rho"])
    ax1.text(
        0.97,
        0.96,
        f"Raw AUC (11 drugs):\nFull={auc_f:.3f}, SMILES-only={auc_s:.3f}, Swapped={auc_w:.3f}\n"
        f"Rank corr (Full vs Swapped): rho={rho_w:+.3f}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB"},
    )

    decoders = cd["decoders"]
    vs_lincs = cd["vs_lincs_l1000_spearman"]
    lincs_sub = decoders["lincs_l1000_subset"]
    n_lincs_sub = int(lincs_sub["n_active"]) + int(lincs_sub["n_negative_control"])
    dec_specs = [
        (
            f"CellGemma\ntahoe ({int(decoders['tahoe']['matched_genes']):,}g)",
            "tahoe",
            COL_BLUE,
            f"rho={vs_lincs['tahoe_vs_lincs_l1000']['rho']:+.2f}",
        ),
        (
            f"CellGemma\nl1000 ({int(decoders['l1000']['matched_genes']):,}g)",
            "l1000",
            COL_PURPLE,
            f"rho={vs_lincs['l1000_vs_lincs_l1000']['rho']:+.2f}",
        ),
        (
            f"CellGemma\nsciplex ({int(decoders['sciplex']['matched_genes']):,}g)",
            "sciplex",
            COL_GREEN,
            f"rho={vs_lincs['sciplex_vs_lincs_l1000']['rho']:+.2f}",
        ),
        (
            f"Wet-Lab LINCS\nL1000 ({n_lincs_sub}-drug)",
            "lincs_l1000_subset",
            COL_ORANGE,
            "Reference",
        ),
    ]
    dx = np.arange(len(dec_specs))
    aucs = []
    top1_notes = []
    for _, key, _, note in dec_specs:
        dobj = decoders[key]
        if key == "lincs_l1000_subset":
            aucs.append(float(dobj["auc"]))
            top1_notes.append(f"Top: {dobj['top_drug']}\n(Ref)")
        else:
            aucs.append(float(dobj["raw"]["auc"]))
            top1 = dobj["raw"]["top_3_drugs"][0]
            top1_notes.append(f"#1: {top1}\nvs L1000 {note}")

    dbars = ax2.bar(
        dx,
        aucs,
        width=0.52,
        color=[c for _, _, c, _ in dec_specs],
        alpha=0.9,
        edgecolor="white",
    )
    ax2.axhline(0.5, color="#374151", linestyle="--", linewidth=1.0)
    for bar, val, note in zip(dbars, aucs, top1_notes, strict=True):
        y_txt = max(val, 0.50) + 0.022 if abs(val - 0.50) < 0.12 else val + 0.022
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            f"AUC={val:.3f}\n{note}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=COL_DARK,
        )
    ax2.set_xticks(dx)
    ax2.set_xticklabels([lbl for lbl, _, _, _ in dec_specs], fontsize=8.2)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Mann-Whitney AUC (Active vs. 5 Negative Controls)")
    ax2.set_title("B. Cross-Decoder & LINCS L1000 Audit (GSE163005 mono1)")
    ax2.grid(axis="y", alpha=0.25)

    return _save_fig(fig, figures_dir, "fig6_prompt_ablation_and_decoders")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _apply_style()
    generated = [
        make_fig1_phase1_cytokines(args.outputs_dir, args.figures_dir),
        make_fig2_raw_vs_contrastive(args.outputs_dir, args.figures_dir),
        make_fig3_decoding_and_seeds(args.outputs_dir, args.figures_dir),
        make_fig4_complement_c1q(args.outputs_dir, args.figures_dir),
        make_fig5_cohorts_and_l1000(args.outputs_dir, args.figures_dir),
        make_fig6_prompt_ablation_and_decoders(args.outputs_dir, args.figures_dir),
    ]
    for png_p, pdf_p in generated:
        print(f"Generated {png_p} and {pdf_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
