#!/usr/bin/env python3
"""Aggregate and report Phase 1 benchmarks and Phase 2 MS drug-screen outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_PHASE1_SUMMARY_COLS: tuple[str, ...] = (
    "model",
    "n_evals",
    "mean_pearson_delta",
    "mean_sign_accuracy",
    "mean_topk_directional_precision",
    "mean_topk_jaccard",
)

REQUIRED_PHASE1_ROW_COLS: tuple[str, ...] = (
    "model",
    "cell_type",
    "treatment",
    "donor",
    "pearson_delta",
    "sign_accuracy",
    "topk_directional_precision",
    "topk_jaccard",
)

REQUIRED_PHASE2_ROW_COLS: tuple[str, ...] = (
    "compartment",
    "drug_name",
    "pubchem_cid",
    "category",
    "reversal_pearson",
    "mean_shift_pearson",
    "delta_vs_mean_shift",
    "pyroptosis_flag",
    "tnf_suppression_flag",
)

SAFETY_PROBE_DRUGS: tuple[str, ...] = ("Clemastine", "Lenalidomide")


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} forbidden")


def _load_strict_json(path: Path) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    loaded = json.loads(raw_text, parse_constant=_reject_nonfinite_json)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(loaded).__name__}")
    return loaded


def parse_labeled_dirs(items: Sequence[str]) -> list[tuple[str, Path]]:
    """Parse `label=path` arguments and validate unique labels and directories."""
    parsed: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected label=path argument, got {raw!r}")
        label, path_str = raw.split("=", 1)
        clean_label = label.strip()
        clean_path = Path(path_str.strip())
        if not clean_label:
            raise ValueError(f"Empty label in {raw!r}")
        if clean_label in seen_labels:
            raise ValueError(f"Duplicate run/cohort label {clean_label!r}")
        if not clean_path.is_dir():
            raise FileNotFoundError(f"Directory for {clean_label!r} not found: {clean_path}")
        seen_labels.add(clean_label)
        parsed.append((clean_label, clean_path))
    return parsed


def _require_columns(df: pd.DataFrame, required: Sequence[str], context: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"{context} missing required columns: {missing}")


def _validate_strict_finite_floats(
    series: pd.Series[Any],
    col_name: str,
    context: str,
) -> None:
    """Reject booleans, non-numeric values, and non-finite floats."""
    for val in series.tolist():
        if (
            isinstance(val, bool)
            or not isinstance(val, int | float | np.number)
            or not np.isfinite(float(val))
        ):
            raise ValueError(f"{context} non-numeric/non-finite {col_name!r}: {val!r}")


def load_phase1_run(
    label: str,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Load Phase 1 benchmark_results.json and optional stage1_predictions.jsonl."""
    json_path = run_dir / "benchmark_results.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing Phase 1 results JSON: {json_path}")

    payload = _load_strict_json(json_path)
    if "summary" not in payload or "rows" not in payload:
        raise KeyError(f"{json_path} must contain 'summary' and 'rows' keys")

    summary_df = pd.DataFrame(payload["summary"])
    rows_df = pd.DataFrame(payload["rows"])
    if summary_df.empty or rows_df.empty:
        raise ValueError(f"Phase 1 run {label!r} ({json_path}) has empty summary or rows")

    _require_columns(summary_df, REQUIRED_PHASE1_SUMMARY_COLS, f"{label} summary")
    _require_columns(rows_df, REQUIRED_PHASE1_ROW_COLS, f"{label} rows")

    summary_df = summary_df.copy()
    summary_df["run_label"] = label
    for int_col in ("n_evals",):
        for val in summary_df[int_col].tolist():
            if isinstance(val, bool) or not isinstance(val, int | np.integer) or int(val) <= 0:
                raise ValueError(
                    f"Phase 1 run {label!r} summary invalid {int_col!r}: {val!r}"
                )
    for num_col in (
        "mean_pearson_delta",
        "mean_sign_accuracy",
        "mean_topk_directional_precision",
        "mean_topk_jaccard",
    ):
        _validate_strict_finite_floats(
            summary_df[num_col], num_col, f"Phase 1 run {label!r} summary"
        )

    rows_df = rows_df.copy()
    rows_df["run_label"] = label
    rows_df["donor"] = rows_df["donor"].astype(str)

    for num_col in (
        "pearson_delta",
        "sign_accuracy",
        "topk_directional_precision",
        "topk_jaccard",
    ):
        _validate_strict_finite_floats(rows_df[num_col], num_col, f"Phase 1 run {label!r} rows")

    predictions: list[dict[str, Any]] = []
    jsonl_path = run_dir / "stage1_predictions.jsonl"
    if jsonl_path.is_file():
        for line_no, raw_line in enumerate(
            jsonl_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line, parse_constant=_reject_nonfinite_json)
            if not isinstance(rec, dict):
                raise ValueError(
                    f"{jsonl_path}:{line_no} expected JSON object, got {type(rec).__name__}"
                )
            for req in ("cell_type", "treatment", "donor", "residual_text"):
                if req not in rec:
                    raise KeyError(f"{jsonl_path}:{line_no} missing required key {req!r}")
            predictions.append(
                {
                    "run_label": label,
                    "cell_type": str(rec["cell_type"]),
                    "treatment": str(rec["treatment"]),
                    "donor": str(rec["donor"]),
                    "residual_text": str(rec["residual_text"]),
                }
            )
    return summary_df, rows_df, predictions


def deduplicate_phase1_rows(
    runs: Sequence[tuple[str, pd.DataFrame]],
    on_conflict: str = "error",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Combine Phase 1 rows across runs, rejecting conflicting overlaps by default."""
    if not runs:
        raise ValueError("At least one Phase 1 run is required")
    if on_conflict not in ("error", "keep_first"):
        raise ValueError(f"Invalid on_conflict={on_conflict!r}")
    combined = pd.concat([df for _, df in runs], ignore_index=True)
    key_cols = ["model", "cell_type", "treatment", "donor"]
    if on_conflict == "error":
        for key, sub in combined.groupby(key_cols, sort=True):
            if len(sub) > 1:
                vals = sub["pearson_delta"].to_numpy(dtype=np.float64)
                if not np.allclose(vals, vals[0], atol=1e-6, rtol=0.0):
                    raise ValueError(
                        f"Conflicting overlapping Phase 1 rows for {key}: "
                        f"run_labels={sub['run_label'].tolist()}, "
                        f"pearson_delta={vals.tolist()}"
                    )
    dedup = combined.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    raw_count = int(len(combined))
    unique_count = int(len(dedup))
    stats = {
        "raw_model_eval_rows": raw_count,
        "unique_model_eval_rows": unique_count,
        "overlap_model_eval_rows_dropped": raw_count - unique_count,
        "unique_conditions": int(
            dedup[["cell_type", "treatment"]].drop_duplicates().shape[0]
        ),
        "unique_condition_donor_evals": int(
            dedup[["cell_type", "treatment", "donor"]].drop_duplicates().shape[0]
        ),
    }
    return dedup, stats


def audit_phase1_overlaps(runs: Sequence[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Summarize (cell_type, treatment) conditions evaluated in multiple Phase 1 runs."""
    if not runs:
        return pd.DataFrame()
    combined = pd.concat([df for _, df in runs], ignore_index=True)
    cond_runs = combined.groupby(["cell_type", "treatment"])["run_label"].nunique()
    overlapping = cond_runs[cond_runs > 1].index.tolist()
    if not overlapping:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for ct, trt in sorted(overlapping):
        sub = combined[(combined["cell_type"] == ct) & (combined["treatment"] == trt)]
        for run_label, rsub in sub.groupby("run_label", sort=True):
            by_model = {
                str(m): float(msub["pearson_delta"].mean())
                for m, msub in rsub.groupby("model")
            }
            for req in ("cellgemma", "mean_shift", "ridge_linear"):
                if req not in by_model:
                    raise KeyError(
                        f"Overlap {(run_label, ct, trt)} missing model {req!r}"
                    )
            rows.append(
                {
                    "cell_type": str(ct),
                    "treatment": str(trt),
                    "run_label": str(run_label),
                    "n_donors": int(rsub["donor"].nunique()),
                    "cellgemma_pearson": by_model["cellgemma"],
                    "mean_shift_pearson": by_model["mean_shift"],
                    "ridge_pearson": by_model["ridge_linear"],
                }
            )
    return pd.DataFrame(rows)


def _pivot_phase1_group(
    rows_df: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    grouped = (
        rows_df.groupby([*group_cols, "model"], as_index=False)
        .agg(
            n_evals=("donor", "count"),
            pearson=("pearson_delta", "mean"),
            topk_dir=("topk_directional_precision", "mean"),
            sign_acc=("sign_accuracy", "mean"),
        )
    )
    wide_rows: list[dict[str, Any]] = []
    for key_vals, sub in grouped.groupby(group_cols, sort=True):
        key_tuple = key_vals if isinstance(key_vals, tuple) else (key_vals,)
        by_model = {str(r["model"]): r for _, r in sub.iterrows()}
        for required_model in ("cellgemma", "mean_shift", "ridge_linear"):
            if required_model not in by_model:
                raise KeyError(
                    f"Group {key_tuple} missing baseline/model {required_model!r}; "
                    f"found {sorted(by_model.keys())}"
                )
        raw_sub = rows_df
        for col, val in zip(group_cols, key_tuple, strict=True):
            raw_sub = raw_sub[raw_sub[col] == val]
        donor_sets = {
            str(m): sorted(msub["donor"].astype(str).tolist())
            for m, msub in raw_sub.groupby("model")
        }
        expected_donors = donor_sets["cellgemma"]
        for req in ("mean_shift", "ridge_linear"):
            if donor_sets[req] != expected_donors:
                raise ValueError(
                    f"Group {key_tuple} donor mismatch between cellgemma and {req!r}: "
                    f"{expected_donors} vs {donor_sets[req]}"
                )
        cg = by_model["cellgemma"]
        ms = by_model["mean_shift"]
        rl = by_model["ridge_linear"]
        entry: dict[str, Any] = {
            col: val for col, val in zip(group_cols, key_tuple, strict=True)
        }
        entry.update(
            {
                "n_evals": int(cg["n_evals"]),
                "cellgemma_pearson": float(cg["pearson"]),
                "mean_shift_pearson": float(ms["pearson"]),
                "ridge_pearson": float(rl["pearson"]),
                "delta_pearson_vs_mean_shift": float(cg["pearson"] - ms["pearson"]),
                "delta_pearson_vs_ridge": float(cg["pearson"] - rl["pearson"]),
                "cellgemma_topk_dir": float(cg["topk_dir"]),
                "mean_shift_topk_dir": float(ms["topk_dir"]),
                "ridge_topk_dir": float(rl["topk_dir"]),
                "cellgemma_sign_acc": float(cg["sign_acc"]),
            }
        )
        wide_rows.append(entry)

    out_df = pd.DataFrame(wide_rows)
    sort_cols = ["delta_pearson_vs_ridge", *group_cols]
    ascending = [False, *[True for _ in group_cols]]
    return out_df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def summarize_phase1_groups(
    rows_df: pd.DataFrame,
    include_run_label: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-cytokine and per-condition Phase 1 comparison tables."""
    prefix = ["run_label"] if include_run_label else []
    by_cytokine = _pivot_phase1_group(rows_df, [*prefix, "treatment"])
    by_condition = _pivot_phase1_group(rows_df, [*prefix, "cell_type", "treatment"])
    return by_cytokine, by_condition


def summarize_token_reproducibility(
    predictions: Sequence[dict[str, Any]],
    top_n: int = 5,
) -> pd.DataFrame:
    """Count recurrent +GENE / -GENE Stage 1 tokens across donors per run and condition."""
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")
    if not predictions:
        return pd.DataFrame(
            columns=["run_label", "cell_type", "treatment", "n_donors", "top_recurrent_tokens"]
        )

    cond_donors: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    cond_token_donors: dict[tuple[str, str, str], dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    seen_run_cond_donor: set[tuple[str, str, str, str]] = set()

    for rec in predictions:
        rl = str(rec["run_label"]) if "run_label" in rec else "default"
        ct = str(rec["cell_type"])
        trt = str(rec["treatment"])
        donor = str(rec["donor"])
        cd_key = (rl, ct, trt, donor)
        if cd_key in seen_run_cond_donor:
            raise ValueError(f"Duplicate prediction record for {cd_key}")
        seen_run_cond_donor.add(cd_key)
        cond_key = (rl, ct, trt)
        cond_donors[cond_key].add(donor)

        seen_tokens: set[str] = set()
        for raw_tok in str(rec["residual_text"]).split():
            if len(raw_tok) < 2 or raw_tok[0] not in ("+", "-"):
                continue
            tok = f"{raw_tok[0]}{raw_tok[1:].upper()}"
            if tok not in seen_tokens:
                seen_tokens.add(tok)
                cond_token_donors[cond_key][tok].add(donor)

    summary_rows: list[dict[str, Any]] = []
    for rl, ct, trt in sorted(cond_donors.keys()):
        n_donors = len(cond_donors[(rl, ct, trt)])
        counts = Counter(
            {tok: len(donors) for tok, donors in cond_token_donors[(rl, ct, trt)].items()}
        )
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        formatted = ", ".join(f"{tok} ({cnt}/{n_donors})" for tok, cnt in ranked)
        summary_rows.append(
            {
                "run_label": rl,
                "cell_type": ct,
                "treatment": trt,
                "n_donors": n_donors,
                "top_recurrent_tokens": formatted,
            }
        )
    return pd.DataFrame(summary_rows)


def _validate_strict_bool_column(series: pd.Series, col_name: str, context: str) -> list[bool]:
    validated: list[bool] = []
    for idx, val in enumerate(series.tolist()):
        if not isinstance(val, bool | np.bool_):
            raise ValueError(
                f"{context} column {col_name!r} row {idx} expected bool, got {val!r}"
            )
        validated.append(bool(val))
    return validated


def load_phase2_cohort(label: str, cohort_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Load Phase 2 ms_drug_screen_results.json and verify consistency with summary CSV."""
    json_path = cohort_dir / "ms_drug_screen_results.json"
    csv_path = cohort_dir / "ms_drug_screen_summary.csv"
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 results JSON: {json_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 summary CSV: {csv_path}")

    payload = _load_strict_json(json_path)
    if "rows" not in payload or "evidence_level" not in payload:
        raise KeyError(f"{json_path} missing 'rows' or 'evidence_level'")
    if str(payload["evidence_level"]) != "computational_hypothesis_only":
        raise ValueError(
            f"Unexpected Phase 2 evidence_level in {json_path}: {payload['evidence_level']!r}"
        )

    rows_df = pd.DataFrame(payload["rows"])
    csv_df = pd.read_csv(
        csv_path,
        dtype={"compartment": str, "drug_name": str, "category": str},
        keep_default_na=False,
    )
    if rows_df.empty:
        raise ValueError(f"Phase 2 cohort {label!r} has no rows in {json_path}")
    _require_columns(rows_df, REQUIRED_PHASE2_ROW_COLS, f"{label} phase2 JSON rows")
    _require_columns(csv_df, REQUIRED_PHASE2_ROW_COLS, f"{label} phase2 CSV rows")
    if len(rows_df) != len(csv_df):
        raise ValueError(
            f"Phase 2 cohort {label!r} CSV/JSON row count mismatch: "
            f"csv={len(csv_df)} vs json={len(rows_df)}"
        )

    if rows_df.duplicated(subset=["compartment", "drug_name"]).any():
        dupes = rows_df.loc[
            rows_df.duplicated(subset=["compartment", "drug_name"], keep=False),
            ["compartment", "drug_name"],
        ].to_dict(orient="records")
        raise ValueError(
            f"Phase 2 cohort {label!r} contains duplicate (compartment, drug_name) rows: {dupes}"
        )

    for num_col in ("reversal_pearson", "mean_shift_pearson", "delta_vs_mean_shift"):
        vals = rows_df[num_col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Phase 2 cohort {label!r} has non-finite values in {num_col!r}")

    json_pyro = _validate_strict_bool_column(
        rows_df["pyroptosis_flag"], "pyroptosis_flag", f"{label} JSON"
    )
    json_tnf = _validate_strict_bool_column(
        rows_df["tnf_suppression_flag"], "tnf_suppression_flag", f"{label} JSON"
    )
    csv_pyro = _validate_strict_bool_column(
        csv_df["pyroptosis_flag"], "pyroptosis_flag", f"{label} CSV"
    )
    csv_tnf = _validate_strict_bool_column(
        csv_df["tnf_suppression_flag"], "tnf_suppression_flag", f"{label} CSV"
    )

    out_df = rows_df.copy()
    for str_col in ("compartment", "drug_name", "category"):
        out_df[str_col] = out_df[str_col].astype(str)
    out_df["pubchem_cid"] = out_df["pubchem_cid"].astype(int)
    out_df["pyroptosis_flag"] = json_pyro
    out_df["tnf_suppression_flag"] = json_tnf

    csv_check = csv_df.copy()
    for str_col in ("compartment", "drug_name", "category"):
        csv_check[str_col] = csv_check[str_col].astype(str)
    csv_check["pubchem_cid"] = csv_check["pubchem_cid"].astype(int)
    csv_check["pyroptosis_flag"] = csv_pyro
    csv_check["tnf_suppression_flag"] = csv_tnf

    j_sorted = out_df.sort_values(["compartment", "drug_name"]).reset_index(drop=True)
    c_sorted = csv_check.sort_values(["compartment", "drug_name"]).reset_index(drop=True)
    for col in (
        "compartment",
        "drug_name",
        "pubchem_cid",
        "category",
        "pyroptosis_flag",
        "tnf_suppression_flag",
    ):
        if j_sorted[col].tolist() != c_sorted[col].tolist():
            raise ValueError(
                f"Phase 2 cohort {label!r} CSV/JSON mismatch in column {col!r}"
            )
    for col in ("reversal_pearson", "mean_shift_pearson", "delta_vs_mean_shift"):
        if not np.allclose(
            j_sorted[col].to_numpy(dtype=np.float64),
            c_sorted[col].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-9,
        ):
            raise ValueError(
                f"Phase 2 cohort {label!r} CSV/JSON numeric mismatch in column {col!r}"
            )

    out_df["cohort_label"] = label
    return payload, out_df


def summarize_phase2_consensus(
    cohorts: Sequence[tuple[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute cross-cohort Phase 2 consensus drug rankings and safety probe audit."""
    if not cohorts:
        raise ValueError("At least one Phase 2 cohort is required")
    combined = pd.concat([df for _, df in cohorts], ignore_index=True)
    if combined.duplicated(subset=["cohort_label", "compartment", "drug_name"]).any():
        raise ValueError("Duplicate (cohort_label, compartment, drug_name) rows in Phase 2 input")

    consensus_rows: list[dict[str, Any]] = []
    for drug_name, sub in combined.groupby("drug_name", sort=True):
        cats = sorted({str(x) for x in sub["category"]})
        if len(cats) != 1:
            raise ValueError(f"Drug {drug_name!r} has inconsistent categories: {cats}")
        any_pyro = bool(sub["pyroptosis_flag"].any())
        any_tnf = bool(sub["tnf_suppression_flag"].any())
        mean_rev = float(sub["reversal_pearson"].mean())
        min_rev = float(sub["reversal_pearson"].min())
        max_rev = float(sub["reversal_pearson"].max())
        mean_delta_ms = float(sub["delta_vs_mean_shift"].mean())
        pos_compartments = int((sub["delta_vs_mean_shift"] > 0.0).sum())
        n_comp = int(len(sub))
        safety_gate_pass = (not any_pyro) and (not any_tnf) and (mean_delta_ms > 0.0)
        consensus_rows.append(
            {
                "drug_name": str(drug_name),
                "category": cats[0],
                "n_compartments": n_comp,
                "n_positive_delta_ms": pos_compartments,
                "mean_reversal_pearson": mean_rev,
                "min_reversal_pearson": min_rev,
                "max_reversal_pearson": max_rev,
                "mean_delta_vs_mean_shift": mean_delta_ms,
                "any_pyroptosis_flag": any_pyro,
                "any_tnf_suppression_flag": any_tnf,
                "safety_gate_pass": safety_gate_pass,
            }
        )

    consensus_df = (
        pd.DataFrame(consensus_rows)
        .sort_values(
            ["safety_gate_pass", "mean_delta_vs_mean_shift", "mean_reversal_pearson"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )

    safety_audit_df = combined.loc[combined["drug_name"].isin(SAFETY_PROBE_DRUGS)].copy()
    safety_audit_df = safety_audit_df.sort_values(
        ["drug_name", "cohort_label", "compartment"]
    ).reset_index(drop=True)
    return consensus_df, safety_audit_df


def _format_markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> str:
    headers = [str(col) for col in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in columns:
            val = row[col]
            if isinstance(val, bool | np.bool_):
                cells.append("True" if bool(val) else "False")
            elif isinstance(val, int | np.integer):
                cells.append(str(int(val)))
            elif isinstance(val, float | np.floating):
                cells.append(f"{float(val):+.4f}" if "delta" in col else f"{float(val):.4f}")
            else:
                cells.append(str(val).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown_report(
    phase1_runs: Sequence[tuple[str, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]],
    phase2_cohorts: Sequence[tuple[str, dict[str, Any], pd.DataFrame]] = (),
    top_tokens: int = 5,
) -> str:
    """Render deterministic strict-ASCII Markdown evaluation report."""
    lines: list[str] = [
        "# CellGemma MS Reproducibility and Repurposing Evaluation Report",
        "",
        "## 1. Phase 1: PBMC Cytokine Benchmarks (GSE327907)",
        "",
    ]

    for label, summary_df, _, _ in phase1_runs:
        lines.append(f"### Run `{label}` Overall Summary")
        lines.append("")
        lines.append(_format_markdown_table(summary_df, REQUIRED_PHASE1_SUMMARY_COLS))
        lines.append("")

    all_row_runs = [(label, rows_df) for label, _, rows_df, _ in phase1_runs]
    combined_df = pd.concat([df for _, df in all_row_runs], ignore_index=True)
    by_cytokine, by_condition = summarize_phase1_groups(
        combined_df, include_run_label=True
    )
    overlap_df = audit_phase1_overlaps(all_row_runs)

    lines.extend(
        [
            "### Run-Preserving Cross-Run Coverage",
            "",
            f"- Total model-run-condition-donor rows loaded: {len(combined_df)}",
            (
                "- Unique `(run_label, cell_type, treatment)` conditions: "
                f"{len(by_condition)}"
            ),
            (
                "- Unique `(run_label, cell_type, treatment, donor)` evaluations: "
                f"{int(by_condition['n_evals'].sum())}"
            ),
            "",
            "### Per-Cytokine Performance (Per Run, Order-Independent)",
            "",
            _format_markdown_table(
                by_cytokine,
                [
                    "run_label",
                    "treatment",
                    "n_evals",
                    "cellgemma_pearson",
                    "mean_shift_pearson",
                    "ridge_pearson",
                    "delta_pearson_vs_mean_shift",
                    "delta_pearson_vs_ridge",
                    "cellgemma_topk_dir",
                    "mean_shift_topk_dir",
                    "ridge_topk_dir",
                ],
            ),
            "",
            "### Per-Condition Performance (Per Run, Order-Independent)",
            "",
            _format_markdown_table(
                by_condition,
                [
                    "run_label",
                    "cell_type",
                    "treatment",
                    "n_evals",
                    "cellgemma_pearson",
                    "mean_shift_pearson",
                    "ridge_pearson",
                    "delta_pearson_vs_mean_shift",
                    "delta_pearson_vs_ridge",
                    "cellgemma_topk_dir",
                    "ridge_topk_dir",
                ],
            ),
            "",
        ]
    )

    if not overlap_df.empty:
        lines.extend(
            [
                "### Overlapping Condition Sensitivity Audit (Different Leave-One-Out Panels)",
                "",
                (
                    "Note: Overlapping conditions were evaluated under different training-panel "
                    "backgrounds and are kept separate rather than silently overwritten."
                ),
                "",
                _format_markdown_table(
                    overlap_df,
                    [
                        "cell_type",
                        "treatment",
                        "run_label",
                        "n_donors",
                        "cellgemma_pearson",
                        "mean_shift_pearson",
                        "ridge_pearson",
                    ],
                ),
                "",
            ]
        )

    all_preds = [pred for _, _, _, preds in phase1_runs for pred in preds]
    if all_preds:
        tok_df = summarize_token_reproducibility(all_preds, top_n=top_tokens)
        lines.extend(
            [
                "### Stage 1 Token Reproducibility Across Donors",
                "",
                _format_markdown_table(
                    tok_df,
                    ["run_label", "cell_type", "treatment", "n_donors", "top_recurrent_tokens"],
                ),
                "",
            ]
        )

    cg_beats_ms = int((by_condition["delta_pearson_vs_mean_shift"] > 0.0).sum())
    cg_beats_ridge = int((by_condition["delta_pearson_vs_ridge"] > 0.0).sum())
    n_conds = int(len(by_condition))
    best_row = by_condition.iloc[0]
    worst_row = by_condition.iloc[-1]

    lines.extend(
        [
            "### Framework Decision Boundary",
            "",
            (
                f"- CellGemma beats the global `mean_shift` baseline on Pearson delta in "
                f"{cg_beats_ms}/{n_conds} evaluated `(run_label, cell_type, treatment)` "
                f"conditions, and beats `ridge_linear` in {cg_beats_ridge}/{n_conds} conditions."
            ),
            (
                f"- Strongest relative CellGemma advantage over `ridge_linear`: "
                f"`{best_row['run_label']} / {best_row['cell_type']} / {best_row['treatment']}` "
                f"(CellGemma Pearson={best_row['cellgemma_pearson']:.4f}, "
                f"Ridge={best_row['ridge_pearson']:.4f}, "
                f"delta={best_row['delta_pearson_vs_ridge']:+.4f}, "
                f"CellGemma top-k dir prec={best_row['cellgemma_topk_dir']:.4f})."
            ),
            (
                f"- Largest CellGemma deficit vs `ridge_linear`: "
                f"`{worst_row['run_label']} / {worst_row['cell_type']} / {worst_row['treatment']}` "
                f"(CellGemma Pearson={worst_row['cellgemma_pearson']:.4f}, "
                f"Ridge={worst_row['ridge_pearson']:.4f}, "
                f"delta={worst_row['delta_pearson_vs_ridge']:+.4f})."
            ),
            (
                "- Operational rule for MS target screening: treat CellGemma as informative on "
                "canonical `IFNa` interferon-stimulated modules (`MX1`, `OAS2`, `ISG15`), "
                "treat `IL2` separately where `ridge_linear` is stronger overall, always "
                "calibrate against `mean_shift` via `delta_pearson_vs_mean_shift` "
                "(`delta_vs_mean_shift` in Phase 2), and do not rely on raw Stage 1 scores alone "
                "for pleiotropic cytokines (`TNFa`, `IL10`, `IL1B`, `TGFb1`) where "
                "`ridge_linear` is stronger."
            ),
            "",
        ]
    )

    lines.append("## 2. Phase 2: Human MS Disease-Reversal Screen")
    lines.append("")
    if not phase2_cohorts:
        lines.extend(
            [
                "No Phase 2 cohort outputs were provided to this report invocation.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                (
                    "All Phase 2 hits are **computational hypotheses only** requiring wet-lab "
                    "validation before clinical interpretation."
                ),
                "",
            ]
        )
        consensus_df, safety_df = summarize_phase2_consensus(
            [(label, df) for label, _, df in phase2_cohorts]
        )
        lines.extend(
            [
                "### Cross-Cohort Consensus Ranking (MS Safety Gate Applied)",
                "",
                _format_markdown_table(
                    consensus_df,
                    [
                        "drug_name",
                        "category",
                        "n_compartments",
                        "n_positive_delta_ms",
                        "mean_reversal_pearson",
                        "min_reversal_pearson",
                        "mean_delta_vs_mean_shift",
                        "any_pyroptosis_flag",
                        "any_tnf_suppression_flag",
                        "safety_gate_pass",
                    ],
                ),
                "",
            ]
        )
        if not safety_df.empty:
            lines.extend(
                [
                    "### MS Safety Probe Audit (Clemastine & Lenalidomide)",
                    "",
                    _format_markdown_table(
                        safety_df,
                        [
                            "cohort_label",
                            "compartment",
                            "drug_name",
                            "reversal_pearson",
                            "delta_vs_mean_shift",
                            "pyroptosis_flag",
                            "tnf_suppression_flag",
                        ],
                    ),
                    "",
                ]
            )
        for label, _, df in phase2_cohorts:
            lines.append(f"### Cohort `{label}` Compartment Breakdown")
            lines.append("")
            lines.append(
                _format_markdown_table(
                    df.sort_values(
                        ["compartment", "reversal_pearson"], ascending=[True, False]
                    ),
                    [
                        "compartment",
                        "drug_name",
                        "category",
                        "reversal_pearson",
                        "delta_vs_mean_shift",
                        "pyroptosis_flag",
                        "tnf_suppression_flag",
                    ],
                )
            )
            lines.append("")

    report = "\n".join(lines).rstrip() + "\n"
    if not report.isascii():
        raise ValueError("Generated evaluation report contains non-ASCII characters")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze CellGemma Phase 1 and Phase 2 output directories."
    )
    parser.add_argument(
        "--phase1-runs",
        nargs="+",
        required=True,
        help="One or more label=dir pairs containing benchmark_results.json.",
    )
    parser.add_argument(
        "--phase2-cohorts",
        nargs="*",
        default=(),
        help="Optional label=dir pairs containing ms_drug_screen_results.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        required=True,
        help="Destination Markdown report path.",
    )
    parser.add_argument("--top-tokens", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.top_tokens <= 0:
        raise ValueError(f"--top-tokens must be positive, got {args.top_tokens}")

    p1_specs = parse_labeled_dirs(args.phase1_runs)
    p1_loaded = [
        (label, *load_phase1_run(label, path)) for label, path in p1_specs
    ]

    p2_specs = parse_labeled_dirs(args.phase2_cohorts)
    p2_loaded = [
        (label, *load_phase2_cohort(label, path)) for label, path in p2_specs
    ]

    markdown = build_markdown_report(
        phase1_runs=p1_loaded,
        phase2_cohorts=p2_loaded,
        top_tokens=args.top_tokens,
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(markdown, encoding="utf-8")
    print(f"Wrote evaluation report to {args.output_md} ({len(markdown)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
