from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


def _write_phase1_run(
    run_dir: Path,
    rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]] | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    summary_rows = []
    for model, sub in df.groupby("model", sort=True):
        summary_rows.append(
            {
                "model": str(model),
                "n_evals": int(len(sub)),
                "mean_pearson_delta": float(sub["pearson_delta"].mean()),
                "mean_sign_accuracy": float(sub["sign_accuracy"].mean()),
                "mean_topk_directional_precision": float(
                    sub["topk_directional_precision"].mean()
                ),
                "mean_topk_jaccard": float(sub["topk_jaccard"].mean()),
            }
        )
    (run_dir / "benchmark_results.json").write_text(
        json.dumps({"summary": summary_rows, "rows": rows}, allow_nan=False),
        encoding="utf-8",
    )
    if predictions is not None:
        lines = [json.dumps(rec, allow_nan=False) for rec in predictions]
        (run_dir / "stage1_predictions.jsonl").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )


def _write_phase2_cohort(cohort_dir: Path, rows: list[dict[str, Any]]) -> None:
    cohort_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(cohort_dir / "ms_drug_screen_summary.csv", index=False)
    payload = {
        "evidence_level": "computational_hypothesis_only",
        "cohort_info": {"cohort": cohort_dir.name},
        "rows": rows,
    }
    (cohort_dir / "ms_drug_screen_results.json").write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8",
    )


def _phase1_triplet(
    cell_type: str,
    treatment: str,
    donor: str,
    cg_r: float,
    ms_r: float,
    rl_r: float,
) -> list[dict[str, Any]]:
    return [
        {
            "model": "cellgemma",
            "cell_type": cell_type,
            "treatment": treatment,
            "donor": donor,
            "pearson_delta": cg_r,
            "sign_accuracy": 0.65,
            "topk_directional_precision": 0.90,
            "topk_jaccard": 0.15,
        },
        {
            "model": "mean_shift",
            "cell_type": cell_type,
            "treatment": treatment,
            "donor": donor,
            "pearson_delta": ms_r,
            "sign_accuracy": 0.50,
            "topk_directional_precision": 0.40,
            "topk_jaccard": 0.05,
        },
        {
            "model": "ridge_linear",
            "cell_type": cell_type,
            "treatment": treatment,
            "donor": donor,
            "pearson_delta": rl_r,
            "sign_accuracy": 0.60,
            "topk_directional_precision": 0.70,
            "topk_jaccard": 0.10,
        },
    ]


def test_phase1_and_phase2_aggregation_and_guards(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import analyze_results as ar

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    # Overlap on (mono, IFNa, d1) so deduplication must remove 3 model rows cleanly
    _write_phase1_run(
        run_a,
        rows=[
            *_phase1_triplet("mono", "IFNa", "d1", 0.45, -0.10, 0.25),
            *_phase1_triplet("mono", "IFNa", "d2", 0.40, -0.05, 0.20),
        ],
        predictions=[
            {
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "d1",
                "residual_text": "+MX1 +OAS2 -RPL8",
            },
            {
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "d2",
                "residual_text": "+MX1 -RPL8 +ISG15",
            },
        ],
    )
    _write_phase1_run(
        run_b,
        rows=[
            *_phase1_triplet("mono", "IFNa", "d1", 0.45, -0.10, 0.25),
            *_phase1_triplet("mono", "IL10", "d1", 0.05, 0.01, 0.45),
        ],
        predictions=[
            {
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "d1",
                "residual_text": "+MX1 +OAS2 -RPL8",
            },
            {
                "cell_type": "mono",
                "treatment": "IL10",
                "donor": "d1",
                "residual_text": "+TIMP1 -HLA-DRA",
            },
        ],
    )

    p1_a = ("run_a", *ar.load_phase1_run("run_a", run_a))
    p1_b = ("run_b", *ar.load_phase1_run("run_b", run_b))
    dedup_df, stats = ar.deduplicate_phase1_rows([("run_a", p1_a[2]), ("run_b", p1_b[2])])
    assert stats["raw_model_eval_rows"] == 12
    assert stats["unique_model_eval_rows"] == 9
    assert stats["overlap_model_eval_rows_dropped"] == 3
    assert stats["unique_conditions"] == 2
    assert stats["unique_condition_donor_evals"] == 3

    by_cytokine, by_cond = ar.summarize_phase1_groups(dedup_df)
    assert by_cytokine.iloc[0]["treatment"] == "IFNa"
    assert by_cytokine.iloc[0]["n_evals"] == 2
    assert by_cond.iloc[0]["cell_type"] == "mono"
    assert by_cond.iloc[0]["delta_pearson_vs_ridge"] == pytest.approx(0.20, abs=1e-6)

    tok_df = ar.summarize_token_reproducibility([*p1_a[3], *p1_b[3]], top_n=2)
    run_a_ifna = tok_df.loc[
        (tok_df["run_label"] == "run_a") & (tok_df["treatment"] == "IFNa"),
        "top_recurrent_tokens",
    ].iloc[0]
    assert "+MX1 (2/2)" in run_a_ifna
    assert "-RPL8 (2/2)" in run_a_ifna

    # Conflicting overlap across runs must raise in strict deduplication,
    # while order-independent report keeps both runs separate cleanly.
    run_conflict = tmp_path / "run_conflict"
    _write_phase1_run(
        run_conflict,
        rows=[*_phase1_triplet("mono", "IFNa", "d1", 0.15, -0.35, 0.20)],
    )
    p1_c = ("run_conflict", *ar.load_phase1_run("run_conflict", run_conflict))
    with pytest.raises(ValueError, match="Conflicting overlapping Phase 1 rows"):
        ar.deduplicate_phase1_rows([("run_a", p1_a[2]), ("run_conflict", p1_c[2])])
    overlap_audit = ar.audit_phase1_overlaps(
        [("run_a", p1_a[2]), ("run_conflict", p1_c[2])]
    )
    assert len(overlap_audit) == 2

    md_forward = ar.build_markdown_report([p1_a, p1_c])
    md_reverse = ar.build_markdown_report([p1_c, p1_a])
    assert "Overlapping Condition Sensitivity Audit" in md_forward
    assert "| run_a | mono | IFNa | 2 | 0.4250 |" in md_forward
    assert "| run_conflict | mono | IFNa | 1 | 0.1500 |" in md_forward
    assert (
        md_forward.split("### Per-Cytokine Performance")[1]
        == md_reverse.split("### Per-Cytokine Performance")[1]
    )

    # Phase 2: 2 cohorts, including safety probes that trigger hard MS safety gate
    csf_dir = tmp_path / "phase2_csf"
    brain_dir = tmp_path / "phase2_brain"
    _write_phase2_cohort(
        csf_dir,
        [
            {
                "compartment": "Mono",
                "drug_name": "Tolebrutinib",
                "pubchem_cid": 135398513,
                "category": "cns_btk_inhibitor",
                "reversal_pearson": 0.42,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.32,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            },
            {
                "compartment": "Mono",
                "drug_name": "Clemastine",
                "pubchem_cid": 26987,
                "category": "safety_probe_pyroptosis",
                "reversal_pearson": 0.48,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.38,
                "pyroptosis_flag": True,
                "tnf_suppression_flag": False,
            },
            {
                "compartment": "Mono",
                "drug_name": "Lenalidomide",
                "pubchem_cid": 216326,
                "category": "safety_probe_tnf",
                "reversal_pearson": 0.30,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.20,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": True,
            },
        ],
    )
    _write_phase2_cohort(
        brain_dir,
        [
            {
                "compartment": "brain_lesion_macrophage",
                "drug_name": "Tolebrutinib",
                "pubchem_cid": 135398513,
                "category": "cns_btk_inhibitor",
                "reversal_pearson": 0.36,
                "mean_shift_pearson": 0.12,
                "delta_vs_mean_shift": 0.24,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            },
            {
                "compartment": "brain_lesion_macrophage",
                "drug_name": "Clemastine",
                "pubchem_cid": 26987,
                "category": "safety_probe_pyroptosis",
                "reversal_pearson": 0.40,
                "mean_shift_pearson": 0.12,
                "delta_vs_mean_shift": 0.28,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            },
            {
                "compartment": "brain_lesion_macrophage",
                "drug_name": "Lenalidomide",
                "pubchem_cid": 216326,
                "category": "safety_probe_tnf",
                "reversal_pearson": 0.25,
                "mean_shift_pearson": 0.12,
                "delta_vs_mean_shift": 0.13,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            },
        ],
    )

    c1 = ("csf", *ar.load_phase2_cohort("csf", csf_dir))
    c2 = ("brain", *ar.load_phase2_cohort("brain", brain_dir))
    consensus_df, safety_df = ar.summarize_phase2_consensus([("csf", c1[2]), ("brain", c2[2])])

    # Clemastine had higher mean delta_vs_mean_shift than Tolebrutinib,
    # yet safety gate must rank Tolebrutinib first because Clemastine flagged pyroptosis in CSF.
    assert consensus_df.iloc[0]["drug_name"] == "Tolebrutinib"
    assert bool(consensus_df.iloc[0]["safety_gate_pass"]) is True
    clem = consensus_df.loc[consensus_df["drug_name"] == "Clemastine"].iloc[0]
    assert bool(clem["any_pyroptosis_flag"]) is True
    assert bool(clem["safety_gate_pass"]) is False
    lena = consensus_df.loc[consensus_df["drug_name"] == "Lenalidomide"].iloc[0]
    assert bool(lena["any_tnf_suppression_flag"]) is True
    assert bool(lena["safety_gate_pass"]) is False
    assert len(safety_df) == 4

    report_out = tmp_path / "eval_report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "analyze_results.py"),
            "--phase1-runs",
            f"run_a={run_a}",
            f"run_b={run_b}",
            "--phase2-cohorts",
            f"csf={csf_dir}",
            f"brain={brain_dir}",
            "--output-md",
            str(report_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    md = report_out.read_text(encoding="utf-8")
    assert md.isascii()
    assert "Framework Decision Boundary" in md
    assert "computational hypotheses only" in md
    assert "Tolebrutinib" in md

    # Guardrail checks: NaN rejected, missing keys raise KeyError
    bad_nan = tmp_path / "bad_nan"
    bad_nan.mkdir()
    (bad_nan / "benchmark_results.json").write_text(
        '{"summary": [], "rows": [{"model": "cellgemma", "pearson_delta": NaN}]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        ar.load_phase1_run("bad_nan", bad_nan)

    bad_keys = tmp_path / "bad_keys"
    bad_keys.mkdir()
    (bad_keys / "benchmark_results.json").write_text('{"summary": []}', encoding="utf-8")
    with pytest.raises(KeyError, match="rows"):
        ar.load_phase1_run("bad_keys", bad_keys)

    # Null summary field must fail fast
    bad_summary = tmp_path / "bad_summary"
    bad_summary.mkdir()
    (bad_summary / "benchmark_results.json").write_text(
        json.dumps(
            {
                "summary": [
                    {
                        "model": "cellgemma",
                        "n_evals": 1,
                        "mean_pearson_delta": None,
                        "mean_sign_accuracy": 0.5,
                        "mean_topk_directional_precision": 0.5,
                        "mean_topk_jaccard": 0.1,
                    }
                ],
                "rows": _phase1_triplet("mono", "IFNa", "d1", 0.4, 0.1, 0.2),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-numeric/non-finite"):
        ar.load_phase1_run("bad_summary", bad_summary)

    # Unequal donor sets across models must fail fast
    unequal_df = pd.DataFrame(
        [
            *_phase1_triplet("mono", "IFNa", "d1", 0.4, 0.1, 0.2),
            _phase1_triplet("mono", "IFNa", "d2", 0.3, 0.1, 0.2)[0],
        ]
    )
    with pytest.raises(ValueError, match="donor mismatch"):
        ar.summarize_phase1_groups(unequal_df)

    # Phase 2 strict boolean, CSV/JSON mismatch, and intra-cohort duplicate guards
    bad_bool_dir = tmp_path / "bad_bool"
    _write_phase2_cohort(
        bad_bool_dir,
        [
            {
                "compartment": "Mono",
                "drug_name": "Tolebrutinib",
                "pubchem_cid": 135398513,
                "category": "cns_btk_inhibitor",
                "reversal_pearson": 0.42,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.32,
                "pyroptosis_flag": "False",
                "tnf_suppression_flag": False,
            }
        ],
    )
    with pytest.raises(ValueError, match="expected bool"):
        ar.load_phase2_cohort("bad_bool", bad_bool_dir)

    bad_csv_dir = tmp_path / "bad_csv"
    _write_phase2_cohort(
        bad_csv_dir,
        [
            {
                "compartment": "Mono",
                "drug_name": "Tolebrutinib",
                "pubchem_cid": 135398513,
                "category": "cns_btk_inhibitor",
                "reversal_pearson": 0.42,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.32,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            }
        ],
    )
    bad_csv_df = pd.read_csv(bad_csv_dir / "ms_drug_screen_summary.csv")
    bad_csv_df["reversal_pearson"] = 0.99
    bad_csv_df.to_csv(bad_csv_dir / "ms_drug_screen_summary.csv", index=False)
    with pytest.raises(ValueError, match="CSV/JSON numeric mismatch"):
        ar.load_phase2_cohort("bad_csv", bad_csv_dir)

    dup_p2 = pd.concat([c1[2], c1[2].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        ar.summarize_phase2_consensus([("csf", dup_p2)])

    # Numeric string compartment "0" must roundtrip between CSV and JSON without int/str mismatch
    num_comp_dir = tmp_path / "num_comp"
    _write_phase2_cohort(
        num_comp_dir,
        [
            {
                "compartment": "0",
                "drug_name": "Tolebrutinib",
                "pubchem_cid": 135398513,
                "category": "cns_btk_inhibitor",
                "reversal_pearson": 0.42,
                "mean_shift_pearson": 0.10,
                "delta_vs_mean_shift": 0.32,
                "pyroptosis_flag": False,
                "tnf_suppression_flag": False,
            }
        ],
    )
    _, num_df = ar.load_phase2_cohort("num_comp", num_comp_dir)
    assert num_df.loc[0, "compartment"] == "0"

    # Reject booleans inside Phase 1 rows_df metrics
    bad_rows_bool = tmp_path / "bad_rows_bool"
    _write_phase1_run(
        bad_rows_bool,
        rows=[
            {
                "model": "cellgemma",
                "cell_type": "mono",
                "treatment": "IFNa",
                "donor": "d1",
                "pearson_delta": True,
                "sign_accuracy": 0.65,
                "topk_directional_precision": 0.90,
                "topk_jaccard": 0.15,
            }
        ],
    )
    with pytest.raises(ValueError, match="non-numeric/non-finite"):
        ar.load_phase1_run("bad_rows_bool", bad_rows_bool)
