#!/usr/bin/env python3
"""Benchmark wet-lab LINCS L1000 (SigCom l1000_mean_cp) against CellGemma screens."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import stats

from cellgemma_bench.inference import sanitize_json_value
from cellgemma_bench.ms_screen import DRUG_PANELS, DrugCandidate

SIGCOM_METADATA_URL: Final[str] = "https://maayanlab.cloud/sigcom-lincs/metadata-api"
SIGCOM_DATA_URL: Final[str] = "https://data-api.sigcom-lincs.k8s.maayanlab.cloud/v1/api/v1"
L1000_MEAN_CP_LIBRARY_ID: Final[str] = "42cd56da-0ad8-5dad-b27c-fe1d135401b2"
L1000_MEAN_CP_DATABASE: Final[str] = "l1000_mean_cp"

DRUG_TO_LINCS_NAME: Final[dict[str, str]] = {
    "Acetaminophen": "paracetamol",
}


def extract_signatures_from_lfc_npz(
    npz_path: Path,
    cohort_name: str,
    top_n: int = 150,
) -> dict[str, dict[str, Any]]:
    """Extract top-N disease-up and disease-down HGNC genes from an LFC archive."""
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")
    with np.load(npz_path, allow_pickle=False) as archive:
        genes = [str(g).strip().upper() for g in archive["genes"].tolist()]
        compartments = [str(c) for c in archive["compartments"].tolist()]
        out: dict[str, dict[str, Any]] = {}
        for comp in compartments:
            rev_key = f"rev_{comp.replace('/', '_')}"
            if rev_key not in archive.files:
                raise KeyError(f"Missing {rev_key!r} in {npz_path}")
            # rev = ctrl - disease, so disease - ctrl = -rev.
            rev = np.asarray(archive[rev_key], dtype=np.float64)
            if rev.shape != (len(genes),):
                raise ValueError(
                    f"Shape mismatch for {rev_key} in {npz_path}: {rev.shape} vs {len(genes)}"
                )
            if not np.all(np.isfinite(rev)):
                raise ValueError(f"Non-finite values in {rev_key} of {npz_path}")
            disease_minus_ctrl = -rev
            up_idx = np.argsort(-disease_minus_ctrl)
            dn_idx = np.argsort(disease_minus_ctrl)
            up_genes = [
                genes[i] for i in up_idx if float(disease_minus_ctrl[i]) > 0.0
            ][:top_n]
            dn_genes = [
                genes[i] for i in dn_idx if float(disease_minus_ctrl[i]) < 0.0
            ][:top_n]
            if not up_genes or not dn_genes:
                raise ValueError(
                    f"Empty disease up/down gene list in {npz_path} [{comp}]"
                )
            out[f"{cohort_name}:{comp}"] = {
                "cohort": cohort_name,
                "compartment": comp,
                "up_genes": up_genes,
                "down_genes": dn_genes,
            }
    return out


def _default_post_json(url: str, payload: dict[str, Any]) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "cellgemma-bench/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


PostJsonFn = Callable[[str, dict[str, Any]], Any]


def resolve_lincs_drug_uuids(
    drugs: Sequence[DrugCandidate],
    post_json: PostJsonFn = _default_post_json,
) -> tuple[dict[str, str], list[str]]:
    """Resolve panel drug names to SigCom LINCS l1000_mean_cp consensus signature UUIDs."""
    lincs_to_drug: dict[str, str] = {}
    for cand in drugs:
        lincs_name = DRUG_TO_LINCS_NAME.get(cand.name)
        if lincs_name is None:
            lincs_name = cand.name.lower().replace(" ", "-")
        if lincs_name in lincs_to_drug:
            raise ValueError(f"Duplicate LINCS mapping {lincs_name!r}")
        lincs_to_drug[lincs_name] = cand.name

    sigs = post_json(
        f"{SIGCOM_METADATA_URL}/signatures/find",
        {
            "filter": {
                "where": {
                    "library": L1000_MEAN_CP_LIBRARY_ID,
                    "meta.pert_name": {"inq": sorted(lincs_to_drug.keys())},
                },
                "fields": ["id", "meta.pert_name"],
                "limit": 500,
            }
        },
    )
    if not isinstance(sigs, list):
        raise ValueError(f"Unexpected SigCom signatures/find response: {type(sigs)}")

    drug_to_uuid: dict[str, str] = {}
    for item in sigs:
        sig_id = str(item["id"]).strip()
        pert_name = str(item["meta"]["pert_name"]).strip()
        drug_name = lincs_to_drug.get(pert_name)
        if drug_name is None:
            continue
        if drug_name in drug_to_uuid:
            raise ValueError(
                f"Multiple consensus UUIDs matched {drug_name!r} in l1000_mean_cp"
            )
        drug_to_uuid[drug_name] = sig_id

    missing_drugs = [c.name for c in drugs if c.name not in drug_to_uuid]
    return drug_to_uuid, missing_drugs


def resolve_lincs_gene_entities(
    symbols: Sequence[str],
    post_json: PostJsonFn = _default_post_json,
) -> dict[str, str]:
    """Resolve uppercase HGNC gene symbols to SigCom LINCS entity UUIDs."""
    cleaned = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not cleaned:
        raise ValueError("symbols must be non-empty")
    ents = post_json(
        f"{SIGCOM_METADATA_URL}/entities/find",
        {"filter": {"where": {"meta.symbol": {"inq": cleaned}}}},
    )
    if not isinstance(ents, list):
        raise ValueError(f"Unexpected SigCom entities/find response: {type(ents)}")
    mapping: dict[str, str] = {}
    for ent in ents:
        if not isinstance(ent, Mapping) or "meta" not in ent or "id" not in ent:
            raise ValueError(f"Malformed gene entity record in entities/find: {ent!r}")
        meta = ent["meta"]
        if not isinstance(meta, Mapping) or "symbol" not in meta:
            raise ValueError(f"Missing meta.symbol in gene entity record: {ent!r}")
        sym = str(meta["symbol"]).strip().upper()
        ent_id = str(ent["id"]).strip()
        if sym and ent_id and sym not in mapping:
            mapping[sym] = ent_id
    return mapping


def _safe_mannwhitney(
    active_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> tuple[float, float]:
    n_pairs = len(active_scores) * len(neg_scores)
    if n_pairs <= 0:
        raise ValueError("Need at least one active and one negative-control score")
    u_stat, p_val = stats.mannwhitneyu(
        active_scores, neg_scores, alternative="two-sided", nan_policy="raise"
    )
    return float(u_stat) / float(n_pairs), float(p_val)


def evaluate_l1000_signatures(
    signatures_by_key: Mapping[str, Mapping[str, Any]],
    drugs: Sequence[DrugCandidate],
    min_resolved_genes_per_side: int = 10,
    post_json: PostJsonFn = _default_post_json,
) -> dict[str, Any]:
    """Score disease signatures against SigCom l1000_mean_cp and evaluate drug selectivity."""
    if not signatures_by_key:
        raise ValueError("signatures_by_key must be non-empty")
    drug_to_uuid, unmapped_drugs = resolve_lincs_drug_uuids(drugs, post_json=post_json)
    matched_drugs = [c for c in drugs if c.name in drug_to_uuid]
    neg_matched = [c.name for c in matched_drugs if c.category == "negative_control"]
    act_matched = [c.name for c in matched_drugs if c.category != "negative_control"]
    if len(neg_matched) < 2 or not act_matched:
        raise ValueError(
            f"Need >= 2 matched negative controls and >= 1 active drug; "
            f"got neg={neg_matched}, act={len(act_matched)}"
        )

    all_symbols: list[str] = []
    for sig in signatures_by_key.values():
        all_symbols.extend(sig["up_genes"])
        all_symbols.extend(sig["down_genes"])
    sym_to_uuid = resolve_lincs_gene_entities(all_symbols, post_json=post_json)

    comp_results: dict[str, Any] = {}
    for sig_key, sig in sorted(signatures_by_key.items()):
        up_ids = [
            sym_to_uuid[str(g).strip().upper()]
            for g in sig["up_genes"]
            if str(g).strip().upper() in sym_to_uuid
        ]
        dn_ids = [
            sym_to_uuid[str(g).strip().upper()]
            for g in sig["down_genes"]
            if str(g).strip().upper() in sym_to_uuid
        ]
        if len(up_ids) < min_resolved_genes_per_side or len(dn_ids) < min_resolved_genes_per_side:
            raise ValueError(
                f"Too few LINCS gene entities resolved for {sig_key!r}: "
                f"up={len(up_ids)}, down={len(dn_ids)} (< {min_resolved_genes_per_side})"
            )

        enr = post_json(
            f"{SIGCOM_DATA_URL}/enrich/ranktwosided",
            {
                "up_entities": up_ids,
                "down_entities": dn_ids,
                "database": L1000_MEAN_CP_DATABASE,
                "limit": 50000,
            },
        )
        rows_raw = enr.get("results")
        if not isinstance(rows_raw, list) or not rows_raw:
            raise ValueError(f"Empty ranktwosided results for {sig_key!r}")
        by_uuid = {str(r["uuid"]).strip(): r for r in rows_raw}
        missing_uuids = [
            (d.name, drug_to_uuid[d.name])
            for d in matched_drugs
            if drug_to_uuid[d.name] not in by_uuid
        ]
        if missing_uuids:
            raise ValueError(
                f"Matched drugs missing from ranktwosided output for {sig_key!r}: "
                f"{missing_uuids[:5]}"
            )

        per_drug: list[dict[str, Any]] = []
        score_by_name: dict[str, float] = {}
        for cand in matched_drugs:
            rec = by_uuid[drug_to_uuid[cand.name]]
            z_sum = float(rec["z-sum"])
            sig_type = str(rec["type"])
            # Empirically verified: reversers have z-sum <= 0, mimickers have z-sum >= 0.
            if sig_type == "reversers" and z_sum > 0.0:
                raise ValueError(
                    f"Unexpected positive z-sum ({z_sum}) for reverser {cand.name!r}"
                )
            if sig_type == "mimickers" and z_sum < 0.0:
                raise ValueError(
                    f"Unexpected negative z-sum ({z_sum}) for mimicker {cand.name!r}"
                )
            reversal_z = -z_sum
            score_by_name[cand.name] = reversal_z
            per_drug.append(
                {
                    "drug_name": cand.name,
                    "category": cand.category,
                    "lincs_uuid": drug_to_uuid[cand.name],
                    "lincs_type": sig_type,
                    "z_sum": z_sum,
                    "reversal_z_score": reversal_z,
                    "p_up": float(rec["p-up"]),
                    "p_down": float(rec["p-down"]),
                    "lincs_global_rank": int(rec["rank"]),
                }
            )

        per_drug.sort(key=lambda r: float(r["reversal_z_score"]), reverse=True)
        for panel_rank, rec in enumerate(per_drug, start=1):
            rec["panel_rank"] = panel_rank

        act_scores = [score_by_name[name] for name in act_matched]
        neg_scores = [score_by_name[name] for name in neg_matched]
        auc, p_val = _safe_mannwhitney(act_scores, neg_scores)
        caffeine_rank = next(
            (r["panel_rank"] for r in per_drug if r["drug_name"] == "Caffeine"), None
        )
        caffeine_score = score_by_name.get("Caffeine")

        comp_results[sig_key] = {
            "cohort": sig.get("cohort"),
            "compartment": sig.get("compartment"),
            "n_up_input": len(sig["up_genes"]),
            "n_down_input": len(sig["down_genes"]),
            "n_up_lincs_resolved": len(up_ids),
            "n_down_lincs_resolved": len(dn_ids),
            "n_total_lincs_signatures": len(rows_raw),
            "n_matched_drugs": len(matched_drugs),
            "n_active_matched": len(act_matched),
            "n_negative_control_matched": len(neg_matched),
            "mannwhitney_auc": auc,
            "mannwhitney_p": p_val,
            "caffeine_panel_rank": caffeine_rank,
            "caffeine_reversal_z": caffeine_score,
            "top_5_reversers": [
                {
                    "drug_name": r["drug_name"],
                    "category": r["category"],
                    "reversal_z_score": r["reversal_z_score"],
                    "lincs_type": r["lincs_type"],
                }
                for r in per_drug[:5]
            ],
            "per_drug": per_drug,
        }

    return {
        "database": L1000_MEAN_CP_DATABASE,
        "library_id": L1000_MEAN_CP_LIBRARY_ID,
        "n_panel_drugs": len(drugs),
        "n_matched_drugs": len(matched_drugs),
        "unmapped_drugs": unmapped_drugs,
        "signatures": comp_results,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run wet-lab LINCS L1000 comparator across cohort disease signatures."
    )
    parser.add_argument(
        "--lfc-spec",
        action="append",
        default=[],
        help="Repeatable COHORT:PATH_TO_LFC_NPZ pair to extract top-N disease signatures.",
    )
    parser.add_argument(
        "--signatures-json",
        action="append",
        type=Path,
        default=[],
        help="Repeatable prebuilt disease signature JSON (e.g. from build_cellxgene_cohort.py).",
    )
    parser.add_argument(
        "--drug-panel",
        type=str,
        choices=tuple(sorted(DRUG_PANELS.keys())),
        default="panel_b_anchored",
    )
    parser.add_argument("--top-n", type=int, default=150)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.lfc_spec and not args.signatures_json:
        raise ValueError("Provide at least one --lfc-spec or --signatures-json input")

    combined_sigs: dict[str, dict[str, Any]] = {}
    for spec in args.lfc_spec:
        if ":" not in spec:
            raise ValueError(f"--lfc-spec must be COHORT:PATH, got {spec!r}")
        cohort_name, raw_path = spec.split(":", 1)
        extracted = extract_signatures_from_lfc_npz(
            npz_path=Path(raw_path),
            cohort_name=cohort_name.strip(),
            top_n=args.top_n,
        )
        for key, val in extracted.items():
            if key in combined_sigs:
                raise ValueError(f"Duplicate signature key {key!r}")
            combined_sigs[key] = val

    for sig_path in args.signatures_json:
        raw_obj = json.loads(sig_path.read_text(encoding="utf-8"))
        if not isinstance(raw_obj, dict):
            raise ValueError(f"Expected JSON object in {sig_path}")
        for comp, val in raw_obj.items():
            if not isinstance(val, Mapping) or "cohort" not in val:
                raise KeyError(
                    f"Signature entry {comp!r} in {sig_path} missing required 'cohort' field"
                )
            cohort_name = str(val["cohort"]).strip()
            if not cohort_name:
                raise ValueError(f"Empty 'cohort' for {comp!r} in {sig_path}")
            key = f"{cohort_name}:{comp}"
            if key in combined_sigs:
                raise ValueError(f"Duplicate signature key {key!r}")
            combined_sigs[key] = val

    drugs = list(DRUG_PANELS[args.drug_panel])
    report = evaluate_l1000_signatures(combined_sigs, drugs=drugs)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(sanitize_json_value(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    for key, res in report["signatures"].items():
        print(
            f"[{key}] L1000 AUC={res['mannwhitney_auc']:.4f} "
            f"(p={res['mannwhitney_p']:.4f}), Caffeine rank={res['caffeine_panel_rank']}/"
            f"{res['n_matched_drugs']} (z={res['caffeine_reversal_z']:.3f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
