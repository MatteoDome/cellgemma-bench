from __future__ import annotations

import numpy as np
import pytest

from cellgemma_bench.prompting import (
    PREAMBLE,
    build_prompt,
    format_cytokine_perturbation,
    parse_residual_tokens,
    top_genes,
    wrap_gemma4_turn,
)


def test_preamble_matches_official_cellgemma_spec() -> None:
    expected = (
        "Examine how the single-cell sample, captured in 'Source:', responds "
        "transcriptionally to the perturbation under the stated experimental "
        "conditions. You are given the dataset-wide average prediction in 'Mean "
        "Global prediction:' and you need to predict the residual from that mean "
        "to the true final expression."
    )
    assert PREAMBLE == expected


def test_top_genes_ranking_nonzero_and_deterministic() -> None:
    genes = ["GENE_ZERO", "GENE_B", "GENE_A", "GENE_HIGH"]
    values = np.array([0.0, 2.5, 2.5, 9.1], dtype=np.float32)
    ranked = top_genes(values, genes, k=3).split()
    assert "GENE_ZERO" not in ranked
    assert ranked[0] == "GENE_HIGH"
    assert set(ranked[1:]) == {"GENE_A", "GENE_B"}
    # Repeated calls with ties must be deterministic.
    assert top_genes(values, genes, k=2) == top_genes(values, genes, k=2)
    with pytest.raises(ValueError, match="finite"):
        top_genes(np.array([np.nan, 1.0, 2.0, 3.0], dtype=np.float32), genes, k=2)
    with pytest.raises(ValueError, match="finite"):
        top_genes(np.array([np.inf, 1.0, 2.0, 3.0], dtype=np.float32), genes, k=2)


def test_build_prompt_and_wrap_gemma4_turn_format() -> None:
    genes = ["CD14", "STAT1", "CXCL10"]
    ctrl = np.array([5.0, 2.0, 0.0], dtype=np.float32)
    baseline = np.array([4.0, 6.0, 3.0], dtype=np.float32)
    prompt = build_prompt(
        perturbation_text="IFNA1: Type I interferon cytokine.",
        genes=genes,
        ctrl_expr=ctrl,
        baseline=baseline,
        k=10,
    )
    assert prompt.startswith(PREAMBLE)
    idx_pert = prompt.index("IFNA1: Type I interferon cytokine.")
    idx_src = prompt.index("Source: CD14 STAT1")
    idx_mean = prompt.index("Mean Global prediction: STAT1 CD14 CXCL10")
    idx_tgt = prompt.index("Target: ")
    assert idx_pert < idx_src < idx_mean < idx_tgt
    assert prompt.endswith("Target: ")

    wrapped = wrap_gemma4_turn(prompt)
    assert wrapped == f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    assert "<|think|>" not in wrapped


def test_format_cytokine_perturbation() -> None:
    kg = {"TNF": "Tumor necrosis factor mediates inflammatory signaling."}
    formatted = format_cytokine_perturbation("TNF", kg)
    assert formatted == "TNF: Tumor necrosis factor mediates inflammatory signaling."
    with pytest.raises(KeyError, match="IL2"):
        format_cytokine_perturbation("IL2", kg)


def test_parse_residual_tokens_filters_and_preserves_rank() -> None:
    gene_to_idx = {"STAT1": 0, "CXCL10": 1, "IL10": 2}
    raw = "+cxcl10 +UNKNOWN +stat1 +CXCL10 -cxcl10 -il10 -NOT_IN_LIST -il10"
    up, down = parse_residual_tokens(raw, gene_to_idx)
    assert up == ["CXCL10", "STAT1"]
    assert down == ["IL10"]
    assert parse_residual_tokens("", gene_to_idx) == ([], [])
