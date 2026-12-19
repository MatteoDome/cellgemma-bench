"""Prompt formatting and residual output parsing for CellGemma."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

PREAMBLE: Final[str] = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

VALID_PROMPT_ABLATIONS: Final[tuple[str, ...]] = (
    "full",
    "smiles_only",
    "swapped_smiles",
)


def ablate_drug_prompt_inputs(
    drugs: Sequence[tuple[str, str]],
    mode: str,
) -> dict[str, tuple[str, str]]:
    """Return {original_name: (prompt_name, prompt_smiles)} for a drug prompt ablation mode."""
    if mode not in VALID_PROMPT_ABLATIONS:
        raise ValueError(
            f"Unknown prompt ablation mode {mode!r}; expected one of {VALID_PROMPT_ABLATIONS}"
        )
    if not drugs:
        raise ValueError("drugs must be non-empty")

    names = [str(name).strip() for name, _ in drugs]
    smiles_list = [str(smiles).strip() for _, smiles in drugs]
    if any(not n for n in names) or any(not s for s in smiles_list):
        raise ValueError("All drug names and SMILES strings must be non-empty")
    if len(set(names)) != len(names):
        raise ValueError("Drug names must be unique for prompt ablation mapping")

    if mode == "full":
        return {n: (n, s) for n, s in zip(names, smiles_list, strict=True)}

    if mode == "smiles_only":
        return {
            n: (f"Compound_{idx:02d}", s)
            for idx, (n, s) in enumerate(zip(names, smiles_list, strict=True), start=1)
        }

    # mode == "swapped_smiles"
    n_drugs = len(drugs)
    if n_drugs < 2:
        raise ValueError("swapped_smiles ablation requires at least 2 drugs")
    mapped: dict[str, tuple[str, str]] = {}
    for idx, (orig_name, orig_smiles) in enumerate(zip(names, smiles_list, strict=True)):
        swapped = smiles_list[(idx + 1) % n_drugs]
        if swapped == orig_smiles:
            raise ValueError(
                f"swapped_smiles collided with identical SMILES for {orig_name!r}"
            )
        mapped[orig_name] = (orig_name, swapped)
    return mapped


def top_genes(values: npt.NDArray[np.float32], genes: Sequence[str], k: int = 1000) -> str:
    """Format top-k strictly positive expressed genes, highest first, deterministically."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(values) != len(genes):
        raise ValueError(
            f"Length mismatch: values ({len(values)}) vs genes ({len(genes)})"
        )
    vals_arr = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(vals_arr)):
        raise ValueError("values must be finite (no NaN or Inf)")

    pairs: list[tuple[float, str]] = [
        (-float(val), str(gene).upper())
        for val, gene in zip(vals_arr, genes, strict=True)
        if float(val) > 0.0
    ]
    pairs.sort()
    return " ".join(gene for _, gene in pairs[:k])


def format_cytokine_perturbation(hgnc_symbol: str, kg_sentences: Mapping[str, str]) -> str:
    """Format a cytokine perturbation using its HGNC symbol and knowledge-graph sentence."""
    symbol = hgnc_symbol.strip().upper()
    if symbol not in kg_sentences:
        raise KeyError(f"Gene symbol '{symbol}' not found in knowledge-graph sentences")
    sentence = kg_sentences[symbol].strip()
    return f"{symbol}: {sentence}"


def format_drug_perturbation(
    drug_name: str,
    smiles: str,
    concentration: str = "1.0 uM",
) -> str:
    """Format a small-molecule perturbation using the official CellGemma prompt template."""
    name = drug_name.strip()
    chem_smiles = smiles.strip()
    conc = concentration.strip()
    if not name:
        raise ValueError("drug_name must be a non-empty string")
    if not chem_smiles:
        raise ValueError("smiles must be a non-empty string")
    if not conc:
        raise ValueError("concentration must be a non-empty string")
    return f"Drug name: {name}\nDrug SMILES: {chem_smiles}\nConcentration: {conc}"


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: npt.NDArray[np.float32],
    baseline: npt.NDArray[np.float32],
    k: int = 1000,
) -> str:
    """Construct the exact CellGemma Stage 1 prompt."""
    source_str = top_genes(ctrl_expr, genes, k=k)
    mean_str = top_genes(baseline, genes, k=k)
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text.strip()}\n\n"
        f"Source: {source_str}\n\n"
        f"Mean Global prediction: {mean_str}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap a CellGemma prompt in the non-conversational Gemma 4 turn template."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_residual_tokens(
    text: str,
    gene_to_idx: Mapping[str, int],
) -> tuple[list[str], list[str]]:
    """Parse `+GENE` and `-GENE` tokens, preserving first-occurrence rank order."""
    up: list[str] = []
    down: list[str] = []
    seen_genes: set[str] = set()

    for raw_tok in text.split():
        if len(raw_tok) < 2:
            continue
        prefix, gene = raw_tok[0], raw_tok[1:].upper()
        if gene not in gene_to_idx or gene in seen_genes:
            continue
        if prefix == "+":
            seen_genes.add(gene)
            up.append(gene)
        elif prefix == "-":
            seen_genes.add(gene)
            down.append(gene)

    return up, down
