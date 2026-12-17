from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cellgemma_bench.preprocessing import (
    CYTOKINE_TO_HGNC,
    NON_CYTOKINE_STIMULI,
    parse_sample_metadata,
    pseudobulk_and_normalize,
)

FIXTURE_METADATA = Path(__file__).parent / "fixtures" / "GSE327907_sample_metadata.tsv.gz"


def test_stimulus_mappings_cover_gse327907_conditions() -> None:
    expected_cytokines = {"IFNa", "TNFa", "IL1B", "IL2", "IL4", "IL10", "TGFb1"}
    expected_complex = {"LPS", "CD3", "Cytostim", "BCS"}
    assert set(CYTOKINE_TO_HGNC.keys()) == expected_cytokines
    assert set(NON_CYTOKINE_STIMULI) == expected_complex


def test_parse_sample_metadata_real_fixture() -> None:
    df = parse_sample_metadata(FIXTURE_METADATA)
    assert df["donor"].nunique() == 12
    assert set(df["batch"].unique()) == {"A", "B"}
    assert df.loc[df["batch"] == "A", "donor"].nunique() == 6
    assert df.loc[df["batch"] == "B", "donor"].nunique() == 6
    expected_treatments = {"Baseline"} | set(CYTOKINE_TO_HGNC) | set(NON_CYTOKINE_STIMULI)
    assert set(df["treatment"].unique()) == expected_treatments
    # Multi-well duplicates from Parse loading table must be deduplicated cleanly.
    assert df["sample_name"].is_unique


def test_parse_sample_metadata_missing_columns_raises(tmp_path: Path) -> None:
    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("sample_name\tdonor\nS1\t464\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required metadata columns"):
        parse_sample_metadata(bad_tsv)


def test_pseudobulk_and_normalize_exact_math() -> None:
    counts = sparse.csr_matrix(
        np.array(
            [
                [1.0, 2.0, 0.0, 5.0],
                [3.0, 2.0, 0.0, 1.0],
                [0.0, 4.0, 6.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    cell_meta = pd.DataFrame(
        {
            "donor": ["464", "464", "464"],
            "cell_type": ["mono", "mono", "mono"],
            "treatment": ["Baseline", "Baseline", "IFNa"],
        }
    )
    genes = ["ifng", "cd14", "cxcl10", "noncoding_x"]
    result = pseudobulk_and_normalize(
        counts=counts,
        cell_metadata=cell_meta,
        gene_names=genes,
        protein_coding_genes=["IFNG", "CD14", "CXCL10"],
        target_sum=1e4,
    )
    assert result.genes == ["IFNG", "CD14", "CXCL10"]
    assert len(result.obs) == 2

    # Baseline sums across 2 cells: [4, 4, 0] -> total 8 -> scaled to 1e4: [5000, 5000, 0]
    base_row = result.obs.index[result.obs["treatment"] == "Baseline"][0]
    expected_base = np.log1p(np.array([5000.0, 5000.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(result.expression[base_row], expected_base, rtol=1e-5)

    # IFNa cell: [0, 4, 6] -> total 10 -> scaled to 1e4: [0, 4000, 6000]
    ifna_row = result.obs.index[result.obs["treatment"] == "IFNa"][0]
    expected_ifna = np.log1p(np.array([0.0, 4000.0, 6000.0], dtype=np.float32))
    np.testing.assert_allclose(result.expression[ifna_row], expected_ifna, rtol=1e-5)


def test_pseudobulk_zero_library_raises() -> None:
    counts = np.zeros((2, 3), dtype=np.float32)
    cell_meta = pd.DataFrame(
        {
            "donor": ["464", "464"],
            "cell_type": ["mono", "mono"],
            "treatment": ["Baseline", "Baseline"],
        }
    )
    with pytest.raises(ValueError, match="zero or non-finite total counts"):
        pseudobulk_and_normalize(
            counts=counts,
            cell_metadata=cell_meta,
            gene_names=["G1", "G2", "G3"],
        )

    nan_counts = np.array([[np.nan, 1.0, 2.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        pseudobulk_and_normalize(
            counts=nan_counts,
            cell_metadata=cell_meta.iloc[:1],
            gene_names=["G1", "G2", "G3"],
        )

    neg_counts = np.array([[-1.0, 5.0, 2.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="negative"):
        pseudobulk_and_normalize(
            counts=neg_counts,
            cell_metadata=cell_meta.iloc[:1],
            gene_names=["G1", "G2", "G3"],
        )

    with pytest.raises(ValueError, match="target_sum must be finite"):
        pseudobulk_and_normalize(
            counts=np.ones((1, 3), dtype=np.float32),
            cell_metadata=cell_meta.iloc[:1],
            gene_names=["G1", "G2", "G3"],
            target_sum=float("nan"),
        )

    bad_meta = pd.DataFrame({"donor": [np.nan], "cell_type": ["mono"], "treatment": ["Baseline"]})
    with pytest.raises(ValueError, match="missing values"):
        pseudobulk_and_normalize(
            counts=np.ones((1, 3), dtype=np.float32),
            cell_metadata=bad_meta,
            gene_names=["G1", "G2", "G3"],
        )

    # COO sparse input + duplicate protein_coding_genes deduplication
    coo = sparse.coo_matrix(np.array([[2.0, 8.0]], dtype=np.float32))
    dedup_res = pseudobulk_and_normalize(
        counts=coo,
        cell_metadata=cell_meta.iloc[:1],
        gene_names=["G1", "G2"],
        protein_coding_genes=["g1", "G1", "g2"],
        target_sum=10.0,
    )
    assert dedup_res.genes == ["G1", "G2"]
    np.testing.assert_allclose(
        dedup_res.expression[0],
        np.log1p(np.array([2.0, 8.0], dtype=np.float32)),
        rtol=1e-6,
    )
