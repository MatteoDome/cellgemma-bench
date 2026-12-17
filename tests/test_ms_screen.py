from __future__ import annotations

import gzip
import json
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cellgemma_bench.decoder import ExpressionDecoder
from cellgemma_bench.ms_screen import (
    COMPLEMENT_C1Q_GENES,
    DEFAULT_MS_DRUG_PANEL,
    DRUG_PANELS,
    HOMEOSTATIC_MICROGLIA_GENES,
    PANEL_A_TOP_ANCHORS,
    PANEL_B_ANCHORED_DRUG_PANEL,
    PANEL_B_MS_DRUG_PANEL,
    PYROPTOSIS_GENES,
    TNF_AXIS_GENES,
    classify_diagnosis_values,
    compute_reversal_axis,
    score_drug_reversal,
)
from cellgemma_bench.prompting import format_drug_perturbation


def _reject_nan(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} forbidden")


def test_format_drug_perturbation_and_panel_integrity() -> None:
    formatted = format_drug_perturbation("Tolebrutinib", "C=CC(=O)N1CCCC1", "0.5 uM")
    assert formatted == (
        "Drug name: Tolebrutinib\n"
        "Drug SMILES: C=CC(=O)N1CCCC1\n"
        "Concentration: 0.5 uM"
    )
    with pytest.raises(ValueError, match="drug_name"):
        format_drug_perturbation("   ", "CCO", "1.0 uM")
    with pytest.raises(ValueError, match="smiles"):
        format_drug_perturbation("DrugA", "", "1.0 uM")
    with pytest.raises(ValueError, match="concentration"):
        format_drug_perturbation("DrugA", "CCO", "  ")

    assert len(DEFAULT_MS_DRUG_PANEL) == 17
    names = [cand.name for cand in DEFAULT_MS_DRUG_PANEL]
    assert len(set(names)) == len(names)
    assert {"Clemastine", "Lenalidomide", "Tolebrutinib", "Dimethyl fumarate"}.issubset(names)
    for cand in DEFAULT_MS_DRUG_PANEL:
        assert cand.pubchem_cid > 0
        assert cand.smiles.isascii() and len(cand.smiles) > 0
        assert cand.concentration.isascii() and len(cand.concentration) > 0


def test_classify_diagnosis_values_avoids_substring_false_positives() -> None:
    ms_hits, ctrl_hits = classify_diagnosis_values(
        ["MS", "RRMS", "Non-MS", "MS_ctrl", "Healthy_Control", "IIH", "Multiple Sclerosis"]
    )
    assert ms_hits == ["MS", "Multiple Sclerosis", "RRMS"]
    assert ctrl_hits == ["Healthy_Control", "IIH", "MS_ctrl", "Non-MS"]


def test_compute_reversal_axis_validation() -> None:
    inflamed = np.array([4.0, 1.0, 2.0], dtype=np.float32)
    homeostatic = np.array([1.0, 3.5, 2.0], dtype=np.float32)
    rev = compute_reversal_axis(inflamed, homeostatic)
    np.testing.assert_allclose(rev, np.array([-3.0, 2.5, 0.0], dtype=np.float32))

    with pytest.raises(ValueError, match="zero L2 norm"):
        compute_reversal_axis(inflamed, inflamed.copy())
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_reversal_axis(inflamed, np.array([1.0, 2.0], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        compute_reversal_axis(
            np.array([np.nan, 1.0], dtype=np.float32),
            np.array([1.0, 2.0], dtype=np.float32),
        )


def test_score_drug_reversal_alignment_and_safety_flags() -> None:
    genes = [
        *HOMEOSTATIC_MICROGLIA_GENES,
        *PYROPTOSIS_GENES,
        *TNF_AXIS_GENES,
        "BG1",
        "BG2",
    ]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    reversal = np.zeros(len(genes), dtype=np.float32)
    for g in HOMEOSTATIC_MICROGLIA_GENES:
        reversal[gene_to_idx[g]] = 2.0
    for g in PYROPTOSIS_GENES + TNF_AXIS_GENES:
        reversal[gene_to_idx[g]] = -1.5

    mean_shift = np.full(len(genes), 0.1, dtype=np.float32)
    mean_shift[0] = -0.1

    clean_pred = np.zeros(len(genes), dtype=np.float32)
    for g in HOMEOSTATIC_MICROGLIA_GENES:
        clean_pred[gene_to_idx[g]] = 2.0
    for g in PYROPTOSIS_GENES:
        clean_pred[gene_to_idx[g]] = -1.5
    clean_score = score_drug_reversal(clean_pred, reversal, genes, mean_shift, top_k=6)
    assert clean_score["reversal_pearson"] > 0.7
    assert clean_score["reversal_cosine"] > 0.7
    assert clean_score["delta_vs_mean_shift"] > 0.7
    assert clean_score["pyroptosis_flag"] is False
    assert clean_score["tnf_suppression_flag"] is False

    pyro_pred = np.zeros(len(genes), dtype=np.float32)
    for g in PYROPTOSIS_GENES:
        pyro_pred[gene_to_idx[g]] = 1.2
    pyro_score = score_drug_reversal(pyro_pred, reversal, genes, mean_shift, top_k=6)
    assert pyro_score["reversal_pearson"] < 0.0
    assert pyro_score["pyroptosis_flag"] is True
    assert pyro_score["pyroptosis_n_elevated"] == len(PYROPTOSIS_GENES)

    tnf_pred = np.zeros(len(genes), dtype=np.float32)
    for g in TNF_AXIS_GENES:
        tnf_pred[gene_to_idx[g]] = -0.8
    tnf_score = score_drug_reversal(tnf_pred, reversal, genes, mean_shift, top_k=6)
    assert tnf_score["tnf_suppression_flag"] is True

    no_marker_genes = [f"G{i}" for i in range(len(genes))]
    no_marker_score = score_drug_reversal(
        clean_pred, reversal, no_marker_genes, mean_shift, top_k=6
    )
    assert no_marker_score["pyroptosis_mean_lfc"] is None
    assert no_marker_score["tnf_axis_mean_lfc"] is None
    assert no_marker_score["homeostatic_microglia_mean_lfc"] is None
    assert no_marker_score["dam_gpnmb_mean_lfc"] is None
    assert no_marker_score["pyroptosis_n_genes"] == 0


def test_h5ad_ingestion_scanpy_raw_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import run_ms_phase2 as p2

    class _FakeFile:
        def close(self) -> None:
            pass

    class _FakeRaw:
        def __init__(self, x_mat: np.ndarray, var_names: list[str]) -> None:
            self.X = x_mat
            self.var_names = var_names
            self.n_vars = len(var_names)

    class _FakeAnnData:
        def __init__(
            self,
            x_mat: np.ndarray,
            obs: pd.DataFrame,
            var_names: list[str],
            layers: dict[str, np.ndarray] | None = None,
            raw: _FakeRaw | None = None,
        ) -> None:
            self.X = x_mat
            self.obs = obs
            self.var_names = var_names
            self.layers = layers or {}
            self.raw = raw
            self.n_obs = len(obs)
            self.n_vars = len(var_names)
            self.isbacked = False
            self.file = _FakeFile()

        def __getitem__(self, mask: np.ndarray) -> _FakeAnnData:
            return _FakeAnnData(
                x_mat=self.X[mask],
                obs=self.obs.loc[mask].reset_index(drop=True),
                var_names=self.var_names,
                layers={k: v[mask] for k, v in self.layers.items()},
                raw=_FakeRaw(self.raw.X[mask], self.raw.var_names) if self.raw else None,
            )

    genes = [f"GENE{i:04d}" for i in range(520)]
    n_cells = 60
    obs_df = pd.DataFrame(
        {
            "diagnosis": ["MS"] * 25 + ["Control"] * 25 + ["MS"] * 5 + ["Control"] * 5,
            "cell_type": ["Myeloid"] * 50 + ["NA"] * 5 + ["nan"] * 5,
        }
    )

    # Case 1: Standard Scanpy layout - log1p floats in raw.X, scaled negative HVG X
    rng = np.random.default_rng(7)
    raw_log1p = rng.uniform(0.0, 5.0, size=(n_cells, len(genes))).astype(np.float32)
    scaled_x = rng.normal(0.0, 1.0, size=(n_cells, 10)).astype(np.float32)
    scanpy_ad = _FakeAnnData(
        x_mat=scaled_x,
        obs=obs_df.copy(),
        var_names=genes[:10],
        raw=_FakeRaw(raw_log1p, genes),
    )

    # Case 2: Raw integer counts in layers['counts']
    counts_mat = rng.integers(0, 20, size=(n_cells, len(genes))).astype(np.float32)
    counts_ad = _FakeAnnData(
        x_mat=scaled_x,
        obs=obs_df.copy(),
        var_names=genes,
        layers={"counts": counts_mat},
    )

    # Case 3: Non-integer layers['counts'] must fail explicitly
    bad_counts_ad = _FakeAnnData(
        x_mat=scaled_x,
        obs=obs_df.copy(),
        var_names=genes,
        layers={"counts": raw_log1p},
    )

    # Case 4: Un-logged linear normalized floats (> 30.0) in raw.X must fail
    linear_ad = _FakeAnnData(
        x_mat=scaled_x,
        obs=obs_df.copy(),
        var_names=genes[:10],
        raw=_FakeRaw(raw_log1p * 50.0 + 0.1, genes),
    )

    ad_registry = {
        str(tmp_path / "scanpy.h5ad"): scanpy_ad,
        str(tmp_path / "counts.h5ad"): counts_ad,
        str(tmp_path / "bad_counts.h5ad"): bad_counts_ad,
        str(tmp_path / "linear.h5ad"): linear_ad,
    }
    fake_mod = types.SimpleNamespace(
        read_h5ad=lambda path, backed=None: ad_registry[str(path)]
    )
    monkeypatch.setitem(sys.modules, "anndata", fake_mod)

    comps, out_genes, info = p2._load_h5ad_compartments(
        tmp_path / "scanpy.h5ad",
        diagnosis_col="diagnosis",
        ms_values=["MS"],
        control_values=["Control"],
        protein_coding_genes=genes,
        cell_type_col="cell_type",
        min_cells_per_group=5,
    )
    assert info["normalization_mode"] == "raw.X:precomputed_log1p_mean"
    assert info["ms_values"] == ["MS"]
    assert info["control_values"] == ["Control"]
    assert list(comps.keys()) == ["Myeloid"]
    assert "NA" not in comps and "nan" not in comps
    assert len(out_genes) == len(genes)

    comps_cnt, _, info_cnt = p2._load_h5ad_compartments(
        tmp_path / "counts.h5ad",
        diagnosis_col="diagnosis",
        ms_values=["MS"],
        control_values=["Control"],
        protein_coding_genes=genes,
        cell_type_col="cell_type",
        min_cells_per_group=5,
    )
    assert info_cnt["normalization_mode"] == "layers['counts']:raw_counts_to_log1p_1e4"
    assert list(comps_cnt.keys()) == ["Myeloid"]

    with pytest.raises(ValueError, match="layers\\['counts'\\]"):
        p2._load_h5ad_compartments(
            tmp_path / "bad_counts.h5ad",
            diagnosis_col="diagnosis",
            ms_values=["MS"],
            control_values=["Control"],
            protein_coding_genes=genes,
            cell_type_col="cell_type",
        )

    with pytest.raises(ValueError, match="un-logged"):
        p2._load_h5ad_compartments(
            tmp_path / "linear.h5ad",
            diagnosis_col="diagnosis",
            ms_values=["MS"],
            control_values=["Control"],
            protein_coding_genes=genes,
            cell_type_col="cell_type",
        )

    p2._inspect_h5ad(tmp_path / "scanpy.h5ad")
    captured = capsys.readouterr().out
    assert "raw.X stats:" in captured
    assert "X stats:" in captured


def test_phase2_checkpoint_resume_signature_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import run_ms_phase2 as p2

    compartments, genes, mean_deltas = p2._generate_synthetic_ms_cohort()
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16]).eval()
    drugs = p2._select_drugs("Dimethyl fumarate,Tolebrutinib")
    out_dir = tmp_path / "p2_ckpt"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate 1 drug prediction; only the 2nd drug should invoke Stage 1 generation.
    expected_sig = {
        "model_id": "google/cellgemma-e4b",
        "decoder_dataset": "tahoe",
        "cohort": None,
        "ms_values": None,
        "control_values": None,
        "n_genes": len(genes),
        "load_in_4bit": False,
        "dtype": "auto",
        "max_new_tokens": 256,
        "temperature": 0.7,
        "seed": None,
        "compartments": sorted(compartments.keys()),
        "drugs": [d.name for d in drugs],
    }
    ckpt_file = out_dir / "stage1_drug_predictions.jsonl"
    ckpt_file.write_text(
        json.dumps(
            {
                "compartment": "myeloid_csf",
                "drug_name": "Dimethyl fumarate",
                "residual_text": "+P2RY12 -NLRP3",
                "run_signature": expected_sig,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    seen: list[tuple[str, str]] = []

    def fake_gen(
        prompts_with_keys: list[tuple[tuple[str, str], str]],
        **kwargs: object,
    ) -> dict[tuple[str, str], str]:
        out: dict[tuple[str, str], str] = {}
        on_item = kwargs.get("on_item")
        for key, _prompt in prompts_with_keys:
            seen.append(key)
            txt = "+TMEM119 -CASP1"
            out[key] = txt
            if callable(on_item):
                on_item(key, txt)
        return out

    monkeypatch.setattr("cellgemma_bench.inference.generate_stage1_residuals", fake_gen)
    summary = p2.run_ms_screen(
        compartments=compartments,
        genes=genes,
        mean_deltas=mean_deltas,
        decoder=decoder,
        drugs=drugs,
        output_dir=out_dir,
        synthetic_smoke=False,
        run_model=True,
        max_new_tokens=256,
        top_k=6,
    )
    assert len(summary) == 2
    assert seen == [("myeloid_csf", "Tolebrutinib")]
    assert len(ckpt_file.read_text(encoding="utf-8").splitlines()) == 2

    # Mismatched run_signature must fail fast
    with pytest.raises(ValueError, match="run_signature"):
        p2.run_ms_screen(
            compartments=compartments,
            genes=genes,
            mean_deltas=mean_deltas,
            decoder=decoder,
            drugs=p2._select_drugs("Dimethyl fumarate"),
            output_dir=out_dir,
            synthetic_smoke=False,
            run_model=True,
            max_new_tokens=256,
            top_k=6,
        )

    # Missing gene in mean_deltas must raise KeyError instead of silent 0.0
    bad_means = {k: v for k, v in mean_deltas.items() if k != genes[0]}
    with pytest.raises(KeyError, match="missing"):
        p2.run_ms_screen(
            compartments=compartments,
            genes=genes,
            mean_deltas=bad_means,
            decoder=decoder,
            drugs=drugs,
            output_dir=tmp_path / "bad_means",
            synthetic_smoke=True,
        )

    with pytest.raises(ValueError, match="Unknown drug"):
        p2._select_drugs("NonexistentDrug")
    with pytest.raises(ValueError, match="cannot be combined"):
        p2.main(["--synthetic-smoke", "--run-model", "--output-dir", str(tmp_path / "x")])
    with pytest.raises(ValueError, match="cannot be combined"):
        p2.main(["--synthetic-smoke", "--decoder-dir", str(tmp_path / "d")])
    with pytest.raises(ValueError, match="cannot be combined"):
        p2.main(["--synthetic-smoke", "--predictions-jsonl", str(tmp_path / "p.jsonl")])


def test_run_ms_phase2_synthetic_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script = repo_root / "scripts" / "run_ms_phase2.py"
    out_dir = tmp_path / "phase2_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    summary = pd.read_csv(out_dir / "ms_drug_screen_summary.csv")
    assert len(summary) == len(DEFAULT_MS_DRUG_PANEL)
    assert {
        "compartment",
        "drug_name",
        "reversal_pearson",
        "delta_vs_mean_shift",
        "pyroptosis_flag",
        "tnf_suppression_flag",
    }.issubset(summary.columns)

    clem_row = summary.loc[summary["drug_name"] == "Clemastine"].iloc[0]
    assert bool(clem_row["pyroptosis_flag"]) is True
    len_row = summary.loc[summary["drug_name"] == "Lenalidomide"].iloc[0]
    assert bool(len_row["tnf_suppression_flag"]) is True

    raw_json = (out_dir / "ms_drug_screen_results.json").read_text(encoding="utf-8")
    payload = json.loads(raw_json, parse_constant=_reject_nan)
    assert payload["evidence_level"] == "computational_hypothesis_only"
    assert len(payload["rows"]) == len(DEFAULT_MS_DRUG_PANEL)


def test_gse179427_loaders_and_micro_polish(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_ms_phase2 as p2

    # 1. _clean_obs_strings normalizes pd.NA / None to ""
    obs_arr = p2._clean_obs_strings(pd.Series(["MS", pd.NA, None, " control "], dtype=object))
    assert obs_arr.tolist() == ["MS", "", "", "control"]

    # 2. _sample_matrix_stats handles all-NaN dense and sparse slices without RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nan_dense = np.full((3, 4), np.nan, dtype=np.float32)
        stats_dense = p2._sample_matrix_stats(nan_dense)
        assert stats_dense["all_finite"] is False
        assert stats_dense["min"] == 0.0
        assert stats_dense["max"] == 0.0
        from scipy import sparse

        nan_sparse = sparse.csr_matrix(nan_dense)
        stats_sparse = p2._sample_matrix_stats(nan_sparse)
        assert stats_sparse["all_finite"] is False
        assert stats_sparse["min"] == 0.0
        assert stats_sparse["max"] == 0.0
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == []

    # 3. _parse_hgnc_ensembl_map parses Ensembl IDs (version stripped) -> upper symbol
    hgnc_path = tmp_path / "hgnc_complete_set.txt"
    hgnc_path.write_text(
        "\t".join(["hgnc_id", "symbol", "ensembl_gene_id", "locus_group"])
        + "\n"
        + "\t".join(["HGNC:1", "p2ry12", "ENSG00000169313.12", "protein-coding gene"])
        + "\n"
        + "\t".join(["HGNC:2", "nlrp3", "ENSG00000162711", "protein-coding gene"])
        + "\n"
        + "\t".join(["HGNC:3", "tnf", "ENSG00000232810", "protein-coding gene"])
        + "\n"
        + "\t".join(["HGNC:4", "bad_empty", "", "protein-coding gene"])
        + "\n",
        encoding="utf-8",
    )
    ens_map = p2._parse_hgnc_ensembl_map(hgnc_path)
    assert ens_map == {
        "ENSG00000169313": "P2RY12",
        "ENSG00000162711": "NLRP3",
        "ENSG00000232810": "TNF",
    }

    # 4. _parse_gse179427_human_metadata keeps Homo sapiens only & normalizes LESION -> Lesion
    matrix_path = tmp_path / "GSE179427-GPL18573_series_matrix.txt.gz"
    with gzip.open(matrix_path, "wt", encoding="utf-8") as fh:
        fh.write(
            '!Sample_title\t"C_1"\t"N_1"\t"L_1"\t"M_1"\n'
            '!Sample_organism_ch1\t"Homo sapiens"\t"Homo sapiens"\t'
            '"Homo sapiens"\t"Mus musculus"\n'
            '!Sample_characteristics_ch1\t"age: 50"\t"age: 55"\t"age: 60"\t"age: 10"\n'
            '!Sample_characteristics_ch1\t"group: Control"\t"group: NAWM"\t'
            '"group: LESION"\t"group: Control"\n'
        )
    meta = p2._parse_gse179427_human_metadata(matrix_path)
    assert meta == {"C_1": "Control", "N_1": "NAWM", "L_1": "Lesion"}
    assert "M_1" not in meta

    # 5. _load_gse179427_compartments: 3-group CSV, Ensembl version stripping, 1 empty cell ok
    counts_path = tmp_path / "GSE179427_countmtx.csv.gz"
    with gzip.open(counts_path, "wt", encoding="utf-8") as fh:
        fh.write(
            ";C_1;N_1;L_1\n"
            "ENSG00000169313.5;100;50;10\n"
            "ENSG00000162711.2;10;40;120\n"
            "ENSG00000232810;20;30;80\n"
            "ENSG00000000003.1;10;;20\n"
            "ENSG00000999999;5;5;5\n"
        )

    p2._inspect_gse179427(
        counts_csv_gz=counts_path,
        series_matrix_gz=matrix_path,
        hgnc_tsv=hgnc_path,
        protein_coding_genes=["P2RY12", "NLRP3", "TNF", "MISSING_GENE"],
    )
    inspect_out = capsys.readouterr().out
    assert "Malformed rows dropped: 1" in inspect_out
    assert "Decoder gene overlap: 3 / 4" in inspect_out

    compartments, genes, info = p2._load_gse179427_compartments(
        counts_csv_gz=counts_path,
        series_matrix_gz=matrix_path,
        hgnc_tsv=hgnc_path,
        protein_coding_genes=["P2RY12", "NLRP3", "TNF", "EXTRA_GENE"],
    )
    assert genes == ["P2RY12", "NLRP3", "TNF"]
    assert sorted(compartments.keys()) == [
        "brain_lesion_macrophage",
        "brain_nawm_macrophage",
    ]
    assert info["malformed_rows_dropped"] == 1
    assert info["compartments"]["brain_lesion_macrophage"] == {"MS": 1, "Control": 1}
    assert info["compartments"]["brain_nawm_macrophage"] == {"MS": 1, "Control": 1}
    # Confirm lesion macrophage has lower P2RY12 and higher NLRP3 than Control
    lesion_expr, ctrl_expr = compartments["brain_lesion_macrophage"]
    assert float(lesion_expr[0]) < float(ctrl_expr[0])
    assert float(lesion_expr[1]) > float(ctrl_expr[1])

    # 6. > max_malformed_rows must fail fast
    bad_counts = tmp_path / "bad_countmtx.csv.gz"
    with gzip.open(bad_counts, "wt", encoding="utf-8") as fh:
        fh.write(
            ";C_1;N_1;L_1\n"
            "ENSG00000169313;10;;20\n"
            "ENSG00000162711;10;bad;20\n"
        )
    with pytest.raises(ValueError, match="Too many malformed rows"):
        p2._load_gse179427_compartments(
            counts_csv_gz=bad_counts,
            series_matrix_gz=matrix_path,
            hgnc_tsv=hgnc_path,
            protein_coding_genes=["P2RY12", "NLRP3", "TNF"],
            max_malformed_rows=1,
        )

    # 7. Additional edge cases: duplicate Ensembl->HGNC summation, staggered metadata,
    #    empty allowed_compartments guard, float32 overflow guard, and raw counts > row 1000
    staggered_matrix = tmp_path / "staggered_matrix.txt.gz"
    with gzip.open(staggered_matrix, "wt", encoding="utf-8") as fh:
        fh.write(
            '!Sample_title\t"C_1"\t"N_1"\t"L_1"\n'
            '!Sample_organism_ch1\t"Homo sapiens"\t"Homo sapiens"\t"Homo sapiens"\n'
            '!Sample_characteristics_ch1\t"group: Control"\t""\t""\n'
            '!Sample_characteristics_ch1\t""\t"group: NAWM"\t"group: Lesion"\n'
        )
    assert p2._parse_gse179427_human_metadata(staggered_matrix) == {
        "C_1": "Control",
        "N_1": "NAWM",
        "L_1": "Lesion",
    }

    hgnc_dup = tmp_path / "hgnc_dup.txt"
    hgnc_dup.write_text(
        "hgnc_id\tsymbol\tensembl_gene_id\n"
        "HGNC:1\tP2RY12\tENSG00000169313\n"
        "HGNC:1B\tP2RY12\tENSG00000169314\n"
        "HGNC:2\tNLRP3\tENSG00000162711\n",
        encoding="utf-8",
    )
    dup_counts = tmp_path / "dup_counts.csv.gz"
    with gzip.open(dup_counts, "wt", encoding="utf-8") as fh:
        fh.write(
            ";C_1;N_1;L_1\n"
            "ENSG00000169313;10;20;30\n"
            "ENSG00000169314;40;10;5\n"
            "ENSG00000162711;5;15;25\n"
        )
    _, _, _, summed_mat, _ = p2._read_gse179427_counts(
        counts_csv_gz=dup_counts,
        series_matrix_gz=staggered_matrix,
        hgnc_tsv=hgnc_dup,
        protein_coding_genes=["P2RY12", "NLRP3"],
    )
    assert summed_mat[:, 0].tolist() == [50.0, 30.0, 35.0]

    with pytest.raises(ValueError, match="allowed_compartments must not be empty"):
        p2._load_gse179427_compartments(
            counts_csv_gz=dup_counts,
            series_matrix_gz=staggered_matrix,
            hgnc_tsv=hgnc_dup,
            protein_coding_genes=["P2RY12", "NLRP3"],
            allowed_compartments=[],
        )

    overflow_counts = tmp_path / "overflow_counts.csv.gz"
    with gzip.open(overflow_counts, "wt", encoding="utf-8") as fh:
        fh.write(";C_1;N_1;L_1\nENSG00000169313;1e39;10;10\n")
    with pytest.raises(ValueError, match="exceeds float32 max"):
        p2._load_gse179427_compartments(
            counts_csv_gz=overflow_counts,
            series_matrix_gz=staggered_matrix,
            hgnc_tsv=hgnc_dup,
            protein_coding_genes=["P2RY12"],
        )

    # Raw count matrix invalid values past row 1000 must raise instead of producing NaN
    n_cells = 1100
    genes_505 = [f"G{i}" for i in range(505)]
    bad_mat = np.ones((n_cells, len(genes_505)), dtype=np.float32)
    bad_mat[1050, 0] = -1000.0
    obs_1100 = pd.DataFrame(
        {
            "diagnosis": ["MS" if i % 2 == 0 else "Control" for i in range(n_cells)],
            "cell_type": ["Mono"] * n_cells,
        }
    )

    class _FakeRawH5ad:
        def __init__(self) -> None:
            self.X = bad_mat
            self.layers = {"counts": bad_mat}
            self.raw = None
            self.obs = obs_1100
            self.var_names = genes_505
            self.n_obs = n_cells
            self.n_vars = len(genes_505)
            self.isbacked = False
            self.file = None

        def __getitem__(self, mask: Any) -> _FakeRawH5ad:
            sub = _FakeRawH5ad()
            sub.X = self.X[mask]
            sub.layers = {"counts": self.layers["counts"][mask]}
            sub.obs = self.obs.loc[mask].reset_index(drop=True)
            sub.n_obs = len(sub.obs)
            return sub

    fake_mod = types.SimpleNamespace(read_h5ad=lambda *a, **kw: _FakeRawH5ad())
    monkeypatch.setitem(sys.modules, "anndata", fake_mod)
    with pytest.raises(ValueError, match="past preview window"):
        p2._load_h5ad_compartments(
            h5ad_path=tmp_path / "dummy.h5ad",
            diagnosis_col="diagnosis",
            ms_values=["MS"],
            control_values=["Control"],
            protein_coding_genes=genes_505,
            cell_type_col="cell_type",
        )

    # 8. Kaggle Phase 2 notebook checks Cohort 2 & HGNC + GPU screen locked schema
    nb_raw = (repo_root / "notebooks" / "run_ms_phase2_kaggle.ipynb").read_text(encoding="utf-8")
    assert nb_raw.isascii()
    nb_p2 = json.loads(nb_raw)
    assert nb_p2["nbformat"] == 4
    assert all(isinstance(c.get("id"), str) and c["id"] for c in nb_p2["cells"])
    assert len({c["id"] for c in nb_p2["cells"]}) == len(nb_p2["cells"])
    assert "GSE179427" in nb_raw
    assert "hgnc_complete_set.txt" in nb_raw
    assert "RUN_SCREEN = True" in nb_raw
    assert "Disease_Status" in nb_raw
    assert "Celltype.Lev1.manuscript" in nb_raw
    assert "kaggle_constraints.txt" in nb_raw


def test_panel_b_complement_c1q_and_kaggle_notebook(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    panel_a_names = {cand.name for cand in DEFAULT_MS_DRUG_PANEL}
    panel_b_names = [cand.name for cand in PANEL_B_MS_DRUG_PANEL]
    assert len(PANEL_B_MS_DRUG_PANEL) == 22
    assert len(set(panel_b_names)) == 22
    assert panel_a_names.isdisjoint(panel_b_names)
    assert len(DRUG_PANELS["all"]) == 39

    neg_controls = [cand for cand in PANEL_B_MS_DRUG_PANEL if cand.category == "negative_control"]
    assert len(neg_controls) == 5
    for cand in PANEL_B_MS_DRUG_PANEL:
        assert cand.pubchem_cid > 0
        assert cand.smiles.strip()
        assert cand.concentration.strip()

    # Check Complement C1q scoring metric directly
    genes = [*COMPLEMENT_C1Q_GENES, "GENE_X", "GENE_Y"]
    reversal_vec = np.array([-1.0, -1.0, -1.0, 0.5, 0.2], dtype=np.float32)
    mean_shift = np.array([0.05, 0.05, 0.05, 0.0, 0.0], dtype=np.float32)
    pred_delta = np.array([-0.4, -0.6, -0.2, 0.3, 0.1], dtype=np.float32)
    scored = score_drug_reversal(
        pred_delta=pred_delta,
        reversal_vec=reversal_vec,
        genes=genes,
        mean_shift_delta=mean_shift,
        top_k=3,
    )
    assert scored["complement_c1q_n_genes"] == 3
    assert scored["complement_c1q_mean_lfc"] == pytest.approx(-0.4, abs=1e-6)

    # CLI synthetic smoke with --drug-panel panel_b
    out_dir = tmp_path / "panel_b_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_ms_phase2.py"),
            "--synthetic-smoke",
            "--drug-panel",
            "panel_b",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary_df = pd.read_csv(out_dir / "ms_drug_screen_summary.csv")
    assert len(summary_df) == 22
    assert "complement_c1q_mean_lfc" in summary_df.columns
    assert int((summary_df["category"] == "negative_control").sum()) == 5
    payload = json.loads((out_dir / "ms_drug_screen_results.json").read_text(encoding="utf-8"))
    assert payload["cohort_info"]["drug_panel"] == "panel_b"

    # Anchored Panel B registry checks
    anchored = DRUG_PANELS["panel_b_anchored"]
    assert anchored == PANEL_B_ANCHORED_DRUG_PANEL
    assert len(anchored) == 26
    assert len({c.name for c in anchored}) == 26
    assert [c.name for c in anchored[:4]] == list(PANEL_A_TOP_ANCHORS)
    assert int(sum(1 for c in anchored if c.category == "negative_control")) == 5

    # Panel B Kaggle notebook checks
    nb_path = repo_root / "notebooks" / "run_ms_phase2_panelb_kaggle.ipynb"
    nb_raw = nb_path.read_text(encoding="utf-8")
    assert nb_raw.isascii()
    nb_obj = json.loads(nb_raw)
    assert nb_obj["nbformat"] == 4
    assert all(isinstance(c.get("id"), str) and c["id"] for c in nb_obj["cells"])
    assert len({c["id"] for c in nb_obj["cells"]}) == len(nb_obj["cells"])
    for expected in (
        "GSE163005",
        "ftp.ncbi.nlm.nih.gov",
        "panel_b_anchored",
        "mono1,CD8",
        "--gse163005-dir",
        "kaggle_constraints.txt",
        "--load-in-4bit",
        "float32",
        "complement_c1q_mean_lfc",
    ):
        assert expected in nb_raw


def test_compartments_npz_loader_and_cli(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_ms_phase2 as p2

    genes = np.array(["C1QA", "P2RY12", "NLRP3", "TNF", "EXTRA"])
    compartments = np.array(["Mono", "CD8 T"])
    ms_expr = np.array(
        [[2.0, 0.5, 3.0, 2.5, 1.0], [1.5, 1.0, 2.0, 3.0, 1.0]], dtype=np.float32
    )
    ctrl_expr = np.array(
        [[1.0, 2.5, 0.5, 0.8, 1.0], [1.0, 2.0, 0.5, 0.7, 1.0]], dtype=np.float32
    )
    meta_json = json.dumps({"cohort": "Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad"})

    npz_path = tmp_path / "csf.npz"
    np.savez_compressed(
        npz_path,
        genes=genes,
        compartments=compartments,
        ms_expr=ms_expr,
        ctrl_expr=ctrl_expr,
        metadata_json=np.array(meta_json),
    )

    loaded, matched_genes, info = p2._load_compartments_npz(
        npz_path=npz_path,
        protein_coding_genes=["TNF", "C1QA", "P2RY12", "NLRP3", "MISSING"],
        allowed_compartments=["Mono"],
    )
    assert matched_genes == ["TNF", "C1QA", "P2RY12", "NLRP3"]
    assert list(loaded.keys()) == ["Mono"]
    assert info["matched_genes"] == 4
    assert info["cohort"] == "Muenster_Human_CSF_toscanpy_Apr23_2021.h5ad"
    assert loaded["Mono"][0].tolist() == pytest.approx([2.5, 2.0, 0.5, 3.0], abs=1e-6)

    with pytest.raises(ValueError, match="missing from"):
        p2._load_compartments_npz(
            npz_path=npz_path,
            protein_coding_genes=["TNF", "C1QA"],
            allowed_compartments=["Unknown"],
        )

    bad_npz = tmp_path / "bad.npz"
    np.savez_compressed(
        bad_npz,
        genes=genes,
        compartments=compartments,
        ms_expr=np.array([[np.nan, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]]),
        ctrl_expr=ctrl_expr,
        metadata_json=np.array(meta_json),
    )
    with pytest.raises(ValueError, match="finite, non-negative, and <= 30.0"):
        p2._load_compartments_npz(bad_npz, protein_coding_genes=["TNF", "C1QA"])

    over_npz = tmp_path / "over_bound.npz"
    np.savez_compressed(
        over_npz,
        genes=genes,
        compartments=compartments,
        ms_expr=np.array([[35.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32),
        ctrl_expr=ctrl_expr,
        metadata_json=np.array(meta_json),
    )
    with pytest.raises(ValueError, match="<= 30.0"):
        p2._load_compartments_npz(over_npz, protein_coding_genes=["TNF", "C1QA"])

    # End-to-end CLI check using local --decoder-dir and --predictions-jsonl
    dec_dir = tmp_path / "dec"
    dec_dir.mkdir()
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16]).eval()
    (dec_dir / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [16, 16]}),
        encoding="utf-8",
    )
    save_file(
        {k: v.clone() for k, v in dec.state_dict().items()},
        str(dec_dir / "model.safetensors"),
    )
    (dec_dir / "mean_delta_global.json").write_text(
        json.dumps({g: 0.05 for g in ["C1QA", "P2RY12", "NLRP3", "TNF"]}),
        encoding="utf-8",
    )
    preds_path = tmp_path / "preds.jsonl"
    preds_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "compartment": "Mono",
                        "drug_name": "Caffeine",
                        "residual_text": "+P2RY12 -C1QA",
                    }
                ),
                json.dumps(
                    {
                        "compartment": "Mono",
                        "drug_name": "Deucravacitinib",
                        "residual_text": "+P2RY12 -C1QA -NLRP3",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "npz_cli_out"
    rc = p2.main(
        [
            "--compartments-npz",
            str(npz_path),
            "--cell-types",
            "Mono",
            "--drugs",
            "Caffeine,Deucravacitinib",
            "--drug-panel",
            "panel_b",
            "--decoder-dir",
            str(dec_dir),
            "--predictions-jsonl",
            str(preds_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    cli_df = pd.read_csv(out_dir / "ms_drug_screen_summary.csv")
    assert len(cli_df) == 2
    assert set(cli_df["drug_name"]) == {"Caffeine", "Deucravacitinib"}


def _write_gz_text(path: Path, text: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def test_gse163005_loader_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import save_file

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import run_ms_phase2 as p2

    gse_dir = tmp_path / "gse163005"
    gse_dir.mkdir()

    # 5 feature rows: duplicate C1QA (rows 1 and 2), TNF (3), P2RY12 (4), UNMAPPED (5)
    features_txt = "\n".join(
        [
            "ENSG0001\tC1QA\tGene Expression",
            "ENSG0002\tC1QA\tGene Expression",
            "ENSG0003\tTNF\tGene Expression",
            "ENSG0004\tP2RY12\tGene Expression",
            "ENSG0005\tUNMAPPED_G\tGene Expression",
        ]
    )
    _write_gz_text(gse_dir / "GSE163005_features.tsv.gz", features_txt + "\n")

    # 7 barcodes: mono1 MS/IIH/COVID/VE, CD8 MS/IIH, plus unannotated BC5
    barcodes = ["BC1", "BC2", "BC3", "BC4", "BC5", "BC6", "BC7"]
    _write_gz_text(gse_dir / "GSE163005_barcodes.tsv.gz", "\n".join(barcodes) + "\n")

    dx_df = pd.DataFrame(
        {
            "": ["BC1", "BC2", "BC3", "BC4", "BC6", "BC7"],
            "x": ["MS", "IIH", "COVID", "MS", "IIH", "VE"],
        }
    )
    dx_df.to_csv(gse_dir / "GSE163005_annotation_dx.csv.gz", index=False)

    cluster_df = pd.DataFrame(
        {
            "": ["BC1", "BC2", "BC3", "BC4", "BC6", "BC7"],
            "x": ["mono1", "mono1", "mono1", "CD8", "CD8", "mono1"],
        }
    )
    cluster_df.to_csv(gse_dir / "GSE163005_annotation_cluster.csv.gz", index=False)

    # MTX coordinate entries (1-based row, col, val): 5 features x 7 barcodes
    # BC1 (mono1, MS): C1QA=3+1=4, TNF=6, UNMAPPED=99 -> total matched common=10
    # BC2 (mono1, IIH): C1QA=2, P2RY12=8 -> total matched common=10
    # BC4 (CD8, MS): TNF=5, P2RY12=5
    # BC6 (CD8, IIH): C1QA=1, P2RY12=9
    # BC3 (COVID), BC5 (unannotated), BC7 (VE) should be ignored in pseudobulk sums
    entries = [
        (1, 1, 3),
        (2, 1, 1),
        (3, 1, 6),
        (5, 1, 99),
        (1, 2, 2),
        (4, 2, 8),
        (1, 3, 50),
        (3, 4, 5),
        (4, 4, 5),
        (1, 5, 40),
        (1, 6, 1),
        (4, 6, 9),
        (3, 7, 30),
    ]
    mtx_lines = [
        "%%MatrixMarket matrix coordinate integer general",
        f"5 7 {len(entries)}",
        *[f"{r} {c} {v}" for r, c, v in entries],
    ]
    _write_gz_text(gse_dir / "GSE163005_matrix.mtx.gz", "\n".join(mtx_lines) + "\n")

    compartments, matched_genes, info = p2._load_gse163005_compartments(
        gse_dir=gse_dir,
        protein_coding_genes=["TNF", "C1QA", "P2RY12", "MISSING"],
        ms_values=("MS",),
        control_values=("IIH",),
        allowed_compartments=("mono1", "CD8"),
        min_cells_per_group=1,
    )
    assert matched_genes == ["TNF", "C1QA", "P2RY12"]
    assert info["cohort"] == "gse163005"
    assert info["n_barcodes_matrix"] == 7
    assert info["n_cells_retained"] == 4
    assert info["nnz_matrix_read"] == len(entries)
    # mono1 MS: TNF=6/10*1e4=6000, C1QA=4/10*1e4=4000, P2RY12=0 -> log1p
    ms_mono1, ctrl_mono1 = compartments["mono1"]
    assert ms_mono1.tolist() == pytest.approx(
        [float(np.log1p(6000.0)), float(np.log1p(4000.0)), 0.0], abs=1e-4
    )
    assert ctrl_mono1.tolist() == pytest.approx(
        [0.0, float(np.log1p(2000.0)), float(np.log1p(8000.0))], abs=1e-4
    )

    with pytest.raises(ValueError, match="Unknown GSE163005 compartments"):
        p2._load_gse163005_compartments(
            gse_dir=gse_dir,
            protein_coding_genes=["TNF", "C1QA"],
            allowed_compartments=("UnknownCluster",),
            min_cells_per_group=1,
        )

    # Reject negative and non-integer counts
    bad_dir = tmp_path / "gse_bad"
    bad_dir.mkdir()
    for fname in (
        "GSE163005_features.tsv.gz",
        "GSE163005_barcodes.tsv.gz",
        "GSE163005_annotation_dx.csv.gz",
        "GSE163005_annotation_cluster.csv.gz",
    ):
        (bad_dir / fname).write_bytes((gse_dir / fname).read_bytes())

    _write_gz_text(
        bad_dir / "GSE163005_matrix.mtx.gz",
        "%%MatrixMarket matrix coordinate real general\n5 7 1\n1 1 -1\n",
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        p2._load_gse163005_compartments(
            gse_dir=bad_dir,
            protein_coding_genes=["TNF", "C1QA"],
            min_cells_per_group=1,
        )

    _write_gz_text(
        bad_dir / "GSE163005_matrix.mtx.gz",
        "%%MatrixMarket matrix coordinate real general\n5 7 1\n1 1 1.5\n",
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        p2._load_gse163005_compartments(
            gse_dir=bad_dir,
            protein_coding_genes=["TNF", "C1QA"],
            min_cells_per_group=1,
        )

    # Enforce default min_cells_per_group=20 guard
    with pytest.raises(ValueError, match="min_cells_per_group=20"):
        p2._load_gse163005_compartments(
            gse_dir=gse_dir,
            protein_coding_genes=["TNF", "C1QA", "P2RY12"],
            allowed_compartments=("mono1",),
        )

    # End-to-end CLI smoke with >= 20 cells per group using local decoder + JSONL
    cli_gse_dir = tmp_path / "gse163005_cli"
    cli_gse_dir.mkdir()
    _write_gz_text(cli_gse_dir / "GSE163005_features.tsv.gz", features_txt + "\n")
    cli_bcs = [f"M_{i}" for i in range(20)] + [f"C_{i}" for i in range(20)]
    _write_gz_text(cli_gse_dir / "GSE163005_barcodes.tsv.gz", "\n".join(cli_bcs) + "\n")
    pd.DataFrame({"": cli_bcs, "x": ["MS"] * 20 + ["IIH"] * 20}).to_csv(
        cli_gse_dir / "GSE163005_annotation_dx.csv.gz", index=False
    )
    pd.DataFrame({"": cli_bcs, "x": ["mono1"] * 40}).to_csv(
        cli_gse_dir / "GSE163005_annotation_cluster.csv.gz", index=False
    )
    cli_entries = [(1, c, 2) for c in range(1, 21)] + [(4, c, 3) for c in range(21, 41)]
    cli_mtx = [
        "%%MatrixMarket matrix coordinate integer general",
        f"5 40 {len(cli_entries)}",
        *[f"{r} {c} {v}" for r, c, v in cli_entries],
    ]
    _write_gz_text(cli_gse_dir / "GSE163005_matrix.mtx.gz", "\n".join(cli_mtx) + "\n")

    dec_dir = tmp_path / "gse_dec"
    dec_dir.mkdir()
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[16, 16]).eval()
    (dec_dir / "config.json").write_text(
        json.dumps({"input_dim": 12, "hidden_dims": [16, 16]}),
        encoding="utf-8",
    )
    save_file(
        {k: v.clone() for k, v in dec.state_dict().items()},
        str(dec_dir / "model.safetensors"),
    )
    (dec_dir / "mean_delta_global.json").write_text(
        json.dumps({g: 0.05 for g in ["C1QA", "P2RY12", "TNF"]}),
        encoding="utf-8",
    )
    preds_path = tmp_path / "gse_preds.jsonl"
    preds_path.write_text(
        json.dumps(
            {
                "compartment": "mono1",
                "drug_name": "Sirolimus",
                "residual_text": "+P2RY12 -C1QA -TNF",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "gse_cli_out"
    rc = p2.main(
        [
            "--gse163005-dir",
            str(cli_gse_dir),
            "--ms-values",
            "MS",
            "--control-values",
            "IIH",
            "--cell-types",
            "mono1",
            "--drugs",
            "Sirolimus",
            "--drug-panel",
            "panel_b_anchored",
            "--decoder-dir",
            str(dec_dir),
            "--predictions-jsonl",
            str(preds_path),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    gse_cli_df = pd.read_csv(out_dir / "ms_drug_screen_summary.csv")
    assert len(gse_cli_df) == 1
    assert gse_cli_df.loc[0, "compartment"] == "mono1"
    assert gse_cli_df.loc[0, "drug_name"] == "Sirolimus"

    # Regression checks: mutual exclusion, sentinels, MatrixMarket errors, duplicate drugs
    with pytest.raises(ValueError, match="Specify only one input cohort source"):
        p2.main(["--synthetic-smoke", "--gse163005-dir", str(cli_gse_dir)])
    with pytest.raises(ValueError, match="Specify only one input cohort source"):
        p2.main(["--synthetic-smoke", "--compartments-npz", str(tmp_path / "x.npz")])
    with pytest.raises(ValueError, match="Specify only one input cohort source"):
        p2.main(["--inspect-only", "--synthetic-smoke", "--h5ad", str(tmp_path / "x.h5ad")])
    with pytest.raises(ValueError, match="Pass --h5ad or all Cohort 2"):
        p2.main(["--inspect-only", "--synthetic-smoke"])
    with pytest.raises(ValueError, match="Duplicate drug requested"):
        p2._select_drugs("Sirolimus,sirolimus")

    # Lowercase/mixed-case sentinels in GSE163005 annotations
    sentinel_dir = tmp_path / "gse_sentinel"
    sentinel_dir.mkdir()
    for fname in (
        "GSE163005_features.tsv.gz",
        "GSE163005_barcodes.tsv.gz",
        "GSE163005_matrix.mtx.gz",
    ):
        (sentinel_dir / fname).write_bytes((gse_dir / fname).read_bytes())
    pd.DataFrame(
        {"": ["BC1", "BC2", "BC3"], "x": ["MS", "IIH", "nan"]}
    ).to_csv(sentinel_dir / "GSE163005_annotation_dx.csv.gz", index=False)
    pd.DataFrame(
        {"": ["BC1", "BC2", "BC3"], "x": ["mono1", "mono1", "None"]}
    ).to_csv(sentinel_dir / "GSE163005_annotation_cluster.csv.gz", index=False)
    _, _, sent_info = p2._load_gse163005_compartments(
        gse_dir=sentinel_dir,
        protein_coding_genes=["TNF", "C1QA", "P2RY12"],
        min_cells_per_group=1,
    )
    assert sent_info["n_cells_retained"] == 2

    pd.DataFrame({"": ["nan", "BC2"], "x": ["MS", "IIH"]}).to_csv(
        sentinel_dir / "GSE163005_annotation_dx.csv.gz", index=False
    )
    with pytest.raises(ValueError, match="Empty or sentinel barcode"):
        p2._load_gse163005_compartments(
            gse_dir=sentinel_dir,
            protein_coding_genes=["TNF", "C1QA", "P2RY12"],
            min_cells_per_group=1,
        )

    # Reject symmetric MatrixMarket headers, small fractional floats, OOB indices, NaN, wrong nnz
    bad_mtx_cases = [
        (
            "Unsupported MatrixMarket header",
            "%%MatrixMarket matrix coordinate integer symmetric\n5 7 1\n1 1 1\n",
        ),
        (
            "non-negative integer",
            "%%MatrixMarket matrix coordinate real general\n5 7 1\n1 1 1e-6\n",
        ),
        (
            "non-negative integer",
            "%%MatrixMarket matrix coordinate real general\n5 7 1\n1 1 1.000005\n",
        ),
        (
            "non-negative integer",
            "%%MatrixMarket matrix coordinate real general\n5 7 1\n1 1 nan\n",
        ),
        (
            "Out-of-bounds MatrixMarket index",
            "%%MatrixMarket matrix coordinate integer general\n5 7 1\n0 1 1\n",
        ),
        (
            "Out-of-bounds MatrixMarket index",
            "%%MatrixMarket matrix coordinate integer general\n5 7 1\n6 1 1\n",
        ),
        (
            "Truncated or extra entries",
            "%%MatrixMarket matrix coordinate integer general\n5 7 2\n1 1 1\n",
        ),
        (
            "MatrixMarket dimension mismatch",
            "%%MatrixMarket matrix coordinate integer general\n4 7 1\n1 1 1\n",
        ),
    ]
    for pattern, mtx_text in bad_mtx_cases:
        _write_gz_text(bad_dir / "GSE163005_matrix.mtx.gz", mtx_text)
        with pytest.raises(ValueError, match=pattern):
            p2._load_gse163005_compartments(
                gse_dir=bad_dir,
                protein_coding_genes=["TNF", "C1QA"],
                min_cells_per_group=1,
            )

    # Full-matrix log1p bound check past row 1000 & identical diagnosis/cell-type col guard
    n_cells = 1100
    genes_505 = [f"G{i}" for i in range(505)]
    bad_log1p = np.full((n_cells, len(genes_505)), 2.5, dtype=np.float32)
    bad_log1p[1050, 0] = 5000.0
    obs_log1p = pd.DataFrame(
        {
            "diagnosis": ["MS" if i % 2 == 0 else "Control" for i in range(n_cells)],
            "cell_type": ["Mono"] * n_cells,
        }
    )

    class _FakeLog1pH5ad:
        def __init__(self) -> None:
            self.X = bad_log1p
            self.layers: dict[str, Any] = {}
            self.raw = None
            self.obs = obs_log1p
            self.var_names = genes_505
            self.n_obs = n_cells
            self.n_vars = len(genes_505)
            self.isbacked = False
            self.file = None

        def __getitem__(self, mask: Any) -> _FakeLog1pH5ad:
            sub = _FakeLog1pH5ad()
            sub.X = self.X[mask]
            sub.obs = self.obs.loc[mask].reset_index(drop=True)
            sub.n_obs = len(sub.obs)
            return sub

    monkeypatch.setitem(
        sys.modules,
        "anndata",
        types.SimpleNamespace(read_h5ad=lambda *a, **kw: _FakeLog1pH5ad()),
    )
    with pytest.raises(ValueError, match="diagnosis_col and cell_type_col must differ"):
        p2._load_h5ad_compartments(
            h5ad_path=tmp_path / "dummy.h5ad",
            diagnosis_col="diagnosis",
            ms_values=["MS"],
            control_values=["Control"],
            protein_coding_genes=genes_505,
            cell_type_col="diagnosis",
        )
    with pytest.raises(ValueError, match="out-of-range or non-finite"):
        p2._load_h5ad_compartments(
            h5ad_path=tmp_path / "dummy.h5ad",
            diagnosis_col="diagnosis",
            ms_values=["MS"],
            control_values=["Control"],
            protein_coding_genes=genes_505,
            cell_type_col="cell_type",
        )


def test_contrastive_scoring_patient_bootstrap_and_ablation_notebook(tmp_path: Path) -> None:
    from cellgemma_bench.ms_screen import compute_contrastive_reversal_scores

    genes = ["C1QA", "C1QB", "C1QC", "P2RY12", "TNF"]
    rev = np.array([-2.0, -2.0, -2.0, 3.0, -1.0], dtype=np.float32)
    # Two negative controls with shared generic stress signature [-1, -1, 0, 1, 0] + small noise
    neg1 = np.array([-1.0, -1.0, 0.0, 1.0, 0.2], dtype=np.float32)
    neg2 = np.array([-1.0, -1.0, 0.0, 1.0, -0.2], dtype=np.float32)
    # Active candidate adds true disease reversal on top of generic centroid
    act = np.array([-2.0, -2.0, -2.0, 3.0, -1.0], dtype=np.float32)

    scores = compute_contrastive_reversal_scores(
        pred_lfcs_by_drug={"Neg1": neg1, "Neg2": neg2, "Act": act},
        reversal_vec=rev,
        genes=genes,
        negative_control_names=("Neg1", "Neg2"),
    )
    neg1_r = scores["Neg1"]["contrastive_reversal_pearson"]
    neg2_r = scores["Neg2"]["contrastive_reversal_pearson"]
    act_r = scores["Act"]["contrastive_reversal_pearson"]
    act_c1q = scores["Act"]["contrastive_complement_c1q_mean_lfc"]
    assert neg1_r is not None and neg1_r < 0.0
    assert neg2_r is not None and neg2_r > 0.0
    # Act contrastive = act - mean(neg1, neg2) = [-1, -1, -2, 2, -1]
    assert act_r is not None and act_r > 0.9
    assert act_c1q is not None and act_c1q == pytest.approx((-1.0 - 1.0 - 2.0) / 3.0, abs=1e-5)

    with pytest.raises(ValueError, match="At least 2 negative controls"):
        compute_contrastive_reversal_scores(
            {"Neg1": neg1, "Act": act}, rev, genes, ("Neg1",)
        )

    # Synthetic patient-level bootstrap + --save-lfc-npz + contrastive CLI smoke
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    import gse163005_patient_bootstrap as pb_boot
    import run_ms_phase2 as p2

    smoke_dir = tmp_path / "contrastive_smoke"
    lfc_npz = smoke_dir / "pred_lfcs.npz"
    rc = p2.main(
        [
            "--synthetic-smoke",
            "--drug-panel",
            "panel_b_anchored",
            "--save-lfc-npz",
            str(lfc_npz),
            "--output-dir",
            str(smoke_dir),
        ]
    )
    assert rc == 0
    assert lfc_npz.is_file()
    smoke_df = pd.read_csv(smoke_dir / "ms_drug_screen_summary.csv")
    assert "contrastive_reversal_pearson" in smoke_df.columns
    # Synthetic smoke emits identical tokens for all 26 drugs -> zero contrastive norm -> NaN
    assert smoke_df["contrastive_reversal_pearson"].isna().all()
    assert "contrastive_complement_c1q_mean_lfc" in smoke_df.columns
    assert smoke_df["contrastive_complement_c1q_mean_lfc"].notna().all()

    # Patient bootstrap on synthetic 4-patient GSE163005 cohort (2 MS, 2 IIH)
    gse_boot_dir = tmp_path / "gse_boot"
    gse_boot_dir.mkdir()
    with np.load(lfc_npz, allow_pickle=False) as arc:
        boot_genes = [str(g) for g in arc["genes"].tolist()]
    feat_lines = [f"ENSG{i:04d}\t{g}\tGene Expression" for i, g in enumerate(boot_genes)]
    _write_gz_text(gse_boot_dir / "GSE163005_features.tsv.gz", "\n".join(feat_lines) + "\n")
    bcs = ["P1_0", "P2_0", "P3_0", "P4_0"]
    _write_gz_text(gse_boot_dir / "GSE163005_barcodes.tsv.gz", "\n".join(bcs) + "\n")
    pd.DataFrame({"": bcs, "x": ["MS", "MS", "IIH", "IIH"]}).to_csv(
        gse_boot_dir / "GSE163005_annotation_dx.csv.gz", index=False
    )
    pd.DataFrame({"": bcs, "x": ["myeloid_csf"] * 4}).to_csv(
        gse_boot_dir / "GSE163005_annotation_cluster.csv.gz", index=False
    )
    pd.DataFrame({"": bcs, "x": ["MS1", "MS2", "IIH1", "IIH2"]}).to_csv(
        gse_boot_dir / "GSE163005_annotation_patients.csv.gz", index=False
    )
    mtx_entries = [
        (r, c, (r * 3 + c) if c <= 2 else (max(1, (len(boot_genes) - r + 1) * 3 + c)))
        for c in range(1, 5)
        for r in range(1, len(boot_genes) + 1)
    ]
    _write_gz_text(
        gse_boot_dir / "GSE163005_matrix.mtx.gz",
        "\n".join(
            [
                "%%MatrixMarket matrix coordinate integer general",
                f"{len(boot_genes)} 4 {len(mtx_entries)}",
                *[f"{r} {c} {v}" for r, c, v in mtx_entries],
            ]
        )
        + "\n",
    )
    boot_json = tmp_path / "boot.json"
    boot_cli_rc = pb_boot.main(
        [
            "--gse163005-dir",
            str(gse_boot_dir),
            "--lfc-npz",
            str(lfc_npz),
            "--summary-csv",
            str(smoke_dir / "ms_drug_screen_summary.csv"),
            "--output-json",
            str(boot_json),
            "--n-boot",
            "25",
            "--seed",
            "7",
        ]
    )
    assert boot_cli_rc == 0
    boot_report = json.loads(boot_json.read_text(encoding="utf-8"))
    comp_rep = boot_report["compartments"]["myeloid_csf"]
    assert comp_rep["n_ms_patients"] == 2
    assert comp_rep["n_control_patients"] == 2
    assert 0.0 <= comp_rep["raw_auc_boot"]["median"] <= 1.0
    assert comp_rep["contrastive_auc_boot"]["median"] is None
    assert "caffeine_beat_anchor_raw_frac" in comp_rep
    assert comp_rep["caffeine_beat_anchor_contrastive_frac"]["p_caffeine_gt_Metformin"] is None
    assert boot_json.is_file()

    with pytest.raises(ValueError, match="finite"):
        pb_boot._fast_pearson_matrix(
            np.array([[1.0, float("nan")]], dtype=np.float64),
            np.array([1.0, 2.0], dtype=np.float64),
        )

    bad_csv = tmp_path / "bad_cats.csv"
    bad_csv.write_text(
        "compartment,drug_name,category\n"
        "mono1,DrugA,approved_ms\n"
        "CD8,DrugA,negative_control\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent category"):
        pb_boot.run_patient_bootstrap(
            gse_dir=gse_boot_dir,
            lfc_npz=lfc_npz,
            summary_csv=bad_csv,
            output_json=tmp_path / "bad_boot.json",
            n_boot=5,
            seed=1,
        )

    # Ablation notebook checks
    nb_path = repo_root / "notebooks" / "run_ms_phase2_ablations_kaggle.ipynb"
    nb_raw = nb_path.read_text(encoding="utf-8")
    assert nb_raw.isascii()
    nb_obj = json.loads(nb_raw)
    assert nb_obj["nbformat"] == 4 and nb_obj["nbformat_minor"] == 5
    cells = nb_obj["cells"]
    assert all(isinstance(c.get("id"), str) and c["id"] for c in cells)
    assert len({c["id"] for c in cells}) == len(cells)
    for token in (
        "GSE163005_annotation_patients.csv.gz",
        "--predictions-jsonl",
        "--save-lfc-npz",
        "gse163005_patient_bootstrap.py",
        "--temperature",
        "0.0",
        "--seed",
        "greedy_fp32",
        "stage1_panelb_gse163005_saved.jsonl",
    ):
        assert token in nb_raw
