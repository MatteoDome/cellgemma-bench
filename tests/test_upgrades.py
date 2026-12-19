from __future__ import annotations

import gzip
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cellgemma_bench.decoder import ExpressionDecoder
from cellgemma_bench.ms_screen import DRUG_PANELS
from cellgemma_bench.preprocessing import pseudobulk_and_normalize
from cellgemma_bench.prompting import ablate_drug_prompt_inputs


def _load_script_module(name: str, rel_path: str) -> Any:
    root = Path(__file__).resolve().parent.parent
    scripts_dir = root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ablate_drug_prompt_inputs() -> None:
    drugs = [("DrugA", "CCO"), ("DrugB", "CCN"), ("DrugC", "CCC")]

    full = ablate_drug_prompt_inputs(drugs, "full")
    assert full == {"DrugA": ("DrugA", "CCO"), "DrugB": ("DrugB", "CCN"), "DrugC": ("DrugC", "CCC")}

    smiles_only = ablate_drug_prompt_inputs(drugs, "smiles_only")
    assert smiles_only == {
        "DrugA": ("Compound_01", "CCO"),
        "DrugB": ("Compound_02", "CCN"),
        "DrugC": ("Compound_03", "CCC"),
    }

    swapped = ablate_drug_prompt_inputs(drugs, "swapped_smiles")
    assert swapped == {
        "DrugA": ("DrugA", "CCN"),
        "DrugB": ("DrugB", "CCC"),
        "DrugC": ("DrugC", "CCO"),
    }

    with pytest.raises(ValueError, match="Unknown prompt ablation mode"):
        ablate_drug_prompt_inputs(drugs, "bogus")

    with pytest.raises(ValueError, match="at least 2 drugs"):
        ablate_drug_prompt_inputs([("DrugA", "CCO")], "swapped_smiles")

    with pytest.raises(ValueError, match="collided with identical SMILES"):
        ablate_drug_prompt_inputs([("DrugA", "CCO"), ("DrugB", "CCO")], "swapped_smiles")


def test_run_ms_phase2_prompt_ablation_signature_and_safe_comp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rmp2 = _load_script_module("run_ms_phase2", "scripts/run_ms_phase2.py")

    genes = ["G1", "G2", "G3", "G4"]
    mean_deltas = dict.fromkeys(genes, 0.05)
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[8, 8]).eval()
    drugs = list(DRUG_PANELS["panel_b_anchored"])[:3]

    # Verify safe_comp "/" -> "_" collision raises cleanly when saving LFCs
    with pytest.raises(ValueError, match="collide"):
        rmp2.run_ms_screen(
            compartments={
                "CD4/T": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
                "CD4_T": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
            },
            genes=genes,
            mean_deltas=mean_deltas,
            decoder=decoder,
            drugs=drugs,
            output_dir=tmp_path / "coll",
            synthetic_smoke=True,
            save_lfc_npz=tmp_path / "coll.npz",
        )

    captured_prompts: list[str] = []
    captured_sigs: list[dict[str, Any]] = []

    def fake_generate(**kwargs: Any) -> dict[tuple[str, ...], str]:
        captured_sigs.append(dict(kwargs["run_signature"]))
        out: dict[tuple[str, ...], str] = {}
        for k, prompt in kwargs["pending_prompts"]:
            captured_prompts.append(prompt)
            out[k] = "+G1 -G2"
        return out

    monkeypatch.setattr(rmp2, "generate_and_checkpoint_residuals", fake_generate)

    comps = {
        "mono1": (
            np.array([1.5, 0.5, 1.0, 1.0], dtype=np.float32),
            np.ones(4, dtype=np.float32),
        )
    }

    rmp2.run_ms_screen(
        compartments=comps,
        genes=genes,
        mean_deltas=mean_deltas,
        decoder=decoder,
        drugs=drugs,
        output_dir=tmp_path / "full",
        synthetic_smoke=False,
        run_model=True,
        prompt_ablation="full",
    )
    assert "prompt_ablation" not in captured_sigs[-1]

    rmp2.run_ms_screen(
        compartments=comps,
        genes=genes,
        mean_deltas=mean_deltas,
        decoder=decoder,
        drugs=drugs,
        output_dir=tmp_path / "smiles_only",
        synthetic_smoke=False,
        run_model=True,
        prompt_ablation="smiles_only",
    )
    assert captured_sigs[-1]["prompt_ablation"] == "smiles_only"
    assert f"Drug name: Compound_01\nDrug SMILES: {drugs[0].smiles}" in captured_prompts[-3]

    rmp2.run_ms_screen(
        compartments=comps,
        genes=genes,
        mean_deltas=mean_deltas,
        decoder=decoder,
        drugs=drugs,
        output_dir=tmp_path / "swapped_smiles",
        synthetic_smoke=False,
        run_model=True,
        prompt_ablation="swapped_smiles",
    )
    assert captured_sigs[-1]["prompt_ablation"] == "swapped_smiles"
    assert f"Drug name: {drugs[0].name}\nDrug SMILES: {drugs[1].smiles}" in captured_prompts[-3]


def test_build_cellxgene_cohort_and_donor_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bc = _load_script_module("build_cellxgene_cohort", "scripts/build_cellxgene_cohort.py")
    boot_mod = _load_script_module(
        "gse163005_patient_bootstrap", "scripts/gse163005_patient_bootstrap.py"
    )
    rmp2 = _load_script_module("run_ms_phase2", "scripts/run_ms_phase2.py")

    # Synthetic CELLxGENE layout: Ensembl var_names + duplicate HGNC in raw.var["feature_name"]
    genes_dec = ["ISG15", "IFIT1", "CD14", "P2RY12", "GAPDH"]
    raw_ensembl = ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG5", "ENSG1_DUP"]
    raw_symbols = ["ISG15", "IFIT1", "CD14", "P2RY12", "GAPDH", "ISG15"]

    rng = np.random.default_rng(7)
    obs_records: list[dict[str, str]] = []
    rows: list[np.ndarray] = []

    donors_sle = ["SLE1", "SLE2", "SLE3"]
    donors_ctrl = ["CTL1", "CTL2"]
    cell_types = ["classical monocyte", "CD8-positive, alpha-beta T cell"]

    for ct in cell_types:
        for donor in donors_sle:
            for _ in range(5):
                vec = rng.integers(1, 15, size=len(raw_ensembl)).astype(np.float32)
                vec[0] += 30.0  # ISG15 elevated in SLE
                vec[1] += 25.0  # IFIT1 elevated in SLE
                rows.append(vec)
                obs_records.append(
                    {
                        "disease": "systemic lupus erythematosus",
                        "cell_type": ct,
                        "donor_id": donor,
                    }
                )
        for donor in donors_ctrl:
            for _ in range(5):
                vec = rng.integers(1, 15, size=len(raw_ensembl)).astype(np.float32)
                vec[3] += 30.0  # P2RY12 elevated in Control
                rows.append(vec)
                obs_records.append(
                    {
                        "disease": "normal",
                        "cell_type": ct,
                        "donor_id": donor,
                    }
                )

    # Sparse donor below min_cells_per_donor=3 (should be cleanly excluded)
    for _ in range(2):
        rows.append(rng.integers(1, 10, size=len(raw_ensembl)).astype(np.float32))
        obs_records.append(
            {
                "disease": "normal",
                "cell_type": "classical monocyte",
                "donor_id": "SPARSE_DONOR",
            }
        )

    raw_mat = sparse.csr_matrix(np.vstack(rows))
    obs_df = pd.DataFrame(obs_records, index=[f"cell_{i}" for i in range(len(rows))])
    raw_var_df = pd.DataFrame({"feature_name": raw_symbols}, index=raw_ensembl)

    closed_flags = {"closed": False}
    fake_file = types.SimpleNamespace(close=lambda: closed_flags.update({"closed": True}))
    fake_raw = types.SimpleNamespace(
        X=raw_mat,
        var=raw_var_df,
        var_names=raw_var_df.index,
        n_vars=len(raw_ensembl),
    )
    fake_ad = types.SimpleNamespace(
        X=np.zeros((len(rows), len(raw_ensembl)), dtype=np.float32),
        obs=obs_df,
        var=raw_var_df,
        var_names=raw_var_df.index,
        layers={},
        raw=fake_raw,
        n_obs=len(rows),
        n_vars=len(raw_ensembl),
        isbacked=True,
        file=fake_file,
    )
    h5ad_path = tmp_path / "sle.h5ad"
    h5ad_path.write_bytes(b"mock")

    def fake_read_h5ad(path: Path, backed: str | None = None) -> Any:
        assert str(path) == str(h5ad_path)
        assert backed == "r"
        return fake_ad

    monkeypatch.setitem(sys.modules, "anndata", types.SimpleNamespace(read_h5ad=fake_read_h5ad))

    comp_npz = tmp_path / "comps.npz"
    donor_npz = tmp_path / "donors.npz"
    sig_json = tmp_path / "sigs.json"

    meta = bc.build_cellxgene_cohort_archives(
        h5ad_path=h5ad_path,
        protein_coding_genes=genes_dec,
        out_compartments_npz=comp_npz,
        out_donor_counts_npz=donor_npz,
        out_disease_signatures_json=sig_json,
        chunk_size=7,
        min_cells_per_donor=3,
        min_matched_genes=1,
        top_n_sig_genes=2,
    )
    assert closed_flags["closed"] is True
    assert meta["compartments"]["classical monocyte"]["dropped_sparse_donors"] == 1
    assert meta["compartments"]["classical monocyte"]["Disease_donors"] == 3
    assert meta["compartments"]["classical monocyte"]["Control_donors"] == 2

    # Verify pooled normalized expression matches dense pseudobulk_and_normalize on kept cells
    kept_mask = np.array(
        [r["donor_id"] != "SPARSE_DONOR" for r in obs_records], dtype=bool
    )
    dense_raw = raw_mat.toarray()[kept_mask]
    # Merge duplicate ISG15 columns (0 and 5)
    merged_dense = np.column_stack(
        [
            dense_raw[:, 0] + dense_raw[:, 5],
            dense_raw[:, 1],
            dense_raw[:, 2],
            dense_raw[:, 3],
            dense_raw[:, 4],
        ]
    ).astype(np.float32)
    dense_obs = pd.DataFrame(
        {
            "donor": ["cohort"] * int(kept_mask.sum()),
            "cell_type": [obs_records[i]["cell_type"] for i in np.flatnonzero(kept_mask)],
            "treatment": [
                "Disease"
                if obs_records[i]["disease"] == "systemic lupus erythematosus"
                else "Control"
                for i in np.flatnonzero(kept_mask)
            ],
        }
    )
    expected_pb = pseudobulk_and_normalize(
        counts=merged_dense,
        cell_metadata=dense_obs,
        gene_names=genes_dec,
        protein_coding_genes=genes_dec,
    )
    with np.load(comp_npz, allow_pickle=False) as arc:
        comps_saved = [str(c) for c in arc["compartments"].tolist()]
        genes_saved = [str(g) for g in arc["genes"].tolist()]
        assert genes_saved == genes_dec
        for row_i, comp in enumerate(comps_saved):
            dis_idx = expected_pb.obs.index[
                (expected_pb.obs["cell_type"] == comp) & (expected_pb.obs["treatment"] == "Disease")
            ][0]
            ctl_idx = expected_pb.obs.index[
                (expected_pb.obs["cell_type"] == comp) & (expected_pb.obs["treatment"] == "Control")
            ][0]
            np.testing.assert_allclose(
                arc["ms_expr"][row_i], expected_pb.expression[dis_idx], atol=1e-5
            )
            np.testing.assert_allclose(
                arc["ctrl_expr"][row_i], expected_pb.expression[ctl_idx], atol=1e-5
            )

    # Verify extracted disease signature direction: ISG15 & IFIT1 up, P2RY12 down
    sigs = json.loads(sig_json.read_text(encoding="utf-8"))
    assert "ISG15" in sigs["classical monocyte"]["up_genes"]
    assert "P2RY12" in sigs["classical monocyte"]["down_genes"]

    # Run offline synthetic screen on comps.npz + generalized donor bootstrap on donor_npz
    dec = rmp2._build_synthetic_decoder()

    mean_deltas = dict.fromkeys(genes_dec, 0.05)
    comp_map, loaded_genes, info = rmp2._load_compartments_npz(
        npz_path=comp_npz, protein_coding_genes=genes_dec
    )
    drugs = [
        c
        for c in DRUG_PANELS["panel_b_anchored"]
        if c.name
        in {
            "Acetaminophen",
            "Caffeine",
            "Aspirin",
            "Omeprazole",
            "Atenolol",
            "Ruxolitinib",
            "Sirolimus",
        }
    ]
    screen_dir = tmp_path / "screen"
    lfc_path = screen_dir / "lfc.npz"

    # Give distinct residual tokens across negative controls so contrastive LFCs are non-zero.
    neg_tokens = [
        "+ISG15 -P2RY12",
        "+ISG15 +CD14 -P2RY12",
        "+IFIT1 -P2RY12",
        "+CD14 -GAPDH",
        "+ISG15 -CD14",
    ]
    pred_jsonl = tmp_path / "preds.jsonl"
    pred_rows = []
    for comp in comp_map:
        neg_i = 0
        for cand in drugs:
            if cand.category == "negative_control":
                txt = neg_tokens[neg_i % len(neg_tokens)]
                neg_i += 1
            else:
                txt = "+P2RY12 -ISG15 -IFIT1"
            pred_rows.append(
                json.dumps({"compartment": comp, "drug_name": cand.name, "residual_text": txt})
            )
    pred_jsonl.write_text("\n".join(pred_rows) + "\n", encoding="utf-8")

    rmp2.run_ms_screen(
        compartments=comp_map,
        genes=loaded_genes,
        mean_deltas=mean_deltas,
        decoder=dec,
        drugs=drugs,
        output_dir=screen_dir,
        synthetic_smoke=False,
        predictions_jsonl=pred_jsonl,
        run_model=False,
        cohort_info=info,
        save_lfc_npz=lfc_path,
    )

    boot_out = tmp_path / "boot.json"
    rc = boot_mod.main(
        [
            "--donor-counts-npz",
            str(donor_npz),
            "--lfc-npz",
            str(lfc_path),
            "--summary-csv",
            str(screen_dir / "ms_drug_screen_summary.csv"),
            "--output-json",
            str(boot_out),
            "--n-boot",
            "25",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    boot_payload = json.loads(boot_out.read_text(encoding="utf-8"))
    mono_boot = boot_payload["compartments"]["classical monocyte"]
    assert mono_boot["n_ms_patients"] == 3
    assert mono_boot["n_control_patients"] == 2
    assert mono_boot["raw_auc_boot"]["median"] == pytest.approx(1.0)


def test_gse179427_bootstrap_cli(tmp_path: Path) -> None:
    boot_mod = _load_script_module(
        "gse163005_patient_bootstrap", "scripts/gse163005_patient_bootstrap.py"
    )
    rmp2 = _load_script_module("run_ms_phase2", "scripts/run_ms_phase2.py")

    hgnc = tmp_path / "hgnc.tsv"
    hgnc.write_text(
        "ensembl_gene_id\tsymbol\nENSG0001\tISG15\nENSG0002\tP2RY12\nENSG0003\tCD14\n",
        encoding="utf-8",
    )
    samples = ["S1", "S2", "S3", "S4", "S5", "S6"]
    orgs = ["Homo sapiens"] * 6
    grps = [
        "group: Control",
        "group: Control",
        "group: Lesion",
        "group: Lesion",
        "group: NAWM",
        "group: NAWM",
    ]
    sm = tmp_path / "series_matrix.txt.gz"
    with gzip.open(sm, "wt", encoding="utf-8") as fh:
        fh.write("!Sample_title\t" + "\t".join(samples) + "\n")
        fh.write("!Sample_organism_ch1\t" + "\t".join(orgs) + "\n")
        fh.write("!Sample_characteristics_ch1\t" + "\t".join(grps) + "\n")

    cnt = tmp_path / "counts.csv.gz"
    with gzip.open(cnt, "wt", encoding="utf-8") as fh:
        fh.write("gene;" + ";".join(samples) + "\n")
        fh.write("ENSG0001;5;6;50;55;30;35\n")
        fh.write("ENSG0002;50;55;5;6;10;12\n")
        fh.write("ENSG0003;20;20;20;20;20;20\n")

    genes = ["ISG15", "P2RY12", "CD14"]
    comp_map, loaded_genes, info = rmp2._load_gse179427_compartments(
        counts_csv_gz=cnt,
        series_matrix_gz=sm,
        hgnc_tsv=hgnc,
        protein_coding_genes=genes,
    )
    drugs = [
        c
        for c in DRUG_PANELS["panel_b_anchored"]
        if c.name
        in {
            "Acetaminophen",
            "Caffeine",
            "Aspirin",
            "Omeprazole",
            "Atenolol",
            "Ruxolitinib",
            "Sirolimus",
        }
    ]
    neg_tokens = [
        "+ISG15 -P2RY12",
        "+ISG15 +CD14 -P2RY12",
        "+ISG15 -CD14",
        "+CD14 -P2RY12",
        "+ISG15 +P2RY12",
    ]
    pred_jsonl = tmp_path / "preds179.jsonl"
    pred_rows = []
    for comp in comp_map:
        neg_i = 0
        for cand in drugs:
            if cand.category == "negative_control":
                txt = neg_tokens[neg_i % len(neg_tokens)]
                neg_i += 1
            else:
                txt = "+P2RY12 -ISG15"
            pred_rows.append(
                json.dumps({"compartment": comp, "drug_name": cand.name, "residual_text": txt})
            )
    pred_jsonl.write_text("\n".join(pred_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out179"
    lfc_path = out_dir / "lfc.npz"
    rmp2.run_ms_screen(
        compartments=comp_map,
        genes=loaded_genes,
        mean_deltas=dict.fromkeys(loaded_genes, 0.05),
        decoder=ExpressionDecoder(input_dim=12, hidden_dims=[8, 8]).eval(),
        drugs=drugs,
        output_dir=out_dir,
        synthetic_smoke=False,
        predictions_jsonl=pred_jsonl,
        run_model=False,
        cohort_info=info,
        save_lfc_npz=lfc_path,
    )

    boot_out = tmp_path / "boot179.json"
    rc = boot_mod.main(
        [
            "--gse179427-counts",
            str(cnt),
            "--gse179427-matrix",
            str(sm),
            "--hgnc-tsv",
            str(hgnc),
            "--lfc-npz",
            str(lfc_path),
            "--summary-csv",
            str(out_dir / "ms_drug_screen_summary.csv"),
            "--output-json",
            str(boot_out),
            "--n-boot",
            "20",
            "--seed",
            "1",
        ]
    )
    assert rc == 0
    payload = json.loads(boot_out.read_text(encoding="utf-8"))
    assert payload["compartments"]["brain_lesion_macrophage"]["n_ms_patients"] == 2
    assert payload["compartments"]["brain_nawm_macrophage"]["n_control_patients"] == 2


def test_l1000_comparator_sign_and_extraction(tmp_path: Path) -> None:
    l1000_mod = _load_script_module("run_l1000_comparator", "scripts/run_l1000_comparator.py")

    # rev = ctrl - disease -> disease_up = G1, G2 and disease_down = G4, G3
    npz_path = tmp_path / "test_lfc.npz"
    np.savez(
        npz_path,
        genes=np.array(["G1", "G2", "G3", "G4"]),
        drugs=np.array(["Caffeine", "Ruxolitinib"]),
        compartments=np.array(["mono1"]),
        rev_mono1=np.array([-2.0, -0.5, 0.4, 3.0], dtype=np.float32),
        lfc_mono1=np.zeros((2, 4), dtype=np.float32),
    )
    sigs = l1000_mod.extract_signatures_from_lfc_npz(npz_path, cohort_name="gse163005", top_n=2)
    assert sigs["gse163005:mono1"]["up_genes"] == ["G1", "G2"]
    assert sigs["gse163005:mono1"]["down_genes"] == ["G4", "G3"]

    drugs = [
        c
        for c in DRUG_PANELS["panel_b_anchored"]
        if c.name
        in {
            "Acetaminophen",
            "Caffeine",
            "Aspirin",
            "Omeprazole",
            "Atenolol",
            "Deucravacitinib",
            "Ruxolitinib",
        }
    ]
    # Map 6 of 7 drugs cleanly (skip Deucravacitinib to verify unmapped handling)
    mock_uuids = {
        "paracetamol": "u-acet",
        "caffeine": "u-caff",
        "aspirin": "u-asp",
        "omeprazole": "u-ome",
        "atenolol": "u-ate",
        "ruxolitinib": "u-rux",
    }

    def fake_post(url: str, payload: dict[str, Any]) -> Any:
        if url.endswith("/signatures/find"):
            return [{"id": uid, "meta": {"pert_name": pname}} for pname, uid in mock_uuids.items()]
        if url.endswith("/entities/find"):
            return [
                {"id": f"e-{sym}", "meta": {"symbol": sym}}
                for sym in ["G1", "G2", "G3", "G4"]
            ]
        if url.endswith("/enrich/ranktwosided"):
            return {
                "results": [
                    {
                        "uuid": "u-rux",
                        "type": "reversers",
                        "z-sum": -5.5,
                        "p-up": 0.001,
                        "p-down": 0.001,
                        "rank": 33000,
                    },
                    {
                        "uuid": "u-caff",
                        "type": "mimickers",
                        "z-sum": 1.2,
                        "p-up": 0.2,
                        "p-down": 0.3,
                        "rank": 5000,
                    },
                    {
                        "uuid": "u-acet",
                        "type": "mimickers",
                        "z-sum": 0.5,
                        "p-up": 0.4,
                        "p-down": 0.4,
                        "rank": 9000,
                    },
                    {
                        "uuid": "u-asp",
                        "type": "reversers",
                        "z-sum": -0.2,
                        "p-up": 0.5,
                        "p-down": 0.5,
                        "rank": 17000,
                    },
                    {
                        "uuid": "u-ome",
                        "type": "mimickers",
                        "z-sum": 0.9,
                        "p-up": 0.3,
                        "p-down": 0.3,
                        "rank": 7000,
                    },
                    {
                        "uuid": "u-ate",
                        "type": "reversers",
                        "z-sum": -0.1,
                        "p-up": 0.6,
                        "p-down": 0.6,
                        "rank": 16500,
                    },
                ]
            }
        raise AssertionError(f"Unexpected URL: {url}")

    res = l1000_mod.evaluate_l1000_signatures(
        sigs, drugs=drugs, min_resolved_genes_per_side=2, post_json=fake_post
    )
    assert res["unmapped_drugs"] == ["Deucravacitinib"]
    sres = res["signatures"]["gse163005:mono1"]
    assert sres["mannwhitney_auc"] == pytest.approx(1.0)
    assert sres["top_5_reversers"][0]["drug_name"] == "Ruxolitinib"
    assert sres["top_5_reversers"][0]["reversal_z_score"] == pytest.approx(5.5)


def test_analyze_upgrades_offline(tmp_path: Path) -> None:
    au = _load_script_module("analyze_upgrades", "scripts/analyze_upgrades.py")

    genes = ["G1", "G2", "G3", "G4"]
    drugs = ["Caffeine", "Aspirin", "Ruxolitinib", "Sirolimus"]
    cats = ["negative_control", "negative_control", "tyk2_jak_ifn", "neuroimmune_repurposing"]

    def write_cond(sub: Path, lfc_mat: np.ndarray, scores: list[float]) -> None:
        sub.mkdir(parents=True, exist_ok=True)
        np.savez(
            sub / "lfc.npz",
            genes=np.array(genes),
            drugs=np.array(drugs),
            compartments=np.array(["mono1"]),
            rev_mono1=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            lfc_mono1=lfc_mat.astype(np.float32),
        )
        rows = [
            {
                "compartment": "mono1",
                "drug_name": d,
                "category": c,
                "reversal_pearson": s,
                "contrastive_reversal_pearson": s - 0.1,
            }
            for d, c, s in zip(drugs, cats, scores, strict=True)
        ]
        pd.DataFrame(rows).to_csv(sub / "ms_drug_screen_summary.csv", index=False)
        (sub / "ms_drug_screen_results.json").write_text(
            json.dumps({"cohort_info": {"matched_genes": 4}}), encoding="utf-8"
        )

    base = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    write_cond(tmp_path / "full", base, [0.1, 0.2, 0.6, 0.7])
    write_cond(tmp_path / "smiles_only", base + 0.1, [0.15, 0.25, 0.55, 0.65])
    # Swapped SMILES matching donor (i+1)%4 slightly closer
    swapped = np.roll(base, shift=-1, axis=0)
    write_cond(tmp_path / "swapped_smiles", swapped, [0.2, 0.3, 0.5, 0.4])

    ab_res = au.analyze_prompt_ablation(
        tmp_path / "full", tmp_path / "smiles_only", tmp_path / "swapped_smiles"
    )
    assert ab_res["mean_lfc_cos_swapped_vs_smiles_donor"] == pytest.approx(1.0)
    assert ab_res["mean_lfc_cos_full_vs_swapped_same_name"] == pytest.approx(0.0)
    assert ab_res["condition_metrics"]["full"]["raw"]["auc"] == pytest.approx(1.0)


def test_l1000_comparator_error_branches(tmp_path: Path) -> None:
    l1000_mod = _load_script_module("run_l1000_comparator", "scripts/run_l1000_comparator.py")
    drugs = [
        c
        for c in DRUG_PANELS["panel_b_anchored"]
        if c.name in {"Ruxolitinib", "Caffeine", "Aspirin"}
    ]
    sigs = {
        "gse163005:mono1": {
            "cohort": "gse163005",
            "compartment": "mono1",
            "up_genes": ["ISG15", "IFIT1"],
            "down_genes": ["P2RY12", "CX3CR1"],
        }
    }

    def _base_post_factory(rank_rows: list[dict[str, Any]]) -> Any:
        def _post(url: str, payload: dict[str, Any]) -> Any:
            if url.endswith("/entities/find"):
                return [
                    {"id": "ent-g1", "meta": {"symbol": "ISG15"}},
                    {"id": "ent-g2", "meta": {"symbol": "IFIT1"}},
                    {"id": "ent-g3", "meta": {"symbol": "P2RY12"}},
                    {"id": "ent-g4", "meta": {"symbol": "CX3CR1"}},
                ]
            if url.endswith("/signatures/find"):
                return [
                    {"id": "u-rux", "meta": {"pert_name": "ruxolitinib"}},
                    {"id": "u-caff", "meta": {"pert_name": "caffeine"}},
                    {"id": "u-asp", "meta": {"pert_name": "aspirin"}},
                ]
            if url.endswith("/enrich/ranktwosided"):
                return {"results": rank_rows}
            raise AssertionError(f"Unexpected URL: {url}")

        return _post

    # Missing UUID for Caffeine/Aspirin in ranktwosided output
    with pytest.raises(ValueError, match="missing from ranktwosided output"):
        l1000_mod.evaluate_l1000_signatures(
            sigs,
            drugs=drugs,
            min_resolved_genes_per_side=2,
            post_json=_base_post_factory(
                [
                    {
                        "uuid": "u-rux",
                        "type": "reversers",
                        "z-sum": -2.0,
                        "p-up": 0.1,
                        "p-down": 0.1,
                        "rank": 1,
                    }
                ]
            ),
        )

    # Unexpected positive z-sum for reverser
    with pytest.raises(ValueError, match="Unexpected positive z-sum"):
        l1000_mod.evaluate_l1000_signatures(
            sigs,
            drugs=drugs,
            min_resolved_genes_per_side=2,
            post_json=_base_post_factory(
                [
                    {
                        "uuid": "u-rux",
                        "type": "reversers",
                        "z-sum": 1.5,
                        "p-up": 0.1,
                        "p-down": 0.1,
                        "rank": 1,
                    },
                    {
                        "uuid": "u-caff",
                        "type": "mimickers",
                        "z-sum": 0.5,
                        "p-up": 0.2,
                        "p-down": 0.2,
                        "rank": 2,
                    },
                    {
                        "uuid": "u-asp",
                        "type": "mimickers",
                        "z-sum": 0.3,
                        "p-up": 0.3,
                        "p-down": 0.3,
                        "rank": 3,
                    },
                ]
            ),
        )

    # Unexpected negative z-sum for mimicker
    with pytest.raises(ValueError, match="Unexpected negative z-sum"):
        l1000_mod.evaluate_l1000_signatures(
            sigs,
            drugs=drugs,
            min_resolved_genes_per_side=2,
            post_json=_base_post_factory(
                [
                    {
                        "uuid": "u-rux",
                        "type": "reversers",
                        "z-sum": -2.0,
                        "p-up": 0.1,
                        "p-down": 0.1,
                        "rank": 1,
                    },
                    {
                        "uuid": "u-caff",
                        "type": "mimickers",
                        "z-sum": -0.5,
                        "p-up": 0.2,
                        "p-down": 0.2,
                        "rank": 2,
                    },
                    {
                        "uuid": "u-asp",
                        "type": "reversers",
                        "z-sum": -0.1,
                        "p-up": 0.3,
                        "p-down": 0.3,
                        "rank": 3,
                    },
                ]
            ),
        )

    # Missing 'cohort' field in --signatures-json
    bad_sig = tmp_path / "bad_sigs.json"
    bad_sig.write_text(
        json.dumps({"mono1": {"compartment": "mono1", "up_genes": ["A"], "down_genes": ["B"]}}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="missing required 'cohort' field"):
        l1000_mod.main(
            [
                "--signatures-json",
                str(bad_sig),
                "--output-json",
                str(tmp_path / "out.json"),
            ]
        )


def test_analyze_upgrades_cross_decoder_cohorts_and_main(tmp_path: Path) -> None:
    au = _load_script_module("analyze_upgrades", "scripts/analyze_upgrades.py")

    def _write_summary_dir(sub: Path, comp: str, rows: list[dict[str, Any]], genes: int) -> Path:
        sub.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(sub / "ms_drug_screen_summary.csv", index=False)
        (sub / "ms_drug_screen_results.json").write_text(
            json.dumps({"cohort_info": {"matched_genes": genes}}),
            encoding="utf-8",
        )
        return sub / "ms_drug_screen_summary.csv"

    def _rows(comp: str, score_map: dict[str, float]) -> list[dict[str, Any]]:
        cats = {
            "Caffeine": "negative_control",
            "Aspirin": "negative_control",
            "Ruxolitinib": "tyk2_jak_ifn",
            "Sirolimus": "neuroimmune_repurposing",
            "Torin 1": "neuroimmune_repurposing",
        }
        return [
            {
                "compartment": comp,
                "drug_name": d,
                "category": cats[d],
                "reversal_pearson": s,
                "contrastive_reversal_pearson": s - 0.05,
            }
            for d, s in score_map.items()
        ]

    def _lincs_row(name: str, cat: str, z: float) -> dict[str, Any]:
        return {"drug_name": name, "category": cat, "reversal_z_score": z}

    # DecoderDirs: sciplex omits Torin 1 so shared_drugs intersection excludes Torin 1
    up_dir = tmp_path / "upgrades"
    _write_summary_dir(
        up_dir / "decoder_tahoe",
        "mono1",
        _rows(
            "mono1",
            {"Caffeine": 0.1, "Aspirin": 0.2, "Ruxolitinib": 0.7, "Sirolimus": 0.6, "Torin 1": 0.9},
        ),
        100,
    )
    _write_summary_dir(
        up_dir / "decoder_l1000",
        "mono1",
        _rows(
            "mono1",
            {
                "Caffeine": 0.2,
                "Aspirin": 0.1,
                "Ruxolitinib": 0.8,
                "Sirolimus": 0.5,
                "Torin 1": 0.85,
            },
        ),
        90,
    )
    _write_summary_dir(
        up_dir / "decoder_sciplex",
        "mono1",
        _rows("mono1", {"Caffeine": 0.05, "Aspirin": 0.15, "Ruxolitinib": 0.9, "Sirolimus": 0.7}),
        80,
    )

    l1000_results = {
        "signatures": {
            "gse163005:mono1": {
                "mannwhitney_auc": 0.75,
                "mannwhitney_p": 0.2,
                "caffeine_panel_rank": 4,
                "per_drug": [
                    _lincs_row("Torin 1", "neuroimmune_repurposing", 9.0),
                    _lincs_row("Sirolimus", "neuroimmune_repurposing", 5.0),
                    _lincs_row("Ruxolitinib", "tyk2_jak_ifn", 4.0),
                    _lincs_row("Caffeine", "negative_control", 1.0),
                    _lincs_row("Aspirin", "negative_control", 0.2),
                ],
            },
            "gse179427:Lesion": {
                "mannwhitney_auc": 0.5,
                "mannwhitney_p": 1.0,
                "caffeine_panel_rank": 2,
                "per_drug": [
                    _lincs_row("Ruxolitinib", "tyk2_jak_ifn", 3.0),
                    _lincs_row("Caffeine", "negative_control", 1.5),
                    _lincs_row("Aspirin", "negative_control", -0.5),
                ],
            },
            "gse174188:classical monocyte": {
                "mannwhitney_auc": 0.8,
                "mannwhitney_p": 0.1,
                "caffeine_panel_rank": 3,
                "per_drug": [
                    _lincs_row("Ruxolitinib", "tyk2_jak_ifn", 4.0),
                    _lincs_row("Aspirin", "negative_control", 1.0),
                    _lincs_row("Caffeine", "negative_control", -1.0),
                ],
            },
        }
    }

    dec_res = au.analyze_cross_decoder(
        {
            "tahoe": up_dir / "decoder_tahoe",
            "l1000": up_dir / "decoder_l1000",
            "sciplex": up_dir / "decoder_sciplex",
        },
        l1000_results=l1000_results,
    )
    # Torin 1 is not in sciplex, so intersection subset top_drug must be Sirolimus (rank 1 of 4)
    subset = dec_res["decoders"]["lincs_l1000_subset"]
    assert subset["top_drug"] == "Sirolimus"
    assert subset["caffeine_rank"] == 3
    assert subset["auc"] == pytest.approx(1.0)
    assert "tahoe_vs_l1000" in dec_res["pairwise_spearman"]
    assert "sciplex_vs_lincs_l1000" in dec_res["vs_lincs_l1000_spearman"]

    with pytest.raises(KeyError, match="missing from LINCS L1000"):
        au.analyze_cross_decoder(
            {"tahoe": up_dir / "decoder_tahoe"},
            l1000_results=l1000_results,
            l1000_sig_key="missing:sig",
        )

    # Cohorts check including missing keys and full main() run
    def _write_boot(path: Path, comp: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "compartments": {
                        comp: {
                            "n_ms_patients": 10,
                            "n_control_patients": 8,
                            "ms_cells_total": 1000,
                            "control_cells_total": 900,
                            "raw_auc_boot": {"median": 0.7, "ci_low": 0.6, "ci_high": 0.8},
                            "contrastive_auc_boot": {
                                "median": 0.75,
                                "ci_low": 0.65,
                                "ci_high": 0.85,
                            },
                            "caffeine_beat_anchor_contrastive_frac": {"Ruxolitinib": 0.2},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        return path

    g163_sum = _write_summary_dir(
        tmp_path / "g163",
        "mono1",
        _rows("mono1", {"Caffeine": 0.1, "Aspirin": 0.2, "Ruxolitinib": 0.8}),
        100,
    )
    g163_boot = _write_boot(tmp_path / "g163_boot.json", "mono1")

    g179_sum = _write_summary_dir(
        up_dir / "gse179427_panelb",
        "Lesion",
        _rows("Lesion", {"Caffeine": 0.2, "Aspirin": 0.1, "Ruxolitinib": 0.7}),
        100,
    )
    g179_boot = _write_boot(up_dir / "gse179427_bootstrap.json", "Lesion")

    g174_sum = _write_summary_dir(
        up_dir / "gse174188_panelb",
        "classical monocyte",
        _rows("classical monocyte", {"Caffeine": 0.1, "Aspirin": 0.2, "Ruxolitinib": 0.8}),
        100,
    )
    g174_boot = _write_boot(up_dir / "gse174188_bootstrap.json", "classical monocyte")

    cohort_rows = au.analyze_cohorts(
        [
            ("MS CSF (GSE163005)", g163_sum, g163_boot, "gse163005"),
            ("MS Brain (GSE179427)", g179_sum, g179_boot, "gse179427"),
            ("SLE Blood (GSE174188)", g174_sum, g174_boot, "gse174188"),
        ],
        l1000_results=l1000_results,
    )
    assert len(cohort_rows) == 3
    assert cohort_rows[0]["lincs_l1000_caffeine_rank"] == 4
    assert cohort_rows[2]["caffeine_contr_beat_frac"]["Ruxolitinib"] == pytest.approx(0.2)

    with pytest.raises(KeyError, match="missing from LINCS L1000"):
        au.analyze_cohorts(
            [("Bad", g163_sum, g163_boot, "unknown_prefix")],
            l1000_results=l1000_results,
        )

    # Prompt ablation dirs required by main()
    genes = ["G1", "G2", "G3", "G4"]
    ab_drugs = ["Caffeine", "Aspirin", "Ruxolitinib", "Sirolimus"]
    mat = np.eye(4, dtype=np.float32)
    for cname in ("full", "smiles_only", "swapped_smiles"):
        cdir = up_dir / f"ablation_{cname}"
        _write_summary_dir(
            cdir,
            "mono1",
            _rows("mono1", {"Caffeine": 0.1, "Aspirin": 0.2, "Ruxolitinib": 0.7, "Sirolimus": 0.8}),
            4,
        )
        np.savez(
            cdir / "lfc.npz",
            genes=np.array(genes),
            drugs=np.array(ab_drugs),
            compartments=np.array(["mono1"]),
            rev_mono1=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            lfc_mono1=mat,
        )

    missing_l1000 = tmp_path / "does_not_exist_l1000.json"
    out_json = tmp_path / "summary.json"
    with pytest.raises(FileNotFoundError, match="Expected LINCS L1000 comparator file not found"):
        au.main(
            [
                "--upgrades-dir",
                str(up_dir),
                "--gse163005-summary",
                str(g163_sum),
                "--gse163005-boot",
                str(g163_boot),
                "--l1000-json",
                str(missing_l1000),
                "--output-json",
                str(out_json),
            ]
        )

    rc = au.main(
        [
            "--upgrades-dir",
            str(up_dir),
            "--gse163005-summary",
            str(g163_sum),
            "--gse163005-boot",
            str(g163_boot),
            "--l1000-json",
            str(missing_l1000),
            "--skip-l1000",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert "lincs_l1000_subset" not in written["cross_decoder"]["decoders"]


def test_build_cellxgene_cohort_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bc = _load_script_module("build_cellxgene_cohort", "scripts/build_cellxgene_cohort.py")

    def _run_mock(
        obs_records: list[dict[str, str]],
        mat_data: np.ndarray,
        min_cells_per_donor: int = 3,
    ) -> None:
        raw_ensembl = ["ENSG01", "ENSG02"]
        raw_symbols = ["ISG15", "P2RY12"]
        obs_df = pd.DataFrame(obs_records, index=[f"c_{i}" for i in range(len(obs_records))])
        var_df = pd.DataFrame({"feature_name": raw_symbols}, index=raw_ensembl)
        raw_mat = sparse.csr_matrix(mat_data.astype(np.float32))
        fake_raw = types.SimpleNamespace(X=raw_mat, var=var_df, var_names=var_df.index, n_vars=2)
        fake_ad = types.SimpleNamespace(
            X=np.zeros((len(obs_records), 2), dtype=np.float32),
            obs=obs_df,
            var=var_df,
            var_names=var_df.index,
            layers={},
            raw=fake_raw,
            n_obs=len(obs_records),
            n_vars=2,
            isbacked=True,
            file=types.SimpleNamespace(close=lambda: None),
        )
        h5ad_path = tmp_path / "err_test.h5ad"
        h5ad_path.write_bytes(b"mock")
        monkeypatch.setitem(
            sys.modules,
            "anndata",
            types.SimpleNamespace(read_h5ad=lambda path, backed=None: fake_ad),
        )
        bc.build_cellxgene_cohort_archives(
            h5ad_path=h5ad_path,
            protein_coding_genes=["ISG15", "P2RY12"],
            out_compartments_npz=tmp_path / "c.npz",
            out_donor_counts_npz=tmp_path / "d.npz",
            out_disease_signatures_json=tmp_path / "s.json",
            min_cells_per_donor=min_cells_per_donor,
            min_donors_per_group=2,
            min_matched_genes=2,
            top_n_sig_genes=1,
            allowed_cell_types=["classical monocyte"],
        )

    # 1. Mixed-diagnosis sparse donor (< min_cells_per_donor in each state) must fail before skip
    base_obs: list[dict[str, str]] = []
    for d in ("D1", "D2"):
        for _ in range(3):
            base_obs.append(
                {
                    "disease": "systemic lupus erythematosus",
                    "cell_type": "classical monocyte",
                    "donor_id": d,
                }
            )
    for d in ("C1", "C2"):
        for _ in range(3):
            base_obs.append(
                {"disease": "normal", "cell_type": "classical monocyte", "donor_id": d}
            )
    mixed_obs = base_obs + [
        {
            "disease": "systemic lupus erythematosus",
            "cell_type": "classical monocyte",
            "donor_id": "MIXED",
        },
        {"disease": "normal", "cell_type": "classical monocyte", "donor_id": "MIXED"},
    ]
    mat_ok = np.ones((len(mixed_obs), 2), dtype=np.float32) * 5.0
    with pytest.raises(ValueError, match="Donors appear in both Disease and Control"):
        _run_mock(mixed_obs, mat_ok, min_cells_per_donor=3)

    # 2. Retained donor with zero total counts across matched genes must raise
    mat_zero_donor = np.ones((len(base_obs), 2), dtype=np.float32) * 5.0
    mat_zero_donor[:3, :] = 0.0  # D1 has 0 counts in all cells
    with pytest.raises(ValueError, match="zero total counts"):
        _run_mock(base_obs, mat_zero_donor, min_cells_per_donor=3)
