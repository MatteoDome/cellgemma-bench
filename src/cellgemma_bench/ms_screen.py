"""Phase 2 MS disease-reversal scoring, safety flags, and drug candidate panel."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from cellgemma_bench.metrics import pearson_delta, top_k_deg_metrics

PYROPTOSIS_GENES: Final[tuple[str, ...]] = (
    "NLRP3",
    "CASP1",
    "GSDMD",
    "IL1B",
    "IL18",
)
TNF_AXIS_GENES: Final[tuple[str, ...]] = (
    "TNF",
    "TNFRSF1A",
    "TNFRSF1B",
    "NFKBIA",
)
HOMEOSTATIC_MICROGLIA_GENES: Final[tuple[str, ...]] = (
    "P2RY12",
    "TMEM119",
    "CX3CR1",
    "SALL1",
)
DAM_GPNMB_GENES: Final[tuple[str, ...]] = (
    "GPNMB",
    "SPP1",
    "APOE",
    "TREM2",
    "CD68",
    "LPL",
)
COMPLEMENT_C1Q_GENES: Final[tuple[str, ...]] = (
    "C1QA",
    "C1QB",
    "C1QC",
)


@dataclass(frozen=True)
class DrugCandidate:
    """Small-molecule candidate with PubChem-verified canonical SMILES."""

    name: str
    pubchem_cid: int
    smiles: str
    category: str
    concentration: str
    mechanism_note: str


# Canonical SMILES verified against PubChem PUG-REST (CIDs included).
DEFAULT_MS_DRUG_PANEL: Final[tuple[DrugCandidate, ...]] = (
    DrugCandidate(
        name="Dimethyl fumarate",
        pubchem_cid=637568,
        smiles="COC(=O)C=CC(=O)OC",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note="Approved oral MS therapy; NRF2 activation and NF-kB modulation",
    ),
    DrugCandidate(
        name="Monomethyl fumarate",
        pubchem_cid=5369209,
        smiles="COC(=O)C=CC(=O)O",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note="Active metabolite of dimethyl fumarate and diroximel fumarate",
    ),
    DrugCandidate(
        name="Fingolimod",
        pubchem_cid=107970,
        smiles="CCCCCCCCC1=CC=C(C=C1)CCC(CO)(CO)N",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note="CNS-penetrant S1P receptor modulator approved for relapsing MS",
    ),
    DrugCandidate(
        name="Siponimod",
        pubchem_cid=44599207,
        smiles="CCC1=C(C=CC(=C1)C(=NOCC2=CC(=C(C=C2)C3CCCCC3)C(F)(F)F)C)CN4CC(C4)C(=O)O",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note=(
            "Selective S1PR1/S1PR5 modulator approved for active secondary progressive MS"
        ),
    ),
    DrugCandidate(
        name="Teriflunomide",
        pubchem_cid=54684141,
        smiles="CC(=C(C#N)C(=O)NC1=CC=C(C=C1)C(F)(F)F)O",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note="DHODH inhibitor approved for relapsing MS",
    ),
    DrugCandidate(
        name="Cladribine",
        pubchem_cid=20279,
        smiles="C1C(C(OC1N2C=NC3=C(N=C(N=C32)Cl)N)CO)O",
        category="approved_ms",
        concentration="1.0 uM",
        mechanism_note="Purine analog immune reconstitution therapy; crosses blood-brain barrier",
    ),
    DrugCandidate(
        name="Tolebrutinib",
        pubchem_cid=124111565,
        smiles="C=CC(=O)N1CCCC(C1)N2C3=C(C(=NC=C3)N)N(C2=O)C4=CC=C(C=C4)OC5=CC=CC=C5",
        category="cns_btk_inhibitor",
        concentration="1.0 uM",
        mechanism_note="Brain-penetrant BTK inhibitor tested in progressive MS (HERCULES)",
    ),
    DrugCandidate(
        name="Evobrutinib",
        pubchem_cid=71479709,
        smiles="C=CC(=O)N1CCC(CC1)CNC2=NC=NC(=C2C3=CC=C(C=C3)OC4=CC=CC=C4)N",
        category="cns_btk_inhibitor",
        concentration="1.0 uM",
        mechanism_note="Covalent BTK inhibitor targeting B-cell and myeloid activation",
    ),
    DrugCandidate(
        name="Baricitinib",
        pubchem_cid=44205240,
        smiles="CCS(=O)(=O)N1CC(C1)(CC#N)N2C=C(C=N2)C3=C4C=CNC4=NC=N3",
        category="jak_inhibitor",
        concentration="1.0 uM",
        mechanism_note="JAK1/JAK2 inhibitor suppressing Type I IFN and cytokine signaling",
    ),
    DrugCandidate(
        name="Ibudilast",
        pubchem_cid=3671,
        smiles="CC(C)C1=NN2C=CC=CC2=C1C(=O)C(C)C",
        category="neuroimmune_repurposing",
        concentration="1.0 uM",
        mechanism_note="BBB-penetrant PDE4/MIF inhibitor tested in progressive MS (SPRINT-MS)",
    ),
    DrugCandidate(
        name="Minocycline",
        pubchem_cid=54675783,
        smiles="CN(C)C1C2CC3CC4=C(C=CC(=C4C(=C3C(=O)C2(C(=C(C1=O)C(=O)N)O)O)O)O)N(C)C",
        category="neuroimmune_repurposing",
        concentration="1.0 uM",
        mechanism_note="CNS-penetrant microglial activation and MMP modulator",
    ),
    DrugCandidate(
        name="Simvastatin",
        pubchem_cid=54454,
        smiles="CCC(C)(C)C(=O)OC1CC(C=C2C1C(C(C=C2)C)CCC3CC(CC(=O)O3)O)C",
        category="neuroimmune_repurposing",
        concentration="1.0 uM",
        mechanism_note="Lipophilic statin tested in secondary progressive MS (MS-STAT / MS-STAT2)",
    ),
    DrugCandidate(
        name="Metformin",
        pubchem_cid=4091,
        smiles="CN(C)C(=N)N=C(N)N",
        category="neuroimmune_repurposing",
        concentration="1.0 uM",
        mechanism_note="AMPK activator promoting remyelination competence in aged OPCs",
    ),
    DrugCandidate(
        name="Pioglitazone",
        pubchem_cid=4829,
        smiles="CCC1=CN=C(C=C1)CCOC2=CC=C(C=C2)CC3C(=O)NC(=O)S3",
        category="neuroimmune_repurposing",
        concentration="1.0 uM",
        mechanism_note="CNS-penetrant PPAR-gamma agonist attenuating myeloid neuroinflammation",
    ),
    DrugCandidate(
        name="Sirolimus",
        pubchem_cid=5284616,
        smiles=(
            "CC1CCC2CC(C(=CC=CC=CC(CC(C(=O)C(C(C(=CC(C(=O)CC(OC(=O)C3CCCCN3C(=O)C(=O)"
            "C1(O2)O)C(C)CC4CCC(C(C4)OC)O)C)C)O)OC)C)C)C)OC"
        ),
        category="neuroimmune_repurposing",
        concentration="0.5 uM",
        mechanism_note="mTOR inhibitor suppressing activated T-cell proliferation and DAM state",
    ),
    DrugCandidate(
        name="Clemastine",
        pubchem_cid=26987,
        smiles="CC(C1=CC=CC=C1)(C2=CC=C(C=C2)Cl)OCCC3CCCN3C",
        category="safety_probe_pyroptosis",
        concentration="1.0 uM",
        mechanism_note=(
            "Remyelination probe linked to pyroptosis/disability worsening in progressive MS "
            "(PMC12077908)"
        ),
    ),
    DrugCandidate(
        name="Lenalidomide",
        pubchem_cid=216326,
        smiles="C1CC(=O)NC(=O)C1N2CC3=C(C2=O)C=CC=C3N",
        category="safety_probe_tnf",
        concentration="1.0 uM",
        mechanism_note="TNF-alpha synthesis inhibitor included as TNF-paradox safety probe",
    ),
)

# Panel B: 5 negative-control everyday drugs + 17 untested frontier CNS/MS molecules.
PANEL_B_MS_DRUG_PANEL: Final[tuple[DrugCandidate, ...]] = (
    DrugCandidate(
        name="Acetaminophen",
        pubchem_cid=1983,
        smiles="CC(=O)NC1=CC=C(C=C1)O",
        category="negative_control",
        concentration="1.0 uM",
        mechanism_note="Negative control analgesic without MS disease-modifying mechanism",
    ),
    DrugCandidate(
        name="Caffeine",
        pubchem_cid=2519,
        smiles="CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        category="negative_control",
        concentration="1.0 uM",
        mechanism_note="Negative control CNS stimulant adenosine antagonist",
    ),
    DrugCandidate(
        name="Aspirin",
        pubchem_cid=2244,
        smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
        category="negative_control",
        concentration="1.0 uM",
        mechanism_note="Negative control COX inhibitor NSAID",
    ),
    DrugCandidate(
        name="Omeprazole",
        pubchem_cid=4594,
        smiles="CC1=CN=C(C(=C1OC)C)CS(=O)C2=NC3=C(N2)C=C(C=C3)OC",
        category="negative_control",
        concentration="1.0 uM",
        mechanism_note="Negative control proton-pump inhibitor",
    ),
    DrugCandidate(
        name="Atenolol",
        pubchem_cid=2249,
        smiles="CC(C)NCC(COC1=CC=C(C=C1)CC(=O)N)O",
        category="negative_control",
        concentration="1.0 uM",
        mechanism_note="Negative control hydrophilic beta-1 blocker",
    ),
    DrugCandidate(
        name="Deucravacitinib",
        pubchem_cid=134821691,
        smiles="CNC(=O)C1=NN=C(C=C1NC2=CC=CC(=C2OC)C3=NN(C=N3)C)NC(=O)C4CC4",
        category="tyk2_jak_ifn",
        concentration="1.0 uM",
        mechanism_note="Selective allosteric TYK2 inhibitor blocking Type I IFN / IL-23 axis",
    ),
    DrugCandidate(
        name="Ruxolitinib",
        pubchem_cid=25126798,
        smiles="C1CCC(C1)C(CC#N)N2C=C(C=N2)C3=C4C=CNC4=NC=N3",
        category="tyk2_jak_ifn",
        concentration="1.0 uM",
        mechanism_note="JAK1/JAK2 inhibitor blocking interferon and cytokine signaling",
    ),
    DrugCandidate(
        name="Tofacitinib",
        pubchem_cid=9926791,
        smiles="CC1CCN(CC1N(C)C2=NC=NC3=C2C=CN3)C(=O)CC#N",
        category="tyk2_jak_ifn",
        concentration="1.0 uM",
        mechanism_note="JAK1/JAK3 inhibitor attenuating adaptive T and innate cytokines",
    ),
    DrugCandidate(
        name="Everolimus",
        pubchem_cid=6442177,
        smiles=(
            "CC1CCC2CC(C(=CC=CC=CC(CC(C(=O)C(C(C(=CC(C(=O)CC(OC(=O)C3CCCCN3C(=O)C(=O)"
            "C1(O2)O)C(C)CC4CCC(C(C4)OC)OCCO)C)C)O)OC)C)C)C)OC"
        ),
        category="mtor_rapalog",
        concentration="0.5 uM",
        mechanism_note="Brain-penetrant mTORC1 rapalog analog of sirolimus",
    ),
    DrugCandidate(
        name="Temsirolimus",
        pubchem_cid=6918289,
        smiles=(
            "CC1CCC2CC(C(=CC=CC=CC(CC(C(=O)C(C(C(=CC(C(=O)CC(OC(=O)C3CCCCN3C(=O)C(=O)"
            "C1(O2)O)C(C)CC4CCC(C(C4)OC)OC(=O)C(C)(CO)CO)C)C)O)OC)C)C)C)OC"
        ),
        category="mtor_rapalog",
        concentration="0.5 uM",
        mechanism_note="Esterified sirolimus prodrug inhibiting mTORC1",
    ),
    DrugCandidate(
        name="Torin 1",
        pubchem_cid=49836027,
        smiles=(
            "CCC(=O)N1CCN(CC1)C2=C(C=C(C=C2)N3C(=O)C=CC4=CN=C5C=CC(=CC5=C43)"
            "C6=CC7=CC=CC=C7N=C6)C(F)(F)F"
        ),
        category="mtor_rapalog",
        concentration="0.5 uM",
        mechanism_note="ATP-competitive dual mTORC1/mTORC2 catalytic inhibitor",
    ),
    DrugCandidate(
        name="Omaveloxolone",
        pubchem_cid=71811910,
        smiles=(
            "CC1(CCC2(CCC3(C(C2C1)C(=O)C=C4C3(CCC5C4(C=C(C(=O)C5(C)C)C#N)C)C)C)"
            "NC(=O)C(C)(F)F)C"
        ),
        category="nrf2_activator",
        concentration="1.0 uM",
        mechanism_note="Approved CNS-active NRF2 activator protecting against oxidative stress",
    ),
    DrugCandidate(
        name="Sulforaphane",
        pubchem_cid=5350,
        smiles="CS(=O)CCCCN=C=S",
        category="nrf2_activator",
        concentration="1.0 uM",
        mechanism_note="BBB-penetrant isothiocyanate NRF2 antioxidant inducer",
    ),
    DrugCandidate(
        name="Fenebrutinib",
        pubchem_cid=86567195,
        smiles=(
            "CC1CN(CCN1C2=CN=C(C=C2)NC3=CC(=CN(C3=O)C)C4=C(C(=NC=C4)"
            "N5CCN6C7=C(CC(C7)(C)C)C=C6C5=O)CO)C8COC8"
        ),
        category="cns_btk_inhibitor",
        concentration="1.0 uM",
        mechanism_note="Non-covalent CNS-penetrant BTK inhibitor in Phase 3 MS trials",
    ),
    DrugCandidate(
        name="Remibrutinib",
        pubchem_cid=118107483,
        smiles=(
            "CC1=C(C=C(C=C1NC(=O)C2=C(C=C(C=C2)C3CC3)F)F)"
            "C4=C(C(=NC=N4)N)OCCN(C)C(=O)C=C"
        ),
        category="cns_btk_inhibitor",
        concentration="1.0 uM",
        mechanism_note="Selective covalent BTK inhibitor in Phase 3 MS trials",
    ),
    DrugCandidate(
        name="Masitinib",
        pubchem_cid=10074640,
        smiles="CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC(=CS4)C5=CN=CC=C5",
        category="progressive_ms_frontier",
        concentration="1.0 uM",
        mechanism_note="c-Kit/Lyn/Fyn tyrosine kinase inhibitor in Phase 3 progressive MS",
    ),
    DrugCandidate(
        name="MCC950",
        pubchem_cid=9910393,
        smiles="CC(C)(C1=COC(=C1)S(=O)(=O)NC(=O)NC2=C3CCCC3=CC4=C2CCC4)O",
        category="progressive_ms_frontier",
        concentration="1.0 uM",
        mechanism_note="Selective NLRP3 inflammasome inhibitor blocking pyroptosis/IL-1B",
    ),
    DrugCandidate(
        name="Pexidartinib",
        pubchem_cid=25151352,
        smiles="C1=CC(=NC=C1CC2=CNC3=C2C=C(C=N3)Cl)NCC4=CN=C(C=C4)C(F)(F)F",
        category="progressive_ms_frontier",
        concentration="1.0 uM",
        mechanism_note="CSF1R inhibitor modulating microglial and monocyte homeostasis",
    ),
    DrugCandidate(
        name="Necrostatin-1",
        pubchem_cid=2828334,
        smiles="CN1C(=O)C(NC1=S)CC2=CNC3=CC=CC=C32",
        category="progressive_ms_frontier",
        concentration="1.0 uM",
        mechanism_note="RIPK1 kinase inhibitor protecting oligodendrocytes from necroptosis",
    ),
    DrugCandidate(
        name="Alpha-lipoic acid",
        pubchem_cid=864,
        smiles="C1CSSC1CCCCC(=O)O",
        category="neuroprotection_repurposing",
        concentration="1.0 uM",
        mechanism_note="Mitochondrial antioxidant tested in secondary progressive MS",
    ),
    DrugCandidate(
        name="Bexarotene",
        pubchem_cid=82146,
        smiles="CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(CCC2(C)C)(C)C",
        category="neuroprotection_repurposing",
        concentration="1.0 uM",
        mechanism_note="RXR agonist tested for OPC differentiation/remyelination in MS",
    ),
    DrugCandidate(
        name="Valproic acid",
        pubchem_cid=3121,
        smiles="CCCC(CCC)C(=O)O",
        category="neuroprotection_repurposing",
        concentration="1.0 uM",
        mechanism_note="HDAC inhibitor epigenetic neuroprotection repurposing probe",
    ),
)

PANEL_A_TOP_ANCHORS: Final[tuple[str, ...]] = (
    "Monomethyl fumarate",
    "Minocycline",
    "Metformin",
    "Sirolimus",
)


def _build_anchored_panel_b() -> tuple[DrugCandidate, ...]:
    """Combine top Panel A CSF anchors with Panel B candidates."""
    by_name = {c.name: c for c in DEFAULT_MS_DRUG_PANEL}
    missing = [name for name in PANEL_A_TOP_ANCHORS if name not in by_name]
    if missing:
        raise ValueError(f"Missing Panel A anchor drugs in DEFAULT_MS_DRUG_PANEL: {missing}")
    anchors = tuple(by_name[name] for name in PANEL_A_TOP_ANCHORS)
    return (*anchors, *PANEL_B_MS_DRUG_PANEL)


PANEL_B_ANCHORED_DRUG_PANEL: Final[tuple[DrugCandidate, ...]] = _build_anchored_panel_b()

DRUG_PANELS: Final[dict[str, tuple[DrugCandidate, ...]]] = {
    "panel_a": DEFAULT_MS_DRUG_PANEL,
    "panel_b": PANEL_B_MS_DRUG_PANEL,
    "panel_b_anchored": PANEL_B_ANCHORED_DRUG_PANEL,
    "all": (*DEFAULT_MS_DRUG_PANEL, *PANEL_B_MS_DRUG_PANEL),
}


def classify_diagnosis_values(values: Sequence[str]) -> tuple[list[str], list[str]]:
    """Classify .obs diagnosis labels into MS vs control groups using token boundaries."""
    neg_tokens = {"NON", "NO", "NOT", "CTRL", "CONTROL", "IIH", "HC", "HEALTHY", "NEG"}
    ms_tokens = {"MS", "RRMS", "PPMS", "SPMS", "CIS"}
    ms_hits: list[str] = []
    ctrl_hits: list[str] = []
    for raw in values:
        label = str(raw).strip()
        if not label:
            continue
        upper = label.upper()
        parts = {part for part in re.split(r"[^A-Z0-9]+", upper) if part}
        if parts & neg_tokens:
            ctrl_hits.append(label)
        elif (parts & ms_tokens) or upper == "MULTIPLE SCLEROSIS":
            ms_hits.append(label)
    return sorted(set(ms_hits)), sorted(set(ctrl_hits))


def compute_reversal_axis(
    inflamed_expr: npt.NDArray[np.float32],
    homeostatic_expr: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Compute target disease-reversal expression vector (homeostatic - inflamed)."""
    inflamed = np.asarray(inflamed_expr, dtype=np.float32)
    homeostatic = np.asarray(homeostatic_expr, dtype=np.float32)
    if inflamed.ndim != 1 or homeostatic.ndim != 1:
        raise ValueError(
            f"Expected 1D expression vectors, got shapes {inflamed.shape} and {homeostatic.shape}"
        )
    if inflamed.shape != homeostatic.shape or inflamed.size == 0:
        raise ValueError(
            f"Shape mismatch or empty vectors: {inflamed.shape} vs {homeostatic.shape}"
        )
    if not (np.all(np.isfinite(inflamed)) and np.all(np.isfinite(homeostatic))):
        raise ValueError("Expression vectors must be finite")

    reversal = (homeostatic - inflamed).astype(np.float32)
    if float(np.linalg.norm(reversal.astype(np.float64))) == 0.0:
        raise ValueError("Disease-reversal vector has zero L2 norm")
    return reversal


def _panel_summary(
    pred_arr: npt.NDArray[np.float32],
    gene_to_idx: dict[str, int],
    panel_genes: tuple[str, ...],
) -> tuple[float | None, int, list[float]]:
    vals = [float(pred_arr[gene_to_idx[g]]) for g in panel_genes if g in gene_to_idx]
    if not vals:
        return None, 0, []
    return float(np.mean(vals)), len(vals), vals


def _build_gene_to_idx(genes: Sequence[str]) -> dict[str, int]:
    gene_to_idx: dict[str, int] = {}
    for idx, g in enumerate(genes):
        sym = str(g).strip().upper()
        if sym not in gene_to_idx:
            gene_to_idx[sym] = idx
    return gene_to_idx


def compute_contrastive_lfc_matrix(
    lfc_mat: npt.NDArray[np.float64],
    neg_indices: Sequence[int],
) -> npt.NDArray[np.float64]:
    """Subtract negative-control centroid from each row (leave-one-out for controls)."""
    mat = np.asarray(lfc_mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"lfc_mat must be a non-empty 2D array, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("lfc_mat must be finite")
    uniq_negs = list(dict.fromkeys(neg_indices))
    if len(uniq_negs) != len(neg_indices):
        raise ValueError("neg_indices must not contain duplicates")
    if len(uniq_negs) < 2:
        raise ValueError(f"At least 2 negative controls required for LOO, got {len(uniq_negs)}")
    if any(idx < 0 or idx >= mat.shape[0] for idx in uniq_negs):
        raise IndexError(f"neg_indices out of bounds for {mat.shape[0]} rows: {uniq_negs}")

    neg_sum = np.sum(mat[uniq_negs], axis=0)
    neg_set = set(uniq_negs)
    n_neg = len(uniq_negs)
    out = np.empty_like(mat, dtype=np.float64)
    for row_idx in range(mat.shape[0]):
        if row_idx in neg_set:
            centroid = (neg_sum - mat[row_idx]) / float(n_neg - 1)
        else:
            centroid = neg_sum / float(n_neg)
        out[row_idx] = mat[row_idx] - centroid
    return out


def score_drug_reversal(
    pred_delta: npt.NDArray[np.float32],
    reversal_vec: npt.NDArray[np.float32],
    genes: Sequence[str],
    mean_shift_delta: npt.NDArray[np.float32],
    top_k: int = 20,
    pyroptosis_threshold: float = 0.05,
    tnf_suppression_threshold: float = -0.05,
) -> dict[str, Any]:
    """Score predicted drug delta against an MS reversal vector with MS safety checks."""
    pred_arr = np.asarray(pred_delta, dtype=np.float32)
    rev_arr = np.asarray(reversal_vec, dtype=np.float32)
    mean_arr = np.asarray(mean_shift_delta, dtype=np.float32)

    if pred_arr.ndim != 1 or rev_arr.ndim != 1 or mean_arr.ndim != 1:
        raise ValueError("pred_delta, reversal_vec, and mean_shift_delta must be 1D arrays")
    if not (pred_arr.shape == rev_arr.shape == mean_arr.shape):
        raise ValueError(
            f"Vector shape mismatch: pred={pred_arr.shape}, rev={rev_arr.shape}, "
            f"mean_shift={mean_arr.shape}"
        )
    if pred_arr.size != len(genes):
        raise ValueError(f"Vector length {pred_arr.size} != genes length {len(genes)}")
    if not (
        np.all(np.isfinite(pred_arr))
        and np.all(np.isfinite(rev_arr))
        and np.all(np.isfinite(mean_arr))
    ):
        raise ValueError("Input vectors must be finite")

    norm_pred = float(np.linalg.norm(pred_arr.astype(np.float64)))
    norm_rev = float(np.linalg.norm(rev_arr.astype(np.float64)))
    if norm_rev == 0.0:
        raise ValueError("reversal_vec must have non-zero L2 norm")
    if norm_pred == 0.0:
        raise ValueError("pred_delta must have non-zero L2 norm")

    dot = float(np.dot(pred_arr.astype(np.float64), rev_arr.astype(np.float64)))
    reversal_cosine = dot / (norm_pred * norm_rev)
    reversal_pearson = pearson_delta(pred_arr, rev_arr)
    mean_shift_pearson = pearson_delta(mean_arr, rev_arr)
    deg = top_k_deg_metrics(pred_arr, rev_arr, k=top_k)

    gene_to_idx = _build_gene_to_idx(genes)
    pyro_mean, pyro_n, pyro_vals = _panel_summary(pred_arr, gene_to_idx, PYROPTOSIS_GENES)
    tnf_mean, tnf_n, _ = _panel_summary(pred_arr, gene_to_idx, TNF_AXIS_GENES)
    homeo_mean, homeo_n, _ = _panel_summary(pred_arr, gene_to_idx, HOMEOSTATIC_MICROGLIA_GENES)
    dam_mean, dam_n, _ = _panel_summary(pred_arr, gene_to_idx, DAM_GPNMB_GENES)
    c1q_mean, c1q_n, _ = _panel_summary(pred_arr, gene_to_idx, COMPLEMENT_C1Q_GENES)

    pyro_n_elevated = sum(1 for val in pyro_vals if val > pyroptosis_threshold)
    pyroptosis_flag = bool(
        (pyro_mean is not None and pyro_mean > pyroptosis_threshold) or pyro_n_elevated >= 2
    )
    tnf_suppression_flag = bool(tnf_mean is not None and tnf_mean < tnf_suppression_threshold)

    return {
        "reversal_pearson": reversal_pearson,
        "reversal_cosine": reversal_cosine,
        "mean_shift_pearson": mean_shift_pearson,
        "delta_vs_mean_shift": (
            reversal_pearson - mean_shift_pearson
            if np.isfinite(reversal_pearson) and np.isfinite(mean_shift_pearson)
            else float("nan")
        ),
        "reversal_sign_accuracy": deg["sign_accuracy"],
        "reversal_topk_directional_precision": deg["topk_directional_precision"],
        "reversal_topk_jaccard": deg["topk_jaccard"],
        "pyroptosis_mean_lfc": pyro_mean,
        "pyroptosis_n_genes": pyro_n,
        "pyroptosis_n_elevated": pyro_n_elevated,
        "pyroptosis_flag": pyroptosis_flag,
        "tnf_axis_mean_lfc": tnf_mean,
        "tnf_axis_n_genes": tnf_n,
        "tnf_suppression_flag": tnf_suppression_flag,
        "homeostatic_microglia_mean_lfc": homeo_mean,
        "homeostatic_microglia_n_genes": homeo_n,
        "dam_gpnmb_mean_lfc": dam_mean,
        "dam_gpnmb_n_genes": dam_n,
        "complement_c1q_mean_lfc": c1q_mean,
        "complement_c1q_n_genes": c1q_n,
    }


def compute_contrastive_reversal_scores(
    pred_lfcs_by_drug: Mapping[str, npt.NDArray[np.float32]],
    reversal_vec: npt.NDArray[np.float32],
    genes: Sequence[str],
    negative_control_names: Sequence[str],
) -> dict[str, dict[str, float | None]]:
    """Score drugs on negative-control-subtracted LFCs (leave-one-out for controls)."""
    if not pred_lfcs_by_drug:
        raise ValueError("pred_lfcs_by_drug must be non-empty")
    neg_names = list(dict.fromkeys(negative_control_names))
    if len(neg_names) != len(negative_control_names):
        raise ValueError("negative_control_names must not contain duplicates")
    if len(neg_names) < 2:
        raise ValueError(
            f"At least 2 negative controls required for LOO calibration, got {len(neg_names)}"
        )
    missing_negs = [n for n in neg_names if n not in pred_lfcs_by_drug]
    if missing_negs:
        raise KeyError(f"Negative controls missing from pred_lfcs_by_drug: {missing_negs}")

    rev_arr = np.asarray(reversal_vec, dtype=np.float32)
    if rev_arr.ndim != 1 or rev_arr.size != len(genes):
        raise ValueError(
            f"reversal_vec must be 1D with length {len(genes)}, got shape {rev_arr.shape}"
        )
    if not np.all(np.isfinite(rev_arr)):
        raise ValueError("reversal_vec must be finite")
    rev64 = rev_arr.astype(np.float64)
    norm_rev = float(np.linalg.norm(rev64))
    if norm_rev == 0.0:
        raise ValueError("reversal_vec must have non-zero L2 norm")

    drug_names = list(pred_lfcs_by_drug.keys())
    rows: list[npt.NDArray[np.float64]] = []
    for drug_name in drug_names:
        arr = np.asarray(pred_lfcs_by_drug[drug_name], dtype=np.float64)
        if arr.ndim != 1 or arr.size != len(genes):
            raise ValueError(
                f"Prediction LFC for {drug_name!r} must be 1D with length {len(genes)}, "
                f"got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Prediction LFC for {drug_name!r} must be finite")
        rows.append(arr)

    gene_to_idx = _build_gene_to_idx(genes)
    c1q_indices = [gene_to_idx[g] for g in COMPLEMENT_C1Q_GENES if g in gene_to_idx]

    name_to_row = {name: i for i, name in enumerate(drug_names)}
    neg_indices = [name_to_row[n] for n in neg_names]
    contrastive_mat = compute_contrastive_lfc_matrix(np.vstack(rows), neg_indices)

    results: dict[str, dict[str, float | None]] = {}
    for row_idx, drug_name in enumerate(drug_names):
        contrastive = contrastive_mat[row_idx]
        norm_c = float(np.linalg.norm(contrastive))
        if norm_c == 0.0:
            c_pearson = float("nan")
            c_cosine = float("nan")
        else:
            c_pearson = pearson_delta(contrastive.astype(np.float32), rev_arr)
            c_cosine = float(np.dot(contrastive, rev64) / (norm_c * norm_rev))
        c_c1q_mean = float(np.mean(contrastive[c1q_indices])) if c1q_indices else None
        results[drug_name] = {
            "contrastive_reversal_pearson": c_pearson,
            "contrastive_reversal_cosine": c_cosine,
            "contrastive_complement_c1q_mean_lfc": c_c1q_mean,
        }
    return results
