"""Offline deterministic and live canary tests for med-chem profiling, ChEMBL selectivity, and buyability triage."""

from __future__ import annotations

import asyncio
import csv
import importlib.metadata
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from scipy.stats import fisher_exact
from typer.testing import CliRunner

import litmus_bio
from litmus_bio import cli
from litmus_bio.audit.models import (
    BatchTriageResult,
    CoverageManifest,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.audit.selectivity import (
    CORE_SAFETY_PANEL,
    SelectivityProfile,
    profile_target_selectivity,
)
from litmus_bio.benchmark.baselines import check_benchmark_shortcuts
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.catalog import (
    CATALOG_ENTRY_POINT_GROUP,
    BuyabilityReport,
    CatalogLookupResult,
    classify_buy_vs_make,
    evaluate_buyability,
    get_catalog_provider,
)
from litmus_bio.chem.descriptors import compute_cns_mpo
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.chem.medchem import (
    ADMET_ENTRY_POINT_GROUP,
    ADMET_ENV_VAR,
    ADMETPrediction,
    StructuralAlertHit,
    compute_sa_score,
    evaluate_pains_class_imbalance,
    get_admet_provider,
    list_admet_providers,
    profile_medchem,
)
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.mcp_server import mcp

PIRFENIDONE_SMILES = "Cc1ccc(=O)n(-c2ccccc2)c1"
PIRFENIDONE_INCHIKEY = "ISWRGOKTTBVCFA-UHFFFAOYSA-N"
TACRINE_SMILES = "Nc1c2ccccc2nc2c1CCCC2"
TACRINE_INCHIKEY = "YLJREFDVOIBQDA-UHFFFAOYSA-N"
IBRUTINIB_SMILES = "C=CC(=O)N1CCC[C@H](C1)n2nc(-c3ccc(Oc4ccccc4)cc3)c5c(N)ncnc25"
RHODANINE_SMILES = "O=C1NC(=S)SC1=Cc2ccccc2"
PACLITAXEL_SMILES = (
    "CC1=C2[C@@]([C@]([C@H]([C@@H]3[C@]4([C@H](OC4)C[C@@H]([C@]3(C(=O)[C@@H]2OC(=O)C)C)O)"
    "OC(=O)C)OC(=O)c5ccccc5)(C[C@@H]1OC(=O)[C@H](O)[C@@H](NC(=O)c6ccccc6)c7ccccc7)O)(C)C"
)


@dataclass
class _FakeEntryPoint:
    name: str
    value: Any
    fail_load: Exception | None = None

    def load(self) -> Any:
        if self.fail_load is not None:
            raise self.fail_load
        return self.value


def test_medchem_direct_delegation_to_cns_mpo_reactivity_and_hygiene() -> None:
    pirf_prof = profile_medchem(PIRFENIDONE_SMILES)
    tac_prof = profile_medchem(TACRINE_SMILES)

    assert pirf_prof.cns_mpo == compute_cns_mpo(PIRFENIDONE_SMILES)
    assert tac_prof.cns_mpo == compute_cns_mpo(TACRINE_SMILES)
    assert pirf_prof.cns_mpo.cns_mpo >= 4.0
    assert tac_prof.cns_mpo.cns_mpo >= 4.0
    assert pirf_prof.cns_mpo.bbb_tier == "FAVORABLE"
    assert tac_prof.cns_mpo.bbb_tier == "FAVORABLE"

    ibr_prof = profile_medchem(IBRUTINIB_SMILES)
    assert ibr_prof.reactivity == profile_chemical_reactivity(ibr_prof.canonical_smiles)
    assert ibr_prof.reactivity.tier == "TARGETED_COVALENT_WARHEAD"
    assert "acrylamide" in ibr_prof.reactivity.warhead_names

    quinone_prof = profile_medchem("O=C1C=CC(=O)C=C1")
    assert quinone_prof.reactivity.tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    assert "quinone" in quinone_prof.reactivity.indiscriminate_alert_names

    acyl_halide_prof = profile_medchem("O=C(Cl)c1ccccc1")
    assert acyl_halide_prof.reactivity.tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    assert "acyl_halide" in acyl_halide_prof.reactivity.indiscriminate_alert_names

    # Single-API HCl salt strips counterion cleanly to parent tacrine
    salt_prof = profile_medchem(f"Cl.{TACRINE_SMILES}")
    assert salt_prof.canonical_smiles == tac_prof.canonical_smiles
    assert salt_prof.hygiene is not None
    assert salt_prof.hygiene.fragment_kind == "SINGLE_API_SALT_OR_SOLVATE"

    # Multi-API and racemic stereoisomer mixtures fail closed
    with pytest.raises(ValueError, match="Mixture quarantined"):
        profile_medchem(f"{TACRINE_SMILES}.{PIRFENIDONE_SMILES}")
    with pytest.raises(ValueError, match="Mixture quarantined"):
        profile_medchem("C[C@H](O)c1ccccc1.C[C@@H](O)c1ccccc1")
    with pytest.raises(ValueError, match="Invalid SMILES"):
        profile_medchem("not_valid_smiles$$$")


def test_sa_score_and_druglikeness_descriptors_and_unavailable_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pirf_prof = profile_medchem(PIRFENIDONE_SMILES)
    pac_prof = profile_medchem(PACLITAXEL_SMILES)

    assert pirf_prof.sa_score is not None and pirf_prof.sa_score < 3.0
    assert pac_prof.sa_score is not None and pac_prof.sa_score > 5.0
    assert pac_prof.sa_score - pirf_prof.sa_score > 3.0

    assert pirf_prof.n_chiral_centers == 0
    assert pirf_prof.ro5_violations == 0
    assert pirf_prof.veber_pass is True
    assert 0.0 < pirf_prof.qed <= 1.0
    assert pirf_prof.hba == 1
    assert pirf_prof.rotb == 1

    assert pac_prof.n_chiral_centers >= 10
    assert pac_prof.ro5_violations >= 2
    assert compute_sa_score(PIRFENIDONE_SMILES) == pirf_prof.sa_score

    # Fail-closed when RDKit Contrib SA_Score is absent (never fabricates an uncalibrated substitute)
    monkeypatch.setattr("litmus_bio.chem.medchem._load_rdkit_sascorer", lambda: None)
    assert compute_sa_score(PIRFENIDONE_SMILES) is None
    assert (
        classify_buy_vs_make(
            in_stock_vendors=[],
            make_on_demand_vendors=[],
            total_vendor_sources=0,
            sa_score=None,
            n_chiral_centers=0,
            coverage_complete=True,
        )
        == "UNKNOWN_AVAILABILITY"
    )


def test_secondary_alerts_pains_brenk_nih_lilly_strictly_heuristic_only() -> None:
    rhod_prof = profile_medchem(RHODANINE_SMILES)
    catalogs = {hit.catalog for hit in rhod_prof.secondary_alerts}
    assert "PAINS" in catalogs
    assert "BRENK" in catalogs
    assert "NIH" in catalogs
    assert all(hit.heuristic_only is True for hit in rhod_prof.secondary_alerts)

    nitro_prof = profile_medchem("O=[N+]([O-])c1ccc(C(=O)Nc2ccccc2)cc1")
    lilly_rules = {
        hit.rule_name for hit in nitro_prof.secondary_alerts if hit.catalog == "LILLY_DEMERIT"
    }
    assert "nitroarene" in lilly_rules
    assert all(hit.heuristic_only is True for hit in nitro_prof.secondary_alerts)

    with pytest.raises(ValueError, match="heuristic_only must be True"):
        StructuralAlertHit(
            catalog="PAINS",
            rule_name="ene_rhod_A(235)",
            description="PAINS_A",
            heuristic_only=False,
        )


def test_pains_class_imbalance_fisher_exact_and_non_deleting_shortcut_warning() -> None:
    import numpy as np

    # 13 clean drug-like actives (0/13 PAINS) vs 13 MW-matched inactives containing 3/13 PAINS scaffolds
    actives_13 = [
        "Cc1ccc(C(=O)Nc2ccc(F)cc2)cc1",
        "COc1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
        "CCc1ccc(C(=O)Nc2ccc(C)cc2)cc1",
        "Fc1ccc(C(=O)Nc2ccc(OC)cc2)cc1",
        "Clc1ccc(C(=O)Nc2ccc(C)cc2)cc1",
        "Cc1ccc(NC(=O)c2ccc(CN3CCOCC3)cc2)cc1",
        "COc1ccc(NC(=O)c2ccc(C(F)(F)F)cc2)cc1",
        "Cc1ccc(S(=O)(=O)Nc2ccc(F)cc2)cc1",
        "COc1ccc(S(=O)(=O)Nc2ccc(C)cc2)cc1",
        "Cc1nc2ccccc2c(=O)n1-c1ccccc1",
        "COc1nc2ccccc2c(=O)n1-c1ccc(F)cc1",
        "Cc1ccc(-c2nc3ccccc3o2)cc1",
        "COc1ccc(-c2nc3ccccc3s2)cc1",
    ]
    pains_3 = [
        "O=C1NC(=S)SC1=Cc2ccc(OC)cc2",
        "O=C1NC(=S)SC1=Cc2ccc(Cl)cc2",
        "O=C1C=CC(=O)c2ccccc21",
    ]
    clean_inactives_10 = [
        "Cc1ccc(C(=O)Nc2cccc(F)c2)cc1",
        "COc1ccc(C(=O)Nc2cccc(Cl)c2)cc1",
        "CCc1ccc(C(=O)Nc2cccc(C)c2)cc1",
        "Fc1ccc(C(=O)Nc2cccc(OC)c2)cc1",
        "Clc1ccc(C(=O)Nc2cccc(C)c2)cc1",
        "Cc1ccc(NC(=O)c2cccc(CN3CCOCC3)c2)cc1",
        "COc1ccc(NC(=O)c2cccc(C(F)(F)F)c2)cc1",
        "Cc1ccc(S(=O)(=O)Nc2cccc(F)c2)cc1",
        "COc1ccc(S(=O)(=O)Nc2cccc(C)c2)cc1",
        "Cc1ccc(-c2nc3ccccc3[nH]2)cc1",
    ]
    inactives_13 = pains_3 + clean_inactives_10

    smiles_all = actives_13 + inactives_13
    labels_all = [1] * 13 + [0] * 13

    bal = evaluate_pains_class_imbalance(smiles_all, labels_all)
    # NumPy integer and boolean arrays are accepted cleanly
    assert evaluate_pains_class_imbalance(smiles_all, np.array(labels_all, dtype=np.int64)) == bal
    assert evaluate_pains_class_imbalance(smiles_all, np.array(labels_all, dtype=bool)) == bal
    _, expected_p = fisher_exact([[0, 13], [3, 10]], alternative="two-sided")
    assert bal.n_pos == 13
    assert bal.n_neg == 13
    assert bal.pains_pos_count == 0
    assert bal.pains_neg_count == 3
    assert bal.pains_pos_rate == 0.0
    assert bal.pains_neg_rate == pytest.approx(3 / 13, abs=1e-5)
    assert bal.rate_diff == pytest.approx(-3 / 13, abs=1e-5)
    assert bal.fisher_exact_p == pytest.approx(float(expected_p), abs=1e-5)
    assert bal.warning is True

    # Balanced PAINS (1/13 vs 1/13) and clean (0/13 vs 0/13) do not warn
    balanced = evaluate_pains_class_imbalance(
        [pains_3[0], *actives_13[1:], pains_3[1], *clean_inactives_10, actives_13[0], actives_13[1]],
        [1] * 13 + [0] * 13,
    )
    assert balanced.pains_pos_count == 1
    assert balanced.pains_neg_count == 1
    assert balanced.warning is False

    clean_only = evaluate_pains_class_imbalance(
        actives_13 + clean_inactives_10 + actives_13[:3],
        [1] * 13 + [0] * 13,
    )
    assert clean_only.warning is False

    # Large-N low-rate-diff but Fisher-significant imbalance (0/120 vs 12/120 -> diff=-0.10, p<0.001)
    large_smiles = actives_13[:1] * 120 + pains_3[:1] * 12 + clean_inactives_10[:1] * 108
    large_labels = [1] * 120 + [0] * 120
    large_bal = evaluate_pains_class_imbalance(large_smiles, large_labels)
    assert abs(large_bal.rate_diff) < 0.15
    assert large_bal.fisher_exact_p < 0.01
    assert large_bal.warning is True

    # Wired into check_benchmark_shortcuts() with ZERO deleted rows
    rows = [{"smiles": s, "label": y} for s, y in zip(smiles_all, labels_all, strict=True)]
    rep = check_benchmark_shortcuts(rows, n_boot=50)
    assert rep["n_compounds"] == 26
    assert rep["n_pos"] == 13
    assert rep["n_neg"] == 13
    assert rep["pains_class_balance"]["warning"] is True
    assert rep["pains_class_balance"]["pains_pos_count"] == 0
    assert rep["pains_class_balance"]["pains_neg_count"] == 3
    assert rep["pains_class_balance_warning"] is True
    assert rep["shortcut_warning"] is True
    assert any("PAINS class-imbalance warning (non-deleting)" in w for w in rep["warnings"])


def test_admet_provider_entry_point_discovery_and_fail_closed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MockOpenADMETProvider:
        name = "mock_openadmet"

        def is_available(self) -> bool:
            return True

        def predict(self, smiles: str) -> list[ADMETPrediction]:
            assert smiles == PIRFENIDONE_SMILES
            return [
                ADMETPrediction(
                    endpoint="herg_ic50_um",
                    value=42.5,
                    units="uM",
                    model_name="openadmet-herg-v1",
                    risk_flag="LOW",
                ),
                ADMETPrediction(
                    endpoint="solubility_logs",
                    value=-2.1,
                    units="logS",
                    model_name="openadmet-aqsol-v1",
                    risk_flag="LOW",
                ),
            ]

    eps = [_FakeEntryPoint(name="mock_openadmet", value=_MockOpenADMETProvider)]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: eps if group == ADMET_ENTRY_POINT_GROUP else [],
    )
    monkeypatch.delenv(ADMET_ENV_VAR, raising=False)

    assert list_admet_providers() == ["mock_openadmet"]
    prof_unselected = profile_medchem(PIRFENIDONE_SMILES)
    assert prof_unselected.admet_predictions == []

    prof = profile_medchem(PIRFENIDONE_SMILES, admet_provider="mock_openadmet")
    assert len(prof.admet_predictions) == 2
    assert prof.admet_predictions[0].endpoint == "herg_ic50_um"
    assert prof.admet_predictions[0].value == 42.5
    assert prof.admet_predictions[0].risk_flag == "LOW"

    monkeypatch.setenv(ADMET_ENV_VAR, "mock_openadmet")
    prof_env = profile_medchem(PIRFENIDONE_SMILES)
    assert len(prof_env.admet_predictions) == 2
    monkeypatch.delenv(ADMET_ENV_VAR, raising=False)

    # Fail-closed checks on malformed / duplicate / unavailable ADMET entry points
    class _UnavailableADMET:
        name = "unavail"

        def is_available(self) -> bool:
            return False

        def predict(self, smiles: str) -> list[ADMETPrediction]:
            return []

    class _MismatchedNameADMET:
        name = "wrong_name"

        def is_available(self) -> bool:
            return True

        def predict(self, smiles: str) -> list[ADMETPrediction]:
            return []

    class _NonProtocolADMET:
        pass

    bad_eps = [
        _FakeEntryPoint(name="dup", value=_MockOpenADMETProvider),
        _FakeEntryPoint(name="dup", value=_MockOpenADMETProvider),
        _FakeEntryPoint(name="broken_load", value=None, fail_load=ImportError("no weights")),
        _FakeEntryPoint(name="not_callable", value="not_a_factory"),
        _FakeEntryPoint(name="unavail", value=_UnavailableADMET),
        _FakeEntryPoint(name="spoof", value=_MismatchedNameADMET),
        _FakeEntryPoint(name="bad_proto", value=_NonProtocolADMET),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: bad_eps if group == ADMET_ENTRY_POINT_GROUP else [],
    )
    for bad_name, match_expr in [
        ("missing", "Unknown ADMET provider"),
        ("dup", "Multiple entry points"),
        ("broken_load", "Failed to load"),
        ("not_callable", "callable"),
        ("spoof", "mismatched name"),
        ("bad_proto", "ADMETProvider protocol"),
    ]:
        with pytest.raises(ValueError, match=match_expr):
            get_admet_provider(bad_name)

    with pytest.raises(ValueError, match="not available"):
        profile_medchem(PIRFENIDONE_SMILES, admet_provider="unavail")


def _tacrine_identity() -> ChemicalIdentity:
    return ChemicalIdentity(
        query="tacrine",
        query_type="name",
        parsed_query_type="name",
        display_name="Tacrine",
        raw_smiles=TACRINE_SMILES,
        parent_canonical_smiles=TACRINE_SMILES,
        parent_inchikey=TACRINE_INCHIKEY,
        inchikey_connectivity="YLJREFDVOIBQDA",
        inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=1935,
        chembl_id="CHEMBL95",
        parent_chembl_ids=["CHEMBL95"],
        hygiene=evaluate_chemical_hygiene(TACRINE_SMILES),
    )


def test_selectivity_excludes_intended_target_detects_herg_and_paralogs(tmp_path: Path) -> None:
    assert set(CORE_SAFETY_PANEL.keys()) == {
        "Q12809",
        "P41595",
        "P08684",
        "P10635",
        "O95342",
        "Q14524",
    }

    activities_payload = {
        "page_meta": {"total_count": 6, "next": None, "limit": 500, "offset": 0},
        "activities": [
            # 1. Intended target P15428 (15-PGDH) -> must be excluded from off-target counts, used for fold selectivity
            {
                "activity_id": 101,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL1293255",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "10.0",
                "standard_units": "nM",
                "pchembl_value": "8.00",
            },
            # 2. Core safety anti-target hERG (Q12809)
            {
                "activity_id": 102,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL240",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "500.0",
                "standard_units": "nM",
                "pchembl_value": "6.30",
            },
            # 3. Paralog HSD17B4 (P51659) sharing SDR InterPro IPR002347 / Pfam PF00106
            {
                "activity_id": 103,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL4235",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "100.0",
                "standard_units": "nM",
                "pchembl_value": "7.00",
            },
            # 4. Unrelated active human target AChE (P22303)
            {
                "activity_id": 104,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL220",
                "standard_type": "Ki",
                "standard_relation": "=",
                "standard_value": "200.0",
                "standard_units": "nM",
                "pchembl_value": "6.70",
            },
            # 5. Tested inactive human safety target CYP3A4 (P08684)
            {
                "activity_id": 105,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL340",
                "standard_type": "IC50",
                "standard_relation": ">",
                "standard_value": "50.0",
                "standard_units": "uM",
                "pchembl_value": None,
            },
            # 6. Non-human target (Rattus norvegicus) -> must be ignored
            {
                "activity_id": 106,
                "molecule_chembl_id": "CHEMBL95",
                "canonical_smiles": TACRINE_SMILES,
                "target_chembl_id": "CHEMBL3198",
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "5.0",
                "standard_units": "nM",
                "pchembl_value": "8.30",
            },
        ],
    }

    targets_payload = {
        "page_meta": {"total_count": 6, "next": None},
        "targets": [
            {
                "target_chembl_id": "CHEMBL1293255",
                "pref_name": "15-hydroxyprostaglandin dehydrogenase [NAD(+)]",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [
                    {
                        "accession": "P15428",
                        "target_component_xrefs": [
                            {"xref_src_db": "InterPro", "xref_id": "IPR002347"},
                            {"xref_src_db": "Pfam", "xref_id": "PF00106"},
                        ],
                    }
                ],
            },
            {
                "target_chembl_id": "CHEMBL240",
                "pref_name": "Potassium voltage-gated channel subfamily H member 2",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [
                    {
                        "accession": "Q12809",
                        "target_component_xrefs": [
                            {"xref_src_db": "InterPro", "xref_id": "IPR003968"},
                        ],
                    }
                ],
            },
            {
                "target_chembl_id": "CHEMBL4235",
                "pref_name": "Peroxisomal multifunctional enzyme type 2 (HSD17B4)",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [
                    {
                        "accession": "P51659",
                        "target_component_xrefs": [
                            {"xref_src_db": "InterPro", "xref_id": "IPR002347"},
                        ],
                    }
                ],
            },
            {
                "target_chembl_id": "CHEMBL220",
                "pref_name": "Acetylcholinesterase",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [
                    {
                        "accession": "P22303",
                        "target_component_xrefs": [
                            {"xref_src_db": "InterPro", "xref_id": "IPR000997"},
                        ],
                    }
                ],
            },
            {
                "target_chembl_id": "CHEMBL340",
                "pref_name": "Cytochrome P450 3A4",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [{"accession": "P08684", "target_component_xrefs": []}],
            },
            {
                "target_chembl_id": "CHEMBL3198",
                "pref_name": "Acetylcholinesterase (Rat)",
                "target_type": "SINGLE PROTEIN",
                "organism": "Rattus norvegicus",
                "target_components": [{"accession": "P37136", "target_component_xrefs": []}],
            },
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/uniprotkb/P15428.json" in url:
            return httpx.Response(
                200,
                json={
                    "primaryAccession": "P15428",
                    "comments": [
                        {
                            "commentType": "SIMILARITY",
                            "texts": [{"value": "Belongs to the short-chain dehydrogenases/reductases (SDR) family"}],
                        }
                    ],
                    "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                },
            )
        if "/activity.json" in url:
            return httpx.Response(200, json=activities_payload)
        if "/target.json" in url:
            return httpx.Response(200, json=targets_payload)
        return httpx.Response(404, json={"detail": "not found"})

    cache = LitmusCache(tmp_path / "sel_cache.db")
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        prof = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            anti_targets=["P51659"],
            client=client,
            cache=cache,
        )
        # Also verify automatic InterPro/UniProt family paralog detection when anti_targets is omitted
        prof_auto = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            client=client,
            cache=cache,
        )

    assert prof.coverage.complete is True
    assert prof.intended_uniprot_id == "P15428"
    assert prof.distinct_human_targets_tested == 4
    assert prof.distinct_human_targets_active == 3
    assert prof.promiscuity_hit_rate == pytest.approx(0.75)

    # Intended P15428 excluded from all off-target hit lists
    all_hit_uids = {
        h.uniprot_id
        for h in [*prof.paralog_hits, *prof.safety_panel_hits, *prof.other_active_targets]
    }
    assert "P15428" not in all_hit_uids
    assert all_hit_uids == {"Q12809", "P51659", "P22303"}

    assert [h.uniprot_id for h in prof.safety_panel_hits] == ["Q12809"]
    assert prof.safety_panel_hits[0].is_safety_panel is True
    assert prof.safety_panel_hits[0].best_potency_um == pytest.approx(0.50)

    assert [h.uniprot_id for h in prof.paralog_hits] == ["P51659"]
    assert prof.paralog_hits[0].is_paralog is True
    assert prof.paralog_hits[0].best_potency_um == pytest.approx(0.10)
    assert [h.uniprot_id for h in prof_auto.paralog_hits] == ["P51659"]

    assert [h.uniprot_id for h in prof.other_active_targets] == ["P22303"]
    assert prof.min_selectivity_fold == pytest.approx(10.0)
    assert prof.selectivity_index_min == pytest.approx(10.0)


def test_selectivity_fails_closed_on_http_500_and_pagination_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)
    cache = LitmusCache(tmp_path / "sel_fail_cache.db")

    # 1. HTTP 500 on /activity.json -> complete=False and NOT cached
    def _err_handler(request: httpx.Request) -> httpx.Response:
        if "/uniprotkb/" in str(request.url):
            return httpx.Response(200, json={"primaryAccession": "P15428"})
        return httpx.Response(500, text="Internal Server Error")

    with httpx.Client(transport=httpx.MockTransport(_err_handler)) as err_client:
        prof_500 = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            client=err_client,
            cache=cache,
        )
    assert prof_500.coverage.complete is False
    assert prof_500.coverage.direct_evidence_complete is False
    assert any(f.source == "chembl_activities" for f in prof_500.coverage.failed_queries)
    assert cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10") is None
    assert (
        cache.get_json("chembl_selectivity_acts_v3", "parent_molecule_chembl_id:CHEMBL95:500:10")
        is None
    )

    # 2. Pagination cap hit (max_pages=1, page_size=1, total_count=3) -> complete=False and NOT cached
    def _cap_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/uniprotkb/" in url:
            return httpx.Response(200, json={"primaryAccession": "P15428"})
        if "/activity.json" in url:
            return httpx.Response(
                200,
                json={
                    "page_meta": {"total_count": 3, "next": "/chembl/api/data/activity.json?offset=1"},
                    "activities": [
                        {
                            "activity_id": 1,
                            "molecule_chembl_id": "CHEMBL95",
                            "canonical_smiles": TACRINE_SMILES,
                            "target_chembl_id": "CHEMBL240",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "500",
                            "standard_units": "nM",
                            "pchembl_value": "6.3",
                        }
                    ],
                },
            )
        if "/target.json" in url:
            return httpx.Response(
                200,
                json={
                    "page_meta": {"total_count": 1, "next": None},
                    "targets": [
                        {
                            "target_chembl_id": "CHEMBL240",
                            "pref_name": "KCNH2",
                            "target_type": "SINGLE PROTEIN",
                            "organism": "Homo sapiens",
                            "target_components": [{"accession": "Q12809"}],
                        }
                    ],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_cap_handler)) as cap_client:
        prof_cap = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            page_size=1,
            max_pages=1,
            client=cap_client,
            cache=cache,
        )
    assert prof_cap.coverage.complete is False
    assert prof_cap.coverage.omitted_by_cap == 4
    assert len(prof_cap.coverage.pagination_caps_hit) == 2
    assert cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:1:1") is None
    assert (
        cache.get_json("chembl_selectivity_acts_v3", "parent_molecule_chembl_id:CHEMBL95:1:1")
        is None
    )

    # 3. Corrupted activity canonical_smiles degrades complete=False fail-closed,
    #    and opposite enantiomer rows never leak into exact-stereo selectivity
    r_ibu = "C[C@H](C(=O)O)c1ccc(CC(C)C)cc1"
    s_ibu = "C[C@@H](C(=O)O)c1ccc(CC(C)C)cc1"
    r_ibu_ident = ChemicalIdentity(
        query=f"smiles:{r_ibu}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="(R)-Ibuprofen",
        raw_smiles=r_ibu,
        parent_canonical_smiles=r_ibu,
        parent_inchikey="HEFNNWSXXWATRW-JTQLQIEISA-N",
        inchikey_connectivity="HEFNNWSXXWATRW",
        inchikey_stereo_layer="JTQLQIEISA",
        chembl_id="CHEMBL560669",
        parent_chembl_ids=["CHEMBL521"],
        hygiene=evaluate_chemical_hygiene(r_ibu),
    )

    def _stereo_and_corrupt_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/uniprotkb/" in url:
            return httpx.Response(200, json={"primaryAccession": "P15428"})
        if "/activity.json" in url:
            if "CHEMBL560669" in url:
                return httpx.Response(
                    200,
                    json={
                        "page_meta": {"total_count": 1, "next": None},
                        "activities": [
                            {
                                "activity_id": 701,
                                "molecule_chembl_id": "CHEMBL560669",
                                "canonical_smiles": "NOT_A_VALID_SMILES%%%",
                                "target_chembl_id": "CHEMBL240",
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "page_meta": {"total_count": 1, "next": None},
                    "activities": [
                        {
                            "activity_id": 702,
                            "molecule_chembl_id": "CHEMBL521",
                            "canonical_smiles": s_ibu,
                            "target_chembl_id": "CHEMBL240",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "100",
                            "standard_units": "nM",
                            "pchembl_value": "7.0",
                        }
                    ],
                },
            )
        if "/target.json" in url:
            return httpx.Response(200, json={"page_meta": {"total_count": 0, "next": None}, "targets": []})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_stereo_and_corrupt_handler)) as sc_client:
        prof_sc = profile_target_selectivity(
            "P15428",
            r_ibu_ident,
            client=sc_client,
            cache=LitmusCache(tmp_path / "stereo_cache.db"),
        )
    assert prof_sc.distinct_human_targets_active == 0
    assert prof_sc.safety_panel_hits == []
    assert prof_sc.coverage.complete is False
    assert any(
        "unparseable_activity_canonical_smiles" in f.error
        for f in prof_sc.coverage.failed_queries
    )

    # 4. Invalid UniProt shape raises ValueError; unknown UniProt 404 or empty family signature degrades complete=False
    with pytest.raises(ValueError, match="Invalid human UniProt accession"):
        profile_target_selectivity("ZZZZZZ", _tacrine_identity(), cache=cache)
    with pytest.raises(ValueError, match="Invalid anti-target UniProt accession"):
        profile_target_selectivity("P15428", _tacrine_identity(), anti_targets=["NOT_UID"], cache=cache)

    def _unknown_uniprot_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/uniprotkb/P99999.json" in url:
            return httpx.Response(404, json={"messages": ["Not found"]})
        if "/activity.json" in url:
            return httpx.Response(200, json={"page_meta": {"total_count": 0, "next": None}, "activities": []})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_unknown_uniprot_handler)) as u404_client:
        prof_u404 = profile_target_selectivity(
            "P99999",
            _tacrine_identity(),
            client=u404_client,
            cache=LitmusCache(tmp_path / "u404_cache.db"),
        )
    assert prof_u404.coverage.complete is False
    assert any(f.error == "uniprot_accession_not_found" for f in prof_u404.coverage.failed_queries)

    def _empty_family_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/uniprotkb/P15428.json" in url:
            return httpx.Response(200, json={"primaryAccession": "P15428", "comments": [], "uniProtKBCrossReferences": []})
        if "/activity.json" in url:
            return httpx.Response(200, json={"page_meta": {"total_count": 0, "next": None}, "activities": []})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_empty_family_handler)) as ef_client:
        prof_ef = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            client=ef_client,
            cache=LitmusCache(tmp_path / "empty_fam_cache.db"),
        )
    assert prof_ef.coverage.complete is False
    assert any(f.error == "paralog_family_signature_unavailable" for f in prof_ef.coverage.failed_queries)


def test_buyability_vendor_tiers_catalog_provider_and_timeout_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)
    cache = LitmusCache(tmp_path / "catalog_cache.db")

    # 1. Sigma-Aldrich + Enamine -> IN_STOCK_COMMERCIAL
    def _stock_handler(request: httpx.Request) -> httpx.Response:
        assert f"/compound/inchikey/{PIRFENIDONE_INCHIKEY}/xrefs/SourceName/JSON" in str(request.url)
        return httpx.Response(
            200,
            json={
                "InformationList": {
                    "Information": [
                        {
                            "CID": 40632,
                            "SourceName": ["Sigma-Aldrich", "Enamine", "ChEMBL", "Sigma-Aldrich"],
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_stock_handler)) as client:
        rep_stock = evaluate_buyability(PIRFENIDONE_SMILES, client=client, cache=cache)
    assert rep_stock.classification == "IN_STOCK_COMMERCIAL"
    assert rep_stock.in_stock_vendors == ["Enamine", "Sigma-Aldrich"]
    assert rep_stock.make_on_demand_vendors == []
    assert rep_stock.total_vendor_sources == 3
    assert rep_stock.pubchem_cid == 40632
    assert rep_stock.sa_score is not None and rep_stock.sa_score < 3.0
    assert rep_stock.coverage.complete is True

    # 2. Enamine REAL only -> MAKE_ON_DEMAND_VIRTUAL (never misclassified as in-stock Enamine)
    def _mod_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "InformationList": {
                    "Information": [{"CID": 1935, "SourceName": ["Enamine REAL"]}]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_mod_handler)) as client:
        rep_mod = evaluate_buyability(TACRINE_SMILES, client=client, cache=cache)
    assert rep_mod.classification == "MAKE_ON_DEMAND_VIRTUAL"
    assert rep_mod.in_stock_vendors == []
    assert rep_mod.make_on_demand_vendors == ["Enamine REAL"]
    assert rep_mod.coverage.complete is True

    # 3. No vendors + sa_score > 5.0 -> CUSTOM_SYNTHESIS_LIKELY
    def _novendor_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    with httpx.Client(transport=httpx.MockTransport(_novendor_handler)) as client:
        rep_custom = evaluate_buyability(PACLITAXEL_SMILES, client=client, cache=cache)
    assert rep_custom.classification == "CUSTOM_SYNTHESIS_LIKELY"
    assert rep_custom.sa_score is not None and rep_custom.sa_score > 5.0
    assert rep_custom.n_chiral_centers >= 10
    assert rep_custom.in_stock_vendors == []
    assert rep_custom.make_on_demand_vendors == []
    assert rep_custom.coverage.complete is True

    # 3b. Uncurated aggregators/depositors on low-SA molecule -> UNKNOWN_AVAILABILITY (not CUSTOM_SYNTHESIS_LIKELY)
    def _uncurated_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "InformationList": {
                    "Information": [
                        {
                            "CID": 40632,
                            "SourceName": [
                                "MolPort",
                                "Ambinter",
                                "eMolecules",
                                "ChemDiv Inc",
                                "Life Chemicals",
                                "BindingDB",
                                "DrugBank",
                            ],
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_uncurated_handler)) as client:
        rep_uncurated = evaluate_buyability(
            PIRFENIDONE_SMILES,
            client=client,
            cache=LitmusCache(tmp_path / "uncurated_cache.db"),
        )
    assert rep_uncurated.classification == "UNKNOWN_AVAILABILITY"
    assert rep_uncurated.coverage.complete is True
    assert rep_uncurated.total_vendor_sources == 7
    assert rep_uncurated.in_stock_vendors == []
    assert rep_uncurated.make_on_demand_vendors == []

    # 4. HTTP timeout -> UNKNOWN_AVAILABILITY with complete=False and NEVER cached
    fresh_cache = LitmusCache(tmp_path / "timeout_cache.db")

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream PubChem timeout", request=request)

    with httpx.Client(transport=httpx.MockTransport(_timeout_handler)) as client:
        rep_timeout = evaluate_buyability(
            PIRFENIDONE_SMILES,
            retries=1,
            client=client,
            cache=fresh_cache,
        )
    assert rep_timeout.classification == "UNKNOWN_AVAILABILITY"
    assert rep_timeout.coverage.complete is False
    assert rep_timeout.coverage.direct_evidence_complete is False
    assert len(rep_timeout.coverage.failed_queries) == 1
    assert fresh_cache.get_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY) is None

    # 5. Pluggable CatalogProvider protocol opt-in + fail-closed invalid registration
    class _StubCatalogProvider:
        name = "stub_zinc"

        def is_available(self) -> bool:
            return True

        def lookup_inchikey(self, inchikey: str) -> CatalogLookupResult:
            assert inchikey == TACRINE_INCHIKEY
            return CatalogLookupResult(
                in_stock_vendors=["Combi-Blocks"],
                make_on_demand_vendors=["Chemspace"],
                total_sources=2,
            )

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: (
            [_FakeEntryPoint(name="stub_zinc", value=_StubCatalogProvider)]
            if group == CATALOG_ENTRY_POINT_GROUP
            else []
        ),
    )
    with httpx.Client(transport=httpx.MockTransport(_novendor_handler)) as client:
        rep_unselected = evaluate_buyability(
            TACRINE_SMILES,
            client=client,
            cache=LitmusCache(tmp_path / "plugin_unselected_cache.db"),
        )
        rep_plugin = evaluate_buyability(
            TACRINE_SMILES,
            catalog_provider="stub_zinc",
            client=client,
            cache=LitmusCache(tmp_path / "plugin_cache.db"),
        )
    assert rep_unselected.in_stock_vendors == []
    assert "catalog_provider:stub_zinc" not in rep_unselected.coverage.sources_searched
    assert rep_plugin.classification == "IN_STOCK_COMMERCIAL"
    assert "Combi-Blocks" in rep_plugin.in_stock_vendors
    assert "Chemspace" in rep_plugin.make_on_demand_vendors
    assert "catalog_provider:stub_zinc" in rep_plugin.coverage.sources_searched

    with pytest.raises(ValueError, match="Unknown catalog provider"):
        get_catalog_provider("nonexistent_catalog")

    # 6. Non-network DataProvider blocks outbound HTTP lookups fail-closed
    class _OfflineProvider:
        name = "offline_test"
        uses_network = False

        def is_available(self) -> bool:
            return True

    def _forbid_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Outbound HTTP forbidden under offline DataProvider: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(_forbid_network)) as strict_client:
        buy_off = evaluate_buyability(
            PIRFENIDONE_SMILES,
            data_provider=_OfflineProvider(),
            client=strict_client,
        )
        sel_off = profile_target_selectivity(
            "P15428",
            _tacrine_identity(),
            data_provider=_OfflineProvider(),
            client=strict_client,
        )
    assert buy_off.classification == "UNKNOWN_AVAILABILITY"
    assert buy_off.coverage.complete is False
    assert buy_off.sa_score is not None and buy_off.sa_score < 3.0
    assert sel_off.coverage.complete is False


def test_models_import_orders_cli_json_hygiene_triage_flags_and_mcp_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert Path(litmus_bio.__file__).resolve().is_relative_to(repo_src)

    # Verify zero circular-import errors across all 4 first-import entry points
    src_dir = str(Path(litmus_bio.__file__).resolve().parents[1])
    for first_mod in (
        "litmus_bio.audit.models",
        "litmus_bio.chem.medchem",
        "litmus_bio.audit.selectivity",
        "litmus_bio.chem.catalog",
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    f"import {first_mod}; "
                    "from litmus_bio.audit.models import ProvenanceAuditResult, TriageItemResult; "
                    "assert ProvenanceAuditResult.__pydantic_complete__ is True; "
                    "assert TriageItemResult.__pydantic_complete__ is True"
                ),
            ],
            env={
                "PYTHONPATH": src_dir,
                "PATH": "",
                "PYTHONDONTWRITEBYTECODE": "1",
                "LITMUS_CACHE_DIR": str(tmp_path / "import_order_cache"),
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (first_mod, proc.stderr)

    # Verify TriageItemResult preserves existing v0.4 fields and appends only the 3 new optional fields
    item_fields = set(TriageItemResult.model_fields.keys())
    for preserved in ("cns_mpo", "bbb_tier", "reactivity_tier", "warheads"):
        assert preserved in item_fields
    for added in ("sa_score", "buyability_class", "off_target_actives"):
        assert added in item_fields
    for audit_added in ("medchem_profile", "selectivity_profile", "buyability"):
        assert audit_added in ProvenanceAuditResult.model_fields

    # Force interactive TTY on stderr to verify strict --json stdout purity across all new CLI commands
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr("litmus_bio.audit.selectivity.sys.stderr.isatty", lambda: True)
    monkeypatch.setattr("litmus_bio.chem.catalog.sys.stderr.isatty", lambda: True)
    runner = CliRunner()

    r_mc = runner.invoke(cli.app, ["medchem", "--compound", PIRFENIDONE_SMILES, "--json"])
    assert r_mc.exit_code == 0, r_mc.output
    mc_json = json.loads(r_mc.stdout)
    assert mc_json["canonical_smiles"] == PIRFENIDONE_SMILES
    assert mc_json["sa_score"] < 3.0

    mock_buy = BuyabilityReport(
        parent_inchikey=PIRFENIDONE_INCHIKEY,
        classification="IN_STOCK_COMMERCIAL",
        sa_score=mc_json["sa_score"],
        n_chiral_centers=0,
        in_stock_vendors=["Sigma-Aldrich"],
        total_vendor_sources=1,
        pubchem_cid=40632,
        coverage=CoverageManifest(sources_searched=["pubchem_vendor_xrefs"], complete=True),
    )
    mock_sel = SelectivityProfile(
        intended_uniprot_id="P15428",
        parent_inchikey=PIRFENIDONE_INCHIKEY,
        chembl_molecule_id="CHEMBL388978",
        distinct_human_targets_tested=5,
        distinct_human_targets_active=1,
        promiscuity_hit_rate=0.2,
        coverage=CoverageManifest(sources_searched=["chembl_activities"], complete=True),
    )

    with (
        patch("litmus_bio.chem.catalog.evaluate_buyability", return_value=mock_buy),
        patch("litmus_bio.audit.selectivity.profile_target_selectivity", return_value=mock_sel),
    ):
        r_buy = runner.invoke(cli.app, ["buyability", "--compound", "pirfenidone", "--json"])
        assert r_buy.exit_code == 0, r_buy.output
        assert json.loads(r_buy.stdout)["classification"] == "IN_STOCK_COMMERCIAL"

        r_sel = runner.invoke(
            cli.app,
            [
                "selectivity",
                "--uniprot",
                "P15428",
                "--compound",
                "pirfenidone",
                "--anti-targets",
                "P51659,P00338",
                "--json",
            ],
        )
        assert r_sel.exit_code == 0, r_sel.output
        assert json.loads(r_sel.stdout)["distinct_human_targets_active"] == 1

        # Rich non-JSON modes also render without error
        assert runner.invoke(cli.app, ["medchem", "-c", PIRFENIDONE_SMILES]).exit_code == 0
        assert runner.invoke(cli.app, ["buyability", "-c", "pirfenidone"]).exit_code == 0
        assert runner.invoke(cli.app, ["selectivity", "-u", "P15428", "-c", "pirfenidone"]).exit_code == 0

    # litmus triage --cns-mpo --medchem --buyability --selectivity --output enriched.csv --json
    hits_csv = tmp_path / "top_hits.csv"
    out_csv = tmp_path / "enriched.csv"
    hits_csv.write_text(f"smiles,id\n{PIRFENIDONE_SMILES},HIT_1\n", encoding="utf-8")

    ident = ChemicalIdentity(
        query=f"smiles:{PIRFENIDONE_SMILES}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="Pirfenidone",
        raw_smiles=PIRFENIDONE_SMILES,
        parent_canonical_smiles=PIRFENIDONE_SMILES,
        parent_inchikey=PIRFENIDONE_INCHIKEY,
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(PIRFENIDONE_SMILES),
        reactivity=profile_chemical_reactivity(PIRFENIDONE_SMILES),
    )
    mock_audit = ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="KNOWN_INACTIVE",
        verdict_rationale="Inactive in qHTS.",
        reactivity=ident.reactivity,
        coverage=CoverageManifest(sources_searched=["pubchem_bioassay"], complete=True),
    )
    mock_batch = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=1,
        rollup={"total": 1, "known_inactive": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{PIRFENIDONE_SMILES}",
                extra_fields={"smiles": PIRFENIDONE_SMILES, "id": "HIT_1"},
                display_name="Pirfenidone",
                parent_inchikey=PIRFENIDONE_INCHIKEY,
                hygiene_passed=True,
                verdict="KNOWN_INACTIVE",
                cns_mpo=compute_cns_mpo(PIRFENIDONE_SMILES).cns_mpo,
                bbb_tier="FAVORABLE",
                coverage_complete=True,
                direct_evidence_complete=True,
                audit=mock_audit,
            )
        ],
    )
    with (
        patch.object(cli, "triage_compound_batch", return_value=mock_batch),
        patch("litmus_bio.chem.catalog.evaluate_buyability", return_value=mock_buy),
        patch("litmus_bio.audit.selectivity.profile_target_selectivity", return_value=mock_sel),
    ):
        r_tr = runner.invoke(
            cli.app,
            [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(hits_csv),
                "--cns-mpo",
                "--medchem",
                "--buyability",
                "--selectivity",
                "-o",
                str(out_csv),
                "--json",
            ],
        )
    assert r_tr.exit_code == 0, r_tr.output
    tr_json = json.loads(r_tr.stdout)
    item0 = tr_json["items"][0]
    assert item0["sa_score"] < 3.0
    assert item0["buyability_class"] == "IN_STOCK_COMMERCIAL"
    assert item0["off_target_actives"] == 1
    assert item0["cns_mpo"] >= 4.0

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 1
    assert csv_rows[0]["litmus_buyability_class"] == "IN_STOCK_COMMERCIAL"
    assert csv_rows[0]["litmus_off_target_actives"] == "1"
    assert float(csv_rows[0]["litmus_sa_score"]) < 3.0
    assert float(csv_rows[0]["litmus_cns_mpo"]) >= 4.0

    # Fail-closed triage enrichment regressions:
    # (a) Incomplete selectivity coverage (e.g. ChEMBL HTTP 500 with active=0, complete=False)
    #     must emit off_target_actives=None (blank CSV cell, never misleading "0") and coverage_complete=False.
    # (b) ValueError during medchem/buyability/selectivity enrichment degrades coverage_complete=False
    #     and records rationale without aborting the batch.
    incomplete_sel = SelectivityProfile(
        intended_uniprot_id="P15428",
        parent_inchikey=PIRFENIDONE_INCHIKEY,
        distinct_human_targets_tested=0,
        distinct_human_targets_active=0,
        coverage=CoverageManifest(sources_searched=["chembl_activities"], complete=False),
    )
    fail_out_csv = tmp_path / "enriched_fail_closed.csv"
    fail_batch = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=2,
        rollup={"total": 2, "known_inactive": 2},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{PIRFENIDONE_SMILES}",
                extra_fields={"smiles": PIRFENIDONE_SMILES, "id": "HIT_500"},
                display_name="Pirfenidone",
                parent_inchikey=PIRFENIDONE_INCHIKEY,
                hygiene_passed=True,
                verdict="KNOWN_INACTIVE",
                coverage_complete=True,
                direct_evidence_complete=True,
            ),
            TriageItemResult(
                row_index=1,
                input_query=f"smiles:{TACRINE_SMILES}.{PIRFENIDONE_SMILES}",
                extra_fields={"smiles": f"{TACRINE_SMILES}.{PIRFENIDONE_SMILES}", "id": "HIT_MIX"},
                display_name="MixtureRow",
                hygiene_passed=True,
                verdict="KNOWN_INACTIVE",
                verdict_rationale="Prior rationale.",
                coverage_complete=True,
                direct_evidence_complete=True,
            ),
        ],
    )
    with (
        patch.object(cli, "triage_compound_batch", return_value=fail_batch),
        patch(
            "litmus_bio.chem.catalog.evaluate_buyability",
            side_effect=[mock_buy, ValueError("Mixture quarantined")],
        ),
        patch(
            "litmus_bio.audit.selectivity.profile_target_selectivity",
            side_effect=[incomplete_sel, ValueError("Mixture quarantined")],
        ),
    ):
        r_fc = runner.invoke(
            cli.app,
            [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(hits_csv),
                "--medchem",
                "--buyability",
                "--selectivity",
                "-o",
                str(fail_out_csv),
                "--json",
            ],
        )
    assert r_fc.exit_code == 0, r_fc.output
    fc_json = json.loads(r_fc.stdout)
    fc_item0, fc_item1 = fc_json["items"]
    assert fc_item0["off_target_actives"] is None
    assert fc_item0["coverage_complete"] is False
    assert fc_item1["off_target_actives"] is None
    assert fc_item1["buyability_class"] == "UNKNOWN_AVAILABILITY"
    assert fc_item1["coverage_complete"] is False
    assert "medchem_error" in fc_item1["verdict_rationale"]
    assert "buyability_error" in fc_item1["verdict_rationale"]
    assert "selectivity_error" in fc_item1["verdict_rationale"]

    with fail_out_csv.open("r", encoding="utf-8", newline="") as fh:
        fc_csv_rows = list(csv.DictReader(fh))
    assert fc_csv_rows[0]["litmus_off_target_actives"] == ""
    assert fc_csv_rows[0]["litmus_coverage_complete"] == "False"
    assert fc_csv_rows[1]["litmus_off_target_actives"] == ""
    assert fc_csv_rows[1]["litmus_buyability_class"] == "UNKNOWN_AVAILABILITY"
    assert fc_csv_rows[1]["litmus_coverage_complete"] == "False"

    # MCP server registers and executes profile_medchem_and_buyability
    async def _exercise_mcp() -> None:
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert "profile_medchem_and_buyability" in names

        res = await mcp.call_tool(
            "profile_medchem_and_buyability",
            {"compound": PIRFENIDONE_SMILES, "include_buyability": False},
        )
        body = res.structured_content or json.loads(res.content[0].text)
        assert body["parent_inchikey"] == PIRFENIDONE_INCHIKEY
        assert body["medchem"]["sa_score"] < 3.0
        assert body["buyability"] is None

    asyncio.run(_exercise_mcp())


@pytest.mark.live
def test_live_pirfenidone_buyability_and_tacrine_selectivity(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "live_canary.db")

    buy = evaluate_buyability("pirfenidone", cache=cache)
    assert buy.classification == "IN_STOCK_COMMERCIAL"
    assert len(buy.in_stock_vendors) >= 1
    assert buy.sa_score is not None and buy.sa_score < 3.0
    assert buy.coverage.complete is True

    sel = profile_target_selectivity("P15428", "tacrine", cache=cache)
    assert sel.intended_uniprot_id == "P15428"
    assert sel.distinct_human_targets_tested >= 5
    assert sel.distinct_human_targets_active >= 1
    assert all(
        h.uniprot_id != "P15428"
        for h in [*sel.paralog_hits, *sel.safety_panel_hits, *sel.other_active_targets]
    )
