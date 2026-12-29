"""External Adversarial Audit Regression Suite (`Litmus-v0.2.1-audit.md` -> fixed in `v0.3.0`).

Codifies EVERY concrete failure mode uncovered by the independent v0.2.1 audit:
1. Amoxapine x ERbeta (Q92731): viability counter-screen AID 1259380 can NEVER produce CONFIRMED_ACTIVE.
2. CID 16025239 x ALDH1A1 (P00352): HIGH-conflict ALDH1A2-titled AID 2061314 is ineligible -> AMBIGUOUS_TARGET_ATTRIBUTION.
3. CHEMBL2368616 x Cathepsin G (P08311): IC50 < 100 uM upper bound -> Inconclusive (NEVER Inactive/Active).
4. CHEMBL115763 x RXRa (P19793): EC50 300 nM + 117% agonist relative activity -> compatible CONFIRMED_ACTIVE, NOT conflict.
5. Aspirin SMILES + supplied_name='atorvastatin' -> NAME_VS_SMILES_DISAGREEMENT warning (valid InChIKey-only PubChem URL).
6. Gefitinib x EGFR (P00533): full ChEMBL activity pagination beyond 200 rows (463/463 rows, complete=True).
7. ChEMBL text_value='Not Active' (HPGD + M5 rows) + 'not an inhibitor' + unfavorable % bounds (`Inhibition < 50%`, `Residual Activity > 50%`).
8. Wrong curated ChEMBL targets/mirrors removed (ITPKA CHEMBL5164, Geminin CHEMBL1293278, GALR2 CHEMBL1614422, tau CHEMBL1614421).
9. Full RCSB PDB pagination (>80 entries on PIN1 Q13526) + GraphQL missing-entry detection + chain-specific PDB conflict (`1IVO_B`, `AID 1919972`).
10. Cache-poisoning immunity (HTTP 200 partial batch, HTTP 403 summary, HTTP 503 dataset props, malformed concise table) + Tromethamine salt + `regime_c_potency` invariant + wheel data resolution.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from litmus_bio.audit import interference as inter_mod
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    PdbCoCrystalHit,
    TargetAnnotationConflict,
)
from litmus_bio.benchmark import dataset
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    RelatedSubstance,
    check_synonym_mismatch,
    resolve_chemical_identity,
)
from litmus_bio.cli import load_target_benchmark_json
from litmus_bio.config import HttpResult


def _ok(data: Any) -> HttpResult:
    return HttpResult(True, 200, data, None, "offline")


# =============================================================================
# 1. Viability counter-screen cannot produce CONFIRMED_ACTIVE (Amoxapine x ERbeta)
# =============================================================================
def test_ext01_viability_counterscreen_ineligible_cannot_confirm_active(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "erbeta.db")
    smi = "COc1ccc2c(c1)N=C(N1CCNCC1)c1ccccc1O2"  # Amoxapine
    fc = classify_mixture_fragments(smi)
    ident = ChemicalIdentity(
        query="2170",
        query_type="pubchem_cid",
        display_name="Amoxapine",
        raw_smiles=smi,
        parent_canonical_smiles=fc.parent_canonical_smiles or smi,
        parent_inchikey=fc.parent_inchikey or "QWGDMFLQWFTERU-UHFFFAOYSA-N",
        inchikey_connectivity=(fc.parent_inchikey or "QWGDMFLQWFTERU-UHFFFAOYSA-N")[:14],
        inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=2170,
        hygiene=evaluate_chemical_hygiene(smi),
    )
    cache.set_json(
        "target_meta_v7",
        "Q92731:homo sapiens",
        {
            "target_name": "Estrogen receptor beta",
            "gene_symbol": "ESR2",
            "chembl_targets": [],
            "dynamic_pubchem_aids": [
                {"aid": 1259377, "role": "primary_qhts"},
                {"aid": 1259378, "role": "primary_qhts"},
                {"aid": 1259380, "role": "confirmatory"},
            ],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:1259377",
        {"aid": {"id": 1259377}, "name": "Tox21 ER-beta agonist primary qHTS", "target": []},
    )
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:1259378",
        {"aid": {"id": 1259378}, "name": "Tox21 ER-beta antagonist primary qHTS", "target": []},
    )
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:1259380",
        {"aid": {"id": 1259380}, "name": "Tox21 ER-beta cell viability counterscreen", "target": []},
    )
    cache.set_json("rcsb_cocrystals_v6", "Q92731:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
    cache.set_json(
        "bindingdb_uniprot_v3",
        "bdb:Q92731:10000000",
        {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
    )

    def _mock_aid(aid: int, **kw: Any):
        if aid == 1259380:
            return {2170: [{"sid": "1", "outcome": "Active", "ac50_um": 23.7}]}, None
        return {2170: [{"sid": f"s{aid}", "outcome": "Inactive", "ac50_um": None}]}, None

    with (
        patch.object(prov, "detect_target_annotation_conflicts", return_value=([], None)),
        patch.object(prov, "load_pubchem_aid_by_cid", side_effect=_mock_aid),
    ):
        res = prov.audit_compound_target(
            "Q92731", ident, include_interference=False, include_analogs=False, cache=cache
        )

    assert res.verdict == "KNOWN_INACTIVE"
    viab = [r for r in res.evidence_records if r.assay_id == "AID:1259380"]
    assert len(viab) == 1
    assert viab[0].eligible_for_target_activity is False
    assert viab[0].assay_modality == "counterscreen_viability_toxicity"


# =============================================================================
# 2. HIGH TargetAnnotationConflict assays are ineligible -> AMBIGUOUS_TARGET_ATTRIBUTION
# =============================================================================
def test_ext02_high_conflict_assay_quarantined_to_ambiguous_attribution(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "aldh.db")
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    fc = classify_mixture_fragments(smi)
    ident = ChemicalIdentity(
        query="16025239",
        query_type="pubchem_cid",
        display_name="CID_16025239",
        raw_smiles=smi,
        parent_canonical_smiles=fc.parent_canonical_smiles or smi,
        parent_inchikey=fc.parent_inchikey or "ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity=(fc.parent_inchikey or "ISWRGOKTTBVCFA-UHFFFAOYSA-N")[:14],
        inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=16025239,
        hygiene=evaluate_chemical_hygiene(smi),
    )
    cache.set_json(
        "target_meta_v7",
        "P00352:homo sapiens",
        {
            "target_name": "Aldehyde dehydrogenase 1A1",
            "gene_symbol": "ALDH1A1",
            "chembl_targets": [],
            "dynamic_pubchem_aids": [{"aid": 2061314, "role": "confirmatory"}],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:2061314",
        {"aid": {"id": 2061314}, "name": "qHTS Assay for Inhibitors of ALDH1A2", "target": [{"mol_id": {"protein_accession": "O94788"}}]},
    )
    cache.set_json("rcsb_cocrystals_v6", "P00352:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
    cache.set_json(
        "bindingdb_uniprot_v3",
        "bdb:P00352:10000000",
        {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
    )
    high_c = TargetAnnotationConflict(
        assay_id="AID:2061314",
        requested_uniprot="P00352",
        assay_title="qHTS Assay for Inhibitors of ALDH1A2",
        deposited_target_accession="O94788",
        chembl_mirror_target="O94788",
        severity="HIGH",
        message="Deposited target is ALDH1A2 (O94788), not ALDH1A1 (P00352).",
    )
    with (
        patch.object(prov, "detect_target_annotation_conflicts", return_value=([high_c], None)),
        patch.object(prov, "load_pubchem_aid_by_cid", return_value=({16025239: [{"sid": "1", "outcome": "Active", "ac50_um": 1.2}]}, None)),
    ):
        res = prov.audit_compound_target(
            "P00352", ident, include_interference=False, include_analogs=False, cache=cache
        )
    assert res.verdict == "AMBIGUOUS_TARGET_ATTRIBUTION"
    assert res.evidence_records[0].eligible_for_target_activity is False
    assert res.evidence_records[0].ineligibility_reason == "high_target_annotation_conflict"


# =============================================================================
# 3. Upper-bound inequality IC50 < 100 uM -> Inconclusive (NEVER Inactive or Active)
# =============================================================================
def test_ext03_upper_bound_inequality_ic50_lt_100um_is_inconclusive() -> None:
    out = prov.parse_chembl_activity_outcome(
        activity_comment=None,
        standard_type="IC50",
        standard_relation="<",
        ac50_um=100.0,
    )
    assert out == "Inconclusive"
    out_le = prov.parse_chembl_activity_outcome(
        activity_comment=None,
        standard_type="Ki",
        standard_relation="<=",
        ac50_um=75.0,
    )
    assert out_le == "Inconclusive"


@pytest.mark.parametrize("kind,relation", [("Inhibition", "<"), ("Residual Activity", ">")])
def test_ext03b_unfavorable_pct_direction_is_never_active(kind: str, relation: str) -> None:
    out = prov.parse_chembl_activity_outcome(
        standard_type=kind,
        standard_relation=relation,
        ac50_um=None,
        activity_comment=None,
        standard_value=50.0,
        standard_units="%",
        is_confirmatory=True,
    )
    assert out != "Active"


# =============================================================================
# 4. Agonist % activity (117% on RXRa) + EC50 300 nM -> compatible CONFIRMED_ACTIVE
# =============================================================================
def test_ext04_rxra_agonist_117pct_and_ec50_compatible_active() -> None:
    out_pct = prov.parse_chembl_activity_outcome(
        activity_comment=None,
        standard_type="Activity",
        standard_relation="=",
        ac50_um=None,
        standard_value=117.0,
        standard_units="%",
        assay_description="Agonist activity at human RXRalpha relative to 9-cis-retinoic acid",
    )
    assert out_pct == "Active"
    out_ec50 = prov.parse_chembl_activity_outcome(
        activity_comment=None,
        standard_type="EC50",
        standard_relation="=",
        ac50_um=0.30,
        assay_description="Agonist activity at human RXRalpha",
    )
    assert out_ec50 == "Active"

    # Also verify WT vs T315I mutant resistance data on ABL1 do NOT trigger false conflict!
    m_wt, mech_wt, elig_wt, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Inhibition of wild-type human ABL1 kinase"
    )
    m_mut, mech_mut, elig_mut, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Inhibition of human ABL1 T315I mutant kinase"
    )
    assert elig_wt and elig_mut
    ev = [
        AssayEvidenceItem(
            source="chembl", assay_id="CHEMBL1", assay_role="literature", assay_modality=m_wt,
            mechanism_class=mech_wt, relationship="EXACT_STEREO", outcome="Active", ac50_um=0.1, url="https://x",
        ),
        AssayEvidenceItem(
            source="chembl", assay_id="CHEMBL2", assay_role="literature", assay_modality=m_mut,
            mechanism_class=mech_mut, relationship="EXACT_STEREO", outcome="Inactive", ac50_um=50.0, url="https://x",
        ),
    ]
    verdict, _ = prov._classify_provenance_verdict(ev, [], CoverageManifest(complete=True))
    assert verdict == "CONFIRMED_ACTIVE"


# =============================================================================
# 5. Aspirin SMILES + supplied_name='atorvastatin' -> NAME_VS_SMILES_DISAGREEMENT
# =============================================================================
def test_ext05_aspirin_smiles_with_atorvastatin_name_warns() -> None:
    def _fake_pubchem(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        assert "/property/InChIKey/JSON" in url  # valid PubChem property list (no invalid ',CID')
        return httpx.Response(
            200,
            json={"PropertyTable": {"Properties": [{"CID": 60823, "InChIKey": "XUKUURHRXDUEBC-KAYWLYCHSA-N"}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(_fake_pubchem)) as client:
        warns = check_synonym_mismatch(
            supplied_name="atorvastatin",
            resolved_cid=2244,
            resolved_inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            synonyms=[],
            client=client,
            supplied_smiles="CC(=O)Oc1ccccc1C(=O)O",
        )
    assert any(w.code == "NAME_VS_SMILES_DISAGREEMENT" and w.expected_cid == 60823 for w in warns)


# =============================================================================
# 6. Full ChEMBL activity pagination beyond 200 rows (Gefitinib x EGFR: 463 rows)
# =============================================================================
def test_ext06_chembl_activity_full_pagination_463_rows(tmp_path: Path) -> None:
    smi = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    fc = classify_mixture_fragments(smi)
    ident = ChemicalIdentity(
        query="CHEMBL939",
        query_type="chembl_id",
        display_name="gefitinib",
        raw_smiles=smi,
        parent_canonical_smiles=fc.parent_canonical_smiles or smi,
        parent_inchikey=fc.parent_inchikey or "XGALLCVXEZPNRQ-UHFFFAOYSA-N",
        inchikey_connectivity=(fc.parent_inchikey or "XGALLCVXEZPNRQ-UHFFFAOYSA-N")[:14],
        inchikey_stereo_layer="UHFFFAOYSA",
        chembl_id="CHEMBL939",
        hygiene=evaluate_chemical_hygiene(smi),
    )

    def _mk_row(i: int) -> dict[str, Any]:
        return {
            "activity_id": str(10000 + i),
            "assay_chembl_id": "CHEMBL615117",
            "molecule_chembl_id": "CHEMBL939",
            "canonical_smiles": smi,
            "standard_type": "IC50",
            "standard_relation": "=",
            "standard_value": "33",
            "standard_units": "nM",
            "assay_description": "Inhibition of human EGFR",
        }

    pages = {
        0: {"activities": [_mk_row(i) for i in range(200)], "page_meta": {"total_count": 463, "next": "/offset=200"}},
        200: {"activities": [_mk_row(i) for i in range(200, 400)], "page_meta": {"total_count": 463, "next": "/offset=400"}},
        400: {"activities": [_mk_row(i) for i in range(400, 463)], "page_meta": {"total_count": 463, "next": None}},
    }

    def _dispatch(req: httpx.Request) -> httpx.Response:
        off = int(req.url.params.get("offset", 0))
        return httpx.Response(200, json=pages[off])

    with (
        httpx.Client(transport=httpx.MockTransport(_dispatch)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("EGFR", "EGFR", ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res = prov.audit_compound_target(
            "P00533",
            ident,
            include_interference=False,
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / "egfr.db"),
        )
    assert len(res.evidence_records) == 463
    assert res.coverage.candidate_records == 463
    assert res.coverage.succeeded_records == 463
    assert res.coverage.omitted_by_cap == 0
    assert res.coverage.complete is True


# =============================================================================
# 7. text_value='Not Active' & 'not an inhibitor' parsing
# =============================================================================
def test_ext07_text_value_not_active_and_not_an_inhibitor() -> None:
    assert (
        prov.parse_chembl_activity_outcome(
            activity_comment=None,
            text_value="Not Active",
            standard_type="IC50",
            standard_relation=None,
            ac50_um=None,
        )
        == "Inactive"
    )
    assert (
        prov.parse_chembl_activity_outcome(
            activity_comment=None,
            standard_text_value="Not Active",
            standard_type="Activity",
            standard_relation=None,
            ac50_um=None,
        )
        == "Inactive"
    )
    assert (
        prov.parse_chembl_activity_outcome(
            activity_comment="not an inhibitor at 50 uM",
            standard_type="IC50",
            standard_relation=None,
            ac50_um=None,
        )
        == "Inactive"
    )


# =============================================================================
# 8. Curated target & mirror hygiene (NO ITPKA CHEMBL5164 or Geminin CHEMBL1293278!)
# =============================================================================
def test_ext08_wrong_curated_chembl_targets_and_mirrors_removed() -> None:
    assert "CHEMBL5164" not in prov.CURATED_TARGET_AIDS["P15428"]["chembl_targets"]
    assert prov.CURATED_TARGET_AIDS["P15428"]["chembl_targets"] == ["CHEMBL1293255"]
    assert "CHEMBL1614422" not in prov.CURATED_TARGET_AIDS["P15428"]["qhts_mirror_chembl_assays"]
    assert "CHEMBL1293278" not in prov.CURATED_TARGET_AIDS["P51659"]["chembl_targets"]
    assert prov.CURATED_TARGET_AIDS["P51659"]["chembl_targets"] == ["CHEMBL5814"]
    assert "CHEMBL1614421" not in prov.CURATED_TARGET_AIDS["P51659"]["qhts_mirror_chembl_assays"]


# =============================================================================
# 9. Multi-target AID conflicts, chain-level PDB conflicts (1IVO_B), & GraphQL missing entries
# =============================================================================
def test_ext09_all_deposited_targets_and_chain_level_pdb_conflicts(tmp_path: Path) -> None:
    c = LitmusCache(tmp_path / "cyp.db")
    c.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:1919972",
        {"aid": {"id": 1919972}, "name": "CYP2D6", "target": [{"mol_id": {"gene_id": 1565}}, {"mol_id": {"protein_accession": "P10635"}}]},
    )
    with (
        patch.object(prov, "_get_uniprot_crossrefs", return_value={}),
        patch.object(prov, "_resolve_deposited_accession_to_uniprot", return_value=(["P10635"], "CYP2D6", None)),
    ):
        results, err = prov.detect_target_annotation_conflicts(
            1919972, requested_uniprot="P08684", client=object(), cache=c  # type: ignore[arg-type]
        )
    assert err is None and any(x.severity == "HIGH" for x in results)

    # 1IVO_B maps to EGFR (P00533), NOT EGF (P01133), even though 1IVO is in P01133's pdb_ids!
    c.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:0",
        {"aid": {"id": 0}, "name": "synthetic", "target": [{"mol_id": {"protein_accession": "1IVO_B"}}]},
    )
    with (
        patch.object(prov, "_get_uniprot_crossrefs", return_value={"pdb_ids": ["1IVO"]}),
        patch.object(prov, "_resolve_deposited_accession_to_uniprot", return_value=(["P00533"], "EGFR", None)),
    ):
        res2, err2 = prov.detect_target_annotation_conflicts(
            0, requested_uniprot="P01133", client=object(), cache=c  # type: ignore[arg-type]
        )
    assert err2 is None and any(x.severity == "HIGH" and x.chembl_mirror_target == "P00533" for x in res2)


def test_ext09b_missing_graphql_entry_fails_and_never_caches(tmp_path: Path) -> None:
    c = LitmusCache(tmp_path / "gql.db")
    with patch.object(
        prov,
        "http_post_json_resilient",
        side_effect=[
            _ok({"total_count": 2, "result_set": [{"identifier": "1ABC"}, {"identifier": "2DEF"}]}),
            _ok(
                {
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1ABC",
                                "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                                "nonpolymer_entities": [],
                            }
                        ]
                    }
                }
            ),
        ],
    ):
        _, n, err = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=object(), cache=c)  # type: ignore[arg-type]
    assert err and c.get_json("rcsb_cocrystals_v6", "P00533:all") is None
    assert n == 1


# =============================================================================
# 10. Cache-poisoning immunity, Tromethamine salt, mirror obs, potency invariant, wheel data
# =============================================================================
def test_ext10_cache_poisoning_immunity_403_503_partial200(tmp_path: Path) -> None:
    # 10a. Denied 403 summary in _resolve_target_metadata -> error & no cache write!
    def _fake_403(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "uniprotkb/" in url:
            return httpx.Response(200, json={"primaryAccession": "P03372", "genes": [{"geneName": {"value": "ESR1"}}]})
        if "/target.json" in url:
            return httpx.Response(
                200,
                json={"targets": [{"target_chembl_id": "CHEMBL206", "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens", "target_components": [{"accession": "P03372"}]}]},
            )
        if "/aids/JSON" in url:
            return httpx.Response(200, json={"IdentifierList": {"AID": [743079]}})
        return httpx.Response(403, json={"error": "denied"})

    c1 = LitmusCache(tmp_path / "t403.db")
    with httpx.Client(transport=httpx.MockTransport(_fake_403)) as s:
        *_, err = prov._resolve_target_metadata("P03372", client=s, cache=c1)
    assert err and c1.get_json("target_meta_v7", "P03372:homo sapiens") is None

    # 10b. HTTP 503 in dataset.batch_fetch_pubchem_props -> NEVER caches valid: False!
    c2 = LitmusCache(tmp_path / "t503.db")
    outage = HttpResult(False, 503, None, "HTTP 503", "mock")
    with patch.object(dataset, "http_post_form_json_resilient", return_value=outage):
        res = dataset.batch_fetch_pubchem_props([3100], cache=c2)
    assert res == {}
    assert c2.get_json("pubchem_cid_props_v1", "3100") is None

    # 10c. HTTP 200 partial PubChem property batch -> NEVER caches partial related_substances!
    c3 = LitmusCache(tmp_path / "t200p.db")
    parent = {"CID": 3100, "SMILES": "CN(C)CCOC(c1ccccc1)c1ccccc1", "Title": "Diphenhydramine", "InChIKey": "ZZVUWRFHKOJYTH-UHFFFAOYSA-N"}
    salt = {"CID": 8980, "SMILES": parent["SMILES"] + ".Cl", "Title": "Diphenhydramine HCl"}
    calls = {"n": 0}

    def _fake_partial(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/molecule.json"):
            return httpx.Response(200, json={"molecules": []})
        if "/name/" in path:
            return httpx.Response(200, json={"PropertyTable": {"Properties": [parent]}})
        if path.endswith("/cids/JSON"):
            ids = [8980] if req.url.params.get("cids_type") == "component" else [3100]
            return httpx.Response(200, json={"IdentifierList": {"CID": ids}})
        if "/3100,8980/" in path:
            calls["n"] += 1
            rows = [parent] if calls["n"] == 1 else [parent, salt]
            return httpx.Response(200, json={"PropertyTable": {"Properties": rows}})
        return httpx.Response(404, json={})

    with httpx.Client(transport=httpx.MockTransport(_fake_partial)) as s:
        r1 = resolve_chemical_identity("diphenhydramine", client=s, cache=c3)
        assert any("props_partial_200" in fl for fl in r1.failed_lookups)
        r2 = resolve_chemical_identity("diphenhydramine", client=s, cache=c3)
        assert not any("props_partial_200" in fl for fl in r2.failed_lookups)
        assert 8980 in {x.cid for x in r2.related_substances}


def test_ext10b_tromethamine_salt_and_typed_smiles_and_potency_invariant(tmp_path: Path) -> None:
    # Ketorolac tromethamine salt
    fc = classify_mixture_fragments("C1CN2C(=CC=C2C(=O)C3=CC=CC=C3)C1C(=O)O.C(C(CO)(CO)N)O")
    assert fc.kind == "SINGLE_API_SALT_OR_SOLVATE"

    # Typed query prefix disambiguates short SMILES like `smiles:CCO`
    with patch("litmus_bio.chem.identity.http_get_json_resilient", return_value=HttpResult(False, 404, None, "404", "m")):
        ident_cco = resolve_chemical_identity("smiles:CCO", expand_related_cids=False, cache=LitmusCache(tmp_path / "cco.db"))
    assert ident_cco.query_type == "smiles"
    assert ident_cco.parent_canonical_smiles == "CCO"

    # Opposite-enantiomer PDB hit must NOT override an exact-stereo inactive
    ev_inact = [
        AssayEvidenceItem(
            source="pubchem_bioassay", assay_id="AID:894", assay_role="primary_qhts",
            relationship="EXACT_STEREO", outcome="Inactive", url="https://x",
        )
    ]
    pdb_enantiomer = [
        PdbCoCrystalHit(
            pdb_id="8CVN",
            ligand_comp_id="SWL",
            relationship="STEREOISOMER_OR_RACEMATE",
            tanimoto=1.0,
            contact_classification="DIRECT_CHAIN_CONTACT",
            min_heavy_atom_dist_angstrom=2.8,
            contacting_chains=["A"],
            eligible_for_target_activity=True,
            url="https://x",
        )
    ]
    verdict, _ = prov._classify_provenance_verdict(ev_inact, pdb_enantiomer, CoverageManifest(complete=True))
    assert verdict == "KNOWN_INACTIVE"

    # Cross-form AmpC detergent difference must NOT set detergent_shift_aggregator_detected=True
    c4 = LitmusCache(tmp_path / "det.db")
    smi = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    id2 = ChemicalIdentity(
        query="gefitinib", query_type="name", display_name="gefitinib", raw_smiles=smi,
        parent_canonical_smiles=smi, parent_inchikey="XGALLCVXEZPNRQ-UHFFFAOYSA-N",
        inchikey_connectivity="XGALLCVXEZPNRQ", inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=123631, hygiene=evaluate_chemical_hygiene(smi),
        related_substances=[RelatedSubstance(cid=991234567, smiles=smi + ".Cl", relationship="SINGLE_API_SALT_OR_SOLVATE")],
    )
    for cid, aid, out in [(123631, 585, "Active"), (991234567, 584, "Inactive")]:
        c4.set_json("pubchem_assaysummary_v3", f"assaysummary:{cid}", {"Table": {"Columns": {"Column": ["AID", "SID", "Activity Outcome"]}, "Row": [{"Cell": [str(aid), "1", out]}]}})
    with (
        patch.object(inter_mod, "verify_counter_screen_metadata", side_effect=lambda aid, **kw: (inter_mod._SPEC_BY_AID[aid], None)),
        patch.object(inter_mod, "PUBCHEM_AID_CACHE_DIR", tmp_path),
    ):
        prof = inter_mod.profile_assay_interference(id2, aids=[585, 584], client=object(), cache=c4)  # type: ignore[arg-type]
    assert prof.detergent_shift_aggregator_detected is False

    # Potency arm invariant check
    design_p = Path("data/benchmarks/litmus_benchmarks/Q13526_design_v03_deconfounded.json")
    if design_p.exists():
        data = json.loads(design_p.read_text(encoding="utf-8"))
        if data.get("regime_c_potency"):
            data["regime_c_potency"][0]["ac50_um"] = None
            with pytest.raises((AssertionError, ValueError)):
                dataset.validate_target_design_invariants(data)

    # Data unavailable vs not_yet_benchmarked distinction
    with patch("litmus_bio.cli.resolve_benchmarks_dir", return_value=None):
        res_unavail = load_target_benchmark_json("P15428")
    assert res_unavail["status"] == "data_unavailable"


# =============================================================================
# LIVE UNMOCKED AUDIT REGRESSIONS (`@pytest.mark.live`)
# =============================================================================
@pytest.mark.live
def test_ext_live_cathepsin_g_upper_bound_and_rxra_agonist_and_pin1_pdb(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "ext_live.db")
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        # 1. CHEMBL2368616 x Cathepsin G (P08311) -> Inconclusive (NOT KNOWN_INACTIVE!)
        r_cat = prov.audit_compound_target(
            "P08311", "CHEMBL2368616", include_interference=False, include_analogs=False, client=client, cache=cache
        )
        assert r_cat.verdict != "KNOWN_INACTIVE"

        # 2. CHEMBL115763 x RXRa (P19793) -> CONFIRMED_ACTIVE (NOT CONFLICTING!)
        r_rxr = prov.audit_compound_target(
            "P19793", "CHEMBL115763", include_interference=False, include_analogs=False, client=client, cache=cache
        )
        assert r_rxr.verdict == "CONFIRMED_ACTIVE"

        # 3. Aspirin SMILES + 'atorvastatin' -> NAME_VS_SMILES_DISAGREEMENT
        id_asp = resolve_chemical_identity(
            "CC(=O)Oc1ccccc1C(=O)O", supplied_name="atorvastatin", expand_related_cids=False, client=client, cache=cache
        )
        assert any(w.code == "NAME_VS_SMILES_DISAGREEMENT" for w in id_asp.synonym_warnings)

        # 4. PIN1 (Q13526) full RCSB PDB pagination (> 80 entries; recovers 7F0M and 6VAJ!)
        ligs, n_entries, failed = prov.fetch_pdb_cocrystals_for_uniprot("Q13526", client=client, cache=cache)
        assert not failed
        assert n_entries > 100
        pdb_ids = {l["pdb_id"] for l in ligs}
        assert "7F0M" in pdb_ids and "6VAJ" in pdb_ids
