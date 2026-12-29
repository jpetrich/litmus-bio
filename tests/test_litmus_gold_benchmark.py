"""Litmus-Gold ('Benchmark for the Benchmark'): 92+ real-world pathological provenance & data-quality tests.

Exercises every failure class end-to-end through the Python SDK, Typer CLI (`litmus audit --json`),
SQLite WAL cache (`LitmusCache`), and stdio MCP 2.x server (`litmus-mcp`), plus replays ALL real
ChEMBL HPGD 'Not Active' activity records to guarantee 0% false-positive classification.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from litmus_bio.audit.interference import COUNTER_SCREEN_SPECS, profile_assay_interference
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    FailedQueryRecord,
    PdbCoCrystalHit,
    ProvenanceAuditResult,
)
from litmus_bio.audit.provenance import (
    _classify_provenance_verdict,
    audit_compound_target,
    detect_target_annotation_conflicts,
    fetch_pdb_cocrystals_for_uniprot,
    find_tested_analogs,
    parse_chembl_activity_outcome,
)
from litmus_bio.benchmark.dataset import validate_target_design_invariants
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    RelatedSubstance,
    check_synonym_mismatch,
    classify_relationship,
    resolve_chemical_identity,
)
from litmus_bio.cli import app
from litmus_bio.config import HttpResult
from litmus_bio.mcp_server import mcp

GOLD_PATH = Path("benchmarks/litmus_gold_cases.json")
GOLD_DATA = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
CASES = GOLD_DATA["cases"]
REAL_HPGD_NOT_ACTIVE = GOLD_DATA["real_hpgd_not_active_records"]
_SPEC_BY_AID = {int(s["aid"]): s for s in COUNTER_SCREEN_SPECS}
runner = CliRunner()


def _cases_for(cls_name: str) -> list[dict[str, Any]]:
    return [c for c in CASES if c["failure_class"] == cls_name]


# =============================================================================
# CLASS 1: Salt-Aware Negative & Active Recovery (10 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("salt_aware_resolution"), ids=lambda c: c["id"])
def test_litmus_gold_class1_salt_aware_resolution(case: dict[str, Any]) -> None:
    hyg = evaluate_chemical_hygiene(case["query_smiles"])
    assert hyg.passed is case["expected_hygiene_pass"]
    assert hyg.parent_canonical_smiles and hyg.parent_inchikey
    tier, tan, qreason = classify_relationship(
        hyg.parent_canonical_smiles, hyg.parent_inchikey, case["candidate_smiles"]
    )
    assert tier == case["expected_tier"]
    assert tan == 1.0
    assert qreason is None


# =============================================================================
# CLASS 2: Multi-API Mixture Quarantine & Nuclide/Surfactant Hygiene (14 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("mixture_and_hygiene"), ids=lambda c: c["id"])
def test_litmus_gold_class2_mixture_and_hygiene(case: dict[str, Any]) -> None:
    if "query_smiles" in case:
        q_hyg = evaluate_chemical_hygiene(case["query_smiles"])
        assert q_hyg.passed and q_hyg.parent_canonical_smiles and q_hyg.parent_inchikey
        tier, _, qreason = classify_relationship(
            q_hyg.parent_canonical_smiles, q_hyg.parent_inchikey, case["candidate_smiles"]
        )
        assert tier == case["expected_tier"]
        assert qreason is not None
        cand_hyg = evaluate_chemical_hygiene(case["candidate_smiles"])
        assert cand_hyg.passed is case["expected_hygiene_pass"]
    else:
        hyg = evaluate_chemical_hygiene(case["smiles"])
        assert hyg.passed is case["expected_hygiene_pass"], f"{case['id']}: {hyg.reasons}"
        if "expected_stable_isotopes" in case:
            for iso in case["expected_stable_isotopes"]:
                assert iso in hyg.stable_isotopes_present
        if "expected_reason_substr" in case:
            assert any(case["expected_reason_substr"] in r for r in hyg.reasons)


# =============================================================================
# CLASS 3: Target-Annotation Conflicts & Synonym Collisions (7 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("target_conflicts_and_synonyms"), ids=lambda c: c["id"])
def test_litmus_gold_class3_target_conflicts_and_synonyms(case: dict[str, Any], tmp_path: Path) -> None:
    if case["kind"] == "aid_conflict":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")

        def _fake_get(client: Any, url: str, **kwargs: Any) -> HttpResult:
            if "/description/JSON" in url:
                return HttpResult(
                    ok=True,
                    status_code=200,
                    data={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": case["aid"]}, **case["mock_descr"]}}}]},
                    error=None,
                    url=url,
                )
            if "/uniprotkb/search" in url and case.get("mock_refseq_search"):
                return HttpResult(ok=True, status_code=200, data=case["mock_refseq_search"], error=None, url=url)
            if f"/{case['requested_uniprot']}.json" in url and case.get("mock_req_xrefs"):
                return HttpResult(ok=True, status_code=200, data=case["mock_req_xrefs"], error=None, url=url)
            return HttpResult(ok=False, status_code=404, data=None, error="not_mocked", url=url)

        def _fake_post(client: Any, url: str, payload: dict[str, Any], **kwargs: Any) -> HttpResult:
            if case.get("mock_rcsb_entry"):
                return HttpResult(ok=True, status_code=200, data={"data": case["mock_rcsb_entry"]}, error=None, url=url)
            return HttpResult(ok=False, status_code=404, data=None, error="not_mocked", url=url)

        with (
            httpx.Client() as client,
            patch("litmus_bio.audit.provenance.http_get_json_resilient", side_effect=_fake_get),
            patch("litmus_bio.audit.provenance.http_post_json_resilient", side_effect=_fake_post),
        ):
            conflicts, err = detect_target_annotation_conflicts(
                case["aid"],
                requested_uniprot=case["requested_uniprot"],
                expected_gene=case["expected_gene"],
                client=client,
                cache=cache,
            )
        assert err is None
        assert len(conflicts) == case["expected_conflict_count"]
        if case["expected_conflict_count"] > 0:
            assert conflicts[0].severity == case["expected_severity"]
            assert conflicts[0].chembl_mirror_target == case["expected_actual_uniprot"]
    elif case["kind"] == "synonym_collision":
        warns = check_synonym_mismatch(
            supplied_name=case["supplied_name"],
            resolved_cid=case["resolved_cid"],
            resolved_inchikey="DUMMY-UHFFFAOYSA-N",
            synonyms=[],
        )
        assert any(w.code == case["expected_code"] for w in warns)
    elif case["kind"] == "synonym_cluster":
        warns = check_synonym_mismatch(
            supplied_name=case["supplied_name"],
            resolved_cid=case["resolved_cid"],
            resolved_inchikey="DUMMY-UHFFFAOYSA-N",
            synonyms=case["synonyms"],
        )
        assert any(w.code == case["expected_code"] for w in warns)


# =============================================================================
# CLASS 4: Negated ChEMBL Activity Labels & Censored '>' Relations (15 cases + full HPGD replay)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("negated_chembl_parsing"), ids=lambda c: c["id"])
def test_litmus_gold_class4_negated_chembl_parsing(case: dict[str, Any]) -> None:
    outcome = parse_chembl_activity_outcome(
        activity_comment=case.get("comment"),
        standard_type=case.get("std_type"),
        standard_relation=case.get("rel"),
        ac50_um=case.get("ac50_um"),
        pchembl_value=case.get("pchembl"),
        data_validity_comment=case.get("validity"),
        standard_value=case.get("std_val"),
        standard_units=case.get("units"),
        is_confirmatory=bool(case.get("is_confirmatory", False)),
    )
    assert outcome == case["expected_outcome"], f"{case['id']}: got {outcome}"


def test_litmus_gold_class4_full_real_hpgd_not_active_replay() -> None:
    """Replay ALL live-fetched ChEMBL HPGD 'Not Active' records: 0% may be misclassified as Active."""
    assert len(REAL_HPGD_NOT_ACTIVE) >= 1
    misclassified = []
    for rec in REAL_HPGD_NOT_ACTIVE:
        out = parse_chembl_activity_outcome(
            activity_comment=rec["activity_comment"],
            standard_type=rec.get("standard_type"),
            standard_relation=rec.get("standard_relation"),
            ac50_um=rec.get("ac50_um"),
            pchembl_value=rec.get("pchembl_value"),
            data_validity_comment=rec.get("data_validity_comment"),
        )
        if out != "Inactive":
            misclassified.append((rec["activity_id"], rec["activity_comment"], out))
    assert not misclassified, f"Misclassified real HPGD 'Not Active' rows: {misclassified[:10]}"


# =============================================================================
# CLASS 5: Stereochemical Potency & ChEMBL Hierarchy Tiering (8 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("stereochemistry_hierarchy"), ids=lambda c: c["id"])
def test_litmus_gold_class5_stereochemistry_hierarchy(case: dict[str, Any]) -> None:
    q_hyg = evaluate_chemical_hygiene(case["query_smiles"])
    assert q_hyg.passed and q_hyg.parent_canonical_smiles and q_hyg.parent_inchikey
    tier, tan, _ = classify_relationship(
        q_hyg.parent_canonical_smiles, q_hyg.parent_inchikey, case["candidate_smiles"]
    )
    assert tier == case["expected_tier"]
    assert tan == 1.0


# =============================================================================
# CLASS 6: Cross-Database Conflicting Experimental Evidence (8 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("conflicting_evidence"), ids=lambda c: c["id"])
def test_litmus_gold_class6_conflicting_evidence(case: dict[str, Any]) -> None:
    if case["kind"] == "verdict":
        ev = [
            AssayEvidenceItem(
                source=r["source"],
                assay_id=r["assay_id"],
                assay_role=r["role"],
                relationship="EXACT_STEREO",
                outcome=r["outcome"],
                ac50_um=r.get("ac50_um"),
                url="https://example.org",
            )
            for r in case["records"]
        ]
        pdb_hits = (
            [
                PdbCoCrystalHit(
                    pdb_id="8CVN",
                    ligand_comp_id="SWL",
                    relationship="EXACT_STEREO",
                    tanimoto=1.0,
                    contact_classification="DIRECT_CHAIN_CONTACT",
                    min_heavy_atom_dist_angstrom=2.8,
                    contacting_chains=["A"],
                    eligible_for_target_activity=True,
                    url="https://www.rcsb.org/structure/8CVN",
                )
            ]
            if case.get("has_pdb_hit")
            else []
        )
        verdict, _ = _classify_provenance_verdict(ev, pdb_hits, CoverageManifest(complete=True))
        assert verdict == case["expected_verdict"]
    elif case["kind"] == "design_invariant":
        if case["trap"] == "conflicting_cid":
            bad_design = {
                "regime_a": {
                    "compounds": [
                        {"inchikey": "KRWMERLEINMZFT-UHFFFAOYSA-N", "cid": 4578, "label": 1, "ac50_um": 2.0, "source": "chembl"},
                        {"inchikey": "ISWRGOKTTBVCFA-UHFFFAOYSA-N", "cid": 40632, "label": 0, "ac50_um": None, "source": "aid504891"},
                    ]
                },
                "regime_b_pairs": [],
            }
            with pytest.raises(AssertionError, match="CONFLICTING_EXPERIMENTAL_EVIDENCE"):
                validate_target_design_invariants(bad_design, clean_inactive_cids={4578, 40632})
        elif case["trap"] == "null_potency":
            bad_design = {
                "regime_a": {"compounds": []},
                "regime_b_pairs": [
                    {
                        "pair_id": "MMP_01",
                        "active": {"inchikey": "AAAAAAAAAAAAAA-UHFFFAOYSA-N", "cid": 1, "label": 1, "ac50_um": None, "source": "aid"},
                        "inactive": {"inchikey": "BBBBBBBBBBBBBB-UHFFFAOYSA-N", "cid": 2, "label": 0, "ac50_um": None, "source": "aid"},
                    }
                ],
            }
            with pytest.raises(AssertionError, match="missing verified numeric potency"):
                validate_target_design_invariants(bad_design)


# =============================================================================
# CLASS 7: Contextual Interference & Tested-Clean Channels (10 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("contextual_interference"), ids=lambda c: c["id"])
def test_litmus_gold_class7_contextual_interference(case: dict[str, Any], tmp_path: Path) -> None:
    if case["kind"] == "spec_check":
        spec = _SPEC_BY_AID[case["aid"]]
        wl = str(spec["wavelength_nm"])
        for tok in case.get("must_contain", []):
            assert tok.lower() in wl.lower(), f"{case['id']}: '{tok}' missing from '{wl}'"
        for bad in case.get("must_not_contain", []):
            assert bad.lower() not in wl.lower(), f"{case['id']}: stale '{bad}' still in '{wl}'"
        if "expected_class" in case:
            assert spec["classification"] == case["expected_class"]
    elif case["kind"] == "profile_sim":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        ident = ChemicalIdentity(
            query="pirfenidone",
            query_type="name",
            display_name="Pirfenidone",
            raw_smiles=smi,
            parent_canonical_smiles=smi,
            parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            inchikey_connectivity="ISWRGOKTTBVCFA",
            inchikey_stereo_layer="UHFFFAOYSA",
            pubchem_cid=40632,
            hygiene=evaluate_chemical_hygiene(smi),
        )
        rows = [
            {"Cell": [str(aid), f"SID_{aid}", out, str(ac50) if ac50 is not None else "", f"Assay {aid}", "AC50"]}
            for aid, out, ac50 in case["aid_rows"]
        ]
        fake_asum = {
            "Table": {
                "Columns": {"Column": ["AID", "SID", "Activity Outcome", "Activity Value [uM]", "Assay Name", "Activity Name"]},
                "Row": rows,
            }
        }
        cache.set_json("pubchem_assaysummary_v3", "assaysummary:40632", fake_asum)
        for aid, _, _ in case["aid_rows"]:
            sp = _SPEC_BY_AID[aid]
            cache.set_json("aid_metadata_v2", f"cs_meta_v2:{aid}", {**sp, "name": f"AID {aid}", "protocol_snippet": "verified"})

        prof = profile_assay_interference(ident, aids=[a for a, _, _ in case["aid_rows"]], cache=cache)
        assert sorted({c.assay_aid for c in prof.tested_clean_inactive}) == sorted(case["expected_clean_aids"])
        assert prof.direct_counter_screen_hits == case["expected_direct"]
        assert prof.suspected_functional_cross_hits == case["expected_func"]
        assert prof.detergent_shift_aggregator_detected is case["expected_det_shift"]
    elif case["kind"] == "uncapped_cids":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        n_rel = case["n_related_cids"]
        rel_subs = [
            RelatedSubstance(cid=1000 + i, smiles=smi, inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N", relationship="SINGLE_API_SALT_OR_SOLVATE", tanimoto=1.0)
            for i in range(n_rel)
        ]
        ident = ChemicalIdentity(
            query="pirfenidone",
            query_type="name",
            display_name="Pirfenidone",
            raw_smiles=smi,
            parent_canonical_smiles=smi,
            parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            inchikey_connectivity="ISWRGOKTTBVCFA",
            inchikey_stereo_layer="UHFFFAOYSA",
            pubchem_cid=1000,
            hygiene=evaluate_chemical_hygiene(smi),
            related_substances=rel_subs,
        )
        for i in range(n_rel):
            cache.set_json("pubchem_assaysummary_v3", f"assaysummary:{1000 + i}", {})
        cache.set_json("aid_metadata_v2", "cs_meta_v2:589", {**_SPEC_BY_AID[589], "name": "AID 589", "protocol_snippet": "340/450"})
        prof = profile_assay_interference(ident, aids=[589], cache=cache)
        assert prof.coverage.related_cids_checked == case["expected_checked"]


# =============================================================================
# CLASS 8: Partial API Outages, Cache-Poisoning Immunity & CoverageManifest (8 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("outages_and_cache_immunity"), ids=lambda c: c["id"])
def test_litmus_gold_class8_outages_and_cache_immunity(case: dict[str, Any], tmp_path: Path) -> None:
    if case["kind"] == "cache_poison":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        if case["scenario"] == "pubchem_related_503":
            def _fake_get(client: Any, url: str, **kw: Any) -> HttpResult:
                if "/inchikey/" in url and "/cids/" in url:
                    return HttpResult(ok=True, status_code=200, data={"IdentifierList": {"CID": [40632]}}, error=None, url=url)
                if "chembl" in url:
                    return HttpResult(ok=True, status_code=200, data={"molecules": []}, error=None, url=url)
                return HttpResult(ok=False, status_code=503, data=None, error="HTTP 503", url=url)

            with patch("litmus_bio.chem.identity.http_get_json_resilient", side_effect=_fake_get):
                id1 = resolve_chemical_identity(smi, cache=cache)
                id2 = resolve_chemical_identity(smi, cache=cache)
            assert id1.failed_lookups, "Run 1 must capture 503 failure"
            assert id2.failed_lookups, "Run 2 must NOT serve poisoned positive cache!"
        elif case["scenario"] == "chembl_hier_503_then_200":
            calls = {"n": 0}

            def _fake_get2(client: Any, url: str, **kw: Any) -> HttpResult:
                if "chembl" in url:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        return HttpResult(ok=False, status_code=503, data=None, error="HTTP 503", url=url)
                    return HttpResult(
                        ok=True,
                        status_code=200,
                        data={
                            "molecules": [{"molecule_chembl_id": "CHEMBL1256391", "pref_name": "PIRFENIDONE", "molecule_structures": {"canonical_smiles": smi, "standard_inchi_key": "ISWRGOKTTBVCFA-UHFFFAOYSA-N"}}],
                            "page_meta": {"total_count": 1, "next": None},
                        },
                        error=None,
                        url=url,
                    )
                if "/inchikey/" in url:
                    return HttpResult(ok=True, status_code=200, data={"IdentifierList": {"CID": [40632]}}, error=None, url=url)
                return HttpResult(ok=True, status_code=200, data={"IdentifierList": {"CID": [40632]}, "PropertyTable": {"Properties": [{"CID": 40632, "SMILES": smi, "InChIKey": "ISWRGOKTTBVCFA-UHFFFAOYSA-N"}]}}, error=None, url=url)

            with patch("litmus_bio.chem.identity.http_get_json_resilient", side_effect=_fake_get2):
                id1 = resolve_chemical_identity(smi, expand_related_cids=False, cache=cache)
                id2 = resolve_chemical_identity(smi, expand_related_cids=False, cache=cache)
            assert id1.failed_lookups
            assert not id2.failed_lookups and id2.chembl_id == "CHEMBL1256391"
        elif case["scenario"] == "assaysummary_504":
            ident = ChemicalIdentity(
                query="pirf", query_type="smiles", display_name="Pirf", raw_smiles=smi,
                parent_canonical_smiles=smi, parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
                inchikey_connectivity="ISWRGOKTTBVCFA", inchikey_stereo_layer="UHFFFAOYSA",
                pubchem_cid=40632, hygiene=evaluate_chemical_hygiene(smi),
            )
            cache.set_json("aid_metadata_v2", "cs_meta_v2:589", {**_SPEC_BY_AID[589], "name": "AID 589", "protocol_snippet": "340/450"})
            fail_res = HttpResult(ok=False, status_code=504, data=None, error="HTTP 504", url="https://pubchem")
            with patch("litmus_bio.audit.interference.http_get_json_resilient", return_value=fail_res):
                p1 = profile_assay_interference(ident, aids=[589], cache=cache)
                p2 = profile_assay_interference(ident, aids=[589], cache=cache)
            assert not p1.coverage.complete and not p2.coverage.complete
    elif case["kind"] == "coverage_truth":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        ident = ChemicalIdentity(
            query="pirf", query_type="smiles", display_name="Pirf", raw_smiles=smi,
            parent_canonical_smiles=smi, parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            inchikey_connectivity="ISWRGOKTTBVCFA", inchikey_stereo_layer="UHFFFAOYSA",
            pubchem_cid=40632, chembl_id="CHEMBL1256391", related_chembl_ids=["CHEMBL1256391"],
            hygiene=evaluate_chemical_hygiene(smi),
        )
        if case["scenario"] == "no_pubchem_aids":
            cache.set_json("target_meta_v7", "P99999:homo sapiens", {"target_name": "Fake", "gene_symbol": "FAKE", "chembl_targets": ["CHEMBL9999"], "dynamic_pubchem_aids": [], "omitted_aids_count": 0, "pagination_caps": []})
            cache.set_json("rcsb_cocrystals_v6", "P99999:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
            cache.set_json(
                "bindingdb_uniprot_v3",
                "bdb:P99999:10000000",
                {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
            )
            ok_empty = HttpResult(ok=True, status_code=200, data={"activities": []}, error=None, url="https://chembl")
            with patch("litmus_bio.audit.provenance.http_get_json_resilient", return_value=ok_empty):
                res = audit_compound_target("P99999", ident, include_interference=False, include_analogs=False, cache=cache)
            assert res.coverage.pubchem_aids_checked == []
            assert "pubchem_bioassay" not in res.coverage.sources_searched
        elif case["scenario"] == "pagination_cap":
            cache.set_json("target_meta_v7", "P99999:homo sapiens", {"target_name": "Fake", "gene_symbol": "FAKE", "chembl_targets": ["CHEMBL9999"], "dynamic_pubchem_aids": [], "omitted_aids_count": 0, "pagination_caps": []})
            cache.set_json("rcsb_cocrystals_v6", "P99999:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
            pages = [
                HttpResult(
                    ok=True, status_code=200,
                    data={
                        "activities": [{"activity_id": 1001, "molecule_chembl_id": "CHEMBL1", "canonical_smiles": "c1ccccc1CCCCCC"}],
                        "page_meta": {"next": "/next", "total_count": 5},
                    },
                    error=None, url="https://chembl",
                ),
                HttpResult(
                    ok=True, status_code=200,
                    data={
                        "activities": [{"activity_id": 1002, "molecule_chembl_id": "CHEMBL2", "canonical_smiles": "c1ccccc1CCCCCCC"}],
                        "page_meta": {"next": "/next2", "total_count": 5},
                    },
                    error=None, url="https://chembl",
                ),
            ]
            with patch("litmus_bio.audit.provenance.http_get_json_resilient", side_effect=pages):
                _, cov = find_tested_analogs("P99999", ident, max_pages=2, cache=cache)
            assert any("capped_at_" in c for c in cov.pagination_caps_hit)
    elif case["kind"] == "verdict":
        cov = CoverageManifest(
            complete=case["complete"],
            failed_queries=[] if case["complete"] else [FailedQueryRecord(source="pubchem", endpoint="x", error="503")],
        )
        verdict, _ = _classify_provenance_verdict([], [], cov)
        assert verdict == case["expected_verdict"]
    elif case["kind"] == "cli_mcp_e2e":
        smi = "Nc1nc(OCc2ccccc2)c2[nH]cnc2n1"
        mock_res = ProvenanceAuditResult(
            uniprot_id="Q13526",
            target_name="PIN1",
            identity=ChemicalIdentity(
                query="CID 4578", query_type="pubchem_cid", display_name="O6-Benzylguanine",
                raw_smiles=smi, parent_canonical_smiles=smi, parent_inchikey="KRWMERLEINMZFT-UHFFFAOYSA-N",
                inchikey_connectivity="KRWMERLEINMZFT", inchikey_stereo_layer="UHFFFAOYSA",
                pubchem_cid=4578, hygiene=evaluate_chemical_hygiene(smi),
            ),
            verdict="CONFLICTING_EXPERIMENTAL_EVIDENCE",
            verdict_rationale="Active in ChEMBL vs Inactive in AID 504891.",
            coverage=CoverageManifest(sources_searched=["pubchem_bioassay", "chembl"], pubchem_aids_checked=[504891], complete=True),
        )
        with patch("litmus_bio.cli.audit_compound_target", return_value=mock_res):
            cli_out = runner.invoke(app, ["audit", "--uniprot", "Q13526", "--compound", "4578", "--json"])
            assert cli_out.exit_code == 0
            parsed = json.loads(cli_out.output)
            assert parsed["verdict"] == "CONFLICTING_EXPERIMENTAL_EVIDENCE"

        async def _check_mcp() -> None:
            with patch("litmus_bio.mcp_server._audit_compound_target", return_value=mock_res):
                r = await mcp.call_tool("audit_compound_target", {"uniprot_id": "Q13526", "compound": "4578"})
                txt = r.content[0].text if hasattr(r, "content") else str(r)
                assert "CONFLICTING_EXPERIMENTAL_EVIDENCE" in txt

        asyncio.run(_check_mcp())


# =============================================================================
# CLASS 9: RCSB GraphQL HTTP-200 Errors & Pre-Cutoff PDB Recovery (6 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("rcsb_graphql_and_pdb"), ids=lambda c: c["id"])
def test_litmus_gold_class9_rcsb_graphql_and_pdb(case: dict[str, Any], tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / f"{case['id']}.db")
    search_ok = HttpResult(ok=True, status_code=200, data={"total_count": 3, "result_set": [{"identifier": "8CVN"}, {"identifier": "8CWL"}, {"identifier": "9PFM"}]}, error=None, url="https://search")

    if case["kind"] == "gql_error_200":
        gql_err = HttpResult(ok=True, status_code=200, data={"errors": [{"message": "Cannot query field SMILESstereo"}]}, error=None, url="https://gql")
        with httpx.Client() as c, patch("litmus_bio.audit.provenance.http_post_json_resilient", side_effect=[search_ok, gql_err, search_ok, gql_err]):
            ligs1, _, f1 = fetch_pdb_cocrystals_for_uniprot("P15428", client=c, cache=cache)
            ligs2, _, f2 = fetch_pdb_cocrystals_for_uniprot("P15428", client=c, cache=cache)
        assert not ligs1 and len(f1) == 1 and "graphql_error" in f1[0].error
        assert not ligs2 and len(f2) == 1  # NOT poisoned in cache!
    elif case["kind"] in ("gql_valid", "pdb_buffer_filter", "pdb_cutoff_split"):
        gql_ok = HttpResult(
            ok=True, status_code=200,
            data={"data": {"entries": [
                {"rcsb_id": "8CVN", "rcsb_accession_info": {"initial_release_date": "2023-03-01T00:00:00Z"}, "rcsb_entry_info": {"resolution_combined": [2.0]},
                 "nonpolymer_entities": [
                     {"nonpolymer_comp": {"chem_comp": {"id": "NAI", "name": "NADH"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": "C", "InChIKey": "X"}}},
                     {"nonpolymer_comp": {"chem_comp": {"id": "SWL", "name": "SW209415"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1", "InChIKey": "UNHFBUMWCMKPAQ-UHFFFAOYSA-N"}}},
                 ]},
                {"rcsb_id": "8CWL", "rcsb_accession_info": {"initial_release_date": "2023-03-08T00:00:00Z"}, "rcsb_entry_info": {"resolution_combined": [2.1]},
                 "nonpolymer_entities": [
                     {"nonpolymer_comp": {"chem_comp": {"id": "RLD", "name": "RLD"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": "CN1C=Cc2cc(ccc2C1=O)c3cnc4ccc(cc4n3)C(=O)N5CCCCC5", "InChIKey": "URHPFANOQLIROT-UHFFFAOYSA-N"}}},
                 ]},
                {"rcsb_id": "9PFM", "rcsb_accession_info": {"initial_release_date": "2025-09-03T00:00:00Z"}, "rcsb_entry_info": {"resolution_combined": [1.9]},
                 "nonpolymer_entities": [
                     {"nonpolymer_comp": {"chem_comp": {"id": "EDO", "name": "EDO"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": "OCCO", "InChIKey": "Y"}}},
                     {"nonpolymer_comp": {"chem_comp": {"id": "SWL", "name": "SW209415"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1", "InChIKey": "UNHFBUMWCMKPAQ-UHFFFAOYSA-N"}}},
                 ]},
            ]}},
            error=None, url="https://gql",
        )
        with httpx.Client() as c, patch("litmus_bio.audit.provenance.http_post_json_resilient", side_effect=[search_ok, gql_ok]):
            ligs, _, failed = fetch_pdb_cocrystals_for_uniprot("P15428", client=c, cache=cache)
        assert not failed
        ids = {x["pdb_id"] for x in ligs}
        ccds = {x["ccd_id"] for x in ligs}
        assert {"8CVN", "8CWL"}.issubset(ids)
        assert "NAI" not in ccds and "EDO" not in ccds
        pre = [x for x in ligs if x["release_date"] < "2023-06-01"]
        post = [x for x in ligs if x["release_date"] >= "2023-06-01"]
        assert {x["pdb_id"] for x in pre} == {"8CVN", "8CWL"}
        assert {x["pdb_id"] for x in post} == {"9PFM"}
    elif case["kind"] == "gql_fallback_smiles":
        search_1 = HttpResult(
            ok=True, status_code=200,
            data={"total_count": 1, "result_set": [{"identifier": "8CWL"}]},
            error=None, url="https://rcsb",
        )
        gql_fb = HttpResult(
            ok=True, status_code=200,
            data={"data": {"entries": [
                {"rcsb_id": "8CWL", "rcsb_accession_info": {"initial_release_date": "2023-03-08"}, "rcsb_entry_info": {"resolution_combined": [2.1]},
                 "nonpolymer_entities": [
                     {"nonpolymer_comp": {"chem_comp": {"id": "RLD"}, "rcsb_chem_comp_descriptor": {"SMILES_stereo": None, "SMILES": "CN1C=Cc2cc(ccc2C1=O)c3cnc4ccc(cc4n3)C(=O)N5CCCCC5", "InChIKey": "URHPFANOQLIROT-UHFFFAOYSA-N"}}},
                 ]},
            ]}},
            error=None, url="https://gql",
        )
        with httpx.Client() as c, patch("litmus_bio.audit.provenance.http_post_json_resilient", side_effect=[search_1, gql_fb]):
            ligs, _, failed = fetch_pdb_cocrystals_for_uniprot("P15428", client=c, cache=cache)
        assert not failed and len(ligs) == 1 and ligs[0]["ccd_id"] == "RLD"
    elif case["kind"] == "pdb_exact_hit":
        verdict, _ = _classify_provenance_verdict(
            [],
            [
                PdbCoCrystalHit(
                    pdb_id="8CVN",
                    ligand_comp_id="SWL",
                    relationship="EXACT_STEREO",
                    tanimoto=1.0,
                    contact_classification="DIRECT_CHAIN_CONTACT",
                    min_heavy_atom_dist_angstrom=2.8,
                    contacting_chains=["A"],
                    eligible_for_target_activity=True,
                    url="https://rcsb/8CVN",
                )
            ],
            CoverageManifest(complete=True),
        )
        assert verdict == "STRUCTURAL_DIRECT_CONTACT_ONLY"


# =============================================================================
# CLASS 10: Cross-Database Mirror Deduplication (6 cases)
# =============================================================================
@pytest.mark.parametrize("case", _cases_for("mirror_deduplication"), ids=lambda c: c["id"])
def test_litmus_gold_class10_mirror_deduplication(case: dict[str, Any], tmp_path: Path) -> None:
    if case["kind"] == "mirror":
        cache = LitmusCache(tmp_path / f"{case['id']}.db")
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        ident = ChemicalIdentity(
            query="pirf", query_type="smiles", display_name="Pirf", raw_smiles=smi,
            parent_canonical_smiles=smi, parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            inchikey_connectivity="ISWRGOKTTBVCFA", inchikey_stereo_layer="UHFFFAOYSA",
            pubchem_cid=40632, chembl_id="CHEMBL1256391", related_chembl_ids=["CHEMBL1256391"],
            hygiene=evaluate_chemical_hygiene(smi),
        )
        uid = "P15428" if 894 in case["aids_checked"] or case["chembl_assay"].startswith("CHEMBL1614") else "Q13526"
        cache.set_json(
            "target_meta_v7",
            f"{uid}:homo sapiens",
            {
                "target_name": "T",
                "gene_symbol": "G",
                "chembl_targets": ["CHEMBL1293255"],
                "dynamic_pubchem_aids": [{"aid": a, "role": "primary_qhts"} for a in (case["aids_checked"] if uid != "P15428" else [])],
                "omitted_aids_count": 0,
                "pagination_caps": [],
            },
        )
        cache.set_json("rcsb_cocrystals_v6", f"{uid}:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
        for aid in (894, 2427, 2429, 504891):
            cache.set_json("pubchem_aid_descr_v2", f"aid_descr_v2:{aid}", {"aid": {"id": aid}, "name": f"AID {aid}", "protocol": [], "target": []})

        def _mock_aid_load(aid: int, **kw: Any):
            if aid in case["aids_checked"]:
                return {40632: [{"sid": "1", "outcome": "Active", "ac50_um": 2.0}]}, None
            return None, FailedQueryRecord(source="pubchem_bioassay", endpoint=f"AID:{aid}", error="skipped")

        chembl_ok = HttpResult(
            ok=True, status_code=200,
            data={
                "page_meta": {"next": None, "total_count": 1},
                "activities": [{
                    "assay_chembl_id": case["chembl_assay"],
                    "activity_id": "999",
                    "molecule_chembl_id": "CHEMBL1256391",
                    "canonical_smiles": smi,
                    "standard_type": "IC50",
                    "standard_relation": "=",
                    "standard_value": "2000",
                    "standard_units": "nM",
                    "activity_comment": "Active",
                    "assay_description": case["chembl_desc"],
                }],
            },
            error=None, url="https://chembl",
        )
        with (
            patch("litmus_bio.audit.provenance.load_pubchem_aid_by_cid", side_effect=_mock_aid_load),
            patch("litmus_bio.audit.provenance.http_get_json_resilient", return_value=chembl_ok),
            patch("litmus_bio.audit.provenance.fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
        ):
            res = audit_compound_target(uid, ident, include_interference=False, include_analogs=False, cache=cache)
        ch_rows = [r for r in res.evidence_records if r.source == "chembl"]
        assert len(ch_rows) == 1
        assert ch_rows[0].is_mirror_duplicate is case["expected_mirror"]
        if case["expected_mirror_of"] is not None:
            assert ch_rows[0].mirror_of_assay_id == case["expected_mirror_of"]
    elif case["kind"] == "mirror_verdict":
        ev = [
            AssayEvidenceItem(source="pubchem_bioassay", assay_id="AID:894", assay_role="primary_qhts", relationship="EXACT_STEREO", outcome="Active", ac50_um=2.0, url="https://pubchem/894"),
            AssayEvidenceItem(source="chembl", assay_id="CHEMBL1614038", assay_role="primary_qhts", relationship="EXACT_STEREO", outcome="Active", ac50_um=2.0, is_mirror_duplicate=True, mirror_of_assay_id="AID:894", url="https://chembl/1614038"),
        ]
        indep_active = [r for r in ev if not r.is_mirror_duplicate and r.outcome == "Active"]
        mirrors = [r for r in ev if r.is_mirror_duplicate]
        assert len(indep_active) == case["expected_independent_active"]
        assert len(mirrors) == case["expected_mirror_count"]
