"""Offline regression tests for BindingDB CXSMILES/row quarantine and RCSB InChI/partial PDB coverage."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from rdkit import Chem

from litmus_bio.audit import bindingdb as bdb
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.models import (
    BatchTriageResult,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.benchmark import leakage
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    evaluate_chemical_hygiene,
    sanitize_cxsmiles_display_tokens,
)
from litmus_bio.chem.identity import ChemicalIdentity

_RIBO_SMI = "CN(C)C(=O)c1cc2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n1C1CCCC1"
_ROSCO_SMI = "CC[C@H](CO)Nc1nc(NCc2ccccc2)c2ncn(C(C)C)c2n1"
_ASPIRIN_SMI = "CC(=O)Oc1ccccc1C(=O)O"
_PIRF_SMI = "Cc1ccc(=O)n(-c2ccccc2)c1"


def _make_ident(smiles: str, name: str = "test", *, chembl_id: str | None = None) -> ChemicalIdentity:
    part = classify_mixture_fragments(smiles)
    assert part.parent_canonical_smiles and part.parent_inchikey
    ik = part.parent_inchikey
    return ChemicalIdentity(
        query=f"smiles:{smiles}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name=name,
        raw_smiles=smiles,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=ik,
        inchikey_connectivity=ik.split("-")[0],
        inchikey_stereo_layer=ik.split("-")[1],
        chembl_id=chembl_id,
        hygiene=evaluate_chemical_hygiene(smiles),
    )


def _ik(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToInchiKey(mol).upper()


def test_sanitize_cxsmiles_strips_thb_tlb_and_preserves_stereo_groups() -> None:
    # Real BindingDB bridge-crossing CXSMILES from P24941, Q00534, and Q99720
    p24941 = "OCCCC1CCN(CC1)c1ccc(Nc2ncc3ccc(=O)n(C4CC5CCC4C5)c3n2)cc1 |THB:23:24:27.28:30|"
    q00534 = "C1CC2CC1CC2n1c2cnccc2c2cnc(Nc3ccc(cn3)N3CCNCC3)nc12 |THB:7:6:0.1:3|"
    q99720_rel = (
        "COc1ccc(CN2CC3CC[C@H](O)C2CN3CC=C)cc1 "
        "|r,TLB:13:12:16.15:8.7,6:7:16.15:10.11.12,THB:17:16:8.7:10.11.12|"
    )

    for raw in (p24941, q00534, q99720_rel):
        cleaned = sanitize_cxsmiles_display_tokens(raw)
        assert "THB:" not in cleaned and "TLB:" not in cleaned
        assert Chem.MolFromSmiles(cleaned) is not None

    # Relative stereo `|r|` MUST remain intact so it cannot match an absolute enantiomer as EXACT_STEREO
    rel_fc = classify_mixture_fragments(q99720_rel)
    assert "RELATIVE_STEREO_R" in rel_fc.enhanced_stereo_groups
    assert rel_fc.parent_inchikey is not None
    assert rel_fc.parent_inchikey.split("-")[1] == "UHFFFAOYSA"

    # Enhanced stereo `&1:1` and `o1:1` AFTER `THB:` MUST survive (strictCXSMILES=False would silently drop them!)
    and_after_thb = "C[C@H](O)c1ccccc1 |THB:0:1:2:3,6:7:8.9:10,&1:1|"
    cleaned_and = sanitize_cxsmiles_display_tokens(and_after_thb)
    assert cleaned_and == "C[C@H](O)c1ccccc1 |&1:1|"
    mol_and = Chem.MolFromSmiles(cleaned_and)
    assert mol_and is not None
    assert [g.GetGroupType() for g in mol_and.GetStereoGroups()] == [Chem.StereoGroupType.STEREO_AND]
    and_fc = classify_mixture_fragments(and_after_thb)
    assert "STEREO_AND" in and_fc.enhanced_stereo_groups

    or_after_thb = "C[C@H](O)c1ccccc1 |THB:0:1:2:3,o1:1|"
    cleaned_or = sanitize_cxsmiles_display_tokens(or_after_thb)
    assert cleaned_or == "C[C@H](O)c1ccccc1 |o1:1|"
    or_fc = classify_mixture_fragments(or_after_thb)
    assert "STEREO_OR" in or_fc.enhanced_stereo_groups

    # Atom-label `$...$` containing commas must not be corrupted
    with_label = "C[C@H](O)c1ccccc1 |THB:0:1:2:3,$a,b$,&1:1|"
    cleaned_lbl = sanitize_cxsmiles_display_tokens(with_label)
    assert "THB:" not in cleaned_lbl
    assert "$a,b$" in cleaned_lbl and "&1:1" in cleaned_lbl

    # Genuinely invalid SMILES remains unparseable
    bad = "not_a_smiles((( |THB:0:1:2:3|"
    assert sanitize_cxsmiles_display_tokens(bad) == bad


def test_bindingdb_relative_cxsmiles_does_not_promote_exact_stereo_active(tmp_path: Path) -> None:
    abs_smi = "COc1ccc(CN2CC3CC[C@H](O)C2CN3CC=C)cc1"
    rel_cx_smi = (
        "COc1ccc(CN2CC3CC[C@H](O)C2CN3CC=C)cc1 "
        "|r,TLB:13:12:16.15:8.7,6:7:16.15:10.11.12,THB:17:16:8.7:10.11.12|"
    )
    payload = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                {
                    "query": "Sigma non-opioid intracellular receptor 1",
                    "monomerid": "50257543",
                    "smile": rel_cx_smi,
                    "affinity_type": "Ki",
                    "affinity": "12",
                    "pmid": "19243173",
                    "doi": "10.1021/jm801522j",
                }
            ]
        }
    }

    def _serve(req: httpx.Request) -> httpx.Response:
        if "bindingdb.org" in str(req.url):
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    ident = _make_ident(abs_smi, "abs-sigma1")
    with (
        httpx.Client(transport=httpx.MockTransport(_serve)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("SIGMAR1", "SIGMAR1", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        res = prov.audit_compound_target(
            "Q99720",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "rel_cx.db"),
        )
    assert res.verdict == "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER"
    assert res.counts["stereoisomer_or_racemate_records"] == 1
    assert res.counts["active_records"] == 0
    assert res.biophysical_binding_confirmed is False


def test_bindingdb_quarantines_empty_smiles_row_caches_with_ttl_and_rejects_all_bad(tmp_path: Path) -> None:
    # Mixed payload mirroring Q99720 monomer 81783 (empty SMILES alongside valid CXSMILES row)
    mixed_payload = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                {
                    "query": "Sigma non-opioid intracellular receptor 1",
                    "monomerid": "81783",
                    "smile": "",
                    "affinity_type": "Ki",
                    "affinity": "8565",
                    "pmid": "20126400",
                    "doi": "10.7270/Q2ZG6XSW",
                },
                {
                    "query": "Sigma non-opioid intracellular receptor 1",
                    "monomerid": "587516",
                    "smile": "Oc1ccc2CC3NCCC4(CCCCC34)c2c1 |THB:17:16:15:7.9.8|",
                    "affinity_type": "Ki",
                    "affinity": "22",
                    "pmid": "",
                    "doi": "10.7270/Q2086945",
                },
            ]
        }
    }
    all_bad_payload = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                {"monomerid": "1", "smile": "", "affinity_type": "Ki", "affinity": "10"},
                {"monomerid": "2", "smile": "INVALID(((", "affinity_type": "Ki", "affinity": "20"},
            ]
        }
    }
    non_str_payload = {
        "getLigandsByUniprotsResponse": {
            "bdb.hit": 1,
            "affinities": [{"monomerid": "1", "smile": 12345, "affinity_type": "Ki", "affinity": "10"}],
        }
    }

    assert bdb._normalize_bindingdb_payload(all_bad_payload) is None
    assert bdb._normalize_bindingdb_payload(non_str_payload) is None

    calls = 0

    def _serve(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=mixed_payload)

    cache = LitmusCache(tmp_path / "bdb_mix.db")
    with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
        skipped1: list[dict[str, Any]] = []
        rows1, err1 = bdb.fetch_bindingdb_ligands_for_uniprot(
            "Q99720", client=client, cache=cache, skipped_out=skipped1
        )
        assert err1 is None and len(rows1) == 1 and rows1[0]["monomer_id"] == "587516"
        assert "THB:" not in rows1[0]["smiles"]
        assert len(skipped1) == 1 and skipped1[0]["monomer_id"] == "81783"
        assert skipped1[0]["reason"] == "missing_smiles"
        assert calls == 1

        # Fresh cache hit preserves skipped_rows without hitting network
        skipped2: list[dict[str, Any]] = []
        rows2, err2 = bdb.fetch_bindingdb_ligands_for_uniprot(
            "Q99720", client=client, cache=cache, skipped_out=skipped2
        )
        assert err2 is None and len(rows2) == 1 and len(skipped2) == 1
        assert calls == 1

        # Expired skipped_rows entry refetches automatically
        cached_raw = cache.get_json(bdb.BINDINGDB_CACHE_NAMESPACE, "bdb:Q99720:10000000")
        assert isinstance(cached_raw, dict) and "skipped_rows" in cached_raw
        cached_raw["cached_at_utc"] = (datetime.now(UTC) - timedelta(days=8)).isoformat()
        cache.set_json(bdb.BINDINGDB_CACHE_NAMESPACE, "bdb:Q99720:10000000", cached_raw)

        rows3, err3 = bdb.fetch_bindingdb_ligands_for_uniprot("Q99720", client=client, cache=cache)
        assert err3 is None and len(rows3) == 1
        assert calls == 2

    # End-to-end audit surfaces skipped_upstream_records and warning
    def _serve_audit(req: httpx.Request) -> httpx.Response:
        if "bindingdb.org" in str(req.url):
            return httpx.Response(200, json=mixed_payload)
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_serve_audit)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("SIGMAR1", "SIGMAR1", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        aud = prov.audit_compound_target(
            "Q99720",
            _make_ident(_PIRF_SMI, "pirfenidone"),
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "bdb_aud_mix.db"),
        )
    assert aud.coverage.complete is True
    assert len(aud.coverage.skipped_upstream_records) == 1
    assert any("1/2 rows parsed" in w for w in aud.coverage.warnings)


def test_bindingdb_outage_preserves_confirmed_active_and_conflict_but_fails_closed_otherwise(
    tmp_path: Path,
) -> None:
    def _chembl_act(aid: int, assay_id: str, val_nm: str, rel: str = "=", comment: str | None = None) -> dict[str, Any]:
        return {
            "activity_id": aid,
            "assay_chembl_id": assay_id,
            "assay_description": "Inhibition of human CDK6 biochemical assay",
            "assay_type": "B",
            "canonical_smiles": _RIBO_SMI,
            "molecule_chembl_id": "CHEMBL3545110",
            "standard_relation": rel,
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_value": val_nm,
            "activity_comment": comment,
            "target_chembl_id": "CHEMBL2508",
            "target_organism": "Homo sapiens",
        }

    def _run_case(mode: str) -> ProvenanceAuditResult:
        def _handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if "bindingdb.org" in u:
                return httpx.Response(503, text="down")
            if "/activity.json" in u:
                if mode == "confirmed_active":
                    acts = [_chembl_act(1, "CHEMBL1001", "10.0")]
                    return httpx.Response(200, json={"activities": acts, "page_meta": {"total_count": 1, "next": None}})
                if mode == "conflict":
                    acts = [
                        _chembl_act(1, "CHEMBL1001", "10.0"),
                        _chembl_act(2, "CHEMBL1002", "100000.0", rel=">", comment="Not Active"),
                    ]
                    return httpx.Response(200, json={"activities": acts, "page_meta": {"total_count": 2, "next": None}})
                if mode == "chembl_truncated":
                    acts = [_chembl_act(1, "CHEMBL1001", "10.0")]
                    return httpx.Response(200, json={"activities": acts, "page_meta": {"total_count": 2, "next": None}})
                return httpx.Response(200, json={"activities": [], "page_meta": {"total_count": 0, "next": None}})
            return httpx.Response(404)

        ident = _make_ident(_RIBO_SMI, "ribociclib", chembl_id="CHEMBL3545110")
        pdb_lig = [
            {
                "pdb_id": "5L2T",
                "ccd_id": "6ZV",
                "name": "Ribociclib",
                "smiles": _RIBO_SMI,
                "inchikey": _ik(_RIBO_SMI),
                "resolution": 2.3,
                "release_date": "2016-08-31",
            }
        ]
        with (
            httpx.Client(transport=httpx.MockTransport(_handler)) as client,
            patch("time.sleep"),
            patch.object(prov, "_resolve_target_metadata", return_value=("CDK6", "CDK6", ["CHEMBL2508"], [], 0, [], [])),
            patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=(pdb_lig if mode == "confirmed_active" else [], 1 if mode == "confirmed_active" else 0, [])),
            patch.object(prov, "verify_pdb_chain_contact", return_value=("DIRECT_CHAIN_CONTACT", 2.9, ["A"], True, None, None)),
            patch.object(prov, "CURATED_TARGET_AIDS", {}),
        ):
            return prov.audit_compound_target(
                "Q00534",
                ident,
                include_interference=False,
                include_analogs=False,
                include_bindingdb=True,
                client=client,
                cache=LitmusCache(tmp_path / f"case_{mode}.db"),
            )

    r_act = _run_case("confirmed_active")
    assert r_act.verdict == "CONFIRMED_ACTIVE"
    assert r_act.coverage.complete is False
    assert r_act.coverage.direct_evidence_complete is False
    assert r_act.functional_activity_confirmed is False
    assert r_act.biophysical_binding_confirmed is False
    assert r_act.structural_direct_contact_confirmed is True
    assert any(fq.source == "bindingdb" for fq in r_act.coverage.failed_queries)
    assert "Partial coverage warning" in r_act.verdict_rationale

    r_conf = _run_case("conflict")
    assert r_conf.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE"
    assert r_conf.coverage.complete is False
    assert "Partial coverage warning" in r_conf.verdict_rationale

    r_untested = _run_case("untested")
    assert r_untested.verdict == "INCOMPLETE_COVERAGE"
    assert r_untested.coverage.complete is False

    r_ch_fail = _run_case("chembl_truncated")
    assert r_ch_fail.verdict == "INCOMPLETE_COVERAGE"
    assert r_ch_fail.coverage.complete is False


def test_rcsb_inchi_recovers_stereo_discrepancies_without_overriding_connectivity_mismatch(
    tmp_path: Path,
) -> None:
    # Frozen real RCSB CDK2 descriptors where OpenEye SMILES drops stereo vs deposited InChI/InChIKey
    frozen_entries = [
        {
            "rcsb_id": "1G5S",
            "rcsb_accession_info": {"initial_release_date": "2001-11-02T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.2]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "I17", "name": "I17"},
                        "rcsb_chem_comp_descriptor": {
                            "SMILES_stereo": "c1ccc(cc1)CNc2c3c(nc(n2)NC4CCC(CC4)N)n(cn3)C5CCCC5",
                            "SMILES": "c1ccc(cc1)CNc2c3c(nc(n2)NC4CCC(CC4)N)n(cn3)C5CCCC5",
                            "InChI": "InChI=1S/C23H31N7/c24-17-10-12-18(13-11-17)27-23-28-21(25-14-16-6-2-1-3-7-16)20-22(29-23)30(15-26-20)19-8-4-5-9-19/h1-3,6-7,15,17-19H,4-5,8-14,24H2,(H2,25,27,28,29)/t17-,18-",
                            "InChIKey": "JTVILUUAQWQWBK-IYARVYRRSA-N",
                        },
                    }
                }
            ],
        },
        {
            "rcsb_id": "2BHH",
            "rcsb_accession_info": {"initial_release_date": "2005-03-09T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.1]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "RYU", "name": "RYU"},
                        "rcsb_chem_comp_descriptor": {
                            "SMILES_stereo": "C[C@@]1(c2ccccc2NC1=C3c4cc(ccc4NC3=O)S(=O)(=O)N5CCC(CC5)O)O",
                            "SMILES": "CC1(c2ccccc2NC1=C3c4cc(ccc4NC3=O)S(=O)(=O)N5CCC(CC5)O)O",
                            "InChI": "InChI=1S/C22H23N3O5S/c1-22(28)16-4-2-3-5-18(16)23-20(22)19-15-12-14(6-7-17(15)24-21(19)27)31(29,30)25-10-8-13(26)9-11-25/h2-7,12-13,23,26,28H,8-11H2,1H3,(H,24,27)/b20-19-/t22-/m0/s1",
                            "InChIKey": "AYOAIABDFUJDKQ-SQJPUDIVSA-N",
                        },
                    }
                }
            ],
        },
        {
            "rcsb_id": "5IEX",
            "rcsb_accession_info": {"initial_release_date": "2016-04-27T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.0]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "6AF", "name": "6AF"},
                        "rcsb_chem_comp_descriptor": {
                            "SMILES_stereo": "C[C@H]([C@@H](C)Oc1c(cnc(n1)Nc2ccc(cc2)S(=N)(=O)C3CC3)Br)O",
                            "SMILES": "CC(C(C)Oc1c(cnc(n1)Nc2ccc(cc2)S(=N)(=O)C3CC3)Br)O",
                            "InChI": "InChI=1S/C17H21BrN4O3S/c1-10(23)11(2)25-16-15(18)9-20-17(22-16)21-12-3-5-13(6-4-12)26(19,24)14-7-8-14/h3-6,9-11,14,19,23H,7-8H2,1-2H3,(H,20,21,22)/t10-,11-,26+/m1/s1",
                            "InChIKey": "FTQAAMOHZPWVFX-KDHKCVMQSA-N",
                        },
                    }
                }
            ],
        },
    ]

    def _serve_stereo(req: httpx.Request) -> httpx.Response:
        if "search.rcsb.org" in str(req.url):
            return httpx.Response(
                200,
                json={"total_count": 3, "result_set": [{"identifier": e["rcsb_id"]} for e in frozen_entries]},
            )
        return httpx.Response(200, json={"data": {"entries": frozen_entries}})

    with httpx.Client(transport=httpx.MockTransport(_serve_stereo)) as cl:
        rep = leakage.audit_training_leakage(
            "P24941", [_PIRF_SMI], model_preset="boltz2", include_homologs=False, client=cl, cache=LitmusCache(tmp_path / "st.db")
        )
    assert rep.coverage.complete is True
    assert rep.coverage.failed_queries == []
    assert rep.coverage.skipped_corrupted_pdb_ligands == []
    assert rep.items[0].leakage_class == "NOVEL_SCAFFOLD"

    # True connectivity mismatch (ethanol SMILES vs propane InChI/InChIKey) must NOT be overridden
    conn_bad_entry = {
        "rcsb_id": "9BAD",
        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
        "rcsb_entry_info": {"resolution_combined": [2.0]},
        "nonpolymer_entities": [
            {
                "nonpolymer_comp": {
                    "chem_comp": {"id": "BAD", "name": "BAD"},
                    "rcsb_chem_comp_descriptor": {
                        "SMILES_stereo": "CCO",
                        "SMILES": "CCO",
                        "InChI": "InChI=1S/C3H8/c1-3-2/h3H2,1-2H3",
                        "InChIKey": _ik("CCC"),
                    },
                }
            }
        ],
    }

    def _serve_conn_bad(req: httpx.Request) -> httpx.Response:
        if "search.rcsb.org" in str(req.url):
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "9BAD"}]})
        return httpx.Response(200, json={"data": {"entries": [conn_bad_entry]}})

    with httpx.Client(transport=httpx.MockTransport(_serve_conn_bad)) as cl:
        rep_bad = leakage.audit_training_leakage(
            "P24941", [_PIRF_SMI], model_preset="boltz2", include_homologs=False, client=cl, cache=LitmusCache(tmp_path / "cb.db")
        )
    assert rep_bad.coverage.complete is False
    assert any(fq.error == "deposited_inchikey_vs_smiles_mismatch" for fq in rep_bad.coverage.failed_queries)
    # Zero valid reference ligands -> still fail closed
    assert rep_bad.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"

    # Unparseable SMILES must NOT be silently rescued by InChI
    inv_smi_entry = json.loads(json.dumps(conn_bad_entry))
    inv_smi_entry["nonpolymer_entities"][0]["nonpolymer_comp"]["rcsb_chem_comp_descriptor"] = {
        "SMILES_stereo": "INVALID[[",
        "SMILES": "INVALID[[",
        "InChI": "InChI=1S/C3H8/c1-3-2/h3H2,1-2H3",
        "InChIKey": _ik("CCC"),
    }

    def _serve_inv_smi(req: httpx.Request) -> httpx.Response:
        if "search.rcsb.org" in str(req.url):
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "9BAD"}]})
        return httpx.Response(200, json={"data": {"entries": [inv_smi_entry]}})

    with httpx.Client(transport=httpx.MockTransport(_serve_inv_smi)) as cl:
        rep_inv = leakage.audit_training_leakage(
            "P24941", [_PIRF_SMI], model_preset="boltz2", include_homologs=False, client=cl, cache=LitmusCache(tmp_path / "is.db")
        )
    assert rep_inv.coverage.complete is False
    assert rep_inv.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"


def test_partial_pdb_corrupted_entries_classify_noncolliding_and_quarantine_colliding(
    tmp_path: Path,
) -> None:
    ct6_smi = "c1cc(cc(c1)Br)c2cc(n3c(n2)ccn3)NCc4ccncc4"
    ct6_dep_ik = "WSIQKQLAGWVKSL-UHFFFAOYSA-O"
    nh2_smi = "[NH2]"
    nh2_dep_ik = "QGZKDVFQNNGYKY-UHFFFAOYSA-N"
    entries = [
        {
            "rcsb_id": "2A4L",
            "rcsb_accession_info": {"initial_release_date": "2005-08-30T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.0]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "RRC", "name": "Roscovitine"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": _ROSCO_SMI, "InChIKey": _ik(_ROSCO_SMI)},
                    }
                }
            ],
        },
        {
            "rcsb_id": "2C68",
            "rcsb_accession_info": {"initial_release_date": "2005-12-07T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.0]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "CT6", "name": "CT6"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": ct6_smi, "InChIKey": ct6_dep_ik},
                    }
                }
            ],
        },
        {
            "rcsb_id": "7UXI",
            "rcsb_accession_info": {"initial_release_date": "2022-12-28T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [2.0]},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "NH2", "name": "NH2"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": nh2_smi, "InChIKey": nh2_dep_ik},
                    }
                }
            ],
        },
    ]

    def _serve(req: httpx.Request) -> httpx.Response:
        if "search.rcsb.org" in str(req.url):
            return httpx.Response(200, json={"total_count": 3, "result_set": [{"identifier": e["rcsb_id"]} for e in entries]})
        return httpx.Response(200, json={"data": {"entries": entries}})

    cache = LitmusCache(tmp_path / "partial_pdb.db")
    queries = [
        {"smiles": _ROSCO_SMI, "label": 1, "model_score": 0.92},
        {"smiles": _ASPIRIN_SMI, "label": 0, "model_score": 0.15},
        {"smiles": _PIRF_SMI, "label": 0, "model_score": 0.21},
        {"smiles": ct6_smi, "label": 1, "model_score": 0.85},  # collides with corrupted 2C68:CT6
    ]
    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        rep = leakage.audit_training_leakage(
            "P24941", queries, model_preset="boltz2", include_homologs=False, n_boot=50, client=cl, cache=cache
        )
    assert rep.coverage.complete is False
    assert rep.coverage.direct_evidence_complete is False
    assert len(rep.coverage.skipped_corrupted_pdb_ligands) == 2
    assert {(r["pdb_id"], r["comp_id"]) for r in rep.coverage.skipped_corrupted_pdb_ligands} == {
        ("2C68", "CT6"),
        ("7UXI", "NH2"),
    }
    assert any("Partial PDB coverage: 1/3 valid" in w for w in rep.coverage.warnings)
    assert rep.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[1].leakage_class == "NOVEL_SCAFFOLD"
    assert rep.items[2].leakage_class == "NOVEL_SCAFFOLD"
    assert rep.items[3].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
    assert rep.stratified_roc_auc is not None
    assert rep.stratified_roc_auc["novel_scaffold"]["count"] == 2
    assert cache.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P24941:2023-06-01") is None
    assert cache.get_json("rcsb_cocrystals_v6", "P24941:all") is None

    # audit_compound_target: non-colliding compound keeps clean verdict + warning; colliding stays INCOMPLETE_COVERAGE
    corrupted_batch = {
        "pdb_cocrystals": (
            [
                {
                    "pdb_id": "2C68",
                    "ccd_id": "CT6",
                    "name": "CT6",
                    "smiles": ct6_smi,
                    "inchikey": ct6_dep_ik,
                    "resolution": 2.0,
                    "release_date": "2005-12-07",
                    "disagreement_reason": "deposited_inchikey_vs_smiles_mismatch",
                    "unresolved_reason": "deposited_inchikey_vs_smiles_mismatch",
                }
            ],
            1,
            [],
        )
    }

    def _empty_net(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(_empty_net)) as cl,
        patch.object(prov, "_resolve_target_metadata", return_value=("CDK2", "CDK2", [], [], 0, [], [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        non_col = prov.audit_compound_target(
            "P24941",
            _make_ident(_PIRF_SMI, "pirfenidone"),
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=cache,
            _batch_ctx=corrupted_batch,
        )
        col = prov.audit_compound_target(
            "P24941",
            _make_ident(ct6_smi, "ct6"),
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=cache,
            _batch_ctx=corrupted_batch,
        )

    assert non_col.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"
    assert non_col.coverage.complete is False
    assert non_col.coverage.direct_evidence_complete is False
    assert len(non_col.coverage.skipped_corrupted_pdb_ligands) == 1
    assert any("legacy corrupted PDB" in w for w in non_col.coverage.warnings)
    assert "Partial coverage warning" in non_col.verdict_rationale

    assert col.verdict == "INCOMPLETE_COVERAGE"
    assert col.coverage.complete is False

    # HTML evidence drawer must render coverage warnings cleanly and escaped
    html_out = render_triage_html_report(
        BatchTriageResult(
            uniprot_id="P24941",
            target_name="CDK2",
            total=1,
            items=[
                TriageItemResult(
                    row_index=0,
                    input_query=_PIRF_SMI,
                    display_name="pirfenidone",
                    verdict=non_col.verdict,
                    verdict_rationale=non_col.verdict_rationale,
                    coverage_complete=False,
                    direct_evidence_complete=False,
                    audit=non_col,
                )
            ],
        )
    )
    assert "Coverage warning:" in html_out
    assert "2C68:CT6" in html_out


def test_partial_pdb_hard_failure_still_blocks_classification(tmp_path: Path) -> None:
    def _missing_date_fetcher(uid: str, cutoff_date: str, cache: LitmusCache) -> dict[str, Any]:
        return {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 2,
            "pre_cutoff_ligands": [
                {"pdb_id": "2A4L", "comp_id": "RRC", "smiles": _ROSCO_SMI, "inchikey": _ik(_ROSCO_SMI), "release_date": "2005-08-30"}
            ],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [
                {"pdb_id": "2C68", "comp_id": "CT6", "inchikey": "WSIQKQLAGWVKSL-UHFFFAOYSA-O", "release_date": "2005-12-07", "reason": "deposited_inchikey_vs_smiles_mismatch"}
            ],
            "errors": [{"source": "rcsb_graphql", "endpoint": f"{uid}:9NOD", "error": "missing_initial_release_date"}],
        }

    rep = leakage.audit_training_leakage(
        "P24941",
        [_PIRF_SMI],
        model_preset="boltz2",
        include_homologs=False,
        cache=LitmusCache(tmp_path / "hard.db"),
        same_target_fetcher=_missing_date_fetcher,
    )
    assert rep.coverage.complete is False
    assert rep.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"


@pytest.mark.parametrize(
    "bad_inchi_type",
    [12345, ["InChI=1S/CH4/h1H4"], {"v": "x"}],
)
def test_rcsb_malformed_inchi_type_fails_closed(tmp_path: Path, bad_inchi_type: Any) -> None:
    ent = {
        "rcsb_id": "1BAD",
        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
        "rcsb_entry_info": {"resolution_combined": [2.0]},
        "nonpolymer_entities": [
            {
                "nonpolymer_comp": {
                    "chem_comp": {"id": "BAD", "name": "BAD"},
                    "rcsb_chem_comp_descriptor": {
                        "SMILES_stereo": _PIRF_SMI,
                        "InChI": bad_inchi_type,
                        "InChIKey": _ik(_PIRF_SMI),
                    },
                }
            }
        ],
    }

    def _serve(req: httpx.Request) -> httpx.Response:
        if "search.rcsb.org" in str(req.url):
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1BAD"}]})
        return httpx.Response(200, json={"data": {"entries": [ent]}})

    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        rep = leakage.audit_training_leakage(
            "P24941", [_PIRF_SMI], model_preset="boltz2", include_homologs=False, client=cl, cache=LitmusCache(tmp_path / f"mi_{type(bad_inchi_type).__name__}.db")
        )
    assert rep.coverage.complete is False
    assert rep.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
