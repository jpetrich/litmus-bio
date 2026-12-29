"""Comprehensive offline hardening tests for literature notices, citations, PubPeer, and patents."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import typer

from litmus_bio.audit import literature, patents
from litmus_bio.audit.models import AssayEvidenceItem, PdbCoCrystalHit
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    CHEMBL_MOL_CACHE_NAMESPACE,
    PUBCHEM_PROP_CID_CACHE_NAMESPACE,
    PUBCHEM_PROP_IK_CACHE_NAMESPACE,
    PUBCHEM_PROP_NAME_CACHE_NAMESPACE,
)

SAMPLE_DOI = "10.1000/hardening.paper.1"
OTHER_DOI = "10.1000/hardening.paper.2"
NOTICE_DOI = "10.1000/hardening.notice.1"
SAMPLE_PMID = "33445566"
OTHER_PMID = "77889900"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
ASPIRIN_IK = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"


def _enable_pubpeer(monkeypatch: pytest.MonkeyPatch, *, devkey: str = "test-devkey") -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", devkey)


def _cr_work(doi: str, **extra: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"DOI": doi, "title": ["Synthetic Work"]}
    msg.update(extra)
    return {"status": "ok", "message-type": "work", "message": msg}


def _run_patent_mock(
    tmp_path: Path,
    docs: list[dict[str, Any]],
    xref_pids: list[str] | None = None,
    *,
    smiles: str = ASPIRIN_SMILES,
    inchikey: str = ASPIRIN_IK,
) -> patents.PatentPriorArtReport:
    xref_list = list(xref_pids or [])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200,
                json=[{"chemical_id": 123, "smiles": smiles, "inchikey": inchikey}],
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(200, json={"numFound": len(docs), "docs": docs})
        if "/xrefs/PatentID/" in path:
            if xref_list:
                return httpx.Response(
                    200,
                    json={"InformationList": {"Information": [{"CID": 1, "PatentID": xref_list}]}},
                )
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No records found"}},
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    cache = LitmusCache(tmp_path / "patent.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return patents.check_patent_prior_art(
            smiles, include_analogs=False, client=client, cache=cache
        )


# ===========================================================================
# Part 1: Normalizers, ICLAC Cache Key, and Refresh Forwarding
# ===========================================================================


def test_normalizers_reject_unicode_digits_truncated_bindingdb_and_control_chars() -> None:
    assert literature.normalize_pmid("²") is None
    assert literature.normalize_pmid("١٢٣") is None
    assert literature.normalize_pmid("0") is None
    assert literature.normalize_pmid(0) is None
    assert literature.normalize_pmid(True) is None
    assert literature.normalize_pmid(12.5) is None  # type: ignore[arg-type]
    assert literature.normalize_pmid("PMID: https://pubmed.ncbi.nlm.nih.gov/12345/") == "12345"

    assert literature.is_bindingdb_dataset_doi("10.7270/") is False
    assert literature.is_bindingdb_dataset_doi("US_PATENT_BDB:10.7270/") is False
    assert literature.is_bindingdb_dataset_doi("10.7270/Q29P30305") is True
    assert literature.is_bindingdb_dataset_doi("DOI: https://doi.org/10.7270/Q29P30305") is True
    assert literature.is_bindingdb_dataset_doi("US_PATENT_BDB:10.7270/Q29P30305") is True
    assert literature.is_bindingdb_dataset_doi(123) is False  # type: ignore[arg-type]

    assert literature.normalize_doi("10.1000/abc\ndef") is None
    assert literature.normalize_doi("10.1000/abc\x00def") is None
    assert literature.normalize_doi(123) is None  # type: ignore[arg-type]
    assert literature.normalize_doi("DOI: https://doi.org/10.1000/ABC.") == "10.1000/abc"


def test_iclac_cache_reloads_on_same_mtime_different_size_and_minimal_entries(
    tmp_path: Path,
) -> None:
    reg_file = tmp_path / "custom_iclac.json"
    first_payload = {
        "register_version": "custom-1",
        "entries": [
            {
                "cellosaurus_id": "CVCL_9991",
                "canonical_name": "AlphaFake",
                "synonyms": "not-a-list-string",
                "cell_chembl_ids": "CHEMBL1",
            }
        ],
    }
    reg_file.write_text(json.dumps(first_payload), encoding="utf-8")
    st1 = reg_file.stat()
    reg1 = literature.load_iclac_register(reg_file)
    flags1 = literature.match_cell_line_against_iclac(cell_name="AlphaFake", register=reg1)
    assert len(flags1) == 1
    assert flags1[0].contamination_note == "Listed in cell-line register."
    assert literature.match_cell_line_against_iclac(cell_name="BetaFakeCellLine", register=reg1) == []

    second_payload = {
        "register_version": "custom-2",
        "entries": [
            {
                "cellosaurus_id": "CVCL_9992",
                "canonical_name": "BetaFakeCellLine",
                "synonyms": ["BetaAlias"],
                "contamination_note": "Contaminated with HeLa.",
            }
        ],
    }
    reg_file.write_text(json.dumps(second_payload), encoding="utf-8")
    os.utime(reg_file, ns=(st1.st_atime_ns, st1.st_mtime_ns))
    assert reg_file.stat().st_mtime_ns == st1.st_mtime_ns
    assert reg_file.stat().st_size != st1.st_size

    reg2 = literature.load_iclac_register(reg_file)
    assert reg2["register_version"] == "custom-2"
    flags2 = literature.match_cell_line_against_iclac(cell_name="BetaFakeCellLine", register=reg2)
    assert len(flags2) == 1
    assert flags2[0].canonical_name == "BetaFakeCellLine"


def test_refresh_forwards_through_target_metadata_and_bindingdb_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litmus_bio.audit.bindingdb import BINDINGDB_CACHE_NAMESPACE

    _enable_pubpeer(monkeypatch)
    uid = "P12345"
    cache = LitmusCache(tmp_path / "refresh.db")

    # Seed stale target metadata and stale BindingDB rows.
    cache.set_json(
        "target_meta_v7",
        f"{uid}:homo sapiens",
        {
            "target_name": "StaleTarget",
            "gene_symbol": "STALE",
            "chembl_targets": [],
            "dynamic_pubchem_aids": [],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )
    cache.set_json(
        BINDINGDB_CACHE_NAMESPACE,
        f"bdb:{uid}:10000000",
        {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
    )

    hits: dict[str, int] = {"uniprot": 0, "chembl_target": 0, "bindingdb": 0, "crossref": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if f"rest.uniprot.org/uniprotkb/{uid}.json" in url:
            hits["uniprot"] += 1
            return httpx.Response(
                200,
                json={
                    "primaryAccession": uid,
                    "proteinDescription": {
                        "recommendedName": {"fullName": {"value": "FreshTarget"}}
                    },
                    "genes": [{"geneName": {"value": "FRESH"}}],
                    "uniProtKBCrossReferences": [],
                },
            )
        if "chembl/api/data/target.json" in url:
            hits["chembl_target"] += 1
            return httpx.Response(
                200,
                json={"targets": [], "page_meta": {"total_count": 0, "next": None}},
            )
        if "pubchem.ncbi.nlm.nih.gov/rest/pug/assay/target/" in url:
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.NotFound", "Message": "None"}},
            )
        if "eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi" in url:
            return httpx.Response(
                200,
                json={"esearchresult": {"count": "0", "idlist": []}},
            )
        if "bindingdb.org/rest/getLigandsByUniprots" in url:
            hits["bindingdb"] += 1
            return httpx.Response(
                200,
                json={
                    "getLindsByUniprotsResponse": {
                        "affinities": [
                            {
                                "monomerid": 1,
                                "smile": ASPIRIN_SMILES,
                                "affinity_type": "IC50",
                                "affinity": "10",
                                "doi": SAMPLE_DOI,
                            }
                        ]
                    }
                },
            )
        if url == literature.RCSB_SEARCH_URL:
            return httpx.Response(204)
        if "api.crossref.org/works/" in url:
            hits["crossref"] += 1
            return httpx.Response(
                200,
                json=_cr_work(
                    SAMPLE_DOI,
                    **{"updated-by": [{"type": "retraction", "DOI": NOTICE_DOI}]},
                ),
            )
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(f"Unexpected URL: {url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_cached = literature.audit_literature(
            uniprot_id=uid, cache=cache, client=client, refresh=False
        )
        assert rep_cached.coverage.complete is True
        assert rep_cached.total_unique_papers == 0
        assert hits["uniprot"] == 0 and hits["chembl_target"] == 0 and hits["bindingdb"] == 0

        rep_refreshed = literature.audit_literature(
            uniprot_id=uid, cache=cache, client=client, refresh=True
        )
        assert rep_refreshed.coverage.complete is True
        assert rep_refreshed.retracted_count == 1
        assert hits["uniprot"] == 1
        assert hits["chembl_target"] == 1
        assert hits["bindingdb"] == 1
        assert hits["crossref"] == 1

        # Fresh values must have been written through to the backing cache.
        rep_after = literature.audit_literature(
            uniprot_id=uid, cache=cache, client=client, refresh=False
        )
        assert rep_after.retracted_count == 1
        assert hits["uniprot"] == 1
        assert hits["chembl_target"] == 1
        assert hits["bindingdb"] == 1


# ===========================================================================
# Part 2: RCSB, ChEMBL, PubChem AID, and Europe PMC Citations
# ===========================================================================


def test_rcsb_legacy_v1_upgrade_recovers_retraction_and_empty_ttl_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    cache = LitmusCache(tmp_path / "rcsb_upg.db")
    # Seed legacy v1 empty citation record.
    cache.set_json(
        "lit_rcsb_citation_v1",
        "1AAA",
        {"pdb_id": "1AAA", "doi": None, "pmid": None, "title": None, "journal": None, "year": None},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == literature.RCSB_GRAPHQL_URL:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1AAA",
                                "rcsb_primary_citation": {
                                    "pdbx_database_id_DOI": SAMPLE_DOI,
                                    "year": 2022,
                                },
                            }
                        ]
                    }
                },
            )
        if "api.crossref.org/works/" in url:
            return httpx.Response(
                200,
                json=_cr_work(
                    SAMPLE_DOI,
                    **{"updated-by": [{"type": "retraction", "DOI": NOTICE_DOI}]},
                ),
            )
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(url)

    pdb_hit = PdbCoCrystalHit(
        pdb_id="1AAA",
        ligand_comp_id="LIG",
        relationship="EXACT_STEREO",
        resolution_angstrom=2.0,
        url="https://www.rcsb.org/structure/1AAA",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(pdb_hits=[pdb_hit], cache=cache, client=client)
    assert rep.coverage.complete is True
    assert rep.retracted_count == 1

    # Expired empty citation in v2 (> 7d) must re-fetch and recover.
    expired_ts = (datetime.now(UTC) - timedelta(days=8)).isoformat()
    cache.set_json(
        literature.RCSB_CITATION_CACHE_NAMESPACE,
        "1BBB",
        {
            "pdb_id": "1BBB",
            "doi": None,
            "pmid": None,
            "title": None,
            "journal": None,
            "year": None,
            "citation_present": False,
            "cached_at_utc": expired_ts,
        },
    )
    gql_calls = 0

    def handler_ttl(request: httpx.Request) -> httpx.Response:
        nonlocal gql_calls
        gql_calls += 1
        return httpx.Response(
            200,
            json={
                "data": {
                    "entries": [
                        {
                            "rcsb_id": "1BBB",
                            "rcsb_primary_citation": {"pdbx_database_id_DOI": OTHER_DOI},
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler_ttl)) as client:
        out, errs = literature.resolve_pdb_primary_citations(
            ["1BBB"], client=client, cache=cache
        )
    assert errs == []
    assert gql_calls == 1
    assert out["1BBB"]["doi"] == OTHER_DOI
    assert out["1BBB"]["citation_present"] is True


@pytest.mark.parametrize(
    ("bad_field", "bad_value"),
    [
        ("pdbx_database_id_DOI", "10.9999/"),
        ("pdbx_database_id_DOI", "10.7270/"),
        ("pdbx_database_id_DOI", 123),
        ("pdbx_database_id_DOI", True),
        ("pdbx_database_id_PubMed", "abc"),
        ("pdbx_database_id_PubMed", "0"),
        ("pdbx_database_id_PubMed", 0),
        ("pdbx_database_id_PubMed", True),
        ("pdbx_database_id_PubMed", 12.5),
    ],
)
def test_rcsb_malformed_citation_fails_closed_without_caching_and_recovers(
    tmp_path: Path, bad_field: str, bad_value: Any
) -> None:
    cache = LitmusCache(tmp_path / "rcsb_bad.db")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        cit = (
            {bad_field: bad_value}
            if calls == 1
            else {"pdbx_database_id_DOI": SAMPLE_DOI, "pdbx_database_id_PubMed": 123456}
        )
        return httpx.Response(
            200,
            json={"data": {"entries": [{"rcsb_id": "2ABC", "rcsb_primary_citation": cit}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out1, errs1 = literature.resolve_pdb_primary_citations(["2ABC"], client=client, cache=cache)
        assert out1 == {}
        assert len(errs1) == 1
        assert cache.get_json(literature.RCSB_CITATION_CACHE_NAMESPACE, "2ABC") is None

        out2, errs2 = literature.resolve_pdb_primary_citations(["2ABC"], client=client, cache=cache)
        assert errs2 == []
        assert out2["2ABC"]["doi"] == SAMPLE_DOI
        assert out2["2ABC"]["pmid"] == "123456"


def test_rcsb_whitespace_absent_duplicate_chunk_and_corrupt_cache_handling(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "rcsb_edge.db")
    # Corrupt cached entry is ignored (cache miss, no crash).
    cache.set_json(
        literature.RCSB_CITATION_CACHE_NAMESPACE,
        "3AAA",
        {"pdb_id": "3AAA", "doi": "10.9999/", "citation_present": "yes"},
    )
    mode = "whitespace"

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "whitespace":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "3AAA",
                                "rcsb_primary_citation": {
                                    "pdbx_database_id_DOI": "   ",
                                    "pdbx_database_id_PubMed": "",
                                    "year": True,
                                },
                            }
                        ]
                    }
                },
            )
        if mode == "duplicate":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {"rcsb_id": "3BBB", "rcsb_primary_citation": {"pdbx_database_id_DOI": SAMPLE_DOI}},
                            {"rcsb_id": "3BBB", "rcsb_primary_citation": {"pdbx_database_id_DOI": OTHER_DOI}},
                        ]
                    }
                },
            )
        if mode == "bad_errors":
            return httpx.Response(200, json={"errors": ["string error"]})
        return httpx.Response(200, json={"data": "not-a-dict"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        out_ws, errs_ws = literature.resolve_pdb_primary_citations(["3AAA"], client=client, cache=cache)
        assert errs_ws == []
        assert out_ws["3AAA"]["doi"] is None
        assert out_ws["3AAA"]["year"] is None
        assert out_ws["3AAA"]["citation_present"] is False

        mode = "duplicate"
        out_dup, errs_dup = literature.resolve_pdb_primary_citations(["3BBB"], client=client, cache=cache)
        assert out_dup == {}
        assert any(e.error == "duplicate_rcsb_graphql_entry" for e in errs_dup)
        assert cache.get_json(literature.RCSB_CITATION_CACHE_NAMESPACE, "3BBB") is None

        mode = "bad_errors"
        _, errs_str = literature.resolve_pdb_primary_citations(["3CCC"], client=client, cache=cache)
        assert any("graphql_error:" in e.error for e in errs_str)

        mode = "bad_data"
        _, errs_data = literature.resolve_pdb_primary_citations(["3DDD"], client=client, cache=cache)
        assert any(e.error == "unexpected_rcsb_graphql_schema" for e in errs_data)


def test_chembl_document_and_assay_malformed_fields_and_ttl(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "chembl.db")
    doc_payloads: dict[str, dict[str, Any]] = {
        "CHEMBL10": {"document_chembl_id": "CHEMBL10", "doi": "10.9999/"},
        "CHEMBL11": {"document_chembl_id": "CHEMBL11", "doi": "10.7270/"},
        "CHEMBL12": {"document_chembl_id": "CHEMBL12", "doi": "10.7270/Q29P30305", "pubmed_id": None},
        "CHEMBL13": {"document_chembl_id": "CHEMBL13", "pubmed_id": "bad_pmid"},
        "CHEMBL14": {"document_chembl_id": "CHEMBL14", "doi": SAMPLE_DOI, "year": True},
    }
    assay_payloads: dict[str, dict[str, Any]] = {
        "CHEMBL20": {"assay_chembl_id": "CHEMBL20", "document_chembl_id": "NOT_A_CHEMBL_ID"},
        "CHEMBL21": {"assay_chembl_id": "CHEMBL21", "document_chembl_id": None},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for did, body in doc_payloads.items():
            if path.endswith(f"/document/{did}.json"):
                return httpx.Response(200, json=body)
        for aid, body in assay_payloads.items():
            if path.endswith(f"/assay/{aid}.json"):
                return httpx.Response(200, json=body)
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        d10, e10 = literature.resolve_chembl_document("CHEMBL10", client=client, cache=cache)
        assert d10 is None and e10 is not None and e10.error == "malformed_chembl_document_doi"
        assert cache.get_json(literature.CHEMBL_DOC_CACHE_NAMESPACE, "CHEMBL10") is None

        d11, e11 = literature.resolve_chembl_document("CHEMBL11", client=client, cache=cache)
        assert d11 is None and e11 is not None and e11.error == "malformed_chembl_document_doi"

        d12, e12 = literature.resolve_chembl_document("CHEMBL12", client=client, cache=cache)
        assert e12 is None and d12 is not None and d12["doi"] is None and d12["citation_present"] is False

        d13, e13 = literature.resolve_chembl_document("CHEMBL13", client=client, cache=cache)
        assert d13 is None and e13 is not None and e13.error == "malformed_chembl_document_pmid"

        d14, e14 = literature.resolve_chembl_document("CHEMBL14", client=client, cache=cache)
        assert e14 is None and d14 is not None and d14["doi"] == SAMPLE_DOI and d14["year"] is None

        # Invalid assay ID now fails closed instead of silently returning (None, None).
        a_bad, e_bad = literature.resolve_chembl_assay_metadata("INVALID", client=client, cache=cache)
        assert a_bad is None and e_bad is not None and e_bad.error == "invalid_chembl_assay_id"

        a20, e20 = literature.resolve_chembl_assay_metadata("CHEMBL20", client=client, cache=cache)
        assert a20 is None and e20 is not None and e20.error == "malformed_chembl_assay_document_id"
        assert cache.get_json(literature.CHEMBL_ASSAY_CACHE_NAMESPACE, "CHEMBL20") is None

        a21, e21 = literature.resolve_chembl_assay_metadata("CHEMBL21", client=client, cache=cache)
        assert e21 is None and a21 is not None and a21["document_present"] is False


def test_pubchem_aid_citations_validation_and_descr_fastpath_guard(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "pubchem_aid.db")

    # Seed empty and malformed pubchem_aid_descr_v2 records — NEITHER may short-circuit HTTP!
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:501",
        {"aid": {"id": 501}, "name": "Empty descr", "xref": []},
    )
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:502",
        {"aid": {"id": 502}, "name": "Bad descr", "xref": {"not": "a list"}},
    )
    # Valid positive pubchem_aid_descr_v2 fast-paths cleanly without HTTP.
    cache.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:503",
        {"aid": {"id": 503}, "name": "Good descr", "xref": [{"pmid": SAMPLE_PMID}]},
    )

    http_aids: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/aid/501/" in url:
            http_aids.append(501)
            return httpx.Response(
                200,
                json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 501}, "xref": [{"doi": SAMPLE_DOI}]}}}]},
            )
        if "/aid/502/" in url:
            http_aids.append(502)
            return httpx.Response(
                200,
                json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 502}, "xref": [{"doi": "10.9999/"}]}}}]},
            )
        if "/aid/504/" in url:
            return httpx.Response(
                200,
                json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 504}, "xref": ["not-dict"]}}}]},
            )
        if "/aid/505/" in url:
            return httpx.Response(
                200,
                json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 505}, "xref": [{"xref": "bad"}]}}}]},
            )
        if "/aid/506/" in url:
            return httpx.Response(
                200,
                json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 506}}}}, {"assay": {"descr": {"aid": {"id": 507}}}}]},
            )
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for bad_aid in (0, -5, True):
            res_bad, err_bad = literature.resolve_pubchem_aid_citations(
                bad_aid, client=client, cache=cache
            )
            assert res_bad is None and err_bad is not None and err_bad.error == "invalid_pubchem_aid"

        r503, e503 = literature.resolve_pubchem_aid_citations(503, client=client, cache=cache)
        assert e503 is None and r503 is not None and r503["pmids"] == [SAMPLE_PMID]
        assert http_aids == []

        r501, e501 = literature.resolve_pubchem_aid_citations(501, client=client, cache=cache)
        assert e501 is None and r501 is not None and r501["dois"] == [SAMPLE_DOI]
        assert 501 in http_aids

        r502, e502 = literature.resolve_pubchem_aid_citations(502, client=client, cache=cache)
        assert r502 is None and e502 is not None and e502.error == "malformed_pubchem_xref_doi"
        assert cache.get_json(literature.PUBCHEM_AID_XREF_CACHE_NAMESPACE, "aid:502") is None

        r504, e504 = literature.resolve_pubchem_aid_citations(504, client=client, cache=cache)
        assert r504 is None and e504 is not None and e504.error == "malformed_pubchem_aid_xref_entry"

        r505, e505 = literature.resolve_pubchem_aid_citations(505, client=client, cache=cache)
        assert r505 is None and e505 is not None and e505.error == "malformed_pubchem_aid_xref_inner"

        r506, e506 = literature.resolve_pubchem_aid_citations(506, client=client, cache=cache)
        assert r506 is None and e506 is not None and e506.error == "unexpected_pubchem_description_schema"


def test_discover_target_references_rejects_malformed_assay_doc_id_and_rcsb_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    monkeypatch.setattr(
        literature,
        "_resolve_target_metadata",
        lambda *a, **kw: ("Test", "TEST", ["CHEMBL100"], [], 0, [], []),
    )
    monkeypatch.setattr(
        literature, "fetch_bindingdb_ligands_for_uniprot", lambda *a, **kw: (["bad_row"], None)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/assay.json" in url:
            return httpx.Response(
                200,
                json={
                    "assays": [
                        {
                            "target_chembl_id": "CHEMBL100",
                            "assay_chembl_id": "CHEMBL200",
                            "document_chembl_id": "BROKEN_DOC_ID",
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        if url == literature.RCSB_SEARCH_URL:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": 12345}]})
        raise AssertionError(url)

    cache = LitmusCache(tmp_path / "discover_bad.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(uniprot_id="Q9ZZZ1", cache=cache, client=client)
    assert rep.coverage.complete is False
    errs = [f.error for f in rep.coverage.failed_queries]
    assert any(e.startswith("malformed_chembl_assay_document_id:") for e in errs)
    assert any(e == "unexpected_bindingdb_row_schema" for e in errs)
    assert any(e == "malformed_rcsb_search_item" for e in errs)


def test_resolve_pmid_to_doi_rejects_contradictory_and_malformed_europepmc_rows(
    tmp_path: Path,
) -> None:
    cache = LitmusCache(tmp_path / "epmc.db")
    # Corrupt cached entry is ignored.
    cache.set_json(
        literature.PMID_TO_DOI_CACHE_NAMESPACE,
        SAMPLE_PMID,
        {"pmid": SAMPLE_PMID, "doi": "10.9999/", "year": True},
    )
    mode = "ambiguous"

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "ambiguous":
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI},
                            {"pmid": SAMPLE_PMID, "doi": OTHER_DOI},
                        ]
                    }
                },
            )
        if mode == "bad_doi":
            return httpx.Response(
                200, json={"resultList": {"result": [{"pmid": SAMPLE_PMID, "doi": "10.9999/"}]}}
            )
        return httpx.Response(200, json={"resultList": "not-a-dict"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r1, e1 = literature.resolve_pmid_to_doi(SAMPLE_PMID, client=client, cache=cache)
        assert r1 is None and e1 is not None and e1.error == "ambiguous_doi_for_pmid"

        mode = "bad_doi"
        r2, e2 = literature.resolve_pmid_to_doi(SAMPLE_PMID, client=client, cache=cache)
        assert r2 is None and e2 is not None and e2.error == "malformed_europepmc_doi"

        mode = "bad_rl"
        r3, e3 = literature.resolve_pmid_to_doi(SAMPLE_PMID, client=client, cache=cache)
        assert r3 is None and e3 is not None and e3.error == "unexpected_europepmc_schema"


def test_rcsb_search_empty_bad_total_count_drift_and_contradictory_count_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    uid = "Q9RCSB9"
    monkeypatch.setattr(
        literature,
        "_resolve_target_metadata",
        lambda *_a, **_kw: ("Target", "GENE", [], [], 0, [], []),
    )
    monkeypatch.setattr(
        literature,
        "fetch_bindingdb_ligands_for_uniprot",
        lambda *_a, **_kw: ([], None),
    )

    # 1. Empty result_set with missing or malformed total_count must fail closed.
    bad_totals: list[Any] = [True, -1, "corrupt", None, "__MISSING__"]
    for idx, bad_tot in enumerate(bad_totals):

        def _empty_bad_handler(
            request: httpx.Request, _bad_tot: Any = bad_tot
        ) -> httpx.Response:
            if str(request.url) == literature.RCSB_SEARCH_URL:
                payload: dict[str, Any] = {"result_set": []}
                if _bad_tot != "__MISSING__":
                    payload["total_count"] = _bad_tot
                return httpx.Response(200, json=payload)
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_empty_bad_handler)) as client:
            rep = literature.audit_literature(
                uniprot_id=uid,
                cache=LitmusCache(tmp_path / f"empty_bad_{idx}.db"),
                client=client,
            )
        assert rep.coverage.complete is False, bad_tot
        assert any(
            f.source == "rcsb_search" and f.error == "malformed_rcsb_search_total_count"
            for f in rep.coverage.failed_queries
        ), bad_tot

    # 2. Cross-page total_count drift must fail closed.
    def _drift_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == literature.RCSB_SEARCH_URL:
            body = json.loads(request.content.decode("utf-8"))
            start = body["request_options"]["paginate"]["start"]
            if start == 0:
                return httpx.Response(
                    200, json={"total_count": 2, "result_set": [{"identifier": "1AAA"}]}
                )
            return httpx.Response(
                200, json={"total_count": 10, "result_set": [{"identifier": "2BBB"}]}
            )
        if url == literature.RCSB_GRAPHQL_URL:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1AAA",
                                "rcsb_primary_citation": {"pdbx_database_id_DOI": SAMPLE_DOI},
                            }
                        ]
                    }
                },
            )
        if url.startswith(literature.CROSSREF_WORKS_BASE):
            return httpx.Response(200, json=_cr_work(SAMPLE_DOI))
        if url == literature.DEFAULT_PUBPEER_URL:
            return httpx.Response(200, json={"publications": []})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_drift_handler)) as client:
        rep_drift = literature.audit_literature(
            uniprot_id=uid, cache=LitmusCache(tmp_path / "drift.db"), client=client
        )
    assert rep_drift.coverage.complete is False
    assert any(
        f.source == "rcsb_search" and f.error == "rcsb_search_total_count_drift:2_to_10"
        for f in rep_drift.coverage.failed_queries
    )

    # 3. Contradictory total_count < returned items must fail closed.
    for idx, contra_payload in enumerate(
        [
            {"total_count": 0, "result_set": [{"identifier": "1AAA"}]},
            {"total_count": 1, "result_set": [{"identifier": "1AAA"}, {"identifier": "2BBB"}]},
        ]
    ):

        def _contra_handler(
            request: httpx.Request, _payload: dict[str, Any] = contra_payload
        ) -> httpx.Response:
            if str(request.url) == literature.RCSB_SEARCH_URL:
                return httpx.Response(200, json=_payload)
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_contra_handler)) as client:
            rep_contra = literature.audit_literature(
                uniprot_id=uid, cache=LitmusCache(tmp_path / f"contra_{idx}.db"), client=client
            )
        assert rep_contra.coverage.complete is False
        assert any(
            f.source == "rcsb_search"
            and f.error.startswith("inconsistent_rcsb_search_total_count:")
            for f in rep_contra.coverage.failed_queries
        )

    # 4. Positive control: valid empty HTTP 200 with total_count=0 succeeds cleanly.
    def _ok_empty_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == literature.RCSB_SEARCH_URL:
            return httpx.Response(200, json={"total_count": 0, "result_set": []})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_ok_empty_handler)) as client:
        rep_ok = literature.audit_literature(
            uniprot_id=uid, cache=LitmusCache(tmp_path / "empty_ok.db"), client=client
        )
    assert rep_ok.coverage.complete is True
    assert rep_ok.coverage.failed_queries == []


def test_chembl_assay_empty_page_with_next_and_failed_pubchem_aid_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    monkeypatch.setattr(
        literature,
        "_resolve_target_metadata",
        lambda *_a, **_kw: ("Target", "GENE", ["CHEMBL100"], [], 0, [], []),
    )
    monkeypatch.setattr(
        literature,
        "fetch_bindingdb_ligands_for_uniprot",
        lambda *_a, **_kw: ([], None),
    )

    # Part A1: Empty ChEMBL assays page with non-empty `next` and no `total_count` fails closed.
    def _empty_next_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/assay.json" in url:
            return httpx.Response(
                200, json={"assays": [], "page_meta": {"next": "/assay.json?offset=100"}}
            )
        if url == literature.RCSB_SEARCH_URL:
            return httpx.Response(204)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_empty_next_handler)) as client:
        rep_trunc = literature.audit_literature(
            uniprot_id="Q9CHMB1", cache=LitmusCache(tmp_path / "chembl_next.db"), client=client
        )
    assert rep_trunc.coverage.complete is False
    assert any(
        f.source == "chembl_assay" and "truncated_chembl_assay_pagination" in f.error
        for f in rep_trunc.coverage.failed_queries
    )

    # Part A2: Contradictory total_count < unique assays and non-str `next` fail closed.
    for idx, bad_page in enumerate(
        [
            {
                "assays": [
                    {
                        "assay_chembl_id": "CHEMBL7001",
                        "target_chembl_id": "CHEMBL100",
                        "document_chembl_id": None,
                    }
                ],
                "page_meta": {"total_count": 0, "next": None},
            },
            {
                "assays": [],
                "page_meta": {"total_count": 0, "next": 123},
            },
        ]
    ):

        def _bad_chembl_handler(
            request: httpx.Request, _page: dict[str, Any] = bad_page
        ) -> httpx.Response:
            url = str(request.url)
            if "/assay.json" in url:
                return httpx.Response(200, json=_page)
            if url == literature.RCSB_SEARCH_URL:
                return httpx.Response(204)
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_bad_chembl_handler)) as client:
            rep_bad = literature.audit_literature(
                uniprot_id="Q9CHMB1",
                cache=LitmusCache(tmp_path / f"chembl_bad_{idx}.db"),
                client=client,
            )
        assert rep_bad.coverage.complete is False
        assert any(f.source == "chembl_assay" for f in rep_bad.coverage.failed_queries)

    # Part B: Failed or invalid PubChem AIDs and failed PDB entries are excluded from checked counts.
    def _prov_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/aid/999/description/JSON" in url:
            return httpx.Response(500)
        if "/aid/501/description/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "PC_AssayContainer": [
                        {
                            "assay": {
                                "descr": {
                                    "aid": {"id": 501},
                                    "name": "Valid Screen",
                                    "xref": [{"doi": SAMPLE_DOI}],
                                }
                            }
                        }
                    ]
                },
            )
        if url == literature.RCSB_GRAPHQL_URL:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1AAA",
                                "rcsb_primary_citation": {"pdbx_database_id_DOI": SAMPLE_DOI},
                            },
                            {
                                "rcsb_id": "2BBB",
                                "rcsb_primary_citation": {"pdbx_database_id_DOI": "10.9999/"},
                            },
                        ]
                    }
                },
            )
        if url.startswith(literature.CROSSREF_WORKS_BASE):
            return httpx.Response(200, json=_cr_work(SAMPLE_DOI))
        if url == literature.DEFAULT_PUBPEER_URL:
            return httpx.Response(200, json={"publications": []})
        return httpx.Response(404)

    evs = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:0",
            relationship="EXACT_STEREO",
            outcome="Active",
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/0",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:999",
            relationship="EXACT_STEREO",
            outcome="Active",
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/999",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:501",
            relationship="EXACT_STEREO",
            outcome="Active",
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/501",
        ),
    ]
    pdb_hits = [
        PdbCoCrystalHit(
            pdb_id="1AAA",
            ligand_comp_id="LIG",
            relationship="EXACT_STEREO",
            url="https://www.rcsb.org/structure/1AAA",
        ),
        PdbCoCrystalHit(
            pdb_id="2BBB",
            ligand_comp_id="LIG",
            relationship="EXACT_STEREO",
            url="https://www.rcsb.org/structure/2BBB",
        ),
    ]
    with httpx.Client(transport=httpx.MockTransport(_prov_handler)) as client:
        rep_prov = literature.audit_literature(
            evidence_items=evs,
            pdb_hits=pdb_hits,
            cache=LitmusCache(tmp_path / "prov_checked.db"),
            client=client,
        )
    assert rep_prov.coverage.complete is False
    assert 0 not in rep_prov.coverage.pubchem_aids_checked
    assert 999 not in rep_prov.coverage.pubchem_aids_checked
    assert 501 in rep_prov.coverage.pubchem_aids_checked
    assert rep_prov.coverage.pdb_entries_checked == 1


def test_literature_cache_validators_reject_tampered_timestamps_dates_and_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    now_iso = datetime.now(UTC).isoformat()

    # 1. lit_pmid_to_doi_v3 tampered timestamps and out-of-range years miss cache and refetch.
    epmc_calls = 0

    def _epmc_handler(request: httpx.Request) -> httpx.Response:
        nonlocal epmc_calls
        if "europepmc" in str(request.url):
            epmc_calls += 1
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [{"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI, "pubYear": "2023"}]
                    }
                },
            )
        return httpx.Response(404)

    cache_epmc = LitmusCache(tmp_path / "epmc_tamper.db")
    tampered_epmc_rows = [
        {"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI},
        {"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI, "cached_at_utc": "NOT-A-TIMESTAMP"},
        {"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI, "year": 999999, "cached_at_utc": now_iso},
        {"pmid": SAMPLE_PMID, "doi": SAMPLE_DOI, "year": -5, "cached_at_utc": now_iso},
    ]
    with httpx.Client(transport=httpx.MockTransport(_epmc_handler)) as client:
        for expected_calls, bad_row in enumerate(tampered_epmc_rows, start=1):
            cache_epmc.set_json(literature.PMID_TO_DOI_CACHE_NAMESPACE, SAMPLE_PMID, bad_row)
            resolved, err = literature.resolve_pmid_to_doi(
                SAMPLE_PMID, client=client, cache=cache_epmc
            )
            assert err is None and resolved is not None and resolved["doi"] == SAMPLE_DOI
            assert epmc_calls == expected_calls

    # 2. lit_crossref_v5 tampered EoC/retraction dates & clean source/reasons miss cache.
    cr_calls = 0

    def _cr_handler(request: httpx.Request) -> httpx.Response:
        nonlocal cr_calls
        if str(request.url).startswith(literature.CROSSREF_WORKS_BASE):
            cr_calls += 1
            return httpx.Response(
                200,
                json=_cr_work(
                    SAMPLE_DOI,
                    **{
                        "updated-by": [
                            {
                                "type": "retraction",
                                "DOI": NOTICE_DOI,
                                "updated": {"date-parts": [[2024, 5, 14]]},
                            }
                        ]
                    },
                ),
            )
        return httpx.Response(404)

    cache_cr = LitmusCache(tmp_path / "cr_tamper.db")
    tampered_cr_rows = [
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "expression_of_concern_date": "2024-01-01",
            "cached_at_utc": now_iso,
        },
        {
            "doi": SAMPLE_DOI,
            "is_retracted": True,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_date": "not-a-date",
            "cached_at_utc": now_iso,
        },
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": True,
            "is_corrected": False,
            "expression_of_concern_date": "2024-02-30",
            "cached_at_utc": now_iso,
        },
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_source": "crossref",
            "cached_at_utc": now_iso,
        },
    ]
    with httpx.Client(transport=httpx.MockTransport(_cr_handler)) as client:
        for expected_calls, bad_row in enumerate(tampered_cr_rows, start=1):
            cache_cr.set_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI, bad_row)
            work, err = literature.query_crossref_work(SAMPLE_DOI, client=client, cache=cache_cr)
            assert err is None and work is not None and work["is_retracted"] is True
            assert cr_calls == expected_calls

    # Positive controls for partial dates and omitted optional keys.
    for valid_date in ("2024", "2024-05", "2024-05-14"):
        assert literature._is_valid_cached_crossref_payload(
            {
                "doi": SAMPLE_DOI,
                "is_retracted": True,
                "has_expression_of_concern": False,
                "is_corrected": False,
                "retraction_date": valid_date,
                "cached_at_utc": now_iso,
            },
            SAMPLE_DOI,
        )
    assert literature._is_valid_cached_crossref_payload(
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_reasons": [],
            "cached_at_utc": now_iso,
        },
        SAMPLE_DOI,
    )

    # 3. lit_rcsb_citation_v2 & lit_chembl_doc_v4 out-of-range years miss cache and refetch.
    rcsb_calls = 0
    chembl_calls = 0
    aid_calls = 0

    def _cit_handler(request: httpx.Request) -> httpx.Response:
        nonlocal rcsb_calls, chembl_calls, aid_calls
        url = str(request.url)
        if url == literature.RCSB_GRAPHQL_URL:
            rcsb_calls += 1
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1AAA",
                                "rcsb_primary_citation": {
                                    "pdbx_database_id_DOI": SAMPLE_DOI,
                                    "year": 2022,
                                },
                            }
                        ]
                    }
                },
            )
        if "/document/CHEMBL55555.json" in url:
            chembl_calls += 1
            return httpx.Response(
                200,
                json={"document_chembl_id": "CHEMBL55555", "doi": SAMPLE_DOI, "year": 2022},
            )
        if "/aid/700/description/JSON" in url:
            aid_calls += 1
            return httpx.Response(
                200,
                json={
                    "PC_AssayContainer": [
                        {"assay": {"descr": {"aid": {"id": 700}, "xref": [{"doi": SAMPLE_DOI}]}}}
                    ]
                },
            )
        return httpx.Response(404)

    cache_cit = LitmusCache(tmp_path / "cit_tamper.db")
    with httpx.Client(transport=httpx.MockTransport(_cit_handler)) as client:
        for expected_calls, bad_yr in enumerate((999999, -5), start=1):
            cache_cit.set_json(
                literature.RCSB_CITATION_CACHE_NAMESPACE,
                "1AAA",
                {
                    "pdb_id": "1AAA",
                    "doi": None,
                    "pmid": None,
                    "year": bad_yr,
                    "citation_present": False,
                    "cached_at_utc": now_iso,
                },
            )
            cmap, cerrs = literature.resolve_pdb_primary_citations(
                ["1AAA"], client=client, cache=cache_cit
            )
            assert not cerrs and cmap["1AAA"]["doi"] == SAMPLE_DOI
            assert rcsb_calls == expected_calls

            cache_cit.set_json(
                literature.CHEMBL_DOC_CACHE_NAMESPACE,
                "CHEMBL55555",
                {
                    "chembl_document_id": "CHEMBL55555",
                    "doi": None,
                    "pmid": None,
                    "year": bad_yr,
                    "citation_present": False,
                    "cached_at_utc": now_iso,
                },
            )
            doc_rec, doc_err = literature.resolve_chembl_document(
                "CHEMBL55555", client=client, cache=cache_cit
            )
            assert doc_err is None and doc_rec is not None and doc_rec["doi"] == SAMPLE_DOI
            assert chembl_calls == expected_calls

        # Duplicate DOI in lit_pubchem_aid_xref_v3 must also be rejected and refetched.
        cache_cit.set_json(
            literature.PUBCHEM_AID_XREF_CACHE_NAMESPACE,
            "aid:700",
            {
                "aid": 700,
                "dois": [SAMPLE_DOI, SAMPLE_DOI],
                "pmids": [],
                "name": "Dup",
                "citation_present": True,
                "cached_at_utc": now_iso,
            },
        )
        aid_rec, aid_err = literature.resolve_pubchem_aid_citations(
            700, client=client, cache=cache_cit
        )
        assert aid_err is None and aid_rec is not None and aid_rec["dois"] == [SAMPLE_DOI]
        assert aid_calls == 1


def test_literature_readonly_cache_live_recovery_and_locked_db_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    now_iso = datetime.now(UTC).isoformat()
    ro_dir = tmp_path / "ro_lit_cache"
    ro_dir.mkdir()
    ro_db = ro_dir / "lit.db"
    cache = LitmusCache(ro_db)

    # Seed structurally corrupt rows across RCSB, Crossref, and PubPeer namespaces.
    cache.set_json(
        literature.RCSB_CITATION_CACHE_NAMESPACE,
        "1AAA",
        {"pdb_id": "1AAA", "doi": "not-a-doi", "citation_present": True, "cached_at_utc": now_iso},
    )
    cache.set_json(
        literature.CROSSREF_CACHE_NAMESPACE,
        SAMPLE_DOI,
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_date": "2024-01-01",
            "cached_at_utc": now_iso,
        },
    )
    cache.set_json(
        literature.PUBPEER_CACHE_NAMESPACE,
        f"doi:{SAMPLE_DOI}",
        {"doi": SAMPLE_DOI, "pubpeer_comment_count": -3, "has_active_comments": False, "cached_at_utc": now_iso},
    )
    with contextlib.closing(sqlite3.connect(ro_db)) as con:
        con.execute("PRAGMA journal_mode=DELETE;")

    def _live_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == literature.RCSB_GRAPHQL_URL:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1AAA",
                                "rcsb_primary_citation": {"pdbx_database_id_DOI": SAMPLE_DOI},
                            }
                        ]
                    }
                },
            )
        if url.startswith(literature.CROSSREF_WORKS_BASE):
            return httpx.Response(
                200,
                json=_cr_work(
                    SAMPLE_DOI,
                    **{"updated-by": [{"type": "retraction", "DOI": NOTICE_DOI}]},
                ),
            )
        if url == literature.DEFAULT_PUBPEER_URL:
            return httpx.Response(
                200,
                json={"publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            )
        return httpx.Response(404)

    use_chmod = os.geteuid() != 0
    if use_chmod:
        ro_db.chmod(0o444)
        ro_dir.chmod(0o555)
    else:
        monkeypatch.setattr(
            cache,
            "set_json",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                sqlite3.OperationalError("attempt to write a readonly database")
            ),
        )
    try:
        with httpx.Client(transport=httpx.MockTransport(_live_handler)) as client:
            rep = literature.audit_literature(
                pdb_hits=[
                    PdbCoCrystalHit(
                        pdb_id="1AAA",
                        ligand_comp_id="LIG",
                        relationship="EXACT_STEREO",
                        url="https://www.rcsb.org/structure/1AAA",
                    )
                ],
                cache=cache,
                client=client,
            )
        assert rep.coverage.complete is True
        assert rep.retracted_count == 1
        assert rep.pubpeer_flagged_count == 1

        # _RefreshBypassCache must also fall back to in-memory storage on read-only DBs.
        bypass = literature._RefreshBypassCache(cache)
        bypass.set_json("ns", "k", {"ok": True})
        assert bypass.get_json("ns", "k") == {"ok": True}
    finally:
        if use_chmod:
            ro_dir.chmod(0o755)
            ro_db.chmod(0o644)

    # Non-readonly SQLite OperationalError (e.g. locked writable DB) must still propagate.
    class _LockedCache:
        db_path = tmp_path / "writable.db"

        def set_json(self, _ns: str, _key: str, _payload: Any) -> None:
            raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        literature._cache_set_best_effort(_LockedCache(), "ns", "k", {"v": 1})


# ===========================================================================
# Part 3: PubPeer Multi-Identifier Guard & Paper Deduplication
# ===========================================================================


@pytest.mark.parametrize(
    ("payload", "expected_err"),
    [
        # Matching PMID + contradicting DOI
        ({"publications": [{"doi": OTHER_DOI, "pmid": SAMPLE_PMID, "total_comments": 5}]}, "pubpeer_identifier_mismatch"),
        # Matching DOI + contradicting PMID
        ({"publications": [{"doi": SAMPLE_DOI, "pmid": OTHER_PMID, "total_comments": 5}]}, "pubpeer_identifier_mismatch"),
        # Matching PMID + malformed DOI
        ({"publications": [{"doi": "10.9999/", "pmid": SAMPLE_PMID, "total_comments": 5}]}, "pubpeer_identifier_mismatch"),
        # Matching DOI + malformed PMID
        ({"publications": [{"doi": SAMPLE_DOI, "pmid": "bad_pmid", "total_comments": 5}]}, "pubpeer_identifier_mismatch"),
        # Identifier-less single item
        ({"publications": [{"total_comments": 7}]}, "pubpeer_identifier_mismatch"),
        # Clean matching item followed by contradicting item
        (
            {
                "publications": [
                    {"doi": SAMPLE_DOI, "pmid": SAMPLE_PMID, "total_comments": 2},
                    {"doi": OTHER_DOI, "pmid": SAMPLE_PMID, "total_comments": 5},
                ]
            },
            "pubpeer_identifier_mismatch",
        ),
        # Duplicate matching items (cardinality > 1)
        (
            {
                "publications": [
                    {"doi": SAMPLE_DOI, "total_comments": 2},
                    {"doi": SAMPLE_DOI, "total_comments": 3},
                ]
            },
            "pubpeer_identifier_mismatch",
        ),
        # Non-int / bool / negative / float comment counts & string has_active_comments
        ({"publications": [{"doi": SAMPLE_DOI, "total_comments": True}]}, "unexpected_pubpeer_schema"),
        ({"publications": [{"doi": SAMPLE_DOI, "total_comments": 1.5}]}, "unexpected_pubpeer_schema"),
        ({"publications": [{"doi": SAMPLE_DOI, "total_comments": "7"}]}, "unexpected_pubpeer_schema"),
        ({"publications": [{"doi": SAMPLE_DOI, "total_comments": -1}]}, "unexpected_pubpeer_schema"),
        (
            {"publications": [{"doi": SAMPLE_DOI, "total_comments": 0, "has_active_comments": "false"}]},
            "unexpected_pubpeer_schema",
        ),
    ],
)
def test_pubpeer_payload_contradiction_and_schema_matrix(
    payload: dict[str, Any], expected_err: str
) -> None:
    parsed, err = literature._parse_pubpeer_payload_checked(
        payload, norm_doi=SAMPLE_DOI, norm_pmid=SAMPLE_PMID
    )
    assert parsed is None
    assert err == expected_err


def test_pubpeer_accepts_opaque_id_and_enforces_cache_pmid_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)
    # Opaque non-DOI PubPeer internal ID paired with valid matching PMID must succeed.
    parsed, err = literature._parse_pubpeer_payload_checked(
        {"publications": [{"id": "4A3B2C1D", "pmid": SAMPLE_PMID, "total_comments": 3}]},
        norm_doi=SAMPLE_DOI,
        norm_pmid=SAMPLE_PMID,
    )
    assert err is None and parsed is not None
    assert parsed["pubpeer_comment_count"] == 3
    assert parsed["pmid"] == SAMPLE_PMID

    # Cache entry verified for (SAMPLE_DOI, SAMPLE_PMID) MUST miss when queried with (SAMPLE_DOI, OTHER_PMID)
    # in BOTH query_pubpeer_publication AND audit_literature's direct cache path (devkey unset).
    cache = LitmusCache(tmp_path / "pp_cache.db")
    cache.set_json(
        literature.PUBPEER_CACHE_NAMESPACE,
        f"doi:{SAMPLE_DOI}",
        {
            "doi": SAMPLE_DOI,
            "pmid": SAMPLE_PMID,
            "pubpeer_comment_count": 4,
            "total_comments": 4,
            "has_active_comments": True,
            "pubpeer_url": "https://pubpeer.com/publications/1",
            "cached_at_utc": datetime.now(UTC).isoformat(),
        },
    )

    pp_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pp_hits
        if "pubpeer.com" in str(request.url):
            pp_hits += 1
            return httpx.Response(
                200,
                json={"publications": [{"doi": SAMPLE_DOI, "pmid": OTHER_PMID, "total_comments": 0}]},
            )
        return httpx.Response(200, json=_cr_work(SAMPLE_DOI))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res_same, err_same = literature.query_pubpeer_publication(
            doi=SAMPLE_DOI, pmid=SAMPLE_PMID, client=client, cache=cache
        )
        assert err_same is None and res_same is not None and res_same["pubpeer_comment_count"] == 4
        assert pp_hits == 0

        res_other, err_other = literature.query_pubpeer_publication(
            doi=SAMPLE_DOI, pmid=OTHER_PMID, client=client, cache=cache
        )
        assert err_other is None and res_other is not None and res_other["pubpeer_comment_count"] == 0
        assert pp_hits == 1

    # Direct cache path in audit_literature when devkey is unset must also reject incompatible PMID and corrupt rows.
    monkeypatch.delenv("LITMUS_PUBPEER_DEVKEY", raising=False)
    cache2 = LitmusCache(tmp_path / "pp_direct.db")
    cache2.set_json(
        literature.PUBPEER_CACHE_NAMESPACE,
        f"doi:{SAMPLE_DOI}",
        {
            "doi": SAMPLE_DOI,
            "pmid": SAMPLE_PMID,
            "pubpeer_comment_count": 4,
            "total_comments": 4,
            "has_active_comments": True,
            "pubpeer_url": None,
            "cached_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    ev_mismatch = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL1",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL1/",
        doi=SAMPLE_DOI,
        pmid=OTHER_PMID,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_miss = literature.audit_literature(
            evidence_items=[ev_mismatch], cache=cache2, client=client
        )
    assert rep_miss.coverage.complete is False
    assert rep_miss.pubpeer_flagged_count == 0
    assert any(f.error == "pubpeer_devkey_not_configured" for f in rep_miss.coverage.failed_queries)

    # Corrupt cached PubPeer row must not crash audit_literature.
    cache2.set_json(
        literature.PUBPEER_CACHE_NAMESPACE,
        f"doi:{SAMPLE_DOI}",
        {
            "doi": SAMPLE_DOI,
            "pubpeer_comment_count": "not_an_int",
            "has_active_comments": True,
            "cached_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_corrupt = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache2, client=client)
    assert rep_corrupt.coverage.complete is False


def test_paper_dedup_conflicts_and_deep_forensics_order_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            doi = SAMPLE_DOI if "paper.1" in url else OTHER_DOI
            return httpx.Response(200, json=_cr_work(doi))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(url)

    # Same DOI with two conflicting PMIDs must be 100% order-invariant and fail closed.
    ev1 = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL1",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL1/",
        doi=SAMPLE_DOI,
        pmid=SAMPLE_PMID,
    )
    ev2 = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL2",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL2/",
        doi=SAMPLE_DOI,
        pmid=OTHER_PMID,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_a = literature.audit_literature(
            evidence_items=[ev1, ev2], cache=LitmusCache(tmp_path / "c_a.db"), client=client
        )
        rep_b = literature.audit_literature(
            evidence_items=[ev2, ev1], cache=LitmusCache(tmp_path / "c_b.db"), client=client
        )
    def _strip_timestamps(rep: Any) -> dict[str, Any]:
        dumped = rep.model_dump()
        for fq in dumped["coverage"]["failed_queries"]:
            fq.pop("timestamp_utc", None)
        return dumped

    assert _strip_timestamps(rep_a) == _strip_timestamps(rep_b)
    assert rep_a.coverage.complete is False
    assert rep_a.papers[0].pmid is None
    assert "INCOMPLETE_COVERAGE" in rep_a.papers[0].flags
    assert any(
        f.source == "paper_identifier_conflict" and f.error.startswith("conflicting_pmids_for_doi:")
        for f in rep_a.coverage.failed_queries
    )

    # Same PMID mapped to two conflicting DOIs must be order-invariant and fail closed.
    ev3 = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL3",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL3/",
        doi=SAMPLE_DOI,
        pmid=SAMPLE_PMID,
    )
    ev4 = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL4",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL4/",
        doi=OTHER_DOI,
        pmid=SAMPLE_PMID,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_c = literature.audit_literature(
            evidence_items=[ev3, ev4], cache=LitmusCache(tmp_path / "c_c.db"), client=client
        )
        rep_d = literature.audit_literature(
            evidence_items=[ev4, ev3], cache=LitmusCache(tmp_path / "c_d.db"), client=client
        )
    assert _strip_timestamps(rep_c) == _strip_timestamps(rep_d)
    assert rep_c.coverage.complete is False
    assert any(
        f.source == "paper_identifier_conflict" and f.error.startswith("conflicting_dois_for_pmid:")
        for f in rep_c.coverage.failed_queries
    )

    # Deep forensics cap selection must be invariant to input DOI ordering!
    screened_order: list[list[str | None]] = []

    def fake_screen(papers: list[Any], *, max_forensics_papers: int, client: Any) -> Any:
        from types import SimpleNamespace

        screened_order.append([p.doi for p in papers[:max_forensics_papers]])
        return SimpleNamespace(
            omitted_by_cap=max(0, len(papers) - max_forensics_papers),
            pagination_caps_hit=[],
            failed_queries=[],
        )

    monkeypatch.setattr(literature, "screen_papers_deep_forensics", fake_screen)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        literature.audit_literature(
            dois=[OTHER_DOI, SAMPLE_DOI],
            deep_forensics=True,
            max_forensics_papers=1,
            cache=LitmusCache(tmp_path / "df_1.db"),
            client=client,
        )
        literature.audit_literature(
            dois=[SAMPLE_DOI, OTHER_DOI],
            deep_forensics=True,
            max_forensics_papers=1,
            cache=LitmusCache(tmp_path / "df_2.db"),
            client=client,
        )
    assert screened_order == [[SAMPLE_DOI], [SAMPLE_DOI]]


def test_pubpeer_intra_item_alias_conflict_and_error_envelope_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    # Part A: Intra-item alias conflicts (both key orders) & whitespace-before-colon DOI.
    conflict_cases = [
        (
            {"doi": SAMPLE_DOI},
            {
                "publications": [
                    {"doi": OTHER_DOI, "id": SAMPLE_DOI, "total_comments": 9},
                    {"doi": SAMPLE_DOI, "total_comments": 0},
                ]
            },
        ),
        (
            {"doi": SAMPLE_DOI},
            {
                "publications": [
                    {"doi": SAMPLE_DOI, "id": OTHER_DOI, "total_comments": 9},
                    {"doi": SAMPLE_DOI, "total_comments": 0},
                ]
            },
        ),
        (
            {"pmid": SAMPLE_PMID},
            {
                "publications": [
                    {"pmid": OTHER_PMID, "pubmed_id": SAMPLE_PMID, "total_comments": 9},
                    {"pmid": SAMPLE_PMID, "total_comments": 0},
                ]
            },
        ),
        (
            {"pmid": SAMPLE_PMID},
            {
                "publications": [
                    {"pmid": SAMPLE_PMID, "pubmed_id": OTHER_PMID, "total_comments": 9},
                    {"pmid": SAMPLE_PMID, "total_comments": 0},
                ]
            },
        ),
        (
            {"doi": SAMPLE_DOI},
            {"publications": [{"doi": SAMPLE_DOI, "id": "doi : 10.9999/", "total_comments": 0}]},
        ),
    ]
    for idx, (query_kw, payload) in enumerate(conflict_cases):
        cache = LitmusCache(tmp_path / f"pp_conflict_{idx}.db")
        transport = httpx.MockTransport(
            lambda _req, _pl=payload: httpx.Response(200, json=_pl)
        )
        with httpx.Client(transport=transport) as client:
            res, err = literature.query_pubpeer_publication(
                **query_kw, client=client, cache=cache
            )
        assert res is None and err is not None and err.error == "pubpeer_identifier_mismatch"
        ck = f"doi:{query_kw['doi']}" if "doi" in query_kw else f"pmid:{query_kw['pmid']}"
        assert cache.get_json(literature.PUBPEER_CACHE_NAMESPACE, ck) is None

    # Part B: HTTP 200 error envelopes, malformed collection fallthrough, & conflicting count aliases.
    bad_envelopes: list[dict[str, Any]] = [
        {"status": "error", "publications": []},
        {"status": "failed", "publications": []},
        {"status": 500, "publications": []},
        {"status": False, "publications": []},
        {"publications": "corrupt", "data": []},
        {
            "publications": [
                {"doi": SAMPLE_DOI, "total_comments": 0, "comment_count": 5},
            ]
        },
    ]
    for idx, bad_env in enumerate(bad_envelopes):
        cache = LitmusCache(tmp_path / f"pp_env_{idx}.db")
        transport = httpx.MockTransport(
            lambda _req, _pl=bad_env: httpx.Response(200, json=_pl)
        )
        with httpx.Client(transport=transport) as client:
            res, err = literature.query_pubpeer_publication(
                doi=SAMPLE_DOI, client=client, cache=cache
            )
        assert res is None and err is not None and err.error == "unexpected_pubpeer_schema"
        assert cache.get_json(literature.PUBPEER_CACHE_NAMESPACE, f"doi:{SAMPLE_DOI}") is None

    # Positive controls: explicit status "ok" and "success" succeed cleanly.
    for idx, ok_status in enumerate(("ok", "success")):
        cache = LitmusCache(tmp_path / f"pp_ok_{idx}.db")
        transport = httpx.MockTransport(
            lambda _req, _st=ok_status: httpx.Response(
                200, json={"status": _st, "publications": []}
            )
        )
        with httpx.Client(transport=transport) as client:
            res, err = literature.query_pubpeer_publication(
                doi=SAMPLE_DOI, client=client, cache=cache
            )
        assert err is None and res is not None and res["pubpeer_comment_count"] == 0


def test_cell_line_dedup_equal_confidence_is_permutation_invariant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(literature.CROSSREF_WORKS_BASE):
            return httpx.Response(200, json=_cr_work(SAMPLE_DOI))
        if url == literature.DEFAULT_PUBPEER_URL:
            return httpx.Response(200, json={"publications": []})
        return httpx.Response(404)

    ev_short = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL50",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL50/",
        doi=SAMPLE_DOI,
        cell_name="MDA-MB-435",
    )
    ev_long = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL50",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL50/",
        doi=SAMPLE_DOI,
        cell_name="MDA-MB-435 cells",
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        rep_fwd = literature.audit_literature(
            evidence_items=[ev_short, ev_long],
            cache=LitmusCache(tmp_path / "cl_fwd.db"),
            client=client,
        )
        rep_rev = literature.audit_literature(
            evidence_items=[ev_long, ev_short],
            cache=LitmusCache(tmp_path / "cl_rev.db"),
            client=client,
        )
    assert rep_fwd.model_dump() == rep_rev.model_dump()
    assert len(rep_fwd.cell_line_flags) == 1
    assert rep_fwd.cell_line_flags[0].confidence == "EXACT_FIELD_MATCH"
    assert rep_fwd.cell_line_flags[0].observed_cell_name == "MDA-MB-435"


# ===========================================================================
# Part 4: Crossref Notice Direction, Update Kind, Relation & Cache
# ===========================================================================


@pytest.mark.parametrize(
    "bad_update_to",
    [
        [{"type": "retraction", "DOI": "10.9999/"}],
        [{"type": "retraction"}],
        [{"type": "retraction", "DOI": None}],
        [{"type": "retraction", "DOI": ""}],
        [{"type": "retraction", "DOI": 123}],
        [{"type": "retraction", "DOI": True}],
        [{"type": "retraction", "DOI": SAMPLE_DOI, "doi": OTHER_DOI}],
    ],
)
def test_crossref_update_to_malformed_target_doi_fails_closed_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_update_to: list[dict[str, Any]]
) -> None:
    _enable_pubpeer(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        calls += 1
        upd = bad_update_to if calls == 1 else [{"type": "retraction", "DOI": SAMPLE_DOI}]
        return httpx.Response(200, json=_cr_work(NOTICE_DOI, **{"update-to": upd}))

    cache = LitmusCache(tmp_path / "cr_upd_to.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(dois=[NOTICE_DOI], cache=cache, client=client)
        assert first.coverage.complete is False
        assert first.retracted_count == 0
        assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, NOTICE_DOI) is None

        second = literature.audit_literature(dois=[NOTICE_DOI], cache=cache, client=client)
        assert second.coverage.complete is True
        assert second.retracted_count == 0
        assert any(SAMPLE_DOI in n for n in second.papers[0].notes)


@pytest.mark.parametrize(
    "bad_updated_by",
    [
        [{"DOI": NOTICE_DOI}],
        [{"type": "", "label": "   ", "DOI": NOTICE_DOI}],
        [{"type": "---", "DOI": NOTICE_DOI}],
        [{"type": 123, "DOI": NOTICE_DOI}],
        [{"type": "retraction", "DOI": "10.9999/"}],
        [{"type": "retraction", "DOI": ""}],
        [{"type": "retraction", "DOI": 123}],
    ],
)
def test_crossref_updated_by_missing_kind_or_bad_doi_fails_closed_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_updated_by: list[dict[str, Any]]
) -> None:
    _enable_pubpeer(monkeypatch)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        calls += 1
        upd = (
            bad_updated_by
            if calls == 1
            else [{"type": "retraction", "DOI": NOTICE_DOI, "source": "retraction-watch"}]
        )
        return httpx.Response(200, json=_cr_work(SAMPLE_DOI, **{"updated-by": upd}))

    cache = LitmusCache(tmp_path / "cr_upd_by.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        assert first.coverage.complete is False
        assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI) is None

        second = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        assert second.coverage.complete is True
        assert second.retracted_count == 1


@pytest.mark.parametrize(
    "bad_relation",
    [
        ["not-a-dict"],
        {"is-retracted-by": {"id-type": "doi", "id": NOTICE_DOI}},
        {"is-retracted-by": [None]},
        {"is-retracted-by": ["bad"]},
        {"is-retracted-by": [{}]},
        {"is-retracted-by": [{"id-type": "doi", "id": "10.9999/"}]},
        {"has-expression-of-concern": [{"id-type": "uri", "id": "not-a-uri"}]},
        {"is-corrected-by": [{"id-type": "pmid", "id": "not-a-pmid"}]},
    ],
)
def test_crossref_malformed_relation_fails_closed_without_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_relation: Any
) -> None:
    _enable_pubpeer(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        return httpx.Response(200, json=_cr_work(SAMPLE_DOI, relation=bad_relation))

    cache = LitmusCache(tmp_path / "cr_rel.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
    assert rep.coverage.complete is False
    assert rep.retracted_count == 0
    assert any(f.error == "malformed_crossref_relation" for f in rep.coverage.failed_queries)
    assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI) is None


def test_crossref_valid_relations_dates_and_cache_upgrade_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    # Malformed dates fail closed; valid [[None]] and URI relations pass; earliest date is order-invariant.
    for bad_upd in (
        {"date-time": "not-a-date"},
        {"date-time": "2024-02-30T00:00:00Z"},
        {"date-parts": [["bad", 1, 1]]},
        {"date-parts": [[True, 1, 1]]},
        {"date-parts": [[2024, 2, 30]]},
        {"date-parts": [[2024, None, 12]]},
        "not-a-dict",
    ):
        err = literature._validate_crossref_update_fields(
            {"updated-by": [{"type": "retraction", "updated": bad_upd}]}
        )
        assert err == "malformed_crossref_update_date"

    # Valid Retraction Watch undated [[None]] and URI relation pass.
    valid_msg = {
        "DOI": SAMPLE_DOI,
        "updated-by": [
            {"type": "retraction", "source": "retraction-watch", "updated": {"date-parts": [[None]]}},
            {"type": "retraction", "updated": {"date-parts": [[2024, 5, 10]]}},
            {"type": "retraction", "updated": {"date-parts": [[2023, 3, 1]]}},
            {"type": "expression_of_concern", "updated": {"date-parts": [[2022, 8, 2]]}},
            {"type": "expression_of_concern", "updated": {"date-parts": [[2021, 1, 15]]}},
        ],
        "relation": {
            "is-retracted-by": [
                {"id-type": "uri", "id": "https://retractionwatch.com/123", "asserted-by": "subject"}
            ],
            "cites": [{"id-type": "doi", "id": OTHER_DOI}],
        },
    }
    assert literature._validate_crossref_update_fields(valid_msg) is None
    parsed_fwd = literature._parse_crossref_message(SAMPLE_DOI, valid_msg)
    rev_msg = {**valid_msg, "updated-by": list(reversed(valid_msg["updated-by"]))}
    parsed_rev = literature._parse_crossref_message(SAMPLE_DOI, rev_msg)
    assert parsed_fwd == parsed_rev
    assert parsed_fwd["retraction_date"] == "2023-03-01"
    assert parsed_fwd["expression_of_concern_date"] == "2021-01-15"

    # Corrupt cached lit_crossref_v5 and legacy lit_crossref_v3 rows are ignored on read.
    cache = LitmusCache(tmp_path / "cr_cache.db")
    cache.set_json("lit_crossref_v3", SAMPLE_DOI, {"doi": SAMPLE_DOI, "is_retracted": True})
    cache.set_json(
        literature.CROSSREF_CACHE_NAMESPACE,
        SAMPLE_DOI,
        {
            "doi": SAMPLE_DOI,
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_date": "2024-01-01",
            "cached_at_utc": datetime.now(UTC).isoformat(),
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        return httpx.Response(200, json=_cr_work(SAMPLE_DOI))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
    assert rep.coverage.complete is True
    assert rep.retracted_count == 0
    assert rep.papers[0].retraction_date is None


def test_literature_sdk_boundary_validation(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "sdk.db")
    with pytest.raises(ValueError, match="max_forensics_papers"):
        literature.audit_literature(dois=[SAMPLE_DOI], max_forensics_papers=True, cache=cache)
    with pytest.raises(ValueError, match="max_forensics_papers"):
        literature.audit_literature(dois=[SAMPLE_DOI], max_forensics_papers=0, cache=cache)
    with pytest.raises(ValueError, match="dois"):
        literature.audit_literature(dois=SAMPLE_DOI, cache=cache)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uniprot_id"):
        literature.audit_literature(uniprot_id=12345, cache=cache)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="retries"):
        literature.query_crossref_work(SAMPLE_DOI, retries=True, cache=cache)
    with pytest.raises(ValueError, match="timeout"):
        literature.query_crossref_work(SAMPLE_DOI, timeout=float("nan"), cache=cache)
    with pytest.raises(ValueError, match="politeness_delay_sec"):
        literature.query_pubpeer_publication(doi=SAMPLE_DOI, politeness_delay_sec=-1.0, cache=cache)
    with httpx.Client() as client, pytest.raises(ValueError, match="pdb_ids"):
        literature.resolve_pdb_primary_citations("1AAA", client=client, cache=cache)  # type: ignore[arg-type]

    # False / 0 inside dois / pmids must emit invalid_*_format rather than silently skipping.
    rep = literature.audit_literature(
        dois=[False, 0],  # type: ignore[list-item]
        pmids=[False, 0],  # type: ignore[list-item]
        cache=cache,
    )
    assert rep.coverage.complete is False
    assert sum(1 for f in rep.coverage.failed_queries if f.error == "invalid_doi_format") == 2
    assert sum(1 for f in rep.coverage.failed_queries if f.error == "invalid_pmid_format") == 2


def test_crossref_uri_syntax_correction_reasons_and_bindingdb_prefix_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    # Part A: Strict RFC-3986 URI syntax in Crossref relation entries.
    bad_uris = (
        "http://",
        "https:///",
        "urn:",
        "urn:issn:",
        "bad uri https://example.org/1",
        "urn:missingnss",
        "https://example.com:99999/x",
    )
    for idx, bad_uri in enumerate(bad_uris):
        cache = LitmusCache(tmp_path / f"cr_uri_{idx}.db")

        def _uri_handler(request: httpx.Request, _u: str = bad_uri) -> httpx.Response:
            url = str(request.url)
            if url.startswith(literature.CROSSREF_WORKS_BASE):
                return httpx.Response(
                    200,
                    json=_cr_work(
                        SAMPLE_DOI,
                        relation={"is-retracted-by": [{"id-type": "uri", "id": _u}]},
                    ),
                )
            if url == literature.DEFAULT_PUBPEER_URL:
                return httpx.Response(200, json={"publications": []})
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_uri_handler)) as client:
            rep = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        assert rep.coverage.complete is False, bad_uri
        assert rep.retracted_count == 0, bad_uri
        assert any(
            f.error == "malformed_crossref_relation" for f in rep.coverage.failed_queries
        ), bad_uri
        assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI) is None

    for good_uri in ("https://retractionwatch.com/123", "urn:issn:1234-5678"):
        assert (
            literature._validate_crossref_update_fields(
                {"relation": {"is-retracted-by": [{"id-type": "uri", "id": good_uri}]}}
            )
            is None
        )

    # Part B: Correction reason/reasons never pollute retraction_reasons.
    corr_parsed = literature._parse_crossref_message(
        SAMPLE_DOI,
        {
            "DOI": SAMPLE_DOI,
            "updated-by": [
                {
                    "type": "correction",
                    "DOI": NOTICE_DOI,
                    "reason": "Fixed typo in Table 1",
                    "reasons": ["Minor erratum"],
                }
            ],
        },
    )
    assert corr_parsed["is_corrected"] is True
    assert corr_parsed["is_retracted"] is False
    assert corr_parsed["retraction_reasons"] == []

    ret_parsed = literature._parse_crossref_message(
        SAMPLE_DOI,
        {
            "DOI": SAMPLE_DOI,
            "updated-by": [
                {"type": "retraction", "DOI": NOTICE_DOI, "reason": "Data fabrication"}
            ],
        },
    )
    assert ret_parsed["is_retracted"] is True
    assert ret_parsed["retraction_reasons"] == ["Data fabrication"]

    # Part C: BindingDB dataset DOI prefix returns (None, None) with zero HTTP calls.
    def _fail_transport(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("BindingDB dataset DOI must not issue HTTP requests")

    bdb_cache = LitmusCache(tmp_path / "bdb_prefix.db")
    with httpx.Client(transport=httpx.MockTransport(_fail_transport)) as client:
        cr_res, cr_err = literature.query_crossref_work(
            "US_PATENT_BDB:10.7270/Q29P30305", client=client, cache=bdb_cache
        )
        assert cr_res is None and cr_err is None
        pp_res, pp_err = literature.query_pubpeer_publication(
            doi="US_PATENT_BDB:10.7270/Q29P30305", client=client, cache=bdb_cache
        )
        assert pp_res is None and pp_err is None


# ===========================================================================
# Part 5: Patent Short Search, Cache Guards, Dates, Sections, Versions
# ===========================================================================


def test_short_structure_search_does_not_poison_cache_and_recovers(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                calls += 1
                if calls == 1:
                    return httpx.Response(200, json={"chemical_ids": [], "total": 1})
                if calls == 2:
                    # Duplicate IDs collapsing below min(total, max_items) also fail closed.
                    return httpx.Response(200, json={"chemical_ids": [123, 123], "total": 2})
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200, json=[{"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}]
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [
                        {
                            "ucid": "EP-1234567-B1",
                            "ipc_or_cpc_codes": ["A61K 31/616"],
                            "in_examples": True,
                            "pd": "2018-05-01",
                        }
                    ],
                },
            )
        return httpx.Response(
            404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
        )

    cache = LitmusCache(tmp_path / "short_struct.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r1 = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
        )
        assert r1.coverage.complete is False
        assert any("short_structure_search_response" in f.error for f in r1.coverage.failed_queries)

        r2 = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
        )
        assert r2.coverage.complete is False
        assert any("short_structure_search_response" in f.error for f in r2.coverage.failed_queries)

        r3 = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
        )
        assert r3.coverage.complete is True
        assert r3.status == "PRIOR_PATENT_EXEMPLIFIED"


def test_patent_corrupt_caches_and_non_notfound_404_recover_cleanly(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "corrupt_patents.db")
    now_iso = datetime.now(UTC).isoformat()
    _, parent_smi, _, _ = patents.standardize_single_api_parent(ASPIRIN_SMILES)

    # Corrupt cached structure search (bool total)
    cache.set_json(
        patents.SURECHEMBL_CACHE_NAMESPACE,
        f"struct:identical:{parent_smi}:thr=none:cap=50",
        {"ids": [], "total": True, "cached_at_utc": now_iso},
    )
    # Corrupt cached documents (invalid calendar date + bad schema)
    cache.set_json(
        patents.SURECHEMBL_CACHE_NAMESPACE,
        "docs:123:cap=100",
        {
            "num_found": 1,
            "docs": [{"patent_id": "EP1234567B1", "publication_date": "0000-00-00", "source": "surechembl", "url": "https://x"}],
            "cached_at_utc": now_iso,
        },
    )
    # Corrupt cached PubChem xrefs (bool total_count)
    cache.set_json(
        patents.PUBCHEM_PATENT_XREF_CACHE_NAMESPACE,
        f"xref:{ASPIRIN_IK}:cap=100",
        {"patent_ids": [], "total_count": True, "cached_at_utc": now_iso},
    )

    xref_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal xref_calls
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200, json=[{"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}]
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [
                        {
                            "ucid": "EP-1234567-B1",
                            "ipc_or_cpc_codes": ["A61K 31/616"],
                            "in_examples": True,
                            "pd": "2018-05-01",
                        }
                    ],
                },
            )
        if "/xrefs/PatentID/" in path:
            xref_calls += 1
            if xref_calls == 1:
                # Non-NotFound 404 JSON Fault MUST NOT be cached.
                return httpx.Response(
                    404,
                    json={"Fault": {"Code": "PUGREST.ServerBusy", "Message": "Try later"}},
                )
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No records"}},
            )
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r1 = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
        )
        assert r1.coverage.complete is False
        assert r1.status == "PRIOR_PATENT_EXEMPLIFIED"
        assert cache.get_json(patents.PUBCHEM_PATENT_XREF_CACHE_NAMESPACE, f"xref:{ASPIRIN_IK}:cap=100") is None

        r2 = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
        )
        assert r2.coverage.complete is True
        assert xref_calls == 2


def test_patent_parse_iso_date_strict_calendar_validation() -> None:
    for invalid in (
        None,
        True,
        False,
        12.34,
        "",
        "0000-00-00",
        "00000000",
        "2024-99-99",
        "2023-02-29",
        "2024-04-31",
        "2024-01-01xyz",
        "<date>20210514</date>",
    ):
        assert patents._parse_iso_date(invalid) is None

    assert patents._parse_iso_date("2024-02-29") == "2024-02-29"
    assert patents._parse_iso_date(20210514) == "2021-05-14"
    assert patents._parse_iso_date("2021-05-14T00:00:00Z") == "2021-05-14"


@pytest.mark.parametrize(
    ("section_text", "expected_level", "expected_status"),
    [
        ("Claims or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples or Claims", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims/Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and/or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims or Worked Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims or Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples or Description", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims or Prophetic Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Hypothetical Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Theoretical Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Paper Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Conceptual Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Predicted Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Constructive Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Unworked Example", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("In Silico Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic Examples and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Prophetic Examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Comparative Examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Examples", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims; Examples", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims, Examples", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("not in claims and examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("not in claims or examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("neither claims nor examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("claims and not in examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("claims but not examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
    ],
)
def test_patent_section_disjunction_and_prophetic_matrix(
    tmp_path: Path,
    section_text: str,
    expected_level: str,
    expected_status: str,
) -> None:
    rep = _run_patent_mock(
        tmp_path,
        [
            {
                "ucid": "EP-2000001-A1",
                "ipc_or_cpc_codes": ["A61K 31/616"],
                "section": section_text,
                "pd": "2019-01-01",
            }
        ],
    )
    assert rep.status == expected_status
    assert rep.exact_hits[0].documents[0].evidence_level == expected_level


def test_patent_affirmative_claim_evidence_flag_matrix(tmp_path: Path) -> None:
    # 1. in_claims_or_examples=True with explicit in_claims=False -> NEVER PRIOR_PATENT_CLAIMED
    r1 = _run_patent_mock(
        tmp_path / "f1",
        [
            {
                "ucid": "EP-3000001-A1",
                "ipc_or_cpc_codes": ["A61K 31/616"],
                "in_claims_or_examples": True,
                "in_claims": False,
                "pd": "2020-01-01",
            }
        ],
    )
    assert r1.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert r1.exact_hits[0].match_tier == "EXACT_PATENT_MENTIONED"
    assert r1.exact_hits[0].documents[0].evidence_level == "CLAIMS_OR_EXAMPLES"

    # 2. in_claims_or_examples=True with BOTH in_claims=False and in_examples=False -> False / UNKNOWN
    r2 = _run_patent_mock(
        tmp_path / "f2",
        [
            {
                "ucid": "EP-3000002-A1",
                "ipc_or_cpc_codes": ["A61K 31/616"],
                "in_claims_or_examples": True,
                "in_claims": False,
                "in_examples": False,
                "pd": "2020-01-01",
            }
        ],
    )
    assert r2.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert r2.exact_hits[0].documents[0].mentioned_in_claims_or_examples is False
    assert r2.exact_hits[0].documents[0].evidence_level == "UNKNOWN"

    # 3. in_claims_or_examples=True with in_claims=False and in_examples=True -> EXAMPLES / EXEMPLIFIED
    r3 = _run_patent_mock(
        tmp_path / "f3",
        [
            {
                "ucid": "EP-3000003-A1",
                "ipc_or_cpc_codes": ["A61K 31/616"],
                "in_claims_or_examples": True,
                "in_claims": False,
                "in_examples": True,
                "pd": "2020-01-01",
            }
        ],
    )
    assert r3.status == "PRIOR_PATENT_EXEMPLIFIED"
    assert r3.exact_hits[0].documents[0].evidence_level == "EXAMPLES"


def test_patent_per_version_attribution_and_per_version_pharma_eligibility(tmp_path: Path) -> None:
    # Case 1: Pharma A1 (bg, 2010) + Pharma B1 (ex, 2012, prio=2009) — both orders!
    doc_a1 = {
        "ucid": "EP-4000001-A1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "section": "background",
        "pd": "2010-03-01",
    }
    doc_b1 = {
        "ucid": "EP-4000001-B1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "in_examples": True,
        "pd": "2012-01-01",
        "priority_date": "2009-02-01",
    }
    r_fwd = _run_patent_mock(tmp_path / "c1_fwd", [doc_a1, doc_b1])
    r_rev = _run_patent_mock(tmp_path / "c1_rev", [doc_b1, doc_a1])
    assert r_fwd.model_dump() == r_rev.model_dump()
    assert r_fwd.status == "PRIOR_PATENT_EXEMPLIFIED"
    assert r_fwd.earliest_publication_date == "2010-03-01"
    assert r_fwd.earliest_pharma_priority_date == "2009-02-01"
    assert r_fwd.exact_hits[0].pharma_patent_count == 1
    by_pid = {d.patent_id: d for d in r_fwd.exact_hits[0].documents}
    assert by_pid["EP4000001B1"].publication_date == "2012-01-01"
    assert by_pid["EP4000001A1"].publication_date == "2010-03-01"
    assert by_pid["EP4000001B1"].earliest_stem_publication_date == "2010-03-01"
    assert by_pid["EP4000001A1"].earliest_stem_publication_date == "2010-03-01"

    # Case 2: Pharma A1 (bg) + Non-pharma C09B B1 (in_examples=True) — NEVER PRIOR_PATENT_EXEMPLIFIED!
    doc_pharma_bg = {
        "ucid": "EP-4000002-A1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "section": "background",
        "pd": "2010-03-01",
    }
    doc_nonpharma_ex = {
        "ucid": "EP-4000002-B1",
        "ipc_or_cpc_codes": ["C09B 1/00"],
        "in_examples": True,
        "pd": "2012-01-01",
    }
    r2_fwd = _run_patent_mock(tmp_path / "c2_fwd", [doc_pharma_bg, doc_nonpharma_ex])
    r2_rev = _run_patent_mock(tmp_path / "c2_rev", [doc_nonpharma_ex, doc_pharma_bg])
    assert r2_fwd.model_dump() == r2_rev.model_dump()
    assert r2_fwd.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert r2_fwd.exact_hits[0].match_tier == "EXACT_PATENT_MENTIONED"
    assert r2_fwd.earliest_publication_date == "2010-03-01"

    # Case 3: Older non-pharma A1 (1995) + Newer pharma B1 (2012) — non-pharma never skews pharma dates!
    doc_old_nonpharma = {
        "ucid": "EP-4000003-A1",
        "ipc_or_cpc_codes": ["C09B 1/00"],
        "in_examples": True,
        "pd": "1995-01-01",
        "priority_date": "1994-01-01",
    }
    doc_new_pharma = {
        "ucid": "EP-4000003-B1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "section": "background",
        "pd": "2012-01-01",
        "priority_date": "2011-01-01",
    }
    r3_fwd = _run_patent_mock(tmp_path / "c3_fwd", [doc_old_nonpharma, doc_new_pharma])
    r3_rev = _run_patent_mock(tmp_path / "c3_rev", [doc_new_pharma, doc_old_nonpharma])
    assert r3_fwd.model_dump() == r3_rev.model_dump()
    assert r3_fwd.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert r3_fwd.earliest_publication_date == "2012-01-01"
    assert r3_fwd.earliest_pharma_priority_date == "2011-01-01"

    # Case 4: Pharma A1 (bg) + Unknown-IPC B1 (in_examples=True) — unknown does not inherit pharma!
    doc_unk_ex = {
        "ucid": "EP-4000004-B1",
        "in_examples": True,
        "pd": "2012-01-01",
    }
    doc_ph_bg = {
        "ucid": "EP-4000004-A1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "section": "background",
        "pd": "2010-03-01",
    }
    r4 = _run_patent_mock(tmp_path / "c4", [doc_ph_bg, doc_unk_ex])
    assert r4.status == "EXACT_STRUCTURE_PATENT_MENTIONED"


def test_recover_cached_identity_smiles_uses_v2_namespaces_and_validates(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "id_v2.db")
    cache.set_json(
        CHEMBL_MOL_CACHE_NAMESPACE,
        "CHEMBL25",
        {"molecule_chembl_id": "CHEMBL25", "molecule_structures": {"canonical_smiles": ASPIRIN_SMILES}},
    )
    cache.set_json(
        PUBCHEM_PROP_CID_CACHE_NAMESPACE,
        "2244",
        {"CID": 2244, "SMILES": ASPIRIN_SMILES},
    )
    cache.set_json(
        PUBCHEM_PROP_IK_CACHE_NAMESPACE,
        ASPIRIN_IK,
        {"CID": 2244, "InChIKey": ASPIRIN_IK, "SMILES": ASPIRIN_SMILES},
    )
    cache.set_json(
        PUBCHEM_PROP_NAME_CACHE_NAMESPACE,
        "aspirin",
        {"CID": 2244, "SMILES": ASPIRIN_SMILES},
    )

    assert patents._recover_cached_identity_smiles(cache, "chembl_id", "chembl25") == ASPIRIN_SMILES
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "CID:2244") == ASPIRIN_SMILES
    assert patents._recover_cached_identity_smiles(cache, "inchikey", ASPIRIN_IK) == ASPIRIN_SMILES
    assert patents._recover_cached_identity_smiles(cache, "name", "Aspirin") == ASPIRIN_SMILES

    # Corrupt / mismatched v2 entries and legacy v1 entries return None cleanly.
    cache.set_json("pubchem_prop_name", "legacyonly", {"CID": 1, "SMILES": ASPIRIN_SMILES})
    assert patents._recover_cached_identity_smiles(cache, "name", "legacyonly") is None

    cache.set_json(CHEMBL_MOL_CACHE_NAMESPACE, "CHEMBL99", {"molecule_structures": ["not-dict"]})
    assert patents._recover_cached_identity_smiles(cache, "chembl_id", "CHEMBL99") is None

    cache.set_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, "999", {"CID": True, "SMILES": ASPIRIN_SMILES})
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "999") is None

    cache.set_json(
        PUBCHEM_PROP_IK_CACHE_NAMESPACE,
        "AAAAAAAAAAAAAAAAAAAAAAAAAA-A",
        {"InChIKey": ASPIRIN_IK, "SMILES": ASPIRIN_SMILES},
    )
    assert (
        patents._recover_cached_identity_smiles(cache, "inchikey", "AAAAAAAAAAAAAAAAAAAAAAAAAA-A")
        is None
    )


def test_patent_public_sdk_and_cli_boundary_validation(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "bounds.db")
    for bad_tan in (float("nan"), float("inf"), -0.1, 0.0, 1.1, True, False):
        with pytest.raises(ValueError, match="min_tanimoto"):
            patents.check_patent_prior_art(ASPIRIN_SMILES, min_tanimoto=bad_tan, cache=cache)
        with pytest.raises(ValueError, match="min_tanimoto"):
            patents.check_patent_prior_art_batch([], min_tanimoto=bad_tan, cache=cache)

    for bad_int in (True, False, 0, -1, 1.5, float("inf")):
        with pytest.raises(ValueError, match="max_patents_per_compound"):
            patents.check_patent_prior_art(
                ASPIRIN_SMILES, max_patents_per_compound=bad_int, cache=cache  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_patents_per_compound"):
            patents.check_patent_prior_art_batch(
                [], max_patents_per_compound=bad_int, cache=cache  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_candidate_structures"):
            patents.check_patent_prior_art(
                ASPIRIN_SMILES, max_candidate_structures=bad_int, cache=cache  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="retries"):
            patents.check_patent_prior_art(
                ASPIRIN_SMILES, retries=bad_int, cache=cache  # type: ignore[arg-type]
            )

    for bad_backoff in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="base_backoff"):
            patents.check_patent_prior_art(ASPIRIN_SMILES, base_backoff=bad_backoff, cache=cache)

    for bad_compound in ("", "   ", 123, True):
        with pytest.raises(ValueError):
            patents.check_patent_prior_art(bad_compound, cache=cache)  # type: ignore[arg-type]

    with pytest.raises(typer.BadParameter):
        patents.patents_cmd(compound=ASPIRIN_SMILES, min_tanimoto=float("nan"))
    with pytest.raises(typer.BadParameter):
        patents.patents_cmd(compound=ASPIRIN_SMILES, max_patents=0)


def test_patent_corrupt_docs_xref_and_chem_cache_poisoning_recovery(tmp_path: Path) -> None:
    now_iso = datetime.now(UTC).isoformat()
    doc_calls = 0
    xref_calls = 0

    def _healthy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal doc_calls, xref_calls
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200, json=[{"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}]
            )
        if path.endswith("/search/documents_for_structures"):
            doc_calls += 1
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [
                        {
                            "ucid": "EP-1234567-B1",
                            "ipc_or_cpc_codes": ["A61K 31/616"],
                            "in_examples": True,
                            "pd": "2018-05-01",
                        }
                    ],
                },
            )
        if "/xrefs/PatentID/JSON" in path:
            xref_calls += 1
            return httpx.Response(
                200, json={"InformationList": {"Information": [{"PatentID": ["EP1234567B1"]}]}}
            )
        return httpx.Response(404)

    base_doc = {
        "patent_id": "EP1234567B1",
        "ipc_or_cpc_codes": ["A61K 31/616"],
        "is_pharma_relevant": True,
        "mentioned_in_claims_or_examples": True,
        "evidence_level": "EXAMPLES",
        "source": "surechembl",
        "url": "https://www.surechembl.org/document/EP-1234567-B1",
        "also_in_bindingdb": False,
    }
    corrupt_docs_payloads: list[dict[str, Any]] = [
        {"num_found": 1, "docs": [{**base_doc, "patent_id": ""}], "cached_at_utc": now_iso},
        {"num_found": 1, "docs": [{**base_doc, "patent_id": "---"}], "cached_at_utc": now_iso},
        {"num_found": 2, "docs": [base_doc, base_doc], "cached_at_utc": now_iso},
        {
            "num_found": 1,
            "docs": [{**base_doc, "is_pharma_relevant": "yes"}],
            "cached_at_utc": now_iso,
        },
        {
            "num_found": 1,
            "docs": [{**base_doc, "mentioned_in_claims_or_examples": "yes"}],
            "cached_at_utc": now_iso,
        },
        {
            "num_found": 1,
            "docs": [{**base_doc, "also_in_bindingdb": 1}],
            "cached_at_utc": now_iso,
        },
        {
            "num_found": 1,
            "docs": [
                {
                    **base_doc,
                    "evidence_level": "CLAIMS",
                    "mentioned_in_claims_or_examples": False,
                }
            ],
            "cached_at_utc": now_iso,
        },
    ]
    with httpx.Client(transport=httpx.MockTransport(_healthy_handler)) as client:
        for idx, bad_docs in enumerate(corrupt_docs_payloads):
            doc_calls = 0
            cache = LitmusCache(tmp_path / f"corrupt_docs_{idx}.db")
            cache.set_json(patents.SURECHEMBL_CACHE_NAMESPACE, "docs:123:cap=100", bad_docs)
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
            assert doc_calls == 1, idx
            assert rep.coverage.complete is True, idx
            assert rep.status == "PRIOR_PATENT_EXEMPLIFIED", idx

        # Duplicate normalized IDs in PubChem patent xref cache must evict and refetch.
        xref_calls = 0
        cache_xref = LitmusCache(tmp_path / "corrupt_xref_dup.db")
        cache_xref.set_json(
            patents.PUBCHEM_PATENT_XREF_CACHE_NAMESPACE,
            f"xref:{ASPIRIN_IK}:cap=100",
            {
                "patent_ids": ["EP1234567A1", "EP-1234567-A1"],
                "total_count": 2,
                "cached_at_utc": now_iso,
            },
        )
        rep_xref = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache_xref
        )
        assert xref_calls == 1
        assert rep_xref.coverage.complete is True

        # Lowercase cached inchikey in surechembl chem:* must normalize uppercase and dedup with xref.
        cache_ik = LitmusCache(tmp_path / "chem_lower_ik.db")
        cache_ik.set_json(
            patents.SURECHEMBL_CACHE_NAMESPACE,
            "chem:123",
            {
                "record": {
                    "raw_id": "123",
                    "surechembl_id": "SCHEMBL123",
                    "smiles": ASPIRIN_SMILES,
                    "inchikey": ASPIRIN_IK.lower(),
                    "name": "Aspirin",
                },
                "cached_at_utc": now_iso,
            },
        )
        rep_ik = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache_ik
        )
        assert rep_ik.coverage.complete is True
        assert len(rep_ik.exact_hits) == 1
        assert rep_ik.unknown_relevance_patent_count == 0


def test_surechembl_duplicate_chemical_id_and_duplicate_ucid_order_invariance(
    tmp_path: Path,
) -> None:
    # Part A: Duplicate same-ucid rows merge deterministically regardless of row order.
    row_bg = {
        "ucid": "EP-1234567-B1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        "section": "background",
        "pd": "2012-01-01",
    }
    row_ex = {
        "ucid": "EP-1234567-B1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        "in_examples": True,
        "pd": "2012-01-01",
        "priority_date": "2009-02-01",
    }
    row_other = {
        "ucid": "US-9999999-A1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        "section": "background",
        "pd": "2015-01-01",
    }

    for tag, num_found, fwd_rows, rev_rows in (
        ("single", 1, [row_bg, row_ex], [row_ex, row_bg]),
        ("pair", 2, [row_bg, row_ex, row_other], [row_ex, row_bg, row_other]),
    ):
        reports = []
        for order_lbl, doc_rows in (("fwd", fwd_rows), ("rev", rev_rows)):

            def _doc_handler(
                request: httpx.Request,
                _rows: list[dict[str, Any]] = doc_rows,
                _nf: int = num_found,
            ) -> httpx.Response:
                path = request.url.path
                if path.endswith("/search/structure"):
                    body = json.loads(request.content.decode("utf-8"))
                    if body.get("struct_search_type") == "identical":
                        return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
                    return httpx.Response(200, json={"chemical_ids": [], "total": 0})
                if path.endswith("/chemical/id"):
                    return httpx.Response(
                        200,
                        json=[
                            {
                                "chemical_id": 123,
                                "smiles": ASPIRIN_SMILES,
                                "inchikey": ASPIRIN_IK,
                            }
                        ],
                    )
                if path.endswith("/search/documents_for_structures"):
                    return httpx.Response(200, json={"numFound": _nf, "docs": _rows})
                if "/xrefs/PatentID/JSON" in path:
                    return httpx.Response(
                        404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
                    )
                return httpx.Response(404)

            with httpx.Client(transport=httpx.MockTransport(_doc_handler)) as client:
                rep = patents.check_patent_prior_art(
                    ASPIRIN_SMILES,
                    include_analogs=False,
                    client=client,
                    cache=LitmusCache(tmp_path / f"dup_ucid_{tag}_{order_lbl}.db"),
                )
            reports.append(rep)
        rep_fwd, rep_rev = reports
        assert rep_fwd.model_dump() == rep_rev.model_dump()
        assert rep_fwd.status == "PRIOR_PATENT_EXEMPLIFIED"
        assert rep_fwd.earliest_pharma_priority_date == "2009-02-01"
        assert rep_fwd.coverage.complete is True

    # Part B: Duplicate chemical_id rows in /chemical/id fail closed and never cache.
    aspirin_row = {"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}
    ethanol_row = {"chemical_id": 123, "smiles": "CCO"}
    bad_smiles_row = {"chemical_id": 123, "smiles": "BAD[[["}

    dup_chem_reports = []
    for idx, chem_rows in enumerate(
        ([aspirin_row, ethanol_row], [ethanol_row, aspirin_row], [bad_smiles_row, aspirin_row])
    ):
        cache = LitmusCache(tmp_path / f"dup_chem_{idx}.db")

        def _dup_chem_handler(
            request: httpx.Request, _rows: list[dict[str, Any]] = chem_rows
        ) -> httpx.Response:
            path = request.url.path
            if path.endswith("/search/structure"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("struct_search_type") == "identical":
                    return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
                return httpx.Response(200, json={"chemical_ids": [], "total": 0})
            if path.endswith("/chemical/id"):
                return httpx.Response(200, json=_rows)
            if "/xrefs/PatentID/JSON" in path:
                return httpx.Response(
                    404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
                )
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_dup_chem_handler)) as client:
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
        assert rep.coverage.complete is False
        assert any(
            f.error == "duplicate_chemical_id_in_metadata_response"
            for f in rep.coverage.failed_queries
        )
        assert cache.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "chem:123") is None
        assert rep.exact_hits == []
        dup_chem_reports.append(rep)

    assert dup_chem_reports[0].status == dup_chem_reports[1].status


def test_patent_same_version_merge_isolates_pharma_and_breaks_ties_deterministically() -> None:
    # Part A: Non-pharma dates, title, assignee, and URL never leak into merged pharma version.
    doc_pharma = patents.PatentDocumentRef(
        patent_id="EP1234567B1",
        ipc_or_cpc_codes=["A61K 31/44"],
        is_pharma_relevant=True,
        evidence_level="SECTION_MENTION",
        priority_date="2011-01-01",
        publication_date="2012-01-01",
        title="Kinase inhibitor",
        applicant_or_assignee="PharmaCorp",
        source="surechembl",
        url="https://pharma.example/EP1234567B1",
    )
    doc_nonpharma = patents.PatentDocumentRef(
        patent_id="EP1234567B1",
        ipc_or_cpc_codes=["C09B 1/00"],
        is_pharma_relevant=False,
        evidence_level="EXAMPLES",
        mentioned_in_claims_or_examples=True,
        priority_date="1994-01-01",
        publication_date="1995-01-01",
        title="Textile dye pigment",
        applicant_or_assignee="DyeCorp",
        source="surechembl",
        url="https://dye.example/EP1234567B1",
    )
    merged_fwd = patents._merge_same_version_documents("EP1234567B1", [doc_pharma, doc_nonpharma])
    merged_rev = patents._merge_same_version_documents("EP1234567B1", [doc_nonpharma, doc_pharma])
    assert merged_fwd.model_dump() == merged_rev.model_dump()
    assert merged_fwd.is_pharma_relevant is True
    assert merged_fwd.evidence_level == "SECTION_MENTION"
    assert merged_fwd.priority_date == "2011-01-01"
    assert merged_fwd.publication_date == "2012-01-01"
    assert merged_fwd.title == "Kinase inhibitor"
    assert merged_fwd.applicant_or_assignee == "PharmaCorp"
    assert merged_fwd.url == "https://pharma.example/EP1234567B1"

    # Part B: Tied-key records differing on secondary metadata merge identically in both orders.
    tie_a = patents.PatentDocumentRef(
        patent_id="EP1234567B1",
        family_id="FAM1",
        title="Shared Title",
        applicant_or_assignee="CorpA",
        priority_date="2015-01-01",
        publication_date="2016-01-01",
        ipc_or_cpc_codes=["A61K 31/44"],
        is_pharma_relevant=True,
        mentioned_in_claims_or_examples=True,
        evidence_level="CLAIMS",
        source="surechembl",
        url="https://www.surechembl.org/document/EP-1234567-B1",
        also_in_bindingdb=False,
    )
    tie_b = patents.PatentDocumentRef(
        patent_id="EP1234567B1",
        family_id="FAM2",
        title="Shared Title",
        applicant_or_assignee="CorpB",
        priority_date="2015-01-01",
        publication_date="2016-01-01",
        ipc_or_cpc_codes=["A61P 35/00"],
        is_pharma_relevant=True,
        mentioned_in_claims_or_examples=True,
        evidence_level="CLAIMS",
        source="surechembl",
        url="https://www.surechembl.org/document/EP-1234567-B1",
        also_in_bindingdb=True,
    )
    tie_ab = patents._merge_same_version_documents("EP1234567B1", [tie_a, tie_b])
    tie_ba = patents._merge_same_version_documents("EP1234567B1", [tie_b, tie_a])
    assert tie_ab.model_dump() == tie_ba.model_dump()

    # Part C: Equal-length assignee tie-breaking is lexicographically deterministic.
    assert patents._extract_assignee({"pa": ["Acme Corp", "Beta Labs"]}) == patents._extract_assignee(
        {"pa": ["Beta Labs", "Acme Corp"]}
    )


@pytest.mark.parametrize(
    ("section_text", "expected_ev", "expected_status"),
    [
        # Parenthetical & comma modifiers on examples/claims -> SECTION_MENTION
        ("Examples (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Example 1 (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Example 1 (hypothetical)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (hypothetical)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (comparative)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (not worked)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (predicted)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples [prophetic]", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (not in claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (hypothetical) examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Comma, paren, pipe, and numbered slash disjunctions -> CLAIMS_OR_EXAMPLES
        ("Claims, or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims, and/or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (or Examples)", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples | Claims", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claim 1 / Example 1", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Example 1/Claim 1", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claim 1 / Example 2", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Disjunctions mixed with non-claim/example sections -> SECTION_MENTION
        ("Claims, Examples, or Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Example 1 / Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Example 1 / Description", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claim 1/Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims/Background or Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Non-claim/example noun modifiers -> SECTION_MENTION
        ("Background examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Description of claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prior art examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Comma, paren, except, and but-not self-negations -> SECTION_MENTION
        ("not in claims, examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("not (examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("not (claims or examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("examples, not worked examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("examples and description except examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("claims and background except claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("claims but not claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Mid-clause exclusion & trailing conjunction-negation edge cases
        ("Examples (excluded) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (without synthesis) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (outside scope) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (excluding data) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims (excluded) and Examples", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims and Examples (excluded)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        (
            "Claims and Examples (not worked) and not in claims",
            "SECTION_MENTION",
            "EXACT_STRUCTURE_PATENT_MENTIONED",
        ),
        # Positive preservation cases
        ("Claims (not in examples)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (not worked) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Description (Example 1)", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Example 1/2", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Description: Example 1", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims and Examples or Claims and Examples", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
    ],
)
def test_patent_section_parenthetical_slash_and_negation_edge_cases(
    tmp_path: Path,
    section_text: str,
    expected_ev: str,
    expected_status: str,
) -> None:
    doc = patents._parse_surechembl_doc(
        {"ucid": "EP-2000098-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": section_text}
    )
    assert doc is not None
    assert doc.evidence_level == expected_ev, section_text
    rep = _run_patent_mock(
        tmp_path,
        [{"ucid": "EP-2000098-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": section_text}],
    )
    assert rep.status == expected_status, section_text

    doc_none = patents._parse_surechembl_doc({"ucid": "EP-2000099-A1", "section": [None]})
    assert doc_none is not None
    assert doc_none.evidence_level == "UNKNOWN"


def test_patent_readonly_cache_live_recovery_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_iso = datetime.now(UTC).isoformat()
    ro_dir = tmp_path / "ro_cache"
    ro_dir.mkdir()
    ro_db = ro_dir / "patent.db"
    cache = LitmusCache(ro_db)
    _, parent_smi, _, _, _, _, _ = patents._normalize_query_structure(ASPIRIN_SMILES)
    cache.set_json(
        patents.SURECHEMBL_CACHE_NAMESPACE,
        f"struct:identical:{parent_smi}:thr=none:cap=50",
        {"ids": [], "total": True, "cached_at_utc": now_iso},
    )
    with contextlib.closing(sqlite3.connect(ro_db)) as con:
        con.execute("PRAGMA journal_mode=DELETE;")

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200, json=[{"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}]
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [
                        {
                            "ucid": "EP-1234567-B1",
                            "ipc_or_cpc_codes": ["A61K 31/616"],
                            "in_examples": True,
                            "pd": "2018-05-01",
                        }
                    ],
                },
            )
        if "/xrefs/PatentID/JSON" in path:
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
            )
        return httpx.Response(404)

    use_chmod = os.geteuid() != 0
    if use_chmod:
        ro_db.chmod(0o444)
        ro_dir.chmod(0o555)
    else:
        monkeypatch.setattr(
            cache,
            "set_json",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                sqlite3.OperationalError("attempt to write a readonly database")
            ),
        )
    try:
        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
        assert rep.coverage.complete is True
        assert rep.status == "PRIOR_PATENT_EXEMPLIFIED"
    finally:
        if use_chmod:
            ro_dir.chmod(0o755)
            ro_db.chmod(0o644)

    # Non-readonly SQLite OperationalError (e.g. locked writable DB) must still propagate.
    class _LockedPatentCache:
        db_path = tmp_path / "writable_pat.db"

        def set_json(self, _ns: str, _key: str, _payload: Any) -> None:
            raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        patents._cache_set_with_ttl(_LockedPatentCache(), "ns", "k", {"v": 1})  # type: ignore[arg-type]


def test_patent_batch_sdk_boundary_and_non_string_row_guards(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "batch_bounds.db")

    def _no_network(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not hit network")

    with httpx.Client(transport=httpx.MockTransport(_no_network)) as client:
        for bad_rows in ("CCO", b"CCO", {"query": ASPIRIN_SMILES}):
            with pytest.raises(ValueError, match="rows"):
                patents.check_patent_prior_art_batch(
                    bad_rows, client=client, cache=cache  # type: ignore[arg-type]
                )

        batch_non_str = patents.check_patent_prior_art_batch(
            [True, 123], client=client, cache=cache  # type: ignore[list-item]
        )
        assert batch_non_str.total == 2
        assert batch_non_str.rollup["incomplete_coverage"] == 2
        assert all(it.status == "INCOMPLETE_COVERAGE" for it in batch_non_str.items)
        assert all(it.error and "invalid_compound_query_type" in it.error for it in batch_non_str.items)

        batch_bad_src = patents.check_patent_prior_art_batch(
            [
                {"query": f"smiles:{ASPIRIN_SMILES}", "source_fields": "not-a-dict"},
                {"query": f"smiles:{ASPIRIN_SMILES}", "structure_warnings": "not-a-list"},
            ],
            client=client,
            cache=cache,
        )
        assert batch_bad_src.total == 2
        assert batch_bad_src.rollup["incomplete_coverage"] == 2
        assert batch_bad_src.items[0].error == "invalid_source_fields_type"
        assert batch_bad_src.items[1].error == "invalid_structure_warnings_type"


def test_surechembl_id_formatting_rejects_non_str_int_and_falsey_fallback(
    tmp_path: Path,
) -> None:
    for bad_id in (123.5, [{"a": 1}], [1, 2], {"a": 1}, True, False, None, "", "SCHEMBL", 0, -5):
        assert patents._format_surechembl_id(bad_id) is None, bad_id

    assert patents._format_surechembl_id(123) == ("123", "SCHEMBL123")
    assert patents._format_surechembl_id("SCHEMBL456") == ("456", "SCHEMBL456")

    # End-to-end /search/structure rejects float and explicit falsey chemical_id without fallback.
    for idx, bad_entry in enumerate(
        (123.5, {"chemical_id": False, "id": 123}, {"chemical_id": 0, "id": 123})
    ):
        cache = LitmusCache(tmp_path / f"bad_struct_id_{idx}.db")

        def _struct_handler(
            request: httpx.Request, _entry: Any = bad_entry
        ) -> httpx.Response:
            path = request.url.path
            if path.endswith("/search/structure"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("struct_search_type") == "identical":
                    return httpx.Response(200, json={"chemical_ids": [_entry], "total": 1})
                return httpx.Response(200, json={"chemical_ids": [], "total": 0})
            if "/xrefs/PatentID/JSON" in path:
                return httpx.Response(
                    404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
                )
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_struct_handler)) as client:
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
        assert rep.coverage.complete is False
        _, parent_smi, _, _, _, _, _ = patents._normalize_query_structure(ASPIRIN_SMILES)
        assert (
            cache.get_json(
                patents.SURECHEMBL_CACHE_NAMESPACE,
                f"struct:identical:{parent_smi}:thr=none:cap=50",
            )
            is None
        )

    # End-to-end /chemical/id rejects explicit falsey chemical_id without falling back to `id`.
    for idx, bad_chem in enumerate(
        (
            {"chemical_id": False, "id": 123, "smiles": ASPIRIN_SMILES},
            {"chemical_id": 0, "id": 123, "smiles": ASPIRIN_SMILES},
        )
    ):
        cache = LitmusCache(tmp_path / f"bad_chem_id_{idx}.db")

        def _chem_handler(
            request: httpx.Request, _row: dict[str, Any] = bad_chem
        ) -> httpx.Response:
            path = request.url.path
            if path.endswith("/search/structure"):
                body = json.loads(request.content.decode("utf-8"))
                if body.get("struct_search_type") == "identical":
                    return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
                return httpx.Response(200, json={"chemical_ids": [], "total": 0})
            if path.endswith("/chemical/id"):
                return httpx.Response(200, json=[_row])
            if "/xrefs/PatentID/JSON" in path:
                return httpx.Response(
                    404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
                )
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_chem_handler)) as client:
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
        assert rep.coverage.complete is False
        assert cache.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "chem:123") is None


def test_recover_cached_identity_smiles_leading_zero_cid_mismatch_and_whitespace(
    tmp_path: Path,
) -> None:
    cache = LitmusCache(tmp_path / "rec_edge.db")
    cache.set_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, "2244", {"CID": 2244, "SMILES": ASPIRIN_SMILES})
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "CID:002244") == ASPIRIN_SMILES
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "002244") == ASPIRIN_SMILES

    cache.set_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, "0", {"CID": 0, "SMILES": ASPIRIN_SMILES})
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "0") is None
    assert patents._recover_cached_identity_smiles(cache, "pubchem_cid", "CID:0") is None

    # Poisoned SMILES/InChIKey mismatch must be rejected.
    cache.set_json(
        PUBCHEM_PROP_IK_CACHE_NAMESPACE,
        ASPIRIN_IK,
        {"CID": 702, "InChIKey": ASPIRIN_IK, "SMILES": "CCO"},
    )
    assert patents._recover_cached_identity_smiles(cache, "inchikey", ASPIRIN_IK) is None

    # DL-Alanine stereoisomer mixture cached under its achiral connectivity key still recovers.
    dl_ala_smi = "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O"
    dl_ala_achiral_ik = "QNAYBMKLOCPYGJ-UHFFFAOYSA-N"
    cache.set_json(
        PUBCHEM_PROP_IK_CACHE_NAMESPACE,
        dl_ala_achiral_ik,
        {"CID": 602, "InChIKey": dl_ala_achiral_ik, "SMILES": dl_ala_smi},
    )
    assert (
        patents._recover_cached_identity_smiles(cache, "inchikey", dl_ala_achiral_ik) == dl_ala_smi
    )

    # Whitespace-padded compound name must strip before cache lookup.
    cache.set_json(
        PUBCHEM_PROP_NAME_CACHE_NAMESPACE, "aspirin", {"CID": 2244, "SMILES": ASPIRIN_SMILES}
    )
    assert patents._recover_cached_identity_smiles(cache, "name", "  Aspirin  ") == ASPIRIN_SMILES


def test_patent_date_xml_priority_blank_ipc_and_contradictory_flag_aliases() -> None:
    for bad_dt in (
        "2024-01-01 garbage",
        "2024-01-01T99:99:99Z",
        "2024-01-01T25:00:00Z",
        "2024-01-01 12:60:00",
        "2024-01-01T",
    ):
        assert patents._parse_iso_date(bad_dt) is None, bad_dt

    for good_dt in (
        "2024-01-01T12:30:45Z",
        "2024-01-01T12:30:45+02:00",
        "2024-01-01 08:15:00",
    ):
        assert patents._parse_iso_date(good_dt) == "2024-01-01", good_dt

    bare_xml_doc = {
        "priority_claims": (
            "<priority-claims>"
            "<priority-claim><date>20180320</date></priority-claim>"
            "<priority-claim><date>20170115</date></priority-claim>"
            "</priority-claims>"
        )
    }
    assert patents._extract_priority_date(bare_xml_doc) == "2017-01-15"

    assert patents.classify_patent_pharma_relevance(ipc_or_cpc_codes=["", "   "], title=None) is None
    assert (
        patents.classify_patent_pharma_relevance(ipc_or_cpc_codes=["", "C09B 1/00"], title=None)
        is False
    )

    assert patents._classify_claims_and_examples(
        {"mentioned_in_claims_or_examples": True, "in_claims_or_examples": False}
    ) == (False, "UNKNOWN")
    assert patents._classify_claims_and_examples(
        {"mentioned_in_claims_or_examples": False, "in_claims_or_examples": True}
    ) == (False, "UNKNOWN")


def test_literature_target_discovery_readonly_sqlite_refresh_false_and_lock_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    def _target_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "rest.uniprot.org" in url:
            return httpx.Response(
                200,
                json={
                    "primaryAccession": "P12345",
                    "proteinDescription": {
                        "recommendedName": {"fullName": {"value": "Synthetic Kinase"}}
                    },
                    "genes": [{"geneName": {"value": "SYNK1"}}],
                    "uniProtKBCrossReferences": [],
                },
            )
        if "/target.json" in url:
            return httpx.Response(
                200, json={"targets": [], "page_meta": {"total_count": 0, "next": None}}
            )
        if "pubchem.ncbi.nlm.nih.gov" in url:
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
            )
        if "eutils.ncbi.nlm.nih.gov" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": [], "count": "0"}})
        if "bindingdb.org" in url:
            return httpx.Response(200, text="")
        if url == literature.RCSB_SEARCH_URL:
            return httpx.Response(204)
        return httpx.Response(404)

    use_chmod = os.geteuid() != 0
    for case_name, preseed in (("empty_db", False), ("expired_bindingdb", True)):
        ro_dir = tmp_path / f"ro_target_{case_name}"
        ro_dir.mkdir()
        ro_db = ro_dir / "target.db"
        seed_cache = LitmusCache(ro_db)
        if preseed:
            seed_cache.set_json(
                "target_meta_v7",
                "P12345:homo sapiens",
                {
                    "name": "Synthetic Kinase",
                    "gene": "SYNK1",
                    "chembl_target_ids": [],
                    "pubchem_aids": [],
                    "omitted_aids": 0,
                    "pagination_caps": [],
                },
            )
            stale_ts = (datetime.now(UTC) - timedelta(days=30)).isoformat()
            seed_cache.set_json(
                "bindingdb_uniprot_v3",
                "bdb:P12345:10000000",
                {"rows": [], "cached_at_utc": stale_ts},
            )
        with contextlib.closing(sqlite3.connect(ro_db)) as con:
            con.execute("PRAGMA journal_mode=DELETE;")

        ro_cache = LitmusCache(ro_db)
        if use_chmod:
            ro_db.chmod(0o444)
            ro_dir.chmod(0o555)
        else:
            monkeypatch.setattr(
                ro_cache,
                "set_json",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    sqlite3.OperationalError("attempt to write a readonly database")
                ),
            )
        try:
            with httpx.Client(transport=httpx.MockTransport(_target_handler)) as client:
                rep = literature.audit_literature(
                    uniprot_id="P12345",
                    cache=ro_cache,
                    client=client,
                    refresh=False,
                )
            assert rep.coverage.complete is True, (case_name, rep.coverage.failed_queries)
            assert rep.coverage.failed_queries == []
        finally:
            if use_chmod:
                ro_dir.chmod(0o755)
                ro_db.chmod(0o644)

    # _RefreshBypassCache(bypass_reads=False) preserves reads, falls back on RO, re-raises locks.
    backing = LitmusCache(tmp_path / "proxy_backing.db")
    backing.set_json("ns", "existing", {"val": 1})
    proxy_no_bypass = literature._RefreshBypassCache(backing, bypass_reads=False)
    assert proxy_no_bypass.get_json("ns", "existing") == {"val": 1}

    class _LockedWritableCache:
        db_path = tmp_path / "locked_writable.db"

        def get_json(self, _ns: str, _key: str) -> Any | None:
            return None

        def set_json(self, _ns: str, _key: str, _payload: Any) -> None:
            raise sqlite3.OperationalError("database is locked")

    locked_proxy = literature._RefreshBypassCache(
        _LockedWritableCache(), bypass_reads=False  # type: ignore[arg-type]
    )
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        locked_proxy.set_json("ns", "k", {"v": 1})

    # Non-existent DB path inside a writable parent directory must NOT be classified as read-only.
    class _MissingDbCache:
        db_path = tmp_path / "does_not_exist_yet.db"

    unable_exc = sqlite3.OperationalError("unable to open database file")
    assert literature._is_readonly_sqlite_error(_MissingDbCache(), unable_exc) is False
    assert patents._is_readonly_sqlite_error(_MissingDbCache(), unable_exc) is False  # type: ignore[arg-type]


def test_pubpeer_non_error_envelopes_and_bindingdb_doi_write_read_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enable_pubpeer(monkeypatch)

    # Valid non-error envelopes (null/false error, null/empty errors) must be accepted.
    for idx, payload in enumerate(
        [
            {"status": "ok", "error": None, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "error": False, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "errors": None, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "errors": [], "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
        ]
    ):
        cache = LitmusCache(tmp_path / f"pp_ok_{idx}.db")

        def _ok_handler(
            _req: httpx.Request, _p: dict[str, Any] = payload
        ) -> httpx.Response:
            return httpx.Response(200, json=_p)

        with httpx.Client(transport=httpx.MockTransport(_ok_handler)) as client:
            res, err = literature.query_pubpeer_publication(
                doi=SAMPLE_DOI, client=client, cache=cache
            )
        assert err is None, payload
        assert res is not None
        assert res["pubpeer_comment_count"] == 2
        assert res["has_active_comments"] is True

    # Non-null / non-empty / numeric-0 / empty-string error fields must still fail closed.
    for idx, bad_payload in enumerate(
        [
            {"status": "ok", "error": "rate limit", "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "error": "", "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "error": True, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "error": 500, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "error": 0, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "errors": ["boom"], "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "errors": "bad", "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
            {"status": "ok", "errors": {}, "publications": [{"doi": SAMPLE_DOI, "total_comments": 2}]},
        ]
    ):
        cache = LitmusCache(tmp_path / f"pp_bad_{idx}.db")

        def _bad_handler(
            _req: httpx.Request, _p: dict[str, Any] = bad_payload
        ) -> httpx.Response:
            return httpx.Response(200, json=_p)

        with httpx.Client(transport=httpx.MockTransport(_bad_handler)) as client:
            res, err = literature.query_pubpeer_publication(
                doi=SAMPLE_DOI, client=client, cache=cache
            )
        assert res is None, bad_payload
        assert err is not None and err.error == "unexpected_pubpeer_schema"
        assert cache.get_json(literature.PUBPEER_CACHE_NAMESPACE, f"doi:{SAMPLE_DOI}") is None

    # BindingDB dataset DOIs in PubPeer item fields fail closed on write (matching read validator).
    for idx, bdb_item in enumerate(
        [
            {"doi": "10.7270/Q2TEST", "pmid": "111111", "total_comments": 2},
            {"DOI": "10.7270/Q2TEST", "pmid": "111111", "total_comments": 2},
            {"id": "10.7270/Q2TEST", "pmid": "111111", "total_comments": 2},
            {"doi": "US_PATENT_BDB:10.7270/Q2TEST", "pmid": "111111", "total_comments": 2},
        ]
    ):
        cache = LitmusCache(tmp_path / f"pp_bdb_{idx}.db")

        def _bdb_handler(
            _req: httpx.Request, _item: dict[str, Any] = bdb_item
        ) -> httpx.Response:
            return httpx.Response(200, json={"publications": [_item]})

        with httpx.Client(transport=httpx.MockTransport(_bdb_handler)) as client:
            res, err = literature.query_pubpeer_publication(
                pmid="111111", client=client, cache=cache
            )
        assert res is None, bdb_item
        assert err is not None and err.error == "pubpeer_identifier_mismatch"
        assert cache.get_json(literature.PUBPEER_CACHE_NAMESPACE, "pmid:111111") is None


def test_patent_section_unbalanced_nested_modifier_colon_and_recursion_guards(
    tmp_path: Path,
) -> None:
    matrix: list[tuple[str, str, str]] = [
        # Unbalanced parentheses preserve disjunction operators.
        ("((Claims or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("((Claims or Examples)", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("((Claims) or (Examples)", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("[Claims or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples | Claims", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("((Claims) | (Examples)", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claim 1 / Example 1", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("((Claim 1) / (Example 1)", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims, or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims and/or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims) (or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Nested parenthetical disjunctions preserve `or` / `and/or`.
        ("Claims (or (Examples))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (and/or (Examples))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (or (Claims))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims [or [Examples]]", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (or (Background (Examples)))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (or (Description (Claims)))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims ((or (Examples)))", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (or (Prophetic Examples))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (or (Examples (prophetic)))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims [or [Prophetic Examples]]", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (or (Background (not in examples)))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Modifier-prefixed and negation-phrase-prefixed parentheticals.
        ("Prophetic (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic [Examples]", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Prophetic) (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Hypothetical (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Comparative (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Unworked (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Simulated (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("In silico (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Non-(Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Reference (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Description and Not worked (Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Not worked (Examples)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        # Mid-clause exclusion & colon/dash subtitle modifiers + Unicode hyphen.
        ("Examples (without biological data) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (without data) & Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (excluding synthesis) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples (except worked) and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples without synthesis and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples outside scope and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: without synthesis and Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: prophetic description", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: comparative description", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: background (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not worked (description)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: hypothetical summary", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: in silico description", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: background; prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples - prophetic examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples - comparative examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples - hypothetical example 1", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("in\u2011silico examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Positive subtitle & colon-negation preservation.
        ("Description - Example 1", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims: not in examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples - prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic: Example 1", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
    ]
    for sec_text, exp_ev, _exp_status in matrix:
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000001-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_text}
        )
        assert doc is not None, sec_text
        assert doc.evidence_level == exp_ev, (sec_text, doc.evidence_level, exp_ev)

    # End-to-end check_patent_prior_art verification on representative status-critical cases.
    for idx, (sec_text, exp_status) in enumerate(
        [
            ("((Claims or Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("(Claims) (or Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("Claims (or (Examples))", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("Claims (or (Prophetic Examples))", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("Prophetic (Example 1)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("Claims and Not worked (Examples)", "PRIOR_PATENT_CLAIMED"),
            ("Examples: without synthesis and Claims", "PRIOR_PATENT_CLAIMED"),
            ("Examples: prophetic description", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("Examples - prophetic examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
            ("in\u2011silico examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ]
    ):
        case_dir = tmp_path / f"sec_e2e_{idx}"
        case_dir.mkdir()
        rep = _run_patent_mock(
            case_dir,
            [{"ucid": "EP-3000002-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_text}],
        )
        assert rep.status == exp_status, (sec_text, rep.status, exp_status)

    # Pathological colon chains and deep nesting never raise RecursionError and stay fast.
    for idx, (label, pathological, exp_ev, exp_status) in enumerate(
        [
            ("colon_chain", "a:" * 1000 + "claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
            ("deep_nested", "(claims " * 1000 + ")" * 1000, "CLAIMS", "PRIOR_PATENT_CLAIMED"),
            ("outer_parens", "(" * 1000 + "claims" + ")" * 1000, "CLAIMS", "PRIOR_PATENT_CLAIMED"),
            (
                "unbalanced_deep",
                "(" * 1000 + "claims or examples",
                "CLAIMS_OR_EXAMPLES",
                "EXACT_STRUCTURE_PATENT_MENTIONED",
            ),
            (
                "deep_veto",
                "claims " + "(background " * 100 + "not in claims" + ")" * 100,
                "SECTION_MENTION",
                "EXACT_STRUCTURE_PATENT_MENTIONED",
            ),
        ]
    ):
        t0 = time.perf_counter()
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000003-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": pathological}
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert doc is not None, label
        assert doc.evidence_level == exp_ev, (label, doc.evidence_level)
        assert elapsed_ms < 500.0, (label, elapsed_ms)
        case_dir = tmp_path / f"sec_patho_{idx}"
        case_dir.mkdir()
        rep = _run_patent_mock(
            case_dir,
            [{"ucid": "EP-3000003-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": pathological}],
        )
        assert rep.status == exp_status, (label, rep.status)


def test_patent_cache_read_strictness_docs_chem_and_blank_identity_recovery(
    tmp_path: Path,
) -> None:
    now_iso = datetime.now(UTC).isoformat()

    def _live_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/search/structure"):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("struct_search_type") == "identical":
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200,
                json=[{"chemical_id": 123, "smiles": ASPIRIN_SMILES, "inchikey": ASPIRIN_IK}],
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [
                        {
                            "ucid": "EP-1234567-B1",
                            "ipc_or_cpc_codes": ["A61K 31/44"],
                            "in_examples": True,
                            "pd": "2018-05-01",
                        }
                    ],
                },
            )
        if "/xrefs/PatentID/JSON" in path:
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}}
            )
        return httpx.Response(404)

    bad_doc_entries: list[dict[str, Any]] = [
        {
            "patent_id": "EP1234567B1",
            "evidence_level": "CLAIMS",
            "mentioned_in_claims_or_examples": None,
            "is_pharma_relevant": True,
            "source": "surechembl",
            "url": "https://www.surechembl.org/document/EP-1234567-B1",
        },
        {
            "patent_id": "EP1234567B1",
            "evidence_level": "CROSS_REFERENCE_ONLY",
            "mentioned_in_claims_or_examples": None,
            "is_pharma_relevant": True,
            "source": "surechembl",
            "url": "https://www.surechembl.org/document/EP-1234567-B1",
        },
        {
            "patent_id": "EP1234567B1",
            "evidence_level": "SECTION_MENTION",
            "mentioned_in_claims_or_examples": None,
            "is_pharma_relevant": True,
            "source": "surechembl",
            "url": "   ",
        },
    ]

    with httpx.Client(transport=httpx.MockTransport(_live_handler)) as client:
        for idx, bad_doc in enumerate(bad_doc_entries):
            cache = LitmusCache(tmp_path / f"strict_doc_{idx}.db")
            cache.set_json(
                patents.SURECHEMBL_CACHE_NAMESPACE,
                "docs:123:cap=100",
                {"num_found": 1, "docs": [bad_doc], "cached_at_utc": now_iso},
            )
            rep = patents.check_patent_prior_art(
                ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache
            )
            assert rep.coverage.complete is True
            assert rep.status == "PRIOR_PATENT_EXEMPLIFIED"
            assert rep.exact_hits[0].documents[0].evidence_level == "EXAMPLES"
            assert rep.exact_hits[0].documents[0].url.startswith("https://")

        # Mismatched surechembl_id when raw_id is omitted must be rejected and evicted.
        cache_sc = LitmusCache(tmp_path / "strict_chem_scid.db")
        cache_sc.set_json(
            patents.SURECHEMBL_CACHE_NAMESPACE,
            "chem:123",
            {
                "record": {
                    "surechembl_id": "SCHEMBL999",
                    "smiles": ASPIRIN_SMILES,
                    "inchikey": ASPIRIN_IK,
                },
                "cached_at_utc": now_iso,
            },
        )
        rep_sc = patents.check_patent_prior_art(
            ASPIRIN_SMILES, include_analogs=False, client=client, cache=cache_sc
        )
        assert rep_sc.coverage.complete is True
        assert rep_sc.exact_hits[0].surechembl_id == "SCHEMBL123"

    # Empty/whitespace lookup keys must never recover poisoned empty-key rows.
    cache_blank = LitmusCache(tmp_path / "blank_identity.db")
    cache_blank.set_json(
        PUBCHEM_PROP_IK_CACHE_NAMESPACE,
        "",
        {"CID": 2244, "InChIKey": "", "SMILES": ASPIRIN_SMILES},
    )
    cache_blank.set_json(
        CHEMBL_MOL_CACHE_NAMESPACE,
        "",
        {
            "molecule_chembl_id": "",
            "molecule_structures": {"canonical_smiles": ASPIRIN_SMILES},
        },
    )
    assert patents._recover_cached_identity_smiles(cache_blank, "inchikey", "") is None
    assert patents._recover_cached_identity_smiles(cache_blank, "inchikey", "   ") is None
    assert patents._recover_cached_identity_smiles(cache_blank, "chembl_id", "") is None
    assert patents._recover_cached_identity_smiles(cache_blank, "chembl_id", "   ") is None


def test_patent_iso_date_lowercase_z_and_bare_string_ipc_guard() -> None:
    assert patents._parse_iso_date("2024-01-01T12:00:00z") == "2024-01-01"
    assert patents._parse_iso_date("2024-01-01t12:00:00z") == "2024-01-01"
    assert patents._parse_iso_date("2024-01-01T12:00:00.123456789z") == "2024-01-01"
    assert patents._parse_iso_date("2023-02-29T12:00:00z") is None

    for bad_codes in ("A61K 31/44", b"A61K 31/44", bytearray(b"A61K 31/44")):
        with pytest.raises(ValueError, match="ipc_or_cpc_codes"):
            patents.classify_patent_pharma_relevance(
                ipc_or_cpc_codes=bad_codes  # type: ignore[arg-type]
            )


def test_patent_section_precedence_scoping_list_and_linear_perf(tmp_path: Path) -> None:
    section_cases: list[tuple[str | list[str], str, str]] = [
        # Prefix-qualified, nested, and separator-containing parentheticals.
        ("Prophetic examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic examples (Examples 1-5)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Comparative examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Hypothetical examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Unworked examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("In silico examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Reference examples (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Background (Example 1))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Description (Example 1))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (see (Example 1))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Hypothetical (synthetic (Example 1))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and not (in (claims))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Prophetic (section (Example 1))", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Not (in (Examples))", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Not (Background (Examples))", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Description and Not (Claims and (Examples))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Examples and (Claim 1))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (prophetic and not in claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (not worked, not in claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (prophetic; not in claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Examples (prophetic; not in claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (not in claims (prophetic))", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not (Claims; Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not (Examples; Claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Without (Claims; Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not (Claims but Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Description, Not (Claims, Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and not (claims; examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Not (Examples; Claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and Not (Claims or Examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Not (Examples or Claims)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Example 1, Example 2)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Example 1; Example 2)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Example 1 and Example 2)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Comparative (Example 1; Example 2)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Prophetic (Example 1 and Example 2)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Prophetic (Example 1, Example 2)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        # Post-modified, merged, and compound parentheticals.
        ("(Examples) (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples) (not worked)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples) (excluded)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples) (without synthesis)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Example 1), prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples); prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples) prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Example 1) not worked", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic, (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic; (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims and Examples) (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Claims or Examples) (not worked)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Description (Examples) (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (Examples) (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic biological assay description (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Description and not a worked biological synthesis (Example 1)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Examples (not in claims) (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and (Examples) (prophetic)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and (Examples) (not worked)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Prophetic examples (Example 1)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Prophetic biological assay description (Example 1)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("(Examples) except claims", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("(Claims) not in examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims (prophetic example)", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        # List-form sections, comma-before-colon precedence, and colon-local suppression.
        (["Examples: prophetic", "Claims"], "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: prophetic, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples - prophetic, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: without synthesis, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: not worked, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Background: prior art; Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Background: prior art", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: prophetic; Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Examples: prophetic", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Examples - prophetic", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims\nExamples: prophetic", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Prophetic: Example 1; Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Examples: not worked", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: not worked; Claims: 1-5", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: prophetic; Claims: 1-5", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        (["Claims", "Background - prior art"], "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: 1, 2, not worked, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Examples: 1a, 2b, not worked, Claims", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        (["Claims: excluded", "Examples"], "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Examples; Description - comparative", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims; Examples: not in claims", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Background - prior art; Claims and Examples", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims: 1-5, Examples: 1-3", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Examples: 1a, 2b, Claims", "CLAIMS_AND_EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Examples: 1, 2, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1, 2, 3 (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1a, 2b, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1A, 2B (prophetic)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1a-1c, 2a-2c, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: prophetic, comparative", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: Claim 1 or Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: worked or prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not in claims, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not in claims; prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, not in claims, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, not in claims, not worked", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples; not in claims; not worked", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims, Examples, not in claims, prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: not in prophetic examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Background, not in examples, prophetic", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims: 1 or 2", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims: not in examples or description", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        # Leading disjunctions and active negation across disjunction operators.
        ("Claims; or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims; and/or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims\nor Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims - or Examples", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        (["Claims", "or Examples"], "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        (["Claims", "or", "Examples"], "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: Claim 1 or Example 1", "CLAIMS_OR_EXAMPLES", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims; or Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples; or Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims, or Examples, Background", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims; Examples; or prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("or Claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims or", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        (["Claims", "or"], "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and not in claims or examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and not in examples or claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and Not (Claims or Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples except claims or examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and not in claims/examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and not in claims | examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples except claims | examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples; not in claims | examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not (Claims) | Examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims; Examples and not in claims or examples", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        # Double exclusions, contrast modifiers, and mid-clause negations.
        ("claims and examples (excluded) except claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (excluded) except claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (without synthesis) except claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples (without synthesis) without claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Background not in claims", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples not in claims and not worked", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples but prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples but not worked", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, but prophetic", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Examples (except claims, examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (and not in claims, examples)", "SECTION_MENTION", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims; Examples but not worked", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Claims; but not examples", "CLAIMS", "PRIOR_PATENT_CLAIMED"),
        ("Not in claims but in examples", "EXAMPLES", "PRIOR_PATENT_EXEMPLIFIED"),
    ]
    for sec_val, exp_ev, _exp_status in section_cases:
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000010-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_val}
        )
        assert doc is not None, sec_val
        assert doc.evidence_level == exp_ev, (sec_val, doc.evidence_level, exp_ev)

    # End-to-end status checks across escalation-sensitive and preservation cases.
    e2e_cases: list[tuple[str | list[str], str]] = [
        ("Prophetic examples (Example 1)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Prophetic (Background (Example 1))", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and not (in (claims))", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and Not (in (Examples))", "PRIOR_PATENT_CLAIMED"),
        ("Examples (prophetic and not in claims)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not (Claims; Examples)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and Not (Claims or Examples)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("(Examples) (prophetic)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims and (Examples) (not worked)", "PRIOR_PATENT_CLAIMED"),
        (["Examples: prophetic", "Claims"], "PRIOR_PATENT_CLAIMED"),
        (["Claims: excluded", "Examples"], "PRIOR_PATENT_EXEMPLIFIED"),
        ("Background: prior art; Claims", "PRIOR_PATENT_CLAIMED"),
        ("Background - prior art; Claims and Examples", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Examples: prophetic; Claims", "PRIOR_PATENT_CLAIMED"),
        ("Claims; Examples: not in claims", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims; or Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims, or Examples, Background", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("claims and examples (excluded) except claims", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples and not in claims | examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not in claims, prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1a, 2b, prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
    ]
    for idx, (sec_val, exp_status) in enumerate(e2e_cases):
        case_dir = tmp_path / f"sec_prec_e2e_{idx}"
        case_dir.mkdir()
        rep = _run_patent_mock(
            case_dir,
            [{"ucid": "EP-3000011-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_val}],
        )
        assert rep.status == exp_status, (sec_val, rep.status, exp_status)

    # Strict O(N) CPU-time guards on deep and repetitive pathological inputs.
    perf_cases: list[tuple[str, str, str]] = [
        ("nested_comma_3000", "(a, " * 3000 + "prophetic" + ")" * 3000, "SECTION_MENTION"),
        ("nested_semi_3000", "(a; " * 3000 + "prophetic" + ")" * 3000, "SECTION_MENTION"),
        ("nested_colon_3000", "(a: " * 3000 + "prophetic" + ")" * 3000, "SECTION_MENTION"),
        ("prefix_not_1000", "not " + "(" * 1000 + "claims; examples" + ")" * 1000, "SECTION_MENTION"),
        ("nested_not_1000", "not (" * 1000 + "claims; examples" + ")" * 1000, "SECTION_MENTION"),
        ("multi_excl_3000", "Examples " + "without x " * 3000 + "except claims", "SECTION_MENTION"),
        ("multi_not_3000", "Claims " + "not worked " * 3000 + "not in claims", "SECTION_MENTION"),
        ("multi_neg_mod_1500", "Examples" + ", not in claims" * 1500 + ", prophetic" * 1500, "SECTION_MENTION"),
        ("semi_claims_1000", "Claims; " * 1000, "CLAIMS"),
        ("comma_claims_1000", "Claims, " * 1000, "CLAIMS"),
    ]
    for label, payload, exp_ev in perf_cases:
        t0 = time.process_time()
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000012-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": payload}
        )
        cpu_ms = (time.process_time() - t0) * 1000.0
        assert doc is not None, label
        assert doc.evidence_level == exp_ev, (label, doc.evidence_level, exp_ev)
        assert cpu_ms < 500.0, (label, cpu_ms)


def test_patent_section_colon_continuations_paren_separators_and_linear_regex_guards(
    tmp_path: Path,
) -> None:
    section_cases: list[tuple[str | list[str], str]] = [
        # Colon subtitle comma continuations, enumerations, and order-invariant disjunctions.
        ("Examples: 1.1, 1.2, prophetic", "SECTION_MENTION"),
        ("Examples: I, II, prophetic", "SECTION_MENTION"),
        ("Examples: A, B, prophetic", "SECTION_MENTION"),
        ("Examples: A1, B2, prophetic", "SECTION_MENTION"),
        ("Examples: 10, 12aa, prophetic", "SECTION_MENTION"),
        ("Examples: compound 1, compound 2, prophetic", "SECTION_MENTION"),
        ("Examples: compound 1, compound 2, not worked", "SECTION_MENTION"),
        ("Examples: synthesis, biology, prophetic", "SECTION_MENTION"),
        ("Examples: scheme 1, scheme 2, prophetic", "SECTION_MENTION"),
        ("Section: Examples: 1.1, 1.2, prophetic", "SECTION_MENTION"),
        ("Claims: 1.1, 1.2, excluded", "SECTION_MENTION"),
        ("Claims: A, B, excluded", "SECTION_MENTION"),
        ("Claims: composition, method, excluded", "SECTION_MENTION"),
        ("Claims: method, use, not claimed", "SECTION_MENTION"),
        ("Claims: compound I, compound II, excluded", "SECTION_MENTION"),
        ("Examples: 1.1, 1.2, prophetic, Claims", "CLAIMS"),
        ("Claims; Examples: 1.1, 1.2, prophetic", "CLAIMS"),
        ("Examples: compound 1, compound 2, prophetic; Claims", "CLAIMS"),
        ("Claims: method, use, excluded, Examples", "EXAMPLES"),
        ("Examples, Claims: 1 or 2", "CLAIMS_AND_EXAMPLES"),
        ("Claims, Examples: 1 or 2", "CLAIMS_AND_EXAMPLES"),
        ("Claims: 1-5, Examples: 1 or 2", "CLAIMS_AND_EXAMPLES"),
        ("Claims, Description: synthesis or assay", "CLAIMS"),
        ("Claims, Examples: worked or prophetic", "CLAIMS"),
        ("Claims, Examples: prophetic or comparative", "CLAIMS"),
        ("Claims, Examples: not worked or prophetic", "CLAIMS"),
        ("Claims, Background: A or B", "CLAIMS"),
        ("Claims: 1, 2 or 3", "CLAIMS"),
        ("Claims: 1, 2, or 3", "CLAIMS"),
        ("Claims: 1, 2, 3, or 4", "CLAIMS"),
        ("Claims: composition, method, or use", "CLAIMS"),
        ("Examples: 1, 2 or 3", "EXAMPLES"),
        ("Examples: 1, 2, or 3", "EXAMPLES"),
        ("Examples: 1, 2, 3, or 4", "EXAMPLES"),
        ("Examples: 1a, 2b, or 3c", "EXAMPLES"),
        ("Claims: 1, 2, or Examples", "CLAIMS_OR_EXAMPLES"),
        ("Claims: 1, 2, or Background", "SECTION_MENTION"),
        ("Claims: 1, 2, or prophetic", "SECTION_MENTION"),
        ("Examples: 1, 2, or prophetic", "SECTION_MENTION"),
        ("Claims: 1, 2, or", "SECTION_MENTION"),
        # Mixed separator, leading/parenthesized negation, and standalone list-connective merges.
        ("Examples, not in claims; prophetic", "SECTION_MENTION"),
        ("Examples, not in claims; not worked", "SECTION_MENTION"),
        (["Examples, not in claims", "prophetic"], "SECTION_MENTION"),
        ("Examples, not in claims but prophetic", "SECTION_MENTION"),
        ("Not in claims; prophetic; Examples", "SECTION_MENTION"),
        (["Not in claims", "prophetic", "Examples"], "SECTION_MENTION"),
        ("Examples, (not in claims), prophetic", "SECTION_MENTION"),
        ("Examples; (not in claims); prophetic", "SECTION_MENTION"),
        ("Examples and (not in claims) and prophetic", "SECTION_MENTION"),
        ("Examples, and not in claims, prophetic", "SECTION_MENTION"),
        (["Claims", "and", "not worked"], "SECTION_MENTION"),
        (["Examples", "and", "prophetic"], "SECTION_MENTION"),
        (["Claims", "but", "not worked"], "SECTION_MENTION"),
        (["Claims", "but", "prophetic"], "SECTION_MENTION"),
        (["Claims", "&", "not worked"], "SECTION_MENTION"),
        (["Claims", "and", "Examples", "not worked"], "CLAIMS"),
        (["Examples", "and", "not worked", "Claims"], "CLAIMS"),
        # Non-CE parenthetical separator neutralization and controls.
        ("Claims (independent or dependent)", "CLAIMS"),
        ("Claims (composition or method)", "CLAIMS"),
        ("Examples (in vitro or in vivo)", "EXAMPLES"),
        ("Examples (salt or free base)", "EXAMPLES"),
        ("Claims (1 or 2)", "CLAIMS"),
        ("Examples (1 or 2)", "EXAMPLES"),
        ("Claims (1-5, or 6-10)", "CLAIMS"),
        ("Examples (1-3, or 4-6)", "EXAMPLES"),
        ("Claims (method | composition)", "CLAIMS"),
        ("Examples (synthesis | biology)", "EXAMPLES"),
        ("Claims (compound A and/or B)", "CLAIMS"),
        ("Claims (markush or specific)", "CLAIMS"),
        ("Claims and Examples (prophetic or comparative)", "CLAIMS"),
        ("Claims and Examples (prophetic | comparative)", "CLAIMS"),
        ("Claims and Examples (prophetic / comparative)", "CLAIMS"),
        ("Claims and Examples (not worked or prophetic)", "CLAIMS"),
        ("Claims and Examples (without synthesis or assay)", "CLAIMS"),
        ("Claims and Examples (synthesis or assay)", "CLAIMS_AND_EXAMPLES"),
        ("Examples (synthesis and prophetic description)", "SECTION_MENTION"),
        ("Examples (synthesis and comparative background)", "SECTION_MENTION"),
        ("Claims (or Background)", "SECTION_MENTION"),
        ("Claims (or Examples)", "CLAIMS_OR_EXAMPLES"),
        ("Claims (background or description)", "SECTION_MENTION"),
        ("Examples (prophetic or comparative)", "SECTION_MENTION"),
        # Symmetric post-negation modifier checks and pre-modified negated controls.
        ("Examples: not in claims, comparative", "SECTION_MENTION"),
        ("Examples: not in claims; comparative", "SECTION_MENTION"),
        ("Examples: not in claims (comparative)", "SECTION_MENTION"),
        ("Examples: not in claims, reference", "SECTION_MENTION"),
        ("Examples: not in claims (reference)", "SECTION_MENTION"),
        ("Examples: not in claims, prior", "SECTION_MENTION"),
        ("Examples: not in claims (prior)", "SECTION_MENTION"),
        ("Examples (not in claims (comparative))", "SECTION_MENTION"),
        ("Examples (not in claims (reference))", "SECTION_MENTION"),
        ("Claims: not in examples, prophetic", "SECTION_MENTION"),
        ("Claims: not in examples, comparative", "SECTION_MENTION"),
        ("Claims: not in examples, hypothetical", "SECTION_MENTION"),
        ("Claims: not in examples; prophetic", "SECTION_MENTION"),
        ("Claims: not in examples (prophetic)", "SECTION_MENTION"),
        ("Claims (not in examples (prophetic))", "SECTION_MENTION"),
        ("Examples except claims (comparative)", "SECTION_MENTION"),
        ("Claims without examples (prophetic)", "SECTION_MENTION"),
        ("Claims: not in prophetic examples", "CLAIMS"),
        ("Claims: not in comparative examples", "CLAIMS"),
        ("Claims (not in prophetic examples)", "CLAIMS"),
        ("Examples: not in comparative claims", "EXAMPLES"),
        ("Examples: not in prior claims", "EXAMPLES"),
        ("Examples (not in comparative claims)", "EXAMPLES"),
        # Parenthesized and pipe colon subtitle disjunctions.
        ("Examples: (Example 1 or Background)", "SECTION_MENTION"),
        ("Examples: (Example 1 / Background)", "SECTION_MENTION"),
        ("Examples: (Example 1 | Background)", "SECTION_MENTION"),
        ("Claims: (Claim 1 or Description)", "SECTION_MENTION"),
        ("Claims: (Claim 1 / Abstract)", "SECTION_MENTION"),
        ("Claims: (Claim 1 | Background)", "SECTION_MENTION"),
        ("Examples: ((Example 1 or Background))", "SECTION_MENTION"),
        ("Examples: (Example 1; or Background)", "SECTION_MENTION"),
        ("Examples: (Example 1 or Claim 1)", "CLAIMS_OR_EXAMPLES"),
        ("Claims: (Claim 1 | Example 1)", "CLAIMS_OR_EXAMPLES"),
        ("Claims: (Claim 1 or Claim 2)", "CLAIMS"),
        ("Examples: (Example 1 or Example 2)", "EXAMPLES"),
        # Post-modified non-negated CE subjects and self-veto controls.
        ("Claims but Examples not worked", "CLAIMS"),
        ("Claims but Examples excluded", "CLAIMS"),
        ("Claims but Examples without synthesis", "CLAIMS"),
        ("Claims but Examples (not worked)", "CLAIMS"),
        ("Claims but Examples (excluded)", "CLAIMS"),
        ("Claims but Examples: prophetic", "CLAIMS"),
        ("Claims but Examples, prophetic", "CLAIMS"),
        ("Claims but Examples - prophetic", "CLAIMS"),
        ("Claims (Examples excluded)", "CLAIMS"),
        ("Claims (Example 1 excluded)", "CLAIMS"),
        ("Claims (Example 1 without synthesis)", "CLAIMS"),
        ("Claims (Example 1 not worked)", "CLAIMS"),
        ("Claims (Example 1, prophetic)", "CLAIMS"),
        ("Claims (Example 1: prophetic)", "CLAIMS"),
        ("Claims (Example 1; prophetic)", "CLAIMS"),
        ("Claims (Example 1 - prophetic)", "CLAIMS"),
        ("Claims (Example 1 (not worked))", "CLAIMS"),
        ("Claims: Examples excluded", "CLAIMS"),
        ("Claims: Examples not worked", "CLAIMS"),
        ("Claims: Examples without synthesis", "CLAIMS"),
        ("Claims: Example 1 (not worked)", "CLAIMS"),
        ("Claims: Example 1, not worked", "CLAIMS"),
        ("Claims and Examples but Examples not worked", "CLAIMS"),
        ("Examples (Claims not worked)", "EXAMPLES"),
        ("Examples but Claims excluded", "EXAMPLES"),
        ("Claims but Claim 1 not worked", "SECTION_MENTION"),
        ("Claims but Claims excluded", "SECTION_MENTION"),
        ("Examples but Examples not worked", "SECTION_MENTION"),
        ("Examples but Example 1: prophetic", "SECTION_MENTION"),
        ("Examples (Example 1, prophetic)", "SECTION_MENTION"),
        ("Claims (Claim 1, not worked)", "SECTION_MENTION"),
        ("Claims: Claim 1, not worked", "SECTION_MENTION"),
        ("Examples (not in claims and not worked)", "SECTION_MENTION"),
        ("Examples but not in claims and not worked", "SECTION_MENTION"),
        ("Examples: not in claims, not worked", "SECTION_MENTION"),
        # Pipe and leading-disjunction clause boundaries.
        ("Examples: not worked, Claims | Claims", "CLAIMS"),
        ("Background: without synthesis, Claims | Claims", "CLAIMS"),
        ("Examples: not worked, Claims; or Claims", "CLAIMS"),
        ("Examples: not worked, Claims | Examples", "CLAIMS_OR_EXAMPLES"),
        ("Examples and not in claims | examples", "SECTION_MENTION"),
    ]
    for sec_val, exp_ev in section_cases:
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000020-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_val}
        )
        assert doc is not None, sec_val
        assert doc.evidence_level == exp_ev, (sec_val, doc.evidence_level, exp_ev)

    e2e_cases: list[tuple[str | list[str], str]] = [
        ("Examples: 1.1, 1.2, prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: compound 1, compound 2, prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: method, use, not claimed", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: 1.1, 1.2, prophetic, Claims", "PRIOR_PATENT_CLAIMED"),
        ("Examples, Claims: 1 or 2", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims, Examples: prophetic or comparative", "PRIOR_PATENT_CLAIMED"),
        ("Claims: 1, 2, or 3", "PRIOR_PATENT_CLAIMED"),
        ("Examples: 1a, 2b, or 3c", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Claims: 1, 2, or Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: 1, 2, or prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, not in claims; prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        (["Examples, not in claims", "prophetic"], "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Not in claims; prophetic; Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples, (not in claims), prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        (["Claims", "and", "not worked"], "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims (independent or dependent)", "PRIOR_PATENT_CLAIMED"),
        ("Claims and Examples (prophetic or comparative)", "PRIOR_PATENT_CLAIMED"),
        ("Examples (synthesis and prophetic description)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not in claims, comparative", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: not in examples, prophetic", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: not in prophetic examples", "PRIOR_PATENT_CLAIMED"),
        ("Examples: not in comparative claims", "PRIOR_PATENT_EXEMPLIFIED"),
        ("Examples: (Example 1 or Background)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims: (Claim 1 | Background)", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Claims but Examples not worked", "PRIOR_PATENT_CLAIMED"),
        ("Claims (Example 1, prophetic)", "PRIOR_PATENT_CLAIMED"),
        ("Claims: Example 1, not worked", "PRIOR_PATENT_CLAIMED"),
        ("Claims but Claim 1 not worked", "EXACT_STRUCTURE_PATENT_MENTIONED"),
        ("Examples: not worked, Claims | Claims", "PRIOR_PATENT_CLAIMED"),
        ("Examples: not worked, Claims | Examples", "EXACT_STRUCTURE_PATENT_MENTIONED"),
    ]
    for idx, (sec_val, exp_status) in enumerate(e2e_cases):
        case_dir = tmp_path / f"sec_cont_e2e_{idx}"
        case_dir.mkdir()
        rep = _run_patent_mock(
            case_dir,
            [{"ucid": "EP-3000021-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": sec_val}],
        )
        assert rep.status == exp_status, (sec_val, rep.status, exp_status)

    perf_cases: list[tuple[str, str, str]] = [
        ("trailing_conj_not_worked_3000", "Claims " + "and " * 3000 + "x not worked", "SECTION_MENTION"),
        ("trailing_conj_amp_3000", "Claims " + "& " * 3000 + "x except claims", "SECTION_MENTION"),
        ("trailing_conj_and_3000", "Claims " + "and " * 3000 + "x except claims", "SECTION_MENTION"),
        ("spaced_dash_spaces_12000", "a" + " " * 12000 + "b", "SECTION_MENTION"),
        ("spaced_dash_spaces_slash_12000", "a" + " " * 12000 + "/b", "SECTION_MENTION"),
        ("spaced_dash_newlines_12000", "a" + "\n" * 12000 + "b", "SECTION_MENTION"),
        ("comma_preserve_3000", "Examples, not in claims" + "; prophetic" * 3000, "SECTION_MENTION"),
        ("colon_cont_3000", "Examples: 1.1" + ", 1.2" * 3000 + ", prophetic", "SECTION_MENTION"),
        ("non_ce_paren_or_3000", "Claims (" + "a or " * 3000 + "b)", "CLAIMS"),
        ("nested_paren_or_3000", "Claims " + "(a or " * 3000 + "b" + ")" * 3000, "CLAIMS"),
    ]
    for label, payload, exp_ev in perf_cases:
        t0 = time.process_time()
        doc = patents._parse_surechembl_doc(
            {"ucid": "EP-3000022-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": payload}
        )
        cpu_ms = (time.process_time() - t0) * 1000.0
        assert doc is not None, label
        assert doc.evidence_level == exp_ev, (label, doc.evidence_level, exp_ev)
        assert cpu_ms < 500.0, (label, cpu_ms)
