"""Offline deterministic and live canary tests for literature and cell-line provenance auditing."""

from __future__ import annotations

import asyncio
import csv
import importlib.resources
import json
import os
import stat
import tomllib
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit import forensics, literature
from litmus_bio.audit.literature import (
    CROSSREF_CACHE_NAMESPACE,
    PUBPEER_CACHE_NAMESPACE,
    CellLineFlag,
    LiteratureIntegrityReport,
    audit_literature,
    is_bindingdb_dataset_doi,
    load_iclac_register,
    match_cell_line_against_iclac,
    normalize_doi,
    normalize_pmid,
    query_crossref_work,
    resolve_iclac_register_path,
)
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    PdbCoCrystalHit,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.benchmark.baselines import check_benchmark_shortcuts
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.mcp_server import mcp


@pytest.fixture
def pubpeer_devkey(monkeypatch: pytest.MonkeyPatch) -> str:
    """Configure a deterministic dummy PubPeer devkey for mocked HTTP tests."""
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "unit-test-devkey")
    return "unit-test-devkey"


def _make_evidence(
    *,
    source: str = "chembl",
    assay_id: str = "CHEMBL1001",
    assay_name: str | None = "Biochemical inhibition assay",
    doi: str | None = None,
    pmid: str | None = None,
    patent_id: str | None = None,
    chembl_document_id: str | None = None,
    cell_name: str | None = None,
    cell_chembl_id: str | None = None,
) -> AssayEvidenceItem:
    return AssayEvidenceItem(
        source=source,  # type: ignore[arg-type]
        assay_id=assay_id,
        assay_name=assay_name,
        relationship="EXACT_STEREO",
        outcome="Active",
        doi=doi,
        pmid=pmid,
        patent_id=patent_id,
        chembl_document_id=chembl_document_id,
        cell_name=cell_name,
        cell_chembl_id=cell_chembl_id,
        url=f"https://example.org/assay/{assay_id}",
    )


def _crossref_ok_payload(
    *,
    doi: str | None = None,
    title: str = "Potent small-molecule inhibitors of target enzyme",
    journal: str = "Journal of Medicinal Chemistry",
    year: int = 2021,
    update_to: list[dict[str, Any]] | None = None,
    updated_by: list[dict[str, Any]] | None = None,
    relation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "title": [title],
        "container-title": [journal],
        "published": {"date-parts": [[year, 4, 15]]},
        "relation": relation or {},
    }
    if doi is not None:
        msg["DOI"] = doi
    if update_to is not None:
        msg["update-to"] = update_to
    if updated_by is not None:
        msg["updated-by"] = updated_by
    return {"status": "ok", "message": msg}


def _doi_from_crossref_url(url: str) -> str:
    import urllib.parse

    return urllib.parse.unquote(url.split("api.crossref.org/works/", 1)[1].split("?", 1)[0])


def test_doi_pmid_normalization_sici_preservation_and_bindingdb_skip(tmp_path: Path) -> None:
    for expected_field in (
        "doi",
        "pmid",
        "patent_id",
        "chembl_document_id",
        "cell_name",
        "cell_chembl_id",
    ):
        assert expected_field in AssayEvidenceItem.model_fields
    assert normalize_doi("https://doi.org/10.1038/S41586-020-00001-X") == "10.1038/s41586-020-00001-x"
    assert normalize_doi("DOI: 10.1021/acs.jmedchem.1c00001.") == "10.1021/acs.jmedchem.1c00001"
    assert normalize_doi("http://dx.doi.org/10.1000/ABC") == "10.1000/abc"

    # Wiley SICI DOIs containing internal semicolons must survive intact
    sici = "10.1002/(SICI)1097-0215(19990315)80:6<827::AID-IJC6>3.0.CO;2-K"
    assert normalize_doi(sici) == sici.lower()
    assert normalize_doi("not_a_doi") is None
    assert normalize_doi("") is None

    assert is_bindingdb_dataset_doi("10.7270/Q29P30305") is True
    assert is_bindingdb_dataset_doi("https://doi.org/10.7270/Q2ABCDEF") is True
    assert is_bindingdb_dataset_doi("US_PATENT_BDB:10.7270/Q2XYZ") is True
    assert is_bindingdb_dataset_doi("10.1021/acs.jmedchem.1c00001") is False

    assert normalize_pmid("PMID: 12345678") == "12345678"
    assert normalize_pmid("https://pubmed.ncbi.nlm.nih.gov/987654/") == "987654"
    assert normalize_pmid(42) == "42"
    assert normalize_pmid("0") is None
    assert normalize_pmid("abc") is None

    called_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        raise AssertionError(f"Unexpected HTTP call for BindingDB dataset DOI: {request.url}")

    cache = LitmusCache(tmp_path / "cache.db")
    bdb_item = _make_evidence(
        source="bindingdb",
        assay_id="BDB:US9999999B2",
        doi="10.7270/Q2BINDINGDBSET",
        patent_id="US9999999B2",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = audit_literature(
            dois=["https://doi.org/10.7270/Q2DATASET"],
            evidence_items=[bdb_item],
            cache=cache,
            client=client,
        )
    assert called_urls == []
    assert report.total_unique_papers == 0
    assert report.coverage.complete is True


def test_crossref_updated_by_and_notice_doi_not_flagged_as_retracted(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey
    doi_ret = "10.1000/retracted.1"
    doi_ret_notice = "10.1000/retraction-notice.1"
    doi_eoc = "10.1000/eoc.2"
    doi_eoc_notice = "10.1000/eoc-notice.2"
    doi_cor = "10.1000/corrected.3"
    doi_self_upd = "10.1000/self-update.4"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            if "10.1000%2Fretracted.1" in url:
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_ret,
                        title="Retracted kinase screen",
                        updated_by=[
                            {
                                "DOI": doi_ret_notice,
                                "type": "retraction",
                                "label": "Retraction",
                                "source": "retraction-watch",
                                "reasons": ["Concerns/Issues About Data"],
                                "updated": {"date-time": "2024-03-12T00:00:00Z"},
                            }
                        ],
                    ),
                )
            if "10.1000%2Fretraction-notice.1" in url:
                # Real Crossref retraction notice: `update-to` points to the *original* paper!
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_ret_notice,
                        title="Retraction: Retracted kinase screen",
                        update_to=[
                            {
                                "DOI": doi_ret,
                                "type": "retraction",
                                "label": "Retraction",
                                "source": "publisher",
                                "updated": {"date-time": "2024-03-12T00:00:00Z"},
                            }
                        ],
                    ),
                )
            if "10.1000%2Feoc.2" in url:
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_eoc,
                        title="Paper under editorial expression of concern",
                        updated_by=[
                            {
                                "DOI": doi_eoc_notice,
                                "type": "expression_of_concern",
                                "label": "Expression of concern",
                                "source": "retraction-watch",
                                "updated": {"date-parts": [[2025, 1, 20]]},
                            }
                        ],
                    ),
                )
            if "10.1000%2Feoc-notice.2" in url:
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_eoc_notice,
                        title="Expression of Concern",
                        update_to=[
                            {
                                "DOI": doi_eoc,
                                "type": "expression_of_concern",
                                "label": "Expression of concern",
                                "source": "publisher",
                            }
                        ],
                    ),
                )
            if "10.1000%2Fcorrected.3" in url:
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_cor,
                        title="Paper with minor publisher erratum",
                        relation={
                            "is-corrected-by": [
                                {"id-type": "doi", "id": "10.1000/erratum.3", "asserted-by": "publisher"}
                            ]
                        },
                    ),
                )
            if "10.1000%2Fself-update.4" in url:
                # `update-to` without a foreign DOI (or matching norm_doi) still counts
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=doi_self_upd,
                        title="Self-referential retraction entry",
                        update_to=[
                            {
                                "DOI": doi_self_upd,
                                "type": "retraction",
                                "label": "Retraction",
                                "source": "retraction-watch",
                            }
                        ],
                    ),
                )
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(f"Unexpected request: {url}")

    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = audit_literature(
            dois=[doi_ret, doi_ret_notice, doi_eoc, doi_eoc_notice, doi_cor, doi_self_upd],
            cache=cache,
            client=client,
        )

    assert report.coverage.complete is True
    assert report.total_unique_papers == 6
    assert report.retracted_count == 2  # doi_ret + doi_self_upd ONLY (NOT doi_ret_notice!)
    assert report.expression_of_concern_count == 1  # doi_eoc ONLY (NOT doi_eoc_notice!)

    by_doi = {p.doi: p for p in report.papers}

    p_ret = by_doi[doi_ret]
    assert p_ret.is_retracted is True
    assert p_ret.status == "RETRACTED"
    assert p_ret.retraction_date == "2024-03-12"
    assert p_ret.retraction_source == "crossref+retraction-watch"
    assert "Concerns/Issues About Data" in p_ret.retraction_reasons

    # The retraction notice itself MUST be CLEAN_NO_FLAGS and NOT permanently cached as retracted
    p_notice = by_doi[doi_ret_notice]
    assert p_notice.is_retracted is False
    assert p_notice.status == "CLEAN_NO_FLAGS"
    assert p_notice.flags == []
    assert any(f"retraction notice for {doi_ret}" in n for n in p_notice.notes)
    cached_notice = cache.get_json(CROSSREF_CACHE_NAMESPACE, doi_ret_notice)
    assert cached_notice is not None and cached_notice["is_retracted"] is False

    p_eoc_notice = by_doi[doi_eoc_notice]
    assert p_eoc_notice.has_expression_of_concern is False
    assert p_eoc_notice.status == "CLEAN_NO_FLAGS"
    assert any(f"expression of concern notice for {doi_eoc}" in n for n in p_eoc_notice.notes)

    assert by_doi[doi_eoc].status == "EXPRESSION_OF_CONCERN"
    assert by_doi[doi_cor].status == "CORRECTED"
    assert by_doi[doi_self_upd].status == "RETRACTED"


def test_pubpeer_short_circuit_without_devkey_and_fail_closed_with_devkey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doi_flagged = "10.1038/s41586-021-99999-1"
    doi_ratelimited = "10.1038/s41586-021-99999-2"
    pubpeer_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pubpeer_calls
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            pubpeer_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            assert body.get("devkey") == "valid-key"
            if body.get("dois") == [doi_flagged]:
                return httpx.Response(
                    200,
                    json={
                        "publications": [
                            {
                                "doi": doi_flagged,
                                "total_comments": 3,
                                "url": "https://pubpeer.com/publications/ABCDEF123456",
                            }
                        ]
                    },
                )
            return httpx.Response(429, text="Too Many Requests")
        raise AssertionError(f"Unexpected request: {url}")

    # 1. Without LITMUS_PUBPEER_DEVKEY: zero HTTP POSTs to PubPeer, 1 aggregate FailedQueryRecord
    monkeypatch.delenv("LITMUS_PUBPEER_DEVKEY", raising=False)
    cache_nokey = LitmusCache(tmp_path / "nokey.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r_nokey = audit_literature(
            dois=[doi_flagged, doi_ratelimited], cache=cache_nokey, client=client
        )
    assert pubpeer_calls == 0
    assert "pubpeer" not in r_nokey.coverage.sources_searched
    assert r_nokey.coverage.complete is False
    pp_failures = [f for f in r_nokey.coverage.failed_queries if f.source == "pubpeer"]
    assert len(pp_failures) == 1
    assert pp_failures[0].error == "pubpeer_devkey_not_configured"

    # 2. With LITMUS_PUBPEER_DEVKEY configured: queries PubPeer and fails closed on 429/timeout
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "valid-key")
    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        r_ok = audit_literature(dois=[doi_flagged], cache=cache, client=client)
        assert r_ok.coverage.complete is True
        assert "pubpeer" in r_ok.coverage.sources_searched
        assert r_ok.pubpeer_flagged_count == 1
        assert r_ok.papers[0].status == "PUBPEER_FLAGGED"
        assert r_ok.papers[0].pubpeer_comment_count == 3
        assert r_ok.papers[0].pubpeer_url == "https://pubpeer.com/publications/ABCDEF123456"

        r_fail = audit_literature(dois=[doi_ratelimited], cache=cache, client=client)
        assert r_fail.coverage.complete is False
        assert any(f.source == "pubpeer" and "429" in f.error for f in r_fail.coverage.failed_queries)
        assert r_fail.papers[0].status == "INCOMPLETE_COVERAGE"
        assert r_fail.papers[0].pubpeer_comment_count is None
        assert cache.get_json(PUBPEER_CACHE_NAMESPACE, f"doi:{doi_ratelimited}") is None

    def handler_timeout(request: httpx.Request) -> httpx.Response:
        if "api.crossref.org/works/" in str(request.url):
            return httpx.Response(
                200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(str(request.url)))
            )
        raise httpx.ReadTimeout("simulated pubpeer timeout")

    with httpx.Client(transport=httpx.MockTransport(handler_timeout)) as client:
        r_to = audit_literature(dois=[doi_ratelimited], cache=cache, client=client)
        assert r_to.coverage.complete is False
        assert r_to.papers[0].pubpeer_comment_count is None
        assert cache.get_json(PUBPEER_CACHE_NAMESPACE, f"doi:{doi_ratelimited}") is None


def test_cellosaurus_bundled_snapshot_chembl_mappings_and_collision_guards() -> None:
    reg_path = resolve_iclac_register_path()
    assert reg_path.is_file()
    raw_doc = json.loads(reg_path.read_text(encoding="utf-8"))
    assert raw_doc["license"] == "CC-BY-4.0"
    assert raw_doc["register_version"].startswith("Cellosaurus-")
    assert raw_doc["snapshot_date"] == "2026-10-22"

    reg = load_iclac_register()

    # Regression check: CCRF-CEM (CHEMBL3307641) and authentic Uppsala U-87MG/U-373MG MUST NOT flag!
    assert match_cell_line_against_iclac(cell_chembl_id="CHEMBL3307641", register=reg) == []
    assert match_cell_line_against_iclac(cell_name="U-87MG Uppsala", register=reg) == []
    assert match_cell_line_against_iclac(cell_name="U-87MG (Uppsala)", register=reg) == []
    assert match_cell_line_against_iclac(cell_name="U-373MG Uppsala", register=reg) == []
    assert match_cell_line_against_iclac(cell_name="U-373MG (Uppsala)", register=reg) == []

    # Verified ChEMBL cell_chembl_id mappings from Cellosaurus + ChEMBL
    expected_chembl_map = {
        "CHEMBL3307959": "KB",
        "CHEMBL3307694": "HEp-2",
        "CHEMBL3308013": "WISH",
        "CHEMBL3307513": "ECV-304",
        "CHEMBL3307686": "MDA-MB-435",
        "CHEMBL4483174": "MDA-MB-435S",
        "CHEMBL3307551": "SK-N-MC",
        "CHEMBL3307713": "HBL-100",
        "CHEMBL3307552": "SNB-19",
        "CHEMBL3308057": "NCI-ADR-RES",
        "CHEMBL3307575": "U-87MG ATCC",
        "CHEMBL3307474": "U-373MG ATCC",
    }
    for chembl_cid, expected_canon in expected_chembl_map.items():
        fl = match_cell_line_against_iclac(cell_chembl_id=chembl_cid, register=reg)
        assert len(fl) == 1, f"Expected ChEMBL match for {chembl_cid}"
        assert fl[0].canonical_name == expected_canon
        assert fl[0].confidence == "EXACT_FIELD_MATCH"

    # Chang Liver and Intestine 407 have no ChEMBL cell_chembl_ids
    entries_by_cvcl = {e["cellosaurus_id"]: e for e in raw_doc["entries"]}
    assert entries_by_cvcl["CVCL_0238"]["cell_chembl_ids"] == []
    assert entries_by_cvcl["CVCL_1907"]["cell_chembl_ids"] == []

    # Structured cell_name matches short aliases & synonyms
    for alias, expected_canon in [
        ("KB", "KB"),
        ("KB cells", "KB"),
        ("HEp-2", "HEp-2"),
        ("ECV304", "ECV-304"),
        ("CHANG LIVER", "Chang Liver"),
        ("INT 407", "Intestine 407"),
        ("WISH", "WISH"),
        ("L-132", "L-132"),
        ("MDA-MB-435", "MDA-MB-435"),
        ("NCI/ADR-RES", "NCI-ADR-RES"),
        ("U-87MG ATCC", "U-87MG ATCC"),
        ("U-87MG", "U-87MG ATCC"),
    ]:
        fl = match_cell_line_against_iclac(cell_name=alias, register=reg)
        assert len(fl) == 1, f"Expected structured match for {alias}"
        assert fl[0].canonical_name == expected_canon
        assert fl[0].confidence == "EXACT_FIELD_MATCH"

    # Free-text collision guards: short units (`20 kb`), point mutations (`EGFR L132 mutant`),
    # author surnames (`Chang et al.`), and English prose (`wish`) MUST NOT match!
    for benign_title in [
        "Gel electrophoresis using a 20 kb DNA ladder control",
        "Amplification of 150 KB genomic BAC insert",
        "Inhibition of human EGFR L132 mutant kinase domain",
        "Biochemical screen of L-132 point-mutant construct",
        "Protocol adapted from Chang et al. (2021)",
        "Cell-free FL luciferase counterscreen",
        "We wish to evaluate purified recombinant enzyme kinetics",
        "Cytotoxicity in authentic HEK293T cells",
    ]:
        assert match_cell_line_against_iclac(free_text=benign_title, register=reg) == [], (
            f"False positive cell-line match on free text: {benign_title!r}"
        )

    # Unambiguous cell-line names in free text emit TEXT_MENTION_NEEDS_CONFIRMATION
    ft_mda = match_cell_line_against_iclac(
        free_text="Antiproliferative activity in human MDA-MB-435 cells",
        assay_id="CHEMBL999",
        register=reg,
    )
    assert len(ft_mda) == 1
    assert ft_mda[0].canonical_name == "MDA-MB-435"
    assert ft_mda[0].confidence == "TEXT_MENTION_NEEDS_CONFIRMATION"


def test_text_mention_and_non_escalating_problem_categories_do_not_overclaim(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(url)

    # 1. Free-text-only mention (no structured cell_name) must stay CLEAN_NO_FLAGS with count == 0
    ev_ft_only = _make_evidence(
        assay_id="CHEMBL888",
        doi="10.1000/ft.only",
        assay_name="Screen mentioning MDA-MB-435 cells in background text",
    )
    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_ft = audit_literature(evidence_items=[ev_ft_only], cache=cache, client=client)

    assert len(rep_ft.cell_line_flags) == 1
    assert rep_ft.cell_line_flags[0].confidence == "TEXT_MENTION_NEEDS_CONFIRMATION"
    assert rep_ft.misidentified_cell_line_count == 0
    assert rep_ft.papers[0].status == "CLEAN_NO_FLAGS"
    assert "MISIDENTIFIED_CELL_LINE" not in rep_ft.papers[0].flags
    assert any("Unconfirmed text mention" in n for n in rep_ft.papers[0].notes)

    # 2. Structured U-937 (Partially contaminated), SK-N-MC (Misclassified), and HONE-1
    #    (Uncategorized) emit CellLineFlags + STR verification notes without escalating paper status
    ev_u937 = _make_evidence(assay_id="CHEMBL_U937", doi="10.1000/u937.paper", cell_name="U-937")
    ev_sknmc = _make_evidence(
        assay_id="CHEMBL_SKNMC", doi="10.1000/sknmc.paper", cell_name="SK-N-MC"
    )
    ev_hone1 = _make_evidence(
        assay_id="CHEMBL_HONE1", doi="10.1000/hone1.paper", cell_name="HONE-1"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_non_esc = audit_literature(
            evidence_items=[ev_u937, ev_sknmc, ev_hone1], cache=cache, client=client
        )

    assert len(rep_non_esc.cell_line_flags) == 3
    flags_by_canon = {cf.canonical_name: cf for cf in rep_non_esc.cell_line_flags}
    assert flags_by_canon["U-937"].confidence == "EXACT_FIELD_MATCH"
    assert flags_by_canon["U-937"].problem_category == "Partially contaminated"
    assert flags_by_canon["SK-N-MC"].confidence == "EXACT_FIELD_MATCH"
    assert flags_by_canon["SK-N-MC"].problem_category == "Misclassified"
    assert flags_by_canon["HONE-1"].confidence == "EXACT_FIELD_MATCH"
    assert flags_by_canon["HONE-1"].problem_category == "Uncategorized"

    assert rep_non_esc.misidentified_cell_line_count == 0
    for paper in rep_non_esc.papers:
        assert paper.status == "CLEAN_NO_FLAGS"
        assert "MISIDENTIFIED_CELL_LINE" not in paper.flags
        assert any(
            "stock-dependent / classification issue; verify source & STR" in n
            for n in paper.notes
        )

    # 3. Confirmed Contaminated (KB), Misidentified (U-87MG ATCC), and Misidentified/contaminated
    #    (U-373MG ATCC) DO set MISIDENTIFIED_CELL_LINE and increment misidentified_cell_line_count
    ev_kb = _make_evidence(assay_id="CHEMBL_KB", doi="10.1000/kb.paper", cell_name="KB")
    ev_u87 = _make_evidence(
        assay_id="CHEMBL_U87", doi="10.1000/u87.paper", cell_name="U-87MG ATCC"
    )
    ev_u373 = _make_evidence(
        assay_id="CHEMBL_U373", doi="10.1000/u373.paper", cell_name="U-373MG ATCC"
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep_esc = audit_literature(
            evidence_items=[ev_kb, ev_u87, ev_u373], cache=cache, client=client
        )

    assert rep_esc.misidentified_cell_line_count == 3
    esc_cats = {cf.canonical_name: cf.problem_category for cf in rep_esc.cell_line_flags}
    assert esc_cats == {
        "KB": "Contaminated",
        "U-87MG ATCC": "Misidentified",
        "U-373MG ATCC": "Misidentified/contaminated",
    }
    for paper in rep_esc.papers:
        assert paper.status == "MISIDENTIFIED_CELL_LINE"
        assert "MISIDENTIFIED_CELL_LINE" in paper.flags


def test_deduplication_merges_duplicate_dois_and_combines_assay_and_pdb_refs(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey
    crossref_hits = 0
    pubpeer_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal crossref_hits, pubpeer_hits
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            crossref_hits += 1
            return httpx.Response(
                200,
                json=_crossref_ok_payload(
                    doi=_doi_from_crossref_url(url), title="Shared backing reference"
                ),
            )
        if "pubpeer.com" in url:
            pubpeer_hits += 1
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(f"Unexpected request: {url}")

    ev1 = _make_evidence(assay_id="CHEMBL101", doi="10.1000/XYZ", cell_name="KB")
    ev2 = _make_evidence(
        assay_id="CHEMBL202",
        doi="https://doi.org/10.1000/xyz",
        assay_name="Gel assay with 20 kb DNA ladder",
    )
    pdb1 = PdbCoCrystalHit(
        pdb_id="7xyz",
        ligand_comp_id="LIG",
        relationship="EXACT_STEREO",
        url="https://www.rcsb.org/structure/7XYZ",
        primary_citation_doi="DOI:10.1000/xyz",
    )

    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = audit_literature(
            evidence_items=[ev1, ev2],
            pdb_hits=[pdb1],
            cache=cache,
            client=client,
        )

    assert crossref_hits == 1
    assert pubpeer_hits == 1
    assert report.total_unique_papers == 1
    assert report.misidentified_cell_line_count == 1
    assert len(report.cell_line_flags) == 1
    assert report.cell_line_flags[0].assay_id == "CHEMBL101"

    paper = report.papers[0]
    assert paper.doi == "10.1000/xyz"
    assert paper.referenced_by_assay_ids == ["CHEMBL101", "CHEMBL202"]
    assert paper.referenced_by_pdb_ids == ["7XYZ"]
    assert paper.status == "MISIDENTIFIED_CELL_LINE"
    assert paper.flags == ["MISIDENTIFIED_CELL_LINE"]
    assert report.coverage.complete is True


def test_multiple_flags_severity_ranking_and_pmid_only_missing_doi_fallback(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "europepmc/webservices/rest/search" in url:
            return httpx.Response(200, json={"resultList": {"result": [{"pmid": "55555555"}]}})
        if "api.crossref.org/works/" in url:
            return httpx.Response(
                200,
                json=_crossref_ok_payload(
                    doi=_doi_from_crossref_url(url),
                    updated_by=[
                        {"DOI": "10.1000/err.1", "type": "correction", "label": "Erratum", "source": "publisher"},
                        {
                            "DOI": "10.1000/eoc.1",
                            "type": "expression_of_concern",
                            "label": "EoC",
                            "source": "retraction-watch",
                        },
                        {
                            "DOI": "10.1000/ret.1",
                            "type": "retraction",
                            "label": "Retraction",
                            "source": "retraction-watch",
                        },
                    ],
                ),
            )
        if "pubpeer.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            if body.get("pmids") == ["55555555"]:
                return httpx.Response(200, json={"publications": []})
            return httpx.Response(
                200,
                json={"publications": [{"doi": "10.1000/multi", "total_comments": 5}]},
            )
        raise AssertionError(f"Unexpected request: {url}")

    ev_multi = _make_evidence(assay_id="CHEMBL500", doi="10.1000/multi", cell_name="MDA-MB-435")
    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = audit_literature(
            pmids=["55555555"],
            evidence_items=[ev_multi],
            cache=cache,
            client=client,
        )

    assert report.coverage.complete is False
    assert any(f.source == "pmid_id_converter" for f in report.coverage.failed_queries)

    p_multi = next(p for p in report.papers if p.doi == "10.1000/multi")
    assert p_multi.status == "RETRACTED"
    assert p_multi.flags == [
        "RETRACTED",
        "EXPRESSION_OF_CONCERN",
        "PUBPEER_FLAGGED",
        "MISIDENTIFIED_CELL_LINE",
        "CORRECTED",
    ]

    p_pmid = next(p for p in report.papers if p.pmid == "55555555")
    assert p_pmid.doi is None
    assert p_pmid.status == "INCOMPLETE_COVERAGE"
    assert "INCOMPLETE_COVERAGE" in p_pmid.flags


def test_cache_ttl_and_refresh_bypass(tmp_path: Path, pubpeer_devkey: str) -> None:
    assert pubpeer_devkey
    cache = LitmusCache(tmp_path / "cache.db")
    stale_ts = (datetime.now(UTC) - timedelta(days=45)).isoformat()

    cache.set_json(
        CROSSREF_CACHE_NAMESPACE,
        "10.1000/perm-ret",
        {
            "doi": "10.1000/perm-ret",
            "title": "Cached retracted work",
            "is_retracted": True,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_reasons": [],
            "retraction_source": "crossref+retraction-watch",
            "cached_at_utc": stale_ts,
        },
    )
    cache.set_json(
        CROSSREF_CACHE_NAMESPACE,
        "10.1000/stale-clean",
        {
            "doi": "10.1000/stale-clean",
            "title": "Stale clean work",
            "is_retracted": False,
            "has_expression_of_concern": False,
            "is_corrected": False,
            "retraction_reasons": [],
            "cached_at_utc": stale_ts,
        },
    )

    queried_crossref: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            queried_crossref.append(url)
            return httpx.Response(
                200,
                json=_crossref_ok_payload(
                    doi=_doi_from_crossref_url(url), title="Refreshed work"
                ),
            )
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        audit_literature(
            dois=["10.1000/perm-ret", "10.1000/stale-clean"],
            cache=cache,
            client=client,
            refresh=False,
        )
        assert len(queried_crossref) == 1
        assert "stale-clean" in queried_crossref[0]

        queried_crossref.clear()
        audit_literature(
            dois=["10.1000/perm-ret"],
            cache=cache,
            client=client,
            refresh=True,
        )
        assert len(queried_crossref) == 1
        assert "perm-ret" in queried_crossref[0]


def test_reference_resolution_helpers_and_zero_compound_egress(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey
    seen_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body_txt = request.content.decode("utf-8") if request.content else ""
        seen_requests.append((str(request.url), body_txt))
        url = str(request.url)
        if "/chembl/api/data/document/CHEMBL999001.json" in url:
            return httpx.Response(
                200,
                json={
                    "document_chembl_id": "CHEMBL999001",
                    "doi": "10.1021/jm000001",
                    "pubmed_id": 11223344,
                    "title": "ChEMBL document study",
                    "journal_full_title": "J. Med. Chem.",
                    "year": 2019,
                },
            )
        if "/assay/aid/894/description/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "PC_AssayContainer": [
                        {
                            "assay": {
                                "descr": {
                                    "aid": {"id": 894},
                                    "name": "qHTS for inhibitors of 15-PGDH",
                                    "xref": [{"xref": {"pmid": 22334455}}],
                                }
                            }
                        }
                    ]
                },
            )
        if "europepmc/webservices/rest/search" in url and "22334455" in url:
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {
                                "pmid": "22334455",
                                "doi": "10.1073/pnas.22334455",
                                "title": "15-PGDH screen",
                                "pubYear": "2015",
                            }
                        ]
                    }
                },
            )
        if "data.rcsb.org/graphql" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "2GDZ",
                                "rcsb_primary_citation": {
                                    "pdbx_database_id_DOI": "10.1016/j.str.2006.01.001",
                                    "pdbx_database_id_PubMed": 33445566,
                                    "title": "Crystal structure of human 15-PGDH",
                                    "rcsb_journal_abbrev": "Structure",
                                    "year": 2006,
                                },
                            }
                        ]
                    }
                },
            )
        if "api.crossref.org/works/" in url:
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(f"Unexpected URL: {url}")

    ev_chembl = _make_evidence(
        source="chembl", assay_id="CHEMBL555", chembl_document_id="CHEMBL999001"
    )
    ev_pubchem = _make_evidence(source="pubchem_bioassay", assay_id="AID:894")
    pdb_hit = PdbCoCrystalHit(
        pdb_id="2GDZ",
        ligand_comp_id="NAD",
        ligand_smiles="Cc1ccc(=O)n(-c2ccccc2)c1",
        ligand_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        relationship="EXACT_STEREO",
        url="https://www.rcsb.org/structure/2GDZ",
    )

    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        report = audit_literature(
            uniprot_id="P15428",
            evidence_items=[ev_chembl, ev_pubchem],
            pdb_hits=[pdb_hit],
            cache=cache,
            client=client,
        )

    assert report.coverage.complete is True
    assert {p.doi for p in report.papers} == {
        "10.1021/jm000001",
        "10.1073/pnas.22334455",
        "10.1016/j.str.2006.01.001",
    }
    for req_url, req_body in seen_requests:
        assert "ISWRGOKTTBVCFA" not in req_url and "ISWRGOKTTBVCFA" not in req_body
        assert "Cc1ccc(=O)n" not in req_url and "Cc1ccc(=O)n" not in req_body


def test_deep_forensics_missing_binaries_pdf_requirement_cap_and_subprocess_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey
    serve_pdf = False
    last_epmc_doi = "10.1000/oa1"

    def tier1_and_epmc_handler(request: httpx.Request) -> httpx.Response:
        nonlocal last_epmc_doi
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        if "europepmc/webservices/rest/search" in url:
            q_param = request.url.params.get("query", "")
            last_epmc_doi = q_param.split('DOI:"', 1)[1].split('"', 1)[0]
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"doi": last_epmc_doi, "pmcid": "PMC1234567", "isOpenAccess": "Y"}
                        ]
                    }
                },
            )
        if "europepmc/webservices/rest/PMC1234567/fullTextXML" in url:
            return httpx.Response(
                200,
                text=(
                    "<article><front><article-meta>"
                    f'<article-id pub-id-type="doi">{last_epmc_doi}</article-id>'
                    "</article-meta></front><body><table>1 2 3</table></body></article>"
                ),
            )
        if "ptpmcrender.fcgi" in url:
            if serve_pdf:
                return httpx.Response(200, content=b"%PDF-1.4\nfake pdf with figures\n%%EOF")
            return httpx.Response(404, text="PDF unavailable")
        raise AssertionError(f"Unexpected URL: {url}")

    # 1. Missing rngdetect and figure-screen binaries degrade cleanly fail-closed
    monkeypatch.setattr(
        forensics,
        "resolve_forensics_binaries",
        lambda: {"rngdetect": None, "figure_screen": None},
    )
    assert forensics.is_forensics_available() is False

    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(tier1_and_epmc_handler)) as client:
        rep_missing = audit_literature(
            dois=["10.1000/oa1", "10.1000/oa2", "10.1000/oa3"],
            deep_forensics=True,
            max_forensics_papers=2,
            cache=cache,
            client=client,
        )

    assert rep_missing.deep_forensics_ran is True
    assert rep_missing.coverage.complete is False
    assert rep_missing.coverage.omitted_by_cap == 1
    assert any("deep_forensics:capped_2_of_3" in c for c in rep_missing.coverage.pagination_caps_hit)
    err_sources = {(f.source, f.error) for f in rep_missing.coverage.failed_queries}
    assert ("forensics_rngdetect", "optional dependency not installed") in err_sources
    assert ("forensics_figure_screen", "optional dependency not installed") in err_sources

    # 2. Installed binaries: when only JATS XML exists (no PDF), figure-screen fails closed
    rng_script = tmp_path / "fake_rngdetect.py"
    rng_script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "assert sys.argv[-1].endswith('.xml')\n"
        'print(json.dumps({"tool_version": "0.2.0", "anomalies": ['
        '{"location": "Table 2 col 3", "signal_summary": "MT19937 seed match", "p_value": 1e-6}'
        "]}))\n",
        encoding="utf-8",
    )
    fig_script = tmp_path / "fake_figure_screen.py"
    fig_script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "assert sys.argv[-1].endswith('.pdf'), f'expected PDF, got {sys.argv[-1]}'\n"
        'print(json.dumps({"tool_version": "0.1.4", "findings": ['
        '{"location": "Figure 4B", "signal_summary": "Copy-move region match", "similarity": 0.97}'
        "]}))\n",
        encoding="utf-8",
    )
    for sc in (rng_script, fig_script):
        sc.chmod(sc.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(
        forensics,
        "resolve_forensics_binaries",
        lambda: {"rngdetect": rng_script, "figure_screen": fig_script},
    )
    assert forensics.is_forensics_available() is True

    serve_pdf = False
    with httpx.Client(transport=httpx.MockTransport(tier1_and_epmc_handler)) as client:
        rep_xml_only = audit_literature(
            dois=["10.1000/oa1"], deep_forensics=True, cache=cache, client=client
        )
    assert rep_xml_only.coverage.complete is False
    assert any(
        f.source == "forensics_figure_screen" and f.error == "figure_images_not_retrieved"
        for f in rep_xml_only.coverage.failed_queries
    )
    assert rep_xml_only.forensic_anomaly_count == 1  # rngdetect still ran on XML

    # 3. When Europe PMC also serves OA PDF, figure-screen runs on the PDF and coverage is complete
    serve_pdf = True
    with httpx.Client(transport=httpx.MockTransport(tier1_and_epmc_handler)) as client:
        rep_both = audit_literature(
            dois=["10.1000/oa1"], deep_forensics=True, cache=cache, client=client
        )
    assert rep_both.coverage.complete is True
    assert rep_both.forensic_anomaly_count == 2
    p0 = rep_both.papers[0]
    assert p0.status == "FORENSIC_ANOMALY_NEEDS_REVIEW"
    assert {a.tool for a in p0.forensic_anomalies} == {"rngdetect", "figure_screen"}
    for a in p0.forensic_anomalies:
        assert "not a finding of misconduct" in a.caveat

    # 4. Subprocess timeout & RSS guards
    slow_script = tmp_path / "slow_tool.py"
    slow_script.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(5.0)\n", encoding="utf-8")
    slow_script.chmod(slow_script.stat().st_mode | stat.S_IEXEC)
    guard_to = forensics._run_subprocess_with_guards(
        [str(slow_script)], timeout_sec=0.15, poll_interval_sec=0.02
    )
    assert guard_to.ok is False and guard_to.error is not None and "timeout_exceeded" in guard_to.error

    mem_script = tmp_path / "mem_tool.py"
    mem_script.write_text(
        "#!/usr/bin/env python3\nimport time\nbuf = bytearray(32 * 1024 * 1024)\ntime.sleep(2.0)\n",
        encoding="utf-8",
    )
    mem_script.chmod(mem_script.stat().st_mode | stat.S_IEXEC)
    guard_rss = forensics._run_subprocess_with_guards(
        [str(mem_script)], timeout_sec=5.0, max_rss_mb=1.0, poll_interval_sec=0.01
    )
    assert guard_rss.ok is False and guard_rss.error is not None and "rss_limit_exceeded" in guard_rss.error


def test_check_benchmark_shortcuts_literature_flagging_sici_and_backwards_compat(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey
    sici_doi = "10.1002/(SICI)1097-0215(19990315)80:6<827::AID-IJC6>3.0.CO;2-K"
    rows = [
        {"smiles": "Cc1ccccc1C(=O)Nc1ccccc1", "label": 1, "doi": "10.1000/retracted.bench"},
        {"smiles": "COc1ccccc1C(=O)Nc1ccccc1", "label": 1, "doi": "10.7270/Q2BINDINGDB"},
        {"smiles": "Fc1ccccc1C(=O)Nc1ccccc1", "label": 0, "doi": sici_doi},
        {"smiles": "Clc1ccccc1C(=O)Nc1ccccc1", "label": 0, "doi": sici_doi},
    ]

    res_default = check_benchmark_shortcuts(rows, n_boot=20)
    assert "literature_flags" not in res_default

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.crossref.org/works/" in url:
            if "retracted.bench" in url:
                return httpx.Response(
                    200,
                    json=_crossref_ok_payload(
                        doi=_doi_from_crossref_url(url),
                        updated_by=[
                            {
                                "DOI": "10.1000/ret.notice",
                                "type": "retraction",
                                "label": "Retraction",
                                "source": "retraction-watch",
                            }
                        ],
                    ),
                )
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(url)

    cache = LitmusCache(tmp_path / "cache.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res_lit = check_benchmark_shortcuts(
            rows, n_boot=20, check_literature=True, cache=cache, client=client
        )

    assert res_lit["shortcut_warning"] is True
    lf = res_lit["literature_flags"]
    assert lf["checked"] is True
    assert lf["literature_warning"] is True
    assert lf["total_unique_papers"] == 2  # retracted.bench + intact SICI DOI; 10.7270/... skipped
    assert lf["retracted_count"] == 1
    assert lf["flagged_dois"] == ["10.1000/retracted.bench"]
    rep_dois = {p["doi"] for p in lf["report"]["papers"]}
    assert sici_doi.lower() in rep_dois
    assert any("retracted" in w.lower() for w in res_lit["warnings"])


def test_cli_audit_lit_sici_file_hooks_strict_json_stdout_and_mcp_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(literature.sys.stderr, "isatty", lambda: True)
    runner = CliRunner()

    sici_doi = "10.1002/(SICI)1097-0215(19990315)80:6<827::AID-IJC6>3.0.CO;2-K"
    papers_txt = tmp_path / "papers.txt"
    papers_txt.write_text(f"{sici_doi}\n10.1038/s41586-020-00000-0\n", encoding="utf-8")
    parsed_file_dois, parsed_file_pmids = literature._read_references_file(papers_txt)
    assert parsed_file_dois == [sici_doi, "10.1038/s41586-020-00000-0"]
    assert parsed_file_pmids == []

    sample_report = LiteratureIntegrityReport(
        uniprot_id="P15428",
        total_unique_papers=1,
        retracted_count=1,
        misidentified_cell_line_count=1,
        papers=[
            literature.PaperIntegrityRecord(
                doi="10.1038/s41586-020-00000-0",
                title="Retracted study",
                status="RETRACTED",
                flags=["RETRACTED"],
                is_retracted=True,
                retraction_source="crossref+retraction-watch",
                pubpeer_comment_count=0,
            )
        ],
        cell_line_flags=[
            CellLineFlag(
                assay_id="CHEMBL101",
                observed_cell_name="KB",
                iclac_id="ICLAC-00010",
                cellosaurus_id="CVCL_0372",
                canonical_name="KB",
                matched_alias="KB",
                contamination_note="Contaminated. Shown to be a HeLa derivative.",
                iclac_register_version="Cellosaurus-57.0",
                confidence="EXACT_FIELD_MATCH",
            )
        ],
        coverage=CoverageManifest(
            sources_searched=["iclac_register", "crossref", "pubpeer"], complete=True
        ),
    )

    r_help = runner.invoke(cli.app, ["audit-lit", "--help"])
    assert r_help.exit_code == 0
    assert "LITMUS_PUBPEER_DEVKEY" in r_help.stdout

    with patch("litmus_bio.audit.literature.audit_literature", return_value=sample_report):
        r_json = runner.invoke(
            cli.app,
            ["audit-lit", "--doi", "10.1038/s41586-020-00000-0", "--json"],
        )
        assert r_json.exit_code == 0, r_json.output
        parsed = json.loads(r_json.stdout)
        assert parsed["retracted_count"] == 1
        assert "never verdicts of fraud" in parsed["disclaimer"]

        r_file = runner.invoke(
            cli.app,
            ["audit-lit", "--uniprot", "P15428", "--dois", str(papers_txt), "--json"],
        )
        assert r_file.exit_code == 0, r_file.output
        assert json.loads(r_file.stdout)["uniprot_id"] == "P15428"

        r_rich = runner.invoke(
            cli.app,
            ["audit-lit", "--doi", "10.1038/s41586-020-00000-0"],
        )
        assert r_rich.exit_code == 0
        assert "RETRACTED" in r_rich.stdout

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ident = ChemicalIdentity(
        query=f"smiles:{smi}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="Pirfenidone",
        raw_smiles=smi,
        parent_canonical_smiles=smi,
        parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(smi),
    )
    mock_prov = ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="KNOWN_INACTIVE",
        verdict_rationale="Inactive in AID 894.",
        coverage=CoverageManifest(sources_searched=["pubchem_bioassay"], complete=True),
    )
    assert mock_prov.literature_audit is None
    triage_item = TriageItemResult(
        row_index=0,
        input_query="pirfenidone",
        verdict="KNOWN_INACTIVE",
        flagged_source_papers=1,
    )
    assert triage_item.flagged_source_papers == 1

    with (
        patch.object(cli, "audit_compound_target", return_value=mock_prov),
        patch.object(cli, "audit_literature", return_value=sample_report),
    ):
        r_aud = runner.invoke(
            cli.app,
            ["audit", "--uniprot", "P15428", "--compound", smi, "--audit-lit", "--json"],
        )
        assert r_aud.exit_code == 0, r_aud.output
        aud_json = json.loads(r_aud.stdout)
        assert aud_json["literature_audit"]["retracted_count"] == 1

    bench_csv = tmp_path / "bench.csv"
    with bench_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["smiles", "label", "doi"])
        writer.writerows(
            [
                ("CCO", 0, "10.1000/clean"),
                ("CCC", 0, "10.1000/clean"),
                ("CCCCCCCCCC", 1, "10.1038/s41586-020-00000-0"),
                ("CCCCCCCCCCC", 1, "10.1038/s41586-020-00000-0"),
            ]
        )
    with (
        patch("litmus_bio.audit.literature.audit_literature", return_value=sample_report),
        patch.object(
            cli,
            "check_benchmark_shortcuts",
            partial(cli.check_benchmark_shortcuts, n_boot=10),
        ),
    ):
        r_sc = runner.invoke(
            cli.app,
            ["check-shortcut", "--input", str(bench_csv), "--doi-col", "doi", "--check-lit", "--json"],
        )
        assert r_sc.exit_code == 0, r_sc.output
        sc_json = json.loads(r_sc.stdout)
        assert sc_json["literature_flags"]["retracted_count"] == 1
        assert sc_json["shortcut_warning"] is True

    async def _check_mcp() -> None:
        tools = await mcp.list_tools()
        assert "audit_target_literature" in {t.name for t in tools}
        with patch("litmus_bio.audit.literature.audit_literature", return_value=sample_report):
            res = await mcp.call_tool(
                "audit_target_literature",
                {"uniprot_id": "P15428", "dois": ["10.1038/s41586-020-00000-0"]},
            )
            payload = res.structured_content or json.loads(res.content[0].text)
            assert payload["retracted_count"] == 1
            assert payload["uniprot_id"] == "P15428"

    asyncio.run(_check_mcp())


def test_target_centric_uniprot_discovery_independent_aid_refs(
    tmp_path: Path, pubpeer_devkey: str
) -> None:
    assert pubpeer_devkey

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/chembl/api/data/assay.json" in url:
            return httpx.Response(
                200,
                json={
                    "assays": [
                        {
                            "assay_chembl_id": "CHEMBL1614038",
                            "target_chembl_id": "CHEMBL1293255",
                            "document_chembl_id": "CHEMBL1150001",
                            "assay_cell_type": "KB",
                            "cell_chembl_id": "CHEMBL3307959",
                            "description": "Cellular assay in KB cells",
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        if "/chembl/api/data/document.json" in url:
            return httpx.Response(
                200,
                json={
                    "documents": [
                        {
                            "document_chembl_id": "CHEMBL1150001",
                            "doi": "10.1000/target.chembl",
                            "pubmed_id": 77770001,
                            "title": "Target ChEMBL paper",
                            "journal_full_title": "Biochemistry",
                            "year": 2020,
                        }
                    ]
                },
            )
        if "/assay/aid/894/description/JSON" in url:
            # Unrelated DOI and PMID on the same PubChem AID must NOT be merged by list index!
            return httpx.Response(
                200,
                json={
                    "PC_AssayDescription": {
                        "aid": {"id": 894},
                        "name": "20 kb DNA ladder control",
                        "xref": [
                            {"doi": "10.1000/aid.paper.a"},
                            {"pubmed_id": 88880002},
                        ],
                    }
                },
            )
        if "/assay/aid/" in url and "/description/JSON" in url:
            aid_str = url.split("/assay/aid/", 1)[1].split("/description/JSON", 1)[0]
            return httpx.Response(
                200,
                json={
                    "PC_AssayDescription": {
                        "aid": {"id": int(aid_str)},
                        "name": "Secondary counterscreen",
                        "xref": [],
                    }
                },
            )
        if "europepmc/webservices/rest/search" in url and "88880002" in url:
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [{"pmid": "88880002", "doi": "10.1000/aid.paper.b"}]
                    }
                },
            )
        if "search.rcsb.org" in url:
            return httpx.Response(
                200,
                json={"total_count": 1, "result_set": [{"identifier": "2GDZ"}]},
            )
        if "data.rcsb.org/graphql" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "2GDZ",
                                "rcsb_primary_citation": {
                                    "pdbx_database_id_DOI": "10.1000/target.pdb",
                                    "pdbx_database_id_PubMed": 77770002,
                                    "title": "Target crystal structure",
                                    "rcsb_journal_abbrev": "Structure",
                                    "year": 2006,
                                },
                            }
                        ]
                    }
                },
            )
        if "api.crossref.org/works/" in url:
            return httpx.Response(200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(url)))
        if "pubpeer.com" in url:
            return httpx.Response(200, json={"publications": []})
        raise AssertionError(f"Unexpected URL: {url}")

    bdb_rows = [
        {"smiles": "CCO", "doi": "10.7270/Q2SKIPME", "pmid": None, "patent_id": "US1234567B2"},
        {"smiles": "CCC", "doi": "10.1000/target.bdb", "pmid": "77770003", "patent_id": None},
    ]

    cache = LitmusCache(tmp_path / "cache.db")
    with (
        patch.object(
            literature,
            "_resolve_target_metadata",
            return_value=("15-PGDH", "HPGD", ["CHEMBL1293255"], [], 0, [], []),
        ),
        patch.object(
            literature,
            "fetch_bindingdb_ligands_for_uniprot",
            return_value=(bdb_rows, None),
        ),
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
    ):
        report = audit_literature(uniprot_id="P15428", cache=cache, client=client)

    assert report.uniprot_id == "P15428"
    assert report.coverage.complete is True
    assert {p.doi for p in report.papers} == {
        "10.1000/target.chembl",
        "10.1000/aid.paper.a",
        "10.1000/aid.paper.b",
        "10.1000/target.bdb",
        "10.1000/target.pdb",
    }
    by_doi = {p.doi: p for p in report.papers}
    assert by_doi["10.1000/aid.paper.a"].pmid is None
    assert by_doi["10.1000/aid.paper.b"].pmid == "88880002"
    assert report.misidentified_cell_line_count == 1
    assert report.cell_line_flags[0].canonical_name == "KB"


def test_crossref_and_pubpeer_html_malformed_and_offline_provider_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-key")
    cache = LitmusCache(tmp_path / "cache.db")

    def html_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body>502 Bad Gateway</body></html>")

    with httpx.Client(transport=httpx.MockTransport(html_handler)) as client:
        rep_html = audit_literature(dois=["10.1000/html.err"], cache=cache, client=client)
    assert rep_html.coverage.complete is False
    assert rep_html.papers[0].status == "INCOMPLETE_COVERAGE"
    assert cache.get_json(CROSSREF_CACHE_NAMESPACE, "10.1000/html.err") is None
    assert cache.get_json(PUBPEER_CACHE_NAMESPACE, "doi:10.1000/html.err") is None

    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "0")

    def cr_only_handler(request: httpx.Request) -> httpx.Response:
        if "api.crossref.org/works/" in str(request.url):
            return httpx.Response(
                200, json=_crossref_ok_payload(doi=_doi_from_crossref_url(str(request.url)))
            )
        raise AssertionError("PubPeer should not be called when LITMUS_PUBPEER_ENABLED=0")

    with httpx.Client(transport=httpx.MockTransport(cr_only_handler)) as client:
        rep_disabled = audit_literature(dois=["10.1000/pp.off"], cache=cache, client=client)
    assert rep_disabled.coverage.complete is False
    assert "pubpeer" not in rep_disabled.coverage.sources_searched
    assert any(f.source == "pubpeer" for f in rep_disabled.coverage.failed_queries)

    class _OfflineProvider:
        name = "offline_local"
        uses_network = False

        def is_available(self) -> bool:
            return True

    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    with patch.object(literature, "get_data_provider", return_value=_OfflineProvider()):
        rep_offline = audit_literature(
            evidence_items=[_make_evidence(assay_id="CHEMBL777", doi="10.1000/uncached", cell_name="KB")],
            cache=cache,
        )
    assert rep_offline.coverage.complete is False
    assert rep_offline.misidentified_cell_line_count == 1
    assert any("network_disabled_by_data_provider" in f.error for f in rep_offline.coverage.failed_queries)


def test_bundled_cellosaurus_packaging_custom_json_and_tsv_overrides_and_attribution(
    tmp_path: Path,
) -> None:
    # 1. Custom JSON override without iclac_id (only cellosaurus_id stated -> iclac_id stays None!)
    custom_json = tmp_path / "custom_cellosaurus.json"
    custom_json.write_text(
        json.dumps(
            {
                "register_version": "custom-v1",
                "snapshot_date": "2026-01-01",
                "entries": [
                    {
                        "cellosaurus_id": "CVCL_ZZZZ",
                        "iclac_id": None,
                        "canonical_name": "CUSTOM-LINE-1",
                        "synonyms": ["CL1"],
                        "contamination_note": "Problematic custom line.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    fl_custom = match_cell_line_against_iclac(cell_name="CL1", iclac_path=custom_json)
    assert len(fl_custom) == 1
    assert fl_custom[0].canonical_name == "CUSTOM-LINE-1"
    assert fl_custom[0].cellosaurus_id == "CVCL_ZZZZ"
    assert fl_custom[0].iclac_id is None
    assert match_cell_line_against_iclac(free_text="20 cl1 units", iclac_path=custom_json) == []

    # 2. User-supplied official ICLAC-style TSV download via --iclac-path
    custom_tsv = tmp_path / "user_iclac.tsv"
    custom_tsv.write_text(
        "Misidentified Cell Line\tICLAC-ID\tSynonym(s)\tActual Cell Line\n"
        "USER-LINE-9\tICLAC-90001\tUL-9; UL9\tHeLa\n",
        encoding="utf-8",
    )
    fl_tsv = match_cell_line_against_iclac(cell_name="UL-9", iclac_path=custom_tsv)
    assert len(fl_tsv) == 1
    assert fl_tsv[0].canonical_name == "USER-LINE-9"
    assert fl_tsv[0].iclac_id == "ICLAC-90001"

    # 3. Attribution in THIRD_PARTY_DATA.md
    repo_root = Path(__file__).resolve().parents[1]
    third_party_md = (repo_root / "THIRD_PARTY_DATA.md").read_text(encoding="utf-8")
    for required_term in (
        "Crossref",
        "Retraction Watch",
        "PubPeer",
        "LITMUS_PUBPEER_DEVKEY",
        "Cellosaurus",
        "Cellosaurus-57.0",
        "CC BY 4.0",
    ):
        assert required_term in third_party_md

    # 4. Package resource resolution and pyproject.toml wheel invariants
    res_file = importlib.resources.files("litmus_bio").joinpath(
        "_bundled_data", "iclac_register.json"
    )
    bundled_doc = json.loads(res_file.read_text(encoding="utf-8"))
    assert bundled_doc["register_version"] == "Cellosaurus-57.0"
    assert bundled_doc["license"] == "CC-BY-4.0"
    assert len(bundled_doc["entries"]) >= 80

    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = " ".join(pyproject["project"]["dependencies"]).lower()
    assert "torch" not in core_deps
    assert pyproject["project"]["optional-dependencies"]["parquet"] == ["pyarrow>=15.0.0"]
    wheel_cfg = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel_cfg["packages"] == ["src/litmus_bio"]
    assert "benchmarks/litmus_gold_cases.json" in wheel_cfg["force-include"]
    assert (
        "data/counter_screens/alphascreen_verified_aids.json" in wheel_cfg["force-include"]
    )


@pytest.mark.live
def test_live_canary_crossref_historically_retracted_doi_and_notice_doi(tmp_path: Path) -> None:
    """Query a historically retracted public DOI and its notice DOI via live Crossref REST API."""
    retracted_doi = "10.1056/nejmoa2007621"
    notice_doi = "10.1056/nejmc2021225"
    cache = LitmusCache(tmp_path / "live_lit_cache.db")

    cr_data, cr_err = query_crossref_work(retracted_doi, cache=cache)
    assert cr_err is None, f"Live Crossref query failed: {cr_err}"
    assert cr_data is not None
    assert cr_data["is_retracted"] is True
    assert cr_data["retraction_source"] == "crossref+retraction-watch"

    notice_data, notice_err = query_crossref_work(notice_doi, cache=cache)
    assert notice_err is None, f"Live Crossref notice query failed: {notice_err}"
    assert notice_data is not None
    assert notice_data["is_retracted"] is False

    report = audit_literature(dois=[retracted_doi, notice_doi], cache=cache)
    assert isinstance(report.coverage, CoverageManifest)
    assert "crossref" in report.coverage.sources_searched
    assert report.total_unique_papers == 2
    assert report.retracted_count == 1
    by_doi = {p.doi: p for p in report.papers}
    assert by_doi[retracted_doi].is_retracted is True
    assert by_doi[retracted_doi].status == "RETRACTED"
    assert by_doi[notice_doi].is_retracted is False
    if not os.environ.get("LITMUS_PUBPEER_DEVKEY"):
        assert "pubpeer" not in report.coverage.sources_searched
        assert report.coverage.complete is False
