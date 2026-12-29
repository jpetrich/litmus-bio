"""Offline regression tests for patent evidence classification, date separation,
pagination guards, and bibliographic/full-text identifier verification.
"""

from __future__ import annotations

import httpx
import pytest

from litmus_bio.audit import forensics, literature, patents
from litmus_bio.audit.models import AssayEvidenceItem
from litmus_bio.cache import LitmusCache

SAMPLE_DOI = "10.9999/example-primary"
OTHER_DOI = "10.9999/example-other"
SAMPLE_PMID = "12345678"
OTHER_PMID = "87654321"
PIRFENIDONE_SMI = "Cc1ccc(=O)n(-c2ccccc2)c1"
PIRFENIDONE_HCL_SMI = "Cl.Cc1ccc(=O)n(-c2ccccc2)c1"


def _run_patent_mock(
    tmp_path,
    sure_docs: list[dict],
    xrefs: list[str],
    *,
    cap: int = 100,
    query_smiles: str = PIRFENIDONE_SMI,
):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/search/structure"):
            return httpx.Response(
                200,
                json={
                    "chemical_ids": [123] if sure_docs else [],
                    "total": int(bool(sure_docs)),
                },
            )
        if path.endswith("/chemical/id"):
            return httpx.Response(
                200, json=[{"chemical_id": 123, "smiles": query_smiles}]
            )
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200, json={"docs": sure_docs, "numFound": len(sure_docs)}
            )
        if "/xrefs/PatentID/" in path:
            return httpx.Response(
                200,
                json={
                    "InformationList": {
                        "Information": [{"CID": 40632, "PatentID": xrefs}]
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return patents.check_patent_prior_art(
            f"smiles:{query_smiles}",
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / "patents.db"),
            max_patents_per_compound=cap,
        )


def test_patent_section_and_flag_evidence_levels() -> None:
    doc_desc = patents._parse_surechembl_doc(
        {"ucid": "US-1111111-B2", "section": "description"}
    )
    assert doc_desc is not None
    assert doc_desc.mentioned_in_claims_or_examples is None
    assert doc_desc.evidence_level == "SECTION_MENTION"
    assert doc_desc.is_pharma_relevant is None

    doc_bg = patents._parse_surechembl_doc(
        {"ucid": "US-1111112-B2", "section": "background"}
    )
    assert doc_bg is not None
    assert doc_bg.mentioned_in_claims_or_examples is None
    assert doc_bg.evidence_level == "SECTION_MENTION"

    doc_disc = patents._parse_surechembl_doc(
        {"ucid": "US-1111113-B2", "section": "disclaimer"}
    )
    assert doc_disc is not None
    assert doc_disc.mentioned_in_claims_or_examples is None
    assert doc_disc.evidence_level == "SECTION_MENTION"

    doc_neg = patents._parse_surechembl_doc(
        {"ucid": "US-1111114-B2", "in_claims": False, "in_examples": False}
    )
    assert doc_neg is not None
    assert doc_neg.mentioned_in_claims_or_examples is False
    assert doc_neg.evidence_level == "UNKNOWN"

    doc_partial_neg = patents._parse_surechembl_doc(
        {"ucid": "US-1111115-B2", "in_claims": False}
    )
    assert doc_partial_neg is not None
    assert doc_partial_neg.mentioned_in_claims_or_examples is None

    doc_claim = patents._parse_surechembl_doc(
        {"ucid": "US-1111116-B2", "in_claims": True}
    )
    assert doc_claim is not None
    assert doc_claim.mentioned_in_claims_or_examples is True
    assert doc_claim.evidence_level == "CLAIMS"

    doc_example = patents._parse_surechembl_doc(
        {"ucid": "US-1111117-B2", "section": "worked_example"}
    )
    assert doc_example is not None
    assert doc_example.mentioned_in_claims_or_examples is True
    assert doc_example.evidence_level == "EXAMPLES"

    doc_both = patents._parse_surechembl_doc(
        {"ucid": "US-1111118-B2", "in_claims": True, "in_examples": True}
    )
    assert doc_both is not None
    assert doc_both.mentioned_in_claims_or_examples is True
    assert doc_both.evidence_level == "CLAIMS_AND_EXAMPLES"

    # Negated / comparative section labels must never promote to claims/examples.
    for negated in (
        "non-example",
        "non_example",
        "comparative example",
        "reference example",
        "not in claims",
        "non-claim",
        "non_claim",
        "counterexample",
        "description, comparative example",
    ):
        doc_neg_sec = patents._parse_surechembl_doc(
            {"ucid": "US-1111119-B2", "section": negated}
        )
        assert doc_neg_sec is not None
        assert doc_neg_sec.mentioned_in_claims_or_examples is None, negated
        assert doc_neg_sec.evidence_level == "SECTION_MENTION", negated

    doc_mixed_paren = patents._parse_surechembl_doc(
        {"ucid": "US-1111120-B2", "section": "claims (not in examples)"}
    )
    assert doc_mixed_paren is not None
    assert doc_mixed_paren.mentioned_in_claims_or_examples is True
    assert doc_mixed_paren.evidence_level == "CLAIMS"

    # Explicit negative flags must never be overridden by section strings or produce contradicting levels.
    doc_in_claims_false_sec = patents._parse_surechembl_doc(
        {"ucid": "US-1111121-B2", "in_claims": False, "section": "claims"}
    )
    assert doc_in_claims_false_sec is not None
    assert doc_in_claims_false_sec.mentioned_in_claims_or_examples is None
    assert doc_in_claims_false_sec.evidence_level == "SECTION_MENTION"

    doc_both_false_sec = patents._parse_surechembl_doc(
        {"ucid": "US-1111122-B2", "in_claims": False, "in_examples": False, "section": "claims"}
    )
    assert doc_both_false_sec is not None
    assert doc_both_false_sec.mentioned_in_claims_or_examples is False
    assert doc_both_false_sec.evidence_level == "SECTION_MENTION"

    doc_comb_false_sec = patents._parse_surechembl_doc(
        {
            "ucid": "US-1111123-B2",
            "mentioned_in_claims_or_examples": False,
            "section": "claims",
        }
    )
    assert doc_comb_false_sec is not None
    assert doc_comb_false_sec.mentioned_in_claims_or_examples is False
    assert doc_comb_false_sec.evidence_level == "SECTION_MENTION"

    doc_claims_false_examples_true = patents._parse_surechembl_doc(
        {"ucid": "US-1111124-B2", "in_claims": False, "in_examples": True, "section": "claims"}
    )
    assert doc_claims_false_examples_true is not None
    assert doc_claims_false_examples_true.mentioned_in_claims_or_examples is True
    assert doc_claims_false_examples_true.evidence_level == "EXAMPLES"


def test_surechembl_offset_pagination_keeps_items_per_page_constant(tmp_path) -> None:
    all_docs = [{"ucid": f"US-{2000000 + i}-B2"} for i in range(250)]

    for cap, expected_calls in (
        (150, [(1, 100), (2, 100)]),
        (250, [(1, 100), (2, 100), (3, 100)]),
    ):
        calls: list[tuple[int, int]] = []

        def handler(request: httpx.Request, _calls=calls) -> httpx.Response:
            page = int(request.url.params["page"])
            per_page = int(request.url.params["itemsPerPage"])
            _calls.append((page, per_page))
            start = (page - 1) * per_page
            return httpx.Response(
                200,
                json={"docs": all_docs[start : start + per_page], "numFound": len(all_docs)},
            )

        cache = LitmusCache(tmp_path / f"offset_{cap}.db")
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            docs, total, err = patents._surechembl_fetch_documents_for_chemical(
                client, cache, "456", max_patents_per_compound=cap, retries=1
            )
        assert err is None
        assert total == 250
        assert len(docs) == cap
        assert len({d.patent_id for d in docs}) == cap
        assert calls == expected_calls


def test_exact_bare_xref_does_not_mask_confirmed_salt_stereo_surechembl_hit(tmp_path) -> None:
    salt_smi = PIRFENIDONE_HCL_SMI
    free_smi = PIRFENIDONE_SMI

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/search/structure"):
            body = request.content.decode("utf-8")
            if '"connectivity"' in body:
                return httpx.Response(200, json={"chemical_ids": [901], "total": 1})
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if path.endswith("/chemical/id"):
            return httpx.Response(200, json=[{"chemical_id": 901, "smiles": free_smi}])
        if path.endswith("/search/documents_for_structures"):
            return httpx.Response(
                200,
                json={
                    "numFound": 1,
                    "docs": [{"ucid": "US-5310562-A", "ipc_or_cpc_codes": ["A61K 31/44"]}],
                },
            )
        if "/xrefs/PatentID/" in path:
            return httpx.Response(
                200,
                json={"InformationList": {"Information": [{"CID": 1, "PatentID": ["WO2022999999A1"]}]}},
            )
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = patents.check_patent_prior_art(
            f"smiles:{salt_smi}",
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / "salt_vs_xref.db"),
        )
    assert rep.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert len(rep.exact_hits) == 1
    assert len(rep.salt_or_stereo_hits) == 1


def test_patent_bare_xref_and_background_do_not_claim_exemplification(tmp_path) -> None:
    rep_xref = _run_patent_mock(tmp_path / "xref", [], ["US1111111B2"])
    assert rep_xref.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert patents.count_unique_pharma_patents(rep_xref) == 0
    assert rep_xref.unknown_relevance_patent_count == 1
    doc = rep_xref.exact_hits[0].documents[0]
    assert doc.is_pharma_relevant is None
    assert doc.evidence_level == "CROSS_REFERENCE_ONLY"

    rep_bg = _run_patent_mock(
        tmp_path / "bg",
        [
            {
                "ucid": "US-1111111-B2",
                "ipc_or_cpc_codes": ["A61K 31/44"],
                "in_claims": False,
                "in_examples": False,
            }
        ],
        [],
    )
    assert rep_bg.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert patents.count_unique_pharma_patents(rep_bg) == 1

    rep_unannotated = _run_patent_mock(
        tmp_path / "unann",
        [
            {
                "ucid": "CN-101022791-A",
                "pd": "2007-08-22",
                "ttl_en": ["Pyridone derivatives"],
            }
        ],
        [],
    )
    assert rep_unannotated.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert patents.count_unique_pharma_patents(rep_unannotated) == 0
    assert rep_unannotated.earliest_pharma_priority_date is None
    assert rep_unannotated.earliest_publication_date == "2007-08-22"
    assert rep_unannotated.exact_hits[0].earliest_pharma_priority_date is None
    assert rep_unannotated.exact_hits[0].earliest_publication_date == "2007-08-22"


def test_patent_priority_and_publication_dates_stay_separate_and_disclosure_present(
    tmp_path,
) -> None:
    rep = _run_patent_mock(
        tmp_path,
        [
            {
                "ucid": "WO-2021000001-A1",
                "ipc_or_cpc_codes": ["A61K 31/44"],
                "pd": "2021-06-15",
                "in_claims": True,
            }
        ],
        [],
    )
    assert rep.status == "PRIOR_PATENT_CLAIMED"
    assert rep.exact_hits[0].match_tier == "EXACT_PATENT_CLAIMED"
    assert rep.earliest_pharma_priority_date is None
    assert rep.earliest_publication_date == "2021-06-15"
    assert rep.exact_hits[0].earliest_pharma_priority_date is None
    assert rep.exact_hits[0].earliest_publication_date == "2021-06-15"
    assert "salt" in rep.disclaimer.lower()
    assert "surechembl" in rep.disclaimer.lower()
    assert "salt" in rep.coverage.caveat.lower()
    assert "surechembl" in rep.coverage.caveat.lower()


def test_patent_xref_cap_counted_when_surechembl_fills_cap(tmp_path) -> None:
    rep = _run_patent_mock(
        tmp_path,
        [
            {
                "ucid": "US-1111111-B2",
                "ipc_or_cpc_codes": ["C08F 2/10"],
                "ttl_en": ["Polymer manufacture"],
            }
        ],
        ["WO2222222A1", "EP3333333A1"],
        cap=1,
    )
    assert rep.coverage.complete is False
    assert rep.coverage.omitted_by_cap >= 2
    assert any("pubchem_patent_xref" in c for c in rep.coverage.pagination_caps_hit)
    assert rep.status == "INCOMPLETE_COVERAGE"


def test_surechembl_duplicate_page_stops_without_caching(tmp_path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        calls.append(page)
        if page > 3:
            return httpx.Response(502)
        return httpx.Response(
            200,
            json={
                "docs": [{"ucid": f"US-{1100000 + i}-B2"} for i in range(100)],
                "numFound": 300,
            },
        )

    cache = LitmusCache(tmp_path / "dup_pages.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        docs, total, err = patents._surechembl_fetch_documents_for_chemical(
            client,
            cache,
            "123",
            max_patents_per_compound=200,
            retries=1,
        )
    assert docs == []
    assert total == 0
    assert err is not None
    assert "pagination_no_progress" in err.error
    assert calls == [1, 2]
    assert cache.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "docs:123:cap=200") is None


@pytest.mark.parametrize("kind", ["empty", "wrong_work", "non_string_doi"])
def test_crossref_rejects_missing_or_mismatched_doi_without_caching(
    tmp_path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-only-key")
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        calls.append(str(request.url))
        if len(calls) == 1:
            if kind == "empty":
                msg = {}
            elif kind == "non_string_doi":
                msg = {"DOI": 12345}
            else:
                msg = {
                    "DOI": OTHER_DOI,
                    "title": ["Wrong work"],
                    "updated-by": [{"type": "retraction", "DOI": "10.9999/notice"}],
                }
        else:
            msg = {"DOI": SAMPLE_DOI, "title": ["Expected work"]}
        return httpx.Response(
            200, json={"status": "ok", "message-type": "work", "message": msg}
        )

    cache = LitmusCache(tmp_path / "crossref.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        assert not first.coverage.complete
        assert not first.papers[0].is_retracted
        assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI) is None

        second = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
    assert len(calls) == 2
    assert second.coverage.complete
    assert not second.papers[0].is_retracted


@pytest.mark.parametrize("endpoint", ["assay", "document"])
@pytest.mark.parametrize("mode", ["envelope_only", "wrong_id"])
def test_chembl_resolvers_reject_unverified_http_200_without_caching(
    tmp_path, endpoint: str, mode: str
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if mode == "envelope_only":
            return httpx.Response(200, json={"Message": "Temporarily unavailable"})
        if endpoint == "assay":
            return httpx.Response(
                200,
                json={"assay_chembl_id": "CHEMBL0000001", "document_chembl_id": "CHEMBL0000002"},
            )
        return httpx.Response(
            200,
            json={"document_chembl_id": "CHEMBL0000009", "doi": OTHER_DOI},
        )

    ev = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL9999991",
        chembl_document_id="CHEMBL9999992" if endpoint == "document" else None,
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://example.org",
    )
    cache = LitmusCache(tmp_path / "chembl.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(evidence_items=[ev], client=client, cache=cache)
        second = literature.audit_literature(evidence_items=[ev], client=client, cache=cache)
    assert not first.coverage.complete
    assert not second.coverage.complete
    assert first.total_unique_papers == 0
    assert len(calls) == 2


def test_other_literature_resolvers_verify_returned_ids(tmp_path) -> None:
    cache = LitmusCache(tmp_path / "resolvers.db")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/assay/aid/100/description/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "PC_AssayDescription": {
                        "aid": {"id": 999},
                        "name": "Wrong AID",
                        "xref": [{"doi": OTHER_DOI}],
                    }
                },
            )
        if "/assay/aid/101/description/JSON" in url:
            return httpx.Response(
                200,
                json={"Message": "Temporarily unavailable"},
            )
        if "data.rcsb.org/graphql" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "9ZZZ",
                                "rcsb_primary_citation": {"pdbx_database_id_DOI": OTHER_DOI},
                            }
                        ]
                    }
                },
            )
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        aid_mismatch, err_mismatch = literature.resolve_pubchem_aid_citations(
            100, client=client, cache=cache
        )
        assert aid_mismatch is None and err_mismatch is not None
        assert "pubchem_aid_mismatch:999" in err_mismatch.error
        assert cache.get_json(literature.PUBCHEM_AID_XREF_CACHE_NAMESPACE, "aid:100") is None

        aid_missing, err_missing = literature.resolve_pubchem_aid_citations(
            101, client=client, cache=cache
        )
        assert aid_missing is None and err_missing is not None
        assert cache.get_json(literature.PUBCHEM_AID_XREF_CACHE_NAMESPACE, "aid:101") is None

        pdb_out, pdb_errs = literature.resolve_pdb_primary_citations(
            ["1ABC"], client=client, cache=cache
        )
        assert pdb_out == {}
        assert len(pdb_errs) == 1
        assert "1ABC" in pdb_errs[0].error
        assert cache.get_json(literature.RCSB_CITATION_CACHE_NAMESPACE, "9ZZZ") is None


def test_forensic_lookup_skips_mismatched_rows_and_validates_jats_ids() -> None:
    def handler_skip_wrong_row(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"doi": OTHER_DOI, "pmcid": "PMC999991", "isOpenAccess": "Y"},
                            {"doi": SAMPLE_DOI, "pmcid": "PMC999992", "isOpenAccess": "Y"},
                        ]
                    }
                },
            )
        chosen = OTHER_DOI if "PMC999991" in request.url.path else SAMPLE_DOI
        return httpx.Response(
            200,
            text=(
                "<article><front><article-meta>"
                f'<article-id pub-id-type="doi">{chosen}</article-id>'
                "</article-meta></front></article>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler_skip_wrong_row)) as client:
        pmcid, xml, err = forensics.fetch_europepmc_open_access_xml(
            doi=SAMPLE_DOI, client=client
        )
    assert err is None
    assert pmcid == "PMC999992"
    assert xml is not None and SAMPLE_DOI in xml

    # Mismatched DOI inside fullTextXML <article-meta> fails closed even if search row matched.
    # Cited reference in <back><ref-list> containing requested DOI must NOT satisfy check.
    def handler_wrong_xml_doi(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"doi": SAMPLE_DOI, "pmcid": "PMC999993", "isOpenAccess": "Y"}
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            text=(
                "<article><front><article-meta>"
                f'<article-id pub-id-type="doi">{OTHER_DOI}</article-id>'
                "</article-meta></front>"
                f'<back><ref-list><ref><article-id pub-id-type="doi">{SAMPLE_DOI}</article-id></ref></ref-list></back>'
                "</article>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler_wrong_xml_doi)) as client:
        pmcid_bad, xml_bad, err_bad = forensics.fetch_europepmc_open_access_xml(
            doi=SAMPLE_DOI, client=client
        )
    assert pmcid_bad == "PMC999993"
    assert xml_bad is None
    assert err_bad is not None and "fulltext_doi_mismatch" in err_bad.error

    # PMID lookup skips non-matching PMID row and verifies article-meta PMID when present.
    def handler_pmid_mismatch(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"pmid": OTHER_PMID, "pmcid": "PMC888881", "isOpenAccess": "Y"},
                            {"pmid": SAMPLE_PMID, "pmcid": "PMC888882", "isOpenAccess": "Y"},
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            text=(
                "<article><front><article-meta>"
                f'<article-id pub-id-type="pmid">{OTHER_PMID}</article-id>'
                "</article-meta></front></article>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(handler_pmid_mismatch)) as client:
        pmcid_p, xml_p, err_p = forensics.fetch_europepmc_open_access_xml(
            pmid=SAMPLE_PMID, client=client
        )
    assert pmcid_p == "PMC888882"
    assert xml_p is None
    assert err_p is not None and "fulltext_pmid_mismatch" in err_p.error


@pytest.mark.parametrize(
    ("xml_body", "expect_err_substr"),
    [
        (
            (
                f'<!-- <article-meta><article-id pub-id-type="doi">{OTHER_DOI}</article-id></article-meta> -->'
                f'<article><front><article-meta><article-id pub-id-type="doi">{SAMPLE_DOI}</article-id>'
                '<article-id pub-id-type="pmc">PMC777777</article-id></article-meta></front></article>'
            ),
            None,
        ),
        (
            f'<article><front><article-meta><article-id pub-id-type="doi"><![CDATA[{SAMPLE_DOI}]]></article-id></article-meta></front></article>',
            None,
        ),
        (
            f'<article><front><article-meta><article-id pub-id-type="doi"><![CDATA[{OTHER_DOI}]]></article-id></article-meta></front></article>',
            "fulltext_doi_mismatch",
        ),
        (
            (
                f'<article><front><article-meta><article-id pub-id-type="doi">{SAMPLE_DOI}</article-id>'
                '<article-id pub-id-type="pmc">PMC999999</article-id></article-meta></front></article>'
            ),
            "fulltext_pmcid_mismatch",
        ),
        (
            '<article><front><article-meta><article-id pub-id-type="pmc">PMC777777</article-id></article-meta></front></article>',
            "fulltext_missing_verifying_article_id",
        ),
    ],
)
def test_forensic_jats_comments_cdata_pmcid_and_missing_id(
    xml_body: str, expect_err_substr: str | None
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            return httpx.Response(
                200,
                json={
                    "resultList": {
                        "result": [
                            {"doi": SAMPLE_DOI, "pmcid": "PMC777777", "isOpenAccess": "Y"}
                        ]
                    }
                },
            )
        return httpx.Response(200, text=xml_body)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pmcid, xml, err = forensics.fetch_europepmc_open_access_xml(
            doi=SAMPLE_DOI, client=client
        )
    if expect_err_substr is None:
        assert err is None
        assert pmcid == "PMC777777"
        assert xml is not None
    else:
        assert xml is None
        assert err is not None and expect_err_substr in err.error


def test_patent_claim_vs_example_and_exact_match_tier_derivation(tmp_path) -> None:
    rep_ex = _run_patent_mock(
        tmp_path / "ex",
        [
            {
                "ucid": "EP-1234567-B1",
                "ipc_or_cpc_codes": ["A61K 31/44"],
                "in_examples": True,
                "pd": "2012-12-01",
                "priority_date": "2009-02-01",
            }
        ],
        [],
    )
    assert rep_ex.status == "PRIOR_PATENT_EXEMPLIFIED"
    assert rep_ex.exact_hits[0].match_tier == "EXACT_PATENT_EXEMPLIFIED"
    assert rep_ex.earliest_pharma_priority_date == "2009-02-01"

    rep_claim = _run_patent_mock(
        tmp_path / "claim",
        [
            {
                "ucid": "EP-1234567-A1",
                "ipc_or_cpc_codes": ["A61K 31/44"],
                "in_claims": True,
                "in_examples": False,
                "pd": "2010-03-01",
            }
        ],
        [],
    )
    assert rep_claim.status == "PRIOR_PATENT_CLAIMED"
    assert rep_claim.exact_hits[0].match_tier == "EXACT_PATENT_CLAIMED"

    rep_bg = _run_patent_mock(
        tmp_path / "bg",
        [{"ucid": "EP-1234567-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "section": "background"}],
        [],
    )
    assert rep_bg.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert rep_bg.exact_hits[0].match_tier == "EXACT_PATENT_MENTIONED"

    rep_xref = _run_patent_mock(tmp_path / "xref", [], ["EP1234567A1"])
    assert rep_xref.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert rep_xref.exact_hits[0].match_tier == "EXACT_PATENT_CROSS_REFERENCE"
    assert "EXEMPLIFIED" not in rep_xref.exact_hits[0].match_tier


def test_patent_stem_aggregation_is_order_invariant(tmp_path) -> None:
    doc_a1 = {
        "ucid": "EP-1234567-A1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        "in_claims": False,
        "in_examples": False,
        "section": "description",
        "pd": "2010-03-01",
    }
    doc_b1 = {
        "ucid": "EP-1234567-B1",
        "ipc_or_cpc_codes": ["C07D 213/64"],
        "in_examples": True,
        "pd": "2012-12-01",
        "priority_date": "2009-02-01",
    }
    doc_claim = {
        "ucid": "EP-1234567-A2",
        "in_claims": True,
        "in_examples": False,
        "pd": "2011-01-15",
    }

    rep_fwd = _run_patent_mock(tmp_path / "fwd", [doc_a1, doc_b1, doc_claim], [])
    rep_rev = _run_patent_mock(tmp_path / "rev", [doc_b1, doc_claim, doc_a1], [])
    assert rep_fwd.model_dump() == rep_rev.model_dump()
    for rep in (rep_fwd, rep_rev):
        assert rep.status == "PRIOR_PATENT_EXEMPLIFIED"
        assert rep.earliest_publication_date == "2010-03-01"
        assert rep.earliest_pharma_priority_date == "2009-02-01"
        assert rep.exact_hits[0].pharma_patent_count == 1
        by_pid = {d.patent_id: d for d in rep.exact_hits[0].documents}
        assert set(by_pid) == {"EP1234567B1", "EP1234567A1", "EP1234567A2"}
        assert by_pid["EP1234567B1"].publication_date == "2012-12-01"
        assert by_pid["EP1234567B1"].priority_date == "2009-02-01"
        assert by_pid["EP1234567B1"].earliest_stem_publication_date == "2010-03-01"
        assert by_pid["EP1234567B1"].evidence_level == "EXAMPLES"
        assert by_pid["EP1234567B1"].is_pharma_relevant is True
        assert by_pid["EP1234567B1"].ipc_or_cpc_codes == ["C07D 213/64"]

        assert by_pid["EP1234567A1"].publication_date == "2010-03-01"
        assert by_pid["EP1234567A1"].earliest_stem_publication_date == "2010-03-01"
        assert by_pid["EP1234567A1"].evidence_level == "SECTION_MENTION"
        assert by_pid["EP1234567A1"].is_pharma_relevant is True
        assert by_pid["EP1234567A1"].ipc_or_cpc_codes == ["A61K 31/44"]

        assert by_pid["EP1234567A2"].publication_date == "2011-01-15"
        assert by_pid["EP1234567A2"].earliest_stem_publication_date == "2010-03-01"
        assert by_pid["EP1234567A2"].evidence_level == "CLAIMS"
        assert by_pid["EP1234567A2"].is_pharma_relevant is None
        assert by_pid["EP1234567A2"].ipc_or_cpc_codes == []

    # Distinct versions preserve their own pharma relevance without cross-version inheritance.
    rep_mixed_rel_a = _run_patent_mock(
        tmp_path / "rel_a",
        [
            {"ucid": "US-7777777-A1", "ipc_or_cpc_codes": ["C09B 1/00"], "pd": "2011-01-01"},
            {"ucid": "US-7777777-B2", "pd": "2012-01-01"},
        ],
        [],
    )
    rep_mixed_rel_b = _run_patent_mock(
        tmp_path / "rel_b",
        [
            {"ucid": "US-7777777-B2", "pd": "2012-01-01"},
            {"ucid": "US-7777777-A1", "ipc_or_cpc_codes": ["C09B 1/00"], "pd": "2011-01-01"},
        ],
        [],
    )
    assert rep_mixed_rel_a.model_dump() == rep_mixed_rel_b.model_dump()
    by_mixed = {d.patent_id: d for d in rep_mixed_rel_a.exact_hits[0].documents}
    assert by_mixed["US7777777A1"].is_pharma_relevant is False
    assert by_mixed["US7777777B2"].is_pharma_relevant is None
    assert by_mixed["US7777777A1"].earliest_stem_publication_date == "2011-01-01"
    assert by_mixed["US7777777B2"].earliest_stem_publication_date == "2011-01-01"


def test_surechembl_chemical_id_inchikey_consistency_and_salt_parent(tmp_path) -> None:
    def make_handler(inchikey_val: str | None, smi_val: str):
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/search/structure"):
                return httpx.Response(200, json={"chemical_ids": [123], "total": 1})
            if path.endswith("/chemical/id"):
                return httpx.Response(
                    200, json=[{"chemical_id": 123, "smiles": smi_val, "inchikey": inchikey_val}]
                )
            if path.endswith("/search/documents_for_structures"):
                return httpx.Response(
                    200,
                    json={
                        "numFound": 1,
                        "docs": [{"ucid": "EP-1234567-B1", "ipc_or_cpc_codes": ["A61K 31/44"], "in_examples": True}],
                    },
                )
            if "/xrefs/PatentID/" in path:
                return httpx.Response(
                    200, json={"InformationList": {"Information": [{"CID": 1, "PatentID": []}]}}
                )
            raise AssertionError(request.url)

        return handler

    cache_bad = LitmusCache(tmp_path / "bad_ik.db")
    with httpx.Client(
        transport=httpx.MockTransport(make_handler("LFQSCWFLJHTTHZ-UHFFFAOYSA-N", PIRFENIDONE_SMI))
    ) as client:
        rep_bad = patents.check_patent_prior_art(
            f"smiles:{PIRFENIDONE_SMI}", include_analogs=False, client=client, cache=cache_bad
        )
    assert not rep_bad.coverage.complete
    assert not rep_bad.exact_hits
    assert any(f.error == "chemical_inchikey_smiles_mismatch" for f in rep_bad.coverage.failed_queries)
    assert cache_bad.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "chem:123") is None

    # Salt candidate SMILES paired with its standardized parent InChIKey must be accepted.
    cache_salt = LitmusCache(tmp_path / "salt_ik.db")
    with httpx.Client(
        transport=httpx.MockTransport(
            make_handler("ISWRGOKTTBVCFA-UHFFFAOYSA-N", PIRFENIDONE_HCL_SMI)
        )
    ) as client:
        rep_salt = patents.check_patent_prior_art(
            f"smiles:{PIRFENIDONE_HCL_SMI}", include_analogs=False, client=client, cache=cache_salt
        )
    assert rep_salt.coverage.complete
    assert rep_salt.status == "PRIOR_PATENT_EXEMPLIFIED"
    assert len(rep_salt.exact_hits) == 1
    assert cache_salt.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "chem:123") is not None


@pytest.mark.parametrize("empty_info", [[], [{}], [{"CID": 1}]])
def test_pubchem_xref_empty_information_and_missing_patent_id_not_cached(
    tmp_path, empty_info: list[dict]
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        path = request.url.path
        if path.endswith("/search/structure"):
            return httpx.Response(200, json={"chemical_ids": [], "total": 0})
        if "/xrefs/PatentID/" in path:
            calls += 1
            info = empty_info if calls == 1 else [{"CID": 1, "PatentID": ["EP1234567A1"]}]
            return httpx.Response(200, json={"InformationList": {"Information": info}})
        raise AssertionError(request.url)

    cache = LitmusCache(tmp_path / "xref_empty.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = patents.check_patent_prior_art(
            f"smiles:{PIRFENIDONE_SMI}", include_analogs=False, client=client, cache=cache
        )
        second = patents.check_patent_prior_art(
            f"smiles:{PIRFENIDONE_SMI}", include_analogs=False, client=client, cache=cache
        )
    assert not first.coverage.complete
    assert second.coverage.complete
    assert second.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert calls == 2


def test_surechembl_below_cap_short_page_fails_closed_without_caching(tmp_path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200, json={"numFound": 2, "docs": [{"ucid": "EP-1234567-A1"}]}
            )
        return httpx.Response(
            200,
            json={
                "numFound": 2,
                "docs": [{"ucid": "EP-1234567-A1"}, {"ucid": "EP-7654321-B1"}],
            },
        )

    cache = LitmusCache(tmp_path / "short_page.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        docs_1, total_1, err_1 = patents._surechembl_fetch_documents_for_chemical(
            client, cache, "123", max_patents_per_compound=100, retries=1
        )
        assert docs_1 == [] and total_1 == 0
        assert err_1 is not None and err_1.error == "short_patent_document_page"
        assert cache.get_json(patents.SURECHEMBL_CACHE_NAMESPACE, "docs:123:cap=100") is None

        docs_2, total_2, err_2 = patents._surechembl_fetch_documents_for_chemical(
            client, cache, "123", max_patents_per_compound=100, retries=1
        )
    assert err_2 is None and total_2 == 2 and len(docs_2) == 2
    assert calls == 2


def test_pubpeer_mismatched_doi_fails_closed_without_caching_zero(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-key")
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    post_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        if request.method == "POST":
            post_calls += 1
            doi_val = OTHER_DOI if post_calls == 1 else SAMPLE_DOI
            return httpx.Response(
                200, json={"publications": [{"doi": doi_val, "total_comments": 4}]}
            )
        return httpx.Response(
            200,
            json={"status": "ok", "message-type": "work", "message": {"DOI": SAMPLE_DOI, "title": ["T"]}},
        )

    cache = LitmusCache(tmp_path / "pubpeer.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        assert not first.coverage.complete
        assert any(f.error == "pubpeer_identifier_mismatch" for f in first.coverage.failed_queries)
        assert cache.get_json(literature.PUBPEER_CACHE_NAMESPACE, f"doi:{SAMPLE_DOI}") is None

        second = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
    assert second.coverage.complete
    assert second.pubpeer_flagged_count == 1
    assert post_calls == 2


@pytest.mark.parametrize(
    "mode",
    ["retraction", "concern", "concern_then_undated_retraction", "malformed_updates"],
)
def test_crossref_notice_date_separation_and_malformed_updates(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-key")
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        calls += 1
        msg: dict = {"DOI": SAMPLE_DOI, "title": ["Synthetic"]}
        if mode == "retraction":
            msg["updated-by"] = [
                {"type": "retraction", "DOI": "10.9999/n1", "updated": {"date-parts": [[2023, 7, 12]]}}
            ]
        elif mode == "concern":
            msg["updated-by"] = [
                {
                    "type": "expression_of_concern",
                    "DOI": "10.9999/n1",
                    "updated": {"date-parts": [[2023, 7, 12]]},
                }
            ]
        elif mode == "concern_then_undated_retraction":
            msg["updated-by"] = [
                {
                    "type": "expression_of_concern",
                    "DOI": "10.9999/n1",
                    "updated": {"date-parts": [[2023, 7, 12]]},
                },
                {"type": "retraction", "DOI": "10.9999/n2"},
            ]
        elif calls == 1:
            msg["updated-by"] = {"type": "retraction", "DOI": "10.9999/n1"}
        else:
            msg["updated-by"] = [{"type": "retraction", "DOI": "10.9999/n1"}]
        return httpx.Response(200, json={"status": "ok", "message-type": "work", "message": msg})

    cache = LitmusCache(tmp_path / f"cr_{mode}.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
        if mode == "malformed_updates":
            assert not first.coverage.complete
            assert any(f.error == "malformed_crossref_updates" for f in first.coverage.failed_queries)
            assert cache.get_json(literature.CROSSREF_CACHE_NAMESPACE, SAMPLE_DOI) is None
            second = literature.audit_literature(dois=[SAMPLE_DOI], cache=cache, client=client)
            assert second.coverage.complete and second.retracted_count == 1
        else:
            paper = first.papers[0]
            assert paper.is_retracted == (mode != "concern")
            assert paper.retraction_date == ("2023-07-12" if mode == "retraction" else None)


@pytest.mark.parametrize(
    "mode",
    ["wrong_target", "duplicate_assay", "duplicate_pdb", "early_204", "missing_citation"],
)
def test_target_discovery_pagination_and_citation_completeness(
    tmp_path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-key")
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    monkeypatch.setattr(
        literature,
        "_resolve_target_metadata",
        lambda *a, **kw: ("Test", "TEST", ["CHEMBL100"], [], 0, [], []),
    )
    monkeypatch.setattr(
        literature, "fetch_bindingdb_ligands_for_uniprot", lambda *a, **kw: ([], None)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/assay.json"):
            offset = int(request.url.params["offset"])
            i = 0 if mode == "duplicate_assay" else offset
            target = "CHEMBL101" if mode == "wrong_target" and i == 1 else "CHEMBL100"
            return httpx.Response(
                200,
                json={
                    "assays": [
                        {
                            "target_chembl_id": target,
                            "assay_chembl_id": f"CHEMBL{200 + i}",
                            "document_chembl_id": f"CHEMBL{300 + i}",
                        }
                    ],
                    "page_meta": {"total_count": 2, "next": None if offset else "page2"},
                },
            )
        if path.endswith("/document.json"):
            docs = request.url.params["document_chembl_id__in"].split(",")
            return httpx.Response(
                200,
                json={"documents": [{"document_chembl_id": d, "doi": SAMPLE_DOI} for d in docs]},
            )
        if str(request.url) == literature.RCSB_SEARCH_URL:
            import json as _json

            start = _json.loads(request.content)["request_options"]["paginate"]["start"]
            if mode == "early_204" and start:
                return httpx.Response(204)
            ident = "1AAA" if not start or mode == "duplicate_pdb" else "2BBB"
            return httpx.Response(200, json={"total_count": 2, "result_set": [{"identifier": ident}]})
        if str(request.url) == literature.RCSB_GRAPHQL_URL:
            import json as _json

            entries = []
            for ident in _json.loads(request.content)["variables"]["ids"]:
                rec: dict = {"rcsb_id": ident}
                if ident != "2BBB" or mode != "missing_citation":
                    rec["rcsb_primary_citation"] = {"pdbx_database_id_DOI": SAMPLE_DOI}
                entries.append(rec)
            return httpx.Response(200, json={"data": {"entries": entries}})
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        if "crossref" in str(request.url):
            return httpx.Response(
                200,
                json={"status": "ok", "message-type": "work", "message": {"DOI": SAMPLE_DOI, "title": ["T"]}},
            )
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(
            uniprot_id="Q9ZZZ9", client=client, cache=LitmusCache(tmp_path / f"tgt_{mode}.db")
        )
    assert not rep.coverage.complete


@pytest.mark.parametrize("mode", ["truncated", "contradictory_dois", "contradictory_pmids"])
def test_forensic_xml_strict_parse_and_contradictory_ids(mode: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search"):
            row = {"doi": SAMPLE_DOI, "pmid": SAMPLE_PMID, "pmcid": "PMC123456", "isOpenAccess": "Y"}
            return httpx.Response(200, json={"resultList": {"result": [row]}})
        if mode == "truncated":
            xml = f'<article><front><article-meta><article-id pub-id-type="doi">{SAMPLE_DOI}</article-id></article-meta></front><body><p>cut'
        elif mode == "contradictory_dois":
            xml = (
                "<article><front><article-meta>"
                f'<article-id pub-id-type="doi">{OTHER_DOI}</article-id>'
                f'<article-id pub-id-type="doi">{SAMPLE_DOI}</article-id>'
                "</article-meta></front><body><p>ok</p></body></article>"
            )
        else:
            xml = (
                "<article><front><article-meta>"
                f'<article-id pub-id-type="doi">{SAMPLE_DOI}</article-id>'
                f'<article-id pub-id-type="pmid">{SAMPLE_PMID}</article-id>'
                f'<article-id pub-id-type="pmid">{OTHER_PMID}</article-id>'
                "</article-meta></front><body><p>ok</p></body></article>"
            )
        return httpx.Response(200, text=xml)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        _pmcid, body, err = forensics.fetch_europepmc_open_access_xml(
            doi=SAMPLE_DOI, pmid=SAMPLE_PMID, client=client
        )
    assert body is None
    assert err is not None


@pytest.mark.parametrize("flag_key", ["mentioned_in_claims_or_examples", "in_claims_or_examples"])
def test_ambiguous_combined_flag_never_reaches_exemplified(tmp_path, flag_key: str) -> None:
    ambig_doc = {
        "ucid": "EP-1234567-A1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        flag_key: True,
        "pd": "2010-03-01",
    }
    rep_alone = _run_patent_mock(tmp_path / f"alone_{flag_key}", [ambig_doc], [])
    assert rep_alone.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert rep_alone.exact_hits[0].match_tier == "EXACT_PATENT_MENTIONED"
    assert rep_alone.exact_hits[0].documents[0].evidence_level == "CLAIMS_OR_EXAMPLES"

    claim_doc = {
        "ucid": "EP-1234567-B1",
        "ipc_or_cpc_codes": ["A61K 31/44"],
        "in_claims": True,
        "in_examples": False,
        "pd": "2012-01-01",
    }
    rep_fwd = _run_patent_mock(tmp_path / f"merge_fwd_{flag_key}", [ambig_doc, claim_doc], [])
    rep_rev = _run_patent_mock(tmp_path / f"merge_rev_{flag_key}", [claim_doc, ambig_doc], [])
    assert rep_fwd.model_dump() == rep_rev.model_dump()
    for rep in (rep_fwd, rep_rev):
        assert rep.status == "PRIOR_PATENT_CLAIMED"
        assert rep.exact_hits[0].match_tier == "EXACT_PATENT_CLAIMED"
        assert rep.earliest_publication_date == "2010-03-01"
        assert rep.exact_hits[0].documents[0].patent_id == "EP1234567B1"
        assert rep.exact_hits[0].documents[0].publication_date == "2012-01-01"
        assert rep.exact_hits[0].documents[0].evidence_level == "CLAIMS"


@pytest.mark.parametrize("total_count_mode", ["missing", "string", "bool", "negative"])
def test_rcsb_search_malformed_or_missing_total_count_fails_closed(
    tmp_path, monkeypatch: pytest.MonkeyPatch, total_count_mode: str
) -> None:
    monkeypatch.setenv("LITMUS_PUBPEER_DEVKEY", "test-key")
    monkeypatch.setenv("LITMUS_PUBPEER_ENABLED", "1")
    monkeypatch.setattr(
        literature,
        "_resolve_target_metadata",
        lambda *a, **kw: ("Test", "TEST", [], [], 0, [], []),
    )
    monkeypatch.setattr(
        literature, "fetch_bindingdb_ligands_for_uniprot", lambda *a, **kw: ([], None)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == literature.RCSB_SEARCH_URL:
            payload: dict = {"result_set": [{"identifier": "1AAA"}]}
            if total_count_mode == "string":
                payload["total_count"] = "2"
            elif total_count_mode == "bool":
                payload["total_count"] = True
            elif total_count_mode == "negative":
                payload["total_count"] = -1
            return httpx.Response(200, json=payload)
        if str(request.url) == literature.RCSB_GRAPHQL_URL:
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
        if request.method == "POST":
            return httpx.Response(200, json={"publications": []})
        if "crossref" in str(request.url):
            return httpx.Response(
                200,
                json={"status": "ok", "message-type": "work", "message": {"DOI": SAMPLE_DOI, "title": ["T"]}},
            )
        raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rep = literature.audit_literature(
            uniprot_id="Q9ZZZ9",
            client=client,
            cache=LitmusCache(tmp_path / f"rcsb_tot_{total_count_mode}.db"),
        )
    assert not rep.coverage.complete
    assert any(
        f.source == "rcsb_search" and f.error == "malformed_rcsb_search_total_count"
        for f in rep.coverage.failed_queries
    )


