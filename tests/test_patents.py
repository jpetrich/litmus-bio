"""Offline deterministic unit tests and live canary for SureChEMBL & PubChem Patent XRef prior art."""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, inchi
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    BatchTriageResult,
    CoverageManifest,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.audit.patents import (
    PATENT_DISCLAIMER,
    PUBCHEM_PATENT_XREF_CACHE_NAMESPACE,
    SURECHEMBL_CACHE_NAMESPACE,
    PatentPriorArtReport,
    check_patent_prior_art,
    classify_patent_pharma_relevance,
    count_unique_pharma_patents,
    normalize_patent_id,
    patent_stem,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity, compute_morgan_tanimoto
from litmus_bio.config import CHEMBL_BASE, PUBCHEM_BASE, SURECHEMBL_BASE
from litmus_bio.mcp_server import mcp

PIRFENIDONE_SMILES = "Cc1ccc(=O)n(-c2ccccc2)c1"
PIRFENIDONE_HCL_SMILES = "Cl.Cc1ccc(=O)n(-c2ccccc2)c1"
PIRFENIDONE_IK = "ISWRGOKTTBVCFA-UHFFFAOYSA-N"
PIRFENIDONE_HCL_IK = inchi.MolToInchiKey(Chem.MolFromSmiles(PIRFENIDONE_HCL_SMILES))

S_IBUPROFEN_SMILES = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"
R_IBUPROFEN_SMILES = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
S_IBUPROFEN_IK = inchi.MolToInchiKey(Chem.MolFromSmiles(S_IBUPROFEN_SMILES))
R_IBUPROFEN_IK = inchi.MolToInchiKey(Chem.MolFromSmiles(R_IBUPROFEN_SMILES))

IMATINIB_SMILES = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
IMATINIB_CLOSE_ANALOG_SMILES = "Cc1ccc(NC(=O)c2ccc(CN3CCN(CC)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
IMATINIB_DISTANT_ANALOG_SMILES = "Cc1ccc(NC(=O)c2ccccc2)cc1Nc1nccc(-c2cccnc2)n1"
IMATINIB_CLOSE_IK = inchi.MolToInchiKey(Chem.MolFromSmiles(IMATINIB_CLOSE_ANALOG_SMILES))
IMATINIB_DISTANT_IK = inchi.MolToInchiKey(Chem.MolFromSmiles(IMATINIB_DISTANT_ANALOG_SMILES))

ACRISORCIN_MIXTURE_SMILES = "CCCCCCc1ccc(O)cc1O.Nc1c2ccccc2nc2ccccc12"


def _make_mock_client(
    *,
    structure_map: dict[str, tuple[list[Any], int]] | None = None,
    chemicals: dict[str, dict[str, Any]] | None = None,
    docs_by_chem: dict[str, tuple[list[dict[str, Any]], int]] | None = None,
    pubchem_xrefs_by_ik: dict[str, list[str]] | None = None,
    surechembl_status: int = 200,
    surechembl_html_error: bool = False,
    pubchem_status: int = 200,
    request_log: list[tuple[str, str]] | None = None,
) -> httpx.Client:
    s_map = structure_map or {}
    c_map = chemicals or {}
    d_map = docs_by_chem or {}
    x_map = pubchem_xrefs_by_ik or {}

    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if request_log is not None:
            request_log.append((request.method, url_str))

        if url_str.startswith(SURECHEMBL_BASE):
            if surechembl_status != 200:
                return httpx.Response(
                    surechembl_status,
                    json={"detail": f"Upstream error {surechembl_status}"},
                )
            if surechembl_html_error:
                return httpx.Response(
                    200,
                    text="<html><body>502 Bad Gateway</body></html>",
                    headers={"content-type": "text/html"},
                )

            path = request.url.path
            if path.endswith("/search/structure"):
                body = json.loads(request.content.decode("utf-8"))
                stype = body["struct_search_type"]
                ids, total = s_map.get(stype, ([], 0))
                return httpx.Response(
                    200,
                    json={
                        "structure": body["struct"],
                        "search_type": stype,
                        "chemical_ids": ids,
                        "total": total,
                        "page": 1,
                        "items_per_page": body.get("items_per_page", 50),
                    },
                )
            if path.endswith("/chemical/id"):
                req_ids = [s.strip() for s in request.url.params.get("ids", "").split(",") if s.strip()]
                out = [c_map[cid] for cid in req_ids if cid in c_map]
                return httpx.Response(200, json=out)
            if path.endswith("/search/documents_for_structures"):
                cid = request.url.params.get("chemicalIds", "")
                page = int(request.url.params.get("page", "1"))
                per_page = int(request.url.params.get("itemsPerPage", "100"))
                all_docs, num_found = d_map.get(cid, ([], 0))
                start = (page - 1) * per_page
                page_docs = all_docs[start : start + per_page]
                return httpx.Response(
                    200,
                    json={"numFound": num_found, "start": start, "docs": page_docs},
                )

        if url_str.startswith(PUBCHEM_BASE):
            if pubchem_status != 200:
                return httpx.Response(pubchem_status, json={"error": f"HTTP {pubchem_status}"})
            for ik, pids in x_map.items():
                if f"/inchikey/{ik}/xrefs/PatentID/JSON" in url_str:
                    return httpx.Response(
                        200,
                        json={
                            "InformationList": {
                                "Information": [{"CID": 1001, "PatentID": pids}]
                            }
                        },
                    )
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}},
            )

        return httpx.Response(404, json={"detail": "Unhandled test route"})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def test_exact_stereo_match_pharma_priority_date_and_top_assignees(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "patents.db")
    client = _make_mock_client(
        structure_map={
            "identical": ([4708], 1),
            "connectivity": ([4708], 1),
            "similarity": ([[4708, 1.0]], 1),
        },
        chemicals={
            "4708": {
                "chemical_id": "4708",
                "smiles": PIRFENIDONE_SMILES,
                "inchi_key": PIRFENIDONE_IK,
                "name": "Pirfenidone",
            }
        },
        docs_by_chem={
            "4708": (
                [
                    {
                        "ucid": "WO-2021123456-A1",
                        "fam": "9001",
                        "pa": ["PFIZER INC", "PFIZER INC."],
                        "priority_date": "2019-11-04",
                        "pd": 20210514,
                        "ipc_or_cpc_codes": ["A61K 31/4412", "C07D 213/64"],
                        "ttl_en": ["Pyridone derivatives as antifibrotic inhibitors"],
                        "in_examples": True,
                        "mentioned_in_claims_or_examples": True,
                    },
                    {
                        "ucid": "US-10888999-B2",
                        "fam": "9002",
                        "pa": ["PFIZER INC."],
                        "priority_date": "2018-03-15",
                        "pd": 20200922,
                        "ipc_or_cpc_codes": ["A61P 11/00"],
                        "ttl_en": ["Pharmaceutical compositions for treating pulmonary fibrosis"],
                        "in_examples": True,
                        "mentioned_in_claims_or_examples": True,
                    },
                    {
                        "ucid": "EP-3111222-A1",
                        "fam": "9003",
                        "pa": ["ROCHE INNOVATION CENTER"],
                        "priority_date": "2020-01-20",
                        "pd": 20210728,
                        "ipc_or_cpc_codes": ["C07D 213/64"],
                        "ttl_en": ["Heterocyclic TGF-beta antagonists"],
                    },
                    {
                        # Older non-pharma dye filing MUST NOT skew earliest_pharma_priority_date or top_assignees
                        "ucid": "DE-19950001-A1",
                        "fam": "1001",
                        "pa": ["TEXTILE DYE GMBH"],
                        "priority_date": "1995-02-01",
                        "pd": 19960810,
                        "ipc_or_cpc_codes": ["C09B 29/00"],
                        "ttl_en": ["Disperse dye intermediate for synthetic fibers"],
                    },
                ],
                4,
            )
        },
    )

    report = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        client=client,
        cache=cache,
        base_backoff=0.0,
    )
    assert report.status == "PRIOR_PATENT_EXEMPLIFIED"
    assert report.parent_inchikey == PIRFENIDONE_IK
    assert report.exact_stereo_inchikey == PIRFENIDONE_IK
    assert report.earliest_pharma_priority_date == "2018-03-15"
    assert report.earliest_publication_date == "2020-09-22"
    assert report.top_assignees == ["PFIZER INC.", "ROCHE INNOVATION CENTER"]
    assert len(report.exact_hits) == 1
    assert report.exact_hits[0].surechembl_id == "SCHEMBL4708"
    assert report.exact_hits[0].pharma_patent_count == 3
    assert report.exact_hits[0].non_pharma_patent_count == 1
    assert report.non_pharma_patent_count == 1
    assert report.disclaimer == PATENT_DISCLAIMER
    assert report.coverage.complete is True
    assert report.coverage.failed_queries == []


def test_opposite_enantiomer_cxsmiles_and_hcl_salt_never_promoted_to_exact(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "stereo_salt.db")

    # 1. Query (S)-ibuprofen when only (R)-ibuprofen is exemplified in patents
    client_enantiomer = _make_mock_client(
        structure_map={
            "identical": ([], 0),
            "connectivity": ([901], 1),
            "similarity": ([[901, 1.0]], 1),
        },
        chemicals={
            "901": {
                "chemical_id": "901",
                "smiles": R_IBUPROFEN_SMILES,
                "inchi_key": R_IBUPROFEN_IK,
            }
        },
        docs_by_chem={
            "901": (
                [
                    {
                        "ucid": "US-6123456-A",
                        "pa": ["MERCK SHARP & DOHME"],
                        "priority_date": "2017-06-01",
                        "ipc_or_cpc_codes": ["A61K 31/192"],
                        "ttl_en": ["Chiral arylpropionic acid pharmaceutical compositions"],
                    }
                ],
                1,
            )
        },
    )
    rep_enantiomer = check_patent_prior_art(S_IBUPROFEN_SMILES, client=client_enantiomer, cache=cache)
    assert rep_enantiomer.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_enantiomer.exact_hits == []
    assert len(rep_enantiomer.salt_or_stereo_hits) == 1
    assert rep_enantiomer.salt_or_stereo_hits[0].match_tier == "SALT_OR_STEREO_PATENT_MATCH"
    assert rep_enantiomer.exact_stereo_inchikey == S_IBUPROFEN_IK

    # 2. Query CXSMILES relative stereo `|r|` against absolute (S)-enantiomer
    cx_rel_query = f"{S_IBUPROFEN_SMILES} |r|"
    client_cx = _make_mock_client(
        structure_map={"identical": ([], 0), "connectivity": ([902], 1), "similarity": ([], 0)},
        chemicals={"902": {"chemical_id": "902", "smiles": S_IBUPROFEN_SMILES, "inchi_key": S_IBUPROFEN_IK}},
        docs_by_chem={
            "902": (
                [{"ucid": "WO-2020111222-A1", "ipc_or_cpc_codes": ["A61K 31/192"], "pd": 20200601}],
                1,
            )
        },
    )
    rep_cx = check_patent_prior_art(cx_rel_query, client=client_cx, cache=LitmusCache(tmp_path / "cx.db"))
    assert rep_cx.exact_stereo_inchikey is None
    assert rep_cx.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_cx.exact_hits == []

    # 3a. Free-base query when patent corpus only exemplifies HCl salt
    client_salt_corpus = _make_mock_client(
        structure_map={
            "identical": ([], 0),
            "connectivity": ([], 0),
            "similarity": ([[22492268, 0.96]], 1),
        },
        chemicals={
            "22492268": {
                "chemical_id": "22492268",
                "smiles": PIRFENIDONE_HCL_SMILES,
                "inchi_key": PIRFENIDONE_HCL_IK,
            }
        },
        docs_by_chem={
            "22492268": (
                [
                    {
                        "ucid": "EP-2999888-B1",
                        "pa": ["INTERMUNE, INC."],
                        "pd": 20160412,
                        "ipc_or_cpc_codes": ["A61K 31/44"],
                        "ttl_en": ["Hydrochloride salt of 5-methyl-1-phenylpyridin-2-one"],
                    }
                ],
                1,
            )
        },
    )
    rep_salt_a = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        client=client_salt_corpus,
        cache=LitmusCache(tmp_path / "salt_a.db"),
    )
    assert rep_salt_a.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_salt_a.exact_hits == []
    assert len(rep_salt_a.salt_or_stereo_hits) == 1

    # 3b. HCl salt query when patent corpus only exemplifies free base
    client_freebase_corpus = _make_mock_client(
        structure_map={
            "identical": ([4708], 1),
            "connectivity": ([4708], 1),
            "similarity": ([[4708, 0.96]], 1),
        },
        chemicals={
            "4708": {
                "chemical_id": "4708",
                "smiles": PIRFENIDONE_SMILES,
                "inchi_key": PIRFENIDONE_IK,
            }
        },
        docs_by_chem={
            "4708": (
                [
                    {
                        "ucid": "US-5310562-A",
                        "pa": ["MARNAC INC."],
                        "pd": 19940510,
                        "ipc_or_cpc_codes": ["A61K 31/44"],
                        "ttl_en": ["Pharmaceutical pyridone therapy"],
                    }
                ],
                1,
            )
        },
    )
    rep_salt_b = check_patent_prior_art(
        PIRFENIDONE_HCL_SMILES,
        client=client_freebase_corpus,
        cache=LitmusCache(tmp_path / "salt_b.db"),
    )
    assert rep_salt_b.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_salt_b.exact_hits == []
    assert len(rep_salt_b.salt_or_stereo_hits) == 1


def test_analog_tanimoto_threshold_filtering_uses_local_rdkit_morgan(tmp_path: Path) -> None:
    close_tan = compute_morgan_tanimoto(IMATINIB_SMILES, IMATINIB_CLOSE_ANALOG_SMILES)
    distant_tan = compute_morgan_tanimoto(IMATINIB_SMILES, IMATINIB_DISTANT_ANALOG_SMILES)
    assert close_tan >= 0.85
    assert 0.68 <= distant_tan < 0.85

    # Server claims high score (0.93) for both, but local RDKit Morgan r=2 Tanimoto must exclude distant_tan!
    client = _make_mock_client(
        structure_map={
            "identical": ([], 0),
            "connectivity": ([], 0),
            "similarity": ([[7001, 0.94], [7002, 0.93]], 2),
        },
        chemicals={
            "7001": {
                "chemical_id": "7001",
                "smiles": IMATINIB_CLOSE_ANALOG_SMILES,
                "inchi_key": IMATINIB_CLOSE_IK,
            },
            "7002": {
                "chemical_id": "7002",
                "smiles": IMATINIB_DISTANT_ANALOG_SMILES,
                "inchi_key": IMATINIB_DISTANT_IK,
            },
        },
        docs_by_chem={
            "7001": (
                [
                    {
                        "ucid": "WO-2022000111-A1",
                        "pa": ["NOVARTIS AG"],
                        "priority_date": "2020-08-19",
                        "ipc_or_cpc_codes": ["C07D 401/04", "A61K 31/506"],
                        "ttl_en": ["Pyrimidine tyrosine kinase inhibitors"],
                    }
                ],
                1,
            ),
            "7002": (
                [
                    {
                        "ucid": "WO-2015999999-A1",
                        "pa": ["GENERIC CORP"],
                        "ipc_or_cpc_codes": ["A61K 31/506"],
                        "ttl_en": ["Kinase inhibitors"],
                    }
                ],
                1,
            ),
        },
    )

    rep = check_patent_prior_art(
        IMATINIB_SMILES,
        min_tanimoto=0.85,
        client=client,
        cache=LitmusCache(tmp_path / "analogs.db"),
    )
    assert rep.status == "CLOSE_PATENT_ANALOG_ONLY"
    assert len(rep.analog_hits) == 1
    assert rep.analog_hits[0].surechembl_id == "SCHEMBL7001"
    assert rep.analog_hits[0].tanimoto == close_tan
    assert rep.earliest_pharma_priority_date == "2020-08-19"

    # When only the below-threshold candidate exists, report clean absence of hits
    client_below_only = _make_mock_client(
        structure_map={"identical": ([], 0), "connectivity": ([], 0), "similarity": ([[7002, 0.93]], 1)},
        chemicals={
            "7002": {
                "chemical_id": "7002",
                "smiles": IMATINIB_DISTANT_ANALOG_SMILES,
                "inchi_key": IMATINIB_DISTANT_IK,
            }
        },
        docs_by_chem={"7002": ([{"ucid": "WO-2015999999-A1", "ipc_or_cpc_codes": ["A61K 31/506"]}], 1)},
    )
    rep_none = check_patent_prior_art(
        IMATINIB_SMILES,
        min_tanimoto=0.85,
        client=client_below_only,
        cache=LitmusCache(tmp_path / "analogs_below.db"),
    )
    assert rep_none.status == "NO_PATENT_HITS_IN_SEARCHED_SOURCES"
    assert rep_none.analog_hits == []
    assert rep_none.coverage.complete is True


def test_non_pharma_c09b_dye_patents_separated_without_false_alarm(tmp_path: Path) -> None:
    assert classify_patent_pharma_relevance(ipc_or_cpc_codes=["C09B 1/00"], title="Disperse dye") is False
    assert classify_patent_pharma_relevance(ipc_or_cpc_codes=["H01L 51/50"], title="OLED emitter") is False
    assert classify_patent_pharma_relevance(ipc_or_cpc_codes=["A61K 31/44"], title="Composition") is True
    assert classify_patent_pharma_relevance(title="Pyridone derivatives") is None

    dye_smiles = "O=C1c2ccccc2C(=O)c2c(N)ccc(O)c12"
    dye_ik = inchi.MolToInchiKey(Chem.MolFromSmiles(dye_smiles))
    client = _make_mock_client(
        structure_map={"identical": ([555], 1), "connectivity": ([555], 1), "similarity": ([[555, 1.0]], 1)},
        chemicals={"555": {"chemical_id": "555", "smiles": dye_smiles, "inchi_key": dye_ik}},
        docs_by_chem={
            "555": (
                [
                    {
                        "ucid": "EP-0555111-A1",
                        "pa": ["BASF SE"],
                        "pd": 20120501,
                        "ipc_or_cpc_codes": ["C09B 1/28", "D06P 1/18"],
                        "ttl_en": ["Anthraquinone disperse dyes for polyester textile fibers"],
                    },
                    {
                        "ucid": "JP-2015111222-A",
                        "pa": ["SUMITOMO CHEMICAL CO"],
                        "pd": 20150709,
                        "ipc_or_cpc_codes": ["C08L 67/02", "C09B 1/50"],
                        "ttl_en": ["Colored thermoplastic resin molding composition"],
                    },
                ],
                2,
            )
        },
        # Unannotated bare PubChem PatentID must remain unknown (None / CROSS_REFERENCE_ONLY)
        # rather than being promoted to pharma-relevant or assumed non-pharma.
        pubchem_xrefs_by_ik={dye_ik: ["EP-0555111-A1", "US-4999111-A"]},
    )

    rep = check_patent_prior_art(dye_smiles, client=client, cache=LitmusCache(tmp_path / "dye.db"))
    assert rep.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert rep.non_pharma_patent_count == 2
    assert rep.unknown_relevance_patent_count == 1
    assert len(rep.non_pharma_hits) == 2
    assert rep.exact_hits[0].pharma_patent_count == 0
    assert rep.exact_hits[0].non_pharma_patent_count == 2
    assert rep.exact_hits[0].unknown_relevance_patent_count == 1
    assert rep.earliest_pharma_priority_date is None
    assert rep.top_assignees == []
    assert rep.coverage.complete is True
    xref_doc = next(d for d in rep.exact_hits[0].documents if d.patent_id == "US4999111A")
    assert xref_doc.is_pharma_relevant is None
    assert xref_doc.evidence_level == "CROSS_REFERENCE_ONLY"

    rep_incl = check_patent_prior_art(
        dye_smiles,
        pharma_only_filter=False,
        client=client,
        cache=LitmusCache(tmp_path / "dye.db"),
    )
    assert rep_incl.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert set(rep_incl.top_assignees) == {"BASF SE", "SUMITOMO CHEMICAL CO"}

    client_pure_non_pharma = _make_mock_client(
        structure_map={"identical": ([555], 1), "connectivity": ([555], 1), "similarity": ([[555, 1.0]], 1)},
        chemicals={"555": {"chemical_id": "555", "smiles": dye_smiles, "inchi_key": dye_ik}},
        docs_by_chem={
            "555": (
                [
                    {
                        "ucid": "EP-0555111-A1",
                        "pa": ["BASF SE"],
                        "pd": 20120501,
                        "ipc_or_cpc_codes": ["C09B 1/28", "D06P 1/18"],
                        "ttl_en": ["Anthraquinone disperse dyes for polyester textile fibers"],
                    }
                ],
                1,
            )
        },
    )
    rep_pure = check_patent_prior_art(
        dye_smiles, client=client_pure_non_pharma, cache=LitmusCache(tmp_path / "dye_pure.db")
    )
    assert rep_pure.status == "NON_PHARMA_PATENTS_ONLY"
    assert rep_pure.non_pharma_patent_count == 1
    assert rep_pure.unknown_relevance_patent_count == 0
    assert rep_pure.coverage.complete is True


def test_multi_api_mixture_acrisorcin_quarantined_with_zero_network(tmp_path: Path) -> None:
    req_log: list[tuple[str, str]] = []
    client = _make_mock_client(request_log=req_log)

    rep = check_patent_prior_art(
        ACRISORCIN_MIXTURE_SMILES,
        client=client,
        cache=LitmusCache(tmp_path / "mix.db"),
    )
    assert rep.status == "QUARANTINED_MIXTURE"
    assert rep.exact_hits == []
    assert rep.salt_or_stereo_hits == []
    assert rep.analog_hits == []
    assert rep.disclaimer == PATENT_DISCLAIMER
    assert req_log == []


def test_surechembl_503_with_pubchem_xref_fallback_is_fail_closed_and_uncached(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "fail_closed.db")

    # 1. SureChEMBL returns 503 while PubChem Patent XRef succeeds
    client_503_with_xref = _make_mock_client(
        surechembl_status=503,
        pubchem_xrefs_by_ik={
            PIRFENIDONE_IK: ["WO-2021123456-A1", "US-5310562-A"],
        },
    )
    rep_fallback = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        client=client_503_with_xref,
        cache=cache,
        retries=2,
        base_backoff=0.0,
    )
    assert rep_fallback.status == "PATENT_CROSS_REFERENCE_ONLY"
    assert count_unique_pharma_patents(rep_fallback) == 0
    assert rep_fallback.coverage.complete is False
    assert rep_fallback.coverage.direct_evidence_complete is False
    assert any(f.source == "surechembl" and "503" in f.error for f in rep_fallback.coverage.failed_queries)
    assert len(rep_fallback.exact_hits) == 1
    doc_ids = [d.patent_id for d in rep_fallback.exact_hits[0].documents]
    assert doc_ids == ["WO2021123456A1", "US5310562A"]
    assert all(
        d.source == "pubchem_patent_xref"
        and d.is_pharma_relevant is None
        and d.evidence_level == "CROSS_REFERENCE_ONLY"
        for d in rep_fallback.exact_hits[0].documents
    )

    # Verify ZERO failed SureChEMBL responses were cached in `surechembl_v3`
    with cache._connect() as con:
        sc_rows = con.execute(
            "SELECT COUNT(*) FROM kv_cache WHERE namespace = ?",
            (SURECHEMBL_CACHE_NAMESPACE,),
        ).fetchone()[0]
    assert sc_rows == 0

    # When SureChEMBL recovers on the next invocation against the SAME cache, coverage becomes complete!
    client_recovered = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([4708], 1), "similarity": ([[4708, 1.0]], 1)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={
            "4708": (
                [
                    {
                        "ucid": "WO-2021123456-A1",
                        "pa": ["INTERMUNE, INC."],
                        "priority_date": "2019-01-10",
                        "ipc_or_cpc_codes": ["A61K 31/44"],
                    }
                ],
                1,
            )
        },
    )
    rep_recovered = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        client=client_recovered,
        cache=cache,
        base_backoff=0.0,
    )
    assert rep_recovered.coverage.complete is True
    assert rep_recovered.coverage.failed_queries == []

    # 2. SureChEMBL HTML-on-200 error + PubChem 404 -> INCOMPLETE_COVERAGE (never clean absence!)
    cache_empty_err = LitmusCache(tmp_path / "html_err.db")
    client_html_err = _make_mock_client(surechembl_html_error=True)
    rep_html = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        client=client_html_err,
        cache=cache_empty_err,
        retries=1,
        base_backoff=0.0,
    )
    assert rep_html.status == "INCOMPLETE_COVERAGE"
    assert rep_html.coverage.complete is False
    assert len(rep_html.coverage.failed_queries) >= 1


def test_pagination_cap_sets_omitted_by_cap_and_incomplete_coverage(tmp_path: Path) -> None:
    docs = [
        {
            "ucid": f"WO-2022{100000 + i}-A1",
            "pa": ["PFIZER INC."],
            "pd": 20220101 + i,
            "ipc_or_cpc_codes": ["A61K 31/44"],
            "ttl_en": [f"Pyridone inhibitor series {i}"],
        }
        for i in range(12)
    ]
    client = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([4708], 1), "similarity": ([[4708, 1.0]], 1)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={"4708": (docs, 12)},
    )
    rep = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        max_patents_per_compound=3,
        client=client,
        cache=LitmusCache(tmp_path / "cap.db"),
    )
    assert rep.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert rep.earliest_pharma_priority_date is None
    assert rep.earliest_publication_date == "2022-01-01"
    assert len(rep.exact_hits[0].documents) == 3
    assert rep.coverage.omitted_by_cap == 9
    assert any("omitted_9_of_12" in cap for cap in rep.coverage.pagination_caps_hit)
    assert rep.coverage.complete is False


def test_30_day_cache_ttl_serves_fresh_and_refetches_expired(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "ttl.db")
    req_log: list[tuple[str, str]] = []
    client = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={"4708": ([{"ucid": "US-5310562-A", "ipc_or_cpc_codes": ["A61K 31/44"]}], 1)},
        request_log=req_log,
    )

    rep1 = check_patent_prior_art(PIRFENIDONE_SMILES, include_analogs=False, client=client, cache=cache)
    assert rep1.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    first_call_requests = len(req_log)
    assert first_call_requests > 0

    # Second call within 30 days hits SQLite cache with ZERO new HTTP requests
    rep2 = check_patent_prior_art(PIRFENIDONE_SMILES, include_analogs=False, client=client, cache=cache)
    assert rep2.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert len(req_log) == first_call_requests

    # Age cached payloads to 31 days (> 30d TTL) -> must expire and re-fetch upstream
    expired_ts = (datetime.now(UTC) - timedelta(days=31)).isoformat()
    with cache._connect() as con:
        rows = con.execute(
            "SELECT namespace, cache_key, payload_json FROM kv_cache WHERE namespace IN (?, ?)",
            (SURECHEMBL_CACHE_NAMESPACE, PUBCHEM_PATENT_XREF_CACHE_NAMESPACE),
        ).fetchall()
        assert len(rows) > 0
        for row in rows:
            data = json.loads(row["payload_json"])
            data["cached_at_utc"] = expired_ts
            con.execute(
                "UPDATE kv_cache SET payload_json = ? WHERE namespace = ? AND cache_key = ?",
                (json.dumps(data), row["namespace"], row["cache_key"]),
            )

    rep3 = check_patent_prior_art(PIRFENIDONE_SMILES, include_analogs=False, client=client, cache=cache)
    assert rep3.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert len(req_log) == first_call_requests * 2


def test_bindingdb_patent_id_cross_linking_and_deduplication(tmp_path: Path) -> None:
    assert normalize_patent_id("WO-2021/123456 A1") == "WO2021123456A1"
    assert patent_stem("US8592440B2") == "US8592440"

    bdb_items = [
        AssayEvidenceItem(
            source="bindingdb",
            assay_id="BDB:WO2021123456A1",
            relationship="EXACT_STEREO",
            outcome="Active",
            patent_id="WO2021123456A1",
            url="https://www.bindingdb.org/rwd/bind/chemsearch/marvin/MolStructure.jsp?monomerid=1",
        ),
        AssayEvidenceItem(
            source="bindingdb",
            assay_id="BDB:US8592440",
            relationship="EXACT_STEREO",
            outcome="Active",
            patent_id="US8592440",
            url="https://www.bindingdb.org/rwd/bind/chemsearch/marvin/MolStructure.jsp?monomerid=2",
        ),
    ]
    client = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={
            "4708": (
                [
                    {"ucid": "WO-2021123456-A1", "ipc_or_cpc_codes": ["A61K 31/44"]},
                    {"ucid": "US-8592440-B2", "ipc_or_cpc_codes": ["C07D 213/64"]},
                    {"ucid": "EP-3999999-A1", "ipc_or_cpc_codes": ["A61P 11/00"]},
                ],
                3,
            )
        },
        pubchem_xrefs_by_ik={PIRFENIDONE_IK: ["WO-2021123456-A1", "US-8592440-B2"]},
    )

    rep = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        include_analogs=False,
        existing_evidence=bdb_items,
        client=client,
        cache=LitmusCache(tmp_path / "bdb_dedup.db"),
    )
    assert rep.exact_hits[0].pharma_patent_count == 3
    assert rep.cross_linked_bindingdb_patents == ["US8592440B2", "WO2021123456A1"]
    docs_by_id = {d.patent_id: d for d in rep.exact_hits[0].documents}
    assert docs_by_id["WO2021123456A1"].also_in_bindingdb is True
    assert docs_by_id["US8592440B2"].also_in_bindingdb is True
    assert docs_by_id["EP3999999A1"].also_in_bindingdb is False
    assert count_unique_pharma_patents(rep, existing_evidence=bdb_items) == 3


def test_offline_data_provider_blocks_network_egress_fail_closed() -> None:
    class _OfflineProvider:
        name = "local_airgapped"
        uses_network = False

        def is_available(self) -> bool:
            return True

    req_log: list[tuple[str, str]] = []
    client = _make_mock_client(request_log=req_log)
    rep = check_patent_prior_art(PIRFENIDONE_SMILES, client=client, provider=_OfflineProvider())
    assert rep.status == "INCOMPLETE_COVERAGE"
    assert rep.coverage.complete is False
    assert req_log == []


def test_cli_patents_batch_formats_audit_triage_and_mcp_json_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Force stderr.isatty() -> True to guarantee spinners never leak onto --json stdout
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    runner = CliRunner()

    mock_report = PatentPriorArtReport(
        query_smiles=PIRFENIDONE_SMILES,
        parent_inchikey=PIRFENIDONE_IK,
        exact_stereo_inchikey=PIRFENIDONE_IK,
        status="PRIOR_PATENT_EXEMPLIFIED",
        earliest_pharma_priority_date="1994-05-10",
        top_assignees=["MARNAC INC."],
        coverage=CoverageManifest(sources_searched=["surechembl", "pubchem_patent_xref"], complete=True),
    )

    # 1. Single compound `litmus patents --compound ... --json`
    with patch("litmus_bio.audit.patents.check_patent_prior_art", return_value=mock_report):
        r_single = runner.invoke(
            cli.app,
            ["patents", "--compound", PIRFENIDONE_SMILES, "--min-tanimoto", "0.85", "--json"],
        )
        assert r_single.exit_code == 0, r_single.output
        parsed_single = json.loads(r_single.stdout)
        assert parsed_single["status"] == "PRIOR_PATENT_EXEMPLIFIED"
        assert "NOT a legal freedom-to-operate" in parsed_single["disclaimer"]

    # 2. Batch CSV & SDF input reusing `chem/io.py` + `--output` CSV
    csv_in = tmp_path / "hits.csv"
    csv_in.write_text(
        f"id,smiles\nCMPD_1,{PIRFENIDONE_SMILES}\nCMPD_2,{ACRISORCIN_MIXTURE_SMILES}\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "hits_with_patents.csv"

    sdf_in = tmp_path / "pose_hits.sdf"
    mol_3d = Chem.AddHs(Chem.MolFromSmiles(S_IBUPROFEN_SMILES))
    AllChem.EmbedMolecule(mol_3d, randomSeed=17)
    mol_3d.SetProp("_Name", "SECRET_INTERNAL_ID_01")
    with Chem.SDWriter(str(sdf_in)) as writer:
        writer.write(mol_3d)

    mock_client = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={
            "4708": (
                [
                    {
                        "ucid": "US-5310562-A",
                        "pa": ["MARNAC INC."],
                        "priority_date": "1994-05-10",
                        "ipc_or_cpc_codes": ["A61K 31/44"],
                    }
                ],
                1,
            )
        },
    )
    isolated_cache = LitmusCache(tmp_path / "cli_batch.db")
    with (
        patch("litmus_bio.audit.patents.httpx.Client", return_value=mock_client),
        patch("litmus_bio.audit.patents._LitmusCache", return_value=isolated_cache),
    ):
        r_batch = runner.invoke(
            cli.app,
            ["patents", "--input", str(csv_in), "--output", str(csv_out), "--json"],
        )
        assert r_batch.exit_code == 0, r_batch.output
        parsed_batch = json.loads(r_batch.stdout)
        assert parsed_batch["total"] == 2
        assert parsed_batch["rollup"]["exact_structure_patent_mentioned"] == 1
        assert parsed_batch["rollup"]["quarantined_mixture"] == 1

        with csv_out.open("r", encoding="utf-8", newline="") as fh:
            out_rows = list(csv.DictReader(fh))
        assert len(out_rows) == 2
        assert out_rows[0]["id"] == "CMPD_1"
        assert out_rows[0]["litmus_patent_status"] == "EXACT_STRUCTURE_PATENT_MENTIONED"
        assert out_rows[0]["litmus_pharma_patent_hits"] == "1"
        assert out_rows[1]["litmus_patent_status"] == "QUARANTINED_MIXTURE"

    mock_sdf_client = _make_mock_client(
        structure_map={"identical": ([], 0), "connectivity": ([], 0), "similarity": ([], 0)}
    )
    with (
        patch("litmus_bio.audit.patents.httpx.Client", return_value=mock_sdf_client),
        patch("litmus_bio.audit.patents._LitmusCache", return_value=LitmusCache(tmp_path / "sdf.db")),
    ):
        r_sdf = runner.invoke(cli.app, ["patents", "--input", str(sdf_in), "--json"])
        assert r_sdf.exit_code == 0, r_sdf.output
        parsed_sdf = json.loads(r_sdf.stdout)
        assert parsed_sdf["items"][0]["local_label"] == "SECRET_INTERNAL_ID_01"
        assert parsed_sdf["items"][0]["status"] == "NO_PATENT_HITS_IN_SEARCHED_SOURCES"

    # 3. `litmus audit --check-patents --json` & `litmus triage --check-patents --json`
    ident = ChemicalIdentity(
        query=f"smiles:{PIRFENIDONE_SMILES}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="Pirfenidone",
        raw_smiles=PIRFENIDONE_SMILES,
        parent_canonical_smiles=PIRFENIDONE_SMILES,
        parent_inchikey=PIRFENIDONE_IK,
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(PIRFENIDONE_SMILES),
    )
    mock_audit = ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
        verdict_rationale="No bioactivity rows.",
        coverage=CoverageManifest(sources_searched=["pubchem_bioassay"], complete=True),
    )
    mock_triage = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=1,
        rollup={"total": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{PIRFENIDONE_SMILES}",
                display_name="Pirfenidone",
                parent_inchikey=PIRFENIDONE_IK,
                hygiene_passed=True,
                verdict="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
                coverage_complete=True,
                direct_evidence_complete=True,
                audit=mock_audit.model_copy(deep=True),
            )
        ],
    )
    triage_out_csv = tmp_path / "triage_patents.csv"
    audit_triage_cache = LitmusCache(tmp_path / "cli_audit_triage.db")
    pat_kwargs: dict[str, Any] = {
        "structure_map": {"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        "chemicals": {
            "4708": {
                "chemical_id": "4708",
                "smiles": PIRFENIDONE_SMILES,
                "inchi_key": PIRFENIDONE_IK,
            }
        },
        "docs_by_chem": {
            "4708": (
                [
                    {
                        "ucid": "US-5310562-A",
                        "pa": ["MARNAC INC."],
                        "priority_date": "1994-05-10",
                        "ipc_or_cpc_codes": ["A61K 31/44"],
                    }
                ],
                1,
            )
        },
    }
    real_pat_client_1 = _make_mock_client(**pat_kwargs)
    real_pat_client_2 = _make_mock_client(**pat_kwargs)
    with (
        patch.object(cli, "audit_compound_target", return_value=mock_audit.model_copy(deep=True)),
        patch.object(cli, "triage_compound_batch", return_value=mock_triage),
        patch(
            "litmus_bio.audit.patents.httpx.Client",
            side_effect=[real_pat_client_1, real_pat_client_2],
        ),
        patch("litmus_bio.audit.patents._LitmusCache", return_value=audit_triage_cache),
    ):
        r_aud = runner.invoke(
            cli.app,
            ["audit", "-u", "P15428", "-c", PIRFENIDONE_SMILES, "--check-patents", "--json"],
        )
        assert r_aud.exit_code == 0, r_aud.output
        aud_json = json.loads(r_aud.stdout)
        assert aud_json["patent_prior_art"]["status"] == "EXACT_STRUCTURE_PATENT_MENTIONED"

        r_tri = runner.invoke(
            cli.app,
            [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(csv_in),
                "-o",
                str(triage_out_csv),
                "--check-patents",
                "--json",
            ],
        )
        assert r_tri.exit_code == 0, r_tri.output
        tri_json = json.loads(r_tri.stdout)
        assert tri_json["items"][0]["patent_status"] == "EXACT_STRUCTURE_PATENT_MENTIONED"
        assert tri_json["items"][0]["patent_hits_count"] == 1
        assert tri_json["items"][0]["audit"] is None

    # 4. MCP `check_patent_prior_art` tool round-trip
    async def _run_mcp() -> None:
        tools = await mcp.list_tools()
        assert "check_patent_prior_art" in {t.name for t in tools}
        with patch("litmus_bio.mcp_server._check_patent_prior_art", return_value=mock_report):
            res = await mcp.call_tool(
                "check_patent_prior_art",
                {"compound": PIRFENIDONE_SMILES, "include_analogs": True, "min_tanimoto": 0.85},
            )
            payload = res.structured_content or json.loads(res.content[0].text)
            assert payload["status"] == "PRIOR_PATENT_EXEMPLIFIED"
            assert payload["parent_inchikey"] == PIRFENIDONE_IK

    asyncio.run(_run_mcp())


def test_missing_or_unparseable_chemical_id_metadata_fails_closed(tmp_path: Path) -> None:
    # 1. Structure search discovers ID 4708, but /chemical/id returns [] (omits requested ID)
    cache_missing = LitmusCache(tmp_path / "missing_chem_id.db")
    client_missing = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={},
    )
    rep_missing = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        include_analogs=False,
        client=client_missing,
        cache=cache_missing,
    )
    assert rep_missing.coverage.complete is False
    assert rep_missing.coverage.direct_evidence_complete is False
    assert rep_missing.status == "INCOMPLETE_COVERAGE"
    assert any(
        f.source == "surechembl"
        and f.endpoint == "chemical/id:4708"
        and f.error == "chemical_id_missing_from_metadata_response"
        for f in rep_missing.coverage.failed_queries
    )

    # 2. /chemical/id returns unparseable SMILES for discovered ID 4709 -> recorded as failure & uncached
    cache_bad_smi = LitmusCache(tmp_path / "bad_smi.db")
    client_bad_smi = _make_mock_client(
        structure_map={"identical": ([4709], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={
            "4709": {
                "chemical_id": "4709",
                "smiles": "NOT_A_VALID_SMILES(((",
                "inchi_key": PIRFENIDONE_IK,
            }
        },
    )
    rep_bad_smi = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        include_analogs=False,
        client=client_bad_smi,
        cache=cache_bad_smi,
    )
    assert rep_bad_smi.coverage.complete is False
    assert rep_bad_smi.status == "INCOMPLETE_COVERAGE"
    assert any(
        f.endpoint == "chemical/id:4709" and "unparseable_candidate_smiles" in f.error
        for f in rep_bad_smi.coverage.failed_queries
    )
    assert cache_bad_smi.get_json(SURECHEMBL_CACHE_NAMESPACE, "chem:4709") is None

    # 3. Corrupt pre-cached candidate SMILES hitting _classify_candidate_patent_tier also fails closed
    cache_corrupt = LitmusCache(tmp_path / "corrupt_cached_smi.db")
    cache_corrupt.set_json(
        SURECHEMBL_CACHE_NAMESPACE,
        "chem:4710",
        {
            "cached_at_utc": datetime.now(UTC).isoformat(),
            "record": {
                "raw_id": "4710",
                "surechembl_id": "SCHEMBL4710",
                "smiles": "CORRUPT_SMILES[[[",
                "inchikey": PIRFENIDONE_IK,
                "name": None,
            },
        },
    )
    client_corrupt = _make_mock_client(
        structure_map={"identical": ([4710], 1), "connectivity": ([], 0), "similarity": ([], 0)},
    )
    rep_corrupt = check_patent_prior_art(
        PIRFENIDONE_SMILES,
        include_analogs=False,
        client=client_corrupt,
        cache=cache_corrupt,
    )
    assert rep_corrupt.coverage.complete is False
    assert rep_corrupt.status == "INCOMPLETE_COVERAGE"
    assert any(
        f.endpoint == "chemical/id:4710" and "unparseable_candidate_smiles" in f.error
        for f in rep_corrupt.coverage.failed_queries
    )


def test_chemical_identity_and_name_queries_handle_single_api_and_stereoisomer_mixture(
    tmp_path: Path,
) -> None:
    racemic_alanine_smiles = "C[C@H](N)C(=O)O.C[C@@H](N)C(=O)O"
    l_alanine_smiles = "C[C@H](N)C(=O)O"
    l_alanine_ik = inchi.MolToInchiKey(Chem.MolFromSmiles(l_alanine_smiles))

    # 1. Real ChemicalIdentity (single-API) + real ChemicalIdentity (STEREOISOMER_MIXTURE)
    pirf_ident = ChemicalIdentity(
        query="pirfenidone",
        query_type="name",
        parsed_query_type="name",
        display_name="Pirfenidone",
        raw_smiles=PIRFENIDONE_SMILES,
        parent_canonical_smiles=PIRFENIDONE_SMILES,
        parent_inchikey=PIRFENIDONE_IK,
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(PIRFENIDONE_SMILES),
    )
    client_pirf = _make_mock_client(
        structure_map={"identical": ([4708], 1), "connectivity": ([], 0), "similarity": ([], 0)},
        chemicals={"4708": {"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}},
        docs_by_chem={"4708": ([{"ucid": "US-5310562-A", "ipc_or_cpc_codes": ["A61K 31/44"]}], 1)},
    )
    rep_ident = check_patent_prior_art(
        pirf_ident,
        include_analogs=False,
        client=client_pirf,
        cache=LitmusCache(tmp_path / "ident_single.db"),
    )
    assert rep_ident.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert rep_ident.coverage.complete is True

    rac_ident = ChemicalIdentity(
        query="dl-alanine",
        query_type="name",
        parsed_query_type="name",
        display_name="DL-Alanine",
        raw_smiles=racemic_alanine_smiles,
        parent_canonical_smiles="CC(N)C(=O)O",
        parent_inchikey="QNAYBMKLOCPYGJ-UHFFFAOYSA-N",
        inchikey_connectivity="QNAYBMKLOCPYGJ",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(racemic_alanine_smiles),
    )
    client_ala = _make_mock_client(
        structure_map={"identical": ([], 0), "connectivity": ([801], 1), "similarity": ([], 0)},
        chemicals={"801": {"chemical_id": "801", "smiles": l_alanine_smiles, "inchi_key": l_alanine_ik}},
        docs_by_chem={"801": ([{"ucid": "WO-2020555666-A1", "ipc_or_cpc_codes": ["A61K 31/198"]}], 1)},
    )
    rep_rac_ident = check_patent_prior_art(
        rac_ident,
        include_analogs=False,
        client=client_ala,
        cache=LitmusCache(tmp_path / "ident_rac.db"),
    )
    assert rep_rac_ident.exact_stereo_inchikey is None
    assert rep_rac_ident.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_rac_ident.exact_hits == []
    assert len(rep_rac_ident.salt_or_stereo_hits) == 1

    # 2. Patched resolve_chemical_identity returning STEREOISOMER_MIXTURE raw_smiles on a name query
    with patch("litmus_bio.audit.patents.resolve_chemical_identity", return_value=rac_ident):
        rep_patched_name = check_patent_prior_art(
            "dl-alanine",
            include_analogs=False,
            client=client_ala,
            cache=LitmusCache(tmp_path / "patched_rac_name.db"),
        )
    assert rep_patched_name.exact_stereo_inchikey is None
    assert rep_patched_name.status == "SALT_OR_STEREO_PATENT_ONLY"

    # 3. Unpatched end-to-end name queries ("pirfenidone" AND racemic "dl-alanine") via HTTP MockTransport
    def _full_name_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if f"{PUBCHEM_BASE}/compound/name/pirfenidone/property/" in u:
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 40632,
                                "SMILES": PIRFENIDONE_SMILES,
                                "InChIKey": PIRFENIDONE_IK,
                                "Title": "Pirfenidone",
                            }
                        ]
                    }
                },
            )
        if f"{PUBCHEM_BASE}/compound/name/dl-alanine/property/" in u:
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 602,
                                "SMILES": racemic_alanine_smiles,
                                "InChIKey": inchi.MolToInchiKey(Chem.MolFromSmiles(racemic_alanine_smiles)),
                                "Title": "DL-Alanine",
                            }
                        ]
                    }
                },
            )
        if f"{PUBCHEM_BASE}/compound/cid/40632/cids/JSON" in u:
            return httpx.Response(200, json={"IdentifierList": {"CID": [40632]}})
        if f"{CHEMBL_BASE}/molecule.json" in u:
            return httpx.Response(200, json={"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        if u.startswith(SURECHEMBL_BASE):
            path = request.url.path
            if path.endswith("/search/structure"):
                body = json.loads(request.content.decode("utf-8"))
                if "c1ccc" in body["struct"].lower() and body["struct_search_type"] == "identical":
                    return httpx.Response(
                        200,
                        json={
                            "structure": body["struct"],
                            "search_type": "identical",
                            "chemical_ids": [4708],
                            "total": 1,
                        },
                    )
                if "CC(N)C(=O)O" in body["struct"] and body["struct_search_type"] == "connectivity":
                    return httpx.Response(
                        200,
                        json={
                            "structure": body["struct"],
                            "search_type": "connectivity",
                            "chemical_ids": [801],
                            "total": 1,
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "structure": body["struct"],
                        "search_type": body["struct_search_type"],
                        "chemical_ids": [],
                        "total": 0,
                    },
                )
            if path.endswith("/chemical/id"):
                cid = request.url.params.get("ids", "")
                if cid == "4708":
                    return httpx.Response(
                        200,
                        json=[{"chemical_id": "4708", "smiles": PIRFENIDONE_SMILES, "inchi_key": PIRFENIDONE_IK}],
                    )
                if cid == "801":
                    return httpx.Response(
                        200,
                        json=[{"chemical_id": "801", "smiles": l_alanine_smiles, "inchi_key": l_alanine_ik}],
                    )
                return httpx.Response(200, json=[])
            if path.endswith("/search/documents_for_structures"):
                cid = request.url.params.get("chemicalIds", "")
                if cid in ("4708", "801"):
                    return httpx.Response(
                        200,
                        json={
                            "numFound": 1,
                            "start": 0,
                            "docs": [{"ucid": "US-5310562-A", "ipc_or_cpc_codes": ["A61K 31/44"]}],
                        },
                    )
                return httpx.Response(200, json={"numFound": 0, "start": 0, "docs": []})
        if "/xrefs/PatentID/JSON" in u:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "None"}})
        return httpx.Response(404, json={"detail": "Not Found"})

    full_client = httpx.Client(transport=httpx.MockTransport(_full_name_handler))
    rep_name_pirf = check_patent_prior_art(
        "pirfenidone",
        include_analogs=False,
        client=full_client,
        cache=LitmusCache(tmp_path / "e2e_name_pirf.db"),
    )
    assert rep_name_pirf.status == "EXACT_STRUCTURE_PATENT_MENTIONED"
    assert rep_name_pirf.coverage.complete is True

    rep_name_rac = check_patent_prior_art(
        "dl-alanine",
        include_analogs=False,
        client=full_client,
        cache=LitmusCache(tmp_path / "e2e_name_rac.db"),
    )
    assert rep_name_rac.exact_stereo_inchikey is None
    assert rep_name_rac.status == "SALT_OR_STEREO_PATENT_ONLY"
    assert rep_name_rac.coverage.complete is True


@pytest.mark.live
def test_live_canary_pirfenidone_prior_patent_exemplified(tmp_path: Path) -> None:
    mol = Chem.MolFromSmiles(PIRFENIDONE_SMILES)
    assert mol is not None
    assert inchi.MolToInchiKey(mol) == PIRFENIDONE_IK

    report = check_patent_prior_art(
        "pirfenidone",
        include_analogs=False,
        max_patents_per_compound=25,
        cache=LitmusCache(tmp_path / "live_canary.db"),
    )
    assert report.parent_inchikey == PIRFENIDONE_IK
    assert report.status in {
        "PRIOR_PATENT_EXEMPLIFIED",
        "PRIOR_PATENT_CLAIMED",
        "EXACT_STRUCTURE_PATENT_MENTIONED",
        "PATENT_CROSS_REFERENCE_ONLY",
    }
    assert len(report.exact_hits) >= 1
    assert len(report.exact_hits[0].documents) >= 1
    if report.status == "PRIOR_PATENT_EXEMPLIFIED":
        assert any(
            d.is_pharma_relevant is True and d.mentioned_in_claims_or_examples is True
            for d in report.exact_hits[0].documents
        )
    if report.earliest_pharma_priority_date is not None:
        assert any(
            d.priority_date == report.earliest_pharma_priority_date
            and d.is_pharma_relevant is True
            for h in (*report.exact_hits, *report.salt_or_stereo_hits, *report.analog_hits)
            for d in h.documents
        )
    if any(d.publication_date for d in report.exact_hits[0].documents):
        assert report.earliest_publication_date is not None
    assert report.disclaimer == PATENT_DISCLAIMER
