"""Stage 2 tests for privacy-preserving target-centric BindingDB & US Patent SAR provenance."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
from rdkit import Chem

from litmus_bio.audit import provenance as prov
from litmus_bio.audit.bindingdb import (
    BINDINGDB_CACHE_NAMESPACE,
    extract_patent_id,
    fetch_bindingdb_ligands_for_uniprot,
    parse_bindingdb_affinity,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity

_ASPIRIN_SMI = "CC(=O)Oc1ccccc1C(=O)O"
_GEFITINIB_SMI = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"


def _make_ident(smiles: str, name: str = "test") -> ChemicalIdentity:
    part = classify_mixture_fragments(smiles)
    key = part.parent_inchikey
    return ChemicalIdentity(
        query=f"smiles:{smiles}",
        query_type="smiles",
        display_name=name,
        raw_smiles=smiles,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        hygiene=evaluate_chemical_hygiene(smiles),
    )


def test_parse_bindingdb_affinity_qualifiers_and_units() -> None:
    assert parse_bindingdb_affinity(" >10000", "IC50") == (">", 10.0, "Inactive")
    assert parse_bindingdb_affinity(">= 50000", "Ki") == (">=", 50.0, "Inactive")
    assert parse_bindingdb_affinity("<0.5", "Kd") == ("<", 0.0005, "Active")
    assert parse_bindingdb_affinity(" 42.0", "IC50") == ("=", 0.042, "Active")
    assert parse_bindingdb_affinity("<100000", "IC50") == ("<", 100.0, "Inconclusive")
    assert parse_bindingdb_affinity(" 25000", "IC50") == ("=", 25.0, "Inconclusive")
    assert parse_bindingdb_affinity(" 75000", "IC50") == ("=", 75.0, "Inactive")
    assert extract_patent_id("US10519177-B2") == "US10519177-B2"
    assert extract_patent_id("WO 2023/123456") == "WO2023/123456"
    assert extract_patent_id("US 2022/0012345 A1") == "US2022/0012345A1"
    # Bare 10.7270/ DataCite dataset DOI must NEVER be inferred as a US patent!
    assert extract_patent_id(None, "10.7270/Q2M61R2N") is None


def test_parse_bindingdb_affinity_rejects_zero_negative_and_nonfinite_corruption(tmp_path: Path) -> None:
    """Corrupted BindingDB `0`/`0.000`/`>0.000`/negative/NaN/Inf nM rows must NEVER confirm activity."""
    import inspect

    assert parse_bindingdb_affinity("0", "IC50") == ("=", None, "Unspecified")
    assert parse_bindingdb_affinity("0.000", "Ki") == ("=", None, "Unspecified")
    assert parse_bindingdb_affinity(">0.000", "IC50") == (">", None, "Unspecified")
    assert parse_bindingdb_affinity("<0.0", "Kd") == ("<", None, "Unspecified")
    assert parse_bindingdb_affinity("1e500", "IC50") == ("=", None, "Unspecified")
    assert parse_bindingdb_affinity("-5.0", "IC50") == (None, None, "Unspecified")
    assert parse_bindingdb_affinity("NaN", "IC50") == (None, None, "Unspecified")
    assert parse_bindingdb_affinity("Inf", "IC50") == (None, None, "Unspecified")

    # Verify default timeout bumped to >= 90s for large unpaginated BindingDB targets (e.g. EGFR)
    sig = inspect.signature(fetch_bindingdb_ligands_for_uniprot)
    assert float(sig.parameters["timeout"].default) >= 90.0

    # End-to-end audit check: a corrupted 0.000 nM BindingDB row must NOT yield CONFIRMED_ACTIVE
    bdb_payload = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                {
                    "query": "15-hydroxyprostaglandin dehydrogenase",
                    "monomerid": "888888",
                    "smile": _ASPIRIN_SMI,
                    "affinity_type": "IC50",
                    "affinity": "0.000",
                    "pmid": "12345678",
                    "doi": "",
                }
            ]
        }
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if "bindingdb.org" in str(req.url):
            return httpx.Response(200, json=bdb_payload)
        return httpx.Response(404, json={"error": "not_found"})

    asp = _make_ident(_ASPIRIN_SMI, name="aspirin")
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("HPGD", "15-PGDH", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        res = prov.audit_compound_target(
            "P15428",
            asp,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "bdb_zero.db"),
        )
    assert res.verdict != "CONFIRMED_ACTIVE"
    assert res.functional_activity_confirmed is False
    assert res.biophysical_binding_confirmed is False
    assert res.counts["active_records"] == 0
    bdb_recs = [r for r in res.evidence_records if r.source == "bindingdb"]
    assert len(bdb_recs) == 1
    assert bdb_recs[0].outcome == "Unspecified"
    assert bdb_recs[0].ac50_um is None


def test_bindingdb_empty_200_is_valid_zero_match_and_cached(tmp_path: Path) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "bindingdb.org" in str(req.url)
        assert "uniprot=P99999" in str(req.url)
        return httpx.Response(200, text="")

    cache = LitmusCache(tmp_path / "bdb.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows1, err1 = fetch_bindingdb_ligands_for_uniprot("P99999", client=client, cache=cache)
        rows2, err2 = fetch_bindingdb_ligands_for_uniprot("P99999", client=client, cache=cache)
    assert err1 is None and err2 is None
    assert rows1 == [] and rows2 == []
    assert calls == 1  # cached cleanly


def test_bindingdb_html_and_503_fail_closed_and_never_cached(tmp_path: Path) -> None:
    mode = "html"

    def handler(req: httpx.Request) -> httpx.Response:
        if mode == "html":
            return httpx.Response(200, text="<html><body>BindingDB Maintenance</body></html>")
        return httpx.Response(503, text="Service Unavailable")

    cache = LitmusCache(tmp_path / "bdb_fail.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        rows_html, err_html = fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache, retries=1)
        assert rows_html == [] and err_html is not None
        assert "html" in err_html.error

        mode = "503"
        rows_503, err_503 = fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache, retries=1)
        assert rows_503 == [] and err_503 is not None
        assert "503" in err_503.error
        # Never cached
        assert cache.get_json(BINDINGDB_CACHE_NAMESPACE, "bdb:P15428:10000000") is None


def test_bindingdb_ki_kd_biophysical_patent_and_mirror_dedup_and_privacy(tmp_path: Path) -> None:
    urls_seen: list[str] = []
    bdb_payload = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                # 1. Mutant Kd record -> biophysical binding ONLY, NEVER functional!
                {
                    "query": "Epidermal growth factor receptor L858R mutant",
                    "monomerid": "501234",
                    "smile": _GEFITINIB_SMI,
                    "affinity_type": "Kd",
                    "affinity": " 2.4",
                    "pmid": "18181565",
                    "doi": "10.1038/nbt1358",
                },
                # 2. Explicit US Patent Ki record (novel in BindingDB, not in ChEMBL)
                {
                    "query": "Epidermal growth factor receptor",
                    "monomerid": "501234",
                    "smile": _GEFITINIB_SMI,
                    "affinity_type": "Ki",
                    "affinity": "<1.5",
                    "pmid": "",
                    "doi": "10.7270/Q2TESTPATENT",
                    "patent": "US10519177-B2",
                },
                # 3. Censored weak >10000 nM -> Inactive (NEVER Active!)
                {
                    "query": "Epidermal growth factor receptor",
                    "monomerid": "999999",
                    "smile": _ASPIRIN_SMI,
                    "affinity_type": "IC50",
                    "affinity": " >10000",
                    "pmid": "12345678",
                    "doi": "",
                },
            ]
        }
    }
    # Simulated ChEMBL row mirroring the exact same 2.4 nM Kd measurement
    chembl_payload = {
        "activities": [
            {
                "activity_id": 2610021,
                "assay_chembl_id": "CHEMBL1015942",
                "assay_description": "Binding affinity to EGFR with L858R mutant",
                "assay_type": "B",
                "canonical_smiles": _GEFITINIB_SMI,
                "molecule_chembl_id": "CHEMBL939",
                "standard_relation": "=",
                "standard_type": "Kd",
                "standard_units": "nM",
                "standard_value": "2.4",
                "target_chembl_id": "CHEMBL203",
                "target_organism": "Homo sapiens",
            }
        ],
        "page_meta": {"total_count": 1, "next": None},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        urls_seen.append(u)
        if "bindingdb.org" in u:
            # Privacy check: candidate SMILES / InChIKey must NEVER appear in BindingDB URL!
            assert _GEFITINIB_SMI not in u
            assert Chem.MolToInchiKey(Chem.MolFromSmiles(_GEFITINIB_SMI))[:14] not in u
            return httpx.Response(200, json=bdb_payload)
        if u.endswith("/activity.json") or "/activity.json?" in u:
            return httpx.Response(200, json=chembl_payload)
        return httpx.Response(404, json={"error": "not_found"})

    ident = _make_ident(_GEFITINIB_SMI, name="gefitinib")
    ident.chembl_id = "CHEMBL939"
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("EGFR", "EGFR", ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        res = prov.audit_compound_target(
            "P00533",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "audit.db"),
        )

    assert "bindingdb" in res.coverage.sources_searched
    assert res.coverage.direct_evidence_complete is True
    assert res.biophysical_binding_confirmed is True
    assert res.functional_activity_confirmed is False  # Kd & Ki are biophysical, NOT functional!

    bdb_recs = [r for r in res.evidence_records if r.source == "bindingdb"]
    assert len(bdb_recs) == 2
    # 2.4 nM Kd mirrors ChEMBL 2.4 nM Kd -> tagged is_mirror_duplicate=True (no double-voting!)
    mirrored = [r for r in bdb_recs if r.is_mirror_duplicate]
    independent_pat = [r for r in bdb_recs if not r.is_mirror_duplicate]
    assert len(mirrored) == 1
    assert mirrored[0].mechanism_class == "mutant:L858R"
    assert len(independent_pat) == 1
    assert independent_pat[0].patent_id == "US10519177-B2"
    assert independent_pat[0].doi == "10.7270/Q2TESTPATENT"

    # Now check aspirin >10000 nM -> KNOWN_INACTIVE (never Active!)
    asp = _make_ident(_ASPIRIN_SMI, name="aspirin")
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("EGFR", "EGFR", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        res_asp = prov.audit_compound_target(
            "P00533",
            asp,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "audit.db"),
        )
    assert res_asp.verdict == "KNOWN_INACTIVE"
    assert res_asp.counts["active_records"] == 0
    assert res_asp.counts["inactive_records"] == 1
