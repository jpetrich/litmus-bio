"""Unmocked End-to-End Live Canary Suite (`@pytest.mark.live`).

Exercises `litmus-bio` directly against live PubChem PUG-REST, ChEMBL REST, UniProt REST,
and RCSB PDB GraphQL endpoints with ZERO HTTP mocking, covering both curated and *uncurated*
human UniProt targets (`P00338` LDHA, `Q13526` PIN1, `P27695` APEX1, `P30305` CDC25B,
`P51659` HSD17B4, `P15428` 15-PGDH).

Run explicitly via:
    uv run pytest -m live -v
"""

from __future__ import annotations

import httpx
import pytest

from litmus_bio.audit.provenance import (
    _resolve_target_metadata,
    audit_compound_target,
    detect_target_annotation_conflicts,
    fetch_pdb_cocrystals_for_uniprot,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.identity import resolve_chemical_identity
from litmus_bio.config import HTTP_HEADERS, HTTP_TIMEOUT_SEC

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live_client() -> httpx.Client:
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC, follow_redirects=True) as client:
        yield client


@pytest.fixture(scope="module")
def live_cache(tmp_path_factory: pytest.TempPathFactory) -> LitmusCache:
    return LitmusCache(db_path=tmp_path_factory.mktemp("live_canaries") / "live_cache.db")


# 1. Uncurated LDHA (P00338) dynamic PubChem AID discovery must recover post-2014 AID 1347041 (> 800,000!)
def test_live_canary_01_ldha_dynamic_aid_over_800k(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    _tname, gene, chembl_tids, dyn_aids, _omitted, _caps, failed = _resolve_target_metadata(
        "P00338", client=live_client, cache=live_cache
    )
    assert not failed
    assert gene == "LDHA"
    assert chembl_tids
    discovered_aids = {aid for aid, _ in dyn_aids}
    assert 1347041 in discovered_aids, f"Expected post-2014 AID 1347041 in LDHA dynamic AIDs, got {dyn_aids}"
    assert any(aid > 800000 for aid in discovered_aids)


# 2. Uncurated PIN1 (Q13526) + O6-Benzylguanine (CID 4578): dynamically discovers AID 504891 + ChEMBL -> CONFLICT!
def test_live_canary_02_pin1_o6_benzylguanine_conflict(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    res = audit_compound_target(
        "Q13526",
        "4578",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.failed_queries == []
    # Stage 2 truthful coverage: when confirmatory AID cap omits assays, complete MUST be False!
    assert res.coverage.complete is (res.coverage.omitted_by_cap == 0)
    assert 504891 in res.coverage.pubchem_aids_checked
    assert res.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE", (
        f"Expected CONFLICTING_EXPERIMENTAL_EVIDENCE for O6-Benzylguanine on PIN1, got {res.verdict}: {res.verdict_rationale}"
    )
    assert res.counts["active_records"] >= 1
    assert res.counts["inactive_records"] >= 1


# 3. Uncurated APEX1 (P27695) + Hycanthone (CID 3634): dynamically discovers AID 2517 + ChEMBL -> CONFLICT!
def test_live_canary_03_apex1_hycanthone_conflict(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    res = audit_compound_target(
        "P27695",
        "3634",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.failed_queries == []
    assert res.coverage.complete is (res.coverage.omitted_by_cap == 0)
    assert 2517 in res.coverage.pubchem_aids_checked
    assert res.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE", (
        f"Expected CONFLICTING_EXPERIMENTAL_EVIDENCE for Hycanthone on APEX1, got {res.verdict}: {res.verdict_rationale}"
    )


# 4. Target-agnostic conflict detector catches PubChem AID 893 via LIVE RCSB GraphQL (2O23_B/A -> Q99714 != P51659)
def test_live_canary_04_hsd17b4_aid893_target_agnostic_conflict(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    conflicts, err = detect_target_annotation_conflicts(
        893,
        requested_uniprot="P51659",
        expected_gene="HSD17B4",
        client=live_client,
        cache=live_cache,
    )
    assert err is None
    assert len(conflicts) >= 1
    assert all(c.severity == "HIGH" and c.chembl_mirror_target == "Q99714" for c in conflicts)
    assert "2O23_B" in {c.deposited_target_accession for c in conflicts}


# 5. Target-agnostic conflict detector confirms zero conflict on PubChem AID 894 for P15428 (NP_000851 matches)
def test_live_canary_05_hpgd_aid894_no_false_conflict(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    conflicts, err = detect_target_annotation_conflicts(
        894,
        requested_uniprot="P15428",
        expected_gene="HPGD",
        client=live_client,
        cache=live_cache,
    )
    assert err is None
    assert conflicts == []


# 6. P15428 + Pirfenidone: PRIOR_INCONCLUSIVE_UNRESOLVED, mirror deduplication, & >= 10 tested-clean channels (incl. UV 589/590)
def test_live_canary_06_pirfenidone_15pgdh_and_clean_uv_channels(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    res = audit_compound_target(
        "P15428",
        "pirfenidone",
        include_interference=True,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.complete is True
    assert res.verdict == "PRIOR_INCONCLUSIVE_UNRESOLVED"
    assert res.counts["mirror_duplicate_records"] >= 2
    assert res.interference is not None
    clean_aids = {h.assay_aid for h in res.interference.tested_clean_inactive}
    assert 589 in clean_aids and 590 in clean_aids, f"Expected UV AID 589/590 tested-clean, got {clean_aids}"
    assert len(clean_aids) >= 10


# 7. P15428 + Bupropion (free base) -> salt-aware recovery of 4/4 AID 894 inactives via Bupropion HCl
def test_live_canary_07_bupropion_salt_aware_negative_recovery(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    res = audit_compound_target(
        "P15428",
        "bupropion",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.complete is True
    assert res.verdict == "KNOWN_INACTIVE"
    # v0.3.1a1 separates exact-stereo/racemic HCl records (>=3) from single-enantiomer records (>=1)
    assert res.counts["inactive_records"] >= 3
    assert res.counts["inactive_records"] + len(res.stereoisomer_or_racemate_records) >= 4


# 8. P15428 + Tacrine -> 7/7 AID 894 inactives (KNOWN_INACTIVE when complete, or exact CID 160500538 guard)
def test_live_canary_08_tacrine_known_inactive(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    res = audit_compound_target(
        "P15428",
        "tacrine",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.counts["inactive_records"] >= 7
    assert res.counts["active_records"] == 0
    assert 894 in res.coverage.pubchem_aids_checked
    assert sum(1 for r in res.evidence_records if r.assay_id == "AID:894" and r.outcome == "Inactive") >= 7
    if res.coverage.complete is True:
        assert res.verdict == "KNOWN_INACTIVE"
        assert res.coverage.failed_queries == []
    else:
        assert res.verdict == "INCOMPLETE_COVERAGE"
        assert len(res.coverage.failed_queries) == 1
        assert res.coverage.failed_queries[0].source == "identity_resolution"
        assert "invalid_or_missing_smiles:160500538" in res.coverage.failed_queries[0].error


# 9. P15428 + 4-Hexylresorcinol -> quarantines Acrisorcin (CID 24144) multi-API mixture -> KNOWN_INACTIVE
def test_live_canary_09_hexylresorcinol_quarantines_acrisorcin_mixture(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    res = audit_compound_target(
        "P15428",
        "4-hexylresorcinol",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.complete is True
    assert 24144 in res.coverage.quarantined_mixture_cids_excluded
    assert res.verdict == "KNOWN_INACTIVE"


# 10. P15428 + Toloxatone -> GENUINELY_UNTESTED_IN_SEARCHED_SOURCES with complete coverage
def test_live_canary_10_toloxatone_genuinely_untested(live_client: httpx.Client, live_cache: LitmusCache) -> None:
    res = audit_compound_target(
        "P15428",
        "toloxatone",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.complete is True
    assert res.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"
    assert "pubchem_bioassay" in res.coverage.sources_searched
    assert "chembl" in res.coverage.sources_searched
    assert "rcsb_pdb" in res.coverage.sources_searched


# 11. P15428 + (R)-(+)-SW033291 (CHEMBL4091103) -> ChEMBL stereo hierarchy expansion -> CONFIRMED_ACTIVE
def test_live_canary_11_sw033291_hierarchy_active(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    res = audit_compound_target(
        "P15428",
        "CHEMBL4091103",
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert res.coverage.complete is True
    assert res.verdict == "CONFIRMED_ACTIVE"
    assert "CHEMBL4061483" in res.coverage.chembl_molecules_checked
    assert res.counts["active_records"] >= 1


# 12. Live RCSB GraphQL for P15428 recovers pre-cutoff co-crystals 8CVN (2023-03-01) and 8CWL (2023-03-08)
def test_live_canary_12_rcsb_graphql_recovers_8cvn_and_8cwl(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    ligs, n_entries, failed = fetch_pdb_cocrystals_for_uniprot("P15428", client=live_client, cache=live_cache)
    assert not failed
    assert n_entries >= 5
    by_pdb = {lig["pdb_id"]: lig for lig in ligs}
    assert "8CVN" in by_pdb and by_pdb["8CVN"]["release_date"] == "2023-03-01"
    assert "8CWL" in by_pdb and by_pdb["8CWL"]["release_date"] == "2023-03-08"
    # Verify exact PDB co-crystal match on SWL (8CVN ligand) triggers CONFIRMED_ACTIVE
    swl_res = audit_compound_target(
        "P15428",
        by_pdb["8CVN"]["smiles"],
        include_interference=False,
        include_analogs=False,
        client=live_client,
        cache=live_cache,
    )
    assert swl_res.coverage.complete is True
    assert swl_res.verdict in ("CONFIRMED_ACTIVE", "STRUCTURAL_DIRECT_CONTACT_ONLY")
    assert swl_res.structural_direct_contact_confirmed is True
    assert "8CVN" in {p.pdb_id for p in swl_res.pdb_cocrystals}


# 13. Uncurated CDC25B (P30305) dynamic AID discovery returns both primary qHTS and confirmatory/dose-response AIDs
def test_live_canary_13_cdc25b_dynamic_primary_and_confirmatory_aids(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    _tname, gene, _chembl_tids, dyn_aids, _omitted, _caps, failed = _resolve_target_metadata(
        "P30305", client=live_client, cache=live_cache
    )
    assert not failed
    assert gene == "CDC25B"
    roles = {r for _, r in dyn_aids}
    assert "primary_qhts" in roles
    assert ("confirmatory" in roles or "biophysical_dsf" in roles), f"Expected confirmatory AIDs for CDC25B, got {dyn_aids}"


# 14. Live identity resolution cleanly separates DNL788 (Oditrasertib, CID 135382587) vs DNL758 (Eclitasertib, CID 130298939)
def test_live_canary_14_dnl788_vs_dnl758_distinct_live_identities(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    id_788 = resolve_chemical_identity("oditrasertib", expand_related_cids=False, client=live_client, cache=live_cache)
    id_758 = resolve_chemical_identity("eclitasertib", expand_related_cids=False, client=live_client, cache=live_cache)
    assert id_788.pubchem_cid == 135382587
    assert id_758.pubchem_cid == 130298939
    assert id_788.inchikey_connectivity != id_758.inchikey_connectivity


# 15. Live target-centric BindingDB + US Patent SAR retrieval (zero candidate SMILES sent)
def test_live_canary_15_bindingdb_target_centric_and_patent_sar(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    from litmus_bio.audit.bindingdb import fetch_bindingdb_ligands_for_uniprot

    rows_pgdh, err_pgdh = fetch_bindingdb_ligands_for_uniprot("P15428", client=live_client, cache=live_cache)
    assert err_pgdh is None
    assert len(rows_pgdh) >= 100

    rows_nlrp3, err_nlrp3 = fetch_bindingdb_ligands_for_uniprot("Q96P20", client=live_client, cache=live_cache)
    assert err_nlrp3 is None
    assert len(rows_nlrp3) >= 100
    assert any((r.get("doi") or "").startswith("10.7270/") for r in rows_nlrp3)
    assert not any((r.get("patent_id") or "").startswith("US_PATENT_BDB:") for r in rows_nlrp3)

    rows_empty, err_empty = fetch_bindingdb_ligands_for_uniprot("ZZZZZZ", client=live_client, cache=live_cache)
    assert err_empty is None and rows_empty == []


# 16. Live AlphaScreen TruHits & b-His6 tag-capture counter-screen protocol verification
def test_live_canary_16_alphascreen_truhits_and_bhis6_protocol_verification(
    live_client: httpx.Client, live_cache: LitmusCache
) -> None:
    from litmus_bio.audit.interference import verify_counter_screen_metadata

    for aid, expected_mech in (
        (1159604, "alphascreen_truhits_singlet_oxygen_or_color_quench"),
        (1259339, "alphascreen_truhits_singlet_oxygen_or_color_quench"),
        (602224, "alphascreen_tag_capture_gst_or_his"),
    ):
        meta, err = verify_counter_screen_metadata(aid, client=live_client, cache=live_cache)
        assert err is None, (aid, err)
        assert meta is not None and meta["mechanism"] == expected_mech
