"""Adversarial unit tests for litmus_bio.audit: CoverageManifest failures, contextual interference, and provenance verdicts."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx

from litmus_bio.audit.interference import COUNTER_SCREEN_SPECS, profile_assay_interference
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    FailedQueryRecord,
    PdbCoCrystalHit,
)
from litmus_bio.audit.provenance import _classify_provenance_verdict, audit_compound_target
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.identity import ChemicalIdentity, RelatedSubstance, evaluate_chemical_hygiene
from litmus_bio.config import HttpResult, http_get_json_resilient


def test_counter_screen_catalog_separates_direct_optical_from_functional_nadh() -> None:
    by_aid = {s["aid"]: s for s in COUNTER_SCREEN_SPECS}
    # NCGC optical autofluorescence plates AID 587-594 must be DIRECT_COUNTER_SCREEN
    for aid in range(587, 595):
        assert aid in by_aid
        assert by_aid[aid]["classification"] == "DIRECT_COUNTER_SCREEN"
        assert by_aid[aid]["mechanism"] == "optical_autofluorescence"
        assert by_aid[aid]["wavelength_nm"] is not None

    # Functional NADH dehydrogenase assay AID 1030 (ALDH1A1) must be SUSPECTED_FUNCTIONAL_CROSS_HIT
    assert by_aid[1030]["classification"] == "SUSPECTED_FUNCTIONAL_CROSS_HIT"
    assert by_aid[1030]["mechanism"] == "functional_nadh_dehydrogenase"

    # Paired detergent-shift aggregation assays
    assert by_aid[585]["mechanism"] == "colloidal_aggregation_no_detergent"
    assert by_aid[584]["mechanism"] == "colloidal_aggregation_with_detergent"
    assert by_aid[1476]["mechanism"] == "colloidal_aggregation_no_detergent"
    assert by_aid[1478]["mechanism"] == "colloidal_aggregation_with_detergent"


def test_verdict_returns_incomplete_coverage_on_api_failure_instead_of_false_untested() -> None:
    incomplete_cov = CoverageManifest(
        sources_searched=["pubchem_bioassay", "chembl", "rcsb_pdb"],
        failed_queries=[
            FailedQueryRecord(source="pubchem_bioassay", endpoint="AID:894", error="HTTP 503")
        ],
        complete=False,
    )
    verdict, rationale = _classify_provenance_verdict([], [], incomplete_cov)
    assert verdict == "INCOMPLETE_COVERAGE"
    assert "failure" in rationale.lower()

    complete_cov = CoverageManifest(
        sources_searched=["pubchem_bioassay", "chembl", "rcsb_pdb"],
        pubchem_aids_checked=[894, 2427, 2429],
        complete=True,
    )
    v2, _ = _classify_provenance_verdict([], [], complete_cov)
    assert v2 == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"


def test_quarantined_mixtures_cannot_pollute_provenance_verdict() -> None:
    # Even if a quarantined mixture somehow appeared in evidence list, verdict ignores non-single-API relationships
    cov = CoverageManifest(sources_searched=["pubchem_bioassay"], complete=True)
    polluted = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:894",
            assay_role="primary_qhts",
            matched_cid=24144,
            relationship="QUARANTINED_MULTI_API_MIXTURE",
            outcome="Active",
            ac50_um=2.0,
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/894",
        )
    ]
    verdict, _ = _classify_provenance_verdict(polluted, [], cov)
    assert verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"


def test_pdb_cocrystal_triggers_confirmed_active() -> None:
    cov = CoverageManifest(sources_searched=["rcsb_pdb"], pdb_entries_checked=5, complete=True)
    pdb = [
        PdbCoCrystalHit(
            pdb_id="8CVN",
            ligand_comp_id="SW0",
            relationship="EXACT_STEREO",
            tanimoto=1.0,
            resolution_angstrom=1.9,
            release_date="2023-05-01",
            contact_classification="DIRECT_CHAIN_CONTACT",
            min_heavy_atom_dist_angstrom=2.8,
            contacting_chains=["A"],
            eligible_for_target_activity=True,
            url="https://www.rcsb.org/structure/8CVN",
        )
    ]
    verdict, _ = _classify_provenance_verdict([], pdb, cov)
    assert verdict == "STRUCTURAL_DIRECT_CONTACT_ONLY"


def test_http_timeout_is_explicitly_captured_in_coverage_manifest(tmp_path: Path) -> None:
    # Mock HTTP transport that always raises ReadTimeout to verify graceful CoverageManifest logging
    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout")

    transport = httpx.MockTransport(_timeout_handler)
    with httpx.Client(transport=transport) as mock_client:
        res = http_get_json_resilient(
            mock_client, "https://example.org/test", retries=2, base_backoff=0.01
        )
        assert not res.ok
        assert res.error is not None and "ReadTimeout" in res.error

        # Pre-constructed identity routed through audit_compound_target under failing network
        smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
        ident = ChemicalIdentity(
            query="Pirfenidone",
            query_type="name",
            display_name="Pirfenidone",
            raw_smiles=smi,
            parent_canonical_smiles=smi,
            parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            inchikey_connectivity="ISWRGOKTTBVCFA",
            inchikey_stereo_layer="UHFFFAOYSA",
            pubchem_cid=40632,
            chembl_id="CHEMBL1256391",
            hygiene=evaluate_chemical_hygiene(smi),
            related_substances=[
                RelatedSubstance(cid=40632, smiles=smi, inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N", relationship="EXACT_STEREO", tanimoto=1.0)
            ],
        )
        cache = LitmusCache(db_path=tmp_path / "test_litmus.db")
        # Use an uncached UniProt ID so live HTTP calls fail cleanly into CoverageManifest
        audit = audit_compound_target(
            "P99999",
            ident,
            include_interference=False,
            include_analogs=False,
            client=mock_client,
            cache=cache,
        )
        assert not audit.coverage.complete
        assert len(audit.coverage.failed_queries) >= 1
        assert audit.verdict == "INCOMPLETE_COVERAGE"


def test_interference_preserves_hits_and_detects_detergent_shift_aggregation(tmp_path: Path) -> None:
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ident = ChemicalIdentity(
        query="TestAgg",
        query_type="name",
        display_name="TestAgg",
        raw_smiles=smi,
        parent_canonical_smiles=smi,
        parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=999999,
        hygiene=evaluate_chemical_hygiene(smi),
        related_substances=[
            RelatedSubstance(cid=999999, smiles=smi, relationship="EXACT_STEREO", tanimoto=1.0)
        ],
    )
    cache = LitmusCache(db_path=tmp_path / "inter.db")
    # Pre-seed verified AID metadata and mock PubChem assaysummary showing:
    # - Active in AID 585 (AmpC no detergent) & Inactive in AID 584 (AmpC with detergent) -> detergent-shift aggregator!
    # - Active in AID 590 (A350 UV optical) -> DIRECT_COUNTER_SCREEN
    # - Active in AID 1030 (ALDH1A1) -> SUSPECTED_FUNCTIONAL_CROSS_HIT
    for aid in (584, 585, 590, 1030):
        spec = next(s for s in COUNTER_SCREEN_SPECS if s["aid"] == aid)
        meta = {"aid": aid, "name": f"Verified AID {aid}", "protocol_snippet": f"Verified {aid}", **spec}
        cache.set_json("aid_metadata_v2", f"cs_meta_v2:{aid}", meta)
        cache.upsert_aid_metadata(meta)

    mock_asum = {
        "Table": {
            "Columns": {"Column": ["AID", "SID", "Activity Outcome", "Activity Value [uM]", "Assay Name"]},
            "Row": [
                {"Cell": ["585", "101", "Active", "12.5", "AmpC without detergent"]},
                {"Cell": ["584", "101", "Inactive", "", "AmpC with detergent"]},
                {"Cell": ["590", "102", "Active", "25.0", "A350 optical"]},
                {"Cell": ["1030", "103", "Active", "18.0", "ALDH1A1 NADH"]},
            ],
        }
    }
    with patch(
        "litmus_bio.audit.interference.http_get_json_resilient",
        return_value=HttpResult(ok=True, status_code=200, data=mock_asum, error=None, url="mock"),
    ):
        prof = profile_assay_interference(ident, aids=[584, 585, 590, 1030], cache=cache)

    assert prof.detergent_shift_aggregator_detected is True
    assert prof.direct_counter_screen_hits == 2  # AID 585 + AID 590 preserved, never auto-deleted
    assert prof.suspected_functional_cross_hits == 1  # AID 1030 strictly separated!
    assert len(prof.hits) == 3
    assert len(prof.tested_clean_inactive) == 1
    assert prof.tested_clean_inactive[0].assay_aid == 584
    assert prof.tested_clean_inactive[0].hit_status == "TESTED_CLEAN_INACTIVE"
    by_aid = {h.assay_aid: h for h in prof.hits}
    assert by_aid[590].classification == "DIRECT_COUNTER_SCREEN"
    assert by_aid[590].wavelength_nm is not None and "340" in by_aid[590].wavelength_nm
    assert by_aid[1030].classification == "SUSPECTED_FUNCTIONAL_CROSS_HIT"
    assert prof.coverage.complete is True
