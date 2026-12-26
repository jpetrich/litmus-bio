"""Stage 1 tests for AlphaScreen/TruHits counter-screens and readout-aware contextual advisories."""

from __future__ import annotations

import json

from litmus_bio.audit.interference import (
    ALPHASCREEN_COUNTER_SCREEN_AIDS,
    ALPHASCREEN_MECHANISMS,
    COUNTER_SCREEN_SPECS,
)
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    InterferenceHit,
    InterferenceProfile,
)
from litmus_bio.audit.provenance import (
    build_readout_interference_advisory,
    detect_assay_readout_technology,
)
from litmus_bio.config import resolve_alphascreen_aids_path


def test_verified_alphascreen_snapshot_bundled_and_loaded() -> None:
    path = resolve_alphascreen_aids_path()
    assert path is not None and path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assays = data["assays"]
    assert len(assays) == 8
    mechs = {a["mechanism"] for a in assays}
    assert mechs == set(ALPHASCREEN_MECHANISMS)
    spec_aids = {int(s["aid"]) for s in COUNTER_SCREEN_SPECS}
    for a in assays:
        assert int(a["aid"]) in spec_aids
        assert int(a["aid"]) in ALPHASCREEN_COUNTER_SCREEN_AIDS
        assert a["wavelength_nm"]
        assert a["reagent_configuration"]
        assert a["cid_count_all"] > 0


def test_detect_assay_readout_technology_classes() -> None:
    assert detect_assay_readout_technology("qHTS Assay for Inhibitors of JMJD2A-Tudor Domain using AlphaScreen") == "ALPHASCREEN_ALPHALISA"
    assert detect_assay_readout_technology("Inhibition measured by AlphaLISA donor and acceptor beads") == "ALPHASCREEN_ALPHALISA"
    assert detect_assay_readout_technology("TR-FRET LanthaScreen assay for kinase inhibition") == "TR_FRET_HTRF"
    assert detect_assay_readout_technology("Inhibition of 15-PGDH quantified by LC-MS/MS 15-keto-PGE2") == "RADIOMETRIC_OR_LCMS_ORTHOGONAL"
    assert detect_assay_readout_technology("Binding affinity measured by SPR surface plasmon resonance") == "LABEL_FREE_BIOPHYSICAL"
    assert detect_assay_readout_technology("Kinase-Glo luminescent ATP depletion assay") == "LUCIFERASE_REPORTER"
    assert detect_assay_readout_technology("Fluorescence polarization displacement assay") == "FLUORESCENCE_UV_VIS"
    assert detect_assay_readout_technology("Nitrocefin colorimetric absorbance at 486 nm") == "ABSORBANCE_COLORIMETRIC"


def _make_ev(readout: str, outcome: str = "Active") -> AssayEvidenceItem:
    return AssayEvidenceItem(
        source="pubchem_bioassay",
        assay_id="AID:504339",
        assay_role="primary_qhts",
        assay_modality="direct_biochemical_inhibition",
        readout_technology=readout,  # type: ignore[arg-type]
        relationship="EXACT_STEREO",
        outcome=outcome,
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504339",
    )


def test_readout_advisory_alphascreen_counter_screen_hit() -> None:
    hit = InterferenceHit(
        assay_aid=1159604,
        assay_name="TruHits AlphaScreen counterscreen",
        classification="DIRECT_COUNTER_SCREEN",
        hit_status="ACTIVE_INTERFERENCE",
        mechanism="alphascreen_truhits_singlet_oxygen_or_color_quench",
        outcome="Active",
        matched_cid=12345,
        relationship="EXACT_STEREO",
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/1159604",
    )
    prof = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="test_cmpd",
        hits=[hit],
        active_interference_hits=[hit],
        direct_counter_screen_hits=1,
        coverage=CoverageManifest(complete=True),
    )
    adv = build_readout_interference_advisory([_make_ev("ALPHASCREEN_ALPHALISA")], prof)
    assert adv.status == "ALPHASCREEN_COUNTER_SCREEN_HIT"
    assert adv.alphascreen_only_positive_evidence is True
    assert adv.flagged_counter_screen_aids == [1159604]
    assert "not auto-deleted" in adv.message.lower()


def test_readout_advisory_alphascreen_unverified_vs_clean_vs_orthogonal() -> None:
    empty_prof = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="test_cmpd",
        coverage=CoverageManifest(complete=True),
    )
    adv_unver = build_readout_interference_advisory([_make_ev("ALPHASCREEN_ALPHALISA")], empty_prof)
    assert adv_unver.status == "ALPHASCREEN_UNVERIFIED_READOUT"

    clean_hit = InterferenceHit(
        assay_aid=602224,
        assay_name="b-His6 AlphaScreen Counterscreen",
        classification="DIRECT_COUNTER_SCREEN",
        hit_status="TESTED_CLEAN_INACTIVE",
        mechanism="alphascreen_tag_capture_gst_or_his",
        outcome="Inactive",
        matched_cid=12345,
        relationship="EXACT_STEREO",
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/602224",
    )
    clean_prof = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="test_cmpd",
        tested_clean_inactive=[clean_hit],
        tested_clean_count=1,
        coverage=CoverageManifest(complete=True),
    )
    adv_clean = build_readout_interference_advisory([_make_ev("ALPHASCREEN_ALPHALISA")], clean_prof)
    assert adv_clean.status == "NONE"
    assert adv_clean.tested_clean_alphascreen_aids == [602224]

    adv_ortho = build_readout_interference_advisory(
        [_make_ev("ALPHASCREEN_ALPHALISA"), _make_ev("RADIOMETRIC_OR_LCMS_ORTHOGONAL")],
        empty_prof,
    )
    assert adv_ortho.alphascreen_only_positive_evidence is False
    assert adv_ortho.status == "NONE"
