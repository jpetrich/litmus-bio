"""External adversarial audit regression suite for litmus-bio v0.4.0.

Self-contained, socket-blocked offline regressions ported from the external v0.4 review
(`test_release.py`, `simulation.py`, `swap.py`, `alerts.py`, `input_check.py`, `reactivity.py`)
plus expandable HTML experimental evidence card verification.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio.audit import provenance as prov
from litmus_bio.audit.bindingdb import extract_patent_id, fetch_bindingdb_ligands_for_uniprot
from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    BatchTriageResult,
    CoverageManifest,
    InterferenceHit,
    InterferenceProfile,
    PdbCoCrystalHit,
    ProvenanceAuditResult,
    ReadoutInterferenceAdvisory,
    TriageItemResult,
)
from litmus_bio.benchmark import swap_workflow as swap
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.cli import _read_triage_input_file, app
from litmus_bio.config import resolve_benchmarks_dir

_GEFITINIB_SMI = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
_NLRP3_MONOMER_SMI = "Cc1ccc(cc1)S(=O)(NC(=O)Nc1c2CCCc2cc2CCCc12)=NC#N"
_PENICILLIN_G_SMI = "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"


def _make_ident(smiles: str, name: str = "test_cmpd", chembl_id: str | None = None) -> ChemicalIdentity:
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
        chembl_id=chembl_id,
        hygiene=evaluate_chemical_hygiene(smiles),
    )


# ---------------------------------------------------------------------------
# 1. BindingDB Patent Attribution, Drop-Row Integrity, Granularity & Mirror Dedup
# ---------------------------------------------------------------------------


def test_v040_dataset_doi_does_not_imply_patent_and_preserves_slashes() -> None:
    assert extract_patent_id("10.7270/Q23X8BSB") is None
    assert extract_patent_id("10.7270/non-patent-document") is None
    assert extract_patent_id("US_PATENT_BDB:10.7270/Q23X8BSB") is None
    assert extract_patent_id("US10519177-B2") == "US10519177-B2"
    assert extract_patent_id("WO 2023/123456") == "WO2023/123456"
    assert extract_patent_id("US 2022/0012345 A1") == "US2022/0012345A1"
    assert extract_patent_id("US10519177B2") == "US10519177B2"


def test_v040_malformed_and_empty_advertised_bindingdb_never_cached(tmp_path: Path) -> None:
    for payload in (
        {"bdb.hit": 2, "affinities": [None, {"affinity": "42"}]},
        {"bdb.hit": 1, "affinities": []},
    ):
        cache = LitmusCache(tmp_path / f"bdb_{payload['bdb.hit']}.db")
        calls = 0

        def reply(req: httpx.Request, _p: dict = payload) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={"getLindsByUniprotsResponse": _p})

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            r1, e1 = fetch_bindingdb_ligands_for_uniprot("P15428", cache=cache, client=client, retries=1)
            r2, e2 = fetch_bindingdb_ligands_for_uniprot("P15428", cache=cache, client=client, retries=1)
        assert r1 == [] and r2 == []
        assert e1 is not None and e2 is not None
        assert calls == 2


def test_v040_bindingdb_same_ref_opposite_calls_unknown_endpoint_target_mismatch_and_mirror_dedup(
    tmp_path: Path,
) -> None:
    def _audit_bdb(
        uid: str,
        ident: ChemicalIdentity,
        bdb_affs: list[dict],
        chembl_acts: list[dict] | None = None,
    ) -> ProvenanceAuditResult:
        def handler(req: httpx.Request) -> httpx.Response:
            u = str(req.url)
            if "bindingdb.org" in u:
                return httpx.Response(200, json={"getLindsByUniprotsResponse": {"affinities": bdb_affs}})
            if "/activity.json" in u:
                acts = chembl_acts or []
                return httpx.Response(200, json={"activities": acts, "page_meta": {"total_count": len(acts), "next": None}})
            return httpx.Response(404, json={})

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            patch.object(prov, "_resolve_target_metadata", return_value=(uid, uid, ["CHEMBL203"] if chembl_acts else [], [], 0, [], [])),
            patch.object(prov, "CURATED_TARGET_AIDS", {}),
            patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        ):
            return prov.audit_compound_target(
                uid,
                ident,
                client=client,
                cache=LitmusCache(tmp_path / f"audit_{uid}_{len(bdb_affs)}_{id(bdb_affs)}.db"),
                include_interference=False,
                include_analogs=False,
                include_bindingdb=True,
            )

    # 1. BDBM50538393 NLRP3 PMID 32292543: 6.8 nM vs >10000 nM under SAME PMID -> NEVER CONFIRMED_ACTIVE!
    nlrp3_rows = [
        {
            "monomerid": "50538393",
            "smile": _NLRP3_MONOMER_SMI,
            "affinity_type": "IC50",
            "affinity": "6.8",
            "target_name": "NACHT, LRR and PYD domains-containing protein 3",
            "pmid": "32292543",
            "doi": "10.1021/acsmedchemlett.9b00433",
        },
        {
            "monomerid": "50538393",
            "smile": _NLRP3_MONOMER_SMI,
            "affinity_type": "IC50",
            "affinity": ">10000",
            "target_name": "NACHT, LRR and PYD domains-containing protein 3",
            "pmid": "32292543",
            "doi": "10.1021/acsmedchemlett.9b00433",
        },
    ]
    res_nlrp3 = _audit_bdb("Q96P20", _make_ident(_NLRP3_MONOMER_SMI, "BDBM50538393"), nlrp3_rows)
    assert {r.outcome for r in res_nlrp3.evidence_records} >= {"Active", "Inactive"}
    assert res_nlrp3.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE"
    assert res_nlrp3.functional_activity_confirmed is False

    # 2. Blank/unknown endpoint must NEVER become eligible active!
    ident_gef = _make_ident(_GEFITINIB_SMI, "gefitinib", chembl_id="CHEMBL939")
    res_unk = _audit_bdb(
        "P00533",
        ident_gef,
        [{"query": "EGFR", "smile": _GEFITINIB_SMI, "affinity": "2.4", "affinity_type": "", "monomerid": "1", "pmid": "12345678"}],
    )
    assert res_unk.verdict != "CONFIRMED_ACTIVE"
    assert res_unk.functional_activity_confirmed is False

    # 3. Conflicting UniProt accession in BindingDB query/target -> AMBIGUOUS_TARGET_ATTRIBUTION
    res_mismatch = _audit_bdb(
        "P00533",
        ident_gef,
        [{"query": "P15428", "target_name": "15-PGDH", "smile": _GEFITINIB_SMI, "affinity": "2.4", "affinity_type": "IC50", "monomerid": "1", "pmid": "12345678"}],
    )
    assert res_mismatch.verdict == "AMBIGUOUS_TARGET_ATTRIBUTION"
    assert res_mismatch.functional_activity_confirmed is False

    # 4. Mutant ChEMBL Kd 2.4 nM MUST NOT collapse wild-type patent BindingDB IC50 2.4 nM!
    chembl_l858r = [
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
    ]
    pat_ic50 = [
        {
            "query": "Epidermal growth factor receptor",
            "smile": _GEFITINIB_SMI,
            "affinity": "2.4",
            "affinity_type": "IC50",
            "monomerid": "501234",
            "patent": "US10519177-B2",
        }
    ]
    res_pat = _audit_bdb("P00533", ident_gef, pat_ic50, chembl_acts=chembl_l858r)
    bdb_only = [r for r in res_pat.evidence_records if r.source == "bindingdb"]
    assert len(bdb_only) == 1
    assert bdb_only[0].is_mirror_duplicate is False
    assert bdb_only[0].patent_id == "US10519177-B2"
    assert res_pat.biophysical_binding_confirmed is True
    # Protocol-free BindingDB IC50 does not overclaim verified purified biochemical functional inhibition
    assert res_pat.functional_activity_confirmed is False


# ---------------------------------------------------------------------------
# 2. SDF Structure Namespace Separation & Raw String Tag Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gz", [False, True])
@pytest.mark.parametrize("tag_key", [None, "smiles", "SMILES"])
def test_v040_sdf_3d_structure_never_overwritten_and_strings_preserved(
    tmp_path: Path, gz: bool, tag_key: str | None
) -> None:
    m = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)c1ccccc1"))
    AllChem.EmbedMolecule(m, randomSeed=42)
    ref_key = Chem.MolToInchiKey(Chem.RemoveHs(m))
    m.SetProp("_Name", "pose_1")
    m.SetProp("sample_id", "000712")
    m.SetProp("CNNscore", "0.700")
    if tag_key is not None:
        m.SetProp(tag_key, "C[C@@H](O)c1ccccc1")

    p = tmp_path / f"dock_{tag_key or 'none'}.sdf"
    with Chem.SDWriter(str(p)) as w:
        w.write(m)
    if gz:
        content = p.read_bytes()
        p = Path(str(p) + ".gz")
        p.write_bytes(gzip.compress(content))

    rows, _ = _read_triage_input_file(p)
    q = rows[0]["compound"].split(":", 1)[1]
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(q)) == ref_key
    assert rows[0]["_source_fields"]["sample_id"] == "000712"
    assert rows[0]["_source_fields"]["CNNscore"] == "0.700"
    if tag_key is not None:
        assert rows[0]["_source_fields"][f"sdf_tag_{tag_key}"] == "C[C@@H](O)c1ccccc1"
        assert "disagrees with 3D molblock" in str(rows[0].get("_structure_warnings") or "")


# ---------------------------------------------------------------------------
# 3. Swap 1-to-1 Joins, Control Semantics & Exploratory Gating
# ---------------------------------------------------------------------------


def _ehmt2_swap_fixture():
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    rows = json.loads((bdir / "exp4b_swap_Q96KQ7_vs_P15428.json").read_text(encoding="utf-8"))["regime_a"]["rows"]
    cands = [{"id": str(r["cid"]), "smiles": r["smiles"], "label": int(r["label"])} for r in rows]
    preds = [
        {"id": str(r["cid"]), "score_intended": r["prob_intended"], "score_control": r["prob_control_15pgdh"]}
        for r in rows
    ]
    return rows, cands, preds


def test_v040_swap_bijection_control_semantics_and_exploratory_gate(tmp_path: Path) -> None:
    rows, cands, preds = _ehmt2_swap_fixture()

    def _plan(pos_v: str, neg_v: str) -> dict:
        ctrl = SimpleNamespace(
            items=[SimpleNamespace(verdict=pos_v if r["label"] == 1 else neg_v, direct_evidence_complete=True) for r in cands]
        )
        with (
            patch.object(swap, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
            patch.object(swap, "triage_compound_batch", return_value=ctrl),
        ):
            return swap.build_swap_manifest(cands, intended_uniprot="Q96KQ7", control_uniprot="P15428", n_boot=5)

    m_ok = _plan("KNOWN_INACTIVE", "KNOWN_INACTIVE")
    assert m_ok["status"] == "APPROVED_FOR_FOLDING"
    assert m_ok["counts"]["n_control_confirmed_inactive"] == 30
    assert m_ok["counts"]["n_control_untested"] == 0

    m_untested = _plan("GENUINELY_UNTESTED_IN_SEARCHED_SOURCES", "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES")
    assert m_untested["counts"]["n_control_untested"] == 30
    assert m_untested["counts"]["n_control_confirmed_inactive"] == 0
    assert any("UNTESTED" in w for w in m_untested["warnings"])

    m_neg_active = _plan("KNOWN_INACTIVE", "CONFIRMED_ACTIVE")
    assert m_neg_active["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    m_pos_conflict = _plan("CONFLICTING_EXPERIMENTAL_EVIDENCE", "KNOWN_INACTIVE")
    assert m_pos_conflict["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    m_held = _plan("CONFIRMED_ACTIVE", "KNOWN_INACTIVE")
    assert m_held["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    # Contradictory id vs inchikey MUST fail closed!
    bad_row = [{"id": preds[0]["id"], "inchikey": rows[1]["inchikey"], "score_intended": 0.5, "score_control": 0.1}] + preds[2:]
    with pytest.raises(ValueError, match="contradictory"):
        swap.evaluate_paired_swap(m_ok, bad_row, n_boot=10, n_perm=10)

    # Duplicate rows MUST fail closed (never file-order dependent)!
    extra = [dict(p, score_intended=1.0 - p["score_intended"]) for p in preds]
    with pytest.raises(ValueError, match="Duplicate"):
        swap.evaluate_paired_swap(m_ok, preds + extra, n_boot=10, n_perm=10)

    # Default scoring blocks held & partial manifests!
    with pytest.raises(ValueError, match="ON_HOLD_FAILED_PREFLIGHT"):
        swap.evaluate_paired_swap(m_held, preds, n_boot=10, n_perm=10)
    with pytest.raises(ValueError, match="Incomplete predictions"):
        swap.evaluate_paired_swap(m_ok, preds[:2] + preds[-2:], n_boot=10, n_perm=10)

    # Exploratory CLI mode succeeds with explicit EXPLORATORY banner + denominator!
    hp = tmp_path / "held.json"
    fp = tmp_path / "four.csv"
    hp.write_text(json.dumps(m_held), encoding="utf-8")
    with fp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(preds[0].keys()))
        w.writeheader()
        w.writerows(preds[:2] + preds[-2:])

    runner = CliRunner()
    res_block = runner.invoke(app, ["score-swap", "--manifest", str(hp), "--predictions", str(fp)])
    assert res_block.exit_code != 0
    res_expl = runner.invoke(app, ["score-swap", "--manifest", str(hp), "--predictions", str(fp), "--allow-exploratory"])
    assert res_expl.exit_code == 0, res_expl.output
    assert "EXPLORATORY" in res_expl.output and "4/30" in res_expl.output


# ---------------------------------------------------------------------------
# 4. Readout Advisories, Stereoisomer Counter-Screens & Reactivity Hardening
# ---------------------------------------------------------------------------


def test_v040_readout_detection_and_advisories() -> None:
    assert prov.detect_assay_readout_technology("NADH absorbance at 340 nm") == "ABSORBANCE_COLORIMETRIC"
    assert prov.detect_assay_readout_technology("HTRF assay confirming hits identified in AlphaScreen") == "TR_FRET_HTRF"
    assert prov.detect_assay_readout_technology("[3H] ligand binding assay") == "RADIOMETRIC_OR_LCMS_ORTHOGONAL"

    a = AssayEvidenceItem(
        source="pubchem_bioassay",
        assay_id="AID:504339",
        assay_role="primary_qhts",
        assay_modality="direct_biochemical_inhibition",
        readout_technology="ALPHASCREEN_ALPHALISA",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504339",
    )
    u = a.model_copy(update={"source": "bindingdb", "assay_role": "literature", "assay_id": "BDB:1", "readout_technology": "UNSPECIFIED"})
    ortho = a.model_copy(update={"assay_id": "AID:999", "readout_technology": "TR_FRET_HTRF"})

    exact_hit = InterferenceHit(
        assay_aid=602224,
        assay_name="b-His6 AlphaScreen",
        classification="DIRECT_COUNTER_SCREEN",
        hit_status="ACTIVE_INTERFERENCE",
        mechanism="alphascreen_tag_capture_gst_or_his",
        outcome="Active",
        matched_cid=12345,
        relationship="EXACT_STEREO",
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/602224",
    )
    stereo_clean = exact_hit.model_copy(
        update={"hit_status": "TESTED_CLEAN_INACTIVE", "outcome": "Inactive", "relationship": "STEREOISOMER_OR_RACEMATE"}
    )
    prof_active = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="p",
        hits=[exact_hit],
        active_interference_hits=[exact_hit],
        coverage=CoverageManifest(complete=True),
    )
    prof_stereo_clean = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="p",
        tested_clean_inactive=[stereo_clean],
        tested_clean_count=1,
        coverage=CoverageManifest(complete=True),
    )

    # Unspecified readout MUST NOT clear AlphaScreen warning!
    adv_unk_hit = prov.build_readout_interference_advisory([a, u], prof_active)
    assert adv_unk_hit.status == "ALPHASCREEN_COUNTER_SCREEN_HIT"
    assert adv_unk_hit.alphascreen_counter_screens_tested == 1
    assert adv_unk_hit.alphascreen_counter_screens_total == 8

    adv_unk_none = prov.build_readout_interference_advisory([a, u], None)
    assert adv_unk_none.status == "ALPHASCREEN_UNVERIFIED_READOUT"

    # Stereoisomer tested-clean MUST NOT suppress exact-compound AlphaScreen unverified advisory!
    adv_stereo = prov.build_readout_interference_advisory([a], prof_stereo_clean)
    assert adv_stereo.status == "ALPHASCREEN_UNVERIFIED_READOUT"

    # Verified orthogonal support with exact counter-screen hit still emits non-NONE advisory!
    adv_ortho_hit = prov.build_readout_interference_advisory([a, ortho], prof_active)
    assert adv_ortho_hit.status == "ALPHASCREEN_COUNTER_SCREEN_HIT_WITH_ORTHOGONAL_SUPPORT"


def test_v040_reactivity_canonical_indices_beta_lactam_and_not_evaluated(tmp_path: Path) -> None:
    assert profile_chemical_reactivity("").tier == "NOT_EVALUATED"
    assert profile_chemical_reactivity("CC(=O)Oc1ccccc1C(=O)O").tier == "NO_ALERT_MATCHED"

    # Canonical atom indices match returned SMILES representation!
    p1 = profile_chemical_reactivity("c1ccccc1NC(=O)C=C")
    p2 = profile_chemical_reactivity(p1.smiles)
    assert p1.highlighted_atom_indices == p2.highlighted_atom_indices == [0, 1, 2, 3, 4]

    # Beta-lactam (Penicillin G) flagged as targeted covalent warhead with canonical indices!
    pen = profile_chemical_reactivity(_PENICILLIN_G_SMI)
    assert pen.tier == "TARGETED_COVALENT_WARHEAD"
    assert "beta_lactam" in pen.warhead_names
    assert pen.highlighted_atom_indices == profile_chemical_reactivity(pen.smiles).highlighted_atom_indices

    # Invalid/empty batch inputs stay NOT_EVALUATED (never NO_ALERT_MATCHED!)
    with (
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("X", "X", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        batch = prov.triage_compound_batch(
            "P12345",
            ["", "smiles:broken"],
            client=client,
            cache=LitmusCache(tmp_path / "bad.db"),
            include_bindingdb=False,
            include_interference=False,
        )
    assert all(it.verdict == "HYGIENE_FAILED" and it.reactivity_tier == "NOT_EVALUATED" for it in batch.items)


# ---------------------------------------------------------------------------
# 5. Expandable HTML Experimental Evidence Drawer (Zero-CDN & XSS-Safe)
# ---------------------------------------------------------------------------


def test_v040_html_expandable_evidence_drawer_links_and_vote_ledger(tmp_path: Path) -> None:
    ident = _make_ident(_GEFITINIB_SMI, "gefitinib", chembl_id="CHEMBL939")
    ev1 = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL1015942",
        assay_role="literature",
        assay_modality="direct_biophysical_binding",
        readout_technology="LABEL_FREE_BIOPHYSICAL",
        mechanism_class="mutant:L858R",
        eligible_for_target_activity=True,
        relationship="EXACT_STEREO",
        outcome="Active",
        endpoint_type="KD",
        standard_relation="=",
        ac50_um=0.0024,
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL1015942/",
    )
    ev2 = AssayEvidenceItem(
        source="bindingdb",
        assay_id="BDB:US10519177-B2",
        assay_role="literature",
        assay_modality="unspecified",
        readout_technology="UNSPECIFIED",
        eligible_for_target_activity=True,
        relationship="EXACT_STEREO",
        outcome="Active",
        endpoint_type="IC50",
        standard_relation="=",
        ac50_um=0.0024,
        patent_id="US10519177-B2",
        url="https://www.bindingdb.org/rwd/bind/chemsearch/marvin/MolStructure.jsp?monomerid=501234",
    )
    pdb1 = PdbCoCrystalHit(
        pdb_id="2ITY",
        ligand_comp_id="IRE",
        relationship="EXACT_STEREO",
        contact_classification="DIRECT_CHAIN_CONTACT",
        min_heavy_atom_dist_angstrom=2.85,
        contacting_chains=["A"],
        eligible_for_target_activity=True,
        url="https://www.rcsb.org/structure/2ITY",
    )
    audit = ProvenanceAuditResult(
        uniprot_id="P00533",
        target_name="EGFR",
        identity=ident,
        verdict="CONFIRMED_ACTIVE",
        verdict_rationale="Confirmed across ChEMBL Kd, BindingDB patent IC50, and 2ITY.",
        biophysical_binding_confirmed=True,
        structural_direct_contact_confirmed=True,
        evidence_records=[ev1, ev2],
        pdb_cocrystals=[pdb1],
        readout_interference_advisory=ReadoutInterferenceAdvisory(
            status="NONE",
            alphascreen_counter_screens_tested=2,
            alphascreen_counter_screens_total=8,
            message="Clean coverage 2/8.",
        ),
        coverage=CoverageManifest(sources_searched=["chembl", "bindingdb", "rcsb_pdb"], complete=True),
    )
    batch = BatchTriageResult(
        uniprot_id="P00533",
        target_name="EGFR",
        total=1,
        rollup={"total": 1, "confirmed_active": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{_GEFITINIB_SMI}",
                supplied_name="gefitinib",
                display_name="gefitinib",
                parent_inchikey=ident.parent_inchikey,
                structure_warnings=["SDF SD tag 'smiles' disagrees with 3D molblock"],
                hygiene_passed=True,
                verdict="CONFIRMED_ACTIVE",
                biophysical_binding_confirmed=True,
                structural_direct_contact_confirmed=True,
                active_records=2,
                reactivity_tier="NO_ALERT_MATCHED",
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale=audit.verdict_rationale,
                audit=audit,
            )
        ],
    )
    out = tmp_path / "evidence_drawer.html"
    html_txt = render_triage_html_report(batch, output_path=out)
    assert "<details class=\"evidence-drawer\">" in html_txt
    assert "CHEMBL1015942" in html_txt
    assert "BDB:US10519177-B2" in html_txt
    assert "2ITY:IRE" in html_txt
    assert "Biophysical binding only (Active)" in html_txt
    assert "Direct chain contact (2.85 Å, chains A)" in html_txt
    assert "STRUCTURE_TAG_DISAGREEMENT" in html_txt
    assert 'data-val="NO_ALERT_MATCHED"' in html_txt
    assert 'data-val="NOT_EVALUATED"' in html_txt
    assert not re.search(r"<(?:script|link|img)[^>]+(?:src|href)\s*=\s*['\"]?https?://", html_txt, re.IGNORECASE)
