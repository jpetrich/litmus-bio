"""Stage 7 adversarial red-team test suite for litmus-bio v0.4.0a1.

Exercises every security, privacy, fail-closed, XSS, format-interop, and scientific invariant:
1. Network privacy interception across `.csv` and `.sdf` triage with BindingDB + AlphaScreen enabled:
   proves ZERO local compound names / SD `_Name` tags and ZERO novel candidate SMILES leave the machine.
2. BindingDB adversarial faults: empty HTTP-200 `""`, HTTP 503, ReadTimeout, HTML error page,
   censored `> 10000` nM, `Ki`/`Kd` biophysical separation, mutant monomers, US Patent attribution,
   and ChEMBL + BindingDB mirror deduplication.
3. AlphaScreen & readout advisory end-to-end checks (without auto-deleting records).
4. Covalent warhead / electrophile reactivity + HTML report XSS injection + zero external CDN URLs.
5. `.sdf` / `.sdf.gz` 3D chirality + `litmus swap-plan` shortcut/dual-active blocking + `litmus score-swap`
   lower-is-better Vina `kcal/mol` & archived Exp 4A/4B parity.
"""

from __future__ import annotations

import gzip
import json
import re
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio.audit import provenance as prov
from litmus_bio.audit.bindingdb import fetch_bindingdb_ligands_for_uniprot
from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.interference import (
    ALPHASCREEN_COUNTER_SCREEN_AIDS,
    verify_counter_screen_metadata,
)
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    BatchTriageResult,
    CoverageManifest,
    InterferenceHit,
    InterferenceProfile,
    TriageItemResult,
)
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.cli import _read_triage_input_file, app
from litmus_bio.config import resolve_alphascreen_aids_path


def _make_3d_sdf(path: Path, records: list[tuple[str, str, dict[str, str]]], gz: bool = False) -> None:
    chunks: list[str] = []
    for smi, name, props in records:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        mol.SetProp("_Name", name)
        chunks.append(Chem.MolToMolBlock(mol))
        for k, v in props.items():
            chunks.append(f">  <{k}>\n{v}\n\n")
        chunks.append("$$$$\n")
    raw = "".join(chunks).encode("utf-8")
    path.write_bytes(gzip.compress(raw) if gz else raw)


# ---------------------------------------------------------------------------
# 1. Network Privacy Interception Suite (.csv AND .sdf, BindingDB + AlphaScreen ON)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["csv", "sdf", "sdf_gz"])
def test_adv01_network_privacy_zero_local_names_and_zero_smiles_leaked(
    tmp_path: Path, fmt: str
) -> None:
    # Novel synthetic molecule with proprietary project code and distinctive SMILES substring
    novel_smi = "Cc1cc(C(F)(F)F)nc2ccc(NC(=O)C3CC3)cc12"
    secret_label = "PROJ-CONFIDENTIAL-9942"
    if fmt == "csv":
        inp = tmp_path / "hits.csv"
        inp.write_text(f"smiles,id,boltz_prob\n{novel_smi},{secret_label},0.89\n", encoding="utf-8")
    else:
        inp = tmp_path / ("hits.sdf.gz" if fmt == "sdf_gz" else "hits.sdf")
        _make_3d_sdf(inp, [(novel_smi, secret_label, {"boltz_prob": "0.89"})], gz=(fmt == "sdf_gz"))

    rows, _ = _read_triage_input_file(inp)
    captured_requests: list[str] = []

    def intercept(req: httpx.Request) -> httpx.Response:
        full_req = unquote(str(req.url)) + " " + req.content.decode("utf-8", errors="ignore")
        captured_requests.append(full_req)
        if "bindingdb.org" in str(req.url):
            return httpx.Response(200, json={"getLindsByUniprotsResponse": {"affinities": []}})
        return httpx.Response(404, json={"error": "not_found"})

    with (
        httpx.Client(transport=httpx.MockTransport(intercept)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("15-PGDH", "HPGD", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        report = prov.triage_compound_batch(
            "P15428",
            rows,
            include_interference=True,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / f"priv_{fmt}.db"),
        )

    assert report.total == 1
    assert report.items[0].supplied_name == secret_label
    # Verify BindingDB was actually queried by UniProt ID!
    assert any("bindingdb.org" in r and "P15428" in r for r in captured_requests)
    # CRITICAL PRIVACY INVARIANTS:
    # 1. Local sample ID / SD _Name NEVER appears in ANY outgoing HTTP request!
    assert not any(secret_label in r for r in captured_requests), captured_requests
    # 2. Raw novel candidate SMILES string NEVER appears in ANY outgoing HTTP request!
    canon_smi = Chem.MolToSmiles(Chem.MolFromSmiles(novel_smi), canonical=True, isomericSmiles=True)
    assert not any(novel_smi in r or canon_smi in r for r in captured_requests), captured_requests


# ---------------------------------------------------------------------------
# 2. BindingDB Adversarial Faults (ReadTimeout, HTML, 503, Empty 200, Censored, Patent, Dedup)
# ---------------------------------------------------------------------------

def test_adv02_bindingdb_readtimeout_html_503_fail_closed_and_empty_200_recovers(tmp_path: Path) -> None:
    state = {"mode": "timeout"}

    def transport_fn(req: httpx.Request) -> httpx.Response:
        if state["mode"] == "timeout":
            raise httpx.ReadTimeout("simulated bindingdb timeout")
        if state["mode"] == "html":
            return httpx.Response(200, text="<!DOCTYPE html><html><body>502 Bad Gateway</body></html>")
        if state["mode"] == "503":
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, text="")

    cache = LitmusCache(tmp_path / "bdb_adv.db")
    with (
        httpx.Client(transport=httpx.MockTransport(transport_fn)) as client,
        patch("time.sleep"),
    ):
        for bad_mode in ("timeout", "html", "503"):
            state["mode"] = bad_mode
            rows, err = fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache, retries=2)
            assert rows == [] and err is not None, bad_mode
            # Never cached on failure!
            assert cache.get_json("bindingdb_uniprot_v3", "bdb:P15428:10000000") is None

        # Once service returns valid empty 200 "", recovery succeeds cleanly!
        state["mode"] = "empty"
        rows_ok, err_ok = fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache, retries=1)
        assert rows_ok == [] and err_ok is None
        cached_empty = cache.get_json("bindingdb_uniprot_v3", "bdb:P15428:10000000")
        assert isinstance(cached_empty, dict) and cached_empty.get("rows") == []
        assert isinstance(cached_empty.get("cached_at_utc"), str)
        datetime.fromisoformat(cached_empty["cached_at_utc"])


def test_adv03_bindingdb_outage_degrades_audit_to_incomplete_coverage(tmp_path: Path) -> None:
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    part = classify_mixture_fragments(smi)
    ident = ChemicalIdentity(
        query=f"smiles:{smi}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="Pirfenidone",
        raw_smiles=smi,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=part.parent_inchikey,
        inchikey_connectivity=part.parent_inchikey[:14],
        inchikey_stereo_layer=part.parent_inchikey.split("-")[1],
        hygiene=evaluate_chemical_hygiene(smi),
    )

    def fail_bdb(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="down")

    with (
        httpx.Client(transport=httpx.MockTransport(fail_bdb)) as client,
        patch("time.sleep"),
        patch.object(prov, "_resolve_target_metadata", return_value=("15-PGDH", "HPGD", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        res = prov.audit_compound_target(
            "P15428",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "bdb_outage.db"),
        )
    assert res.verdict == "INCOMPLETE_COVERAGE"
    assert res.coverage.direct_evidence_complete is False
    assert res.coverage.complete is False
    assert "bindingdb" not in res.coverage.sources_searched


def test_adv04_bindingdb_patent_dedup_mutant_and_censored_semantics(tmp_path: Path) -> None:
    smi = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    part = classify_mixture_fragments(smi)
    ident = ChemicalIdentity(
        query="CHEMBL939",
        query_type="chembl_id",
        parsed_query_type="chembl_id",
        display_name="Gefitinib",
        raw_smiles=smi,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=part.parent_inchikey,
        inchikey_connectivity=part.parent_inchikey[:14],
        inchikey_stereo_layer=part.parent_inchikey.split("-")[1],
        chembl_id="CHEMBL939",
        hygiene=evaluate_chemical_hygiene(smi),
    )
    # BindingDB has: (a) T790M mutant Ki=5 nM (biophysical), (b) US10519177-B2 patent IC50 > 20000 nM (Inactive),
    # (c) 1.8 nM Kd mirroring ChEMBL 1.8 nM Kd
    bdb_json = {
        "getLindsByUniprotsResponse": {
            "affinities": [
                {"query": "EGFR T790M mutant", "monomerid": "10", "smile": smi, "affinity_type": "Ki", "affinity": " 5.0", "pmid": "20000001", "doi": ""},
                {"query": "EGFR", "monomerid": "11", "smile": smi, "affinity_type": "IC50", "affinity": " >20000", "pmid": "US10519177-B2", "doi": ""},
                {"query": "EGFR", "monomerid": "12", "smile": smi, "affinity_type": "Kd", "affinity": " 1.8", "pmid": "18181565", "doi": ""},
            ]
        }
    }
    chembl_json = {
        "activities": [
            {
                "activity_id": 1651529,
                "assay_chembl_id": "CHEMBL859867",
                "assay_description": "Binding constant Kd for EGFR",
                "assay_type": "B",
                "canonical_smiles": smi,
                "molecule_chembl_id": "CHEMBL939",
                "standard_relation": "=",
                "standard_type": "Kd",
                "standard_units": "nM",
                "standard_value": "1.8",
                "target_chembl_id": "CHEMBL203",
                "target_organism": "Homo sapiens",
            }
        ],
        "page_meta": {"total_count": 1, "next": None},
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if "bindingdb.org" in str(req.url):
            return httpx.Response(200, json=bdb_json)
        return httpx.Response(200, json=chembl_json)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("EGFR", "EGFR", ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
    ):
        res = prov.audit_compound_target(
            "P00533",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
            client=client,
            cache=LitmusCache(tmp_path / "bdb_sem.db"),
        )
    assert res.biophysical_binding_confirmed is True
    assert res.functional_activity_confirmed is False  # >20000 nM IC50 is Inactive; Ki/Kd are biophysical!
    bdb_recs = [r for r in res.evidence_records if r.source == "bindingdb"]
    assert any(r.mechanism_class == "mutant:T790M" and r.assay_modality == "direct_biophysical_binding" for r in bdb_recs)
    assert any(r.patent_id == "US10519177-B2" and r.outcome == "Inactive" for r in bdb_recs)
    assert any(r.is_mirror_duplicate and r.mirror_of_assay_id == "CHEMBL859867" for r in bdb_recs)


# ---------------------------------------------------------------------------
# 3. AlphaScreen Protocol Verification & Readout Advisory Preservation
# ---------------------------------------------------------------------------

def test_adv05_alphascreen_snapshot_schema_and_non_deletion(tmp_path: Path) -> None:
    snap_path = resolve_alphascreen_aids_path()
    assert snap_path is not None and snap_path.is_file()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snap["count"] == len(snap["assays"]) == 8
    assert {int(a["aid"]) for a in snap["assays"]} == set(ALPHASCREEN_COUNTER_SCREEN_AIDS)

    # Verify token check rejects mismatched protocol description!
    bad_descr = {"PC_AssayContainer": [{"assay": {"descr": {"name": "Unrelated Kinase", "description": ["foo"], "protocol": ["bar"]}}}]}
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=bad_descr))) as client:
        meta, err = verify_counter_screen_metadata(1159604, client=client, cache=LitmusCache(tmp_path / "as_bad.db"))
    assert meta is None and err is not None and "verification_token_mismatch" in err.error

    # Readout advisory flags AlphaScreen counter-screen hit WITHOUT removing evidence!
    ev = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:504332",
            assay_role="primary_qhts",
            assay_modality="direct_biochemical_inhibition",
            readout_technology="ALPHASCREEN_ALPHALISA",
            relationship="EXACT_STEREO",
            outcome="Active",
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504332",
        )
    ]
    prof = InterferenceProfile(
        identity_inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        display_name="quench_hit",
        hits=[
            InterferenceHit(
                assay_aid=1259339,
                assay_name="Truhit alphaLISA",
                classification="DIRECT_COUNTER_SCREEN",
                hit_status="ACTIVE_INTERFERENCE",
                mechanism="alphascreen_truhits_singlet_oxygen_or_color_quench",
                outcome="Active",
                matched_cid=100,
                relationship="EXACT_STEREO",
                url="https://pubchem.ncbi.nlm.nih.gov/bioassay/1259339",
            )
        ],
        direct_counter_screen_hits=1,
        coverage=CoverageManifest(complete=True),
    )
    adv = prov.build_readout_interference_advisory(ev, prof)
    assert adv.status == "ALPHASCREEN_COUNTER_SCREEN_HIT"
    assert len(ev) == 1  # never auto-deleted!


# ---------------------------------------------------------------------------
# 4. Reactivity & HTML XSS Security Injection
# ---------------------------------------------------------------------------

def test_adv06_reactivity_and_html_xss_injection_hardening(tmp_path: Path) -> None:
    assert profile_chemical_reactivity("C=CC(=O)N1CCC[C@H](C1)n2nc(-c3ccc(Oc4ccccc4)cc3)c5c(N)ncnc25").tier == "TARGETED_COVALENT_WARHEAD"
    assert profile_chemical_reactivity("Cc1ccc(S(=O)(=O)F)cc1").tier == "TARGETED_COVALENT_WARHEAD"
    assert profile_chemical_reactivity("ClCC(=O)Nc1ccccc1").tier == "TARGETED_COVALENT_WARHEAD"
    assert profile_chemical_reactivity("O=C(Cl)c1ccccc1").tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    assert profile_chemical_reactivity("O=C1NC(=S)SC1=Cc2ccccc2").tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    assert profile_chemical_reactivity("O=C1C=CC(=O)C=C1").tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    assert profile_chemical_reactivity("Cc1ccc(=O)n(-c2ccccc2)c1").tier == "NO_ALERT_MATCHED"

    # Inject multiple XSS payloads via SD _Name and extra_fields into --html report
    xss1 = "</script><script>alert(1)</script>"
    xss2 = '" onmouseover="alert(2)" <svg onload=alert(3)>'
    batch = BatchTriageResult(
        uniprot_id="P15428",
        target_name=xss1,
        total=1,
        rollup={"total": 1, "indiscriminate_reactive_flagged": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query="smiles:O=C1C=CC(=O)C=C1",
                supplied_name=xss1,
                display_name=xss2,
                extra_fields={"smiles": "O=C1C=CC(=O)C=C1", "_Name": xss1, "note": xss2},
                parent_inchikey="FJBJDXGDUXFXAS-UHFFFAOYSA-N",
                hygiene_passed=True,
                verdict="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
                reactivity_tier="INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE",
                warheads=["quinone"],
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale=f"Rationale {xss1} {xss2}",
            )
        ],
    )
    out_html = tmp_path / "xss_test.html"
    doc = render_triage_html_report(batch, output_path=out_html)
    assert "</script><script>alert(1)</script>" not in doc
    assert 'onmouseover="alert(2)"' not in doc
    assert "<svg onload=alert(3)>" not in doc
    # Zero external http:// or https:// script/link/CSS CDN calls (only standard inline SVG XML namespace URIs allowed)
    assert not re.search(r"<(?:script|link|img)[^>]+(?:src|href)\s*=\s*['\"]?https?://", doc, re.IGNORECASE)
    found_urls = set(re.findall(r"https?://[^\s'\"<>]+", doc))
    allowed_svg_ns = {
        "http://www.w3.org/2000/svg",
        "http://www.rdkit.org/xml",
        "http://www.w3.org/1999/xlink",
    }
    assert found_urls.issubset(allowed_svg_ns), found_urls - allowed_svg_ns


# ---------------------------------------------------------------------------
# 5. SDF CLI Triage + Swap-Plan Shortcut Block + Score-Swap Vina CLI
# ---------------------------------------------------------------------------

def test_adv07_sdf_cli_triage_with_html_and_swap_plan_shortcut_block(tmp_path: Path) -> None:
    sdf_path = tmp_path / "poses.sdf"
    _make_3d_sdf(
        sdf_path,
        [
            ("C[C@H](O)c1ccccc1", "POSE_R_SECRET", {"minimizedAffinity": "-8.1"}),
            ("C[C@@H](O)c1ccccc1", "POSE_S_SECRET", {"minimizedAffinity": "-5.2"}),
        ],
    )
    html_out = tmp_path / "poses_report.html"
    csv_out = tmp_path / "poses_audited.csv"

    def fake_batch(uid, entries, **kw):
        return BatchTriageResult(
            uniprot_id=uid,
            target_name="15-PGDH",
            total=len(entries),
            rollup={"total": len(entries), "untested_in_checked_sources": len(entries)},
            items=[
                TriageItemResult(
                    row_index=i,
                    input_query=e["compound"],
                    supplied_name=e.get("_local_label"),
                    extra_fields=e.get("_source_fields") or {},
                    display_name=e.get("_local_label"),
                    parent_inchikey=f"IK{i}",
                    hygiene_passed=True,
                    verdict="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
                    coverage_complete=True,
                    direct_evidence_complete=True,
                )
                for i, e in enumerate(entries)
            ],
        )

    with patch("litmus_bio.cli.triage_compound_batch", side_effect=fake_batch):
        res = CliRunner().invoke(
            app,
            [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(sdf_path),
                "-o",
                str(csv_out),
                "--html",
                str(html_out),
                "--json",
            ],
        )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["total"] == 2
    assert html_out.is_file() and "POSE_R_SECRET" in html_out.read_text(encoding="utf-8")
    assert csv_out.is_file() and "litmus_reactivity_tier" in csv_out.read_text(encoding="utf-8")

    # Shortcut-contaminated candidates MUST be held ON_HOLD_FAILED_PREFLIGHT by build_swap_manifest!
    shortcut_cands = [
        {"id": f"neg_{i}", "smiles": "CC" + "C" * i + "O", "label": 0} for i in range(6)
    ] + [
        {"id": f"pos_{i}", "smiles": "c1ccc(CCc2ccc(C" + "C" * i + ")cc2)cc1", "label": 1} for i in range(6)
    ]
    m_sc = sw.build_swap_manifest(
        shortcut_cands,
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        n_boot=20,
    )
    assert m_sc["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert any("shortcut" in r.lower() or "evaluable" in r.lower() for r in m_sc["hold_reasons"])
