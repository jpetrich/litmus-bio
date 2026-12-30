"""Tests for v0.3.2a1 practitioner UX & workflow upgrades (`litmus triage`, `litmus check-shortcut`, MCP 5th tool, top-level exports)."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

import litmus_bio
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.models import (
    BatchTriageResult,
    TriageItemResult,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.cli import app
from litmus_bio.config import HttpResult
from litmus_bio.mcp_server import mcp

runner = CliRunner()


def test_top_level_exports_and_version() -> None:
    assert litmus_bio.__version__ == "0.5.1"
    for name in (
        "audit_compound_target",
        "triage_compound_batch",
        "evaluate_chemical_hygiene",
        "find_tested_analogs",
        "profile_assay_interference",
        "resolve_chemical_identity",
        "evaluate_protein_blind_shortcut",
        "evaluate_property_null_checks",
        "evaluate_scaffold_split_ecfp4_baselines",
        "check_benchmark_shortcuts",
    ):
        assert hasattr(litmus_bio, name), f"Missing top-level export: {name}"
        assert name in litmus_bio.__all__


def test_triage_compound_batch_prefetches_target_once_and_handles_invalid_rows(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "batch.db")
    smis = [
        {"smiles": "Cc1ccc(=O)n(-c2ccccc2)c1", "name": "Pirfenidone", "score": "0.66"},
        {"smiles": "Nc1c2ccccc2nc2c1CCCC2", "name": "Tacrine", "score": "0.67"},
        {"smiles": "NOT_A_VALID_SMILES!!!", "name": "BrokenRow", "score": "0.99"},
    ]

    meta_mock = MagicMock(return_value=("15-PGDH", "HPGD", ["CHEMBL1293255"], [(894, "primary_qhts")], 0, [], []))
    conf_mock = MagicMock(return_value=([], None))
    aid_mock = MagicMock(return_value=({1935: [{"sid": "1", "outcome": "Inactive", "ac50_um": None}]}, None))
    pdb_mock = MagicMock(return_value=([], 2, []))

    def _fake_identity(q: str, *, supplied_name: str | None = None, **_kw: Any):
        if "NOT_A_VALID" in q:
            raise ValueError(f"Invalid SMILES: {q!r}")
        from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
        from litmus_bio.chem.identity import ChemicalIdentity

        raw_smi = q.split(":", 1)[1] if q.lower().startswith("smiles:") else q
        fc = classify_mixture_fragments(raw_smi)
        assert fc.parent_canonical_smiles and fc.parent_inchikey
        cid = 1935 if supplied_name == "Tacrine" else 40632
        return ChemicalIdentity(
            query=q,
            query_type="smiles",
            display_name=supplied_name or raw_smi,
            raw_smiles=raw_smi,
            parent_canonical_smiles=fc.parent_canonical_smiles,
            parent_inchikey=fc.parent_inchikey,
            inchikey_connectivity=fc.parent_inchikey[:14],
            inchikey_stereo_layer=fc.parent_inchikey.split("-")[1],
            pubchem_cid=cid,
            chembl_id=None,
            hygiene=evaluate_chemical_hygiene(raw_smi),
        )

    bdb_mock = MagicMock(return_value=([], None))
    with (
        patch.object(prov, "_resolve_target_metadata", meta_mock),
        patch.object(prov, "detect_target_annotation_conflicts", conf_mock),
        patch.object(prov, "load_pubchem_aid_by_cid", aid_mock),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", pdb_mock),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", bdb_mock),
        patch.object(prov, "resolve_chemical_identity", side_effect=_fake_identity),
        patch.object(
            prov,
            "http_get_json_resilient",
            return_value=HttpResult(True, 200, {"activities": [], "page_meta": {"next": None, "total_count": 0}}, None, "x"),
        ),
    ):
        report = prov.triage_compound_batch(
            "P15428",
            smis,
            include_interference=False,
            include_analogs=False,
            cache=cache,
        )

    # Target-level fetches must execute ONCE across the entire 3-compound batch!
    assert meta_mock.call_count == 1
    assert pdb_mock.call_count == 1
    assert bdb_mock.call_count == 1
    assert aid_mock.call_count == 3  # 3 curated AIDs (894, 2427, 2429) fetched ONCE each, NOT 3x2=6!
    assert conf_mock.call_count == 3

    assert report.total == 3
    assert report.rollup["hygiene_failed"] == 1
    assert report.rollup["known_inactive"] == 1
    assert report.rollup["untested_in_checked_sources"] == 1
    assert report.items[0].verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"
    assert report.items[1].verdict == "KNOWN_INACTIVE"
    assert report.items[2].verdict == "HYGIENE_FAILED"
    assert report.items[2].error is not None


def test_cli_triage_csv_and_smi_and_json_clean_stdout(tmp_path: Path) -> None:
    csv_in = tmp_path / "hits.csv"
    csv_in.write_text(
        "smiles,name,boltz_prob\n"
        "Cc1ccc(=O)n(-c2ccccc2)c1,Pirfenidone,0.657\n"
        "Nc1c2ccccc2nc2c1CCCC2,Tacrine,0.674\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "audited_hits.csv"
    smi_in = tmp_path / "hits.smi"
    smi_in.write_text(
        "# comment line\n"
        "Cc1ccc(=O)n(-c2ccccc2)c1 Pirfenidone\n"
        "Nc1c2ccccc2nc2c1CCCC2 Tacrine\n",
        encoding="utf-8",
    )

    mock_report = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=2,
        rollup={
            "total": 2,
            "hygiene_failed": 0,
            "known_inactive": 1,
            "confirmed_active": 0,
            "structural_contact_only": 0,
            "primary_screen_unconfirmed": 0,
            "stereoisomer_active_only": 0,
            "conflicting_or_ambiguous": 0,
            "prior_inconclusive": 1,
            "untested_in_checked_sources": 0,
            "incomplete_coverage": 0,
            "interference_flagged": 1,
        },
        items=[
            TriageItemResult(
                row_index=0,
                input_query="Cc1ccc(=O)n(-c2ccccc2)c1",
                supplied_name="Pirfenidone",
                extra_fields={"smiles": "Cc1ccc(=O)n(-c2ccccc2)c1", "name": "Pirfenidone", "boltz_prob": "0.657"},
                display_name="Pirfenidone",
                parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
                hygiene_passed=True,
                verdict="PRIOR_INCONCLUSIVE_UNRESOLVED",
                inconclusive_records=2,
                direct_counter_screen_hits=1,
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale="2 inconclusive curves in AID 894",
            ),
            TriageItemResult(
                row_index=1,
                input_query="Nc1c2ccccc2nc2c1CCCC2",
                supplied_name="Tacrine",
                extra_fields={"smiles": "Nc1c2ccccc2nc2c1CCCC2", "name": "Tacrine", "boltz_prob": "0.674"},
                display_name="Tacrine",
                parent_inchikey="YLJREFDVOIBQDA-UHFFFAOYSA-N",
                hygiene_passed=True,
                verdict="KNOWN_INACTIVE",
                inactive_records=7,
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale="7/7 inactive in AID 894",
            ),
        ],
    )

    with patch("litmus_bio.cli.triage_compound_batch", return_value=mock_report):
        r_csv = runner.invoke(
            app,
            ["triage", "--uniprot", "P15428", "--input", str(csv_in), "--output", str(csv_out)],
            env={"COLUMNS": "140"},
        )
        assert r_csv.exit_code == 0, r_csv.output
        assert "Known Inactive: 1" in r_csv.output
        assert "KNOWN_INACTIVE" in r_csv.output
        assert csv_out.is_file()
        with csv_out.open("r", encoding="utf-8") as fh:
            out_rows = list(csv.DictReader(fh))
        assert len(out_rows) == 2
        assert out_rows[0]["boltz_prob"] == "0.657"
        assert out_rows[0]["litmus_verdict"] == "PRIOR_INCONCLUSIVE_UNRESOLVED"
        assert out_rows[1]["litmus_verdict"] == "KNOWN_INACTIVE"

        r_smi_json = runner.invoke(
            app,
            ["triage", "--uniprot", "P15428", "--input", str(smi_in), "--json"],
        )
        assert r_smi_json.exit_code == 0, r_smi_json.output
        parsed = json.loads(r_smi_json.output)
        assert parsed["uniprot_id"] == "P15428"
        assert parsed["rollup"]["known_inactive"] == 1


def test_mcp_exposes_fifth_tool_triage_compound_batch() -> None:
    mock_report = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=1,
        rollup={"total": 1, "known_inactive": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query="tacrine",
                display_name="Tacrine",
                hygiene_passed=True,
                verdict="KNOWN_INACTIVE",
                inactive_records=7,
                coverage_complete=True,
                direct_evidence_complete=True,
            )
        ],
    )

    async def _run() -> None:
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert "triage_compound_batch" in names
        assert len(names) >= 5
        with patch("litmus_bio.mcp_server._triage_compound_batch", return_value=mock_report):
            res = await mcp.call_tool(
                "triage_compound_batch",
                {"uniprot_id": "P15428", "compounds": ["tacrine"]},
            )
            txt = str(res.content[0].text) if hasattr(res, "content") and res.content else str(res)
            assert "KNOWN_INACTIVE" in txt

    asyncio.run(_run())


def test_cli_check_shortcut_single_target_multi_target_and_simpsons_paradox(tmp_path: Path) -> None:
    # 1. Single-target CSV with deliberate Simpson's Paradox across two sub-arms!
    #    arm_A: actives are heavy (MW ~300-350), inactives are light (MW ~150-180)
    #    arm_B: actives are light (MW ~150-180), inactives are heavy (MW ~300-350)
    #    Aggregate MW AUC is ~0.50 (looks balanced!), while EACH sub-arm has MW AUC = 1.0 or 0.0!
    light_mols = [
        "Cc1ccccc1C(=O)O",
        "COc1ccccc1C(=O)O",
        "Nc1ccccc1C(=O)O",
        "Fc1ccccc1C(=O)O",
        "Clc1ccccc1C(=O)O",
        "CCc1ccccc1C(=O)O",
        "Cc1ccc(O)cc1C(=O)O",
        "Cc1ccnc(C(=O)O)c1",
    ]
    heavy_mols = [
        "CCCCCCCCc1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
        "CCCCCCCc1ccc(C(=O)Nc2ccc(F)cc2)cc1",
        "CCCCCCc1ccc(C(=O)Nc2ccc(OC)cc2)cc1",
        "CCCCCCCCOc1ccc(C(=O)Nc2ccccc2)cc1",
        "CCCCCCCc1ccc(S(=O)(=O)Nc2ccc(C)cc2)cc1",
        "CCCCCCc1ccc(S(=O)(=O)Nc2ccc(Cl)cc2)cc1",
        "CCCCCCCCc1ccc(NC(=O)c2ccc(C)cc2)cc1",
        "CCCCCCCc1ccc(NC(=O)c2ccc(OC)cc2)cc1",
    ]

    csv_simpson = tmp_path / "simpson.csv"
    lines = ["smiles,label,sub_arm"]
    for s in heavy_mols[:4]:
        lines.append(f"{s},1,arm_A")
    for s in light_mols[:4]:
        lines.append(f"{s},0,arm_A")
    for s in light_mols[4:]:
        lines.append(f"{s},1,arm_B")
    for s in heavy_mols[4:]:
        lines.append(f"{s},0,arm_B")
    csv_simpson.write_text("\n".join(lines) + "\n", encoding="utf-8")

    r_simp = runner.invoke(
        app,
        ["check-shortcut", "--input", str(csv_simpson), "--group-col", "sub_arm", "--json"],
    )
    assert r_simp.exit_code == 0, r_simp.output
    rep = json.loads(r_simp.output)
    assert rep["mode"] == "single_target_frozen_reference"
    assert abs(rep["property_null_checks"]["mw"]["estimate"] - 0.50) <= 0.05
    # Simpson's Paradox caught in sub_arms!
    assert rep["sub_arm_shortcut_warning"] is True
    assert rep["shortcut_warning"] is True
    assert rep["sub_arms"]["arm_A"]["property_null_warning"] is True
    assert rep["sub_arms"]["arm_B"]["property_null_warning"] is True

    # 2. Multi-target CSV -> switches cleanly to Leave-One-Target-Out mode
    csv_multi = tmp_path / "multi.csv"
    mlines = ["smiles,label,target"]
    for s in heavy_mols[:4]:
        mlines.append(f"{s},1,T1")
    for s in light_mols[:4]:
        mlines.append(f"{s},0,T1")
    for s in heavy_mols[4:]:
        mlines.append(f"{s},1,T2")
    for s in light_mols[4:]:
        mlines.append(f"{s},0,T2")
    csv_multi.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    r_multi = runner.invoke(
        app,
        ["check-shortcut", "--input", str(csv_multi), "--target-col", "target", "--json"],
    )
    assert r_multi.exit_code == 0, r_multi.output
    rep_m = json.loads(r_multi.output)
    assert rep_m["mode"] == "multi_target_loto"
    assert rep_m["targets"] == ["T1", "T2"]
    assert rep_m["shortcut_warning"] is True
    assert rep_m["protein_blind"]["mean_protein_blind_roc_auc"] > 0.62

    # Rich non-JSON output renders cleanly without crashing
    r_rich = runner.invoke(app, ["check-shortcut", "--input", str(csv_simpson), "--group-col", "sub_arm"])
    assert r_rich.exit_code == 0, r_rich.output
    assert "SHORTCUT WARNING" in r_rich.output
