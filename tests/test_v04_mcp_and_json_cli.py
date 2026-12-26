"""Stage 6 tests for the 6-tool `litmus-mcp` server and pure JSON stdout / TTY stderr CLI contracts."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit.models import (
    BatchTriageResult,
    CoverageManifest,
    InterferenceProfile,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.mcp_server import mcp


def test_mcp_exposes_all_six_tools_and_reactivity_roundtrips() -> None:
    async def _run() -> None:
        tools = await mcp.list_tools()
        names = sorted(t.name for t in tools)
        assert names == [
            "audit_compound_target",
            "find_tested_analogs",
            "get_target_benchmark",
            "profile_assay_interference",
            "profile_chemical_reactivity",
            "triage_compound_batch",
        ]

        r_cov = await mcp.call_tool(
            "profile_chemical_reactivity",
            {"smiles": "C=CC(=O)N1CCC[C@H](C1)n2nc(-c3ccc(Oc4ccccc4)cc3)c5c(N)ncnc25"},
        )
        body_cov = r_cov.structured_content or json.loads(r_cov.content[0].text)
        assert body_cov["tier"] == "TARGETED_COVALENT_WARHEAD"
        assert body_cov["covalent_modeling_caveat"] is True
        assert "acrylamide" in body_cov["warhead_names"]

        r_clean = await mcp.call_tool(
            "profile_chemical_reactivity",
            {"smiles": "Cc1ccc(=O)n(-c2ccccc2)c1"},
        )
        body_clean = r_clean.structured_content or json.loads(r_clean.content[0].text)
        assert body_clean["tier"] == "NON_COVALENT_CLEAN"

    asyncio.run(_run())


def test_all_six_cli_json_commands_emit_strict_json_stdout_even_on_tty(tmp_path: Path, monkeypatch) -> None:
    # Force stderr.isatty() -> True to verify spinner NEVER contaminates --json stdout!
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    runner = CliRunner()

    pirf = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ident = ChemicalIdentity(
        query=f"smiles:{pirf}",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="Pirfenidone",
        raw_smiles=pirf,
        parent_canonical_smiles=pirf,
        parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity="ISWRGOKTTBVCFA",
        inchikey_stereo_layer="UHFFFAOYSA",
        hygiene=evaluate_chemical_hygiene(pirf),
        reactivity=profile_chemical_reactivity(pirf),
    )
    mock_audit = ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="PRIOR_INCONCLUSIVE_UNRESOLVED",
        verdict_rationale="Test rationale",
        reactivity=ident.reactivity,
        coverage=CoverageManifest(sources_searched=["pubchem_bioassay", "bindingdb"], complete=True),
    )
    mock_batch = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        total=1,
        rollup={"total": 1, "prior_inconclusive": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{pirf}",
                display_name="Pirfenidone",
                parent_inchikey=ident.parent_inchikey,
                hygiene_passed=True,
                verdict="PRIOR_INCONCLUSIVE_UNRESOLVED",
                coverage_complete=True,
                direct_evidence_complete=True,
            )
        ],
    )
    mock_interf = InterferenceProfile(
        identity_inchikey=ident.parent_inchikey,
        display_name="Pirfenidone",
        coverage=CoverageManifest(complete=True),
    )

    csv_triage = tmp_path / "hits.csv"
    csv_triage.write_text(f"smiles,id\n{pirf},S1\n", encoding="utf-8")

    csv_sc = tmp_path / "sc.csv"
    with csv_sc.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["smiles", "label"])
        w.writerows([("CCO", 0), ("CCC", 0), ("CCCCCCCCCCC", 1), ("CCCCCCCCCCCC", 1)])

    with (
        patch.object(cli, "audit_compound_target", return_value=mock_audit),
        patch.object(cli, "triage_compound_batch", return_value=mock_batch),
        patch.object(cli, "profile_assay_interference", return_value=mock_interf),
    ):
        r1 = runner.invoke(cli.app, ["audit", "-u", "P15428", "-c", pirf, "--json"])
        assert r1.exit_code == 0 and json.loads(r1.stdout)["verdict"] == "PRIOR_INCONCLUSIVE_UNRESOLVED"

        r2 = runner.invoke(cli.app, ["triage", "-u", "P15428", "-i", str(csv_triage), "--json"])
        assert r2.exit_code == 0 and json.loads(r2.stdout)["total"] == 1

        r3 = runner.invoke(cli.app, ["interference", "-c", pirf, "--json"])
        assert r3.exit_code == 0 and json.loads(r3.stdout)["display_name"] == "Pirfenidone"

    r4 = runner.invoke(cli.app, ["check-shortcut", "-i", str(csv_sc), "--json"])
    assert r4.exit_code == 0 and "shortcut_warning" in json.loads(r4.stdout)

    # swap-plan + score-swap --json
    m_path = tmp_path / "manifest.json"
    with (
        patch.object(sw, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(sw, "triage_compound_batch", return_value=BatchTriageResult(uniprot_id="P15428", total=4, items=[])),
    ):
        r5 = runner.invoke(
            cli.app,
            [
                "swap-plan",
                "-i",
                str(csv_sc),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "-o",
                str(m_path),
                "--skip-pdb-check",
                "--skip-reciprocal-check",
                "--json",
            ],
        )
    assert r5.exit_code == 0
    assert json.loads(r5.stdout)["schema_version"] == "litmus_swap_manifest_v1"

    p_path = tmp_path / "preds.csv"
    p_path.write_text(
        "id,score_intended,score_control\nrow_1,0.1,0.2\nrow_2,0.2,0.3\nrow_3,0.8,0.2\nrow_4,0.9,0.1\n",
        encoding="utf-8",
    )
    # Build valid 4-candidate manifest for score-swap
    m4 = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7"},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": [
            {"id": "row_1", "inchikey": "IK1", "smiles": "CCO", "label": 0},
            {"id": "row_2", "inchikey": "IK2", "smiles": "CCC", "label": 0},
            {"id": "row_3", "inchikey": "IK3", "smiles": "CCCCCCCCCCC", "label": 1},
            {"id": "row_4", "inchikey": "IK4", "smiles": "CCCCCCCCCCCC", "label": 1},
        ],
        "close_analog_pairs": [],
    }
    m4["manifest_sha256"] = sw.compute_manifest_sha256(m4)
    m_path.write_text(json.dumps(m4), encoding="utf-8")
    r6 = runner.invoke(cli.app, ["score-swap", "-m", str(m_path), "-p", str(p_path), "--json"])
    assert r6.exit_code == 0 and json.loads(r6.stdout)["intended_roc_auc"]["estimate"] == 1.0
