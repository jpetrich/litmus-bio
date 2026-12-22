"""Automated round-trip tests for the `litmus` CLI and `litmus-mcp` MCP server."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

from typer.testing import CliRunner

from litmus_bio.audit.models import CoverageManifest, InterferenceProfile, ProvenanceAuditResult
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.cli import app
from litmus_bio.mcp_server import mcp

runner = CliRunner()


def _mock_audit_result() -> ProvenanceAuditResult:
    smi = "Nc1c2ccccc2nc2c1CCCC2"
    ident = ChemicalIdentity(
        query="tacrine",
        query_type="name",
        display_name="Tacrine",
        raw_smiles=smi,
        parent_canonical_smiles=smi,
        parent_inchikey="YLJREFDVOIBQDA-UHFFFAOYSA-N",
        inchikey_connectivity="YLJREFDVOIBQDA",
        inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=1935,
        chembl_id="CHEMBL95",
        hygiene=evaluate_chemical_hygiene(smi),
    )
    cov = CoverageManifest(
        sources_searched=["pubchem_bioassay", "chembl", "rcsb_pdb"],
        pubchem_aids_checked=[894, 2427, 2429],
        chembl_targets_checked=["CHEMBL1293255"],
        pdb_entries_checked=7,
        complete=True,
    )
    return ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="KNOWN_INACTIVE",
        verdict_rationale="7/7 AID 894 Inactive.",
        counts={"inactive_records": 7, "active_records": 0},
        coverage=cov,
    )


def _mock_interference_profile() -> InterferenceProfile:
    return InterferenceProfile(
        identity_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        display_name="Pirfenidone",
        hits=[],
        direct_counter_screen_hits=0,
        suspected_functional_cross_hits=0,
        coverage=CoverageManifest(sources_searched=["pubchem_bioassay_counter_screens"], complete=True),
    )


def test_litmus_cli_audit_json_and_rich_modes() -> None:
    mock_res = _mock_audit_result()
    with patch("litmus_bio.cli.audit_compound_target", return_value=mock_res):
        res_json = runner.invoke(app, ["audit", "--uniprot", "P15428", "--compound", "tacrine", "--json"])
        assert res_json.exit_code == 0, res_json.output
        parsed = json.loads(res_json.output)
        assert parsed["verdict"] == "KNOWN_INACTIVE"
        assert parsed["uniprot_id"] == "P15428"
        assert parsed["coverage"]["complete"] is True

        res_rich = runner.invoke(app, ["audit", "--uniprot", "P15428", "--compound", "tacrine"])
        assert res_rich.exit_code == 0
        assert "KNOWN_INACTIVE" in res_rich.output


def test_litmus_mcp_server_registers_all_four_tools_and_roundtrips() -> None:
    async def _exercise_mcp() -> None:
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert {
            "audit_compound_target",
            "profile_assay_interference",
            "find_tested_analogs",
            "get_target_benchmark",
        }.issubset(names)

        def _extract_text(res: object) -> str:
            if hasattr(res, "content") and res.content:
                return str(res.content[0].text)
            if isinstance(res, list) and res:
                return str(res[0].text)
            return str(res)

        with (
            patch("litmus_bio.mcp_server._audit_compound_target", return_value=_mock_audit_result()),
            patch("litmus_bio.mcp_server._profile_interference", return_value=_mock_interference_profile()),
            patch(
                "litmus_bio.mcp_server._find_tested_analogs",
                return_value=([], CoverageManifest(sources_searched=["chembl"], complete=True)),
            ),
        ):
            r1 = await mcp.call_tool("audit_compound_target", {"uniprot_id": "P15428", "compound": "tacrine"})
            assert "KNOWN_INACTIVE" in _extract_text(r1)

            r2 = await mcp.call_tool("profile_assay_interference", {"compound": "pirfenidone"})
            assert "Pirfenidone" in _extract_text(r2)

            r3 = await mcp.call_tool("find_tested_analogs", {"uniprot_id": "P15428", "compound": "tacrine"})
            assert "P15428" in _extract_text(r3)

            r4 = await mcp.call_tool("get_target_benchmark", {"uniprot_id": "P99999"})
            assert "not_yet_benchmarked" in _extract_text(r4)

    asyncio.run(_exercise_mcp())
