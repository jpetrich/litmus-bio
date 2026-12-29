"""Offline deterministic and live canary tests for pre-cutoff PDB & sequence-homolog leakage."""

from __future__ import annotations

import asyncio
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.benchmark.leakage import (
    MODEL_CUTOFF_PRESETS,
    audit_training_leakage,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.identity import compute_morgan_tanimoto
from litmus_bio.mcp_server import mcp

_SAMPLE_FASTA = (
    ">sp|P15428|PGDH_HUMAN 15-hydroxyprostaglandin dehydrogenase\n"
    "MHVNGKVALVTGAAQGIGRAFAEALLLKGAKVALVDWNLEAGVQCKAALDEQFEPQKTLF\n"
)


def _build_mock_transport(
    *,
    fasta_status: int = 200,
    fasta_body: str = _SAMPLE_FASTA,
    same_search_ids: list[str] | None = None,
    homolog_hits: list[tuple[str, float]] | None = None,
    graphql_entries: dict[str, dict[str, Any]] | None = None,
    timeout_on_sequence_search: bool = False,
) -> httpx.MockTransport:
    same_ids = same_search_ids or []
    hom_list = homolog_hits or []
    gql_map = graphql_entries or {}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(".fasta"):
            return httpx.Response(fasta_status, text=fasta_body)

        if "rcsbsearch/v2/query" in url:
            body = json.loads(request.content.decode("utf-8"))
            body_txt = json.dumps(body)
            if '"service": "sequence"' in body_txt:
                if timeout_on_sequence_search:
                    raise httpx.ReadTimeout("RCSB sequence search timed out", request=request)
                if not hom_list:
                    return httpx.Response(204)
                rset = [
                    {
                        "identifier": ident,
                        "score": 0.9,
                        "services": [
                            {
                                "service_type": "sequence",
                                "nodes": [
                                    {
                                        "node_id": 1,
                                        "match_context": [{"sequence_identity": seq_id}],
                                    }
                                ],
                            }
                        ],
                    }
                    for ident, seq_id in hom_list
                ]
                return httpx.Response(200, json={"total_count": len(rset), "result_set": rset})

            if not same_ids:
                return httpx.Response(204)
            rset_same = [{"identifier": pid, "score": 1.0} for pid in same_ids]
            return httpx.Response(200, json={"total_count": len(rset_same), "result_set": rset_same})

        if "data.rcsb.org/graphql" in url:
            body = json.loads(request.content.decode("utf-8"))
            req_ids = (body.get("variables") or {}).get("ids") or []
            entries = [gql_map[pid] for pid in req_ids if pid in gql_map]
            return httpx.Response(200, json={"data": {"entries": entries}})

        return httpx.Response(404, json={"error": f"Unhandled URL {url}"})

    return httpx.MockTransport(_handler)


def _gql_entry(
    pdb_id: str,
    release_date: str,
    comp_id: str,
    smiles: str,
    *,
    uniprot_acc: str | None = None,
) -> dict[str, Any]:
    poly = []
    if uniprot_acc:
        poly.append(
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "entity_id": "1",
                    "reference_sequence_identifiers": [
                        {"database_name": "UniProt", "database_accession": uniprot_acc}
                    ],
                }
            }
        )
    return {
        "rcsb_id": pdb_id,
        "rcsb_accession_info": {"initial_release_date": f"{release_date}T00:00:00Z"},
        "rcsb_entry_info": {"resolution_combined": [1.95]},
        "polymer_entities": poly,
        "nonpolymer_entities": [
            {
                "nonpolymer_comp": {
                    "chem_comp": {"id": comp_id, "name": comp_id, "type": "NON-POLYMER"},
                    "rcsb_chem_comp_descriptor": {
                        "SMILES_stereo": smiles,
                        "SMILES": smiles,
                        "InChIKey": Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)),
                    },
                }
            }
        ],
    }


def test_mouse_ortholog_88_percent_homolog_leakage_detected_when_human_empty(tmp_path: Path) -> None:
    # Construct mouse co-crystal ligand & close query analog with Morgan r=2 Tanimoto in [0.75, 0.90]
    mouse_lig = "CCc1ccc(-c2nc3c(N)c(C(=O)NCC)sc3cc2-c2ccccc2)cc1"
    query_lig = "CCCc1ccc(-c2nc3c(N)c(C(=O)NCC)sc3cc2-c2ccccc2)cc1"
    expected_sim = compute_morgan_tanimoto(query_lig, mouse_lig)
    assert 0.80 <= expected_sim < 0.95

    transport = _build_mock_transport(
        same_search_ids=[],
        homolog_hits=[("4MOU_1", 0.88)],
        graphql_entries={
            "4MOU": _gql_entry("4MOU", "2020-06-15", "MOU", mouse_lig, uniprot_acc="Q8VCC1"),
        },
    )
    cache = LitmusCache(tmp_path / "leak.db")
    with httpx.Client(transport=transport) as client:
        report = audit_training_leakage(
            "P15428",
            [query_lig],
            model_preset="boltz2",
            client=client,
            cache=cache,
        )

    assert report.coverage.complete is True
    assert report.n_pre_cutoff_same_target_ligands == 0
    assert report.n_pre_cutoff_homolog_ligands == 1
    assert len(report.items) == 1
    item = report.items[0]
    assert item.leakage_class == "HIGH_SIMILARITY_LEAK"
    assert item.nearest_scope == "homolog"
    assert item.nearest_pdb_id == "4MOU"
    assert item.nearest_comp_id == "MOU"
    assert item.nearest_seq_identity == 0.88
    assert item.max_tanimoto == pytest.approx(expected_sim, abs=1e-4)

    # Verify homolog result was persisted under leakage_homolog_pdb_v4 cache namespace
    cached_hom = cache.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none")
    assert cached_hom is not None
    assert len(cached_hom["pre_cutoff_ligands"]) == 1


def test_post_cutoff_pdb_ligands_excluded_and_presets_respected(tmp_path: Path) -> None:
    lig_2022 = "Cc1ccc(=O)n(-c2ccccc2)c1"
    lig_2024 = "COc1ccc2nc(NC(=O)c3ccccc3)sc2c1"

    assert MODEL_CUTOFF_PRESETS == {
        "boltz2": "2023-06-01",
        "af3": "2021-09-30",
        "chai1": "2021-09-30",
        "protenix": "2021-09-30",
    }

    transport = _build_mock_transport(
        same_search_ids=["7PRE", "9PST"],
        homolog_hits=[("9HOM_1", 0.91)],
        graphql_entries={
            "7PRE": _gql_entry("7PRE", "2022-04-10", "PR1", lig_2022, uniprot_acc="P15428"),
            "9PST": _gql_entry("9PST", "2024-08-20", "PS1", lig_2024, uniprot_acc="P15428"),
            "9HOM": _gql_entry("9HOM", "2024-09-01", "PS2", lig_2024, uniprot_acc="Q8VCC1"),
        },
    )
    cache = LitmusCache(tmp_path / "cutoff.db")
    with httpx.Client(transport=transport) as client:
        rep_boltz = audit_training_leakage(
            "P15428",
            [lig_2022, lig_2024],
            model_preset="boltz2",
            client=client,
            cache=cache,
        )
        assert rep_boltz.n_pre_cutoff_same_target_ligands == 1
        assert rep_boltz.n_pre_cutoff_homolog_ligands == 0
        assert rep_boltz.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
        assert rep_boltz.items[1].leakage_class == "NOVEL_SCAFFOLD"

        # Under AF3 cutoff (2021-09-30), 2022-04-10 is ALSO post-cutoff!
        rep_af3 = audit_training_leakage(
            "P15428",
            [lig_2022, lig_2024],
            model_preset="af3",
            client=client,
            cache=cache,
        )
        assert rep_af3.cutoff_date == "2021-09-30"
        assert rep_af3.n_pre_cutoff_same_target_ligands == 0
        assert all(it.leakage_class == "NOVEL_SCAFFOLD" for it in rep_af3.items)


def test_murcko_scaffold_match_and_acyclic_non_collision(tmp_path: Path) -> None:
    ref_core = "c1ccc(-c2nc3ccccc3s2)cc1"
    # Heavily decorated derivative sharing exact 2-phenylbenzothiazole Bemis-Murcko scaffold
    decorated_query = "CCCC(=O)OCCOc1ccc(-c2nc3cc(S(=O)(=O)N(CC)CC)c(OC)cc3s2)c(F)c1"
    assert compute_morgan_tanimoto(decorated_query, ref_core) < 0.40

    transport = _build_mock_transport(
        same_search_ids=["6BZT", "6ALK"],
        homolog_hits=[],
        graphql_entries={
            "6BZT": _gql_entry("6BZT", "2019-03-01", "BZT", ref_core, uniprot_acc="P15428"),
            "6ALK": _gql_entry("6ALK", "2019-03-01", "ALK", "CCCCCCCCO", uniprot_acc="P15428"),
        },
    )
    cache = LitmusCache(tmp_path / "scaf.db")
    with httpx.Client(transport=transport) as client:
        rep = audit_training_leakage(
            "P15428",
            [decorated_query, "CCCCCN(C)C", "CCCCN(C)C"],
            include_homologs=False,
            client=client,
            cache=cache,
        )

    assert rep.items[0].murcko_scaffold_match is True
    assert rep.items[0].leakage_class == "HIGH_SIMILARITY_LEAK"
    # Acyclic >=8 heavy-atom query must NOT collide on empty Bemis-Murcko scaffold with acyclic reference
    assert rep.items[1].murcko_scaffold_match is False
    assert rep.items[1].leakage_class == "NOVEL_SCAFFOLD"
    # Non-exact <8 heavy-atom query is explicitly out-of-domain rather than NOVEL_SCAFFOLD
    assert rep.items[2].murcko_scaffold_match is False
    assert rep.items[2].leakage_class == "OUT_OF_DOMAIN_SMALL_MOLECULE"


def test_homolog_cap_and_timeout_fail_closed_without_caching_empty(tmp_path: Path) -> None:
    # 1. RCSB sequence search timeout -> complete=False, NOT cached!
    timeout_transport = _build_mock_transport(
        same_search_ids=[],
        timeout_on_sequence_search=True,
    )
    cache_to = LitmusCache(tmp_path / "timeout.db")
    with httpx.Client(transport=timeout_transport) as client:
        rep_to = audit_training_leakage("P15428", ["Cc1ccc(=O)n(-c2ccccc2)c1"], client=client, cache=cache_to)
    assert rep_to.coverage.complete is False
    assert any(f.source == "rcsb_sequence_search" for f in rep_to.coverage.failed_queries)
    assert cache_to.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none") is None

    # 2. UniProt FASTA HTTP 503 -> complete=False, NOT cached!
    bad_fasta_transport = _build_mock_transport(fasta_status=503, fasta_body="<html>Unavailable</html>")
    cache_fa = LitmusCache(tmp_path / "fasta_err.db")
    with httpx.Client(transport=bad_fasta_transport) as client:
        rep_fa = audit_training_leakage("P15428", ["Cc1ccc(=O)n(-c2ccccc2)c1"], client=client, cache=cache_fa)
    assert rep_fa.coverage.complete is False
    assert any(f.source == "uniprot_fasta" for f in rep_fa.coverage.failed_queries)
    assert cache_fa.get_json("uniprot_fasta_v2", "P15428") is None

    # 3. max_homolog_entries cap overflow -> omitted_by_cap populated, complete=False, NOT cached!
    hom_hits = [("1HMA_1", 0.95), ("1HMB_1", 0.90), ("1HMC_1", 0.85), ("1HMD_1", 0.80)]
    gql = {
        pid.split("_")[0]: _gql_entry(
            pid.split("_")[0],
            "2020-01-10",
            f"L{idx}",
            "Cc1ccc(=O)n(-c2ccccc2)c1",
            uniprot_acc="Q8VCC1",
        )
        for idx, (pid, _) in enumerate(hom_hits)
    }
    cap_transport = _build_mock_transport(same_search_ids=[], homolog_hits=hom_hits, graphql_entries=gql)
    cache_cap = LitmusCache(tmp_path / "cap.db")
    with httpx.Client(transport=cap_transport) as client:
        rep_cap = audit_training_leakage(
            "P15428",
            ["Cc1ccc(=O)n(-c2ccccc2)c1"],
            max_homolog_entries=2,
            client=client,
            cache=cache_cap,
        )
    assert rep_cap.coverage.omitted_by_cap == 2
    assert rep_cap.coverage.pagination_caps_hit == ["homolog_pdb_entries:2_of_4"]
    assert rep_cap.coverage.complete is False
    assert cache_cap.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:2:none") is None


def test_scored_csv_stratified_roc_auc_multi_format_cli_and_mcp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaked_pos_1 = "Cc1ccc(=O)n(-c2ccccc2)c1"
    leaked_pos_2 = "CCc1ccc(=O)n(-c2ccccc2)c1"
    leaked_neg_1 = "Cc1ccc(=O)n(-c2ccc(F)cc2)c1"
    leaked_neg_2 = "Cc1ccc(=O)n(-c2ccc(Cl)cc2)c1"

    novel_pos_1 = "O=C(Nc1nncs1)C1CCCCC1"
    novel_pos_2 = "O=C(Nc1nncs1)C1CCCC1"
    novel_neg_1 = "CN1CCN(C(=O)C2CCOCC2)CC1"
    novel_neg_2 = "CN1CCN(C(=O)C2CCCOC2)CC1"

    scored_csv = tmp_path / "scored_bench.csv"
    with scored_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["smiles", "label", "prob"])
        # Leaked subset: model memorizes perfectly (ROC-AUC = 1.0)
        writer.writerow([leaked_pos_1, 1, 0.96])
        writer.writerow([leaked_pos_2, 1, 0.91])
        writer.writerow([leaked_neg_1, 0, 0.14])
        writer.writerow([leaked_neg_2, 0, 0.19])
        # Novel scaffold subset: model collapses to chance (ROC-AUC = 0.5)
        writer.writerow([novel_pos_1, 1, 0.60])
        writer.writerow([novel_pos_2, 1, 0.30])
        writer.writerow([novel_neg_1, 0, 0.70])
        writer.writerow([novel_neg_2, 0, 0.20])

    mock_same = {
        "uniprot_id": "P15428",
        "cutoff_date": "2021-09-30",
        "total_pdb_entries": 1,
        "pre_cutoff_ligands": [
            {
                "pdb_id": "5PIR",
                "comp_id": "PIR",
                "smiles": leaked_pos_1,
                "release_date": "2018-05-01",
            }
        ],
        "post_cutoff_ligands": [],
        "errors": [],
    }

    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    runner = CliRunner()
    with patch("litmus_bio.benchmark.leakage.fetch_pre_cutoff_pdb_ligands", return_value=mock_same):
        res = runner.invoke(
            cli.app,
            [
                "check-leakage",
                "--uniprot",
                "P15428",
                "--input",
                str(scored_csv),
                "--score-col",
                "prob",
                "--label-col",
                "label",
                "--cutoff-date",
                "2021-09-30",
                "--no-homologs",
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.stdout)
        strat = parsed["stratified_roc_auc"]
        assert strat is not None
        assert strat["leaked_or_similar"]["count"] == 4
        assert strat["leaked_or_similar"]["roc_auc"]["estimate"] == 1.0
        assert strat["novel_scaffold"]["count"] == 4
        assert strat["novel_scaffold"]["roc_auc"]["estimate"] == 0.5
        assert strat["delta_leaked_minus_novel_auc"] == 0.5

        # Test .sdf and .smi inputs through CLI
        sdf_in = tmp_path / "hits.sdf"
        m3d = Chem.AddHs(Chem.MolFromSmiles(leaked_pos_1))
        AllChem.EmbedMolecule(m3d, randomSeed=42)
        w = Chem.SDWriter(str(sdf_in))
        w.write(m3d)
        w.close()
        res_sdf = runner.invoke(
            cli.app,
            ["check-leakage", "-u", "P15428", "-i", str(sdf_in), "--no-homologs", "--json"],
        )
        assert res_sdf.exit_code == 0
        assert json.loads(res_sdf.stdout)["counts_by_class"]["EXACT_PRE_CUTOFF_PDB_MATCH"] == 1

        smi_in = tmp_path / "hits.smi"
        smi_in.write_text(f"{novel_pos_1} hit_1\nC[C@H](O)c1ccccc1 |r| rel_hit\n", encoding="utf-8")
        res_smi = runner.invoke(
            cli.app,
            ["check-leakage", "-u", "P15428", "-i", str(smi_in), "--no-homologs", "--json"],
        )
        assert res_smi.exit_code == 0
        assert len(json.loads(res_smi.stdout)["items"]) == 2

        # Multi-API mixture quarantined fail-closed
        with pytest.raises(ValueError, match="Multi-API mixture quarantined"):
            audit_training_leakage(
                "P15428",
                [f"{leaked_pos_1}.{novel_pos_1}"],
                include_homologs=False,
            )

        # Test MCP tool registration & roundtrip
        async def _exercise_mcp() -> None:
            tools = await mcp.list_tools()
            assert "check_training_leakage" in {t.name for t in tools}
            mcp_res = await mcp.call_tool(
                "check_training_leakage",
                {
                    "uniprot_id": "P15428",
                    "smiles_list": [leaked_pos_1, novel_pos_1],
                    "cutoff_date": "2021-09-30",
                    "include_homologs": False,
                },
            )
            payload = mcp_res.structured_content or json.loads(mcp_res.content[0].text)
            assert payload["counts_by_class"]["EXACT_PRE_CUTOFF_PDB_MATCH"] == 1
            assert payload["counts_by_class"]["NOVEL_SCAFFOLD"] == 1

        asyncio.run(_exercise_mcp())


def test_stereo_strict_tiers_and_offline_provider_and_missing_graphql_fail_closed(
    tmp_path: Path,
) -> None:
    r_ref = "C[C@@H](O)c1ccc(-c2ccccc2)cc1"
    r_salt = "C[C@@H](O)c1ccc(-c2ccccc2)cc1.Cl"
    s_opp = "C[C@H](O)c1ccc(-c2ccccc2)cc1"
    cx_and = "C[C@@H](O)c1ccc(-c2ccccc2)cc1 |&1:1|"
    cx_rel = "C[C@@H](O)c1ccc(-c2ccccc2)cc1 |r|"
    rs_mix = f"{r_ref}.{s_opp}"

    transport = _build_mock_transport(
        same_search_ids=["3ABS"],
        homolog_hits=[],
        graphql_entries={
            "3ABS": _gql_entry("3ABS", "2020-01-15", "ABS", r_ref, uniprot_acc="P15428"),
        },
    )
    cache = LitmusCache(tmp_path / "stereo.db")
    with httpx.Client(transport=transport) as client:
        rep = audit_training_leakage(
            "P15428",
            [r_ref, r_salt, s_opp, cx_and, cx_rel, rs_mix],
            include_homologs=False,
            client=client,
            cache=cache,
        )

    assert rep.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[1].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    # Opposite enantiomer, CXSMILES enhanced/relative stereo, and R.S mixture must NOT collapse onto EXACT
    for non_exact_item in rep.items[2:]:
        assert non_exact_item.leakage_class == "HIGH_SIMILARITY_LEAK"

    # Missing GraphQL entry ID in homolog response -> complete=False, NOT cached!
    missing_gql_transport = _build_mock_transport(
        same_search_ids=[],
        homolog_hits=[("4MOU_1", 0.88), ("4OMT_1", 0.85)],
        graphql_entries={
            "4MOU": _gql_entry("4MOU", "2020-01-15", "ABS", r_ref, uniprot_acc="Q8VCC1"),
            # 4OMT intentionally omitted from GraphQL entries payload
        },
    )
    cache_miss = LitmusCache(tmp_path / "missing_gql.db")
    with httpx.Client(transport=missing_gql_transport) as client:
        rep_miss = audit_training_leakage("P15428", [r_ref], client=client, cache=cache_miss)
    assert rep_miss.coverage.complete is False
    assert any("missing_graphql_entries" in f.error for f in rep_miss.coverage.failed_queries)
    assert cache_miss.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none") is None

    # Offline DataProvider (uses_network=False) fails closed on cache miss without opening HTTP connections
    class _OfflineProvider:
        name = "offline_local"
        uses_network = False

        def is_available(self) -> bool:
            return True

    empty_cache = LitmusCache(tmp_path / "offline_empty.db")
    with patch("litmus_bio.benchmark.leakage.get_data_provider", return_value=_OfflineProvider()):
        rep_off = audit_training_leakage("P15428", [r_ref], cache=empty_cache)
    assert rep_off.coverage.complete is False
    assert len(rep_off.coverage.failed_queries) == 2
    assert all(f.source == "offline_local" for f in rep_off.coverage.failed_queries)


def test_trivial_phenyl_murcko_does_not_escalate_and_unknown_seq_identity(tmp_path: Path) -> None:
    # Both share trivial single-ring scaffold `c1ccccc1` at low Tanimoto (~0.14)
    phenyl_ref = "NC(=O)c1ccccc1OC"
    phenyl_novel_query = "CC(C)c1ccccc1CCNC(C)C"
    phenyl_mod_query = "NC(=O)c1ccccc1OCC"
    assert compute_morgan_tanimoto(phenyl_novel_query, phenyl_ref) < 0.40
    assert 0.40 <= compute_morgan_tanimoto(phenyl_mod_query, phenyl_ref) < 0.70

    def _fake_same_fetcher(uid: str, *, cutoff_date: str, cache: LitmusCache) -> dict[str, Any]:
        return {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [
                {
                    "pdb_id": "1PHE",
                    "comp_id": "PHE",
                    "smiles": phenyl_ref,
                    "release_date": "2019-01-01",
                }
            ],
            "post_cutoff_ligands": [],
            "errors": [],
        }

    rep = audit_training_leakage(
        "P15428",
        [phenyl_novel_query, phenyl_mod_query],
        include_homologs=False,
        cache=LitmusCache(tmp_path / "phenyl.db"),
        same_target_fetcher=_fake_same_fetcher,
    )
    assert rep.items[0].murcko_scaffold_match is True
    assert rep.items[0].leakage_class == "NOVEL_SCAFFOLD"
    assert rep.items[1].murcko_scaffold_match is True
    assert rep.items[1].leakage_class == "MODERATE_ANALOG"

    # When RCSB sequence search returns hits without per-hit match_context.sequence_identity, keep None
    def _no_sid_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith(".fasta"):
            return httpx.Response(200, text=_SAMPLE_FASTA)
        if "rcsbsearch/v2/query" in url:
            body_txt = request.content.decode("utf-8")
            if '"service": "sequence"' in body_txt or '"service":"sequence"' in body_txt:
                return httpx.Response(
                    200,
                    json={"total_count": 1, "result_set": [{"identifier": "5UNK_1", "score": 0.8}]},
                )
            return httpx.Response(204)
        if "data.rcsb.org/graphql" in url:
            return httpx.Response(
                200,
                json={"data": {"entries": [_gql_entry("5UNK", "2020-02-02", "UNK", phenyl_ref, uniprot_acc="Q8VCC1")]}},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_no_sid_handler)) as client:
        rep_unk = audit_training_leakage(
            "P15428",
            [phenyl_ref],
            client=client,
            cache=LitmusCache(tmp_path / "unk_sid.db"),
        )
    assert rep_unk.items[0].nearest_scope == "homolog"
    assert rep_unk.items[0].nearest_seq_identity is None


@pytest.mark.live
def test_live_canary_p15428_15pgdh_pre_2023_sw033291_analog_leakage(tmp_path: Path) -> None:
    """Live canary against UniProt + RCSB PDB for 15-PGDH (P15428) pre-2023 SW033291 analogs."""
    # SW209415 (8CVN co-crystal thienopyrimidine SW033291 analog released 2023-03-01) + SW033291
    sw209415 = "CCCCS(=O)c1sc2nc(-c3nccs3)cc(-c3cnc(C)n3C)c2c1N"
    sw033291 = "CCCCS(=O)c1sc2nc(-c3nccs3)cc(-c3ccccc3)c2c1N"
    novel_control = "O=C(Nc1nncs1)C1CCCCC1"

    cache = LitmusCache(tmp_path / "live_leakage.db")
    report = audit_training_leakage(
        "P15428",
        [sw209415, sw033291, novel_control],
        model_preset="boltz2",
        include_homologs=True,
        cache=cache,
    )
    assert report.coverage.complete is True
    assert report.coverage.failed_queries == []
    assert report.n_pre_cutoff_same_target_ligands >= 2
    assert report.items[0].leakage_class in ("EXACT_PRE_CUTOFF_PDB_MATCH", "HIGH_SIMILARITY_LEAK")
    assert report.items[0].murcko_scaffold_match is True
    assert report.items[0].nearest_pdb_id == "8CVN"
    assert report.items[1].leakage_class in ("MODERATE_ANALOG", "HIGH_SIMILARITY_LEAK")
    assert report.items[1].max_tanimoto >= 0.40
    assert report.items[2].leakage_class == "NOVEL_SCAFFOLD"


def test_same_target_partial_metadata_unsolicited_and_cutoff_scoping(tmp_path: Path) -> None:
    from rdkit import Chem

    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark.baselines import fetch_pre_cutoff_pdb_ligands

    rows = [
        {"smiles": smi, "label": i < 2, "model_score": 1.0 - i / 4.0}
        for i, smi in enumerate(
            ["CCOc1ccccc1", "COc1ccccc1", "CCN1CCCCC1", "CCN1CCC(C)CC1"]
        )
    ]
    sample_smi = rows[0]["smiles"]
    sample_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(sample_smi)).upper()

    def _entry(pdb_id: str, mode: str, date_val: str | None = "2019-02-28T00:00:00Z") -> dict[str, Any]:
        if mode == "date":
            date_val = None
        if mode == "invalid_date":
            date_val = "2019-99-99T00:00:00Z"
        entities: list[dict[str, Any]] = []
        if mode != "empty":
            for i, row in enumerate(rows):
                comp: dict[str, Any] = {
                    "chem_comp": {"id": f"GS{i}"},
                    "rcsb_chem_comp_descriptor": {
                        "SMILES_stereo": row["smiles"],
                        "InChIKey": Chem.MolToInchiKey(Chem.MolFromSmiles(row["smiles"])).lower(),
                    },
                }
                if mode == "descriptor":
                    comp.pop("rcsb_chem_comp_descriptor")
                elif mode == "missing_smiles_keep_ik":
                    comp["rcsb_chem_comp_descriptor"].pop("SMILES_stereo")
                elif mode == "invalid_smiles":
                    comp["rcsb_chem_comp_descriptor"]["SMILES_stereo"] = "C1CC"
                entities.append({"nonpolymer_comp": comp})
        return {
            "rcsb_id": pdb_id,
            "rcsb_accession_info": {"initial_release_date": date_val},
            "nonpolymer_entities": entities,
        }

    def _run(cache: LitmusCache, mode: str, cutoff: str = "2023-06-01", date_val: str | None = "2019-02-28T00:00:00Z"):
        def _reply(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if "variables" not in body:
                return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1ABC"}]})
            assert body["variables"]["ids"] == ["1ABC"]
            if mode == "extra":
                entries = [_entry("1ABC", "empty"), _entry("9XYZ", "ok")]
            else:
                entries = [_entry("1ABC", mode, date_val=date_val)]
            return httpx.Response(200, json={"data": {"entries": entries}})

        with httpx.Client(transport=httpx.MockTransport(_reply)) as client:
            return audit_training_leakage(
                "P15428",
                rows,
                cutoff_date=cutoff,
                cache=cache,
                client=client,
                include_homologs=False,
                n_boot=10,
            )

    for fault in ("date", "invalid_date", "descriptor", "missing_smiles_keep_ik", "invalid_smiles"):
        c_part = LitmusCache(tmp_path / f"{fault}.db")
        first = _run(c_part, fault)
        assert first.coverage.complete is False
        assert first.stratified_roc_auc is not None
        assert first.stratified_roc_auc["novel_scaffold"] is None
        if fault in ("missing_smiles_keep_ik", "invalid_smiles"):
            # Deposited 27-char InChIKey still catches exact pre-cutoff matches even when SMILES is missing/invalid
            assert all(it.leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH" for it in first.items)
        else:
            assert all(it.leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE" for it in first.items)
        assert c_part.get_json("rcsb_cocrystals_v6", "P15428:all") is None
        assert c_part.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None

        retry = _run(c_part, "ok")
        assert retry.coverage.complete is True
        assert all(it.leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH" for it in retry.items)

    # Empty nonpolymer_entities with missing date emits missing_initial_release_date error
    def _empty_no_date(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1EMP"}]})
        return httpx.Response(200, json={"data": {"entries": [_entry("1EMP", "empty", date_val=None)]}})

    c_emp = LitmusCache(tmp_path / "empty_nodate.db")
    with httpx.Client(transport=httpx.MockTransport(_empty_no_date)) as client:
        ligs_emp, _, errs_emp = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=client, cache=c_emp)
    assert ligs_emp == []
    assert any(e.error == "missing_initial_release_date" for e in errs_emp)
    assert c_emp.get_json("rcsb_cocrystals_v6", "P15428:all") is None

    # Missing SMILES preserves deposited uppercase InChIKey and unresolved_reason
    def _missing_smi_ik(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "7FXZ"}]})
        return httpx.Response(
            200,
            json={
                "data": {
                    "entries": [
                        {
                            "rcsb_id": "7FXZ",
                            "rcsb_accession_info": {"initial_release_date": "2023-06-14T00:00:00Z"},
                            "nonpolymer_entities": [
                                {
                                    "nonpolymer_comp": {
                                        "chem_comp": {"id": "UO3", "name": "test"},
                                        "rcsb_chem_comp_descriptor": {"InChIKey": sample_ik.lower()},
                                    }
                                }
                            ],
                        }
                    ]
                }
            },
        )

    c_ik = LitmusCache(tmp_path / "ik_scope.db")
    with httpx.Client(transport=httpx.MockTransport(_missing_smi_ik)) as client:
        ligs_ik, _, errs_ik = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=client, cache=c_ik)
        assert not errs_ik
        assert len(ligs_ik) == 1
        assert ligs_ik[0]["smiles"] is None
        assert ligs_ik[0]["inchikey"] == sample_ik
        assert ligs_ik[0]["release_date"] == "2023-06-14"
        assert ligs_ik[0]["unresolved_reason"] == "missing_smiles"
        assert c_ik.get_json("rcsb_cocrystals_v6", "P15428:all") is None

        # Post-cutoff (2023-06-14 >= 2023-06-01): out-of-scope, no error
        pre_2023 = fetch_pre_cutoff_pdb_ligands("P15428", cutoff_date="2023-06-01", cache=c_ik, client=client)
        assert pre_2023["errors"] == []
        assert pre_2023["unresolved_pre_cutoff_ligands"] == []

        # Pre-cutoff (2023-06-14 < 2024-01-01): in-scope, fails closed preserving inchikey
        pre_2024 = fetch_pre_cutoff_pdb_ligands("P15428", cutoff_date="2024-01-01", cache=c_ik, client=client)
        assert any(e["error"] == "missing_smiles" for e in pre_2024["errors"])
        assert pre_2024["unresolved_pre_cutoff_ligands"][0]["inchikey"] == sample_ik
        assert c_ik.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2024-01-01") is None

    # Unsolicited GraphQL entry must be rejected and never vote
    rep_extra = _run(LitmusCache(tmp_path / "extra.db"), "extra")
    assert rep_extra.coverage.complete is False
    assert any(f.error == "unsolicited_graphql_entry" for f in rep_extra.coverage.failed_queries)
    assert all(it.nearest_pdb_id != "9XYZ" for it in rep_extra.items)

    # same_target_fetcher errors propagate to incomplete coverage with no NOVEL_SCAFFOLD claims
    rep_err = audit_training_leakage(
        "P15428",
        rows,
        include_homologs=False,
        cache=LitmusCache(tmp_path / "fetcher_err.db"),
        same_target_fetcher=lambda uid, cutoff_date, cache: {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [],
            "post_cutoff_ligands": [],
            "errors": [{"source": "rcsb_graphql", "endpoint": f"{uid}:1ABC", "error": "missing_smiles"}],
        },
        n_boot=10,
    )
    assert rep_err.coverage.complete is False
    assert rep_err.stratified_roc_auc is not None
    assert rep_err.stratified_roc_auc["novel_scaffold"] is None
    assert all(it.leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE" for it in rep_err.items)

    # Provenance callers tolerate smiles=None and invalid SMILES, matching exact deposited InChIKey
    from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
    from litmus_bio.chem.identity import ChemicalIdentity

    ident = ChemicalIdentity(
        query=sample_smi,
        query_type="smiles",
        display_name=sample_smi,
        raw_smiles=sample_smi,
        parent_canonical_smiles=sample_smi,
        parent_inchikey=sample_ik,
        inchikey_connectivity=sample_ik[:14],
        inchikey_stereo_layer=sample_ik.split("-")[1],
        hygiene=evaluate_chemical_hygiene(sample_smi),
    )
    cache_prov = LitmusCache(tmp_path / "prov_null_smi.db")
    cache_prov.set_json(
        "target_meta_v7",
        "P15428:homo sapiens",
        {
            "target_name": "Test Target",
            "gene_symbol": "TST",
            "chembl_targets": [],
            "dynamic_pubchem_aids": [],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )
    cache_prov.set_json(
        "bindingdb_uniprot_v3",
        "bdb:P15428:10000000",
        {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
    )
    unresolved_pdb_rows = [
        {
            "pdb_id": "7FXZ",
            "ccd_id": "UO3",
            "name": "test",
            "smiles": None,
            "inchikey": sample_ik,
            "resolution": 2.0,
            "release_date": "2023-06-14",
            "unresolved_reason": "missing_smiles",
        },
        {
            "pdb_id": "7BAD",
            "ccd_id": "BAD",
            "name": "bad",
            "smiles": "C1CC",
            "inchikey": None,
            "resolution": 2.1,
            "release_date": "2022-01-01",
            "unresolved_reason": "invalid_smiles",
        },
    ]
    with (
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=(unresolved_pdb_rows, 2, [])),
        patch.object(
            prov,
            "verify_pdb_chain_contact",
            return_value=("DIRECT_CHAIN_CONTACT", 2.9, ["A"], True, None, None),
        ),
    ):
        analogs, _ = prov.find_tested_analogs("P15428", ident, cache=cache_prov)
        assert analogs == []
        res_audit = prov.audit_compound_target(
            "P15428",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            cache=cache_prov,
        )
        hits = [h for h in res_audit.pdb_cocrystals if h.pdb_id == "7FXZ"]
        assert len(hits) == 1
        assert hits[0].ligand_smiles is None
        assert hits[0].ligand_inchikey == sample_ik
        assert hits[0].relationship == "EXACT_STEREO"


@pytest.mark.parametrize(
    ("mode", "fasta_text"),
    [
        ("correct", ">sp|P15428|REQUESTED\n" + "MGFGL" * 20),
        ("wrong_target", ">sp|Q13526|OTHER\n" + "AFQSL" * 20),
        ("two_records", ">sp|P15428|REQUESTED\n" + "MGFGL" * 20 + "\n>sp|Q13526|OTHER\n" + "AFQSL" * 20),
    ],
)
def test_uniprot_fasta_requires_single_matching_accession(
    tmp_path: Path,
    mode: str,
    fasta_text: str,
) -> None:
    seqs: list[str] = []

    def _reply(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            assert req.url.path.endswith("/P15428.fasta")
            return httpx.Response(200, text=fasta_text)
        body = json.loads(req.content)
        if "variables" in body:
            return httpx.Response(200, json={"data": {"entries": []}})
        if body["return_type"] == "entry":
            return httpx.Response(204)
        seqs.append(body["query"]["nodes"][0]["parameters"]["value"])
        return httpx.Response(204)

    cache = LitmusCache(tmp_path / f"fa_{mode}.db")
    with httpx.Client(transport=httpx.MockTransport(_reply)) as client:
        rep = audit_training_leakage(
            "P15428",
            ["CCOc1ccccc1"],
            cache=cache,
            include_homologs=True,
            client=client,
        )
    if mode == "correct":
        assert len(seqs) == 1
        assert rep.coverage.complete is True
        assert cache.get_json("uniprot_fasta_v2", "P15428") is not None
    else:
        assert not seqs
        assert rep.coverage.complete is False
        assert cache.get_json("uniprot_fasta_v2", "P15428") is None


def test_http_404_json_fault_vs_html_and_pubchem_fault_helper() -> None:
    from litmus_bio.config import (
        http_get_json_resilient,
        http_post_form_json_resilient,
        http_post_json_resilient,
        is_pubchem_not_found_fault,
    )

    calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        path = req.url.path
        if path.endswith("/notfound_fault"):
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No records"}},
            )
        if path.endswith("/badreq_fault"):
            return httpx.Response(
                404,
                json={"Fault": {"Code": "PUGREST.BadRequest", "Message": "Bad"}},
            )
        if path.endswith("/empty_json"):
            return httpx.Response(404, json={})
        return httpx.Response(404, text="<html>404 Gateway</html>")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        for fn, args in (
            (http_get_json_resilient, ("https://example.test/notfound_fault",)),
            (http_post_json_resilient, ("https://example.test/notfound_fault", {"a": 1})),
            (http_post_form_json_resilient, ("https://example.test/notfound_fault", {"cid": "1"})),
        ):
            before = calls
            res = fn(client, *args, retries=3, base_backoff=0.01)
            assert calls == before + 1
            assert res.ok is False and res.status_code == 404
            assert is_pubchem_not_found_fault(res) is True

        for path in ("/badreq_fault", "/empty_json", "/html_404"):
            before = calls
            res_get = http_get_json_resilient(client, f"https://example.test{path}", retries=3, base_backoff=0.01)
            assert calls == before + 1
            assert res_get.ok is False and res_get.status_code == 404
            assert is_pubchem_not_found_fault(res_get) is False
            if path == "/html_404":
                assert res_get.data is None
                assert res_get.error == "HTTP 404 non-JSON response"

        before = calls
        res_form_html = http_post_form_json_resilient(
            client, "https://example.test/html_404", {"cid": "1"}, retries=3, base_backoff=0.01
        )
        assert calls == before + 1
        assert res_form_html.data is None
        assert is_pubchem_not_found_fault(res_form_html) is False


def test_shared_date_float_and_potency_validators() -> None:
    import numpy as np

    from litmus_bio.config import (
        convert_potency_to_um,
        validate_finite_float,
        validate_iso_date,
    )

    assert validate_iso_date("2023-06-01") == "2023-06-01"
    assert validate_iso_date("2024-02-29") == "2024-02-29"
    for bad_date in (
        "2023-2-1",
        "2023-02-29",
        "2023-02-30",
        "0000-01-01",
        "01/06/2023",
        "2023-06-01T00:00:00",
        " 2023-06-01",
        "2023-06-01\n",
        "\u0662\u0660\u0662\u0663-\u0660\u0666-\u0660\u0661",
        None,
        True,
        20230601,
    ):
        with pytest.raises(ValueError):
            validate_iso_date(bad_date, field_name="cutoff_date")

    assert validate_finite_float(0.5, min_value=0.0, max_value=1.0) == 0.5
    assert validate_finite_float("0.7", min_value=0.0, inclusive_min=False) == 0.7
    with pytest.raises(ValueError):
        validate_finite_float(0.0, min_value=0.0, inclusive_min=False)
    with pytest.raises(ValueError):
        validate_finite_float(1.0, max_value=1.0, inclusive_max=False)
    for bad_num in (True, False, np.bool_(True), None, float("nan"), float("inf"), float("-inf"), 10**400, "abc"):
        with pytest.raises(ValueError):
            validate_finite_float(bad_num, field_name="threshold")

    assert convert_potency_to_um(1.0, "fM") == pytest.approx(1e-9, rel=1e-12)
    assert convert_potency_to_um(0.5, "pM") == pytest.approx(5e-7, rel=1e-12)
    assert convert_potency_to_um(10.0, " nM ") == pytest.approx(0.01, rel=1e-12)
    assert convert_potency_to_um(2.5, "uM") == 2.5
    assert convert_potency_to_um(2.5, "\u00b5M") == 2.5
    assert convert_potency_to_um(2.5, "\u03bcM") == 2.5
    assert convert_potency_to_um(1.5, "mM") == 1500.0
    assert convert_potency_to_um(0.001, "M") == 1000.0
    assert convert_potency_to_um(1.0, "m") is None  # lowercase 'm' must never parse as Molar
    assert convert_potency_to_um(None, "", pchembl_value=7.0) == pytest.approx(0.1, rel=1e-12)
    assert convert_potency_to_um(True, "nM") is None
    assert convert_potency_to_um(0.0, "nM") is None
    assert convert_potency_to_um(-5.0, "nM") is None
    assert convert_potency_to_um(float("nan"), "nM") is None
    assert convert_potency_to_um(1e308, "M") is None
    assert convert_potency_to_um(50.0, "%") is None


def test_cache_corruption_eviction_atomic_write_and_pdb_contact_validation(tmp_path: Path) -> None:
    import gzip
    import os
    import sqlite3

    from litmus_bio.audit.pdb_contacts import _parse_cached_contact_record, verify_pdb_chain_contact
    from litmus_bio.cache import atomic_write_bytes, read_gzip_json_safe

    # 1. Corrupt SQLite JSON row is evicted cleanly on get_json
    db_path = tmp_path / "corrupt.db"
    cache = LitmusCache(db_path)
    cache.set_json("ns", "k1", {"ok": 1})
    with sqlite3.connect(db_path) as con:
        con.execute(
            "UPDATE kv_cache SET payload_json = ? WHERE namespace = ? AND cache_key = ?",
            ("{truncated", "ns", "k1"),
        )
        con.commit()
    assert cache.get_json("ns", "k1") is None
    with sqlite3.connect(db_path) as con:
        row = con.execute(
            "SELECT payload_json FROM kv_cache WHERE namespace = ? AND cache_key = ?",
            ("ns", "k1"),
        ).fetchone()
    assert row is None

    # 2. atomic_write_bytes replaces atomically and leaves original intact on os.replace failure
    target = tmp_path / "sub" / "data.bin"
    atomic_write_bytes(target, b"original")
    assert target.read_bytes() == b"original"
    with patch.object(os, "replace", side_effect=OSError("disk full")), pytest.raises(OSError):
        atomic_write_bytes(target, b"corrupt_new")
    assert target.read_bytes() == b"original"
    assert list(target.parent.glob("*.tmp")) == []

    # 3. read_gzip_json_safe reads valid JSON, evicts corrupt when requested, preserves when unlink_on_error=False
    good_gz = tmp_path / "good.json.gz"
    atomic_write_bytes(good_gz, gzip.compress(b'{"a": 1}'))
    assert read_gzip_json_safe(good_gz) == {"a": 1}

    bad_gz = tmp_path / "bad.json.gz"
    bad_gz.write_bytes(b"not-a-gzip")
    assert read_gzip_json_safe(bad_gz, unlink_on_error=False) is None
    assert bad_gz.exists()
    assert read_gzip_json_safe(bad_gz, unlink_on_error=True) is None
    assert not bad_gz.exists()

    # 4. pdb_contacts cache schema validation rejects bool / NaN / negative / malformed records
    assert _parse_cached_contact_record({"min_heavy_atom_dist_angstrom": 3.2, "chain_min_dists": {"A": 3.2}}) == (
        3.2,
        {"A": 3.2},
    )
    for bad_rec in (
        "not-a-dict",
        {"min_heavy_atom_dist_angstrom": True, "chain_min_dists": {"A": 3.0}},
        {"min_heavy_atom_dist_angstrom": -1.0, "chain_min_dists": {"A": 3.0}},
        {"min_heavy_atom_dist_angstrom": 3.0, "chain_min_dists": "bad"},
        {"min_heavy_atom_dist_angstrom": 3.0, "chain_min_dists": {"A": False}},
    ):
        assert _parse_cached_contact_record(bad_rec) is None

    c_pdb = LitmusCache(tmp_path / "pdb_contact.db")
    c_pdb.set_json("pdb_chain_contact_v3", "1ABC:LIG:P15428", {"min_heavy_atom_dist_angstrom": True, "chain_min_dists": {}})
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        cls, dist, _, elig, _, err = verify_pdb_chain_contact(
            "1ABC", "LIG", "P15428", client=client, cache=c_pdb, coord_cache_dir=tmp_path / "coords"
        )
    assert cls == "UNRESOLVED_CHAIN_CONTACT" and dist is None and elig is False and err is not None


def test_small_molecule_and_cofactor_exact_matching_and_ood_roc_auc_exclusion(tmp_path: Path) -> None:
    pyz = "c1cn[nH]c1"  # 5 heavy atoms
    cxl = "O=C1CCCCC1"  # 7 heavy atoms
    small_unmatched_1 = "CCN(C)C"  # 5 heavy atoms, not in PDB
    small_unmatched_2 = "CC(C)O"  # 4 heavy atoms, not in PDB
    edo = "OCCO"  # common non-drug CCD EDO (4 HA)
    novel_8ha_1 = "O=C(Nc1nncs1)C1CCCCC1"
    novel_8ha_2 = "CN1CCN(C(=O)C2CCOCC2)CC1"
    leaked_8ha = "Cc1ccc(=O)n(-c2ccccc2)c1"

    def _entry_multi() -> dict[str, Any]:
        return {
            "rcsb_id": "1SM1",
            "rcsb_accession_info": {"initial_release_date": "2018-04-01T00:00:00Z"},
            "nonpolymer_entities": [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "PYZ"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": pyz},
                    }
                },
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "CXL"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": cxl},
                    }
                },
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "EDO"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": edo},
                    }
                },
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"id": "PIR"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": leaked_8ha},
                    }
                },
            ],
        }

    transport = _build_mock_transport(
        same_search_ids=["1SM1"],
        homolog_hits=[],
        graphql_entries={"1SM1": _entry_multi()},
    )
    rows = [
        {"smiles": pyz, "label": 1, "model_score": 0.95},
        {"smiles": cxl, "label": 0, "model_score": 0.15},
        {"smiles": edo, "label": 1, "model_score": 0.90},
        {"smiles": leaked_8ha, "label": 0, "model_score": 0.10},
        {"smiles": small_unmatched_1, "label": 1, "model_score": 0.80},
        {"smiles": small_unmatched_2, "label": 0, "model_score": 0.20},
        {"smiles": novel_8ha_1, "label": 1, "model_score": 0.40},
        {"smiles": novel_8ha_2, "label": 0, "model_score": 0.60},
    ]
    with httpx.Client(transport=transport) as client:
        rep = audit_training_leakage(
            "P15428", rows, include_homologs=False, client=client, cache=LitmusCache(tmp_path / "sm.db"), n_boot=10
        )

    assert rep.coverage.complete is True
    assert rep.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[1].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[2].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[3].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep.items[4].leakage_class == "OUT_OF_DOMAIN_SMALL_MOLECULE"
    assert rep.items[5].leakage_class == "OUT_OF_DOMAIN_SMALL_MOLECULE"
    assert rep.items[6].leakage_class == "NOVEL_SCAFFOLD"
    assert rep.items[7].leakage_class == "NOVEL_SCAFFOLD"

    strat = rep.stratified_roc_auc
    assert strat is not None
    assert strat["novel_scaffold"]["count"] == 2
    assert strat["leaked_or_similar"]["count"] == 4
    assert strat["out_of_domain_small_molecule"]["count"] == 2


@pytest.mark.parametrize("bad_mode", ["non_list", "non_dict_npe", "no_comp", "missing_chem_comp", "no_id"])
def test_malformed_nonpolymer_entities_fail_closed_and_recover_without_cache_poison(
    tmp_path: Path,
    bad_mode: str,
) -> None:
    from litmus_bio.audit import provenance as prov

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smi)).upper()
    healthy = False

    def _make_entry(pdb_id: str, uniprot_acc: str) -> dict[str, Any]:
        if healthy:
            return _gql_entry(pdb_id, "2020-01-01", "LIG", smi, uniprot_acc=uniprot_acc)
        if bad_mode == "non_list":
            npes: Any = {"unexpected": "dict"}
        elif bad_mode == "non_dict_npe":
            npes = ["not-a-dict"]
        elif bad_mode == "no_comp":
            npes = [{"nonpolymer_comp": None}]
        elif bad_mode == "missing_chem_comp":
            npes = [{"nonpolymer_comp": {"rcsb_chem_comp_descriptor": {"SMILES_stereo": smi, "InChIKey": ik}}}]
        else:
            npes = [
                {
                    "nonpolymer_comp": {
                        "chem_comp": {"name": "no id"},
                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": smi, "InChIKey": ik},
                    }
                }
            ]
        return {
            "rcsb_id": pdb_id,
            "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
            "rcsb_entry_info": {"resolution_combined": [1.95]},
            "polymer_entities": [
                {
                    "rcsb_polymer_entity_container_identifiers": {
                        "entity_id": "1",
                        "reference_sequence_identifiers": [
                            {"database_name": "UniProt", "database_accession": uniprot_acc}
                        ],
                    }
                }
            ],
            "nonpolymer_entities": npes,
        }

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if "variables" in body:
            ids = body["variables"]["ids"]
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            _make_entry(pid, "P15428" if pid == "1SAM" else "Q8VCC1")
                            for pid in ids
                        ]
                    }
                },
            )
        if body.get("return_type") == "entry":
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1SAM"}]})
        return httpx.Response(
            200,
            json={"total_count": 1, "result_set": [{"identifier": "2HOM_1", "sequence_identity": 0.85}]},
        )

    cache = LitmusCache(tmp_path / f"mal_{bad_mode}.db")
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        ligs_bad, n_ok_bad, errs_bad = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=client, cache=cache)
        assert n_ok_bad == 0
        assert len(errs_bad) >= 1
        assert cache.get_json("rcsb_cocrystals_v6", "P15428:all") is None
        if bad_mode in ("missing_chem_comp", "no_id"):
            assert len(ligs_bad) == 1 and ligs_bad[0]["smiles"] == smi and ligs_bad[0]["ccd_id"] == ""

        rep_bad = audit_training_leakage("P15428", [smi], include_homologs=True, client=client, cache=cache)
        assert rep_bad.coverage.complete is False
        assert cache.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None

        healthy = True
        rep_ok = audit_training_leakage("P15428", [smi], include_homologs=True, client=client, cache=cache)
        assert rep_ok.coverage.complete is True
        assert rep_ok.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"


def test_smiles_stereo_invalid_fallback_and_homolog_cache_isolation_and_deterministic_ties(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark.leakage import _fetch_homolog_pre_cutoff_pdb_ligands

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"

    # 1. Invalid SMILES_stereo falls back to valid SMILES
    def _fb_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1FBK"}]})
        return httpx.Response(
            200,
            json={
                "data": {
                    "entries": [
                        {
                            "rcsb_id": "1FBK",
                            "rcsb_accession_info": {"initial_release_date": "2020-01-01"},
                            "rcsb_entry_info": {"resolution_combined": [2.0]},
                            "nonpolymer_entities": [
                                {
                                    "nonpolymer_comp": {
                                        "chem_comp": {"id": "FBK"},
                                        "rcsb_chem_comp_descriptor": {
                                            "SMILES_stereo": "C1CC",
                                            "SMILES": smi,
                                        },
                                    }
                                }
                            ],
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_fb_handler)) as client:
        ligs, n_ok, errs = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=client, cache=LitmusCache(tmp_path / "fb.db"))
    assert not errs and n_ok == 1 and len(ligs) == 1 and ligs[0]["smiles"] == smi

    # 2. exclude_pdb_ids cache isolation under max_homolog_entries=1
    hom_transport = _build_mock_transport(
        same_search_ids=[],
        homolog_hits=[("1HMA_1", 0.95), ("1HMB_1", 0.90)],
        graphql_entries={
            "1HMA": _gql_entry("1HMA", "2020-01-01", "LA1", smi, uniprot_acc="Q8VCC1"),
            "1HMB": _gql_entry("1HMB", "2020-01-01", "LB1", smi, uniprot_acc="Q8VCC1"),
        },
    )
    c_iso = LitmusCache(tmp_path / "hom_iso.db")
    with httpx.Client(transport=hom_transport) as client:
        r_no_excl = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=1,
            exclude_pdb_ids=set(),
            client=client,
            cache=c_iso,
        )
        r_excl_a = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=1,
            exclude_pdb_ids={"1HMA"},
            client=client,
            cache=c_iso,
        )
    assert [x["pdb_id"] for x in r_no_excl["pre_cutoff_ligands"]] == ["1HMA"]
    assert [x["pdb_id"] for x in r_excl_a["pre_cutoff_ligands"]] == ["1HMB"]
    assert r_excl_a["omitted_by_cap"] == 0

    # 3. Deterministic tie-breaking across permuted RCSB entry order
    e_a = _gql_entry("1DEH", "1996-05-01", "PYZ", smi, uniprot_acc="P15428")
    e_b = _gql_entry("1HDY", "1994-05-01", "PYZ", smi, uniprot_acc="P15428")
    e_c = _gql_entry("1HTB", "1995-05-01", "PYZ", smi, uniprot_acc="P15428")
    for idx, order in enumerate(([e_a, e_b, e_c], [e_c, e_a, e_b])):
        t_ord = _build_mock_transport(
            same_search_ids=[e["rcsb_id"] for e in order],
            homolog_hits=[],
            graphql_entries={e["rcsb_id"]: e for e in order},
        )
        with httpx.Client(transport=t_ord) as client:
            rep_o = audit_training_leakage(
                "P15428", [smi], include_homologs=False, client=client, cache=LitmusCache(tmp_path / f"ord_{idx}.db")
            )
        assert rep_o.items[0].nearest_pdb_id == "1HDY"
        assert rep_o.items[0].nearest_release_date == "1994-05-01"


def test_baselines_and_leakage_fail_fast_sdk_guards_and_stratify_coverage(tmp_path: Path) -> None:
    from litmus_bio.benchmark.baselines import (
        check_benchmark_shortcuts,
        fetch_pre_cutoff_pdb_ligands,
        stratify_by_pdb_similarity,
    )

    with pytest.raises(ValueError):
        fetch_pre_cutoff_pdb_ligands("P15428", cutoff_date="01/06/2023", cache=LitmusCache(tmp_path / "d1.db"))
    with pytest.raises(ValueError):
        audit_training_leakage("P15428", ["CCOc1ccccc1"], cutoff_date="2023-02-30", include_homologs=False)
    with pytest.raises(ValueError):
        audit_training_leakage("P15428", ["CCOc1ccccc1"], min_seq_identity=True, include_homologs=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_training_leakage("P15428", ["CCOc1ccccc1"], min_seq_identity=float("nan"), include_homologs=False)
    with pytest.raises(ValueError):
        audit_training_leakage("P15428", [{"smiles": "CCOc1ccccc1", "model_score": True}], include_homologs=False)

    valid_rows = [
        {"smiles": "Cc1ccccc1C(=O)Nc1ccccc1", "label": 1},
        {"smiles": "COc1ccccc1C(=O)Nc1ccccc1", "label": 0},
    ]
    with pytest.raises(ValueError):
        check_benchmark_shortcuts(valid_rows, shortcut_auc_threshold=float("nan"))
    with pytest.raises(ValueError):
        check_benchmark_shortcuts(valid_rows, prop_null_tol=float("inf"))
    with pytest.raises(ValueError):
        check_benchmark_shortcuts([{"smiles": "CCOc1ccccc1", "label": True}, {"smiles": "COc1ccccc1", "label": 0}])

    with pytest.raises(ValueError):
        stratify_by_pdb_similarity(["CCOc1ccccc1"], [1], [0.9], "P15428", sim_threshold=float("nan"))
    with pytest.raises(ValueError):
        stratify_by_pdb_similarity(["NOT_A_SMILES"], [1], [0.9], "P15428")

    # Coverage failure in stratify_by_pdb_similarity routes non-exact compounds to unresolved_subset, not novel
    err_payload = {
        "uniprot_id": "P15428",
        "cutoff_date": "2023-06-01",
        "total_pdb_entries": 1,
        "pre_cutoff_ligands": [],
        "pre_cutoff_exact_ligands": [
            {"pdb_id": "1SM1", "comp_id": "PYZ", "smiles": "c1cn[nH]c1", "release_date": "2018-01-01"}
        ],
        "post_cutoff_ligands": [],
        "unresolved_pre_cutoff_ligands": [],
        "errors": [{"source": "rcsb_graphql", "endpoint": "P15428:1BAD", "error": "missing_nonpolymer_comp"}],
    }
    with patch("litmus_bio.benchmark.baselines.fetch_pre_cutoff_pdb_ligands", return_value=err_payload):
        strat_err = stratify_by_pdb_similarity(
            ["c1cn[nH]c1", "O=C(Nc1nncs1)C1CCCCC1"],
            [1, 0],
            [0.9, 0.1],
            "P15428",
            n_boot=10,
        )
    assert strat_err["coverage_complete"] is False
    assert strat_err["pdb_similar_subset"]["count"] == 1
    assert strat_err["unresolved_subset"]["count"] == 1
    assert strat_err["novel_scaffold_subset"]["count"] == 0


def test_provenance_potency_units_caches_mirrors_pdb_and_triage_hardening(tmp_path: Path) -> None:
    import gzip

    from litmus_bio.audit import provenance as prov
    from litmus_bio.audit.models import AssayEvidenceItem
    from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
    from litmus_bio.chem.identity import ChemicalIdentity

    # 1. _parse_float rejects bool and non-finite
    for bad in (True, False, float("nan"), float("inf"), float("-inf"), "NaN", "inf"):
        assert prov._parse_float(bad) is None

    # 2. _deduplicate_chembl_pubchem_mirrors rejects incompatible endpoints/relations/constructs/assays
    def _mk_item(**kw: Any) -> AssayEvidenceItem:
        base: dict[str, Any] = {
            "source": "chembl",
            "assay_id": "CHEMBL100",
            "assay_role": "literature",
            "assay_modality": "direct_biochemical_inhibition",
            "mechanism_class": "inhibition",
            "eligible_for_target_activity": True,
            "substance_or_activity_id": "1",
            "relationship": "EXACT_STEREO",
            "outcome": "Active",
            "endpoint_type": "IC50",
            "standard_relation": "=",
            "ac50_um": 1.0,
            "url": "https://example.test",
        }
        base.update(kw)
        return AssayEvidenceItem(**base)

    # Incompatible endpoint (IC50 vs KD)
    r_pc = _mk_item(source="pubchem_bioassay", assay_id="AID:500", endpoint_type="IC50")
    r_ch = _mk_item(source="chembl", assay_id="CHEMBL100", endpoint_type="KD")
    prov._deduplicate_chembl_pubchem_mirrors([r_pc, r_ch], {500: "CHEMBL100"})
    assert r_pc.is_mirror_duplicate is False

    # Incompatible relation (= vs >)
    r_pc2 = _mk_item(source="pubchem_bioassay", assay_id="AID:500", standard_relation="=")
    r_ch2 = _mk_item(source="chembl", assay_id="CHEMBL100", standard_relation=">")
    prov._deduplicate_chembl_pubchem_mirrors([r_pc2, r_ch2], {500: "CHEMBL100"})
    assert r_pc2.is_mirror_duplicate is False

    # Incompatible construct (WT vs mutant:T790M)
    r_pc3 = _mk_item(source="pubchem_bioassay", assay_id="AID:500", mechanism_class="inhibition")
    r_ch3 = _mk_item(source="chembl", assay_id="CHEMBL100", mechanism_class="mutant:T790M")
    prov._deduplicate_chembl_pubchem_mirrors([r_pc3, r_ch3], {500: "CHEMBL100"})
    assert r_pc3.is_mirror_duplicate is False

    # Explicit expected_ch_assay never collapses onto unrelated CHEMBL999
    r_pc4 = _mk_item(source="pubchem_bioassay", assay_id="AID:500")
    r_ch4 = _mk_item(source="chembl", assay_id="CHEMBL999")
    prov._deduplicate_chembl_pubchem_mirrors([r_pc4, r_ch4], {500: "CHEMBL100"})
    assert r_pc4.is_mirror_duplicate is False

    # 3. Cache poisoning guards: uniprot_xrefs_v2, pubchem_aid_descr_v2, chembl_target_verify_v1, load_pubchem_aid_by_cid
    c_sec = LitmusCache(tmp_path / "sec.db")
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"primaryAccession": "Q99999"}))
    ) as client:
        assert prov._get_uniprot_crossrefs("P15428", client=client, cache=c_sec) is None
        assert c_sec.get_json("uniprot_xrefs_v2", "P15428") is None

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, json={"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 999}, "name": "wrong"}}}]}
            )
        )
    ) as client:
        _, err_aid = prov.detect_target_annotation_conflicts(
            123, requested_uniprot="P15428", client=client, cache=c_sec
        )
        assert err_aid is not None and "pubchem_aid_mismatch:999" in err_aid.error
        assert c_sec.get_json("pubchem_aid_descr_v2", "aid_descr_v2:123") is None

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"message": "busy"}))
    ) as client:
        ok_v, err_v = prov._verify_chembl_single_protein_target("CHEMBL203", "P00533", client=client, cache=c_sec)
        assert ok_v is False and err_v is not None
        assert c_sec.get_json("chembl_target_verify_v1", "CHEMBL203:P00533:homo sapiens") is None

    aid_dir = tmp_path / "aids"
    aid_dir.mkdir()
    corrupt_gz = aid_dir / "aid_777_by_cid.json.gz"
    corrupt_gz.write_bytes(b"corrupt")
    good_table = {
        "Table": {
            "Columns": {"Column": ["SID", "CID", "Activity Outcome", "Activity Value [uM]", "Activity Name", "Activity Qualifier"]},
            "Row": [{"Cell": ["1", "42", "Active", "1.5", "IC50", "<"]}],
        }
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=good_table))) as client:
        tbl, err_tbl = prov.load_pubchem_aid_by_cid(777, client=client, cache_dir=aid_dir)
    assert err_tbl is None and tbl is not None and tbl[42][0]["endpoint_type"] == "IC50"
    assert tbl[42][0]["standard_relation"] == "<"
    assert json.loads(gzip.decompress(corrupt_gz.read_bytes()).decode("utf-8"))["42"][0]["sid"] == "1"

    # 4. audit_compound_target: sub-pM potency units, no fabricated '=', chembl_mol_smiles_v1 mismatch, no_id PDB
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smi)).upper()
    ident = ChemicalIdentity(
        query=smi,
        query_type="smiles",
        display_name="probe",
        raw_smiles=smi,
        parent_canonical_smiles=smi,
        parent_inchikey=ik,
        inchikey_connectivity=ik[:14],
        inchikey_stereo_layer=ik.split("-")[1],
        chembl_id="CHEMBL1256391",
        related_chembl_ids=["CHEMBL1256391"],
        hygiene=evaluate_chemical_hygiene(smi),
    )
    c_aud = LitmusCache(tmp_path / "aud.db")
    c_aud.set_json(
        "target_meta_v7",
        "P99991:homo sapiens",
        {
            "target_name": "Test",
            "gene_symbol": "TST",
            "chembl_targets": ["CHEMBL900"],
            "dynamic_pubchem_aids": [],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )

    def _chembl_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/activity.json" in url:
            return httpx.Response(
                200,
                json={
                    "page_meta": {"total_count": 3, "next": None},
                    "activities": [
                        {
                            "activity_id": 1,
                            "target_chembl_id": "CHEMBL900",
                            "assay_chembl_id": "CHEMBL_A1",
                            "molecule_chembl_id": "CHEMBL1256391",
                            "canonical_smiles": smi,
                            "standard_type": "IC50",
                            "standard_relation": None,
                            "standard_value": 500,
                            "standard_units": "fM",
                            "assay_type": "B",
                        },
                        {
                            "activity_id": 2,
                            "target_chembl_id": "CHEMBL900",
                            "assay_chembl_id": "CHEMBL_A2",
                            "molecule_chembl_id": "CHEMBL1256391",
                            "canonical_smiles": smi,
                            "standard_type": "Ki",
                            "standard_relation": "<",
                            "standard_value": 1.25,
                            "standard_units": "\u03bcM",
                            "assay_type": "B",
                        },
                        {
                            "activity_id": 3,
                            "target_chembl_id": "CHEMBL900",
                            "assay_chembl_id": "CHEMBL_A3",
                            "molecule_chembl_id": "CHEMBL9999",
                            "canonical_smiles": None,
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": 10,
                            "standard_units": "nM",
                            "assay_type": "B",
                        },
                    ],
                },
            )
        if "/molecule/CHEMBL9999.json" in url:
            return httpx.Response(
                200,
                json={"molecule_chembl_id": "CHEMBL_WRONG", "molecule_structures": {"canonical_smiles": smi}},
            )
        return httpx.Response(404)

    pdb_rows = [
        {"pdb_id": "1NOI", "ccd_id": "", "smiles": smi, "inchikey": ik, "release_date": "2020-01-01", "unresolved_reason": "missing_chem_comp_id"},
        {"pdb_id": "1BAD", "ccd_id": "BAD", "smiles": None, "inchikey": None, "release_date": "2020-01-01", "unresolved_reason": "missing_smiles"},
    ]
    with (
        httpx.Client(transport=httpx.MockTransport(_chembl_handler)) as client,
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=(pdb_rows, 0, [])),
        patch.object(prov, "verify_pdb_chain_contact", side_effect=AssertionError("must not call with empty ccd_id")),
    ):
        res_aud = prov.audit_compound_target(
            "P99991", ident, include_interference=False, include_analogs=False, include_bindingdb=False, client=client, cache=c_aud
        )
    ev1 = next(e for e in res_aud.evidence_records if e.substance_or_activity_id == "1")
    ev2 = next(e for e in res_aud.evidence_records if e.substance_or_activity_id == "2")
    assert ev1.ac50_um == pytest.approx(5e-7, rel=1e-12)
    assert ev1.standard_relation is None
    assert ev1.comment is not None and "=" not in ev1.comment
    assert ev2.ac50_um == pytest.approx(1.25, rel=1e-12)
    assert c_aud.get_json("chembl_mol_smiles_v1", "CHEMBL9999") is None
    assert res_aud.coverage.direct_evidence_complete is False
    assert any("chembl_molecule_id_mismatch" in f.error for f in res_aud.coverage.failed_queries)
    assert any("missing_chem_comp_id" in f.error for f in res_aud.coverage.failed_queries)
    assert any(f.endpoint == "P99991:1BAD:BAD" for f in res_aud.coverage.failed_queries)

    # 5. HTML 404 on /aids/JSON fails closed and does NOT poison target_meta_v7
    c_meta = LitmusCache(tmp_path / "meta.db")
    c_meta.set_json(
        "uniprot_xrefs_v2",
        "P99992",
        {"uniprot_id": "P99992", "full_name": "T", "gene_names": [], "refseq_proteins": [], "pdb_ids": []},
    )

    def _html404_meta(req: httpx.Request) -> httpx.Response:
        if "/target.json" in str(req.url):
            return httpx.Response(200, json={"targets": [], "page_meta": {"next": None}})
        return httpx.Response(404, text="<html>CDN 404</html>")

    with httpx.Client(transport=httpx.MockTransport(_html404_meta)) as client:
        _, _, _, _, _, _, meta_fail = prov._resolve_target_metadata("P99992", client=client, cache=c_meta)
    assert meta_fail and c_meta.get_json("target_meta_v7", "P99992:homo sapiens") is None

    # 6. triage_compound_batch case-collision fail-fast and conflicting secondary SMILES detection
    with pytest.raises(ValueError, match="duplicate"):
        prov.triage_compound_batch(
            "P15428",
            [{"smiles": "CCO", "SMILES": "c1ccccc1"}],
            cache=LitmusCache(tmp_path / "tri1.db"),
        )

    c_tri = LitmusCache(tmp_path / "tri2.db")
    with (
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "_resolve_target_metadata", return_value=("T", "G", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "audit_compound_target", side_effect=AssertionError("must not query APIs on conflicting SMILES")),
    ):
        tri_res = prov.triage_compound_batch(
            "P15428",
            [{"id": "C1", "smiles": "CCO", "canonical_smiles": "c1ccccc1"}],
            include_bindingdb=False,
            include_interference=False,
            include_analogs=False,
            cache=c_tri,
        )
    assert tri_res.items[0].verdict == "HYGIENE_FAILED"
    assert "conflicting_smiles_columns" in tri_res.items[0].hygiene_reasons
    assert tri_res.items[0].structure_warnings


def test_dataset_zero_poison_caching_max_records_and_deterministic_ties(tmp_path: Path) -> None:
    from litmus_bio.benchmark import dataset as ds

    # 1. batch_fetch_pubchem_props: malformed 200 & HTML 404 never cache invalid; PUGREST.NotFound does
    c_ds = LitmusCache(tmp_path / "ds.db")
    orig_client = httpx.Client

    def _make_client_factory(handler: Any) -> Any:
        def _factory(*args: Any, **kwargs: Any) -> httpx.Client:
            return orig_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        return _factory

    with patch.object(ds.httpx, "Client", _make_client_factory(lambda _r: httpx.Response(200, json={"Message": "busy"}))):
        assert ds.batch_fetch_pubchem_props([101], cache=c_ds) == {}
    assert c_ds.get_json("pubchem_cid_props_v1", "101") is None

    with patch.object(ds.httpx, "Client", _make_client_factory(lambda _r: httpx.Response(404, text="<html>404</html>"))):
        assert ds.batch_fetch_pubchem_props([101], cache=c_ds) == {}
    assert c_ds.get_json("pubchem_cid_props_v1", "101") is None

    with patch.object(
        ds.httpx,
        "Client",
        _make_client_factory(lambda _r: httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})),
    ):
        assert ds.batch_fetch_pubchem_props([101], cache=c_ds) == {}
    assert c_ds.get_json("pubchem_cid_props_v1", "101") == {"valid": False}

    # 2. fetch_chembl_target_actives: max_records cache key, zero-poison on mid-page 503, qualifier & permutation invariance
    smi_act = "Cc1ccc(=O)n(-c2ccccc2)c1"  # MW ~185 in [150, 600]
    row_lt = {
        "activity_id": "20",
        "molecule_chembl_id": "CHEMBL1",
        "assay_chembl_id": "CHEMBL_A2",
        "canonical_smiles": smi_act,
        "standard_type": "IC50",
        "standard_relation": "<",
        "standard_value": 0.5,
        "assay_type": "B",
    }
    row_eq = {
        "activity_id": "10",
        "molecule_chembl_id": "CHEMBL1",
        "assay_chembl_id": "CHEMBL_A1",
        "canonical_smiles": smi_act,
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": 0.5,
        "assay_type": "B",
    }

    def _midpage_fail(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/target.json" in url:
            return httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL1", "target_type": "SINGLE PROTEIN"}]})
        if "offset=0" in url:
            return httpx.Response(200, json={"activities": [row_eq], "page_meta": {"next": "/next"}})
        return httpx.Response(503)

    c_ch = LitmusCache(tmp_path / "ds_ch.db")
    with (
        patch.object(ds.httpx, "Client", _make_client_factory(_midpage_fail)),
        patch("litmus_bio.config.time.sleep", return_value=None),
    ):
        partial = ds.fetch_chembl_target_actives("P15428", cache=c_ch, max_ic50_um=10.0, max_records=200)
    assert len(partial) == 1
    assert c_ch.get_json("benchmark_chembl", "chembl_actives_v3:P15428:10.0:200") is None

    outputs = []
    for idx, ordered_rows in enumerate(([row_lt, row_eq], [row_eq, row_lt])):
        def _perm_handler(req: httpx.Request, rlist: list[dict[str, Any]] = ordered_rows) -> httpx.Response:
            if "/target.json" in str(req.url):
                return httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL1", "target_type": "SINGLE PROTEIN"}]})
            return httpx.Response(200, json={"activities": rlist, "page_meta": {"next": None}})

        c_p = LitmusCache(tmp_path / f"perm_{idx}.db")
        with patch.object(ds.httpx, "Client", _make_client_factory(_perm_handler)):
            res_p = ds.fetch_chembl_target_actives("P15428", cache=c_p, max_ic50_um=10.0, max_records=50)
        assert c_p.get_json("benchmark_chembl", "chembl_actives_v3:P15428:10.0:50") is not None
        assert c_p.get_json("benchmark_chembl", "chembl_actives_v3:P15428:10.0:400") is None
        outputs.append(res_p)
    assert outputs[0] == outputs[1]
    assert outputs[0][0]["standard_relation"] == "="
    assert outputs[0][0]["ac50_um"] == pytest.approx(0.0005, rel=1e-12)

    # 3. fetch_pubchem_similar_cids: malformed 200 / HTML 404 never cache []; PUGREST.NotFound caches []
    c_sim = LitmusCache(tmp_path / "sim.db")
    with patch.object(ds.httpx, "Client", _make_client_factory(lambda _r: httpx.Response(200, json={"Message": "err"}))):
        assert ds.fetch_pubchem_similar_cids(42, cache=c_sim) == []
    assert c_sim.get_json("pubchem_sim2d_v1", "sim2d:42:65:400") is None

    with patch.object(ds.httpx, "Client", _make_client_factory(lambda _r: httpx.Response(404, text="<html>404</html>"))):
        assert ds.fetch_pubchem_similar_cids(42, cache=c_sim) == []
    assert c_sim.get_json("pubchem_sim2d_v1", "sim2d:42:65:400") is None

    with patch.object(
        ds.httpx,
        "Client",
        _make_client_factory(lambda _r: httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})),
    ):
        assert ds.fetch_pubchem_similar_cids(42, cache=c_sim) == []
    assert c_sim.get_json("pubchem_sim2d_v1", "sim2d:42:65:400") == []


def test_offline_socket_guard_and_cache_isolation_active(tmp_path: Path) -> None:
    import os
    import socket
    import subprocess
    import sys

    from litmus_bio import config as cfg
    from litmus_bio.audit import interference as inf

    conftest_mod = next(
        (
            m
            for m in sys.modules.values()
            if isinstance(getattr(m, "__file__", None), str)
            and str(m.__file__).replace("\\", "/").endswith("tests/conftest.py")
        ),
        None,
    )
    assert conftest_mod is not None
    assert conftest_mod._HOOK_INSTALLED is True
    assert conftest_mod._NETWORK_BLOCKED is True
    for evt in (
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "socket.sendmsg",
    ):
        with pytest.raises(RuntimeError, match="Blocked network socket event"):
            conftest_mod._offline_socket_audit_hook(evt, ("example.com", 80))
    # Live socket calls that previously bypassed narrow audit event filters are blocked
    with pytest.raises(RuntimeError, match="Blocked network socket event"):
        socket.gethostbyname("localhost")
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_sock,
        pytest.raises(RuntimeError, match="Blocked network socket event"),
    ):
        udp_sock.sendmsg([b"x"], [], 0, ("127.0.0.1", 9))
    # Benign audit events pass through unaffected
    conftest_mod._offline_socket_audit_hook("open", ("/tmp/probe", "r", 0))
    # Cache directories and keyword defaults are isolated per test away from the user's home cache
    assert "litmus_isolated_cache" in os.environ.get("LITMUS_CACHE_DIR", "")
    assert "litmus_isolated_cache" in os.environ.get("XDG_CACHE_HOME", "")
    assert "litmus_isolated_cache" in str(cfg.LITMUS_DB_PATH)
    assert "litmus_isolated_cache" in str(inf.PUBCHEM_AID_CACHE_DIR)
    kw_cache = (inf._load_or_fetch_aid_concise.__kwdefaults__ or {}).get("cache_dir")
    assert "litmus_isolated_cache" in str(kw_cache)

    # Clean-HOME subprocess check: collection + test execution never creates $HOME/.cache
    clean_home = tmp_path / "clean_home"
    clean_home.mkdir()
    sub_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LITMUS_CACHE_DIR", "XDG_CACHE_HOME")
    }
    sub_env["HOME"] = str(clean_home)
    repo_root = Path(__file__).resolve().parent.parent
    shared_contracts_test = Path(__file__).resolve().parent / "test_shared_contracts.py"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "not live",
            "-q",
            "-p",
            "no:cacheprovider",
            str(shared_contracts_test),
        ],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (clean_home / ".cache").exists()


def test_cache_readonly_delete_mode_and_corrupt_blob_eviction(tmp_path: Path) -> None:
    import os
    import sqlite3

    # 1. Corrupt non-UTF-8 BLOB in kv_cache.payload_json is evicted cleanly and returns None
    db_blob = tmp_path / "blob.db"
    c_blob = LitmusCache(db_blob)
    con = sqlite3.connect(db_blob)
    try:
        con.execute(
            "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) VALUES (?, ?, ?, ?)",
            ("ns", "bad_blob", sqlite3.Binary(b"\x80\x81\xff"), "2026-01-01T00:00:00Z"),
        )
        con.commit()
    finally:
        con.close()
    assert c_blob.get_json("ns", "bad_blob") is None
    con = sqlite3.connect(db_blob)
    try:
        row = con.execute("SELECT 1 FROM kv_cache WHERE namespace = 'ns' AND cache_key = 'bad_blob'").fetchone()
    finally:
        con.close()
    assert row is None

    # 2. Read-only (chmod 0444) SQLite DB in a chmod 0555 directory works in BOTH WAL and DELETE modes
    for mode in ("WAL", "DELETE"):
        ro_dir = tmp_path / f"ro_dir_{mode.lower()}"
        ro_dir.mkdir()
        db_ro = ro_dir / f"ro_{mode.lower()}.db"
        c_ro = LitmusCache(db_ro)
        c_ro.set_json("ns", "good", {"ok": True, "mode": mode})
        c_ro.upsert_aid_metadata(
            {
                "aid": 77,
                "name": "Test AID",
                "classification": "biochemical",
                "mechanism": "inhibition",
            }
        )
        c_ro.save_fold(
            {
                "target_slug": "t1",
                "target_hash": "h1",
                "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                "model_version": "boltz2",
                "preset": "default",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            }
        )
        con = sqlite3.connect(db_ro)
        try:
            con.execute(
                "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                ("ns", "corrupt_txt", "{bad", "2026-01-01T00:00:00Z"),
            )
            con.execute(
                "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                ("ns", "corrupt_blob", sqlite3.Binary(b"\x80\x81\xff"), "2026-01-01T00:00:00Z"),
            )
            con.commit()
            if mode == "DELETE":
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                con.execute("PRAGMA journal_mode=DELETE;")
            else:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            con.close()

        os.chmod(db_ro, 0o444)
        os.chmod(ro_dir, 0o555)
        try:
            # Existing instance reads cleanly without OperationalError
            assert c_ro.get_json("ns", "good") == {"ok": True, "mode": mode}
            assert c_ro.get_json("ns", "corrupt_txt") is None
            assert c_ro.get_json("ns", "corrupt_blob") is None
            assert (c_ro.get_aid_metadata(77) or {}).get("name") == "Test AID"
            assert c_ro.get_cached_fold(
                target_hash="h1",
                inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                model_version="boltz2",
                preset="default",
            ) is not None
            assert len(c_ro.list_folds_for_target(target_hash="h1")) == 1

            # Fresh reopen in 0555 dir also succeeds cleanly
            c_ro_reopen = LitmusCache(db_ro)
            assert c_ro_reopen.get_json("ns", "good") == {"ok": True, "mode": mode}
            assert c_ro_reopen.get_json("ns", "corrupt_txt") is None
            assert c_ro_reopen.get_json("ns", "corrupt_blob") is None
        finally:
            os.chmod(ro_dir, 0o755)
            os.chmod(db_ro, 0o644)

    # 3. 0-byte read-only file in 0555 dir and non-empty -wal sibling still fail fast with OperationalError
    empty_dir = tmp_path / "ro_empty_dir"
    empty_dir.mkdir()
    empty_db = empty_dir / "empty.db"
    empty_db.write_bytes(b"")
    os.chmod(empty_db, 0o444)
    os.chmod(empty_dir, 0o555)
    try:
        with pytest.raises(sqlite3.OperationalError):
            LitmusCache(empty_db)
    finally:
        os.chmod(empty_dir, 0o755)
        os.chmod(empty_db, 0o644)

    wal_dir = tmp_path / "ro_nonempty_wal_dir"
    wal_dir.mkdir()
    wal_db = wal_dir / "active_wal.db"
    c_wal = LitmusCache(wal_db)
    c_wal.set_json("ns", "k", {"v": 1})
    Path(f"{wal_db}-wal").write_bytes(b"non-empty-wal-bytes")
    sym_dir = tmp_path / "ro_symlink_dir"
    sym_dir.mkdir()
    sym_db = sym_dir / "link_active_wal.db"
    sym_db.symlink_to(wal_db)
    os.chmod(wal_db, 0o444)
    os.chmod(wal_dir, 0o555)
    os.chmod(sym_dir, 0o555)
    try:
        with pytest.raises(sqlite3.OperationalError):
            c_wal.get_json("ns", "k")
        c_sym = LitmusCache.__new__(LitmusCache)
        c_sym._explicit_db_path = True
        c_sym.db_path = sym_db
        with pytest.raises(sqlite3.OperationalError):
            c_sym.get_json("ns", "k")
    finally:
        os.chmod(sym_dir, 0o755)
        os.chmod(wal_dir, 0o755)
        os.chmod(wal_db, 0o644)

    # 4. Locked writable DELETE-mode DB with active transaction & hot journal must NOT bypass lock via immutable=1
    lock_db = tmp_path / "locked_delete.db"
    c_lock = LitmusCache(lock_db)
    c_lock.set_json("ns", "k", {"v": "old"})
    con_lock = sqlite3.connect(lock_db, isolation_level=None)
    try:
        con_lock.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con_lock.execute("PRAGMA journal_mode=DELETE;")
        con_lock.execute("BEGIN EXCLUSIVE;")
        con_lock.execute(
            "UPDATE kv_cache SET payload_json = ? WHERE namespace = 'ns' AND cache_key = 'k'",
            ('{"v": "new"}',),
        )
        orig_connect = c_lock._connect

        def _fast_timeout_connect() -> sqlite3.Connection:
            c2 = sqlite3.connect(lock_db, timeout=0.05)
            c2.row_factory = sqlite3.Row
            return c2

        with (
            patch.object(c_lock, "_connect", side_effect=_fast_timeout_connect),
            pytest.raises(sqlite3.OperationalError),
        ):
            c_lock.get_json("ns", "k")
        assert orig_connect is not None
        con_lock.execute("ROLLBACK;")
    finally:
        con_lock.close()

    # 5. Invalid UTF-8 stored with native TEXT affinity evicts cleanly on writable DB & returns None on RO DB,
    #    while valid UTF-8 JSON (e.g. micro sign) decodes cleanly.
    utf8_dir = tmp_path / "utf8_text_dir"
    utf8_dir.mkdir()
    utf8_db = utf8_dir / "utf8_text.db"
    c_utf8 = LitmusCache(utf8_db)
    c_utf8.set_json("ns", "valid_utf8", {"unit": "\u00b5M", "n": 1})
    con_u = sqlite3.connect(utf8_db)
    try:
        con_u.execute(
            "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) "
            "VALUES ('ns', 'bad_utf8_text', CAST(X'8081FF' AS TEXT), '2026-01-01T00:00:00Z')"
        )
        con_u.commit()
    finally:
        con_u.close()
    assert c_utf8.get_json("ns", "valid_utf8") == {"unit": "\u00b5M", "n": 1}
    assert c_utf8.get_json("ns", "bad_utf8_text") is None
    con_u = sqlite3.connect(utf8_db)
    try:
        assert con_u.execute(
            "SELECT 1 FROM kv_cache WHERE namespace = 'ns' AND cache_key = 'bad_utf8_text'"
        ).fetchone() is None
        con_u.execute(
            "INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at) "
            "VALUES ('ns', 'bad_utf8_ro', CAST(X'8081FF' AS TEXT), '2026-01-01T00:00:00Z')"
        )
        con_u.commit()
        con_u.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        con_u.close()
    os.chmod(utf8_db, 0o444)
    os.chmod(utf8_dir, 0o555)
    try:
        assert c_utf8.get_json("ns", "valid_utf8") == {"unit": "\u00b5M", "n": 1}
        assert c_utf8.get_json("ns", "bad_utf8_ro") is None
    finally:
        os.chmod(utf8_dir, 0o755)
        os.chmod(utf8_db, 0o644)


def test_config_and_pdb_contacts_boundary_validation(tmp_path: Path) -> None:
    from litmus_bio.audit.pdb_contacts import (
        _parse_cached_contact_record,
        compute_pdb_contact_from_cif_bytes,
        verify_pdb_chain_contact,
    )
    from litmus_bio.config import convert_potency_to_um, validate_finite_float

    # validate_finite_float rejects boolean bounds
    with pytest.raises(ValueError):
        validate_finite_float(0.5, min_value=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_finite_float(0.5, max_value=False)  # type: ignore[arg-type]

    # convert_potency_to_um never falls back to pchembl_value on % or explicit invalid molar values
    assert convert_potency_to_um(50, "%", pchembl_value=7.0) is None
    assert convert_potency_to_um(-5, "nM", pchembl_value=7.0) is None
    assert convert_potency_to_um(0, "uM", pchembl_value=7.0) is None
    assert convert_potency_to_um(True, "nM", pchembl_value=7.0) is None
    assert convert_potency_to_um(float("nan"), "nM", pchembl_value=7.0) is None
    assert convert_potency_to_um(None, "nM", pchembl_value=7.0) == pytest.approx(0.1)
    assert convert_potency_to_um(100, "ug.mL-1", pchembl_value=7.0) == pytest.approx(0.1)

    # _parse_cached_contact_record rejects empty or inconsistent chain_min_dists
    assert _parse_cached_contact_record({"min_heavy_atom_dist_angstrom": 1.0, "chain_min_dists": {}}) is None
    assert (
        _parse_cached_contact_record({"min_heavy_atom_dist_angstrom": 1.0, "chain_min_dists": {"A": 4.5}})
        is None
    )
    assert _parse_cached_contact_record(
        {"min_heavy_atom_dist_angstrom": 2.5, "chain_min_dists": {"A": 2.5}}
    ) == (2.5, {"A": 2.5})

    # verify_pdb_chain_contact & compute_pdb_contact_from_cif_bytes validate cutoff_angstrom
    c = LitmusCache(tmp_path / "pdb_cut.db")
    c.set_json(
        "pdb_chain_contact_v3",
        "1ABC:LIG:P12345",
        {"min_heavy_atom_dist_angstrom": 2.5, "chain_min_dists": {"A": 2.5}},
    )
    for bad_cut in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0, True):
        with pytest.raises(ValueError):
            verify_pdb_chain_contact("1ABC", "LIG", "P12345", cache=c, cutoff_angstrom=bad_cut)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_pdb_contact_from_cif_bytes(
                b"data_1ABC\n",
                pdb_id="1ABC",
                ligand_comp_id="LIG",
                requested_uniprot="P12345",
                cutoff_angstrom=bad_cut,  # type: ignore[arg-type]
            )


def test_unified_nondrug_ccd_and_rcsb_graphql_structural_validation(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark.leakage import _fetch_homolog_pre_cutoff_pdb_ligands

    assert prov._COMMON_PDB_NONDRUG_CCD == bl._NONDRUG_CCD_ALL

    drug_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    sah_smi = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O"
    atp_smi = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    atp_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(atp_smi)).upper()

    # 1. UNX/UNL/WAT lacking SMILES alongside a valid drug do not fail closed or block rcsb_cocrystals_v6 caching
    def _ion_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1ION"}]})
        return httpx.Response(
            200,
            json={
                "data": {
                    "entries": [
                        {
                            "rcsb_id": "1ION",
                            "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                            "rcsb_entry_info": {"resolution_combined": []},
                            "nonpolymer_entities": [
                                {
                                    "nonpolymer_comp": {
                                        "chem_comp": {"id": "DRG"},
                                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": drug_smi},
                                    }
                                },
                                {"nonpolymer_comp": {"chem_comp": {"id": "UNX"}}},
                                {"nonpolymer_comp": {"chem_comp": {"id": "UNL"}}},
                                {"nonpolymer_comp": {"chem_comp": {"id": "WAT"}}},
                            ],
                        }
                    ]
                }
            },
        )

    c_ion = LitmusCache(tmp_path / "ion.db")
    with httpx.Client(transport=httpx.MockTransport(_ion_handler)) as cl:
        ligs_ion, n_ok_ion, errs_ion = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_ion)
    assert not errs_ion and n_ok_ion == 1 and [x["ccd_id"] for x in ligs_ion] == ["DRG"]
    assert c_ion.get_json("rcsb_cocrystals_v6", "P15428:all") is not None

    # 2. Undated SAH entry fails closed, never poisons benchmark_pdb_v5, and recovers after repair
    sah_repaired = False

    def _sah_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1SAH"}]})
        return httpx.Response(
            200,
            json={
                "data": {
                    "entries": [
                        {
                            "rcsb_id": "1SAH",
                            "rcsb_accession_info": (
                                {"initial_release_date": "2020-01-01T00:00:00Z"} if sah_repaired else None
                            ),
                            "nonpolymer_entities": [
                                {
                                    "nonpolymer_comp": {
                                        "chem_comp": {"id": "SAH"},
                                        "rcsb_chem_comp_descriptor": {"SMILES_stereo": sah_smi},
                                    }
                                }
                            ],
                        }
                    ]
                }
            },
        )

    c_sah = LitmusCache(tmp_path / "sah_nodate.db")
    with httpx.Client(transport=httpx.MockTransport(_sah_handler)) as cl:
        rep_bad = audit_training_leakage("P15428", [sah_smi], include_homologs=False, client=cl, cache=c_sah)
        assert rep_bad.coverage.complete is False
        assert rep_bad.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
        assert c_sah.get_json("rcsb_cocrystals_v6", "P15428:all") is None
        assert c_sah.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None

        sah_repaired = True
        rep_ok = audit_training_leakage("P15428", [sah_smi], include_homologs=False, client=cl, cache=c_sah)
        assert rep_ok.coverage.complete is True
        assert rep_ok.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"

    # 3. Malformed rcsb_entry_info & resolution_combined fail closed, never cache, and recover on repair
    bad_entry_infos: list[Any] = [
        "not-a-dict",
        {"resolution_combined": "2.0"},
        {"resolution_combined": [None]},
        {"resolution_combined": [True]},
        {"resolution_combined": ["NaN"]},
        {"resolution_combined": ["Infinity"]},
        {"resolution_combined": [-2.0]},
        {"resolution_combined": [0.0]},
    ]
    for idx, bad_info in enumerate(bad_entry_infos):
        info_state = {"repaired": False}

        def _info_handler(
            req: httpx.Request,
            bi: Any = bad_info,
            st: dict[str, bool] = info_state,
        ) -> httpx.Response:
            body = json.loads(req.content)
            if "variables" not in body:
                return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1INF"}]})
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1INF",
                                "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                                "rcsb_entry_info": {"resolution_combined": [2.1]} if st["repaired"] else bi,
                                "nonpolymer_entities": [
                                    {
                                        "nonpolymer_comp": {
                                            "chem_comp": {"id": "LIG"},
                                            "rcsb_chem_comp_descriptor": {"SMILES_stereo": drug_smi},
                                        }
                                    }
                                ],
                            }
                        ]
                    }
                },
            )

        c_inf = LitmusCache(tmp_path / f"entry_info_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_info_handler)) as cl:
            _, n_bad, errs_bad = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_inf)
            assert n_bad == 0 and errs_bad
            assert c_inf.get_json("rcsb_cocrystals_v6", "P15428:all") is None
            info_state["repaired"] = True
            ligs_ok, n_ok, errs_ok = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_inf)
            assert n_ok == 1 and not errs_ok and len(ligs_ok) == 1
            assert c_inf.get_json("rcsb_cocrystals_v6", "P15428:all") is not None

    # 4. Malformed non-mapping rcsb_chem_comp_descriptor on ATP fails closed across all 3 PDB caches and recovers
    atp_repaired = False

    def _atp_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if "variables" in body:
            ids = body["variables"]["ids"]
            entries = []
            for pid in ids:
                entries.append(
                    {
                        "rcsb_id": pid,
                        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                        "polymer_entities": [
                            {
                                "rcsb_polymer_entity_container_identifiers": {
                                    "entity_id": "1",
                                    "reference_sequence_identifiers": [
                                        {
                                            "database_name": "UniProt",
                                            "database_accession": "P15428" if pid == "1ATP" else "Q8VCC1",
                                        }
                                    ],
                                }
                            }
                        ],
                        "nonpolymer_entities": [
                            {
                                "nonpolymer_comp": {
                                    "chem_comp": {"id": "ATP"},
                                    "rcsb_chem_comp_descriptor": (
                                        {"SMILES_stereo": atp_smi, "InChIKey": atp_ik}
                                        if atp_repaired
                                        else "bad_descriptor"
                                    ),
                                }
                            }
                        ],
                    }
                )
            return httpx.Response(200, json={"data": {"entries": entries}})
        if body.get("return_type") == "entry":
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1ATP"}]})
        return httpx.Response(
            200,
            json={"total_count": 1, "result_set": [{"identifier": "2ATP_1", "sequence_identity": 0.85}]},
        )

    c_atp = LitmusCache(tmp_path / "atp_desc.db")
    with httpx.Client(transport=httpx.MockTransport(_atp_handler)) as cl:
        rep_atp_bad = audit_training_leakage("P15428", [atp_smi], include_homologs=True, client=cl, cache=c_atp)
        assert rep_atp_bad.coverage.complete is False
        assert c_atp.get_json("rcsb_cocrystals_v6", "P15428:all") is None
        assert c_atp.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None
        assert c_atp.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none") is None

        atp_repaired = True
        rep_atp_ok = audit_training_leakage("P15428", [atp_smi], include_homologs=True, client=cl, cache=c_atp)
        assert rep_atp_ok.coverage.complete is True
        assert rep_atp_ok.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"

    # 5. Duplicate rcsb_id in GraphQL chunk never increments succeeded count on same-target or homolog paths
    def _dup_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if "variables" in body:
            pid = body["variables"]["ids"][0]
            e = _gql_entry(pid, "2020-01-01", "LIG", drug_smi, uniprot_acc="P15428" if pid == "1DUP" else "Q8VCC1")
            return httpx.Response(200, json={"data": {"entries": [e, e]}})
        if body.get("return_type") == "entry":
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1DUP"}]})
        return httpx.Response(
            200,
            json={"total_count": 1, "result_set": [{"identifier": "2DUP_1", "sequence_identity": 0.85}]},
        )

    c_dup = LitmusCache(tmp_path / "dup.db")
    with httpx.Client(transport=httpx.MockTransport(_dup_handler)) as cl:
        _, n_same_dup, e_same_dup = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_dup)
        hom_dup = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_dup,
        )
    assert n_same_dup == 0 and any(e.error == "duplicate_graphql_entry" for e in e_same_dup)
    assert hom_dup["succeeded_entries"] == 0
    assert any(e.error == "duplicate_graphql_entry" for e in hom_dup["failed"])


def test_provenance_secondary_caches_triage_salt_pdb_and_analogs_validation(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
    from litmus_bio.chem.identity import ChemicalIdentity

    # 1. pubchem_aid_descr_v2 rejects non-dict target elements without crashing or poisoning cache, and rejects float AIDs
    assert prov._extract_pubchem_descr_aid({"aid": {"id": 900.5}}) is None
    c_aid = LitmusCache(tmp_path / "aid_target.db")
    c_aid.set_json(
        "uniprot_xrefs_v2",
        "P12345",
        {"uniprot_id": "P12345", "full_name": "T", "gene_names": ["ALDH1A1"], "refseq_proteins": [], "pdb_ids": []},
    )
    bad_aid = {"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 900}, "name": "ALDH1A1", "target": ["corrupt_str"]}}}]}
    good_aid = {"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 900}, "name": "ALDH1A1", "target": []}}}]}
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=bad_aid))) as cl:
        _, err1 = prov.detect_target_annotation_conflicts(900, requested_uniprot="P12345", client=cl, cache=c_aid)
    assert err1 is not None and err1.error == "unexpected_pubchem_description_schema"
    assert c_aid.get_json("pubchem_aid_descr_v2", "aid_descr_v2:900") is None
    # Pre-seeded corrupt cache row is also rejected and refetched cleanly
    c_aid.set_json("pubchem_aid_descr_v2", "aid_descr_v2:900", {"aid": {"id": 900}, "name": "ALDH1A1", "target": ["corrupt_str"]})
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=good_aid))) as cl:
        conflicts2, err2 = prov.detect_target_annotation_conflicts(900, requested_uniprot="P12345", client=cl, cache=c_aid)
    assert err2 is None and conflicts2 == []

    # 2. rcsb_cocrystals_v6 rejects non-dict elements in ligands and refetches cleanly
    c_pdb = LitmusCache(tmp_path / "pdb_bad_cache.db")
    c_pdb.set_json("rcsb_cocrystals_v6", "P15428:all", {"ligands": ["not_a_dict"], "common_nondrug_ligands": [], "entries_checked": 1})
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(204))) as cl:
        ligs_clean, n_clean, errs_clean = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_pdb)
    assert not errs_clean and ligs_clean == [] and n_clean == 0

    # 3. triage_compound_batch skips target prefetch (0 HTTP calls) when all rows fail local pre-screening,
    #    and catches same-column _source_fields & unprefixed compound vs smiles conflicts
    http_calls: list[str] = []

    def _record_handler(req: httpx.Request) -> httpx.Response:
        http_calls.append(str(req.url))
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    with httpx.Client(transport=httpx.MockTransport(_record_handler)) as cl:
        tri_res = prov.triage_compound_batch(
            "P99999",
            [
                {"smiles": "CCO", "canonical_smiles": "c1ccccc1"},
                {"smiles": "CCO", "_source_fields": {"smiles": "c1ccccc1"}},
                {"compound": "CCO", "smiles": "c1ccccc1"},
                {"smiles": ""},
            ],
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=LitmusCache(tmp_path / "triage_zero_http.db"),
        )
    assert http_calls == []
    assert [it.verdict for it in tri_res.items] == ["HYGIENE_FAILED"] * 4
    assert tri_res.items[0].hygiene_reasons == ["conflicting_smiles_columns"]
    assert tri_res.items[1].hygiene_reasons == ["conflicting_smiles_columns"]
    assert tri_res.items[2].hygiene_reasons == ["conflicting_smiles_columns"]
    assert tri_res.items[3].hygiene_reasons == ["empty_query"]

    # 4. audit_compound_target fails closed on unresolved PDB ligand with missing SMILES and non-matching salt InChIKey
    free_smi = "CN(C)CCOC(c1ccccc1)c1ccccc1"
    free_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(free_smi)).upper()
    salt_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(free_smi + ".Cl")).upper()
    assert salt_ik != free_ik
    ident = ChemicalIdentity(
        query=f"smiles:{free_smi}",
        query_type="smiles",
        display_name="dph",
        raw_smiles=free_smi,
        parent_canonical_smiles=free_smi,
        parent_inchikey=free_ik,
        inchikey_connectivity=free_ik.split("-")[0],
        inchikey_stereo_layer=free_ik.split("-")[1],
        hygiene=evaluate_chemical_hygiene(free_smi),
    )
    c_salt = LitmusCache(tmp_path / "salt_pdb.db")
    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("T", "G", [], [], 0, [], [])),
        patch.object(
            prov,
            "fetch_pdb_cocrystals_for_uniprot",
            return_value=(
                [
                    {
                        "pdb_id": "1SLT",
                        "ccd_id": "SLT",
                        "smiles": None,
                        "inchikey": salt_ik,
                        "release_date": "2020-01-01",
                        "unresolved_reason": "missing_smiles",
                    }
                ],
                1,
                [],
            ),
        ),
    ):
        audit_res = prov.audit_compound_target(
            "P99999",
            ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))),
            cache=c_salt,
        )
    assert audit_res.coverage.direct_evidence_complete is False
    assert audit_res.coverage.complete is False
    assert audit_res.verdict == "INCOMPLETE_COVERAGE"

    # 5. find_tested_analogs validates min_tanimoto, max_results, max_pages at entry
    for bad_tan in (float("nan"), float("inf"), -0.1, 1.1, True):
        with pytest.raises(ValueError):
            prov.find_tested_analogs("P15428", ident, min_tanimoto=bad_tan)  # type: ignore[arg-type]
    for bad_int in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            prov.find_tested_analogs("P15428", ident, max_results=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            prov.find_tested_analogs("P15428", ident, max_pages=bad_int)  # type: ignore[arg-type]


def test_baselines_numpy_labels_inf_scores_and_homolog_edge_cases(tmp_path: Path) -> None:
    import numpy as np

    from litmus_bio.benchmark.baselines import (
        _is_valid_cached_pdb_payload,
        check_benchmark_shortcuts,
        evaluate_property_null_checks,
        evaluate_protein_blind_shortcut,
        stratify_by_pdb_similarity,
    )
    from litmus_bio.benchmark.leakage import _fetch_homolog_pre_cutoff_pdb_ligands

    smis = ["CCOc1ccccc1", "COc1ccccc1", "CCc1ccncc1", "CCCc1ccoc1"]
    # 1. NumPy integer labels accepted; bool / non-binary rejected; +-Inf scores rejected (NaN permitted)
    c_str = LitmusCache(tmp_path / "np_strat.db")
    c_str.set_json(
        "benchmark_pdb_v5",
        "pdb_pre_cutoff_v5:P15428:2023-06-01",
        {
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 0,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
    )
    strat_np = stratify_by_pdb_similarity(
        smis[:2],
        np.array([1, 0], dtype=np.int64),
        [float("nan"), 0.2],
        "P15428",
        n_boot=np.int64(10),  # type: ignore[arg-type]
        cache=c_str,
    )
    assert strat_np["coverage_complete"] is True
    for bad_score in (float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            stratify_by_pdb_similarity(smis[:2], [1, 0], [bad_score, 0.1], "P15428", n_boot=10, cache=c_str)

    prop_res = evaluate_property_null_checks(smis[:2], np.array([1, 0], dtype=np.int64), n_boot=10)
    assert "mw" in prop_res
    with pytest.raises(ValueError):
        evaluate_property_null_checks(smis[:2], [True, False], n_boot=10)

    panels = {
        "T1": [{"smiles": smis[0], "label": np.int64(1)}, {"smiles": smis[1], "label": np.int64(0)}],
        "T2": [{"smiles": smis[2], "label": np.int64(1)}, {"smiles": smis[3], "label": np.int64(0)}],
    }
    pb_ok = evaluate_protein_blind_shortcut(panels, n_boot=10)
    assert pb_ok["method"] == "leave_one_target_out_ecfp4_logreg_zero_scaffold_overlap"
    with pytest.raises(ValueError):
        evaluate_protein_blind_shortcut({"T1": [{"smiles": smis[0], "label": True}]}, n_boot=10)
    with pytest.raises(ValueError):
        evaluate_protein_blind_shortcut({"T1": [{"smiles": smis[0], "label": 2}]}, n_boot=10)
    chk_np = check_benchmark_shortcuts(
        [{"smiles": smis[0], "label": np.int64(1)}, {"smiles": smis[1], "label": np.int64(0)}],
        n_boot=10,
    )
    assert chk_np["n_compounds"] == 2

    assert (
        _is_valid_cached_pdb_payload(
            {
                "pre_cutoff_ligands": [],
                "pre_cutoff_exact_ligands": [],
                "post_cutoff_ligands": [],
                "unresolved_pre_cutoff_ligands": [{"pdb_id": "1BAD"}],
                "errors": [],
                "total_pdb_entries": 1,
            }
        )
        is False
    )

    # 2. Non-string model_preset raises ValueError (not AttributeError)
    with pytest.raises(ValueError):
        audit_training_leakage("P15428", [smis[0]], model_preset=123, include_homologs=False)  # type: ignore[arg-type]

    # 3. Lowercase/whitespace exclude_pdb_ids & lowercase uid normalize identically on live and cached calls
    lig_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    hom_transport = _build_mock_transport(
        same_search_ids=[],
        homolog_hits=[("1HMA_1", 0.95), ("1HMB_1", 0.90), ("1SAM_1", 0.99)],
        graphql_entries={
            "1HMA": _gql_entry("1HMA", "2020-01-01", "LA1", lig_smi, uniprot_acc="Q8VCC1"),
            "1HMB": _gql_entry("1HMB", "2020-01-01", "LB1", lig_smi, uniprot_acc="Q8VCC1"),
            "1SAM": _gql_entry("1SAM", "2020-01-01", "LS1", lig_smi, uniprot_acc="P15428"),
        },
    )
    c_case = LitmusCache(tmp_path / "hom_case.db")
    with httpx.Client(transport=hom_transport) as cl:
        live_res = _fetch_homolog_pre_cutoff_pdb_ligands(
            "p15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=2,
            exclude_pdb_ids={" 1hma "},
            client=cl,
            cache=c_case,
        )
        cached_res = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=2,
            exclude_pdb_ids={"1HMA"},
            client=cl,
            cache=c_case,
        )
    assert [x["pdb_id"] for x in live_res["pre_cutoff_ligands"]] == ["1HMB"]
    assert [x["pdb_id"] for x in cached_res["pre_cutoff_ligands"]] == ["1HMB"]
    assert live_res["omitted_by_cap"] == 0

    # 4. Homolog malformed polymer_entities & total_count=0 with non-empty result_set fail closed and do not cache
    def _bad_poly_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "2HOM_1", "sequence_identity": 0.85}]})
        bad_e = _gql_entry("2HOM", "2020-01-01", "LIG", lig_smi, uniprot_acc="Q8VCC1")
        bad_e["polymer_entities"] = [None]
        return httpx.Response(200, json={"data": {"entries": [bad_e]}})

    c_poly = LitmusCache(tmp_path / "hom_poly.db")
    with httpx.Client(transport=httpx.MockTransport(_bad_poly_handler)) as cl:
        r_poly = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_poly,
        )
    assert r_poly["succeeded_entries"] == 0
    assert any(f.error == "malformed_polymer_entity" for f in r_poly["failed"])
    assert c_poly.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    def _tc_zero_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        return httpx.Response(
            200,
            json={"total_count": 0, "result_set": [{"identifier": "2HOM_1", "sequence_identity": 0.85}]},
        )

    c_tc0 = LitmusCache(tmp_path / "hom_tc0.db")
    with httpx.Client(transport=httpx.MockTransport(_tc_zero_handler)) as cl:
        r_tc0 = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_tc0,
        )
    assert r_tc0["succeeded_entries"] == 0 and r_tc0["failed"]
    assert c_tc0.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    # 5. Custom same_target_fetcher with unresolved_pre_cutoff_ligands and errors=[] still yields complete=False
    rep_unres = audit_training_leakage(
        "P15428",
        [lig_smi],
        include_homologs=False,
        cache=LitmusCache(tmp_path / "custom_unres.db"),
        same_target_fetcher=lambda uid, cutoff_date, cache: {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [
                {"pdb_id": "1UNR", "comp_id": "UNR", "inchikey": None, "release_date": "2020-01-01", "reason": "missing_smiles"}
            ],
            "errors": [],
        },
    )
    assert rep_unres.coverage.complete is False
    assert rep_unres.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"


def test_dataset_sub_nm_url_within_page_max_records_and_cid_validation(tmp_path: Path) -> None:
    from litmus_bio.benchmark import dataset as ds

    real_client = httpx.Client

    def _make_client_factory(handler: Any) -> Any:
        def _factory(*args: Any, **kwargs: Any) -> httpx.Client:
            kwargs.pop("transport", None)
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        return _factory

    # 1. Sub-nM max_ic50_um URL preservation & within-page max_records slicing
    seen_urls: list[str] = []
    act_rows = [
        {
            "activity_id": 1,
            "molecule_chembl_id": "CHEMBL1",
            "assay_chembl_id": "CHEMBL_A1",
            "assay_type": "B",
            "standard_type": "IC50",
            "standard_relation": "=",
            "standard_value": "0.3",
            "canonical_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1",
        },
        {
            "activity_id": 2,
            "molecule_chembl_id": "CHEMBL2",
            "assay_chembl_id": "CHEMBL_A1",
            "assay_type": "B",
            "standard_type": "IC50",
            "standard_relation": "=",
            "standard_value": "0.4",
            "canonical_smiles": "COc1ccc(=O)n(-c2ccccc2)c1",
        },
    ]

    def _chembl_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if "/target.json" in str(req.url):
            return httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL100", "target_type": "SINGLE PROTEIN"}]})
        return httpx.Response(200, json={"activities": act_rows, "page_meta": {"next": None}})

    c_ds = LitmusCache(tmp_path / "ds_subnm.db")
    with patch.object(ds.httpx, "Client", _make_client_factory(_chembl_handler)):
        res_1 = ds.fetch_chembl_target_actives("P15428", cache=c_ds, max_ic50_um=0.0005, max_records=1)
        res_2 = ds.fetch_chembl_target_actives("P15428", cache=c_ds, max_ic50_um=20.0, max_records=5)
    act_urls = [u for u in seen_urls if "/activity.json" in u]
    assert any("standard_value__lte=0.5&limit=1&offset=0" in u for u in act_urls)
    assert any("standard_value__lte=20000&limit=5&offset=0" in u for u in act_urls)
    assert len(res_1) == 1
    assert len(res_2) == 2

    # 2. Float / non-positive CIDs rejected without cache poisoning in PubChem helpers
    c_cid = LitmusCache(tmp_path / "ds_cid.db")
    with patch.object(
        ds.httpx,
        "Client",
        _make_client_factory(
            lambda _r: httpx.Response(200, json={"PropertyTable": {"Properties": [{"CID": 123.5, "SMILES": "CCO"}]}})
        ),
    ):
        assert ds.batch_fetch_pubchem_props([123], cache=c_cid) == {}
    assert c_cid.get_json("pubchem_cid_props_v1", "123") is None

    for bad_sim_cids in ([123.5], [0], [-5]):
        c_s = LitmusCache(tmp_path / f"sim_{bad_sim_cids[0]}.db")
        with patch.object(
            ds.httpx,
            "Client",
            _make_client_factory(lambda _r, cs=bad_sim_cids: httpx.Response(200, json={"IdentifierList": {"CID": cs}})),
        ):
            assert ds.fetch_pubchem_similar_cids(42, cache=c_s) == []
        assert c_s.get_json("pubchem_sim2d_v1", "sim2d:42:65:400") is None


def test_cofactor_descriptor_fields_homolog_dates_and_deep_pdb_cache_validation(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark import leakage as lk

    atp_smi = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    atp_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(atp_smi)).upper()
    drug_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    drug_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(drug_smi)).upper()

    # 1. Malformed descriptor fields inside dict on ATP fail closed across all 3 PDB caches and recover
    bad_descs = [
        {"SMILES_stereo": 12345, "SMILES": None, "InChIKey": None},
        {"SMILES_stereo": ["CCO"], "SMILES": None, "InChIKey": None},
        {"SMILES_stereo": None, "SMILES": None, "InChIKey": 12345},
        {"SMILES_stereo": None, "SMILES": None, "InChIKey": {"k": "v"}},
        {"SMILES_stereo": "INVALID[[", "SMILES": None, "InChIKey": None},
    ]
    for idx, bad_desc in enumerate(bad_descs):
        repaired = {"ok": False}

        def _atp_field_handler(req: httpx.Request, bd: dict[str, Any] = bad_desc, st: dict[str, bool] = repaired) -> httpx.Response:
            if req.method == "GET":
                return httpx.Response(200, text=_SAMPLE_FASTA)
            body = json.loads(req.content)
            if "variables" in body:
                entries = [
                    {
                        "rcsb_id": pid,
                        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                        "polymer_entities": [
                            {
                                "rcsb_polymer_entity_container_identifiers": {
                                    "entity_id": "1",
                                    "reference_sequence_identifiers": [
                                        {"database_name": "UniProt", "database_accession": "P15428" if pid == "1ATP" else "Q8VCC1"}
                                    ],
                                }
                            }
                        ],
                        "nonpolymer_entities": [
                            {
                                "nonpolymer_comp": {
                                    "chem_comp": {"id": "ATP"},
                                    "rcsb_chem_comp_descriptor": (
                                        {"SMILES_stereo": atp_smi, "InChIKey": atp_ik} if st["ok"] else bd
                                    ),
                                }
                            }
                        ],
                    }
                    for pid in body["variables"]["ids"]
                ]
                return httpx.Response(200, json={"data": {"entries": entries}})
            if body.get("return_type") == "entry":
                return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1ATP"}]})
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "2ATP_1", "sequence_identity": 0.85}]})

        c_f = LitmusCache(tmp_path / f"atp_field_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_atp_field_handler)) as cl:
            r_bad = audit_training_leakage("P15428", [atp_smi], include_homologs=True, client=cl, cache=c_f)
            assert r_bad.coverage.complete is False
            assert c_f.get_json("rcsb_cocrystals_v6", "P15428:all") is None
            assert c_f.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None
            assert c_f.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none") is None
            repaired["ok"] = True
            r_ok = audit_training_leakage("P15428", [atp_smi], include_homologs=True, client=cl, cache=c_f)
            assert r_ok.coverage.complete is True
            assert r_ok.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"

    # 2. Homolog missing/invalid/post-cutoff release_date & non-mapping rows validated in audit_training_leakage
    def _same_empty(uid: str, cutoff_date: str, cache: LitmusCache) -> dict[str, Any]:
        return {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 0,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        }
    for bad_rel in (None, "01/01/2020"):
        hom_payload = {
            "pre_cutoff_ligands": [{"pdb_id": "2HOM", "comp_id": "DRG", "smiles": drug_smi, "release_date": bad_rel, "seq_identity": 0.9}],
            "pre_cutoff_exact_ligands": [{"pdb_id": "2HOM", "comp_id": "DRG", "smiles": drug_smi, "inchikey": drug_ik, "release_date": bad_rel, "seq_identity": 0.9}],
            "unresolved_pre_cutoff_ligands": [],
            "candidate_entries": 1,
            "attempted_entries": 1,
            "succeeded_entries": 1,
            "omitted_by_cap": 0,
            "pagination_caps_hit": [],
            "failed": [],
        }
        with patch.object(lk, "_fetch_homolog_pre_cutoff_pdb_ligands", return_value=hom_payload):
            rep = audit_training_leakage(
                "P15428",
                [drug_smi],
                cutoff_date="2023-06-01",
                include_homologs=True,
                cache=LitmusCache(tmp_path / f"hom_rel_{bad_rel}.db"),
                same_target_fetcher=_same_empty,
            )
        assert rep.coverage.complete is False
        assert rep.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"

    post_hom_payload = {
        "pre_cutoff_ligands": [{"pdb_id": "2PST", "comp_id": "DRG", "smiles": drug_smi, "release_date": "2025-01-01", "seq_identity": 0.9}],
        "pre_cutoff_exact_ligands": [{"pdb_id": "2PST", "comp_id": "DRG", "smiles": drug_smi, "inchikey": drug_ik, "release_date": "2025-01-01", "seq_identity": 0.9}],
        "unresolved_pre_cutoff_ligands": [],
        "candidate_entries": 1,
        "attempted_entries": 1,
        "succeeded_entries": 1,
        "omitted_by_cap": 0,
        "pagination_caps_hit": [],
        "failed": [],
    }
    with patch.object(lk, "_fetch_homolog_pre_cutoff_pdb_ligands", return_value=post_hom_payload):
        rep_post = audit_training_leakage(
            "P15428",
            [drug_smi],
            cutoff_date="2023-06-01",
            include_homologs=True,
            cache=LitmusCache(tmp_path / "hom_post.db"),
            same_target_fetcher=_same_empty,
        )
    assert rep_post.coverage.complete is True
    assert rep_post.items[0].leakage_class == "NOVEL_SCAFFOLD"

    # Non-mapping row from custom same_target_fetcher fails closed
    rep_nonmap = audit_training_leakage(
        "P15428",
        [drug_smi],
        include_homologs=False,
        cache=LitmusCache(tmp_path / "nonmap.db"),
        same_target_fetcher=lambda uid, cutoff_date, cache: {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": ["not_a_dict"],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
    )
    assert rep_nonmap.coverage.complete is False
    assert any(f.error == "malformed_ligand_row_non_mapping" for f in rep_nonmap.coverage.failed_queries)

    # 3. Deep cache-read row validation rejects corrupt dicts across all 3 PDB caches
    c_deep = LitmusCache(tmp_path / "deep_cache.db")
    c_deep.set_json(
        "rcsb_cocrystals_v6",
        "P15428:all",
        {
            "ligands": [{"pdb_id": "1BAD", "ccd_id": "LIG", "smiles": drug_smi, "release_date": "2020-01-01", "unresolved_reason": "missing_smiles"}],
            "common_nondrug_ligands": [],
            "entries_checked": 1,
        },
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(204))) as cl:
        ligs_r, n_r, errs_r = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_deep)
    assert not errs_r and ligs_r == [] and n_r == 0

    assert bl._is_valid_cached_pdb_payload(
        {
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [{"bad": 1}],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
        cutoff_date="2023-06-01",
    ) is False
    assert lk._is_valid_cached_homolog_payload(
        {
            "pre_cutoff_ligands": [{"pdb_id": "2PST", "comp_id": "LIG", "smiles": drug_smi, "release_date": "2025-01-01", "seq_identity": 0.9}],
            "pre_cutoff_exact_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "candidate_entries": 1,
            "attempted_entries": 1,
            "succeeded_entries": 1,
        },
        cutoff_date="2023-06-01",
    ) is False


def test_homolog_seq_identity_polymer_accession_empty_prefix_and_oversized_search(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark.leakage import _fetch_homolog_pre_cutoff_pdb_ligands

    drug_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"

    # 1. Non-finite / out-of-range / bool / non-numeric sequence_identity fails closed without caching
    for idx, bad_sid in enumerate((float("nan"), float("inf"), -0.1, 250.0, True, "0.9")):
        def _bad_sid_handler(req: httpx.Request, sid_val: Any = bad_sid) -> httpx.Response:
            if req.method == "GET":
                return httpx.Response(200, text=_SAMPLE_FASTA)
            payload_bytes = json.dumps(
                {"total_count": 1, "result_set": [{"identifier": "2SID_1", "sequence_identity": sid_val}]}
            ).encode()
            return httpx.Response(200, content=payload_bytes, headers={"content-type": "application/json"})

        c_sid = LitmusCache(tmp_path / f"sid_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_bad_sid_handler)) as cl:
            res_sid = _fetch_homolog_pre_cutoff_pdb_ligands(
                "P15428",
                cutoff_date="2023-06-01",
                min_seq_identity=0.70,
                max_homolog_entries=10,
                exclude_pdb_ids=set(),
                client=cl,
                cache=c_sid,
            )
        assert res_sid["succeeded_entries"] == 0
        assert any(f.error == "malformed_search_hit_sequence_identity" for f in res_sid["failed"])
        assert c_sid.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    # 2. Non-string database_accession in polymer_entities fails closed and never leaks same-UniProt entry
    def _bad_acc_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if "variables" not in body:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1SAM_1", "sequence_identity": 0.99}]})
        ent = _gql_entry("1SAM", "2020-01-01", "DRG", drug_smi, uniprot_acc="P15428")
        ent["polymer_entities"][0]["rcsb_polymer_entity_container_identifiers"]["reference_sequence_identifiers"] = [
            {"database_name": "UniProt", "database_accession": ["P15428"]}
        ]
        return httpx.Response(200, json={"data": {"entries": [ent]}})

    c_acc = LitmusCache(tmp_path / "bad_acc.db")
    with httpx.Client(transport=httpx.MockTransport(_bad_acc_handler)) as cl:
        res_acc = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_acc,
        )
    assert res_acc["succeeded_entries"] == 0 and res_acc["pre_cutoff_ligands"] == []
    assert any(f.error == "malformed_polymer_entity" for f in res_acc["failed"])
    assert c_acc.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    # 3. Empty "_1" prefix fails closed without caching
    def _empty_prefix_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "_1", "sequence_identity": 0.9}]})

    c_ep = LitmusCache(tmp_path / "empty_prefix.db")
    with httpx.Client(transport=httpx.MockTransport(_empty_prefix_handler)) as cl:
        res_ep = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_ep,
        )
    assert res_ep["succeeded_entries"] == 0
    assert any(f.error == "malformed_search_hit_missing_identifier" for f in res_ep["failed"])
    assert c_ep.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    # 4. Oversized duplicate result_set (total_count=1 with 2 duplicate hits) fails closed in both provenance & leakage
    def _oversized_same(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1AAA"}, {"identifier": "1AAA"}]})

    c_os = LitmusCache(tmp_path / "oversized_same.db")
    with httpx.Client(transport=httpx.MockTransport(_oversized_same)) as cl:
        _, n_os, errs_os = prov.fetch_pdb_cocrystals_for_uniprot("P15428", client=cl, cache=c_os)
    assert n_os == 0 and any("duplicate_or_oversized_search_result_set" in e.error for e in errs_os)
    assert c_os.get_json("rcsb_cocrystals_v6", "P15428:all") is None

    def _oversized_hom(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SAMPLE_FASTA)
        return httpx.Response(
            200,
            json={"total_count": 1, "result_set": [{"identifier": "2AAA_1", "sequence_identity": 0.9}, {"identifier": "2AAA_1", "sequence_identity": 0.9}]},
        )

    c_oh = LitmusCache(tmp_path / "oversized_hom.db")
    with httpx.Client(transport=httpx.MockTransport(_oversized_hom)) as cl:
        res_oh = _fetch_homolog_pre_cutoff_pdb_ligands(
            "P15428",
            cutoff_date="2023-06-01",
            min_seq_identity=0.70,
            max_homolog_entries=10,
            exclude_pdb_ids=set(),
            client=cl,
            cache=c_oh,
        )
    assert res_oh["succeeded_entries"] == 0
    assert any("duplicate_or_oversized_search_result_set" in e.error for e in res_oh["failed"])
    assert c_oh.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None


def test_pubchem_schema_unicode_digits_dataset_pagination_whitespace_contacts_and_sdk_bounds(tmp_path: Path) -> None:
    import numpy as np

    from litmus_bio.audit import pdb_contacts as pc
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark import dataset as ds
    from litmus_bio.config import convert_potency_to_um, validate_finite_float

    # 1. pubchem_aid_descr_v2 rejects malformed description/protocol/aid_source on both write & read, and bool mol_id
    c_aid = LitmusCache(tmp_path / "aid_schema.db")
    c_aid.set_json(
        "uniprot_xrefs_v2",
        "P12345",
        {"uniprot_id": "P12345", "full_name": "T", "gene_names": ["ALDH1A1"], "refseq_proteins": [], "pdb_ids": []},
    )
    bad_descr_payload = {
        "PC_AssayContainer": [
            {
                "assay": {
                    "descr": {
                        "aid": {"id": 911},
                        "name": "ALDH1A1 assay",
                        "description": "AlphaScreen string instead of list",
                        "protocol": "Protocol string instead of list",
                        "aid_source": "not-a-dict",
                        "target": [],
                    }
                }
            }
        ]
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=bad_descr_payload))) as cl:
        _, err_bad_d = prov.detect_target_annotation_conflicts(911, requested_uniprot="P12345", client=cl, cache=c_aid)
    assert err_bad_d is not None and err_bad_d.error == "unexpected_pubchem_description_schema"
    assert c_aid.get_json("pubchem_aid_descr_v2", "aid_descr_v2:911") is None

    good_descr_payload = {
        "PC_AssayContainer": [
            {
                "assay": {
                    "descr": {
                        "aid": {"id": 911},
                        "name": "ALDH1A1 assay",
                        "description": ["AlphaScreen bead-based luminescence"],
                        "protocol": ["Standard AlphaScreen protocol"],
                        "aid_source": {"db": {"name": "ChEMBL", "source_id": {"str": "CHEMBL999"}}},
                        "target": [{"mol_id": True, "name": "ALDH1A1"}],
                    }
                }
            }
        ]
    }
    c_aid.set_json(
        "pubchem_aid_descr_v2",
        "aid_descr_v2:911",
        {"aid": {"id": 911}, "name": "ALDH1A1 assay", "description": "bad", "target": []},
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=good_descr_payload))) as cl:
        conflicts_ok, err_ok = prov.detect_target_annotation_conflicts(911, requested_uniprot="P12345", client=cl, cache=c_aid)
    assert err_ok is None and conflicts_ok == []
    assert prov._is_valid_pubchem_aid_descr(c_aid.get_json("pubchem_aid_descr_v2", "aid_descr_v2:911"), 911) is True

    # 2. Unicode superscript "²" never crashes with ValueError; _resolve_target_metadata rejects float/negative AIDs
    assert prov._extract_pubchem_descr_aid({"aid": {"id": "²"}}) is None
    real_client = httpx.Client

    def _mk_client(handler: Any) -> Any:
        def _f(*args: Any, **kwargs: Any) -> httpx.Client:
            kwargs.pop("transport", None)
            return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        return _f

    c_sup = LitmusCache(tmp_path / "sup.db")
    with patch.object(
        ds.httpx,
        "Client",
        _mk_client(lambda _r: httpx.Response(200, json={"PropertyTable": {"Properties": [{"CID": "²", "SMILES": "CCO"}]}})),
    ):
        assert ds.batch_fetch_pubchem_props([42], cache=c_sup) == {}
    assert c_sup.get_json("pubchem_cid_props_v1", "42") is None

    with patch.object(
        ds.httpx,
        "Client",
        _mk_client(lambda _r: httpx.Response(200, json={"IdentifierList": {"CID": ["²"]}})),
    ):
        assert ds.fetch_pubchem_similar_cids(42, cache=c_sup) == []
    assert c_sup.get_json("pubchem_sim2d_v1", "sim2d:42:65:400") is None

    c_tm = LitmusCache(tmp_path / "bad_target_meta.db")
    c_tm.set_json(
        "uniprot_xrefs_v2",
        "P88888",
        {"uniprot_id": "P88888", "full_name": "Target", "gene_names": ["TGT8"], "refseq_proteins": [], "pdb_ids": []},
    )

    def _bad_meta_handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "/target.json" in u:
            return httpx.Response(200, json={"targets": []})
        if "/aids/JSON" in u:
            return httpx.Response(200, json={"IdentifierList": {"AID": [123.5, -5]}})
        if "esearch.fcgi" in u:
            return httpx.Response(200, json={"esearchresult": {"count": "1", "idlist": ["²"]}})
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    with httpx.Client(transport=httpx.MockTransport(_bad_meta_handler)) as cl:
        _, _, _, dyn_aids, _, _, tm_failed = prov._resolve_target_metadata(" p88888 ", client=cl, cache=c_tm)
    assert dyn_aids == [] and tm_failed
    assert c_tm.get_json("target_meta_v7", "P88888:homo sapiens") is None

    # 3. dataset.py max_ic50_um overflow raises ValueError & empty page with truthy next never caches truncated list
    with pytest.raises(ValueError, match="overflow"):
        ds.fetch_chembl_target_actives("P15428", cache=c_sup, max_ic50_um=1e307)

    page_calls = {"n": 0}
    act_row = {
        "activity_id": 1,
        "molecule_chembl_id": "CHEMBL1",
        "assay_chembl_id": "CHEMBL_A1",
        "assay_type": "B",
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": "50.0",
        "canonical_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1",
    }

    def _trunc_chembl_handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "/target.json" in u:
            return httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL100", "target_type": "SINGLE PROTEIN"}]})
        page_calls["n"] += 1
        if page_calls["n"] == 1:
            return httpx.Response(200, json={"activities": [act_row], "page_meta": {"next": "/activity.json?offset=1"}})
        return httpx.Response(200, json={"activities": [], "page_meta": {"next": "/activity.json?offset=2"}})

    c_trunc = LitmusCache(tmp_path / "ds_trunc.db")
    with patch.object(ds.httpx, "Client", _mk_client(_trunc_chembl_handler)):
        res_trunc = ds.fetch_chembl_target_actives("P15428", cache=c_trunc, max_ic50_um=20.0, max_records=10)
    assert len(res_trunc) == 1
    assert c_trunc.get_json("benchmark_chembl", "chembl_actives_v3:P15428:20.0:10") is None

    # 4. triage_compound_batch whitespace primary column fallback & uniprot_id strip/upper normalization
    seen_rcsb_uid: list[str] = []

    def _uid_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_rcsb_uid.append(body["query"]["parameters"]["value"])
        return httpx.Response(204)

    c_uid = LitmusCache(tmp_path / "uid_norm.db")
    with httpx.Client(transport=httpx.MockTransport(_uid_handler)) as cl:
        prov.fetch_pdb_cocrystals_for_uniprot(" p15428 ", client=cl, cache=c_uid)
    assert seen_rcsb_uid == ["P15428"]
    assert c_uid.get_json("rcsb_cocrystals_v6", "P15428:all") is not None
    with pytest.raises(ValueError, match="uniprot_id"):
        prov.fetch_pdb_cocrystals_for_uniprot("   ", client=object(), cache=c_uid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="uniprot_id"):
        prov.audit_compound_target("   ", "CCO", cache=c_uid)

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}}))
    ) as cl:
        tri_ws = prov.triage_compound_batch(
            " p99999 ",
            [
                {"smiles": "   ", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
                {"query": "   ", "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"},
            ],
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=LitmusCache(tmp_path / "ws_triage.db"),
        )
    assert tri_ws.uniprot_id == "P99999"
    assert tri_ws.items[0].input_query == "smiles:CC(=O)Oc1ccccc1C(=O)O"
    assert tri_ws.items[1].input_query == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert all("empty_query" not in it.hygiene_reasons for it in tri_ws.items)

    # 5. pdb_contacts.py 5.0004 A precision alignment (never DIRECT_CHAIN_CONTACT with empty chains)
    def _make_dist_cif(z_coord: float) -> bytes:
        return (
            "data_1TST\n"
            "_entry.id 1TST\n"
            "loop_\n_entity.id\n_entity.type\n1 polymer\n2 non-polymer\n"
            "loop_\n_struct_ref.id\n_struct_ref.entity_id\n_struct_ref.db_name\n_struct_ref.pdbx_db_accession\n"
            "1 1 UNP P15428\n"
            "loop_\n_struct_ref_seq.align_id\n_struct_ref_seq.ref_id\n_struct_ref_seq.pdbx_strand_id\n"
            "_struct_ref_seq.seq_align_beg\n_struct_ref_seq.seq_align_end\n1 1 A 1 1\n"
            "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n"
            "_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 C CA . ALA A 1 1 0.0000 0.0000 0.0000 1.00 20.00 1 ALA A CA 1\n"
            f"HETATM 2 C C1 . LIG B 2 . 0.0000 0.0000 {z_coord:.4f} 1.00 20.00 101 LIG B C1 1\n"
        ).encode()

    cls_far, d_far, ch_far, elig_far, _, err_far = pc.compute_pdb_contact_from_cif_bytes(
        _make_dist_cif(5.0004), pdb_id="1TST", ligand_comp_id="LIG", requested_uniprot="P15428", cutoff_angstrom=5.0
    )
    assert err_far is None and cls_far == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN"
    assert d_far == pytest.approx(5.0004) and ch_far == [] and elig_far is False

    cls_near, d_near, ch_near, elig_near, _, err_near = pc.compute_pdb_contact_from_cif_bytes(
        _make_dist_cif(5.0000), pdb_id="1TST", ligand_comp_id="LIG", requested_uniprot="P15428", cutoff_angstrom=5.0
    )
    assert err_near is None and cls_near == "DIRECT_CHAIN_CONTACT"
    assert d_near == pytest.approx(5.0) and ch_near == ["A"] and elig_near is True

    # 6. SDK boundary guards: baselines length mismatch, config ndarray/bool arrays, leakage dict model_score
    smis2 = ["c1ccccc1", "c1ccncc1"]
    with pytest.raises(ValueError, match="length"):
        bl.evaluate_scaffold_split_ecfp4_baselines(smis2, [1, 0, 1, 0], n_folds=2, n_boot=5)
    with pytest.raises(ValueError, match="length"):
        bl.evaluate_property_null_checks(smis2, [1, 0, 1], n_boot=5)
    with pytest.raises(ValueError, match="length"):
        bl.score_with_frozen_reference_shortcut_detector(smis2, [1, 0, 1], n_boot=5)
    with pytest.raises(ValueError, match="length"):
        bl.assign_murcko_scaffold_folds(smis2, [1, 0, 1], n_folds=2)

    for bad_arr in (np.array(True), np.array(False), np.array(1.5)):
        with pytest.raises(ValueError):
            validate_finite_float(bad_arr)  # type: ignore[arg-type]
        assert convert_potency_to_um(bad_arr, "nM") is None

    with pytest.raises(ValueError, match="model_score"):
        audit_training_leakage(
            "P15428",
            [{"smiles": "Cc1ccc(=O)n(-c2ccccc2)c1", "label": 1, "model_score": {"a": 1}}],
            include_homologs=False,
        )
    with pytest.raises(ValueError, match="model_score"):
        audit_training_leakage(
            "P15428",
            [{"smiles": "Cc1ccc(=O)n(-c2ccccc2)c1", "label": 1, "model_score": np.array(True)}],
            include_homologs=False,
        )


def test_cofactor_inchikey_and_corrupt_smiles_cache_validation(tmp_path: Path) -> None:
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark import leakage as lk
    from litmus_bio.chem.identity import ChemicalIdentity, evaluate_chemical_hygiene

    atp_smi = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    atp_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(atp_smi)).upper()
    drug_smi = "CC(=O)Nc1ccc(OC)cc1"
    drug_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(drug_smi)).upper()

    # 1. Malformed non-empty string InChIKey on ATP with SMILES=None fails closed, stays uncached, and recovers
    repaired = {"flag": False}

    def _atp_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "search.rcsb.org" in url:
            return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "1ATP"}]})
        if "data.rcsb.org/graphql" in url:
            desc = (
                {"SMILES_stereo": atp_smi, "SMILES": atp_smi, "InChIKey": atp_ik}
                if repaired["flag"]
                else {"SMILES_stereo": None, "SMILES": None, "InChIKey": "NOT-A-VALID-INCHIKEY"}
            )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "1ATP",
                                "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                                "rcsb_entry_info": {"resolution_combined": [1.8]},
                                "nonpolymer_entities": [
                                    {
                                        "nonpolymer_comp": {
                                            "chem_comp": {"id": "ATP", "name": "ATP"},
                                            "rcsb_chem_comp_descriptor": desc,
                                        }
                                    }
                                ],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    c_atp = LitmusCache(tmp_path / "atp_ik.db")
    with httpx.Client(transport=httpx.MockTransport(_atp_handler)) as cl:
        rep_bad = audit_training_leakage("P15428", [atp_smi], include_homologs=False, client=cl, cache=c_atp)
        assert rep_bad.coverage.complete is False
        assert rep_bad.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
        assert c_atp.get_json("rcsb_cocrystals_v6", "P15428:all") is None
        assert c_atp.get_json("benchmark_pdb_v5", "pdb_pre_cutoff_v5:P15428:2023-06-01") is None

        repaired["flag"] = True
        rep_ok = audit_training_leakage("P15428", [atp_smi], include_homologs=False, client=cl, cache=c_atp)
        assert rep_ok.coverage.complete is True
        assert rep_ok.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
        assert c_atp.get_json("rcsb_cocrystals_v6", "P15428:all") is not None

    # 2. Corrupt cached unparseable SMILES across all 3 PDB caches + corrupt cached FASTA are rejected & refetched
    assert not prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [{"pdb_id": "1BAD", "ccd_id": "DRG", "smiles": "INVALID[[", "inchikey": None, "release_date": "2020-01-01", "unresolved_reason": None}],
            "common_nondrug_ligands": [],
            "entries_checked": 1,
        }
    )
    assert not prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [],
            "common_nondrug_ligands": [{"pdb_id": "1ATP", "ccd_id": "ATP", "smiles": None, "inchikey": "NOT-AN-INCHIKEY", "release_date": "2020-01-01", "unresolved_reason": None}],
            "entries_checked": 1,
        }
    )
    assert prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [],
            "common_nondrug_ligands": [{"pdb_id": "1ATP", "ccd_id": "ATP", "smiles": None, "inchikey": atp_ik, "release_date": "2020-01-01", "unresolved_reason": None}],
            "entries_checked": 1,
        }
    )
    assert not bl._is_valid_cached_pdb_payload(
        {
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [{"pdb_id": "1BAD", "comp_id": "DRG", "smiles": "INVALID[[", "release_date": "2020-01-01"}],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
        cutoff_date="2023-06-01",
    )
    assert not bl._is_valid_cached_pdb_payload(
        {
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [{"pdb_id": "1BAD", "comp_id": "EOH", "smiles": "INVALID[[", "inchikey": None, "release_date": "2020-01-01"}],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
        cutoff_date="2023-06-01",
    )
    assert not lk._is_valid_cached_homolog_payload(
        {
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [{"pdb_id": "2BAD", "comp_id": "EOH", "smiles": "INVALID[[", "inchikey": None, "release_date": "2020-01-01", "seq_identity": 0.9}],
            "unresolved_pre_cutoff_ligands": [],
            "candidate_entries": 1,
            "attempted_entries": 1,
            "succeeded_entries": 1,
        },
        cutoff_date="2023-06-01",
    )

    c_fa = LitmusCache(tmp_path / "fa_corrupt.db")
    c_fa.set_json("uniprot_fasta_v2", "P15428", {"accession": "P15428", "sequence": "<html>503</html>"})
    good_fa = ">sp|P15428|PGDH_HUMAN\nMHVNGKVALVTGAAQGIGRAFAEALLLKGA\n"
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=good_fa))) as cl:
        seq, fa_err = lk._fetch_uniprot_fasta_sequence("P15428", client=cl, cache=c_fa)
    assert fa_err is None and seq == "MHVNGKVALVTGAAQGIGRAFAEALLLKGA"

    # 3. Custom same_target_fetcher with unparseable pre_cutoff_exact_ligands fails closed
    rep_custom = audit_training_leakage(
        "P15428",
        ["CCO"],
        include_homologs=False,
        same_target_fetcher=lambda _u, **_kw: {
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [{"pdb_id": "1BAD", "comp_id": "EOH", "smiles": "INVALID[[", "inchikey": None, "release_date": "2020-01-01"}],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
    )
    assert rep_custom.coverage.complete is False
    assert rep_custom.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"

    # 4. stratify_by_pdb_similarity flags coverage failure on unparseable pre_cutoff_ligands SMILES
    with patch.object(
        bl,
        "fetch_pre_cutoff_pdb_ligands",
        return_value={
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [{"pdb_id": "1BAD", "comp_id": "DRG", "smiles": "INVALID[[", "release_date": "2020-01-01"}],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
    ):
        strat = bl.stratify_by_pdb_similarity(
            [drug_smi, "Cc1ccc(=O)n(-c2ccccc2)c1"], [1, 0], [0.9, 0.1], "P15428", n_boot=5
        )
    assert strat["coverage_complete"] is False
    assert strat["errors"]

    # 5. find_tested_analogs fails closed when PDB ligand SMILES fails to parse even if unresolved_reason is None
    ident = ChemicalIdentity(
        query=drug_smi,
        query_type="smiles",
        display_name="probe",
        raw_smiles=drug_smi,
        parent_canonical_smiles=drug_smi,
        parent_inchikey=drug_ik,
        inchikey_connectivity=drug_ik[:14],
        inchikey_stereo_layer=drug_ik.split("-")[1],
        hygiene=evaluate_chemical_hygiene(drug_smi),
    )
    c_fa2 = LitmusCache(tmp_path / "analogs_pdb_bad.db")
    c_fa2.set_json(
        "target_meta_v7",
        "P15428:homo sapiens",
        {"target_name": "T", "gene_symbol": "G", "chembl_targets": [], "dynamic_pubchem_aids": [], "omitted_aids_count": 0, "pagination_caps": []},
    )
    with patch.object(
        prov,
        "fetch_pdb_cocrystals_for_uniprot",
        return_value=([{"pdb_id": "1BAD", "ccd_id": "DRG", "smiles": "INVALID[[", "unresolved_reason": None}], 1, []),
    ):
        _, cov_bad_pdb = prov.find_tested_analogs("P15428", ident, cache=c_fa2)
    assert cov_bad_pdb.complete is False
    assert any("unparseable_pdb_ligand_smiles" in f.error for f in cov_bad_pdb.failed_queries)


def test_leakage_container_polymer_and_services_guards(tmp_path: Path) -> None:
    from litmus_bio.benchmark import leakage as lk

    drug_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"

    # 1. Non-iterable / malformed same_info containers fail closed without TypeError/ValueError/ValidationError
    base_same = {
        "total_pdb_entries": 0,
        "pre_cutoff_ligands": [],
        "pre_cutoff_exact_ligands": [],
        "post_cutoff_ligands": [],
        "unresolved_pre_cutoff_ligands": [],
        "errors": [],
    }
    for key, bad_val in (
        ("pre_cutoff_ligands", 123),
        ("pre_cutoff_exact_ligands", True),
        ("post_cutoff_ligands", 123),
        ("post_cutoff_ligands", "not_a_list"),
        ("unresolved_pre_cutoff_ligands", 123),
        ("errors", "not_a_list"),
        ("total_pdb_entries", "bad"),
        ("total_pdb_entries", True),
        ("total_pdb_entries", -1),
    ):
        payload = dict(base_same)
        payload[key] = bad_val
        rep = audit_training_leakage(
            "P15428",
            [drug_smi],
            include_homologs=False,
            same_target_fetcher=lambda _u, p=payload, **_kw: p,
        )
        assert rep.coverage.complete is False, f"Expected fail-closed for {key}={bad_val!r}"
        assert rep.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"

    # 2. Homolog GraphQL omitting / nulling / emptying polymer_entities fails closed & never caches
    for mode in ("omitted", "none", "empty"):
        def _poly_handler(req: httpx.Request, m: str = mode) -> httpx.Response:
            url = str(req.url)
            if "rest.uniprot.org" in url:
                return httpx.Response(200, text=">sp|P15428|PGDH_HUMAN\nMHVNGKVALVTGAAQGIGRAFAEALLLKGA\n")
            if "search.rcsb.org" in url:
                return httpx.Response(
                    200,
                    json={"total_count": 1, "result_set": [{"identifier": "1SAM_1", "sequence_identity": 1.0}]},
                )
            if "data.rcsb.org/graphql" in url:
                ent = _gql_entry("1SAM", "2020-01-01", "DRG", drug_smi, uniprot_acc="P15428")
                if m == "omitted":
                    del ent["polymer_entities"]
                elif m == "none":
                    ent["polymer_entities"] = None
                else:
                    ent["polymer_entities"] = []
                return httpx.Response(200, json={"data": {"entries": [ent]}})
            return httpx.Response(404)

        c_p = LitmusCache(tmp_path / f"poly_{mode}.db")
        with httpx.Client(transport=httpx.MockTransport(_poly_handler)) as cl:
            res_p = lk._fetch_homolog_pre_cutoff_pdb_ligands(
                "P15428",
                cutoff_date="2023-06-01",
                min_seq_identity=0.7,
                max_homolog_entries=10,
                exclude_pdb_ids=set(),
                client=cl,
                cache=c_p,
            )
        if mode in ("none", "empty"):
            assert res_p["failed"] and res_p["pre_cutoff_ligands"] == []
        assert c_p.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:10:none") is None

    # 3. Malformed nested services/nodes/match_context in search hits fail closed
    for bad_hit in (
        {"services": ["bad"]},
        {"services": [{"nodes": "bad"}]},
        {"services": [{"nodes": ["bad"]}]},
        {"services": [{"nodes": [{"match_context": "bad"}]}]},
        {"services": [{"nodes": [{"match_context": ["bad"]}]}]},
    ):
        sid_val, sid_err = lk._extract_hit_seq_identity(bad_hit)
        assert sid_val is None and sid_err == "malformed_search_hit_sequence_identity"


def test_provenance_dataset_and_boundary_hardening(tmp_path: Path) -> None:
    import gzip

    import numpy as np

    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark import dataset as ds
    from litmus_bio.chem.identity import ChemicalIdentity, evaluate_chemical_hygiene
    from litmus_bio.config import convert_potency_to_um, validate_finite_float

    smi = "CC(=O)Oc1ccccc1C(=O)OC"
    ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smi)).upper()
    ident = ChemicalIdentity(
        query=smi,
        query_type="smiles",
        display_name="probe",
        raw_smiles=smi,
        parent_canonical_smiles=smi,
        parent_inchikey=ik,
        inchikey_connectivity=ik[:14],
        inchikey_stereo_layer=ik.split("-")[1],
        chembl_id="CHEMBL1",
        related_chembl_ids=["CHEMBL1"],
        hygiene=evaluate_chemical_hygiene(smi),
    )

    # 1. find_tested_analogs rejects non-string canonical_smiles without poisoning cache or crashing, and recovers
    act_state = {"calls": 0, "repaired": False}

    def _analog_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/activity.json" in url:
            act_state["calls"] += 1
            return httpx.Response(
                200,
                json={
                    "activities": [
                        {
                            "activity_id": 501,
                            "target_chembl_id": "CHEMBL_T5",
                            "molecule_chembl_id": "CHEMBL_M1",
                            "assay_chembl_id": "CHEMBL_A1",
                            "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)OCC" if act_state["repaired"] else 12345,
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "not_a_number",
                            "standard_units": "nM",
                            "pchembl_value": "7.0",
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        return httpx.Response(204)

    c_an = LitmusCache(tmp_path / "analogs_non_str.db")
    c_an.set_json(
        "target_meta_v7",
        "P99995:homo sapiens",
        {"target_name": "T", "gene_symbol": "G", "chembl_targets": ["CHEMBL_T5"], "dynamic_pubchem_aids": [], "omitted_aids_count": 0, "pagination_caps": []},
    )
    c_an.set_json("rcsb_cocrystals_v6", "P99995:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
    with httpx.Client(transport=httpx.MockTransport(_analog_handler)) as cl:
        _, cov1 = prov.find_tested_analogs("P99995", ident, min_tanimoto=0.3, client=cl, cache=c_an)
        assert cov1.complete is False
        assert c_an.get_json("chembl_target_acts_v4", "chembl_target_acts_v4:CHEMBL_T5:4") is None

        # Pre-poison cache with non-string smiles -> rejected and refetched cleanly after repair
        c_an.set_json(
            "chembl_target_acts_v4",
            "chembl_target_acts_v4:CHEMBL_T5:4",
            {"acts": [{"smiles": 12345}], "capped": None, "omitted": 0},
        )
        act_state["repaired"] = True
        analogs2, cov2 = prov.find_tested_analogs("P99995", ident, min_tanimoto=0.3, client=cl, cache=c_an)
        assert cov2.complete is True and act_state["calls"] == 2
        assert len(analogs2) == 1 and analogs2[0].ac50_um is None

    # 2. audit_compound_target preserves explicit invalid standard_value (never falls through to pchembl_value)
    c_aud = LitmusCache(tmp_path / "aud_pot.db")
    c_aud.set_json(
        "target_meta_v7",
        "P99996:homo sapiens",
        {"target_name": "T", "gene_symbol": "G", "chembl_targets": ["CHEMBL_T6"], "dynamic_pubchem_aids": [], "omitted_aids_count": 0, "pagination_caps": []},
    )
    c_aud.set_json("rcsb_cocrystals_v6", "P99996:all", {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
    c_aud.set_json(
        "bindingdb_uniprot_v3",
        "bdb:P99996:10000000",
        {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "activities": [
                        {
                            "activity_id": "1",
                            "assay_chembl_id": "CHEMBL_A1",
                            "molecule_chembl_id": "CHEMBL1",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": "not_a_number",
                            "standard_units": "nM",
                            "pchembl_value": "7.0",
                        },
                        {
                            "activity_id": "2",
                            "assay_chembl_id": "CHEMBL_A2",
                            "molecule_chembl_id": "CHEMBL1",
                            "standard_type": "IC50",
                            "standard_relation": "=",
                            "standard_value": True,
                            "standard_units": "nM",
                            "pchembl_value": "7.0",
                        },
                    ],
                    "page_meta": {"total_count": 2, "next": None},
                },
            )
        )
    ) as cl:
        aud = prov.audit_compound_target(
            "P99996", ident, include_interference=False, include_analogs=False, client=cl, cache=c_aud
        )
    assert len(aud.evidence_records) == 2 and all(ev.ac50_um is None for ev in aud.evidence_records)

    # 3. load_pubchem_aid_by_cid & _parse_cached_aid_by_cid reject float/neg/zero/non-ASCII/Infinity CIDs
    aid_dir = tmp_path / "aid_cid_checks"
    aid_dir.mkdir()
    for aid_num, body_bytes in (
        (
            90001,
            json.dumps(
                {
                    "Table": {
                        "Columns": {"Column": ["SID", "CID", "Activity Outcome"]},
                        "Row": [
                            {"Cell": ["1", 123.5, "Active"]},
                            {"Cell": ["2", -5, "Active"]},
                            {"Cell": ["3", 0, "Active"]},
                            {"Cell": ["4", "\u0662\u0663", "Active"]},
                        ],
                    }
                }
            ).encode("utf-8"),
        ),
        (
            90002,
            b'{"Table":{"Columns":{"Column":["SID","CID","Activity Outcome"]},"Row":[{"Cell":["1",Infinity,"Active"]}]}}',
        ),
    ):
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r, b=body_bytes: httpx.Response(200, content=b, headers={"content-type": "application/json"})
            )
        ) as cl:
            tbl_bad, err_bad = prov.load_pubchem_aid_by_cid(aid_num, client=cl, cache_dir=aid_dir)
        assert tbl_bad is None and err_bad is not None
        assert not (aid_dir / f"aid_{aid_num}_by_cid.json.gz").exists()

    poison_gz = aid_dir / "aid_90003_by_cid.json.gz"
    poison_gz.write_bytes(gzip.compress(json.dumps({"-5": [{"sid": "1"}], "0": [{"sid": "2"}]}).encode("utf-8")))
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as cl:
        tbl_p, err_p = prov.load_pubchem_aid_by_cid(90003, client=cl, cache_dir=aid_dir)
    assert tbl_p is None and err_p is not None and not poison_gz.exists()

    # 4. _is_valid_pubchem_aid_descr & detect_target_annotation_conflicts reject bool/negative/uncached-0 AIDs,
    #    and _resolve_target_metadata handles CIDCountAll=Infinity without OverflowError
    assert not prov._is_valid_pubchem_aid_descr({"aid": {"id": 1}}, True)  # type: ignore[arg-type]
    assert not prov._is_valid_pubchem_aid_descr({"aid": {"id": 0}}, 0, require_positive=True)
    c_aid_chk = LitmusCache(tmp_path / "aid_bool.db")
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))) as cl:
        _, err_bool = prov.detect_target_annotation_conflicts(True, requested_uniprot="P15428", client=cl, cache=c_aid_chk)  # type: ignore[arg-type]
        _, err_zero = prov.detect_target_annotation_conflicts(0, requested_uniprot="P15428", client=cl, cache=c_aid_chk)
        _, err_neg = prov.detect_target_annotation_conflicts(-5, requested_uniprot="P15428", client=cl, cache=c_aid_chk)
    assert err_bool is not None and err_zero is not None and err_neg is not None
    assert err_zero.error == "invalid_pubchem_aid"
    assert c_aid_chk.get_json("pubchem_aid_descr_v2", "aid_descr_v2:True") is None

    c_inf = LitmusCache(tmp_path / "meta_inf.db")
    c_inf.set_json(
        "uniprot_xrefs_v2",
        "P77777",
        {"uniprot_id": "P77777", "full_name": "Kinase", "gene_names": ["KIN"], "refseq_proteins": [], "pdb_ids": []},
    )
    summary_seen = {"n": 0}

    def _inf_cidcount_handler(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "/target.json" in u:
            return httpx.Response(200, json={"targets": [], "page_meta": {"total_count": 0, "next": None}})
        if "/aids/JSON" in u:
            return httpx.Response(200, json={"IdentifierList": {"AID": [1234]}})
        if "esearch.fcgi" in u:
            return httpx.Response(200, json={"esearchresult": {"idlist": [], "count": "0"}})
        if "/summary/JSON" in u:
            summary_seen["n"] += 1
            return httpx.Response(
                200,
                content=b'{"AssaySummaries":{"AssaySummary":[{"AID":1234,"Name":"Kinase primary","CIDCountAll":Infinity}]}}',
                headers={"content-type": "application/json"},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_inf_cidcount_handler)) as cl:
        _, _, _, _, _, _, meta_fail = prov._resolve_target_metadata("P77777", client=cl, cache=c_inf)
    assert summary_seen["n"] == 1 and meta_fail == []

    # 5. dataset.py: fetch_chembl_target_actives total_count guard & batch_fetch_pubchem_props SMILES guard
    real_httpx_client = httpx.Client

    def _mk_client(handler: Any) -> Any:
        def _factory(*_a: Any, **_kw: Any) -> httpx.Client:
            return real_httpx_client(transport=httpx.MockTransport(handler))
        return _factory

    act_one = {
        "activity_id": 1,
        "molecule_chembl_id": "CHEMBL1",
        "assay_chembl_id": "CHEMBL_A1",
        "assay_type": "B",
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": "50.0",
        "canonical_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1",
    }
    for idx, page_payload in enumerate(
        (
            {"activities": [], "page_meta": {"next": None, "total_count": 50}},
            {"activities": [act_one], "page_meta": {"next": None, "total_count": 50}},
            {"activities": [act_one], "page_meta": {"next": None, "total_count": "bad"}},
        )
    ):
        c_tc = LitmusCache(tmp_path / f"ds_tc_{idx}.db")
        with patch.object(
            ds.httpx,
            "Client",
            _mk_client(
                lambda r, p=page_payload: (
                    httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL1", "target_type": "SINGLE PROTEIN"}]})
                    if "/target.json" in str(r.url)
                    else httpx.Response(200, json=p)
                )
            ),
        ):
            ds.fetch_chembl_target_actives("P15428", cache=c_tc, max_ic50_um=20.0, max_records=10)
        assert c_tc.get_json("benchmark_chembl", "chembl_actives_v3:P15428:20.0:10") is None

    c_pc = LitmusCache(tmp_path / "ds_pc_smi.db")
    with patch.object(
        ds.httpx,
        "Client",
        _mk_client(
            lambda _r: httpx.Response(
                200,
                json={"PropertyTable": {"Properties": [{"CID": 2244, "SMILES": 12345, "ConnectivitySMILES": "CC(=O)Oc1ccccc1C(=O)O"}]}},
            )
        ),
    ):
        assert ds.batch_fetch_pubchem_props([2244], cache=c_pc) == {}
    assert c_pc.get_json("pubchem_cid_props_v1", "2244") is None

    with patch.object(
        ds.httpx,
        "Client",
        _mk_client(
            lambda _r: httpx.Response(
                200,
                json={"PropertyTable": {"Properties": [{"CID": 2244, "SMILES": "   ", "CanonicalSMILES": "CC(=O)Oc1ccccc1C(=O)O"}]}},
            )
        ),
    ):
        ok_pc = ds.batch_fetch_pubchem_props([2244], cache=c_pc)
    assert 2244 in ok_pc and ok_pc[2244]["valid"] is True

    # 6. baselines.assign_murcko_scaffold_folds strict binary labels & config MaskedArray rejection
    for bad_y in ([True, False], [np.bool_(True), np.bool_(False)], [2, -1], [0.5, 1.0]):
        with pytest.raises(ValueError, match="binary label"):
            bl.assign_murcko_scaffold_folds(["c1ccccc1", "c1ccncc1"], bad_y, n_folds=2)  # type: ignore[arg-type]

    for ma_val in (np.ma.array([1.0]), np.ma.array(1.0)):
        with pytest.raises(ValueError):
            validate_finite_float(ma_val)  # type: ignore[arg-type]
        assert convert_potency_to_um(ma_val, "nM") is None


def test_pdb_non_inchikey_smiles_and_dataset_cache_overcount_guards(tmp_path: Path) -> None:
    """Verify non-InChIKey PDB SMILES, ChEMBL over-count pages, and corrupt dataset caches fail closed."""
    from litmus_bio.audit import provenance as prov
    from litmus_bio.benchmark import baselines as bl
    from litmus_bio.benchmark import dataset as ds
    from litmus_bio.benchmark import leakage as lk

    drug_smi = "CC(=O)Nc1ccc(O)cc1"
    drug_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(drug_smi)).upper()
    ctrl_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    good_fa = ">sp|P15428|PGDH_HUMAN\nMHVNGKVALVTGAAQGIGRAFAEALLLKGA\n"

    # 1. RDKit-parseable SMILES with empty MolToInchiKey ("*", "[*]c1ccccc1", "C"*1025) + InChIKey=None
    #    must never poison rcsb_cocrystals_v6, benchmark_pdb_v5, or leakage_homolog_pdb_v4, and must
    #    recover cleanly on upstream repair in both audit_training_leakage and stratify_by_pdb_similarity.
    bad_cases = [
        ("DRG", "[*]c1ccccc1"),
        ("DRG", "[*]CC(=O)Nc1ccc(O)cc1"),
        ("UNL", "*"),
        ("ATP", "[*]c1ccccc1"),
        ("BIG", "C" * 1025),
    ]
    for idx, (ccd_id, bad_smi) in enumerate(bad_cases):
        state = {"repaired": False, "gql_calls": 0}

        def _pdb_handler(
            req: httpx.Request,
            _ccd: str = ccd_id,
            _bsmi: str = bad_smi,
            _st: dict[str, Any] = state,
        ) -> httpx.Response:
            url = str(req.url)
            if "rest.uniprot.org" in url:
                return httpx.Response(200, text=good_fa)
            if "search.rcsb.org" in url:
                raw_text = req.content.decode("utf-8")
                if '"sequence"' in raw_text:
                    return httpx.Response(
                        200,
                        json={
                            "total_count": 1,
                            "result_set": [{"identifier": "2DUM", "sequence_identity": 0.85}],
                        },
                    )
                return httpx.Response(
                    200,
                    json={"total_count": 1, "result_set": [{"identifier": "1DUM"}]},
                )
            if "data.rcsb.org/graphql" in url:
                _st["gql_calls"] += 1
                body = json.loads(req.content.decode("utf-8"))
                ids = body.get("variables", {}).get("ids", [])
                desc = (
                    {"SMILES_stereo": drug_smi, "SMILES": drug_smi, "InChIKey": drug_ik}
                    if _st["repaired"]
                    else {"SMILES_stereo": _bsmi, "SMILES": None, "InChIKey": None}
                )
                out_entries = []
                for pid in ids:
                    ent: dict[str, Any] = {
                        "rcsb_id": pid,
                        "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                        "rcsb_entry_info": {"resolution_combined": [1.8]},
                        "nonpolymer_entities": [
                            {
                                "nonpolymer_comp": {
                                    "chem_comp": {"id": _ccd, "name": _ccd},
                                    "rcsb_chem_comp_descriptor": desc,
                                }
                            }
                        ],
                    }
                    if pid == "2DUM":
                        ent["polymer_entities"] = [
                            {
                                "rcsb_polymer_entity_container_identifiers": {
                                    "reference_sequence_identifiers": [
                                        {"database_name": "UniProt", "database_accession": "Q99999"}
                                    ]
                                }
                            }
                        ]
                    out_entries.append(ent)
                return httpx.Response(200, json={"data": {"entries": out_entries}})
            return httpx.Response(404)

        import sqlite3

        def _ns_count(db_path: Path, ns: str) -> int:
            with sqlite3.connect(db_path) as con:
                return int(con.execute("SELECT COUNT(*) FROM kv_cache WHERE namespace = ?", (ns,)).fetchone()[0])

        for inc_hom in (False, True):
            state["repaired"] = False
            state["gql_calls"] = 0
            db_path = tmp_path / f"non_ik_smi_{idx}_{int(inc_hom)}.db"
            c_case = LitmusCache(db_path)
            with httpx.Client(transport=httpx.MockTransport(_pdb_handler)) as cl:
                rep1 = audit_training_leakage(
                    "P15428", [drug_smi], include_homologs=inc_hom, client=cl, cache=c_case
                )
                assert rep1.coverage.complete is False
                assert rep1.items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
                assert _ns_count(db_path, "rcsb_cocrystals_v6") == 0
                assert _ns_count(db_path, "benchmark_pdb_v5") == 0
                assert _ns_count(db_path, "leakage_homolog_pdb_v4") == 0

                gql_before_repair = state["gql_calls"]
                state["repaired"] = True
                rep2 = audit_training_leakage(
                    "P15428", [drug_smi], include_homologs=inc_hom, client=cl, cache=c_case
                )
                assert state["gql_calls"] > gql_before_repair
                assert rep2.coverage.complete is True
                assert rep2.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
                assert _ns_count(db_path, "rcsb_cocrystals_v6") == 1
                assert _ns_count(db_path, "benchmark_pdb_v5") == 1
                if inc_hom:
                    assert _ns_count(db_path, "leakage_homolog_pdb_v4") == 1

                strat = bl.stratify_by_pdb_similarity(
                    [drug_smi, ctrl_smi],
                    [1, 0],
                    [0.9, 0.1],
                    "P15428",
                    client=cl,
                    cache=c_case,
                    n_boot=5,
                )
                assert strat["coverage_complete"] is True
                assert strat["pdb_similar_subset"]["count"] >= 1

    # Cache validators reject non-InChIKey SMILES without valid InChIKey, and accept valid-InChIKey fallbacks
    assert not prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [{"pdb_id": "1DUM", "ccd_id": "DRG", "smiles": "[*]c1ccccc1", "inchikey": None, "release_date": "2020-01-01", "unresolved_reason": None}],
            "common_nondrug_ligands": [],
            "entries_checked": 1,
        }
    )
    assert not prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [],
            "common_nondrug_ligands": [{"pdb_id": "1DUM", "ccd_id": "UNL", "smiles": "*", "inchikey": None, "release_date": "2020-01-01", "unresolved_reason": None}],
            "entries_checked": 1,
        }
    )
    assert prov._is_valid_rcsb_cocrystal_cache_payload(
        {
            "ligands": [{"pdb_id": "1OKK", "ccd_id": "DRG", "smiles": "[*]c1ccccc1", "inchikey": drug_ik, "release_date": "2020-01-01", "unresolved_reason": None}],
            "common_nondrug_ligands": [{"pdb_id": "1OKK", "ccd_id": "ATP", "smiles": None, "inchikey": drug_ik, "release_date": "2020-01-01", "unresolved_reason": None}],
            "entries_checked": 1,
        }
    )
    assert not bl._is_valid_cached_pdb_payload(
        {
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [{"pdb_id": "1DUM", "comp_id": "DRG", "smiles": "[*]c1ccccc1", "release_date": "2020-01-01"}],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
        cutoff_date="2023-06-01",
    )
    assert not bl._is_valid_cached_pdb_payload(
        {
            "uniprot_id": "P15428",
            "cutoff_date": "2023-06-01",
            "total_pdb_entries": 1,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [{"pdb_id": "1DUM", "comp_id": "UNL", "smiles": "*", "inchikey": None, "release_date": "2020-01-01"}],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [],
        },
        cutoff_date="2023-06-01",
    )
    assert not lk._is_valid_cached_homolog_payload(
        {
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [{"pdb_id": "2DUM", "comp_id": "BIG", "smiles": "C" * 1025, "inchikey": None, "release_date": "2020-01-01", "seq_identity": 0.85}],
            "unresolved_pre_cutoff_ligands": [],
            "candidate_entries": 1,
            "attempted_entries": 1,
            "succeeded_entries": 1,
        },
        cutoff_date="2023-06-01",
    )

    # 2. ChEMBL fetch_chembl_target_actives symmetric over-count contradiction guard
    real_httpx_client = httpx.Client

    def _mk_client(handler: Any) -> Any:
        def _factory(*_a: Any, **_kw: Any) -> httpx.Client:
            return real_httpx_client(transport=httpx.MockTransport(handler))
        return _factory

    act_a = {
        "activity_id": 101,
        "molecule_chembl_id": "CHEMBL101",
        "assay_chembl_id": "CHEMBL_A1",
        "assay_type": "B",
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": "50.0",
        "canonical_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1",
    }
    act_b = {
        "activity_id": 102,
        "molecule_chembl_id": "CHEMBL102",
        "assay_chembl_id": "CHEMBL_A1",
        "assay_type": "B",
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": "80.0",
        "canonical_smiles": "COc1ccc(C(=O)Nc2ccccc2)cc1",
    }

    for mode in ("tc0_returns_1row", "tc1_returns_2rows", "tc1_multipage_overshoot"):
        st = {"repaired": False, "http_calls": 0}

        def _chembl_handler(
            req: httpx.Request,
            _mode: str = mode,
            _st: dict[str, Any] = st,
        ) -> httpx.Response:
            _st["http_calls"] += 1
            url = str(req.url)
            if "/target.json" in url:
                return httpx.Response(
                    200,
                    json={"targets": [{"target_chembl_id": "CHEMBL1", "target_type": "SINGLE PROTEIN"}]},
                )
            if _st["repaired"]:
                return httpx.Response(
                    200,
                    json={"activities": [act_a, act_b], "page_meta": {"next": None, "total_count": 2}},
                )
            if _mode == "tc0_returns_1row":
                return httpx.Response(
                    200,
                    json={"activities": [act_a], "page_meta": {"next": None, "total_count": 0}},
                )
            if _mode == "tc1_returns_2rows":
                return httpx.Response(
                    200,
                    json={"activities": [act_a, act_b], "page_meta": {"next": None, "total_count": 1}},
                )
            if "offset=0" in url:
                return httpx.Response(
                    200,
                    json={"activities": [act_a], "page_meta": {"next": "/p2", "total_count": 1}},
                )
            return httpx.Response(
                200,
                json={"activities": [act_b], "page_meta": {"next": None, "total_count": 1}},
            )

        c_ov = LitmusCache(tmp_path / f"chembl_over_{mode}.db")
        with patch.object(ds.httpx, "Client", _mk_client(_chembl_handler)):
            ds.fetch_chembl_target_actives("P15428", cache=c_ov, max_ic50_um=20.0, max_records=10)
            assert c_ov.get_json("benchmark_chembl", "chembl_actives_v3:P15428:20.0:10") is None
            calls_before = st["http_calls"]
            st["repaired"] = True
            recovered = ds.fetch_chembl_target_actives("P15428", cache=c_ov, max_ic50_um=20.0, max_records=10)
            assert st["http_calls"] > calls_before
            assert len(recovered) == 2
            assert c_ov.get_json("benchmark_chembl", "chembl_actives_v3:P15428:20.0:10") is not None

    # 3. Corrupt cached benchmark_chembl & pubchem_cid_props_v1 rows are rejected and refetched cleanly
    for bad_idx, bad_row in enumerate(
        (
            {"inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "smiles": "INVALID[[", "standard_relation": "=", "ac50_um": 1.0},
            {"inchikey": "", "smiles": ctrl_smi, "standard_relation": "=", "ac50_um": 1.0, "mw": 185.2, "clogp": 1.5, "charge": "neutral"},
            {"inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N", "smiles": ctrl_smi, "standard_relation": "=", "ac50_um": 1.0},
        )
    ):
        c_corrupt = LitmusCache(tmp_path / f"dataset_corrupt_ch_{bad_idx}.db")
        c_corrupt.set_json("benchmark_chembl", "chembl_actives_v3:Q99999:20.0:10", [bad_row])
        with patch.object(
            ds.httpx,
            "Client",
            _mk_client(
                lambda r: (
                    httpx.Response(200, json={"targets": [{"target_chembl_id": "CHEMBL1", "target_type": "SINGLE PROTEIN"}]})
                    if "/target.json" in str(r.url)
                    else httpx.Response(200, json={"activities": [act_a], "page_meta": {"next": None, "total_count": 1}})
                )
            ),
        ):
            refetched = ds.fetch_chembl_target_actives("Q99999", cache=c_corrupt, max_ic50_um=20.0, max_records=10)
        assert len(refetched) == 1
        assert refetched[0]["smiles"] != "INVALID[["
        assert isinstance(refetched[0]["mw"], float) and isinstance(refetched[0]["clogp"], float)
        assert isinstance(refetched[0]["charge"], str)
        with pytest.raises(ValueError, match="0 sample"):
            ds.select_regime_a_property_matched(refetched, [])

    for bad_idx, bad_pc in enumerate(
        (
            {"valid": True, "cid": 2244, "smiles": "INVALID[[", "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"},
            {"valid": True, "cid": 2244, "smiles": "CC(=O)Oc1ccccc1C(=O)O", "inchikey": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"},
            {"valid": True, "cid": 2244, "smiles": "CC(=O)Oc1ccccc1C(=O)O", "inchikey": "BAD-IK", "mw": 180.16, "clogp": 1.31, "charge": "anionic"},
        )
    ):
        c_pc_bad = LitmusCache(tmp_path / f"dataset_corrupt_pc_{bad_idx}.db")
        c_pc_bad.set_json("pubchem_cid_props_v1", "2244", bad_pc)
        with patch.object(
            ds.httpx,
            "Client",
            _mk_client(
                lambda _r: httpx.Response(
                    200,
                    json={"PropertyTable": {"Properties": [{"CID": 2244, "SMILES": "CC(=O)Oc1ccccc1C(=O)O"}]}},
                )
            ),
        ):
            props = ds.batch_fetch_pubchem_props([2244], cache=c_pc_bad)
        assert 2244 in props
        assert props[2244]["smiles"] != "INVALID[["
        assert isinstance(props[2244]["mw"], float) and props[2244]["mw"] > 0
        assert isinstance(props[2244]["clogp"], float) and isinstance(props[2244]["charge"], str)


def test_provenance_non_inchikey_pdb_smiles_valid_inchikey_and_fail_closed(tmp_path: Path) -> None:
    """Verify audit_compound_target and find_tested_analogs handle non-InChIKey PDB SMILES consistently."""
    import gzip

    from litmus_bio.audit import provenance as prov
    from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
    from litmus_bio.chem.identity import ChemicalIdentity

    def _make_identity(smi: str, name: str) -> ChemicalIdentity:
        hyg = evaluate_chemical_hygiene(smi, min_carbons=1)
        assert hyg.parent_canonical_smiles and hyg.parent_inchikey
        ik = hyg.parent_inchikey
        return ChemicalIdentity(
            query=smi, query_type="smiles", parsed_query_type="smiles", display_name=name,
            raw_smiles=smi, parent_canonical_smiles=hyg.parent_canonical_smiles,
            parent_inchikey=ik, inchikey_connectivity=ik.split("-")[0],
            inchikey_stereo_layer=ik.split("-")[1], hygiene=hyg,
        )

    def _make_cif_gz(pdb_id: str, ccd_id: str) -> bytes:
        cif_text = (
            f"data_{pdb_id}\n_entry.id {pdb_id}\n"
            "loop_\n_entity.id\n_entity.type\n1 polymer\n2 non-polymer\n"
            "loop_\n_struct_ref.id\n_struct_ref.entity_id\n_struct_ref.db_name\n_struct_ref.pdbx_db_accession\n"
            "1 1 UNP P99999\n"
            "loop_\n_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n"
            "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
            "_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
            "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
            "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 C CA . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 ALA A CA 1\n"
            f"HETATM 2 C C1 . {ccd_id} B 2 . ? 3.000 0.000 0.000 1.00 20.00 101 {ccd_id} B C1 1\n"
        )
        return gzip.compress(cif_text.encode("utf-8"))

    def _make_handler(pdb_id: str, ccd_id: str, lig_smiles: str | None, lig_ik: str | None, gql_counter: dict[str, int]) -> Any:
        cif_gz = _make_cif_gz(pdb_id, ccd_id)

        def _handler(req: httpx.Request) -> httpx.Response:
            url = str(req.url)
            if "rest.uniprot.org" in url:
                return httpx.Response(200, json={"primaryAccession": "P99999", "genes": [{"geneName": {"value": "MOCK1"}}], "uniProtKBCrossReferences": []})
            if "ebi.ac.uk/chembl" in url:
                return httpx.Response(200, json={"targets": [], "page_meta": {"next": None, "total_count": 0}})
            if "pubchem.ncbi.nlm.nih.gov" in url:
                return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "None"}})
            if "eutils.ncbi.nlm.nih.gov" in url:
                return httpx.Response(200, json={"esearchresult": {"idlist": []}})
            if "search.rcsb.org" in url:
                return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": pdb_id}]})
            if "data.rcsb.org/graphql" in url:
                qtxt = json.loads(req.content.decode("utf-8")).get("query", "")
                if "entry(entry_id:" in qtxt:
                    ref_seq = [{"database_name": "UniProt", "database_accession": "P99999"}]
                    poly = [{"rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["A"], "reference_sequence_identifiers": ref_seq}}]
                    return httpx.Response(200, json={"data": {"entry": {"polymer_entities": poly}}})
                gql_counter["ligands"] += 1
                desc = {"SMILES_stereo": lig_smiles, "SMILES": None, "InChIKey": lig_ik}
                ent = {
                    "rcsb_id": pdb_id,
                    "rcsb_accession_info": {"initial_release_date": "2020-01-01T00:00:00Z"},
                    "rcsb_entry_info": {"resolution_combined": [1.8]},
                    "nonpolymer_entities": [{"nonpolymer_comp": {"chem_comp": {"id": ccd_id, "name": ccd_id, "type": "NON-POLYMER"}, "rcsb_chem_comp_descriptor": desc}}],
                }
                return httpx.Response(200, json={"data": {"entries": [ent]}})
            if "files.rcsb.org" in url:
                return httpx.Response(200, content=cif_gz)
            raise AssertionError(f"Unexpected URL in mock transport: {url}")

        return _handler

    def _audit(cl: httpx.Client, ident: ChemicalIdentity, cache: LitmusCache, *, analogs: bool = False, batch_ctx: dict[str, Any] | None = None) -> Any:
        return prov.audit_compound_target(
            "P99999", ident, include_interference=False, include_analogs=analogs,
            include_bindingdb=False, client=cl, cache=cache, _batch_ctx=batch_ctx,
        )

    non_ik_smiles_cases: tuple[str | None, ...] = (None, "*", "[*]c1ccccc1", "[*]CC(=O)Nc1ccc(O)cc1", "C" * 1025)

    # 1. Exact co-crystal match (live + cached rcsb_cocrystals_v6 replay) matches SMILES=None control
    drug_ident = _make_identity("CC(=O)Nc1ccc(O)cc1", "Acetaminophen")
    for idx, lig_smi in enumerate(non_ik_smiles_cases):
        gql_cnt = {"ligands": 0}
        cache = LitmusCache(tmp_path / f"prov_exact_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_make_handler("1EXA", "DRG", lig_smi, drug_ident.parent_inchikey, gql_cnt))) as cl:
            res1 = _audit(cl, drug_ident, cache)
            assert res1.verdict == "STRUCTURAL_DIRECT_CONTACT_ONLY" and res1.coverage.complete is True
            assert len(res1.pdb_cocrystals) == 1 and res1.pdb_cocrystals[0].relationship == "EXACT_STEREO"
            assert res1.pdb_cocrystals[0].ligand_inchikey == drug_ident.parent_inchikey
            if lig_smi is not None:
                calls_after_live = gql_cnt["ligands"]
                assert calls_after_live == 1
                res2 = _audit(cl, drug_ident, cache)
                assert gql_cnt["ligands"] == calls_after_live
                assert res2.verdict == "STRUCTURAL_DIRECT_CONTACT_ONLY" and res2.coverage.complete is True
                assert len(res2.pdb_cocrystals) == 1 and res2.pdb_cocrystals[0].relationship == "EXACT_STEREO"

    # 2. Stereoisomer co-crystal match (live + cached replay) matches SMILES=None control
    s_ibu = _make_identity("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "S-Ibuprofen")
    r_ibu_ik = Chem.MolToInchiKey(Chem.MolFromSmiles("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1")).upper()
    assert r_ibu_ik != s_ibu.parent_inchikey and r_ibu_ik.split("-")[0] == s_ibu.inchikey_connectivity
    for idx, lig_smi in enumerate(non_ik_smiles_cases):
        gql_cnt = {"ligands": 0}
        cache = LitmusCache(tmp_path / f"prov_stereo_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_make_handler("1STR", "DRG", lig_smi, r_ibu_ik, gql_cnt))) as cl:
            res1 = _audit(cl, s_ibu, cache)
            assert res1.verdict == "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER" and res1.coverage.complete is True
            assert len(res1.pdb_cocrystals) == 0 and len(res1.stereoisomer_or_racemate_pdb_cocrystals) == 1
            assert res1.stereoisomer_or_racemate_pdb_cocrystals[0].relationship == "STEREOISOMER_OR_RACEMATE"
            if lig_smi is not None:
                calls_after_live = gql_cnt["ligands"]
                assert calls_after_live == 1
                res2 = _audit(cl, s_ibu, cache)
                assert gql_cnt["ligands"] == calls_after_live
                assert res2.verdict == "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER" and res2.coverage.complete is True
                assert len(res2.stereoisomer_or_racemate_pdb_cocrystals) == 1

    # 3. Close analog (Tanimoto >= 0.70) in audit_compound_target & find_tested_analogs (live + cached)
    query_analog = _make_identity("COc1ccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)cc1", "QueryAnalog")
    pdb_analog_smi, pdb_analog_ik = "[*]Oc1ccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)cc1", "ANVAMFNPTVEEBV-UHFFFAOYSA-N"
    assert compute_morgan_tanimoto(query_analog.parent_canonical_smiles, pdb_analog_smi) >= 0.70
    gql_cnt = {"ligands": 0}
    analog_cache = LitmusCache(tmp_path / "prov_analog.db")
    with httpx.Client(transport=httpx.MockTransport(_make_handler("1ANA", "DRG", pdb_analog_smi, pdb_analog_ik, gql_cnt))) as cl:
        res_ana1 = _audit(cl, query_analog, analog_cache, analogs=True)
        assert gql_cnt["ligands"] == 1 and res_ana1.coverage.complete is True
        assert len(res_ana1.pdb_cocrystals) == 1 and res_ana1.pdb_cocrystals[0].relationship == "TESTED_ANALOG_NEIGHBOR"
        assert (res_ana1.pdb_cocrystals[0].tanimoto or 0.0) >= 0.70
        assert len(res_ana1.tested_analogs) == 1 and res_ana1.tested_analogs[0].source == "pdb"
        assert res_ana1.tested_analogs[0].inchikey == pdb_analog_ik and res_ana1.tested_analogs[0].tanimoto >= 0.70

        analogs_cached, cov_cached = prov.find_tested_analogs("P99999", query_analog, min_tanimoto=0.70, client=cl, cache=analog_cache)
        assert gql_cnt["ligands"] == 1 and cov_cached.complete is True
        assert len(analogs_cached) == 1 and analogs_cached[0].inchikey == pdb_analog_ik and analogs_cached[0].tanimoto >= 0.70

        res_ana2 = _audit(cl, query_analog, analog_cache, analogs=True)
        assert gql_cnt["ligands"] == 1 and res_ana2.coverage.complete is True
        assert len(res_ana2.pdb_cocrystals) == 1 and res_ana2.pdb_cocrystals[0].relationship == "TESTED_ANALOG_NEIGHBOR"
        assert len(res_ana2.tested_analogs) == 1 and res_ana2.tested_analogs[0].inchikey == pdb_analog_ik

    # 3b. Unrelated valid InChIKey + non-InChIKey SMILES (Tanimoto < 0.70) yields zero false hits & complete=True
    gql_cnt = {"ligands": 0}
    with httpx.Client(transport=httpx.MockTransport(_make_handler("1UNR", "DRG", "[*]c1ccccc1", pdb_analog_ik, gql_cnt))) as cl:
        res_unrel = _audit(cl, drug_ident, LitmusCache(tmp_path / "prov_unrel.db"), analogs=True)
        assert res_unrel.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES" and res_unrel.coverage.complete is True
        assert res_unrel.pdb_cocrystals == [] and res_unrel.tested_analogs == []

    # 4. Injected/uncached non-InChIKey SMILES with inchikey=None fails closed in both readers
    for idx, bad_smi in enumerate(("*", "[*]c1ccccc1", "[*]CC(=O)Nc1ccc(O)cc1", "C" * 1025, "*.CC(=O)Nc1ccc(O)cc1")):
        inj_ligs = [{"pdb_id": "1INJ", "ccd_id": "DRG", "name": "DRG", "smiles": bad_smi, "inchikey": None, "resolution": 1.8, "release_date": "2020-01-01", "unresolved_reason": None}]
        inj_cache = LitmusCache(tmp_path / f"prov_inj_{idx}.db")
        with httpx.Client(transport=httpx.MockTransport(_make_handler("1INJ", "DRG", bad_smi, None, {"ligands": 0}))) as cl:
            res_inj = _audit(cl, drug_ident, inj_cache, batch_ctx={"pdb_cocrystals": (inj_ligs, 1, [])})
            assert res_inj.coverage.complete is False and any(fq.source == "rcsb_graphql" for fq in res_inj.coverage.failed_queries)
            with patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=(inj_ligs, 1, [])):
                ana_inj, cov_inj = prov.find_tested_analogs("P99999", drug_ident, min_tanimoto=0.70, client=cl, cache=inj_cache)
            assert ana_inj == [] and cov_inj.complete is False and any(fq.source == "rcsb_graphql" for fq in cov_inj.failed_queries)
