"""Regression suite porting all 27 adversarial assertions from the v0.3.2a1 external audit.

Covers 4 groups (100% offline, socket-blocked compatible, zero external fixture files):
1. Direct ChEMBL Kd & pagination/row validation (8 cases):
   - Regular Kd positive control under complete, optional analog failure, and optional analog cap
   - Mutant EGFR Kd (L858R, T790M) -> direct_biophysical_binding, functional_activity_confirmed=False
   - Overcount pagination (advertised=0, returned=1) -> INCOMPLETE_COVERAGE
   - Null activity row -> direct_evidence_complete=False
   - Wrong target_chembl_id row -> biophysical_binding_confirmed=False, direct_evidence_complete=False
2. Triage file formats, CXSMILES, declared structure columns, CSV export & MCP (6 cases):
   - .smi CXSMILES |&1:11| preserved with trailing sample name
   - .csv CXSMILES |&1:11| control
   - Declared smiles column forces smiles: prefix (CCC -> propane, not chlormequat chloride)
   - CSV export preserves original compound & query columns
   - MCP triage batch preserves CXSMILES vs exact stereo vs empty query
   - MCP triage batch classifies unresolved identity under outage as INCOMPLETE_COVERAGE (not hygiene_failed)
3. Benchmark shortcut linter CLI acceptance criteria (5 cases):
   - Shared-scaffold 2-target file where LOTO is unavailable -> cannot PASS
   - CID-only CSV -> cannot PASS
   - Invalid-SMILES-only CSV -> cannot PASS
   - Tautomer connectivity overlap across targets without relying on dropped inchikey column
   - Positive control shortcut detection
4. Benchmark runner & SQLite cache replacement guards (8 cases):
   - Target registry hashes unchanged
   - Approved Exp 4B design reaches dispatch boundary
   - Misfiled designs blocked on both m5 and swap runners
   - Legacy M5 design stays held
   - Tampered cofactor / sequence with stale hash blocked on swap runner
   - SQLite fold replacement updates run_id alongside score and cif_path
"""

from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from rdkit import Chem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit import provenance as p
from litmus_bio.audit.models import CoverageManifest, FailedQueryRecord
from litmus_bio.benchmark import runner as br
from litmus_bio.cache import LitmusCache
from litmus_bio.chem import identity
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.config import HttpResult
from litmus_bio.mcp_server import mcp

# ---------------------------------------------------------------------------
# Group 1: Direct ChEMBL Kd endpoint vs. mutant construct & row validation (8)
# ---------------------------------------------------------------------------

_GEFITINIB_SMILES = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"

_EGFR_KD_ROWS: dict[int, dict[str, Any]] = {
    1651529: {
        "activity_id": 1651529,
        "assay_chembl_id": "CHEMBL859867",
        "assay_description": "Average Binding Constant for EGFR; NA=Not Active at 10 uM",
        "assay_type": "B",
        "assay_organism": None,
        "canonical_smiles": _GEFITINIB_SMILES,
        "molecule_chembl_id": "CHEMBL939",
        "pchembl_value": "8.74",
        "standard_relation": "=",
        "standard_type": "Kd",
        "standard_units": "nM",
        "standard_value": "1.8",
        "target_chembl_id": "CHEMBL203",
        "target_organism": "Homo sapiens",
        "activity_comment": None,
        "text_value": None,
        "data_validity_comment": None,
    },
    2610021: {
        "activity_id": 2610021,
        "assay_chembl_id": "CHEMBL1015942",
        "assay_description": "Binding affinity to EGFR with L858R mutant",
        "assay_type": "B",
        "assay_organism": None,
        "canonical_smiles": _GEFITINIB_SMILES,
        "molecule_chembl_id": "CHEMBL939",
        "pchembl_value": "8.62",
        "standard_relation": "=",
        "standard_type": "Kd",
        "standard_units": "nM",
        "standard_value": "2.4",
        "target_chembl_id": "CHEMBL203",
        "target_organism": "Homo sapiens",
        "activity_comment": None,
        "text_value": None,
        "data_validity_comment": None,
    },
    26311100: {
        "activity_id": 26311100,
        "assay_chembl_id": "CHEMBL5707486",
        "assay_description": (
            "Binding affinity to human EGFR T790M mutant (696 to 1022 residues) "
            "expressed in baculovirus/insect cells assessed as dissociation constant "
            "by equilibrium fluorescence quenching method"
        ),
        "assay_type": "B",
        "assay_organism": None,
        "canonical_smiles": _GEFITINIB_SMILES,
        "molecule_chembl_id": "CHEMBL939",
        "pchembl_value": "8.34",
        "standard_relation": "=",
        "standard_type": "Kd",
        "standard_units": "nM",
        "standard_value": "4.6",
        "target_chembl_id": "CHEMBL203",
        "target_organism": "Homo sapiens",
        "activity_comment": None,
        "text_value": None,
        "data_validity_comment": None,
    },
}


def _query_egfr_direct(
    tmp_path: Path,
    rows: list[Any],
    *,
    advertised: int | None = None,
    optional_failed: bool = False,
    optional_cap: bool = False,
):
    part = classify_mixture_fragments(_GEFITINIB_SMILES)
    key = part.parent_inchikey
    ident = p.ChemicalIdentity(
        query="CHEMBL939",
        query_type="chembl_id",
        display_name="gefitinib",
        raw_smiles=_GEFITINIB_SMILES,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        chembl_id="CHEMBL939",
        hygiene=evaluate_chemical_hygiene(_GEFITINIB_SMILES),
    )

    def dispatch(req: httpx.Request) -> httpx.Response:
        assert req.url.path.endswith("/activity.json")
        return httpx.Response(
            200,
            json={
                "activities": rows,
                "page_meta": {
                    "total_count": len(rows) if advertised is None else advertised,
                    "next": None,
                },
            },
        )

    aux = CoverageManifest(
        complete=False,
        omitted_by_cap=int(optional_cap),
        failed_queries=[
            FailedQueryRecord(source="chembl_activities", endpoint="fixture", error="503")
        ]
        if optional_failed
        else [],
    )
    with (
        httpx.Client(transport=httpx.MockTransport(dispatch)) as s,
        patch.object(
            p,
            "_resolve_target_metadata",
            return_value=("EGFR", "EGFR", ["CHEMBL203"], [], 0, [], []),
        ),
        patch.object(p, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(p, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
        patch.object(p, "find_tested_analogs", return_value=([], aux)),
    ):
        return p.audit_compound_target(
            "P00533",
            ident,
            client=s,
            cache=LitmusCache(tmp_path / "case.sqlite"),
            include_interference=False,
            include_analogs=optional_failed or optional_cap,
        )


@pytest.mark.parametrize("mode", ["complete", "optional_failure", "optional_cap"])
def test_direct_kd_positive_control(tmp_path: Path, mode: str) -> None:
    r = _query_egfr_direct(
        tmp_path,
        [_EGFR_KD_ROWS[1651529]],
        optional_failed=mode == "optional_failure",
        optional_cap=mode == "optional_cap",
    )
    assert r.coverage.complete == (mode == "complete")
    assert r.coverage.direct_evidence_complete
    assert r.biophysical_binding_confirmed and not r.functional_activity_confirmed


@pytest.mark.parametrize("num", [2610021, 26311100])
def test_direct_mutant_kd_is_biophysical_not_functional(tmp_path: Path, num: int) -> None:
    r = _query_egfr_direct(tmp_path, [_EGFR_KD_ROWS[num]])
    rec = r.evidence_records[0]
    assert not r.functional_activity_confirmed
    assert r.biophysical_binding_confirmed
    assert rec.assay_modality == "direct_biophysical_binding"


def test_direct_chembl_overcount_fails_closed(tmp_path: Path) -> None:
    r = _query_egfr_direct(tmp_path, [_EGFR_KD_ROWS[1651529]], advertised=0)
    assert r.verdict == "INCOMPLETE_COVERAGE"
    assert not r.coverage.direct_evidence_complete


def test_direct_chembl_null_row_fails_closed(tmp_path: Path) -> None:
    r = _query_egfr_direct(tmp_path, [_EGFR_KD_ROWS[1651529], None])
    assert not r.coverage.direct_evidence_complete


def test_direct_chembl_wrong_target_row_rejected(tmp_path: Path) -> None:
    r = _query_egfr_direct(tmp_path, [dict(_EGFR_KD_ROWS[1651529], target_chembl_id="CHEMBL9999")])
    assert not r.biophysical_binding_confirmed
    assert not r.coverage.direct_evidence_complete


# ---------------------------------------------------------------------------
# Group 2: Triage CXSMILES .smi/.csv, declared smiles: col, CSV export & MCP (6)
# ---------------------------------------------------------------------------

_APEX1_Q = "O=C(c1cc2ccccc2o1)[C@@H](O)c1nc2ccccc2s1"
_APEX1_PAIR = [_APEX1_Q + " |&1:11|", _APEX1_Q.replace("@@", "@") + " |&1:11|"]
_APEX1_ACTIVITY = {
    "activities": [
        {
            "activity_comment": None,
            "activity_id": 18482306,
            "assay_chembl_id": "CHEMBL4185155",
            "assay_description": (
                "Inhibition of recombinant human APE1 using 5'-F-GCCCCCXGGGGACGTACGATATCCCGCTCC-3' "
                "as substrate preincubated for 10 mins followed by substrate addition measured at "
                "5 mins intervals for 30 mins by fluorescence-based assay"
            ),
            "assay_type": "B",
            "canonical_smiles": _APEX1_Q,
            "data_validity_comment": None,
            "molecule_chembl_id": "CHEMBL4211692",
            "parent_molecule_chembl_id": "CHEMBL4211692",
            "pchembl_value": "5.70",
            "standard_relation": "=",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_value": "2000.0",
            "target_chembl_id": "CHEMBL5619",
            "target_organism": "Homo sapiens",
            "text_value": None,
        }
    ],
    "page_meta": {"limit": 20, "next": None, "offset": 0, "previous": None, "total_count": 1},
}
_CCC_NAME_COLLISION = {
    "PropertyTable": {
        "Properties": [
            {
                "CID": 13836,
                "SMILES": "C[N+](C)(C)CCCl.[Cl-]",
                "InChIKey": "UHZZMRAGKVHANO-UHFFFAOYSA-M",
                "Title": "Chlormequat Chloride",
            }
        ]
    }
}


@pytest.fixture
def triage_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(p, "CURATED_TARGET_AIDS", {})
    monkeypatch.setattr(
        p,
        "_resolve_target_metadata",
        lambda *a, **k: ("APEX1", "APEX1", ["CHEMBL5619"], [], 0, [], []),
    )
    monkeypatch.setattr(p, "fetch_pdb_cocrystals_for_uniprot", lambda *a, **k: ([], 0, []))
    monkeypatch.setattr(p, "fetch_bindingdb_ligands_for_uniprot", lambda *a, **k: ([], None))

    def response(_client: Any, url: str, **kw: Any) -> HttpResult:
        def ok(payload: Any) -> HttpResult:
            return HttpResult(True, 200, payload, None, url)

        if url.endswith("/activity.json"):
            return ok(_APEX1_ACTIVITY)
        if url.endswith("/molecule.json"):
            if kw["params"]["molecule_structures__standard_inchi_key__istartswith"] == "ZTMWZSCOTHDGSH":
                return ok(
                    {
                        "molecules": [
                            {
                                "molecule_chembl_id": "CHEMBL4211692",
                                "molecule_hierarchy": None,
                                "molecule_structures": {"canonical_smiles": _APEX1_Q},
                            }
                        ],
                        "page_meta": {"total_count": 1, "next": None},
                    }
                )
            return ok({"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        if "/name/CCC/" in url:
            return ok(_CCC_NAME_COLLISION)
        if "/name/down/" in url or kw.get("params", {}).get("q") == "down":
            return HttpResult(False, 503, None, "HTTP 503", url)
        if url.endswith("/molecule/search.json"):
            return ok({"molecules": []})
        if "/cids/JSON" in url:
            return HttpResult(
                False, 404, {"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}, "HTTP 404 Not Found", url
            )
        return HttpResult(False, 404, None, "not found", url)

    monkeypatch.setattr(p, "http_get_json_resilient", response)
    monkeypatch.setattr(identity, "http_get_json_resilient", response)

    def no_live(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("offline fixture")

    monkeypatch.setattr(httpx.Client, "request", no_live)

    files = {
        "hits.smi": f"{_APEX1_PAIR[0]} sample1\n{_APEX1_PAIR[1]} sample2\n",
        "hits.csv": f"smiles,compound,query\n{_APEX1_PAIR[0]},row_A,custom_A\n{_APEX1_PAIR[1]},row_B,custom_B\n",
        "plain.csv": "smiles,compound,query\nCCC,PROPANE_1,m1\nsmiles:CCC,PROPANE_2,m2\n",
    }
    for fname, body in files.items():
        (tmp_path / fname).write_text(body, encoding="utf-8")

    def run(name: str):
        out_csv = tmp_path / f"out_{name}.csv"
        res = CliRunner().invoke(
            cli.app,
            [
                "triage",
                "-u",
                "P27695",
                "--input",
                str(tmp_path / name),
                "--output",
                str(out_csv),
                "--no-interference",
                "--json",
            ],
        )
        assert res.exit_code == 0, (res.exception, res.output)
        with out_csv.open(encoding="utf-8") as fh:
            exported = list(csv.DictReader(fh))
        return json.loads(res.stdout), exported

    return run


def _mcp_batch(queries: list[str]) -> dict[str, Any]:
    async def _run() -> dict[str, Any]:
        res = await mcp.call_tool(
            "triage_compound_batch",
            {
                "uniprot_id": "P27695",
                "compounds": queries,
                "include_interference": False,
            },
        )
        return res.structured_content or json.loads(res.content[0].text)

    return asyncio.run(_run())


def test_triage_smi_preserves_cxsmiles_block(triage_replay) -> None:
    assert len({Chem.MolToCXSmiles(Chem.MolFromSmiles(x)) for x in _APEX1_PAIR}) == 1
    rows = triage_replay("hits.smi")[0]["items"]
    assert len(rows) == 2 and len({x["parent_inchikey"] for x in rows}) == 1
    assert not any(x["verdict"] == "CONFIRMED_ACTIVE" for x in rows)
    assert [x["supplied_name"] for x in rows] == ["sample1", "sample2"]


def test_triage_csv_cxsmiles_control(triage_replay) -> None:
    rows = triage_replay("hits.csv")[0]["items"]
    assert len(rows) == 2 and len({x["parent_inchikey"] for x in rows}) == 1
    assert not any(x["verdict"] == "CONFIRMED_ACTIVE" for x in rows)


def test_triage_declared_smiles_column_forces_structure_parsing(triage_replay) -> None:
    rows = triage_replay("plain.csv")[0]["items"]
    assert rows[0]["parent_inchikey"] == Chem.MolToInchiKey(Chem.MolFromSmiles("CCC"))
    assert rows[1]["parent_inchikey"] == Chem.MolToInchiKey(Chem.MolFromSmiles("CCC"))


def test_triage_csv_export_preserves_compound_and_query_columns(triage_replay) -> None:
    rows = triage_replay("hits.csv")[1]
    assert [(x["compound"], x["query"]) for x in rows] == [
        ("row_A", "custom_A"),
        ("row_B", "custom_B"),
    ]


def test_triage_mcp_intact_cxsmiles_and_distinct_controls(triage_replay) -> None:
    rows = _mcp_batch([*_APEX1_PAIR, "smiles:" + _APEX1_Q, ""])["items"]
    assert [x["row_index"] for x in rows] == [0, 1, 2, 3]
    assert rows[0]["parent_inchikey"] == rows[1]["parent_inchikey"]
    assert rows[0]["verdict"] == rows[1]["verdict"] != "CONFIRMED_ACTIVE"
    assert rows[2]["verdict"] == "CONFIRMED_ACTIVE"
    assert rows[3]["verdict"] == "HYGIENE_FAILED"


def test_triage_mcp_outage_is_incomplete_not_hygiene_failed(triage_replay) -> None:
    d = _mcp_batch(["name:down", "smiles:" + _APEX1_Q])
    assert d["items"][1]["verdict"] == "CONFIRMED_ACTIVE"
    assert d["items"][0]["verdict"] == "INCOMPLETE_COVERAGE"
    assert d["rollup"]["hygiene_failed"] == 0


# ---------------------------------------------------------------------------
# Group 3: Benchmark shortcut linter CLI acceptance criteria (5)
# ---------------------------------------------------------------------------

def _invoke_shortcut(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, header: str, rows: list[tuple[Any, ...]], *flags: str):
    path = tmp_path / "test.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header.split(","))
        w.writerows(rows)
    monkeypatch.setattr(
        cli,
        "check_benchmark_shortcuts",
        partial(cli.check_benchmark_shortcuts, n_boot=5),
    )
    return CliRunner().invoke(cli.app, ["check-shortcut", "-i", str(path), *flags])


def test_shortcut_no_tested_target_cannot_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [
        (prefix + pattern + x, label, target)
        for target, prefix in [("A", "C"), ("B", "CC")]
        for x in ["O", "N", "Cl", "Br", "F", "C#N"]
        for pattern, label in [("c1ccccc1", 1), ("c1ccc(cc1)", 0)]
    ]
    res = _invoke_shortcut(monkeypatch, tmp_path, "smiles,label,target", rows, "--target-col", "target")
    assert res.exit_code in (0, 2), res.exception
    assert "PASS" not in res.output, res.output


def test_shortcut_cid_only_cannot_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [
        (n, i % 2)
        for i, n in enumerate([2244, 1983, 3672, 2519, 3386, 5288826, 5090, 54670067])
    ]
    res = _invoke_shortcut(monkeypatch, tmp_path, "cid,label", rows)
    assert res.exit_code in (0, 2), res.exception
    assert "PASS" not in res.output, res.output


def test_shortcut_invalid_smiles_only_cannot_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [("invalid" + str(i), i % 2) for i in range(8)]
    res = _invoke_shortcut(monkeypatch, tmp_path, "smiles,label", rows)
    assert res.exit_code in (0, 2), res.exception
    assert "PASS" not in res.output, res.output


def test_shortcut_no_tautomer_connectivity_overlap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pairs = [
        ("O=c1cccc[nH]1", "Oc1ccccn1"),
        ("O=c1cc[nH]c(=O)[nH]1", "Oc1ccnc(O)n1"),
        ("Cc1ccc(=O)[nH]c1", "Cc1ccc(O)nc1"),
        ("Cc1c[nH]c(=O)[nH]c1=O", "Cc1cnc(O)nc1O"),
    ]
    rows = [
        (s, i % 2, t, Chem.MolToInchiKey(Chem.MolFromSmiles(s)))
        for i, pair in enumerate(pairs)
        for s, t in zip(pair, ["A", "B"])
    ]
    assert len({r[-1] for r in rows}) == 4
    res = _invoke_shortcut(
        monkeypatch,
        tmp_path,
        "smiles,label,target,inchikey",
        rows,
        "--target-col",
        "target",
        "--json",
    )
    assert res.exit_code in (0, 2), res.exception
    if res.exit_code == 0:
        pb = json.loads(res.stdout)["protein_blind"]
        assert pb.get("mean_protein_blind_roc_auc") is None, pb


def test_shortcut_positive_control(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rows = [("CCO", 0), ("CCC", 0), ("CCCCCCCCCCC", 1), ("CCCCCCCCCCCC", 1)]
    res = _invoke_shortcut(monkeypatch, tmp_path, "smiles,label", rows, "--json")
    assert res.exit_code == 0, res.exception
    assert json.loads(res.stdout)["shortcut_warning"]


# ---------------------------------------------------------------------------
# Group 4: Runner target hash, misfiled manifest & SQLite run_id guards (8)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    script_path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


_SWAP = _load_script("run_exp4b_same_assay_swap")
_M5 = _load_script("run_m5_target_benchmark")
_TARGET = "ehmt2-set-holo"
_DESIGN_FILE = "Q96KQ7_design_v031_same_assay.json"
_DESIGN = json.loads((_SWAP.BENCH_DIR / _DESIGN_FILE).read_text(encoding="utf-8"))
_SPECS = json.loads(br.resolve_target_specs_path().read_text(encoding="utf-8"))


class _WouldDispatch(Exception):
    pass


def _actual_hash(slug: str, row: dict[str, Any]) -> str:
    return br.compute_target_hash(
        target_slug=slug, sequence=row["sequence"], cofactors=row["cofactors"]
    )


def _stop_before_fold(**kw: Any) -> None:
    br.enforce_preflight_guard(kw["design_gate"])
    raise _WouldDispatch(
        f"manifest={kw['design_gate']['uniprot_id']} target={kw['target_slug']}"
    )


def _run_runner_trial(name: str, src: str, dst: str, root: Path, specs_path: Path | None = None) -> bool:
    (root / dst).write_bytes((_SWAP.BENCH_DIR / src).read_bytes())
    module = _M5 if name == "m5" else _SWAP
    func = _M5.run_target if name == "m5" else _SWAP.run_exp4b_target
    uid = dst.split("_")[0]
    with (
        patch.multiple(
            module,
            BENCH_DIR=root,
            fold_or_reuse_complex=_stop_before_fold,
            LitmusCache=MagicMock,
            prune_transient_boltz_scratch=MagicMock(),
        ),
        patch.object(
            br, "resolve_target_specs_path", return_value=specs_path or br.resolve_target_specs_path()
        ),
        patch.object(_M5, "default_msa_path", return_value=None),
        patch.object(_M5, "fetch_clean_aid_cids", side_effect=AssertionError("No HTTP")),
    ):
        try:
            func(uid)
        except br.BenchmarkHoldError:
            return True
        except _WouldDispatch:
            return False
    raise AssertionError("Expected a hold or intercepted call")


def test_runner_target_registry_hashes_unchanged() -> None:
    assert len(_SPECS) >= 13
    for slug, s in _SPECS.items():
        assert _actual_hash(slug, s) == s["target_hash"]


def test_runner_exp4b_original_reaches_dispatch(tmp_path: Path) -> None:
    assert not _run_runner_trial("swap", _DESIGN_FILE, _DESIGN_FILE, tmp_path)


@pytest.mark.parametrize("caller", ["m5", "swap"])
def test_runner_misfiled_design_blocked(tmp_path: Path, caller: str) -> None:
    dst = "P00338_design.json" if caller == "m5" else "B2RXH2_design_v031_same_assay.json"
    assert _run_runner_trial(caller, _DESIGN_FILE, dst, tmp_path)


def test_runner_m5_legacy_design_stays_held(tmp_path: Path) -> None:
    assert _run_runner_trial("m5", "P00338_design.json", "P00338_design.json", tmp_path)


@pytest.mark.parametrize("change", ["cofactor", "sequence"])
def test_runner_stale_target_spec_hash_blocked(tmp_path: Path, change: str) -> None:
    data = json.loads(br.resolve_target_specs_path().read_text(encoding="utf-8"))
    if change == "cofactor":
        data[_TARGET]["cofactors"] = []
    else:
        data[_TARGET]["sequence"] = data[_TARGET]["sequence"][:-1]
    assert _actual_hash(_TARGET, data[_TARGET]) != data[_TARGET]["target_hash"]
    path = tmp_path / "target_specs.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _run_runner_trial("swap", _DESIGN_FILE, _DESIGN_FILE, tmp_path, path)


def test_cache_fold_replacement_updates_run_id(tmp_path: Path) -> None:
    c = LitmusCache(tmp_path / "temporary.db")
    lig = _DESIGN["regime_a"]["compounds"][0]
    key = {
        "inchikey": lig["inchikey"],
        "target_hash": _SPECS[_TARGET]["target_hash"],
        "model_version": br.BOLTZ_MODEL_VERSION,
        "preset": "full",
    }
    row = None
    for run_id, score, day in [("A", 0.22, 1), ("B", 0.81, 2)]:
        c.save_fold(
            dict(
                key,
                target_slug=_TARGET,
                smiles=lig["smiles"],
                run_id=run_id,
                execution_status="executed_fresh",
                source_db="litmus_bio_mps",
                first_folded_at_utc=f"2026-01-0{day}T00:00:00Z",
                affinity_probability=score,
                cif_path=f"{run_id}.cif",
            )
        )
        row = c.get_cached_fold(**key)
    assert row is not None
    assert (row["affinity_probability"], row["cif_path"], row["run_id"]) == (0.81, "B.cif", "B")
    assert row["first_folded_at_utc"] == "2026-01-01T00:00:00Z"
