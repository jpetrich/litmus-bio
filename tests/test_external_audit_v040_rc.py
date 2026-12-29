"""Ported external adversarial audit regression suite for litmus-bio v0.4.0 RC2.

Covers all 26 independent offline checks from `litmus-v0.4.0-rc-review` plus ambiguous
duplicate-header rejection. Strictly offline (zero external network calls) and self-contained.
ChEMBL activity 72589 excerpt attributed under CC BY-SA 3.0 (EMBL-EBI).
"""

from __future__ import annotations

import csv
import gzip
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio import cli, compute_cns_mpo
from litmus_bio.audit import interference as inf
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.html_report import _describe_assay_vote_role
from litmus_bio.audit.models import AssayEvidenceItem
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity, RelatedSubstance, classify_relationship
from litmus_bio.cli import _read_triage_input_file, app
from litmus_bio.config import resolve_benchmarks_dir

_SMI = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
_UID = "P00533"
_ROW = {
    "query": "Epidermal growth factor receptor",
    "monomerid": "501234",
    "smile": _SMI,
    "affinity_type": "IC50",
    "affinity": "2.4",
    "pmid": "11111111",
}
_CH = {
    "activity_id": 900001,
    "assay_chembl_id": "CHEMBL999991",
    "assay_description": "Affinity for human EGFR determined by displacement of a radioligand",
    "assay_type": "B",
    "canonical_smiles": _SMI,
    "molecule_chembl_id": "CHEMBL939",
    "standard_relation": "=",
    "standard_type": "Ki",
    "standard_units": "nM",
    "standard_value": "2.4",
    "target_chembl_id": "CHEMBL203",
    "target_organism": "Homo sapiens",
}
# EMBL-EBI ChEMBL activity 72589 excerpt (CC BY-SA 3.0)
_CHEMBL_ACT_72589 = {
    "activity_id": 72589,
    "assay_chembl_id": "CHEMBL673083",
    "assay_description": "In vitro binding affinity at human Dopamine receptor D2 (long) by [3H]spiroperidol displacement.",
    "assay_type": "B",
    "canonical_smiles": "COc1cccc(C(=O)CCCN2CCN(c3ccc(Cl)cc3)CC2)c1",
    "molecule_chembl_id": "CHEMBL327245",
    "pchembl_value": "5.59",
    "standard_relation": "=",
    "standard_type": "Ki",
    "standard_units": "nM",
    "standard_value": "2550.0",
    "target_chembl_id": "CHEMBL217",
    "target_organism": "Homo sapiens",
}

_S_ALC = "C[C@H](O)c1ccccc1"
_R_ALC = "C[C@@H](O)c1ccccc1"


def _audit_bdb(affs, acts=(), hits=None, old_cache=False):
    part = classify_mixture_fragments(_SMI)
    key = part.parent_inchikey
    ident = ChemicalIdentity(
        query=f"smiles:{_SMI}",
        query_type="smiles",
        display_name="gefitinib",
        raw_smiles=_SMI,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        chembl_id="CHEMBL939",
        hygiene=evaluate_chemical_hygiene(_SMI),
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if "bindingdb.org" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "getLindsByUniprotsResponse": {
                        **({"bdb.hit": hits} if hits is not None else {}),
                        "affinities": affs,
                    }
                },
            )
        if "/activity.json" in str(req.url):
            return httpx.Response(
                200,
                json={"activities": list(acts), "page_meta": {"total_count": len(acts), "next": None}},
            )
        return httpx.Response(404, json={})

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        TemporaryDirectory() as tmp,
        patch.object(prov, "_resolve_target_metadata", return_value=(_UID, _UID, ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):
        cache = LitmusCache(Path(tmp) / "audit.db")
        if old_cache:
            cache.set_json("bindingdb_uniprot_v1", "bdb:P00533:10000000", {"rows": []})
        return prov.audit_compound_target(
            _UID,
            ident,
            client=client,
            cache=cache,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=True,
        )


# ---------------------------------------------------------------------------
# 1. BindingDB Order-Invariance, Cache Upgrade, Integrity & Mirror Separation
# ---------------------------------------------------------------------------


def test_rc_construct_order_invariant() -> None:
    wt = _ROW
    mutant = dict(_ROW, query="Epidermal growth factor receptor L858R mutant")
    inactive = dict(_ROW, affinity=">10000")
    a = _audit_bdb([wt, mutant, inactive])
    b = _audit_bdb([mutant, wt, inactive])
    assert a.verdict == b.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE"


def test_rc_target_order_invariant() -> None:
    mismatch = dict(_ROW, query="P15428")
    a = _audit_bdb([_ROW, mismatch])
    b = _audit_bdb([mismatch, _ROW])
    assert a.verdict == b.verdict and len(a.evidence_records) == len(b.evidence_records) == 2


def test_rc_upgrade_old_bad_cache() -> None:
    a = _audit_bdb([_ROW])
    b = _audit_bdb([_ROW], old_cache=True)
    assert a.verdict == b.verdict == "CONFIRMED_ACTIVE"


def test_rc_no_partial_row_set() -> None:
    a = _audit_bdb([_ROW], hits=2)
    assert not a.coverage.direct_evidence_complete


def test_rc_broken_smiles() -> None:
    a = _audit_bdb([dict(_ROW, smile="C1CC")])
    assert not a.coverage.direct_evidence_complete


def test_rc_ki_binding_no_functional() -> None:
    a = _audit_bdb([dict(_ROW, affinity_type="Ki")])
    assert a.biophysical_binding_confirmed and not a.functional_activity_confirmed
    b = _audit_bdb([dict(_ROW, affinity_type="Ki")], [_CH])
    assert b.biophysical_binding_confirmed and not b.functional_activity_confirmed


def test_rc_kd_and_ki_separate() -> None:
    a = _audit_bdb([dict(_ROW, affinity_type="Kd")], [_CH])
    assert not any(e.is_mirror_duplicate for e in a.evidence_records)


def test_rc_no_link_viability() -> None:
    a = _audit_bdb(
        [_ROW],
        [dict(_CH, standard_type="IC50", assay_description="Cell viability counter-screen in HEK293 cells")],
    )
    assert a.verdict != "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"


# ---------------------------------------------------------------------------
# 2. ChEMBL Radioligand Displacement Ki (Activity 72589)
# ---------------------------------------------------------------------------


def test_rc_displacement_ki_is_not_functional_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a = _CHEMBL_ACT_72589
    smi = a["canonical_smiles"]
    info = classify_mixture_fragments(smi)
    key = info.parent_inchikey
    ident = ChemicalIdentity(
        query="smiles:" + smi,
        query_type="smiles",
        display_name=a["molecule_chembl_id"],
        raw_smiles=smi,
        parent_canonical_smiles=info.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        chembl_id=a["molecule_chembl_id"],
        hygiene=evaluate_chemical_hygiene(smi),
    )

    def reply(request: httpx.Request) -> httpx.Response:
        assert "/activity.json" in str(request.url)
        return httpx.Response(200, json={"activities": [a], "page_meta": {"total_count": 1, "next": None}})

    monkeypatch.setattr(prov, "_resolve_target_metadata", lambda *x, **kw: ("D2", "DRD2", ["CHEMBL217"], [], 0, [], []))
    monkeypatch.setattr(prov, "CURATED_TARGET_AIDS", {})
    monkeypatch.setattr(prov, "fetch_pdb_cocrystals_for_uniprot", lambda *x, **kw: ([], 0, []))
    with httpx.Client(transport=httpx.MockTransport(reply)) as c:
        result = prov.audit_compound_target(
            "P14416",
            ident,
            client=c,
            cache=LitmusCache(tmp_path / "d2.sqlite"),
            include_interference=False,
            include_bindingdb=False,
            include_analogs=False,
        )
    assert len(result.evidence_records) == 1
    assert result.biophysical_binding_confirmed and not result.functional_activity_confirmed
    assert "Biophysical binding" in _describe_assay_vote_role(result.evidence_records[0])


# ---------------------------------------------------------------------------
# 3. Fail-Closed Discovery Pagination & Message-Only HTTP-200 Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["chembl_message", "pubchem_message", "chembl_next_page"])
def test_rc_discovery_reconciles_sources_and_recovers(tmp_path: Path, scenario: str) -> None:
    uid = "P00533"
    part = classify_mixture_fragments(_S_ALC)
    key = part.parent_inchikey
    identity = ChemicalIdentity(
        query=f"smiles:{_S_ALC}",
        query_type="smiles",
        display_name="synthetic",
        raw_smiles=_S_ALC,
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        chembl_id="CHEMBL123456",
        hygiene=evaluate_chemical_hygiene(_S_ALC),
    )
    single = {
        "target_chembl_id": "CHEMBL203",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "target_components": [{"accession": uid}],
    }
    family = [dict(single, target_type="PROTEIN FAMILY", target_chembl_id=f"CHEMBL{2000 + i}") for i in range(25)]
    activity = {
        "activity_id": 12,
        "assay_chembl_id": "CHEMBL567890",
        "assay_description": "Inhibition of human EGFR",
        "assay_type": "B",
        "canonical_smiles": _S_ALC,
        "molecule_chembl_id": "CHEMBL123456",
        "standard_relation": "=",
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_value": "35",
        "target_chembl_id": "CHEMBL203",
        "target_organism": "Homo sapiens",
    }
    recovered = False

    def serve(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("target.json"):
            if scenario == "chembl_message" and not recovered:
                return httpx.Response(200, json={"Message": "Temporarily unavailable"})
            if scenario == "chembl_next_page" and not recovered:
                second = req.url.params.get("offset") == "25"
                return httpx.Response(
                    200,
                    json={
                        "targets": [single] if second else family,
                        "page_meta": {
                            "limit": 25,
                            "total_count": 26,
                            "offset": 25 if second else 0,
                            "next": None if second else "/chembl/api/data/target.json?offset=25&limit=25",
                        },
                    },
                )
            return httpx.Response(200, json={"targets": [single], "page_meta": {"total_count": 1, "next": None}})
        if path.endswith("activity.json"):
            return httpx.Response(200, json={"activities": [activity], "page_meta": {"total_count": 1, "next": None}})
        if path.endswith("/aids/JSON"):
            if scenario == "pubchem_message" and not recovered:
                return httpx.Response(200, json={"Message": "Temporarily unavailable"})
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No AIDs found"}})
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": [], "count": "0"}})
        raise AssertionError(req.url)

    metadata = {"gene_names": ["EGFR"], "full_name": "Epidermal growth factor receptor", "refseq_proteins": []}
    with (
        httpx.Client(transport=httpx.MockTransport(serve)) as session,
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "_get_uniprot_crossrefs", return_value=metadata),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):

        def _run(db: str) -> tuple[str, bool]:
            res = prov.audit_compound_target(
                uid,
                identity,
                include_bindingdb=False,
                include_interference=False,
                include_analogs=False,
                client=session,
                cache=LitmusCache(tmp_path / db),
            )
            return res.verdict, res.coverage.direct_evidence_complete

        first = _run("cache.db")
        recovered = True
        retry = _run("cache.db")
        fresh = _run("fresh.db")

    assert fresh == ("CONFIRMED_ACTIVE", True)
    if scenario == "chembl_next_page":
        assert first == fresh
    else:
        assert first == ("INCOMPLETE_COVERAGE", False)
    assert retry == fresh


# ---------------------------------------------------------------------------
# 4. CXSMILES `|r|` Relative Stereoconfiguration Handling
# ---------------------------------------------------------------------------


def test_rc_cxsmiles_relative_stereo_flag() -> None:
    smiles_rel = "CCCC[S@+]([O-])c1sc2nc(cc(-c3ccccc3)c2c1N)-c1cccs1 |r|"
    smiles_abs = smiles_rel.removesuffix(" |r|")
    q_abs = classify_mixture_fragments(smiles_abs)
    rel_tier, _, _ = classify_relationship(q_abs.parent_canonical_smiles or "", q_abs.parent_inchikey or "", smiles_rel)
    assert rel_tier == "STEREOISOMER_OR_RACEMATE"

    # Symmetric: relative query against absolute candidate must also NOT match EXACT_STEREO
    q_rel = classify_mixture_fragments(smiles_rel)
    assert "RELATIVE_STEREO_R" in q_rel.enhanced_stereo_groups
    rev_tier, _, _ = classify_relationship(q_rel.parent_canonical_smiles or "", q_rel.parent_inchikey or "", smiles_abs)
    assert rev_tier == "STEREOISOMER_OR_RACEMATE"


# ---------------------------------------------------------------------------
# 5. Swap Authoritative SDF, Case-Insensitive/Duplicate Headers, Symmetry & Cofactors
# ---------------------------------------------------------------------------


@pytest.fixture
def _swap_panel(monkeypatch: pytest.MonkeyPatch):
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    rows = sorted(
        json.loads((bdir / "exp4b_swap_Q96KQ7_vs_P15428.json").read_text(encoding="utf-8"))["regime_a"]["rows"],
        key=lambda r: -r["label"],
    )
    monkeypatch.setattr(sw, "fetch_pdb_cocrystals_for_uniprot", lambda *a, **kw: ([], 0, []))
    control = [SimpleNamespace(verdict="KNOWN_INACTIVE", direct_evidence_complete=True) for _ in rows]
    monkeypatch.setattr(sw, "triage_compound_batch", lambda *a, **kw: SimpleNamespace(items=control))
    monkeypatch.setattr(cli, "build_swap_manifest", partial(sw.build_swap_manifest, n_boot=5))
    monkeypatch.setattr(cli, "evaluate_paired_swap", partial(sw.evaluate_paired_swap, n_boot=5, n_perm=5))
    return rows, control


def _plan_ehmt2(rows: list[dict]) -> dict:
    cands = [{"id": str(r["cid"]), "smiles": r["smiles"], "label": r["label"]} for r in rows]
    return cli.build_swap_manifest(cands, intended_uniprot="Q96KQ7", control_uniprot="P15428")


def test_rc_sd_molblock_remains_authoritative_in_swap_plan(_swap_panel, tmp_path: Path) -> None:
    rows, _ = _swap_panel
    path = tmp_path / "stale.sdf"
    with Chem.SDWriter(str(path)) as writer:
        for i, r in enumerate(rows):
            mol = Chem.MolFromSmiles(r["smiles"])
            mol.SetProp("_Name", str(r["cid"]))
            mol.SetProp("label", str(r["label"]))
            mol.SetProp("SMILES", rows[(i + 1) % 15 + i // 15 * 15]["smiles"])
            writer.write(mol)
    result = CliRunner().invoke(
        app,
        ["swap-plan", "-i", str(path), "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428", "--json"],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads(result.output)
    good = {str(r["cid"]): r["inchikey"] for r in rows}
    wrong = [c["id"] for c in manifest["candidates"] if c["inchikey"] != good[c["id"]]]
    assert not wrong
    assert any("disagreeing with molblock" in w for w in manifest["warnings"])


@pytest.mark.parametrize("header", ["inchikey", "InChIKey"])
def test_rc_score_swap_rejects_conflicting_identity_columns(_swap_panel, tmp_path: Path, header: str) -> None:
    rows, _ = _swap_panel
    manifest = _plan_ehmt2(rows)
    assert manifest["status"] == "APPROVED_FOR_FOLDING"
    mpath = tmp_path / "clean.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    pred = tmp_path / "bad.csv"
    with pred.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", header, "score_intended", "score_control"])
        for i, r in enumerate(rows):
            w.writerow([rows[(i + 15) % 30]["cid"], manifest["candidates"][i]["inchikey"], r["prob_intended"], r["prob_control_15pgdh"]])
    res = CliRunner().invoke(app, ["score-swap", "--manifest", str(mpath), "--predictions", str(pred), "--json"])
    assert res.exit_code != 0


def test_rc_score_swap_rejects_ambiguous_duplicate_headers(_swap_panel, tmp_path: Path) -> None:
    rows, _ = _swap_panel
    manifest = _plan_ehmt2(rows)
    mpath = tmp_path / "clean.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    pred = tmp_path / "dup_hdr.csv"
    with pred.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "inchikey", "InChIKey", "score_intended", "score_control"])
        w.writerow([rows[0]["cid"], rows[0]["inchikey"], rows[0]["inchikey"], 0.8, 0.2])
    res = CliRunner().invoke(app, ["score-swap", "--manifest", str(mpath), "--predictions", str(pred), "--json"])
    assert res.exit_code != 0
    assert "duplicate" in res.output.lower()


def test_rc_conflicted_control_negative_is_held(_swap_panel) -> None:
    rows, control = _swap_panel
    assert rows[-1]["label"] == 0
    control[-1].verdict = "CONFLICTING_EXPERIMENTAL_EVIDENCE"
    manifest = _plan_ehmt2(rows)
    assert manifest["status"] == "ON_HOLD_FAILED_PREFLIGHT"


def test_rc_explicit_cofactor_matches_default() -> None:
    default, _ = sw.resolve_target_for_swap("Q96KQ7")
    assert default is not None
    specs_path = sw.resolve_target_specs_path()
    assert specs_path is not None
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    cache = Mock()
    cache.get_json.return_value = {"sequence": specs[default["target_slug"]]["sequence"]}
    explicit, _ = sw.resolve_target_for_swap("Q96KQ7", cofactors=["SAM"], cache=cache)
    assert explicit is not None
    assert explicit["target_hash"] == default["target_hash"]


# ---------------------------------------------------------------------------
# 6. SDF->CSV Round-Trip, Interference Partitioning & CNS MPO Charge States
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tag", ["smiles", "SMILES"])
@pytest.mark.parametrize("gz", [False, True])
def test_rc_cli_sdf_csv_reload_same_stereo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tag: str, gz: bool) -> None:
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cache"))
    sdf = tmp_path / "poses.sdf"
    csvp = tmp_path / "audit.csv"
    htmlp = tmp_path / "audit.html"
    mol = Chem.AddHs(Chem.MolFromSmiles(_S_ALC))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol.SetProp("_Name", "confidential-label")
    mol.SetProp("sample_id", "000712")
    mol.SetProp(tag, _R_ALC)
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(mol)
    if gz:
        data = sdf.read_bytes()
        sdf = tmp_path / "poses.sdf.gz"
        sdf.write_bytes(gzip.compress(data))

    requests: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(str(req.url))
        return httpx.Response(404, json={})

    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("15-PGDH", "HPGD", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov.httpx, "Client", return_value=httpx.Client(transport=httpx.MockTransport(handler))),
    ):
        res = CliRunner().invoke(
            app,
            [
                "triage", "-u", "P15428", "-i", str(sdf), "-o", str(csvp),
                "--html", str(htmlp), "--json", "--no-interference", "--no-bindingdb",
            ],
        )
    assert res.exit_code == 0, res.output
    with csvp.open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    record = json.loads(res.stdout)["items"][0]
    assert record["structure_warnings"]
    assert "STRUCTURE_TAG_DISAGREEMENT" in htmlp.read_text(encoding="utf-8")
    assert row["sample_id"] == "000712"
    assert not any("confidential-label" in r or "000712" in r for r in requests)
    assert row["litmus_inchikey"] == Chem.MolToInchiKey(Chem.RemoveHs(mol))
    reimported = _read_triage_input_file(csvp)[0][0]["compound"].split(":", 1)[1]
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(reimported)) == row["litmus_inchikey"]
    assert any("disagrees" in t for t in row.values())


def _mk_interf_table(outcome: str | None) -> dict:
    return {
        "Table": {
            "Columns": {"Column": ["AID", "SID", "Activity Outcome"]},
            "Row": [{"Cell": ["602224", "17", outcome]}] if outcome else [],
        }
    }


def _run_interf_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: LitmusCache, exact: dict, stereo: dict):
    md = inf._SPEC_BY_AID[602224]
    monkeypatch.setattr(inf, "verify_counter_screen_metadata", lambda *a, **k: (md, None))
    monkeypatch.setattr(inf, "PUBCHEM_AID_CACHE_DIR", tmp_path)
    monkeypatch.setattr(inf.time, "sleep", lambda *a: None)
    ident = ChemicalIdentity.model_construct(
        parent_inchikey="WAPNOHKVXSQRPX-ZETCQYMHSA-N",
        display_name="x",
        query="x",
        pubchem_cid=1,
        related_substances=[
            RelatedSubstance(cid=1, smiles=_S_ALC, relationship="EXACT_STEREO"),
            RelatedSubstance(cid=2, smiles=_R_ALC, relationship="STEREOISOMER_OR_RACEMATE"),
        ],
    )

    def serve(req: httpx.Request) -> httpx.Response:
        body = exact if "/cid/1/" in str(req.url) else stereo
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(serve)) as session:
        return inf.profile_assay_interference(ident, aids=[602224], client=session, cache=cache)


def test_rc_malformed_summary_is_incomplete_and_retryable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = LitmusCache(tmp_path / "cache.sqlite")
    first = _run_interf_profile(tmp_path, monkeypatch, cache, {"Message": "Temporarily unavailable"}, _mk_interf_table(None))
    retry = _run_interf_profile(tmp_path, monkeypatch, cache, _mk_interf_table("Active"), _mk_interf_table(None))
    assert (first.coverage.complete, retry.direct_counter_screen_hits) == (False, 1)


def test_rc_exact_inactive_survives_stereo_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = LitmusCache(tmp_path / "cache.sqlite")
    result = _run_interf_profile(tmp_path, monkeypatch, cache, _mk_interf_table("Inactive"), _mk_interf_table("Active"))
    alpha = AssayEvidenceItem(
        source="pubchem_bioassay",
        assay_id="AID:504339",
        assay_role="primary_qhts",
        assay_modality="direct_biochemical_inhibition",
        readout_technology="ALPHASCREEN_ALPHALISA",
        relationship="EXACT_STEREO",
        outcome="Active",
        url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504339",
    )
    advisory = prov.build_readout_interference_advisory([alpha], result)
    assert advisory.alphascreen_counter_screens_tested == 1
    assert advisory.tested_clean_alphascreen_aids == [602224]


def test_rc_ionized_amitriptyline_salt_matches_free_base_and_quaternary_cation() -> None:
    base = compute_cns_mpo("CN(C)CCC=C1c2ccccc2CCc2ccccc21")
    salt = compute_cns_mpo("C[NH+](C)CCC=C1c2ccccc2CCc2ccccc21.[Cl-]")
    assert (base.charge_state_ph74, base.bbb_tier) == (salt.charge_state_ph74, salt.bbb_tier) == ("cationic", "MODERATE")
    assert compute_cns_mpo("C[N+](C)(C)CCO").charge_state_ph74 == "cationic"
    # Neutral nitrobenzene must NOT be misclassified as a permanent cation!
    assert compute_cns_mpo("O=[N+]([O-])c1ccccc1").charge_state_ph74 == "neutral"
