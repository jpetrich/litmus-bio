"""v0.4.0 RC3 External Review Closure & Adversarial Regression Suite (30 checks).

Covers:
1. Functional vs. binding assay endpoint separation without isotope-alone overcorrection
   (12 ChEMBL controls + tritiated functional readouts: `[3H]phosphoinositol release`,
   `[3H]dopamine/serotonin/norepinephrine uptake`, `[3H]thymidine mitogenesis`, `[35S]GTP-gamma-S`,
   forskolin cAMP, and `[3H]ketanserin` radioligand binding controls).
2. Multi-ID swap manifest preservation & reconciliation across `swap-plan` and `score-swap`
   (`clean`, `cid`-only, `shift` local ID vs CID rejected, `keys` shifted rejected) plus
   structural-column conflict detection at planning (`InChIKey` / secondary `canonical_smiles`).
3. Cache-namespace upgrade immunity (`target_meta_v7`, `pubchem_assaysummary_v3`, `chembl_hier_v5`)
   and malformed counter-screen table handling (`missing` column, `short` truncated row, `lowercase` header).
4. Field-level ChEMBL `/molecule.json` validation (`healthy`, `message`, `missing_molecule_id`,
   `missing_smiles`, `missing_hierarchy`, `blank_hierarchy`).
"""

from __future__ import annotations

import csv
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from rdkit import Chem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit import interference as inf
from litmus_bio.audit import provenance as prov
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    evaluate_chemical_hygiene,
)
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.config import resolve_benchmarks_dir

# =============================================================================
# 1. Functional vs. Binding Endpoint Classification (No Isotope-Alone Trigger)
# =============================================================================

_RC3_READOUT_RECORDS: dict[int, dict] = {
    33447: {
        "activity_id": 33447,
        "assay_chembl_id": "CHEMBL616880",
        "assay_description": "In vitro binding affinity at human cloned 5-hydroxytryptamine 2A receptor of HEK293 cells by [3H]ketanserin displacement.",
        "assay_type": "B",
        "canonical_smiles": "Cc1cc2c(cc1C(F)(F)F)N(C(=O)Nc1ccc(OCc3cncn3C)nc1)CC2",
        "molecule_chembl_id": "CHEMBL55969",
        "pchembl_value": "7.00",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "100.0",
        "target_chembl_id": "CHEMBL224",
        "target_organism": "Homo sapiens",
    },
    45765: {
        "activity_id": 45765,
        "assay_chembl_id": "CHEMBL616889",
        "assay_description": "Compound was tested for its binding affinity against 5-hydroxytryptamine 2A receptor in human cloned receptors in HEK 293 cells using [3H]ketanserin",
        "assay_type": "B",
        "canonical_smiles": "COc1ccc(NS(=O)(=O)c2ccc(Br)cc2)cc1N1CCN(C)CC1",
        "molecule_chembl_id": "CHEMBL292759",
        "pchembl_value": "5.90",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "1258.93",
        "target_chembl_id": "CHEMBL224",
        "target_organism": "Homo sapiens",
    },
    72349: {
        "activity_id": 72349,
        "assay_chembl_id": "CHEMBL617514",
        "assay_description": "In vitro binding affinity towards human 5-hydroxytryptamine 2A receptor expressed in HEK293 cells was determined using [3H]ketanserin as radioligand",
        "assay_type": "B",
        "canonical_smiles": "NCCc1cn2c3c(cccc13)CCC2",
        "molecule_chembl_id": "CHEMBL171774",
        "pchembl_value": "6.10",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "794.0",
        "target_chembl_id": "CHEMBL224",
        "target_organism": "Homo sapiens",
    },
    114223: {
        "activity_id": 114223,
        "assay_chembl_id": "CHEMBL843115",
        "assay_description": "Activity was evaluated in human mu opioid receptors transfected with CHO cells by [35S]GTP-gamma-S, assay",
        "assay_type": "F",
        "canonical_smiles": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@]24CC[C@@]3(C[C@H]2C(C)(C)C(C)(C)O4)C1C5",
        "molecule_chembl_id": "CHEMBL2110315",
        "pchembl_value": "8.72",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "1.9",
        "target_chembl_id": "CHEMBL233",
        "target_organism": "Homo sapiens",
    },
    476641: {
        "activity_id": 476641,
        "assay_chembl_id": "CHEMBL749736",
        "assay_description": "Stimulation of [35S]GTP-gamma-S, binding to recombinant human Opioid receptor mu 1 expressed in CHO cells",
        "assay_type": "F",
        "canonical_smiles": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2c2[nH]c4ccccc4c2C[C@@]3(CCCc2ccccc2)C1C5",
        "molecule_chembl_id": "CHEMBL2113380",
        "pchembl_value": "7.67",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "21.5",
        "target_chembl_id": "CHEMBL233",
        "target_organism": "Homo sapiens",
    },
    1422795: {
        "activity_id": 1422795,
        "assay_chembl_id": "CHEMBL837403",
        "assay_description": "Effective concentration towards 5-hydroxytryptamine 2A receptors transfected in HEK293 cells was determined by measuring [3H]phosphoinositol release",
        "assay_type": "F",
        "canonical_smiles": "COc1ccc2c(c1)C(C)CNCC2",
        "molecule_chembl_id": "CHEMBL361742",
        "pchembl_value": "6.03",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "940.0",
        "target_chembl_id": "CHEMBL224",
        "target_organism": "Homo sapiens",
    },
    1503257: {
        "activity_id": 1503257,
        "assay_chembl_id": "CHEMBL832936",
        "assay_description": "Inhibition of [3H]dopamine uptake in HEK293 cells expressing human dopamine transporter",
        "assay_type": "F",
        "canonical_smiles": "COC(=O)C(c1ccccc1)C1CCCCN1.Cl",
        "molecule_chembl_id": "CHEMBL1722",
        "pchembl_value": "7.70",
        "standard_relation": "=",
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_value": "19.9",
        "target_chembl_id": "CHEMBL238",
        "target_organism": "Homo sapiens",
    },
    1503259: {
        "activity_id": 1503259,
        "assay_chembl_id": "CHEMBL827824",
        "assay_description": "Inhibition of [3H]norepinephrine uptake in HEK293 cells expressing human norepinephrine transporter",
        "assay_type": "F",
        "canonical_smiles": "COC(=O)C(c1ccccc1)C1CCCCN1.Cl",
        "molecule_chembl_id": "CHEMBL1722",
        "pchembl_value": "7.29",
        "standard_relation": "=",
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_value": "51.0",
        "target_chembl_id": "CHEMBL222",
        "target_organism": "Homo sapiens",
    },
    1682364: {
        "activity_id": 1682364,
        "assay_chembl_id": "CHEMBL859242",
        "assay_description": "Inhibition of [3H] serotonin uptake into human SERT expressed in HEK293 cells",
        "assay_type": "F",
        "canonical_smiles": "CCCC(C(=O)c1ccc(C)cc1)N1CCCC1",
        "molecule_chembl_id": "CHEMBL201960",
        "pchembl_value": "5.56",
        "standard_relation": "=",
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_value": "2780.0",
        "target_chembl_id": "CHEMBL228",
        "target_organism": "Homo sapiens",
    },
    1724809: {
        "activity_id": 1724809,
        "assay_chembl_id": "CHEMBL871223",
        "assay_description": "Intrinsic activity against dopamine D2(long) receptor assessed as [3H]thymidine uptake in CHO cells by mitogenesis assay",
        "assay_type": "F",
        "canonical_smiles": "COc1ccccc1N1CCN(Cc2cnn(-c3ccccc3)c2)CC1",
        "molecule_chembl_id": "CHEMBL379602",
        "pchembl_value": "9.55",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "0.28",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
    2064809: {
        "activity_id": 2064809,
        "assay_chembl_id": "CHEMBL926382",
        "assay_description": "Agonist activity at human cloned dopamine D2L receptor expressed in CHO cells assessed as stimulation of [35S]GTPgammaS binding",
        "assay_type": "F",
        "canonical_smiles": "NCCc1ccc(O)c(O)c1",
        "molecule_chembl_id": "CHEMBL59",
        "pchembl_value": "6.68",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "209.0",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
    2144627: {
        "activity_id": 2144627,
        "assay_chembl_id": "CHEMBL939920",
        "assay_description": "Agonist activity at human dopamine D2 receptor expressed in CHO cells assessed as inhibition of forskolin-stimulated cAMP production",
        "assay_type": "F",
        "canonical_smiles": "CCCN1CCC[C@@H]2Cc3c(ccc(O)c3O)C[C@H]21",
        "molecule_chembl_id": "CHEMBL405519",
        "pchembl_value": "9.19",
        "standard_relation": "=",
        "standard_type": "EC50",
        "standard_units": "nM",
        "standard_value": "0.65",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
}


@pytest.mark.parametrize("activity_id", sorted(_RC3_READOUT_RECORDS))
def test_rc3_functional_vs_binding_without_isotope_alone(
    activity_id: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = _RC3_READOUT_RECORDS[activity_id]
    uid, gene = {
        "CHEMBL217": ("P14416", "DRD2"),
        "CHEMBL222": ("P23975", "SLC6A2"),
        "CHEMBL228": ("P31645", "SLC6A4"),
        "CHEMBL238": ("Q01959", "SLC6A3"),
        "CHEMBL224": ("P28223", "HTR2A"),
        "CHEMBL233": ("P35372", "OPRM1"),
    }[a["target_chembl_id"]]
    smi = a["canonical_smiles"]
    info = classify_mixture_fragments(smi)
    assert info.parent_canonical_smiles and info.parent_inchikey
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
        return httpx.Response(
            200, json={"activities": [a], "page_meta": {"total_count": 1, "next": None}}
        )

    monkeypatch.setattr(
        prov,
        "_resolve_target_metadata",
        lambda *x, **kw: (gene, gene, [a["target_chembl_id"]], [], 0, [], []),
    )
    monkeypatch.setattr(prov, "CURATED_TARGET_AIDS", {})
    monkeypatch.setattr(prov, "fetch_pdb_cocrystals_for_uniprot", lambda *x, **kw: ([], 0, []))
    with httpx.Client(transport=httpx.MockTransport(reply)) as c:
        result = prov.audit_compound_target(
            uid,
            ident,
            client=c,
            cache=LitmusCache(tmp_path / f"rc3_{activity_id}.sqlite"),
            include_interference=False,
            include_bindingdb=False,
            include_analogs=False,
        )
    want_binding = activity_id in (33447, 45765, 72349)
    assert result.biophysical_binding_confirmed is want_binding
    assert result.functional_activity_confirmed is (not want_binding)


# =============================================================================
# 2. Cache Namespace Upgrade Immunity & Counter-Screen Row/Header Validation
# =============================================================================


def _make_ident() -> ChemicalIdentity:
    smi = "C[C@H](O)c1ccccc1"
    part = classify_mixture_fragments(smi)
    assert part.parent_canonical_smiles and part.parent_inchikey
    key = part.parent_inchikey
    return ChemicalIdentity(
        query="smiles:" + smi,
        query_type="smiles",
        raw_smiles=smi,
        display_name="example",
        parent_canonical_smiles=part.parent_canonical_smiles,
        parent_inchikey=key,
        inchikey_connectivity=key[:14],
        inchikey_stereo_layer=key.split("-")[1],
        pubchem_cid=123,
        hygiene=evaluate_chemical_hygiene(smi),
    )


def _run_dual_screen(tmp_path: Path) -> tuple[str, bool, list[int]]:
    aids = [99001, 99002]

    def ask(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/aids/JSON"):
            return httpx.Response(200, json={"IdentifierList": {"AID": aids}})
        if path.endswith("/target.json"):
            return httpx.Response(
                200, json={"targets": [], "page_meta": {"total_count": 0, "next": None}}
            )
        if path.endswith("/esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": [], "count": "0"}})
        if path.endswith("/summary/JSON"):
            summaries = [
                {
                    "AID": aid,
                    "Name": "qHTS primary screen for inhibitors of human EGFR",
                    "Method": "screening",
                    "CIDCountAll": 750 if aid == 99001 else 100000,
                }
                for aid in aids
            ]
            return httpx.Response(200, json={"AssaySummaries": {"AssaySummary": summaries}})
        raise AssertionError(req.url)

    def table(aid: int, **_kw):
        return (
            {123: [{"sid": 456, "outcome": "Active"}]}
            if aid == 99001
            else {321: [{"sid": 654, "outcome": "Inactive"}]}
        ), None

    with (
        httpx.Client(transport=httpx.MockTransport(ask)) as session,
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(prov, "_get_uniprot_crossrefs", return_value={"gene_names": ["EGFR"]}),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "detect_target_annotation_conflicts", return_value=([], None)),
        patch.object(prov, "load_pubchem_aid_by_cid", side_effect=table),
    ):
        r = prov.audit_compound_target(
            "P00533",
            _make_ident(),
            client=session,
            cache=LitmusCache(tmp_path / "True"),
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
        )
    return r.verdict, r.coverage.complete, r.coverage.pubchem_aids_checked


def _run_summary(tmp_path: Path, shape: str = "healthy") -> tuple[bool, int]:
    cols, cell = ["AID", "SID"], ["602224", "1"]
    if shape != "missing":
        cols += ["activity outcome" if shape == "lowercase" else "Activity Outcome"]
        if shape != "short":
            cell += ["Active"]

    def serve(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"Table": {"Columns": {"Column": cols}, "Row": [{"Cell": cell}]}}
        )

    with (
        httpx.Client(transport=httpx.MockTransport(serve)) as session,
        patch.object(
            inf, "verify_counter_screen_metadata", return_value=(inf._SPEC_BY_AID[602224], None)
        ),
        patch.object(inf, "PUBCHEM_AID_CACHE_DIR", tmp_path),
        patch.object(inf.time, "sleep", return_value=None),
    ):
        prof = inf.profile_assay_interference(
            _make_ident(),
            aids=[602224],
            client=session,
            cache=LitmusCache(tmp_path / "profile.sqlite"),
        )
    return prof.coverage.complete, prof.direct_counter_screen_hits


def test_rc3_upgrade_invalidates_stale_target_meta_v6(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "True")
    cache.set_json(
        "target_meta_v6",
        "P00533:homo sapiens",
        {
            "target_name": None,
            "gene_symbol": "EGFR",
            "chembl_targets": [],
            "dynamic_pubchem_aids": [{"aid": 99002, "role": "primary_qhts"}],
            "omitted_aids_count": 0,
            "pagination_caps": [],
        },
    )
    restored = _run_dual_screen(tmp_path)
    fresh = _run_dual_screen(tmp_path / "fresh")
    assert fresh == ("PRIMARY_SCREEN_ACTIVE_UNCONFIRMED", True, [99001, 99002])
    assert restored == fresh


def test_rc3_upgrade_invalidates_stale_pubchem_assaysummary_v2(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "profile.sqlite")
    cache.set_json(
        "pubchem_assaysummary_v2",
        "assaysummary:123",
        {"Table": {"Columns": {"Column": ["AID", "SID"]}, "Row": [{"Cell": ["602224", "1"]}]}},
    )
    restored = _run_summary(tmp_path)
    fresh = _run_summary(tmp_path / "fresh")
    assert fresh == (True, 1)
    assert restored == fresh


@pytest.mark.parametrize("shape", ("missing", "short", "lowercase"))
def test_rc3_counter_summary_shapes(tmp_path: Path, shape: str) -> None:
    original = _run_summary(tmp_path, shape)
    retry = _run_summary(tmp_path)
    control = _run_summary(tmp_path / "fresh")
    assert control == (True, 1)
    assert retry == control
    assert original == control or not original[0]


# =============================================================================
# 3. ChEMBL /molecule.json Field-Level Validation (Fail Closed, Never Poison)
# =============================================================================


@pytest.mark.parametrize(
    "variant",
    (
        "healthy",
        "message",
        "missing_molecule_id",
        "missing_smiles",
        "missing_hierarchy",
        "blank_hierarchy",
    ),
)
def test_rc3_degraded_chembl_hierarchy_rows(tmp_path: Path, variant: str) -> None:
    uid = "P14416"
    parent = "CHEMBL3040340"
    hcl = "CHEMBL2368625"
    parent_smi = "CS(=O)(=O)Oc1ccc2c(c1)CCN(CC[C@H]1CC[C@H](NC(=O)/C=C/c3ccccc3F)CC1)CC2"
    hcl_smi = parent_smi + ".Cl"

    def molecule(mid: str, smiles: str) -> dict:
        return {
            "molecule_chembl_id": mid,
            "molecule_hierarchy": None
            if mid == parent
            else {"parent_chembl_id": parent, "molecule_chembl_id": mid},
            "molecule_structures": {
                "canonical_smiles": smiles,
                "standard_inchi_key": Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)),
            },
        }

    mols = [molecule(parent, parent_smi), molecule(hcl, hcl_smi)]
    activity = {
        "activity_id": 223356,
        "canonical_smiles": hcl_smi,
        "molecule_chembl_id": hcl,
        "parent_molecule_chembl_id": parent,
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_value": "79.43",
        "standard_units": "nM",
        "pchembl_value": "7.10",
        "assay_chembl_id": "CHEMBL674348",
        "assay_type": "B",
        "assay_description": "Binding affinity against human Dopamine receptor D2 expressed in CHO cells by using [125I]iodosulpiride as radioligand",
    }
    healthy = False

    def mocked(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        params = req.url.params

        def page(group: str, rows: list[dict]) -> httpx.Response:
            return httpx.Response(
                200, json={group: rows, "page_meta": {"total_count": len(rows), "next": None}}
            )

        if path.endswith("/cids/JSON"):
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}
            )
        if path.endswith("/molecule.json"):
            prefix = params.get("molecule_structures__standard_inchi_key__istartswith", "")
            rows = [
                json.loads(json.dumps(m))
                for m in mols
                if m["molecule_structures"]["standard_inchi_key"].startswith(prefix)
            ]
            data = {"molecules": rows, "page_meta": {"total_count": len(rows), "next": None}}
            if not healthy:
                if variant == "message":
                    data = {"Message": "Temporary outage"}
                else:
                    mol = data["molecules"][0]
                    if variant == "missing_molecule_id":
                        mol.pop("molecule_chembl_id")
                    elif variant == "missing_smiles":
                        mol["molecule_structures"].pop("canonical_smiles")
                    elif variant == "missing_hierarchy":
                        mol.pop("molecule_hierarchy")
                    elif variant == "blank_hierarchy":
                        mol["molecule_hierarchy"] = {}
            return httpx.Response(200, json=data)
        for m in mols:
            if path.endswith("/molecule/" + m["molecule_chembl_id"] + ".json"):
                return httpx.Response(200, json=m)
        if path.endswith("/activity.json"):
            for key in ["molecule_chembl_id", "parent_molecule_chembl_id", "target_chembl_id"]:
                requested = params.get(key) or params.get(key + "__in")
                if requested and activity[key] not in requested.split(","):
                    return page("activities", [])
            return page("activities", [activity])
        raise AssertionError(req.url)

    with (
        httpx.Client(transport=httpx.MockTransport(mocked)) as client,
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(
            prov,
            "_resolve_target_metadata",
            side_effect=lambda *a, **kw: ("D2", "DRD2", ["CHEMBL217"], [], 0, [], []),
        ),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):

        def audit(db: str) -> tuple[str, bool, bool]:
            r = prov.audit_compound_target(
                uid,
                "smiles:" + parent_smi,
                client=client,
                cache=LitmusCache(tmp_path / db),
                include_bindingdb=False,
                include_analogs=False,
                include_interference=False,
            )
            return (
                r.verdict,
                r.coverage.direct_evidence_complete,
                r.biophysical_binding_confirmed,
            )

        first = audit("reused")
        healthy = True
        retry = audit("reused")
        control = audit("fresh")

    assert control == ("CONFIRMED_ACTIVE", True, True)
    assert retry == control
    assert first == control or first == ("INCOMPLETE_COVERAGE", False, False)


# =============================================================================
# 4. Multi-ID Swap Manifest Preservation & Structural Column Validation
# =============================================================================


@pytest.fixture(scope="module")
def rc3_panel():
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    d = bdir / "exp4b_swap_Q96KQ7_vs_P15428.json"
    return sorted(
        json.loads(d.read_text(encoding="utf-8"))["regime_a"]["rows"],
        key=lambda r: -r["label"],
    )


def _write_csv(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def _plan_cli(tmp: Path, rows: list[dict]) -> dict | None:
    source = _write_csv(tmp / "panel.csv", rows)
    items = [
        SimpleNamespace(verdict="KNOWN_INACTIVE", direct_evidence_complete=True)
        for _ in rows
    ]
    with (
        patch.object(sw, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(sw, "triage_compound_batch", return_value=SimpleNamespace(items=items)),
        patch.object(cli, "build_swap_manifest", partial(sw.build_swap_manifest, n_boot=5)),
    ):
        r = CliRunner().invoke(
            cli.app,
            [
                "swap-plan",
                "-i",
                source,
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "-o",
                str(tmp / "plan.json"),
                "--json",
            ],
        )
    if r.exit_code:
        assert r.exit_code == 2, r.exception
        return None
    return json.loads(r.output)


def _score_cli(tmp: Path, rows: list[dict]) -> tuple | None:
    source = _write_csv(tmp / "predictions.csv", rows)
    with patch.object(
        cli, "evaluate_paired_swap", partial(sw.evaluate_paired_swap, n_boot=5, n_perm=5)
    ):
        r = CliRunner().invoke(
            cli.app, ["score-swap", "-m", str(tmp / "plan.json"), "-p", source, "--json"]
        )
    if r.exit_code:
        assert r.exit_code == 2, r.exception
        return None
    s = json.loads(r.output)
    return (
        s["counts"]["n_matched"],
        s["intended_roc_auc"]["estimate"],
        s["paired_delta_auc"]["delta_a_minus_b"],
        s["exploratory_only"],
    )


@pytest.fixture(scope="module")
def rc3_paired_dir(tmp_path_factory: pytest.TempPathFactory, rc3_panel) -> Path:
    path = tmp_path_factory.mktemp("rc3_paired")
    rows = [
        {"id": f"S{i + 1:03}", "CID": r["cid"], "SMILES": r["smiles"], "label": r["label"]}
        for i, r in enumerate(rc3_panel)
    ]
    m = _plan_cli(path, rows)
    assert m is not None and m["status"] == "APPROVED_FOR_FOLDING"
    assert m["candidates"][0]["identifiers"] == {"id": "S001", "cid": str(rc3_panel[0]["cid"])}
    return path


@pytest.mark.parametrize("cid_column", ["CID", "pubchem_cid"])
@pytest.mark.parametrize("mode", ["clean", "cid", "shift", "keys"])
def test_rc3_multi_id_swap_reconciliation(
    rc3_panel, rc3_paired_dir: Path, mode: str, cid_column: str
) -> None:
    rows = []
    for i, r in enumerate(rc3_panel):
        j = (i + 15) % 30 if mode in ("shift", "keys") else i
        item = {
            "id": f"S{j + 1:03}",
            cid_column: r["cid"],
            "score_intended": r["prob_intended"],
            "score_control": r["prob_control_15pgdh"],
        }
        if mode == "cid":
            del item["id"]
        if mode == "keys":
            item["InChIKey"] = r["inchikey"]
        rows.append(item)
    result = _score_cli(rc3_paired_dir, rows)
    if mode in ("clean", "cid"):
        assert result == (30, 0.8844, 0.3111, False)
    else:
        assert result is None


@pytest.mark.parametrize("bad", ["clean", "key", "second_smiles"])
def test_rc3_plan_validates_all_structure_columns(rc3_panel, tmp_path: Path, bad: str) -> None:
    rows = []
    for i, r in enumerate(rc3_panel):
        other = rc3_panel[(i + 15) % 30]
        rec = {
            "CID": r["cid"],
            "SMILES": r["smiles"],
            "label": r["label"],
            "InChIKey": (other if bad == "key" else r)["inchikey"],
        }
        if bad == "second_smiles":
            rec["canonical_smiles"] = other["smiles"]
        rows.append(rec)
    m = _plan_cli(tmp_path, rows)
    if bad == "clean":
        assert m is not None and m["status"] == "APPROVED_FOR_FOLDING"
    else:
        assert m is None or m["status"] != "APPROVED_FOR_FOLDING"


def test_disagreeing_pubchem_aliases_hold_plan(rc3_panel, tmp_path: Path) -> None:
    rows = [
        {
            "id": f"S{i + 1:03}",
            "CID": r["cid"],
            "pubchem_cid": r["cid"],
            "smiles": r["smiles"],
            "label": r["label"],
        }
        for i, r in enumerate(rc3_panel)
    ]
    rows[0]["pubchem_cid"] = "999999999"
    result = _plan_cli(tmp_path, rows)
    assert result is not None and result["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert any("contradictory identifiers" in msg for msg in result["hold_reasons"])


def test_legacy_pubchem_cid_manifest_is_checked(rc3_panel, rc3_paired_dir: Path) -> None:
    m = json.loads((rc3_paired_dir / "plan.json").read_text(encoding="utf-8"))
    for candidate in m["candidates"]:
        ids = candidate["identifiers"]
        ids["pubchem_cid"] = ids.pop("cid")
    m["manifest_sha256"] = sw.compute_manifest_sha256(m)
    rows = [
        {
            "id": f"S{i + 1:03}",
            "CID": str(r["cid"]),
            "score_intended": r["prob_intended"],
            "score_control": r["prob_control_15pgdh"],
        }
        for i, r in enumerate(rc3_panel)
    ]
    clean = sw.evaluate_paired_swap(m, rows, n_boot=5, n_perm=5)
    assert clean["paired_delta_auc"]["delta_a_minus_b"] == 0.3111
    rows[0]["CID"], rows[1]["CID"] = rows[1]["CID"], rows[0]["CID"]
    with pytest.raises(ValueError, match="contradictory identifiers"):
        sw.evaluate_paired_swap(m, rows, n_boot=5, n_perm=5)
    assert sw.verify_manifest_signature(m)
