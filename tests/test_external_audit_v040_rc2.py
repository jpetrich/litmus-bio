"""v0.4.0 RC2 External Audit & Invariant Regression Suite.

Covers all 25 checks from `litmus-rc2-review` PLUS property/invariant tests:
1. Order-invariant ChEMBL parent/salt hierarchy & `parent_molecule_chembl_id` query path
   (`(parent -> salt)` == `(salt -> parent)` == cold cache).
2. Strict `page_meta` validation & pagination on ChEMBL `/target.json` and `/molecule.json`
   (empty `page_meta`, `"Message"` payloads, `>25` stereoisomer pagination).
3. PubChem dynamic primary screen pooling (medium primary alongside large primary + cap omission).
4. PubChem `assaysummary` required-column validation (`AID` + `Activity Outcome`/`Outcome`) without
   cache poisoning.
5. Receptor radioligand / tracer / competition binding separation from functional signaling across
   all 7 `records.json` cases, all 27 challenge-set receptor assays (`0/27` false functional calls),
   `[35S]GTPgammaS` functional control, and non-human native tissue vs. human-in-host-cell gating.
6. Shared identifier schema across `swap-plan`, `score-swap`, and Python SDK (`build_swap_manifest`
   / `evaluate_paired_swap`) plus representation invariance (`CSV`, `Parquet`, `SDF`, `dict`).
7. Typed Python SDK `smiles` dict key privacy (zero `/compound/name/` or `/molecule/search.json`
   leaks for alphabetic SMILES like `NCCCCCCN`) and CXSMILES `|r|` detection with trailing titles.
"""

from __future__ import annotations

import csv
import itertools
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
from litmus_bio.chem.identity import ChemicalIdentity, classify_relationship
from litmus_bio.config import resolve_benchmarks_dir

# =============================================================================
# 1. CXSMILES |r| With Optional Trailing Title & Typed SDK SMILES Field
# =============================================================================


@pytest.mark.parametrize("suffix", ["", " sample_42", "\tcmpd_99 |note|"])
def test_rc2_relative_cxsmiles_with_optional_title(suffix: str) -> None:
    absolute = "C[C@H](O)c1ccccc1"
    query = classify_mixture_fragments(absolute)
    candidate = absolute + " |r|" + suffix
    assert Chem.MolFromSmiles(candidate) is not None
    assert query.parent_canonical_smiles and query.parent_inchikey
    rel = classify_relationship(
        query.parent_canonical_smiles, query.parent_inchikey, candidate
    )[0]
    assert rel == "STEREOISOMER_OR_RACEMATE"


@pytest.mark.parametrize("key", ["smiles", "SMILES", "canonical_smiles", "litmus_smiles", "compound"])
def test_rc2_typed_sdk_smiles_field_uses_structure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    urls: list[str] = []
    smiles = "NCCCCCCN"

    def reply(req: httpx.Request) -> httpx.Response:
        urls.append(str(req.url))
        if req.url.path.endswith("/molecule.json"):
            return httpx.Response(
                200,
                json={"molecules": [], "page_meta": {"total_count": 0, "next": None}},
            )
        return httpx.Response(404, json={})

    monkeypatch.setattr(prov, "CURATED_TARGET_AIDS", {})
    monkeypatch.setattr(
        prov,
        "_resolve_target_metadata",
        lambda *a, **k: ("Human D2", "DRD2", [], [], 0, [], []),
    )
    monkeypatch.setattr(
        prov, "fetch_pdb_cocrystals_for_uniprot", lambda *a, **k: ([], 0, [])
    )
    value = "smiles:" + smiles if key == "compound" else smiles
    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        result = prov.triage_compound_batch(
            "P14416",
            [{key: value, "id": "local-id"}],
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=client,
            cache=LitmusCache(tmp_path / f"ids_{key}.db"),
        )
    item = result.items[0]
    assert not any("local-id" in u for u in urls)
    assert item.parent_inchikey == Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
    assert not any("/compound/name/" in u or "/molecule/search.json" in u for u in urls)


# =============================================================================
# 2. ChEMBL /target.json & /molecule.json Strict Schema & Pagination Recovery
# =============================================================================


@pytest.mark.parametrize(
    "scenario",
    [
        "healthy",
        "target_empty_page_metadata",
        "molecule_message",
        "molecule_second_page",
    ],
)
def test_rc2_smiles_discovery_recovers(tmp_path: Path, scenario: str) -> None:
    stereos = [
        Chem.MolToSmiles(
            Chem.MolFromSmiles(
                f"C[C{a}H](O)[C{b}H](O)[C{c}H](O)[C{d}H](O)[C{e}H](O)CO"
            ),
            canonical=True,
            isomericSmiles=True,
        )
        for a, b, c, d, e in itertools.product(("@", "@@"), repeat=5)
    ]
    assert len(set(stereos)) == 32

    def molecule(n: int) -> dict:
        return {
            "molecule_chembl_id": f"CHEMBL{900000 + n}",
            "molecule_hierarchy": None,
            "molecule_structures": {"canonical_smiles": stereos[n]},
        }

    exact = molecule(25)
    uid = "P00533"
    query = "smiles:" + stereos[25]
    target = {
        "target_chembl_id": "CHEMBL203",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "target_components": [{"accession": uid}],
    }
    hit = {
        "activity_id": 411,
        "assay_chembl_id": "CHEMBL999996",
        "canonical_smiles": stereos[25],
        "standard_type": "IC50",
        "standard_relation": "=",
        "standard_value": "35",
        "standard_units": "nM",
        "target_chembl_id": "CHEMBL203",
        "target_organism": "Homo sapiens",
        "assay_description": "Enzyme inhibition of human EGFR",
        "assay_type": "B",
        "molecule_chembl_id": exact["molecule_chembl_id"],
    }
    alive = False

    def respond(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/cids/JSON"):
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}
            )
        if path.endswith("/molecule.json"):
            if not alive and scenario == "molecule_message":
                return httpx.Response(200, json={"Message": "Temporarily unavailable"})
            if not alive and scenario == "molecule_second_page":
                off = int(req.url.params.get("offset", 0))
                page = [molecule(i) for i in range(off, min(off + 25, 26))]
                return httpx.Response(
                    200,
                    json={
                        "molecules": page,
                        "page_meta": {
                            "limit": 25,
                            "offset": off,
                            "total_count": 26,
                            "next": "/chembl/api/data/molecule.json?offset=25&limit=25"
                            if off == 0
                            else None,
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "molecules": [exact],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        if path.endswith("/target.json"):
            if not alive and scenario == "target_empty_page_metadata":
                return httpx.Response(200, json={"targets": [], "page_meta": {}})
            return httpx.Response(
                200,
                json={
                    "targets": [target],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        if path.endswith("/activity.json"):
            asked = (
                req.url.params.get("molecule_chembl_id")
                or req.url.params.get("molecule_chembl_id__in")
                or ""
            ).split(",")
            results = [hit] if exact["molecule_chembl_id"] in asked else []
            return httpx.Response(
                200,
                json={
                    "activities": results,
                    "page_meta": {"total_count": len(results), "next": None},
                },
            )
        raise AssertionError(req.url)

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        patch.object(prov, "CURATED_TARGET_AIDS", {uid: {"gene_symbol": "EGFR"}}),
        patch.object(prov, "_get_uniprot_crossrefs", return_value={"gene_names": ["EGFR"]}),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):

        def run(db: str) -> tuple[str, bool, bool]:
            audit = prov.audit_compound_target(
                uid,
                query,
                client=client,
                cache=LitmusCache(tmp_path / db),
                include_analogs=False,
                include_interference=False,
                include_bindingdb=False,
            )
            return (
                audit.verdict,
                audit.coverage.complete,
                audit.coverage.direct_evidence_complete,
            )

        first = run("cache.db")
        alive = True
        retry = run("cache.db")
        fresh = run("fresh.db")

    assert fresh == ("CONFIRMED_ACTIVE", True, True)
    if scenario == "molecule_second_page":
        assert first == fresh
    elif scenario != "healthy":
        assert first == ("INCOMPLETE_COVERAGE", False, False)
    assert retry == fresh


# =============================================================================
# 3. PubChem Primary Screen Pooling, Cap Accounting & Incomplete Summary Retry
# =============================================================================


def _make_chiral_identity() -> ChemicalIdentity:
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


def test_rc2_medium_primary_pooled_beside_large_and_cap_omitted(tmp_path: Path) -> None:
    def run(aids_with_sizes: list[tuple[int, int]], label: str):
        aids = [a for a, _ in aids_with_sizes]
        size_by_aid = dict(aids_with_sizes)

        def ask(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            if path.endswith("/aids/JSON"):
                return httpx.Response(200, json={"IdentifierList": {"AID": aids}})
            if path.endswith("/target.json"):
                return httpx.Response(
                    200,
                    json={"targets": [], "page_meta": {"total_count": 0, "next": None}},
                )
            if path.endswith("/esearch.fcgi"):
                return httpx.Response(
                    200, json={"esearchresult": {"idlist": [], "count": "0"}}
                )
            if path.endswith("/summary/JSON"):
                summaries = [
                    {
                        "AID": aid,
                        "Name": "qHTS primary screen for inhibitors of human EGFR",
                        "Method": "screening",
                        "CIDCountAll": size_by_aid[aid],
                    }
                    for aid in aids
                ]
                return httpx.Response(
                    200, json={"AssaySummaries": {"AssaySummary": summaries}}
                )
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
            return prov.audit_compound_target(
                "P00533",
                _make_chiral_identity(),
                client=session,
                cache=LitmusCache(tmp_path / f"{label}.db"),
                include_interference=False,
                include_analogs=False,
                include_bindingdb=False,
            )

    single = run([(99001, 750)], "one")
    both = run([(99001, 750), (99002, 100000)], "two")
    four_capped = run([(99001, 750), (99002, 100000), (99003, 50000), (99004, 25000)], "four")

    assert single.verdict == "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED"
    assert both.verdict == "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED"
    assert sorted(both.coverage.pubchem_aids_checked) == [99001, 99002]
    assert both.coverage.complete is True
    assert both.coverage.omitted_by_cap == 0

    # When 4 qualifying primary screens exist (cap=3), omission MUST be tracked and complete=False!
    assert four_capped.coverage.omitted_by_cap >= 1
    assert four_capped.coverage.complete is False


def test_rc2_incomplete_assay_summary_does_not_hide_hit_on_retry(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "profile.sqlite")
    restored = False

    def serve(_req: httpx.Request) -> httpx.Response:
        cols = ["AID", "SID"]
        cell = ["602224", "1"]
        if restored:
            cols += ["Activity Outcome"]
            cell += ["Active"]
        return httpx.Response(
            200, json={"Table": {"Columns": {"Column": cols}, "Row": [{"Cell": cell}]}}
        )

    def run(db: LitmusCache) -> tuple[bool, int]:
        with (
            httpx.Client(transport=httpx.MockTransport(serve)) as session,
            patch.object(
                inf,
                "verify_counter_screen_metadata",
                return_value=(inf._SPEC_BY_AID[602224], None),
            ),
            patch.object(inf, "PUBCHEM_AID_CACHE_DIR", tmp_path),
            patch.object(inf.time, "sleep", return_value=None),
        ):
            prof = inf.profile_assay_interference(
                _make_chiral_identity(), aids=[602224], client=session, cache=db
            )
            return prof.coverage.complete, prof.direct_counter_screen_hits

    a = run(cache)
    restored = True
    b = run(cache)
    c = run(LitmusCache(tmp_path / "fresh.sqlite"))
    assert (a, b, c) == ((False, 0), (True, 1), (True, 1))


# =============================================================================
# 4. Order-Invariant ChEMBL Parent vs. Salt Query Invariant
# =============================================================================


def test_rc2_d2_parent_and_salt_order_invariant(tmp_path: Path) -> None:
    uid = "P14416"
    parent_id_str = "CHEMBL3040340"
    hcl_id_str = "CHEMBL2368625"
    parent_smiles = "CS(=O)(=O)Oc1ccc2c(c1)CCN(CC[C@H]1CC[C@H](NC(=O)/C=C/c3ccccc3F)CC1)CC2"
    hcl_smiles = parent_smiles + ".Cl"

    def molecule(mid: str, smiles: str) -> dict:
        return {
            "molecule_chembl_id": mid,
            "molecule_hierarchy": None
            if mid == parent_id_str
            else {"parent_chembl_id": parent_id_str, "molecule_chembl_id": mid},
            "molecule_structures": {
                "canonical_smiles": smiles,
                "standard_inchi_key": Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)),
            },
        }

    mols = [molecule(parent_id_str, parent_smiles), molecule(hcl_id_str, hcl_smiles)]
    activity = {
        "activity_id": 223356,
        "canonical_smiles": hcl_smiles,
        "molecule_chembl_id": hcl_id_str,
        "parent_molecule_chembl_id": parent_id_str,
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

    def reply(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        params = req.url.params

        def page(group: str, rows: list[dict]) -> httpx.Response:
            return httpx.Response(
                200,
                json={group: rows, "page_meta": {"total_count": len(rows), "next": None}},
            )

        if path.endswith("/cids/JSON"):
            return httpx.Response(
                404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}
            )
        if path.endswith("/molecule.json"):
            prefix = params.get("molecule_structures__standard_inchi_key__istartswith", "")
            return page(
                "molecules",
                [m for m in mols if m["molecule_structures"]["standard_inchi_key"].startswith(prefix)],
            )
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
        httpx.Client(transport=httpx.MockTransport(reply)) as client,
        patch.object(prov, "CURATED_TARGET_AIDS", {}),
        patch.object(
            prov,
            "_resolve_target_metadata",
            return_value=("D2", "DRD2", ["CHEMBL217"], [], 0, [], []),
        ),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
    ):

        def audit(q: str, db: str):
            return prov.audit_compound_target(
                uid,
                q,
                client=client,
                cache=LitmusCache(tmp_path / db),
                include_bindingdb=False,
                include_analogs=False,
                include_interference=False,
            )

        parent = audit("smiles:" + parent_smiles, "parent_first")
        parent_id = audit(parent_id_str, "parentid_first")
        salt_id = audit(hcl_id_str, "salt_first")
        warm_parent = audit("smiles:" + parent_smiles, "salt_first")
        warm_salt = audit(hcl_id_str, "parent_first")

    # Query-order invariance: cold parent == warm parent (after salt) == parent ID == cold/warm salt!
    assert parent.identity.chembl_id == parent_id_str
    assert warm_parent.identity.chembl_id == parent_id_str
    assert salt_id.identity.chembl_id == hcl_id_str
    assert warm_salt.identity.chembl_id == hcl_id_str

    for r in (parent, parent_id, salt_id, warm_parent, warm_salt):
        assert r.coverage.complete is True
        assert r.verdict == "CONFIRMED_ACTIVE"
        assert r.biophysical_binding_confirmed is True
        assert r.functional_activity_confirmed is False
        ev_sigs = [(e.substance_or_activity_id, e.relationship) for e in r.evidence_records]
        assert ev_sigs == [("223356", "SINGLE_API_SALT_OR_SOLVATE")]


# =============================================================================
# 5. Receptor Radioligand Binding vs. Functional Signaling & Tissue Gating
# =============================================================================


_RECEPTOR_RECORDS: dict[int, dict] = {
    72589: {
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
    },
    50649: {
        "activity_id": 50649,
        "assay_chembl_id": "CHEMBL673092",
        "assay_description": "D2 receptor functional activity was measured through reversal of quinpirole inhibited, forskolin stimulated cAMP production from whole cells",
        "assay_type": "F",
        "canonical_smiles": "O=C1C(N2CCN(Cc3ccc(Cl)cc3)CC2)CCc2cccc3c2N1CC3",
        "molecule_chembl_id": "CHEMBL352207",
        "pchembl_value": "7.21",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "62.0",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
    33812: {
        "activity_id": 33812,
        "assay_chembl_id": "CHEMBL670962",
        "assay_description": "Inhibitor constant of compound for high affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in absence of Gpp(NH)p",
        "assay_type": "B",
        "canonical_smiles": "NC(=O)[C@H]1CS[C@@H]2CC[C@]3(CCCN3C(=O)[C@@H]3CCCN3)C(=O)N12",
        "molecule_chembl_id": "CHEMBL156651",
        "pchembl_value": "10.17",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "0.067",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
    106461: {
        "activity_id": 106461,
        "assay_chembl_id": "CHEMBL669149",
        "assay_description": "In vitro ability to inhibit [3H]raclopride binding to cloned human D2A receptors expressed in mouse fibroblast (LtK-) cells",
        "assay_type": "B",
        "canonical_smiles": "CCCN(CCC)C1COc2c(cccc2-c2ccoc2)C1",
        "molecule_chembl_id": "CHEMBL38580",
        "pchembl_value": "7.32",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "47.5",
        "target_chembl_id": "CHEMBL217",
        "target_organism": "Homo sapiens",
    },
    478846: {
        "activity_id": 478846,
        "assay_chembl_id": "CHEMBL615806",
        "assay_description": "Ability to displace [3H]8-OH-DPAT from CHO cells stably transfected with human 5-hydroxytryptamine 1A receptor",
        "assay_type": "B",
        "canonical_smiles": "O=C(N[C@@H](Cc1ccccc1)CN1CCN(c2nsnc2Cl)CC1)C1CCCCC1",
        "molecule_chembl_id": "CHEMBL275964",
        "pchembl_value": "9.10",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "0.8",
        "target_chembl_id": "CHEMBL214",
        "target_organism": "Homo sapiens",
    },
    106958: {
        "activity_id": 106958,
        "assay_chembl_id": "CHEMBL751571",
        "assay_description": "Ability to displace [3H]DAMGO from human recombinant Opioid receptor mu 1 in CHO cells",
        "assay_type": "B",
        "canonical_smiles": "CCC(=O)NCCc1ccc2[nH]c3c(c2c1)C[C@@]1(O)C2Cc4ccc(O)c5c4[C@@]1(CCN2CC1CC1)[C@H]3O5",
        "molecule_chembl_id": "CHEMBL110816",
        "pchembl_value": "7.64",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "22.97",
        "target_chembl_id": "CHEMBL233",
        "target_organism": "Homo sapiens",
    },
    866858: {
        "activity_id": 866858,
        "assay_chembl_id": "CHEMBL753397",
        "assay_description": "Inhibition of binding of the non-selective opioid antagonist, [3H]diprenorphine, to cloned human mu opioid receptor",
        "assay_type": "B",
        "canonical_smiles": "C[C@H]1CN(Cc2ccc(C(C)(C)C)cc2)CC[C@@]1(C)c1cccc(C(N)=O)c1",
        "molecule_chembl_id": "CHEMBL136838",
        "pchembl_value": "8.49",
        "standard_relation": "=",
        "standard_type": "Ki",
        "standard_units": "nM",
        "standard_value": "3.2",
        "target_chembl_id": "CHEMBL233",
        "target_organism": "Homo sapiens",
    },
}


@pytest.mark.parametrize(
    ("activity_id", "want_function"),
    [
        (72589, False),
        (50649, True),
        (33812, False),
        (106461, False),
        (478846, False),
        (106958, False),
        (866858, False),
    ],
)
def test_rc2_receptor_readout_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activity_id: int, want_function: bool
) -> None:
    a = _RECEPTOR_RECORDS[activity_id]
    uid, gene = {
        "CHEMBL217": ("P14416", "DRD2"),
        "CHEMBL214": ("P08908", "HTR1A"),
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
            cache=LitmusCache(tmp_path / f"rec_{activity_id}.sqlite"),
            include_interference=False,
            include_bindingdb=False,
            include_analogs=False,
        )
    assert len(result.evidence_records) == 1
    assert result.functional_activity_confirmed is want_function
    assert result.biophysical_binding_confirmed is (not want_function)


def test_rc2_receptor_challenge_set_27_assays_and_gtps_and_tissue_invariants() -> None:
    """All 27 previously misclassified receptor radioligand assays must NEVER be classified functional."""
    challenge_27 = [
        ("Inhibitor constant of compound for high affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in absence of Gpp(NH)p", True),
        ("Inhibitor constant of compound for low affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in absence of Gpp(NH)p", True),
        ("Inhibitor constant of compound for high affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in presence of Gpp(NH)p", True),
        ("Inhibitor constant of compound for low affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in presence of Gpp(NH)p", True),
        ("Inhibitor constant of compound for high affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in absence of Gpp(NH)p (pretreatment with 100 nM of compound)", True),
        ("Inhibitor constant of compound for low affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in absence of Gpp(NH)p (pretreatment with 100 nM of compound)", True),
        ("Inhibitor constant of compound for high affinity component of [3H]spiroperidol/N-propylnorapomorphine binding to Dopamine receptor D2 in presence of Gpp(NH)p (pretreatment with 100 nM of compound)", True),
        ("In vitro ability to inhibit [3H]raclopride binding to cloned human D2A receptors expressed in mouse fibroblast (LtK-) cells", True),
        ("Ability to partially antagonise [3H]-SCH- 23388 binding to the Dopamine receptor D2", True),
        ("Ability to displace [3H]-DPAT from 5-hydroxytryptamine 1A receptor in homogenates of bovine hippocampus.", False),
        ("Compound was evaluated for its ability to displace [3H]DPAT from 5-HT1A receptor in homogenates of bovine hippocampus", False),
        ("Tested in vitro for the inhibition of [3H]8-OH-DPAT binding to 5-hydroxytryptamine 1A receptor, expressed in cloned CHO cells.", True),
        ("Ability to displace [3H]8-OH-DPAT from CHO cells stably transfected with human 5-hydroxytryptamine 1A receptor", True),
        ("In vitro inhibition of [3H]5-HT (2 nM) binding to 5-HT1A receptor from bovine hippocampus", False),
        ("In vitro inhibition of [3H]DPAT (1 nM) binding to 5-HT1A receptor from bovine hippocampus", False),
        ("Evaluated for the binding constant at [3H]8-OH-DPAT-labeled human 5-hydroxytryptamine 1A receptor", True),
        ("Evaluated for the binding constant at [3H]8-OH-DPAT-labeled human 5-hydroxytryptamine 1A receptor receptor", True),
        ("Tested for binding activity against mu opioid receptor using [3H]DAMGO ligand", True),
        ("Ability to displace [3H]DAMGO from human recombinant Opioid receptor mu 1 in CHO cells", True),
        ("Inhibition of [3H]-DAMGO binding to Opioid receptor mu 1 of Chinese hamster ovary membrane", True),
        ("Inhibition of [3H]- diprenorphine binding on Opioid receptor mu 1 expressed in human embryonic kidney (HEK) cells", True),
        ("Inhibition of [3H]- diprenorphine binding to Opioid receptor mu 1 (83 fmol/mg protein) stably expressed in membranes from CHO cells", True),
        ("Inhibition of binding of the non-selective opioid antagonist, [3H]diprenorphine, to cloned human mu opioid receptor", True),
        ("Binding affinity at Dopamine D2 receptors in rat striatum by [3H]spiperone displacement.", False),
        ("Displacement of [3H]- 8-OH-DPAT from porcine 5-hydroxytryptamine 1A receptor", False),
        ("Inhibition against mu receptor from displacement studies using 0.5 nM [3H]-DAMGO in rhesus monkey cortex membrane", False),
        ("Binding affinity against human Dopamine receptor D2 expressed in CHO cells by using [125I]iodosulpiride as radioligand", True),
    ]
    functional_modalities = {
        "direct_biochemical_inhibition",
        "functional_agonist_antagonist",
        "cellular_phenotypic",
    }
    for desc, want_eligible in challenge_27:
        mod, _mech, elig, reason = prov.classify_assay_modality_and_eligibility(
            assay_title=desc,
            assay_type="B",
            standard_type="Ki",
        )
        assert elig is want_eligible, f"Eligibility mismatch for: {desc} (got {elig}, {reason})"
        if want_eligible:
            assert mod == "direct_biophysical_binding", f"Expected biophysical binding for: {desc} (got {mod})"
            assert mod not in functional_modalities
        else:
            assert reason == "non_human_assay_organism_or_tissue"

    # [35S]GTPgammaS IS a functional G-protein activation readout (NOT radioligand displacement!)
    mod_gtp, _, elig_gtp, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Stimulation of [35S]GTPgammaS binding at human mu opioid receptor in CHO membranes",
        assay_type="F",
        standard_type="EC50",
    )
    assert elig_gtp is True
    assert mod_gtp in functional_modalities

    # Ambiguous assay_type="B" on a non-enzymatic receptor without functional readout must NOT claim functional!
    mod_ambig, _, elig_ambig, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Activity at human Dopamine D2 receptor",
        assay_type="B",
        standard_type="Ki",
    )
    assert elig_ambig is True
    assert mod_ambig not in functional_modalities


# =============================================================================
# 6. Shared Swap Identifier Schema & Representation Invariance (CLI + SDK)
# =============================================================================


@pytest.fixture(scope="module")
def rc2_swap_panel(tmp_path_factory: pytest.TempPathFactory):
    directory = tmp_path_factory.mktemp("rc2_cid_swap")
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    data = bdir / "exp4b_swap_Q96KQ7_vs_P15428.json"
    rows = sorted(
        json.loads(data.read_text(encoding="utf-8"))["regime_a"]["rows"],
        key=lambda r: -r["label"],
    )
    source = directory / "panel.csv"
    with source.open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["CID", "SMILES", "label"])
        out.writerows((r["cid"], r["smiles"], r["label"]) for r in rows)
    items = [
        SimpleNamespace(verdict="KNOWN_INACTIVE", direct_evidence_complete=True)
        for _ in rows
    ]
    manifest = directory / "manifest.json"
    with (
        patch.object(sw, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(sw, "triage_compound_batch", return_value=SimpleNamespace(items=items)),
        patch.object(cli, "build_swap_manifest", partial(sw.build_swap_manifest, n_boot=5)),
    ):
        result = CliRunner().invoke(
            cli.app,
            [
                "swap-plan",
                "-i",
                str(source),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "-o",
                str(manifest),
                "--json",
            ],
        )
    assert result.exit_code == 0, result.output
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["status"] == "APPROVED_FOR_FOLDING"
    return manifest, rows


def _cli_score(path: Path, manifest: Path, records: list[dict]) -> tuple | None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    with patch.object(
        cli,
        "evaluate_paired_swap",
        partial(sw.evaluate_paired_swap, n_boot=5, n_perm=5),
    ):
        r = CliRunner().invoke(
            cli.app, ["score-swap", "-m", str(manifest), "-p", str(path), "--json"]
        )
    if r.exit_code:
        return None
    rep = json.loads(r.output)
    return (
        rep["counts"]["n_matched"],
        rep["intended_roc_auc"]["estimate"],
        rep["paired_delta_auc"]["delta_a_minus_b"],
        rep["exploratory_only"],
    )


def _scores(row: dict) -> dict[str, float]:
    return {
        "score_intended": row["prob_intended"],
        "score_control": row["prob_control_15pgdh"],
    }


@pytest.mark.parametrize("header", ["id", "CID", "compound_id", "sample_id"])
def test_rc2_swap_correct_id_only(rc2_swap_panel, tmp_path: Path, header: str) -> None:
    manifest, rows = rc2_swap_panel
    good = [{header: str(r["cid"]), **_scores(r)} for r in rows]
    assert _cli_score(tmp_path / f"scores_{header}.csv", manifest, good) == (
        30,
        0.8844,
        0.3111,
        False,
    )


@pytest.mark.parametrize(
    ("id_field", "key_field", "swap_keys"),
    [
        ("id", "InChIKey", True),
        ("CID", "InChIKey", True),
        ("id", "litmus_inchikey", False),
        ("CID", "standard_inchi_key", True),
    ],
)
def test_rc2_swap_corrupt_identifier_rejected(
    rc2_swap_panel, tmp_path: Path, id_field: str, key_field: str, swap_keys: bool
) -> None:
    manifest, rows = rc2_swap_panel
    preds = []
    for i, r in enumerate(rows):
        opp = rows[(i + 15) % 30]
        cid = r["cid"] if swap_keys else opp["cid"]
        key = opp["inchikey"] if swap_keys else r["inchikey"]
        preds.append({id_field: str(cid), key_field: key, **_scores(r)})
    assert _cli_score(tmp_path / f"bad_{id_field}_{key_field}.csv", manifest, preds) is None


@pytest.mark.parametrize("key_field", ["inchikey", "InChIKey", "litmus_inchikey"])
def test_rc2_swap_sdk_column_parity(rc2_swap_panel, key_field: str) -> None:
    manifest, rows = rc2_swap_panel
    preds = [
        {"id": str(rows[(i + 15) % 30]["cid"]), key_field: r["inchikey"], **_scores(r)}
        for i, r in enumerate(rows)
    ]
    with pytest.raises(ValueError, match="contradictory"):
        sw.evaluate_paired_swap(manifest, preds, n_boot=5, n_perm=5)


def test_rc2_representation_invariance_csv_parquet_sdf_dict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CSV, Parquet (when pyarrow installed), SDF, and Python dict batch inputs yield identical identities and zero name leaks."""
    smiles = "NCCCCCCN"
    expected_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))
    urls_by_fmt: dict[str, list[str]] = {}

    def run_triage_for_fmt(fmt: str, cli_input: Path | None = None, dict_rows: list[dict] | None = None) -> str:
        urls: list[str] = []

        def reply(req: httpx.Request) -> httpx.Response:
            urls.append(str(req.url))
            if req.url.path.endswith("/molecule.json"):
                return httpx.Response(
                    200,
                    json={"molecules": [], "page_meta": {"total_count": 0, "next": None}},
                )
            return httpx.Response(404, json={})

        monkeypatch.setattr(prov, "CURATED_TARGET_AIDS", {})
        monkeypatch.setattr(
            prov, "_resolve_target_metadata", lambda *a, **k: ("Human D2", "DRD2", [], [], 0, [], [])
        )
        monkeypatch.setattr(prov, "fetch_pdb_cocrystals_for_uniprot", lambda *a, **k: ([], 0, []))

        rows_in = dict_rows
        if cli_input is not None:
            rows_in, _ = cli._read_triage_input_file(cli_input)
        assert rows_in is not None

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            res = prov.triage_compound_batch(
                "P14416",
                rows_in,
                include_interference=False,
                include_analogs=False,
                include_bindingdb=False,
                client=client,
                cache=LitmusCache(tmp_path / f"repr_{fmt}.db"),
            )
        urls_by_fmt[fmt] = urls
        assert len(res.items) == 1
        assert res.items[0].parent_inchikey is not None
        return res.items[0].parent_inchikey

    csv_path = tmp_path / "in.csv"
    csv_path.write_text(f"id,smiles\nsecret-sample,{smiles}\n", encoding="utf-8")

    sdf_path = tmp_path / "in.sdf"
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    mol.SetProp("_Name", "secret-sample")
    w = Chem.SDWriter(str(sdf_path))
    w.write(mol)
    w.close()

    iks: dict[str, str] = {
        "csv": run_triage_for_fmt("csv", cli_input=csv_path),
        "sdf": run_triage_for_fmt("sdf", cli_input=sdf_path),
        "dict": run_triage_for_fmt("dict", dict_rows=[{"id": "secret-sample", "smiles": smiles}]),
    }
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        pq_path = tmp_path / "in.parquet"
        pq.write_table(pa.table({"id": ["secret-sample"], "smiles": [smiles]}), pq_path)
        iks["parquet"] = run_triage_for_fmt("parquet", cli_input=pq_path)
    except ImportError:
        pass

    assert set(iks.values()) == {expected_ik}
    for fmt, urls in urls_by_fmt.items():
        assert not any("secret-sample" in u for u in urls), f"Label leaked in {fmt}: {urls}"
        assert not any("/compound/name/" in u or "/molecule/search.json" in u for u in urls), (
            f"Alphabetic SMILES leaked to name/search in {fmt}: {urls}"
        )
