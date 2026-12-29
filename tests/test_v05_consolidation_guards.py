"""Focused regression guards for shared reconciliation, validation, and attribution logic."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gemmi
import httpx
import pytest
import typer
from rdkit import Chem
from typer.testing import CliRunner

from litmus_bio.audit import attribution, forensics, literature, patents
from litmus_bio.audit import provenance as prov
from litmus_bio.audit import selectivity as sel
from litmus_bio.benchmark import leakage, runner, swap_workflow
from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.benchmark.backends.external import ExternalImportBackend
from litmus_bio.benchmark.validation import (
    partition_swap_groups,
    resolve_leakage_column_roles,
    validate_comparable_model_scores,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem import cif_pose
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import (
    AmbiguousIdentityError,
    ChemicalIdentity,
    resolve_chemical_identity,
)
from litmus_bio.chem.reconcile import (
    is_valid_chembl_id,
    is_valid_inchikey,
    normalize_valid_inchikey,
    reconcile_reference_structure,
)
from litmus_bio.cli import app

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _ik(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToInchiKey(mol).upper()


def _make_identity(smiles: str, name: str = "MockLig") -> ChemicalIdentity:
    hyg = evaluate_chemical_hygiene(smiles, min_carbons=1)
    assert hyg.parent_canonical_smiles and hyg.parent_inchikey
    ik = hyg.parent_inchikey
    return ChemicalIdentity(
        query=smiles,
        query_type="smiles",
        parsed_query_type="smiles",
        display_name=name,
        raw_smiles=smiles,
        parent_canonical_smiles=hyg.parent_canonical_smiles,
        parent_inchikey=ik,
        inchikey_connectivity=ik.split("-")[0],
        inchikey_stereo_layer=ik.split("-")[1],
        hygiene=hyg,
    )


def test_leakage_column_roles_reject_self_scoring_and_ambiguity(tmp_path: Path) -> None:
    s_col, sc_col, l_col = resolve_leakage_column_roles(
        ["smiles", "prob", "label"],
        smiles_col=None,
        score_col="prob",
        label_col=None,
        smiles_aliases=("smiles",),
        label_aliases=("label", "y", "prob"),
    )
    assert (s_col, sc_col, l_col) == ("smiles", "prob", "label")

    # Prediction column matching a label alias must never become its own ground truth.
    s_only, sc_only, l_none = resolve_leakage_column_roles(
        ["smiles", "active"],
        smiles_col=None,
        score_col="active",
        label_col=None,
        smiles_aliases=("smiles",),
        label_aliases=("active", "label"),
    )
    assert (s_only, sc_only, l_none) == ("smiles", "active", None)

    with pytest.raises(typer.BadParameter, match="distinct columns"):
        resolve_leakage_column_roles(
            ["smiles", "label"],
            smiles_col="smiles",
            score_col="label",
            label_col="label",
            smiles_aliases=("smiles",),
            label_aliases=("label",),
        )

    with pytest.raises(typer.BadParameter, match="Multiple possible label columns"):
        resolve_leakage_column_roles(
            ["smiles", "score", "label", "y"],
            smiles_col="smiles",
            score_col="score",
            label_col=None,
            smiles_aliases=("smiles",),
            label_aliases=("label", "y"),
        )

    csv_path = tmp_path / "self_score.csv"
    csv_path.write_text("smiles,label\nCCO,1\nCCN,0\n", encoding="utf-8")
    res = CliRunner().invoke(
        app,
        [
            "check-leakage",
            "--input",
            str(csv_path),
            "--uniprot",
            "P15428",
            "--score-col",
            "label",
            "--label-col",
            "label",
            "--no-homologs",
        ],
    )
    assert res.exit_code != 0
    flat_out = " ".join(_ANSI_RE.sub("", res.output or "").replace("│", " ").split())
    assert "distinct columns" in flat_out


def test_comparable_model_scores_rejects_mixed_backend_key_or_direction(tmp_path: Path) -> None:
    meta: dict[str, Any] = {}
    validate_comparable_model_scores(
        "m1", meta, backend_name="boltz2", primary_score_key="prob", score_direction="higher_is_better"
    )
    with pytest.raises(ValueError, match="mixed primary_score_key"):
        validate_comparable_model_scores(
            "m1", meta, backend_name="boltz2", primary_score_key="dg", score_direction="higher_is_better"
        )
    with pytest.raises(ValueError, match="mixed score_direction"):
        validate_comparable_model_scores(
            "m1", meta, backend_name="boltz2", primary_score_key="prob", score_direction="lower_is_better"
        )
    with pytest.raises(ValueError, match="mixed backend_name"):
        validate_comparable_model_scores(
            "m1", meta, backend_name="vina", primary_score_key="prob", score_direction="higher_is_better"
        )

    cache = LitmusCache(tmp_path / "compare_mixed.db")
    t_hash = "deadbeef" * 8
    ik1, ik2 = _ik("CCO"), _ik("CCN")
    cache.save_fold(
        {
            "request_hash": "req-1",
            "target_hash": t_hash,
            "target_slug": "demo-target",
            "inchikey": ik1,
            "model_version": "m_mix",
            "preset": "full",
            "smiles": "CCO",
            "primary_score": 0.82,
            "backend_name": "boltz2",
            "primary_score_key": "affinity_probability_binary",
            "score_direction": "higher_is_better",
        }
    )
    cache.save_fold(
        {
            "request_hash": "req-2",
            "target_hash": t_hash,
            "target_slug": "demo-target",
            "inchikey": ik2,
            "model_version": "m_mix",
            "preset": "full",
            "smiles": "CCN",
            "primary_score": -7.4,
            "backend_name": "vina",
            "primary_score_key": "vina_score",
            "score_direction": "lower_is_better",
        }
    )
    with pytest.raises(ValueError, match="mixed backend_name"):
        runner.compare_cached_models(target_hash=t_hash, models=["m_mix"], cache=cache)


def test_partition_swap_groups_and_manifest_partial_group_order_invariant(tmp_path: Path) -> None:
    rows = [{"smiles": "CCO", "label": 1, "group": "series_a"}, {"smiles": "CCN", "label": 0, "group": ""}]
    any_g, all_g, known, missing = partition_swap_groups(rows)
    assert (any_g, all_g, len(known), missing) == (True, False, 1, 1)

    base = [
        {"id": "c1", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": 1, "group": "grpA"},
        {"id": "c2", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "label": 1, "group": "grpA"},
        {"id": "c3", "smiles": "Cc1ccc(O)cc1", "label": 0, "group": ""},
        {"id": "c4", "smiles": "COc1ccccc1", "label": 0, "group": "grpB"},
    ]
    cache = LitmusCache(tmp_path / "swap_grp.db")
    m_fwd = swap_workflow.build_swap_manifest(
        base,
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        n_boot=20,
        cache=cache,
    )
    m_rev = swap_workflow.build_swap_manifest(
        list(reversed(base)),
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        n_boot=20,
        cache=cache,
    )
    assert m_fwd["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_rev["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_fwd["counts"]["n_missing_group"] == 1
    assert m_rev["counts"]["n_missing_group"] == 1


def test_reconcile_reference_structure_and_id_validators() -> None:
    eth_ik = _ik("CCO")
    prop_ik = _ik("CCC")
    s_ibu = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
    flat_ibu = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"

    assert is_valid_inchikey(eth_ik) is True
    assert is_valid_inchikey("NOT-AN-INCHIKEY") is False
    assert normalize_valid_inchikey(f" {eth_ik.lower()} ") == (eth_ik, False)
    assert normalize_valid_inchikey("BADKEY") == (None, True)
    assert normalize_valid_inchikey(None) == (None, False)
    assert is_valid_chembl_id("CHEMBL95") is True
    assert is_valid_chembl_id("CHEMBL-X") is False

    exact = reconcile_reference_structure(eth_ik, "CCO", require_raw_match=True)
    assert exact.disagreement_reason is None and exact.unresolved_reason is None

    salt_ok = reconcile_reference_structure(eth_ik, "CCO.Cl", require_raw_match=False)
    assert salt_ok.disagreement_reason is None and salt_ok.parent_inchikey == eth_ik

    salt_strict = reconcile_reference_structure(eth_ik, "CCO.Cl", require_raw_match=True)
    assert salt_strict.disagreement_reason == "raw_smiles_vs_deposited_inchikey_mismatch"

    conn_bad = reconcile_reference_structure(prop_ik, "CCO", require_raw_match=False)
    assert conn_bad.disagreement_reason == "deposited_inchikey_vs_smiles_mismatch"

    flat_bad = reconcile_reference_structure(_ik(s_ibu), flat_ibu, require_raw_match=False)
    assert flat_bad.disagreement_reason == "flat_smiles_with_stereo_inchikey"

    inv_smi = reconcile_reference_structure(eth_ik, "C(1", require_raw_match=False)
    assert inv_smi.unresolved_reason == "invalid_smiles"

    bad_ik = reconcile_reference_structure("123", None, require_raw_match=False)
    assert bad_ik.unresolved_reason == "malformed_inchikey"


@pytest.mark.parametrize(
    ("token", "name_smiles", "cid", "title"),
    [
        ("CCO", "c1ccccc1O", 446195, "MockCCO"),
        ("CNC", "CC(C)N", 156419, "CinacalcetMock"),
        ("NCCN", "C(#N)C#N", 10199, "CyanogenMock"),
        ("CCO", "CCO.c1ccccc1", 999999, "MultiApiMock"),
    ],
)
def test_ambiguous_bare_smiles_name_fails_closed_and_typed_prefixes_pass(
    tmp_path: Path, token: str, name_smiles: str, cid: int, title: str
) -> None:
    assert issubclass(AmbiguousIdentityError, ValueError)
    name_ik = _ik(name_smiles)

    def _serve(req: httpx.Request) -> httpx.Response:
        if "/compound/name/" in req.url.path:
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {"CID": cid, "SMILES": name_smiles, "InChIKey": name_ik, "Title": title}
                        ]
                    }
                },
            )
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "Not found"}})

    cache = LitmusCache(tmp_path / f"amb_{token}_{cid}.db")
    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        with pytest.raises(AmbiguousIdentityError, match="Disambiguate"):
            resolve_chemical_identity(token, expand_related_cids=False, client=cl, cache=cache)

        with pytest.raises(AmbiguousIdentityError, match="Disambiguate"):
            patents.check_patent_prior_art(token, include_analogs=False, client=cl, cache=cache)

        ident_smi = resolve_chemical_identity(
            f"smiles:{token}", expand_related_cids=False, client=cl, cache=cache
        )
        assert ident_smi.query_type == "smiles"
        assert ident_smi.parent_inchikey == _ik(token)

        if "." not in name_smiles:
            ident_nm = resolve_chemical_identity(
                f"name:{token}", expand_related_cids=False, client=cl, cache=cache
            )
            assert ident_nm.pubchem_cid == cid
            assert ident_nm.parent_inchikey == name_ik


def test_pdb_disagreement_fails_closed_in_provenance_and_leakage(tmp_path: Path) -> None:
    drug_ident = _make_identity("CCO", "Ethanol")
    bad_lig = {
        "pdb_id": "1BAD",
        "ccd_id": "BAD",
        "name": "BAD",
        "smiles": "CCO",
        "inchikey": _ik("CCC"),
        "resolution": 1.8,
        "release_date": "2020-01-01",
        "disagreement_reason": "deposited_inchikey_vs_smiles_mismatch",
        "unresolved_reason": "deposited_inchikey_vs_smiles_mismatch",
    }

    def _empty_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "rest.uniprot.org" in url:
            return httpx.Response(200, json={"primaryAccession": "P99999", "genes": [], "uniProtKBCrossReferences": []})
        if "ebi.ac.uk/chembl" in url:
            return httpx.Response(200, json={"targets": [], "page_meta": {"next": None, "total_count": 0}})
        if "eutils.ncbi.nlm.nih.gov" in url:
            return httpx.Response(200, json={"esearchresult": {"idlist": []}})
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "None"}})

    cache = LitmusCache(tmp_path / "pdb_disag.db")
    with httpx.Client(transport=httpx.MockTransport(_empty_handler)) as cl:
        res_audit = prov.audit_compound_target(
            "P99999",
            drug_ident,
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=cache,
            _batch_ctx={"pdb_cocrystals": ([bad_lig], 1, [])},
        )
        assert res_audit.coverage.complete is False
        assert any(fq.error == "deposited_inchikey_vs_smiles_mismatch" for fq in res_audit.coverage.failed_queries)

        with patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([bad_lig], 1, [])):
            analogs, cov_a = prov.find_tested_analogs("P99999", drug_ident, client=cl, cache=cache)
        assert analogs == []
        assert cov_a.complete is False
        assert any(fq.error == "deposited_inchikey_vs_smiles_mismatch" for fq in cov_a.failed_queries)

        fake_same = {
            "pre_cutoff_ligands": [bad_lig],
            "pre_cutoff_exact_ligands": [],
            "unresolved_pre_cutoff_ligands": [bad_lig],
            "pdb_entries_checked": 1,
            "failed_queries": [],
            "pagination_caps_hit": [],
            "omitted_by_cap": 0,
        }
        rep_leak = leakage.audit_training_leakage(
            "P99999",
            ["CCO"],
            cutoff_date="2023-06-01",
            include_homologs=False,
            client=cl,
            cache=cache,
            same_target_fetcher=lambda *a, **kw: fake_same,
        )
    assert rep_leak.coverage.complete is False
    assert any(fq.source == "rcsb_graphql" for fq in rep_leak.coverage.failed_queries)


def test_attribution_helpers_and_cache_namespace_invalidation(tmp_path: Path) -> None:
    assert attribution.classify_crossref_update_kind("correction", "Correction to Retraction Notice") == "correction"
    assert attribution.classify_crossref_update_kind("retraction", "Notice") == "retraction"
    assert attribution.classify_crossref_update_kind("", "Expression of Concern") == "eoc"

    assert attribution.validate_europepmc_med_row({"source": "MED", "id": "999"}, "123", literature.normalize_pmid) == "contradictory_europepmc_med_id"
    assert attribution.validate_europepmc_med_row({"source": "MED", "id": "123"}, "123", literature.normalize_pmid) is None
    assert attribution.validate_europepmc_med_row({"source": "PPR", "id": "ppr9"}, "123", literature.normalize_pmid) is None

    assert attribution.is_negated_patent_section("Examples: none") is True
    assert attribution.is_negated_patent_section("Claims: not present") is True
    assert attribution.is_negated_patent_section("Example 1") is False

    assert attribution.matches_bindingdb_patent_id("EP1234567A1", {"EP1234567B1"}, set(), lambda s: s[:9]) is False
    assert attribution.matches_bindingdb_patent_id("EP1234567B1", {"EP1234567B1"}, set(), lambda s: s[:9]) is True
    assert attribution.matches_bindingdb_patent_id("EP1234567B1", set(), {"EP1234567"}, lambda s: s[:9]) is True

    # Forensics MED row native ID mismatch must fail closed.
    def _bad_med(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"hitCount": 1, "resultList": {"result": [{"source": "MED", "id": "999", "pmid": "12345", "pmcid": "PMC12345"}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(_bad_med)) as cl:
        xml_txt, pmcid, err = forensics.fetch_europepmc_open_access_xml(doi=None, pmid="12345", client=cl)
    assert xml_txt is None and pmcid is None
    assert err is not None

    # Old cache namespaces must not be read under bumped namespaces.
    assert literature.CROSSREF_CACHE_NAMESPACE == "lit_crossref_v5"
    assert patents.PUBCHEM_PATENT_XREF_CACHE_NAMESPACE == "pubchem_patent_xref_v4"
    cache = LitmusCache(tmp_path / "ns_bump.db")
    cache.set_json(
        "lit_crossref_v4",
        "10.1000/demo",
        {"doi": "10.1000/demo", "is_retracted": False, "cached_at_utc": datetime.now(UTC).isoformat()},
    )
    calls = {"cr": 0}

    def _cr(req: httpx.Request) -> httpx.Response:
        calls["cr"] += 1
        return httpx.Response(200, json={"message": {"DOI": "10.1000/demo", "title": ["Demo"]}})

    with httpx.Client(transport=httpx.MockTransport(_cr)) as cl:
        cr_data, cr_err = literature.query_crossref_work("10.1000/demo", client=cl, cache=cache)
    assert cr_err is None and cr_data is not None and calls["cr"] == 1


def test_selectivity_target_metadata_outage_circuit_breaker(tmp_path: Path) -> None:
    calls: list[str] = []

    def _down(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return httpx.Response(503, json={"error": "unavailable"})

    tids = [f"CHEMBL{i}" for i in range(1, 121)]
    cache = LitmusCache(tmp_path / "sel_cb.db")
    with httpx.Client(transport=httpx.MockTransport(_down)) as cl:
        resolved, failed = sel._fetch_chembl_targets_metadata(tids, client=cl, cache=cache)
    assert resolved == {}
    assert len(failed) == 120
    assert any(f.error == "chembl_target_outage_circuit_open" for f in failed)
    assert len(calls) <= 6


def test_homolog_cache_key_precision_altloc_split_and_runner_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Homolog cache key retains full float precision (0.3001 != 0.3002).
    cache = LitmusCache(tmp_path / "hom_prec.db")
    search_calls: list[float] = []

    def _hom_serve(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "rest.uniprot.org" in url:
            return httpx.Response(200, content=b">sp|P99999|TST\nACDEFGHIKLMNPQRSTVWY\n")
        if "search.rcsb.org" in url:
            payload = json.loads(req.content.decode("utf-8"))
            cut = payload["query"]["nodes"][0]["parameters"]["identity_cutoff"]
            search_calls.append(float(cut))
            return httpx.Response(200, json={"total_count": 0, "result_set": []})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_hom_serve)) as cl:
        leakage._fetch_homolog_pre_cutoff_pdb_ligands(
            "P99999", cutoff_date="2023-06-01", min_seq_identity=0.3001, max_homolog_entries=10,
            exclude_pdb_ids=(), client=cl, cache=cache, allow_network=True, provider_name="default",
        )
        leakage._fetch_homolog_pre_cutoff_pdb_ligands(
            "P99999", cutoff_date="2023-06-01", min_seq_identity=0.3002, max_homolog_entries=10,
            exclude_pdb_ids=(), client=cl, cache=cache, allow_network=True, provider_name="default",
        )
    assert search_calls == [0.3001, 0.3002]

    # 2. cif_pose never stitches missing atoms from altloc B onto altloc A.
    res = gemmi.Residue()
    res.name = "LIG"
    for name, alt, occ in (("C1", "A", 0.6), ("C2", "A", 0.6), ("C1", "B", 0.4), ("C3", "B", 0.4)):
        atom = gemmi.Atom()
        atom.name = name
        atom.element = gemmi.Element("C")
        atom.altloc = alt
        atom.occ = occ
        atom.pos = gemmi.Position(1.0, 0.0, 0.0)
        res.add_atom(atom)
    picked = cif_pose._select_usable_residue_heavy_atoms(res)
    assert {a.name for a in picked} == {"C1", "C2"}
    assert all(a.altloc == "A" for a in picked)

    # 3. External backend records scores_file_sha256 into runner request settings.
    scores_a = tmp_path / "scores_a.csv"
    scores_b = tmp_path / "scores_b.csv"
    scores_a.write_text("smiles,score\nCCO,0.9\n", encoding="utf-8")
    scores_b.write_text("smiles,score\nCCO,0.1\n", encoding="utf-8")
    ext_a = ExternalImportBackend(scores_path=scores_a, model_version="ext-a")
    ext_b = ExternalImportBackend(scores_path=scores_b, model_version="ext-b")
    sha_a = hashlib.sha256(scores_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(scores_b.read_bytes()).hexdigest()
    assert ext_a.scores_file_sha256 == sha_a
    assert runner._normalize_backend_settings(ext_a)["scores_file_sha256"] == sha_a
    assert runner._normalize_backend_settings(ext_b)["scores_file_sha256"] == sha_b
    assert sha_a != sha_b

    # 4. Per-arm intended_model_version / control_model_version recorded by run_swap_manifest_with_backend.
    class _StubBackend:
        def __init__(self, name: str, mv: str) -> None:
            self.name = name
            self.model_version = mv
            self.capabilities = BackendCapabilities(
                produces_3d_pose=False,
                produces_affinity=False,
                produces_confidence=True,
                default_primary_score="prob",
                score_direction="higher_is_better",
            )

        def predict(self, request: PredictionRequest) -> PredictionResult:
            return self.predict_batch([request])[0]

        def predict_batch(self, requests: list[PredictionRequest]) -> list[PredictionResult]:
            return [
                PredictionResult(
                    target_hash=r.target_hash,
                    inchikey=r.inchikey,
                    backend=self.name,
                    model_version=self.model_version,
                    preset=r.preset,
                    primary_score=0.75,
                    primary_score_key="prob",
                    score_direction="higher_is_better",
                )
                for r in requests
            ]

    manifest_dict: dict[str, Any] = {
        "intended_target": {"uniprot_id": "P99998", "target_slug": "demo_int", "sequence": "ACDEFGHIKLMNPQRSTVWY", "target_hash": runner.compute_target_hash(target_slug="demo_int", sequence="ACDEFGHIKLMNPQRSTVWY", cofactors=[])},
        "control_target": {"uniprot_id": "P99999", "target_slug": "demo_ctrl", "sequence": "VWYACDEFGHIKLMNPQRST", "target_hash": runner.compute_target_hash(target_slug="demo_ctrl", sequence="VWYACDEFGHIKLMNPQRST", cofactors=[])},
        "status": "APPROVED_FOR_FOLDING",
        "candidates": [{"id": "c1", "smiles": "CCO", "inchikey": _ik("CCO"), "label": 1}],
    }
    manifest_dict["manifest_sha256"] = swap_workflow.compute_manifest_sha256(manifest_dict)
    manifest_path = tmp_path / "swap_manifest.json"
    manifest_path.write_text(json.dumps(manifest_dict), encoding="utf-8")
    monkeypatch.setattr(runner, "MODEL_RUNS_ROOT", tmp_path / "model_runs")
    run_out = runner.run_swap_manifest_with_backend(
        manifest_path,
        backend=_StubBackend("stub_i", "stub-intended-v1"),
        control_backend=_StubBackend("stub_c", "stub-control-v2"),
        cache=LitmusCache(tmp_path / "swap_arms.db"),
    )
    assert run_out["intended_model_version"] == "stub-intended-v1"
    assert run_out["control_model_version"] == "stub-control-v2"


def test_swap_plan_label_ambiguity_and_empty_group_col(tmp_path: Path) -> None:
    def _flat(out: str) -> str:
        return " ".join(_ANSI_RE.sub("", out or "").replace("│", " ").split())

    def _run_cli(args: list[str]) -> Any:
        return CliRunner().invoke(app, args)

    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "Cc1ccc(O)cc1",
        "COc1ccccc1",
        "c1ccc2ccccc2c1",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    amb_csv = tmp_path / "amb_labels.csv"
    lines = ["id,smiles,active,outcome,ctrl"]
    for idx, smi in enumerate(smis):
        act = 1 if idx < 3 else 0
        lines.append(f"c{idx + 1},{smi},{act},{1 - act},0.5")
    amb_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Automatic label selection must fail closed when multiple label aliases exist.
    r_amb = _run_cli(
        [
            "swap-plan", "--input", str(amb_csv),
            "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428",
            "--skip-pdb-check", "--skip-reciprocal-check", "--no-bindingdb", "--json",
        ]
    )
    assert r_amb.exit_code != 0
    assert "Multiple possible label columns" in _flat(r_amb.output)

    # Explicit --label-col resolves ambiguity and matches the corresponding AUROC on score-swap.
    for chosen_col, expected_auc in (("active", 1.0), ("outcome", 0.0)):
        man_path = tmp_path / f"man_{chosen_col}.json"
        r_plan = _run_cli(
            [
                "swap-plan", "--input", str(amb_csv),
                "--label-col", chosen_col,
                "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428",
                "--skip-pdb-check", "--skip-reciprocal-check", "--no-bindingdb",
                "-o", str(man_path), "--json",
            ]
        )
        assert r_plan.exit_code == 0, r_plan.output
        r_score = _run_cli(
            [
                "score-swap", "--manifest", str(man_path),
                "--predictions", str(amb_csv),
                "--score-intended-col", "active",
                "--score-control-col", "ctrl",
                "--allow-exploratory",
                "--json",
            ]
        )
        assert r_score.exit_code == 0, r_score.output
        assert json.loads(r_score.stdout)["intended_roc_auc"]["estimate"] == pytest.approx(expected_auc)

    # Empty explicit --group-col fails closed; omitted approves ungrouped; partial holds panel.
    empty_grp_csv = tmp_path / "empty_grp.csv"
    empty_grp_csv.write_text(
        "\n".join(["id,smiles,label,campaign", *(f"c{i+1},{s},{1 if i < 3 else 0}," for i, s in enumerate(smis))]) + "\n",
        encoding="utf-8",
    )
    r_empty = _run_cli(
        [
            "swap-plan", "--input", str(empty_grp_csv), "--group-col", "campaign",
            "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428",
            "--skip-pdb-check", "--skip-reciprocal-check", "--no-bindingdb", "--json",
        ]
    )
    assert r_empty.exit_code != 0
    assert "has no populated rows" in _flat(r_empty.output)

    r_ungrouped = _run_cli(
        [
            "swap-plan", "--input", str(empty_grp_csv),
            "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428",
            "--skip-pdb-check", "--skip-reciprocal-check", "--no-bindingdb", "--json",
        ]
    )
    assert r_ungrouped.exit_code == 0, r_ungrouped.output
    ungrouped_json = json.loads(r_ungrouped.stdout)
    assert ungrouped_json["counts"]["n_missing_group"] == 6
    assert not any("group" in hr.lower() for hr in ungrouped_json.get("hold_reasons") or [])

    partial_grp_csv = tmp_path / "partial_grp.csv"
    partial_grp_csv.write_text(
        "\n".join(
            [
                "id,smiles,label,campaign",
                *(f"c{i+1},{s},{1 if i < 3 else 0},{'' if i == 0 else 'grpA'}" for i, s in enumerate(smis)),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r_partial = _run_cli(
        [
            "swap-plan", "--input", str(partial_grp_csv), "--group-col", "campaign",
            "--intended-uniprot", "Q96KQ7", "--control-uniprot", "P15428",
            "--skip-pdb-check", "--skip-reciprocal-check", "--no-bindingdb", "--json",
        ]
    )
    assert r_partial.exit_code == 0, r_partial.output
    partial_json = json.loads(r_partial.stdout)
    assert partial_json["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert partial_json["counts"]["n_missing_group"] == 1


@pytest.mark.parametrize("mixed_direction", [False, True])
def test_paired_swap_csv_direction_roundtrip_same_and_mixed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed_direction: bool,
) -> None:
    import csv

    smis = [
        ("c1", "CC(=O)Oc1ccccc1C(=O)O", 1, 0.90, -9.0, 0.40),
        ("c2", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 1, 0.85, -8.0, 0.45),
        ("c3", "c1ccc2ccccc2c1", 1, 0.80, -7.0, 0.35),
        ("c4", "CC(=O)Nc1ccc(O)cc1", 1, 0.75, -6.0, 0.30),
        ("c5", "Cc1ccc(O)cc1", 0, 0.20, -3.0, 0.50),
        ("c6", "COc1ccccc1", 0, 0.25, -2.0, 0.55),
        ("c7", "CCO", 0, 0.30, -1.0, 0.60),
        ("c8", "CCN", 0, 0.35, -0.5, 0.65),
    ]
    ik_int = {_ik(s): p for _, s, _, p, _, _ in smis}
    ik_ctrl = {_ik(s): (neg if mixed_direction else pos) for _, s, _, _, neg, pos in smis}

    class _ArmBackend:
        def __init__(self, name: str, direction: str, scores: dict[str, float]) -> None:
            self.name = name
            self.model_version = f"{name}-v1"
            self._scores = scores
            self.capabilities = BackendCapabilities(
                produces_3d_pose=False,
                produces_affinity=False,
                produces_confidence=True,
                default_primary_score="score",
                score_direction=direction,
            )

        def predict(self, request: PredictionRequest) -> PredictionResult:
            return self.predict_batch([request])[0]

        def predict_batch(self, requests: list[PredictionRequest]) -> list[PredictionResult]:
            return [
                PredictionResult(
                    target_hash=r.target_hash,
                    inchikey=r.inchikey,
                    backend=self.name,
                    model_version=self.model_version,
                    preset=r.preset,
                    primary_score=self._scores[r.inchikey],
                    primary_score_key="score",
                    score_direction=self.capabilities.score_direction,
                )
                for r in requests
            ]

    manifest_dict: dict[str, Any] = {
        "intended_target": {
            "uniprot_id": "P99998",
            "target_slug": "demo_int",
            "sequence": "ACDEFGHIKLMNPQRSTVWY",
            "target_hash": runner.compute_target_hash(target_slug="demo_int", sequence="ACDEFGHIKLMNPQRSTVWY", cofactors=[]),
        },
        "control_target": {
            "uniprot_id": "P99999",
            "target_slug": "demo_ctrl",
            "sequence": "VWYACDEFGHIKLMNPQRST",
            "target_hash": runner.compute_target_hash(target_slug="demo_ctrl", sequence="VWYACDEFGHIKLMNPQRST", cofactors=[]),
        },
        "status": "APPROVED_FOR_FOLDING",
        "candidates": [{"id": cid, "smiles": s, "inchikey": _ik(s), "label": lbl} for cid, s, lbl, _, _, _ in smis],
    }
    manifest_dict["manifest_sha256"] = swap_workflow.compute_manifest_sha256(manifest_dict)
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps(manifest_dict), encoding="utf-8")
    out_csv = tmp_path / "paired_preds.csv"
    monkeypatch.setattr(runner, "MODEL_RUNS_ROOT", tmp_path / "model_runs")

    ctrl_dir = "lower_is_better" if mixed_direction else "higher_is_better"
    run_out = runner.run_swap_manifest_with_backend(
        man_path,
        backend=_ArmBackend("stub_i", "higher_is_better", ik_int),
        control_backend=_ArmBackend("stub_c", ctrl_dir, ik_ctrl),
        output_predictions_csv=out_csv,
        score=True,
        n_boot=20,
        n_perm=20,
        cache=LitmusCache(tmp_path / "dir_rt.db"),
    )
    py_eval = run_out["swap_evaluation"]
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert "_litmus_direction_intended" in rows[0]
    assert "_litmus_direction_control" in rows[0]
    assert rows[0]["_litmus_direction_control"] == ctrl_dir

    cli_res = CliRunner().invoke(
        app,
        ["score-swap", "--manifest", str(man_path), "--predictions", str(out_csv), "--json"],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_eval = json.loads(cli_res.stdout)
    assert cli_eval["intended_roc_auc"]["estimate"] == pytest.approx(py_eval["intended_roc_auc"]["estimate"])
    assert cli_eval["control_roc_auc"]["estimate"] == pytest.approx(py_eval["control_roc_auc"]["estimate"])
    assert cli_eval["paired_delta_auc"]["delta_a_minus_b"] == pytest.approx(py_eval["paired_delta_auc"]["delta_a_minus_b"])

    # Corrupting one row's exported direction must fail closed.
    bad_csv = tmp_path / "paired_bad_dir.csv"
    rows[0]["_litmus_direction_control"] = "invalid_dir"
    with bad_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    bad_res = CliRunner().invoke(
        app,
        ["score-swap", "--manifest", str(man_path), "--predictions", str(bad_csv), "--json"],
    )
    assert bad_res.exit_code != 0
    flat_err = " ".join(_ANSI_RE.sub("", bad_res.output or "").replace("│", " ").split())
    assert "Missing or inconsistent exported direction" in flat_err


@pytest.mark.parametrize("mode", ["clean", "mismatch", "extra", "duplicate"])
def test_related_pubchem_cid_reconciliation_and_cache_upgrade(tmp_path: Path, mode: str) -> None:
    from litmus_bio.chem import identity as ident_mod

    s_ibu = "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"
    r_ibu = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"
    s_ik, r_ik = _ik(s_ibu), _ik(r_ibu)
    assert s_ik != r_ik and s_ik.split("-")[0] == r_ik.split("-")[0]

    active_mode = {"val": mode}

    def _serve(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if f"/compound/inchikey/{s_ik}/cids/JSON" in url:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1001]}})
        if "cids_type=component" in url:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        if "cids_type=same_connectivity" in url:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1001, 1002]}})
        if "/compound/cid/1001,1002/property/" in url:
            cur = active_mode["val"]
            rows = [
                {"CID": 1001, "SMILES": s_ibu, "InChIKey": s_ik, "Title": "S-ibu"},
                {
                    "CID": 1002,
                    "SMILES": s_ibu if cur == "mismatch" else r_ibu,
                    "InChIKey": r_ik,
                    "Title": "R-ibu",
                },
            ]
            if cur == "extra":
                rows.append({"CID": 9999, "SMILES": r_ibu, "InChIKey": r_ik, "Title": "Extra"})
            elif cur == "duplicate":
                rows.append({"CID": 1002, "SMILES": r_ibu, "InChIKey": r_ik, "Title": "R-ibu-dup"})
            return httpx.Response(200, json={"PropertyTable": {"Properties": rows}})
        if "/assay/aid/894/concise/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "Table": {
                        "Columns": {"Column": ["CID", "SID", "Activity Outcome", "Activity Value [uM]", "Activity Name"]},
                        "Row": [{"Cell": ["1002", "2002", "Active", "1.5", "IC50"]}],
                    }
                },
            )
        if "/assay/aid/" in url and "/description/JSON" in url:
            aid_num = int(url.split("/assay/aid/")[1].split("/")[0])
            return httpx.Response(
                200,
                json={
                    "PC_AssayContainer": [
                        {
                            "assay": {
                                "descr": {
                                    "aid": {"id": aid_num},
                                    "name": "qHTS 15-PGDH",
                                    "target": [{"name": "15-hydroxyprostaglandin dehydrogenase", "mol_id": {"protein_accession": "P15428"}}],
                                    "xref": [{"gene": "HPGD"}],
                                }
                            }
                        }
                    ]
                },
            )
        if "/assay/aid/" in url and "/concise/JSON" in url:
            return httpx.Response(
                200,
                json={"Table": {"Columns": {"Column": ["CID", "SID", "Activity Outcome"]}, "Row": []}},
            )
        if "rest.uniprot.org" in url:
            return httpx.Response(
                200,
                json={"primaryAccession": "P15428", "genes": [{"geneName": {"value": "HPGD"}}], "uniProtKBCrossReferences": []},
            )
        if "ebi.ac.uk/chembl" in url:
            if "/target/CHEMBL1293255.json" in url:
                return httpx.Response(
                    200,
                    json={
                        "target_chembl_id": "CHEMBL1293255",
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                        "target_components": [{"accession": "P15428"}],
                    },
                )
            if "/target" in url:
                return httpx.Response(200, json={"targets": [], "page_meta": {"next": None, "total_count": 0}})
            return httpx.Response(200, json={"molecules": [], "page_meta": {"next": None, "total_count": 0}})
        if "search.rcsb.org" in url:
            return httpx.Response(200, json={"total_count": 0, "result_set": []})
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    cache = LitmusCache(tmp_path / f"rel_{mode}.db")
    if mode == "clean":
        # Legacy pubchem_related_v3 poisoned entry must be ignored under pubchem_related_v4.
        cache.set_json(
            "pubchem_related_v3",
            f"1001:{s_ik}:250:",
            {
                "related": [{"cid": 1002, "smiles": s_ibu, "inchikey": r_ik, "relationship": "EXACT_STEREO", "tanimoto": 1.0}],
                "quarantined": [],
                "candidate_related_cids": 2,
                "omitted_related_cids": 0,
            },
        )
    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        res = prov.audit_compound_target(
            "P15428",
            f"smiles:{s_ibu}",
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=cache,
        )
        assert res.verdict != "CONFIRMED_ACTIVE"
        if mode == "clean":
            assert res.coverage.complete is True
            assert len(res.stereoisomer_or_racemate_records) == 1
        else:
            assert res.coverage.complete is False
            expected_err = "invalid_or_mismatched_inchikey" if mode == "mismatch" else "unexpected_or_duplicate_cid"
            assert any(expected_err in fq.error for fq in res.coverage.failed_queries)
            assert cache.get_json("pubchem_related_v4", f"1001:{s_ik}:250:") is None

            # Healthy retry must recover cleanly to stereoisomer-only evidence.
            active_mode["val"] = "clean"
            res_ok = prov.audit_compound_target(
                "P15428",
                f"smiles:{s_ibu}",
                include_interference=False,
                include_analogs=False,
                include_bindingdb=False,
                client=cl,
                cache=cache,
            )
            assert res_ok.verdict != "CONFIRMED_ACTIVE"
            assert res_ok.coverage.complete is True
            assert len(res_ok.stereoisomer_or_racemate_records) == 1

    # Tampered pubchem_related_v4 payload with mismatched inchikey vs smiles is rejected on read.
    assert (
        ident_mod._parse_cached_pubchem_related(
            {
                "related": [{"cid": 1002, "smiles": s_ibu, "inchikey": r_ik, "relationship": "EXACT_STEREO", "tanimoto": 1.0}],
                "quarantined": [],
                "candidate_related_cids": 2,
                "omitted_related_cids": 0,
            }
        )
        is None
    )


def test_cache_upgrade_bypasses_legacy_pmid_and_surechembl_namespaces(tmp_path: Path) -> None:
    assert literature.PMID_TO_DOI_CACHE_NAMESPACE == "lit_pmid_to_doi_v3"
    assert patents.SURECHEMBL_CACHE_NAMESPACE == "surechembl_v5"
    now_iso = datetime.now(UTC).isoformat()

    # 1. Legacy lit_pmid_to_doi_v2 entry must be bypassed by lit_pmid_to_doi_v3.
    cache_lit = LitmusCache(tmp_path / "lit_up.db")
    cache_lit.set_json(
        "lit_pmid_to_doi_v2",
        "12345678",
        {"pmid": "12345678", "doi": "10.1000/wrong", "title": "Wrong", "year": 2020, "cached_at_utc": now_iso},
    )
    epmc_calls = {"n": 0}

    def _epmc(req: httpx.Request) -> httpx.Response:
        epmc_calls["n"] += 1
        return httpx.Response(
            200,
            json={"hitCount": 1, "resultList": {"result": [{"source": "MED", "id": "12345678", "pmid": "12345678", "doi": "10.1000/clean", "title": "Clean", "pubYear": "2024"}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(_epmc)) as cl:
        got, err = literature.resolve_pmid_to_doi("12345678", client=cl, cache=cache_lit)
    assert err is None and got is not None and got["doi"] == "10.1000/clean" and epmc_calls["n"] == 1

    # 2. Legacy surechembl_v4 entries (stale doc hit & negated-claims flag) bypassed by surechembl_v5.
    pirf_smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    pirf_ik = _ik(pirf_smi)
    ident = _make_identity(pirf_smi, "Pirfenidone")

    for case_name, num_found, docs_payload, expected_status in (
        ("empty_docs", 0, [], "NO_PATENT_HITS_IN_SEARCHED_SOURCES"),
        ("negated_claims", 1, [{"ucid": "US-1234567-A1", "ipc_or_cpc_codes": ["A61K 31/44"], "field": "Claims: none"}], "EXACT_STRUCTURE_PATENT_MENTIONED"),
    ):
        c_pat = LitmusCache(tmp_path / f"pat_up_{case_name}.db")
        c_pat.set_json(
            "surechembl_v4",
            "docs:4708:cap=100",
            {
                "num_found": 1,
                "docs": [
                    {
                        "patent_id": "US-1234567-A1",
                        "source": "surechembl",
                        "evidence_level": "CLAIMS",
                        "is_pharma_relevant": True,
                        "mentioned_in_claims_or_examples": True,
                        "url": "https://www.surechembl.org/document/US-1234567-A1",
                    }
                ],
                "cached_at_utc": now_iso,
            },
        )

        def _sc(req: httpx.Request, nf: int = num_found, dp: list[dict[str, Any]] = docs_payload) -> httpx.Response:
            path = req.url.path
            if path.endswith("/search/structure"):
                body = json.loads(req.content.decode("utf-8"))
                if body["struct_search_type"] == "identical":
                    return httpx.Response(200, json={"chemical_ids": [4708], "total": 1})
                return httpx.Response(200, json={"chemical_ids": [], "total": 0})
            if path.endswith("/chemical/id"):
                return httpx.Response(200, json=[{"chemical_id": "4708", "smiles": pirf_smi, "inchi_key": pirf_ik}])
            if path.endswith("/search/documents_for_structures"):
                return httpx.Response(200, json={"numFound": nf, "start": 0, "docs": dp})
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

        with httpx.Client(transport=httpx.MockTransport(_sc)) as cl:
            rep = patents.check_patent_prior_art(ident, include_analogs=False, client=cl, cache=c_pat)
        assert rep.coverage.complete is True
        assert rep.status == expected_status


@pytest.mark.parametrize("mode", ["one_then_down", "empty_then_down", "one_not_found", "recover", "full"])
def test_selectivity_partial_batch_outage_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)
    tids = [f"CHEMBL{i}" for i in range(1, 41)]
    calls = {"batch": 0, "single": 0}

    def _target_row(tid: str) -> dict[str, Any]:
        return {
            "target_chembl_id": tid,
            "pref_name": f"Target {tid}",
            "target_type": "SINGLE PROTEIN",
            "organism": "Homo sapiens",
            "target_components": [{"accession": f"P{int(tid[6:]):05d}"}],
        }

    def _serve(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith("/target.json"):
            calls["batch"] += 1
            if mode == "full":
                return httpx.Response(200, json={"targets": [_target_row(t) for t in tids], "page_meta": {"next": None}})
            if mode == "one_then_down":
                return httpx.Response(200, json={"targets": [_target_row("CHEMBL1")], "page_meta": {"next": None}})
            return httpx.Response(200, json={"targets": [], "page_meta": {"next": None}})
        tid = path.rsplit("/", 1)[-1].removesuffix(".json")
        calls["single"] += 1
        if mode in ("one_then_down", "empty_then_down"):
            raise httpx.ReadTimeout("timeout", request=req)
        if mode == "one_not_found" and tid == "CHEMBL1":
            return httpx.Response(404, json={"detail": "Not Found"})
        if mode == "recover" and tid == "CHEMBL1":
            raise httpx.ReadTimeout("transient", request=req)
        return httpx.Response(200, json=_target_row(tid))

    cache = LitmusCache(tmp_path / f"sel_pb_{mode}.db")
    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        resolved, failed = sel._fetch_chembl_targets_metadata(tids, client=cl, cache=cache)
    total_calls = calls["batch"] + calls["single"]
    if mode == "one_then_down":
        assert total_calls <= 5 and len(resolved) == 1 and len(failed) == 39
    elif mode == "empty_then_down":
        assert total_calls <= 5 and len(resolved) == 0 and len(failed) == 40
    elif mode in ("one_not_found", "recover"):
        assert len(resolved) == 39 and len(failed) == 1
    else:
        assert total_calls == 1 and len(resolved) == 40 and len(failed) == 0


@pytest.mark.parametrize("include_malformed_cid", [False, True])
def test_tacrine_frozen_seven_inactives_and_malformed_related_cid_guard(
    tmp_path: Path, include_malformed_cid: bool
) -> None:
    tac_smi = "Nc1c2ccccc2nc2c1CCCC2"
    tac_ik = _ik(tac_smi)

    def _serve(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/compound/name/tacrine/property/" in url:
            return httpx.Response(
                200,
                json={"PropertyTable": {"Properties": [{"CID": 1935, "SMILES": tac_smi, "InChIKey": tac_ik, "Title": "Tacrine"}]}},
            )
        if "cids_type=component" in url:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1935, 160500538] if include_malformed_cid else [1935]}})
        if "cids_type=same_connectivity" in url:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        if "/compound/cid/" in url and "/property/" in url:
            rows = [{"CID": 1935, "SMILES": tac_smi, "InChIKey": tac_ik, "Title": "Tacrine"}]
            if include_malformed_cid:
                rows.append(
                    {
                        "CID": 160500538,
                        "SMILES": "C[Cl-]C.C1CCC2=NC3=CC=CC=C3C(=C2C1)N",
                        "InChIKey": "WUZZRKKUOAAICT-UHFFFAOYSA-N",
                        "Title": "Methylchloranuidylmethane;1,2,3,4-tetrahydroacridin-9-amine",
                    }
                )
            return httpx.Response(200, json={"PropertyTable": {"Properties": rows}})
        if "/assay/aid/894/concise/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "Table": {
                        "Columns": {"Column": ["CID", "SID", "Activity Outcome", "Activity Value [uM]", "Activity Name"]},
                        "Row": [{"Cell": ["1935", str(5000 + i), "Inactive", "", "IC50"]} for i in range(7)],
                    }
                },
            )
        if "/assay/aid/" in url and "/description/JSON" in url:
            aid_num = int(url.split("/assay/aid/")[1].split("/")[0])
            return httpx.Response(
                200,
                json={
                    "PC_AssayContainer": [
                        {
                            "assay": {
                                "descr": {
                                    "aid": {"id": aid_num},
                                    "name": "qHTS 15-PGDH",
                                    "target": [{"name": "15-hydroxyprostaglandin dehydrogenase", "mol_id": {"protein_accession": "P15428"}}],
                                    "xref": [{"gene": "HPGD"}],
                                }
                            }
                        }
                    ]
                },
            )
        if "/assay/aid/" in url and "/concise/JSON" in url:
            return httpx.Response(
                200,
                json={"Table": {"Columns": {"Column": ["CID", "SID", "Activity Outcome"]}, "Row": []}},
            )
        if "rest.uniprot.org" in url:
            return httpx.Response(
                200,
                json={"primaryAccession": "P15428", "genes": [{"geneName": {"value": "HPGD"}}], "uniProtKBCrossReferences": []},
            )
        if "ebi.ac.uk/chembl" in url:
            if "/target/CHEMBL1293255.json" in url:
                return httpx.Response(
                    200,
                    json={
                        "target_chembl_id": "CHEMBL1293255",
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                        "target_components": [{"accession": "P15428"}],
                    },
                )
            if "/target" in url:
                return httpx.Response(200, json={"targets": [], "page_meta": {"next": None, "total_count": 0}})
            return httpx.Response(200, json={"molecules": [], "page_meta": {"next": None, "total_count": 0}})
        if "search.rcsb.org" in url:
            return httpx.Response(200, json={"total_count": 0, "result_set": []})
        return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})

    cache = LitmusCache(tmp_path / f"tac_{include_malformed_cid}.db")
    with httpx.Client(transport=httpx.MockTransport(_serve)) as cl:
        res = prov.audit_compound_target(
            "P15428",
            "tacrine",
            include_interference=False,
            include_analogs=False,
            include_bindingdb=False,
            client=cl,
            cache=cache,
        )
    assert res.counts["inactive_records"] == 7
    assert res.counts["active_records"] == 0
    if not include_malformed_cid:
        assert res.verdict == "KNOWN_INACTIVE"
        assert res.coverage.complete is True
    else:
        assert res.verdict == "INCOMPLETE_COVERAGE"
        assert res.coverage.complete is False
        assert len(res.coverage.failed_queries) == 1
        assert res.coverage.failed_queries[0].source == "identity_resolution"
        assert "invalid_or_missing_smiles:160500538" in res.coverage.failed_queries[0].error


def test_check_shortcut_requires_explicit_label_when_ambiguous(tmp_path: Path) -> None:
    csv_path = tmp_path / "two_labels.csv"
    csv_path.write_text("smiles,active,outcome\nCCO,1,0\nCCN,0,1\n", encoding="utf-8")
    args = ["check-shortcut", "--input", str(csv_path), "--json"]
    with patch("litmus_bio.cli.check_benchmark_shortcuts", return_value={}) as lint:
        res = CliRunner().invoke(app, args)
        assert res.exit_code == 2
        assert "Multiple possible label columns" in _ANSI_RE.sub("", res.output)
        lint.assert_not_called()
        res = CliRunner().invoke(app, [*args, "--label-col", "outcome"])
        assert res.exit_code == 0, res.output
        assert [r["label"] for r in lint.call_args.args[0]] == [0, 1]
