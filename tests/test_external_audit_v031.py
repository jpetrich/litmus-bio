"""Adversarial regression suite codifying all 16 assertions from Litmus-v0.3.1a1-audit.md (v0.3.1a2 clearance).

Covers:
1. Residue-level `_struct_ref_seq` chimeric fusion PDB contact attribution (direct vs remote segment on a single
   fused chain, fail-closed on missing or overlapping chimeric `_struct_ref_seq` ranges, and distinct
   `STRUCTURAL_DIRECT_CONTACT_ONLY` verdict).
2. Stereospecific name-vs-structure collision (`arketamine` SMILES + `esketamine` name -> warning + authoritative name).
3. Order-independent enantiomer mixture quarantine (`R.S` == `S.R` -> `STEREOISOMER_OR_RACEMATE`, never exact/salt).
4. Missing ChEMBL `canonical_smiles` never falls back to `identity.parent_canonical_smiles` (resolves via molecule
   endpoint or fails closed as `UNRESOLVED_STRUCTURE` + `INCOMPLETE_COVERAGE`).
5. RXRa `CHEMBL115763` both `Activity 117%` and `EC50 300 nM` tagged `agonist`; capped absence wording never says
   untested when `omitted_by_cap > 0`.
6. Deduplicated HTTP-200 pagination & schema reconciliation on both RCSB Search (duplicate IDs, unexpected schema)
   and ChEMBL Activities (repeated page 1 hiding a conflicting inactive record, unexpected schema).
7. Hardened `enforce_preflight_guard` (float & nested `{"estimate": float}` `roc_auc`, missing/`NaN`/`Inf`,
   `aid894_15pgdh_status` & `max_pdb_tanimoto` tamper checks) and fail-closed `_pre_cutoff_pdb_fps`.
8. Packaging hygiene: `LICENSE` + `THIRD_PARTY_DATA.md`, wheel-safe `load_target_spec`, and `swap_panel_benchmarked`
   lookup for `O75164` and `Q96KQ7`.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from litmus_bio.audit import pdb_contacts
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.models import CoverageManifest, PdbCoCrystalHit
from litmus_bio.benchmark.runner import (
    BenchmarkHoldError,
    enforce_preflight_guard,
    load_target_spec,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    check_synonym_mismatch,
    classify_relationship,
    resolve_chemical_identity,
)
from litmus_bio.cli import load_target_benchmark_json
from litmus_bio.config import HttpResult, resolve_target_specs_path

# Synthetic chimeric fusion chain A: residues 1-2 = O43318 (TAK1, at x=0), residues 3-4 = Q15750 (TAB1, at x=17),
# ligand 6KD at x=2.9 (2.9 A from O43318, 14.1 A from Q15750).
_CHIMERIC_FUSION_CIF = """data_5SYN
_entry.id 5SYN
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.pdbx_db_accession
1 1 UNP O43318
2 1 UNP Q15750
loop_
_struct_ref_seq.align_id
_struct_ref_seq.ref_id
_struct_ref_seq.pdbx_db_accession
_struct_ref_seq.pdbx_strand_id
_struct_ref_seq.seq_align_beg
_struct_ref_seq.seq_align_end
1 1 O43318 A 1 2
2 2 Q15750 A 3 4
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
B 2
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 1 ? 0.000 0.000 0.000 1.00 20.00 1 ALA A CA 1
ATOM 2 C CA . ALA A 1 2 ? 0.500 0.000 0.000 1.00 20.00 2 ALA A CA 1
ATOM 3 C CA . ALA A 1 3 ? 17.000 0.000 0.000 1.00 20.00 3 ALA A CA 1
ATOM 4 C CA . ALA A 1 4 ? 18.000 0.000 0.000 1.00 20.00 4 ALA A CA 1
HETATM 5 C C1 . 6KD B 2 . ? 3.400 0.000 0.000 1.00 20.00 101 6KD B C1 1
"""

# Same chimeric entity WITHOUT `_struct_ref_seq` -> must FAIL CLOSED!
_CHIMERIC_NO_REFSEQ_CIF = _CHIMERIC_FUSION_CIF.split("loop_\n_struct_ref_seq.")[0] + "loop_\n_struct_asym." + _CHIMERIC_FUSION_CIF.split("loop_\n_struct_asym.")[1]

# Chimeric entity with OVERLAPPING `_struct_ref_seq` residue ranges -> must FAIL CLOSED!
_CHIMERIC_OVERLAP_CIF = _CHIMERIC_FUSION_CIF.replace("2 2 Q15750 A 3 4", "2 2 Q15750 A 2 4")


# =============================================================================
# 1. Chimeric Fusion-Chain Residue Attribution & Structural-Only Verdict
# =============================================================================
def test_v031_01_chimeric_fusion_residue_restricted_and_fail_closed() -> None:
    cls_tak, d_tak, ch_tak, elig_tak, inelig_tak, err_tak = pdb_contacts.compute_pdb_contact_from_cif_bytes(
        _CHIMERIC_FUSION_CIF.encode("utf-8"),
        pdb_id="5SYN",
        ligand_comp_id="6KD",
        requested_uniprot="O43318",
    )
    assert err_tak is None
    assert cls_tak == "DIRECT_CHAIN_CONTACT"
    assert d_tak == pytest.approx(2.9, abs=0.01)
    assert ch_tak == ["A"]
    assert elig_tak is True
    assert inelig_tak is None

    cls_tab, d_tab, ch_tab, elig_tab, inelig_tab, err_tab = pdb_contacts.compute_pdb_contact_from_cif_bytes(
        _CHIMERIC_FUSION_CIF.encode("utf-8"),
        pdb_id="5SYN",
        ligand_comp_id="6KD",
        requested_uniprot="Q15750",
    )
    assert err_tab is None
    assert cls_tab == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN"
    assert d_tab == pytest.approx(13.6, abs=0.01)
    assert ch_tab == []
    assert elig_tab is False
    assert inelig_tab == "remote_chain_complex_cooccurrence"

    # Missing `_struct_ref_seq` on a chimeric fusion chain must fail closed!
    cls_miss, d_miss, _, elig_miss, _, err_miss = pdb_contacts.compute_pdb_contact_from_cif_bytes(
        _CHIMERIC_NO_REFSEQ_CIF.encode("utf-8"),
        pdb_id="5SYN",
        ligand_comp_id="6KD",
        requested_uniprot="Q15750",
    )
    assert cls_miss == "UNRESOLVED_CHAIN_CONTACT"
    assert d_miss is None and elig_miss is False and err_miss is not None

    # Overlapping `_struct_ref_seq` ranges on a chimeric fusion chain must fail closed!
    cls_ov, d_ov, _, elig_ov, _, err_ov = pdb_contacts.compute_pdb_contact_from_cif_bytes(
        _CHIMERIC_OVERLAP_CIF.encode("utf-8"),
        pdb_id="5SYN",
        ligand_comp_id="6KD",
        requested_uniprot="Q15750",
    )
    assert cls_ov == "UNRESOLVED_CHAIN_CONTACT"
    assert d_ov is None and elig_ov is False and err_ov is not None

    # Structural-only hit without functional assay records -> STRUCTURAL_DIRECT_CONTACT_ONLY
    hit = PdbCoCrystalHit(
        pdb_id="5JGD",
        ligand_comp_id="6KD",
        relationship="EXACT_STEREO",
        tanimoto=1.0,
        contact_classification="DIRECT_CHAIN_CONTACT",
        min_heavy_atom_dist_angstrom=2.921,
        contacting_chains=["A"],
        eligible_for_target_activity=True,
        url="https://www.rcsb.org/structure/5JGD",
    )
    verdict, _ = prov._classify_provenance_verdict([], [hit], CoverageManifest(complete=True))
    assert verdict == "STRUCTURAL_DIRECT_CONTACT_ONLY"


# =============================================================================
# 2. Stereospecific Name Collision (Arketamine SMILES + Esketamine Name)
# =============================================================================
def test_v031_02_stereospecific_name_vs_smiles_collision_and_display_name(tmp_path: Path) -> None:
    arketamine_smi = "CN[C@]1(CCCCC1=O)C2=CC=CC=C2Cl"
    esketamine_prop = {
        "CID": 182137,
        "InChIKey": "YQEZLKZALYSWHR-ZDUSSCGKSA-N",
        "Title": "Esketamine",
    }
    fc = classify_mixture_fragments(arketamine_smi)
    assert fc.parent_inchikey == "YQEZLKZALYSWHR-CYBMUJFWSA-N"

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"PropertyTable": {"Properties": [esketamine_prop]}})
        )
    ) as h:
        warnings = check_synonym_mismatch(
            supplied_name="Esketamine",
            resolved_cid=644025,
            resolved_inchikey=fc.parent_inchikey,
            synonyms=[],
            client=h,
            supplied_smiles=arketamine_smi,
        )
    assert any(w.code == "STEREO_NAME_VS_SMILES_DISAGREEMENT" for w in warnings)

    # Full identity resolution should surface authoritative name ("ARKETAMINE"), NOT "Esketamine"!
    cache = LitmusCache(tmp_path / "ket.db")

    def _fake_get(_client: Any, url: str, params: dict[str, Any] | None = None, **_kw: Any) -> HttpResult:
        if "/compound/inchikey/" in url and "/cids/JSON" in url:
            return HttpResult(True, 200, {"IdentifierList": {"CID": [644025]}}, None, url)
        if "/compound/name/Esketamine/" in url:
            return HttpResult(True, 200, {"PropertyTable": {"Properties": [esketamine_prop]}}, None, url)
        if "/molecule.json" in url:
            return HttpResult(
                True,
                200,
                {
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL999002",
                            "pref_name": "ARKETAMINE",
                            "molecule_structures": {
                                "canonical_smiles": arketamine_smi,
                                "standard_inchi_key": fc.parent_inchikey,
                            },
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
                None,
                url,
            )
        return HttpResult(False, 404, None, "404", url)

    with patch("litmus_bio.chem.identity.http_get_json_resilient", side_effect=_fake_get):
        ident = resolve_chemical_identity(
            arketamine_smi, supplied_name="Esketamine", expand_related_cids=False, cache=cache
        )
    assert ident.display_name == "ARKETAMINE"
    assert any(w.code == "STEREO_NAME_VS_SMILES_DISAGREEMENT" for w in ident.synonym_warnings)


# =============================================================================
# 3. Order-Independent Enantiomer Mixture Quarantine (R.S == S.R)
# =============================================================================
def test_v031_03_order_independent_enantiomer_mixture() -> None:
    r_smi = "CN[C@@]1(CCCCC1=O)c2ccccc2Cl"
    s_smi = "CN[C@]1(CCCCC1=O)c2ccccc2Cl"
    query = classify_mixture_fragments(r_smi)
    assert query.parent_canonical_smiles and query.parent_inchikey

    fc_rs = classify_mixture_fragments(f"{r_smi}.{s_smi}")
    fc_sr = classify_mixture_fragments(f"{s_smi}.{r_smi}")
    assert fc_rs.kind == "STEREOISOMER_MIXTURE"
    assert fc_sr.kind == "STEREOISOMER_MIXTURE"
    assert fc_rs.api_inchikeys == fc_sr.api_inchikeys

    labels = [
        classify_relationship(query.parent_canonical_smiles, query.parent_inchikey, smi)[0]
        for smi in (f"{r_smi}.{s_smi}", f"{s_smi}.{r_smi}")
    ]
    assert labels == ["STEREOISOMER_OR_RACEMATE", "STEREOISOMER_OR_RACEMATE"]


# =============================================================================
# 4. Missing ChEMBL canonical_smiles Never Falls Back to Query SMILES
# =============================================================================
def test_v031_04_missing_chembl_canonical_smiles_fails_closed(tmp_path: Path) -> None:
    s_smi = "C[C@H](O)c1ccccc1"
    fc = classify_mixture_fragments(s_smi)
    assert fc.parent_canonical_smiles and fc.parent_inchikey
    ident = ChemicalIdentity(
        query=s_smi,
        query_type="smiles",
        display_name="S",
        raw_smiles=s_smi,
        parent_canonical_smiles=fc.parent_canonical_smiles,
        parent_inchikey=fc.parent_inchikey,
        inchikey_connectivity=fc.parent_inchikey[:14],
        inchikey_stereo_layer=fc.parent_inchikey.split("-")[1],
        related_chembl_ids=["CHEMBL_R_ONLY"],
        hygiene=evaluate_chemical_hygiene(s_smi),
    )
    payload = {
        "page_meta": {"next": None, "total_count": 1},
        "activities": [
            {
                "activity_id": 18482306,
                "assay_chembl_id": "CHEMBL9991",
                "molecule_chembl_id": "CHEMBL_R_ONLY",
                "canonical_smiles": None,
                "standard_type": "IC50",
                "standard_relation": "=",
                "standard_value": "2000",
                "standard_units": "nM",
                "assay_description": "Inhibition of human APEX1 endonuclease",
            }
        ],
    }
    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("APEX1", "APEX1", ["CHEMBL5619"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))) as client,
    ):
        res = prov.audit_compound_target(
            "P27695",
            ident,
            include_interference=False,
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / "missing_smi.db"),
        )
    assert res.verdict != "CONFIRMED_ACTIVE"
    assert res.coverage.complete is False
    assert any(r.relationship == "UNRESOLVED_STRUCTURE" and not r.eligible_for_target_activity for r in res.evidence_records)


# =============================================================================
# 5. RXRa EC50 Agonist Tagging & Capped Absence Wording
# =============================================================================
def test_v031_05_rxra_ec50_agonist_and_capped_absence_wording() -> None:
    mod1, mech1, elig1, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Relative activity against Retinoic acid receptor RXR-alpha at 10e-6 M retinoid relative to 10e-6 M of 9-cis-RA.",
        standard_type="Activity",
    )
    mod2, mech2, elig2, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Effective concentration against Retinoic acid receptor RXR-alpha",
        standard_type="EC50",
    )
    assert elig1 and elig2
    assert mech1 == "agonist" and mech2 == "agonist"
    assert mod1 == "functional_agonist_antagonist" and mod2 == "functional_agonist_antagonist"

    # Capped coverage rationale must NOT claim "untested" / "Zero records"
    verdict, rationale = prov._classify_provenance_verdict(
        [],
        [],
        CoverageManifest(complete=False, omitted_by_cap=6),
    )
    assert verdict == "INCOMPLETE_COVERAGE"
    assert "checked subset" in rationale.lower()
    assert "untested" not in rationale.lower()


# =============================================================================
# 6. Deduplicated Pagination & Schema Reconciliation (RCSB + ChEMBL)
# =============================================================================
def test_v031_06_pagination_dedup_and_schema_validation(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "pag.db")

    # 6a. RCSB duplicate PDB IDs (2 rows returning same 1IVO) must fail and NOT cache
    dup_resp = HttpResult(True, 200, {"total_count": 2, "result_set": [{"identifier": "1IVO"}, {"identifier": "1IVO"}]}, None, "s")
    gql_resp = HttpResult(True, 200, {"data": {"entries": [{"rcsb_id": "1IVO", "rcsb_accession_info": {"initial_release_date": "2002-09-25"}, "nonpolymer_entities": []}]}}, None, "g")
    with patch.object(prov, "http_post_json_resilient", side_effect=[dup_resp, gql_resp, dup_resp, gql_resp]) as post_mock:
        _, _, f1 = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=object(), cache=cache)  # type: ignore[arg-type]
        _, _, f2 = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=object(), cache=cache)  # type: ignore[arg-type]
    assert len(f1) == 1 and "duplicate_or_truncated_pagination" in f1[0].error
    assert len(f2) == 1 and post_mock.call_count == 4

    # 6b. RCSB unexpected HTTP-200 schema must fail and NOT cache
    bad_schema = HttpResult(True, 200, {"message": "upstream unavailable"}, None, "s")
    with patch.object(prov, "http_post_json_resilient", side_effect=[bad_schema, bad_schema]) as post_mock2:
        _, _, fm1 = prov.fetch_pdb_cocrystals_for_uniprot("Q13526", client=object(), cache=cache)  # type: ignore[arg-type]
        _, _, fm2 = prov.fetch_pdb_cocrystals_for_uniprot("Q13526", client=object(), cache=cache)  # type: ignore[arg-type]
    assert len(fm1) == 1 and "unexpected_rcsb_search_schema" in fm1[0].error
    assert len(fm2) == 1 and post_mock2.call_count == 2

    # 6c. ChEMBL repeated page 1 & missing schema must fail closed (never CONFIRMED_ACTIVE!)
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    fc = classify_mixture_fragments(smi)
    assert fc.parent_canonical_smiles and fc.parent_inchikey
    ident = ChemicalIdentity(
        query=smi,
        query_type="smiles",
        display_name="Pirf",
        raw_smiles=smi,
        parent_canonical_smiles=fc.parent_canonical_smiles,
        parent_inchikey=fc.parent_inchikey,
        inchikey_connectivity=fc.parent_inchikey[:14],
        inchikey_stereo_layer=fc.parent_inchikey.split("-")[1],
        chembl_id="CHEMBL9992",
        hygiene=evaluate_chemical_hygiene(smi),
    )
    raw = {
        "activity_id": 1001,
        "canonical_smiles": fc.parent_canonical_smiles,
        "assay_chembl_id": "CHEMBL9991",
        "molecule_chembl_id": "CHEMBL9992",
        "standard_value": "300",
        "standard_units": "nM",
        "standard_type": "IC50",
        "standard_relation": "=",
        "assay_description": "Biochemical human enzyme inhibition",
    }
    p1 = HttpResult(True, 200, {"activities": [raw], "page_meta": {"next": "page2", "total_count": 2}}, None, "c")
    p2_dup = HttpResult(True, 200, {"activities": [raw], "page_meta": {"next": None, "total_count": 2}}, None, "c")
    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("Test", "TEST", ["CHEMBL9999"], [], 0, [], [])),
        patch.object(prov, "http_get_json_resilient", side_effect=[p1, p2_dup]),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        r_dup = prov.audit_compound_target("P00533", ident, include_interference=False, include_analogs=False, client=object(), cache=cache)  # type: ignore[arg-type]
    assert r_dup.verdict == "INCOMPLETE_COVERAGE"
    assert r_dup.coverage.complete is False
    assert r_dup.coverage.succeeded_records == 1
    assert len(r_dup.evidence_records) == 1

    ch_bad = HttpResult(True, 200, {"message": "temporarily unavailable"}, None, "c")
    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("Test", "TEST", ["CHEMBL9999"], [], 0, [], [])),
        patch.object(prov, "http_get_json_resilient", side_effect=[ch_bad]),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        r_bad = prov.audit_compound_target("P00533", ident, include_interference=False, include_analogs=False, client=object(), cache=cache)  # type: ignore[arg-type]
    assert r_bad.verdict == "INCOMPLETE_COVERAGE"
    assert r_bad.coverage.complete is False
    assert r_bad.coverage.succeeded_records == 0


# =============================================================================
# 7. Preflight Guard Perturbations, Nested AUC & Fail-Closed Builder
# =============================================================================
def test_v031_07_preflight_guard_and_fail_closed_builder() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bdir = repo_root / "data" / "benchmarks" / "litmus_benchmarks"

    # Nested dict roc_auc (PIN1 v0.3) must pass cleanly without TypeError!
    pin1 = enforce_preflight_guard(bdir / "Q13526_design_v03_deconfounded.json", max_protein_blind_auc=0.65)
    assert pin1["uniprot_id"] == "Q13526"

    # Q9NUW8 is APPROVED_NOT_YET_RUN -> blocked until explicitly activated
    with pytest.raises(BenchmarkHoldError):
        enforce_preflight_guard(bdir / "Q9NUW8_design_v031_same_assay.json", max_protein_blind_auc=0.62)

    # All 6 tampered perturbations on Q96KQ7 must raise BenchmarkHoldError
    base = json.loads((bdir / "Q96KQ7_design_v031_same_assay.json").read_text(encoding="utf-8"))
    assert enforce_preflight_guard(base, max_protein_blind_auc=0.62)["uniprot_id"] == "Q96KQ7"

    for mode in ("missing_auc", "nan_auc", "inf_auc", "valid_high", "wrong_894", "high_pdb", "all_warnings", "empty_diag"):
        c = copy.deepcopy(base)
        pb = c["protein_blind_pre_fold_check"]
        if mode == "missing_auc":
            pb.pop("roc_auc")
        elif mode == "nan_auc":
            pb["roc_auc"] = "NaN"
        elif mode == "inf_auc":
            pb["roc_auc"] = float("inf")
        elif mode == "valid_high":
            pb["roc_auc"] = 0.99
        elif mode == "wrong_894":
            c["regime_a"]["compounds"][0]["aid894_15pgdh_status"] = "ACTIVE"
        elif mode == "high_pdb":
            c["regime_a"]["compounds"][0]["max_pdb_tanimoto"] = 1.0
        elif mode == "all_warnings":
            pb["shortcut_warning"] = True
        elif mode == "empty_diag":
            c.pop("protein_blind_pre_fold_check")
        with pytest.raises(BenchmarkHoldError):
            enforce_preflight_guard(c, max_protein_blind_auc=0.62)

    # Builder `_pre_cutoff_pdb_fps` must fail closed on RCSB error (never return [] -> max_pdb=0.0!)
    spec = importlib.util.spec_from_file_location("build_exp4b", repo_root / "scripts" / "build_exp4b_same_assay_designs.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cand_uids = {c["uniprot_id"] for c in mod.CANDIDATES}
    assert {"O75164", "Q9NUW8"}.issubset(cand_uids)
    with (
        patch.object(mod, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, ["rcsb_error"])),
        pytest.raises(RuntimeError),
    ):
        mod._pre_cutoff_pdb_fps("P15428", None, None)


# =============================================================================
# 8. Packaging Hygiene: LICENSE, Wheel Resource Fallback & Swap Panel Lookup
# =============================================================================
def test_v031_08_license_target_specs_and_swap_panel_benchmark_lookup() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "LICENSE").is_file()
    assert (repo_root / "THIRD_PARTY_DATA.md").is_file()
    tp = (repo_root / "THIRD_PARTY_DATA.md").read_text(encoding="utf-8")
    assert "CC BY-SA 3.0" in tp and "third-party depositor" in tp.lower()

    assert resolve_target_specs_path() is not None
    assert load_target_spec("15-pgdh-holo")["uniprot_id"] == "P15428"

    for uid in ("O75164", "Q96KQ7"):
        res = load_target_benchmark_json(uid)
        assert res["status"] == "swap_panel_benchmarked"
        assert res["uniprot_id"] == uid

    res_p00338 = load_target_benchmark_json("P00338")
    assert res_p00338["status"] == "not_yet_benchmarked"
    assert "O75164" in res_p00338["available_swap_panel_targets"]
    assert "Q96KQ7" in res_p00338["available_swap_panel_targets"]
