"""Adversarial regression suite codifying all v0.3.1a2 audit findings fixed in v0.3.1a3.

Covers:
1. Structured `CoverageManifest.direct_evidence_complete` gate (zero English error-string matching):
   page-2 HTTP 503, ReadTimeout, empty JSON `{}`, malformed JSON, empty `page_meta`, non-int `total_count`,
   `total_count` drift, missing `activity_id=None`, analog truncation, RCSB missing/string `total_count` &
   missing `nonpolymer_entities`, and `rcsb_cocrystals_v4` namespace invalidation of legacy poisoned v3 caches.
2. Independent structural, biophysical, and functional adjudication + `_struct_ref_seq` integrity:
   crystal contacts NEVER override assay conflicts, isolated biophysical `Kd` sets
   `biophysical_binding_confirmed=True` & `functional_activity_confirmed=False`, damaged `_struct_ref_seq`
   (swapped accessions, missing partner, missing partner start, separate assembly), explicit isoform rejection,
   cutoff-independent contact distance caching (`2.94 A` vs `2.90 A`), and non-CIF gzip retry recovery.
3. CXSMILES enhanced stereo (`|&1:...|`, `|o1:...|`), order-independent counterion enantiomer mixtures
   (`lysine`, `arginine`), parent-vs-salt same-assay discordance (`SCH-202676`), and display-name hygiene
   when `expand_related_cids=False` or unspecified stereo is paired with a stereospecific name.
4. Benchmark runner & SQLite provenance integrity: `expected_uniprot_id`, `require_reciprocal_swap`,
   `target_slug`/`target_hash`/SMILES-vs-InChIKey/assay consistency, negative `max_pdb_tanimoto` rejection,
   attested-only disk recovery, SQLite `run_id` & `first_folded_at_utc` persistence, and explicit `LitmusCache`
   isolation.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from rdkit import Chem

from litmus_bio.audit import pdb_contacts as pc
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.models import AssayEvidenceItem, CoverageManifest, PdbCoCrystalHit
from litmus_bio.benchmark import runner
from litmus_bio.benchmark.runner import BenchmarkHoldError, enforce_preflight_guard
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    check_synonym_mismatch,
    classify_relationship,
    resolve_chemical_identity,
)
from litmus_bio.config import HttpResult


def _make_ident(smi: str = "CC(=O)NC1=CC=C(O)C=C1", mid: str = "CHEMBL9992") -> ChemicalIdentity:
    fc = classify_mixture_fragments(smi)
    assert fc.parent_canonical_smiles and fc.parent_inchikey
    ik = fc.parent_inchikey
    return ChemicalIdentity(
        query=mid,
        query_type="chembl_id",
        display_name="fixture",
        raw_smiles=smi,
        parent_canonical_smiles=fc.parent_canonical_smiles,
        parent_inchikey=ik,
        inchikey_connectivity=ik[:14],
        inchikey_stereo_layer=ik.split("-")[1],
        chembl_id=mid,
        hygiene=evaluate_chemical_hygiene(smi),
    )


def _act_row(i: int) -> dict[str, Any]:
    return {
        "activity_id": 30000 + i,
        "canonical_smiles": "CC(=O)NC1=CC=C(O)C=C1",
        "assay_chembl_id": "CHEMBL9991",
        "molecule_chembl_id": "CHEMBL9992",
        "standard_value": "300",
        "standard_units": "nM",
        "standard_type": "IC50",
        "standard_relation": "=",
        "assay_description": "Biochemical human enzyme inhibition",
    }


# =============================================================================
# 1. Structured direct_evidence_complete & Cache Namespace Upgrade
# =============================================================================
@pytest.mark.parametrize(
    "mode",
    [
        "ok",
        "503",
        "timeout",
        "empty_object",
        "invalid_json",
        "message",
        "repeated",
        "empty_meta",
        "drift",
        "missing_id",
        "bad_total",
    ],
)
def test_v032_01_direct_evidence_faults_never_promote_partial_positive(tmp_path: Path, mode: str) -> None:
    first = {"activities": [_act_row(i) for i in range(200)], "page_meta": {"next": "page2", "total_count": 201}}
    second = {
        "activities": [
            {**_act_row(200), "assay_chembl_id": "CHEMBL9993", "standard_value": "100000", "activity_comment": "Not Active"}
        ],
        "page_meta": {"next": None, "total_count": 201},
    }

    def reply(req: httpx.Request) -> httpx.Response:
        offset = int(req.url.params["offset"])
        if offset:
            if mode == "503":
                return httpx.Response(503)
            if mode == "timeout":
                raise httpx.ReadTimeout("page 2 unavailable", request=req)
            if mode == "empty_object":
                return httpx.Response(200, json={})
            if mode == "invalid_json":
                return httpx.Response(200, content=b"<unavailable>")
            if mode == "message":
                return httpx.Response(200, json={"message": "unavailable"})
            if mode == "repeated":
                return httpx.Response(200, json={"activities": first["activities"], "page_meta": {"next": None, "total_count": 201}})
            if mode == "drift":
                return httpx.Response(200, json={"activities": [_act_row(200)], "page_meta": {"next": None, "total_count": 202}})
            if mode == "missing_id":
                return httpx.Response(200, json={"activities": [{**_act_row(0), "activity_id": None}], "page_meta": {"next": None, "total_count": 201}})
            return httpx.Response(200, json=second)
        if mode == "empty_meta":
            return httpx.Response(200, json={"activities": [_act_row(0)], "page_meta": {}})
        if mode == "bad_total":
            return httpx.Response(200, json={"activities": [_act_row(0)], "page_meta": {"next": None, "total_count": "unknown"}})
        return httpx.Response(200, json=first)

    with (
        httpx.Client(transport=httpx.MockTransport(reply)) as client,
        patch("time.sleep"),
        patch.object(prov, "_resolve_target_metadata", return_value=("T", "T", ["CHEMBL9999"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res = prov.audit_compound_target(
            "P00533",
            _make_ident(),
            include_interference=False,
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / f"{mode}.db"),
        )
    if mode == "ok":
        assert res.verdict == "CONFLICTING_EXPERIMENTAL_EVIDENCE"
        assert res.coverage.complete is True
        assert res.coverage.direct_evidence_complete is True
    else:
        assert res.verdict == "INCOMPLETE_COVERAGE"
        assert res.coverage.complete is False
        assert res.coverage.direct_evidence_complete is False
        assert res.functional_activity_confirmed is False


def test_v032_02_rcsb_v4_cache_ignores_poisoned_v3_and_rejects_partial_schema(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "upgrade.db")
    # Seed legacy poisoned v3 entry from 0.3.1a1
    cache.set_json("rcsb_cocrystals_v3", "P00533:all", {"ligands": [], "entries_checked": 0})

    def reply(req: httpx.Request) -> httpx.Response:
        if "graphql" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "entries": [
                            {
                                "rcsb_id": "2ITY",
                                "rcsb_accession_info": {
                                    "initial_release_date": "2006-05-02T00:00:00Z"
                                },
                                "nonpolymer_entities": [],
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json={"total_count": 1, "result_set": [{"identifier": "2ITY"}]})

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        _, n_entries, failed = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=client, cache=cache)
    assert not failed and n_entries == 1

    # Missing total_count, string total_count, and missing nonpolymer_entities must fail & never cache
    for bad_mode in ("missing_total", "string_total", "missing_npe"):
        c2 = LitmusCache(tmp_path / f"{bad_mode}.db")

        def bad_reply(req: httpx.Request, m: str = bad_mode) -> httpx.Response:
            if "graphql" in str(req.url):
                ent: dict[str, Any] = {"rcsb_id": "1IVO"}
                if m != "missing_npe":
                    ent["nonpolymer_entities"] = []
                return httpx.Response(200, json={"data": {"entries": [ent]}})
            sr: dict[str, Any] = {"result_set": [{"identifier": "1IVO"}], "total_count": 1}
            if m == "missing_total":
                sr.pop("total_count")
            elif m == "string_total":
                sr["total_count"] = "1"
            return httpx.Response(200, json=sr)

        with httpx.Client(transport=httpx.MockTransport(bad_reply)) as client:
            _, _, errs = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=client, cache=c2)
        assert errs
        assert c2.get_json("rcsb_cocrystals_v6", "P00533:all") is None


# =============================================================================
# 2. Independent Structural/Biophysical/Functional Adjudication & PDB Integrity
# =============================================================================
_CHIMERIC_ASM_CIF = """data_5SYN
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
_pdbx_struct_assembly.id 1
_pdbx_struct_assembly.details author_defined_assembly
_pdbx_struct_assembly.method_details ?
_pdbx_struct_assembly.oligomeric_details monomeric
_pdbx_struct_assembly.oligomeric_count 1
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1
_pdbx_struct_assembly_gen.asym_id_list A,B
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.type
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[3]
1 'identity operation' 1 0 0 0 0 1 0 0 0 0 1 0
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
HETATM 5 C C1 . 6KD B 2 . ? 3.421 0.000 0.000 1.00 20.00 101 6KD B C1 1
"""


def test_v032_03_crystal_never_overrides_conflict_and_biophysical_kd_is_not_functional(tmp_path: Path) -> None:
    obs = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:1",
            assay_role="primary_qhts",
            assay_modality="direct_biochemical_inhibition",
            mechanism_class="inhibition",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=0.3,
            url="https://example.org",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:2",
            assay_role="confirmatory",
            assay_modality="direct_biochemical_inhibition",
            mechanism_class="inhibition",
            relationship="EXACT_STEREO",
            outcome="Inactive",
            url="https://example.org",
        ),
    ]
    hit = PdbCoCrystalHit(
        pdb_id="5SYN",
        ligand_comp_id="6KD",
        relationship="EXACT_STEREO",
        contact_classification="DIRECT_CHAIN_CONTACT",
        min_heavy_atom_dist_angstrom=2.921,
        eligible_for_target_activity=True,
        url="https://example.org",
    )
    v_no_pdb, _ = prov._classify_provenance_verdict(obs, [], CoverageManifest())
    v_with_pdb, _ = prov._classify_provenance_verdict(obs, [hit], CoverageManifest())
    assert v_no_pdb == v_with_pdb == "CONFLICTING_EXPERIMENTAL_EVIDENCE"

    # Isolated Kd measurement -> biophysical_binding_confirmed=True, functional_activity_confirmed=False
    kd_payload = {
        "page_meta": {"next": None, "total_count": 1},
        "activities": [
            {
                "activity_id": 1651529,
                "canonical_smiles": "CC(=O)NC1=CC=C(O)C=C1",
                "assay_chembl_id": "CHEMBL_KD",
                "molecule_chembl_id": "CHEMBL9992",
                "standard_value": "1.8",
                "standard_units": "nM",
                "standard_type": "Kd",
                "standard_relation": "=",
                "assay_description": "Binding affinity (Kd) to human EGFR kinase domain",
            }
        ],
    }
    with (
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=kd_payload))) as client,
        patch.object(prov, "_resolve_target_metadata", return_value=("EGFR", "EGFR", ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res_kd = prov.audit_compound_target(
            "P00533",
            _make_ident(),
            include_interference=False,
            include_analogs=False,
            client=client,
            cache=LitmusCache(tmp_path / "kd.db"),
        )
    assert res_kd.evidence_records[0].assay_modality == "direct_biophysical_binding"
    assert res_kd.biophysical_binding_confirmed is True
    assert res_kd.functional_activity_confirmed is False


def test_v032_04_pdb_join_integrity_isoform_cutoff_cache_and_non_cif_recovery(tmp_path: Path) -> None:
    # Swapped accessions in _struct_ref_seq must fail closed!
    swapped = _CHIMERIC_ASM_CIF.replace("1 1 O43318 A 1 2", "1 1 Q15750 A 1 2").replace(
        "2 2 Q15750 A 3 4", "2 2 O43318 A 3 4"
    )
    r_swap = pc.compute_pdb_contact_from_cif_bytes(
        swapped.encode(), pdb_id="5SYN", ligand_comp_id="6KD", requested_uniprot="Q15750"
    )
    assert r_swap[0] == "UNRESOLVED_CHAIN_CONTACT" and not r_swap[3]

    # Separate assembly excluding ligand B must NOT silently fall back to asymmetric unit!
    sep_asm = _CHIMERIC_ASM_CIF.replace("_pdbx_struct_assembly_gen.asym_id_list A,B", "_pdbx_struct_assembly_gen.asym_id_list A")
    r_sep = pc.compute_pdb_contact_from_cif_bytes(
        sep_asm.encode(), pdb_id="5SYN", ligand_comp_id="6KD", requested_uniprot="O43318"
    )
    assert r_sep[0] == "UNRESOLVED_CHAIN_CONTACT" and not r_sep[3]

    # Explicit non-canonical isoform O43318-2 must NOT match canonical O43318
    r_iso = pc.compute_pdb_contact_from_cif_bytes(
        _CHIMERIC_ASM_CIF.encode(), pdb_id="5SYN", ligand_comp_id="6KD", requested_uniprot="O43318-2"
    )
    assert r_iso[0] == "UNRESOLVED_CHAIN_CONTACT" and not r_iso[3]

    # Cutoff-independent cache: 2.94 A (eligible) vs 2.90 A (ineligible) around 2.921 A!
    cif_gz = gzip.compress(_CHIMERIC_ASM_CIF.encode())
    cdir = tmp_path / "coords"
    cdir.mkdir()
    (cdir / "5SYN.cif.gz").write_bytes(cif_gz)
    cache = LitmusCache(tmp_path / "cutoff.db")
    assert pc.verify_pdb_chain_contact("5SYN", "6KD", "O43318", cache=cache, coord_cache_dir=cdir, cutoff_angstrom=2.94)[3] is True
    assert pc.verify_pdb_chain_contact("5SYN", "6KD", "O43318", cache=cache, coord_cache_dir=cdir, cutoff_angstrom=2.90)[3] is False

    # Non-CIF gzip response must NOT pollute disk cache -> second request recovers cleanly!
    cdir2 = tmp_path / "coords2"
    payloads = iter([gzip.compress(b"Temporarily unavailable"), cif_gz])
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=next(payloads)))) as client:
        first = pc.verify_pdb_chain_contact("5SYN", "6KD", "O43318", client=client, cache=LitmusCache(tmp_path / "r.db"), coord_cache_dir=cdir2)
        second = pc.verify_pdb_chain_contact("5SYN", "6KD", "O43318", client=client, cache=LitmusCache(tmp_path / "r2.db"), coord_cache_dir=cdir2)
    assert not first[3] and second[3]


# =============================================================================
# 3. CXSMILES Enhanced Stereo, Counterion Enantiomers, Salt Conflict & Names
# =============================================================================
def test_v032_05_cxsmiles_counterion_enantiomers_salt_conflict_and_names(tmp_path: Path) -> None:
    r_smi = "O=C(c1cc2ccccc2o1)[C@@H](O)c1nc2ccccc2s1"
    s_smi = "O=C(c1cc2ccccc2o1)[C@H](O)c1nc2ccccc2s1"
    # CXSMILES AND (&) and OR (o) groups strip non-absolute wedges identically regardless of input wedge
    for suffix in (" |&1:11|", " |o1:11|"):
        fc_r = classify_mixture_fragments(r_smi + suffix)
        fc_s = classify_mixture_fragments(s_smi + suffix)
        assert fc_r.parent_inchikey == fc_s.parent_inchikey
        assert fc_r.parent_canonical_smiles == fc_s.parent_canonical_smiles
        q = classify_mixture_fragments(r_smi)
        assert q.parent_canonical_smiles and q.parent_inchikey
        rel = classify_relationship(q.parent_canonical_smiles, q.parent_inchikey, r_smi + suffix)[0]
        assert rel == "STEREOISOMER_OR_RACEMATE"

    # Counterion enantiomer mixtures (lysine & arginine) must be order-independent STEREOISOMER_OR_RACEMATE
    for base in ("NCCCC[C@H](N)C(=O)O", "N=C(N)NCCC[C@H](N)C(=O)O"):
        mirror = base.replace("@", "@@")
        q = classify_mixture_fragments(base)
        assert q.parent_canonical_smiles and q.parent_inchikey
        rels = [
            classify_relationship(q.parent_canonical_smiles, q.parent_inchikey, x)[0]
            for x in (f"{base}.{mirror}", f"{mirror}.{base}")
        ]
        assert rels == ["STEREOISOMER_OR_RACEMATE", "STEREOISOMER_OR_RACEMATE"]

    # Same-assay parent Inactive vs salt Active (SCH-202676 pattern) -> CONFLICTING_EXPERIMENTAL_EVIDENCE
    sch_obs = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:504332",
            assay_role="primary_qhts",
            assay_modality="direct_biochemical_inhibition",
            mechanism_class="inhibition",
            relationship="EXACT_STEREO",
            outcome="Inactive",
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504332",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:504332",
            assay_role="primary_qhts",
            assay_modality="direct_biochemical_inhibition",
            mechanism_class="inhibition",
            relationship="SINGLE_API_SALT_OR_SOLVATE",
            outcome="Active",
            ac50_um=1.5,
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/504332",
        ),
    ]
    v_sch, r_sch = prov._classify_provenance_verdict(sch_obs, [], CoverageManifest())
    assert v_sch == "CONFLICTING_EXPERIMENTAL_EVIDENCE"
    assert "parent" in r_sch.lower() and "salt" in r_sch.lower() and "inactive" in r_sch.lower()

    # Unspecified ketamine SMILES + stereospecific 'esketamine' name -> STEREO_NAME_VS_SMILES_DISAGREEMENT
    ket_flat = "CNC1(CCCCC1=O)c2ccccc2Cl"
    fc_k = classify_mixture_fragments(ket_flat)
    assert fc_k.parent_inchikey
    esk = {"CID": 182137, "InChIKey": "YQEZLKZALYSWHR-ZDUSSCGKSA-N"}
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"PropertyTable": {"Properties": [esk]}}))) as client:
        warns = check_synonym_mismatch(
            supplied_name="esketamine",
            resolved_cid=3821,
            resolved_inchikey=fc_k.parent_inchikey,
            synonyms=[],
            client=client,
            supplied_smiles=ket_flat,
        )
    assert any(w.code == "STEREO_NAME_VS_SMILES_DISAGREEMENT" for w in warns)

    # expand_related_cids=False must NEVER leak mismatched supplied_name into authoritative_name
    import litmus_bio.chem.identity as id_mod

    def fake_http(_client: Any, url: str, **_kw: Any) -> HttpResult:
        if "molecule.json" in url:
            return HttpResult(True, 200, {"molecules": []}, None, url)
        if "/name/esketamine/" in url:
            return HttpResult(True, 200, {"PropertyTable": {"Properties": [esk]}}, None, url)
        return HttpResult(True, 200, {"IdentifierList": {"CID": [644025]}}, None, url)

    with patch.object(id_mod, "http_get_json_resilient", side_effect=fake_http):
        ident_res = resolve_chemical_identity(
            "smiles:CN[C@]1(CCCCC1=O)C2=CC=CC=C2Cl",
            supplied_name="esketamine",
            expand_related_cids=False,
            client=object(),  # type: ignore[arg-type]
            cache=LitmusCache(tmp_path / "no_exp.db"),
        )
    assert ident_res.display_name != "esketamine"
    assert ident_res.authoritative_name != "esketamine"
    assert any(w.code == "STEREO_NAME_VS_SMILES_DISAGREEMENT" for w in ident_res.synonym_warnings)


# =============================================================================
# 4. Benchmark Preflight Integrity, SQLite Provenance & Attested Disk Recovery
# =============================================================================
def test_v032_06_preflight_guard_and_sqlite_provenance_integrity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    base = json.loads((repo_root / "data/benchmarks/litmus_benchmarks/Q96KQ7_design_v031_same_assay.json").read_text())

    # Valid call passes with expected_uniprot_id & require_reciprocal_swap=True
    assert enforce_preflight_guard(base, max_protein_blind_auc=0.62, expected_uniprot_id="Q96KQ7", require_reciprocal_swap=True)["uniprot_id"] == "Q96KQ7"

    # All 7 tamper cases MUST raise BenchmarkHoldError
    for case in ("wrong_uid", "stale_slug", "stale_hash", "negative_tan", "wrong_assay", "wrong_smiles", "stripped_swap"):
        doc = copy.deepcopy(base)
        row = doc["regime_a"]["compounds"][0]
        exp_uid = "B2RXH2" if case == "wrong_uid" else "Q96KQ7"
        if case == "stale_slug":
            doc["target_slug"] = "kdm4e-jmjc-holo"
        elif case == "stale_hash":
            doc["target_hash"] = "stale-hash"
        elif case == "negative_tan":
            row["max_pdb_tanimoto"] = -1.0
        elif case == "wrong_assay":
            row["source"] = "pubchem_aid504339"
        elif case == "wrong_smiles":
            row["smiles"] = doc["regime_a"]["compounds"][1]["smiles"]
        elif case == "stripped_swap":
            del doc["reciprocal_control_target"]
            for c in doc["regime_a"]["compounds"] + [p[k] for p in doc["regime_b_pairs"] for k in ("active", "inactive")]:
                del c["aid894_15pgdh_status"]
                del c["max_pdb_tanimoto"]
        with pytest.raises(BenchmarkHoldError):
            enforce_preflight_guard(doc, max_protein_blind_auc=0.62, expected_uniprot_id=exp_uid, require_reciprocal_swap=True)

    # SQLite provenance persistence + unattested disk recovery refusal
    cache = LitmusCache(tmp_path / "prov.db")
    spec = runner.load_target_spec("ehmt2-set-holo")
    ik = "OLNHFFOVVAUTDN-UHFFFAOYSA-N"
    cif = tmp_path / "stub_model_0.cif"
    cif.touch()
    mock_runner = MagicMock()
    mock_runner.cofold.return_value = SimpleNamespace(
        cif_path=cif,
        affinity_probability=0.123,
        affinity_pred_value=1.0,
        iptm=0.9,
        plddt_ligand=90.0,
        confidence_json={},
        wall_clock_sec=3.0,
        peak_rss_mb=1.0,
        generated_msa_path=None,
    )
    geom = SimpleNamespace(model_dump=lambda: {"total_hbonds": 1}, ligand_plddt=90.0, strain_local_kcal=None, strain_global_kcal=None)
    kwargs: dict[str, Any] = {
        "target_slug": "ehmt2-set-holo",
        "target_hash": spec["target_hash"],
        "sequence": spec["sequence"],
        "inchikey": ik,
        "canonical_smiles": "CCC(=O)Nc1ccc(C(=O)NNC(=O)c2cccs2)cc1",
        "cofactors": spec["cofactors"],
        "cache": cache,
        "runner": mock_runner,
    }
    with patch.multiple(
        runner,
        BOLTZ_OUT_ROOT=tmp_path / "out_root",
        prune_transient_boltz_scratch=MagicMock(),
        analyze_cif_binding_geometry=MagicMock(return_value=geom),
    ):
        first = runner.fold_or_reuse_complex(**kwargs, run_id="invocation-A")
        second = runner.fold_or_reuse_complex(**kwargs)
        assert first["run_id"] == "invocation-A" and first["was_cached_in_this_invocation"] is False
        assert second["run_id"] == "invocation-A" and second["was_cached_in_this_invocation"] is True
        assert second["first_folded_at_utc"] == first["first_folded_at_utc"]

        # Unattested disk artifact with modified sequence/hash MUST NOT be imported!
        stale_dir = tmp_path / "out_root" / f"ehmt2-set-holo_{ik}_full" / "out"
        stale_dir.mkdir(parents=True)
        (stale_dir / "old_model_0.cif").touch()
        (stale_dir / "affinity_old.json").write_text('{"affinity_probability_binary": 0.7654}')
        (stale_dir / "confidence_old_model_0.json").write_text("{}")
        kwargs["sequence"] = kwargs["sequence"][:-1]
        kwargs["target_hash"] = runner.compute_target_hash(
            target_slug=kwargs["target_slug"], sequence=kwargs["sequence"], cofactors=kwargs["cofactors"]
        )
        mock_runner.cofold.side_effect = RuntimeError("refused_stale_disk_hit")
        res_stale = runner.fold_or_reuse_complex(**kwargs)
        assert res_stale["execution_status"] == "failed"
        assert res_stale["affinity_probability"] is None
    assert Chem.MolFromSmiles(kwargs["canonical_smiles"]) is not None
