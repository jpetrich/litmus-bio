"""Comprehensive hardening regression tests for external score import, swap workflow, runner cache, geometry, tabular IO, and CLI."""

from __future__ import annotations

import csv
import functools
import json
import os
import sqlite3
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

import litmus_bio.benchmark.runner as runner_mod
import litmus_bio.benchmark.swap_workflow as swap_mod
import litmus_bio.cli as cli_mod
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    FailedQueryRecord,
    ProvenanceAuditResult,
)
from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.benchmark.backends.boltz2 import Boltz2Backend, LocalBoltzMPSRunner
from litmus_bio.benchmark.backends.external import (
    ExternalImportBackend,
    validate_single_compound_smiles,
)
from litmus_bio.benchmark.geometry import (
    analyze_cif_binding_geometry,
    normalize_active_site_resnums,
)
from litmus_bio.benchmark.runner import (
    _parse_xyz_triple,
    _recover_disk_boltz_output,
    compare_cached_models,
    compute_target_hash,
    default_msa_path,
    fold_or_reuse_complex,
    run_swap_manifest_with_backend,
)
from litmus_bio.benchmark.swap_workflow import (
    _max_pre_cutoff_pdb_tanimoto,
    build_swap_manifest,
    compute_manifest_sha256,
    evaluate_paired_swap,
    resolve_target_for_swap,
    verify_manifest_signature,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene, standardize_single_api_parent
from litmus_bio.chem.identity import ChemicalIdentity
from litmus_bio.chem.io import read_tabular_records

_CLI = CliRunner()

# Diverse single-API test molecules with distinct parents and realistic physicochemical ranges.
_PANEL_SMILES: list[tuple[str, int]] = [
    ("Cc1ccc(NC(=O)c2ccccc2)cc1", 1),
    ("COc1ccc(NC(=O)c2ccncc2)cc1", 1),
    ("CC(=O)Nc1ccc(Cl)cc1", 1),
    ("O=C(Nc1cccc(F)c1)c1ccccc1", 1),
    ("Cc1cc(C)nc(Nc2ccccc2)n1", 1),
    ("CCc1ccc(S(=O)(=O)N)cc1", 0),
    ("COc1cccc(C(=O)O)c1", 0),
    ("O=C(O)c1ccc(Br)cc1", 0),
    ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 0),
    ("O=C(O)CCc1ccccc1", 0),
]

_DECOY_SMILES: list[str] = [
    "CCCCOc1ccccc1",
    "CC(C)c1ccc(O)cc1",
    "Cc1ccc(O)c(C)c1",
    "O=C(O)c1ccncc1",
    "CC(=O)c1ccc(C)cc1",
    "COc1ccc(C=O)cc1",
]


def _ik(smiles: str) -> str:
    _, _, parent_ik, _ = standardize_single_api_parent(smiles)
    return parent_ik.upper()


def _base_candidates() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1):
        rows.append({"id": f"CMPD_{idx:03d}", "smiles": smi, "label": lbl})
    return rows


def _make_approved_manifest(
    *,
    candidates: list[dict[str, Any]] | None = None,
    intended_uniprot: str = "Q96KQ7",
    control_uniprot: str = "P15428",
) -> dict[str, Any]:
    rows = candidates if candidates is not None else _base_candidates()
    manifest = build_swap_manifest(
        rows,
        intended_uniprot=intended_uniprot,
        control_uniprot=control_uniprot,
        max_protein_blind_auc=1.0,
        prop_null_tol=0.5,
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        n_boot=20,
    )
    assert manifest["status"] == "APPROVED_FOR_FOLDING", manifest["hold_reasons"]
    return manifest


def _make_pose_cif(
    path: Path,
    *,
    prot_occ: float = 1.0,
    cofactor_occ: float | None = None,
    ligand_chain: str | None = None,
) -> None:
    """Write a minimal valid mmCIF complex where MET1 O forms an H-bond with ethanol ligand OH."""
    lines = [
        "data_pose_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
        # Protein MET 1 (backbone N, CA, C, O; N-CA-C-O geometry with O near ligand O)
        f"ATOM 1 N N . MET A 1 1 ? 0.000 0.000 0.000 {prot_occ:.2f} 90.00 1 MET A N 1",
        f"ATOM 2 C CA . MET A 1 1 ? 1.458 0.000 0.000 {prot_occ:.2f} 90.00 1 MET A CA 1",
        f"ATOM 3 C C . MET A 1 1 ? 2.009 1.420 0.000 {prot_occ:.2f} 90.00 1 MET A C 1",
        f"ATOM 4 O O . MET A 1 1 ? 1.251 2.390 0.000 {prot_occ:.2f} 90.00 1 MET A O 1",
        # Distant protein ALA 2 (far from ligand)
        f"ATOM 5 N N . ALA A 1 2 ? 20.000 20.000 20.000 {prot_occ:.2f} 90.00 2 ALA A N 1",
        f"ATOM 6 C CA . ALA A 1 2 ? 21.458 20.000 20.000 {prot_occ:.2f} 90.00 2 ALA A CA 1",
        f"ATOM 7 C C . ALA A 1 2 ? 22.009 21.420 20.000 {prot_occ:.2f} 90.00 2 ALA A C 1",
        f"ATOM 8 O O . ALA A 1 2 ? 21.251 22.390 20.000 {prot_occ:.2f} 90.00 2 ALA A O 1",
    ]
    atom_id = 9
    lig_chain = ligand_chain or "B"
    if cofactor_occ is not None:
        lines.append(
            f"HETATM {atom_id} C C1 . NAD B 2 . ? 5.000 5.000 0.000 {cofactor_occ:.2f} 85.00 1 NAD B C1 1"
        )
        atom_id += 1
        lig_chain = ligand_chain or "C"
    # Ligand ethanol (C-C-O) placed so ligand O is ~2.8 A from MET1 N (protein donor -> ligand acceptor)
    # MET1 N=(0,0,0), CA=(1.458,0,0). Place ligand O at (-1.5, 2.3, 0): d(N,O)=2.746, angle(CA-N-O)=123.1 deg >= 100!
    lines.extend(
        [
            f"HETATM {atom_id} O O1 . LIG {lig_chain} 3 . ? -1.500 2.300 0.000 1.00 92.00 1 LIG {lig_chain} O1 1",
            f"HETATM {atom_id + 1} C C1 . LIG {lig_chain} 3 . ? -2.930 2.300 0.000 1.00 92.00 1 LIG {lig_chain} C1 1",
            f"HETATM {atom_id + 2} C C2 . LIG {lig_chain} 3 . ? -3.450 3.730 0.000 1.00 92.00 1 LIG {lig_chain} C2 1",
            "#",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_pose_pdb(path: Path, *, prot_occ: float = 1.0) -> None:
    """Write a minimal valid PDB complex where MET1 N donates an H-bond to ethanol ligand O1."""
    lines = [
        f"ATOM      1  N   MET A   1       0.000   0.000   0.000  {prot_occ:4.2f} 90.00           N",
        f"ATOM      2  CA  MET A   1       1.458   0.000   0.000  {prot_occ:4.2f} 90.00           C",
        f"ATOM      3  C   MET A   1       2.009   1.420   0.000  {prot_occ:4.2f} 90.00           C",
        f"ATOM      4  O   MET A   1       1.251   2.390   0.000  {prot_occ:4.2f} 90.00           O",
        f"ATOM      5  N   ALA A   2      20.000  20.000  20.000  {prot_occ:4.2f} 90.00           N",
        f"ATOM      6  CA  ALA A   2      21.458  20.000  20.000  {prot_occ:4.2f} 90.00           C",
        f"ATOM      7  C   ALA A   2      22.009  21.420  20.000  {prot_occ:4.2f} 90.00           C",
        f"ATOM      8  O   ALA A   2      21.251  22.390  20.000  {prot_occ:4.2f} 90.00           O",
        "TER",
        "HETATM    9  O1  LIG B   1      -1.500   2.300   0.000  1.00 92.00           O",
        "HETATM   10  C1  LIG B   1      -2.930   2.300   0.000  1.00 92.00           C",
        "HETATM   11  C2  LIG B   1      -3.450   3.730   0.000  1.00 92.00           C",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1-5: ExternalImportBackend hardening (target alias disambiguation, IDs, .smi)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "target_conflict_scores",
        "target_identical_scores",
        "target_case_whitespace",
        "target_uid_vs_hash",
        "target_slug_aliases",
        "target_plus_uniprot_alias",
        "target_slug_plus_uniprot_alias",
        "dup_hash_distinct_slugs",
    ],
)
def test_external_rejects_target_alias_collisions_across_columns_and_case(
    tmp_path: Path, case: str
) -> None:
    smi = "CCO"
    ik = _ik(smi)
    req_slug = "ehmt2-set-holo"
    req_uid = "Q96KQ7"
    req_hash = "a" * 64
    csv_path = tmp_path / f"{case}.csv"

    if case == "target_conflict_scores":
        csv_path.write_text(
            f"target,inchikey,score\n{req_uid},{ik},0.10\n{req_slug},{ik},0.95\n",
            encoding="utf-8",
        )
    elif case == "target_identical_scores":
        csv_path.write_text(
            f"target,inchikey,score\n{req_uid},{ik},0.80\n{req_slug},{ik},0.80\n",
            encoding="utf-8",
        )
    elif case == "target_case_whitespace":
        csv_path.write_text(
            f"target,inchikey,score\n  {req_uid.lower()}  ,{ik},0.15\n{req_slug.upper()},{ik},0.85\n",
            encoding="utf-8",
        )
    elif case == "target_uid_vs_hash":
        csv_path.write_text(
            f"target,inchikey,score\n{req_uid},{ik},0.20\n{req_hash},{ik},0.90\n",
            encoding="utf-8",
        )
    elif case == "target_slug_aliases":
        csv_path.write_text(
            f"target_slug,inchikey,score\n{req_slug},{ik},0.90\n{req_uid},{ik},0.10\n",
            encoding="utf-8",
        )
    elif case == "target_plus_uniprot_alias":
        csv_path.write_text(
            f"target,uniprot_id,inchikey,score\n{req_slug},{req_uid},{ik},0.90\n{req_uid},{req_uid},{ik},0.10\n",
            encoding="utf-8",
        )
    elif case == "target_slug_plus_uniprot_alias":
        csv_path.write_text(
            f"target_slug,uniprot_id,inchikey,score\n{req_slug},{req_uid},{ik},0.90\n{req_uid},{req_uid},{ik},0.10\n",
            encoding="utf-8",
        )
    elif case == "dup_hash_distinct_slugs":
        csv_path.write_text(
            f"target_slug,target_hash,inchikey,score\n{req_slug},{req_hash},{ik},0.90\nalt-slug,{req_hash},{ik},0.10\n",
            encoding="utf-8",
        )

    req = PredictionRequest(
        target_slug=req_slug,
        target_hash=req_hash,
        protein_sequence="M" * 20,
        inchikey=ik,
        ligand_smiles=smi,
        output_dir=tmp_path,
        extra_params={"uniprot_id": req_uid},
    )
    if case == "dup_hash_distinct_slugs":
        with pytest.raises(ValueError, match="duplicate"):
            ExternalImportBackend(scores_path=csv_path, model_version="ext-v1")
    else:
        backend = ExternalImportBackend(scores_path=csv_path, model_version="ext-v1")
        with pytest.raises(ValueError, match="(?i)ambiguous|duplicate|conflict"):
            backend.predict(req)

    # Positive control: distinct apo and holo constructs sharing UniProt ID must both resolve cleanly.
    apo_hash = "1" * 64
    holo_hash = "2" * 64
    multi_state_csv = tmp_path / "apo_holo.csv"
    multi_state_csv.write_text(
        "target_slug,uniprot_id,target_hash,inchikey,score\n"
        f"15-pgdh-apo,P15428,{apo_hash},{ik},0.35\n"
        f"15-pgdh-holo,P15428,{holo_hash},{ik},0.88\n",
        encoding="utf-8",
    )
    ms_backend = ExternalImportBackend(scores_path=multi_state_csv, model_version="ext-v1")
    res_apo = ms_backend.predict(
        PredictionRequest(
            target_slug="15-pgdh-apo",
            target_hash=apo_hash,
            protein_sequence="M" * 20,
            inchikey=ik,
            ligand_smiles=smi,
            output_dir=tmp_path,
            extra_params={"uniprot_id": "P15428"},
        )
    )
    res_holo = ms_backend.predict(
        PredictionRequest(
            target_slug="15-pgdh-holo",
            target_hash=holo_hash,
            protein_sequence="M" * 20,
            inchikey=ik,
            ligand_smiles=smi,
            output_dir=tmp_path,
            extra_params={"uniprot_id": "P15428"},
        )
    )
    assert res_apo.primary_score == pytest.approx(0.35)
    assert res_holo.primary_score == pytest.approx(0.88)


def test_external_rejects_single_row_cross_column_target_contradictions(tmp_path: Path) -> None:
    smi = "CCO"
    ik = _ik(smi)
    req_hash = "b" * 64
    req = PredictionRequest(
        target_slug="ehmt2-set-holo",
        target_hash=req_hash,
        protein_sequence="M" * 20,
        inchikey=ik,
        ligand_smiles=smi,
        output_dir=tmp_path,
        extra_params={"uniprot_id": "Q96KQ7"},
    )

    # Single row with target_slug matching but target contradicting.
    p1 = tmp_path / "c1.csv"
    p1.write_text(
        f"target_slug,target,inchikey,score\nehmt2-set-holo,P15428,{ik},0.80\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees"):
        ExternalImportBackend(scores_path=p1, model_version="ext-v1").predict(req)

    # Single row with target_slug matching but uniprot_id contradicting.
    p2 = tmp_path / "c2.csv"
    p2.write_text(
        f"target_slug,uniprot_id,inchikey,score\nehmt2-set-holo,P15428,{ik},0.80\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees"):
        ExternalImportBackend(scores_path=p2, model_version="ext-v1").predict(req)

    # Clean row plus partial-conflict row targeting the same slug with wrong uniprot_id.
    p3 = tmp_path / "c3.csv"
    p3.write_text(
        f"target,uniprot_id,inchikey,score\n"
        f"ehmt2-set-holo,Q96KQ7,{ik},0.90\n"
        f"ehmt2-set-holo,P15428,{ik},0.10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="(?i)conflict|disagrees"):
        ExternalImportBackend(scores_path=p3, model_version="ext-v1").predict(req)

    # Positive control: generic target column holding exact target_hash matches cleanly.
    p4 = tmp_path / "c4.csv"
    p4.write_text(
        f"target,inchikey,score\n{req_hash},{ik},0.73\n",
        encoding="utf-8",
    )
    res = ExternalImportBackend(scores_path=p4, model_version="ext-v1").predict(req)
    assert res.primary_score == pytest.approx(0.73)


def test_external_rejects_cross_compound_typed_id_collisions_but_allows_multi_target_same_parent(
    tmp_path: Path,
) -> None:
    for col, val in (("id", "C1"), ("pubchem_cid", "12345"), ("sample_id", "S1")):
        p = tmp_path / f"dup_{col}.csv"
        p.write_text(
            f"{col},smiles,score\n{val},CCO,0.8\n{val},CCN,0.2\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Ambiguous duplicate external identifier"):
            ExternalImportBackend(scores_path=p, model_version="ext-v1")

    # Opposite enantiomers sharing a strict typed ID must fail closed.
    p_enant = tmp_path / "enant.csv"
    p_enant.write_text(
        "id,smiles,score\n"
        "E1,C[C@H](O)C(=O)O,0.9\n"
        "E1,C[C@@H](O)C(=O)O,0.1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous duplicate external identifier"):
        ExternalImportBackend(scores_path=p_enant, model_version="ext-v1")

    # Positive control: same parent (free base + salt) sharing id across two target arms is valid.
    p_multi = tmp_path / "multi_target.csv"
    p_multi.write_text(
        "id,target_slug,smiles,score\n"
        "C1,ehmt2-set-holo,CCO,0.91\n"
        "C1,15-pgdh-holo,CCO.Cl,0.12\n",
        encoding="utf-8",
    )
    ext = ExternalImportBackend(scores_path=p_multi, model_version="ext-v1")
    r_int = ext.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h1",
            protein_sequence="M" * 20,
            inchikey=_ik("CCO"),
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"uniprot_id": "Q96KQ7", "candidate_id": "C1"},
        )
    )
    r_ctrl = ext.predict(
        PredictionRequest(
            target_slug="15-pgdh-holo",
            target_hash="h2",
            protein_sequence="M" * 20,
            inchikey=_ik("CCO"),
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"uniprot_id": "P15428", "candidate_id": "C1"},
        )
    )
    assert r_int.primary_score == pytest.approx(0.91)
    assert r_ctrl.primary_score == pytest.approx(0.12)

    # Positive control: SDF with distinct structures sharing generic _Name="ligand" loads cleanly.
    sdf_path = tmp_path / "generic_names.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    for smi, score in (("CCO", "0.75"), ("CCN", "0.35")):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        AllChem.Compute2DCoords(mol)
        mol.SetProp("_Name", "ligand")
        mol.SetProp("score", score)
        writer.write(mol)
    writer.close()
    sdf_ext = ExternalImportBackend(scores_path=sdf_path, model_version="ext-sdf")
    assert sdf_ext.is_available()


def test_external_reconciles_unmatched_strict_identifiers_and_paired_predictions_preserve_id_col(
    tmp_path: Path,
) -> None:
    cands = [
        {
            "id": f"7274{idx:02d}",
            "sample_id": f"S7274{idx:02d}",
            "smiles": smi,
            "label": lbl,
            "_primary_id_col": "sample_id",
        }
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1)
    ]
    manifest = _make_approved_manifest(candidates=cands)
    assert manifest["candidates"][0]["id"] == "S727401"
    assert manifest["candidates"][0]["identifiers"] == {"id": "727401", "sample_id": "S727401"}

    # Structure-only external CSV (no ID columns) must preserve both typed columns without clobbering id.
    struct_csv = tmp_path / "struct_only.csv"
    lines = ["target,inchikey,score"]
    for cand in manifest["candidates"]:
        si = 0.90 if cand["label"] == 1 else 0.15
        sc = 0.20 if cand["label"] == 1 else 0.25
        lines.append(f"Q96KQ7,{cand['inchikey']},{si}")
        lines.append(f"P15428,{cand['inchikey']},{sc}")
    struct_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ext = ExternalImportBackend(scores_path=struct_csv, model_version="ext-struct")
    paired = ext.build_paired_swap_predictions(manifest)
    assert paired[0]["id"] == "727401"
    assert paired[0]["sample_id"] == "S727401"
    scored = evaluate_paired_swap(manifest, paired, n_boot=20, n_perm=20)
    assert scored["counts"]["n_matched"] == len(_PANEL_SMILES)

    # External CSV supplying matching id="727401" passes both build_paired_swap_predictions and runner.
    with_id_csv = tmp_path / "with_id.csv"
    id_lines = ["id,target,inchikey,score"]
    for cand in manifest["candidates"]:
        orig_id = cand["identifiers"]["id"]
        si = 0.90 if cand["label"] == 1 else 0.15
        sc = 0.20 if cand["label"] == 1 else 0.25
        id_lines.append(f"{orig_id},Q96KQ7,{cand['inchikey']},{si}")
        id_lines.append(f"{orig_id},P15428,{cand['inchikey']},{sc}")
    with_id_csv.write_text("\n".join(id_lines) + "\n", encoding="utf-8")
    ext_id = ExternalImportBackend(scores_path=with_id_csv, model_version="ext-id")
    paired_id = ext_id.build_paired_swap_predictions(manifest)
    assert paired_id[0]["id"] == "727401"
    assert paired_id[0]["sample_id"] == "S727401"

    # External CSV putting sample_id into the id column contradicts manifest identifiers["id"].
    wrong_ns_csv = tmp_path / "wrong_ns.csv"
    wrong_lines = ["id,target,inchikey,score"]
    for cand in manifest["candidates"]:
        wrong_lines.append(f"{cand['id']},Q96KQ7,{cand['inchikey']},0.8")
        wrong_lines.append(f"{cand['id']},P15428,{cand['inchikey']},0.2")
    wrong_ns_csv.write_text("\n".join(wrong_lines) + "\n", encoding="utf-8")
    ext_wrong = ExternalImportBackend(scores_path=wrong_ns_csv, model_version="ext-wrong")
    with pytest.raises(ValueError, match="contradicts candidate identifier 'id'"):
        ext_wrong.build_paired_swap_predictions(manifest)

    # External CSV carrying only an unmatched strict compound_id column must raise ValueError.
    unmatched_csv = tmp_path / "unmatched_strict.csv"
    unmatched_csv.write_text(
        f"compound_id,target,inchikey,score\n"
        f"WRONG_999,Q96KQ7,{manifest['candidates'][0]['inchikey']},0.85\n",
        encoding="utf-8",
    )
    ext_unmatched = ExternalImportBackend(scores_path=unmatched_csv, model_version="ext-unm")
    with pytest.raises(ValueError, match="contradicts candidate"):
        ext_unmatched.predict(
            PredictionRequest(
                target_slug=manifest["intended_target"]["target_slug"],
                target_hash=manifest["intended_target"]["target_hash"],
                protein_sequence="",
                inchikey=manifest["candidates"][0]["inchikey"],
                ligand_smiles=manifest["candidates"][0]["smiles"],
                output_dir=tmp_path,
                extra_params={
                    "uniprot_id": "Q96KQ7",
                    "candidate_id": manifest["candidates"][0]["id"],
                    "candidate_identifiers": manifest["candidates"][0]["identifiers"],
                },
            )
        )

    # Legacy manifest candidate lacking "identifiers" falls back to emitting "id": cid cleanly.
    legacy_manifest = json.loads(json.dumps(manifest))
    for cand in legacy_manifest["candidates"]:
        cand.pop("identifiers", None)
    legacy_manifest["manifest_sha256"] = compute_manifest_sha256(legacy_manifest)
    paired_legacy = ext.build_paired_swap_predictions(legacy_manifest)
    assert paired_legacy[0]["id"] == "S727401"
    scored_legacy = evaluate_paired_swap(legacy_manifest, paired_legacy, n_boot=20, n_perm=20)
    assert scored_legacy["counts"]["n_matched"] == len(_PANEL_SMILES)


def test_external_smi_header_order_cxsmiles_and_malformed_row_widths(tmp_path: Path) -> None:
    # Swapped column order in space-delimited headered .smi.
    swapped = tmp_path / "swapped.smi"
    swapped.write_text("smiles score id\nCCO 0.77 mol_a\nCCN 0.22 mol_b\n", encoding="utf-8")
    ext_sw = ExternalImportBackend(scores_path=swapped, model_version="smi-swapped")
    res_sw = ext_sw.predict(
        PredictionRequest(
            target_slug="t1",
            target_hash="h1",
            protein_sequence="M" * 10,
            inchikey=_ik("CCO"),
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"candidate_id": "mol_a"},
        )
    )
    assert res_sw.primary_score == pytest.approx(0.77)

    # Space-delimited 4-column headered .smi with CXSMILES containing internal whitespace.
    cx_smi = tmp_path / "cx_4col.smi"
    cx_smi.write_text(
        "id smiles target_slug glide_sp\n"
        "m1 C[C@H](O)c1ccccc1 |a:1, r| ehmt2-set-holo -9.4\n",
        encoding="utf-8",
    )
    ext_cx = ExternalImportBackend(
        scores_path=cx_smi,
        model_version="glide-sp",
        primary_score_col="glide_sp",
        score_direction="lower_is_better",
    )
    res_cx = ext_cx.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h1",
            protein_sequence="M" * 10,
            inchikey=_ik("C[C@H](O)c1ccccc1"),
            ligand_smiles="C[C@H](O)c1ccccc1",
            output_dir=tmp_path,
            extra_params={"candidate_id": "m1"},
        )
    )
    assert res_cx.primary_score == pytest.approx(-9.4)

    # Headerless .smi where molecule ID is literally "score" must be parsed as data, not header.
    lit_score = tmp_path / "lit_score.smi"
    lit_score.write_text("CCO score 0.85\n", encoding="utf-8")
    ext_lit = ExternalImportBackend(scores_path=lit_score, model_version="smi-lit")
    res_lit = ext_lit.predict(
        PredictionRequest(
            target_slug="t1",
            target_hash="h1",
            protein_sequence="M" * 10,
            inchikey=_ik("CCO"),
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"candidate_id": "score"},
        )
    )
    assert res_lit.primary_score == pytest.approx(0.85)

    # Malformed widths & blank headers in tab/space/headerless .smi must raise ValueError.
    bad_cases = [
        ("tab_extra.smi", "smiles\tid\tscore\nCCO\tm1\t0.8\textra\n"),
        ("tab_short.smi", "smiles\tid\tscore\nCCO\tm1\n"),
        ("tab_blank_hdr.smi", "smiles\t\tscore\nCCO\tx\t0.8\n"),
        ("space_extra.smi", "smiles id score\nCCO m1 0.8 extra\n"),
        ("space_short.smi", "smiles id score\nCCO m1\n"),
        ("headerless_4col.smi", "CCO m1 0.85 EXTRA\n"),
    ]
    for fname, content in bad_cases:
        p = tmp_path / fname
        p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            ExternalImportBackend(scores_path=p, model_version="smi-bad")


# ---------------------------------------------------------------------------
# 6-8: Tabular IO width/header checks & CLI swap-plan / triage / audit
# ---------------------------------------------------------------------------


def test_read_tabular_records_rejects_extra_missing_columns_and_blank_headers(tmp_path: Path) -> None:
    bad_files = [
        ("extra.csv", "smiles,label\nCCO,1,extra\n"),
        ("extra.tsv", "smiles\tlabel\nCCO\t1\textra\n"),
        ("short.csv", "smiles,label,group\nCCO,1\n"),
        ("short.tsv", "smiles\tlabel\tgroup\nCCO\t1\n"),
        ("blank_mid.csv", "smiles,,label\nCCO,x,1\n"),
        ("blank_end.csv", "smiles,label,\nCCO,1,\n"),
        ("blank_mid.tsv", "smiles\t\tlabel\nCCO\tx\t1\n"),
        ("dup_hdr.csv", "smiles,SMILES\nCCO,CCO\n"),
    ]
    for name, body in bad_files:
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            read_tabular_records(p)

    # Positive controls: explicit empty trailing cell and blank line are valid.
    ok_empty = tmp_path / "ok_empty.csv"
    ok_empty.write_text("smiles,label,group\nCCO,1,\n", encoding="utf-8")
    rows_e, hdrs_e = read_tabular_records(ok_empty)
    assert hdrs_e == ["smiles", "label", "group"]
    assert rows_e == [{"smiles": "CCO", "label": "1", "group": ""}]

    ok_blank_line = tmp_path / "ok_blank_line.csv"
    ok_blank_line.write_text("smiles,label\n\nCCO,1\n", encoding="utf-8")
    rows_b, _ = read_tabular_records(ok_blank_line)
    assert rows_b == [{"smiles": "CCO", "label": "1"}]

    # CLI litmus triage rejects extra unheadered columns with exit code 2.
    triage_bad = tmp_path / "triage_bad.csv"
    triage_bad.write_text("smiles,name\nCCO,ethanol,extra_val\n", encoding="utf-8")
    res = _CLI.invoke(cli_mod.app, ["triage", "-u", "P15428", "-i", str(triage_bad)])
    assert res.exit_code == 2


def test_cli_swap_plan_validates_id_col_and_preserves_existing_id_and_smiles_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _offline_plan(rows: Any, **kwargs: Any) -> dict[str, Any]:
        return build_swap_manifest(
            rows,
            intended_uniprot=kwargs.get("intended_uniprot", "Q96KQ7"),
            control_uniprot=kwargs.get("control_uniprot", "P15428"),
            max_protein_blind_auc=1.0,
            prop_null_tol=0.5,
            check_pdb_leakage=False,
            check_reciprocal_provenance=False,
            n_boot=20,
        )

    monkeypatch.setattr(cli_mod, "build_swap_manifest", _offline_plan)

    base_csv = tmp_path / "panel.csv"
    with base_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "sample_id", "smiles", "label"])
        w.writeheader()
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1):
            w.writerow({"id": f"7274{idx:02d}", "sample_id": f"S7274{idx:02d}", "smiles": smi, "label": lbl})

    # Nonexistent --id-col / --smiles-col / --label-col fail closed with exit code 2.
    for flag in ("--id-col", "--smiles-col", "--label-col"):
        res_bad = _CLI.invoke(
            cli_mod.app,
            [
                "swap-plan",
                "-i",
                str(base_csv),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                flag,
                "nonexistent_col",
            ],
        )
        assert res_bad.exit_code == 2

    # --id-col sample_id preserves both id and sample_id in cand["identifiers"].
    out_sample = tmp_path / "manifest_sample.json"
    res_sample = _CLI.invoke(
        cli_mod.app,
        [
            "swap-plan",
            "-i",
            str(base_csv),
            "--intended-uniprot",
            "Q96KQ7",
            "--control-uniprot",
            "P15428",
            "--id-col",
            "sample_id",
            "-o",
            str(out_sample),
            "--json",
        ],
    )
    assert res_sample.exit_code == 0, res_sample.output
    m_sample = json.loads(out_sample.read_text(encoding="utf-8"))
    assert m_sample["candidates"][0]["id"] == "S727401"
    assert m_sample["candidates"][0]["identifiers"] == {"id": "727401", "sample_id": "S727401"}

    # Uppercase ID + custom non-alias --id-col custom_code must not crash or clobber ID,
    # and must join cleanly in evaluate_paired_swap on custom_code!
    custom_csv = tmp_path / "custom_id.csv"
    with custom_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ID", "custom_code", "smiles", "label"])
        w.writeheader()
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1):
            w.writerow({"ID": f"ORIG_{idx:02d}", "custom_code": f"LAB_{idx:02d}", "smiles": smi, "label": lbl})
    out_custom = tmp_path / "manifest_custom.json"
    res_custom = _CLI.invoke(
        cli_mod.app,
        [
            "swap-plan",
            "-i",
            str(custom_csv),
            "--intended-uniprot",
            "Q96KQ7",
            "--control-uniprot",
            "P15428",
            "--id-col",
            "custom_code",
            "-o",
            str(out_custom),
            "--json",
        ],
    )
    assert res_custom.exit_code == 0, res_custom.output
    m_custom = json.loads(out_custom.read_text(encoding="utf-8"))
    assert m_custom["status"] == "APPROVED_FOR_FOLDING"
    assert m_custom["candidates"][0]["id"] == "LAB_01"
    assert m_custom["candidates"][0]["identifiers"] == {"custom_code": "LAB_01", "id": "ORIG_01"}
    preds_custom = [
        {
            "custom_code": cand["identifiers"]["custom_code"],
            "score_intended": 0.9 if cand["label"] == 1 else 0.1,
            "score_control": 0.2 if cand["label"] == 1 else 0.3,
        }
        for cand in m_custom["candidates"]
    ]
    eval_custom = evaluate_paired_swap(m_custom, preds_custom, n_boot=20, n_perm=20)
    assert eval_custom["counts"]["n_matched"] == len(_PANEL_SMILES)

    # Uppercase SMILES + custom --smiles-col alt_structure: agreeing passes, disagreeing holds.
    ok_smi_csv = tmp_path / "alt_smiles_ok.csv"
    bad_smi_csv = tmp_path / "alt_smiles_bad.csv"
    with ok_smi_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["SMILES", "alt_structure", "label"])
        w.writeheader()
        for smi, lbl in _PANEL_SMILES:
            w.writerow({"SMILES": smi, "alt_structure": smi, "label": lbl})
    with bad_smi_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["SMILES", "alt_structure", "label"])
        w.writeheader()
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES):
            alt = "CCO" if idx == 0 else smi
            w.writerow({"SMILES": smi, "alt_structure": alt, "label": lbl})

    res_ok_s = _CLI.invoke(
        cli_mod.app,
        [
            "swap-plan",
            "-i",
            str(ok_smi_csv),
            "--intended-uniprot",
            "Q96KQ7",
            "--control-uniprot",
            "P15428",
            "--smiles-col",
            "alt_structure",
            "--json",
        ],
    )
    assert res_ok_s.exit_code == 0, res_ok_s.output
    assert json.loads(res_ok_s.output)["status"] == "APPROVED_FOR_FOLDING"

    res_bad_s = _CLI.invoke(
        cli_mod.app,
        [
            "swap-plan",
            "-i",
            str(bad_smi_csv),
            "--intended-uniprot",
            "Q96KQ7",
            "--control-uniprot",
            "P15428",
            "--smiles-col",
            "alt_structure",
            "--json",
        ],
    )
    assert res_bad_s.exit_code == 0, res_bad_s.output
    assert json.loads(res_bad_s.output)["status"] == "ON_HOLD_FAILED_PREFLIGHT"


def test_cli_audit_preserves_standard_relation_and_sub_nm_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cco_ik = _ik("CCO")
    ident = ChemicalIdentity(
        query="smiles:CCO",
        query_type="smiles",
        parsed_query_type="smiles",
        display_name="ethanol",
        parent_inchikey=cco_ik,
        inchikey_connectivity=cco_ik.split("-")[0],
        inchikey_stereo_layer=cco_ik.split("-")[1],
        parent_canonical_smiles="CCO",
        raw_smiles="CCO",
        hygiene=evaluate_chemical_hygiene("CCO"),
    )
    records = [
        AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL1",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=0.001,
            standard_relation="<",
            url="https://example.org/1",
        ),
        AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL2",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=0.001,
            standard_relation="=",
            url="https://example.org/2",
        ),
        AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL3",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=0.05,
            standard_relation="<=",
            url="https://example.org/3",
        ),
        AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL4",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Inactive",
            ac50_um=50.0,
            standard_relation=">",
            url="https://example.org/4",
        ),
        AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL5",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=0.00001,
            standard_relation="<",
            url="https://example.org/5",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:10",
            assay_role="confirmatory",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=1.25,
            standard_relation=None,
            url="https://example.org/6",
        ),
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:11",
            assay_role="primary_qhts",
            relationship="EXACT_STEREO",
            outcome="Inactive",
            ac50_um=None,
            standard_relation=None,
            url="https://example.org/7",
        ),
    ]
    fake_res = ProvenanceAuditResult(
        uniprot_id="P15428",
        target_name="15-PGDH",
        identity=ident,
        verdict="CONFIRMED_ACTIVE",
        verdict_rationale="Confirmed active.",
        functional_activity_confirmed=True,
        evidence_records=records,
        coverage=CoverageManifest(complete=True, direct_evidence_complete=True),
    )
    monkeypatch.setattr(cli_mod, "audit_compound_target", lambda *a, **kw: fake_res)

    res_rich = _CLI.invoke(
        cli_mod.app,
        ["audit", "-u", "P15428", "-c", "smiles:CCO", "--no-interference", "--no-analogs"],
        env={"COLUMNS": "160"},
    )
    assert res_rich.exit_code == 0, res_rich.output
    out = res_rich.output
    assert "<0.001" in out
    assert "=0.001" in out
    assert "<=0.050" in out
    assert ">50.000" in out
    assert "<1e-05" in out
    assert "1.250" in out
    assert "=1.250" not in out

    res_json = _CLI.invoke(
        cli_mod.app,
        ["audit", "-u", "P15428", "-c", "smiles:CCO", "--no-interference", "--no-analogs", "--json"],
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["evidence_records"][0]["standard_relation"] == "<"
    assert payload["evidence_records"][0]["ac50_um"] == pytest.approx(0.001)
    assert payload["evidence_records"][1]["standard_relation"] == "="


# ---------------------------------------------------------------------------
# 9-16: swap_workflow.py SDK guards, order invariance, M1 PDB contract, hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pdb_cutoff_date": "01/06/2023"},
        {"pdb_cutoff_date": "2023-02-30"},
        {"pdb_cutoff_date": "2023/06/01"},
        {"pdb_cutoff_date": ""},
        {"pdb_cutoff_date": 20230601},
        {"pdb_cutoff_date": None},
        {"max_pdb_tanimoto": float("nan")},
        {"max_pdb_tanimoto": float("inf")},
        {"max_pdb_tanimoto": float("-inf")},
        {"max_pdb_tanimoto": -0.01},
        {"max_pdb_tanimoto": 1.01},
        {"max_pdb_tanimoto": True},
        {"max_pdb_tanimoto": np.bool_(True)},
        {"max_protein_blind_auc": float("nan")},
        {"max_protein_blind_auc": float("inf")},
        {"max_protein_blind_auc": -0.1},
        {"max_protein_blind_auc": 1.1},
        {"max_protein_blind_auc": False},
        {"prop_null_tol": float("nan")},
        {"prop_null_tol": float("inf")},
        {"prop_null_tol": -0.01},
        {"prop_null_tol": 0.51},
        {"prop_null_tol": True},
        {"close_analog_min_tanimoto": float("nan")},
        {"close_analog_min_tanimoto": float("inf")},
        {"close_analog_min_tanimoto": -0.1},
        {"close_analog_min_tanimoto": 1.1},
        {"close_analog_min_tanimoto": True},
        {"n_boot": 0},
        {"n_boot": -5},
        {"n_boot": True},
        {"n_boot": False},
        {"n_boot": np.bool_(True)},
        {"n_boot": 1.5},
        {"n_boot": float("nan")},
        {"n_boot": "10"},
        {"intended_uniprot": ""},
        {"intended_uniprot": 123},
        {"control_uniprot": "   "},
        {"intended_cofactors": "SAM"},
        {"control_cofactors": "NAD"},
    ],
)
def test_swap_manifest_rejects_invalid_sdk_thresholds_and_dates_before_io(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    io_called = False

    def _boom(*args: Any, **kw: Any) -> Any:
        nonlocal io_called
        io_called = True
        raise AssertionError("Should fail fast before any cache/network/RCSB call")

    monkeypatch.setattr(swap_mod, "LitmusCache", _boom)
    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", _boom)

    params: dict[str, Any] = {
        "intended_uniprot": "Q96KQ7",
        "control_uniprot": "P15428",
        "check_pdb_leakage": True,
        "check_reciprocal_provenance": False,
    }
    params.update(kwargs)
    with pytest.raises(ValueError):
        build_swap_manifest(_base_candidates(), **params)
    assert not io_called


def _swap_fast(rows: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "intended_uniprot": "Q96KQ7",
        "control_uniprot": "P15428",
        "max_protein_blind_auc": 1.0,
        "prop_null_tol": 0.5,
        "check_pdb_leakage": False,
        "check_reciprocal_provenance": False,
        "n_boot": 20,
    }
    kw.update(overrides)
    return build_swap_manifest(rows, **kw)


def test_swap_manifest_cross_parent_and_within_parent_id_conflicts_are_order_invariant() -> None:
    base = _base_candidates()

    # Benign identical duplicate & salt duplicate: APPROVED in all orders with identical raw_smiles/identifiers.
    salt_row = {"id": base[0]["id"], "smiles": f"{base[0]['smiles']}.Cl", "label": base[0]["label"]}
    m_benign_front = _make_approved_manifest(candidates=[salt_row, *base])
    m_benign_end = _make_approved_manifest(candidates=[*base, salt_row])
    c_front = {c["inchikey"]: c for c in m_benign_front["candidates"]}
    c_end = {c["inchikey"]: c for c in m_benign_end["candidates"]}
    assert c_front[_ik(base[0]["smiles"])]["raw_smiles"] == c_end[_ik(base[0]["smiles"])]["raw_smiles"]
    assert c_front[_ik(base[0]["smiles"])]["identifiers"] == c_end[_ik(base[0]["smiles"])]["identifiers"]

    # Partial/subset ID duplicate merges deterministically regardless of order.
    rich_row = {**base[0], "sample_id": "S_001"}
    sub_row = dict(base[0])
    m_sub_a = _make_approved_manifest(candidates=[rich_row, sub_row, *base[1:]])
    m_sub_b = _make_approved_manifest(candidates=[sub_row, rich_row, *base[1:]])
    ik0 = _ik(base[0]["smiles"])
    assert {c["inchikey"]: c for c in m_sub_a["candidates"]}[ik0]["identifiers"] == {"id": "CMPD_001", "sample_id": "S_001"}
    assert {c["inchikey"]: c for c in m_sub_b["candidates"]}[ik0]["identifiers"] == {"id": "CMPD_001", "sample_id": "S_001"}

    # Cross-parent ID collision on duplicate parent MUST hold at front, middle, and end!
    cross_repeat = dict(base[0], id=base[1]["id"])
    for ordered in ([cross_repeat, *base], [*base[:5], cross_repeat, *base[5:]], [*base, cross_repeat]):
        assert _swap_fast(ordered)["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    # Within-parent ID contradiction (unused alternate ID) & cid/pubchem_cid alias contradiction hold in both orders.
    within_repeat = dict(base[0], id="UNUSED_ALT_ID")
    for ordered in ([within_repeat, *base], [*base, within_repeat]):
        assert _swap_fast(ordered)["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    cid_row_a = {**base[0], "cid": "111"}
    cid_row_b = {**base[0], "pubchem_cid": "222"}
    for ordered in ([cid_row_a, cid_row_b, *base[1:]], [cid_row_b, cid_row_a, *base[1:]]):
        assert _swap_fast(ordered)["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    # Custom _primary_id_col cross-parent collision and within-parent contradiction hold in both orders.
    custom_base = [{**r, "custom_code": f"CODE_{i}", "_primary_id_col": "custom_code"} for i, r in enumerate(base, 1)]
    custom_cross = dict(custom_base[0], custom_code=custom_base[1]["custom_code"])
    custom_within = dict(custom_base[0], custom_code="CODE_OTHER")
    for bad_row in (custom_cross, custom_within):
        for ordered in ([bad_row, *custom_base], [*custom_base, bad_row]):
            assert _swap_fast(ordered)["status"] == "ON_HOLD_FAILED_PREFLIGHT"


def test_swap_manifest_group_conflicts_and_partial_groups_are_order_invariant() -> None:
    base = _base_candidates()
    grouped = [{**r, "group": "g1"} for r in base]

    # Same parent with conflicting group ("g1" vs "g2") or ("g1" vs None) holds in both orders.
    for conflicting in (dict(base[0], group="g2"), dict(base[0])):
        for ordered in ([conflicting, *grouped], [*grouped, conflicting]):
            assert _swap_fast(ordered)["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    # Single row with conflicting group and cluster holds.
    row_conflict = [{**base[0], "group": "g1", "cluster": "g2"}, *base[1:]]
    assert _swap_fast(row_conflict)["status"] == "ON_HOLD_FAILED_PREFLIGHT"

    # Partial groups across distinct candidates hold closed in both orders while emitting warning & checks run.
    partial_groups = [({**r, "group": "g1"} if idx < 5 else dict(r)) for idx, r in enumerate(base)]
    for ordered in (partial_groups, list(reversed(partial_groups))):
        m_partial = _swap_fast(ordered)
        assert m_partial["status"] == "ON_HOLD_FAILED_PREFLIGHT"
        assert m_partial["counts"]["n_missing_group"] == len(base) - 5
        assert any("Partial group/cluster" in w for w in m_partial["warnings"])
        assert any("group" in r.lower() for r in m_partial["hold_reasons"])


@pytest.mark.parametrize(
    "bad_label",
    [True, False, np.bool_(True), 1.5, 2, -1, "bad", "", float("nan"), None],
)
def test_swap_manifest_strict_binary_label_parsing_holds_without_crash(bad_label: Any) -> None:
    rows = _base_candidates()
    rows[0]["label"] = bad_label
    m = _swap_fast(rows)
    assert m["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert any("label" in r.lower() for r in m["hold_reasons"])


def test_swap_manifest_accepts_valid_strict_binary_label_types() -> None:
    rows = _base_candidates()
    rows[0]["label"] = np.int64(1)
    rows[1]["label"] = "1"
    rows[5]["label"] = np.int64(0)
    rows[6]["label"] = "0"
    m = _make_approved_manifest(candidates=rows)
    assert m["counts"]["n_clean"] == len(rows)


def test_swap_manifest_close_analog_pairs_and_pdb_tie_breaking_deterministic() -> None:
    # Construct two distinct inactives (opposite enantiomers -> identical 2D Morgan fingerprint -> exact Tanimoto tie!).
    act_a, act_b = "CC(=O)Nc1ccc(C)cc1", "CC(=O)Nc1ccc(CC)cc1"
    inact_r, inact_s, inact_c = "C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "O=C(O)c1ccc(Br)cc1"
    rows = [
        {"id": "A1", "smiles": act_a, "label": 1},
        {"id": "A2", "smiles": act_b, "label": 1},
        {"id": "I_R", "smiles": inact_r, "label": 0},
        {"id": "I_S", "smiles": inact_s, "label": 0},
        {"id": "I_C", "smiles": inact_c, "label": 0},
    ]
    orders = [rows, list(reversed(rows)), [rows[3], rows[1], rows[4], rows[2], rows[0]]]
    results = [_swap_fast(ord_rows, close_analog_min_tanimoto=0.0) for ord_rows in orders]
    ref_pairs = results[0]["close_analog_pairs"]
    assert len(ref_pairs) == 2
    for res in results[1:]:
        assert res["close_analog_pairs"] == ref_pairs
        assert res["shortcut_lint"] == results[0]["shortcut_lint"]

    # Deterministic tie-breaking in _max_pre_cutoff_pdb_tanimoto for tied exact and tied fuzzy matches.
    ik_act = _ik(act_a)
    tied_exact = [
        {"pdb_id": "2ZZZ", "ccd_id": "LIG", "inchikey": ik_act, "smiles": act_a, "release_date": "2020-05-01"},
        {"pdb_id": "1AAA", "ccd_id": "LIG", "inchikey": ik_act, "smiles": act_a, "release_date": "2019-01-01"},
        {"pdb_id": "1BBB", "ccd_id": "LIG", "inchikey": ik_act, "smiles": act_a, "release_date": "2019-01-01"},
    ]
    t1, pdb1 = _max_pre_cutoff_pdb_tanimoto(act_a, tied_exact, "2023-01-01", inchikey=ik_act)
    t2, pdb2 = _max_pre_cutoff_pdb_tanimoto(act_a, list(reversed(tied_exact)), "2023-01-01", inchikey=ik_act)
    assert (t1, pdb1) == (1.0, "1AAA")
    assert (t2, pdb2) == (1.0, "1AAA")

    tied_fuzzy = [
        {"pdb_id": "4BBB", "ccd_id": "L2", "inchikey": _ik(inact_s), "smiles": inact_s, "release_date": "2021-01-01"},
        {"pdb_id": "3AAA", "ccd_id": "L1", "inchikey": _ik(inact_r), "smiles": inact_r, "release_date": "2020-01-01"},
    ]
    tf1, pf1 = _max_pre_cutoff_pdb_tanimoto(act_a, tied_fuzzy, "2023-01-01", inchikey=ik_act)
    tf2, pf2 = _max_pre_cutoff_pdb_tanimoto(act_a, list(reversed(tied_fuzzy)), "2023-01-01", inchikey=ik_act)
    assert (tf1, pf1) == (tf2, pf2)
    assert pf1 == "3AAA"


def test_swap_manifest_pdb_exact_small_and_cofactor_and_non_inchikey_smiles_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Exact pre-cutoff <8 heavy-atom ligand (pyrazole, 5 heavy atoms) matches at exact 1.0 even without SMILES.
    pyz = "c1cc[nH]n1"
    pyz_ik = _ik(pyz)
    for smi_val in (pyz, None):
        t_sm, pdb_sm = _max_pre_cutoff_pdb_tanimoto(
            pyz,
            [{"pdb_id": "1PYZ", "ccd_id": "PYZ", "smiles": smi_val, "inchikey": pyz_ik, "release_date": "2018-03-01"}],
            "2023-01-01",
            inchikey=pyz_ik,
        )
        assert (t_sm, pdb_sm) == (1.0, "1PYZ")

    # 2. Common non-drug cofactor (SAH): exact match on SAH holds, non-matching drugs ignore it,
    #    and missing-SMILES buffer (SO4) is not falsely flagged unresolved.
    sah = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O"
    sah_ik = _ik(sah)

    def _fake_pdb_cof(uid: str, **kw: Any) -> tuple[list[dict[str, Any]], int, list[FailedQueryRecord]]:
        if uid != "Q96KQ7":
            return ([], 0, [])
        return (
            [
                {"pdb_id": "2SAH", "ccd_id": "SAH", "smiles": sah, "inchikey": sah_ik, "release_date": "2017-01-01", "is_common_nondrug": True},
                {"pdb_id": "2SO4", "ccd_id": "SO4", "smiles": None, "inchikey": None, "release_date": "2017-01-01", "is_common_nondrug": True},
            ],
            2,
            [],
        )

    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", _fake_pdb_cof)
    m_drugs = _swap_fast(_base_candidates(), check_pdb_leakage=True)
    assert m_drugs["status"] == "APPROVED_FOR_FOLDING"
    assert m_drugs["pdb_leakage_check"]["intended_unresolved_ligands"] == []
    assert m_drugs["candidates"][0]["max_pdb_tanimoto_intended"] == 0.0

    rows_sah = [{"id": "SAH_CAND", "smiles": sah, "label": 1}, *_base_candidates()[1:]]
    m_sah = _swap_fast(rows_sah, check_pdb_leakage=True)
    assert m_sah["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_sah["candidates"][0]["max_pdb_tanimoto_intended"] == 1.0

    # 3. RDKit-parseable non-InChIKey wildcard SMILES + valid 27-char InChIKey is accepted and matches exact;
    #    without valid InChIKey it is flagged invalid_smiles.
    cand0 = _base_candidates()[0]
    cand0_ik = _ik(cand0["smiles"])

    def _fake_wild(pdb_id: str, ccd: str, ik: str | None) -> Any:
        return lambda uid, **kw: (
            [{"pdb_id": pdb_id, "ccd_id": ccd, "smiles": "[*]c1ccccc1", "inchikey": ik, "release_date": "2018-01-01"}],
            1,
            [],
        ) if uid == "Q96KQ7" else ([], 0, [])

    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", _fake_wild("3WLD", "WLD", cand0_ik))
    m_w_valid = _swap_fast(_base_candidates(), check_pdb_leakage=True)
    assert m_w_valid["pdb_leakage_check"]["intended_unresolved_ligands"] == []
    assert m_w_valid["candidates"][0]["max_pdb_tanimoto_intended"] == 1.0

    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", _fake_wild("3BAD", "BAD", None))
    m_w_bad = _swap_fast(_base_candidates(), check_pdb_leakage=True)
    assert m_w_bad["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_w_bad["pdb_leakage_check"]["intended_unresolved_ligands"][0]["reason"] == "invalid_smiles"

    # 4. Partial int_fail with usable ligand surfaces 1.0 hit on matching candidate while leaving non-hits None.
    def _fake_pdb_partial_fail(uid: str, **kw: Any) -> tuple[list[dict[str, Any]], int, list[FailedQueryRecord]]:
        if uid == "Q96KQ7":
            return (
                [
                    {
                        "pdb_id": "4MAL",
                        "ccd_id": "",
                        "smiles": cand0["smiles"],
                        "inchikey": cand0_ik,
                        "release_date": "2018-01-01",
                        "unresolved_reason": "missing_chem_comp_id",
                    }
                ],
                1,
                [FailedQueryRecord(source="rcsb", endpoint="graphql:4MAL", error="missing_chem_comp_id")],
            )
        return ([], 0, [])

    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", _fake_pdb_partial_fail)
    m_pf = build_swap_manifest(
        _base_candidates(),
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        max_protein_blind_auc=1.0,
        prop_null_tol=0.5,
        check_pdb_leakage=True,
        check_reciprocal_provenance=False,
        n_boot=20,
    )
    assert m_pf["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_pf["candidates"][0]["max_pdb_tanimoto_intended"] == 1.0
    assert m_pf["candidates"][5]["max_pdb_tanimoto_intended"] is None


def test_evaluate_paired_swap_score_decoy_and_sdk_param_hygiene() -> None:
    manifest = _make_approved_manifest()

    def _clean_preds() -> list[dict[str, Any]]:
        return [
            {
                "id": c["id"],
                "inchikey": c["inchikey"],
                "score_intended": 0.9 if c["label"] == 1 else 0.1,
                "score_control": 0.2 if c["label"] == 1 else 0.3,
                "affinity_intended": -2.0 if c["label"] == 1 else 1.0,
                "affinity_control": 0.5,
            }
            for c in manifest["candidates"]
        ]

    # Corrupt score_intended / score_control / affinity / sibling on blank row must raise ValueError.
    for bad_val in (True, False, np.bool_(True), float("nan"), float("inf"), float("-inf"), "corrupt", np.array([0.5])):
        preds = _clean_preds()
        preds[0]["score_intended"] = bad_val
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, preds, n_boot=20, n_perm=20)

        preds_c = _clean_preds()
        preds_c[0]["score_control"] = bad_val
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, preds_c, n_boot=20, n_perm=20)

        preds_a = _clean_preds()
        preds_a[0]["affinity_intended"] = bad_val
        with pytest.raises(ValueError):
            evaluate_paired_swap(
                manifest,
                preds_a,
                affinity_intended_col="affinity_intended",
                affinity_control_col="affinity_control",
                n_boot=20,
                n_perm=20,
            )

        # Corrupt non-blank sibling when the other score is None must still raise ValueError.
        preds_sib = _clean_preds()
        preds_sib[0]["score_intended"] = None
        preds_sib[0]["score_control"] = bad_val
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, preds_sib, allow_exploratory=True, n_boot=20, n_perm=20)

    # Corrupt decoy score_intended and score_control (specifically bool score_control=True!) raise ValueError.
    def _clean_decoys() -> list[dict[str, Any]]:
        return [
            {"smiles": smi, "score_intended": 0.1 + 0.05 * i, "score_control": 0.2 + 0.03 * i}
            for i, smi in enumerate(_DECOY_SMILES)
        ]

    for bad_dec in (True, False, np.bool_(True), float("nan"), float("inf"), "bad", np.array([0.2])):
        decs_i = _clean_decoys()
        decs_i[0]["score_intended"] = bad_dec
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, _clean_preds(), calibration_decoys=decs_i, n_boot=20, n_perm=20)

        decs_c = _clean_decoys()
        decs_c[0]["score_control"] = bad_dec
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, _clean_preds(), calibration_decoys=decs_c, n_boot=20, n_perm=20)

    # SDK parameter validation rejects invalid thresholds/ints/booleans.
    bad_sdk_kwargs: list[dict[str, Any]] = [
        {"noise_floor_cutoff": True},
        {"noise_floor_cutoff": 0.0},
        {"noise_floor_cutoff": 1.5},
        {"noise_floor_cutoff": float("nan")},
        {"fixed_thresholds": [float("nan")]},
        {"fixed_thresholds": [True]},
        {"z_thresholds": [float("inf")]},
        {"z_thresholds": [False]},
        {"n_boot": True},
        {"n_boot": 0},
        {"n_perm": 0},
        {"n_perm": False},
        {"seed": -1},
        {"seed": True},
        {"higher_is_better": "false"},
        {"higher_is_better_control": "true"},
    ]
    for kw in bad_sdk_kwargs:
        with pytest.raises(ValueError):
            evaluate_paired_swap(manifest, _clean_preds(), **kw)

    # Blank-score duplicate targeting an already-scored candidate raises ValueError in BOTH orders.
    blank_dup = {
        "id": manifest["candidates"][0]["id"],
        "inchikey": manifest["candidates"][0]["inchikey"],
        "score_intended": None,
        "score_control": None,
    }
    for ordered in ([blank_dup, *_clean_preds()], [*_clean_preds(), blank_dup]):
        with pytest.raises(ValueError, match="Duplicate prediction row"):
            evaluate_paired_swap(manifest, ordered, allow_exploratory=True, n_boot=20, n_perm=20)

    # Legitimate single blank-score row succeeds under allow_exploratory=True.
    partial_preds = _clean_preds()
    partial_preds[0]["score_intended"] = None
    partial_preds[0]["score_control"] = None
    res_part = evaluate_paired_swap(manifest, partial_preds, allow_exploratory=True, n_boot=20, n_perm=20)
    assert res_part["counts"]["n_matched"] == len(_PANEL_SMILES) - 1
    assert res_part["exploratory_only"] is True


def test_evaluate_paired_swap_legacy_ambiguous_ids_and_manifest_signature_integrity() -> None:
    manifest = _make_approved_manifest()
    preds = [
        {
            "id": c["id"],
            "inchikey": c["inchikey"],
            "score_intended": 0.9 if c["label"] == 1 else 0.1,
            "score_control": 0.2 if c["label"] == 1 else 0.3,
        }
        for c in manifest["candidates"]
    ]

    # Unsigned or non-string manifest_sha256 must fail signature verification and raise ValueError.
    for bad_sig in (None, "", 12345):
        unsigned = dict(manifest)
        if bad_sig is None:
            unsigned.pop("manifest_sha256", None)
        else:
            unsigned["manifest_sha256"] = bad_sig
        assert verify_manifest_signature(unsigned) is False
        with pytest.raises(ValueError, match="SHA-256"):
            evaluate_paired_swap(unsigned, preds, n_boot=20, n_perm=20)

    # compute_manifest_sha256 rejects NaN values (allow_nan=False).
    nan_manifest = dict(manifest)
    nan_manifest["extra_nan"] = float("nan")
    with pytest.raises(ValueError):
        compute_manifest_sha256(nan_manifest)

    # Legacy manifest with duplicate candidate display "id" rejects ambiguous id-only join.
    dup_id_manifest = json.loads(json.dumps(manifest))
    dup_id_manifest["candidates"][0]["id"] = "DUP_ID"
    dup_id_manifest["candidates"][1]["id"] = "DUP_ID"
    for c in dup_id_manifest["candidates"]:
        c.pop("identifiers", None)
    dup_id_manifest["manifest_sha256"] = compute_manifest_sha256(dup_id_manifest)
    id_only_preds = [{"id": "DUP_ID", "score_intended": 0.9, "score_control": 0.1}]
    with pytest.raises(ValueError, match="ambiguous"):
        evaluate_paired_swap(dup_id_manifest, id_only_preds, allow_exploratory=True, n_boot=20, n_perm=20)

    # Manifest candidate with boolean label raises ValueError.
    bool_lbl_manifest = json.loads(json.dumps(manifest))
    bool_lbl_manifest["candidates"][0]["label"] = True
    bool_lbl_manifest["manifest_sha256"] = compute_manifest_sha256(bool_lbl_manifest)
    with pytest.raises(ValueError, match="invalid binary label"):
        evaluate_paired_swap(bool_lbl_manifest, preds, n_boot=20, n_perm=20)

    # Single-class matched exploratory subset raises clean ValueError instead of numpy crash.
    pos_only_preds = [
        {
            "id": c["id"],
            "inchikey": c["inchikey"],
            "score_intended": 0.9,
            "score_control": 0.2,
        }
        for c in manifest["candidates"]
        if c["label"] == 1
    ]
    with pytest.raises(ValueError, match="both positive"):
        evaluate_paired_swap(manifest, pos_only_preds, allow_exploratory=True, n_boot=20, n_perm=20)


# ---------------------------------------------------------------------------
# 17-22: runner.py & geometry.py cache safety, active-site recompute, dedup, IDs
# ---------------------------------------------------------------------------


class _StubFoldBackend:
    """Minimal deterministic stub StructureBackend for runner cache and geometry tests."""

    def __init__(
        self,
        *,
        name: str = "boltz2",
        model_version: str = "boltz-2.2.1",
        pose_path: Path,
        score_fn: Any,
        accelerator: str = "gpu",
        devices: int = 1,
        no_kernels: bool | None = None,
    ) -> None:
        self.name = name
        self.model_version = model_version
        self.pose_path = pose_path
        self.score_fn = score_fn
        self.accelerator = accelerator
        self.devices = devices
        self.no_kernels = no_kernels
        self.calls: list[PredictionRequest] = []
        self.capabilities = BackendCapabilities(
            supports_cofactors=True,
            supports_msa=True,
            requires_receptor_structure=False,
            outputs_affinity=True,
            supports_batching=True,
            supported_pose_formats=["cif", "pdb"],
            default_primary_score="affinity_probability",
            score_direction="higher_is_better",
        )

    def is_available(self) -> bool:
        return True

    def predict(self, request: PredictionRequest) -> PredictionResult:
        self.calls.append(request)
        score = float(self.score_fn(request))
        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=self.pose_path,
            scores={"affinity_probability": score},
            primary_score=score,
            primary_score_key="affinity_probability",
            score_direction="higher_is_better",
            affinity_probability=score,
            wall_clock_sec=0.01,
        )

    def predict_batch(self, requests: Any) -> list[PredictionResult]:
        return [self.predict(r) for r in requests]


def _seed_hashless_legacy_fold(
    cache: LitmusCache,
    *,
    target_slug: str,
    target_hash: str,
    inchikey: str,
    smiles: str,
    pose_path: Path,
    score: float = 0.77,
    model_version: str = "boltz-2.2.1",
    preset: str = "full",
) -> None:
    """Insert a hashless legacy Boltz-2 row (request_hash=NULL, backend_name=NULL) into benchmark_folds."""
    with sqlite3.connect(cache.db_path) as conn:
        conn.execute(
            """
            INSERT INTO benchmark_folds (
                target_slug, target_hash, inchikey, model_version, preset, smiles,
                backend_name, request_hash, pose_path, cif_path,
                primary_score, primary_score_key, score_direction,
                affinity_probability, geometry_json, source_db, run_id, first_folded_at_utc, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, 'affinity_probability', 'higher_is_better', ?, ?, 'legacy_db', 'legacy_run', '2025-01-01T00:00:00Z', 1.0)
            """,
            (
                target_slug,
                target_hash,
                inchikey,
                model_version,
                preset,
                smiles,
                str(pose_path),
                str(pose_path),
                score,
                score,
                json.dumps({"total_hbonds": 1}),
            ),
        )
        conn.commit()


def test_legacy_fold_fallback_disabled_on_explicit_alignments_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "BOLTZ_OUT_ROOT", tmp_path / "legacy_boltz_out")
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", tmp_path / "model_runs")
    monkeypatch.setattr(runner_mod, "MSA_CACHE_DIR", tmp_path / "msas")
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {"pruned": False})

    smi = "CCO"
    ik = _ik(smi)
    seq = "MCCNK"
    slug = "test-target"
    thash = compute_target_hash(target_slug=slug, sequence=seq)
    pose_cif = tmp_path / "pose.cif"
    _make_pose_cif(pose_cif)

    # 1. Global explicit MSA bypasses hashless 0.77 row and isolates distinct .a3m contents.
    cache_msa = LitmusCache(db_path=tmp_path / "msa.db")
    _seed_hashless_legacy_fold(
        cache_msa, target_slug=slug, target_hash=thash, inchikey=ik, smiles=smi, pose_path=pose_cif, score=0.77
    )
    msa_a = tmp_path / "a.a3m"
    msa_b = tmp_path / "b.a3m"
    msa_a.write_text(">q\nMCCNY\n", encoding="utf-8")
    msa_b.write_text(">q\nMCCNA\n", encoding="utf-8")
    stub = _StubFoldBackend(
        pose_path=pose_cif,
        score_fn=lambda req: 0.81 if (req.msa_path and "MCCNY" in req.msa_path.read_text()) else 0.95,
    )
    r_a = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=msa_a,
        backend=stub,
        cache=cache_msa,
    )
    r_b = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=msa_b,
        backend=stub,
        cache=cache_msa,
    )
    r_a2 = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=msa_a,
        backend=stub,
        cache=cache_msa,
    )
    assert r_a["primary_score"] == pytest.approx(0.81)
    assert r_b["primary_score"] == pytest.approx(0.95)
    assert r_a["request_hash"] != r_b["request_hash"]
    assert r_a2["execution_status"] == "reused_cache"
    assert r_a2["primary_score"] == pytest.approx(0.81)
    assert len(stub.calls) == 2

    # 2. All non-default conditions disable legacy fallback (default existing MSA, chain MSA,
    #    multichain, extra_params, non-default backend_settings, custom ligand_chain_id).
    default_msa = default_msa_path(slug, thash)
    default_msa.parent.mkdir(parents=True, exist_ok=True)
    default_msa.write_text(">q\nMCCNY\n", encoding="utf-8")

    pose_cif_c = tmp_path / "pose_c.cif"
    pose_cif_z = tmp_path / "pose_z.cif"
    _make_pose_cif(pose_cif_c, ligand_chain="C")
    _make_pose_cif(pose_cif_z, ligand_chain="Z")

    disabling_cases: list[tuple[str, dict[str, Any], dict[str, Any], Path]] = [
        ("default_msa_existing", {"msa_path": default_msa}, {}, pose_cif),
        ("chain_msa", {"protein_chains": [{"id": "A", "sequence": seq, "msa_path": str(msa_a)}]}, {}, pose_cif),
        ("multichain", {"protein_chains": [{"id": "A", "sequence": seq}, {"id": "B", "sequence": seq}]}, {}, pose_cif_c),
        ("extra_params", {"extra_params": {"recycling_steps": 6}}, {}, pose_cif),
        ("cpu_backend", {}, {"accelerator": "cpu"}, pose_cif),
        ("no_kernels", {}, {"no_kernels": True}, pose_cif),
        ("custom_ligand_chain", {"ligand_chain_id": "Z"}, {}, pose_cif_z),
    ]
    for cname, call_kw, stub_kw, case_pose in disabling_cases:
        c_db = LitmusCache(db_path=tmp_path / f"{cname}.db")
        _seed_hashless_legacy_fold(
            c_db, target_slug=slug, target_hash=thash, inchikey=ik, smiles=smi, pose_path=pose_cif, score=0.77
        )
        b_stub = _StubFoldBackend(pose_path=case_pose, score_fn=lambda _req: 0.91, **stub_kw)
        rec = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            backend=b_stub,
            cache=c_db,
            **call_kw,
        )
        assert rec["execution_status"] == "executed_fresh", cname
        assert rec["primary_score"] == pytest.approx(0.91), cname
        assert len(b_stub.calls) == 1, cname

    # 3. Positive control: unmodified default monomer Boltz2Backend + ignored extra_params recovers
    #    legacy 0.77 row AND preserves request_hash=None in both returned dict and SQLite!
    pos_db = LitmusCache(db_path=tmp_path / "pos_legacy.db")
    _seed_hashless_legacy_fold(
        pos_db, target_slug=slug, target_hash=thash, inchikey=ik, smiles=smi, pose_path=pose_cif, score=0.77
    )
    boltz_default = Boltz2Backend(venv_dir=tmp_path / "unused_venv")
    rec_legacy = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=None,
        active_site_resnums={1},
        extra_params={"uniprot_id": "Q96KQ7", "candidate_id": "c1"},
        backend=boltz_default,
        cache=pos_db,
    )
    assert rec_legacy["execution_status"] == "reused_cache"
    assert rec_legacy["primary_score"] == pytest.approx(0.77)
    assert rec_legacy["request_hash"] is None
    with sqlite3.connect(pos_db.db_path) as conn:
        row_hash = conn.execute("SELECT request_hash FROM benchmark_folds").fetchone()[0]
        var_cnt = conn.execute("SELECT COUNT(*) FROM benchmark_fold_variants").fetchone()[0]
    assert row_hash is None
    assert var_cnt == 0


@pytest.mark.parametrize("pose_format", ["cif", "pdb"])
def test_cached_pose_recomputes_active_site_geometry_for_cif_and_pdb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pose_format: str
) -> None:
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", tmp_path / "model_runs")
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {"pruned": False})

    smi = "CCO"
    ik = _ik(smi)
    seq = "MA"
    slug = f"site-test-{pose_format}"
    thash = compute_target_hash(target_slug=slug, sequence=seq)
    pose_path = tmp_path / f"complex.{pose_format}"
    if pose_format == "cif":
        _make_pose_cif(pose_path)
    else:
        _make_pose_pdb(pose_path)

    geom_calls = 0
    orig_analyze = runner_mod.analyze_cif_binding_geometry

    def _spy_analyze(*args: Any, **kwargs: Any) -> Any:
        nonlocal geom_calls
        geom_calls += 1
        return orig_analyze(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "analyze_cif_binding_geometry", _spy_analyze)

    cache = LitmusCache(db_path=tmp_path / f"site_{pose_format}.db")
    stub = _StubFoldBackend(pose_path=pose_path, score_fn=lambda _req: 0.84)

    # Fresh fold with active_site_resnums={1}
    rec_site1 = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums={1},
        backend=stub,
        cache=cache,
    )
    assert rec_site1["execution_status"] == "executed_fresh"
    assert rec_site1["geometry"]["active_site_hbonds"] == 1
    assert rec_site1["geometry"]["active_site_residues_contacted"] == ["MET1"]
    assert rec_site1["geometry"]["active_site_resnums_evaluated"] == [1]
    assert len(stub.calls) == 1
    assert geom_calls == 1

    # Switch to {2}: reuses pose without calling backend, recomputes geometry!
    rec_site2 = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums={2},
        backend=stub,
        cache=cache,
    )
    assert rec_site2["execution_status"] == "reused_cache"
    assert rec_site2["primary_score"] == pytest.approx(0.84)
    assert rec_site2["geometry"]["active_site_hbonds"] == 0
    assert rec_site2["geometry"]["active_site_residues_contacted"] == []
    assert rec_site2["geometry"]["active_site_resnums_evaluated"] == [2]
    assert len(stub.calls) == 1
    assert geom_calls == 2

    # Repeat {2}: hits cached geometry without recomputing!
    rec_site2_rep = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums={2},
        backend=stub,
        cache=cache,
    )
    assert rec_site2_rep["execution_status"] == "reused_cache"
    assert rec_site2_rep["geometry"]["active_site_resnums_evaluated"] == [2]
    assert geom_calls == 2

    # Switch to None, then set(), then back to {1}.
    rec_none = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums=None,
        backend=stub,
        cache=cache,
    )
    assert rec_none["geometry"]["active_site_hbonds"] == 0
    assert rec_none["geometry"]["active_site_resnums_evaluated"] is None
    assert geom_calls == 3

    rec_empty = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums=set(),
        backend=stub,
        cache=cache,
    )
    assert rec_empty["geometry"]["active_site_hbonds"] == 0
    assert rec_empty["geometry"]["active_site_resnums_evaluated"] == []
    assert geom_calls == 4

    rec_site1_again = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums={1},
        backend=stub,
        cache=cache,
    )
    assert rec_site1_again["geometry"]["active_site_hbonds"] == 1
    assert rec_site1_again["geometry"]["active_site_resnums_evaluated"] == [1]
    assert len(stub.calls) == 1

    # Legacy cached geometry lacking active_site_resnums_evaluated with stale contacts recomputes for None, set(), {2}.
    stale_geom = json.dumps(
        {"total_hbonds": 1, "active_site_hbonds": 1, "active_site_residues_contacted": ["MET1"]}
    )
    for target_site in ({2}, set(), None):
        with sqlite3.connect(cache.db_path) as conn:
            conn.execute("UPDATE benchmark_folds SET geometry_json = ?", (stale_geom,))
            conn.execute("UPDATE benchmark_fold_variants SET geometry_json = ?", (stale_geom,))
            conn.commit()
        rec_leg = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            active_site_resnums=target_site,
            backend=stub,
            cache=cache,
        )
        assert rec_leg["geometry"]["active_site_hbonds"] == 0
        expected_eval = None if target_site is None else sorted(target_site)
        assert rec_leg["geometry"]["active_site_resnums_evaluated"] == expected_eval

    # Read-only SQLite cache recomputes {2} cleanly without raising sqlite3.OperationalError.
    ro_dir = tmp_path / f"ro_cache_{pose_format}"
    ro_dir.mkdir()
    ro_db_path = ro_dir / "ro.db"
    ro_cache = LitmusCache(db_path=ro_db_path)
    fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        active_site_resnums={1},
        backend=stub,
        cache=ro_cache,
    )
    os.chmod(ro_db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        r_ro = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            active_site_resnums={2},
            backend=stub,
            cache=ro_cache,
        )
        assert r_ro["execution_status"] == "reused_cache"
        assert r_ro["geometry"]["active_site_hbonds"] == 0
        assert r_ro["geometry"]["active_site_resnums_evaluated"] == [2]
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(ro_db_path, 0o644)


def test_geometry_rejects_bool_resnums_and_ignores_zero_occupancy_atoms(tmp_path: Path) -> None:
    cif_ok = tmp_path / "occ_ok.cif"
    cif_zero_prot = tmp_path / "occ_zero_prot.cif"
    cif_zero_cof = tmp_path / "occ_zero_cof.cif"
    _make_pose_cif(cif_ok, prot_occ=1.0)
    _make_pose_cif(cif_zero_prot, prot_occ=0.0)
    _make_pose_cif(cif_zero_cof, prot_occ=1.0, cofactor_occ=0.0)

    for bad_res in ({True}, {False}, {1.5}, "1", 123):
        with pytest.raises(ValueError):
            analyze_cif_binding_geometry(cif_ok, "CCO", active_site_resnums=bad_res)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        fold_or_reuse_complex(
            target_slug="t",
            target_hash="h",
            sequence="MA",
            inchikey=_ik("CCO"),
            canonical_smiles="CCO",
            active_site_resnums={True},  # type: ignore[arg-type]
            cache=LitmusCache(db_path=tmp_path / "g.db"),
        )

    with pytest.raises(ValueError):
        analyze_cif_binding_geometry(cif_ok, "CCO", hbond_dist_cutoff=float("nan"))

    g_ok = analyze_cif_binding_geometry(cif_ok, "CCO", active_site_resnums={1})
    assert g_ok.active_site_hbonds == 1
    assert g_ok.active_site_heavy_contacts_4a > 0
    assert g_ok.active_site_resnums_evaluated == [1]

    g_zero_prot = analyze_cif_binding_geometry(cif_zero_prot, "CCO", active_site_resnums={1})
    assert g_zero_prot.total_hbonds == 0
    assert g_zero_prot.active_site_hbonds == 0
    assert g_zero_prot.active_site_heavy_contacts_4a == 0

    g_zero_cof = analyze_cif_binding_geometry(
        cif_zero_cof, "CCO", ligand_chain_id="C", cofactor_chain_ids=("B",), active_site_resnums={1}
    )
    assert g_zero_cof.min_cofactor_dist_angstrom is None


def test_compare_cached_models_deduplicates_presets_deterministically(tmp_path: Path) -> None:
    cache = LitmusCache(db_path=tmp_path / "cmp.db")
    slug = "cmp-target"
    thash = "c" * 64
    ik_a = _ik("CCO")
    ik_b = _ik("CCN")

    for ik, smi, preset, score in (
        (ik_a, "CCO", "fast", 0.40),
        (ik_a, "CCO", "full", 0.90),
        (ik_a, "CCO", "mock", 0.10),
        (ik_b, "CCN", "fast", 0.60),
    ):
        cache.save_fold(
            {
                "target_slug": slug,
                "target_hash": thash,
                "inchikey": ik,
                "model_version": "boltz-2.2.1",
                "preset": preset,
                "smiles": smi,
                "backend_name": "boltz2",
                "primary_score": score,
                "primary_score_key": "affinity_probability",
                "score_direction": "higher_is_better",
                "affinity_probability": score,
                "source_db": "litmus_bio_boltz2",
            }
        )

    comp = compare_cached_models(
        target_slug=slug,
        target_hash=thash,
        models=["boltz-2.2.1", "boltz-2.2.1"],
        preset=None,
        cache=cache,
    )
    assert len(comp["per_model_summary"]) == 1
    s = comp["per_model_summary"][0]
    assert s["n_cached"] == 2
    assert comp["n_compounds"] == 2
    assert s["mean_raw_score"] == pytest.approx(0.75)
    assert s["median_raw_score"] == pytest.approx(0.75)
    assert s["best_raw_score"] == pytest.approx(0.90)
    by_ik = {c["inchikey"]: c["models"]["boltz-2.2.1"] for c in comp["compounds"]}
    assert by_ik[ik_a]["preset"] == "full"
    assert by_ik[ik_a]["primary_score"] == pytest.approx(0.90)
    assert by_ik[ik_b]["preset"] == "fast"
    assert by_ik[ik_b]["primary_score"] == pytest.approx(0.60)

    comp_fast = compare_cached_models(
        target_slug=slug,
        target_hash=thash,
        models=["boltz-2.2.1"],
        preset="fast",
        cache=cache,
    )
    sf = comp_fast["per_model_summary"][0]
    assert sf["n_cached"] == 2
    assert sf["mean_raw_score"] == pytest.approx(0.50)


def test_runner_corrupt_json_guards_on_failed_rows_and_disk_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_mod, "BOLTZ_OUT_ROOT", tmp_path / "boltz_out")
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", tmp_path / "model_runs")
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {"pruned": False})

    smi = "CCO"
    ik = _ik(smi)
    seq = "MA"
    slug = "corrupt-test"
    thash = compute_target_hash(target_slug=slug, sequence=seq)
    pose_cif = tmp_path / "pose.cif"
    _make_pose_cif(pose_cif)

    # 1. Corrupt geometry_json on cached boltz_failed row triggers clean re-execution instead of crashing.
    for bad_json in ("{broken", "[]"):
        cache_f = LitmusCache(db_path=tmp_path / f"fail_{abs(hash(bad_json))}.db")
        stub = _StubFoldBackend(pose_path=pose_cif, score_fn=lambda _req: 0.82)
        with sqlite3.connect(cache_f.db_path) as conn:
            conn.execute(
                """
                INSERT INTO benchmark_folds (
                    target_slug, target_hash, inchikey, model_version, preset, smiles,
                    backend_name, request_hash, geometry_json, source_db, created_at
                ) VALUES (?, ?, ?, 'boltz-2.2.1', 'full', ?, 'boltz2', NULL, ?, 'boltz_failed', 1.0)
                """,
                (slug, thash, ik, smi, bad_json),
            )
            conn.commit()
        rec = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            backend=stub,
            cache=cache_f,
        )
        assert rec["execution_status"] == "executed_fresh"
        assert rec["primary_score"] == pytest.approx(0.82)

    # 2. Corrupt geometry_json on cached succeeded pose row falls back to {} and recomputes cleanly.
    for bad_json in ("{broken", "[1,2]"):
        cache_s = LitmusCache(db_path=tmp_path / f"succ_{abs(hash(bad_json))}.db")
        _seed_hashless_legacy_fold(
            cache_s, target_slug=slug, target_hash=thash, inchikey=ik, smiles=smi, pose_path=pose_cif, score=0.77
        )
        with sqlite3.connect(cache_s.db_path) as conn:
            conn.execute("UPDATE benchmark_folds SET geometry_json = ?", (bad_json,))
            conn.commit()
        rec = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            active_site_resnums={1},
            backend=Boltz2Backend(venv_dir=tmp_path / "unused"),
            cache=cache_s,
        )
        assert rec["execution_status"] == "reused_cache"
        assert rec["geometry"]["active_site_hbonds"] == 1

    # 3. Corrupt provenance/affinity/confidence JSON in disk recovery skips safely and returns None.
    run_dir = tmp_path / "boltz_out" / f"{slug}_{ik}_full"
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "x_model_0.cif").write_text(pose_cif.read_text(encoding="utf-8"), encoding="utf-8")

    # Non-dict litmus_provenance.json
    (run_dir / "litmus_provenance.json").write_text("[]", encoding="utf-8")
    assert (
        _recover_disk_boltz_output(
            target_slug=slug,
            target_hash=thash,
            inchikey=ik,
            canonical_smiles=smi,
            model_version="boltz-2.2.1",
            preset="full",
            binder_chain_index=1,
            allow_legacy_fallback=True,
        )
        is None
    )

    # Valid provenance, corrupt affinity/confidence JSON
    (run_dir / "litmus_provenance.json").write_text(
        json.dumps(
            {
                "target_slug": slug,
                "target_hash": thash,
                "inchikey": ik,
                "canonical_smiles": smi,
                "model_version": "boltz-2.2.1",
                "preset": "full",
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "affinity_x.json").write_text("{corrupt", encoding="utf-8")
    (out_dir / "confidence_x_model_0.json").write_text("[]", encoding="utf-8")
    assert (
        _recover_disk_boltz_output(
            target_slug=slug,
            target_hash=thash,
            inchikey=ik,
            canonical_smiles=smi,
            model_version="boltz-2.2.1",
            preset="full",
            binder_chain_index=1,
            allow_legacy_fallback=True,
        )
        is None
    )


def test_run_swap_manifest_preserves_typed_identifiers_for_alternate_id_col(tmp_path: Path) -> None:
    cands = [
        {
            "id": f"10{idx}",
            "sample_id": f"S10{idx}",
            "smiles": smi,
            "label": lbl,
            "_primary_id_col": "sample_id",
        }
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1)
    ]
    manifest = _make_approved_manifest(candidates=cands)

    # 1. Structure-keyed external CSV round-trips cleanly through runner -> out_csv -> evaluate_paired_swap.
    struct_csv = tmp_path / "struct.csv"
    lines = ["target,inchikey,score"]
    for cand in manifest["candidates"]:
        si = 0.90 if cand["label"] == 1 else 0.10
        sc = 0.20 if cand["label"] == 1 else 0.30
        lines.append(f"Q96KQ7,{cand['inchikey']},{si}")
        lines.append(f"P15428,{cand['inchikey']},{sc}")
    struct_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_csv = tmp_path / "paired_out.csv"
    report = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": struct_csv, "model_version": "ext-runner"},
        output_predictions_csv=out_csv,
        score=True,
        n_boot=20,
        n_perm=20,
    )
    assert report["execution_counts"]["n_failed"] == 0
    assert report["predictions"][0]["id"] == "101"
    assert report["predictions"][0]["sample_id"] == "S101"
    csv_rows, csv_hdrs = read_tabular_records(out_csv)
    assert "id" in csv_hdrs and "sample_id" in csv_hdrs
    re_eval = evaluate_paired_swap(manifest, csv_rows, n_boot=20, n_perm=20)
    assert re_eval["counts"]["n_matched"] == len(_PANEL_SMILES)

    # 2. External CSV supplying matching id="101" succeeds without contradicting display cid="S101".
    match_id_csv = tmp_path / "match_id.csv"
    m_lines = ["id,target,inchikey,score"]
    for cand in manifest["candidates"]:
        m_lines.append(f"{cand['identifiers']['id']},Q96KQ7,{cand['inchikey']},0.85")
        m_lines.append(f"{cand['identifiers']['id']},P15428,{cand['inchikey']},0.25")
    match_id_csv.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
    rep_m = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": match_id_csv, "model_version": "ext-match"},
        score=True,
        n_boot=20,
        n_perm=20,
    )
    assert rep_m["execution_counts"]["n_failed"] == 0

    # 3. Mismatched id="999" or mismatched sample_id="S999" raises ValueError.
    for col, bad_v in (("id", "999"), ("sample_id", "S999")):
        bad_csv = tmp_path / f"bad_{col}.csv"
        b_lines = [f"{col},target,inchikey,score"]
        for i, cand in enumerate(manifest["candidates"]):
            val = bad_v if i == 0 else cand["identifiers"][col]
            b_lines.append(f"{val},Q96KQ7,{cand['inchikey']},0.85")
            b_lines.append(f"{val},P15428,{cand['inchikey']},0.25")
        bad_csv.write_text("\n".join(b_lines) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            run_swap_manifest_with_backend(
                manifest,
                backend="external",
                backend_kwargs={"scores_path": bad_csv, "model_version": "ext-bad"},
            )

    # 4. Manifest with ONLY sample_id in identifiers omits fabricated "id" column in row_out and out_csv.
    only_sample_cands = [
        {"sample_id": f"S20{idx}", "smiles": smi, "label": lbl, "_primary_id_col": "sample_id"}
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1)
    ]
    m_only_s = _make_approved_manifest(candidates=only_sample_cands)
    out_only_s = tmp_path / "only_sample.csv"
    rep_s = run_swap_manifest_with_backend(
        m_only_s,
        backend="external",
        backend_kwargs={"scores_path": struct_csv, "model_version": "ext-only-s"},
        output_predictions_csv=out_only_s,
        score=True,
        n_boot=20,
        n_perm=20,
    )
    assert "id" not in rep_s["predictions"][0]
    assert rep_s["predictions"][0]["sample_id"] == "S201"
    _, only_s_hdrs = read_tabular_records(out_only_s)
    assert "id" not in only_s_hdrs
    assert "sample_id" in only_s_hdrs

    # 5. Legacy manifest lacking identifiers dict falls back to emitting "id": cid cleanly.
    legacy_m = json.loads(json.dumps(manifest))
    for c in legacy_m["candidates"]:
        c.pop("identifiers", None)
    legacy_m["manifest_sha256"] = compute_manifest_sha256(legacy_m)
    out_leg = tmp_path / "legacy_out.csv"
    rep_leg = run_swap_manifest_with_backend(
        legacy_m,
        backend="external",
        backend_kwargs={"scores_path": struct_csv, "model_version": "ext-leg"},
        output_predictions_csv=out_leg,
        score=True,
        n_boot=20,
        n_perm=20,
    )
    assert rep_leg["predictions"][0]["id"] == "S101"
    _, leg_hdrs = read_tabular_records(out_leg)
    assert leg_hdrs[0] == "id"


# ---------------------------------------------------------------------------
# Additional adversarial edge-case regressions across external, swap, CLI, runner, geometry
# ---------------------------------------------------------------------------


def test_external_cross_column_target_contradictions_rejected_and_multistate_preserved(
    tmp_path: Path,
) -> None:
    ik = _ik("CCO")
    req_int = PredictionRequest(
        target_slug="ehmt2-set-holo",
        target_hash="hash_int",
        protein_sequence="",
        inchikey=ik,
        ligand_smiles="CCO",
        output_dir=tmp_path,
        extra_params={"uniprot_id": "Q96KQ7"},
    )

    contradicting_tables = [
        (
            "target_uniprot.csv",
            (
                "target,uniprot_id,inchikey,score\n"
                f"ehmt2-set-holo,Q96KQ7,{ik},0.90\n"
                f"Q96KQ7,P15428,{ik},0.10\n"
                f"15-pgdh-holo,P15428,{ik},0.20\n"
            ),
        ),
        (
            "target_hash.csv",
            (
                "target,target_hash,inchikey,score\n"
                f"ehmt2-set-holo,hash_int,{ik},0.90\n"
                f"Q96KQ7,hash_ctrl,{ik},0.10\n"
            ),
        ),
        (
            "target_uniprot_hash.csv",
            (
                "target,uniprot_id,target_hash,inchikey,score\n"
                f"ehmt2-set-holo,Q96KQ7,hash_int,{ik},0.90\n"
                f"Q96KQ7,P15428,hash_ctrl,{ik},0.10\n"
            ),
        ),
        (
            "target_slug_target.csv",
            (
                "target_slug,target,inchikey,score\n"
                f"ehmt2-set-holo,ehmt2-set-holo,{ik},0.90\n"
                f"15-pgdh-holo,Q96KQ7,{ik},0.10\n"
            ),
        ),
    ]
    for fname, body in contradicting_tables:
        csv_p = tmp_path / fname
        csv_p.write_text(body, encoding="utf-8")
        backend = ExternalImportBackend(scores_path=csv_p, model_version="v1")
        with pytest.raises(ValueError, match="Ambiguous conflicting external score entry"):
            backend.predict(req_int)

    # Legitimate multi-state same-UniProt tables remain supported (both schemas).
    multistate_a = tmp_path / "multistate_a.csv"
    multistate_a.write_text(
        "target_slug,uniprot_id,inchikey,score\n"
        f"15-pgdh-apo,P15428,{ik},0.35\n"
        f"15-pgdh-holo,P15428,{ik},0.85\n",
        encoding="utf-8",
    )
    multistate_b = tmp_path / "multistate_b.csv"
    multistate_b.write_text(
        "target,target_slug,uniprot_id,inchikey,score\n"
        f"P15428,15-pgdh-apo,P15428,{ik},0.35\n"
        f"P15428,15-pgdh-holo,P15428,{ik},0.85\n",
        encoding="utf-8",
    )
    for mp in (multistate_a, multistate_b):
        be = ExternalImportBackend(scores_path=mp, model_version="v1")
        res_apo = be.predict(
            PredictionRequest(
                target_slug="15-pgdh-apo",
                target_hash="hash_apo",
                protein_sequence="",
                inchikey=ik,
                ligand_smiles="CCO",
                output_dir=tmp_path,
                extra_params={"uniprot_id": "P15428"},
            )
        )
        res_holo = be.predict(
            PredictionRequest(
                target_slug="15-pgdh-holo",
                target_hash="hash_holo",
                protein_sequence="",
                inchikey=ik,
                ligand_smiles="CCO",
                output_dir=tmp_path,
                extra_params={"uniprot_id": "P15428"},
            )
        )
        assert res_apo.primary_score == pytest.approx(0.35)
        assert res_holo.primary_score == pytest.approx(0.85)

    # Valid (target, uniprot_id) table succeeds when PredictionRequest.extra_params omits uniprot_id.
    no_uid_csv = tmp_path / "target_uid_no_extra.csv"
    no_uid_csv.write_text(
        f"target,uniprot_id,inchikey,score\nehmt2-set-holo,Q96KQ7,{ik},0.75\n",
        encoding="utf-8",
    )
    be_nouid = ExternalImportBackend(scores_path=no_uid_csv, model_version="v1")
    res_nouid = be_nouid.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="hash_int",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={},
        )
    )
    assert res_nouid.primary_score == pytest.approx(0.75)


def test_external_custom_id_col_reconciled_and_surfaced_end_to_end(tmp_path: Path) -> None:
    ik = _ik("CCO")
    ext_csv = tmp_path / "custom_id.csv"
    ext_csv.write_text(
        "smiles,lab_code,target_slug,score\nCCO,LAB-999,ehmt2-set-holo,0.90\n",
        encoding="utf-8",
    )
    be = ExternalImportBackend(scores_path=ext_csv, model_version="v1")
    with pytest.raises(ValueError, match="contradicts candidate identifier 'lab_code'"):
        be.predict(
            PredictionRequest(
                target_slug="ehmt2-set-holo",
                target_hash="h1",
                protein_sequence="",
                inchikey=ik,
                ligand_smiles="CCO",
                output_dir=tmp_path,
                extra_params={
                    "uniprot_id": "Q96KQ7",
                    "candidate_id": "LAB-01",
                    "candidate_identifiers": {"lab_code": "LAB-01"},
                },
            )
        )
    res_ok = be.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h1",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={
                "uniprot_id": "Q96KQ7",
                "candidate_id": "LAB-999",
                "candidate_identifiers": {"lab_code": "LAB-999"},
            },
        )
    )
    assert res_ok.raw_metrics["id_fields"]["lab_code"] == "LAB-999"

    # Shifted custom lab_code fails in BOTH build_paired_swap_predictions and run_swap_manifest_with_backend.
    cands = [
        {"lab_code": f"LAB-{idx:02d}", "smiles": smi, "label": lbl, "_primary_id_col": "lab_code"}
        for idx, (smi, lbl) in enumerate(_PANEL_SMILES, 1)
    ]
    manifest = _make_approved_manifest(candidates=cands)
    n_cands = len(manifest["candidates"])

    shifted_csv = tmp_path / "shifted_custom.csv"
    shifted_lines = ["target,lab_code,inchikey,score"]
    for idx, cand in enumerate(manifest["candidates"]):
        shifted_code = manifest["candidates"][(idx + 1) % n_cands]["id"]
        shifted_lines.append(f"Q96KQ7,{shifted_code},{cand['inchikey']},0.85")
        shifted_lines.append(f"P15428,{shifted_code},{cand['inchikey']},0.20")
    shifted_csv.write_text("\n".join(shifted_lines) + "\n", encoding="utf-8")

    be_shifted = ExternalImportBackend(scores_path=shifted_csv, model_version="v1")
    with pytest.raises(ValueError, match="contradicts candidate identifier 'lab_code'"):
        be_shifted.build_paired_swap_predictions(manifest)

    with pytest.raises(ValueError, match="contradicts candidate identifier 'lab_code'"):
        run_swap_manifest_with_backend(
            manifest,
            backend="external",
            backend_kwargs={"scores_path": shifted_csv, "model_version": "v1"},
            score=True,
        )

    # Matching custom lab_code succeeds end-to-end.
    clean_csv = tmp_path / "clean_custom.csv"
    clean_lines = ["target,lab_code,inchikey,score"]
    for cand in manifest["candidates"]:
        si = 0.90 if cand["label"] == 1 else 0.15
        sc = 0.25 if cand["label"] == 1 else 0.30
        clean_lines.append(f"Q96KQ7,{cand['id']},{cand['inchikey']},{si}")
        clean_lines.append(f"P15428,{cand['id']},{cand['inchikey']},{sc}")
    clean_csv.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    rep = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": clean_csv, "model_version": "v1"},
        score=True,
        n_boot=20,
        n_perm=20,
    )
    assert rep["execution_counts"]["n_failed"] == 0
    assert rep["predictions"][0]["lab_code"] == manifest["candidates"][0]["id"]

    # Split intended/control tables with disagreeing custom lab_code raise ValueError.
    int_split = tmp_path / "split_int.csv"
    ctrl_split = tmp_path / "split_ctrl.csv"
    int_split.write_text(
        "lab_code,inchikey,score\n"
        + "\n".join(f"{c['id']},{c['inchikey']},0.85" for c in manifest["candidates"])
        + "\n",
        encoding="utf-8",
    )
    ctrl_split.write_text(
        "lab_code,inchikey,score\n"
        + "\n".join(
            f"{manifest['candidates'][(i + 1) % n_cands]['id']},{c['inchikey']},0.20"
            for i, c in enumerate(manifest["candidates"])
        )
        + "\n",
        encoding="utf-8",
    )
    be_int_s = ExternalImportBackend(scores_path=int_split, model_version="v1")
    be_ctrl_s = ExternalImportBackend(scores_path=ctrl_split, model_version="v1")
    with pytest.raises(ValueError, match="contradicts candidate identifier 'lab_code'"):
        be_int_s.build_paired_swap_predictions(
            manifest, intended_backend=be_int_s, control_backend=be_ctrl_s
        )


def test_external_smi_tab_cells_blank_headers_sentinel_scores_and_empty_smiles(
    tmp_path: Path,
) -> None:
    # Valid empty trailing and leading cells in tab-delimited .smi parse cleanly.
    trailing_empty = tmp_path / "trailing_empty.smi"
    trailing_empty.write_text("smiles\tid\tscore\tpose_path\nCCO\tm1\t0.85\t\n", encoding="utf-8")
    be_tr = ExternalImportBackend(scores_path=trailing_empty, model_version="v1")
    assert len(be_tr._records) == 1

    leading_empty = tmp_path / "leading_empty.smi"
    leading_empty.write_text("id\tsmiles\tscore\n\tCCO\t0.85\n", encoding="utf-8")
    be_ld = ExternalImportBackend(scores_path=leading_empty, model_version="v1")
    assert len(be_ld._records) == 1

    # Blank trailing / leading tab headers must raise ValueError.
    for fname, content in (
        ("blank_trailing_hdr.smi", "smiles\tscore\t\nCCO\t0.85\t\n"),
        ("blank_leading_hdr.smi", "\tsmiles\tscore\n\tCCO\t0.85\n"),
    ):
        bad_p = tmp_path / fname
        bad_p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="blank or empty column header"):
            ExternalImportBackend(scores_path=bad_p, model_version="v1")

    # Header-only .smi with 0 data rows must raise ValueError.
    for fname, content in (
        ("hdr_only_tab.smi", "smiles\tscore\n"),
        ("hdr_only_ws.smi", "smiles score\n"),
    ):
        hdr_p = tmp_path / fname
        hdr_p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match="no data records"):
            ExternalImportBackend(scores_path=hdr_p, model_version="v1")

    # Headerless rows with ID "score" + NaN/Inf/True/blank score must raise ValueError (not 0 records).
    for fname, content in (
        ("nan_score.smi", "CCO score NaN\n"),
        ("inf_score.smi", "CCO score inf\n"),
        ("bool_score.smi", "CCO score true\n"),
        ("blank_tab_score.smi", "CCO\tscore\t   \n"),
    ):
        bad_s = tmp_path / fname
        bad_s.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            ExternalImportBackend(scores_path=bad_s, model_version="v1")

    # Empty / whitespace SMILES raises explicit invalid SMILES error (not max() empty sequence error).
    for empty_smi in ("", "   "):
        with pytest.raises(ValueError, match="invalid SMILES"):
            validate_single_compound_smiles(empty_smi, row_label="Row 1", col_name="smiles")


def test_swap_manifest_empty_smiles_zero_pdb_cap_and_target_spec_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty/whitespace/missing SMILES records hygiene failure instead of crashing.
    rows = [
        {"id": "E0", "smiles": "", "label": 1},
        {"id": "E1", "smiles": "   ", "label": 1},
        {"id": "E2", "label": 0},
        *_base_candidates()[:4],
    ]
    m_empty = build_swap_manifest(
        rows,
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        n_boot=20,
    )
    assert m_empty["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    failed_ids = {h["id"] for h in m_empty["hygiene_failures"]}
    assert {"E0", "E1", "E2"}.issubset(failed_ids)
    assert all(h["reasons"] == ["invalid_smiles"] for h in m_empty["hygiene_failures"])

    # max_pdb_tanimoto=0.0 with zero PDB structures must NOT flag candidates.
    monkeypatch.setattr(swap_mod, "fetch_pdb_cocrystals_for_uniprot", lambda *a, **kw: ([], 0, []))
    m_zero = build_swap_manifest(
        _base_candidates(),
        intended_uniprot="Q96KQ7",
        control_uniprot="P15428",
        max_pdb_tanimoto=0.0,
        max_protein_blind_auc=1.0,
        prop_null_tol=0.5,
        check_pdb_leakage=True,
        check_reciprocal_provenance=False,
        n_boot=20,
    )
    assert m_zero["counts"]["n_pdb_leakage_flagged"] == 0
    assert m_zero["pdb_leakage_flagged"] == []

    # Non-dict target_specs.json falls back cleanly to cache, and whitespace cached target_name normalizes to uid.
    bad_specs = tmp_path / "target_specs.json"
    bad_specs.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(swap_mod, "resolve_target_specs_path", lambda: bad_specs)
    cache = LitmusCache(db_path=tmp_path / "swap_target.db")
    cache.set_json(
        "uniprot_swap_target_v1",
        "uniprot_seq_v1:Q9ZZZZ",
        {"sequence": "MKTLL", "target_name": "   "},
    )
    spec, err = resolve_target_for_swap("Q9ZZZZ", cache=cache)
    assert err is None
    assert spec is not None
    assert spec["target_name"] == "Q9ZZZZ"
    assert spec["source"] == "uniprot_rest_cached"


def test_evaluate_paired_swap_threshold_iterables_and_blank_row_affinity_hygiene() -> None:
    manifest = _make_approved_manifest()
    preds = [
        {
            "id": c["id"],
            "inchikey": c["inchikey"],
            "score_intended": 0.9 if c["label"] == 1 else 0.1,
            "score_control": 0.2 if c["label"] == 1 else 0.3,
            "affinity_intended": -2.0 if c["label"] == 1 else 1.0,
            "affinity_control": 0.5,
        }
        for c in manifest["candidates"]
    ]

    bad_iterables: list[Any] = [
        {0.5: 1.0},
        types.MappingProxyType({0.5: 1.0}),
        bytearray(b"12"),
        memoryview(b"12"),
        np.array(0.5),
        123,
    ]
    for bad in bad_iterables:
        with pytest.raises(ValueError, match="fixed_thresholds"):
            evaluate_paired_swap(manifest, preds, fixed_thresholds=bad, n_boot=20, n_perm=20)
        with pytest.raises(ValueError, match="z_thresholds"):
            evaluate_paired_swap(manifest, preds, z_thresholds=bad, n_boot=20, n_perm=20)
    with pytest.raises(ValueError, match="z_thresholds"):
        evaluate_paired_swap(manifest, preds, z_thresholds=None, n_boot=20, n_perm=20)  # type: ignore[arg-type]

    # Corrupt non-blank affinity on a blank-score row must raise ValueError.
    for corrupt_aff in (True, float("nan"), float("inf"), "bad_num"):
        preds_bad = [dict(p) for p in preds]
        preds_bad[0]["score_intended"] = ""
        preds_bad[0]["score_control"] = ""
        preds_bad[0]["affinity_intended"] = corrupt_aff
        preds_bad[0]["affinity_control"] = ""
        with pytest.raises(ValueError, match="affinity_intended"):
            evaluate_paired_swap(
                manifest,
                preds_bad,
                affinity_intended_col="affinity_intended",
                affinity_control_col="affinity_control",
                allow_exploratory=True,
                n_boot=20,
                n_perm=20,
            )

    # Blank affinity alongside blank scores on an exploratory partial row remains allowed.
    preds_blank_ok = [dict(p) for p in preds]
    preds_blank_ok[0]["score_intended"] = ""
    preds_blank_ok[0]["score_control"] = ""
    preds_blank_ok[0]["affinity_intended"] = ""
    preds_blank_ok[0]["affinity_control"] = ""
    res_blank = evaluate_paired_swap(
        manifest,
        preds_blank_ok,
        affinity_intended_col="affinity_intended",
        affinity_control_col="affinity_control",
        allow_exploratory=True,
        n_boot=20,
        n_perm=20,
    )
    assert res_blank["counts"]["n_matched"] == len(preds) - 1


def test_cli_score_swap_decoy_aliases_zero_variance_table_and_swap_plan_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "evaluate_paired_swap",
        functools.partial(evaluate_paired_swap, n_boot=20, n_perm=20),
    )
    manifest = _make_approved_manifest(
        candidates=_base_candidates()[:2] + _base_candidates()[5:7]
    )
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Custom --score-control-col preserves decoy score_control fallback (OOS control Z calibration).
    preds_ctrl = tmp_path / "preds_ctrl.csv"
    lines = ["id,inchikey,score_intended,prob_ctrl"]
    for idx, cand in enumerate(manifest["candidates"]):
        si = 0.85 + 0.01 * idx if cand["label"] == 1 else 0.10 + 0.01 * idx
        sc = 0.20 + 0.01 * idx
        lines.append(f"{cand['id']},{cand['inchikey']},{si:.3f},{sc:.3f}")
    preds_ctrl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    decoys_csv = tmp_path / "decoys.csv"
    dec_lines = ["smiles,score,score_control"]
    for idx, smi in enumerate(_DECOY_SMILES):
        dec_lines.append(f"{smi},{0.05 + 0.02 * idx:.3f},{0.12 + 0.02 * idx:.3f}")
    decoys_csv.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")

    res_ctrl = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_ctrl),
            "--score-control-col",
            "prob_ctrl",
            "--calibration-decoys",
            str(decoys_csv),
            "--json",
        ],
    )
    assert res_ctrl.exit_code == 0, res_ctrl.output
    payload_ctrl = json.loads(res_ctrl.stdout)
    cal_ctrl = payload_ctrl["calibration_table"]
    assert cal_ctrl["oos_decoy_deck"]["has_paired_control_scores"] is True
    assert cal_ctrl["linear_delta_z"]["z_control_calibration_source"] != "in_sample_panel_inactives"

    # Both custom --score-intended-col and --score-control-col fall back to decoy score_intended/score_control.
    preds_both = tmp_path / "preds_both.csv"
    b_lines = ["id,inchikey,prob_int,prob_ctrl"]
    for idx, cand in enumerate(manifest["candidates"]):
        si = 0.85 + 0.01 * idx if cand["label"] == 1 else 0.10 + 0.01 * idx
        sc = 0.20 + 0.01 * idx
        b_lines.append(f"{cand['id']},{cand['inchikey']},{si:.3f},{sc:.3f}")
    preds_both.write_text("\n".join(b_lines) + "\n", encoding="utf-8")
    decoys_std = tmp_path / "decoys_std.csv"
    decoys_std.write_text(
        "smiles,score_intended,score_control\n"
        + "\n".join(
            f"{smi},{0.05 + 0.02 * idx:.3f},{0.12 + 0.02 * idx:.3f}"
            for idx, smi in enumerate(_DECOY_SMILES)
        )
        + "\n",
        encoding="utf-8",
    )
    res_both = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_both),
            "--score-intended-col",
            "prob_int",
            "--score-control-col",
            "prob_ctrl",
            "--calibration-decoys",
            str(decoys_std),
            "--json",
        ],
    )
    assert res_both.exit_code == 0, res_both.output
    cal_both = json.loads(res_both.stdout)["calibration_table"]
    assert cal_both["oos_decoy_deck"]["has_paired_control_scores"] is True
    assert cal_both["linear_delta_z"]["z_control_calibration_source"] != "in_sample_panel_inactives"

    # 2. Zero-variance inactives render cleanly in non-JSON Rich calibration table without TypeError.
    preds_zvar = tmp_path / "preds_zvar.csv"
    z_lines = ["id,inchikey,score_intended,score_control"]
    for cand in manifest["candidates"]:
        si = 0.90 if cand["label"] == 1 else 0.05
        sc = 0.20
        z_lines.append(f"{cand['id']},{cand['inchikey']},{si},{sc}")
    preds_zvar.write_text("\n".join(z_lines) + "\n", encoding="utf-8")
    res_rich = _CLI.invoke(
        cli_mod.app,
        ["score-swap", "-m", str(m_path), "-p", str(preds_zvar)],
    )
    assert res_rich.exit_code == 0, res_rich.output
    assert "Calibration Table" in res_rich.output

    # 3. Reserved --id-col (group/label/cluster) raises BadParameter (exit 2).
    plan_csv = tmp_path / "plan_reserved.csv"
    plan_csv.write_text(
        "smiles,label,group\n"
        + "\n".join(f"{smi},{lbl},G{idx}" for idx, (smi, lbl) in enumerate(_PANEL_SMILES[:4]))
        + "\n",
        encoding="utf-8",
    )
    for bad_col in ("group", "label", "smiles"):
        res_bad = _CLI.invoke(
            cli_mod.app,
            [
                "swap-plan",
                "-i",
                str(plan_csv),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "--id-col",
                bad_col,
                "--skip-pdb-check",
                "--skip-reciprocal-check",
                "--json",
            ],
        )
        assert res_bad.exit_code == 2
        assert "reserved" in res_bad.output.lower()

    # 4. Rich markup characters in duplicate compound IDs ("[/]") render cleanly without MarkupError.
    markup_csv = tmp_path / "markup_id.csv"
    markup_csv.write_text(
        "id,smiles,label\n"
        f"[/],{_PANEL_SMILES[0][0]},1\n"
        f"[/],{_PANEL_SMILES[1][0]},1\n"
        f"N1,{_PANEL_SMILES[5][0]},0\n"
        f"N2,{_PANEL_SMILES[6][0]},0\n",
        encoding="utf-8",
    )
    res_markup = _CLI.invoke(
        cli_mod.app,
        [
            "swap-plan",
            "-i",
            str(markup_csv),
            "--intended-uniprot",
            "Q96KQ7",
            "--control-uniprot",
            "P15428",
            "--skip-pdb-check",
            "--skip-reciprocal-check",
        ],
    )
    assert res_markup.exit_code == 0, res_markup.output
    assert "HOLD:" in res_markup.output


def test_runner_disk_recovery_hash_local_mps_scoping_and_corrupt_cached_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boltz_root = tmp_path / "legacy_boltz_out"
    model_root = tmp_path / "model_runs"
    monkeypatch.setattr(runner_mod, "BOLTZ_OUT_ROOT", boltz_root)
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", model_root)
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {"pruned": False})

    smi = "CCO"
    ik = _ik(smi)
    seq = "MA"
    slug = "disk-check"
    thash = compute_target_hash(target_slug=slug, sequence=seq)

    # 1. _recover_disk_boltz_output rejects malformed request_hash values under allow_legacy_fallback=True.
    run_dir = boltz_root / f"{slug}_{ik}_full"
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    _make_pose_cif(out_dir / "pred_model_0.cif")
    (out_dir / "affinity_pred.json").write_text(
        json.dumps({"affinity_probability_binary": 0.77, "affinity_pred_value": -1.5}),
        encoding="utf-8",
    )
    (out_dir / "confidence_pred_model_0.json").write_text(
        json.dumps({"ligand_iptm": 0.8, "complex_iplddt": 0.9}),
        encoding="utf-8",
    )
    base_att = {
        "target_slug": slug,
        "target_hash": thash,
        "inchikey": ik,
        "canonical_smiles": smi,
        "model_version": "boltz-2.2.1",
        "preset": "full",
    }
    for bad_hash in ("   ", "", 12345, True, ["abc"]):
        (run_dir / "litmus_provenance.json").write_text(
            json.dumps({**base_att, "request_hash": bad_hash}),
            encoding="utf-8",
        )
        got_bad = _recover_disk_boltz_output(
            target_slug=slug,
            target_hash=thash,
            inchikey=ik,
            canonical_smiles=smi,
            model_version="boltz-2.2.1",
            preset="full",
            binder_chain_index=1,
            request_hash="a" * 64,
            allow_legacy_fallback=True,
        )
        assert got_bad is None

    # Legitimate hashless legacy provenance (request_hash=None) still recovers when allow_legacy_fallback=True.
    (run_dir / "litmus_provenance.json").write_text(
        json.dumps({**base_att, "request_hash": None}),
        encoding="utf-8",
    )
    got_leg = _recover_disk_boltz_output(
        target_slug=slug,
        target_hash=thash,
        inchikey=ik,
        canonical_smiles=smi,
        model_version="boltz-2.2.1",
        preset="full",
        binder_chain_index=1,
        request_hash="a" * 64,
        allow_legacy_fallback=True,
    )
    assert got_leg is not None and got_leg["primary_score"] == pytest.approx(0.77)

    # 2. LocalBoltzMPSRunner(accelerator="cpu") disables legacy GPU fallback, hashes distinctly, and scopes out_root.
    venv_dir = tmp_path / "venv"
    (venv_dir / "bin").mkdir(parents=True)
    boltz_bin = venv_dir / "bin" / "boltz"
    boltz_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    class _FakeBoltzExecutor:
        name = "fake_exec"

        def __init__(self, score: float) -> None:
            self.score = score
            self.cmds: list[list[str]] = []

        def is_available(self) -> bool:
            return True

        def run(
            self,
            cmd: list[str],
            *,
            env: dict[str, str] | None = None,
            cwd: Path | None = None,
            timeout_sec: int = 1800,
        ) -> tuple[int, str, str, float, float]:
            self.cmds.append(list(cmd))
            stem = Path(cmd[2]).stem
            out_idx = cmd.index("--out_dir") + 1
            pred_out = Path(cmd[out_idx]) / f"boltz_results_{stem}" / "predictions" / stem
            pred_out.mkdir(parents=True, exist_ok=True)
            _make_pose_cif(pred_out / f"{stem}_model_0.cif")
            (pred_out / f"affinity_{stem}.json").write_text(
                json.dumps({"affinity_probability_binary": self.score, "affinity_pred_value": -1.0}),
                encoding="utf-8",
            )
            (pred_out / f"confidence_{stem}_model_0.json").write_text(
                json.dumps({"ligand_iptm": 0.85, "complex_iplddt": 0.9}),
                encoding="utf-8",
            )
            return 0, "ok", "", 0.05, 10.0

    cache = LitmusCache(db_path=tmp_path / "mps_runner.db")
    legacy_cif = tmp_path / "legacy.cif"
    _make_pose_cif(legacy_cif)
    _seed_hashless_legacy_fold(
        cache,
        target_slug=slug,
        target_hash=thash,
        inchikey=ik,
        smiles=smi,
        pose_path=legacy_cif,
        score=0.77,
    )

    exec_cpu = _FakeBoltzExecutor(score=0.41)
    runner_cpu = LocalBoltzMPSRunner(venv_dir=venv_dir, accelerator="cpu", executor=exec_cpu)
    res_cpu = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        runner=runner_cpu,
        cache=cache,
    )
    assert res_cpu["execution_status"] == "executed_fresh"
    assert res_cpu["primary_score"] == pytest.approx(0.41)
    assert len(exec_cpu.cmds) == 1

    # Distinct MSAs with LocalBoltzMPSRunner(accelerator="gpu") hash distinctly and do NOT overwrite poses on disk.
    msa_a = tmp_path / "msa_a.a3m"
    msa_b = tmp_path / "msa_b.a3m"
    msa_a.write_text(">q\nMA\n>h1\nMA\n", encoding="utf-8")
    msa_b.write_text(">q\nMA\n>h2\nMK\n", encoding="utf-8")
    exec_gpu = _FakeBoltzExecutor(score=0.62)
    runner_gpu = LocalBoltzMPSRunner(venv_dir=venv_dir, accelerator="gpu", executor=exec_gpu)
    res_msa_a = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=msa_a,
        runner=runner_gpu,
        cache=cache,
    )
    exec_gpu.score = 0.88
    res_msa_b = fold_or_reuse_complex(
        target_slug=slug,
        target_hash=thash,
        sequence=seq,
        inchikey=ik,
        canonical_smiles=smi,
        msa_path=msa_b,
        runner=runner_gpu,
        cache=cache,
    )
    assert res_msa_a["request_hash"] != res_msa_b["request_hash"]
    assert res_msa_a["request_hash"] != res_cpu["request_hash"]
    assert res_msa_a["pose_path"] != res_msa_b["pose_path"]
    assert Path(res_msa_a["pose_path"]).exists()
    assert Path(res_msa_b["pose_path"]).exists()

    # 3. Corrupt cached primary_score (inf / -inf / str) is rejected as a cache miss.
    for idx_corrupt, corrupt_score in enumerate((float("inf"), float("-inf"), "corrupt_text")):
        c_bad = LitmusCache(db_path=tmp_path / f"corrupt_{idx_corrupt}.db")
        pose_ok = tmp_path / "valid_pose.cif"
        _make_pose_cif(pose_ok)
        stub = _StubFoldBackend(pose_path=pose_ok, score_fn=lambda _req: 0.73)
        _seed_hashless_legacy_fold(
            c_bad,
            target_slug=slug,
            target_hash=thash,
            inchikey=ik,
            smiles=smi,
            pose_path=pose_ok,
            score=0.5,
        )
        with sqlite3.connect(c_bad.db_path) as conn:
            conn.execute("UPDATE benchmark_folds SET primary_score = ?", (corrupt_score,))
            conn.commit()
        res_fresh = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=thash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=smi,
            backend=stub,
            cache=c_bad,
        )
        assert res_fresh["execution_status"] == "executed_fresh"
        assert res_fresh["primary_score"] == pytest.approx(0.73)
        assert len(stub.calls) == 1


def test_compare_cached_models_json_sanitization_order_invariance_and_xyz_parser() -> None:
    ik = _ik("CCO")
    thash = compute_target_hash(target_slug="cmp-target", sequence="MA")

    class _FakeListCache:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def list_folds_for_target(self, **_kw: Any) -> list[dict[str, Any]]:
            return list(self._rows)

    # 1. Non-Boltz backend must not fall back to affinity_probability, and non-finite scores sanitize to None.
    mixed_rows = [
        {
            "inchikey": ik,
            "smiles": "CCO",
            "model_version": "vina-1.2.5",
            "backend_name": "vina",
            "primary_score_key": "vina_affinity_kcal",
            "score_direction": "lower_is_better",
            "primary_score": None,
            "affinity_probability": 0.85,
            "preset": "full",
            "target_hash": thash,
            "source_db": "litmus_bio",
        },
        {
            "inchikey": ik,
            "smiles": "CCO",
            "model_version": "boltz-2.2.1",
            "backend_name": "boltz2",
            "primary_score_key": "affinity_probability",
            "score_direction": "higher_is_better",
            "primary_score": float("inf"),
            "affinity_probability": 0.90,
            "preset": "full",
            "target_hash": thash,
            "source_db": "litmus_bio",
        },
    ]
    cmp_out = compare_cached_models(
        target_hash=thash,
        models=["vina-1.2.5", "boltz-2.2.1"],
        cache=_FakeListCache(mixed_rows),  # type: ignore[arg-type]
    )
    json.dumps(cmp_out, allow_nan=False)
    comp_models = cmp_out["compounds"][0]["models"]
    assert comp_models["vina-1.2.5"]["primary_score"] is None
    assert comp_models["boltz-2.2.1"]["primary_score"] is None
    assert all(s["mean_raw_score"] is None for s in cmp_out["per_model_summary"])

    # 2. Case-variant presets ("Full" vs "full") and differing SMILES are strictly order-invariant.
    row_cap = {
        "inchikey": ik,
        "smiles": "OCC",
        "model_version": "boltz-2.2.1",
        "backend_name": "boltz2",
        "primary_score_key": "affinity_probability",
        "score_direction": "higher_is_better",
        "primary_score": 0.20,
        "preset": "Full",
        "target_hash": thash,
        "source_db": "litmus_bio",
    }
    row_low = {
        "inchikey": ik,
        "smiles": "CCO",
        "model_version": "boltz-2.2.1",
        "backend_name": "boltz2",
        "primary_score_key": "affinity_probability",
        "score_direction": "higher_is_better",
        "primary_score": 0.90,
        "preset": "full",
        "target_hash": thash,
        "source_db": "litmus_bio",
    }
    out_fwd = compare_cached_models(
        target_hash=thash,
        models=["boltz-2.2.1"],
        cache=_FakeListCache([row_cap, row_low]),  # type: ignore[arg-type]
    )
    out_rev = compare_cached_models(
        target_hash=thash,
        models=["boltz-2.2.1"],
        cache=_FakeListCache([row_low, row_cap]),  # type: ignore[arg-type]
    )
    assert out_fwd == out_rev

    # 3. _parse_xyz_triple rejects non-finite coordinates and blank comma slots.
    assert _parse_xyz_triple("1.5, -2.0, 3.25", "--pocket-center") == (1.5, -2.0, 3.25)
    for bad_xyz in ("nan,1,2", "inf,0,0", "-inf,1,2", "1,,2,3", "1,,3", "1,2,"):
        with pytest.raises(typer.BadParameter):
            _parse_xyz_triple(bad_xyz, "--pocket-center")


def test_geometry_strict_validators_multichain_autodetect_and_protein_water_exclusion(
    tmp_path: Path,
) -> None:
    # 1. normalize_active_site_resnums rejects bytearray, memoryview, MappingProxyType, and 0-d ndarray.
    for bad_res in (
        bytearray(b"12"),
        memoryview(b"12"),
        types.MappingProxyType({1: "a"}),
        np.array(1),
    ):
        with pytest.raises(ValueError):
            normalize_active_site_resnums(bad_res)  # type: ignore[arg-type]

    # 2. analyze_cif_binding_geometry rejects complex / numpy complex / masked / ndarray cutoffs.
    simple_cif = tmp_path / "simple.cif"
    _make_pose_cif(simple_cif)
    for bad_cutoff in (
        complex(3.5, 1.0),
        np.complex64(3.5 + 1j),
        np.complex128(3.5 + 0j),
        np.ma.masked,
        np.array([3.5]),
    ):
        with pytest.raises(ValueError):
            analyze_cif_binding_geometry(simple_cif, "CCO", hbond_dist_cutoff=bad_cutoff)  # type: ignore[arg-type]

    # 3. Auto-detect selects Ligand B even when Polymer Chain C or lowercase hoh Chain D follows it.
    dimer_cif = tmp_path / "dimer_and_hoh.cif"
    dimer_cif.write_text(
        "data_dimer\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . MET A 1 1 ? 0.000 0.000 0.000 1.00 90.00 1 MET A N 1\n"
        "ATOM 2 C CA . MET A 1 1 ? 1.458 0.000 0.000 1.00 90.00 1 MET A CA 1\n"
        "ATOM 3 C C . MET A 1 1 ? 2.009 1.420 0.000 1.00 90.00 1 MET A C 1\n"
        "ATOM 4 O O . MET A 1 1 ? 1.251 2.390 0.000 1.00 90.00 1 MET A O 1\n"
        "HETATM 5 C C1 . LIG B 2 . ? -1.500 2.300 0.000 1.00 90.00 1 LIG B C1 1\n"
        "HETATM 6 C C2 . LIG B 2 . ? -0.450 2.300 1.080 1.00 90.00 1 LIG B C2 1\n"
        "HETATM 7 O O1 . LIG B 2 . ? -1.500 2.300 -1.420 1.00 90.00 1 LIG B O1 1\n"
        "ATOM 8 N N . ALA C 3 1 ? 20.000 20.000 20.000 1.00 90.00 1 ALA C N 1\n"
        "ATOM 9 C CA . ALA C 3 1 ? 21.458 20.000 20.000 1.00 90.00 1 ALA C CA 1\n"
        "HETATM 10 O O . hoh D 4 . ? 30.000 30.000 30.000 1.00 90.00 1 hoh D O 1\n",
        encoding="utf-8",
    )
    geom_dimer = analyze_cif_binding_geometry(
        dimer_cif,
        "CCO",
        ligand_chain_id=None,
        active_site_resnums={1},
        b_factor_is_plddt=True,
    )
    assert geom_dimer.ligand_plddt == pytest.approx(90.0)
    assert geom_dimer.active_site_residues_contacted == ["MET1"]

    # 4. Crystallographic HOH water inside protein_chain_id must NOT fabricate protein H-bonds or active-site contacts,
    #    while modified amino acids (MSE) inside protein_chain_id remain included.
    water_in_prot_cif = tmp_path / "water_in_prot.cif"
    water_in_prot_cif.write_text(
        "data_water_prot\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . MET A 1 1 ? 30.000 30.000 30.000 1.00 90.00 1 MET A N 1\n"
        "ATOM 2 C CA . MET A 1 1 ? 31.458 30.000 30.000 1.00 90.00 1 MET A CA 1\n"
        "HETATM 3 O O . HOH A 2 . ? -1.500 2.300 -2.800 1.00 90.00 14 HOH A O 1\n"
        "HETATM 4 C C1 . LIG B 3 . ? -1.500 2.300 0.000 1.00 90.00 1 LIG B C1 1\n"
        "HETATM 5 C C2 . LIG B 3 . ? -0.450 2.300 1.080 1.00 90.00 1 LIG B C2 1\n"
        "HETATM 6 O O1 . LIG B 3 . ? -1.500 2.300 -1.420 1.00 90.00 1 LIG B O1 1\n",
        encoding="utf-8",
    )
    geom_hoh = analyze_cif_binding_geometry(
        water_in_prot_cif, "CCO", ligand_chain_id="B", active_site_resnums={14}
    )
    assert geom_hoh.total_hbonds == 0
    assert geom_hoh.active_site_hbonds == 0
    assert geom_hoh.active_site_heavy_contacts_4a == 0
    assert geom_hoh.active_site_residues_contacted == []

    # Modified polymer amino acid (MSE as HETATM in chain A) IS still counted as a protein residue.
    mse_cif = tmp_path / "mse_in_prot.cif"
    mse_cif.write_text(
        "data_mse_prot\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "HETATM 1 N N . MSE A 1 7 ? 0.000 0.000 0.000 1.00 90.00 7 MSE A N 1\n"
        "HETATM 2 C CA . MSE A 1 7 ? 1.458 0.000 0.000 1.00 90.00 7 MSE A CA 1\n"
        "HETATM 3 C C . MSE A 1 7 ? 2.009 1.420 0.000 1.00 90.00 7 MSE A C 1\n"
        "HETATM 4 O O . MSE A 1 7 ? 1.251 2.390 0.000 1.00 90.00 7 MSE A O 1\n"
        "HETATM 5 C C1 . LIG B 2 . ? -1.500 2.300 0.000 1.00 90.00 1 LIG B C1 1\n"
        "HETATM 6 C C2 . LIG B 2 . ? -0.450 2.300 1.080 1.00 90.00 1 LIG B C2 1\n"
        "HETATM 7 O O1 . LIG B 2 . ? -1.500 2.300 -1.420 1.00 90.00 1 LIG B O1 1\n",
        encoding="utf-8",
    )
    geom_mse = analyze_cif_binding_geometry(
        mse_cif, "CCO", ligand_chain_id="B", active_site_resnums={7}
    )
    assert geom_mse.active_site_heavy_contacts_4a > 0
    assert geom_mse.active_site_residues_contacted == ["MSE7"]


def test_external_all_target_column_alias_collisions_rejected_and_multistate_kept(
    tmp_path: Path,
) -> None:
    ik = _ik("CCO")
    req_with_uid = PredictionRequest(
        target_slug="ehmt2-set-holo",
        target_hash="h_int",
        protein_sequence="",
        inchikey=ik,
        ligand_smiles="CCO",
        output_dir=tmp_path,
        extra_params={"uniprot_id": "Q96KQ7"},
    )
    req_no_uid = PredictionRequest(
        target_slug="ehmt2-set-holo",
        target_hash="h_int",
        protein_sequence="",
        inchikey=ik,
        ligand_smiles="CCO",
        output_dir=tmp_path,
        extra_params={},
    )

    schemas_with_uid = [
        (
            "uid_slug.csv",
            f"uniprot_id,inchikey,score\nQ96KQ7,{ik},0.9\nehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "uid_hash.csv",
            f"uniprot_id,inchikey,score\nQ96KQ7,{ik},0.9\nh_int,{ik},0.1\n",
        ),
        (
            "hash_uid.csv",
            f"target_hash,inchikey,score\nh_int,{ik},0.9\nQ96KQ7,{ik},0.1\n",
        ),
        (
            "hash_slug.csv",
            f"target_hash,inchikey,score\nh_int,{ik},0.9\nehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "uid_hash_cross.csv",
            f"uniprot_id,target_hash,inchikey,score\nQ96KQ7,h_int,{ik},0.9\nehmt2-set-holo,h_ctrl,{ik},0.1\n",
        ),
        (
            "slug_uid_cross.csv",
            f"target_slug,uniprot_id,inchikey,score\nehmt2-set-holo,Q96KQ7,{ik},0.9\n15-pgdh-holo,ehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "slug_hash_cross.csv",
            f"target_slug,target_hash,inchikey,score\nehmt2-set-holo,h_int,{ik},0.9\n15-pgdh-holo,ehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "uid_partial_hash_alias.csv",
            f"uniprot_id,target_hash,inchikey,score\nQ96KQ7,h_int,{ik},0.9\nQ96KQ7,ehmt2-set-holo,{ik},0.1\n",
        ),
    ]
    for fname, body in schemas_with_uid:
        csv_p = tmp_path / fname
        csv_p.write_text(body, encoding="utf-8")
        be = ExternalImportBackend(scores_path=csv_p, model_version="v1")
        with pytest.raises(ValueError, match="Ambiguous"):
            be.predict(req_with_uid)

    # Alias collisions detectable from target_slug + target_hash also fail when uniprot_id is omitted.
    schemas_no_uid = [
        (
            "nouid_uid_slug_hash.csv",
            f"uniprot_id,inchikey,score\nehmt2-set-holo,{ik},0.9\nh_int,{ik},0.1\n",
        ),
        (
            "nouid_hash_slug.csv",
            f"target_hash,inchikey,score\nh_int,{ik},0.9\nehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "nouid_uid_hash_cross.csv",
            f"uniprot_id,target_hash,inchikey,score\nQ96KQ7,h_int,{ik},0.9\nehmt2-set-holo,h_ctrl,{ik},0.1\n",
        ),
        (
            "nouid_slug_uid_cross.csv",
            f"target_slug,uniprot_id,inchikey,score\nehmt2-set-holo,Q96KQ7,{ik},0.9\n15-pgdh-holo,ehmt2-set-holo,{ik},0.1\n",
        ),
        (
            "nouid_slug_hash_cross.csv",
            f"target_slug,target_hash,inchikey,score\nehmt2-set-holo,h_int,{ik},0.9\n15-pgdh-holo,ehmt2-set-holo,{ik},0.1\n",
        ),
    ]
    for fname, body in schemas_no_uid:
        csv_p = tmp_path / fname
        csv_p.write_text(body, encoding="utf-8")
        be = ExternalImportBackend(scores_path=csv_p, model_version="v1")
        with pytest.raises(ValueError, match="Ambiguous"):
            be.predict(req_no_uid)

    # Paired swap prediction import rejects Q96KQ7 vs ehmt2-set-holo alias collision in uniprot_id column.
    manifest = _make_approved_manifest(
        candidates=_base_candidates()[:2] + _base_candidates()[5:7]
    )
    int_slug = manifest["intended_target"]["target_slug"]
    int_uid = manifest["intended_target"]["uniprot_id"]
    ctrl_uid = manifest["control_target"]["uniprot_id"]
    flip_csv = tmp_path / "paired_uid_collision.csv"
    lines = ["uniprot_id,inchikey,score"]
    for idx, cand in enumerate(manifest["candidates"]):
        lines.append(f"{int_uid},{cand['inchikey']},0.95")
        if idx == 0:
            lines.append(f"{int_slug},{cand['inchikey']},0.05")
        lines.append(f"{ctrl_uid},{cand['inchikey']},0.20")
    flip_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    be_flip = ExternalImportBackend(scores_path=flip_csv, model_version="v1")
    with pytest.raises(ValueError, match="Ambiguous"):
        be_flip.build_paired_swap_predictions(manifest)

    # Multi-state same-UniProt apo/holo table with 4 target columns remains 100% preserved.
    ms_4col = tmp_path / "multistate_4col.csv"
    ms_4col.write_text(
        "target,target_slug,uniprot_id,target_hash,inchikey,score\n"
        f"P15428,15-pgdh-apo,P15428,h_apo,{ik},0.35\n"
        f"P15428,15-pgdh-holo,P15428,h_holo,{ik},0.85\n",
        encoding="utf-8",
    )
    be_ms = ExternalImportBackend(scores_path=ms_4col, model_version="v1")
    res_apo = be_ms.predict(
        PredictionRequest(
            target_slug="15-pgdh-apo",
            target_hash="h_apo",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"uniprot_id": "P15428"},
        )
    )
    res_holo = be_ms.predict(
        PredictionRequest(
            target_slug="15-pgdh-holo",
            target_hash="h_holo",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles="CCO",
            output_dir=tmp_path,
            extra_params={"uniprot_id": "P15428"},
        )
    )
    assert res_apo.primary_score == pytest.approx(0.35)
    assert res_holo.primary_score == pytest.approx(0.85)


def test_external_smi_headerless_tab_empty_score_and_header_detection(tmp_path: Path) -> None:
    # 1. Headerless tab-delimited .smi with empty trailing score fails closed instead of using numeric ID as score.
    blank_trail_cases = [
        ("blank_score_cid.smi", "CCO\t727424\t\nCCC\t727425\t0.85\n"),
        ("blank_score_spaces.smi", "CCO\t727424\t   \n"),
        ("blank_score_2col.smi", "CCO\t\n"),
        ("blank_score_cxsmiles_tab.smi", "CCO\t|a:0|\t727424\t\n"),
        ("too_many_tab_cols.smi", "CCO\t727424\t0.85\textra\n"),
        ("leading_cxsmiles_tab.smi", "|a:0|\tCCO\t0.85\n"),
        ("unterminated_cxsmiles_tab.smi", "CCO\t|a:0\t0.85\n"),
        ("missing_score_cxsmiles_tab.smi", "CCO\t|a:0|\n"),
    ]
    for fname, content in blank_trail_cases:
        smi_p = tmp_path / fname
        smi_p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            ExternalImportBackend(scores_path=smi_p, model_version="v1")

    # Valid tab-delimited headerless .smi with CXSMILES cells parses cleanly.
    cx_tab_ok = tmp_path / "cx_tab_ok.smi"
    cx_tab_ok.write_text(
        "CCO\t|a:0|\t727424\t0.85\n"
        "CCC |a:0, 1|\t727425\t0.42\n",
        encoding="utf-8",
    )
    be_cx = ExternalImportBackend(scores_path=cx_tab_ok, model_version="v1")
    assert be_cx._records[("", _ik("CCO"))].primary_score == pytest.approx(0.85)
    assert be_cx._records[("", _ik("CCO"))].id_fields["id"] == "727424"
    assert be_cx._records[("", _ik("CCC"))].primary_score == pytest.approx(0.42)
    assert be_cx._records[("", _ik("CCC"))].id_fields["id"] == "727425"

    # 2. Valid headered .smi files containing column names like true/false/na/none/null parse cleanly.
    valid_header_cases = [
        ("hdr_4col_true_tab.smi", "smiles\tid\tscore\ttrue\nCCO\tm1\t0.85\t1\n"),
        ("hdr_3col_true_tab.smi", "smiles\tscore\ttrue\nCCO\t0.85\t1\n"),
        ("hdr_4col_na_tab.smi", "id\tsmiles\tscore\tna\nm1\tCCO\t0.85\t3\n"),
        ("hdr_4col_null_tab.smi", "batch_code\tsmiles\tscore\tnull\nB1\tCCO\t0.85\t0\n"),
        ("hdr_4col_null_ws.smi", "batch_code smiles score null\nB1 CCO 0.85 0\n"),
        ("hdr_3col_false_ws.smi", "smiles score false\nCCO 0.85 0\n"),
        ("hdr_3col_none_ws.smi", "smiles score none\nCCO 0.85 0\n"),
        ("hdr_3col_custom_first_tab.smi", "batch_code\tsmiles\tscore\nB1\tCCO\t0.85\n"),
    ]
    for fname, content in valid_header_cases:
        smi_p = tmp_path / fname
        smi_p.write_text(content, encoding="utf-8")
        be_ok = ExternalImportBackend(scores_path=smi_p, model_version="v1")
        assert len(be_ok._records) == 1, fname
        assert be_ok._records[("", _ik("CCO"))].primary_score == pytest.approx(0.85), fname

    # 3. Corrupt headerless rows and header-only .smi files fail closed with ValueError.
    corrupt_cases = [
        ("corrupt_nan.smi", "CCO score NaN\n"),
        ("corrupt_tab_blank.smi", "CCO\tscore\t   \n"),
        ("corrupt_2row_ws.smi", "CCO smiles score\nCCC CCO 0.85\n"),
        ("corrupt_2row_tab.smi", "CCO\tsmiles\tscore\nCCC\tCCO\t0.85\n"),
        ("corrupt_2row_cx_ws.smi", "CCO |a:0| smiles score\nCCC |a:0| CCO 0.85\n"),
        ("corrupt_2row_cx_tab.smi", "CCO\t|a:0|\tsmiles\tscore\nCCC\t|a:0|\tCCO\t0.85\n"),
        ("header_only_tab.smi", "smiles\tscore\n"),
        ("header_only_ws.smi", "smiles score\n"),
    ]
    for fname, content in corrupt_cases:
        smi_p = tmp_path / fname
        smi_p.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            ExternalImportBackend(scores_path=smi_p, model_version="v1")


def test_cli_score_swap_distinct_score_cols_and_intended_only_decoy_no_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "evaluate_paired_swap",
        functools.partial(evaluate_paired_swap, n_boot=20, n_perm=20),
    )
    manifest = _make_approved_manifest(
        candidates=_base_candidates()[:2] + _base_candidates()[5:7]
    )
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    preds_csv = tmp_path / "preds_prob_score.csv"
    lines = ["id,inchikey,prob_int,score,aff_a"]
    for idx, cand in enumerate(manifest["candidates"]):
        si = 0.88 + 0.01 * idx if cand["label"] == 1 else 0.12 + 0.01 * idx
        sc = 0.25 + 0.01 * idx
        lines.append(f"{cand['id']},{cand['inchikey']},{si:.3f},{sc:.3f},{-1.5 + 0.1 * idx:.2f}")
    preds_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Identical --score-intended-col / --score-control-col must fail with exit code 2.
    res_same_score = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_csv),
            "--score-intended-col",
            "score",
            "--score-control-col",
            "score",
            "--json",
        ],
    )
    assert res_same_score.exit_code == 2
    assert "distinct columns" in res_same_score.output.lower()

    # Identical --affinity-intended-col / --affinity-control-col must fail in CLI and SDK.
    res_same_aff = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_csv),
            "--score-intended-col",
            "prob_int",
            "--score-control-col",
            "score",
            "--affinity-intended-col",
            "aff_a",
            "--affinity-control-col",
            "aff_a",
            "--json",
        ],
    )
    assert res_same_aff.exit_code == 2
    assert "distinct columns" in res_same_aff.output.lower()

    with pytest.raises(ValueError, match="distinct columns"):
        evaluate_paired_swap(
            manifest,
            [
                {
                    "id": c["id"],
                    "inchikey": c["inchikey"],
                    "score_intended": 0.9 if c["label"] == 1 else 0.1,
                    "score_control": 0.2,
                    "aff_a": -1.0,
                }
                for c in manifest["candidates"]
            ],
            affinity_intended_col="aff_a",
            affinity_control_col="aff_a",
            n_boot=20,
            n_perm=20,
        )

    # Intended-only decoy table (smiles,score) with --score-control-col score must NOT alias into score_control.
    decoys_intended_only = tmp_path / "decoys_intended_only.csv"
    decoys_intended_only.write_text(
        "smiles,score\n"
        + "\n".join(f"{smi},{0.05 + 0.02 * idx:.3f}" for idx, smi in enumerate(_DECOY_SMILES))
        + "\n",
        encoding="utf-8",
    )
    res_no_alias = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_csv),
            "--score-intended-col",
            "prob_int",
            "--score-control-col",
            "score",
            "--calibration-decoys",
            str(decoys_intended_only),
            "--json",
        ],
    )
    assert res_no_alias.exit_code == 0, res_no_alias.output
    cal_no_alias = json.loads(res_no_alias.stdout)["calibration_table"]
    assert cal_no_alias["oos_decoy_deck"]["has_paired_control_scores"] is False
    assert cal_no_alias["linear_delta_z"]["z_control_calibration_source"] == "in_sample_panel_inactives"

    # Paired decoy table (smiles,score,score_control) still resolves distinct score_control cleanly.
    decoys_paired = tmp_path / "decoys_paired.csv"
    decoys_paired.write_text(
        "smiles,score,score_control\n"
        + "\n".join(
            f"{smi},{0.05 + 0.02 * idx:.3f},{0.18 + 0.03 * idx:.3f}"
            for idx, smi in enumerate(_DECOY_SMILES)
        )
        + "\n",
        encoding="utf-8",
    )
    res_paired = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(m_path),
            "-p",
            str(preds_csv),
            "--score-intended-col",
            "prob_int",
            "--score-control-col",
            "score",
            "--calibration-decoys",
            str(decoys_paired),
            "--json",
        ],
    )
    assert res_paired.exit_code == 0, res_paired.output
    cal_paired = json.loads(res_paired.stdout)["calibration_table"]
    assert cal_paired["oos_decoy_deck"]["has_paired_control_scores"] is True
    assert cal_paired["linear_delta_z"]["z_control_calibration_source"] == "out_of_sample_decoy_deck"


def test_cli_swap_plan_reserved_cols_markup_escape_and_corrupt_target_spec_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_mod,
        "evaluate_paired_swap",
        functools.partial(evaluate_paired_swap, n_boot=20, n_perm=20),
    )
    # 1. Reserved --smiles-col / --id-col collisions must fail closed with exit code 2.
    smi_label_csv = tmp_path / "smi_in_label.csv"
    smi_label_csv.write_text(
        "id,y,label,group,cluster,_structure_warnings,_primary_id_col,_primary_smiles_col,custom_smi\n"
        + "\n".join(
            f"C{idx},{lbl},{smi},{smi},{smi},{smi},P{idx},S{idx},{smi}"
            for idx, (smi, lbl) in enumerate(_PANEL_SMILES[:4], 1)
        )
        + "\n",
        encoding="utf-8",
    )
    for bad_smi_col in (
        "label",
        "group",
        "cluster",
        "_structure_warnings",
        "_primary_id_col",
        "_primary_smiles_col",
        "y",
    ):
        res_bad_smi = _CLI.invoke(
            cli_mod.app,
            [
                "swap-plan",
                "-i",
                str(smi_label_csv),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "--label-col",
                "y",
                "--smiles-col",
                bad_smi_col,
                "--skip-pdb-check",
                "--skip-reciprocal-check",
                "--json",
            ],
        )
        assert res_bad_smi.exit_code == 2, bad_smi_col

    for bad_id_col in ("_structure_warnings", "_primary_id_col", "_primary_smiles_col", "custom_smi"):
        res_bad_id = _CLI.invoke(
            cli_mod.app,
            [
                "swap-plan",
                "-i",
                str(smi_label_csv),
                "--intended-uniprot",
                "Q96KQ7",
                "--control-uniprot",
                "P15428",
                "--label-col",
                "y",
                "--smiles-col",
                "custom_smi",
                "--id-col",
                bad_id_col,
                "--skip-pdb-check",
                "--skip-reciprocal-check",
                "--json",
            ],
        )
        assert res_bad_id.exit_code == 2, bad_id_col

    # 2. Rich markup characters in UniProt IDs and manifest_status render cleanly in swap-plan & score-swap.
    simple_csv = tmp_path / "simple_markup.csv"
    simple_csv.write_text(
        "id,smiles,label\n"
        + "\n".join(
            f"M{idx},{smi},{lbl}"
            for idx, (smi, lbl) in enumerate(_PANEL_SMILES[:2] + _PANEL_SMILES[5:7], 1)
        )
        + "\n",
        encoding="utf-8",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            swap_mod,
            "resolve_target_for_swap",
            lambda uid, **kw: (None, f"offline_stub:{uid}"),
        )
        res_plan_mk = _CLI.invoke(
            cli_mod.app,
            [
                "swap-plan",
                "-i",
                str(simple_csv),
                "--intended-uniprot",
                "[/]",
                "--control-uniprot",
                "[/bold]",
                "--skip-pdb-check",
                "--skip-reciprocal-check",
            ],
        )
    assert res_plan_mk.exit_code == 0, res_plan_mk.output
    assert "[/]" in res_plan_mk.output

    manifest_mk = _make_approved_manifest(
        candidates=_base_candidates()[:2] + _base_candidates()[5:7]
    )
    manifest_mk["status"] = "[/bold yellow]"
    manifest_mk["intended_target"]["uniprot_id"] = "[/]"
    manifest_mk["control_target"]["uniprot_id"] = "[/bold]"
    manifest_mk["manifest_sha256"] = compute_manifest_sha256(manifest_mk)
    mk_path = tmp_path / "manifest_markup.json"
    mk_path.write_text(json.dumps(manifest_mk), encoding="utf-8")

    preds_mk = tmp_path / "preds_markup.csv"
    preds_mk.write_text(
        "id,inchikey,score_intended,score_control\n"
        + "\n".join(
            f"{c['id']},{c['inchikey']},{0.9 if c['label'] == 1 else 0.1},0.2"
            for c in manifest_mk["candidates"]
        )
        + "\n",
        encoding="utf-8",
    )
    res_score_mk = _CLI.invoke(
        cli_mod.app,
        [
            "score-swap",
            "-m",
            str(mk_path),
            "-p",
            str(preds_mk),
            "--allow-exploratory",
        ],
    )
    assert res_score_mk.exit_code == 0, res_score_mk.output
    assert "[/]" in res_score_mk.output
    assert "[/bold yellow]" in res_score_mk.output

    # 3. Corrupt bundled target_specs.json (null/whitespace/non-str sequence) falls back to cache,
    #    and valid bundled target_specs normalizes whitespace target_name/gene cleanly.
    cache = LitmusCache(db_path=tmp_path / "target_fallback.db")
    cache.set_json(
        "uniprot_swap_target_v1",
        "uniprot_seq_v1:Q9YYYY",
        {"sequence": "MKTLL", "target_name": "GoodCachedName"},
    )
    for idx, bad_entry in enumerate(
        (
            {"uniprot_id": "Q9YYYY", "sequence": None},
            {"uniprot_id": "Q9YYYY", "sequence": "   "},
            {"uniprot_id": "Q9YYYY", "sequence": 12345},
            {"uniprot_id": "Q9YYYY"},
        )
    ):
        bad_spec_path = tmp_path / f"bad_specs_{idx}.json"
        bad_spec_path.write_text(json.dumps({"s1": bad_entry}), encoding="utf-8")
        monkeypatch.setattr(swap_mod, "resolve_target_specs_path", lambda p=bad_spec_path: p)
        spec_fb, err_fb = resolve_target_for_swap("Q9YYYY", cache=cache)
        assert err_fb is None
        assert spec_fb is not None
        assert spec_fb["source"] == "uniprot_rest_cached"
        assert spec_fb["sequence_length"] == 5
        assert spec_fb["target_name"] == "GoodCachedName"

    norm_spec_path = tmp_path / "norm_specs.json"
    norm_spec_path.write_text(
        json.dumps(
            {
                "t1": {
                    "uniprot_id": " Q9XXXX ",
                    "sequence": " MKTLL ",
                    "target_name": "   ",
                    "gene": "  MYGENE  ",
                },
                "t2": {
                    "uniprot_id": "Q9WWWW",
                    "sequence": "MKTLL",
                    "target_name": "   ",
                    "gene": "   ",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(swap_mod, "resolve_target_specs_path", lambda: norm_spec_path)
    spec_gene, err_gene = resolve_target_for_swap("Q9XXXX", cache=cache)
    assert err_gene is None and spec_gene is not None
    assert spec_gene["source"] == "bundled_target_specs"
    assert spec_gene["sequence_length"] == 5
    assert spec_gene["target_name"] == "MYGENE"

    spec_uid, err_uid = resolve_target_for_swap("Q9WWWW", cache=cache)
    assert err_uid is None and spec_uid is not None
    assert spec_uid["source"] == "bundled_target_specs"
    assert spec_uid["target_name"] == "Q9WWWW"


def test_score_swap_cli_preserves_affinity_columns_named_score_intended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI score-swap must not overwrite continuous affinity columns named score_intended/score_control."""
    specs = tmp_path / "specs.json"
    specs.write_text(
        json.dumps(
            {
                "t1": {"uniprot_id": "Q9XXXX", "sequence": "MKTLL", "cofactors": []},
                "t2": {"uniprot_id": "Q9WWWW", "sequence": "MAAAA", "cofactors": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(swap_mod, "resolve_target_specs_path", lambda: specs)
    monkeypatch.setattr(
        cli_mod,
        "evaluate_paired_swap",
        functools.partial(cli_mod.evaluate_paired_swap, n_boot=20, n_perm=50),
    )
    cands = [
        {"id": "A1", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "label": 1},
        {"id": "A2", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": 1},
        {"id": "A3", "smiles": "CN1CCC[C@H]1c2cccnc2", "label": 1},
        {"id": "I1", "smiles": "Cc1ccc(C(=O)O)cc1", "label": 0},
        {"id": "I2", "smiles": "O=C(O)c1ccccc1O", "label": 0},
        {"id": "I3", "smiles": "CCOc1ccccc1C(=O)O", "label": 0},
    ]
    manifest = build_swap_manifest(
        cands,
        intended_uniprot="Q9XXXX",
        control_uniprot="Q9WWWW",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        max_protein_blind_auc=1.0,
        prop_null_tol=0.5,
        n_boot=20,
    )
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    prob_i = [0.95, 0.90, 0.85, 0.20, 0.15, 0.10]
    prob_c = [0.50, 0.45, 0.40, 0.50, 0.45, 0.40]
    aff_i = [-11.0, -10.5, -10.0, -5.0, -4.5, -4.0]
    aff_c = [-6.0, -5.9, -5.8, -6.0, -5.9, -5.8]

    for ai_name, ac_name in (
        ("score_intended", "score_control"),
        ("SCORE_INTENDED", "SCORE_CONTROL"),
        ("score_intended", "aff_c"),
    ):
        p_path = tmp_path / f"preds_{ai_name}_{ac_name}.csv"
        lines = [f"id,inchikey,prob_int,prob_ctrl,{ai_name},{ac_name}"]
        for idx, c in enumerate(manifest["candidates"]):
            lines.append(
                f"{c['id']},{c['inchikey']},{prob_i[idx]},{prob_c[idx]},{aff_i[idx]},{aff_c[idx]}"
            )
        p_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = _CLI.invoke(
            cli_mod.app,
            [
                "score-swap",
                "-m",
                str(m_path),
                "-p",
                str(p_path),
                "--score-intended-col",
                "prob_int",
                "--score-control-col",
                "prob_ctrl",
                "--affinity-intended-col",
                ai_name,
                "--affinity-control-col",
                ac_name,
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.stdout)
        cac = payload["continuous_affinity_comparison"]
        assert cac["affinity_intended_col"] == ai_name
        assert cac["affinity_control_col"] == ac_name
        assert cac["intended_median_pos_raw_affinity"] == pytest.approx(-10.5)
        assert cac["control_median_pos_raw_affinity"] == pytest.approx(-5.9)
        assert cac["intended_roc_auc"]["estimate"] == pytest.approx(1.0)
        assert cac["paired_delta_auc"]["delta_a_minus_b"] == pytest.approx(0.5)


def test_external_smi_header_word_collision_cxsmiles_and_mixed_delimiter(
    tmp_path: Path,
) -> None:
    """Headered SMILES-like words stay valid; 1-atom/CXSMILES/mixed-tab corrupt files fail closed; mixed IDs stay intact."""
    for word in ("NO", "POS", "BIN", "CON", "IC", "CO", "CN"):
        for sep, tag in (("\t", "tab"), (" ", "sp")):
            p = tmp_path / f"hdr_{word}_{tag}.smi"
            p.write_text(f"{word}{sep}smiles{sep}score\n1{sep}CCO{sep}0.85\n", encoding="utf-8")
            be = ExternalImportBackend(scores_path=p, model_version="v1")
            rec = be._records_by_ik["LFQSCWFLJHTTHZ-UHFFFAOYSA-N"][0]
            assert rec.primary_score == pytest.approx(0.85)

    for idx, content in enumerate(
        (
            "C |a:0| smiles score\nCCC CCO 0.85\n",
            "[Fe] |a:0| smiles score\nCCC CCO 0.85\n",
            "[Fe] smiles score\nCCC CCO 0.85\n",
            "[CH4] smiles score\nCCC CCO 0.85\n",
            "C smiles score\nCCC CCO 0.85\n",
            "bad_smi smiles\tscore\nCCC\tCCO\t0.85\n",
            "CCO\t727424\t|a:0|\t0.85\n",
            "CCO 727424 |a:0| 0.85\n",
            "CCO\t|a:0|\t|b:1|\t0.85\n",
            "CCO |a:0| |b:1| 0.85\n",
        )
    ):
        bad = tmp_path / f"corrupt_{idx}.smi"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            ExternalImportBackend(scores_path=bad, model_version="v1")

    mixed = tmp_path / "mixed_id_tab.smi"
    mixed.write_text("CCO 727424\t0.85\nCCC 727425\t0.25\n", encoding="utf-8")
    be_mixed = ExternalImportBackend(scores_path=mixed, model_version="v1")
    rec_mixed = be_mixed._records_by_ik["LFQSCWFLJHTTHZ-UHFFFAOYSA-N"][0]
    assert rec_mixed.id_fields == {"id": "727424"}
    assert rec_mixed.primary_score == pytest.approx(0.85)

    mixed_cx = tmp_path / "mixed_cx_id_tab.smi"
    mixed_cx.write_text("CCO |a:0| 727424\t0.85\n", encoding="utf-8")
    be_mixed_cx = ExternalImportBackend(scores_path=mixed_cx, model_version="v1")
    rec_cx = be_mixed_cx._records_by_ik["LFQSCWFLJHTTHZ-UHFFFAOYSA-N"][0]
    assert rec_cx.id_fields == {"id": "727424"}
    assert rec_cx.primary_score == pytest.approx(0.85)


def test_runner_manifest_target_normalization_and_rich_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner target resolution matches swap_workflow stripping/validation and Rich output escapes markup."""
    from litmus_bio.benchmark import runner as runner_mod
    from litmus_bio.benchmark.runner import (
        _resolve_manifest_target_inputs,
        run_swap_manifest_with_backend,
    )

    cands = [
        {"id": "C1", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "label": 1},
        {"id": "C2", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "label": 1},
        {"id": "C3", "smiles": "Cc1ccc(C(=O)O)cc1", "label": 0},
        {"id": "C4", "smiles": "O=C(O)c1ccccc1O", "label": 0},
    ]

    specs_seq = tmp_path / "specs_seq.json"
    specs_seq.write_text(
        json.dumps(
            {
                "t1": {"uniprot_id": " Q9XXXX ", "sequence": " MKTLL ", "cofactors": []},
                "t2": {"uniprot_id": "Q9WWWW", "sequence": "MAAAA", "cofactors": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(swap_mod, "resolve_target_specs_path", lambda: specs_seq)
    monkeypatch.setattr(runner_mod, "resolve_target_specs_path", lambda: specs_seq)

    manifest = build_swap_manifest(
        cands,
        intended_uniprot="Q9XXXX",
        control_uniprot="Q9WWWW",
        check_pdb_leakage=False,
        check_reciprocal_provenance=False,
        max_protein_blind_auc=1.0,
        prop_null_tol=0.5,
        n_boot=20,
    )
    assert manifest["status"] == "APPROVED_FOR_FOLDING"
    scores_csv = tmp_path / "scores.csv"
    scores_csv.write_text(
        "uniprot_id,inchikey,score\n"
        + "\n".join(
            f"Q9XXXX,{c['inchikey']},0.9\nQ9WWWW,{c['inchikey']},0.1"
            for c in manifest["candidates"]
        )
        + "\n",
        encoding="utf-8",
    )
    be = ExternalImportBackend(scores_path=scores_csv, model_version="[/]")
    run_res = run_swap_manifest_with_backend(
        manifest,
        backend=be,
        cache=LitmusCache(db_path=tmp_path / "run.db"),
    )
    assert run_res["execution_counts"]["n_candidates"] == 4

    resolved = _resolve_manifest_target_inputs(
        manifest["intended_target"], "intended", cache=LitmusCache(db_path=tmp_path / "res.db")
    )
    assert resolved["sequence"] == "MKTLL"

    # Corrupt target_specs.json entries must fall back to uniprot_swap_target_v1 cache
    cache_c = LitmusCache(db_path=tmp_path / "fallback.db")
    cache_c.set_json(
        "uniprot_swap_target_v1",
        "uniprot_seq_v1:Q9YYYY",
        {"sequence": "MKTLL", "target_name": "Good"},
    )
    for bad_seq in ("   ", 12345):
        specs_bad = tmp_path / f"specs_bad_{str(bad_seq).strip() or 'ws'}.json"
        specs_bad.write_text(
            json.dumps({"s1": {"uniprot_id": "Q9YYYY", "sequence": bad_seq, "cofactors": []}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(runner_mod, "resolve_target_specs_path", lambda p=specs_bad: p)
        res_bad = _resolve_manifest_target_inputs(
            {"uniprot_id": "Q9YYYY", "target_slug": "q9yyyy-uniprot", "cofactors": []},
            "intended",
            cache=cache_c,
        )
        assert res_bad["sequence"] == "MKTLL"

    # Non-JSON benchmark run with closing Rich markup must not raise MarkupError
    m_path = tmp_path / "m_rich.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(runner_mod, "resolve_target_specs_path", lambda: specs_seq)
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cli_cache"))
    cli_res = _CLI.invoke(
        cli_mod.app,
        [
            "benchmark",
            "run",
            "--manifest",
            str(m_path),
            "--backend",
            "external",
            "--scores-csv",
            str(scores_csv),
            "--model-version",
            "[/]",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output

