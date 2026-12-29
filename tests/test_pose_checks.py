"""Offline deterministic tests for 3D pose physics, stereochemistry, and covalent diagnostics."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import gemmi
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.chem.cif_pose import load_pose_complex
from litmus_bio.chem.pose_checks import (
    PosePlausibilityReport,
    check_pose_plausibility,
)
from litmus_bio.mcp_server import mcp

EXPECTED_10_CHECKS = [
    "smiles_connectivity_preserved",
    "tetrahedral_chirality_preserved",
    "double_bond_stereo_preserved",
    "bond_lengths_within_bounds",
    "bond_angles_within_bounds",
    "aromatic_ring_planarity",
    "internal_steric_clashes",
    "protein_steric_clashes",
    "cofactor_metal_water_clashes",
    "ligand_internal_strain_ok",
]


def _embed_clean_heavy_mol(smiles: str, *, seed: int = 42) -> Chem.Mol:
    mol_h = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    cid = AllChem.EmbedMolecule(mol_h, params)
    assert cid == 0
    AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=500)
    no_h = Chem.RemoveHs(mol_h)
    no_h.GetConformer(0).Set3D(True)
    Chem.AssignStereochemistryFrom3D(no_h)
    return no_h


def _make_receptor_structure(
    *,
    protein_atoms: list[tuple[str, str, int, str, str, tuple[float, float, float]]] | None = None,
    hetero_atoms: list[tuple[str, str, int, str, str, tuple[float, float, float]]] | None = None,
    ligand_mol: Chem.Mol | None = None,
    ligand_chain: str = "B",
    ligand_resname: str = "LIG",
    ligand_seqnum: int = 1,
    reverse_ligand_atoms: bool = False,
    b_iso: float = 0.88,
) -> gemmi.Structure:
    st = gemmi.Structure()
    st.name = "SYNTH"
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {}

    def _get_chain(cname: str) -> gemmi.Chain:
        if cname not in chains:
            chains[cname] = gemmi.Chain(cname)
        return chains[cname]

    default_prot = protein_atoms if protein_atoms is not None else [
        ("A", "ALA", 10, "N", "N", (25.0, 0.0, 0.0)),
        ("A", "ALA", 10, "CA", "C", (26.4, 0.0, 0.0)),
        ("A", "ALA", 10, "C", "C", (27.2, 1.2, 0.0)),
        ("A", "ALA", 10, "O", "O", (28.4, 1.2, 0.0)),
    ]

    res_order: list[tuple[str, tuple[str, str, int, str]]] = []
    res_map: dict[tuple[str, str, int, str], gemmi.Residue] = {}
    serial = 1
    for cname, rname, rnum, aname, elem, xyz in default_prot:
        key = (cname, rname, rnum, "A")
        if key not in res_map:
            res = gemmi.Residue()
            res.name = rname
            res.het_flag = "A"
            res.seqid = gemmi.SeqId(str(rnum))
            res_map[key] = res
            res_order.append((cname, key))
        ga = gemmi.Atom()
        ga.serial = serial
        serial += 1
        ga.name = aname
        ga.element = gemmi.Element(elem)
        ga.pos = gemmi.Position(*xyz)
        ga.occ = 1.0
        ga.b_iso = 25.0
        res_map[key].add_atom(ga)

    for cname, rname, rnum, aname, elem, xyz in hetero_atoms or []:
        key = (cname, rname, rnum, "H")
        if key not in res_map:
            res = gemmi.Residue()
            res.name = rname
            res.het_flag = "H"
            res.seqid = gemmi.SeqId(str(rnum))
            res_map[key] = res
            res_order.append((cname, key))
        ga = gemmi.Atom()
        ga.serial = serial
        serial += 1
        ga.name = aname
        ga.element = gemmi.Element(elem)
        ga.pos = gemmi.Position(*xyz)
        ga.occ = 1.0
        ga.b_iso = 20.0
        res_map[key].add_atom(ga)

    for cname, key in res_order:
        _get_chain(cname).add_residue(res_map[key])

    if ligand_mol is not None:
        conf = ligand_mol.GetConformer(0)
        lres = gemmi.Residue()
        lres.name = ligand_resname
        lres.het_flag = "H"
        lres.seqid = gemmi.SeqId(str(ligand_seqnum))
        atom_indices = list(range(ligand_mol.GetNumAtoms()))
        if reverse_ligand_atoms:
            atom_indices.reverse()
        for idx in atom_indices:
            atom = ligand_mol.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() <= 1:
                continue
            pos = conf.GetAtomPosition(idx)
            ga = gemmi.Atom()
            ga.serial = serial
            serial += 1
            ga.name = f"{atom.GetSymbol()}{idx + 1}"
            ga.element = gemmi.Element(atom.GetSymbol())
            ga.pos = gemmi.Position(float(pos.x), float(pos.y), float(pos.z))
            ga.occ = 1.0
            ga.b_iso = b_iso
            lres.add_atom(ga)
        _get_chain(ligand_chain).add_residue(lres)

    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    return st


def _write_cif(st: gemmi.Structure, path: Path) -> Path:
    st.make_mmcif_document().write_file(str(path))
    return path


def _write_pdb(st: gemmi.Structure, path: Path) -> Path:
    st.write_pdb(str(path))
    return path


def _write_sdf(mols: list[Chem.Mol], path: Path) -> Path:
    if path.name.endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            writer = Chem.SDWriter(fh)
            for m in mols:
                writer.write(m)
            writer.close()
    else:
        writer = Chem.SDWriter(str(path))
        for m in mols:
            writer.write(m)
        writer.close()
    return path


def _status_by_name(report: PosePlausibilityReport) -> dict[str, str]:
    return {c.name: c.status for c in report.checks}


def test_clean_etkdg_cif_pose_passes_all_10_checks(tmp_path: Path) -> None:
    smiles = "C[C@H](O)c1ccc(-c2cccnc2)cc1"
    lig = _embed_clean_heavy_mol(smiles)
    st = _make_receptor_structure(ligand_mol=lig)
    cif_path = _write_cif(st, tmp_path / "clean_pose.cif")

    report = check_pose_plausibility(cif_path, smiles)
    assert [c.name for c in report.checks] == EXPECTED_10_CHECKS
    assert report.overall_passed is True
    assert report.checks_passed == 10
    assert report.checks_failed == 0
    assert report.checks_skipped == 0
    assert report.mean_ligand_plddt is None
    assert report.geometry is not None

    report_opt_in = check_pose_plausibility(cif_path, smiles, b_factor_is_plddt=True)
    assert report_opt_in.mean_ligand_plddt == 88.0


def test_flipped_r_to_s_enantiomer_fails_tetrahedral_chirality(tmp_path: Path) -> None:
    r_smiles = "C[C@@H](F)c1ccccc1"
    lig = _embed_clean_heavy_mol(r_smiles)
    # Mirror x -> -x to invert (R) into (S) while keeping all bond lengths/angles/planarity ideal
    conf = lig.GetConformer(0)
    for idx in range(lig.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(-p.x, p.y, p.z))

    cif_path = _write_cif(_make_receptor_structure(ligand_mol=lig), tmp_path / "flipped_s.cif")
    report = check_pose_plausibility(cif_path, r_smiles)
    statuses = _status_by_name(report)
    assert statuses["smiles_connectivity_preserved"] == "PASS"
    assert statuses["tetrahedral_chirality_preserved"] == "FAIL"
    assert report.overall_passed is False
    assert report.checks_failed == 1


def test_cxsmiles_enhanced_and_relative_stereo_centers_are_skipped(tmp_path: Path) -> None:
    r_smiles = "C[C@@H](F)c1ccccc1"
    lig = _embed_clean_heavy_mol(r_smiles)
    conf = lig.GetConformer(0)
    for idx in range(lig.GetNumAtoms()):
        p = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, Point3D(-p.x, p.y, p.z))
    cif_path = _write_cif(_make_receptor_structure(ligand_mol=lig), tmp_path / "racemic_pose.cif")

    for cx_query in (
        "C[C@@H](F)c1ccccc1 |&1:1|",
        "C[C@@H](F)c1ccccc1 |o1:1|",
        "C[C@@H](F)c1ccccc1 |r|",
    ):
        rep = check_pose_plausibility(cif_path, cx_query)
        assert _status_by_name(rep)["tetrahedral_chirality_preserved"] == "PASS"
        assert rep.overall_passed is True


def test_double_bond_e_vs_z_flip_fails_double_bond_stereo(tmp_path: Path) -> None:
    z_smiles = r"C/C=C\c1ccccc1"
    e_smiles = "C/C=C/c1ccccc1"
    z_lig = _embed_clean_heavy_mol(z_smiles)
    cif_path = _write_cif(_make_receptor_structure(ligand_mol=z_lig), tmp_path / "z_alkene.cif")

    rep_ok = check_pose_plausibility(cif_path, z_smiles)
    assert _status_by_name(rep_ok)["double_bond_stereo_preserved"] == "PASS"
    assert rep_ok.overall_passed is True

    rep_flip = check_pose_plausibility(cif_path, e_smiles)
    assert _status_by_name(rep_flip)["double_bond_stereo_preserved"] == "FAIL"
    assert rep_flip.overall_passed is False


def test_stretched_2_1_angstrom_cc_bond_fails_bond_lengths(tmp_path: Path) -> None:
    smiles = "Cc1ccc(=O)n(-c2ccccc2)c1"
    lig = _embed_clean_heavy_mol(smiles)
    # Stretch the exocyclic methyl C0-C1 bond to 2.10 A
    conf = lig.GetConformer(0)
    p0 = np.array([conf.GetAtomPosition(0).x, conf.GetAtomPosition(0).y, conf.GetAtomPosition(0).z])
    p1 = np.array([conf.GetAtomPosition(1).x, conf.GetAtomPosition(1).y, conf.GetAtomPosition(1).z])
    vec = (p0 - p1) / np.linalg.norm(p0 - p1) * 2.10
    new_p0 = p1 + vec
    conf.SetAtomPosition(0, Point3D(float(new_p0[0]), float(new_p0[1]), float(new_p0[2])))

    # Also reverse ligand atom ordering in CIF to exercise non-canonical atom-order extraction
    cif_path = _write_cif(
        _make_receptor_structure(ligand_mol=lig, reverse_ligand_atoms=True),
        tmp_path / "stretched_cc.cif",
    )
    report = check_pose_plausibility(cif_path, smiles)
    statuses = _status_by_name(report)
    assert statuses["smiles_connectivity_preserved"] == "PASS"
    assert statuses["bond_lengths_within_bounds"] == "FAIL"
    assert report.overall_passed is False


def test_collapsed_bond_angle_fails_bond_angles(tmp_path: Path) -> None:
    smiles = "CCCc1ccccc1"
    lig = _embed_clean_heavy_mol(smiles)
    conf = lig.GetConformer(0)
    # Collapse terminal C0-C1-C2 angle to ~58 deg while keeping C0-C1 bond length at 1.53 A
    p1 = np.array([conf.GetAtomPosition(1).x, conf.GetAtomPosition(1).y, conf.GetAtomPosition(1).z])
    p2 = np.array([conf.GetAtomPosition(2).x, conf.GetAtomPosition(2).y, conf.GetAtomPosition(2).z])
    u = (p2 - p1) / np.linalg.norm(p2 - p1)
    perp = np.cross(u, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(perp) < 1e-3:
        perp = np.cross(u, np.array([0.0, 1.0, 0.0]))
    perp = perp / np.linalg.norm(perp)
    theta = np.deg2rad(58.0)
    new_p0 = p1 + 1.53 * (np.cos(theta) * u + np.sin(theta) * perp)
    conf.SetAtomPosition(0, Point3D(float(new_p0[0]), float(new_p0[1]), float(new_p0[2])))

    sdf_path = _write_sdf([lig], tmp_path / "collapsed_angle.sdf")
    pdb_path = _write_pdb(_make_receptor_structure(), tmp_path / "rec.pdb")
    report = check_pose_plausibility(sdf_path, smiles, receptor_path=pdb_path)
    statuses = _status_by_name(report)
    assert statuses["bond_lengths_within_bounds"] == "PASS"
    assert statuses["bond_angles_within_bounds"] == "FAIL"
    assert report.overall_passed is False


def test_nonplanar_bent_benzene_ring_0_45_angstrom_fails_planarity(tmp_path: Path) -> None:
    smiles = "c1ccccc1"
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(6)
    # Regular chair-puckered hexagon with exact 0.45 A out-of-plane displacement from z=0
    for k in range(6):
        ang = k * np.pi / 3.0
        z_val = 0.45 if k % 2 == 0 else -0.45
        conf.SetAtomPosition(k, Point3D(float(1.30 * np.cos(ang)), float(1.30 * np.sin(ang)), z_val))
    conf.Set3D(True)
    mol.AddConformer(conf, assignId=True)

    cif_path = _write_cif(_make_receptor_structure(ligand_mol=mol), tmp_path / "bent_benzene.cif")
    report = check_pose_plausibility(cif_path, smiles)
    chk = next(c for c in report.checks if c.name == "aromatic_ring_planarity")
    assert chk.status == "FAIL"
    assert float(chk.observed_value) == pytest.approx(0.45, abs=0.01)
    assert report.overall_passed is False


def test_internal_steric_clash_fails(tmp_path: Path) -> None:
    smiles = "CCCCCc1ccccc1"
    lig = _embed_clean_heavy_mol(smiles)
    conf = lig.GetConformer(0)
    # Move terminal methyl C0 to 1.85 A from aromatic ring carbon (separated by >= 4 bonds)
    target_p = conf.GetAtomPosition(7)
    conf.SetAtomPosition(0, Point3D(target_p.x + 1.85, target_p.y, target_p.z))

    sdf_path = _write_sdf([lig], tmp_path / "self_clash.sdf")
    pdb_path = _write_pdb(_make_receptor_structure(), tmp_path / "rec.pdb")
    report = check_pose_plausibility(sdf_path, smiles, receptor_path=pdb_path)
    assert _status_by_name(report)["internal_steric_clashes"] == "FAIL"
    assert report.overall_passed is False


def test_ligand_overlapping_protein_ca_1_1_angstrom_fails_protein_clashes(tmp_path: Path) -> None:
    smiles = "Cc1ccc(=O)n(-c2ccccc2)c1"
    lig = _embed_clean_heavy_mol(smiles)
    p0 = lig.GetConformer(0).GetAtomPosition(0)
    prot_atoms = [
        ("A", "ALA", 42, "N", "N", (p0.x + 3.5, p0.y, p0.z)),
        ("A", "ALA", 42, "CA", "C", (p0.x + 1.1, p0.y, p0.z)),
        ("A", "ALA", 42, "C", "C", (p0.x + 3.8, p0.y + 1.2, p0.z)),
    ]
    cif_path = _write_cif(
        _make_receptor_structure(protein_atoms=prot_atoms, ligand_mol=lig),
        tmp_path / "ca_clash.cif",
    )
    report = check_pose_plausibility(cif_path, smiles)
    chk = next(c for c in report.checks if c.name == "protein_steric_clashes")
    assert chk.status == "FAIL"
    assert any("ALA42.CA" in item for item in chk.offending_items)
    assert report.overall_passed is False


def test_zn2_coordination_2_1_passes_and_1_2_clash_fails_plus_cofactor_water(tmp_path: Path) -> None:
    # Benzylimidazole with unsubstituted pyridine-like ring N donor
    smiles = "c1ccc(Cn2ccnc2)cc1"
    lig = _embed_clean_heavy_mol(smiles)
    conf = lig.GetConformer(0)

    # Locate the unsubstituted imidazole donor nitrogen (degree 2 aromatic N)
    n_idx = next(
        a.GetIdx() for a in lig.GetAtoms() if a.GetAtomicNum() == 7 and len(a.GetNeighbors()) == 2
    )
    n_pos = np.array(
        [conf.GetAtomPosition(n_idx).x, conf.GetAtomPosition(n_idx).y, conf.GetAtomPosition(n_idx).z]
    )
    # Outward lone-pair direction away from imidazole ring centroid
    nbr_pts = np.array(
        [
            [
                conf.GetAtomPosition(nb.GetIdx()).x,
                conf.GetAtomPosition(nb.GetIdx()).y,
                conf.GetAtomPosition(nb.GetIdx()).z,
            ]
            for nb in lig.GetAtomWithIdx(n_idx).GetNeighbors()
        ]
    )
    outward = n_pos - nbr_pts.mean(axis=0)
    outward = outward / np.linalg.norm(outward)

    # 1. Valid 2.10 A Zn2+ coordination -> PASS
    zn_valid = tuple(float(v) for v in (n_pos + 2.10 * outward))
    cif_ok = _write_cif(
        _make_receptor_structure(
            hetero_atoms=[("A", "ZN", 401, "ZN", "Zn", zn_valid)],
            ligand_mol=lig,
        ),
        tmp_path / "zn_valid.cif",
    )
    rep_ok = check_pose_plausibility(cif_ok, smiles)
    assert _status_by_name(rep_ok)["cofactor_metal_water_clashes"] == "PASS"
    assert rep_ok.overall_passed is True

    # 2. 1.20 A Zn2+ collision -> FAIL
    zn_clash = tuple(float(v) for v in (n_pos + 1.20 * outward))
    cif_clash = _write_cif(
        _make_receptor_structure(
            hetero_atoms=[("A", "ZN", 401, "ZN", "Zn", zn_clash)],
            ligand_mol=lig,
        ),
        tmp_path / "zn_clash.cif",
    )
    rep_clash = check_pose_plausibility(cif_clash, smiles)
    assert _status_by_name(rep_clash)["cofactor_metal_water_clashes"] == "FAIL"
    assert rep_clash.overall_passed is False

    # 3. Cofactor NAD clash at 1.40 A -> FAIL
    nad_clash = tuple(float(v) for v in (n_pos + 1.40 * outward))
    cif_nad = _write_cif(
        _make_receptor_structure(
            hetero_atoms=[("A", "NAD", 501, "C4N", "C", nad_clash)],
            ligand_mol=lig,
        ),
        tmp_path / "nad_clash.cif",
    )
    rep_nad = check_pose_plausibility(cif_nad, smiles)
    assert _status_by_name(rep_nad)["cofactor_metal_water_clashes"] == "FAIL"
    assert rep_nad.overall_passed is False

    # 4. Structural water HOH at 1.75 A -> WARN by default, FAIL when fail_on_water_clash=True
    wat_pos = tuple(float(v) for v in (n_pos + 1.75 * outward))
    cif_wat = _write_cif(
        _make_receptor_structure(
            hetero_atoms=[("A", "HOH", 601, "O", "O", wat_pos)],
            ligand_mol=lig,
        ),
        tmp_path / "wat_overlap.cif",
    )
    rep_wat_warn = check_pose_plausibility(cif_wat, smiles, fail_on_water_clash=False)
    assert _status_by_name(rep_wat_warn)["cofactor_metal_water_clashes"] == "WARN"
    assert rep_wat_warn.overall_passed is True

    rep_wat_fail = check_pose_plausibility(cif_wat, smiles, fail_on_water_clash=True)
    assert _status_by_name(rep_wat_fail)["cofactor_metal_water_clashes"] == "FAIL"
    assert rep_wat_fail.overall_passed is False


def test_paired_sdf_and_sdf_gz_plus_pdb_receptor_and_combined_pdb(tmp_path: Path) -> None:
    smiles = "Cc1ccc(=O)n(-c2ccccc2)c1"
    lig = _embed_clean_heavy_mol(smiles)
    rec_pdb = _write_pdb(_make_receptor_structure(), tmp_path / "target.pdb")
    sdf_file = _write_sdf([lig], tmp_path / "vina_pose.sdf")
    sdf_gz_file = _write_sdf([lig], tmp_path / "vina_pose.sdf.gz")

    for pose_file in (sdf_file, sdf_gz_file):
        st, mol, _plddt = load_pose_complex(pose_file, smiles, receptor_path=rec_pdb)
        assert len(st) == 1
        assert mol.GetNumAtoms() == 14
        rep = check_pose_plausibility(pose_file, smiles, receptor_path=rec_pdb)
        assert rep.overall_passed is True
        assert rep.checks_passed == 10

    # Combined single-file .pdb with both protein and HETATM ligand on chain A
    combined_pdb = _write_pdb(
        _make_receptor_structure(ligand_mol=lig, ligand_chain="A", ligand_seqnum=301),
        tmp_path / "complex.pdb",
    )
    rep_pdb = check_pose_plausibility(combined_pdb, smiles)
    assert rep_pdb.overall_passed is True
    assert rep_pdb.checks_passed == 10

    # V3000 enhanced-stereo (STERAC / STEREO_AND) SDF + receptor
    v3k_cx = "C[C@H](F)c1ccccc1 |&1:1|"
    v3k_mol = Chem.AddHs(Chem.MolFromSmiles(v3k_cx))
    AllChem.EmbedMolecule(v3k_mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(v3k_mol)
    v3k_sdf = tmp_path / "racemic_v3000.sdf"
    v3k_sdf.write_text(Chem.MolToV3KMolBlock(v3k_mol) + "$$$$\n", encoding="utf-8")
    _st_v3, mol_v3, _ = load_pose_complex(v3k_sdf, v3k_cx, receptor_path=rec_pdb)
    assert len(mol_v3.GetStereoGroups()) == 1
    rep_v3 = check_pose_plausibility(v3k_sdf, v3k_cx, receptor_path=rec_pdb)
    assert rep_v3.overall_passed is True


def test_connectivity_failure_and_forcefield_unavailable_skipped(tmp_path: Path) -> None:
    # 1. Broken ring in SDF (open hexane vs benzene template) -> smiles_connectivity_preserved == FAIL
    hexane_3d = _embed_clean_heavy_mol("CCCCCC")
    sdf_bad = _write_sdf([hexane_3d], tmp_path / "broken_ring.sdf")
    rec_pdb = _write_pdb(_make_receptor_structure(), tmp_path / "target.pdb")
    rep_bad = check_pose_plausibility(sdf_bad, "c1ccccc1", receptor_path=rec_pdb)
    assert _status_by_name(rep_bad)["smiles_connectivity_preserved"] == "FAIL"
    assert rep_bad.overall_passed is False

    # 2. Dropped atom in CIF -> smiles_connectivity_preserved == FAIL
    toluene_3d = _embed_clean_heavy_mol("Cc1ccccc1")
    cif_drop = _write_cif(_make_receptor_structure(ligand_mol=toluene_3d), tmp_path / "dropped.cif")
    rep_drop = check_pose_plausibility(cif_drop, "CCc1ccccc1")
    assert _status_by_name(rep_drop)["smiles_connectivity_preserved"] == "FAIL"
    assert rep_drop.overall_passed is False

    # 3. Forcefield unavailable -> ligand_internal_strain_ok == SKIPPED (never silently PASS!)
    pirf = "Cc1ccc(=O)n(-c2ccccc2)c1"
    pirf_cif = _write_cif(
        _make_receptor_structure(ligand_mol=_embed_clean_heavy_mol(pirf)),
        tmp_path / "pirf.cif",
    )
    with (
        patch("litmus_bio.chem.pose_checks.AllChem.MMFFHasAllMoleculeParams", return_value=False),
        patch("litmus_bio.chem.pose_checks.AllChem.UFFHasAllMoleculeParams", return_value=False),
    ):
        rep_skip = check_pose_plausibility(pirf_cif, pirf)
    assert _status_by_name(rep_skip)["ligand_internal_strain_ok"] == "SKIPPED"
    assert rep_skip.checks_skipped == 1
    assert rep_skip.checks_passed == 9
    assert rep_skip.overall_passed is True

    # Also verify runtime exception / None from compute_pose_strain maps to SKIPPED
    with patch("litmus_bio.chem.pose_checks.compute_pose_strain", side_effect=RuntimeError("no ff")):
        rep_err = check_pose_plausibility(pirf_cif, pirf)
    assert _status_by_name(rep_err)["ligand_internal_strain_ok"] == "SKIPPED"


def test_covalent_warhead_multiconformer_and_buried_polar_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Acrylamide targeted covalent inhibitor with two docked conformers in SDF
    cov_smiles = "C=CC(=O)Nc1ccccc1"
    pose0 = _embed_clean_heavy_mol(cov_smiles, seed=11)
    pose1 = Chem.Mol(pose0)

    # Identify terminal acrylamide beta carbon (CH2=CH-)
    beta_idx = next(
        a.GetIdx()
        for a in pose0.GetAtoms()
        if a.GetAtomicNum() == 6
        and any(
            b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetAtomicNum() == 6
            for b in a.GetBonds()
        )
        and len([nb for nb in a.GetNeighbors() if nb.GetAtomicNum() > 1]) == 1
    )
    conf1 = pose1.GetConformer(0)
    pts1 = np.array(
        [
            [conf1.GetAtomPosition(i).x, conf1.GetAtomPosition(i).y, conf1.GetAtomPosition(i).z]
            for i in range(pose1.GetNumAtoms())
        ],
        dtype=float,
    )
    centroid1 = pts1.mean(axis=0)
    bpos = pts1[beta_idx]
    out_beta = (bpos - centroid1) / np.linalg.norm(bpos - centroid1)

    # Place A:CYS113.SG 3.20 A outward from pose1 beta carbon, and shift pose0 -0.90 A away (4.10 A)
    cys_sg_arr = bpos + 3.20 * out_beta
    cys_ca_arr = bpos + 5.00 * out_beta
    cys_sg = (float(cys_sg_arr[0]), float(cys_sg_arr[1]), float(cys_sg_arr[2]))
    cys_ca = (float(cys_ca_arr[0]), float(cys_ca_arr[1]), float(cys_ca_arr[2]))

    conf0 = pose0.GetConformer(0)
    for i in range(pose0.GetNumAtoms()):
        p = pts1[i] - 0.90 * out_beta
        conf0.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))

    # Place hydrophobic PHE114.CZ 3.50 A outward from pose0 amide oxygen so buried_unsatisfied_polar triggers
    polar_idx = next(a.GetIdx() for a in pose0.GetAtoms() if a.GetAtomicNum() == 8)
    pts0 = pts1 - 0.90 * out_beta
    op = pts0[polar_idx]
    out_op = (op - pts0.mean(axis=0)) / np.linalg.norm(op - pts0.mean(axis=0))
    phe_cz_arr = op + 3.50 * out_op
    phe_cz = (float(phe_cz_arr[0]), float(phe_cz_arr[1]), float(phe_cz_arr[2]))

    prot_atoms = [
        ("A", "CYS", 113, "CA", "C", cys_ca),
        ("A", "CYS", 113, "SG", "S", cys_sg),
        ("A", "PHE", 114, "CZ", "C", phe_cz),
    ]
    rec_pdb = _write_pdb(_make_receptor_structure(protein_atoms=prot_atoms), tmp_path / "cys_pocket.pdb")
    multi_sdf = _write_sdf([pose0, pose1], tmp_path / "cov_poses.sdf")

    rep = check_pose_plausibility(multi_sdf, cov_smiles, receptor_path=rec_pdb)
    assert rep.overall_passed is True
    assert rep.buried_unsatisfied_polar_count is not None and rep.buried_unsatisfied_polar_count >= 1
    cov_diag = rep.diagnostics.get("covalent_warhead_geometry")
    assert isinstance(cov_diag, dict)
    assert cov_diag["triggered"] is True
    assert cov_diag["non_gating"] is True
    assert "acrylamide" in cov_diag["warhead_names"]
    assert cov_diag["target_residue"] == "A:CYS113"
    assert cov_diag["nucleophile_atom"] == "SG"
    assert cov_diag["n_conformers_evaluated"] == 2
    assert cov_diag["best_conformer_index"] == 1
    assert cov_diag["warhead_to_nucleophile_distance_angstrom"] == pytest.approx(3.20, abs=0.02)
    assert 0.0 < cov_diag["approach_angle_deg"] <= 180.0

    # Verify CLI --json stdout purity even on interactive TTY with --covalent-residue
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "check-pose",
            "--pose",
            str(multi_sdf),
            "--receptor",
            str(rec_pdb),
            "--smiles",
            cov_smiles,
            "--covalent-residue",
            "A:CYS113",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed["overall_passed"] is True
    assert parsed["diagnostics"]["covalent_warhead_geometry"]["best_conformer_index"] == 1


def test_mcp_check_pose_plausibility_and_path_validation_safety(tmp_path: Path) -> None:
    smiles = "Cc1ccc(=O)n(-c2ccccc2)c1"
    cif_path = _write_cif(
        _make_receptor_structure(ligand_mol=_embed_clean_heavy_mol(smiles)),
        tmp_path / "mcp_pose.cif",
    )

    # Reject missing paths, directories, SDF without receptor, and unsupported file extensions
    with pytest.raises(FileNotFoundError):
        check_pose_plausibility(tmp_path / "nonexistent.cif", smiles)
    with pytest.raises(ValueError, match="directory"):
        check_pose_plausibility(tmp_path, smiles)
    bad_txt = tmp_path / "notes.txt"
    bad_txt.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="extension"):
        check_pose_plausibility(bad_txt, smiles)

    async def _exercise_mcp() -> None:
        tools = await mcp.list_tools()
        assert "check_pose_plausibility" in {t.name for t in tools}

        ok_res = await mcp.call_tool(
            "check_pose_plausibility",
            {"pose_path": str(cif_path), "template_smiles": smiles},
        )
        payload = ok_res.structured_content or json.loads(ok_res.content[0].text)
        assert payload["overall_passed"] is True
        assert payload["checks_passed"] == 10

        # Nonexistent or directory paths via MCP must fail closed
        for bad_path in (str(tmp_path / "missing.cif"), str(tmp_path)):
            with pytest.raises((ToolError, FileNotFoundError, ValueError)):
                await mcp.call_tool(
                    "check_pose_plausibility",
                    {"pose_path": bad_path, "template_smiles": smiles},
                )

    asyncio.run(_exercise_mcp())


def test_multipose_sdf_validation_and_2d_sdf_rejection(tmp_path: Path) -> None:
    r_smiles = "C[C@@H](F)c1ccccc1"
    good_pose = _embed_clean_heavy_mol(r_smiles)
    mirrored_pose = Chem.Mol(good_pose)
    mconf = mirrored_pose.GetConformer(0)
    for idx in range(mirrored_pose.GetNumAtoms()):
        p = mconf.GetAtomPosition(idx)
        mconf.SetAtomPosition(idx, Point3D(-p.x, p.y, p.z))

    rec_pdb = _write_pdb(_make_receptor_structure(), tmp_path / "rec.pdb")

    # 1. [good, mirrored] -> worst-pose rollup MUST fail overall_passed and tetrahedral_chirality_preserved
    sdf_mirrored = _write_sdf([good_pose, mirrored_pose], tmp_path / "good_then_mirrored.sdf")
    rep_mix = check_pose_plausibility(sdf_mirrored, r_smiles, receptor_path=rec_pdb)
    assert rep_mix.overall_passed is False
    assert _status_by_name(rep_mix)["tetrahedral_chirality_preserved"] == "FAIL"
    assert rep_mix.diagnostics["n_poses_in_file"] == 2
    assert rep_mix.diagnostics["per_pose_reports"][0]["overall_passed"] is True
    assert rep_mix.diagnostics["per_pose_reports"][1]["overall_passed"] is False
    assert "tetrahedral_chirality_preserved" in rep_mix.diagnostics["per_pose_reports"][1]["failed_checks"]

    # Explicit pose_index selects individual poses while reporting total poses in file
    rep_p0 = check_pose_plausibility(sdf_mirrored, r_smiles, receptor_path=rec_pdb, pose_index=0)
    assert rep_p0.overall_passed is True
    assert rep_p0.diagnostics["n_poses_in_file"] == 2
    assert rep_p0.diagnostics["pose_index_evaluated"] == 0

    rep_p1 = check_pose_plausibility(sdf_mirrored, r_smiles, receptor_path=rec_pdb, pose_index=1)
    assert rep_p1.overall_passed is False

    # 2. [good, different_molecule] -> never dropped silently; load_pose_complex raises and check_pose_plausibility fails
    other_mol = _embed_clean_heavy_mol("c1ccncc1")
    sdf_hetero = _write_sdf([good_pose, other_mol], tmp_path / "good_then_different.sdf")
    with pytest.raises(ValueError, match="heterogeneous"):
        load_pose_complex(sdf_hetero, r_smiles, receptor_path=rec_pdb)

    rep_hetero = check_pose_plausibility(sdf_hetero, r_smiles, receptor_path=rec_pdb)
    assert rep_hetero.overall_passed is False
    assert _status_by_name(rep_hetero)["smiles_connectivity_preserved"] == "FAIL"
    assert rep_hetero.diagnostics["per_pose_reports"][1]["overall_passed"] is False

    # 3. 2D SDF (all z=0, 2D molblock) -> rejected with "no 3D coordinates"
    mol_2d = Chem.MolFromSmiles(r_smiles)
    AllChem.Compute2DCoords(mol_2d)
    sdf_2d = _write_sdf([mol_2d], tmp_path / "flat_2d.sdf")
    with pytest.raises(ValueError, match="no 3D coordinates"):
        check_pose_plausibility(sdf_2d, r_smiles, receptor_path=rec_pdb)


def test_clean_carboxylic_acid_and_phenol_poses_pass_internal_strain(tmp_path: Path) -> None:
    for label, smi, rev in (
        ("paba_fwd", "OC(=O)c1ccc(N)cc1", False),
        ("paba_rev", "OC(=O)c1ccc(N)cc1", True),
        ("phenol", "Oc1ccc(C(=O)NC)cc1", False),
        ("salicylic", "OC(=O)c1ccccc1O", False),
    ):
        lig = _embed_clean_heavy_mol(smi)
        cif_p = _write_cif(
            _make_receptor_structure(ligand_mol=lig, reverse_ligand_atoms=rev),
            tmp_path / f"{label}.cif",
        )
        rep = check_pose_plausibility(cif_p, smi)
        assert _status_by_name(rep)["ligand_internal_strain_ok"] == "PASS", (
            f"{label} unexpectedly failed strain: {rep.checks[-1]}"
        )
        assert rep.overall_passed is True


def _make_multimodel_plddt_structure(
    confidences: list[float],
    *,
    atom_mode: str = "far",
    smiles: str = "CCOc1ccccc1",
) -> gemmi.Structure:
    lig = _embed_clean_heavy_mol(smiles, seed=731)
    xyz = lig.GetConformer().GetPositions()
    st = gemmi.Structure()
    st.name = "fixture"
    for idx, conf_val in enumerate(confidences):
        model = gemmi.Model(str(idx + 1))
        for cname, rname in (("A", "ALA"), ("B", "LIG")):
            ch = gemmi.Chain(cname)
            res = gemmi.Residue()
            res.name = rname
            res.het_flag = "A" if cname == "A" else "H"
            res.seqid = gemmi.SeqId("1")
            prot_pt = xyz[0] if atom_mode == "overlap" else (14.0, 0.0, 0.0)
            pts = [prot_pt] if cname == "A" else xyz
            for j, pos in enumerate(pts):
                sym = "C" if cname == "A" else lig.GetAtomWithIdx(j).GetSymbol()
                atom = gemmi.Atom()
                atom.name = "CA" if cname == "A" else f"{sym}{j + 1}"
                atom.element = gemmi.Element(sym)
                atom.pos = gemmi.Position(*map(float, pos))
                atom.b_iso = float(conf_val)
                atom.occ = 0.0 if (atom_mode == "zero" and cname == "A") else 1.0
                res.add_atom(atom)
            ch.add_residue(res)
            model.add_chain(ch)
        st.add_model(model)
    return st


@pytest.mark.parametrize("ext", ["cif", "pdb", "sdf"])
def test_selected_pose_reports_own_plddt(tmp_path: Path, ext: str) -> None:
    smi = "CCOc1ccccc1"
    rec_path: Path | None = None
    if ext == "sdf":
        rec_path = tmp_path / "rec.pdb"
        rec_path.write_text(
            "ATOM      1  CA  ALA A   1      14.000   0.000   0.000  1.00 10.00           C  \nEND\n",
            encoding="utf-8",
        )
        single = tmp_path / "single.sdf"
        double = tmp_path / "double.sdf"
        missing_second = tmp_path / "missing_second.sdf"
        m_hi = _embed_clean_heavy_mol(smi, seed=731)
        m_hi.SetProp("pLDDT", "96")
        m_lo = _embed_clean_heavy_mol(smi, seed=731)
        m_lo.SetProp("ligand_plddt", "21")
        m_none = _embed_clean_heavy_mol(smi, seed=731)
        _write_sdf([m_lo], single)
        _write_sdf([m_hi, m_lo], double)
        _write_sdf([m_hi, m_none], missing_second)
        rep_miss = check_pose_plausibility(missing_second, smi, pose_index=1, receptor_path=rec_path)
        assert rep_miss.mean_ligand_plddt is None
    else:
        single = tmp_path / f"single.{ext}"
        double = tmp_path / f"double.{ext}"
        for p, vals in ((single, [21.0]), (double, [96.0, 21.0])):
            st = _make_multimodel_plddt_structure(vals, smiles=smi)
            if ext == "pdb":
                _write_pdb(st, p)
            else:
                _write_cif(st, p)
        # Without opt-in or predictor provenance, per-pose pLDDT stays None
        assert check_pose_plausibility(double, smi, pose_index=1).mean_ligand_plddt is None

    rep_single = check_pose_plausibility(
        single, smi, pose_index=0, receptor_path=rec_path, b_factor_is_plddt=True
    )
    rep_second = check_pose_plausibility(
        double, smi, pose_index=1, receptor_path=rec_path, b_factor_is_plddt=True
    )
    rep_first = check_pose_plausibility(
        double, smi, pose_index=0, receptor_path=rec_path, b_factor_is_plddt=True
    )
    assert rep_single.mean_ligand_plddt == 21.0
    assert rep_second.mean_ligand_plddt == 21.0
    assert rep_second.geometry is not None and rep_second.geometry.ligand_plddt == 21.0
    assert rep_first.mean_ligand_plddt == 96.0


@pytest.mark.parametrize("case", ["far", "overlap", "zero", "unknown"])
def test_protein_clash_requires_finite_positive_occupancy_receptor_atom(
    tmp_path: Path,
    case: str,
) -> None:
    smi = "CCOc1ccccc1"
    st = _make_multimodel_plddt_structure([77.0], atom_mode=case, smiles=smi)
    cif_path = tmp_path / f"receptor_{case}.cif"
    doc = st.make_mmcif_document()
    if case == "unknown":
        doc.sole_block().find_values("_atom_site.Cartn_x")[0] = "?"
    doc.write_file(str(cif_path))

    rep = check_pose_plausibility(cif_path, smi)
    clash = next(c for c in rep.checks if c.name == "protein_steric_clashes")
    if case == "far":
        assert clash.status == "PASS"
        assert rep.overall_passed is True
    elif case == "overlap":
        assert clash.status == "FAIL"
        assert rep.overall_passed is False
    else:
        assert clash.status == "SKIPPED"
        assert rep.overall_passed is False

