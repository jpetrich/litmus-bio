"""3D ligand-receptor pose physics and stereochemical plausibility checks (`litmus check-pose`).

Uniform heavy-atom inclusion policy across experimental (X-ray/cryo-EM) and predicted
(e.g., Boltz, Chai, Protenix) poses: every protein, ligand, cofactor, metal, water, and
covalent-nucleophile heavy atom (`Z > 1`) must have finite 3D coordinates and finite positive
occupancy (`occ > 0.0`). Zero-occupancy, negative-occupancy, or non-finite atoms are excluded
uniformly from clash checks, metal coordination, water contacts, H-bonds, buried-polar
calculations, covalent warhead geometry, and ligand pLDDT averages. Predicted models default
to `occ = 1.0` (mmCIF `?`/`.` occupancy values also parse as `1.0`). Note that fixed-column
`.pdb` lines with blank columns 55-60 and a populated B-factor column parse as `occ = 0.0`
in Gemmi, whereas explicit `1.00` and mmCIF `?`/`.` parse as `occ = 1.0`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import gemmi
import numpy as np
import typer
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import AllChem, inchi, rdDetermineBonds, rdMolTransforms
from rdkit.Geometry import Point3D
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.benchmark.geometry import (
    _PROTEIN_BACKBONE_ACCEPTORS,
    _PROTEIN_BACKBONE_DONORS,
    _PROTEIN_SIDECHAIN_ACCEPTORS,
    _PROTEIN_SIDECHAIN_DONORS,
    AngleTypedHBond,
    PoseGeometrySummary,
    _angle_deg,
    get_ligand_donor_acceptor_indices,
)
from litmus_bio.chem.cif_pose import (
    _b_factors_as_plddt,
    _build_raw_heavy_mol,
    _find_ligand_residue,
    _is_polymer_residue,
    _is_usable_heavy_atom,
    _UnusableLigandResidueError,
    _validate_pose_or_receptor_path,
    load_pose_complex,
    load_sdf_pose_mols,
)
from litmus_bio.chem.descriptors import PoseStrainResult, compute_pose_strain
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.chem.io import is_sdf_path
from litmus_bio.chem.reactivity import ReactivityProfile, profile_chemical_reactivity
from litmus_bio.config import validate_finite_float

CheckStatus = Literal["PASS", "FAIL", "WARN", "SKIPPED"]

COFACTOR_RESNAMES: frozenset[str] = frozenset(
    {
        "NAD",
        "NAH",
        "NAP",
        "NDP",
        "FAD",
        "FMN",
        "HEM",
        "HEC",
        "ATP",
        "ADP",
        "SAM",
        "SAH",
        "COA",
    }
)
METAL_RESNAMES: frozenset[str] = frozenset({"ZN", "MG", "FE", "FE2", "MN", "CA", "CU"})
METAL_ELEMENTS: frozenset[str] = frozenset({"ZN", "MG", "FE", "MN", "CA", "CU"})
WATER_RESNAMES: frozenset[str] = frozenset({"HOH", "WAT", "DOD"})

_NUCLEOPHILE_ATOM_BY_RES: dict[str, str] = {
    "CYS": "SG",
    "SER": "OG",
    "LYS": "NZ",
    "TYR": "OH",
    "THR": "OG1",
    "HIS": "NE2",
}
_AUTO_POCKET_NUCLEOPHILES: frozenset[str] = frozenset({"CYS", "SER", "LYS", "TYR"})


class PoseCheckItem(BaseModel):
    name: str
    status: CheckStatus
    observed_value: float | str | None = None
    threshold: str
    details: str | None = None
    offending_items: list[str] = Field(default_factory=list)


class PosePlausibilityReport(BaseModel):
    pose_path: str
    receptor_path: str | None = None
    template_smiles: str
    ligand_chain_id: str | None = None
    overall_passed: bool
    checks_passed: int = 0
    checks_failed: int = 0
    checks_skipped: int = 0
    checks: list[PoseCheckItem] = Field(default_factory=list)
    geometry: PoseGeometrySummary | None = None
    buried_unsatisfied_polar_count: int | None = None
    mean_ligand_plddt: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    caveat: str = (
        "Geometric plausibility checks identify physically invalid or stereochemically inverted poses; "
        "passing does not prove true binding affinity."
    )


def _strip_isotopes_copy(mol: Chem.Mol) -> Chem.Mol:
    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    return out


def _strip_all_stereo_copy(mol: Chem.Mol) -> Chem.Mol:
    out = _strip_isotopes_copy(mol)
    for atom in out.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in out.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    return out


def _conformer_coords(mol: Chem.Mol, conf_id: int = 0) -> np.ndarray:
    conf = mol.GetConformer(conf_id)
    n = mol.GetNumAtoms()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
        dtype=float,
    )
    if n > 0 and not np.all(np.isfinite(coords)):
        raise ValueError("Ligand conformer contains non-finite coordinates.")
    return coords


def _check_smiles_connectivity(
    bound_mol: Chem.Mol,
    tmpl_mol: Chem.Mol,
    parent_inchikey: str,
    *,
    connectivity_load_error: str | None = None,
) -> tuple[PoseCheckItem, bool]:
    threshold = "connectivity InChIKey block & heavy-atom bond graph match template SMILES"
    if connectivity_load_error is not None:
        return (
            PoseCheckItem(
                name="smiles_connectivity_preserved",
                status="FAIL",
                observed_value="mismatch",
                threshold=threshold,
                details=connectivity_load_error,
                offending_items=[connectivity_load_error],
            ),
            False,
        )

    offending: list[str] = []
    if bound_mol.HasProp("_litmus_explicit_bond_mismatch"):
        offending.append("Explicit pose bond table disagrees with template SMILES connectivity.")

    pt = Chem.GetPeriodicTable()
    if bound_mol.HasProp("_litmus_connectivity_fallback"):
        coords = _conformer_coords(bound_mol, 0)
        for bond in bound_mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            ai, aj = bound_mol.GetAtomWithIdx(i), bound_mol.GetAtomWithIdx(j)
            rcov = pt.GetRcovalent(ai.GetAtomicNum()) + pt.GetRcovalent(aj.GetAtomicNum())
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist > 1.65 * rcov:
                offending.append(
                    f"Broken bond {ai.GetSymbol()}{i}-{aj.GetSymbol()}{j}: {dist:.2f} A (> {1.65 * rcov:.2f} A)"
                )
        n_atoms = bound_mol.GetNumAtoms()
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if bound_mol.GetBondBetweenAtoms(i, j) is not None:
                    continue
                ai, aj = bound_mol.GetAtomWithIdx(i), bound_mol.GetAtomWithIdx(j)
                rcov = pt.GetRcovalent(ai.GetAtomicNum()) + pt.GetRcovalent(aj.GetAtomicNum())
                dist = float(np.linalg.norm(coords[i] - coords[j]))
                if dist <= 1.15 * rcov:
                    offending.append(
                        f"Extra covalent-range contact {ai.GetSymbol()}{i}..{aj.GetSymbol()}{j}: "
                        f"{dist:.2f} A (<= {1.15 * rcov:.2f} A)"
                    )

    tmpl_conn = parent_inchikey.split("-")[0]
    try:
        clean_bound = _strip_isotopes_copy(Chem.RemoveHs(bound_mol))
        bound_ik = inchi.MolToInchiKey(clean_bound)
        bound_conn = bound_ik.split("-")[0] if bound_ik else ""
    except ValueError:
        bound_conn = ""

    if bound_mol.GetNumAtoms() != tmpl_mol.GetNumHeavyAtoms():
        offending.append(
            f"Heavy-atom count {bound_mol.GetNumAtoms()} != template {tmpl_mol.GetNumHeavyAtoms()}"
        )
    elif bound_conn != tmpl_conn:
        offending.append(f"Connectivity InChIKey block {bound_conn or 'unresolved'} != template {tmpl_conn}")

    tmpl_plain = _strip_all_stereo_copy(tmpl_mol)
    bound_plain = _strip_all_stereo_copy(bound_mol)
    if not offending and not bound_plain.HasSubstructMatch(tmpl_plain, useChirality=False):
        offending.append("3D ligand heavy-atom bond graph is not isomorphic to template SMILES.")

    if offending:
        return (
            PoseCheckItem(
                name="smiles_connectivity_preserved",
                status="FAIL",
                observed_value=bound_conn or "mismatch",
                threshold=threshold,
                details="; ".join(offending[:3]),
                offending_items=offending,
            ),
            False,
        )

    return (
        PoseCheckItem(
            name="smiles_connectivity_preserved",
            status="PASS",
            observed_value=bound_conn,
            threshold=threshold,
            details=f"Matched template connectivity {tmpl_conn} ({bound_mol.GetNumAtoms()} heavy atoms).",
        ),
        True,
    )


def _check_tetrahedral_chirality(bound_mol: Chem.Mol, tmpl_mol: Chem.Mol) -> PoseCheckItem:
    threshold = "100% specified absolute tetrahedral stereocenters match 3D CIP chirality"
    tmpl_work = _strip_isotopes_copy(tmpl_mol)
    for bond in tmpl_work.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistry(tmpl_work, cleanIt=True, force=True)
    Chem.rdCIPLabeler.AssignCIPLabels(tmpl_work)

    spec_centers: dict[int, str] = {}
    for atom in tmpl_work.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else str(atom.GetChiralTag())
            spec_centers[atom.GetIdx()] = cip

    if not spec_centers:
        return PoseCheckItem(
            name="tetrahedral_chirality_preserved",
            status="PASS",
            observed_value="0/0 matched",
            threshold=threshold,
            details="No specified absolute tetrahedral stereocenters in template SMILES.",
        )

    bound_work = _strip_isotopes_copy(bound_mol)
    for atom in bound_work.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in bound_work.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    bound_work.GetConformer(0).Set3D(True)
    Chem.AssignStereochemistryFrom3D(bound_work, confId=0)
    Chem.rdCIPLabeler.AssignCIPLabels(bound_work)

    tmpl_plain = _strip_all_stereo_copy(tmpl_work)
    matches = bound_work.GetSubstructMatches(tmpl_plain, useChirality=False, uniquify=False)
    chiral_substruct_ok = bound_work.HasSubstructMatch(tmpl_work, useChirality=True)

    best_offending: list[str] | None = None
    best_matched = -1
    for mapping in matches:
        cur_offending: list[str] = []
        cur_matched = 0
        for t_idx, exp_cip in spec_centers.items():
            b_idx = mapping[t_idx]
            b_atom = bound_work.GetAtomWithIdx(b_idx)
            if b_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                obs_cip = "unspecified"
            elif b_atom.HasProp("_CIPCode"):
                obs_cip = b_atom.GetProp("_CIPCode")
            else:
                obs_cip = str(b_atom.GetChiralTag())
            if obs_cip.upper() == exp_cip.upper() and (exp_cip in ("R", "S", "r", "s") or chiral_substruct_ok):
                cur_matched += 1
            else:
                cur_offending.append(
                    f"{b_atom.GetSymbol()}{b_idx} (template {t_idx}): expected ({exp_cip}), observed ({obs_cip})"
                )
        if not cur_offending and chiral_substruct_ok:
            return PoseCheckItem(
                name="tetrahedral_chirality_preserved",
                status="PASS",
                observed_value=f"{len(spec_centers)}/{len(spec_centers)} matched",
                threshold=threshold,
                details=f"All {len(spec_centers)} specified absolute stereocenter(s) preserved in 3D.",
            )
        if cur_matched > best_matched:
            best_matched = cur_matched
            best_offending = cur_offending

    offending = best_offending or ["3D tetrahedral stereochemistry did not match template SMILES."]
    matched_count = max(0, best_matched)
    return PoseCheckItem(
        name="tetrahedral_chirality_preserved",
        status="FAIL",
        observed_value=f"{matched_count}/{len(spec_centers)} matched",
        threshold=threshold,
        details="; ".join(offending[:3]),
        offending_items=offending,
    )


def _check_double_bond_stereo(bound_mol: Chem.Mol, tmpl_mol: Chem.Mol) -> PoseCheckItem:
    threshold = "100% specified (E)/(Z) double-bond stereocenters preserved in 3D"
    stereo_types = (
        Chem.BondStereo.STEREOE,
        Chem.BondStereo.STEREOZ,
        Chem.BondStereo.STEREOCIS,
        Chem.BondStereo.STEREOTRANS,
    )
    tmpl_work = _strip_isotopes_copy(tmpl_mol)
    for atom in tmpl_work.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.AssignStereochemistry(tmpl_work, cleanIt=True, force=True)
    Chem.rdCIPLabeler.AssignCIPLabels(tmpl_work)

    spec_bonds: list[tuple[int, int, str]] = []
    for bond in tmpl_work.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() in stereo_types:
            lbl = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else str(bond.GetStereo())
            spec_bonds.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), lbl))

    if not spec_bonds:
        return PoseCheckItem(
            name="double_bond_stereo_preserved",
            status="PASS",
            observed_value="0/0 matched",
            threshold=threshold,
            details="No specified stereogenic double bonds in template SMILES.",
        )

    bound_work = _strip_isotopes_copy(bound_mol)
    for atom in bound_work.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in bound_work.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)
    bound_work.GetConformer(0).Set3D(True)
    Chem.AssignStereochemistryFrom3D(bound_work, confId=0)
    for atom in bound_work.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.rdCIPLabeler.AssignCIPLabels(bound_work)

    tmpl_plain = _strip_all_stereo_copy(tmpl_work)
    matches = bound_work.GetSubstructMatches(tmpl_plain, useChirality=False, uniquify=False)
    stereo_substruct_ok = bound_work.HasSubstructMatch(tmpl_work, useChirality=True)

    best_offending: list[str] | None = None
    best_matched = -1
    for mapping in matches:
        cur_offending: list[str] = []
        cur_matched = 0
        for u_t, v_t, exp_lbl in spec_bonds:
            u_b, v_b = mapping[u_t], mapping[v_t]
            b_bond = bound_work.GetBondBetweenAtoms(u_b, v_b)
            if b_bond is None or b_bond.GetStereo() not in stereo_types:
                obs_lbl = "unspecified"
            elif b_bond.HasProp("_CIPCode"):
                obs_lbl = b_bond.GetProp("_CIPCode")
            else:
                obs_lbl = str(b_bond.GetStereo())
            if obs_lbl == exp_lbl and (exp_lbl in ("E", "Z") or stereo_substruct_ok):
                cur_matched += 1
            else:
                au = bound_work.GetAtomWithIdx(u_b).GetSymbol()
                av = bound_work.GetAtomWithIdx(v_b).GetSymbol()
                cur_offending.append(f"{au}{u_b}={av}{v_b}: expected ({exp_lbl}), observed ({obs_lbl})")
        if not cur_offending and stereo_substruct_ok:
            return PoseCheckItem(
                name="double_bond_stereo_preserved",
                status="PASS",
                observed_value=f"{len(spec_bonds)}/{len(spec_bonds)} matched",
                threshold=threshold,
                details=f"All {len(spec_bonds)} specified stereogenic double bond(s) preserved in 3D.",
            )
        if cur_matched > best_matched:
            best_matched = cur_matched
            best_offending = cur_offending

    offending = best_offending or ["3D double-bond stereochemistry did not match template SMILES."]
    return PoseCheckItem(
        name="double_bond_stereo_preserved",
        status="FAIL",
        observed_value=f"{max(0, best_matched)}/{len(spec_bonds)} matched",
        threshold=threshold,
        details="; ".join(offending[:3]),
        offending_items=offending,
    )


def _build_ideal_reference_conformers(bound_mol: Chem.Mol, *, n_confs: int = 10, seed: int = 42) -> list[np.ndarray]:
    """Generate up to 10 MMFF94s/UFF-minimized ETKDGv3 heavy-atom reference coordinate arrays."""
    base = Chem.RemoveHs(Chem.Mol(bound_mol))
    n_heavy = base.GetNumAtoms()
    ref_h = Chem.AddHs(base)
    ref_h.RemoveAllConformers()

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(ref_h, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(ref_h, numConfs=n_confs, params=params))

    use_mmff = bool(AllChem.MMFFHasAllMoleculeParams(ref_h))
    use_uff = bool(AllChem.UFFHasAllMoleculeParams(ref_h))
    props = AllChem.MMFFGetMoleculeProperties(ref_h, mmffVariant="MMFF94s") if use_mmff else None

    coords_list: list[np.ndarray] = []
    for cid in cids:
        ff = None
        if use_mmff and props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(ref_h, props, confId=cid)
        elif use_uff:
            ff = AllChem.UFFGetMoleculeForceField(ref_h, confId=cid)
        if ff is not None:
            try:
                ff.Minimize(maxIts=400)
            except RuntimeError:
                pass
        conf = ref_h.GetConformer(cid)
        arr = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)],
            dtype=float,
        )
        coords_list.append(arr)
    return coords_list


def _fallback_ideal_bond_length(atom_i: Chem.Atom, atom_j: Chem.Atom, bond: Chem.Bond) -> float:
    pt = Chem.GetPeriodicTable()
    cov_sum = pt.GetRcovalent(atom_i.GetAtomicNum()) + pt.GetRcovalent(atom_j.GetAtomicNum())
    btype = bond.GetBondType()
    if btype == Chem.BondType.AROMATIC:
        return cov_sum * 0.93
    if btype == Chem.BondType.DOUBLE:
        return cov_sum * 0.88
    if btype == Chem.BondType.TRIPLE:
        return cov_sum * 0.80
    return cov_sum


def _fallback_ideal_bond_angle(center_atom: Chem.Atom) -> float:
    hyb = center_atom.GetHybridization()
    if hyb == Chem.HybridizationType.SP:
        return 180.0
    if hyb == Chem.HybridizationType.SP2:
        return 120.0
    return 109.5


def _check_bond_lengths_and_angles(
    bound_mol: Chem.Mol,
    *,
    ratio_min: float = 0.75,
    ratio_max: float = 1.25,
    max_abs_delta_angstrom: float = 0.25,
) -> tuple[PoseCheckItem, PoseCheckItem]:
    obs_coords = _conformer_coords(bound_mol, 0)
    ref_coords_list = _build_ideal_reference_conformers(bound_mol)

    # Check 4: Heavy-atom bond lengths
    len_threshold = f"ratio in [{ratio_min:.2f}, {ratio_max:.2f}] and |delta_d| <= {max_abs_delta_angstrom:.2f} A"
    len_offending: list[str] = []
    max_abs_delta = 0.0
    n_bonds = 0
    for bond in bound_mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ai, aj = bound_mol.GetAtomWithIdx(i), bound_mol.GetAtomWithIdx(j)
        if ai.GetAtomicNum() <= 1 or aj.GetAtomicNum() <= 1:
            continue
        n_bonds += 1
        d_obs = float(np.linalg.norm(obs_coords[i] - obs_coords[j]))
        if ref_coords_list:
            d_ref = float(np.median([np.linalg.norm(rc[i] - rc[j]) for rc in ref_coords_list]))
        else:
            d_ref = _fallback_ideal_bond_length(ai, aj, bond)
        d_ref = max(d_ref, 1e-4)
        ratio = d_obs / d_ref
        abs_delta = abs(d_obs - d_ref)
        max_abs_delta = max(max_abs_delta, abs_delta)
        if not (ratio_min <= ratio <= ratio_max and abs_delta <= max_abs_delta_angstrom):
            len_offending.append(
                f"{ai.GetSymbol()}{i}-{aj.GetSymbol()}{j}: {d_obs:.3f} A "
                f"(ref {d_ref:.3f} A, delta={d_obs - d_ref:+.3f} A, ratio={ratio:.2f})"
            )

    len_item = PoseCheckItem(
        name="bond_lengths_within_bounds",
        status="FAIL" if len_offending else "PASS",
        observed_value=round(max_abs_delta, 4),
        threshold=len_threshold,
        details=(
            f"{len(len_offending)}/{n_bonds} bond(s) out of bounds: {len_offending[0]}"
            if len_offending
            else f"All {n_bonds} heavy-atom bond length(s) within bounds (max |delta_d|={max_abs_delta:.3f} A)."
        ),
        offending_items=len_offending,
    )

    # Check 5: Heavy-atom bond angles i-j-k
    ang_threshold = f"angle ratio in [{ratio_min:.2f}, {ratio_max:.2f}]"
    ang_offending: list[str] = []
    worst_ang_dev = 0.0
    n_angles = 0
    for j in range(bound_mol.GetNumAtoms()):
        aj = bound_mol.GetAtomWithIdx(j)
        if aj.GetAtomicNum() <= 1:
            continue
        nbrs = sorted(nb.GetIdx() for nb in aj.GetNeighbors() if nb.GetAtomicNum() > 1)
        if len(nbrs) < 2:
            continue
        for idx_a in range(len(nbrs)):
            for idx_b in range(idx_a + 1, len(nbrs)):
                i, k = nbrs[idx_a], nbrs[idx_b]
                n_angles += 1
                ang_obs = _angle_deg(obs_coords[i], obs_coords[j], obs_coords[k])
                if ref_coords_list:
                    ang_ref = float(
                        np.median([_angle_deg(rc[i], rc[j], rc[k]) for rc in ref_coords_list])
                    )
                else:
                    ang_ref = _fallback_ideal_bond_angle(aj)
                ang_ref = max(ang_ref, 1.0)
                ratio = ang_obs / ang_ref
                worst_ang_dev = max(worst_ang_dev, abs(ratio - 1.0))
                if not (ratio_min <= ratio <= ratio_max):
                    ai = bound_mol.GetAtomWithIdx(i)
                    ak = bound_mol.GetAtomWithIdx(k)
                    ang_offending.append(
                        f"{ai.GetSymbol()}{i}-{aj.GetSymbol()}{j}-{ak.GetSymbol()}{k}: "
                        f"{ang_obs:.1f} deg (ref {ang_ref:.1f} deg, ratio={ratio:.2f})"
                    )

    ang_item = PoseCheckItem(
        name="bond_angles_within_bounds",
        status="FAIL" if ang_offending else "PASS",
        observed_value=round(1.0 + worst_ang_dev, 4) if n_angles > 0 else 1.0,
        threshold=ang_threshold,
        details=(
            f"{len(ang_offending)}/{n_angles} bond angle(s) out of bounds: {ang_offending[0]}"
            if ang_offending
            else f"All {n_angles} heavy-atom bond angle(s) within bounds."
        ),
        offending_items=ang_offending,
    )
    return len_item, ang_item


def _check_aromatic_ring_planarity(
    bound_mol: Chem.Mol,
    *,
    max_out_of_plane_angstrom: float = 0.25,
) -> PoseCheckItem:
    threshold = f"max SVD out-of-plane distance <= {max_out_of_plane_angstrom:.2f} A"
    coords = _conformer_coords(bound_mol, 0)
    ring_info = bound_mol.GetRingInfo()
    offending: list[str] = []
    max_dev = 0.0
    n_arom_rings = 0

    for ring_idx, ring in enumerate(ring_info.AtomRings()):
        if len(ring) not in (5, 6):
            continue
        if not all(bound_mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        n_arom_rings += 1
        pts = coords[list(ring)]
        centered = pts - pts.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        devs = np.abs(centered @ normal)
        ring_max = float(np.max(devs))
        max_dev = max(max_dev, ring_max)
        if ring_max > max_out_of_plane_angstrom:
            worst_atom = ring[int(np.argmax(devs))]
            sym = bound_mol.GetAtomWithIdx(worst_atom).GetSymbol()
            offending.append(
                f"ring_{ring_idx} ({len(ring)}-membered, worst {sym}{worst_atom}): "
                f"{ring_max:.3f} A out of plane"
            )

    if n_arom_rings == 0:
        return PoseCheckItem(
            name="aromatic_ring_planarity",
            status="PASS",
            observed_value=0.0,
            threshold=threshold,
            details="No 5- or 6-membered aromatic rings present.",
        )

    return PoseCheckItem(
        name="aromatic_ring_planarity",
        status="FAIL" if offending else "PASS",
        observed_value=round(max_dev, 4),
        threshold=threshold,
        details=(
            f"{len(offending)}/{n_arom_rings} aromatic ring(s) non-planar (max={max_dev:.3f} A)."
            if offending
            else f"All {n_arom_rings} aromatic ring(s) planar (max={max_dev:.3f} A)."
        ),
        offending_items=offending,
    )


def _check_internal_steric_clashes(
    bound_mol: Chem.Mol,
    *,
    min_vdw_ratio: float = 0.70,
) -> PoseCheckItem:
    threshold = f"d / (r_vdw_i + r_vdw_j) >= {min_vdw_ratio:.2f} for pairs >= 3 bonds apart"
    coords = _conformer_coords(bound_mol, 0)
    topo_dmat = Chem.GetDistanceMatrix(bound_mol)
    pt = Chem.GetPeriodicTable()
    n_atoms = bound_mol.GetNumAtoms()

    min_ratio = 99.0
    offending: list[str] = []
    n_pairs = 0
    for i in range(n_atoms):
        ai = bound_mol.GetAtomWithIdx(i)
        if ai.GetAtomicNum() <= 1:
            continue
        ri = pt.GetRvdw(ai.GetAtomicNum())
        for j in range(i + 1, n_atoms):
            aj = bound_mol.GetAtomWithIdx(j)
            if aj.GetAtomicNum() <= 1:
                continue
            if int(topo_dmat[i, j]) < 3:
                continue
            n_pairs += 1
            rj = pt.GetRvdw(aj.GetAtomicNum())
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            ratio = dist / max(ri + rj, 1e-4)
            min_ratio = min(min_ratio, ratio)
            if ratio < min_vdw_ratio:
                offending.append(
                    f"{ai.GetSymbol()}{i}..{aj.GetSymbol()}{j}: d={dist:.3f} A, ratio={ratio:.3f}"
                )

    if n_pairs == 0:
        return PoseCheckItem(
            name="internal_steric_clashes",
            status="PASS",
            observed_value=None,
            threshold=threshold,
            details="No intramolecular heavy-atom pairs separated by >= 3 bonds.",
        )

    return PoseCheckItem(
        name="internal_steric_clashes",
        status="FAIL" if offending else "PASS",
        observed_value=round(min_ratio, 4),
        threshold=threshold,
        details=(
            f"{len(offending)} intramolecular clash(es) detected (min ratio={min_ratio:.3f})."
            if offending
            else f"Zero intramolecular clashes across {n_pairs} pair(s) (min ratio={min_ratio:.3f})."
        ),
        offending_items=offending,
    )


def _is_extracted_ligand_residue(
    chain: gemmi.Chain,
    res: gemmi.Residue,
    lig_key: tuple[str, str, str] | None,
) -> bool:
    if lig_key is None:
        return False
    return (chain.name, str(res.seqid), res.name) == lig_key


def _resolve_model_index(
    structure: gemmi.Structure,
    pose_idx: int,
    *,
    separate_receptor: bool,
) -> int:
    if len(structure) == 0 or separate_receptor:
        return 0
    if pose_idx < 0 or pose_idx >= len(structure):
        raise ValueError(
            f"Model index {pose_idx} out of range for structure with {len(structure)} model(s)."
        )
    return pose_idx


def _check_protein_steric_clashes(
    structure: gemmi.Structure,
    bound_mol: Chem.Mol,
    lig_key: tuple[str, str, str] | None,
    *,
    model_index: int = 0,
    min_vdw_ratio: float = 0.75,
) -> PoseCheckItem:
    """Evaluate steric clashes against polymer heavy atoms with finite coordinates and `occ > 0.0`."""
    threshold = f"d / (r_vdw_lig + r_vdw_prot) >= {min_vdw_ratio:.2f}"
    if len(structure) == 0:
        return PoseCheckItem(
            name="protein_steric_clashes",
            status="SKIPPED",
            observed_value=None,
            threshold=threshold,
            details="Receptor structure contains no models.",
        )
    if bound_mol.GetNumAtoms() == 0:
        return PoseCheckItem(
            name="protein_steric_clashes",
            status="SKIPPED",
            observed_value=None,
            threshold=threshold,
            details="Ligand contains no usable heavy atoms.",
        )
    if model_index < 0 or model_index >= len(structure):
        raise ValueError(
            f"Model index {model_index} out of range for structure with {len(structure)} model(s)."
        )

    pt = Chem.GetPeriodicTable()
    lig_coords = _conformer_coords(bound_mol, 0)
    lig_radii = np.array(
        [pt.GetRvdw(bound_mol.GetAtomWithIdx(i).GetAtomicNum()) for i in range(bound_mol.GetNumAtoms())],
        dtype=float,
    )
    lig_syms = [f"{bound_mol.GetAtomWithIdx(i).GetSymbol()}{i}" for i in range(bound_mol.GetNumAtoms())]

    model = structure[model_index]
    min_ratio = 99.0
    worst_label = ""
    offending: list[str] = []
    prot_atoms_checked = 0

    for chain in model:
        for res in chain:
            if _is_extracted_ligand_residue(chain, res, lig_key):
                continue
            if not _is_polymer_residue(res):
                continue
            res_label = f"{chain.name}:{res.name}{res.seqid}"
            for atom in res:
                if not _is_usable_heavy_atom(atom):
                    continue
                z = int(atom.element.atomic_number)
                prot_atoms_checked += 1
                p_pos = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                dists = np.linalg.norm(lig_coords - p_pos, axis=1)
                # Quick distance prefilter (max heavy-atom vdW sum < 4.8 A)
                if float(np.min(dists)) > 5.0:
                    continue
                r_prot = pt.GetRvdw(z)
                ratios = dists / (lig_radii + r_prot)
                local_min_idx = int(np.argmin(ratios))
                local_min_ratio = float(ratios[local_min_idx])
                if local_min_ratio < min_ratio:
                    min_ratio = local_min_ratio
                    worst_label = (
                        f"{lig_syms[local_min_idx]} vs {res_label}.{atom.name.strip()} "
                        f"({dists[local_min_idx]:.2f} A, ratio={local_min_ratio:.3f})"
                    )
                clash_idxs = np.where(ratios < min_vdw_ratio)[0]
                for c_idx in clash_idxs:
                    ci = int(c_idx)
                    offending.append(
                        f"{lig_syms[ci]} vs {res_label}.{atom.name.strip()}: "
                        f"d={dists[ci]:.3f} A, ratio={ratios[ci]:.3f}"
                    )

    if prot_atoms_checked == 0:
        return PoseCheckItem(
            name="protein_steric_clashes",
            status="SKIPPED",
            observed_value=None,
            threshold=threshold,
            details="No protein polymer heavy atoms present in structure (protein clash check unevaluable).",
        )

    obs_val = round(min_ratio, 4) if min_ratio < 90.0 else None
    return PoseCheckItem(
        name="protein_steric_clashes",
        status="FAIL" if offending else "PASS",
        observed_value=obs_val,
        threshold=threshold,
        details=(
            f"{len(offending)} colliding atom pair(s); worst: {worst_label}"
            if offending
            else (
                f"Zero protein clashes across {prot_atoms_checked} polymer heavy atoms"
                + (f" (closest: {worst_label})." if worst_label else ".")
            )
        ),
        offending_items=offending[:50],
    )


def _check_cofactor_metal_water_clashes(
    structure: gemmi.Structure,
    bound_mol: Chem.Mol,
    lig_key: tuple[str, str, str] | None,
    *,
    model_index: int = 0,
    cofactor_min_vdw_ratio: float = 0.75,
    water_clash_cutoff_angstrom: float = 2.0,
    fail_on_water_clash: bool = False,
) -> tuple[PoseCheckItem, set[int], set[int]]:
    """Evaluate cofactor, metal-ion (with 1.8-2.6 A N/O/S coordination window), and water clashes.

    Only heavy atoms with finite coordinates and finite positive occupancy (`occ > 0.0`) are
    evaluated; zero-occupancy or non-finite cofactors, metals, and waters are excluded from
    clashes, metal coordination, and water contacts.
    Returns `(check_item, metal_coordinated_lig_atom_indices, water_hbonded_lig_atom_indices)`.
    """
    threshold = (
        f"cofactor vdW ratio >= {cofactor_min_vdw_ratio:.2f}; "
        "metal N/O/S >= 1.60 A (1.8-2.6 A coordination OK) & C-metal >= 2.00 A; "
        f"water >= {water_clash_cutoff_angstrom:.2f} A"
    )
    metal_coord_atoms: set[int] = set()
    water_contact_atoms: set[int] = set()
    if len(structure) == 0:
        return (
            PoseCheckItem(
                name="cofactor_metal_water_clashes",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details="Structure contains no models.",
            ),
            metal_coord_atoms,
            water_contact_atoms,
        )
    if bound_mol.GetNumAtoms() == 0:
        return (
            PoseCheckItem(
                name="cofactor_metal_water_clashes",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details="Ligand contains no usable heavy atoms.",
            ),
            metal_coord_atoms,
            water_contact_atoms,
        )
    if model_index < 0 or model_index >= len(structure):
        raise ValueError(
            f"Model index {model_index} out of range for structure with {len(structure)} model(s)."
        )

    pt = Chem.GetPeriodicTable()
    lig_coords = _conformer_coords(bound_mol, 0)
    n_lig = bound_mol.GetNumAtoms()
    lig_syms = [bound_mol.GetAtomWithIdx(i).GetSymbol() for i in range(n_lig)]
    lig_radii = np.array(
        [pt.GetRvdw(bound_mol.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n_lig)],
        dtype=float,
    )

    hard_failures: list[str] = []
    water_warnings: list[str] = []
    coordination_notes: list[str] = []
    min_observed_dist: float | None = None

    model = structure[model_index]
    for chain in model:
        for res in chain:
            if _is_extracted_ligand_residue(chain, res, lig_key) or _is_polymer_residue(res):
                continue
            rname = res.name.strip().upper()
            res_label = f"{chain.name}:{rname}{res.seqid}"
            heavy_atoms = [a for a in res if _is_usable_heavy_atom(a)]
            if not heavy_atoms:
                continue

            is_water = rname in WATER_RESNAMES
            is_metal = rname in METAL_RESNAMES or (
                len({a.name.strip() for a in heavy_atoms}) == 1
                and all(a.element.name.upper() in METAL_ELEMENTS for a in heavy_atoms)
            )
            is_cofactor = rname in COFACTOR_RESNAMES

            if not (is_water or is_metal or is_cofactor):
                continue

            for atom in heavy_atoms:
                apos = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                dists = np.linalg.norm(lig_coords - apos, axis=1)
                d_min = float(np.min(dists))
                if min_observed_dist is None or d_min < min_observed_dist:
                    min_observed_dist = d_min
                if d_min > 5.0:
                    continue

                if is_cofactor:
                    r_cof = pt.GetRvdw(int(atom.element.atomic_number))
                    ratios = dists / (lig_radii + r_cof)
                    for idx in np.where(ratios < cofactor_min_vdw_ratio)[0]:
                        i = int(idx)
                        hard_failures.append(
                            f"Cofactor clash {lig_syms[i]}{i} vs {res_label}.{atom.name.strip()}: "
                            f"d={dists[i]:.3f} A, ratio={ratios[i]:.3f}"
                        )

                elif is_metal:
                    for i in range(n_lig):
                        d = float(dists[i])
                        if d > 3.0:
                            continue
                        sym = lig_syms[i]
                        if sym in ("N", "O", "S"):
                            if d < 1.60:
                                hard_failures.append(
                                    f"Metal clash {sym}{i} vs {res_label}.{atom.name.strip()}: "
                                    f"d={d:.3f} A (< 1.60 A)"
                                )
                            elif d <= 2.60:
                                metal_coord_atoms.add(i)
                                if 1.80 <= d <= 2.60:
                                    coordination_notes.append(
                                        f"{sym}{i}..{res_label} ({d:.2f} A coordination)"
                                    )
                        elif sym == "C":
                            if d < 2.00:
                                hard_failures.append(
                                    f"Carbon-metal clash C{i} vs {res_label}.{atom.name.strip()}: "
                                    f"d={d:.3f} A (< 2.00 A)"
                                )
                        elif d < 1.60:
                            hard_failures.append(
                                f"Metal clash {sym}{i} vs {res_label}.{atom.name.strip()}: "
                                f"d={d:.3f} A (< 1.60 A)"
                            )

                elif is_water:
                    for i in range(n_lig):
                        d = float(dists[i])
                        if d <= 3.5 and lig_syms[i] in ("N", "O"):
                            water_contact_atoms.add(i)
                        if d < water_clash_cutoff_angstrom:
                            msg = (
                                f"Water overlap {lig_syms[i]}{i} vs {res_label}.{atom.name.strip()}: "
                                f"d={d:.3f} A (< {water_clash_cutoff_angstrom:.2f} A)"
                            )
                            if fail_on_water_clash:
                                hard_failures.append(msg)
                            else:
                                water_warnings.append(msg)

    obs = round(min_observed_dist, 4) if min_observed_dist is not None else None
    if hard_failures:
        return (
            PoseCheckItem(
                name="cofactor_metal_water_clashes",
                status="FAIL",
                observed_value=obs,
                threshold=threshold,
                details=f"{len(hard_failures)} cofactor/metal/water clash(es): {hard_failures[0]}",
                offending_items=[*hard_failures, *water_warnings][:50],
            ),
            metal_coord_atoms,
            water_contact_atoms,
        )

    if water_warnings:
        return (
            PoseCheckItem(
                name="cofactor_metal_water_clashes",
                status="WARN",
                observed_value=obs,
                threshold=threshold,
                details=f"{len(water_warnings)} structural water contact(s) < {water_clash_cutoff_angstrom:.2f} A.",
                offending_items=water_warnings[:50],
            ),
            metal_coord_atoms,
            water_contact_atoms,
        )

    coord_suffix = f" Valid metal coordination: {', '.join(coordination_notes[:3])}." if coordination_notes else ""
    return (
        PoseCheckItem(
            name="cofactor_metal_water_clashes",
            status="PASS",
            observed_value=obs,
            threshold=threshold,
            details=f"Zero cofactor, metal, or water clashes.{coord_suffix}",
        ),
        metal_coord_atoms,
        water_contact_atoms,
    )


def _optimize_polar_hydrogens_fixed_heavy(
    probe_h: Chem.Mol,
    *,
    use_mmff: bool,
) -> Chem.Mol:
    """Sample 60-degree polar/terminal X-H dihedral basins with all heavy atoms fixed."""
    props = AllChem.MMFFGetMoleculeProperties(probe_h, mmffVariant="MMFF94s") if use_mmff else None

    def _relax_hs_only(mol_cand: Chem.Mol) -> float:
        ff = (
            AllChem.MMFFGetMoleculeForceField(mol_cand, props, confId=0)
            if (use_mmff and props is not None)
            else AllChem.UFFGetMoleculeForceField(mol_cand, confId=0)
        )
        if ff is None:
            return float("inf")
        for atom in mol_cand.GetAtoms():
            if atom.GetAtomicNum() > 1:
                ff.AddFixedPoint(atom.GetIdx())
        try:
            ff.Minimize(maxIts=200)
        except RuntimeError:
            pass
        return float(ff.CalcEnergy())

    torsions: list[tuple[int, int, int, int]] = []
    for x_atom in probe_h.GetAtoms():
        if x_atom.GetAtomicNum() <= 1:
            continue
        h_nbrs = [nb.GetIdx() for nb in x_atom.GetNeighbors() if nb.GetAtomicNum() == 1]
        heavy_nbrs = [nb for nb in x_atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if not h_nbrs or len(heavy_nbrs) != 1:
            continue
        a_atom = heavy_nbrs[0]
        bond_ax = probe_h.GetBondBetweenAtoms(a_atom.GetIdx(), x_atom.GetIdx())
        if bond_ax is None or bond_ax.GetBondType() != Chem.BondType.SINGLE:
            continue
        # Focus on heteroatom donors (-OH, -SH, -NH2) where syn/anti planar barriers trap AddHs
        if x_atom.GetAtomicNum() == 6:
            continue
        b_nbrs = [
            nb.GetIdx()
            for nb in a_atom.GetNeighbors()
            if nb.GetAtomicNum() > 1 and nb.GetIdx() != x_atom.GetIdx()
        ]
        if b_nbrs:
            torsions.append((b_nbrs[0], a_atom.GetIdx(), x_atom.GetIdx(), h_nbrs[0]))

    if not torsions:
        return probe_h

    best_mol = Chem.Mol(probe_h)
    best_e = _relax_hs_only(best_mol)
    n_passes = 2 if len(torsions) >= 2 else 1
    for _ in range(n_passes):
        for b_idx, a_idx, x_idx, h_idx in torsions:
            cur_best_mol = best_mol
            cur_best_e = best_e
            for deg in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                cand = Chem.Mol(best_mol)
                try:
                    rdMolTransforms.SetDihedralDeg(
                        cand.GetConformer(0), b_idx, a_idx, x_idx, h_idx, deg
                    )
                except (RuntimeError, ValueError):
                    continue
                e_val = _relax_hs_only(cand)
                if e_val < cur_best_e:
                    cur_best_e = e_val
                    cur_best_mol = cand
            best_mol = cur_best_mol
            best_e = cur_best_e
    return best_mol


def _check_ligand_internal_strain(
    bound_mol: Chem.Mol,
    *,
    local_threshold_kcal: float = 5.0,
    global_threshold_kcal: float = 10.0,
    n_conformers: int = 25,
    random_seed: int = 42,
) -> tuple[PoseCheckItem, PoseStrainResult | None]:
    threshold = (
        f"delta_e_local <= {local_threshold_kcal:.1f} kcal/mol and "
        f"delta_e_global <= {global_threshold_kcal:.1f} kcal/mol"
    )
    single_conf_mol = Chem.Mol(bound_mol)
    if single_conf_mol.GetNumConformers() > 1:
        c0 = Chem.Conformer(single_conf_mol.GetConformer(0))
        single_conf_mol.RemoveAllConformers()
        single_conf_mol.AddConformer(c0, assignId=True)

    had_no_explicit_hs = single_conf_mol.GetNumAtoms() == single_conf_mol.GetNumHeavyAtoms()
    try:
        probe_h = Chem.AddHs(Chem.Mol(single_conf_mol), addCoords=True)
    except (RuntimeError, ValueError) as exc:
        return (
            PoseCheckItem(
                name="ligand_internal_strain_ok",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details=f"Could not add explicit hydrogens for force-field evaluation: {exc}",
            ),
            None,
        )

    has_mmff = bool(AllChem.MMFFHasAllMoleculeParams(probe_h))
    has_uff = bool(AllChem.UFFHasAllMoleculeParams(probe_h))
    if not (has_mmff or has_uff):
        return (
            PoseCheckItem(
                name="ligand_internal_strain_ok",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details="Neither MMFF94s nor UFF covers all atom parameters; strain check skipped.",
            ),
            None,
        )

    strain_input = (
        _optimize_polar_hydrogens_fixed_heavy(probe_h, use_mmff=has_mmff)
        if had_no_explicit_hs
        else single_conf_mol
    )

    try:
        strain = compute_pose_strain(
            strain_input,
            conf_id=0,
            n_conformers=n_conformers,
            random_seed=random_seed,
            local_threshold_kcal=local_threshold_kcal,
            global_threshold_kcal=global_threshold_kcal,
        )
    except (RuntimeError, ValueError) as exc:
        return (
            PoseCheckItem(
                name="ligand_internal_strain_ok",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details=f"Force-field strain calculation unavailable: {exc}",
            ),
            None,
        )

    if (
        strain is None
        or not math.isfinite(strain.delta_e_local_kcal)
        or not math.isfinite(strain.delta_e_global_kcal)
    ):
        return (
            PoseCheckItem(
                name="ligand_internal_strain_ok",
                status="SKIPPED",
                observed_value=None,
                threshold=threshold,
                details="Force-field strain calculation returned unavailable energy.",
            ),
            None,
        )

    offending: list[str] = []
    if strain.delta_e_local_kcal > local_threshold_kcal:
        offending.append(
            f"local strain {strain.delta_e_local_kcal:.2f} kcal/mol > {local_threshold_kcal:.1f} kcal/mol"
        )
    if strain.delta_e_global_kcal > global_threshold_kcal:
        offending.append(
            f"global strain {strain.delta_e_global_kcal:.2f} kcal/mol > {global_threshold_kcal:.1f} kcal/mol"
        )
    status: CheckStatus = "FAIL" if (strain.is_strained or offending) else "PASS"
    return (
        PoseCheckItem(
            name="ligand_internal_strain_ok",
            status=status,
            observed_value=round(float(strain.delta_e_global_kcal), 3),
            threshold=threshold,
            details=(
                f"{strain.forcefield}: local={strain.delta_e_local_kcal:.2f} kcal/mol, "
                f"global={strain.delta_e_global_kcal:.2f} kcal/mol, "
                f"relax_rmsd={strain.relax_rmsd_angstrom:.3f} A."
            ),
            offending_items=offending,
        ),
        strain,
    )


def _usable_protein_heavy_neighbor_pos(
    res: gemmi.Residue,
    target_atom: gemmi.Atom,
) -> np.ndarray | None:
    """Find closest usable covalently bonded heavy-atom antecedent (0.8-1.95 A) in the same residue."""
    tpos = np.array([target_atom.pos.x, target_atom.pos.y, target_atom.pos.z], dtype=float)
    t_alt = target_atom.altloc
    best_d = 99.0
    best_p: np.ndarray | None = None
    for atom in res:
        if atom.name == target_atom.name or not _is_usable_heavy_atom(atom):
            continue
        if t_alt not in ("\x00", "", " ") and atom.altloc not in ("\x00", "", " ", t_alt):
            continue
        p = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
        d = float(np.linalg.norm(p - tpos))
        if 0.8 <= d <= 1.95 and d < best_d:
            best_d = d
            best_p = p
    return best_p


def _compute_complex_geometry_and_buried_polar(
    structure: gemmi.Structure,
    bound_mol: Chem.Mol,
    *,
    lig_key: tuple[str, str, str] | None,
    mean_plddt: float | None,
    strain_result: PoseStrainResult | None,
    metal_coord_atoms: set[int],
    water_contact_atoms: set[int],
    model_index: int = 0,
    hbond_dist_cutoff: float = 3.5,
    hbond_angle_cutoff_h: float = 120.0,
    hbond_angle_cutoff_heavy: float = 100.0,
) -> tuple[PoseGeometrySummary, int, dict[str, Any]]:
    """Compute angle-typed H-bonds across polymer chains + buried unsatisfied polar N/O count.

    Uses only protein and cofactor heavy atoms with finite coordinates and positive occupancy
    (`occ > 0.0`).
    """
    lig_donors, lig_acceptors = get_ligand_donor_acceptor_indices(bound_mol)
    lig_h = Chem.AddHs(Chem.Mol(bound_mol), addCoords=True)
    conf_h = lig_h.GetConformer(0)
    n_heavy = bound_mol.GetNumAtoms()
    lig_coords = _conformer_coords(bound_mol, 0)

    donor_h_coords: dict[int, list[np.ndarray]] = {}
    for d_idx in lig_donors:
        atom = lig_h.GetAtomWithIdx(d_idx)
        donor_h_coords[d_idx] = [
            np.array(
                [
                    conf_h.GetAtomPosition(nbr.GetIdx()).x,
                    conf_h.GetAtomPosition(nbr.GetIdx()).y,
                    conf_h.GetAtomPosition(nbr.GetIdx()).z,
                ],
                dtype=float,
            )
            for nbr in atom.GetNeighbors()
            if nbr.GetAtomicNum() == 1
        ]

    hbonds: list[AngleTypedHBond] = []
    min_prot_dist_per_lig = np.full(n_heavy, np.inf, dtype=float)
    cof_coords: list[np.ndarray] = []

    if len(structure) > 0 and n_heavy > 0:
        if model_index < 0 or model_index >= len(structure):
            raise ValueError(
                f"Model index {model_index} out of range for structure with {len(structure)} model(s)."
            )
        model = structure[model_index]
        for chain in model:
            for res in chain:
                if _is_extracted_ligand_residue(chain, res, lig_key):
                    continue
                if _is_polymer_residue(res):
                    resnum = int(res.seqid.num)
                    res_label = f"{res.name}{resnum}"
                    r_donors = _PROTEIN_BACKBONE_DONORS | _PROTEIN_SIDECHAIN_DONORS.get(res.name, set())
                    r_acceptors = _PROTEIN_BACKBONE_ACCEPTORS | _PROTEIN_SIDECHAIN_ACCEPTORS.get(
                        res.name, set()
                    )
                    for atom in res:
                        if not _is_usable_heavy_atom(atom):
                            continue
                        apos = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                        dists = np.linalg.norm(lig_coords - apos, axis=1)
                        min_prot_dist_per_lig = np.minimum(min_prot_dist_per_lig, dists)
                        close_indices = np.where(dists <= hbond_dist_cutoff)[0]
                        if len(close_indices) == 0:
                            continue
                        is_p_acc = atom.name in r_acceptors
                        is_p_don = atom.name in r_donors
                        p_ant = _usable_protein_heavy_neighbor_pos(res, atom) if (is_p_don or is_p_acc) else None
                        for idx in close_indices:
                            i = int(idx)
                            dist = float(dists[i])
                            sym = bound_mol.GetAtomWithIdx(i).GetSymbol()
                            if is_p_acc and i in lig_donors:
                                best_ang = 0.0
                                for h_pos in donor_h_coords.get(i, []):
                                    best_ang = max(best_ang, _angle_deg(lig_coords[i], h_pos, apos))
                                if best_ang >= hbond_angle_cutoff_h:
                                    hbonds.append(
                                        AngleTypedHBond(
                                            direction="LIG_DONOR_TO_PROT_ACC",
                                            protein_residue=res_label,
                                            protein_atom=atom.name,
                                            ligand_atom_idx=i,
                                            ligand_atom_symbol=sym,
                                            distance_angstrom=round(dist, 3),
                                            angle_deg=round(best_ang, 1),
                                        )
                                    )
                            if is_p_don and i in lig_acceptors and p_ant is not None:
                                ang = _angle_deg(p_ant, apos, lig_coords[i])
                                if ang >= hbond_angle_cutoff_heavy:
                                    hbonds.append(
                                        AngleTypedHBond(
                                            direction="PROT_DONOR_TO_LIG_ACC",
                                            protein_residue=res_label,
                                            protein_atom=atom.name,
                                            ligand_atom_idx=i,
                                            ligand_atom_symbol=sym,
                                            distance_angstrom=round(dist, 3),
                                            angle_deg=round(ang, 1),
                                        )
                                    )
                elif res.name.strip().upper() in COFACTOR_RESNAMES:
                    for atom in res:
                        if _is_usable_heavy_atom(atom):
                            cof_coords.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float))

    used_hbonds = hbonds

    min_cof_dist: float | None = None
    if cof_coords and n_heavy > 0:
        cof_arr = np.vstack(cof_coords)
        dmat = np.linalg.norm(lig_coords[:, None, :] - cof_arr[None, :, :], axis=2)
        min_cof_dist = round(float(np.min(dmat)), 3)

    geom = PoseGeometrySummary(
        total_hbonds=len(used_hbonds),
        active_site_hbonds=sum(1 for h in used_hbonds if h.in_active_site),
        active_site_heavy_contacts_4a=0,
        active_site_residues_contacted=[],
        min_cofactor_dist_angstrom=min_cof_dist,
        ligand_plddt=round(float(mean_plddt), 2) if mean_plddt is not None else None,
        strain_local_kcal=round(float(strain_result.delta_e_local_kcal), 2) if strain_result else None,
        strain_global_kcal=round(float(strain_result.delta_e_global_kcal), 2) if strain_result else None,
        hbonds=used_hbonds,
    )

    hbonded_lig_idxs = {h.ligand_atom_idx for h in used_hbonds}
    polar_feature_idxs = lig_donors | lig_acceptors
    unsatisfied: list[dict[str, Any]] = []
    for i in range(n_heavy):
        atom = bound_mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum() not in (7, 8) or i not in polar_feature_idxs:
            continue
        min_d = float(min_prot_dist_per_lig[i])
        if min_d <= 4.0 and i not in hbonded_lig_idxs and i not in metal_coord_atoms and i not in water_contact_atoms:
            unsatisfied.append(
                {
                    "atom_idx": i,
                    "symbol": atom.GetSymbol(),
                    "min_protein_distance_angstrom": round(min_d, 3),
                }
            )

    diag = {
        "count": len(unsatisfied),
        "atom_indices": [x["atom_idx"] for x in unsatisfied],
        "atoms": unsatisfied,
    }
    return geom, len(unsatisfied), diag


def _parse_covalent_residue_spec(spec: str) -> tuple[str | None, str | None, int | None]:
    """Parse specs like `'CYS113'`, `'A:CYS797'`, `'Cys-113'`, or `'113'`."""
    raw = spec.strip()
    chain_part: str | None = None
    rest = raw
    if ":" in raw:
        c_tok, rest = raw.split(":", 1)
        chain_part = c_tok.strip() or None
    m = re.fullmatch(r"([A-Za-z]{3})?[\s\-_]*(-?\d+)", rest.strip())
    if not m:
        raise ValueError(
            f"Invalid covalent residue specifier {spec!r} (expected e.g. 'CYS113' or 'A:CYS797')."
        )
    res_name = m.group(1).upper() if m.group(1) else None
    res_num = int(m.group(2))
    return chain_part, res_name, res_num


def _identify_electrophilic_warhead_centers(
    bound_mol: Chem.Mol,
    warhead_idxs: list[int],
) -> list[tuple[int, int]]:
    """Identify `(electrophilic_atom_idx, reference_neighbor_idx)` pairs inside mapped warhead atoms."""
    wset = set(warhead_idxs)
    pairs: list[tuple[int, int]] = []
    for idx in warhead_idxs:
        atom = bound_mol.GetAtomWithIdx(idx)
        z = atom.GetAtomicNum()
        # Boron (boronic acid), Sulfur attached to F (SuFEx), or Carbon in Michael/haloacetamide/nitrile/epoxide/lactam
        if z == 5:
            nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            if nbrs:
                pairs.append((idx, nbrs[0]))
            continue
        if z == 16:
            f_nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 9]
            if f_nbrs:
                pairs.append((idx, f_nbrs[0]))
            continue
        if z != 6:
            continue

        # Halomethyl carbon (chloro/bromoacetamide)
        halo_nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() in (17, 35)]
        if halo_nbrs:
            pairs.append((idx, halo_nbrs[0]))
            continue

        # Nitrile / cyanamide sp carbon (C#N)
        triple_n = [
            nb.GetIdx()
            for nb in atom.GetNeighbors()
            if nb.GetAtomicNum() == 7
            and bound_mol.GetBondBetweenAtoms(idx, nb.GetIdx()).GetBondType() == Chem.BondType.TRIPLE
        ]
        if triple_n:
            pairs.append((idx, triple_n[0]))
            continue

        # Terminal / beta unsaturated Michael carbon (C=C or C#C not directly C=O)
        has_carbonyl_o = any(
            nb.GetAtomicNum() == 8
            and bound_mol.GetBondBetweenAtoms(idx, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            for nb in atom.GetNeighbors()
        )
        if not has_carbonyl_o:
            unsat_c = [
                nb.GetIdx()
                for nb in atom.GetNeighbors()
                if nb.GetIdx() in wset
                and nb.GetAtomicNum() == 6
                and bound_mol.GetBondBetweenAtoms(idx, nb.GetIdx()).GetBondType()
                in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
            ]
            if unsat_c:
                # Prefer the beta carbon (the unsaturated carbon NOT directly attached to C=O or S=O)
                is_alpha = any(
                    nb.GetIdx() in wset and nb.GetAtomicNum() in (6, 16) and nb.GetIdx() not in unsat_c
                    for nb in atom.GetNeighbors()
                )
                if not is_alpha:
                    pairs.append((idx, unsat_c[0]))
                    continue

            # Strained 3-membered epoxide/aziridine carbon
            het_3ring = [
                nb.GetIdx()
                for nb in atom.GetNeighbors()
                if nb.GetIdx() in wset and nb.GetAtomicNum() in (7, 8) and atom.IsInRingSize(3)
            ]
            if het_3ring:
                pairs.append((idx, het_3ring[0]))
                continue

        # Beta-lactam carbonyl carbon
        if has_carbonyl_o and atom.IsInRingSize(4):
            carb_o = [
                nb.GetIdx()
                for nb in atom.GetNeighbors()
                if nb.GetAtomicNum() == 8
                and bound_mol.GetBondBetweenAtoms(idx, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            ]
            if carb_o:
                pairs.append((idx, carb_o[0]))

    if pairs:
        return pairs

    # Generic fallback across highlighted warhead atoms
    for idx in warhead_idxs:
        atom = bound_mol.GetAtomWithIdx(idx)
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
        if nbrs:
            pairs.append((idx, nbrs[0]))
    return pairs


def _collect_covalent_nucleophiles(
    model: gemmi.Model,
    covalent_residue: str | None,
) -> list[tuple[str, str, np.ndarray]]:
    cand_nucleophiles: list[tuple[str, str, np.ndarray]] = []
    if covalent_residue is not None:
        req_chain, req_rname, req_rnum = _parse_covalent_residue_spec(covalent_residue)
        for chain in model:
            if req_chain is not None and chain.name != req_chain:
                continue
            for res in chain:
                if not _is_polymer_residue(res):
                    continue
                if req_rnum is not None and int(res.seqid.num) != req_rnum:
                    continue
                rname = res.name.strip().upper()
                if req_rname is not None and rname != req_rname:
                    continue
                nu_name = _NUCLEOPHILE_ATOM_BY_RES.get(rname)
                target_atoms = (
                    [a for a in res if a.name.strip() == nu_name and _is_usable_heavy_atom(a)]
                    if nu_name
                    else [
                        a
                        for a in res
                        if int(a.element.atomic_number) in (7, 8, 16) and _is_usable_heavy_atom(a)
                    ]
                )
                for atom in target_atoms:
                    cand_nucleophiles.append(
                        (
                            f"{chain.name}:{rname}{int(res.seqid.num)}",
                            atom.name.strip(),
                            np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float),
                        )
                    )
    else:
        for chain in model:
            for res in chain:
                if not _is_polymer_residue(res):
                    continue
                rname = res.name.strip().upper()
                if rname not in _AUTO_POCKET_NUCLEOPHILES:
                    continue
                nu_name = _NUCLEOPHILE_ATOM_BY_RES[rname]
                for atom in res:
                    if atom.name.strip() == nu_name and _is_usable_heavy_atom(atom):
                        cand_nucleophiles.append(
                            (
                                f"{chain.name}:{rname}{int(res.seqid.num)}",
                                nu_name,
                                np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float),
                            )
                        )
    return cand_nucleophiles


def _evaluate_covalent_warhead_geometry(
    structure: gemmi.Structure,
    bound_mol: Chem.Mol,
    canonical_smiles: str,
    *,
    covalent_residue: str | None = None,
    model_indices: Sequence[int] | None = None,
    pocket_cutoff_angstrom: float = 4.5,
) -> dict[str, Any] | None:
    """Optional non-gating covalent warhead distance & approach-angle diagnostic across conformers."""
    if len(structure) == 0:
        return None

    reactivity: ReactivityProfile = profile_chemical_reactivity(canonical_smiles)
    is_targeted = reactivity.tier == "TARGETED_COVALENT_WARHEAD"
    has_warhead = bool(reactivity.warhead_names)
    if not (is_targeted or (has_warhead and covalent_residue is not None)):
        return None
    if not reactivity.highlighted_atom_indices:
        return None

    # Map `reactivity.smiles` atom indices onto `bound_mol`
    react_mol = Chem.MolFromSmiles(reactivity.smiles)
    if react_mol is None:
        return None
    match = _strip_all_stereo_copy(bound_mol).GetSubstructMatch(
        _strip_all_stereo_copy(react_mol), useChirality=False
    )
    if len(match) != react_mol.GetNumAtoms():
        return None

    mapped_warhead_idxs = sorted(
        {match[i] for i in reactivity.highlighted_atom_indices if 0 <= i < len(match)}
    )
    if not mapped_warhead_idxs:
        return None

    reactive_pairs = _identify_electrophilic_warhead_centers(bound_mol, mapped_warhead_idxs)
    if not reactive_pairs:
        return None

    n_confs = bound_mol.GetNumConformers()
    if model_indices is not None and len(model_indices) != n_confs:
        raise ValueError(
            f"model_indices length ({len(model_indices)}) does not match conformer count ({n_confs})."
        )
    nucleophiles_by_model: dict[int, list[tuple[str, str, np.ndarray]]] = {}
    conformer_summaries: list[dict[str, Any]] = []
    any_within_pocket_cutoff = False
    any_nucleophiles = False

    for conf_idx in range(n_confs):
        m_idx = 0 if model_indices is None else int(model_indices[conf_idx])
        if m_idx < 0 or m_idx >= len(structure):
            raise ValueError(
                f"Model index {m_idx} out of range for structure with {len(structure)} model(s)."
            )
        if m_idx not in nucleophiles_by_model:
            nucleophiles_by_model[m_idx] = _collect_covalent_nucleophiles(
                structure[m_idx], covalent_residue
            )
        cand_nucleophiles = nucleophiles_by_model[m_idx]
        if not cand_nucleophiles:
            continue
        any_nucleophiles = True

        coords = _conformer_coords(bound_mol, conf_idx)
        warhead_pts = coords[mapped_warhead_idxs]
        best_for_conf: dict[str, Any] | None = None

        for res_lbl, nu_atom, nu_pos in cand_nucleophiles:
            min_wh_dist = float(np.min(np.linalg.norm(warhead_pts - nu_pos, axis=1)))
            if min_wh_dist <= pocket_cutoff_angstrom:
                any_within_pocket_cutoff = True

            for e_idx, nbr_idx in reactive_pairs:
                e_pos = coords[e_idx]
                nbr_pos = coords[nbr_idx]
                e_dist = float(np.linalg.norm(e_pos - nu_pos))
                ang = _angle_deg(nu_pos, e_pos, nbr_pos)
                if best_for_conf is None or e_dist < best_for_conf["warhead_to_nucleophile_distance_angstrom"]:
                    best_for_conf = {
                        "conformer_index": conf_idx,
                        "target_residue": res_lbl,
                        "nucleophile_atom": nu_atom,
                        "electrophile_atom_idx": e_idx,
                        "electrophile_atom_symbol": bound_mol.GetAtomWithIdx(e_idx).GetSymbol(),
                        "warhead_to_nucleophile_distance_angstrom": round(e_dist, 3),
                        "min_warhead_atom_distance_angstrom": round(min_wh_dist, 3),
                        "approach_angle_deg": round(ang, 1),
                    }

        if best_for_conf is not None:
            conformer_summaries.append(best_for_conf)

    if not any_nucleophiles:
        if covalent_residue is not None:
            return {
                "triggered": True,
                "non_gating": True,
                "warhead_names": reactivity.warhead_names,
                "requested_covalent_residue": covalent_residue,
                "residue_found": False,
                "note": f"Requested covalent residue {covalent_residue!r} not found in receptor structure.",
            }
        return None

    if covalent_residue is None and not any_within_pocket_cutoff:
        return None
    if not conformer_summaries:
        return None

    best_overall = min(
        conformer_summaries,
        key=lambda item: item["warhead_to_nucleophile_distance_angstrom"],
    )
    return {
        "triggered": True,
        "non_gating": True,
        "warhead_names": reactivity.warhead_names,
        "highlighted_atom_indices": mapped_warhead_idxs,
        "target_residue": best_overall["target_residue"],
        "nucleophile_atom": best_overall["nucleophile_atom"],
        "n_conformers_evaluated": n_confs,
        "best_conformer_index": best_overall["conformer_index"],
        "warhead_to_nucleophile_distance_angstrom": best_overall["warhead_to_nucleophile_distance_angstrom"],
        "min_warhead_atom_distance_angstrom": best_overall["min_warhead_atom_distance_angstrom"],
        "approach_angle_deg": best_overall["approach_angle_deg"],
        "conformers": conformer_summaries,
    }


def _skipped_item(name: str, threshold: str, reason: str) -> PoseCheckItem:
    return PoseCheckItem(
        name=name,
        status="SKIPPED",
        observed_value=None,
        threshold=threshold,
        details=reason,
    )


def _build_unusable_ligand_checks(
    reason: str,
    *,
    local_strain_threshold_kcal: float = 5.0,
    global_strain_threshold_kcal: float = 10.0,
    water_clash_cutoff_angstrom: float = 2.0,
) -> list[PoseCheckItem]:
    skip_msg = "Skipped because ligand residue contains no usable heavy atoms with finite coordinates and positive occupancy (> 0)."
    return [
        PoseCheckItem(
            name="smiles_connectivity_preserved",
            status="FAIL",
            observed_value="unusable_ligand",
            threshold="connectivity InChIKey block & heavy-atom bond graph match template SMILES",
            details=reason,
            offending_items=[reason],
        ),
        _skipped_item(
            "tetrahedral_chirality_preserved",
            "100% specified absolute tetrahedral stereocenters match 3D CIP chirality",
            skip_msg,
        ),
        _skipped_item(
            "double_bond_stereo_preserved",
            "100% specified (E)/(Z) double-bond stereocenters preserved in 3D",
            skip_msg,
        ),
        _skipped_item(
            "bond_lengths_within_bounds",
            "ratio in [0.75, 1.25] and |delta_d| <= 0.25 A",
            skip_msg,
        ),
        _skipped_item("bond_angles_within_bounds", "angle ratio in [0.75, 1.25]", skip_msg),
        _skipped_item(
            "aromatic_ring_planarity",
            "max SVD out-of-plane distance <= 0.25 A",
            skip_msg,
        ),
        _skipped_item(
            "internal_steric_clashes",
            "d / (r_vdw_i + r_vdw_j) >= 0.70 for pairs >= 3 bonds apart",
            skip_msg,
        ),
        _skipped_item(
            "protein_steric_clashes",
            "d / (r_vdw_lig + r_vdw_prot) >= 0.75",
            skip_msg,
        ),
        _skipped_item(
            "cofactor_metal_water_clashes",
            (
                "cofactor vdW ratio >= 0.75; "
                "metal N/O/S >= 1.60 A (1.8-2.6 A coordination OK) & C-metal >= 2.00 A; "
                f"water >= {water_clash_cutoff_angstrom:.2f} A"
            ),
            skip_msg,
        ),
        _skipped_item(
            "ligand_internal_strain_ok",
            (
                f"delta_e_local <= {local_strain_threshold_kcal:.1f} kcal/mol and "
                f"delta_e_global <= {global_strain_threshold_kcal:.1f} kcal/mol"
            ),
            skip_msg,
        ),
    ]


_STATUS_SEVERITY: dict[CheckStatus, int] = {
    "PASS": 0,
    "SKIPPED": 1,
    "WARN": 2,
    "FAIL": 3,
}


def _evaluate_single_pose_checks(
    bound_mol: Chem.Mol,
    structure: gemmi.Structure,
    tmpl_mol: Chem.Mol,
    parent_ik: str,
    lig_key: tuple[str, str, str] | None,
    *,
    model_index: int = 0,
    connectivity_load_error: str | None = None,
    local_strain_threshold_kcal: float = 5.0,
    global_strain_threshold_kcal: float = 10.0,
    fail_on_water_clash: bool = False,
) -> tuple[list[PoseCheckItem], bool, PoseStrainResult | None, set[int], set[int]]:
    chk1, conn_ok = _check_smiles_connectivity(
        bound_mol,
        tmpl_mol,
        parent_ik,
        connectivity_load_error=connectivity_load_error,
    )

    if conn_ok:
        chk2 = _check_tetrahedral_chirality(bound_mol, tmpl_mol)
        chk3 = _check_double_bond_stereo(bound_mol, tmpl_mol)
        chk4, chk5 = _check_bond_lengths_and_angles(bound_mol)
        chk6 = _check_aromatic_ring_planarity(bound_mol)
        chk7 = _check_internal_steric_clashes(bound_mol)
    else:
        skip_msg = "Skipped because 3D ligand connectivity did not match template SMILES."
        chk2 = _skipped_item(
            "tetrahedral_chirality_preserved",
            "100% specified absolute tetrahedral stereocenters match 3D CIP chirality",
            skip_msg,
        )
        chk3 = _skipped_item(
            "double_bond_stereo_preserved",
            "100% specified (E)/(Z) double-bond stereocenters preserved in 3D",
            skip_msg,
        )
        chk4 = _skipped_item(
            "bond_lengths_within_bounds",
            "ratio in [0.75, 1.25] and |delta_d| <= 0.25 A",
            skip_msg,
        )
        chk5 = _skipped_item("bond_angles_within_bounds", "angle ratio in [0.75, 1.25]", skip_msg)
        chk6 = _skipped_item(
            "aromatic_ring_planarity",
            "max SVD out-of-plane distance <= 0.25 A",
            skip_msg,
        )
        chk7 = _skipped_item(
            "internal_steric_clashes",
            "d / (r_vdw_i + r_vdw_j) >= 0.70 for pairs >= 3 bonds apart",
            skip_msg,
        )

    chk8 = _check_protein_steric_clashes(structure, bound_mol, lig_key, model_index=model_index)
    chk9, metal_coord_atoms, water_contact_atoms = _check_cofactor_metal_water_clashes(
        structure,
        bound_mol,
        lig_key,
        model_index=model_index,
        fail_on_water_clash=fail_on_water_clash,
    )

    if conn_ok:
        chk10, strain_res = _check_ligand_internal_strain(
            bound_mol,
            local_threshold_kcal=local_strain_threshold_kcal,
            global_threshold_kcal=global_strain_threshold_kcal,
        )
    else:
        chk10 = _skipped_item(
            "ligand_internal_strain_ok",
            (
                f"delta_e_local <= {local_strain_threshold_kcal:.1f} kcal/mol and "
                f"delta_e_global <= {global_strain_threshold_kcal:.1f} kcal/mol"
            ),
            "Skipped because 3D ligand connectivity did not match template SMILES.",
        )
        strain_res = None

    return (
        [chk1, chk2, chk3, chk4, chk5, chk6, chk7, chk8, chk9, chk10],
        conn_ok,
        strain_res,
        metal_coord_atoms,
        water_contact_atoms,
    )


def _get_pose_plddt(mol: Chem.Mol) -> float | None:
    if mol.HasProp("_litmus_pose_plddt"):
        try:
            val = float(mol.GetProp("_litmus_pose_plddt"))
            return round(val, 2) if math.isfinite(val) else None
        except ValueError:
            return None
    return None


def _split_conformer_mols(multi_conf_mol: Chem.Mol) -> list[Chem.Mol]:
    n_confs = multi_conf_mol.GetNumConformers()
    model_plddts: list[float | None] | None = None
    if multi_conf_mol.HasProp("_litmus_model_plddts_json"):
        try:
            parsed = json.loads(multi_conf_mol.GetProp("_litmus_model_plddts_json"))
            if isinstance(parsed, list) and len(parsed) == n_confs:
                model_plddts = [
                    round(float(v), 2)
                    if isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                    else None
                    for v in parsed
                ]
        except (ValueError, TypeError):
            model_plddts = None
    if n_confs <= 1:
        if model_plddts is not None:
            if model_plddts[0] is not None:
                multi_conf_mol.SetDoubleProp("_litmus_pose_plddt", model_plddts[0])
            else:
                multi_conf_mol.ClearProp("_litmus_pose_plddt")
        return [multi_conf_mol]
    poses: list[Chem.Mol] = []
    for c_idx in range(n_confs):
        single = Chem.Mol(multi_conf_mol)
        conf_copy = Chem.Conformer(multi_conf_mol.GetConformer(c_idx))
        single.RemoveAllConformers()
        single.AddConformer(conf_copy, assignId=True)
        single.GetConformer(0).Set3D(True)
        single.ClearProp("_litmus_model_plddts_json")
        if model_plddts is not None:
            val = model_plddts[c_idx]
            if val is not None:
                single.SetDoubleProp("_litmus_pose_plddt", val)
            else:
                single.ClearProp("_litmus_pose_plddt")
        try:
            Chem.AssignStereochemistryFrom3D(single, confId=0)
        except (RuntimeError, ValueError):
            pass
        poses.append(single)
    return poses


def _rollup_multi_pose_checks(per_pose_checks: list[list[PoseCheckItem]]) -> list[PoseCheckItem]:
    n_poses = len(per_pose_checks)
    rolled: list[PoseCheckItem] = []
    for check_idx in range(len(per_pose_checks[0])):
        col_items = [pose_checks[check_idx] for pose_checks in per_pose_checks]
        worst_pose_idx = max(
            range(n_poses),
            key=lambda p_i: _STATUS_SEVERITY[col_items[p_i].status],
        )
        worst = col_items[worst_pose_idx]
        if worst.status == "PASS":
            rolled.append(
                PoseCheckItem(
                    name=worst.name,
                    status="PASS",
                    observed_value=worst.observed_value,
                    threshold=worst.threshold,
                    details=f"Passed across all {n_poses} poses ({worst.details or ''}).".strip(),
                )
            )
            continue

        offending_agg: list[str] = []
        bad_poses: list[int] = []
        for p_i, item in enumerate(col_items):
            if item.status == worst.status:
                bad_poses.append(p_i)
                if item.offending_items:
                    offending_agg.extend(f"pose_{p_i}: {off}" for off in item.offending_items)
                elif item.details:
                    offending_agg.append(f"pose_{p_i}: {item.details}")
        rolled.append(
            PoseCheckItem(
                name=worst.name,
                status=worst.status,
                observed_value=worst.observed_value,
                threshold=worst.threshold,
                details=(
                    f"{len(bad_poses)}/{n_poses} pose(s) {worst.status} "
                    f"(poses {bad_poses}; worst pose_{worst_pose_idx}: {worst.details or ''})"
                ),
                offending_items=offending_agg[:50],
            )
        )
    return rolled


def _assemble_valid_multiconformer_mol(
    valid_poses: list[Chem.Mol],
    model_indices: list[int] | None = None,
) -> tuple[Chem.Mol, list[int]]:
    idx_list = list(model_indices) if model_indices is not None else [0] * len(valid_poses)
    base = Chem.Mol(valid_poses[0])
    kept_indices = [idx_list[0]]
    if len(valid_poses) == 1:
        return base, kept_indices
    base_plain = _strip_all_stereo_copy(base)
    base_syms_sorted = sorted(a.GetSymbol() for a in base.GetAtoms())
    for extra, m_idx in zip(valid_poses[1:], idx_list[1:], strict=True):
        if sorted(a.GetSymbol() for a in extra.GetAtoms()) != base_syms_sorted:
            continue
        match = _strip_all_stereo_copy(extra).GetSubstructMatch(base_plain, useChirality=False)
        if len(match) != base.GetNumAtoms():
            continue
        econf = extra.GetConformer(0)
        nconf = Chem.Conformer(base.GetNumAtoms())
        for tgt_idx, src_idx in enumerate(match):
            p = econf.GetAtomPosition(src_idx)
            nconf.SetAtomPosition(tgt_idx, Point3D(p.x, p.y, p.z))
        nconf.Set3D(True)
        base.AddConformer(nconf, assignId=True)
        kept_indices.append(m_idx)
    return base, kept_indices


def check_pose_plausibility(
    pose_path: str | Path,
    template_smiles: str,
    *,
    receptor_path: str | Path | None = None,
    ligand_chain_id: str | None = None,
    pose_index: int | None = None,
    covalent_residue: str | None = None,
    local_strain_threshold_kcal: float = 5.0,
    global_strain_threshold_kcal: float = 10.0,
    fail_on_water_clash: bool = False,
    b_factor_is_plddt: bool = False,
) -> PosePlausibilityReport:
    """Run all 10 3D physical & stereochemical plausibility checks plus non-gating diagnostics.

    Enforces a uniform positive-occupancy (`occ > 0.0`) and finite-coordinate policy across all
    protein, ligand, cofactor, metal, water, and covalent-nucleophile heavy atoms in both
    experimental (X-ray/cryo-EM) and predicted structures. Predicted structures default to
    `occ = 1.0` (mmCIF `?`/`.` occupancy values parse as `1.0`); note that fixed-column `.pdb`
    records with blank occupancy columns 55-60 and a populated B-factor column parse as `occ = 0.0`
    in Gemmi. When a selected ligand residue has zero usable heavy atoms, returns a
    failing `PosePlausibilityReport` (`overall_passed=False`, `mean_ligand_plddt=None`).
    """
    local_strain_threshold_kcal = validate_finite_float(
        local_strain_threshold_kcal,
        field_name="local_strain_threshold_kcal",
        min_value=0.0,
    )
    global_strain_threshold_kcal = validate_finite_float(
        global_strain_threshold_kcal,
        field_name="global_strain_threshold_kcal",
        min_value=0.0,
    )
    if pose_index is not None and (
        isinstance(pose_index, bool) or not isinstance(pose_index, int) or pose_index < 0
    ):
        raise ValueError(
            f"Invalid pose_index {pose_index!r}; expected a non-negative integer or None."
        )

    pose_p = _validate_pose_or_receptor_path(pose_path, role="Pose", allow_sdf=True)
    rec_p = (
        _validate_pose_or_receptor_path(receptor_path, role="Receptor", allow_sdf=False)
        if receptor_path is not None
        else None
    )
    tmpl_mol, parent_smi, parent_ik, _fc = standardize_single_api_parent(template_smiles)

    connectivity_load_error: str | None = None
    mean_plddt: float | None = None
    pose_mols: list[Chem.Mol] = []
    n_models_in_cif: int | None = None

    if is_sdf_path(pose_p):
        if rec_p is None:
            raise ValueError(
                "A separate receptor_path (.pdb or .cif) is required when pose_path is an .sdf/.sdf.gz file."
            )
        structure = gemmi.read_structure(str(rec_p))
        if len(structure) == 0:
            raise ValueError(f"Receptor structure contains no models: {rec_p}")
        pose_mols, mean_plddt = load_sdf_pose_mols(pose_p, template_smiles)
    else:
        if pose_index is not None:
            pose_struct_meta = gemmi.read_structure(str(pose_p))
            n_models_in_cif = len(pose_struct_meta)
            if n_models_in_cif == 0:
                raise ValueError(f"Structure contains no models: {pose_p}")
            if pose_index >= n_models_in_cif:
                raise ValueError(
                    f"pose_index {pose_index} out of range for {n_models_in_cif} pose(s) in {pose_p.name}."
                )
        try:
            structure, bound_mol, mean_plddt = load_pose_complex(
                pose_p,
                template_smiles,
                receptor_path=rec_p,
                ligand_chain_id=ligand_chain_id,
                b_factor_is_plddt=b_factor_is_plddt,
                model_index=pose_index,
            )
            pose_mols = _split_conformer_mols(bound_mol)
        except _UnusableLigandResidueError as exc:
            pose_struct = gemmi.read_structure(str(pose_p))
            n_models = max(len(pose_struct), 1)
            if pose_index is not None and pose_index >= n_models:
                raise ValueError(
                    f"pose_index {pose_index} out of range for {n_models} pose(s) in {pose_p.name}."
                ) from exc
            unusable_checks = _build_unusable_ligand_checks(
                str(exc),
                local_strain_threshold_kcal=local_strain_threshold_kcal,
                global_strain_threshold_kcal=global_strain_threshold_kcal,
            )
            unusable_diag: dict[str, Any] = {
                "n_poses_in_file": n_models,
                "unusable_ligand_reason": str(exc),
            }
            if pose_index is not None:
                unusable_diag["pose_index_evaluated"] = pose_index
            elif n_models == 1:
                unusable_diag["pose_index_evaluated"] = 0
            else:
                unusable_diag["poses_evaluated"] = list(range(n_models))
            return PosePlausibilityReport(
                pose_path=str(pose_p),
                receptor_path=str(rec_p) if rec_p is not None else None,
                template_smiles=template_smiles,
                ligand_chain_id=ligand_chain_id or exc.chain_name,
                overall_passed=False,
                checks_passed=0,
                checks_failed=1,
                checks_skipped=9,
                checks=unusable_checks,
                geometry=None,
                buried_unsatisfied_polar_count=None,
                mean_ligand_plddt=None,
                diagnostics=unusable_diag,
            )
        except (ValueError, RuntimeError) as exc:
            msg = str(exc)
            if (
                "heavy atom count mismatch" in msg.lower()
                or "failed to match cif ligand connectivity" in msg.lower()
            ):
                connectivity_load_error = msg
                structure = gemmi.read_structure(str(rec_p if rec_p is not None else pose_p))
                pose_struct = gemmi.read_structure(str(pose_p))
                lig_chain, residue = _find_ligand_residue(
                    pose_struct,
                    chain_id=ligand_chain_id,
                    expected_heavy_atoms=tmpl_mol.GetNumHeavyAtoms(),
                    model_index=pose_index,
                )
                raw_mol, bfs = _build_raw_heavy_mol(residue)
                try:
                    rdDetermineBonds.DetermineConnectivity(raw_mol)
                except (ValueError, RuntimeError):
                    pass
                if rec_p is None:
                    raw_mol.SetProp("_litmus_ligand_chain", str(lig_chain.name))
                    raw_mol.SetProp("_litmus_ligand_seqid", str(residue.seqid))
                    raw_mol.SetProp("_litmus_ligand_resname", str(residue.name))
                pose_mols = [raw_mol]
                mean_plddt = _b_factors_as_plddt(
                    pose_p, bfs, b_factor_is_plddt=b_factor_is_plddt
                )
            else:
                raise

    if n_models_in_cif is not None and pose_index is not None:
        n_total_poses = n_models_in_cif
        eval_entries: list[tuple[int, Chem.Mol]] = [(pose_index, pose_mols[0])]
    else:
        n_total_poses = len(pose_mols)
        if pose_index is not None:
            if pose_index >= n_total_poses:
                raise ValueError(
                    f"pose_index {pose_index} out of range for {n_total_poses} pose(s) in {pose_p.name}."
                )
            eval_entries = [(pose_index, pose_mols[pose_index])]
        else:
            eval_entries = list(enumerate(pose_mols))

    first_pose_idx, first_mol = eval_entries[0]
    if connectivity_load_error is None:
        mean_plddt = _get_pose_plddt(first_mol)
    lig_key: tuple[str, str, str] | None = None
    if first_mol.HasProp("_litmus_ligand_chain"):
        lig_key = (
            first_mol.GetProp("_litmus_ligand_chain"),
            first_mol.GetProp("_litmus_ligand_seqid"),
            first_mol.GetProp("_litmus_ligand_resname"),
        )
    eff_chain_id = ligand_chain_id or (lig_key[0] if lig_key is not None else None)
    separate_receptor = rec_p is not None

    per_pose_checks: list[list[PoseCheckItem]] = []
    per_pose_summaries: list[dict[str, Any]] = []
    valid_conn_mols: list[Chem.Mol] = []
    valid_model_indices: list[int] = []
    primary_conn_ok = False
    primary_strain: PoseStrainResult | None = None
    primary_metal_atoms: set[int] = set()
    primary_water_atoms: set[int] = set()
    primary_model_idx = _resolve_model_index(
        structure, first_pose_idx, separate_receptor=separate_receptor
    )

    for eval_slot, (p_idx, pmol) in enumerate(eval_entries):
        m_idx = _resolve_model_index(structure, p_idx, separate_receptor=separate_receptor)
        p_checks, p_conn_ok, p_strain, p_metals, p_waters = _evaluate_single_pose_checks(
            pmol,
            structure,
            tmpl_mol,
            parent_ik,
            lig_key,
            model_index=m_idx,
            connectivity_load_error=connectivity_load_error,
            local_strain_threshold_kcal=local_strain_threshold_kcal,
            global_strain_threshold_kcal=global_strain_threshold_kcal,
            fail_on_water_clash=fail_on_water_clash,
        )
        per_pose_checks.append(p_checks)
        if eval_slot == 0:
            primary_conn_ok = p_conn_ok
            primary_strain = p_strain
            primary_metal_atoms = p_metals
            primary_water_atoms = p_waters
        if p_conn_ok:
            valid_conn_mols.append(pmol)
            valid_model_indices.append(m_idx)
        failed_names = [c.name for c in p_checks if c.status == "FAIL"]
        p_prot_skip = any(
            c.name == "protein_steric_clashes" and c.status == "SKIPPED" for c in p_checks
        )
        per_pose_summaries.append(
            {
                "pose_index": p_idx,
                "overall_passed": len(failed_names) == 0 and not p_prot_skip,
                "checks_passed": sum(1 for c in p_checks if c.status == "PASS"),
                "checks_failed": len(failed_names),
                "checks_skipped": sum(1 for c in p_checks if c.status == "SKIPPED"),
                "failed_checks": failed_names,
            }
        )

    checks = (
        per_pose_checks[0]
        if len(per_pose_checks) == 1
        else _rollup_multi_pose_checks(per_pose_checks)
    )
    checks_passed = sum(1 for c in checks if c.status == "PASS")
    checks_failed = sum(1 for c in checks if c.status == "FAIL")
    checks_skipped = sum(1 for c in checks if c.status == "SKIPPED")
    protein_clash_unevaluable = any(
        c.name == "protein_steric_clashes" and c.status == "SKIPPED" for c in checks
    )
    overall_passed = checks_failed == 0 and not protein_clash_unevaluable

    geometry: PoseGeometrySummary | None = None
    buried_unsat: int | None = None
    diagnostics: dict[str, Any] = {"n_poses_in_file": n_total_poses}
    if len(eval_entries) == 1:
        diagnostics["pose_index_evaluated"] = first_pose_idx
    else:
        diagnostics["poses_evaluated"] = [p_idx for p_idx, _ in eval_entries]
        diagnostics["per_pose_reports"] = per_pose_summaries

    if primary_conn_ok:
        geometry, buried_unsat, buried_diag = _compute_complex_geometry_and_buried_polar(
            structure,
            first_mol,
            lig_key=lig_key,
            mean_plddt=mean_plddt,
            strain_result=primary_strain,
            metal_coord_atoms=primary_metal_atoms,
            water_contact_atoms=primary_water_atoms,
            model_index=primary_model_idx,
        )
        diagnostics["buried_unsatisfied_polar_atoms"] = buried_diag

    if valid_conn_mols:
        multi_cov_mol, kept_model_indices = _assemble_valid_multiconformer_mol(
            valid_conn_mols, valid_model_indices
        )
        cov_diag = _evaluate_covalent_warhead_geometry(
            structure,
            multi_cov_mol,
            parent_smi,
            covalent_residue=covalent_residue,
            model_indices=kept_model_indices,
        )
        if cov_diag is not None:
            diagnostics["covalent_warhead_geometry"] = cov_diag

    return PosePlausibilityReport(
        pose_path=str(pose_p),
        receptor_path=str(rec_p) if rec_p is not None else None,
        template_smiles=template_smiles,
        ligand_chain_id=eff_chain_id,
        overall_passed=overall_passed,
        checks_passed=checks_passed,
        checks_failed=checks_failed,
        checks_skipped=checks_skipped,
        checks=checks,
        geometry=geometry,
        buried_unsatisfied_polar_count=buried_unsat,
        mean_ligand_plddt=mean_plddt,
        diagnostics=diagnostics,
    )


def check_pose_cmd(
    pose: Annotated[
        Path,
        typer.Option("--pose", "-p", help="3D complex (.cif/.pdb) or ligand pose (.sdf/.sdf.gz)."),
    ],
    smiles: Annotated[
        str,
        typer.Option("--smiles", "-s", help="Authoritative input template SMILES/CXSMILES."),
    ],
    receptor: Annotated[
        Path | None,
        typer.Option("--receptor", "-r", help="Separate receptor (.pdb/.cif) when --pose is an .sdf/.sdf.gz."),
    ] = None,
    chain: Annotated[
        str | None,
        typer.Option("--chain", help="Optional ligand chain ID inside combined .cif/.pdb."),
    ] = None,
    pose_index: Annotated[
        int | None,
        typer.Option("--pose-index", help="Optional 0-based pose index in a multi-pose .sdf/.cif."),
    ] = None,
    covalent_residue: Annotated[
        str | None,
        typer.Option(
            "--covalent-residue",
            help="Optional pocket nucleophilic residue (e.g., CYS113 or A:CYS797) for covalent warhead geometry.",
        ),
    ] = None,
    local_strain_max: Annotated[
        float,
        typer.Option("--local-strain-max", help="Max allowed local internal strain energy (kcal/mol)."),
    ] = 5.0,
    global_strain_max: Annotated[
        float,
        typer.Option("--global-strain-max", help="Max allowed global internal strain energy (kcal/mol)."),
    ] = 10.0,
    fail_on_water_clash: Annotated[
        bool,
        typer.Option("--fail-on-water-clash", help="Treat < 2.0 A crystallographic water overlaps as FAIL."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict JSON plausibility report to stdout."),
    ] = False,
) -> None:
    """Evaluate 10-check 3D physical and stereochemical pose plausibility (zero GPU)."""
    try:
        report = check_pose_plausibility(
            pose,
            smiles,
            receptor_path=receptor,
            ligand_chain_id=chain,
            pose_index=pose_index,
            covalent_residue=covalent_residue,
            local_strain_threshold_kcal=local_strain_max,
            global_strain_threshold_kcal=global_strain_max,
            fail_on_water_clash=fail_on_water_clash,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    out = Console()
    verdict_str = (
        "[bold green]PASS (PHYSICALLY PLAUSIBLE)[/bold green]"
        if report.overall_passed
        else "[bold red]FAIL (UNPHYSICAL OR INVERTED POSE)[/bold red]"
    )
    out.print(
        Panel(
            f"{verdict_str}\n"
            f"[bold]Pose:[/bold] {report.pose_path}"
            + (f" | [bold]Receptor:[/bold] {report.receptor_path}" if report.receptor_path else "")
            + f"\n[bold]Template SMILES:[/bold] {report.template_smiles}\n"
            f"[bold]Summary:[/bold] passed={report.checks_passed} | "
            f"failed={report.checks_failed} | skipped={report.checks_skipped}"
            + (
                f" | poses={report.diagnostics.get('n_poses_in_file')}"
                if report.diagnostics.get("n_poses_in_file", 1) > 1
                else ""
            )
            + (
                f" | buried_unsat_polar={report.buried_unsatisfied_polar_count}"
                if report.buried_unsatisfied_polar_count is not None
                else ""
            )
            + (
                f" | pLDDT={report.mean_ligand_plddt}"
                if report.mean_ligand_plddt is not None
                else ""
            ),
            title="litmus-bio 3D Pose Plausibility",
        )
    )

    tbl = Table(title="10-Check Pose Physics Breakdown")
    tbl.add_column("Check")
    tbl.add_column("Status")
    tbl.add_column("Observed", justify="right")
    tbl.add_column("Threshold")
    tbl.add_column("Details")
    color_map = {"PASS": "green", "FAIL": "bold red", "WARN": "yellow", "SKIPPED": "cyan"}
    for chk in report.checks:
        col = color_map.get(chk.status, "white")
        tbl.add_row(
            chk.name,
            f"[{col}]{chk.status}[/{col}]",
            "-" if chk.observed_value is None else str(chk.observed_value),
            chk.threshold,
            chk.details or "",
        )
    out.print(tbl)

    cov_diag = report.diagnostics.get("covalent_warhead_geometry")
    if isinstance(cov_diag, dict) and cov_diag.get("triggered"):
        if cov_diag.get("residue_found") is False:
            out.print(f"[yellow]Covalent Diagnostic:[/yellow] {cov_diag.get('note')}")
        else:
            out.print(
                f"[cyan]Covalent Warhead Diagnostic (non-gating):[/cyan] "
                f"warheads={cov_diag.get('warhead_names')} -> {cov_diag.get('target_residue')}."
                f"{cov_diag.get('nucleophile_atom')} | "
                f"d={cov_diag.get('warhead_to_nucleophile_distance_angstrom')} A | "
                f"angle={cov_diag.get('approach_angle_deg')} deg "
                f"(best conformer {cov_diag.get('best_conformer_index')}/{cov_diag.get('n_conformers_evaluated')})"
            )
