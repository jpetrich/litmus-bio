"""Standalone mmCIF 3D ligand pose extraction and MMFF94s/UFF strain evaluation."""

from __future__ import annotations

from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds
from rdkit.Geometry import Point3D

from litmus_bio.chem.descriptors import (
    PoseStrainResult,
    compute_pose_strain,
    parse_and_standardize,
)

EXCLUDED_COFACTOR_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH", "WAT", "DOD", "ADP", "ATP", "AMP", "GTP", "GDP",
        "MG", "ZN", "CA", "MN", "NA", "K", "CL", "FE", "FE2",
    }
)


def _find_ligand_residue(
    structure: gemmi.Structure, chain_id: str | None = "B"
) -> tuple[gemmi.Chain, gemmi.Residue]:
    if len(structure) == 0:
        raise ValueError("mmCIF structure contains no models.")
    model = structure[0]

    if chain_id is not None:
        for chain in model:
            if chain.name == chain_id:
                for res in chain:
                    if res.name in EXCLUDED_COFACTOR_RESNAMES:
                        continue
                    if any(a.element.atomic_number > 1 for a in res):
                        return chain, res
        raise ValueError(
            f"Requested ligand chain {chain_id!r} not found (or contained only excluded cofactors) in mmCIF."
        )

    for chain in model:
        for res in chain:
            if res.name in EXCLUDED_COFACTOR_RESNAMES:
                continue
            if (res.het_flag == "H" or res.name in ("LIG", "LIG1", "UNL", "DRG")) and sum(
                1 for a in res if a.element.atomic_number > 1
            ) >= 3:
                return chain, res

    raise ValueError(f"No candidate ligand residue found in mmCIF (requested chain={chain_id!r}).")


def _build_raw_heavy_mol(residue: gemmi.Residue) -> tuple[Chem.Mol, list[float]]:
    heavy_atoms = [a for a in residue if a.element.atomic_number > 1]
    if not heavy_atoms:
        raise ValueError(f"Residue {residue.name} contains no heavy atoms.")

    rw = Chem.RWMol()
    conf = Chem.Conformer(len(heavy_atoms))
    b_factors: list[float] = []
    for idx, atom in enumerate(heavy_atoms):
        rw.AddAtom(Chem.Atom(int(atom.element.atomic_number)))
        conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
        b_factors.append(float(atom.b_iso))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    return mol, b_factors


def _assign_connectivity_by_covalent_radii(mol: Chem.Mol, scale: float = 1.32) -> Chem.Mol:
    pt = Chem.GetPeriodicTable()
    conf = mol.GetConformer(0)
    rw = Chem.RWMol(mol)
    n = rw.GetNumAtoms()
    for i in range(n):
        ri = pt.GetRcovalent(rw.GetAtomWithIdx(i).GetAtomicNum())
        pi = conf.GetAtomPosition(i)
        for j in range(i + 1, n):
            rj = pt.GetRcovalent(rw.GetAtomWithIdx(j).GetAtomicNum())
            pj = conf.GetAtomPosition(j)
            dist = pi.Distance(pj)
            if 0.4 < dist <= scale * (ri + rj) and rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    return rw.GetMol()


def _build_mol_from_cif_chem_comp_bonds(cif_path: Path, residue: gemmi.Residue) -> Chem.Mol | None:
    doc = gemmi.cif.read_file(str(cif_path))
    if len(doc) == 0:
        return None
    block = doc.sole_block()
    table = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2"])
    if len(table) == 0:
        return None

    heavy_atoms = [a for a in residue if a.element.atomic_number > 1]
    name_to_idx = {a.name.strip(): idx for idx, a in enumerate(heavy_atoms)}
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(heavy_atoms))
    for idx, atom in enumerate(heavy_atoms):
        rw.AddAtom(Chem.Atom(int(atom.element.atomic_number)))
        conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))

    added_bonds = 0
    for row in table:
        if row[0].strip() != residue.name.strip():
            continue
        a1, a2 = row[1].strip(), row[2].strip()
        if a1 in name_to_idx and a2 in name_to_idx:
            i, j = name_to_idx[a1], name_to_idx[a2]
            if rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
                added_bonds += 1

    if added_bonds == 0:
        return None
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    return mol


def extract_ligand_from_cif(
    cif_path: Path,
    template_smiles: str,
    *,
    chain_id: str | None = "B",
) -> tuple[Chem.Mol, float | None]:
    """Extract a template-bond-ordered 3D RDKit ligand Mol and mean pLDDT from a Boltz-2 `.cif`."""
    structure = gemmi.read_structure(str(cif_path))
    _, residue = _find_ligand_residue(structure, chain_id=chain_id)
    raw_mol, b_factors = _build_raw_heavy_mol(residue)

    template = parse_and_standardize(template_smiles)
    template_no_iso = Chem.Mol(template)
    for atom in template_no_iso.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    template = template_no_iso
    if raw_mol.GetNumAtoms() != template.GetNumHeavyAtoms():
        raise ValueError(
            f"Ligand heavy atom count mismatch between CIF ({raw_mol.GetNumAtoms()}) "
            f"and template SMILES ({template.GetNumHeavyAtoms()}) in {cif_path.name}."
        )

    bound_mol: Chem.Mol | None = None
    for builder in ("cif_bonds", "rdkit", "cov_1.28", "cov_1.38", "cov_1.65"):
        candidate: Chem.Mol | None = Chem.Mol(raw_mol)
        try:
            if builder == "cif_bonds":
                candidate = _build_mol_from_cif_chem_comp_bonds(cif_path, residue)
                if candidate is None:
                    continue
            elif builder == "rdkit":
                rdDetermineBonds.DetermineConnectivity(candidate)
            elif builder == "cov_1.28":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.28)
            elif builder == "cov_1.38":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.38)
            else:
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.65)
            for atom in candidate.GetAtoms():
                atom.SetNoImplicit(False)
                atom.SetNumRadicalElectrons(0)
            assigned = AllChem.AssignBondOrdersFromTemplate(template, candidate)
            for atom in assigned.GetAtoms():
                atom.SetNoImplicit(False)
                atom.SetNumRadicalElectrons(0)
            Chem.SanitizeMol(assigned)
            Chem.AssignStereochemistryFrom3D(assigned)
            bound_mol = assigned
            break
        except ValueError:
            continue

    if bound_mol is None:
        raw_syms = [a.GetSymbol() for a in raw_mol.GetAtoms()]
        tmpl_syms = [a.GetSymbol() for a in template.GetAtoms()]
        if raw_syms == tmpl_syms:
            fallback = Chem.Mol(template)
            fallback.RemoveAllConformers()
            fallback.AddConformer(Chem.Conformer(raw_mol.GetConformer(0)), assignId=True)
            Chem.AssignStereochemistryFrom3D(fallback)
            bound_mol = fallback

    if bound_mol is None:
        raise RuntimeError(f"Failed to match CIF ligand connectivity to template SMILES for {cif_path.name}.")

    mean_bf = sum(b_factors) / len(b_factors) if b_factors else None
    if mean_bf is not None and 0.0 < mean_bf <= 1.0:
        mean_bf = round(mean_bf * 100.0, 2)
    elif mean_bf is not None:
        mean_bf = round(mean_bf, 2)
    return bound_mol, mean_bf


def evaluate_cif_pose_strain(
    cif_path: Path,
    template_smiles: str,
    *,
    chain_id: str | None = "B",
    n_conformers: int = 25,
    random_seed: int = 42,
) -> tuple[PoseStrainResult, float | None]:
    """Extract ligand pose from a `.cif` and compute MMFF94s/UFF internal strain."""
    bound_mol, mean_plddt = extract_ligand_from_cif(cif_path, template_smiles, chain_id=chain_id)
    strain = compute_pose_strain(bound_mol, n_conformers=n_conformers, random_seed=random_seed)
    return strain, mean_plddt
