"""RDKit ChemicalFeatures Donor/Acceptor typing + angle-typed 3D H-bond geometry analysis.

Replaces naive heavy-atom distance checks with explicit chemical feature typing (`BaseFeatures.fdef`)
and geometric H-bond angle enforcement (`D-H...A >= 120 deg` when H is placed on the ligand donor,
or heavy-atom pseudo-angle `X-D...A >= 100 deg` when protein is the donor).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from pydantic import BaseModel, Field
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

from litmus_bio.chem.cif_pose import (
    EXCLUDED_COFACTOR_RESNAMES,
    evaluate_cif_pose_strain,
    extract_ligand_from_cif,
)
from litmus_bio.config import validate_finite_float

# Canonical protein heavy-atom H-bond donors and acceptors (residue_name, atom_name)
_PROTEIN_BACKBONE_DONORS = {"N"}
_PROTEIN_BACKBONE_ACCEPTORS = {"O", "OXT"}

_PROTEIN_SIDECHAIN_DONORS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "CYS": {"SG"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
}

_PROTEIN_SIDECHAIN_ACCEPTORS: dict[str, set[str]] = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "CYS": {"SG"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "MET": {"SD"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
}

_FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(
    os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
)


class AngleTypedHBond(BaseModel):
    direction: str  # "LIG_DONOR_TO_PROT_ACC" | "PROT_DONOR_TO_LIG_ACC"
    protein_residue: str
    protein_atom: str
    ligand_atom_idx: int
    ligand_atom_symbol: str
    distance_angstrom: float
    angle_deg: float
    in_active_site: bool = False


class PoseGeometrySummary(BaseModel):
    total_hbonds: int = 0
    active_site_hbonds: int = 0
    active_site_heavy_contacts_4a: int = 0
    active_site_residues_contacted: list[str] = Field(default_factory=list)
    active_site_resnums_evaluated: list[int] | None = None
    min_cofactor_dist_angstrom: float | None = None
    ligand_plddt: float | None = None
    strain_local_kcal: float | None = None
    strain_global_kcal: float | None = None
    hbonds: list[AngleTypedHBond] = Field(default_factory=list)


def normalize_active_site_resnums(
    active_site_resnums: Iterable[int] | None,
) -> list[int] | None:
    """Validate and canonicalize active-site residue numbers into sorted unique integers."""
    if active_site_resnums is None:
        return None
    if (
        isinstance(active_site_resnums, (str, bytes, bytearray, memoryview, Mapping))
        or (isinstance(active_site_resnums, np.ndarray) and active_site_resnums.ndim == 0)
        or not isinstance(active_site_resnums, Iterable)
    ):
        raise ValueError(
            "active_site_resnums must be an iterable of integer residue numbers."
        )
    normalized: set[int] = set()
    for item in active_site_resnums:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(  # noqa: TRY004
                f"active_site_resnums entries must be integers (got {item!r} of type {type(item).__name__})."
            )
        normalized.add(int(item))
    return sorted(normalized)


def _validate_finite_cutoff(value: Any, *, name: str, min_value: float = 0.0) -> float:
    if (
        isinstance(value, (bool, np.bool_, complex, np.complexfloating))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise ValueError(f"{name} must be a finite real number (got {value!r}).")  # noqa: TRY004
    return validate_finite_float(value, field_name=name, min_value=min_value)


def _is_polymer_residue(res: gemmi.Residue) -> bool:
    info = gemmi.find_tabulated_residue(res.name.strip().upper())
    return bool(info.found() and (info.is_amino_acid() or info.is_nucleic_acid()))


def _is_water_or_excluded(res: gemmi.Residue) -> bool:
    rname = res.name.strip().upper()
    return rname in EXCLUDED_COFACTOR_RESNAMES or rname in {"HOH", "WAT", "DOD", "H2O"}


def _is_valid_heavy_atom(atom: gemmi.Atom) -> bool:
    """Return True for heavy atoms with finite coordinates and positive occupancy."""
    if int(atom.element.atomic_number) <= 1:
        return False
    if not (math.isfinite(atom.occ) and atom.occ > 0.0):
        return False
    pos = atom.pos
    return math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(pos.z)


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees (vertex at B)."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def _protein_heavy_neighbor_pos(res: gemmi.Residue, target_atom: gemmi.Atom) -> np.ndarray | None:
    """Find the closest covalently bonded heavy-atom antecedent (<= 1.95 A) inside the same residue."""
    if not _is_valid_heavy_atom(target_atom):
        return None
    tpos = np.array([target_atom.pos.x, target_atom.pos.y, target_atom.pos.z], dtype=float)
    best_d = 99.0
    best_p: np.ndarray | None = None
    for atom in res:
        if atom.name == target_atom.name or not _is_valid_heavy_atom(atom):
            continue
        p = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
        d = float(np.linalg.norm(p - tpos))
        if 0.8 <= d <= 1.95 and d < best_d:
            best_d = d
            best_p = p
    return best_p


def get_ligand_donor_acceptor_indices(mol: Chem.Mol) -> tuple[set[int], set[int]]:
    """Use RDKit BaseFeatures.fdef ChemicalFeatures to type heavy-atom H-bond donors & acceptors."""
    donors: set[int] = set()
    acceptors: set[int] = set()
    for feat in _FEATURE_FACTORY.GetFeaturesForMol(mol):
        fam = feat.GetFamily()
        if fam == "Donor":
            donors.update(feat.GetAtomIds())
        elif fam == "Acceptor":
            acceptors.update(feat.GetAtomIds())
    return donors, acceptors


def analyze_cif_binding_geometry(
    cif_path: str | Path,
    canonical_smiles: str,
    *,
    ligand_chain_id: str | None = None,
    protein_chain_id: str = "A",
    cofactor_chain_ids: tuple[str, ...] = ("B",),
    active_site_resnums: Iterable[int] | None = None,
    hbond_dist_cutoff: float = 3.5,
    hbond_angle_cutoff_h: float = 120.0,
    hbond_angle_cutoff_heavy: float = 100.0,
    b_factor_is_plddt: bool = False,
) -> PoseGeometrySummary:
    """Compute angle-typed ChemicalFeatures H-bonds, active-site contacts, and MMFF94s pose strain."""
    evaluated_resnums = normalize_active_site_resnums(active_site_resnums)
    dist_cutoff = _validate_finite_cutoff(hbond_dist_cutoff, name="hbond_dist_cutoff", min_value=0.0)
    angle_cutoff_h = _validate_finite_cutoff(
        hbond_angle_cutoff_h, name="hbond_angle_cutoff_h", min_value=0.0
    )
    angle_cutoff_heavy = _validate_finite_cutoff(
        hbond_angle_cutoff_heavy, name="hbond_angle_cutoff_heavy", min_value=0.0
    )

    path = Path(cif_path)
    structure = gemmi.read_structure(str(path))
    if len(structure) == 0:
        return PoseGeometrySummary(active_site_resnums_evaluated=evaluated_resnums)

    # Auto-detect ligand chain if not specified (last non-cofactor ligand chain in model 0)
    model = structure[0]
    if ligand_chain_id is None:
        for chain in reversed(list(model)):
            if chain.name == protein_chain_id:
                continue
            for res in chain:
                if _is_water_or_excluded(res) or _is_polymer_residue(res):
                    continue
                if any(_is_valid_heavy_atom(a) for a in res):
                    ligand_chain_id = chain.name
                    break
            if ligand_chain_id is not None:
                break

    # Extract 3D ligand with proper bond orders + add explicit H coordinates for donor vectors
    lig_mol, plddt = extract_ligand_from_cif(
        path,
        canonical_smiles,
        chain_id=ligand_chain_id,
        b_factor_is_plddt=b_factor_is_plddt,
    )
    lig_donors, lig_acceptors = get_ligand_donor_acceptor_indices(lig_mol)
    lig_h = Chem.AddHs(lig_mol, addCoords=True)
    conf_h = lig_h.GetConformer()

    # Map heavy-atom index -> coordinates and attached H coordinates
    n_heavy = lig_mol.GetNumAtoms()
    lig_coords = np.array(
        [[conf_h.GetAtomPosition(i).x, conf_h.GetAtomPosition(i).y, conf_h.GetAtomPosition(i).z] for i in range(n_heavy)],
        dtype=float,
    )
    if n_heavy == 0 or not np.all(np.isfinite(lig_coords)):
        raise ValueError("Extracted ligand contains no finite heavy-atom coordinates.")
    donor_h_coords: dict[int, list[np.ndarray]] = {}
    for d_idx in lig_donors:
        atom = lig_h.GetAtomWithIdx(d_idx)
        hs: list[np.ndarray] = []
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() == 1:
                p = conf_h.GetAtomPosition(nbr.GetIdx())
                hs.append(np.array([p.x, p.y, p.z], dtype=float))
        donor_h_coords[d_idx] = hs

    # Collect protein donor/acceptor atoms & active-site contacts
    active_set: set[int] = set(evaluated_resnums) if evaluated_resnums is not None else set()
    hbonds: list[AngleTypedHBond] = []
    contacted_active_res: set[str] = set()
    active_heavy_contacts = 0

    for chain in model:
        if chain.name != protein_chain_id:
            continue
        for res in chain:
            if _is_water_or_excluded(res) or (res.het_flag == "H" and not _is_polymer_residue(res)):
                continue
            raw_seqnum = res.seqid.num
            resnum = int(raw_seqnum) if raw_seqnum is not None else None
            rname_up = res.name.strip().upper()
            res_label = f"{res.name}{resnum}" if resnum is not None else str(res.name)
            is_active = resnum is not None and resnum in active_set
            r_donors = _PROTEIN_BACKBONE_DONORS | _PROTEIN_SIDECHAIN_DONORS.get(rname_up, set())
            r_acceptors = _PROTEIN_BACKBONE_ACCEPTORS | _PROTEIN_SIDECHAIN_ACCEPTORS.get(rname_up, set())

            for atom in res:
                if not _is_valid_heavy_atom(atom):
                    continue
                apos = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                dists = np.linalg.norm(lig_coords - apos, axis=1)

                if is_active:
                    n_c = int(np.sum(dists <= 4.0))
                    if n_c > 0:
                        active_heavy_contacts += n_c
                        contacted_active_res.add(res_label)

                close_indices = np.where(dists <= dist_cutoff)[0]
                if len(close_indices) == 0:
                    continue

                is_p_acc = atom.name in r_acceptors
                is_p_don = atom.name in r_donors
                p_ant = _protein_heavy_neighbor_pos(res, atom) if (is_p_don or is_p_acc) else None

                for idx in close_indices:
                    i = int(idx)
                    dist = float(dists[i])
                    sym = lig_mol.GetAtomWithIdx(i).GetSymbol()

                    # Case 1: Ligand Donor -> Protein Acceptor (use exact D-H...A angle >= 120 deg)
                    if is_p_acc and i in lig_donors:
                        best_ang = 0.0
                        for h_pos in donor_h_coords.get(i, []):
                            best_ang = max(best_ang, _angle_deg(lig_coords[i], h_pos, apos))
                        if best_ang >= angle_cutoff_h:
                            hbonds.append(
                                AngleTypedHBond(
                                    direction="LIG_DONOR_TO_PROT_ACC",
                                    protein_residue=res_label,
                                    protein_atom=atom.name,
                                    ligand_atom_idx=i,
                                    ligand_atom_symbol=sym,
                                    distance_angstrom=round(dist, 3),
                                    angle_deg=round(best_ang, 1),
                                    in_active_site=is_active,
                                )
                            )

                    # Case 2: Protein Donor -> Ligand Acceptor (heavy-atom X-D...A pseudo-angle >= 100 deg)
                    if is_p_don and i in lig_acceptors and p_ant is not None:
                        ang = _angle_deg(p_ant, apos, lig_coords[i])
                        if ang >= angle_cutoff_heavy:
                            hbonds.append(
                                AngleTypedHBond(
                                    direction="PROT_DONOR_TO_LIG_ACC",
                                    protein_residue=res_label,
                                    protein_atom=atom.name,
                                    ligand_atom_idx=i,
                                    ligand_atom_symbol=sym,
                                    distance_angstrom=round(dist, 3),
                                    angle_deg=round(ang, 1),
                                    in_active_site=is_active,
                                )
                            )

    # Cofactor distance (e.g. NAD+ on chain B)
    min_cof_dist: float | None = None
    cof_coords: list[np.ndarray] = []
    for chain in model:
        if chain.name in cofactor_chain_ids and chain.name != ligand_chain_id:
            for res in chain:
                for atom in res:
                    if _is_valid_heavy_atom(atom):
                        cof_coords.append(np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float))
    if cof_coords:
        cof_arr = np.vstack(cof_coords)
        dmat = np.linalg.norm(lig_coords[:, None, :] - cof_arr[None, :, :], axis=2)
        min_cof_dist = round(float(np.min(dmat)), 3)

    # Pose strain via existing MMFF94s evaluator
    strain_local: float | None = None
    strain_global: float | None = None
    try:
        st, _ = evaluate_cif_pose_strain(
            path,
            canonical_smiles,
            chain_id=ligand_chain_id,
            b_factor_is_plddt=b_factor_is_plddt,
        )
        strain_local = round(float(st.delta_e_local_kcal), 2)
        strain_global = round(float(st.delta_e_global_kcal), 2)
    except (ValueError, RuntimeError):
        strain_local = None
        strain_global = None

    return PoseGeometrySummary(
        total_hbonds=len(hbonds),
        active_site_hbonds=sum(1 for h in hbonds if h.in_active_site),
        active_site_heavy_contacts_4a=active_heavy_contacts,
        active_site_residues_contacted=sorted(contacted_active_res),
        active_site_resnums_evaluated=evaluated_resnums,
        min_cofactor_dist_angstrom=min_cof_dist,
        ligand_plddt=round(float(plddt), 2) if plddt is not None else None,
        strain_local_kcal=strain_local,
        strain_global_kcal=strain_global,
        hbonds=hbonds,
    )
