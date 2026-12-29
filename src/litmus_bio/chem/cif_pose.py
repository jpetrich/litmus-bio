"""Standalone mmCIF/PDB/SDF 3D ligand pose extraction and MMFF94s/UFF strain evaluation.

Uniform heavy-atom inclusion policy across experimental (X-ray/cryo-EM) and predicted
(e.g., Boltz, Chai, Protenix) structures: every heavy atom (atomic number > 1) used for
ligand reconstruction, clash detection, interaction geometry, or confidence averaging must
have finite 3D coordinates and finite positive occupancy (`occ > 0.0`). Predicted structures
default to `occ = 1.0` (and mmCIF `?`/`.` occupancy values parse as `1.0`). When a ligand
residue contains alternate conformations (`altloc`), unusable records are filtered first and
the most complete, highest-occupancy conformer is selected deterministically. Note that
fixed-column `.pdb` records with blank columns 55-60 and a populated B-factor column parse as
`occ = 0.0` in Gemmi, whereas standard `1.00`, truncated lines, and mmCIF `?`/`.` parse as
`occ = 1.0`.
"""

from __future__ import annotations

import gzip
import json
import math
import re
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
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.chem.io import (
    _mol_to_isomeric_smiles_3d_aware,
    is_sdf_path,
    read_sdf_records,
)

EXCLUDED_COFACTOR_RESNAMES: frozenset[str] = frozenset(
    {
        "HOH", "WAT", "DOD", "ADP", "ATP", "AMP", "GTP", "GDP",
        "NAD", "NAH", "NAP", "NDP", "FAD", "FMN", "HEM", "HEC",
        "SAM", "SAH", "COA", "ACO", "PLP", "TPP",
        "MG", "ZN", "CA", "MN", "NA", "K", "CL", "FE", "FE2", "CU", "NI", "CO",
        "SO4", "PO4", "GOL", "EDO", "DMS", "DMSO", "ACT",
    }
)

_SUPPORTED_COMPLEX_SUFFIXES: tuple[str, ...] = (
    ".cif",
    ".mmcif",
    ".cif.gz",
    ".mmcif.gz",
    ".pdb",
    ".ent",
    ".pdb.gz",
)


def _is_cif_path(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz"))


def _is_pdb_path(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith((".pdb", ".ent", ".pdb.gz"))


def _validate_pose_or_receptor_path(
    raw_path: str | Path,
    *,
    role: str,
    allow_sdf: bool,
) -> Path:
    s = str(raw_path).strip()
    if not s or "\x00" in s:
        raise ValueError(f"{role} path must be a non-empty valid file path.")
    path = Path(s).expanduser()
    if path.exists() and path.is_dir():
        raise ValueError(f"{role} path is a directory, expected a regular file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{role} file not found: {path}")
    low = path.name.lower()
    allowed = (*_SUPPORTED_COMPLEX_SUFFIXES, ".sdf", ".sdf.gz") if allow_sdf else _SUPPORTED_COMPLEX_SUFFIXES
    if not low.endswith(allowed):
        raise ValueError(
            f"Unsupported {role.lower()} file extension for {path.name!r} (expected one of {allowed})."
        )
    return path


def _is_polymer_residue(res: gemmi.Residue) -> bool:
    info = gemmi.find_tabulated_residue(res.name.strip())
    return bool(info.found() and (info.is_amino_acid() or info.is_nucleic_acid()))


class _UnusableLigandResidueError(ValueError):
    """Raised when a candidate ligand residue has heavy atoms but none with finite coords and occ > 0."""

    def __init__(
        self,
        message: str,
        *,
        chain_name: str | None = None,
        res_name: str | None = None,
        seqid_str: str | None = None,
    ) -> None:
        super().__init__(message)
        self.chain_name = chain_name
        self.res_name = res_name
        self.seqid_str = seqid_str


def _has_finite_coords(atom: gemmi.Atom) -> bool:
    return (
        math.isfinite(atom.pos.x)
        and math.isfinite(atom.pos.y)
        and math.isfinite(atom.pos.z)
    )


def _has_positive_occupancy(atom: gemmi.Atom) -> bool:
    return math.isfinite(atom.occ) and atom.occ > 0.0


def _is_usable_heavy_atom(atom: gemmi.Atom) -> bool:
    return (
        int(atom.element.atomic_number) > 1
        and _has_finite_coords(atom)
        and _has_positive_occupancy(atom)
    )


def _is_blank_altloc(altloc: str) -> bool:
    return altloc in ("\x00", "", " ")


def _select_usable_residue_heavy_atoms(residue: gemmi.Residue) -> list[gemmi.Atom]:
    """Select usable heavy atoms (`Z > 1`, finite coords, `occ > 0`), resolving altlocs deterministically."""
    usable = [a for a in residue if _is_usable_heavy_atom(a)]
    if not usable:
        return []
    if all(_is_blank_altloc(a.altloc) for a in usable):
        return usable

    fixed_names = {
        a.name.strip() for a in usable if _is_blank_altloc(a.altloc) and a.name.strip()
    }
    alt_atom_names: dict[str, set[str]] = {}
    alt_total_occ: dict[str, float] = {}
    alt_by_name: dict[str, list[tuple[int, gemmi.Atom]]] = {}

    for idx, atom in enumerate(usable):
        if _is_blank_altloc(atom.altloc):
            continue
        aname = atom.name.strip() or f"__unnamed_{idx}"
        if aname in fixed_names:
            continue
        alt = atom.altloc
        alt_atom_names.setdefault(alt, set()).add(aname)
        alt_total_occ[alt] = alt_total_occ.get(alt, 0.0) + float(atom.occ)
        alt_by_name.setdefault(aname, []).append((idx, atom))

    if not alt_atom_names:
        return [a for a in usable if _is_blank_altloc(a.altloc)]

    best_alt = min(
        alt_atom_names,
        key=lambda alt: (-len(alt_atom_names[alt]), -round(alt_total_occ[alt], 6), alt),
    )

    selected: list[gemmi.Atom] = []
    emitted_best: set[str] = set()
    for idx, atom in enumerate(usable):
        if _is_blank_altloc(atom.altloc):
            selected.append(atom)
            continue
        aname = atom.name.strip() or f"__unnamed_{idx}"
        if aname in fixed_names:
            continue
        if atom.altloc == best_alt and aname not in emitted_best:
            selected.append(atom)
            emitted_best.add(aname)
    return selected


def _find_ligand_residue(
    structure: gemmi.Structure,
    chain_id: str | None = "B",
    *,
    expected_heavy_atoms: int | None = None,
    model_index: int | None = None,
) -> tuple[gemmi.Chain, gemmi.Residue]:
    if len(structure) == 0:
        raise ValueError("Structure contains no models.")
    if model_index is None:
        idx = 0
    else:
        if isinstance(model_index, bool) or not isinstance(model_index, int):
            raise ValueError(f"Invalid model_index {model_index!r}; expected an integer or None.")
        if model_index < 0 or model_index >= len(structure):
            raise ValueError(
                f"Model index {model_index} out of range for structure with {len(structure)} model(s)."
            )
        idx = model_index
    model = structure[idx]

    if chain_id is not None:
        candidates: list[tuple[gemmi.Chain, gemmi.Residue, int]] = []
        unusable_candidates: list[tuple[gemmi.Chain, gemmi.Residue]] = []
        for chain in model:
            if chain.name == chain_id:
                for res in chain:
                    rname_up = res.name.strip().upper()
                    if rname_up in EXCLUDED_COFACTOR_RESNAMES or _is_polymer_residue(res):
                        continue
                    raw_heavy = sum(1 for a in res if int(a.element.atomic_number) > 1)
                    if raw_heavy == 0:
                        continue
                    usable_heavy = _select_usable_residue_heavy_atoms(res)
                    if usable_heavy:
                        candidates.append((chain, res, len(usable_heavy)))
                    else:
                        unusable_candidates.append((chain, res))
        if candidates:
            if expected_heavy_atoms is not None:
                for ch, res, n_heavy in candidates:
                    if n_heavy == expected_heavy_atoms:
                        return ch, res
            return candidates[0][0], candidates[0][1]
        if unusable_candidates:
            uch, ures = unusable_candidates[0]
            raise _UnusableLigandResidueError(
                f"Ligand residue {uch.name}:{ures.name}{ures.seqid} contains no usable heavy atoms "
                "with finite coordinates and positive occupancy (> 0).",
                chain_name=str(uch.name),
                res_name=str(ures.name),
                seqid_str=str(ures.seqid),
            )
        raise ValueError(
            f"Requested ligand chain {chain_id!r} not found (or contained only polymer/excluded residues) in structure."
        )

    candidates_any: list[tuple[gemmi.Chain, gemmi.Residue, int]] = []
    unusable_any: list[tuple[gemmi.Chain, gemmi.Residue]] = []
    for chain in model:
        for res in chain:
            rname_up = res.name.strip().upper()
            if rname_up in EXCLUDED_COFACTOR_RESNAMES or _is_polymer_residue(res):
                continue
            raw_heavy = sum(1 for a in res if int(a.element.atomic_number) > 1)
            if (
                res.het_flag == "H"
                or rname_up in ("LIG", "LIG1", "UNL", "DRG", "UNK")
                or not _is_polymer_residue(res)
            ) and raw_heavy >= 3:
                usable_heavy = _select_usable_residue_heavy_atoms(res)
                if usable_heavy:
                    candidates_any.append((chain, res, len(usable_heavy)))
                else:
                    unusable_any.append((chain, res))

    if candidates_any:
        if expected_heavy_atoms is not None:
            for ch, res, n_heavy in candidates_any:
                if n_heavy == expected_heavy_atoms:
                    return ch, res
        return candidates_any[0][0], candidates_any[0][1]
    if unusable_any:
        uch, ures = unusable_any[0]
        raise _UnusableLigandResidueError(
            f"Ligand residue {uch.name}:{ures.name}{ures.seqid} contains no usable heavy atoms "
            "with finite coordinates and positive occupancy (> 0).",
            chain_name=str(uch.name),
            res_name=str(ures.name),
            seqid_str=str(ures.seqid),
        )

    raise ValueError(f"No candidate ligand residue found in structure (requested chain={chain_id!r}).")


def _build_raw_heavy_mol(residue: gemmi.Residue) -> tuple[Chem.Mol, list[float]]:
    heavy_atoms = _select_usable_residue_heavy_atoms(residue)
    if not heavy_atoms:
        raise _UnusableLigandResidueError(
            f"Residue {residue.name} contains no usable heavy atoms with finite coordinates and positive occupancy (> 0).",
            res_name=str(residue.name),
            seqid_str=str(residue.seqid),
        )

    rw = Chem.RWMol()
    conf = Chem.Conformer(len(heavy_atoms))
    b_factors: list[float] = []
    for idx, atom in enumerate(heavy_atoms):
        rw.AddAtom(Chem.Atom(int(atom.element.atomic_number)))
        conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
        b_factors.append(float(atom.b_iso))
    conf.Set3D(True)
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
            if math.isfinite(dist) and 0.4 < dist <= scale * (ri + rj) and rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    return rw.GetMol()


def _build_mol_from_cif_chem_comp_bonds(cif_path: Path, residue: gemmi.Residue) -> Chem.Mol | None:
    if not _is_cif_path(cif_path):
        return None
    doc = gemmi.cif.read_file(str(cif_path))
    if len(doc) == 0:
        return None
    block = doc.sole_block()
    table = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2"])
    if len(table) == 0:
        return None

    heavy_atoms = _select_usable_residue_heavy_atoms(residue)
    if not heavy_atoms:
        return None
    name_to_idx = {a.name.strip(): idx for idx, a in enumerate(heavy_atoms)}
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(heavy_atoms))
    for idx, atom in enumerate(heavy_atoms):
        rw.AddAtom(Chem.Atom(int(atom.element.atomic_number)))
        conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
    conf.Set3D(True)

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


def _build_mol_from_pdb_conect(pdb_path: Path, residue: gemmi.Residue) -> Chem.Mol | None:
    if not _is_pdb_path(pdb_path):
        return None
    heavy_atoms = _select_usable_residue_heavy_atoms(residue)
    if not heavy_atoms:
        return None
    serial_to_idx = {int(a.serial): idx for idx, a in enumerate(heavy_atoms) if int(a.serial) > 0}
    if len(serial_to_idx) != len(heavy_atoms):
        return None

    opener = gzip.open if pdb_path.name.lower().endswith(".gz") else open
    try:
        with opener(pdb_path, "rt", encoding="utf-8", errors="replace") as fh:
            conect_lines = [line for line in fh if line.startswith("CONECT")]
    except OSError:
        return None
    if not conect_lines:
        return None

    rw = Chem.RWMol()
    conf = Chem.Conformer(len(heavy_atoms))
    for idx, atom in enumerate(heavy_atoms):
        rw.AddAtom(Chem.Atom(int(atom.element.atomic_number)))
        conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
    conf.Set3D(True)

    added_bonds = 0
    for line in conect_lines:
        # Fixed-width 5-column PDB serials starting at column 7
        raw_fields = [line[pos : pos + 5].strip() for pos in range(6, min(len(line), 31), 5)]
        nums = [int(tok) for tok in raw_fields if tok.isdigit()]
        if len(nums) < 2 or nums[0] not in serial_to_idx:
            continue
        src_idx = serial_to_idx[nums[0]]
        for dst_serial in nums[1:]:
            dst_idx = serial_to_idx.get(dst_serial)
            if dst_idx is not None and dst_idx != src_idx and rw.GetBondBetweenAtoms(src_idx, dst_idx) is None:
                rw.AddBond(src_idx, dst_idx, Chem.BondType.SINGLE)
                added_bonds += 1

    if added_bonds == 0:
        return None
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    return mol


_PREDICTOR_SOFTWARE_RE = re.compile(
    r"\b(boltz(?:[-_\s]?[12])?|alphafold(?:[-_\s]?[23])?|alpha-fold|"
    r"chai[-_\s]?1|protenix|colabfold|openfold|esmfold|rosettafold)\b",
    re.IGNORECASE,
)


def _cif_values_non_null(block: gemmi.cif.Block, tag: str) -> list[str]:
    out: list[str] = []
    for raw in block.find_values(tag):
        cleaned = gemmi.cif.as_string(raw).strip()
        if cleaned and cleaned not in ("?", "."):
            out.append(cleaned)
    return out


def _has_predicted_plddt_provenance(
    path: Path,
    *,
    b_factor_is_plddt: bool = False,
) -> bool:
    """Return True only when no experimental metadata is present and pLDDT provenance is confirmed."""
    if _is_cif_path(path):
        try:
            doc = gemmi.cif.read_file(str(path))
        except (OSError, RuntimeError, ValueError):
            return False
        if len(doc) == 0:
            return False
        block = doc.sole_block()
        # Reject experimental structures even when a caller passes b_factor_is_plddt=True.
        for exp_tag in (
            "_exptl.method",
            "_refine.ls_d_res_high",
            "_em_3d_reconstruction.resolution",
        ):
            if _cif_values_non_null(block, exp_tag):
                return False
        if b_factor_is_plddt:
            return True

        has_ma_qa_local = any(
            _cif_values_non_null(block, tag)
            for tag in (
                "_ma_qa_metric_local.metric_value",
                "_ma_qa_metric_local.label_seq_id",
                "_ma_qa_metric_local.metric_id",
            )
        )
        if has_ma_qa_local:
            metric_names = _cif_values_non_null(block, "_ma_qa_metric.name")
            if not metric_names or any("lddt" in m.lower() for m in metric_names):
                return True

        provenance_texts: list[str] = [block.name]
        for sw_tag in (
            "_software.name",
            "_software.description",
            "_ma_protocol_step.software_name",
            "_ma_software_group.software_name",
        ):
            provenance_texts.extend(_cif_values_non_null(block, sw_tag))
        return any(_PREDICTOR_SOFTWARE_RE.search(txt) for txt in provenance_texts if txt)

    if _is_pdb_path(path):
        opener = gzip.open if path.name.lower().endswith(".gz") else open
        header_texts: list[str] = []
        try:
            with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith(("ATOM  ", "HETATM", "MODEL ")):
                        break
                    if line.startswith("EXPDTA") and line[10:].strip():
                        return False
                    if line.startswith(("HEADER", "TITLE ", "REMARK", "AUTHOR", "KEYWDS")):
                        header_texts.append(line[10:].strip())
        except OSError:
            return False
        if b_factor_is_plddt:
            return True
        return any(_PREDICTOR_SOFTWARE_RE.search(txt) for txt in header_texts if txt)

    return False


def _normalize_plddt_values(b_factors: list[float]) -> float | None:
    if not b_factors:
        return None
    mean_bf = sum(b_factors) / len(b_factors)
    if not math.isfinite(mean_bf):
        return None
    if 0.0 < mean_bf <= 1.0:
        return round(mean_bf * 100.0, 2)
    return round(mean_bf, 2)


def _b_factors_as_plddt(
    path: Path,
    b_factors: list[float],
    *,
    b_factor_is_plddt: bool = False,
) -> float | None:
    """Interpret residue B-factors as mean pLDDT only when confidence provenance is verified."""
    if not b_factors:
        return None
    if not _has_predicted_plddt_provenance(path, b_factor_is_plddt=b_factor_is_plddt):
        return None
    return _normalize_plddt_values(b_factors)


def _attach_extra_structure_model_conformers(
    bound_mol: Chem.Mol,
    structure: gemmi.Structure,
    chain_name: str,
    seqid_str: str,
    res_name: str,
) -> list[list[float]]:
    """Attach conformers from models 1..M-1 and return each model's heavy-atom B-factors."""
    if len(structure) <= 1:
        return []
    base_syms = [a.GetSymbol() for a in bound_mol.GetAtoms()]
    extra_b_factors: list[list[float]] = []
    for m_idx in range(1, len(structure)):
        model = structure[m_idx]
        matched_res: gemmi.Residue | None = None
        for ch in model:
            if ch.name != chain_name:
                continue
            for res in ch:
                if res.name == res_name and str(res.seqid) == seqid_str:
                    matched_res = res
                    break
            if matched_res is not None:
                break
        if matched_res is None:
            raise ValueError(
                f"Model index {m_idx} is missing ligand residue {chain_name}:{res_name}{seqid_str} "
                f"(expected {len(structure)} models matching model 0)."
            )
        heavy = _select_usable_residue_heavy_atoms(matched_res)
        if not heavy:
            raise ValueError(
                f"Model index {m_idx} ligand {chain_name}:{res_name}{seqid_str} contains no usable heavy atoms "
                "with finite coordinates and positive occupancy (> 0)."
            )
        if len(heavy) != len(base_syms):
            raise ValueError(
                f"Model index {m_idx} ligand {chain_name}:{res_name}{seqid_str} heavy-atom count "
                f"({len(heavy)}) does not match model 0 ({len(base_syms)})."
            )
        if [a.element.name for a in heavy] != base_syms:
            raise ValueError(
                f"Model index {m_idx} ligand {chain_name}:{res_name}{seqid_str} atom elements/order "
                "do not match model 0."
            )
        conf = Chem.Conformer(len(heavy))
        bfs: list[float] = []
        for idx, atom in enumerate(heavy):
            conf.SetAtomPosition(idx, Point3D(float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)))
            bfs.append(float(atom.b_iso))
        conf.Set3D(True)
        bound_mol.AddConformer(conf, assignId=True)
        extra_b_factors.append(bfs)
    return extra_b_factors


def _align_terminal_oxo_bonds_to_3d(mol: Chem.Mol) -> Chem.Mol:
    """Align symmetric terminal `=O` vs `-OH` bond orders (e.g. `-COOH`) to shorter/longer 3D bond lengths."""
    if mol.GetNumConformers() == 0:
        return mol
    conf = mol.GetConformer(0)
    rw = Chem.RWMol(mol)
    swapped = False
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() not in (6, 15, 16):
            continue
        double_os: list[tuple[int, float]] = []
        single_os: list[tuple[int, float]] = []
        c_idx = atom.GetIdx()
        c_pos = conf.GetAtomPosition(c_idx)
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() != 8 or nbr.GetFormalCharge() != 0:
                continue
            heavy_deg = sum(1 for x in nbr.GetNeighbors() if x.GetAtomicNum() > 1)
            if heavy_deg != 1:
                continue
            o_idx = nbr.GetIdx()
            bond = rw.GetBondBetweenAtoms(c_idx, o_idx)
            if bond is None:
                continue
            dist = c_pos.Distance(conf.GetAtomPosition(o_idx))
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                double_os.append((o_idx, dist))
            elif bond.GetBondType() == Chem.BondType.SINGLE:
                single_os.append((o_idx, dist))
        if len(double_os) == 1 and len(single_os) == 1:
            d_idx, d_len = double_os[0]
            s_idx, s_len = single_os[0]
            if d_len > s_len + 0.02:
                rw.GetBondBetweenAtoms(c_idx, d_idx).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondBetweenAtoms(c_idx, s_idx).SetBondType(Chem.BondType.DOUBLE)
                swapped = True

    if not swapped:
        return mol
    updated = rw.GetMol()
    try:
        for atom in updated.GetAtoms():
            atom.SetNoImplicit(False)
            atom.SetNumRadicalElectrons(0)
        Chem.SanitizeMol(updated)
        updated.GetConformer(0).Set3D(True)
        Chem.AssignStereochemistryFrom3D(updated)
        return updated
    except ValueError:
        return mol


def extract_ligand_from_cif(
    cif_path: Path,
    template_smiles: str,
    *,
    chain_id: str | None = "B",
    b_factor_is_plddt: bool = False,
    model_index: int | None = None,
) -> tuple[Chem.Mol, float | None]:
    """Extract a template-bond-ordered 3D RDKit ligand Mol and verified mean pLDDT from a `.cif` or `.pdb`.

    Only heavy atoms (`Z > 1`) with finite coordinates and finite positive occupancy (`occ > 0.0`)
    are included, with deterministic conformer-consistent `altloc` selection. Raises `ValueError`
    when a ligand residue has no usable heavy atoms or fails to match the template heavy-atom count.
    When `model_index` is specified, extracts only that model without validating unselected models.
    """
    if model_index is not None and (
        isinstance(model_index, bool) or not isinstance(model_index, int) or model_index < 0
    ):
        raise ValueError(f"Invalid model_index {model_index!r}; expected a non-negative integer or None.")
    structure = gemmi.read_structure(str(cif_path))
    template = parse_and_standardize(template_smiles)
    template_no_iso = Chem.Mol(template)
    for atom in template_no_iso.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    template = template_no_iso

    lig_chain, residue = _find_ligand_residue(
        structure,
        chain_id=chain_id,
        expected_heavy_atoms=template.GetNumHeavyAtoms(),
        model_index=model_index,
    )
    raw_mol, b_factors = _build_raw_heavy_mol(residue)

    raw_heavy_total = sum(1 for a in residue if int(a.element.atomic_number) > 1)
    if raw_mol.GetNumAtoms() != template.GetNumHeavyAtoms():
        excluded_note = (
            f" (filtered from {raw_heavy_total} raw heavy atom record(s) under "
            "positive-occupancy/finite-coordinate/altloc policy)"
            if raw_heavy_total != raw_mol.GetNumAtoms()
            else ""
        )
        raise ValueError(
            f"Ligand heavy atom count mismatch between CIF ({raw_mol.GetNumAtoms()}{excluded_note}) "
            f"and template SMILES ({template.GetNumHeavyAtoms()}) in {cif_path.name}."
        )

    explicit_builder_mol: Chem.Mol | None = None
    if _is_cif_path(cif_path):
        explicit_builder_mol = _build_mol_from_cif_chem_comp_bonds(cif_path, residue)
    elif _is_pdb_path(cif_path):
        explicit_builder_mol = _build_mol_from_pdb_conect(cif_path, residue)

    bound_mol: Chem.Mol | None = None
    explicit_mismatch = False
    builders = ("explicit_bonds", "rdkit", "cov_1.28", "cov_1.38", "cov_1.48", "cov_1.55", "cov_1.65")
    for builder in builders:
        candidate: Chem.Mol | None = Chem.Mol(raw_mol)
        try:
            if builder == "explicit_bonds":
                if explicit_builder_mol is None:
                    continue
                candidate = Chem.Mol(explicit_builder_mol)
            elif builder == "rdkit":
                rdDetermineBonds.DetermineConnectivity(candidate)
            elif builder == "cov_1.28":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.28)
            elif builder == "cov_1.38":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.38)
            elif builder == "cov_1.48":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.48)
            elif builder == "cov_1.55":
                candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.55)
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
            assigned = _align_terminal_oxo_bonds_to_3d(assigned)
            Chem.AssignStereochemistryFrom3D(assigned)
            bound_mol = assigned
            break
        except ValueError:
            if builder == "explicit_bonds":
                explicit_mismatch = True
            continue

    if bound_mol is None:
        raw_syms = [a.GetSymbol() for a in raw_mol.GetAtoms()]
        tmpl_syms = [a.GetSymbol() for a in template.GetAtoms()]
        if raw_syms == tmpl_syms:
            fallback = Chem.Mol(template)
            fallback.RemoveAllConformers()
            fallback.AddConformer(Chem.Conformer(raw_mol.GetConformer(0)), assignId=True)
            fallback = _align_terminal_oxo_bonds_to_3d(fallback)
            Chem.AssignStereochemistryFrom3D(fallback)
            fallback.SetProp("_litmus_connectivity_fallback", "1")
            bound_mol = fallback

    if bound_mol is None:
        raise RuntimeError(f"Failed to match CIF ligand connectivity to template SMILES for {cif_path.name}.")

    if explicit_mismatch:
        bound_mol.SetProp("_litmus_explicit_bond_mismatch", "1")
    bound_mol.SetProp("_litmus_ligand_chain", str(lig_chain.name))
    bound_mol.SetProp("_litmus_ligand_seqid", str(residue.seqid))
    bound_mol.SetProp("_litmus_ligand_resname", str(residue.name))
    if model_index is None:
        extra_b_factors = _attach_extra_structure_model_conformers(
            bound_mol,
            structure,
            str(lig_chain.name),
            str(residue.seqid),
            str(residue.name),
        )
        all_b_factors = [b_factors, *extra_b_factors]
    else:
        all_b_factors = [b_factors]
    has_plddt_prov = _has_predicted_plddt_provenance(cif_path, b_factor_is_plddt=b_factor_is_plddt)
    model_plddts: list[float | None] = [
        _normalize_plddt_values(bfs) if has_plddt_prov else None for bfs in all_b_factors
    ]
    bound_mol.SetProp("_litmus_model_plddts_json", json.dumps(model_plddts))
    mean_bf = model_plddts[0] if model_plddts else None
    return bound_mol, mean_bf


def load_sdf_pose_mols(
    sdf_path: Path,
    template_smiles: str,
) -> tuple[list[Chem.Mol], float | None]:
    """Load all 3D pose records from `.sdf`/`.sdf.gz` without dropping or skipping any record."""
    tmpl_mol, _parent_smi, parent_ik, _fc = standardize_single_api_parent(template_smiles)
    tmpl_no_iso = Chem.Mol(tmpl_mol)
    for atom in tmpl_no_iso.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    tmpl_conn = parent_ik.split("-")[0]

    # Validate SDF records and 3D-aware stereochemistry / SD tags via chem/io.py
    _sdf_rows, _headers = read_sdf_records(sdf_path)
    is_gz = sdf_path.name.lower().endswith(".gz")
    opener = gzip.open if is_gz else open
    raw_mols: list[Chem.Mol] = []
    with opener(sdf_path, "rb") as fh:
        supplier = Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True)
        for rec_idx, mol in enumerate(supplier):
            if mol is None or mol.GetNumConformers() == 0:
                raise ValueError(
                    f"Invalid or unparseable SDF record at pose index {rec_idx} in {sdf_path.name}."
                )
            raw_mols.append(mol)

    if not raw_mols:
        raise ValueError(f"No valid 3D ligand records found in SDF file: {sdf_path}")

    def _standardize_3d_record(mol_in: Chem.Mol, rec_idx: int) -> Chem.Mol:
        work = Chem.Mol(mol_in)
        conf = work.GetConformer(0)
        for atom_i in range(work.GetNumAtoms()):
            pos = conf.GetAtomPosition(atom_i)
            if not (math.isfinite(pos.x) and math.isfinite(pos.y) and math.isfinite(pos.z)):
                raise ValueError(
                    f"SDF record {rec_idx} in {sdf_path.name} contains non-finite coordinates at atom index {atom_i}."
                )
        has_nonzero_z = any(abs(conf.GetAtomPosition(i).z) > 1e-5 for i in range(work.GetNumAtoms()))
        if not conf.Is3D() and not has_nonzero_z:
            raise ValueError(
                f"SDF record {rec_idx} in {sdf_path.name} contains 2D coordinates (all z=0; no 3D coordinates)."
            )
        conf.Set3D(True)
        Chem.AssignStereochemistryFrom3D(work)

        # Preserve single-API fragment if SDF contains counterions/water
        frags = list(Chem.GetMolFrags(work, asMols=True, sanitizeFrags=True))
        if len(frags) > 1:
            iso_smi = _mol_to_isomeric_smiles_3d_aware(work)
            # Quarantines multi-API mixtures fail-closed
            standardize_single_api_parent(iso_smi)
            work = max(frags, key=lambda f: f.GetNumHeavyAtoms())

        no_h = Chem.RemoveHs(work)
        no_h.GetConformer(0).Set3D(True)

        # Evaluate raw SDF connectivity block prior to template bond-order harmonization
        _, _, raw_sdf_ik, _ = standardize_single_api_parent(_mol_to_isomeric_smiles_3d_aware(no_h))
        raw_conn_matches = raw_sdf_ik.split("-")[0] == tmpl_conn

        if raw_conn_matches and no_h.GetNumAtoms() == tmpl_no_iso.GetNumAtoms():
            try:
                single_graph = Chem.RWMol(no_h)
                for bond in single_graph.GetBonds():
                    bond.SetBondType(Chem.BondType.SINGLE)
                    bond.SetIsAromatic(False)
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
                for atom in single_graph.GetAtoms():
                    atom.SetIsAromatic(False)
                    atom.SetFormalCharge(0)
                    atom.SetNoImplicit(False)
                    atom.SetNumRadicalElectrons(0)
                assigned = AllChem.AssignBondOrdersFromTemplate(tmpl_no_iso, single_graph.GetMol())
                Chem.SanitizeMol(assigned)
                assigned = _align_terminal_oxo_bonds_to_3d(assigned)
                assigned.GetConformer(0).Set3D(True)
                Chem.AssignStereochemistryFrom3D(assigned)
                return assigned
            except ValueError:
                pass

        Chem.AssignStereochemistryFrom3D(no_h)
        if not raw_conn_matches:
            no_h.SetProp("_litmus_explicit_bond_mismatch", "1")
        return no_h

    pose_plddts: list[float | None] = []
    standardized_poses: list[Chem.Mol] = []
    for idx, raw_mol in enumerate(raw_mols):
        std_mol = _standardize_3d_record(raw_mol, idx)
        p_val = _extract_sdf_mol_plddt(raw_mol)
        pose_plddts.append(p_val)
        if p_val is not None:
            std_mol.SetDoubleProp("_litmus_pose_plddt", p_val)
        else:
            std_mol.ClearProp("_litmus_pose_plddt")
        standardized_poses.append(std_mol)

    mean_plddt = pose_plddts[0] if pose_plddts else None
    return standardized_poses, mean_plddt


def _extract_sdf_mol_plddt(mol: Chem.Mol) -> float | None:
    prop_names = {
        name.strip().lower(): name
        for name in mol.GetPropNames(includePrivate=False, includeComputed=False)
    }
    for key in ("plddt", "ligand_plddt", "mean_plddt"):
        actual_key = prop_names.get(key)
        if actual_key is None:
            continue
        raw_val = str(mol.GetProp(actual_key)).strip()
        if not raw_val:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        return round(val * 100.0, 2) if 0.0 < val <= 1.0 else round(val, 2)
    return None


def _prepare_sdf_pose_mol(
    sdf_path: Path,
    template_smiles: str,
    *,
    model_index: int | None = None,
) -> tuple[Chem.Mol, float | None]:
    """Assemble homogeneous multi-pose `.sdf`/`.sdf.gz` into a multi-conformer `Chem.Mol` (fail-closed)."""
    if model_index is not None and (
        isinstance(model_index, bool) or not isinstance(model_index, int) or model_index < 0
    ):
        raise ValueError(f"Invalid model_index {model_index!r}; expected a non-negative integer or None.")
    poses, mean_plddt = load_sdf_pose_mols(sdf_path, template_smiles)
    pose_plddts: list[float | None] = [
        round(float(p.GetProp("_litmus_pose_plddt")), 2) if p.HasProp("_litmus_pose_plddt") else None
        for p in poses
    ]

    if model_index is not None:
        if model_index >= len(poses):
            raise ValueError(
                f"Requested model_index {model_index} out of range for {len(poses)} pose(s) in {sdf_path.name}."
            )
        selected_mol = Chem.Mol(poses[model_index])
        selected_plddt = pose_plddts[model_index]
        selected_mol.SetProp("_litmus_model_plddts_json", json.dumps([selected_plddt]))
        return selected_mol, selected_plddt

    primary_mol = Chem.Mol(poses[0])

    if len(poses) > 1:
        prim_mismatch = primary_mol.HasProp("_litmus_explicit_bond_mismatch")
        prim_syms_sorted = sorted(a.GetSymbol() for a in primary_mol.GetAtoms())
        prim_plain = Chem.Mol(primary_mol)
        for a in prim_plain.GetAtoms():
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for b in prim_plain.GetBonds():
            b.SetStereo(Chem.BondStereo.STEREONONE)

        for pose_idx, extra_mol in enumerate(poses[1:], start=1):
            extra_mismatch = extra_mol.HasProp("_litmus_explicit_bond_mismatch")
            if extra_mismatch != prim_mismatch or sorted(
                a.GetSymbol() for a in extra_mol.GetAtoms()
            ) != prim_syms_sorted:
                raise ValueError(
                    f"Multi-pose SDF {sdf_path.name} contains heterogeneous molecule at pose index {pose_idx}."
                )
            match = extra_mol.GetSubstructMatch(prim_plain, useChirality=False)
            if len(match) != primary_mol.GetNumAtoms():
                raise ValueError(
                    f"Multi-pose SDF {sdf_path.name} pose index {pose_idx} graph does not match pose 0."
                )
            extra_conf = extra_mol.GetConformer(0)
            new_conf = Chem.Conformer(primary_mol.GetNumAtoms())
            for tgt_idx, src_idx in enumerate(match):
                p = extra_conf.GetAtomPosition(src_idx)
                new_conf.SetAtomPosition(tgt_idx, Point3D(p.x, p.y, p.z))
            new_conf.Set3D(True)
            primary_mol.AddConformer(new_conf, assignId=True)

    primary_mol.SetProp("_litmus_model_plddts_json", json.dumps(pose_plddts))
    return primary_mol, mean_plddt


def load_pose_complex(
    pose_path: str | Path,
    template_smiles: str,
    receptor_path: str | Path | None = None,
    ligand_chain_id: str | None = None,
    *,
    b_factor_is_plddt: bool = False,
    model_index: int | None = None,
) -> tuple[gemmi.Structure, Chem.Mol, float | None]:
    """Load a 3D protein-ligand complex from combined `.cif`/`.pdb` or paired `.sdf`/`.sdf.gz` + receptor.

    Applies the uniform positive-occupancy (`occ > 0.0`) and finite-coordinate policy to extracted
    `.cif`/`.pdb` ligands and verifies finite 3D coordinates on `.sdf` poses.
    Returns `(structure, bound_ligand_mol_3d, mean_ligand_plddt)`.
    """
    if model_index is not None and (
        isinstance(model_index, bool) or not isinstance(model_index, int) or model_index < 0
    ):
        raise ValueError(f"Invalid model_index {model_index!r}; expected a non-negative integer or None.")
    pose_p = _validate_pose_or_receptor_path(pose_path, role="Pose", allow_sdf=True)
    # Quarantine multi-API mixtures and validate template SMILES upfront
    standardize_single_api_parent(template_smiles)

    if is_sdf_path(pose_p):
        if receptor_path is None:
            raise ValueError(
                "A separate receptor_path (.pdb or .cif) is required when pose_path is an .sdf/.sdf.gz file."
            )
        rec_p = _validate_pose_or_receptor_path(receptor_path, role="Receptor", allow_sdf=False)
        structure = gemmi.read_structure(str(rec_p))
        if len(structure) == 0:
            raise ValueError(f"Receptor structure contains no models: {rec_p}")
        bound_mol, mean_plddt = _prepare_sdf_pose_mol(
            pose_p, template_smiles, model_index=model_index
        )
        return structure, bound_mol, mean_plddt

    # Combined or separate .cif / .pdb pose
    bound_mol, mean_plddt = extract_ligand_from_cif(
        pose_p,
        template_smiles,
        chain_id=ligand_chain_id,
        b_factor_is_plddt=b_factor_is_plddt,
        model_index=model_index,
    )
    if receptor_path is not None:
        rec_p = _validate_pose_or_receptor_path(receptor_path, role="Receptor", allow_sdf=False)
        structure = gemmi.read_structure(str(rec_p))
        if len(structure) == 0:
            raise ValueError(f"Receptor structure contains no models: {rec_p}")
        for prop in ("_litmus_ligand_chain", "_litmus_ligand_seqid", "_litmus_ligand_resname"):
            if bound_mol.HasProp(prop):
                bound_mol.ClearProp(prop)
        return structure, bound_mol, mean_plddt

    structure = gemmi.read_structure(str(pose_p))
    return structure, bound_mol, mean_plddt


def evaluate_cif_pose_strain(
    cif_path: Path,
    template_smiles: str,
    *,
    chain_id: str | None = "B",
    n_conformers: int = 25,
    random_seed: int = 42,
    b_factor_is_plddt: bool = False,
) -> tuple[PoseStrainResult, float | None]:
    """Extract ligand pose from a `.cif` and compute MMFF94s/UFF internal strain."""
    if isinstance(n_conformers, bool) or not isinstance(n_conformers, int) or n_conformers < 1:
        raise ValueError(f"Invalid n_conformers {n_conformers!r}; expected an integer >= 1.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError(f"Invalid random_seed {random_seed!r}; expected an integer.")  # noqa: TRY004
    bound_mol, mean_plddt = extract_ligand_from_cif(
        cif_path,
        template_smiles,
        chain_id=chain_id,
        b_factor_is_plddt=b_factor_is_plddt,
    )
    strain = compute_pose_strain(bound_mol, n_conformers=n_conformers, random_seed=random_seed)
    return strain, mean_plddt
