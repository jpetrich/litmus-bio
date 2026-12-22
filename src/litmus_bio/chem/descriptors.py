"""Standalone RDKit pH 7.4 charge estimator and MMFF94s/UFF 3D ligand pose strain calculator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.warning")

ChargeStatePh74 = Literal["neutral", "cationic", "anionic", "zwitterionic"]

_BASIC_PKA_RULES: list[tuple[str, str, float]] = [
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]", 12.5),
    ("amidine", "[CX3](=[NX2])[NX3;!$(NC=O)]", 11.0),
    ("aliphatic_primary_amine", "[NX3;H2;!$(NC=[O,S]);!$(NS=O);!$(Nc);!$(N[N,O])]", 10.2),
    ("aliphatic_secondary_amine", "[NX3;H1;!$(NC=[O,S]);!$(NS=O);!$(Nc);!$(N[N,O])]([#6])[#6]", 9.8),
    ("aliphatic_tertiary_amine", "[NX3;H0;!$(NC=[O,S]);!$(NS=O);!$(Nc);!$(N[N,O])]([#6])([#6])[#6]", 8.8),
    ("imidazole_like_n", "[nX2;r5;H0;!$(n[n,o,s])]", 6.8),
    ("pyridine_like_n", "[nX2;r6;H0]", 5.2),
    ("aniline", "[NX3;H2,H1,H0;!$(NC=[O,S]);!$(NS=O)]c1ccccc1", 4.6),
]

_ACIDIC_PKA_RULES: list[tuple[str, str, float]] = [
    ("sulfonic_acid", "[SX4](=[OX1])(=[OX1])[OX2H1]", -1.0),
    ("carboxylic_acid", "[CX3](=[OX1])[OX2H1]", 4.2),
    ("tetrazole", "c1nn[nH]n1", 4.8),
    ("acylsulfonamide", "[SX4](=[OX1])(=[OX1])[NX3H1][CX3](=[OX1])[#6]", 4.8),
    ("sulfonylurea", "[SX4](=[OX1])(=[OX1])[NX3H1][CX3](=[OX1])[NX3]", 5.1),
    ("imide_or_rhodanine_nh", "[CX3](=[OX1,SX1])[NX3H1][CX3](=[OX1,SX1])", 6.8),
    ("sulfonamide_nh", "[SX4](=[OX1])(=[OX1])[NX3H1,H2]", 9.5),
    ("phenol", "[OX2H1]c1ccccc1", 9.8),
]

_COMPILED_BASIC = [(n, Chem.MolFromSmarts(s), v) for n, s, v in _BASIC_PKA_RULES]
_COMPILED_ACIDIC = [(n, Chem.MolFromSmarts(s), v) for n, s, v in _ACIDIC_PKA_RULES]
_LARGEST_FRAGMENT = rdMolStandardize.LargestFragmentChooser()


class PoseStrainResult(BaseModel):
    forcefield: Literal["MMFF94s", "UFF"]
    e_bound_kcal: float
    e_local_kcal: float
    e_global_kcal: float
    delta_e_local_kcal: float
    delta_e_global_kcal: float
    relax_rmsd_angstrom: float
    n_conformers_evaluated: int
    is_strained: bool


def parse_and_standardize(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    parent = _LARGEST_FRAGMENT.choose(mol)
    Chem.SanitizeMol(parent)
    return parent


def estimate_charge_state_ph74(mol_or_smiles: Chem.Mol | str, ph: float = 7.4) -> ChargeStatePh74:
    """Estimate dominant ionization state at physiological pH 7.4 using SMARTS pKa rules."""
    mol = parse_and_standardize(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    basic_hits = [pka for _, patt, pka in _COMPILED_BASIC if patt and mol.HasSubstructMatch(patt)]
    acidic_hits = [pka for _, patt, pka in _COMPILED_ACIDIC if patt and mol.HasSubstructMatch(patt)]
    most_basic = max(basic_hits) if basic_hits else None
    most_acidic = min(acidic_hits) if acidic_hits else None
    cationic = most_basic is not None and most_basic > ph
    anionic = most_acidic is not None and most_acidic < ph
    if cationic and anionic:
        return "zwitterionic"
    if anionic:
        return "anionic"
    if cationic:
        return "cationic"
    return "neutral"


def _create_forcefield(mol: Chem.Mol, conf_id: int, use_mmff: bool):
    if use_mmff:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is not None:
            return AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
    return AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)


def compute_pose_strain(
    mol_3d: Chem.Mol,
    *,
    conf_id: int = 0,
    n_conformers: int = 25,
    random_seed: int = 42,
    local_threshold_kcal: float = 5.0,
    global_threshold_kcal: float = 10.0,
) -> PoseStrainResult:
    """Compute internal strain energy of a 3D ligand pose against local and global minima."""
    if mol_3d.GetNumConformers() == 0:
        raise ValueError("Input molecule must have at least one 3D conformer.")

    base_mol = Chem.Mol(mol_3d)
    if base_mol.GetNumConformers() > 1:
        conf_copy = Chem.Conformer(base_mol.GetConformer(conf_id))
        base_mol.RemoveAllConformers()
        base_mol.AddConformer(conf_copy, assignId=True)

    bound_h = Chem.AddHs(base_mol, addCoords=True)
    use_mmff = bool(AllChem.MMFFHasAllMoleculeParams(bound_h))
    ff_name: Literal["MMFF94s", "UFF"] = "MMFF94s" if use_mmff else "UFF"

    ff_bound = _create_forcefield(bound_h, 0, use_mmff)
    if ff_bound is None:
        raise RuntimeError(f"Failed to initialize {ff_name} force field for pose strain.")
    for atom in bound_h.GetAtoms():
        if atom.GetAtomicNum() > 1:
            if use_mmff:
                ff_bound.MMFFAddPositionConstraint(atom.GetIdx(), 0.08, 500.0)
            else:
                ff_bound.UFFAddPositionConstraint(atom.GetIdx(), 0.08, 500.0)
    try:
        ff_bound.Minimize(maxIts=500)
    except RuntimeError:
        pass
    ff_bound_eval = _create_forcefield(bound_h, 0, use_mmff)
    e_bound = float(ff_bound_eval.CalcEnergy()) if ff_bound_eval is not None else float(ff_bound.CalcEnergy())

    local_h = Chem.Mol(bound_h)
    ff_local = _create_forcefield(local_h, 0, use_mmff)
    if ff_local is None:
        raise RuntimeError(f"Failed to initialize {ff_name} force field for local relaxation.")
    ff_local.Minimize(maxIts=1000)
    e_local = float(ff_local.CalcEnergy())

    relax_rmsd = float(rdMolAlign.GetBestRMS(Chem.RemoveHs(bound_h), Chem.RemoveHs(local_h)))

    ensemble_mol = Chem.AddHs(Chem.RemoveHs(base_mol))
    ensemble_mol.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(ensemble_mol, numConfs=n_conformers, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(ensemble_mol, numConfs=n_conformers, params=params))

    ensemble_energies: list[float] = [e_local]
    for cid in cids:
        ff_conf = _create_forcefield(ensemble_mol, cid, use_mmff)
        if ff_conf is None:
            continue
        ff_conf.Minimize(maxIts=1000)
        ensemble_energies.append(float(ff_conf.CalcEnergy()))

    e_global = min(ensemble_energies)
    delta_e_local = max(0.0, e_bound - e_local)
    delta_e_global = max(0.0, e_bound - e_global)

    return PoseStrainResult(
        forcefield=ff_name,
        e_bound_kcal=round(e_bound, 3),
        e_local_kcal=round(e_local, 3),
        e_global_kcal=round(e_global, 3),
        delta_e_local_kcal=round(delta_e_local, 3),
        delta_e_global_kcal=round(delta_e_global, 3),
        relax_rmsd_angstrom=round(relax_rmsd, 4),
        n_conformers_evaluated=len(cids),
        is_strained=(delta_e_global > global_threshold_kcal) or (delta_e_local > local_threshold_kcal),
    )
