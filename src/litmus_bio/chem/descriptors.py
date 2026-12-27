"""Standalone RDKit pH 7.4 charge estimator, Pfizer Wager CNS MPO, and MMFF94s/UFF 3D ligand pose strain calculator."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolAlign, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.warning")

ChargeStatePh74 = Literal["neutral", "cationic", "anionic", "zwitterionic"]
BbbTier = Literal["FAVORABLE", "MODERATE", "LIABILITY"]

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
_UNCHARGER = rdMolStandardize.Uncharger()


class CnsMpoResult(BaseModel):
    """Pfizer Wager et al. (2010) 6-component Central Nervous System Multiparameter Optimization score."""

    cns_mpo: float
    bbb_tier: BbbTier
    mw: float
    clogp: float
    clogd_ph74: float
    tpsa: float
    hbd: int
    most_basic_pka: float | None = None
    most_acidic_pka: float | None = None
    charge_state_ph74: ChargeStatePh74
    t0_mw: float
    t0_clogp: float
    t0_clogd: float
    t0_tpsa: float
    t0_hbd: float
    t0_pka: float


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
    try:
        parent = _UNCHARGER.uncharge(parent)
        Chem.SanitizeMol(parent)
    except ValueError:
        pass
    return parent


def _has_permanent_positive_charge(mol: Chem.Mol) -> bool:
    """Detect permanent cations (e.g., quaternary ammonium/phosphonium/sulfonium), excluding zwitterionic dipolar groups like nitro/sulfoxide."""
    return any(
        a.GetFormalCharge() > 0
        and a.GetTotalNumHs() == 0
        and not any(nb.GetFormalCharge() < 0 for nb in a.GetNeighbors())
        for a in mol.GetAtoms()
    )


def _has_permanent_negative_charge(mol: Chem.Mol) -> bool:
    return any(
        a.GetFormalCharge() < 0
        and not any(nb.GetFormalCharge() > 0 for nb in a.GetNeighbors())
        for a in mol.GetAtoms()
    )


def _estimate_pka_extrema(mol: Chem.Mol) -> tuple[float | None, float | None]:
    basic_hits = [pka for _, patt, pka in _COMPILED_BASIC if patt and mol.HasSubstructMatch(patt)]
    acidic_hits = [pka for _, patt, pka in _COMPILED_ACIDIC if patt and mol.HasSubstructMatch(patt)]
    most_basic = max(basic_hits) if basic_hits else None
    most_acidic = min(acidic_hits) if acidic_hits else None
    return most_basic, most_acidic


def estimate_charge_state_ph74(mol_or_smiles: Chem.Mol | str, ph: float = 7.4) -> ChargeStatePh74:
    """Estimate dominant ionization state at physiological pH 7.4 using SMARTS pKa rules and permanent charge."""
    mol = parse_and_standardize(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    most_basic, most_acidic = _estimate_pka_extrema(mol)
    cationic = _has_permanent_positive_charge(mol) or (most_basic is not None and most_basic > ph)
    anionic = _has_permanent_negative_charge(mol) or (most_acidic is not None and most_acidic < ph)
    if cationic and anionic:
        return "zwitterionic"
    if anionic:
        return "anionic"
    if cationic:
        return "cationic"
    return "neutral"


def _monotonic_desirability(value: float, low_ok: float, high_bad: float) -> float:
    """Monotonic decreasing piecewise-linear desirability function T0 in [0.0, 1.0]."""
    if value <= low_ok:
        return 1.0
    if value >= high_bad:
        return 0.0
    return (high_bad - value) / (high_bad - low_ok)


def _tpsa_desirability(tpsa: float) -> float:
    """Wager et al. (2010) bell-shaped piecewise-linear TPSA desirability function."""
    if tpsa <= 20.0 or tpsa >= 120.0:
        return 0.0
    if 40.0 <= tpsa <= 90.0:
        return 1.0
    if tpsa < 40.0:
        return (tpsa - 20.0) / 20.0
    return (120.0 - tpsa) / 30.0


def compute_cns_mpo(mol_or_smiles: Chem.Mol | str, *, ph: float = 7.4) -> CnsMpoResult:
    """Compute the 6-component Wager et al. (2010, ACS Chem. Neurosci. 1:435-449) CNS MPO score (0.0-6.0).

    Components and Wager 2010 desirability cutoffs:
    - MW: <= 360 -> 1.0, >= 500 -> 0.0
    - cLogP: <= 3.0 -> 1.0, >= 5.0 -> 0.0
    - cLogD (pH 7.4, Henderson-Hasselbalch shift from SMARTS pKa): <= 2.0 -> 1.0, >= 4.0 -> 0.0
    - TPSA: <= 20 or >= 120 -> 0.0, [40, 90] -> 1.0, linear ramps on (20, 40) and (90, 120)
    - HBD: <= 0.5 -> 1.0, >= 3.5 -> 0.0 (0->1.0, 1->0.833, 2->0.5, 3->0.167, >=4->0.0)
    - most_basic_pKa: None or <= 8.0 -> 1.0, >= 10.0 -> 0.0
    """
    mol = parse_and_standardize(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))

    most_basic, most_acidic = _estimate_pka_extrema(mol)
    perm_cat = _has_permanent_positive_charge(mol)
    perm_an = _has_permanent_negative_charge(mol)
    cationic = perm_cat or (most_basic is not None and most_basic > ph)
    anionic = perm_an or (most_acidic is not None and most_acidic < ph)
    if cationic and anionic:
        charge_state: ChargeStatePh74 = "zwitterionic"
    elif anionic:
        charge_state = "anionic"
    elif cationic:
        charge_state = "cationic"
    else:
        charge_state = "neutral"

    ion_ratio = 1.0
    if most_basic is not None:
        ion_ratio += 10.0 ** (most_basic - ph)
    if most_acidic is not None:
        ion_ratio += 10.0 ** (ph - most_acidic)
    clogd = clogp - math.log10(ion_ratio)
    if perm_cat:
        # Permanent quaternary cations are constitutively ionized at pH 7.4
        clogd = min(clogd, clogp - 3.0)

    t0_mw = _monotonic_desirability(mw, 360.0, 500.0)
    t0_clogp = _monotonic_desirability(clogp, 3.0, 5.0)
    t0_clogd = _monotonic_desirability(clogd, 2.0, 4.0)
    t0_tpsa = _tpsa_desirability(tpsa)
    t0_hbd = _monotonic_desirability(float(hbd), 0.5, 3.5)
    if perm_cat:
        t0_pka = 0.0
    else:
        t0_pka = 1.0 if most_basic is None else _monotonic_desirability(most_basic, 8.0, 10.0)

    total = round(t0_mw + t0_clogp + t0_clogd + t0_tpsa + t0_hbd + t0_pka, 3)
    if total >= 4.0:
        tier: BbbTier = "FAVORABLE"
    elif total >= 3.0:
        tier = "MODERATE"
    else:
        tier = "LIABILITY"

    return CnsMpoResult(
        cns_mpo=total,
        bbb_tier=tier,
        mw=round(mw, 2),
        clogp=round(clogp, 3),
        clogd_ph74=round(clogd, 3),
        tpsa=round(tpsa, 2),
        hbd=hbd,
        most_basic_pka=most_basic,
        most_acidic_pka=most_acidic,
        charge_state_ph74=charge_state,
        t0_mw=round(t0_mw, 4),
        t0_clogp=round(t0_clogp, 4),
        t0_clogd=round(t0_clogd, 4),
        t0_tpsa=round(t0_tpsa, 4),
        t0_hbd=round(t0_hbd, 4),
        t0_pka=round(t0_pka, 4),
    )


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
