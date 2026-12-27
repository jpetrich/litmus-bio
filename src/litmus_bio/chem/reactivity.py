"""Contextual covalent warhead & electrophilic reactivity profiler (RDKit SMARTS).

Distinguishes three explicit tiers without binary PAINS auto-deletion:
1. `TARGETED_COVALENT_WARHEAD` — clinical-grade tunable covalent warheads (acrylamides, propiolamides,
   chloroacetamides, alpha-cyanoacrylamides, vinyl sulfonamides, sulfonyl fluorides [SuFEx], aryl
   fluorosulfates, epoxides/aziridines, boronic acids/esters, peptidyl/cyanamide covalent nitriles).
   Sets `covalent_modeling_caveat = True` because non-covalent co-folding scores (Boltz-2, Vina)
   do not model covalent bond formation kinetics (k_inact / K_I) or intrinsic GSH reactivity.
2. `INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE` — hyper-reactive or assay-nuisance electrophiles
   (acyl halides, sulfonyl chlorides, anhydrides, activated alkyl halides/mesylates/tosylates,
   isocyanates/isothiocyanates, quinones, maleimides, rhodanines, beta-lactones, peroxides, reactive
   disulfides, unconstrained acyclic Michael enones). Emits explicit reactivity warning while preserving
   all experimental provenance records.
3. `NO_ALERT_MATCHED` — evaluated structure with zero warhead or indiscriminate electrophile SMARTS matches.
4. `NOT_EVALUATED` — empty, unparseable, or unresolved input that could not be profiled.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from rdkit import Chem

ReactivityTier = Literal[
    "NO_ALERT_MATCHED",
    "TARGETED_COVALENT_WARHEAD",
    "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE",
    "NOT_EVALUATED",
]

COVALENT_MODELING_CAVEAT_MSG = (
    "Non-covalent co-folding scores do not model covalent bond formation or intrinsic GSH reactivity."
)


class ReactivityAlert(BaseModel):
    name: str
    category: Literal["TARGETED_COVALENT_WARHEAD", "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"]
    smarts: str
    description: str
    matched_atom_indices: list[int] = Field(default_factory=list)


class ReactivityProfile(BaseModel):
    smiles: str
    tier: ReactivityTier
    covalent_modeling_caveat: bool = False
    indiscriminate_reactivity_warning: bool = False
    warhead_names: list[str] = Field(default_factory=list)
    indiscriminate_alert_names: list[str] = Field(default_factory=list)
    alerts: list[ReactivityAlert] = Field(default_factory=list)
    highlighted_atom_indices: list[int] = Field(default_factory=list)
    advisories: list[str] = Field(default_factory=list)


# Order matters only for display; all patterns are evaluated independently so compound flags are complete.
_TARGETED_WARHEAD_SPECS: list[tuple[str, str, str]] = [
    (
        "alpha_cyanoacrylamide",
        "N#C[CX3](=[CX3])[CX3](=[OX1])[NX3]",
        "Reversible covalent alpha-cyanoacrylamide Michael acceptor (e.g., rilzabrutinib class).",
    ),
    (
        "acrylamide",
        "[CX3;!R]=[CX3;!R][CX3](=[OX1])[NX3]",
        "Acrylamide Michael acceptor warhead targeting catalytic/pocket Cys (e.g., ibrutinib/osimertinib class).",
    ),
    (
        "propiolamide",
        "[CX2]#[CX2][CX3](=[OX1])[NX3]",
        "Alkynyl amide (propiolamide) covalent warhead (e.g., acalabrutinib class).",
    ),
    (
        "chloroacetamide",
        "[Cl,Br][CH2][CX3](=[OX1])[NX3]",
        "Alpha-haloacetamide (chloro/bromoacetamide) alkylating covalent warhead.",
    ),
    (
        "vinyl_sulfonamide",
        "[CX3;!R]=[CX3;!R][SX4](=[OX1])(=[OX1])[NX3]",
        "Vinyl sulfonamide Michael acceptor covalent warhead.",
    ),
    (
        "aryl_fluorosulfate",
        "[c][OX2][SX4](=[OX1])(=[OX1])[FX1]",
        "Aryl fluorosulfate SuFEx covalent warhead (Tyr/Lys/His reactive).",
    ),
    (
        "sulfonyl_fluoride",
        "[#6][SX4](=[OX1])(=[OX1])[FX1]",
        "Sulfonyl fluoride SuFEx covalent warhead (Ser/Tyr/Lys reactive).",
    ),
    (
        "beta_lactam",
        "[NX3r4]1[CX3r4](=[OX1])[#6r4][#6r4]1",
        "Strained 4-membered beta-lactam covalent acylating warhead (e.g., penicillin/cephalosporin class).",
    ),
    (
        "epoxide_or_aziridine",
        "[OX2r3,NX3r3]1[#6r3][#6r3]1",
        "Strained 3-membered epoxide or aziridine ring-opening covalent warhead.",
    ),
    (
        "boronic_acid_or_ester",
        "[#5X3]([OX2])([OX2])[#6]",
        "Boronic acid/ester reversible covalent warhead targeting catalytic Ser/Thr (e.g., bortezomib class).",
    ),
    (
        "covalent_nitrile_warhead",
        "[NX3][CH1,CH2][CX2]#[NX1]",
        "Alpha-amino/peptidyl nitrile reversible covalent warhead (e.g., nirmatrelvir/vildagliptin class).",
    ),
    (
        "cyanamide_warhead",
        "[NX3][CX2]#[NX1]",
        "Cyanamide reversible covalent cysteine-trap warhead.",
    ),
]

_INDISCRIMINATE_SPECS: list[tuple[str, str, str]] = [
    (
        "acyl_halide",
        "[CX3](=[OX1])[F,Cl,Br,I]",
        "Acyl halide: hydrolytically unstable, indiscriminate acylating electrophile.",
    ),
    (
        "sulfonyl_chloride",
        "[SX4](=[OX1])(=[OX1])[Cl,Br]",
        "Sulfonyl halide (Cl/Br): indiscriminate sulfonylating electrophile.",
    ),
    (
        "anhydride",
        "[CX3](=[OX1])[OX2][CX3](=[OX1])",
        "Carboxylic acid anhydride: indiscriminate acylating reagent.",
    ),
    (
        "activated_alkyl_halide",
        "[Br,I][CH2][#6;!$([CX3](=[OX1])[NX3])]",
        "Primary alkyl bromide/iodide: non-selective SN2 alkylating electrophile.",
    ),
    (
        "benzylic_or_allylic_chloride",
        "[Cl][CH2][$([c]),$([CX3]=[CX3])]",
        "Benzylic or allylic chloride: rapid non-selective SN1/SN2 alkylator.",
    ),
    (
        "alkyl_sulfonate_ester",
        "[CX4][OX2][SX4](=[OX1])(=[OX1])[#6]",
        "Alkyl mesylate/tosylate/triflate: strong non-selective alkylating ester.",
    ),
    (
        "isocyanate_or_isothiocyanate",
        "[NX2]=[CX2]=[OX1,SX1]",
        "Isocyanate or isothiocyanate: indiscriminate amine/thiol electrophile.",
    ),
    (
        "quinone",
        "O=C1[#6]=[#6]C(=O)[#6]=[#6]1",
        "Para-quinone: redox-cycling and indiscriminate Michael-acceptor assay nuisance.",
    ),
    (
        "ortho_quinone",
        "O=C1C(=O)[#6]=[#6][#6]=[#6]1",
        "Ortho-quinone: redox-cycling and indiscriminate covalent assay nuisance.",
    ),
    (
        "maleimide",
        "O=C1[#6]=[#6]C(=O)N1",
        "Maleimide: rapid non-selective thiol Michael acceptor.",
    ),
    (
        "rhodanine",
        "S=C1[NX3]C(=O)[#6][SX2]1",
        "Rhodanine scaffold: frequent Michael-acceptor / photochemical assay nuisance.",
    ),
    (
        "beta_lactone",
        "O=C1[#6r4][#6r4][OX2r4]1",
        "Strained beta-lactone: reactive electrophilic acylator.",
    ),
    (
        "peroxide",
        "[OX2][OX2]",
        "Peroxide bond: oxidative/radical reactive liability.",
    ),
    (
        "disulfide_exchange",
        "[SX2;R0][SX2;R0]",
        "Acyclic disulfide: thiol-disulfide exchange reagent.",
    ),
    (
        "acyclic_michael_enone",
        "[CX3;!R]=[CX3;!R][CX3](=[OX1])[#6;!$([NX3])]",
        "Unconstrained acyclic alpha,beta-unsaturated ketone (chalcone/enone Michael acceptor).",
    ),
]

_COMPILED_TARGETED: list[tuple[str, str, str, Chem.Mol]] = []
for _n, _s, _d in _TARGETED_WARHEAD_SPECS:
    _q = Chem.MolFromSmarts(_s)
    if _q is None:
        raise RuntimeError(f"Invalid targeted warhead SMARTS for {_n}: {_s}")
    _COMPILED_TARGETED.append((_n, _s, _d, _q))

_COMPILED_INDISCRIMINATE: list[tuple[str, str, str, Chem.Mol]] = []
for _n, _s, _d in _INDISCRIMINATE_SPECS:
    _q = Chem.MolFromSmarts(_s)
    if _q is None:
        raise RuntimeError(f"Invalid indiscriminate electrophile SMARTS for {_n}: {_s}")
    _COMPILED_INDISCRIMINATE.append((_n, _s, _d, _q))


def profile_chemical_reactivity(smiles: str) -> ReactivityProfile:
    """Profile a SMILES string for targeted covalent warheads and indiscriminate reactive electrophiles.

    Computes all SMARTS matches on the canonicalized molecule rebuilt from `canonical_smiles` so
    `matched_atom_indices` and `highlighted_atom_indices` always match `profile.smiles` atom numbering.
    """
    raw = str(smiles or "").strip()
    if not raw:
        return ReactivityProfile(
            smiles="",
            tier="NOT_EVALUATED",
            advisories=["Empty SMILES string: reactivity profiling was not evaluated."],
        )
    parsed = Chem.MolFromSmiles(raw)
    if parsed is None or parsed.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES for reactivity profiling: {smiles!r}")
    canonical_smiles = Chem.MolToSmiles(parsed, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        mol = parsed

    alerts: list[ReactivityAlert] = []
    warheads: list[str] = []
    indiscriminate: list[str] = []
    highlighted: set[int] = set()

    # Check alpha_cyanoacrylamide first so we don't also double-report generic acrylamide on the same atoms
    matched_cyano_atoms: set[int] = set()
    for name, smarts, desc, qmol in _COMPILED_TARGETED:
        matches = mol.GetSubstructMatches(qmol)
        if not matches:
            continue
        atom_idxs = sorted({idx for tup in matches for idx in tup})
        if name == "alpha_cyanoacrylamide":
            matched_cyano_atoms.update(atom_idxs)
        elif name == "acrylamide" and matched_cyano_atoms and set(atom_idxs).issubset(matched_cyano_atoms):
            continue
        warheads.append(name)
        highlighted.update(atom_idxs)
        alerts.append(
            ReactivityAlert(
                name=name,
                category="TARGETED_COVALENT_WARHEAD",
                smarts=smarts,
                description=desc,
                matched_atom_indices=atom_idxs,
            )
        )

    for name, smarts, desc, qmol in _COMPILED_INDISCRIMINATE:
        matches = mol.GetSubstructMatches(qmol)
        if not matches:
            continue
        atom_idxs = sorted({idx for tup in matches for idx in tup})
        indiscriminate.append(name)
        highlighted.update(atom_idxs)
        alerts.append(
            ReactivityAlert(
                name=name,
                category="INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE",
                smarts=smarts,
                description=desc,
                matched_atom_indices=atom_idxs,
            )
        )

    covalent_caveat = len(warheads) > 0
    indisc_warn = len(indiscriminate) > 0
    if indisc_warn:
        tier: ReactivityTier = "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE"
    elif covalent_caveat:
        tier = "TARGETED_COVALENT_WARHEAD"
    else:
        tier = "NO_ALERT_MATCHED"

    advisories: list[str] = []
    if covalent_caveat:
        advisories.append(
            f"Targeted covalent warhead(s) detected ({', '.join(warheads)}): {COVALENT_MODELING_CAVEAT_MSG}"
        )
    if indisc_warn:
        advisories.append(
            f"Indiscriminate electrophile / reactive nuisance alert(s) detected ({', '.join(indiscriminate)}): "
            "verify chemical stability, thiol/GSH reactivity, and assay specificity; provenance records preserved."
        )

    return ReactivityProfile(
        smiles=canonical_smiles,
        tier=tier,
        covalent_modeling_caveat=covalent_caveat,
        indiscriminate_reactivity_warning=indisc_warn,
        warhead_names=warheads,
        indiscriminate_alert_names=indiscriminate,
        alerts=alerts,
        highlighted_atom_indices=sorted(highlighted),
        advisories=advisories,
    )
