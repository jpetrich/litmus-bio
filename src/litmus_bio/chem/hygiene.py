"""Nuclide-aware medicinal chemistry hygiene and single-API salt vs. multi-API mixture classification."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

# Allowed organic medicinal-chemistry elements: {H, B, C, N, O, F, Si, P, S, Cl, Br, I}
ALLOWED_ORGANIC_ATOMIC_NUMS: frozenset[int] = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})

# Explicitly allowed stable scientific isotopes (all other nonzero isotopes are treated as radioactive/disallowed)
ALLOWED_STABLE_ISOTOPES: dict[int, frozenset[int]] = {
    1: frozenset({2}),       # Deuterium [2H]
    6: frozenset({13}),      # Carbon-13 [13C]
    7: frozenset({15}),      # Nitrogen-15 [15N]
    8: frozenset({17, 18}),  # Oxygen-17 / Oxygen-18 [17O], [18O]
}

# Standard inorganic salt counterions / solvates (atomic numbers when single-atom ion)
_INORGANIC_COUNTERION_Z: frozenset[int] = frozenset({3, 9, 11, 12, 17, 19, 20, 30, 35, 53})

# Canonical InChIKey connectivity blocks (first 14 chars) of standard pharmaceutical counterions & solvates
_PHARMACEUTICAL_COUNTERION_CONN: frozenset[str] = frozenset(
    {
        "XLYOFNOQVPJJNP",  # Water (H2O)
        "VEXZGXHMUGYJMC",  # HCl
        "CPELXLSAUQHCOX",  # HBr
        "XMBWDFGMSWQBCA",  # HI
        "KRHYYFGTRYWZRS",  # HF
        "QAOWNCQODCNURD",  # Sulfuric acid / sulfate
        "NBIIXXVUZAFLBC",  # Phosphoric acid / phosphate
        "GRYLNZFGIOXLOG",  # Nitric acid / nitrate
        "BVKZGUZCCUSVTD",  # Carbonic acid / carbonate / bicarbonate
        "QGZKDVFQNNGYKY",  # Ammonia / ammonium
        "QTBSBXVTEAMEQO",  # Acetic acid / acetate
        "BDAGIHXWWSANSR",  # Formic acid / formate
        "KRKNYBCHXYNGOX",  # Citric acid / citrate
        "FEWJPZIEWOKRBE",  # Tartaric acid / tartrate
        "VZCYOOQTPOCHFL",  # Maleic / fumaric acid (maleate / fumarate)
        "KDYFGRWQOYBRFD",  # Succinic acid / succinate
        "AFVFQIVMOAPDHO",  # Methanesulfonic acid (mesylate)
        "SRSXLGNVWSONIS",  # Benzenesulfonic acid (besylate)
        "JOXIMZWYDAKGHI",  # p-Toluenesulfonic acid (tosylate)
        "KVWWIYGFBYDJQC",  # Ethanesulfonic acid (esylate)
        "MUBZPKHOEPUJKR",  # Oxalic acid / oxalate
        "BJEPYKJPYRNKOW",  # Malic acid / malate
        "JVTAAEKCZFNVCJ",  # Lactic acid / lactate
        "RGHNJXZEOKUKBD",  # Gluconic acid / gluconate
        "XBDQKXXYIPTUBI",  # Propionic acid / propionate
        "WPYMKLBDIGXBTP",  # Benzoic acid / benzoate
        "DTQVDTLACAAQTR",  # Trifluoroacetic acid (TFA)
        "LTYQGRJFJAKQBR",  # Meglumine
        "LENZDBCJOHFCAS",  # Tromethamine (Tris)
        "OEYIOHPDSNJKLS",  # Choline
        "HZAXFHJVJLSVMW",  # Ethanolamine
        "ZBCBWPMODOFKDW",  # Diethanolamine
        "MIOPJNTWMNEORI",  # Camphorsulfonic acid (camsylate)
        "LFQSCWFLJHTTHZ",  # Ethanol solvate
        "OKKJLVBELUTLKV",  # Methanol solvate
        "CSCPPACGZOOCGX",  # Acetone solvate
        "IAZDPXIOMUYVGZ",  # DMSO solvate
        "NLXLAQDFJPGGQH",  # Pamoic acid (embonate / pamoate)
        "NQQBNXKRKRNUOX",  # 1-Hydroxy-2-naphthoic acid (xinafoate)
        "KDXKERNSBIXSRK",  # Lysine counterion
        "ODKSFYDXXFIFQN",  # Arginine counterion
        "BOPGDPNILDQYTO",  # Isethionic acid
        "HEDRZPFZZGJSGL",  # Chloroform solvate
        "ZMXDDKWLCZADIW",  # DMF solvate
    }
)

_LINEAR_C10_ALKYL_SMARTS = Chem.MolFromSmarts("[CH3][CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2][CH2]")
_SULFATE_OR_SULFONATE_SMARTS = Chem.MolFromSmarts("[OX2,CX4][SX4](=[OX1])(=[OX1])[OX2H1,O-1]")
_ELEMENTAL_DIHALOGEN_SMARTS = Chem.MolFromSmarts("[#9,#17,#35,#53]-[#9,#17,#35,#53]")

_UNCHARGER = rdMolStandardize.Uncharger()


class FragmentClassification(BaseModel):
    kind: Literal[
        "SINGLE_COMPONENT",
        "SINGLE_API_SALT_OR_SOLVATE",
        "STEREOISOMER_MIXTURE",
        "MULTI_API_MIXTURE",
    ]
    api_fragment_count: int
    counterion_fragment_count: int
    api_smiles_list: list[str] = Field(default_factory=list)
    api_inchikeys: list[str] = Field(default_factory=list)
    counterion_smiles_list: list[str] = Field(default_factory=list)
    parent_canonical_smiles: str | None = None
    parent_inchikey: str | None = None
    enhanced_stereo_groups: list[str] = Field(default_factory=list)


class HygieneReport(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    stable_isotopes_present: list[str] = Field(default_factory=list)
    radioactive_isotopes_present: list[str] = Field(default_factory=list)
    carbon_count: int = 0
    fragment_kind: Literal[
        "SINGLE_COMPONENT",
        "SINGLE_API_SALT_OR_SOLVATE",
        "STEREOISOMER_MIXTURE",
        "MULTI_API_MIXTURE",
    ] = "SINGLE_COMPONENT"
    parent_canonical_smiles: str | None = None
    parent_inchikey: str | None = None


def _neutralize_and_canon(mol: Chem.Mol) -> tuple[Chem.Mol, str, str]:
    clean = Chem.Mol(mol)
    Chem.SanitizeMol(clean)
    try:
        clean = _UNCHARGER.uncharge(clean)
        Chem.SanitizeMol(clean)
    except ValueError:
        pass
    smi = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True)
    ik = inchi.MolToInchiKey(clean)
    return clean, smi, ik


def _is_standard_counterion_or_solvate(frag: Chem.Mol) -> bool:
    """Return True if fragment is a standard pharmaceutical counterion, metal salt ion, or solvate."""
    n_heavy = frag.GetNumHeavyAtoms()
    if n_heavy == 0:
        return True
    if n_heavy == 1:
        z = frag.GetAtomWithIdx(0).GetAtomicNum()
        # Single-atom inorganic counterion (Na+, K+, Cl-, Br-, Ca2+, Mg2+, etc.) or H2O/NH4+
        return z in _INORGANIC_COUNTERION_Z or z in (7, 8)

    # Check neutralized InChIKey connectivity against pharmaceutical counterion/solvate table
    try:
        _, _, ik = _neutralize_and_canon(frag)
        conn = ik.split("-")[0]
        if conn in _PHARMACEUTICAL_COUNTERION_CONN:
            return True
    except ValueError:
        pass

    # Purely inorganic oxyanions / small inorganic salts (0 carbon atoms, <= 6 heavy atoms)
    n_carbons = sum(1 for a in frag.GetAtoms() if a.GetAtomicNum() == 6)
    if n_carbons == 0 and n_heavy <= 6:
        # Exclude elemental halogens (II) from being silently treated as harmless counterions
        if _ELEMENTAL_DIHALOGEN_SMARTS and frag.HasSubstructMatch(_ELEMENTAL_DIHALOGEN_SMARTS):
            return False
        # Exclude radioactive atoms
        return not any(a.GetIsotope() != 0 for a in frag.GetAtoms())
    return False


_CXSMILES_EXT_RE = re.compile(r"^(\S+)\s+\|([^|]+)\|(?:\s|$)")
_CXSMILES_FULL_RE = re.compile(r"^(\S+)\s+\|([^|]+)\|(.*)$")
_CXSMILES_CROSSING_CONT_RE = re.compile(r"^\d+:\d+:[0-9.]+(?::[0-9.]+)*$")


def sanitize_cxsmiles_display_tokens(smiles: str) -> str:
    """Strip ChemAxon 2D/3D bridge-crossing display tokens (`THB:`/`TLB:`) without losing stereo tags.

    RDKit's `strictCXSMILES=False` stops parsing a CXSMILES block at the first unknown token and can
    silently drop subsequent `&1:`/`o1:` stereo-group annotations. This helper removes only `THB:`/`TLB:`
    tokens (and their numeric continuation tuples) and accepts the rewritten string strictly via RDKit.
    """
    if not isinstance(smiles, str) or "|" not in smiles:
        return smiles
    with rdBase.BlockLogs():
        if Chem.MolFromSmiles(smiles) is not None:
            return smiles
    m = _CXSMILES_FULL_RE.match(smiles.strip())
    if not m:
        return smiles
    core, block, tail = m.group(1), m.group(2), m.group(3)

    # Split top-level commas without splitting inside (...) coordinate lists or $...$ atom labels.
    tokens: list[str] = []
    buf: list[str] = []
    paren_depth = 0
    in_dollar = False
    for ch in block:
        if ch == "$" and paren_depth == 0:
            in_dollar = not in_dollar
            buf.append(ch)
        elif not in_dollar:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
            elif ch == ")":
                if paren_depth > 0:
                    paren_depth -= 1
                buf.append(ch)
            elif ch == "," and paren_depth == 0:
                tokens.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tokens.append("".join(buf))

    kept: list[str] = []
    dropped = False
    in_visual_crossing = False
    for tok in tokens:
        tok_s = tok.strip()
        if tok_s.startswith(("THB:", "TLB:")):
            in_visual_crossing = True
            dropped = True
            continue
        if in_visual_crossing and _CXSMILES_CROSSING_CONT_RE.fullmatch(tok_s):
            dropped = True
            continue
        in_visual_crossing = False
        kept.append(tok_s)

    if not dropped:
        return smiles
    candidate = f"{core} |{','.join(kept)}|{tail}".strip() if kept else f"{core}{tail}".strip()
    with rdBase.BlockLogs():
        return candidate if Chem.MolFromSmiles(candidate) is not None else smiles


def _has_cxsmiles_relative_stereo(raw_smiles: str, mol: Chem.Mol) -> bool:
    """Detect ChemAxon CXSMILES `|r|` / `|r:...|` relative stereoconfiguration on chiral molecules.

    RDKit parses `|r|` (even when followed by a whitespace-delimited molecule title such as
    `C[C@H](O)c1ccccc1 |r| sample_42`) without populating `mol.GetStereoGroups()`, leaving `@`/`@@`
    chiral tags intact. Checking the raw CXSMILES extension block prevents relative-only structures
    from masquerading as verified absolute stereoisomers.
    """
    m = _CXSMILES_EXT_RE.match(raw_smiles.strip())
    if not m:
        return False
    core_smiles = m.group(1)
    block = re.sub(r"\([^)]*\)", "", m.group(2))
    tokens = [tok.strip() for tok in block.split(",") if tok.strip()]
    has_r = any(tok == "r" or tok.startswith("r:") for tok in tokens)
    has_abs = any(tok == "a" or tok.startswith("a:") for tok in tokens)
    if not has_r or has_abs:
        return False
    has_chiral = ("@" in core_smiles) or any(
        a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()
    )
    return has_chiral


def _normalize_enhanced_stereo_groups(mol: Chem.Mol, *, raw_smiles: str = "") -> tuple[Chem.Mol, list[str]]:
    """Strip chiral tags on CXSMILES STEREO_AND (&), STEREO_OR (o), and molecule-level relative `|r|` groups.

    Ensures `[C@@H] ... |&1:11|`, `[C@H] ... |&1:11|`, and relative-only `|r|` chiral structures
    canonicalize cleanly to a non-absolute representation and never match verified absolute
    stereoisomers as `EXACT_STEREO`.
    """
    groups = list(mol.GetStereoGroups())
    non_abs_types: list[str] = []
    non_abs_atom_idxs: set[int] = set()
    abs_groups: list[Any] = []

    for g in groups:
        gtype = g.GetGroupType()
        if gtype in (Chem.StereoGroupType.STEREO_AND, Chem.StereoGroupType.STEREO_OR):
            non_abs_types.append("STEREO_AND" if gtype == Chem.StereoGroupType.STEREO_AND else "STEREO_OR")
            for atom in g.GetAtoms():
                non_abs_atom_idxs.add(atom.GetIdx())
        else:
            abs_groups.append(g)

    if raw_smiles and _has_cxsmiles_relative_stereo(raw_smiles, mol):
        non_abs_types.append("RELATIVE_STEREO_R")
        for atom in mol.GetAtoms():
            if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
                non_abs_atom_idxs.add(atom.GetIdx())

    if not non_abs_types:
        return mol, []

    clean = Chem.Mol(mol)
    for idx in non_abs_atom_idxs:
        atom = clean.GetAtomWithIdx(idx)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if atom.HasProp("_CIPCode"):
            atom.ClearProp("_CIPCode")
    Chem.AssignStereochemistry(clean, cleanIt=True, force=True)
    # Round-trip through standard SMILES to clear enhanced stereo-group annotations while keeping any
    # untouched absolute chiral centers intact.
    rebuilt = Chem.MolFromSmiles(Chem.MolToSmiles(clean, canonical=True, isomericSmiles=True))
    return (rebuilt if rebuilt is not None else clean), sorted(set(non_abs_types))


def classify_mixture_fragments(smiles: str) -> FragmentClassification:
    """Split a SMILES/CXSMILES into components and strictly distinguish salts/solvates from mixtures."""
    cleaned = sanitize_cxsmiles_display_tokens(smiles)
    raw_mol = Chem.MolFromSmiles(cleaned)
    if raw_mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    mol, enh_groups = _normalize_enhanced_stereo_groups(raw_mol, raw_smiles=cleaned)

    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    if len(frags) == 1:
        _, psmi, pik = _neutralize_and_canon(frags[0])
        return FragmentClassification(
            kind="SINGLE_COMPONENT",
            api_fragment_count=1,
            counterion_fragment_count=0,
            api_smiles_list=[psmi],
            api_inchikeys=[pik],
            parent_canonical_smiles=psmi,
            parent_inchikey=pik,
            enhanced_stereo_groups=enh_groups,
        )

    api_frags: list[tuple[Chem.Mol, str, str]] = []
    counter_smis: list[str] = []
    seen_api_ik: set[str] = set()

    for f in frags:
        if _is_standard_counterion_or_solvate(f):
            counter_smis.append(Chem.MolToSmiles(f, canonical=True, isomericSmiles=True))
        else:
            clean, fsmi, fik = _neutralize_and_canon(f)
            # Preserve FULL stereochemical InChIKey before deduplicating disconnected fragments so
            # opposite-enantiomer mixtures (R.S vs S.R) are classified identically & order-independently!
            if fik not in seen_api_ik:
                seen_api_ik.add(fik)
                api_frags.append((clean, fsmi, fik))

    api_frags.sort(key=lambda x: (x[2], x[1]))
    counter_smis.sort()

    if len(api_frags) == 0:
        # All fragments matched pharmaceutical counterions/solvates (e.g. L-lysine.D-lysine or [Cl-].[Cl-].[223Ra+2]).
        # Inspect organic carbon-bearing fragments by FULL stereochemical InChIKey so counterion enantiomer
        # mixtures (lysine/arginine R.S vs S.R) are classified order-independently as STEREOISOMER_MIXTURE!
        org_frags: list[tuple[Chem.Mol, str, str]] = []
        seen_org_ik: set[str] = set()
        for f in frags:
            if any(a.GetAtomicNum() == 6 for a in f.GetAtoms()):
                clean, fsmi, fik = _neutralize_and_canon(f)
                if fik not in seen_org_ik:
                    seen_org_ik.add(fik)
                    org_frags.append((clean, fsmi, fik))
        org_frags.sort(key=lambda x: (x[2], x[1]))
        if len(org_frags) >= 2:
            distinct_org_conns = {x[2].split("-")[0] for x in org_frags}
            if len(distinct_org_conns) == 1:
                return FragmentClassification(
                    kind="STEREOISOMER_MIXTURE",
                    api_fragment_count=len(org_frags),
                    counterion_fragment_count=0,
                    api_smiles_list=[x[1] for x in org_frags],
                    api_inchikeys=[x[2] for x in org_frags],
                    parent_canonical_smiles=None,
                    parent_inchikey=None,
                    enhanced_stereo_groups=enh_groups,
                )
            return FragmentClassification(
                kind="MULTI_API_MIXTURE",
                api_fragment_count=len(org_frags),
                counterion_fragment_count=0,
                api_smiles_list=[x[1] for x in org_frags],
                api_inchikeys=[x[2] for x in org_frags],
                parent_canonical_smiles=None,
                parent_inchikey=None,
                enhanced_stereo_groups=enh_groups,
            )
        # Single organic counterion + inorganic salt, or purely inorganic salt -> deterministic tie-break by InChIKey
        ranked = [(_neutralize_and_canon(m), m) for m in frags]
        (_, psmi, pik), _ = max(
            ranked,
            key=lambda item: (item[1].GetNumHeavyAtoms(), round(Descriptors.MolWt(item[1]), 4), item[0][2]),
        )
        return FragmentClassification(
            kind="SINGLE_COMPONENT",
            api_fragment_count=0,
            counterion_fragment_count=len(counter_smis),
            counterion_smiles_list=counter_smis,
            parent_canonical_smiles=psmi,
            parent_inchikey=pik,
            enhanced_stereo_groups=enh_groups,
        )

    if len(api_frags) == 1:
        _, psmi, pik = api_frags[0]
        return FragmentClassification(
            kind="SINGLE_API_SALT_OR_SOLVATE",
            api_fragment_count=1,
            counterion_fragment_count=len(counter_smis),
            api_smiles_list=[psmi],
            api_inchikeys=[pik],
            counterion_smiles_list=counter_smis,
            parent_canonical_smiles=psmi,
            parent_inchikey=pik,
            enhanced_stereo_groups=enh_groups,
        )

    # >= 2 distinct organic stereochemical species: distinguish same-scaffold enantiomer/stereoisomer
    # mixture (e.g. R.S / S.R racemate) from distinct multi-API mixtures (e.g. Acrisorcin)!
    distinct_conns = {x[2].split("-")[0] for x in api_frags}
    if len(distinct_conns) == 1:
        return FragmentClassification(
            kind="STEREOISOMER_MIXTURE",
            api_fragment_count=len(api_frags),
            counterion_fragment_count=len(counter_smis),
            api_smiles_list=[x[1] for x in api_frags],
            api_inchikeys=[x[2] for x in api_frags],
            counterion_smiles_list=counter_smis,
            parent_canonical_smiles=None,
            parent_inchikey=None,
            enhanced_stereo_groups=enh_groups,
        )

    # >= 2 distinct organic APIs (e.g. Acrisorcin = 4-hexylresorcinol + 9-aminoacridine) -> QUARANTINE
    return FragmentClassification(
        kind="MULTI_API_MIXTURE",
        api_fragment_count=len(api_frags),
        counterion_fragment_count=len(counter_smis),
        api_smiles_list=[x[1] for x in api_frags],
        api_inchikeys=[x[2] for x in api_frags],
        counterion_smiles_list=counter_smis,
        parent_canonical_smiles=None,
        parent_inchikey=None,
        enhanced_stereo_groups=enh_groups,
    )


def standardize_single_api_parent(smiles: str) -> tuple[Chem.Mol, str, str, FragmentClassification]:
    """Standardize a single-API molecule (or single-API salt/solvate); raise on multi-API mixtures."""
    fc = classify_mixture_fragments(smiles)
    if fc.kind == "MULTI_API_MIXTURE" or not fc.parent_canonical_smiles or not fc.parent_inchikey:
        raise ValueError(
            f"Multi-API mixture quarantined ({fc.api_fragment_count} distinct APIs): {fc.api_smiles_list}"
        )
    mol = Chem.MolFromSmiles(fc.parent_canonical_smiles)
    assert mol is not None
    return mol, fc.parent_canonical_smiles, fc.parent_inchikey, fc


def evaluate_chemical_hygiene(smiles: str, *, min_carbons: int = 6) -> HygieneReport:
    """Evaluate nuclide safety, organic med-chem elements, surfactant/halogen exclusion, and mixture status."""
    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        return HygieneReport(passed=False, reasons=["invalid_smiles"])

    reasons: list[str] = []
    stable_iso: list[str] = []
    radio_iso: list[str] = []

    # 1. Nuclide check across ALL atoms in raw SMILES before fragment stripping
    for atom in raw.GetAtoms():
        iso = atom.GetIsotope()
        if iso == 0:
            continue
        z = atom.GetAtomicNum()
        lbl = f"{iso}{atom.GetSymbol()}"
        if iso in ALLOWED_STABLE_ISOTOPES.get(z, frozenset()):
            stable_iso.append(lbl)
        else:
            radio_iso.append(lbl)
    if radio_iso:
        reasons.append(f"radioactive_or_disallowed_nuclide:{','.join(sorted(set(radio_iso)))}")

    # 2. Fragment & multi-API / stereoisomer mixture classification
    fc = classify_mixture_fragments(smiles)
    if fc.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
        tag = (
            f"multi_api_mixture_quarantined:{fc.api_fragment_count}_apis"
            if fc.kind == "MULTI_API_MIXTURE"
            else f"stereoisomer_mixture:{fc.api_fragment_count}_stereoisomers"
        )
        reasons.append(tag)
        return HygieneReport(
            passed=False,
            reasons=reasons,
            stable_isotopes_present=sorted(set(stable_iso)),
            radioactive_isotopes_present=sorted(set(radio_iso)),
            fragment_kind=fc.kind,
        )

    parent = Chem.MolFromSmiles(fc.parent_canonical_smiles or "")
    if parent is None:
        reasons.append("parent_parse_failed")
        return HygieneReport(passed=False, reasons=reasons, fragment_kind=fc.kind)

    # 3. Element check on parent fragment (and check raw non-counterion elements)
    bad_els = sorted(
        {a.GetSymbol() for a in parent.GetAtoms() if a.GetAtomicNum() not in ALLOWED_ORGANIC_ATOMIC_NUMS}
    )
    if bad_els:
        reasons.append(f"disallowed_elements:{','.join(bad_els)}")

    # 4. Elemental dihalogens (II, BrBr, ClCl, FF)
    if (
        parent.GetNumHeavyAtoms() == 2
        and _ELEMENTAL_DIHALOGEN_SMARTS is not None
        and parent.HasSubstructMatch(_ELEMENTAL_DIHALOGEN_SMARTS)
    ):
        reasons.append("elemental_halogen")

    # 5. Minimum carbon count
    n_carbons = sum(1 for a in parent.GetAtoms() if a.GetAtomicNum() == 6)
    if n_carbons < min_carbons:
        reasons.append(f"too_few_carbons:{n_carbons}<{min_carbons}")

    # 6. Linear >= C10 alkyl sulfate/sulfonate surfactants (e.g., Sodium Lauryl Sulfate)
    if (
        _LINEAR_C10_ALKYL_SMARTS is not None
        and _SULFATE_OR_SULFONATE_SMARTS is not None
        and parent.HasSubstructMatch(_LINEAR_C10_ALKYL_SMARTS)
        and parent.HasSubstructMatch(_SULFATE_OR_SULFONATE_SMARTS)
    ):
        reasons.append("linear_alkyl_sulfate_or_sulfonate_surfactant")

    return HygieneReport(
        passed=len(reasons) == 0,
        reasons=reasons,
        stable_isotopes_present=sorted(set(stable_iso)),
        radioactive_isotopes_present=sorted(set(radio_iso)),
        carbon_count=n_carbons,
        fragment_kind=fc.kind,
        parent_canonical_smiles=fc.parent_canonical_smiles,
        parent_inchikey=fc.parent_inchikey,
    )
