"""Shared chemical identifier validation and reference-structure reconciliation.

Provides a single source of truth for strict InChIKey / ChEMBL ID validation,
SMILES parsing with RDKit InChIKey generation, and reconciling deposited
InChIKeys against raw SMILES strings across provenance, leakage, benchmark
planning, and identity resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rdkit import Chem, rdBase

from litmus_bio.chem.hygiene import standardize_single_api_parent

INCHIKEY_STRICT_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
CHEMBL_ID_STRICT_RE = re.compile(r"^CHEMBL[0-9]+$")


def is_valid_inchikey(value: Any) -> bool:
    """Return True iff *value* is a strict 27-character standard InChIKey string."""
    return isinstance(value, str) and bool(INCHIKEY_STRICT_RE.fullmatch(value.strip().upper()))


def normalize_valid_inchikey(value: Any) -> tuple[str | None, bool]:
    """Return ``(normalized_key_or_none, was_malformed)`` for a deposited InChIKey."""
    if value is None:
        return None, False
    if not isinstance(value, str):
        return None, True
    cleaned = value.strip().upper()
    if not cleaned:
        return None, False
    if INCHIKEY_STRICT_RE.fullmatch(cleaned):
        return cleaned, False
    return None, True


def is_valid_chembl_id(value: Any) -> bool:
    """Return True iff *value* is a canonical numeric ChEMBL accession (``CHEMBL<digits>``)."""
    return isinstance(value, str) and bool(CHEMBL_ID_STRICT_RE.fullmatch(value.strip().upper()))


def parse_smiles_with_inchikey(smiles: str) -> tuple[Chem.Mol | None, str | None]:
    """Parse *smiles* with RDKit and derive its standard InChIKey without stderr noise."""
    s_clean = smiles.strip() if isinstance(smiles, str) else ""
    if not s_clean:
        return None, None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(s_clean)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, None
        try:
            raw_ik = (Chem.MolToInchiKey(mol) or "").strip().upper()
        except (RuntimeError, ValueError):
            raw_ik = ""
    return mol, (raw_ik if INCHIKEY_STRICT_RE.fullmatch(raw_ik) else None)


@dataclass(frozen=True)
class ReconciledReference:
    """Result of reconciling a deposited InChIKey against a raw SMILES descriptor."""

    deposited_inchikey: str | None
    raw_smiles: str | None
    canonical_smiles: str | None
    derived_raw_inchikey: str | None
    parent_smiles: str | None
    parent_inchikey: str | None
    heavy_atoms: int | None
    non_absolute_stereo: bool
    disagreement_reason: str | None
    unresolved_reason: str | None


def reconcile_reference_structure(
    deposited_inchikey: Any,
    raw_smiles: Any,
    *,
    require_raw_match: bool = False,
) -> ReconciledReference:
    """Reconcile a deposited InChIKey and raw SMILES into one consistent record.

    When *require_raw_match* is True (e.g. validating a single PubChem compound
    record), the key derived from the raw returned SMILES must equal the
    deposited InChIKey before any salt/parent normalization.

    When *require_raw_match* is False (e.g. PDB/RCSB ligand inventories where
    salt forms may normalize to a parent), agreement holds if either the raw
    SMILES key or the standardized parent key equals the deposited InChIKey.
    Any mismatch sets both ``disagreement_reason`` and ``unresolved_reason``.
    """
    dep_ik, ik_malformed = normalize_valid_inchikey(deposited_inchikey)

    smi_clean: str | None = None
    smi_invalid = False
    if raw_smiles is not None:
        if not isinstance(raw_smiles, str):
            smi_invalid = True
        elif raw_smiles.strip():
            smi_clean = raw_smiles.strip()

    raw_mol: Chem.Mol | None = None
    canonical_smi: str | None = None
    derived_raw_ik: str | None = None
    parent_smi: str | None = None
    parent_ik: str | None = None
    heavy_atoms: int | None = None
    non_abs = False

    if smi_clean is not None:
        raw_mol, derived_raw_ik = parse_smiles_with_inchikey(smi_clean)
        if raw_mol is None:
            smi_invalid = True
        else:
            canonical_smi = Chem.MolToSmiles(raw_mol, canonical=True)
            heavy_atoms = int(raw_mol.GetNumHeavyAtoms())
            try:
                std_mol, std_psmi, std_pik, std_non_abs = standardize_single_api_parent(smi_clean)
                non_abs = bool(std_non_abs)
                pik_up = (std_pik or "").strip().upper()
                if INCHIKEY_STRICT_RE.fullmatch(pik_up):
                    parent_ik = pik_up
                    parent_smi = std_psmi or Chem.MolToSmiles(std_mol, canonical=True)
                    heavy_atoms = int(std_mol.GetNumHeavyAtoms())
            except ValueError:
                if derived_raw_ik is not None:
                    parent_ik = derived_raw_ik
                    parent_smi = canonical_smi
            if derived_raw_ik is None and parent_ik is None and dep_ik is None:
                smi_invalid = True

    disagreement: str | None = None
    if dep_ik is not None and derived_raw_ik is not None:
        if require_raw_match:
            if derived_raw_ik != dep_ik:
                disagreement = "raw_smiles_vs_deposited_inchikey_mismatch"
        elif derived_raw_ik != dep_ik and parent_ik != dep_ik:
            dep_conn, dep_stereo = dep_ik.split("-")[0], dep_ik.split("-")[1]
            raw_conn, raw_stereo = derived_raw_ik.split("-")[0], derived_raw_ik.split("-")[1]
            if dep_conn == raw_conn:
                if raw_stereo == "UHFFFAOYSA" and dep_stereo != "UHFFFAOYSA":
                    disagreement = "flat_smiles_with_stereo_inchikey"
                else:
                    disagreement = "stereo_inchikey_mismatch"
            else:
                disagreement = "deposited_inchikey_vs_smiles_mismatch"

    unresolved: str | None = disagreement
    if unresolved is None:
        if smi_invalid:
            unresolved = "invalid_smiles"
        elif ik_malformed:
            unresolved = "malformed_inchikey"
        elif dep_ik is None and parent_ik is None and derived_raw_ik is None:
            unresolved = "missing_smiles"

    return ReconciledReference(
        deposited_inchikey=dep_ik,
        raw_smiles=smi_clean,
        canonical_smiles=canonical_smi,
        derived_raw_inchikey=derived_raw_ik,
        parent_smiles=parent_smi,
        parent_inchikey=parent_ik,
        heavy_atoms=heavy_atoms,
        non_absolute_stereo=non_abs,
        disagreement_reason=disagreement,
        unresolved_reason=unresolved,
    )
