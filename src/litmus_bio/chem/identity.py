"""Chemical Identity Graph: resolution, synonym-mismatch detection, and strict relationship tiers."""

from __future__ import annotations

import numbers
import re
import time
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, ValidationError
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import (
    HygieneReport,
    classify_mixture_fragments,
    evaluate_chemical_hygiene,
    standardize_single_api_parent,
)
from litmus_bio.chem.reactivity import ReactivityProfile, profile_chemical_reactivity
from litmus_bio.chem.reconcile import parse_smiles_with_inchikey, reconcile_reference_structure
from litmus_bio.config import (
    CHEMBL_BASE,
    CHEMBL_MOL_CACHE_NAMESPACE,
    PUBCHEM_BASE,
    PUBCHEM_PROP_CID_CACHE_NAMESPACE,
    PUBCHEM_PROP_IK_CACHE_NAMESPACE,
    PUBCHEM_PROP_NAME_CACHE_NAMESPACE,
    USER_AGENT,
    http_get_json_resilient,
    is_pubchem_not_found_fault,
)

RelationshipTier = Literal[
    "EXACT_STEREO",
    "SINGLE_API_SALT_OR_SOLVATE",
    "STEREOISOMER_OR_RACEMATE",
    "TESTED_ANALOG_NEIGHBOR",
    "QUARANTINED_MULTI_API_MIXTURE",
    "UNRESOLVED_STRUCTURE",
    "UNRELATED",
]

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Known high-profile development-code synonym collision pairs to explicitly cross-check
_KNOWN_COLLISION_SYNONYMS: dict[str, dict[str, Any]] = {
    "DNL788": {"canonical_inn": "oditrasertib", "expected_cid": 135382587, "confused_with": "DNL758 (eclitasertib, CID 130298939)"},
    "SAR443820": {"canonical_inn": "oditrasertib", "expected_cid": 135382587, "confused_with": "DNL758 (eclitasertib, CID 130298939)"},
    "ODITRASERTIB": {"canonical_inn": "oditrasertib", "expected_cid": 135382587, "confused_with": "DNL758 (eclitasertib, CID 130298939)"},
    "DNL758": {"canonical_inn": "eclitasertib", "expected_cid": 130298939, "confused_with": "DNL788 (oditrasertib, CID 135382587)"},
    "ECLITASERTIB": {"canonical_inn": "eclitasertib", "expected_cid": 130298939, "confused_with": "DNL788 (oditrasertib, CID 135382587)"},
}


class SynonymMismatchWarning(BaseModel):
    code: str
    supplied_name: str
    expected_cid: int | None = None
    resolved_cid: int | None = None
    resolved_inchikey: str | None = None
    message: str


class RelatedSubstance(BaseModel):
    cid: int
    smiles: str
    inchikey: str | None = None
    title: str | None = None
    relationship: RelationshipTier
    tanimoto: float | None = None
    quarantine_reason: str | None = None


class ChemicalIdentity(BaseModel):
    query: str
    query_type: Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"]
    parsed_query_type: Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"] = "name"
    display_name: str
    authoritative_name: str | None = None
    raw_smiles: str
    parent_canonical_smiles: str
    parent_inchikey: str
    inchikey_connectivity: str
    inchikey_stereo_layer: str
    pubchem_cid: int | None = None
    chembl_id: str | None = None
    parent_chembl_ids: list[str] = Field(default_factory=list)
    related_chembl_ids: list[str] = Field(default_factory=list)
    chembl_hierarchy_unverified: bool = False
    synonyms: list[str] = Field(default_factory=list)
    hygiene: HygieneReport
    reactivity: ReactivityProfile | None = None
    synonym_warnings: list[SynonymMismatchWarning] = Field(default_factory=list)
    related_substances: list[RelatedSubstance] = Field(default_factory=list)
    quarantined_mixtures: list[RelatedSubstance] = Field(default_factory=list)
    candidate_related_cids: int = 0
    omitted_related_cids: int = 0
    failed_lookups: list[str] = Field(default_factory=list)


def compute_morgan_tanimoto(smiles_a: str, smiles_b: str) -> float:
    """Compute Morgan r=2 (2048-bit) Tanimoto similarity between two SMILES."""
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return 0.0
    fp_a = _MORGAN_GEN.GetFingerprint(mol_a)
    fp_b = _MORGAN_GEN.GetFingerprint(mol_b)
    return round(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)), 4)


def classify_relationship(
    query_parent_smiles: str,
    query_parent_inchikey: str,
    candidate_raw_smiles: str,
    *,
    analog_tanimoto_threshold: float = 0.70,
) -> tuple[RelationshipTier, float | None, str | None]:
    """Classify candidate SMILES strictly relative to a query single-API parent.

    Returns (RelationshipTier, tanimoto_if_computed, quarantine_reason_if_any).
    """
    fc = classify_mixture_fragments(candidate_raw_smiles)
    if fc.kind == "MULTI_API_MIXTURE":
        return (
            "QUARANTINED_MULTI_API_MIXTURE",
            None,
            f"Contains {fc.api_fragment_count} distinct organic APIs ({', '.join(fc.api_smiles_list[:3])}); excluded from single-API provenance.",
        )

    if fc.kind == "STEREOISOMER_MIXTURE":
        shared_conn = fc.api_inchikeys[0].split("-")[0] if fc.api_inchikeys else ""
        if shared_conn and shared_conn == query_parent_inchikey.split("-")[0]:
            return (
                "STEREOISOMER_OR_RACEMATE",
                1.0,
                f"Multi-component stereoisomer/racemate mixture ({fc.api_fragment_count} distinct stereoisomers); cannot match single stereoisomer as EXACT_STEREO.",
            )
        if fc.api_smiles_list:
            sim = compute_morgan_tanimoto(query_parent_smiles, fc.api_smiles_list[0])
            if sim >= analog_tanimoto_threshold:
                return "TESTED_ANALOG_NEIGHBOR", sim, None
            return "UNRELATED", sim, None
        return "UNRELATED", None, None

    if not fc.parent_inchikey or not fc.parent_canonical_smiles:
        return "UNRELATED", None, None

    q_parts = query_parent_inchikey.split("-")
    c_parts = fc.parent_inchikey.split("-")

    # CXSMILES enhanced stereo groups (STEREO_AND / STEREO_OR) represent racemic or relative/unknown stereo
    # and can NEVER classify as EXACT_STEREO or SINGLE_API_SALT_OR_SOLVATE against a single stereoisomer!
    if fc.enhanced_stereo_groups and q_parts[0] == c_parts[0]:
        return (
            "STEREOISOMER_OR_RACEMATE",
            1.0,
            f"Candidate contains non-absolute CXSMILES enhanced stereo group(s): {', '.join(fc.enhanced_stereo_groups)}.",
        )

    # Exact full InChIKey match (including stereochemistry layer)
    if query_parent_inchikey == fc.parent_inchikey:
        if fc.kind == "SINGLE_API_SALT_OR_SOLVATE":
            return "SINGLE_API_SALT_OR_SOLVATE", 1.0, None
        return "EXACT_STEREO", 1.0, None

    # Same connectivity layer (first 14 chars), different stereochemistry or protonation layer
    if q_parts[0] == c_parts[0]:
        if len(q_parts) > 1 and len(c_parts) > 1 and q_parts[1] != c_parts[1]:
            return "STEREOISOMER_OR_RACEMATE", 1.0, None
        if fc.kind == "SINGLE_API_SALT_OR_SOLVATE":
            return "SINGLE_API_SALT_OR_SOLVATE", 1.0, None
        return "EXACT_STEREO", 1.0, None

    # Different connectivity: check Morgan r=2 Tanimoto analog neighborhood
    sim = compute_morgan_tanimoto(query_parent_smiles, fc.parent_canonical_smiles)
    if sim >= analog_tanimoto_threshold:
        return "TESTED_ANALOG_NEIGHBOR", sim, None
    return "UNRELATED", sim, None


def _parse_typed_query(query: str) -> tuple[Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"], str]:
    """Support explicit typed prefixes (`smiles:`, `name:`, `cid:`, `chembl:`, `inchikey:`) or heuristic detection."""
    q = query.strip()
    m = re.match(r"^(smiles|name|cid|pubchem_cid|chembl|chembl_id|inchikey)\s*:\s*(.+)$", q, re.IGNORECASE)
    if m:
        prefix = m.group(1).lower()
        val = m.group(2).strip()
        mapping: dict[str, Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"]] = {
            "smiles": "smiles",
            "name": "name",
            "cid": "pubchem_cid",
            "pubchem_cid": "pubchem_cid",
            "chembl": "chembl_id",
            "chembl_id": "chembl_id",
            "inchikey": "inchikey",
        }
        return mapping[prefix], val
    return _detect_query_type(q), q


def _detect_query_type(query: str) -> Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"]:
    q = query.strip()
    if re.fullmatch(r"CHEMBL\d+", q, re.IGNORECASE):
        return "chembl_id"
    if re.fullmatch(r"(?:CID[:\s]*)?\d+", q, re.IGNORECASE):
        return "pubchem_cid"
    if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", q):
        return "inchikey"
    # SMILES heuristic: valid RDKit parse AND contains typical SMILES syntax or ring digits
    has_smiles_syntax = any(ch in q for ch in ("=", "#", "(", ")", "[", "]", "@", "/", "\\")) or (
        " " not in q and any(ch.isdigit() for ch in q)
    )
    if has_smiles_syntax and Chem.MolFromSmiles(q) is not None:
        return "smiles"
    return "name"


def check_synonym_mismatch(
    *,
    supplied_name: str | None,
    resolved_cid: int | None,
    resolved_inchikey: str | None,
    synonyms: list[str],
    client: httpx.Client | None = None,
    supplied_smiles: str | None = None,
    failed_lookups: list[str] | None = None,
) -> list[SynonymMismatchWarning]:
    """Flag name-vs-structure collisions (e.g., DNL788 vs DNL758, or Aspirin SMILES + 'atorvastatin')."""
    warnings: list[SynonymMismatchWarning] = []
    if not supplied_name:
        return warnings

    norm = re.sub(r"[\s\-_]+", "", supplied_name).upper()
    if norm in _KNOWN_COLLISION_SYNONYMS:
        info = _KNOWN_COLLISION_SYNONYMS[norm]
        expected_cid = int(info["expected_cid"])
        if resolved_cid is not None and resolved_cid != expected_cid:
            warnings.append(
                SynonymMismatchWarning(
                    code="KNOWN_SYNONYM_COLLISION",
                    supplied_name=supplied_name,
                    expected_cid=expected_cid,
                    resolved_cid=resolved_cid,
                    resolved_inchikey=resolved_inchikey,
                    message=(
                        f"Name/structure mismatch: '{supplied_name}' maps to {info['canonical_inn']} "
                        f"(expected CID {expected_cid}), NOT CID {resolved_cid}. "
                        f"Frequently confused with {info['confused_with']}."
                    ),
                )
            )

    # Detect when both a name AND explicit structure/ID were supplied, and PubChem/ChEMBL name lookup disagrees!
    if supplied_smiles and client is not None and resolved_inchikey:
        encoded_name = quote(supplied_name.strip(), safe="")
        # PubChem property/InChIKey/JSON automatically returns both CID and InChIKey (CID is not a valid property token!)
        r = http_get_json_resilient(
            client, f"{PUBCHEM_BASE}/compound/name/{encoded_name}/property/InChIKey/JSON", retries=2
        )
        name_ik: str | None = None
        name_cid: int | None = None
        if r.ok and isinstance(r.data, dict):
            pt = r.data.get("PropertyTable")
            props = pt.get("Properties") if isinstance(pt, dict) else None
            if isinstance(props, list) and props and isinstance(props[0], dict):
                raw_ik = props[0].get("InChIKey")
                name_ik = raw_ik.strip() if isinstance(raw_ik, str) and raw_ik.strip() else None
                name_cid = _parse_positive_int_id(props[0].get("CID"))
        else:
            # Fallback to ChEMBL molecule search before giving up; record error if PubChem failed with non-404
            ch_r = http_get_json_resilient(
                client, f"{CHEMBL_BASE}/molecule/search.json", params={"q": supplied_name.strip(), "limit": 3}, retries=2
            )
            if ch_r.ok and isinstance(ch_r.data, dict):
                mols = ch_r.data.get("molecules")
                if isinstance(mols, list) and mols and isinstance(mols[0], dict):
                    structs = mols[0].get("molecule_structures")
                    raw_ik = structs.get("standard_inchi_key") if isinstance(structs, dict) else None
                    name_ik = raw_ik.strip() if isinstance(raw_ik, str) and raw_ik.strip() else None
            elif failed_lookups is not None:
                failed_lookups.append(f"SynonymCheck:{supplied_name}:{r.error or 'failed'}")

        if name_ik:
            name_parts = name_ik.split("-")
            res_parts = resolved_inchikey.split("-")
            if name_parts[0] != res_parts[0]:
                warnings.append(
                    SynonymMismatchWarning(
                        code="NAME_VS_SMILES_DISAGREEMENT",
                        supplied_name=supplied_name,
                        expected_cid=name_cid,
                        resolved_cid=resolved_cid,
                        resolved_inchikey=resolved_inchikey,
                        message=(
                            f"Supplied name '{supplied_name}' resolves to CID {name_cid} "
                            f"({name_ik}), which has a different molecular scaffold than supplied SMILES "
                            f"({resolved_inchikey})."
                        ),
                    )
                )
            elif (
                len(name_parts) > 1
                and len(res_parts) > 1
                and name_parts[1] != res_parts[1]
                and name_parts[1] != "UHFFFAOYSA"
            ):
                warnings.append(
                    SynonymMismatchWarning(
                        code="STEREO_NAME_VS_SMILES_DISAGREEMENT",
                        supplied_name=supplied_name,
                        expected_cid=name_cid,
                        resolved_cid=resolved_cid,
                        resolved_inchikey=resolved_inchikey,
                        message=(
                            f"Stereospecific name/structure collision: supplied name '{supplied_name}' "
                            f"resolves to CID {name_cid} ({name_ik}), which specifies a different "
                            f"stereoisomer than supplied SMILES ({resolved_inchikey})."
                        ),
                    )
                )

    # Flag if synonym list mixes mutually exclusive known INN codes
    syn_upper = {re.sub(r"[\s\-_]+", "", s).upper() for s in synonyms}
    if ("DNL788" in syn_upper or "ODITRASERTIB" in syn_upper) and (
        "DNL758" in syn_upper or "ECLITASERTIB" in syn_upper
    ):
        warnings.append(
            SynonymMismatchWarning(
                code="CONTAMINATED_SYNONYM_CLUSTER",
                supplied_name=supplied_name,
                resolved_cid=resolved_cid,
                resolved_inchikey=resolved_inchikey,
                message="Upstream synonym cluster mixes DNL788 (Oditrasertib) and DNL758 (Eclitasertib).",
            )
        )
    return warnings


class UnresolvedIdentityError(ValueError):
    """No structure was recovered, so chemical hygiene could not be evaluated."""


class AmbiguousIdentityError(ValueError):
    """Raised when a bare untyped token parses as both SMILES and a different named compound."""


def _recover_missing_hierarchy(
    client: httpx.Client, molecule: dict[str, Any], mid: str, smiles: str, tier: RelationshipTier
) -> dict[str, Any]:
    """Fill only an omitted hierarchy from a matching ChEMBL detail record."""
    if not re.fullmatch(r"CHEMBL[0-9]+", mid):
        return molecule
    detail = http_get_json_resilient(client, f"{CHEMBL_BASE}/molecule/{mid}.json", retries=1)
    row = detail.data if detail.ok and isinstance(detail.data, dict) else {}
    structures = row.get("molecule_structures")
    if (
        row.get("molecule_chembl_id") != mid
        or not isinstance(structures, dict)
        or structures.get("canonical_smiles") != smiles
        or "molecule_hierarchy" not in row
    ):
        return molecule
    hierarchy = row["molecule_hierarchy"]
    if hierarchy is None and tier == "EXACT_STEREO":
        return {**molecule, "molecule_hierarchy": None}
    if (
        isinstance(hierarchy, dict)
        and hierarchy.get("molecule_chembl_id", mid) == mid
        and re.fullmatch(r"CHEMBL[0-9]+", str(hierarchy.get("parent_chembl_id")))
    ):
        return {**molecule, "molecule_hierarchy": hierarchy}
    return molecule


_INCHIKEY_STRICT_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_CHEMBL_ID_STRICT_RE = re.compile(r"^CHEMBL[0-9]+$")


def _parse_positive_int_id(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    dtype = getattr(raw, "dtype", None)
    if getattr(dtype, "kind", None) == "b":
        return None
    if isinstance(raw, numbers.Integral):
        val = int(raw)
        return val if val > 0 else None
    if isinstance(raw, str):
        s = raw.strip()
        if s and s.isascii() and s.isdigit():
            val = int(s)
            return val if val > 0 else None
    return None


def _parse_nonneg_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    dtype = getattr(raw, "dtype", None)
    if getattr(dtype, "kind", None) == "b":
        return None
    if isinstance(raw, numbers.Integral):
        val = int(raw)
        return val if val >= 0 else None
    return None


def _validate_rdkit_smiles(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or Chem.MolFromSmiles(s) is None:
        return None
    return s


def _validate_chembl_mol_payload(payload: Any, expected_mid: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    raw_mid = payload.get("molecule_chembl_id")
    if not isinstance(raw_mid, str) or raw_mid.strip().upper() != expected_mid.upper():
        return None
    structs = payload.get("molecule_structures")
    if not isinstance(structs, dict) or _validate_rdkit_smiles(structs.get("canonical_smiles")) is None:
        return None
    if "molecule_hierarchy" in payload:
        hier = payload["molecule_hierarchy"]
        if hier is not None:
            if not isinstance(hier, dict):
                return None
            raw_par = hier.get("parent_chembl_id")
            if not isinstance(raw_par, str) or not _CHEMBL_ID_STRICT_RE.fullmatch(raw_par.strip().upper()):
                return None
            if "molecule_chembl_id" in hier and hier["molecule_chembl_id"] is not None:
                hier_mid = hier["molecule_chembl_id"]
                if not isinstance(hier_mid, str) or hier_mid.strip().upper() != expected_mid.upper():
                    return None
    if payload.get("pref_name") is not None and not isinstance(payload.get("pref_name"), str):
        return None
    syns = payload.get("molecule_synonyms")
    if syns is not None and (not isinstance(syns, list) or not all(isinstance(s, dict) for s in syns)):
        return None
    return payload


def _validate_pubchem_prop_row(
    row: Any,
    *,
    expected_cid: int | None = None,
    expected_inchikey: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    cid_int = _parse_positive_int_id(row.get("CID"))
    if cid_int is None or (expected_cid is not None and cid_int != expected_cid):
        return None
    smi: str | None = None
    for smi_key in ("SMILES", "CanonicalSMILES", "IsomericSMILES", "ConnectivitySMILES"):
        if smi_key in row and row[smi_key] is not None:
            raw_val = row[smi_key]
            if not isinstance(raw_val, str):
                return None
            if not raw_val.strip():
                continue
            smi = _validate_rdkit_smiles(raw_val)
            if smi is None:
                return None
            break
    if smi is None:
        return None
    raw_ik = row.get("InChIKey")
    norm_ik: str | None = None
    if raw_ik is not None:
        if not isinstance(raw_ik, str):
            return None
        cand_ik = raw_ik.strip().upper()
        if cand_ik:
            if not _INCHIKEY_STRICT_RE.fullmatch(cand_ik):
                return None
            norm_ik = cand_ik
    if expected_inchikey is not None and norm_ik != expected_inchikey.upper():
        return None
    if norm_ik is not None:
        rec = reconcile_reference_structure(norm_ik, smi, require_raw_match=True)
        if rec.disagreement_reason is not None:
            return None
    raw_title = row.get("Title")
    if raw_title is not None and not isinstance(raw_title, str):
        return None
    out: dict[str, Any] = {"CID": cid_int, "SMILES": smi}
    if norm_ik is not None:
        out["InChIKey"] = norm_ik
    if raw_title is not None:
        out["Title"] = raw_title
    return out


def _extract_pubchem_prop_row(
    res_data: Any,
    *,
    expected_cid: int | None = None,
    expected_inchikey: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(res_data, dict):
        return None
    pt = res_data.get("PropertyTable")
    if not isinstance(pt, dict):
        return None
    props = pt.get("Properties")
    if not isinstance(props, list) or not props:
        return None
    return _validate_pubchem_prop_row(
        props[0],
        expected_cid=expected_cid,
        expected_inchikey=expected_inchikey,
    )


def _is_valid_cached_chembl_hier(cached: Any) -> bool:
    if not isinstance(cached, dict):
        return False
    prim = cached.get("primary_chembl_id")
    if prim is not None and (
        not isinstance(prim, str) or not _CHEMBL_ID_STRICT_RE.fullmatch(prim.strip().upper())
    ):
        return False
    pref = cached.get("pref_name")
    if pref is not None and not isinstance(pref, str):
        return False
    for key in ("related_chembl_ids", "parent_chembl_ids"):
        vals = cached.get(key)
        if not isinstance(vals, list) or not all(
            isinstance(v, str) and bool(_CHEMBL_ID_STRICT_RE.fullmatch(v.strip().upper()))
            for v in vals
        ):
            return False
    return True


def _parse_cached_pubchem_related(
    cached: Any,
) -> tuple[list[RelatedSubstance], list[RelatedSubstance], int, int] | None:
    if not isinstance(cached, dict):
        return None
    raw_rel = cached.get("related")
    raw_quar = cached.get("quarantined")
    if not isinstance(raw_rel, list) or not isinstance(raw_quar, list):
        return None
    cand_cnt = _parse_nonneg_int(cached.get("candidate_related_cids"))
    omit_cnt = _parse_nonneg_int(cached.get("omitted_related_cids"))
    if cand_cnt is None or omit_cnt is None:
        return None

    rel_objs: list[RelatedSubstance] = []
    quar_objs: list[RelatedSubstance] = []
    for raw_list, target_list in ((raw_rel, rel_objs), (raw_quar, quar_objs)):
        for item in raw_list:
            if not isinstance(item, dict):
                return None
            if _parse_positive_int_id(item.get("cid")) is None:
                return None
            if _validate_rdkit_smiles(item.get("smiles")) is None:
                return None
            if item.get("inchikey") is not None:
                rec = reconcile_reference_structure(item["inchikey"], item["smiles"], require_raw_match=True)
                if rec.unresolved_reason or rec.derived_raw_inchikey != rec.deposited_inchikey:
                    return None
            try:
                target_list.append(RelatedSubstance(**item))
            except (ValidationError, TypeError, ValueError):
                return None
    return rel_objs, quar_objs, cand_cnt, omit_cnt


def _has_explicit_query_prefix(query: str) -> bool:
    return bool(
        re.match(
            r"^(smiles|name|cid|pubchem_cid|chembl|chembl_id|inchikey)\s*:\s*.+$",
            query.strip(),
            re.IGNORECASE,
        )
    )


def _check_bare_ambiguous_smiles_name(
    raw_query: str,
    name_raw_smiles: str,
    *,
    name_display: str | None,
    name_cid: int | None,
    name_chembl_id: str | None,
) -> None:
    """Fail closed when a bare untyped token parses as both a valid SMILES and a different named compound."""
    q_clean = raw_query.strip()
    if not q_clean or " " in q_clean:
        return
    smi_mol = Chem.MolFromSmiles(q_clean)
    if smi_mol is None or smi_mol.GetNumHeavyAtoms() < 1:
        return
    try:
        _, smi_parent_smi, smi_parent_ik, _ = standardize_single_api_parent(q_clean)
    except ValueError:
        return
    name_is_multi_or_unstd = False
    try:
        _, _name_parent_smi, name_parent_ik, _ = standardize_single_api_parent(name_raw_smiles)
    except ValueError:
        name_is_multi_or_unstd = True
        _, name_parent_ik = parse_smiles_with_inchikey(name_raw_smiles)
    if smi_parent_ik and ((name_parent_ik and smi_parent_ik != name_parent_ik) or name_is_multi_or_unstd):
        name_ref = name_display or q_clean
        if name_cid is not None:
            name_ref = f"{name_ref} (CID {name_cid})"
        elif name_chembl_id is not None:
            name_ref = f"{name_ref} ({name_chembl_id})"
        name_ik_label = name_parent_ik or "multi-component/non-single-API"
        raise AmbiguousIdentityError(
            f"Ambiguous bare chemical identifier {q_clean!r}: "
            f"as SMILES it resolves to {smi_parent_smi} ({smi_parent_ik}), "
            f"while as a name it resolves to {name_ref} ({name_ik_label}). "
            f"Disambiguate by passing 'smiles:{q_clean}' or 'name:{q_clean}'."
        )


def _resolve_initial_structure_by_type(
    query: str,
    q: str,
    qtype: str,
    *,
    had_explicit_prefix: bool,
    supplied_name: str | None,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed_lookups: list[str],
) -> dict[str, Any]:
    """Resolve initial raw SMILES and query-level metadata by parsed query type."""
    raw_smiles: str | None = None
    pubchem_cid: int | None = None
    submitted_cid: int | None = None
    chembl_id: str | None = None
    submitted_chembl_id: str | None = None
    submitted_parent_chembl_id: str | None = None
    submitted_has_hierarchy = False
    authoritative_name: str | None = None
    display_name = supplied_name or q
    synonyms: list[str] = []

    if qtype == "smiles":
        raw_smiles = q
    elif qtype == "chembl_id":
        cid_upper = q.upper()
        chembl_id = submitted_chembl_id = cid_upper
        cached = _validate_chembl_mol_payload(local_cache.get_json(CHEMBL_MOL_CACHE_NAMESPACE, cid_upper), cid_upper)
        if cached is None:
            res = http_get_json_resilient(sess, f"{CHEMBL_BASE}/molecule/{cid_upper}.json")
            if res.ok:
                validated = _validate_chembl_mol_payload(res.data, cid_upper)
                if validated is not None:
                    cached = validated
                    local_cache.set_json(CHEMBL_MOL_CACHE_NAMESPACE, cid_upper, cached)
                else:
                    failed_lookups.append(f"ChEMBL:{cid_upper}:malformed_or_mismatched_molecule_payload")
            else:
                failed_lookups.append(f"ChEMBL:{cid_upper}:{res.error or 'request_failed'}")
        if cached:
            raw_smiles = cached["molecule_structures"]["canonical_smiles"].strip()
            if "molecule_hierarchy" in cached:
                submitted_has_hierarchy = True
                hier = cached.get("molecule_hierarchy")
                if isinstance(hier, dict) and hier.get("parent_chembl_id"):
                    submitted_parent_chembl_id = str(hier["parent_chembl_id"]).strip().upper() or None
            if cached.get("pref_name"):
                authoritative_name = display_name = str(cached["pref_name"])
            for syn in cached.get("molecule_synonyms") or []:
                if syn.get("molecule_synonym"):
                    synonyms.append(str(syn["molecule_synonym"]))
    elif qtype == "pubchem_cid":
        num = _parse_positive_int_id(re.sub(r"\D+", "", q))
        if num is None:
            raise UnresolvedIdentityError(f"Invalid PubChem CID query {query!r}")
        pubchem_cid = submitted_cid = num
        cached = _validate_pubchem_prop_row(local_cache.get_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, str(num)), expected_cid=num)
        if cached is None:
            res = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/cid/{num}/property/SMILES,InChIKey,Title/JSON")
            if res.ok:
                validated = _extract_pubchem_prop_row(res.data, expected_cid=num)
                if validated is not None:
                    cached = validated
                    local_cache.set_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, str(num), cached)
                else:
                    failed_lookups.append(f"PubChem:CID:{num}:malformed_property_payload")
            else:
                failed_lookups.append(f"PubChem:CID:{num}:{res.error or 'request_failed'}")
        if cached:
            raw_smiles = cached["SMILES"]
            if cached.get("Title"):
                authoritative_name = display_name = str(cached["Title"])
    elif qtype == "inchikey":
        ik_key = q.strip().upper()
        cached = _validate_pubchem_prop_row(local_cache.get_json(PUBCHEM_PROP_IK_CACHE_NAMESPACE, ik_key), expected_inchikey=ik_key)
        if cached is None:
            res = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/inchikey/{ik_key}/property/SMILES,InChIKey,Title/JSON")
            if res.ok:
                validated = _extract_pubchem_prop_row(res.data, expected_inchikey=ik_key)
                if validated is not None:
                    cached = validated
                    local_cache.set_json(PUBCHEM_PROP_IK_CACHE_NAMESPACE, ik_key, cached)
                else:
                    failed_lookups.append(f"PubChem:InChIKey:{ik_key}:malformed_property_payload")
            else:
                failed_lookups.append(f"PubChem:InChIKey:{ik_key}:{res.error or 'request_failed'}")
        if cached:
            pubchem_cid = cached["CID"]
            raw_smiles = cached["SMILES"]
            if cached.get("Title"):
                authoritative_name = display_name = str(cached["Title"])
    else:
        cache_k = q.lower()
        cached = _validate_pubchem_prop_row(local_cache.get_json(PUBCHEM_PROP_NAME_CACHE_NAMESPACE, cache_k))
        if cached is None:
            res = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/name/{quote(q, safe='')}/property/SMILES,InChIKey,Title/JSON")
            if res.ok:
                validated = _extract_pubchem_prop_row(res.data)
                if validated is not None:
                    cached = validated
                    local_cache.set_json(PUBCHEM_PROP_NAME_CACHE_NAMESPACE, cache_k, cached)
                else:
                    failed_lookups.append(f"PubChem:name:{q}:malformed_property_payload")
            elif not is_pubchem_not_found_fault(res):
                failed_lookups.append(f"PubChem:name:{q}:{res.error or 'request_failed'}")
        if cached:
            pubchem_cid = cached["CID"]
            raw_smiles = cached["SMILES"]
            authoritative_name = str(cached.get("Title") or "") or None
            display_name = authoritative_name or q
        else:
            ch_res = http_get_json_resilient(sess, f"{CHEMBL_BASE}/molecule/search.json", params={"q": q, "limit": 3})
            ch_mols = ch_res.data.get("molecules") if (ch_res.ok and isinstance(ch_res.data, dict)) else None
            m0 = ch_mols[0] if (isinstance(ch_mols, list) and ch_mols and isinstance(ch_mols[0], dict)) else None
            m0_structs = m0.get("molecule_structures") if m0 is not None else None
            m0_smi = _validate_rdkit_smiles(m0_structs.get("canonical_smiles")) if isinstance(m0_structs, dict) else None
            if m0 is not None and m0_smi is not None:
                raw_m0_id = m0.get("molecule_chembl_id")
                chembl_id = str(raw_m0_id).strip().upper() if isinstance(raw_m0_id, str) and raw_m0_id.strip() else None
                raw_smiles = m0_smi
                authoritative_name = str(m0.get("pref_name") or "") or None
                display_name = authoritative_name or q
            else:
                failed_lookups.append(f"ChEMBL:search:{q}:{ch_res.error or 'malformed_or_empty_search'}")
        if raw_smiles and not had_explicit_prefix:
            _check_bare_ambiguous_smiles_name(
                q, raw_smiles, name_display=authoritative_name, name_cid=pubchem_cid, name_chembl_id=chembl_id
            )

    if not raw_smiles:
        raise UnresolvedIdentityError(f"Could not resolve structure for query {query!r} (failures: {failed_lookups})")
    return {
        "raw_smiles": raw_smiles,
        "pubchem_cid": pubchem_cid,
        "submitted_cid": submitted_cid,
        "chembl_id": chembl_id,
        "submitted_chembl_id": submitted_chembl_id,
        "submitted_parent_chembl_id": submitted_parent_chembl_id,
        "submitted_has_hierarchy": submitted_has_hierarchy,
        "authoritative_name": authoritative_name,
        "display_name": display_name,
        "synonyms": synonyms,
    }


def _cross_resolve_pubchem_parent_cid(
    pubchem_cid: int | None,
    parent_ik: str,
    *,
    sess: httpx.Client,
    failed_lookups: list[str],
) -> int | None:
    """Resolve parent PubChem CID from InChIKey or map a salt CID to its parent CID."""
    if pubchem_cid is None:
        r_ik = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/inchikey/{parent_ik}/cids/JSON")
        if r_ik.ok:
            id_list = r_ik.data.get("IdentifierList") if isinstance(r_ik.data, dict) else None
            cids = id_list.get("CID") if isinstance(id_list, dict) else None
            if not isinstance(cids, list):
                failed_lookups.append(f"PubChem:parent_ik:{parent_ik}:malformed_identifier_list")
            elif cids:
                parsed_cid = _parse_positive_int_id(cids[0])
                if parsed_cid is None:
                    failed_lookups.append(f"PubChem:parent_ik:{parent_ik}:malformed_cid")
                else:
                    return parsed_cid
        elif not is_pubchem_not_found_fault(r_ik):
            failed_lookups.append(f"PubChem:parent_ik:{parent_ik}:{r_ik.error or 'request_failed'}")
        return None

    r_par = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/cid/{pubchem_cid}/cids/JSON", params={"cids_type": "parent"})
    if r_par.ok:
        id_list = r_par.data.get("IdentifierList") if isinstance(r_par.data, dict) else None
        pcids = id_list.get("CID") if isinstance(id_list, dict) else None
        if not isinstance(pcids, list):
            failed_lookups.append(f"PubChem:parent_cid:{pubchem_cid}:malformed_identifier_list")
        elif pcids:
            parsed_pcid = _parse_positive_int_id(pcids[0])
            if parsed_pcid is None:
                failed_lookups.append(f"PubChem:parent_cid:{pubchem_cid}:malformed_parent_cid")
            else:
                return parsed_pcid
    elif not is_pubchem_not_found_fault(r_par):
        failed_lookups.append(f"PubChem:parent_cid:{pubchem_cid}:{r_par.error or 'request_failed'}")
    return pubchem_cid


def _resolve_chembl_connectivity_hierarchy(
    conn: str,
    parent_smiles: str,
    parent_ik: str,
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed_lookups: list[str],
) -> tuple[str | None, str | None, list[str], list[str], bool]:
    """Fetch or load order-invariant ChEMBL connectivity hierarchy (`chembl_hier_v5`)."""
    cached_ch_hier = local_cache.get_json("chembl_hier_v5", f"{conn}:{parent_ik}")
    if cached_ch_hier is not None and _is_valid_cached_chembl_hier(cached_ch_hier):
        return (
            str(cached_ch_hier["primary_chembl_id"]) if cached_ch_hier.get("primary_chembl_id") else None,
            str(cached_ch_hier["pref_name"]) if cached_ch_hier.get("pref_name") else None,
            [str(mid) for mid in cached_ch_hier["related_chembl_ids"]],
            [str(mid) for mid in cached_ch_hier["parent_chembl_ids"]],
            False,
        )

    hier_primary_id: str | None = None
    hier_pref_name: str | None = None
    hier_related_ids: list[str] = []
    hier_parent_ids: list[str] = []
    chembl_hierarchy_unverified = False
    hier_failed = False
    collected_mols: list[dict[str, Any]] = []
    seen_mol_ids: set[str] = set()
    m_offset = 0
    m_expected_total: int | None = None
    max_mol_pages = 40

    for _mp in range(max_mol_pages):
        m_params: dict[str, Any] = {"molecule_structures__standard_inchi_key__istartswith": conn, "limit": 25}
        if m_offset > 0:
            m_params["offset"] = m_offset
        r_ch = http_get_json_resilient(sess, f"{CHEMBL_BASE}/molecule.json", params=m_params, retries=2)
        if not r_ch.ok or not isinstance(r_ch.data, dict):
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:{r_ch.error}")
            break
        raw_mols = r_ch.data.get("molecules")
        page_meta = r_ch.data.get("page_meta")
        if not isinstance(raw_mols, list) or not isinstance(page_meta, dict) or "total_count" not in page_meta or "next" not in page_meta:
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:malformed_molecule_payload_missing_molecules_or_page_meta")
            break
        raw_tot = page_meta.get("total_count")
        if isinstance(raw_tot, bool) or not isinstance(raw_tot, int) or raw_tot < 0:
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:invalid_total_count:{raw_tot!r}")
            break
        if m_expected_total is None:
            m_expected_total = int(raw_tot)
        elif m_expected_total != int(raw_tot):
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:total_count_drift:{m_expected_total}_to_{raw_tot}")
            break

        new_in_page = 0
        for row_idx, m in enumerate(raw_mols):
            if not isinstance(m, dict):
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:malformed_row_{row_idx}")
                continue
            raw_mid = m.get("molecule_chembl_id")
            if not isinstance(raw_mid, str) or not _CHEMBL_ID_STRICT_RE.fullmatch(raw_mid.strip().upper()):
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:invalid_molecule_chembl_id_row_{row_idx}")
                continue
            mid_tok = raw_mid.strip().upper()
            if mid_tok not in seen_mol_ids:
                seen_mol_ids.add(mid_tok)
                collected_mols.append(m)
                new_in_page += 1
        if hier_failed:
            break
        has_next = bool(page_meta.get("next"))
        if not raw_mols:
            if has_next or (m_expected_total is not None and len(seen_mol_ids) < m_expected_total):
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:truncated_molecule_pagination:{len(seen_mol_ids)}_of_{m_expected_total}")
            break
        if new_in_page == 0:
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:nonadvancing_molecule_page")
            break
        m_offset += len(raw_mols)
        if not has_next:
            if m_expected_total is not None and len(seen_mol_ids) < m_expected_total:
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:incomplete_molecule_pagination:{len(seen_mol_ids)}_of_{m_expected_total}")
            break
        if _mp == max_mol_pages - 1 and has_next:
            hier_failed = True
            failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:molecule_pagination_cap_exceeded")

    if not hier_failed:
        found_pref_name: str | None = None
        primary_exact_id: str | None = None
        primary_salt_id: str | None = None
        for m in collected_mols:
            raw_mid = m.get("molecule_chembl_id")
            mid = raw_mid.strip().upper() if isinstance(raw_mid, str) else ""
            structs = m.get("molecule_structures")
            msmi = str(structs.get("canonical_smiles") or "").strip() if isinstance(structs, dict) else ""
            mik = structs.get("standard_inchi_key") if isinstance(structs, dict) else None
            if not mid or not _CHEMBL_ID_STRICT_RE.fullmatch(mid) or not msmi:
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:missing_canonical_smiles:{mid or 'unknown'}")
                break
            try:
                tier, _, _ = classify_relationship(parent_smiles, parent_ik, msmi)
            except ValueError:
                hier_failed = True
                failed_lookups.append(f"ChEMBL:conn:{conn}:unparseable_canonical_smiles:{mid}")
                break
            if tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE"):
                if mid not in hier_related_ids:
                    hier_related_ids.append(mid)
                if tier == "EXACT_STEREO" or mik == parent_ik:
                    primary_exact_id = primary_exact_id or mid
                    if found_pref_name is None and m.get("pref_name"):
                        found_pref_name = str(m["pref_name"])
                elif tier == "SINGLE_API_SALT_OR_SOLVATE":
                    primary_salt_id = primary_salt_id or mid
                    if found_pref_name is None and m.get("pref_name"):
                        found_pref_name = str(m["pref_name"])
            if tier != "QUARANTINED_MULTI_API_MIXTURE":
                if "molecule_hierarchy" not in m and tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"):
                    m = _recover_missing_hierarchy(sess, m, mid, msmi, tier)
                has_hier_field = "molecule_hierarchy" in m
                hier_obj = m.get("molecule_hierarchy")
                if has_hier_field and isinstance(hier_obj, dict):
                    raw_par_mid = hier_obj.get("parent_chembl_id")
                    if raw_par_mid is None or (isinstance(raw_par_mid, str) and not raw_par_mid.strip()):
                        hier_failed = True
                        failed_lookups.append(f"ChEMBL:conn:{conn}:blank_molecule_hierarchy:{mid}")
                        break
                    if not isinstance(raw_par_mid, str) or not _CHEMBL_ID_STRICT_RE.fullmatch(raw_par_mid.strip().upper()):
                        hier_failed = True
                        failed_lookups.append(f"ChEMBL:conn:{conn}:invalid_molecule_hierarchy_parent:{mid}")
                        break
                    par_mid = raw_par_mid.strip().upper()
                elif has_hier_field and hier_obj is None:
                    par_mid = ""
                elif has_hier_field:
                    hier_failed = True
                    failed_lookups.append(f"ChEMBL:conn:{conn}:malformed_molecule_hierarchy:{mid}")
                    break
                else:
                    par_mid = ""
                    if tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"):
                        chembl_hierarchy_unverified = True
                if par_mid and par_mid not in hier_related_ids:
                    hier_related_ids.append(par_mid)
                if tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"):
                    if par_mid and par_mid not in hier_parent_ids:
                        hier_parent_ids.append(par_mid)
                    elif has_hier_field and hier_obj is None and tier == "EXACT_STEREO" and mid not in hier_parent_ids:
                        hier_parent_ids.append(mid)
        if not hier_failed:
            hier_primary_id = primary_exact_id or primary_salt_id
            hier_pref_name = found_pref_name
            if not chembl_hierarchy_unverified:
                local_cache.set_json(
                    "chembl_hier_v5",
                    f"{conn}:{parent_ik}",
                    {
                        "primary_chembl_id": hier_primary_id,
                        "pref_name": hier_pref_name,
                        "related_chembl_ids": hier_related_ids,
                        "parent_chembl_ids": hier_parent_ids,
                    },
                )
    return hier_primary_id, hier_pref_name, hier_related_ids, hier_parent_ids, chembl_hierarchy_unverified


def _expand_pubchem_related_cids(
    pubchem_cid: int,
    submitted_cid: int | None,
    parent_smiles: str,
    parent_ik: str,
    *,
    max_related_cids: int,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed_lookups: list[str],
) -> tuple[list[RelatedSubstance], list[RelatedSubstance], int, int]:
    """Expand PubChem component and same-connectivity CIDs, quarantining multi-API mixtures."""
    rel_cache_key = f"{pubchem_cid}:{parent_ik}:{max_related_cids}:{submitted_cid or ''}"
    cached_rel = local_cache.get_json("pubchem_related_v4", rel_cache_key)
    parsed_rel = _parse_cached_pubchem_related(cached_rel) if cached_rel is not None else None
    if parsed_rel is not None:
        return parsed_rel

    related: list[RelatedSubstance] = []
    quarantined: list[RelatedSubstance] = []
    rel_failed = False
    cand_cids: set[int] = {pubchem_cid}
    if submitted_cid is not None:
        cand_cids.add(submitted_cid)
    for ctype in ("component", "same_connectivity"):
        rr = http_get_json_resilient(
            sess, f"{PUBCHEM_BASE}/compound/cid/{pubchem_cid}/cids/JSON", params={"cids_type": ctype}, retries=2
        )
        if rr.ok:
            id_list = rr.data.get("IdentifierList") if isinstance(rr.data, dict) else None
            raw_cids = id_list.get("CID") if isinstance(id_list, dict) else None
            if not isinstance(raw_cids, list):
                rel_failed = True
                failed_lookups.append(f"PubChem:{ctype}:{pubchem_cid}:malformed_identifier_list")
            else:
                for cid_val in raw_cids:
                    parsed_val = _parse_positive_int_id(cid_val)
                    if parsed_val is None:
                        rel_failed = True
                        failed_lookups.append(f"PubChem:{ctype}:{pubchem_cid}:malformed_cid")
                        break
                    cand_cids.add(parsed_val)
        elif not is_pubchem_not_found_fault(rr):
            rel_failed = True
            failed_lookups.append(f"PubChem:{ctype}:{pubchem_cid}:{rr.error or 'request_failed'}")
        time.sleep(0.06)

    candidate_related_cids = len(cand_cids)
    priority_cids = [c for c in (submitted_cid, pubchem_cid) if c is not None]
    ordered_cids = list(dict.fromkeys([*priority_cids, *sorted(c for c in cand_cids if c not in priority_cids)]))
    cid_list = ordered_cids[:max_related_cids]
    omitted_related_cids = max(0, len(ordered_cids) - len(cid_list))

    for i in range(0, len(cid_list), 60):
        chunk = cid_list[i : i + 60]
        pr = http_get_json_resilient(
            sess, f"{PUBCHEM_BASE}/compound/cid/{','.join(map(str, chunk))}/property/SMILES,InChIKey,Title/JSON", retries=2
        )
        if not pr.ok or not isinstance(pr.data, dict):
            rel_failed = True
            failed_lookups.append(f"PubChem:props_chunk:{i}:{pr.error or 'request_failed'}")
            continue
        pt = pr.data.get("PropertyTable")
        props_rows = pt.get("Properties") if isinstance(pt, dict) else None
        if not isinstance(props_rows, list):
            rel_failed = True
            failed_lookups.append(f"PubChem:props_chunk:{i}:malformed_property_table")
            continue
        received_cids: set[int] = set()
        for p in props_rows:
            if not isinstance(p, dict):
                rel_failed = True
                failed_lookups.append(f"PubChem:props_chunk:{i}:malformed_property_row")
                continue
            cid_i = _parse_positive_int_id(p.get("CID"))
            if cid_i is None:
                rel_failed = True
                failed_lookups.append(f"PubChem:props_chunk:{i}:malformed_property_cid")
                continue
            if cid_i not in chunk or cid_i in received_cids:
                rel_failed = True
                failed_lookups.append(f"PubChem:props_chunk:{i}:unexpected_or_duplicate_cid:{cid_i}")
                continue
            received_cids.add(cid_i)
            smi_i: str | None = None
            smi_bad = False
            for smi_key in ("SMILES", "CanonicalSMILES", "IsomericSMILES", "ConnectivitySMILES"):
                if smi_key in p and p[smi_key] is not None:
                    raw_s = p[smi_key]
                    if not isinstance(raw_s, str):
                        smi_bad = True
                        break
                    if not raw_s.strip():
                        continue
                    smi_i = _validate_rdkit_smiles(raw_s)
                    if smi_i is None:
                        smi_bad = True
                    break
            if smi_bad or smi_i is None:
                rel_failed = True
                failed_lookups.append(f"PubChem:props_chunk:{i}:invalid_or_missing_smiles:{cid_i}")
                continue
            # Check the raw CID record before assigning a parent or stereochemical tier.
            if p.get("InChIKey") is not None:
                rec = reconcile_reference_structure(p["InChIKey"], smi_i, require_raw_match=True)
                if rec.unresolved_reason or rec.derived_raw_inchikey != rec.deposited_inchikey:
                    rel_failed = True
                    failed_lookups.append(f"PubChem:props_chunk:{i}:invalid_or_mismatched_inchikey:{cid_i}")
                    continue
            try:
                tier, tan, qreason = classify_relationship(parent_smiles, parent_ik, smi_i)
            except ValueError:
                rel_failed = True
                failed_lookups.append(f"PubChem:props_chunk:{i}:unclassifiable_smiles:{cid_i}")
                continue
            raw_ik_i = p.get("InChIKey")
            ik_i = raw_ik_i.strip().upper() if isinstance(raw_ik_i, str) and raw_ik_i.strip() else None
            raw_title_i = p.get("Title")
            sub = RelatedSubstance(
                cid=cid_i,
                smiles=smi_i,
                inchikey=ik_i,
                title=raw_title_i[:80] if isinstance(raw_title_i, str) and raw_title_i else None,
                relationship=tier,
                tanimoto=tan,
                quarantine_reason=qreason,
            )
            if tier == "QUARANTINED_MULTI_API_MIXTURE":
                quarantined.append(sub)
            elif tier != "UNRELATED":
                related.append(sub)
        missing_in_batch = sorted(set(chunk) - received_cids)
        if missing_in_batch:
            rel_failed = True
            failed_lookups.append(f"PubChem:props_partial_200:missing_{len(missing_in_batch)}_cids:{missing_in_batch[:5]}")
        time.sleep(0.06)

    if not rel_failed:
        local_cache.set_json(
            "pubchem_related_v4",
            rel_cache_key,
            {
                "related": [x.model_dump() for x in related],
                "quarantined": [x.model_dump() for x in quarantined],
                "candidate_related_cids": candidate_related_cids,
                "omitted_related_cids": omitted_related_cids,
            },
        )
    return related, quarantined, candidate_related_cids, omitted_related_cids


def resolve_chemical_identity(
    query: str,
    *,
    supplied_name: str | None = None,
    query_type: Literal["smiles", "inchikey", "chembl_id", "pubchem_cid", "name"] | None = None,
    expand_related_cids: bool = True,
    max_related_cids: int = 250,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> ChemicalIdentity:
    """Resolve SMILES, InChIKey, ChEMBL ID, PubChem CID, hygiene, synonym warnings, and tiered related CIDs."""
    had_explicit_prefix = query_type is not None or _has_explicit_query_prefix(query)
    parsed_type, q = _parse_typed_query(query)
    qtype = query_type or parsed_type
    failed_lookups: list[str] = []
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    local_cache = cache or LitmusCache()

    try:
        init = _resolve_initial_structure_by_type(
            query,
            q,
            qtype,
            had_explicit_prefix=had_explicit_prefix,
            supplied_name=supplied_name,
            sess=sess,
            local_cache=local_cache,
            failed_lookups=failed_lookups,
        )
        raw_smiles = init["raw_smiles"]
        pubchem_cid = init["pubchem_cid"]
        submitted_cid = init["submitted_cid"]
        chembl_id = init["chembl_id"]
        submitted_chembl_id = init["submitted_chembl_id"]
        submitted_parent_chembl_id = init["submitted_parent_chembl_id"]
        submitted_has_hierarchy = init["submitted_has_hierarchy"]
        authoritative_name = init["authoritative_name"]
        display_name = init["display_name"]
        synonyms = init["synonyms"]

        hygiene = evaluate_chemical_hygiene(raw_smiles)
        if hygiene.fragment_kind == "MULTI_API_MIXTURE":
            raise ValueError(
                f"Query {query!r} resolved to a quarantined multi-API mixture ({raw_smiles}). "
                "Supply a single-API structure instead."
            )
        _, parent_smiles, parent_ik, _ = standardize_single_api_parent(raw_smiles)
        ik_parts = parent_ik.split("-")
        pubchem_cid = _cross_resolve_pubchem_parent_cid(pubchem_cid, parent_ik, sess=sess, failed_lookups=failed_lookups)

        hier_primary_id, hier_pref_name, hier_related_ids, hier_parent_ids, chembl_hierarchy_unverified = (
            _resolve_chembl_connectivity_hierarchy(
                ik_parts[0], parent_smiles, parent_ik, sess=sess, local_cache=local_cache, failed_lookups=failed_lookups
            )
        )
        chembl_id = chembl_id or hier_primary_id
        if hier_pref_name:
            authoritative_name = authoritative_name or hier_pref_name
            if not supplied_name and display_name == q:
                display_name = hier_pref_name

        related_chembl_ids = list(
            dict.fromkeys(str(m) for m in (submitted_chembl_id, submitted_parent_chembl_id, chembl_id, *hier_related_ids) if m)
        )
        self_parent_id = (
            submitted_chembl_id
            if submitted_chembl_id and submitted_has_hierarchy and submitted_parent_chembl_id is None and hygiene.fragment_kind == "SINGLE_COMPONENT"
            else None
        )
        parent_chembl_ids = list(
            dict.fromkeys(str(p) for p in (submitted_parent_chembl_id, self_parent_id, *hier_parent_ids) if p)
        )

        related: list[RelatedSubstance] = []
        quarantined: list[RelatedSubstance] = []
        candidate_related_cids = omitted_related_cids = 0
        if expand_related_cids and pubchem_cid is not None:
            related, quarantined, candidate_related_cids, omitted_related_cids = _expand_pubchem_related_cids(
                pubchem_cid,
                submitted_cid,
                parent_smiles,
                parent_ik,
                max_related_cids=max_related_cids,
                sess=sess,
                local_cache=local_cache,
                failed_lookups=failed_lookups,
            )

        if submitted_cid is not None and not any(r.cid == submitted_cid for r in related):
            sub_tier, sub_tan, _ = classify_relationship(parent_smiles, parent_ik, raw_smiles)
            if sub_tier != "QUARANTINED_MULTI_API_MIXTURE":
                related.insert(
                    0,
                    RelatedSubstance(
                        cid=submitted_cid,
                        smiles=raw_smiles,
                        inchikey=None,
                        title=authoritative_name,
                        relationship=sub_tier if sub_tier != "UNRELATED" else "SINGLE_API_SALT_OR_SOLVATE",
                        tanimoto=sub_tan,
                    ),
                )
        if pubchem_cid is not None and not any(r.cid == pubchem_cid for r in related):
            related.insert(
                0,
                RelatedSubstance(
                    cid=pubchem_cid,
                    smiles=parent_smiles,
                    inchikey=parent_ik,
                    title=authoritative_name,
                    relationship="EXACT_STEREO",
                    tanimoto=1.0,
                ),
            )
        if authoritative_name is None and pubchem_cid is not None:
            for r_sub in related:
                if r_sub.cid == pubchem_cid and r_sub.title:
                    authoritative_name = r_sub.title
                    if not supplied_name and display_name == q:
                        display_name = authoritative_name
                    break

        syn_warnings = check_synonym_mismatch(
            supplied_name=supplied_name or (q if qtype == "name" else None),
            resolved_cid=pubchem_cid,
            resolved_inchikey=parent_ik,
            synonyms=synonyms,
            client=sess,
            supplied_smiles=q if qtype == "smiles" else None,
            failed_lookups=failed_lookups,
        )
        if any(
            w.code in ("NAME_VS_SMILES_DISAGREEMENT", "STEREO_NAME_VS_SMILES_DISAGREEMENT", "KNOWN_SYNONYM_COLLISION")
            for w in syn_warnings
        ):
            display_name = authoritative_name or parent_ik

        return ChemicalIdentity(
            query=query.strip(),
            query_type=qtype,
            parsed_query_type=qtype,
            display_name=display_name,
            authoritative_name=authoritative_name,
            raw_smiles=raw_smiles,
            parent_canonical_smiles=parent_smiles,
            parent_inchikey=parent_ik,
            inchikey_connectivity=ik_parts[0],
            inchikey_stereo_layer=ik_parts[1] if len(ik_parts) > 1 else "",
            pubchem_cid=pubchem_cid,
            chembl_id=chembl_id,
            parent_chembl_ids=parent_chembl_ids,
            related_chembl_ids=related_chembl_ids,
            chembl_hierarchy_unverified=chembl_hierarchy_unverified,
            synonyms=sorted(set(synonyms))[:30],
            hygiene=hygiene,
            reactivity=profile_chemical_reactivity(parent_smiles),
            synonym_warnings=syn_warnings,
            related_substances=related,
            quarantined_mixtures=quarantined,
            candidate_related_cids=candidate_related_cids,
            omitted_related_cids=omitted_related_cids,
            failed_lookups=failed_lookups,
        )
    finally:
        if own_client:
            sess.close()
