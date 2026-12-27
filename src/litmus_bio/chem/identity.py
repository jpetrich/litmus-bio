"""Chemical Identity Graph: resolution, synonym-mismatch detection, and strict relationship tiers."""

from __future__ import annotations

import re
import time
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field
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
from litmus_bio.config import CHEMBL_BASE, PUBCHEM_BASE, USER_AGENT, http_get_json_resilient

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
        if r.ok and r.data:
            props = r.data.get("PropertyTable", {}).get("Properties") or []
            if props:
                name_ik = str(props[0].get("InChIKey") or "") or None
                if props[0].get("CID") is not None:
                    name_cid = int(props[0]["CID"])
        else:
            # Fallback to ChEMBL molecule search before giving up; record error if PubChem failed with non-404
            ch_r = http_get_json_resilient(
                client, f"{CHEMBL_BASE}/molecule/search.json", params={"q": supplied_name.strip(), "limit": 3}, retries=2
            )
            if ch_r.ok and ch_r.data:
                mols = ch_r.data.get("molecules") or []
                if mols:
                    name_ik = str((mols[0].get("molecule_structures") or {}).get("standard_inchi_key") or "") or None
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
    parsed_type, q = _parse_typed_query(query)
    qtype = query_type or parsed_type
    failed_lookups: list[str] = []
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    local_cache = cache or LitmusCache()

    raw_smiles: str | None = None
    pubchem_cid: int | None = None
    submitted_cid: int | None = None
    chembl_id: str | None = None
    submitted_chembl_id: str | None = None
    submitted_parent_chembl_id: str | None = None
    submitted_has_hierarchy: bool = False
    authoritative_name: str | None = None
    display_name = supplied_name or q
    synonyms: list[str] = []

    try:
        if qtype == "smiles":
            raw_smiles = q
        elif qtype == "chembl_id":
            cid_upper = q.upper()
            chembl_id = cid_upper
            submitted_chembl_id = cid_upper
            cached = local_cache.get_json("chembl_mol", cid_upper)
            if cached is None:
                res = http_get_json_resilient(sess, f"{CHEMBL_BASE}/molecule/{cid_upper}.json")
                if res.ok and res.data:
                    cached = res.data
                    local_cache.set_json("chembl_mol", cid_upper, cached)
                else:
                    failed_lookups.append(f"ChEMBL:{cid_upper}:{res.error}")
            if cached:
                raw_smiles = (cached.get("molecule_structures") or {}).get("canonical_smiles")
                if "molecule_hierarchy" in cached:
                    submitted_has_hierarchy = True
                    hier = cached.get("molecule_hierarchy")
                    if isinstance(hier, dict) and hier.get("parent_chembl_id"):
                        submitted_parent_chembl_id = str(hier["parent_chembl_id"]).strip().upper() or None
                if cached.get("pref_name"):
                    authoritative_name = str(cached["pref_name"])
                    display_name = authoritative_name
                for syn in cached.get("molecule_synonyms") or []:
                    if syn.get("molecule_synonym"):
                        synonyms.append(str(syn["molecule_synonym"]))
        elif qtype == "pubchem_cid":
            num = int(re.sub(r"\D+", "", q))
            pubchem_cid = num
            submitted_cid = num
            cached = local_cache.get_json("pubchem_prop_cid", str(num))
            if cached is None:
                res = http_get_json_resilient(
                    sess, f"{PUBCHEM_BASE}/compound/cid/{num}/property/SMILES,InChIKey,Title/JSON"
                )
                if res.ok and res.data:
                    props = res.data.get("PropertyTable", {}).get("Properties") or []
                    if props:
                        cached = props[0]
                        local_cache.set_json("pubchem_prop_cid", str(num), cached)
                else:
                    failed_lookups.append(f"PubChem:CID:{num}:{res.error}")
            if cached:
                raw_smiles = cached.get("SMILES")
                if cached.get("Title"):
                    authoritative_name = str(cached["Title"])
                    display_name = authoritative_name
        elif qtype == "inchikey":
            cached = local_cache.get_json("pubchem_prop_ik", q)
            if cached is None:
                res = http_get_json_resilient(
                    sess, f"{PUBCHEM_BASE}/compound/inchikey/{q}/property/SMILES,InChIKey,Title/JSON"
                )
                if res.ok and res.data:
                    props = res.data.get("PropertyTable", {}).get("Properties") or []
                    if props:
                        cached = props[0]
                        local_cache.set_json("pubchem_prop_ik", q, cached)
                else:
                    failed_lookups.append(f"PubChem:InChIKey:{q}:{res.error}")
            if cached:
                pubchem_cid = int(cached["CID"])
                raw_smiles = cached.get("SMILES")
                if cached.get("Title"):
                    authoritative_name = str(cached["Title"])
                    display_name = authoritative_name
        else:
            # Resolve name via PubChem first, then ChEMBL fallback
            cache_k = q.lower()
            cached = local_cache.get_json("pubchem_prop_name", cache_k)
            if cached is None:
                res = http_get_json_resilient(
                    sess, f"{PUBCHEM_BASE}/compound/name/{q}/property/SMILES,InChIKey,Title/JSON"
                )
                if res.ok and res.data:
                    props = res.data.get("PropertyTable", {}).get("Properties") or []
                    if props:
                        cached = props[0]
                        local_cache.set_json("pubchem_prop_name", cache_k, cached)
                else:
                    failed_lookups.append(f"PubChem:name:{q}:{res.error}")
            if cached:
                pubchem_cid = int(cached["CID"])
                raw_smiles = cached.get("SMILES")
                authoritative_name = str(cached.get("Title") or "") or None
                display_name = authoritative_name or q
            else:
                ch_res = http_get_json_resilient(
                    sess, f"{CHEMBL_BASE}/molecule/search.json", params={"q": q, "limit": 3}
                )
                if ch_res.ok and ch_res.data and ch_res.data.get("molecules"):
                    m0 = ch_res.data["molecules"][0]
                    chembl_id = m0.get("molecule_chembl_id")
                    raw_smiles = (m0.get("molecule_structures") or {}).get("canonical_smiles")
                    authoritative_name = str(m0.get("pref_name") or "") or None
                    display_name = authoritative_name or q
                else:
                    failed_lookups.append(f"ChEMBL:search:{q}:{ch_res.error}")

        if not raw_smiles:
            raise UnresolvedIdentityError(f"Could not resolve structure for query {query!r} (failures: {failed_lookups})")

        hygiene = evaluate_chemical_hygiene(raw_smiles)
        if hygiene.fragment_kind == "MULTI_API_MIXTURE":
            raise ValueError(
                f"Query {query!r} resolved to a quarantined multi-API mixture ({raw_smiles}). "
                "Supply a single-API structure instead."
            )
        _, parent_smiles, parent_ik, _ = standardize_single_api_parent(raw_smiles)
        ik_parts = parent_ik.split("-")

        # Cross-resolve parent PubChem CID if not yet known (or map salt CID -> parent CID)
        if pubchem_cid is None:
            r_ik = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/compound/inchikey/{parent_ik}/cids/JSON")
            if r_ik.ok and r_ik.data:
                cids = r_ik.data.get("IdentifierList", {}).get("CID") or []
                if cids:
                    pubchem_cid = int(cids[0])
            elif r_ik.status_code != 404:
                # HTTP 404 means the structure genuinely does not exist in PubChem (not an API outage).
                failed_lookups.append(f"PubChem:parent_ik:{parent_ik}:{r_ik.error}")
        else:
            r_par = http_get_json_resilient(
                sess, f"{PUBCHEM_BASE}/compound/cid/{pubchem_cid}/cids/JSON", params={"cids_type": "parent"}
            )
            if r_par.ok and r_par.data:
                pcids = r_par.data.get("IdentifierList", {}).get("CID") or []
                if pcids:
                    pubchem_cid = int(pcids[0])

        # Cross-resolve ChEMBL ID & molecule hierarchy (parent + single-API salt/stereo siblings).
        # CRITICAL invariants:
        # 1. Primary `chembl_id` and `authoritative_name` MUST ONLY populate from EXACT_STEREO or
        #    same-stereo SINGLE_API_SALT_OR_SOLVATE (never from opposite enantiomers!).
        # 2. The cached connectivity hierarchy (`chembl_hier_v5`) MUST be 100% order-invariant:
        #    never fold `submitted_chembl_id` (e.g. a queried HCl salt CHEMBL2368625) into the shared
        #    connectivity cache for `conn:parent_ik`.
        # 3. Paginate `/molecule.json` across ALL pages (`page_meta["next"]`), validating `page_meta`
        #    (`total_count`, `next`) strictly and failing closed (never caching) on `"Message"` error
        #    payloads, missing/empty `page_meta`, count drift, or truncation.
        conn = ik_parts[0]
        cached_ch_hier = local_cache.get_json("chembl_hier_v5", f"{conn}:{parent_ik}")
        hier_primary_id: str | None = None
        hier_pref_name: str | None = None
        hier_related_ids: list[str] = []
        hier_parent_ids: list[str] = []
        chembl_hierarchy_unverified = False

        if cached_ch_hier is not None:
            hier_primary_id = (
                str(cached_ch_hier["primary_chembl_id"]) if cached_ch_hier.get("primary_chembl_id") else None
            )
            hier_pref_name = str(cached_ch_hier["pref_name"]) if cached_ch_hier.get("pref_name") else None
            hier_related_ids = [str(mid) for mid in (cached_ch_hier.get("related_chembl_ids") or []) if mid]
            hier_parent_ids = [str(mid) for mid in (cached_ch_hier.get("parent_chembl_ids") or []) if mid]
        else:
            hier_failed = False
            found_pref_name: str | None = None
            primary_exact_id: str | None = None
            primary_salt_id: str | None = None
            collected_mols: list[dict[str, Any]] = []
            seen_mol_ids: set[str] = set()
            m_offset = 0
            m_limit = 25
            m_expected_total: int | None = None
            max_mol_pages = 40

            for _mp in range(max_mol_pages):
                m_params: dict[str, Any] = {
                    "molecule_structures__standard_inchi_key__istartswith": conn,
                    "limit": m_limit,
                }
                if m_offset > 0:
                    m_params["offset"] = m_offset
                r_ch = http_get_json_resilient(
                    sess,
                    f"{CHEMBL_BASE}/molecule.json",
                    params=m_params,
                    retries=2,
                )
                if not r_ch.ok or not isinstance(r_ch.data, dict):
                    hier_failed = True
                    failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:{r_ch.error}")
                    break
                raw_mols = r_ch.data.get("molecules")
                page_meta = r_ch.data.get("page_meta")
                if (
                    not isinstance(raw_mols, list)
                    or not isinstance(page_meta, dict)
                    or "total_count" not in page_meta
                    or "next" not in page_meta
                ):
                    hier_failed = True
                    failed_lookups.append(
                        f"ChEMBL:conn:{conn}:offset={m_offset}:malformed_molecule_payload_missing_molecules_or_page_meta"
                    )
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
                    failed_lookups.append(
                        f"ChEMBL:conn:{conn}:offset={m_offset}:total_count_drift:{m_expected_total}_to_{raw_tot}"
                    )
                    break

                new_in_page = 0
                for row_idx, m in enumerate(raw_mols):
                    if not isinstance(m, dict):
                        hier_failed = True
                        failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:malformed_row_{row_idx}")
                        continue
                    mid_tok = str(m.get("molecule_chembl_id") or "").strip()
                    if not mid_tok:
                        hier_failed = True
                        failed_lookups.append(
                            f"ChEMBL:conn:{conn}:offset={m_offset}:missing_molecule_chembl_id_row_{row_idx}"
                        )
                        continue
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
                        failed_lookups.append(
                            f"ChEMBL:conn:{conn}:offset={m_offset}:truncated_molecule_pagination:{len(seen_mol_ids)}_of_{m_expected_total}"
                        )
                    break
                if new_in_page == 0:
                    hier_failed = True
                    failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:nonadvancing_molecule_page")
                    break
                m_offset += len(raw_mols)
                if not has_next:
                    if m_expected_total is not None and len(seen_mol_ids) < m_expected_total:
                        hier_failed = True
                        failed_lookups.append(
                            f"ChEMBL:conn:{conn}:offset={m_offset}:incomplete_molecule_pagination:{len(seen_mol_ids)}_of_{m_expected_total}"
                        )
                    break
                if _mp == max_mol_pages - 1 and has_next:
                    hier_failed = True
                    failed_lookups.append(f"ChEMBL:conn:{conn}:offset={m_offset}:molecule_pagination_cap_exceeded")

            if not hier_failed:
                for m in collected_mols:
                    mid = str(m.get("molecule_chembl_id") or "").strip()
                    structs = m.get("molecule_structures")
                    msmi = str(structs.get("canonical_smiles") or "").strip() if isinstance(structs, dict) else ""
                    mik = structs.get("standard_inchi_key") if isinstance(structs, dict) else None
                    if not mid or not msmi:
                        hier_failed = True
                        failed_lookups.append(f"ChEMBL:conn:{conn}:missing_canonical_smiles:{mid or 'unknown'}")
                        break
                    try:
                        tier, _, _ = classify_relationship(parent_smiles, parent_ik, msmi)
                    except ValueError:
                        continue
                    if tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE"):
                        if mid not in hier_related_ids:
                            hier_related_ids.append(mid)
                        if tier == "EXACT_STEREO" or mik == parent_ik:
                            if primary_exact_id is None:
                                primary_exact_id = mid
                            if found_pref_name is None and m.get("pref_name"):
                                found_pref_name = str(m["pref_name"])
                        elif tier == "SINGLE_API_SALT_OR_SOLVATE":
                            if primary_salt_id is None:
                                primary_salt_id = mid
                            if found_pref_name is None and m.get("pref_name"):
                                found_pref_name = str(m["pref_name"])
                    # Resolve verified parent ChEMBL IDs cleanly from ChEMBL molecule_hierarchy.
                    # Distinguish explicit null (`"molecule_hierarchy": None`, valid parent-is-self)
                    # from blank/damaged dicts (`{}`) or omitted `"molecule_hierarchy"` fields!
                    if tier != "QUARANTINED_MULTI_API_MIXTURE":
                        if "molecule_hierarchy" not in m and tier in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"):
                            m = _recover_missing_hierarchy(sess, m, mid, msmi, tier)
                        has_hier_field = "molecule_hierarchy" in m
                        hier_obj = m.get("molecule_hierarchy")
                        if has_hier_field and isinstance(hier_obj, dict):
                            par_mid = str(hier_obj.get("parent_chembl_id") or "").strip().upper()
                            if not par_mid:
                                hier_failed = True
                                failed_lookups.append(f"ChEMBL:conn:{conn}:blank_molecule_hierarchy:{mid}")
                                break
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
                            elif (
                                has_hier_field
                                and hier_obj is None
                                and tier == "EXACT_STEREO"
                                and mid not in hier_parent_ids
                            ):
                                # Parent molecule with explicit null hierarchy is its own parent in ChEMBL
                                hier_parent_ids.append(mid)

                if not hier_failed:
                    hier_primary_id = primary_exact_id or primary_salt_id
                    hier_pref_name = found_pref_name
                    # NEVER cache partial, errored, or hierarchy-unverified ChEMBL lookups!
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

        # Combine query-specific submitted ChEMBL ID with order-invariant connectivity hierarchy
        if chembl_id is None:
            chembl_id = hier_primary_id
        if hier_pref_name:
            if authoritative_name is None:
                authoritative_name = hier_pref_name
            if not supplied_name and display_name == q:
                display_name = hier_pref_name

        related_chembl_ids: list[str] = []
        for mid in (
            [submitted_chembl_id, submitted_parent_chembl_id, chembl_id, *hier_related_ids]
        ):
            if mid and mid not in related_chembl_ids:
                related_chembl_ids.append(str(mid))

        parent_chembl_ids: list[str] = []
        for pmid in (
            [
                submitted_parent_chembl_id,
                (
                    submitted_chembl_id
                    if submitted_chembl_id
                    and submitted_has_hierarchy
                    and submitted_parent_chembl_id is None
                    and hygiene.fragment_kind == "SINGLE_COMPONENT"
                    else None
                ),
                *hier_parent_ids,
            ]
        ):
            if pmid and pmid not in parent_chembl_ids:
                parent_chembl_ids.append(str(pmid))

        # Expand PubChem salt/component & same-connectivity CIDs, classifying and quarantining multi-API mixtures!
        related: list[RelatedSubstance] = []
        quarantined: list[RelatedSubstance] = []
        candidate_related_cids = 0
        omitted_related_cids = 0
        if expand_related_cids and pubchem_cid is not None:
            # Cache key includes max_related_cids so a low-limit call can never contaminate a default call!
            rel_cache_key = f"{pubchem_cid}:{parent_ik}:{max_related_cids}:{submitted_cid or ''}"
            cached_rel = local_cache.get_json("pubchem_related_v3", rel_cache_key)
            if cached_rel is not None:
                related = [RelatedSubstance(**x) for x in cached_rel["related"]]
                quarantined = [RelatedSubstance(**x) for x in cached_rel["quarantined"]]
                candidate_related_cids = int(cached_rel.get("candidate_related_cids", len(related) + len(quarantined)))
                omitted_related_cids = int(cached_rel.get("omitted_related_cids", 0))
            else:
                rel_failed = False
                cand_cids: set[int] = {pubchem_cid}
                if submitted_cid is not None:
                    cand_cids.add(submitted_cid)
                for ctype in ("component", "same_connectivity"):
                    rr = http_get_json_resilient(
                        sess,
                        f"{PUBCHEM_BASE}/compound/cid/{pubchem_cid}/cids/JSON",
                        params={"cids_type": ctype},
                        retries=2,
                    )
                    if rr.ok and rr.data:
                        for cid_val in rr.data.get("IdentifierList", {}).get("CID") or []:
                            if cid_val:
                                cand_cids.add(int(cid_val))
                    elif rr.status_code != 404:
                        rel_failed = True
                        failed_lookups.append(f"PubChem:{ctype}:{pubchem_cid}:{rr.error}")
                    time.sleep(0.06)

                candidate_related_cids = len(cand_cids)
                # Always prioritize submitted_cid and pubchem_cid first so they are never truncated!
                priority_cids = [c for c in (submitted_cid, pubchem_cid) if c is not None]
                rest_cids = sorted(c for c in cand_cids if c not in priority_cids)
                ordered_cids = list(dict.fromkeys([*priority_cids, *rest_cids]))
                cid_list = ordered_cids[:max_related_cids]
                omitted_related_cids = max(0, len(ordered_cids) - len(cid_list))

                for i in range(0, len(cid_list), 60):
                    chunk = cid_list[i : i + 60]
                    pr = http_get_json_resilient(
                        sess,
                        f"{PUBCHEM_BASE}/compound/cid/{','.join(map(str, chunk))}/property/SMILES,InChIKey,Title/JSON",
                        retries=2,
                    )
                    if not pr.ok or not pr.data:
                        rel_failed = True
                        failed_lookups.append(f"PubChem:props_chunk:{i}:{pr.error}")
                        continue
                    props_rows = pr.data.get("PropertyTable", {}).get("Properties") or []
                    returned_cids: set[int] = set()
                    for p in props_rows:
                        cid_i = int(p["CID"])
                        returned_cids.add(cid_i)
                        smi_i = p.get("SMILES") or p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
                        if not smi_i:
                            continue
                        try:
                            tier, tan, qreason = classify_relationship(parent_smiles, parent_ik, smi_i)
                        except ValueError:
                            continue
                        sub = RelatedSubstance(
                            cid=cid_i,
                            smiles=smi_i,
                            inchikey=p.get("InChIKey"),
                            title=str(p.get("Title") or "")[:80] or None,
                            relationship=tier,
                            tanimoto=tan,
                            quarantine_reason=qreason,
                        )
                        if tier == "QUARANTINED_MULTI_API_MIXTURE":
                            quarantined.append(sub)
                        elif tier != "UNRELATED":
                            related.append(sub)
                    # CRITICAL: Detect silent partial HTTP 200 property batches (e.g. 1 of 2 CIDs returned)!
                    missing_in_batch = sorted(set(chunk) - returned_cids)
                    if missing_in_batch:
                        rel_failed = True
                        failed_lookups.append(
                            f"PubChem:props_partial_200:missing_{len(missing_in_batch)}_cids:{missing_in_batch[:5]}"
                        )
                    time.sleep(0.06)
                # CRITICAL: NEVER poison persistent cache when ANY PubChem lookup failed or returned partial batch!
                if not rel_failed:
                    local_cache.set_json(
                        "pubchem_related_v3",
                        rel_cache_key,
                        {
                            "related": [x.model_dump() for x in related],
                            "quarantined": [x.model_dump() for x in quarantined],
                            "candidate_related_cids": candidate_related_cids,
                            "omitted_related_cids": omitted_related_cids,
                        },
                    )

        # Ensure BOTH submitted salt CID (e.g. diphenhydramine acetate) and parent CID are retained!
        # NEVER copy user-supplied `display_name` into `RelatedSubstance.title` (prevents leaking a mismatched
        # supplied_name into `authoritative_name` when `expand_related_cids=False`!).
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

        # If supplied_name disagrees with the resolved structure (scaffold OR explicit stereochemistry,
        # e.g. Aspirin SMILES + "atorvastatin" or Arketamine SMILES + "esketamine"), surface the
        # authoritative structural name instead of echoing the mismatched supplied_name!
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
