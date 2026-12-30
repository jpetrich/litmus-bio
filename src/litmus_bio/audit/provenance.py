"""Unified (UniProt_ID, compound) experimental provenance engine across PubChem BioAssay, ChEMBL, and RCSB PDB.

v0.3.0 Overhaul:
- Programmatic ChEMBL SINGLE PROTEIN + human-species verification (deleted wrong curated ITPKA/Geminin mappings).
- Strict assay-modality & target-eligibility gating (`eligible_for_target_activity`): viability/cytotoxicity
  counter-screens and unresolved HIGH TargetAnnotationConflict assays can NEVER vote for `CONFIRMED_ACTIVE`.
- Mechanism-class & mutant-construct separation before declaring `CONFLICTING_EXPERIMENTAL_EVIDENCE`
  (agonist vs antagonist, endonuclease vs redox, WT vs T315I/C113A mutants).
- Complete ChEMBL activity & RCSB PDB pagination (>80 structures, >200 activities) with strict GraphQL
  missing-entry validation and structured CoverageManifest accounting (`candidate_records`, `attempted_records`,
  `succeeded_records`, `omitted_by_cap`, `complete = len(failed) == 0 and omitted_by_cap == 0`).
- Full `text_value`/`standard_text_value` parsing, upper-bound `< 100 uM` -> `Inconclusive`, and
  polarity-aware `% Inhibition` vs `% Residual Activity` vs `% Agonist/Activation` parsing.
- Multi-target deposited-accession conflict checking across ALL targets in PubChem AID descriptions,
  with exact chain-level PDB resolution (never short-circuiting multi-polymer PDB entries like `1IVO_B`).
"""

from __future__ import annotations

import gzip
import json
import math
import numbers
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from rdkit import Chem, rdBase
from rdkit.Chem import inchi

from litmus_bio.audit.bindingdb import (
    fetch_bindingdb_ligands_for_uniprot,
    index_bindingdb_rows_by_connectivity,
    match_bindingdb_records_for_identity,
)
from litmus_bio.audit.interference import (
    ALPHASCREEN_COUNTER_SCREEN_AIDS,
    ALPHASCREEN_MECHANISMS,
    profile_assay_interference,
)
from litmus_bio.audit.models import (
    AlphaScreenAdvisoryStatus,
    AssayEvidenceItem,
    AssayModality,
    AssayReadoutTechnology,
    BatchTriageResult,
    CoverageManifest,
    FailedQueryRecord,
    InterferenceProfile,
    PdbCoCrystalHit,
    PdbContactClass,
    ProvenanceAuditResult,
    ProvenanceVerdict,
    ReadoutInterferenceAdvisory,
    TargetAnnotationConflict,
    TestedAnalogHit,
    TriageItemResult,
)
from litmus_bio.audit.pdb_contacts import verify_pdb_chain_contact
from litmus_bio.cache import LitmusCache, atomic_write_bytes, read_gzip_json_safe
from litmus_bio.chem.hygiene import classify_mixture_fragments
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    classify_relationship,
    compute_morgan_tanimoto,
    resolve_chemical_identity,
)
from litmus_bio.chem.io import validate_unique_case_insensitive_keys
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.chem.reconcile import reconcile_reference_structure
from litmus_bio.config import (
    CHEMBL_BASE,
    PUBCHEM_BASE,
    RCSB_GRAPHQL_URL,
    RCSB_SEARCH_URL,
    REPO_PUBCHEM_AID_CACHE_DIR,
    UNIPROT_BASE,
    USER_AGENT,
    _is_ndarray_like,
    convert_potency_to_um,
    default_pubchem_aid_cache_dir,
    http_get_json_resilient,
    http_post_json_resilient,
    is_pubchem_not_found_fault,
    validate_finite_float,
    validate_iso_date,
)

# Curated PubChem BioAssay bundles — ONLY verified single-protein human ChEMBL targets & mirrors!
CURATED_TARGET_AIDS: dict[str, dict[str, Any]] = {
    "P15428": {
        "target_name": "15-hydroxyprostaglandin dehydrogenase [NAD+] (15-PGDH / HPGD)",
        "gene_symbol": "HPGD",
        "primary_qhts": [894],
        "biophysical_dsf": [2427],
        "confirmatory": [2429],
        "chembl_targets": ["CHEMBL1293255"],
        "qhts_mirror_chembl_assays": {"CHEMBL1614038": 894},
    },
    "P51659": {
        "target_name": "Peroxisomal multifunctional enzyme type 2 (HSD17B4)",
        "gene_symbol": "HSD17B4",
        "primary_qhts": [893],
        "biophysical_dsf": [],
        "confirmatory": [],
        "chembl_targets": ["CHEMBL5814"],
        "qhts_mirror_chembl_assays": {},
    },
}

_RCSB_LIGANDS_GQL = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info {
      initial_release_date
    }
    rcsb_entry_info {
      resolution_combined
    }
    nonpolymer_entities {
      nonpolymer_comp {
        chem_comp {
          id
          name
          type
        }
        rcsb_chem_comp_descriptor {
          SMILES_stereo
          SMILES
          InChI
          InChIKey
        }
      }
    }
  }
}
"""

_RCSB_ENTRY_UNIPROT_GQL = """
query($id: String!) {
  entry(entry_id: $id) {
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        auth_asym_ids
        reference_sequence_identifiers {
          database_name
          database_accession
        }
      }
    }
  }
}
"""

_CORRUPTED_PDB_METADATA_ERRORS: frozenset[str] = frozenset(
    {
        "deposited_inchikey_vs_smiles_mismatch",
        "flat_smiles_with_stereo_inchikey",
        "stereo_inchikey_mismatch",
    }
)

_COMMON_PDB_NONDRUG_CCD: frozenset[str] = frozenset(
    {
        "HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "DMS", "DMSO", "ACT", "ACE", "ACY",
        "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "CU", "NI", "CO", "BR", "IOD", "FMT", "CIT",
        "TRS", "MES", "EPE", "MPD", "BME", "DTT", "NAD", "NAH", "NAI", "NDP", "NAP", "FAD", "FMN", "ADP",
        "ATP", "AMP", "GTP", "GDP", "GMP", "SAM", "SAH", "COA", "ACO", "HEM", "HEC", "PLP", "TPP",
        "UNX", "UNL", "NO3", "SCN", "IMD", "URE", "BCT", "CO3", "TLA", "TAR", "MAL", "SUC", "GLC",
        "GAL", "MAN", "NAG", "BMA", "FUC", "SIA", "NHE", "HEP", "POP", "PE4", "1PE", "P6G",
    }
)

# Strict regexes for ChEMBL comment/text_value parsing: NEGATIONS ALWAYS FIRST!
_NEGATED_OUTCOME_RE = re.compile(
    r"(?i)\b(?:not\s+active|inactive|no\s+activity|no\s+inhibition|no\s+effect|"
    r"no\s+significant(?:\s+activity|\s+inhibition)?|does\s+not\s+inhibit|"
    r"not\s+an?\s+inhibitor|non[- ]?active|ni|none|not\s+inhibit(?:ed|ing)?|inactive\s+at)\b"
)
_INCONCLUSIVE_OUTCOME_RE = re.compile(
    r"(?i)\b(?:inconclusive|not\s+determined|n\.?d\.?|nd|ambiguous|uncertain|weak\s+activity|"
    r"partial\s+curve|autofluorescen\w*|precipitat\w*|insoluble)\b"
)
_POSITIVE_ACTIVE_RE = re.compile(r"(?i)\b(?:active|potent|inhibitor)\b")
_POTENCY_TYPES: frozenset[str] = frozenset({"IC50", "KI", "KD", "EC50", "AC50", "POTENCY"})
_INHIBITION_PCT_TYPES: frozenset[str] = frozenset(
    {"INHIBITION", "% INHIBITION", "INH", "PERCENT INHIBITION", "PCT INHIBITION", "INHIBITION (%)"}
)
_RESIDUAL_ACTIVITY_PCT_TYPES: frozenset[str] = frozenset(
    {
        "ACTIVITY",
        "RESIDUAL ACTIVITY",
        "% RESIDUAL ACTIVITY",
        "% CONTROL",
        "PERCENT CONTROL",
        "% ACTIVITY",
        "REMAINING ACTIVITY",
        "PCT CONTROL",
    }
)
_AGONIST_PCT_TYPES: frozenset[str] = frozenset(
    {
        "EFFICACY",
        "MAX RESPONSE",
        "% AGONIST",
        "AGONIST ACTIVITY",
        "ACTIVATION",
        "% ACTIVATION",
        "RELATIVE ACTIVITY",
        "EFFICACY (%)",
    }
)
_AGONIST_DESC_RE = re.compile(
    r"(?i)\b(?:agonist|transactivation|activation|relative\s+to\s+[\w\-\s]{0,30}(?:agonist|control|reference|9-cis|retinoic|estradiol)|efficacy|stimulat\w*|ec50)\b"
)
_RESIDUAL_DESC_RE = re.compile(r"(?i)\b(?:residual|remaining|inhibit\w*|antagonist)\b")

_VIABILITY_COUNTERSCREEN_RE = re.compile(
    r"(?i)(?:cell\s+viability|\bviability\b|\bcytotoxic\w*\b|\bcell\s+death\b|\bproliferation\b|"
    r"\bcell[- ]health\b|\bcounter\s*-?\s*screen\b|\bautofluorescen\w*\b|\bartifact\b|"
    r"\bcell\s*titer\s*glo\b|\btoxicity\s+control\b)"
)
_MUTANT_TOKEN_RE = re.compile(r"\b([A-Z]\d{2,4}[A-Z])\b")

_UNIPROT_ACC_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
_PDB_CHAIN_RE = re.compile(r"^([0-9][A-Z0-9]{3})(?:_([A-Za-z0-9]+))?$")
_REFSEQ_PROT_RE = re.compile(r"^(?:NP|XP|YP|WP)_\d+(?:\.\d+)?$")

_CONFIRMATORY_RE = re.compile(
    r"(?i)\b(?:ic50|kd|ki|dsf|thermal\s+shift|spr|itc|confirmatory|confirmation|"
    r"validation|dose[\s\-]response|follow[\s\-]?up|orthogonal)\b"
)
_BIOPHYSICAL_RE = re.compile(
    r"(?i)\b(?:dsf|thermal\s+shift|spr|itc|nmr|surface\s+plasmon)\b"
)
_EXPRESSION_HOST_RE = re.compile(
    r"(?i)\b(?:expressed|produced|purified\s+from|cloned|transfected|stably\s+expressed|stably\s+transfected)\s+"
    r"(?:in|into|onto)\s+"
    r"(?:escherichia\s+coli|e\.\s*coli|saccharomyces\s+cerevisiae|yeast|pichia|sf9|baculovirus|insect|bacillus|"
    r"mouse\s+fibroblast(?:\s*\([^)]*\))?|chinese\s+hamster\s+ovary(?:\s*\([^)]*\))?|cho(?:[-\s]?k1)?|hek\s*293|cos[-\s]?\d*|ltk[-\w]*|mammalian)[^\.;,]*"
)
_NON_HUMAN_DESC_RE = re.compile(
    r"(?i)\b(?:plasmodium|falciparum|p\.\s*falciparum|pfldh|malaria|vivax|berghei|"
    r"trypanosoma|leishmania|cryptosporidium|toxoplasma|escherichia\s+coli|e\.\s*coli|"
    r"staphylococcus|mycobacterium|saccharomyces|drosophila|caenorhabditis|xenopus|"
    r"bovine|porcine|guinea\s+pig|canine|ovine|rhesus\s+monkey|monkey|cynomolgus|macaque|murine|"
    r"(?:rat|mouse|rabbit|hamster)\s+(?:liver|brain|striatum|cortex|hippocamp\w*|cerebell\w*|membrane\w*|homogenate\w*|tissue\w*|heart|muscle|kidney|spleen|lung|enzyme|ldh|kinase|receptor\w*|5-?ht\w*|d\d|opioid)|"
    r"in\s+(?:rat|mouse|rabbit)\b)\b"
)


_INCHIKEY_RE = re.compile(r"\A[A-Z]{14}-[A-Z]{10}-[A-Z]\Z")
_ISO_DATE_PREFIX_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}(?:\Z|[T\s])")


def _parse_iso_date_prefix(raw: Any) -> str | None:
    """Extract and validate a strict calendar `YYYY-MM-DD` date prefix from an ISO string."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not _ISO_DATE_PREFIX_RE.match(s):
        return None
    try:
        return validate_iso_date(s[:10], field_name="release_date")
    except ValueError:
        return None


def _is_bool_like(val: Any) -> bool:
    if isinstance(val, bool):
        return True
    if type(val).__module__ == "numpy" and type(val).__name__ in ("bool", "bool_"):
        return True
    dtype = getattr(val, "dtype", None)
    return getattr(dtype, "kind", None) == "b"


def _normalize_uniprot_id(uniprot_id: Any, *, allow_empty: bool = False) -> str:
    uid = str(uniprot_id or "").strip().upper()
    if not uid and not allow_empty:
        raise ValueError("uniprot_id must be a non-empty UniProt accession.")
    return uid


def _parse_positive_int_id(raw: Any) -> int | None:
    """Parse a strictly positive integer ID (rejects bool, float, ndarray, non-ASCII strings, <= 0)."""
    if raw is None or _is_bool_like(raw) or _is_ndarray_like(raw):
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or not (s.isascii() and s.isdigit()):
            return None
        val = int(s)
        return val if val > 0 else None
    if isinstance(raw, numbers.Integral):
        val = int(raw)
        return val if val > 0 else None
    return None


def _parse_nonneg_int_id(raw: Any) -> int | None:
    """Parse a non-negative integer count/ID (rejects bool, float, ndarray, non-ASCII strings, < 0)."""
    if raw is None or _is_bool_like(raw) or _is_ndarray_like(raw):
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or not (s.isascii() and s.isdigit()):
            return None
        return int(s)
    if isinstance(raw, numbers.Integral):
        val = int(raw)
        return val if val >= 0 else None
    return None


def _extract_pubchem_descr_aid(descr: Mapping[str, Any]) -> int | None:
    """Extract non-negative integer AID from a PubChem `descr` mapping, rejecting booleans and floats."""
    aid_node = descr.get("aid")
    raw_aid: Any = None
    if isinstance(aid_node, Mapping):
        raw_aid = aid_node.get("id")
    elif aid_node is not None and not _is_bool_like(aid_node):
        raw_aid = aid_node
    return _parse_nonneg_int_id(raw_aid)


def _is_valid_pubchem_aid_descr(
    descr: Any,
    expected_aid: int,
    *,
    require_positive: bool = False,
) -> bool:
    """Validate schema of a PubChem AID `descr` dict before caching or reading from `pubchem_aid_descr_v2`."""
    exp_aid = (
        _parse_positive_int_id(expected_aid)
        if require_positive
        else _parse_nonneg_int_id(expected_aid)
    )
    if exp_aid is None or not isinstance(descr, dict):
        return False
    returned_aid = _extract_pubchem_descr_aid(descr)
    if returned_aid is None or returned_aid != exp_aid:
        return False
    if require_positive and returned_aid <= 0:
        return False
    name = descr.get("name")
    if name is not None and not isinstance(name, str):
        return False
    target = descr.get("target")
    if target is not None and not (isinstance(target, list) and all(isinstance(t, dict) for t in target)):
        return False
    description = descr.get("description")
    if description is not None and not (
        isinstance(description, list) and all(isinstance(x, str) for x in description)
    ):
        return False
    protocol = descr.get("protocol")
    if protocol is not None and not (
        isinstance(protocol, list) and all(isinstance(x, str) for x in protocol)
    ):
        return False
    aid_source = descr.get("aid_source")
    if aid_source is not None:
        if not isinstance(aid_source, dict):
            return False
        db = aid_source.get("db")
        if db is not None:
            if not isinstance(db, dict):
                return False
            db_name = db.get("name")
            if db_name is not None and not isinstance(db_name, str):
                return False
            src_id = db.get("source_id")
            if src_id is not None:
                if not isinstance(src_id, dict):
                    return False
                src_str = src_id.get("str")
                if src_str is not None and not isinstance(src_str, str):
                    return False
    return True


def _parse_smiles_with_inchikey(raw_smiles: str) -> tuple[Chem.Mol | None, str | None]:
    """Parse SMILES with RDKit and return `(mol, valid_27char_inchikey_or_None)`."""
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return None, None
    ik = (Chem.MolToInchiKey(mol) or "").strip().upper()
    return mol, (ik if _INCHIKEY_RE.fullmatch(ik) else None)


def _is_valid_rcsb_cocrystal_cache_payload(cached: Any) -> bool:
    """Validate `rcsb_cocrystals_v6` payload schema and per-row invariants on cache read."""
    if not isinstance(cached, dict):
        return False
    ligs = cached.get("ligands")
    nondrugs = cached.get("common_nondrug_ligands")
    if not isinstance(ligs, list) or not isinstance(nondrugs, list):
        return False
    if _parse_strict_nonneg_int(cached.get("entries_checked")) is None:
        return False

    for row in ligs:
        if not isinstance(row, dict):
            return False
        pid = row.get("pdb_id")
        cid = row.get("ccd_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        has_valid_ik = False
        if ik is not None:
            if not isinstance(ik, str):
                return False
            ik_s = ik.strip().upper()
            if ik_s:
                if not _INCHIKEY_RE.fullmatch(ik_s):
                    return False
                has_valid_ik = True
        if (
            not isinstance(pid, str)
            or not pid.strip()
            or not isinstance(cid, str)
            or not cid.strip()
            or not isinstance(smi, str)
            or not smi.strip()
            or _parse_iso_date_prefix(row.get("release_date")) is None
            or row.get("unresolved_reason") is not None
        ):
            return False
        mol, derived_ik = _parse_smiles_with_inchikey(smi.strip())
        if mol is None or (not has_valid_ik and derived_ik is None):
            return False
        if row.get("disagreement_reason") is not None:
            return False
        if has_valid_ik and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    for row in nondrugs:
        if not isinstance(row, dict):
            return False
        pid = row.get("pdb_id")
        cid = row.get("ccd_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        has_ik = False
        if ik is not None:
            if not isinstance(ik, str):
                return False
            ik_s = ik.strip().upper()
            if ik_s:
                if not _INCHIKEY_RE.fullmatch(ik_s):
                    return False
                has_ik = True
        has_smi = False
        if smi is not None:
            if not isinstance(smi, str):
                return False
            smi_s = smi.strip()
            if smi_s:
                mol, derived_ik = _parse_smiles_with_inchikey(smi_s)
                if mol is None or (not has_ik and derived_ik is None):
                    return False
                has_smi = True
        if (
            not isinstance(pid, str)
            or not pid.strip()
            or not isinstance(cid, str)
            or not cid.strip()
            or not (has_smi or has_ik)
            or _parse_iso_date_prefix(row.get("release_date")) is None
            or row.get("unresolved_reason") is not None
            or row.get("disagreement_reason") is not None
        ):
            return False
        if has_ik and has_smi and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    return True


def _validate_positive_int(value: Any, *, field_name: str) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Invalid {field_name} {value!r}; expected a positive integer.")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"Invalid {field_name} {value!r}; expected >= 1.")
    return iv


def _parse_float(val: Any) -> float | None:
    if val is None or val == "" or _is_bool_like(val) or _is_ndarray_like(val):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_strict_nonneg_int(val: Any) -> int | None:
    """Parse a strict non-negative JSON integer (rejects bool, str, float, None, negative)."""
    if _is_bool_like(val) or not isinstance(val, int) or val < 0:
        return None
    return int(val)


_GTPS_RE = re.compile(
    r"(?i)(?:\[\s*35s\s*\]\s*-?\s*gtp|gtp\s*(?:gamma|γ|g)?\s*s\b|gtp\[s\]|gtp-gamma-s)"
)
_RADIOLIGAND_RE = re.compile(r"(?i)\bradioligand\b")
_MITOGENIC_READOUT_RE = re.compile(
    r"(?i)\b(?:mitogenesis|mitogenic\s+(?:activity|response)|thymidine\s+incorporation|"
    r"incorporation\s+of\s+(?:\[3h\][- ]*)?thymidine)\b"
)
_TRACER_BINDING_RE = re.compile(
    r"(?i)(?:\b(?:displac(?:e|ed|es|ing|ement)|competition\s+binding|competitive\s+binding|"
    r"ligand\s+binding|receptor\s+binding|binding\s+affinity|binding\s+constant|binding\s+activity|"
    r"binding\s+potency|specific\s+binding|affinity\s+(?:for|at|to|towards))\b|"
    r"\b(?:inhibit\w*|antagonis\w*|block\w*)\s+(?:of\s+)?(?:the\s+)?binding\b|"
    r"\b(?:inhibit\w*|antagonis\w*|block\w*)\s+\[\s*(?:3h|125i|14c|35s)\s*\][^\.;]{0,100}\bbinding\b|"
    r"\[\s*(?:3h|125i|14c|35s)\s*\][^\.;]{0,100}\b(?:binding|ligand|labeled|labelled)\b)"
)
_FUNCTIONAL_SIGNALING_RE = re.compile(
    r"(?i)(?:\[\s*35s\s*\]\s*-?\s*gtp|gtp\s*(?:gamma|γ|g)?\s*s\b|gtp\[s\]|gtp-gamma-s|"
    r"\b(?:camp|cyclic\s+amp|adenylyl\s+cyclase|adenylate\s+cyclase|forskolin|"
    r"(?:beta|β)[- ]?arrestin|arrestin\s+recruitment|"
    r"(?:ca2\+|calcium)\s*(?:flux|mobiliz\w*|release|influx|signal\w*|oscillat\w*|transient)|flipr|"
    r"ip1|ip3|inositol\s+phosphate|phosphoinositide|"
    r"electrophysiolog\w*|patch[- ]?clamp|ion\s+current|membrane\s+potential|"
    r"cytokine\s+release|reporter\s+gene|transactivation|transcriptional|"
    r"second\s+messenger|functional\s+(?:assay|inhibition|activity|antagonis\w*|agonis\w*|response))\b)"
)
_FUNCTIONAL_ENZYME_RE = re.compile(
    r"(?i)\b(?:enzyme\s+inhibition|enzymatic|catalytic|substrate\s+turnover|phosphorylat\w*|"
    r"hydrolysis|proteolyt\w*|cleavage|kinase\s+(?:activity|inhibition)|dehydrogenase|oxidoreductase|"
    r"protease|phosphatase|methyltransferase|acetyltransferase|demethylase|deacetylase|"
    r"esterase|isomerase|reductase|synthase|synthetase|polymerase|helicase|ligase|"
    r"transferase|hydrolase|lyase|oxidase|peroxidase|peptidase|endonuclease|nuclease|"
    r"nadh|nadph|nad\+|atp\s+(?:consumption|turnover|hydrolysis))\b"
)
_RECEPTOR_TARGET_RE = re.compile(
    r"(?i)\b(?:receptor|gpcr|5-?ht\d*\w*|dopamine\s+d\d|opioid|adrenergic|muscarinic|histamine\s+h\d|cannabinoid|adenosine\s+a\d)\b"
)
_NUCLEAR_RECEPTOR_RE = re.compile(
    r"(?i)\b(?:nuclear\s+receptor|transactivation|retinoic\s+acid\s+receptor|rxr|ppar|estrogen\s+receptor|androgen\s+receptor|glucocorticoid\s+receptor)\b"
)


def classify_assay_modality_and_eligibility(
    *,
    assay_title: str | None,
    assay_type: str | None = None,
    standard_type: str | None = None,
    assay_organism: str | None = None,
    requested_organism: str = "Homo sapiens",
    has_high_target_conflict: bool = False,
    unverified_due_to_upstream_failure: bool = False,
) -> tuple[AssayModality, str | None, bool, str | None]:
    """Classify assay modality, orthogonal mechanism class, and target-activity eligibility.

    Hard eligibility & modality invariants:
    1. Upstream failure during target-conflict verification -> ineligible (`UNVERIFIED_DUE_TO_UPSTREAM_FAILURE`).
    2. Any unresolved HIGH TargetAnnotationConflict -> ineligible (`high_target_annotation_conflict`).
    3. Non-human assay organism or native non-human tissue/homogenate when human target requested ->
       ineligible (`non_human_assay_organism_or_tissue`), while preserving cloned/recombinant human
       proteins expressed in standard host cell lines (CHO, HEK, mouse fibroblast, E. coli, yeast, Sf9).
    4. Cell-viability / cytotoxicity / counter-screen / artifact-profiling assays -> ineligible
       (`viability_or_counterscreen_assay`). They can NEVER vote for `CONFIRMED_ACTIVE`.
    5. Radioligand / tracer / competition binding is evaluated BEFORE cellular or agonist/antagonist
       keyword rules: a `[3H]`/`[125I]`/`[14C]` displacement or binding experiment in whole CHO/HEK/LtK-
       cells or mentioning a tracer antagonist measures physical binding (`direct_biophysical_binding`),
       with separate handling for functional GTPγS and thymidine incorporation endpoints.
    6. Separate orthogonal mechanism classes (agonist vs antagonist, endonuclease vs redox vs binding,
       and mutant constructs like T315I / C113A vs WT) with word-boundary biophysical regexes
       (preventing `FITC` from matching `ITC`!).
    """
    text = str(assay_title or "").strip()
    low = text.lower()
    stype = str(standard_type or "").strip().upper()
    atype = str(assay_type or "").strip().upper()
    req_org = requested_organism.strip().lower()

    if unverified_due_to_upstream_failure:
        return ("unspecified", "unverified", False, "UNVERIFIED_DUE_TO_UPSTREAM_FAILURE")

    if has_high_target_conflict:
        return ("off_target_selectivity", "conflicting_target", False, "high_target_annotation_conflict")

    # Organism/tissue check: block parasite and native non-human tissue/homogenate assays
    # (e.g., bovine hippocampus, rat striatum, porcine receptor, PfLDH) while allowing
    # cloned/recombinant human proteins expressed in E. coli / yeast / Sf9 / CHO / HEK / LtK- hosts!
    if req_org == "homo sapiens":
        a_org = str(assay_organism or "").strip().lower()
        if a_org and a_org not in ("homo sapiens", "human"):
            return ("off_target_selectivity", "non_human", False, f"non_human_assay_organism:{assay_organism}")
        text_no_host = _EXPRESSION_HOST_RE.sub("", text)
        if _NON_HUMAN_DESC_RE.search(text_no_host) and "human" not in low:
            return ("off_target_selectivity", "non_human", False, "non_human_assay_organism_or_tissue")

    if _VIABILITY_COUNTERSCREEN_RE.search(text):
        return ("counterscreen_viability_toxicity", "viability", False, "viability_or_counterscreen_assay")

    has_gtps_signaling = bool(_GTPS_RE.search(text))
    has_functional_signaling = has_gtps_signaling or bool(_FUNCTIONAL_SIGNALING_RE.search(text))
    has_functional_enzyme = bool(_FUNCTIONAL_ENZYME_RE.search(text))
    # In functional mitogenesis assays the label can describe a DNA synthesis
    # tracer. Only discount the generic term. Explicit binding evidence still wins.
    radioligand = bool(_RADIOLIGAND_RE.search(text))
    if radioligand and atype == "F" and _MITOGENIC_READOUT_RE.search(text) and re.search(r"\bthymidine\b", low):
        radioligand = False
    is_tracer_or_competition_binding = (
        (radioligand or bool(_TRACER_BINDING_RE.search(text)))
        and not has_functional_signaling
        and not has_functional_enzyme
    )
    is_biophysical_binding = (
        stype == "KD" or bool(_BIOPHYSICAL_RE.search(text)) or is_tracer_or_competition_binding
    )
    is_ambiguous_receptor_binding_type = (
        atype == "B"
        and bool(_RECEPTOR_TARGET_RE.search(text))
        and not bool(_NUCLEAR_RECEPTOR_RE.search(text))
        and not has_functional_signaling
        and not has_functional_enzyme
    )

    # Detect explicit point-mutant constructs (e.g. ABL1 T315I, PIN1 C113A) while evaluating
    # biophysical / radioligand binding BEFORE generic agonist/antagonist or cellular keywords!
    mut_match = _MUTANT_TOKEN_RE.search(text)
    if mut_match and mut_match.group(1) not in {"H2O2", "IC50", "EC50", "AC50"}:
        mech = f"mutant:{mut_match.group(1)}"
    elif "mutant" in low:
        mech = "mutant"
    elif is_biophysical_binding:
        mech = "biophysical_binding"
    elif "antagonist" in low:
        mech = "antagonist"
    elif (
        "agonist" in low
        or "transactivation" in low
        or stype in _AGONIST_PCT_TYPES
        or (stype == "EC50" and not bool(_RESIDUAL_DESC_RE.search(text)))
        or (bool(_AGONIST_DESC_RE.search(text)) and not bool(_RESIDUAL_DESC_RE.search(text)))
    ):
        mech = "agonist"
    elif "redox" in low and "endonuclease" not in low:
        mech = "redox"
    elif "endonuclease" in low or "nuclease" in low or "ap site" in low or "ape1" in low:
        mech = "endonuclease"
    else:
        mech = "inhibition"

    # Preserve construct identity in mech while classifying the measured endpoint independently.
    if is_biophysical_binding:
        modality: AssayModality = "direct_biophysical_binding"
    elif is_ambiguous_receptor_binding_type:
        modality = "unspecified"
    elif mech in ("agonist", "antagonist"):
        modality = "functional_agonist_antagonist"
    elif (
        atype == "F"
        or has_functional_signaling
        or re.search(r"(?i)\b(?:cell|cells|cellular|hela|hek293|mcf-?7|mda-mb)\b", text)
    ):
        modality = "cellular_phenotypic"
    elif not text:
        modality = "unspecified"
    else:
        modality = "direct_biochemical_inhibition"

    return (modality, mech, True, None)


_ALPHASCREEN_READOUT_RE = re.compile(
    r"(?i)\b(?:alphascreen|alphalisa|alpha\s*screen|alpha\s*lisa|alpha\s*assay|truhits?|omnibeads?|singlet\s+oxygen|donor\s+and\s+acceptor\s+beads?)\b"
)
_ALPHASCREEN_HISTORY_CLAUSE_RE = re.compile(
    r"(?i)\b(?:confirm(?:ing|ation|atory|ed)?|follow[- ]?up|validat(?:ing|ion|ed)?|orthogon\w*|re-?test\w*|identified\s+in|discovered\s+in|hits?\s+(?:from|in))\b[^.;]*\b(?:alphascreen|alphalisa|alpha\s*screen|alpha\s*lisa)\b"
)
_TR_FRET_READOUT_RE = re.compile(
    r"(?i)\b(?:tr-?fret|htrf|lanthascreen|lance\s+ultra|time[- ]resolved\s+fluorescence|fret)\b"
)
_LUCIFERASE_READOUT_RE = re.compile(
    r"(?i)\b(?:luciferase|kinase[- ]glo|celltiter[- ]glo|luminescen\w*|bioluminescen\w*|bret)\b"
)
_RADIOMETRIC_LCMS_READOUT_RE = re.compile(
    r"(?i)(?:\[(?:3h|14c|33p|32p|125i)\]|\b(?:lc[- ]?ms(?:/ms)?|mass\s+spectrometr\w*|rapidfire|radiometric|radioligand|scintillation|spa|hplc|nmr)\b)"
)
_LABEL_FREE_READOUT_RE = re.compile(
    r"(?i)\b(?:spr|surface\s+plasmon|itc|isothermal\s+titration|mst|microscale\s+thermophoresis|bli|biolayer|dsf|thermal\s+shift)\b"
)
_FLUOR_READOUT_RE = re.compile(
    r"(?i)\b(?:fluorescen\w*|fluorometr\w*|fluorogenic|amc|rhodamine|coumarin|nadh|nadph|fp|fluorescence\s+polarization)\b"
)
_ABSORBANCE_READOUT_RE = re.compile(
    r"(?i)\b(?:absorbance|colorimetric|spectrophotometr\w*|uv[- ]vis|optical\s+density|od\d{3}|nitrocefin|ellman)\b"
)
_CELLULAR_READOUT_RE = re.compile(
    r"(?i)\b(?:cytotoxic\w*|viability|cell\s+proliferation|mtt|mts|alamar\s+blue|resazurin|reporter\s+gene)\b"
)


def detect_assay_readout_technology(
    assay_title: str | None,
    *,
    assay_description: str | None = None,
    standard_type: str | None = None,
    comment: str | None = None,
) -> AssayReadoutTechnology:
    """Classify the experimental readout technology from assay title/description/protocol text."""
    blob = " ".join(
        str(x) for x in (assay_title or "", assay_description or "", comment or "") if x
    ).strip()
    if not blob:
        stype = str(standard_type or "").strip().upper()
        if stype == "KD":
            return "LABEL_FREE_BIOPHYSICAL"
        return "UNSPECIFIED"

    # Strip confirmatory history references to an upstream AlphaScreen screen before checking readouts
    # (e.g., "HTRF assay confirming hits identified in AlphaScreen" -> TR_FRET_HTRF, not ALPHASCREEN).
    primary_blob = _ALPHASCREEN_HISTORY_CLAUSE_RE.sub("", blob)
    if _ALPHASCREEN_READOUT_RE.search(primary_blob):
        return "ALPHASCREEN_ALPHALISA"
    if _RADIOMETRIC_LCMS_READOUT_RE.search(blob):
        return "RADIOMETRIC_OR_LCMS_ORTHOGONAL"
    if _LABEL_FREE_READOUT_RE.search(blob):
        return "LABEL_FREE_BIOPHYSICAL"
    if _TR_FRET_READOUT_RE.search(blob):
        return "TR_FRET_HTRF"
    if _LUCIFERASE_READOUT_RE.search(blob):
        return "LUCIFERASE_REPORTER"
    if _ABSORBANCE_READOUT_RE.search(blob) and not re.search(r"(?i)\bfluorescen\w*\b", blob):
        return "ABSORBANCE_COLORIMETRIC"
    if _FLUOR_READOUT_RE.search(blob):
        return "FLUORESCENCE_UV_VIS"
    if _ABSORBANCE_READOUT_RE.search(blob):
        return "ABSORBANCE_COLORIMETRIC"
    if _CELLULAR_READOUT_RE.search(blob):
        return "CELLULAR_VIABILITY_OR_REPORTER"
    if _ALPHASCREEN_READOUT_RE.search(blob):
        return "ALPHASCREEN_ALPHALISA"
    return "UNSPECIFIED"


def build_readout_interference_advisory(
    evidence_records: Sequence[AssayEvidenceItem],
    interference: InterferenceProfile | None,
) -> ReadoutInterferenceAdvisory:
    """Generate a contextual readout-interference advisory (never auto-deletes hits).

    Strict v0.4.0 guarantees:
    - An `UNSPECIFIED`-readout positive (e.g., protocol-free BindingDB row) NEVER clears or
      downgrades an AlphaScreen advisory to `NONE`.
    - Only `EXACT_STEREO` or `SINGLE_API_SALT_OR_SOLVATE` counter-screen records count toward
      exact-compound AlphaScreen status (a tested-clean stereoisomer NEVER suppresses unverified status).
    - Distinguishes exact `ACTIVE_INTERFERENCE` hits from `INCONCLUSIVE_INTERFERENCE` hits, preserves
      counter-screen alerts even when orthogonal positives exist, and reports exact deck coverage (`k/8`).
    """
    pos_eligible = [
        r
        for r in evidence_records
        if not r.is_mirror_duplicate
        and r.eligible_for_target_activity
        and r.outcome.lower() == "active"
    ]
    readouts = sorted({r.readout_technology for r in pos_eligible if r.readout_technology != "UNSPECIFIED"})
    if not readouts and pos_eligible:
        readouts = ["UNSPECIFIED"]

    exact_tiers = {"EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"}
    active_aids: list[int] = []
    inconclusive_aids: list[int] = []
    clean_aids: list[int] = []
    stereo_only_clean_aids: list[int] = []
    if interference is not None:
        all_flagged = list(interference.active_interference_hits) + list(interference.inconclusive_interference_hits)
        if not all_flagged and interference.hits:
            all_flagged = list(interference.hits)
        active_aids = sorted(
            {
                h.assay_aid
                for h in all_flagged
                if h.mechanism in ALPHASCREEN_MECHANISMS
                and h.hit_status == "ACTIVE_INTERFERENCE"
                and h.relationship in exact_tiers
            }
        )
        inconclusive_aids = sorted(
            {
                h.assay_aid
                for h in all_flagged
                if h.mechanism in ALPHASCREEN_MECHANISMS
                and h.hit_status == "INCONCLUSIVE_INTERFERENCE"
                and h.relationship in exact_tiers
                and h.assay_aid not in active_aids
            }
        )
        clean_aids = sorted(
            {
                h.assay_aid
                for h in interference.tested_clean_inactive
                if h.mechanism in ALPHASCREEN_MECHANISMS
                and h.relationship in exact_tiers
            }
        )
        stereo_only_clean_aids = sorted(
            {
                h.assay_aid
                for h in interference.tested_clean_inactive
                if h.mechanism in ALPHASCREEN_MECHANISMS
                and h.relationship == "STEREOISOMER_OR_RACEMATE"
                and h.assay_aid not in clean_aids
            }
        )

    total_as_aids = len(ALPHASCREEN_COUNTER_SCREEN_AIDS)
    tested_as_count = len(set(active_aids) | set(inconclusive_aids) | set(clean_aids))
    cov_clause = f"AlphaScreen counter-screen coverage: {tested_as_count}/{total_as_aids} AIDs tested for exact compound."

    has_alphascreen_pos = any(r.readout_technology == "ALPHASCREEN_ALPHALISA" for r in pos_eligible)
    verified_orthogonal_pos = [
        r for r in pos_eligible if r.readout_technology not in ("ALPHASCREEN_ALPHALISA", "UNSPECIFIED")
    ]
    has_unspecified_pos = any(r.readout_technology == "UNSPECIFIED" for r in pos_eligible)
    alphascreen_without_orthogonal = has_alphascreen_pos and not verified_orthogonal_pos

    status: AlphaScreenAdvisoryStatus = "NONE"
    msg = ""
    if alphascreen_without_orthogonal:
        unspec_note = (
            " Additional unspecified-readout record(s) (e.g., protocol-free database rows) do not establish orthogonal confirmation."
            if has_unspecified_pos
            else ""
        )
        if active_aids:
            status = "ALPHASCREEN_COUNTER_SCREEN_HIT"
            msg = (
                f"Positive evidence relies on AlphaScreen/AlphaLISA without verified orthogonal readout AND this compound "
                f"triggered AlphaScreen counter-screen(s) AID {active_aids}; orthogonal confirmation (e.g., TR-FRET, SPR, "
                f"or LC-MS) is required before trusting target activity. Hits preserved (not auto-deleted).{unspec_note} {cov_clause}"
            )
        elif inconclusive_aids:
            status = "ALPHASCREEN_UNVERIFIED_READOUT"
            msg = (
                f"Positive evidence relies on AlphaScreen/AlphaLISA without verified orthogonal readout and returned only "
                f"inconclusive AlphaScreen counter-screen result(s) AID {inconclusive_aids}; verify orthogonally.{unspec_note} {cov_clause}"
            )
        elif not clean_aids:
            status = "ALPHASCREEN_UNVERIFIED_READOUT"
            stereo_note = (
                f" Only a different stereoisomer/racemate was tested clean in AID {stereo_only_clean_aids}, which does not clear exact-stereo risk."
                if stereo_only_clean_aids
                else ""
            )
            msg = (
                f"Positive evidence relies on AlphaScreen/AlphaLISA with no exact-compound tested-clean "
                f"TruHits/biotin/tag-capture counter-screen record in checked sources; verify orthogonally.{stereo_note}{unspec_note} {cov_clause}"
            )
        else:
            msg = (
                f"AlphaScreen positive evidence has exact-compound tested-clean AlphaScreen counter-screen record(s) "
                f"AID {clean_aids} (zero active/inconclusive AlphaScreen counter-screens).{unspec_note} {cov_clause}"
            )
    elif active_aids:
        status = (
            "ALPHASCREEN_COUNTER_SCREEN_HIT_WITH_ORTHOGONAL_SUPPORT"
            if verified_orthogonal_pos
            else "ALPHASCREEN_COUNTER_SCREEN_HIT"
        )
        msg = (
            f"Compound triggered exact-compound AlphaScreen counter-screen(s) AID {active_aids}; "
            f"{'verified non-AlphaScreen orthogonal target evidence is also present.' if verified_orthogonal_pos else 'review readout specificity.'} {cov_clause}"
        )

    return ReadoutInterferenceAdvisory(
        status=status,
        primary_readout_technologies=readouts,
        alphascreen_only_positive_evidence=alphascreen_without_orthogonal,
        flagged_counter_screen_aids=active_aids,
        inconclusive_counter_screen_aids=inconclusive_aids,
        tested_clean_alphascreen_aids=clean_aids,
        alphascreen_counter_screens_tested=tested_as_count,
        alphascreen_counter_screens_total=total_as_aids,
        message=msg,
    )


def parse_chembl_activity_outcome(
    *,
    activity_comment: str | None,
    standard_type: str | None,
    standard_relation: str | None,
    ac50_um: float | None,
    pchembl_value: float | None = None,
    data_validity_comment: str | None = None,
    is_qhts: bool = False,
    standard_value: float | None = None,
    standard_units: str | None = None,
    is_confirmatory: bool = False,
    text_value: str | None = None,
    standard_text_value: str | None = None,
    assay_description: str | None = None,
) -> str:
    """Strictly parse ChEMBL activity outcome with zero substring/polarity/inequality traps.

    Evaluation priority:
    1. Negation regex across `activity_comment`, `text_value`, and `standard_text_value` -> `Inactive`.
    2. Single-point `%` readouts split cleanly across 3 polarities:
       - `% Agonist / Activation / Efficacy` (or `Activity %` in agonist context): >=50% non-censored -> `Active`.
       - `% Inhibition`: <25% (or `<=30%` upper bound) -> `Inactive`; `<` with >=50% -> `Inconclusive`;
         >=50% non-censored -> `Active` only if confirmatory or comment-confirmed.
       - `% Residual Activity / % Control`: >75% -> `Inactive`; `>` with <=50% -> `Inconclusive`;
         <=50% non-censored -> `Active` only if confirmatory or comment-confirmed.
    3. Potency inequalities:
       - Lower bounds (`>`, `>=`) NEVER classify as `Active`: `>= 10 µM` -> `Inactive`; `< 10 µM` -> `Inconclusive`.
       - Wide upper bounds (`<`, `<=` with `ac50_um > 30 µM`, e.g., `IC50 < 100 µM`) -> `Inconclusive`
         (can include submicromolar potency; NEVER `Inactive`!).
    4. Explicit inconclusive / data validity warning -> `Inconclusive`.
    5. Confirmed positive via `pchembl_value >= 5.0`, non-censored potency `<= 30 µM`, or non-negated `Active`.
    6. Large exact/lower-bound potency `> 50 µM` (`rel in ("", "=", ">", ">=")`) -> `Inactive`.
    """
    ac50_um = _parse_float(ac50_um)
    pchembl_value = _parse_float(pchembl_value)
    standard_value = _parse_float(standard_value)
    comment_parts = [
        str(x).strip()
        for x in (activity_comment, text_value, standard_text_value)
        if x is not None and str(x).strip()
    ]
    comment = "; ".join(comment_parts)
    rel = str(standard_relation or "").strip()
    stype = str(standard_type or "").strip().upper()
    units = str(standard_units or "").strip()
    desc = str(assay_description or "")

    # 1. Explicit negation FIRST across comment, text_value, and standard_text_value
    if comment and _NEGATED_OUTCOME_RE.search(comment):
        return "Inactive"

    # 2. Single-point percentage readouts (Agonist vs Inhibition vs Residual Activity)
    is_pct_readout = standard_value is not None and (units == "%" or (units == "" and "%" in stype))
    if is_pct_readout and standard_value is not None:
        if comment and _INCONCLUSIVE_OUTCOME_RE.search(comment):
            return "Inconclusive"
        if data_validity_comment and str(data_validity_comment).strip():
            return "Inconclusive"

        is_agonist_pct = stype in _AGONIST_PCT_TYPES or (
            stype in {"ACTIVITY", "% ACTIVITY"}
            and bool(_AGONIST_DESC_RE.search(desc))
            and not bool(_RESIDUAL_DESC_RE.search(desc))
        )
        if is_agonist_pct:
            if rel in ("<", "<="):
                return "Inactive" if standard_value <= 30.0 else "Inconclusive"
            if standard_value < 25.0 and rel in ("", "="):
                return "Inactive"
            if standard_value < 50.0:
                return "Inconclusive"
            # >= 50% agonist response relative to reference agonist (e.g., 117% on RXRa)
            return "Active"

        if stype in _INHIBITION_PCT_TYPES:
            if rel in ("<", "<="):
                return "Inactive" if standard_value <= 30.0 else "Inconclusive"
            if rel in ("", "=") and standard_value < 25.0:
                return "Inactive"
            if standard_value < 50.0:
                return "Inconclusive"
            if rel in ("", "=", ">", ">=") and (is_confirmatory or (comment and _POSITIVE_ACTIVE_RE.search(comment))):
                return "Active"
            return "Inconclusive"

        if stype in _RESIDUAL_ACTIVITY_PCT_TYPES:
            # Inverted polarity: high residual activity means NO inhibition; `>` is unfavorable for activity!
            if rel in (">", ">="):
                return "Inactive" if standard_value > 75.0 else "Inconclusive"
            if rel in ("", "=") and standard_value > 75.0:
                return "Inactive"
            if standard_value > 50.0:
                return "Inconclusive"
            if rel in ("", "=", "<", "<=") and (is_confirmatory or (comment and _POSITIVE_ACTIVE_RE.search(comment))):
                return "Active"
            return "Inconclusive"

    # 3. Censored greater-than potency relations NEVER count as Active!
    if rel in (">", ">="):
        if ac50_um is not None and ac50_um >= 10.0:
            return "Inactive"
        return "Inconclusive"

    # Wide upper-bound inequalities like `IC50 < 100 uM` cannot prove Active OR Inactive!
    if rel in ("<", "<=") and ac50_um is not None and ac50_um > 30.0 and stype in _POTENCY_TYPES:
        return "Inconclusive"

    # 4. Explicit inconclusive / undetermined / data validity warning
    if comment and _INCONCLUSIVE_OUTCOME_RE.search(comment):
        return "Inconclusive"
    if data_validity_comment and str(data_validity_comment).strip():
        return "Inconclusive"

    # 5. Positive active check (only non-censored measurements or explicit non-negated Active)
    if pchembl_value is not None and pchembl_value >= 5.0 and rel in ("", "=", "<", "<="):
        return "Active"
    if (
        ac50_um is not None
        and ac50_um > 0
        and ac50_um <= 30.0
        and stype in _POTENCY_TYPES
        and rel in ("", "=", "<", "<=")
        and not is_qhts
    ):
        return "Active"
    if comment and _POSITIVE_ACTIVE_RE.search(comment):
        return "Active"

    # 6. Large EXACT or lower-bound IC50/Ki > 50 uM without positive comment -> Inactive (NEVER for `<`!)
    if ac50_um is not None and ac50_um > 50.0 and stype in _POTENCY_TYPES and rel in ("", "=", ">", ">="):
        return "Inactive"

    return "Inconclusive" if is_qhts else "Unspecified"


def _get_uniprot_crossrefs(
    uniprot_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
) -> dict[str, Any] | None:
    """Fetch and cache a UniProt entry's RefSeq accessions, PDB IDs, and gene symbols/synonyms."""
    uid = _normalize_uniprot_id(uniprot_id, allow_empty=True)
    if not uid:
        return None
    cached = cache.get_json("uniprot_xrefs_v2", uid)
    if (
        isinstance(cached, dict)
        and str(cached.get("uniprot_id") or "").strip().upper() == uid
        and isinstance(cached.get("gene_names"), list)
        and all(isinstance(x, str) for x in cached["gene_names"])
        and isinstance(cached.get("refseq_proteins"), list)
        and all(isinstance(x, str) for x in cached["refseq_proteins"])
        and isinstance(cached.get("pdb_ids"), list)
        and all(isinstance(x, str) for x in cached["pdb_ids"])
    ):
        return cached

    ur = http_get_json_resilient(client, f"{UNIPROT_BASE}/{uid}.json", retries=2)
    if not ur.ok or not isinstance(ur.data, dict):
        return None
    primary = str(ur.data.get("primaryAccession") or "").strip().upper()
    raw_secondary = ur.data.get("secondaryAccessions")
    if raw_secondary is not None and not isinstance(raw_secondary, list):
        return None
    secondary = {
        str(a).strip().upper()
        for a in (raw_secondary or [])
        if isinstance(a, str) and a.strip()
    }
    if not primary or (uid != primary and uid not in secondary):
        return None

    raw_genes = ur.data.get("genes")
    if raw_genes is not None and not isinstance(raw_genes, list):
        return None
    gene_names: list[str] = []
    for g in raw_genes or []:
        if not isinstance(g, dict):
            continue
        gn_obj = g.get("geneName")
        gn = gn_obj.get("value") if isinstance(gn_obj, dict) else None
        if gn and str(gn).upper() not in gene_names:
            gene_names.append(str(gn).upper())
        raw_syns = g.get("synonyms")
        if isinstance(raw_syns, list):
            for syn in raw_syns:
                if not isinstance(syn, dict):
                    continue
                sv = syn.get("value")
                if sv and str(sv).upper() not in gene_names:
                    gene_names.append(str(sv).upper())

    raw_xrefs = ur.data.get("uniProtKBCrossReferences")
    if raw_xrefs is not None and not isinstance(raw_xrefs, list):
        return None
    refseqs: list[str] = []
    pdb_ids: list[str] = []
    for xr in raw_xrefs or []:
        if not isinstance(xr, dict):
            continue
        db = xr.get("database")
        xid = str(xr.get("id") or "")
        if db == "RefSeq" and xid.startswith(("NP_", "XP_", "YP_", "WP_")):
            refseqs.append(xid.split(".")[0].upper())
        elif db == "PDB" and len(xid) == 4:
            pdb_ids.append(xid.upper())

    pdesc = ur.data.get("proteinDescription")
    rec_name = pdesc.get("recommendedName") if isinstance(pdesc, dict) else None
    full_name_obj = rec_name.get("fullName") if isinstance(rec_name, dict) else None
    raw_full_name = full_name_obj.get("value") if isinstance(full_name_obj, dict) else None
    full_name = str(raw_full_name) if isinstance(raw_full_name, str) and raw_full_name.strip() else None
    payload = {
        "uniprot_id": uid,
        "full_name": full_name,
        "gene_names": gene_names,
        "refseq_proteins": sorted(set(refseqs)),
        "pdb_ids": sorted(set(pdb_ids)),
    }
    cache.set_json("uniprot_xrefs_v2", uid, payload)
    return payload


def _resolve_deposited_accession_to_uniprot(
    dep_acc: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[list[str], str | None, FailedQueryRecord | None]:
    """Fail-closed resolution of deposited PubChem target accession (UniProt, PDB_chain, RefSeq) to UniProt ID(s).

    v0.3.1a1 fail-closed rules:
    - Non-existent PDB chain IDs (e.g. `1IVO_Z`) NEVER fall back to all entry polymers -> return FailedQueryRecord.
    - HTTP 5xx, timeout, or GraphQL HTTP-200 `errors` ALWAYS return a FailedQueryRecord and NEVER cache.
    """
    acc = dep_acc.strip().upper()
    if not acc:
        return [], None, None

    if _UNIPROT_ACC_RE.match(acc):
        return [acc], None, None

    cached = cache.get_json("dep_acc_uniprot_v2", acc)
    if (
        isinstance(cached, dict)
        and isinstance(cached.get("uniprots"), list)
        and cached["uniprots"]
        and all(isinstance(u, str) and u.strip() for u in cached["uniprots"])
        and (cached.get("gene_label") is None or isinstance(cached.get("gene_label"), str))
    ):
        return [u.strip().upper() for u in cached["uniprots"]], cached.get("gene_label"), None

    uniprots: list[str] = []
    gene_label: str | None = None

    # Case 1: PDB chain accession (e.g., 2O23_B, 1IVO_B) -> RCSB GraphQL exact chain UniProt mapping
    m_pdb = _PDB_CHAIN_RE.match(acc)
    if m_pdb:
        pdb_id = m_pdb.group(1).upper()
        chain_id = m_pdb.group(2)
        gr = http_post_json_resilient(
            client,
            RCSB_GRAPHQL_URL,
            {"query": _RCSB_ENTRY_UNIPROT_GQL, "variables": {"id": pdb_id}},
            retries=2,
        )
        if not gr.ok or not isinstance(gr.data, dict):
            return (
                [],
                None,
                FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error=gr.error or "graphql_failed"),
            )
        raw_errs = gr.data.get("errors")
        if raw_errs:
            if isinstance(raw_errs, list):
                err_msg = "; ".join(
                    str(e.get("message") if isinstance(e, dict) and e.get("message") else e)
                    for e in raw_errs
                )[:250]
            else:
                err_msg = str(raw_errs)[:250]
            return (
                [],
                None,
                FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error=f"graphql_error:{err_msg}"),
            )
        gdata = gr.data.get("data")
        entry = gdata.get("entry") if isinstance(gdata, dict) else None
        if not isinstance(entry, dict):
            return (
                [],
                None,
                FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error=f"pdb_entry_not_found:{pdb_id}"),
            )
        raw_entities = entry.get("polymer_entities")
        if raw_entities is not None and not isinstance(raw_entities, list):
            return (
                [],
                None,
                FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error="malformed_polymer_entities"),
            )
        entities = [e for e in (raw_entities or []) if isinstance(e, dict)]
        matched_entities = []
        if chain_id:
            for ent in entities:
                cids = ent.get("rcsb_polymer_entity_container_identifiers")
                if not isinstance(cids, dict):
                    continue
                raw_asym = cids.get("auth_asym_ids")
                if not isinstance(raw_asym, list):
                    continue
                asym = [str(c).upper() for c in raw_asym if isinstance(c, str) and c.strip()]
                if chain_id.upper() in asym:
                    matched_entities.append(ent)
            # CRITICAL FAIL-CLOSED: If explicit chain_id does not exist in entry, NEVER fall back to all polymers!
            if not matched_entities:
                return (
                    [],
                    None,
                    FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error=f"chain_not_found:{acc}"),
                )
        else:
            matched_entities = entities
        for ent in matched_entities:
            cids = ent.get("rcsb_polymer_entity_container_identifiers")
            if not isinstance(cids, dict):
                continue
            raw_refs = cids.get("reference_sequence_identifiers")
            if not isinstance(raw_refs, list):
                continue
            for ref in raw_refs:
                if (
                    isinstance(ref, dict)
                    and str(ref.get("database_name") or "").lower() == "uniprot"
                    and ref.get("database_accession")
                ):
                    u = str(ref["database_accession"]).strip().upper()
                    if u and u not in uniprots:
                        uniprots.append(u)
        if uniprots:
            cache.set_json("dep_acc_uniprot_v2", acc, {"uniprots": uniprots, "gene_label": gene_label})
            return uniprots, gene_label, None
        return (
            [],
            None,
            FailedQueryRecord(source="rcsb_graphql", endpoint=acc, error=f"no_uniprot_ref_for_chain:{acc}"),
        )

    # Case 2: RefSeq protein accession (e.g., NP_000851.1) -> UniProt REST xref search
    if _REFSEQ_PROT_RE.match(acc):
        acc_base = acc.split(".")[0]
        ur = http_get_json_resilient(
            client,
            f"{UNIPROT_BASE}/search",
            params={"query": f"xref:refseq-{acc_base}", "format": "json", "size": 5},
            retries=2,
        )
        if not ur.ok or not isinstance(ur.data, dict):
            return (
                [],
                None,
                FailedQueryRecord(source="uniprot_refseq", endpoint=acc, error=ur.error or "refseq_lookup_failed"),
            )
        raw_results = ur.data.get("results")
        if raw_results is not None and not isinstance(raw_results, list):
            return (
                [],
                None,
                FailedQueryRecord(
                    source="uniprot_refseq", endpoint=acc, error="malformed_uniprot_search_results"
                ),
            )
        for item in raw_results or []:
            if not isinstance(item, dict):
                continue
            pa = str(item.get("primaryAccession") or "").strip().upper()
            if pa and pa not in uniprots:
                uniprots.append(pa)
            if not gene_label:
                genes = item.get("genes")
                if isinstance(genes, list) and genes and isinstance(genes[0], dict):
                    gn_obj = genes[0].get("geneName")
                    if isinstance(gn_obj, dict) and gn_obj.get("value"):
                        gene_label = str(gn_obj["value"])
        if uniprots:
            cache.set_json("dep_acc_uniprot_v2", acc, {"uniprots": uniprots, "gene_label": gene_label})
            return uniprots, gene_label, None
        return (
            [],
            None,
            FailedQueryRecord(source="uniprot_refseq", endpoint=acc, error=f"refseq_unmapped:{acc}"),
        )

    return uniprots, gene_label, None


_GREEK_CHAR_TO_WORD: dict[str, str] = {
    "α": "alpha",
    "Α": "alpha",
    "β": "beta",
    "Β": "beta",
    "γ": "gamma",
    "Γ": "gamma",
    "δ": "delta",
    "Δ": "delta",
    "ε": "epsilon",
    "Ε": "epsilon",
}
_GREEK_WORD_TO_LETTER: dict[str, str] = {
    "ALPHA": "A",
    "BETA": "B",
    "GAMMA": "G",
    "DELTA": "D",
    "EPSILON": "E",
}
_GREEK_STEM_STOPWORDS: frozenset[str] = frozenset(
    {
        "OF", "IN", "ON", "TO", "BY", "OR", "AS", "AT", "IS", "AN",
        "FOR", "THE", "AND", "WITH", "FROM", "HUMAN", "MOUSE", "RAT",
        "ASSAY", "HTS", "QHTS", "ANTI", "NON", "SUB", "PRO", "PRE",
    }
)
_DIGIT_GREEK_RE = re.compile(
    r"\b([A-Za-z]{2,})[\s\-]?([0-9]+)\s*[-]?\s*(alpha|beta|gamma|delta|epsilon)\b(?!-[A-Za-z])",
    re.IGNORECASE,
)
_UPPER_GREEK_RE = re.compile(
    r"\b([A-Z]{2,5})\s*[-]?\s*(?i:(alpha|beta|gamma|delta|epsilon))\b(?!-[A-Za-z])"
)
_HYPHEN_ALNUM_GENE_RE = re.compile(r"\b([A-Z]{2,})-([0-9]+[A-Z0-9]*)\b")
_GENE_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"ESR1", "ERA"}),
    frozenset({"ESR2", "ERB"}),
    frozenset({"IKBKB", "IKKB", "IKK2"}),
    frozenset({"CHUK", "IKKA", "IKK1"}),
    frozenset({"MAPK14", "P38A"}),
    frozenset({"MAPK11", "P38B"}),
    frozenset({"PRKCA", "PKCA"}),
    frozenset({"PRKCB", "PKCB"}),
    frozenset({"PRKCD", "PKCD"}),
    frozenset({"PRKCE", "PKCE"}),
    frozenset({"PIK3CA", "PI3KA"}),
    frozenset({"PIK3CB", "PI3KB"}),
    frozenset({"PIK3CG", "PI3KG"}),
    frozenset({"PIK3CD", "PI3KD"}),
    frozenset({"NR1H3", "LXRA"}),
    frozenset({"NR1H2", "LXRB"}),
)
_IGNORE_GENE_TOKENS: frozenset[str] = frozenset(
    {"NAD", "NADH", "NADP", "ATP", "ADP", "DNA", "RNA", "H2O2", "IC50", "EC50", "CHAIN", "HTS", "QHTS"}
)


def _normalize_gene_text_and_greek_tokens(text: str) -> tuple[str, set[str], set[str]]:
    """Normalize Unicode/spelled Greek gene suffixes (`GSK-3 beta` / `GSK3β` -> `GSK3B`) and extract tokens."""
    expanded = "".join(_GREEK_CHAR_TO_WORD.get(ch, ch) for ch in text)
    greek_derived: set[str] = set()

    def _sub_digit_greek(m: re.Match[str]) -> str:
        stem, num, greek = m.group(1).upper(), m.group(2), m.group(3).upper()
        if stem in _GREEK_STEM_STOPWORDS:
            return m.group(0)
        tok = f"{stem}{num}{_GREEK_WORD_TO_LETTER[greek]}"
        greek_derived.add(tok)
        return tok

    def _sub_upper_greek(m: re.Match[str]) -> str:
        stem, greek = m.group(1), m.group(2).upper()
        if stem in _GREEK_STEM_STOPWORDS:
            return m.group(0)
        tok = f"{stem}{_GREEK_WORD_TO_LETTER[greek]}"
        greek_derived.add(tok)
        return tok

    norm = _DIGIT_GREEK_RE.sub(_sub_digit_greek, expanded)
    norm = _UPPER_GREEK_RE.sub(_sub_upper_greek, norm)
    norm = _HYPHEN_ALNUM_GENE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", norm)

    tokens = set(re.findall(r"\b[A-Z]{2,}[0-9]+[A-Z0-9]*\b", norm.upper())) | greek_derived
    return norm, tokens - _IGNORE_GENE_TOKENS, greek_derived - _IGNORE_GENE_TOKENS


def _expand_known_gene_aliases(raw_genes: set[str]) -> set[str]:
    """Normalize gene symbols (including Greek/hyphen forms) and add canonical Greek<->HGNC aliases."""
    out: set[str] = set()
    for g in raw_genes:
        if not g:
            continue
        gu = g.strip().upper()
        out.add(gu)
        _, toks, _ = _normalize_gene_text_and_greek_tokens(g)
        out.update(toks)
        compact = re.sub(r"[\s\-]+", "", gu)
        if compact:
            out.add(compact)
    expanded = set(out)
    for grp in _GENE_ALIAS_GROUPS:
        if expanded & grp:
            expanded.update(grp)
    return expanded


def detect_target_annotation_conflicts(
    aid: int,
    *,
    requested_uniprot: str,
    expected_gene: str | None = None,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[list[TargetAnnotationConflict], FailedQueryRecord | None]:
    """Target-agnostically detect conflicts across ALL deposited targets in a PubChem AID description.

    Fixes v0.2.1 blindspots:
    - Inspects ALL entries in `descr['target']` (not just `targets[0]`, catching CYP2D6 in `AID 1919972`).
    - Resolves PDB chain accessions (`1IVO_B`, `2O23_B`) at chain level instead of short-circuiting on PDB ID.
    """
    uid = _normalize_uniprot_id(requested_uniprot)
    aid_int = _parse_nonneg_int_id(aid)
    if aid_int is None:
        return [], FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error="invalid_pubchem_aid",
        )
    ck = f"aid_descr_v2:{aid_int}"
    raw_cached = cache.get_json("pubchem_aid_descr_v2", ck)
    descr: dict[str, Any] | None = (
        raw_cached if _is_valid_pubchem_aid_descr(raw_cached, aid_int) else None
    )
    if descr is None:
        if aid_int <= 0:
            return [], FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="invalid_pubchem_aid",
            )
        res = http_get_json_resilient(client, f"{PUBCHEM_BASE}/assay/aid/{aid_int}/description/JSON", retries=2)
        if not res.ok or not isinstance(res.data, dict):
            return [], FailedQueryRecord(source="pubchem_aid_description", endpoint=f"AID:{aid_int}", error=res.error or "failed")
        containers = res.data.get("PC_AssayContainer")
        if isinstance(containers, list) and containers and isinstance(containers[0], dict):
            assay_obj = containers[0].get("assay")
            if isinstance(assay_obj, dict) and isinstance(assay_obj.get("descr"), dict):
                descr = assay_obj["descr"]
        elif isinstance(res.data.get("PC_AssayDescription"), dict):
            descr = res.data["PC_AssayDescription"]
        if descr is None:
            return [], FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="unexpected_pubchem_description_schema",
            )
        returned_aid = _extract_pubchem_descr_aid(descr)
        if returned_aid is None or returned_aid <= 0:
            return [], FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="pubchem_aid_missing_id",
            )
        if returned_aid != aid_int:
            return [], FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error=f"pubchem_aid_mismatch:{returned_aid}",
            )
        if not _is_valid_pubchem_aid_descr(descr, aid_int, require_positive=True):
            return [], FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="unexpected_pubchem_description_schema",
            )
        cache.set_json("pubchem_aid_descr_v2", ck, descr)

    title = str(descr.get("name") or f"AID {aid_int}")
    targets = descr.get("target") or []

    req_xrefs = _get_uniprot_crossrefs(uid, client=client, cache=cache)
    conflicts: list[TargetAnnotationConflict] = []
    seen_conflict_keys: set[tuple[str | None, str | None]] = set()
    first_dep_err: FailedQueryRecord | None = None

    # Check 1: Inspect EVERY deposited target entry in `descr['target']`!
    any_dep_matches_req = False
    for t_entry in targets:
        if not isinstance(t_entry, dict):
            continue
        dep_name = str(t_entry.get("name") or "") or None
        mol_id = t_entry.get("mol_id")
        dep_acc: str | None = None
        if isinstance(mol_id, dict):
            dep_acc = str(mol_id.get("protein_accession") or mol_id.get("accession") or "") or None
        elif not _is_bool_like(mol_id) and isinstance(mol_id, (str, int)):
            mol_id_s = str(mol_id).strip()
            if mol_id_s and not (mol_id_s.isascii() and mol_id_s.isdigit()):
                # Plain integer GI/gene_id without protein_accession is not a UniProt/RefSeq/PDB token
                dep_acc = mol_id_s

        if not dep_acc:
            continue

        dep_clean = dep_acc.strip().upper()
        dep_base = dep_clean.split(".")[0]

        # Direct UniProt or RefSeq match to requested UniProt (NEVER short-circuit PDB chains on PDB ID alone!)
        if dep_clean == uid or (req_xrefs and dep_base in req_xrefs.get("refseq_proteins", [])):
            any_dep_matches_req = True
            continue

        resolved_uids, resolved_gene, dep_err = _resolve_deposited_accession_to_uniprot(
            dep_clean, client=client, cache=cache
        )
        if dep_err is not None and first_dep_err is None:
            first_dep_err = dep_err
        if resolved_uids:
            if uid in resolved_uids:
                any_dep_matches_req = True
                continue
            actual_uid = resolved_uids[0]
            if not resolved_gene:
                actual_xrefs = _get_uniprot_crossrefs(actual_uid, client=client, cache=cache)
                if actual_xrefs and actual_xrefs.get("gene_names"):
                    resolved_gene = actual_xrefs["gene_names"][0]
            ck_pair = (dep_acc, actual_uid)
            if ck_pair not in seen_conflict_keys:
                seen_conflict_keys.add(ck_pair)
                gene_desc = f"{resolved_gene} ({actual_uid})" if resolved_gene else actual_uid
                conflicts.append(
                    TargetAnnotationConflict(
                        assay_id=f"AID:{aid}",
                        requested_uniprot=uid,
                        assay_title=title,
                        deposited_target_accession=dep_acc,
                        deposited_target_name=dep_name,
                        chembl_mirror_target=actual_uid,
                        severity="HIGH",
                        message=(
                            f"PubChem AID {aid} is titled '{title}' (requested {uid}), but its deposited "
                            f"protein accession ({dep_acc}) resolves to {gene_desc} rather than {uid}. "
                            "Records from this assay are marked ineligible for target-activity attribution."
                        ),
                    )
                )

    # Check 2: Title explicitly names a different paralog (e.g., ALDH1A2 in title when ALDH1A1 requested),
    # normalizing Greek-letter suffixes (GSK3beta / GSK-3 beta / GSK3β -> GSK3B, ER-beta -> ERB/ESR2,
    # RXR-alpha -> RXRA, IKK-beta -> IKKB/IKBKB) while preserving true paralog mismatches (GSK3A vs GSK3B).
    raw_req_genes = set(req_xrefs.get("gene_names", [])) if req_xrefs else set()
    if expected_gene:
        raw_req_genes.add(expected_gene.upper())
    known_req_genes = _expand_known_gene_aliases(raw_req_genes)
    if not conflicts and known_req_genes:
        _, title_genes, title_greek_tokens = _normalize_gene_text_and_greek_tokens(title)
        # If title contains a closely related numbered or Greek-isoform paralog and NOT our gene!
        req_prefixes = {g[:4] for g in known_req_genes if len(g) >= 4}
        greek_stems = {g[:-1] for g in known_req_genes if len(g) >= 3 and g[-1] in "ABGDE"}
        paralog_in_title = [
            tg
            for tg in title_genes
            if tg not in known_req_genes
            and (
                any(tg.startswith(p) for p in req_prefixes)
                or (tg in title_greek_tokens and len(tg) >= 3 and tg[-1] in "ABGDE" and tg[:-1] in greek_stems)
            )
        ]
        if paralog_in_title and not (known_req_genes & title_genes):
            conflicts.append(
                TargetAnnotationConflict(
                    assay_id=f"AID:{aid}",
                    requested_uniprot=uid,
                    assay_title=title,
                    severity="HIGH",
                    message=(
                        f"PubChem AID {aid} title ('{title}') targets paralog {sorted(paralog_in_title)} "
                        f"rather than requested {uid} ({sorted(raw_req_genes or known_req_genes)[:2]})."
                    ),
                )
            )
        elif not any_dep_matches_req and targets and isinstance(targets[0], dict):
            dep_name0 = str(targets[0].get("name") or "")
            _, dep_genes, _ = _normalize_gene_text_and_greek_tokens(dep_name0)
            if (known_req_genes & title_genes) and dep_genes and not (known_req_genes & dep_genes):
                conflicts.append(
                    TargetAnnotationConflict(
                        assay_id=f"AID:{aid}",
                        requested_uniprot=uid,
                        assay_title=title,
                        deposited_target_name=dep_name0 or None,
                        severity="MEDIUM",
                        message=(
                            f"Potential target annotation mismatch in AID {aid}: title references "
                            f"{sorted(known_req_genes & title_genes)}, while deposited target name "
                            f"'{dep_name0}' references {sorted(dep_genes)}."
                        ),
                    )
                )

    return conflicts, first_dep_err


def _verify_chembl_single_protein_target(
    tid: str,
    uniprot_id: str,
    *,
    organism: str = "Homo sapiens",
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[bool, FailedQueryRecord | None]:
    """Programmatically verify a ChEMBL target is SINGLE PROTEIN, matches organism, and contains ONLY uniprot_id."""
    uid = _normalize_uniprot_id(uniprot_id)
    ck = f"{tid.upper()}:{uid}:{organism.lower()}"
    cached = cache.get_json("chembl_target_verify_v1", ck)
    if (
        isinstance(cached, dict)
        and isinstance(cached.get("verified"), bool)
        and isinstance(cached.get("target_type"), str)
        and bool(cached["target_type"].strip())
        and isinstance(cached.get("accessions"), list)
    ):
        return cached["verified"], None

    res = http_get_json_resilient(client, f"{CHEMBL_BASE}/target/{tid}.json", retries=2)
    if not res.ok or not isinstance(res.data, dict):
        return False, FailedQueryRecord(source="chembl_target_verify", endpoint=tid, error=res.error or "failed")

    t = res.data
    ret_tid = str(t.get("target_chembl_id") or "").strip().upper()
    if ret_tid and ret_tid != tid.upper():
        return False, FailedQueryRecord(
            source="chembl_target_verify",
            endpoint=tid,
            error=f"chembl_target_id_mismatch:{ret_tid}",
        )
    raw_ttype = t.get("target_type")
    raw_comps = t.get("target_components")
    if (
        not isinstance(raw_ttype, str)
        or not raw_ttype.strip()
        or not isinstance(raw_comps, list)
        or not all(isinstance(comp, dict) for comp in raw_comps)
    ):
        return False, FailedQueryRecord(
            source="chembl_target_verify",
            endpoint=tid,
            error="malformed_chembl_target_payload",
        )
    ttype = raw_ttype.strip().upper()
    org = str(t.get("organism") or "").strip().lower()
    accs = sorted(
        {
            str(comp.get("accession") or "").strip().upper()
            for comp in raw_comps
            if comp.get("accession")
        }
    )
    verified = (ttype == "SINGLE PROTEIN") and (org == organism.strip().lower()) and (accs == [uid])
    cache.set_json(
        "chembl_target_verify_v1",
        ck,
        {"verified": verified, "target_type": ttype, "organism": org, "accessions": accs},
    )
    return verified, None


def _parse_cached_aid_by_cid(raw: Any) -> dict[int, list[dict[str, Any]]] | None:
    """Validate deserialized `aid_<N>_by_cid` mapping structure."""
    if not isinstance(raw, dict):
        return None
    out: dict[int, list[dict[str, Any]]] = {}
    for k, v in raw.items():
        if not isinstance(v, list):
            return None
        cid_int = _parse_positive_int_id(k)
        if cid_int is None:
            return None
        if not all(isinstance(item, dict) for item in v):
            return None
        out[cid_int] = v
    return out


def load_pubchem_aid_by_cid(
    aid: int,
    *,
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
) -> tuple[dict[int, list[dict[str, Any]]] | None, FailedQueryRecord | None]:
    """Load or download a PubChem BioAssay concise table indexed by integer CID (rejects empty-CID corrupt payloads)."""
    cdir = cache_dir if cache_dir is not None else default_pubchem_aid_cache_dir()
    cache_path = cdir / f"aid_{aid}_by_cid.json.gz"
    if cache_path.is_file():
        raw = read_gzip_json_safe(cache_path, unlink_on_error=True)
        parsed = _parse_cached_aid_by_cid(raw)
        if parsed is not None:
            return parsed, None
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            pass
    repo_fallback = REPO_PUBCHEM_AID_CACHE_DIR / f"aid_{aid}_by_cid.json.gz"
    if cache_dir is None and repo_fallback.is_file():
        raw = read_gzip_json_safe(repo_fallback, unlink_on_error=False)
        parsed = _parse_cached_aid_by_cid(raw)
        if parsed is not None:
            return parsed, None
    cdir.mkdir(parents=True, exist_ok=True)

    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        res = http_get_json_resilient(
            sess, f"{PUBCHEM_BASE}/assay/aid/{aid}/concise/JSON", retries=3, timeout=90.0
        )
        if not res.ok or not isinstance(res.data, dict) or "Table" not in res.data:
            return None, FailedQueryRecord(
                source="pubchem_bioassay",
                endpoint=f"AID:{aid}",
                error=res.error or "empty_table",
            )
        table = res.data.get("Table")
        columns_obj = table.get("Columns") if isinstance(table, dict) else None
        cols = columns_obj.get("Column") if isinstance(columns_obj, dict) else None
        raw_rows = table.get("Row") if isinstance(table, dict) else None
        if (
            not isinstance(cols, list)
            or not cols
            or not all(isinstance(c, str) for c in cols)
            or (raw_rows is not None and not isinstance(raw_rows, list))
        ):
            return None, FailedQueryRecord(
                source="pubchem_bioassay",
                endpoint=f"AID:{aid}",
                error="malformed_concise_table_schema",
            )
        rows = raw_rows or []
        by_cid: dict[int, list[dict[str, Any]]] = {}
        for rw in rows:
            if not isinstance(rw, dict) or not isinstance(rw.get("Cell"), list):
                return None, FailedQueryRecord(
                    source="pubchem_bioassay",
                    endpoint=f"AID:{aid}",
                    error="malformed_concise_table_row",
                )
            rec = dict(zip(cols, rw["Cell"], strict=False))
            cid_raw = rec.get("CID")
            if cid_raw is None or (isinstance(cid_raw, str) and not cid_raw.strip()):
                continue
            cid = _parse_positive_int_id(cid_raw)
            if cid is None:
                return None, FailedQueryRecord(
                    source="pubchem_bioassay",
                    endpoint=f"AID:{aid}",
                    error=f"malformed_concise_table_cid:{cid_raw!r}",
                )
            ac50 = _parse_float(rec.get("Activity Value [uM]"))
            endpoint_type = str(rec.get("Activity Name") or "").strip().upper() or None
            std_relation = str(rec.get("Activity Qualifier") or "").strip() or None
            curve_cls = None
            comment_parts: list[str] = []
            for k, v in rec.items():
                if not v:
                    continue
                lk = k.lower()
                if "curve" in lk and "class" in lk:
                    curve_cls = str(v)
                if any(tok in lk for tok in ("comment", "curve", "class", "phenotype", "fluores")):
                    comment_parts.append(f"{k}={v}")
            row_entry: dict[str, Any] = {
                "sid": str(rec.get("SID") or ""),
                "outcome": str(rec.get("Activity Outcome") or "Unspecified"),
                "ac50_um": ac50,
                "curve_class": curve_cls,
                "comment": "; ".join(comment_parts) if comment_parts else None,
            }
            if endpoint_type is not None:
                row_entry["endpoint_type"] = endpoint_type
            if std_relation is not None:
                row_entry["standard_relation"] = std_relation
            by_cid.setdefault(cid, []).append(row_entry)
        # NEVER cache a corrupt concise table that had rows but zero usable integer CIDs!
        if rows and not by_cid:
            return None, FailedQueryRecord(
                source="pubchem_bioassay",
                endpoint=f"AID:{aid}",
                error=f"malformed_concise_table:0_valid_cids_from_{len(rows)}_rows",
            )
        atomic_write_bytes(cache_path, gzip.compress(json.dumps(by_cid).encode("utf-8")))
        return by_cid, None
    finally:
        if own_client:
            sess.close()


def _resolve_uniprot_and_chembl_targets(
    uid: str,
    *,
    organism: str,
    client: httpx.Client,
    cache: LitmusCache,
    failed: list[FailedQueryRecord],
) -> tuple[str | None, str | None, list[str], list[str], list[str]]:
    """Fetch UniProt xrefs and paginated verified SINGLE PROTEIN ChEMBL target IDs."""
    curated = CURATED_TARGET_AIDS.get(uid, {})
    tname = curated.get("target_name")
    gene_symbol: str | None = curated.get("gene_symbol")
    candidate_chembl_tids: list[str] = list(curated.get("chembl_targets") or [])
    refseqs: list[str] = []
    all_gene_names: list[str] = []

    xrefs = _get_uniprot_crossrefs(uid, client=client, cache=cache)
    if xrefs is not None:
        tname = tname or xrefs.get("full_name")
        all_gene_names = list(xrefs.get("gene_names") or [])
        if not gene_symbol and all_gene_names:
            gene_symbol = str(all_gene_names[0])
        refseqs = list(xrefs.get("refseq_proteins") or [])
    else:
        failed.append(FailedQueryRecord(source="uniprot", endpoint=uid, error="uniprot_fetch_failed"))

    fetched_by_id: dict[str, dict[str, Any]] = {}
    t_offset = 0
    t_expected_total: int | None = None
    seen_tids: set[str] = set()
    max_target_pages = 20
    for _tp in range(max_target_pages):
        chr_res = http_get_json_resilient(
            client, f"{CHEMBL_BASE}/target.json", params={"target_components__accession": uid, "limit": 25, "offset": t_offset}, retries=2
        )
        if not chr_res.ok or not isinstance(chr_res.data, dict):
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=chr_res.error or "failed"))
            break
        raw_targets, page_meta = chr_res.data.get("targets"), chr_res.data.get("page_meta")
        if not isinstance(raw_targets, list) or not isinstance(page_meta, dict) or "total_count" not in page_meta or "next" not in page_meta:
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error="malformed_chembl_target_payload_missing_targets_or_page_meta"))
            break
        page_tot = _parse_strict_nonneg_int(page_meta.get("total_count"))
        if page_tot is None:
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=f"invalid_total_count:{page_meta.get('total_count')!r}"))
            break
        if t_expected_total is None:
            t_expected_total = page_tot
        elif t_expected_total != page_tot:
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=f"total_count_drift:{t_expected_total}_to_{page_tot}"))
            break
        new_in_page = 0
        for t in raw_targets:
            if isinstance(t, dict) and t.get("target_chembl_id"):
                tid_s = str(t["target_chembl_id"])
                if tid_s not in seen_tids:
                    seen_tids.add(tid_s)
                    new_in_page += 1
                fetched_by_id[tid_s] = t
                if tid_s not in candidate_chembl_tids:
                    candidate_chembl_tids.append(tid_s)
        has_next = bool(page_meta.get("next"))
        if not raw_targets:
            if has_next or (t_expected_total is not None and len(seen_tids) != t_expected_total):
                failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=f"truncated_target_pagination:unique_{len(seen_tids)}_of_{t_expected_total}"))
            break
        if new_in_page == 0:
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error="nonadvancing_chembl_target_page"))
            break
        t_offset += len(raw_targets)
        if not has_next:
            if t_expected_total is not None and len(seen_tids) != t_expected_total:
                failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=f"incomplete_target_pagination:unique_{len(seen_tids)}_of_{t_expected_total}"))
            break
        if _tp == max_target_pages - 1 and has_next:
            failed.append(FailedQueryRecord(source="chembl_target", endpoint=f"{uid}:offset={t_offset}", error=f"chembl_target_pagination_cap_exceeded:{t_offset}"))

    verified_tids: list[str] = []
    for tid in candidate_chembl_tids:
        t_ok = False
        t = fetched_by_id.get(tid)
        if isinstance(t, dict):
            raw_comps = t.get("target_components")
            if isinstance(raw_comps, list) and all(isinstance(c, dict) for c in raw_comps):
                ttype = str(t.get("target_type") or "").strip().upper()
                org = str(t.get("organism") or "").strip().lower()
                accs = sorted({str(comp.get("accession") or "").strip().upper() for comp in raw_comps if comp.get("accession")})
                if ttype and org and accs:
                    if ttype == "SINGLE PROTEIN" and org == organism.strip().lower() and accs == [uid]:
                        verified_tids.append(tid)
                    t_ok = True
        if not t_ok:
            ok_v, v_err = _verify_chembl_single_protein_target(tid, uid, organism=organism, client=client, cache=cache)
            if v_err:
                failed.append(v_err)
            elif ok_v:
                verified_tids.append(tid)
    return tname, gene_symbol, verified_tids, refseqs, all_gene_names


def _discover_pubchem_target_aids(
    uid: str,
    tname: str | None,
    refseqs: Sequence[str],
    all_gene_names: Sequence[str],
    *,
    client: httpx.Client,
    failed: list[FailedQueryRecord],
    pagination_caps: list[str],
) -> tuple[list[tuple[int, str]], int]:
    """Dynamically discover role-partitioned PubChem BioAssay AIDs for non-curated targets."""
    dynamic_aids: list[tuple[int, str]] = []
    omitted_aids_count = 0
    cand_aids_set: set[int] = set()
    esearch_aids_set: set[int] = set()

    for acc in [uid, *refseqs[:3]]:
        pr = http_get_json_resilient(client, f"{PUBCHEM_BASE}/assay/target/accession/{acc}/aids/JSON", retries=2)
        if pr.ok:
            id_obj = pr.data.get("IdentifierList") if isinstance(pr.data, dict) else None
            aid_list = id_obj.get("AID") if isinstance(id_obj, dict) else None
            if isinstance(aid_list, list):
                parsed = [_parse_positive_int_id(a) for a in aid_list]
                if any(v is None for v in parsed):
                    failed.append(FailedQueryRecord(source="pubchem_target_aids", endpoint=acc, error="malformed_pubchem_aid_entry"))
                else:
                    cand_aids_set.update(int(v) for v in parsed if v is not None)
            else:
                failed.append(FailedQueryRecord(source="pubchem_target_aids", endpoint=acc, error="malformed_pubchem_aids_payload_missing_identifier_list"))
        elif not is_pubchem_not_found_fault(pr):
            failed.append(FailedQueryRecord(source="pubchem_target_aids", endpoint=acc, error=pr.error or "http_404_not_pubchem_fault"))

    esearch_terms: list[str] = []
    if all_gene_names:
        esearch_terms.append(f'"{all_gene_names[0]}"[All Fields]')
        ignore_syns = {"HAP1", "HELA", "HEK293", "K562", "MCF7", "A549", "U2OS"}
        syns = [g for g in all_gene_names[1:] if len(g) >= 4 and any(ch.isdigit() for ch in g) and g not in ignore_syns][:2]
        esearch_terms.extend(f'"{g}"[Title]' for g in syns)
    stem_phrase: str | None = None
    if tname:
        cleaned = re.sub(r"^[LD]-", "", tname.strip())
        cleaned = re.sub(r"(?:\s+(?:chain|isoform\s*\d*|subunit\s*\w*|[A-Z]|\d+))+$", "", cleaned, flags=re.IGNORECASE).strip()
        if len(cleaned) >= 8:
            stem_phrase = cleaned.lower()
            esearch_terms.append(f'"{cleaned}"[Title]')
    if esearch_terms:
        er = http_get_json_resilient(
            client, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pcassay", "term": f"({' OR '.join(esearch_terms)}) AND qHTS[Title]", "retmode": "json", "retmax": 100}, retries=2,
        )
        if er.ok and isinstance(er.data, dict) and isinstance(er.data.get("esearchresult"), dict):
            es_res = er.data["esearchresult"]
            raw_idlist, raw_count = es_res.get("idlist"), es_res.get("count")
            es_bad = raw_idlist is not None and not isinstance(raw_idlist, list)
            parsed_es = [] if es_bad else [_parse_positive_int_id(r) for r in (raw_idlist or [])]
            if any(v is None for v in parsed_es):
                es_bad = True
            total_es = len(parsed_es)
            if not es_bad and raw_count is not None and raw_count != "":
                p_cnt = _parse_nonneg_int_id(raw_count)
                if p_cnt is None:
                    es_bad = True
                else:
                    total_es = p_cnt
            if es_bad or total_es < 0:
                failed.append(FailedQueryRecord(source="ncbi_esearch_pcassay", endpoint=uid, error="malformed_esearch_payload"))
            else:
                if total_es > len(parsed_es):
                    omitted_aids_count += total_es - len(parsed_es)
                    pagination_caps.append(f"esearch_pcassay:{uid}:capped_{len(parsed_es)}_of_{total_es}")
                for ai in parsed_es:
                    if ai is not None:
                        cand_aids_set.add(ai)
                        esearch_aids_set.add(ai)
        else:
            failed.append(FailedQueryRecord(source="ncbi_esearch_pcassay", endpoint=uid, error=er.error or "failed"))

    cand_aids = sorted(cand_aids_set)
    if len(cand_aids) > 240:
        keep = sorted(set(cand_aids[:100] + cand_aids[-100:]) | esearch_aids_set)
        omitted_aids_count += max(0, len(cand_aids) - len(keep))
        pagination_caps.append(f"pubchem_target_aids:{uid}:summarized_{len(keep)}_of_{len(cand_aids)}")
        cand_aids = keep
    if not cand_aids:
        return dynamic_aids, omitted_aids_count

    summaries: list[dict[str, Any]] = []
    for idx in range(0, len(cand_aids), 40):
        chunk_list = cand_aids[idx : idx + 40]
        sr = http_get_json_resilient(client, f"{PUBCHEM_BASE}/assay/aid/{','.join(map(str, chunk_list))}/summary/JSON", retries=2)
        if not sr.ok or not isinstance(sr.data, dict):
            failed.append(FailedQueryRecord(source="pubchem_assay_summary", endpoint=f"{uid}:chunk_{idx}", error=sr.error or "failed"))
            continue
        chunk_rows = (sr.data.get("AssaySummaries") or {}).get("AssaySummary") if isinstance(sr.data.get("AssaySummaries"), dict) else None
        if not isinstance(chunk_rows, list):
            failed.append(FailedQueryRecord(source="pubchem_assay_summary", endpoint=f"{uid}:chunk_{idx}", error="malformed_assay_summary_payload"))
            continue
        returned_aids: set[int] = set()
        malformed_row = False
        for row in chunk_rows:
            aid_val = _parse_positive_int_id(row.get("AID")) if isinstance(row, dict) else None
            if aid_val is None:
                malformed_row = True
                continue
            summaries.append(row)
            returned_aids.add(aid_val)
        if malformed_row:
            failed.append(FailedQueryRecord(source="pubchem_assay_summary", endpoint=f"{uid}:chunk_{idx}", error="malformed_assay_summary_row"))
        missing_aids = sorted(set(chunk_list) - returned_aids)
        if missing_aids:
            failed.append(FailedQueryRecord(source="pubchem_assay_summary", endpoint=f"{uid}:chunk_{idx}", error=f"partial_summary_200:missing_{len(missing_aids)}_aids:{missing_aids[:5]}"))

    primary_pool: list[tuple[int, int]] = []
    confirmatory_cands: list[tuple[int, int, int, str]] = []
    gene_tokens_low = {g.lower() for g in all_gene_names if len(g) >= 3}
    name_words = {w.lower() for w in re.findall(r"[A-Za-z]{5,}", tname or "") if w.lower() not in {"human", "protein", "chain", "factor", "domain", "type", "regulator"}}
    for s in summaries:
        name_str = str(s.get("Name") or "")
        name_low = name_str.lower()
        text_low = f"{name_low} {str(s.get('Method') or s.get('ActivityOutcomeMethod') or '').lower()}"
        if any(bad in text_low for bad in ("sirna", "rnai", "shrna", "crispr", "mirna")) or _VIABILITY_COUNTERSCREEN_RE.search(name_str):
            continue
        aid_int = int(s["AID"])
        if aid_int in esearch_aids_set and not (
            any(re.search(rf"\b{re.escape(g)}\b", name_low) for g in gene_tokens_low)
            or bool(stem_phrase and stem_phrase in name_low)
            or sum(1 for w in name_words if w in name_low) >= min(2, max(1, len(name_words)))
        ):
            continue
        cid_all = _parse_nonneg_int_id(s.get("CIDCountAll")) or 0
        is_conf_kw, is_bio_kw = bool(_CONFIRMATORY_RE.search(text_low)), bool(_BIOPHYSICAL_RE.search(text_low))
        is_summary_only = "summary" in name_low and "primary" not in name_low
        if (cid_all >= 1000 and not is_summary_only) or (cid_all >= 200 and not is_conf_kw and not is_summary_only):
            primary_pool.append((cid_all, aid_int))
        if cid_all >= 10 and (is_conf_kw or is_bio_kw):
            confirmatory_cands.append((1 if is_bio_kw else 0, cid_all, aid_int, "biophysical_dsf" if is_bio_kw else "confirmatory"))

    primary_pool.sort(key=lambda x: (-x[0], x[1]))
    chosen_primary = primary_pool[:3]
    if len(primary_pool) > 3:
        omitted_aids_count += len(primary_pool) - 3
        pagination_caps.append(f"pubchem_primary_aids:{uid}:selected_3_of_{len(primary_pool)}")
    chosen_set = {aid_int for _, aid_int in chosen_primary}
    dynamic_aids.extend((aid_int, "primary_qhts") for _, aid_int in chosen_primary)
    confirmatory_cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
    rem_conf = [c for c in confirmatory_cands if c[2] not in chosen_set]
    dynamic_aids.extend((aid_int, role) for _, _, aid_int, role in rem_conf[:5])
    if len(rem_conf) > 5:
        omitted_aids_count += len(rem_conf) - 5
        pagination_caps.append(f"pubchem_confirmatory_aids:{uid}:selected_5_of_{len(rem_conf)}")
    return dynamic_aids, omitted_aids_count


def _resolve_target_metadata(
    uniprot_id: str,
    *,
    organism: str = "Homo sapiens",
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[str | None, str | None, list[str], list[tuple[int, str]], int, list[str], list[FailedQueryRecord]]:
    """Resolve verified human SINGLE PROTEIN ChEMBL targets & role-partitioned PubChem AIDs with explicit cap tracking."""
    uid = _normalize_uniprot_id(uniprot_id)
    failed: list[FailedQueryRecord] = []
    pagination_caps: list[str] = []
    cached = cache.get_json("target_meta_v7", f"{uid}:{organism.lower()}")
    if isinstance(cached, dict):
        raw_tids, raw_dyn = cached.get("chembl_targets"), cached.get("dynamic_pubchem_aids")
        raw_omitted, raw_caps = cached.get("omitted_aids_count", 0), cached.get("pagination_caps")
        raw_tname, raw_gene = cached.get("target_name"), cached.get("gene_symbol")
        if (
            isinstance(raw_tids, list) and all(isinstance(t, str) for t in raw_tids)
            and isinstance(raw_dyn, list)
            and all(isinstance(e, dict) and not _is_bool_like(e.get("aid")) and isinstance(e.get("aid"), int) and e["aid"] > 0 and (e.get("role") is None or isinstance(e.get("role"), str)) for e in raw_dyn)
            and _parse_strict_nonneg_int(raw_omitted) is not None
            and isinstance(raw_caps, list) and all(isinstance(c, str) for c in raw_caps)
            and (raw_tname is None or isinstance(raw_tname, str))
            and (raw_gene is None or isinstance(raw_gene, str))
        ):
            return raw_tname, raw_gene, list(raw_tids), [(int(e["aid"]), str(e.get("role") or "primary_qhts")) for e in raw_dyn], int(raw_omitted), list(raw_caps), failed

    tname, gene_symbol, verified_chembl_tids, refseqs, all_gene_names = _resolve_uniprot_and_chembl_targets(
        uid, organism=organism, client=client, cache=cache, failed=failed
    )
    dynamic_aids, omitted_aids_count = (
        _discover_pubchem_target_aids(uid, tname, refseqs, all_gene_names, client=client, failed=failed, pagination_caps=pagination_caps)
        if uid not in CURATED_TARGET_AIDS
        else ([], 0)
    )
    if not failed:
        cache.set_json(
            "target_meta_v7", f"{uid}:{organism.lower()}",
            {
                "target_name": tname, "gene_symbol": gene_symbol, "chembl_targets": verified_chembl_tids,
                "dynamic_pubchem_aids": [{"aid": a, "role": r} for a, r in dynamic_aids],
                "omitted_aids_count": omitted_aids_count, "pagination_caps": pagination_caps,
            },
        )
    return tname, gene_symbol, verified_chembl_tids, dynamic_aids, omitted_aids_count, pagination_caps, failed


def _extract_rcsb_descriptor_fields(
    comp: Mapping[str, Any],
    *,
    pdb_id: str,
    uid: str,
    source: str,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Validate `rcsb_chem_comp_descriptor` and reconcile deposited InChIKey vs SMILES."""
    desc = comp.get("rcsb_chem_comp_descriptor")
    cc_peek = comp.get("chem_comp")
    raw_ccd_peek = cc_peek.get("id") if isinstance(cc_peek, Mapping) else None
    ccd_peek = raw_ccd_peek.strip().upper() if isinstance(raw_ccd_peek, str) and raw_ccd_peek.strip() else "unknown"
    if desc is not None and not isinstance(desc, Mapping):
        return None, FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_peek}", error="malformed_chem_comp_descriptor")
    desc_dict: Mapping[str, Any] = desc if isinstance(desc, Mapping) else {}
    for desc_field in ("SMILES_stereo", "SMILES", "InChI", "InChIKey"):
        raw_field = desc_dict.get(desc_field)
        if raw_field is not None and not isinstance(raw_field, str):
            return None, FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_peek}", error="malformed_chem_comp_descriptor")

    raw_ik = desc_dict.get("InChIKey")
    ik_clean = raw_ik.strip().upper() if isinstance(raw_ik, str) and raw_ik.strip() else None
    ik_valid = ik_clean is not None and bool(_INCHIKEY_RE.fullmatch(ik_clean))
    smi_clean: str | None = None
    fallback_smi: str | None = None
    smi_invalid = False
    first_bad_smi = ""
    for smi_key in ("SMILES_stereo", "SMILES"):
        raw_cand = desc_dict.get(smi_key)
        if isinstance(raw_cand, str) and raw_cand.strip():
            cand = raw_cand.strip()
            mol_cand, derived_ik = _parse_smiles_with_inchikey(cand)
            if mol_cand is not None and derived_ik is not None:
                smi_clean, smi_invalid = cand, False
                break
            if mol_cand is not None and ik_valid and fallback_smi is None:
                fallback_smi = cand
            smi_invalid = True
            first_bad_smi = first_bad_smi or cand
    if smi_clean is None and fallback_smi is not None:
        smi_clean, smi_invalid = fallback_smi, False
    reconciled = reconcile_reference_structure(raw_ik, smi_clean, require_raw_match=False)

    # OpenEye-derived RCSB SMILES often drops cis/trans ring, exocyclic E/Z, sulfoxide, or sulfoximine
    # stereo relative to RCSB's deposited InChI/InChIKey. Fall back to InChI ONLY for same-connectivity
    # stereo-only discrepancies or absent SMILES — never override connectivity mismatches or invalid SMILES.
    raw_inchi = desc_dict.get("InChI")
    if (
        isinstance(raw_inchi, str)
        and raw_inchi.strip()
        and (
            reconciled.disagreement_reason in ("flat_smiles_with_stereo_inchikey", "stereo_inchikey_mismatch")
            or (smi_clean is None and not smi_invalid)
        )
    ):
        with rdBase.BlockLogs():
            mol_in = inchi.MolFromInchi(raw_inchi.strip())
        if mol_in is not None:
            inchi_smi = Chem.MolToSmiles(mol_in, canonical=True, isomericSmiles=True)
            rec_in = reconcile_reference_structure(raw_ik, inchi_smi, require_raw_match=False)
            same_conn_ok = (
                reconciled.disagreement_reason is None
                or (
                    reconciled.derived_raw_inchikey is not None
                    and rec_in.derived_raw_inchikey is not None
                    and rec_in.derived_raw_inchikey.split("-")[0]
                    == reconciled.derived_raw_inchikey.split("-")[0]
                )
            )
            if (
                rec_in.disagreement_reason is None
                and rec_in.derived_raw_inchikey is not None
                and same_conn_ok
            ):
                smi_clean = inchi_smi
                smi_invalid = False
                reconciled = rec_in

    return {
        "ik_clean": ik_clean, "ik_valid": ik_valid, "ik_invalid": ik_clean is not None and not ik_valid,
        "valid_ik": ik_clean if ik_valid else None, "smi_clean": smi_clean, "smi_invalid": smi_invalid,
        "first_bad_smi": first_bad_smi, "disagreement_reason": reconciled.disagreement_reason,
        "derived_ik_out": reconciled.derived_raw_inchikey,
    }, None


def _parse_rcsb_nonpolymer_entities(
    raw_entities: Any,
    *,
    pdb_id: str,
    uid: str,
    source: str,
    rel_date: str | None,
    resolution: float | None = None,
    common_nondrug_ccds: frozenset[str] = _COMMON_PDB_NONDRUG_CCD,
    strict_missing_smiles_as_failed: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[FailedQueryRecord], bool, bool]:
    """Validate and parse an RCSB GraphQL `nonpolymer_entities` subtree."""
    if raw_entities is None:
        return [], [], [], True, False
    if not isinstance(raw_entities, list):
        return [], [], [FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}", error="malformed_nonpolymer_entities_not_list")], False, True

    ligands: list[dict[str, Any]] = []
    common_nondrug_ligands: list[dict[str, Any]] = []
    entity_failed: list[FailedQueryRecord] = []
    entry_entities_ok = True
    has_unresolved = False

    def _attach_disag(row: dict[str, Any], df: dict[str, Any]) -> dict[str, Any]:
        if df["disagreement_reason"] is not None:
            row["disagreement_reason"] = df["disagreement_reason"]
            row["derived_inchikey"] = df["derived_ik_out"]
        return row

    for npe in raw_entities:
        if not isinstance(npe, Mapping) or not isinstance(npe.get("nonpolymer_comp"), Mapping):
            err = "malformed_nonpolymer_entity" if not isinstance(npe, Mapping) else "missing_nonpolymer_comp"
            entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}", error=err))
            entry_entities_ok = False
            has_unresolved = True
            continue
        comp = npe["nonpolymer_comp"]
        df, desc_err = _extract_rcsb_descriptor_fields(comp, pdb_id=pdb_id, uid=uid, source=source)
        if desc_err is not None or df is None:
            if desc_err is not None:
                entity_failed.append(desc_err)
            entry_entities_ok = False
            has_unresolved = True
            continue
        smi_clean, valid_ik, disag = df["smi_clean"], df["valid_ik"], df["disagreement_reason"]
        cc = comp.get("chem_comp")
        ccd_id = cc.get("id").strip().upper() if (isinstance(cc, Mapping) and isinstance(cc.get("id"), str)) else ""
        if not isinstance(cc, Mapping) or not ccd_id:
            err = "missing_chem_comp" if not isinstance(cc, Mapping) else "missing_chem_comp_id"
            entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}", error=err))
            entry_entities_ok = False
            has_unresolved = True
            if smi_clean is not None or df["ik_valid"]:
                ligands.append(_attach_disag({
                    "pdb_id": pdb_id, "ccd_id": "", "name": cc.get("name") if isinstance(cc, Mapping) else None,
                    "smiles": smi_clean, "inchikey": valid_ik, "resolution": resolution, "release_date": rel_date,
                    "unresolved_reason": disag or err,
                }, df))
            continue

        if ccd_id in common_nondrug_ccds:
            if (df["smi_invalid"] or df["ik_invalid"]) and smi_clean is None and not df["ik_valid"]:
                err_code = (
                    f"unparseable_chem_comp_descriptor_smiles:{df['first_bad_smi'][:80]!r}"
                    if df["smi_invalid"]
                    else f"malformed_chem_comp_descriptor_inchikey:{(df['ik_clean'] or '')[:80]!r}"
                )
                entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_id}", error=err_code))
                entry_entities_ok = False
                has_unresolved = True
                continue
            if smi_clean is not None or df["ik_valid"]:
                nd_row = _attach_disag({
                    "pdb_id": pdb_id, "ccd_id": ccd_id, "name": cc.get("name"), "smiles": smi_clean,
                    "inchikey": valid_ik, "resolution": resolution, "release_date": rel_date,
                    "unresolved_reason": disag, "is_common_nondrug": True,
                }, df)
                if disag is not None:
                    has_unresolved = True
                    if strict_missing_smiles_as_failed:
                        entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_id}", error=disag))
                        entry_entities_ok = False
                common_nondrug_ligands.append(nd_row)
            continue

        if strict_missing_smiles_as_failed:
            if smi_clean is None:
                err_code = f"unparseable_chem_comp_descriptor_smiles:{df['first_bad_smi'][:80]!r}" if df["smi_invalid"] else "missing_chem_comp_descriptor_smiles"
                entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_id}", error=err_code))
                entry_entities_ok = False
                has_unresolved = True
                ligands.append({
                    "pdb_id": pdb_id, "ccd_id": ccd_id, "name": cc.get("name"), "smiles": None,
                    "inchikey": valid_ik, "resolution": resolution, "release_date": rel_date,
                    "unresolved_reason": "invalid_smiles" if df["smi_invalid"] else "missing_smiles",
                })
                continue
            row_strict = _attach_disag({
                "pdb_id": pdb_id, "ccd_id": ccd_id, "name": cc.get("name"), "smiles": smi_clean,
                "inchikey": valid_ik, "resolution": resolution, "release_date": rel_date, "unresolved_reason": disag,
            }, df)
            if disag is not None:
                has_unresolved = True
                entry_entities_ok = False
                entity_failed.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{pdb_id}:{ccd_id}", error=disag))
            ligands.append(row_strict)
        else:
            unresolved_reason = "missing_release_date" if rel_date is None else (("invalid_smiles" if df["smi_invalid"] else "missing_smiles") if smi_clean is None else disag)
            if unresolved_reason is not None:
                has_unresolved = True
            ligands.append(_attach_disag({
                "pdb_id": pdb_id, "ccd_id": ccd_id, "name": cc.get("name"), "smiles": smi_clean,
                "inchikey": valid_ik, "resolution": resolution, "release_date": rel_date, "unresolved_reason": unresolved_reason,
            }, df))
    return ligands, common_nondrug_ligands, entity_failed, entry_entities_ok, has_unresolved


def _search_rcsb_uniprot_pdb_ids(
    uid: str,
    *,
    client: httpx.Client,
    max_entries: int | None,
    failed: list[FailedQueryRecord],
) -> tuple[list[str], bool]:
    """Paginate RCSB Search v2 completely for PDB entry IDs mapped to `uid`."""
    pdb_ids: list[str] = []
    seen_pdb_ids: set[str] = set()
    has_dup = False
    start = 0
    total_count: int | None = None
    while True:
        rows_req = 100 if max_entries is None else min(100, max(0, max_entries - len(pdb_ids)))
        if rows_req <= 0:
            break
        q = {
            "query": {
                "type": "terminal", "service": "text",
                "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": uid},
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": start, "rows": rows_req}},
        }
        sr = http_post_json_resilient(client, RCSB_SEARCH_URL, q, retries=2)
        if not sr.ok:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=sr.error or "failed"))
            return pdb_ids, True
        if sr.status_code == 204:
            if start > 0 or (total_count is not None and total_count > 0):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"premature_empty_204_page:{start}_of_{total_count}"))
            elif total_count is None:
                total_count = 0
            break
        data = sr.data
        if not isinstance(data, dict) or "result_set" not in data or not isinstance(data.get("result_set"), list):
            keys_preview = sorted(data.keys())[:5] if isinstance(data, dict) else [type(data).__name__]
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"unexpected_rcsb_search_schema:{keys_preview}"))
            return pdb_ids, True
        cur_tc = _parse_strict_nonneg_int(data.get("total_count"))
        if cur_tc is None:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"invalid_or_missing_total_count:{data.get('total_count')!r}"))
            return pdb_ids, True
        if total_count is None:
            total_count = cur_tc
        elif cur_tc != total_count:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"total_count_drift:{total_count}_to_{cur_tc}"))
            break
        result_set = data["result_set"]
        if total_count == 0 and result_set:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"inconsistent_total_count_zero_with_hits:{len(result_set)}"))
            return pdb_ids, True
        if not result_set:
            expected_target = total_count if max_entries is None else min(total_count, max_entries)
            if expected_target > len(pdb_ids):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"premature_page_end:{len(pdb_ids)}_of_{expected_target}"))
            break
        if start + len(result_set) > total_count:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"duplicate_or_oversized_search_result_set:{start + len(result_set)}_of_{total_count}"))
            return [], True
        batch_ids: list[str] = []
        malformed_hit = False
        for hit in result_set:
            if not isinstance(hit, Mapping):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error="malformed_search_hit_non_mapping"))
                malformed_hit = True
                break
            raw_ident = hit.get("identifier")
            if not isinstance(raw_ident, str) or not raw_ident.strip():
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error="malformed_search_hit_missing_identifier"))
                malformed_hit = True
                break
            batch_ids.append(raw_ident.strip().upper())
        if malformed_hit:
            break
        new_in_page = 0
        for pid in batch_ids:
            if pid in seen_pdb_ids:
                has_dup = True
            else:
                seen_pdb_ids.add(pid)
                pdb_ids.append(pid)
                new_in_page += 1
        if new_in_page == 0:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"duplicate_page_no_new_ids:start={start}"))
            break
        start += len(result_set)
        if start >= total_count or (max_entries is not None and len(pdb_ids) >= max_entries):
            break
    expected_target = (total_count or 0) if max_entries is None else min(total_count or 0, max_entries)
    if not failed:
        if len(pdb_ids) != expected_target:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=uid, error=f"duplicate_or_truncated_pagination:unique_{len(pdb_ids)}_of_{expected_target}"))
        elif has_dup:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=uid, error=f"duplicate_or_oversized_search_result_set:received_{start}_of_{total_count}"))
    return pdb_ids, False


def _fetch_rcsb_cocrystal_graphql_chunk(
    uid: str,
    chunk: Sequence[str],
    chunk_offset: int,
    *,
    client: httpx.Client,
    failed: list[FailedQueryRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, bool]:
    """Fetch and strictly validate one 40-entry RCSB GraphQL nonpolymer chunk."""
    chunk_set = {cid.upper() for cid in chunk}
    gr = http_post_json_resilient(client, RCSB_GRAPHQL_URL, {"query": _RCSB_LIGANDS_GQL, "variables": {"ids": list(chunk)}}, retries=2)
    if not gr.ok or not isinstance(gr.data, dict):
        failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error=gr.error or "failed"))
        return [], [], 0, False
    raw_errs = gr.data.get("errors")
    if raw_errs:
        err_msg = "; ".join(str(e.get("message") if isinstance(e, dict) and e.get("message") else e) for e in raw_errs)[:300] if isinstance(raw_errs, list) else str(raw_errs)[:300]
        failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error=f"graphql_error: {err_msg}"))
        return [], [], 0, False
    gdata = gr.data.get("data")
    if not isinstance(gdata, dict) or not isinstance(gdata.get("entries"), list):
        failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error="unexpected_graphql_schema:missing_entries"))
        return [], [], 0, False
    entries = gdata["entries"]
    id_counts: dict[str, int] = {}
    for re_ in entries:
        if isinstance(re_, Mapping) and isinstance(re_.get("rcsb_id"), str) and re_["rcsb_id"].strip():
            npid = re_["rcsb_id"].strip().upper()
            id_counts[npid] = id_counts.get(npid, 0) + 1
    dup_ids = {pid for pid, cnt in id_counts.items() if cnt > 1 and pid in chunk_set}
    reported_dups: set[str] = set()
    returned_ids: set[str] = set()
    ligands: list[dict[str, Any]] = []
    nondrugs: list[dict[str, Any]] = []
    succeeded = 0
    unresolved = False

    for entry in entries:
        if not isinstance(entry, Mapping):
            failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error="malformed_graphql_entry_non_dict"))
            continue
        pdb_id = entry.get("rcsb_id").strip().upper() if isinstance(entry.get("rcsb_id"), str) else ""
        if not pdb_id:
            failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error="malformed_graphql_entry_missing_rcsb_id"))
            continue
        if pdb_id not in chunk_set:
            failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="unsolicited_graphql_entry"))
            continue
        if pdb_id in dup_ids or pdb_id in returned_ids:
            if pdb_id not in reported_dups:
                failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="duplicate_graphql_entry"))
                reported_dups.add(pdb_id)
                returned_ids.add(pdb_id)
                unresolved = True
            continue
        if "nonpolymer_entities" not in entry:
            failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="missing_requested_field:nonpolymer_entities"))
            continue
        returned_ids.add(pdb_id)
        entry_meta_ok = True
        acc_info = entry.get("rcsb_accession_info")
        rel_date = _parse_iso_date_prefix(acc_info.get("initial_release_date") if isinstance(acc_info, Mapping) else None)
        if rel_date is None:
            entry_meta_ok = False
            unresolved = True
            failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="missing_initial_release_date"))
        resolution: float | None = None
        entry_info = entry.get("rcsb_entry_info")
        if entry_info is not None:
            if not isinstance(entry_info, Mapping):
                entry_meta_ok = False
                unresolved = True
                failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="malformed_rcsb_entry_info"))
            else:
                res_list = entry_info.get("resolution_combined")
                if res_list is not None:
                    parsed_res = [_parse_float(rv) for rv in res_list] if isinstance(res_list, list) else [None]
                    if not isinstance(res_list, list) or (res_list and any(p is None or p <= 0.0 for p in parsed_res)):
                        entry_meta_ok = False
                        unresolved = True
                        failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{pdb_id}", error="malformed_resolution_combined"))
                    elif res_list:
                        resolution = parsed_res[0]
        eligs, enondrugs, ent_failed, ent_ok, ent_unres = _parse_rcsb_nonpolymer_entities(
            entry.get("nonpolymer_entities"), pdb_id=pdb_id, uid=uid, source="rcsb_graphql",
            rel_date=rel_date, resolution=resolution, common_nondrug_ccds=_COMMON_PDB_NONDRUG_CCD, strict_missing_smiles_as_failed=False,
        )
        ligands.extend(eligs)
        nondrugs.extend(enondrugs)
        failed.extend(ent_failed)
        unresolved = unresolved or ent_unres
        if entry_meta_ok and ent_ok:
            succeeded += 1
    missing_ids = sorted(chunk_set - returned_ids)
    if missing_ids:
        failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{chunk_offset}", error=f"missing_graphql_entries:{len(missing_ids)}:{missing_ids[:5]}"))
    return ligands, nondrugs, succeeded, unresolved


def fetch_pdb_cocrystals_for_uniprot(
    uniprot_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    max_entries: int | None = None,
    include_common_nondrugs: bool = False,
) -> tuple[list[dict[str, Any]], int, list[FailedQueryRecord]]:
    """Fetch ALL co-crystallized nonpolymer ligands across RCSB PDB structures for a UniProt accession."""
    uid = _normalize_uniprot_id(uniprot_id)
    failed: list[FailedQueryRecord] = []
    if max_entries is not None and (isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0):
        return [], 0, [FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:max_entries={max_entries}", error="invalid_nonpositive_max_entries")]
    ck = f"{uid}:{'all' if max_entries is None else max_entries}"
    cached = cache.get_json("rcsb_cocrystals_v6", ck)
    if _is_valid_rcsb_cocrystal_cache_payload(cached):
        out_ligs = list(cached["ligands"])
        if include_common_nondrugs:
            out_ligs.extend(cached["common_nondrug_ligands"])
        return out_ligs, int(cached["entries_checked"]), failed

    pdb_ids, hard_abort = _search_rcsb_uniprot_pdb_ids(uid, client=client, max_entries=max_entries, failed=failed)
    if hard_abort:
        return [], len(pdb_ids), failed
    if not pdb_ids:
        if not failed:
            cache.set_json("rcsb_cocrystals_v6", ck, {"ligands": [], "common_nondrug_ligands": [], "entries_checked": 0})
        return [], 0, failed

    ligands: list[dict[str, Any]] = []
    common_nondrug_ligands: list[dict[str, Any]] = []
    entries_succeeded = 0
    has_unresolved_metadata = False
    for i in range(0, len(pdb_ids), 40):
        eligs, enondrugs, succ, unres = _fetch_rcsb_cocrystal_graphql_chunk(uid, pdb_ids[i : i + 40], i, client=client, failed=failed)
        ligands.extend(eligs)
        common_nondrug_ligands.extend(enondrugs)
        entries_succeeded += succ
        has_unresolved_metadata = has_unresolved_metadata or unres
    if not failed and not has_unresolved_metadata:
        cache.set_json("rcsb_cocrystals_v6", ck, {"ligands": ligands, "common_nondrug_ligands": common_nondrug_ligands, "entries_checked": entries_succeeded})
    return ([*ligands, *common_nondrug_ligands] if include_common_nondrugs else ligands), entries_succeeded, failed


def _mechanisms_compatible_for_conflict(
    mech_a: str | None,
    mech_b: str | None,
    *,
    modality_a: str | None = None,
    modality_b: str | None = None,
) -> bool:
    """Return True iff two records represent comparable endpoints (not agonist/antagonist, WT/mutant, or biochem/cellular)."""
    # Biochemical/biophysical potency vs cellular phenotypic inactivity (permeability gap) is NOT an assay conflict
    if modality_a and modality_b:
        biochem = {"direct_biochemical_inhibition", "direct_biophysical_binding"}
        if (modality_a == "cellular_phenotypic" and modality_b in biochem) or (
            modality_b == "cellular_phenotypic" and modality_a in biochem
        ):
            return False

    a = (mech_a or "inhibition").lower()
    b = (mech_b or "inhibition").lower()
    if a == b:
        return True
    # Mutants are never compared against WT or other mutants as a conflict
    if a.startswith("mutant") or b.startswith("mutant"):
        return False
    # Orthogonal biological modes are compatible with different outcomes, NOT conflicts
    orthogonal_pairs = {
        frozenset({"agonist", "antagonist"}),
        frozenset({"endonuclease", "redox"}),
        frozenset({"endonuclease", "biophysical_binding"}),
        frozenset({"redox", "biophysical_binding"}),
        frozenset({"agonist", "inhibition"}),
    }
    return frozenset({a, b}) not in orthogonal_pairs


def _deduplicate_chembl_pubchem_mirrors(
    records: list[AssayEvidenceItem],
    chembl_sourced_pubchem_aids: dict[int, str | None],
) -> None:
    """Mark PubChem ChEMBL-mirror records duplicating an already-present ChEMBL measurement (e.g. AID 1693191 vs CHEMBL4688201)."""
    if not chembl_sourced_pubchem_aids:
        return
    chembl_recs = [r for r in records if r.source == "chembl" and not r.is_mirror_duplicate]
    if not chembl_recs:
        return
    for r in records:
        if r.source != "pubchem_bioassay" or r.is_mirror_duplicate:
            continue
        if not r.assay_id.startswith("AID:"):
            continue
        try:
            aid_int = int(r.assay_id.split(":", 1)[1])
        except ValueError:
            continue
        if aid_int not in chembl_sourced_pubchem_aids:
            continue
        expected_ch_assay = chembl_sourced_pubchem_aids[aid_int]
        r_bucket = _endpoint_bucket(r)
        candidates = (
            [ch for ch in chembl_recs if ch.assay_id.upper() == expected_ch_assay.upper()]
            if expected_ch_assay
            else chembl_recs
        )
        for ch in candidates:
            if r.eligible_for_target_activity and not ch.eligible_for_target_activity:
                continue
            if ch.relationship != r.relationship:
                continue
            if ch.outcome.lower() != r.outcome.lower():
                continue
            if not _constructs_compatible_for_mirror(r.mechanism_class, ch.mechanism_class):
                continue
            if not _relations_compatible_for_mirror(r.standard_relation, ch.standard_relation):
                continue
            same_assay = bool(expected_ch_assay and ch.assay_id.upper() == expected_ch_assay.upper())
            ch_bucket = _endpoint_bucket(ch)
            # Allow an untyped PubChem concise record (endpoint_type=None -> OTHER) to mirror its
            # explicitly cited same ChEMBL assay ONLY when modalities are compatible.
            allow_untyped_mirror = (
                same_assay
                and r.endpoint_type is None
                and r_bucket == "OTHER"
                and (
                    r.assay_modality == ch.assay_modality
                    or "unspecified" in (r.assay_modality, ch.assay_modality)
                )
            )
            if r_bucket != ch_bucket and not allow_untyped_mirror:
                continue
            same_potency = (
                r.ac50_um is not None
                and ch.ac50_um is not None
                and abs(r.ac50_um - ch.ac50_um) <= max(1e-6, 0.02 * max(abs(r.ac50_um), abs(ch.ac50_um)))
            )
            if same_assay and (same_potency or (r.ac50_um is None and ch.ac50_um is None)):
                r.is_mirror_duplicate = True
                r.mirror_of_assay_id = ch.assay_id
                break
            if not expected_ch_assay and same_potency:
                r.is_mirror_duplicate = True
                r.mirror_of_assay_id = ch.assay_id
                break


def _endpoint_bucket(item: AssayEvidenceItem) -> str:
    et = str(item.endpoint_type or "").strip().upper()
    if et == "KD":
        return "KD"
    if et == "KI":
        return "KI"
    if et in ("IC50", "AC50"):
        return "IC50"
    if et == "EC50":
        return "EC50"
    if item.assay_modality == "direct_biophysical_binding":
        return "BIOPHYSICAL_BINDING"
    if item.assay_modality == "functional_agonist_antagonist":
        return "EC50"
    return "OTHER"


def _constructs_compatible_for_mirror(mech_a: str | None, mech_b: str | None) -> bool:
    ma = str(mech_a or "").strip().lower()
    mb = str(mech_b or "").strip().lower()
    a_mut = ma.startswith("mutant")
    b_mut = mb.startswith("mutant")
    if a_mut != b_mut:
        return False
    return not (a_mut and b_mut and ma != mb)


def _relations_compatible_for_mirror(rel_a: str | None, rel_b: str | None) -> bool:
    ra = (rel_a or "=").strip()
    rb = (rel_b or "=").strip()
    if ra == rb:
        return True
    if ra in (">", ">=") and rb in (">", ">="):
        return True
    return ra in ("<", "<=") and rb in ("<", "<=")


def _deduplicate_bindingdb_mirrors(
    existing_records: list[AssayEvidenceItem],
    bdb_items: list[AssayEvidenceItem],
) -> None:
    """Tag BindingDB records duplicating an existing ChEMBL/PubChem measurement (`is_mirror_duplicate=True`).

    Strict v0.4.0 matching requires compatible relationship bucket, outcome, construct/mutant state,
    endpoint family (`Kd`/`Ki` never collapses `IC50`/`EC50`), and relation direction, PLUS either:
    - shared citation (`PMID`, `DOI`, or `patent_id`), OR
    - reference-less ±2% potency match ONLY when at least one record lacks citation metadata and
      BindingDB does not carry an unshared explicit `patent_id`.
    """
    existing = [
        r
        for r in existing_records
        if r.source in ("chembl", "pubchem_bioassay")
        and not r.is_mirror_duplicate
        and r.eligible_for_target_activity
    ]
    if not existing or not bdb_items:
        return
    exact_tiers = {"EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"}
    for bdb in bdb_items:
        if not bdb.eligible_for_target_activity:
            continue
        bdb_is_exact = bdb.relationship in exact_tiers
        bdb_bucket = _endpoint_bucket(bdb)
        bdb_has_ref = bool(bdb.pmid or bdb.doi or bdb.patent_id)
        for ex in existing:
            ex_is_exact = ex.relationship in exact_tiers
            if bdb_is_exact != ex_is_exact:
                continue
            if bdb.outcome.lower() != ex.outcome.lower():
                continue
            if not _constructs_compatible_for_mirror(bdb.mechanism_class, ex.mechanism_class):
                continue
            ex_bucket = _endpoint_bucket(ex)
            if bdb_bucket != ex_bucket:
                continue
            if not _relations_compatible_for_mirror(bdb.standard_relation, ex.standard_relation):
                continue

            shared_pmid = bool(bdb.pmid and ex.pmid and bdb.pmid.strip() == ex.pmid.strip())
            shared_doi = bool(bdb.doi and ex.doi and bdb.doi.strip().lower() == ex.doi.strip().lower())
            shared_pat = bool(bdb.patent_id and ex.patent_id and bdb.patent_id.strip().upper() == ex.patent_id.strip().upper())
            same_potency = (
                bdb.ac50_um is not None
                and ex.ac50_um is not None
                and abs(bdb.ac50_um - ex.ac50_um) <= max(1e-6, 0.02 * max(abs(bdb.ac50_um), abs(ex.ac50_um)))
            )
            if shared_pmid or shared_doi or shared_pat:
                if same_potency or (bdb.ac50_um is None or ex.ac50_um is None):
                    bdb.is_mirror_duplicate = True
                    bdb.mirror_of_assay_id = ex.assay_id
                    break
            else:
                ex_has_ref = bool(ex.pmid or ex.doi or ex.patent_id)
                # Never collapse an explicit BindingDB patent record onto an unshared non-patent record!
                if bdb.patent_id and not shared_pat:
                    continue
                if same_potency and not (bdb_has_ref and ex_has_ref):
                    bdb.is_mirror_duplicate = True
                    bdb.mirror_of_assay_id = ex.assay_id
                    break


def _classify_direct_failure_mode(
    direct_failed_queries: Sequence[FailedQueryRecord],
    *,
    corrupted_pdb_collision: bool,
) -> tuple[bool, bool]:
    """Return ``(only_bindingdb_or_noncolliding_pdb_meta, only_noncolliding_pdb_meta)``."""
    if not direct_failed_queries:
        return False, False
    only_pdb_meta = all(
        not corrupted_pdb_collision
        and f.source == "rcsb_graphql"
        and f.error in _CORRUPTED_PDB_METADATA_ERRORS
        for f in direct_failed_queries
    )
    only_bdb_or_pdb_meta = all(
        f.source == "bindingdb"
        or (
            not corrupted_pdb_collision
            and f.source == "rcsb_graphql"
            and f.error in _CORRUPTED_PDB_METADATA_ERRORS
        )
        for f in direct_failed_queries
    )
    return only_bdb_or_pdb_meta, only_pdb_meta


def _classify_provenance_verdict(
    records: list[AssayEvidenceItem],
    pdb_hits: list[PdbCoCrystalHit],
    coverage: CoverageManifest,
    *,
    stereoisomer_records: list[AssayEvidenceItem] | None = None,
    stereoisomer_pdb_hits: list[PdbCoCrystalHit] | None = None,
    direct_failed_queries: Sequence[FailedQueryRecord] | None = None,
    corrupted_pdb_collision: bool = False,
) -> tuple[ProvenanceVerdict, str]:
    """Classify provenance strictly on EXACT_STEREO / same-stereo salt, target-eligible, non-mirror records.

    v0.3.1a1 strict rules:
    1. `STEREOISOMER_OR_RACEMATE` records NEVER vote on exact-stereo verdicts! If exact stereo is untested
       while an eligible stereoisomer/racemate is active (or has direct-contact PDB), emit
       `UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER`.
    2. PDB co-crystals ONLY count as eligible structural binding evidence when
       `contact_classification == "DIRECT_CHAIN_CONTACT"` and `eligible_for_target_activity is True`
       (remote chains in multi-subunit complexes like 9UUQ CUL4A/DDB1 can NEVER confirm binding!).
    3. Unconfirmed `primary_qhts` hits without confirmatory/literature/direct-contact PDB confirmation
       emit `PRIMARY_SCREEN_ACTIVE_UNCONFIRMED` (never `CONFIRMED_ACTIVE`).
    4. Assays whose target-conflict verification failed upstream (`UNVERIFIED_DUE_TO_UPSTREAM_FAILURE`)
       are ineligible and fail closed to `INCOMPLETE_COVERAGE`.
    """
    only_bdb_or_pdb_meta = False
    only_pdb_meta = False
    partial_cov_suffix = ""
    if not coverage.direct_evidence_complete:
        eff_direct = (
            list(direct_failed_queries)
            if direct_failed_queries is not None
            else list(coverage.failed_queries)
        )
        only_bdb_or_pdb_meta, only_pdb_meta = _classify_direct_failure_mode(
            eff_direct, corrupted_pdb_collision=corrupted_pdb_collision
        )
        if not only_bdb_or_pdb_meta:
            return (
                "INCOMPLETE_COVERAGE",
                "Direct evidence retrieval was incomplete. Review the available records before drawing conclusions.",
            )
        if only_pdb_meta:
            partial_cov_suffix = (
                " [Partial coverage warning: legacy corrupted PDB metadata mismatch(es) skipped; "
                "coverage.complete=False — review coverage.failed_queries and coverage.warnings.]"
            )
        else:
            partial_cov_suffix = (
                " [Partial coverage warning: BindingDB lookup failed (and/or legacy PDB metadata mismatch(es) skipped); "
                "coverage.complete=False — review coverage.failed_queries and coverage.warnings.]"
            )

    exact_tiers = ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE")
    all_records = list(records) + list(stereoisomer_records or [])
    all_pdb = list(pdb_hits) + list(stereoisomer_pdb_hits or [])

    exact_indep = [r for r in all_records if not r.is_mirror_duplicate and r.relationship in exact_tiers]
    stereo_indep = [
        r for r in all_records if not r.is_mirror_duplicate and r.relationship == "STEREOISOMER_OR_RACEMATE"
    ]

    eligible_recs = [r for r in exact_indep if r.eligible_for_target_activity]
    ineligible_conflict_recs = [
        r for r in exact_indep if r.ineligibility_reason == "high_target_annotation_conflict"
    ]
    ineligible_unverified_recs = [
        r for r in exact_indep if r.ineligibility_reason == "UNVERIFIED_DUE_TO_UPSTREAM_FAILURE"
    ]
    if not coverage.direct_evidence_complete and ineligible_unverified_recs:
        return (
            "INCOMPLETE_COVERAGE",
            (
                "Direct evidence retrieval was incomplete and target-conflict verification failed for one or more records. "
                "Review the available records before drawing conclusions."
            ),
        )

    # ONLY verified DIRECT_CHAIN_CONTACT exact-stereo PDB hits are eligible structural binding evidence!
    exact_direct_pdb = [
        p
        for p in all_pdb
        if p.relationship in exact_tiers
        and p.contact_classification == "DIRECT_CHAIN_CONTACT"
        and p.eligible_for_target_activity
    ]
    stereo_direct_pdb = [
        p
        for p in all_pdb
        if p.relationship == "STEREOISOMER_OR_RACEMATE"
        and p.contact_classification == "DIRECT_CHAIN_CONTACT"
        and p.eligible_for_target_activity
    ]

    conf_active = [
        r
        for r in eligible_recs
        if r.assay_role in ("confirmatory", "biophysical_dsf", "literature")
        and r.outcome.lower() == "active"
    ]
    primary_active = [
        r for r in eligible_recs if r.assay_role == "primary_qhts" and r.outcome.lower() == "active"
    ]
    inconclusive = [
        r for r in eligible_recs if r.outcome.lower() in ("inconclusive", "unspecified", "probe")
    ]
    inactive = [r for r in eligible_recs if r.outcome.lower() == "inactive"]
    conf_inactive = [
        r
        for r in eligible_recs
        if r.assay_role in ("confirmatory", "biophysical_dsf") and r.outcome.lower() == "inactive"
    ]

    # Detect cross-assay AND form-level (exact-parent vs salt/solvate) conflicts INDEPENDENTLY of PDB crystal contacts!
    # A crystal contact MUST NEVER suppress a functional/biochemical assay conflict!
    potent_active = [
        r for r in (conf_active + primary_active)
        if r.ac50_um is None or r.ac50_um <= 10.0
    ]
    if potent_active and inactive:
        compat_pairs = [
            (ra, ri)
            for ra in potent_active
            for ri in inactive
            if (
                ra.assay_id != ri.assay_id
                or conf_inactive
                or ra.relationship != ri.relationship
                or (ra.source == "bindingdb" and ri.source == "bindingdb")
            )
            and _mechanisms_compatible_for_conflict(
                ra.mechanism_class,
                ri.mechanism_class,
                modality_a=ra.assay_modality,
                modality_b=ri.assay_modality,
            )
        ]
        if compat_pairs:
            act_assays = sorted({ra.assay_id for ra, _ in compat_pairs})
            inact_assays = sorted({ri.assay_id for _, ri in compat_pairs})
            form_disagreement = any(ra.relationship != ri.relationship for ra, ri in compat_pairs)
            same_ref_bdb = all(
                ra.source == "bindingdb" and ri.source == "bindingdb" and ra.assay_id == ri.assay_id
                for ra, ri in compat_pairs
            )
            struct_note = (
                f" ({len(exact_direct_pdb)} direct-contact PDB structure(s) recorded independently; crystal contact does not override assay conflict.)"
                if exact_direct_pdb
                else ""
            )
            if same_ref_bdb and not form_disagreement:
                return (
                    "CONFLICTING_EXPERIMENTAL_EVIDENCE",
                    (
                        f"Unresolved opposite BindingDB outcomes (Active vs Inactive) bundled under the same reference "
                        f"{act_assays[:4]} without assay protocol text (e.g., distinct cellular readouts or assays in one "
                        f"publication): Active ({len({id(ra) for ra, _ in compat_pairs})} record(s)) vs Inactive "
                        f"({len({id(ri) for _, ri in compat_pairs})} record(s)). Inspect source assays before trusting activity.{struct_note}{partial_cov_suffix}"
                    ),
                )
            if form_disagreement and act_assays == inact_assays:
                parent_inact = any(
                    ri.relationship == "EXACT_STEREO" and ra.relationship == "SINGLE_API_SALT_OR_SOLVATE"
                    for ra, ri in compat_pairs
                )
                form_desc = (
                    "exact parent Inactive vs salt/solvate Active"
                    if parent_inact
                    else "exact parent Active vs salt/solvate Inactive"
                )
                return (
                    "CONFLICTING_EXPERIMENTAL_EVIDENCE",
                    (
                        f"Form-level disagreement ({form_desc}) within {act_assays[:4]}: "
                        f"Active ({len({id(ra) for ra, _ in compat_pairs})} record(s)) vs Inactive "
                        f"({len({id(ri) for _, ri in compat_pairs})} record(s)).{struct_note}{partial_cov_suffix}"
                    ),
                )
            return (
                "CONFLICTING_EXPERIMENTAL_EVIDENCE",
                (
                    f"Contradictory eligible exact-stereo outcomes in compatible mechanism class: Active in "
                    f"{act_assays[:4]} ({len({id(ra) for ra, _ in compat_pairs})} record(s)) vs Inactive in "
                    f"{inact_assays[:4]} ({len({id(ri) for _, ri in compat_pairs})} record(s)).{struct_note}{partial_cov_suffix}"
                ),
            )

    if conf_active:
        return (
            "CONFIRMED_ACTIVE",
            (
                f"Confirmed active across {len(conf_active)} eligible confirmatory/literature exact-stereo "
                f"record(s) and {len(exact_direct_pdb)} direct-contact exact-stereo PDB co-crystal(s).{partial_cov_suffix}"
            ),
        )
    if not coverage.direct_evidence_complete and not only_pdb_meta:
        return (
            "INCOMPLETE_COVERAGE",
            (
                "Direct evidence retrieval was incomplete (BindingDB unavailable without confirmed active or conflicting evidence). "
                "Review the available records before drawing conclusions."
            ),
        )

    if primary_active and not conf_inactive:
        struct_clause = (
            f" ({len(exact_direct_pdb)} direct-contact PDB co-crystal(s) noted independently; confirmatory functional assay still absent.)"
            if exact_direct_pdb
            else ""
        )
        return (
            "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED",
            (
                f"Active only in {len(primary_active)} eligible primary qHTS record(s) without confirmatory or "
                f"literature dose-response confirmation.{struct_clause}{partial_cov_suffix}"
            ),
        )
    if exact_direct_pdb:
        func_note = (
            f" ({len(inactive)} eligible functional assay record(s) reported Inactive)"
            if inactive
            else " (zero functional bioassay records located)"
        )
        return (
            "STRUCTURAL_DIRECT_CONTACT_ONLY",
            (
                f"Direct physical heavy-atom contact confirmed in {len(exact_direct_pdb)} exact-stereo "
                f"PDB co-crystal(s) without confirmatory functional bioactivity{func_note}.{partial_cov_suffix}"
            ),
        )
    if inconclusive and not conf_inactive:
        return (
            "PRIOR_INCONCLUSIVE_UNRESOLVED",
            f"{len(inconclusive)} eligible exact-stereo inconclusive record(s) with zero confirmatory follow-up.{partial_cov_suffix}",
        )
    if inactive or conf_inactive:
        return (
            "KNOWN_INACTIVE",
            f"Tested and confirmed inactive in {len(inactive)} eligible exact-stereo record(s) (confirmatory_inactive={len(conf_inactive)}).{partial_cov_suffix}",
        )

    has_non_pdb_meta_failure = any(
        not (
            not corrupted_pdb_collision
            and f.source == "rcsb_graphql"
            and f.error in _CORRUPTED_PDB_METADATA_ERRORS
        )
        for f in coverage.failed_queries
    )
    effective_complete = coverage.complete or (
        only_pdb_meta and coverage.omitted_by_cap == 0 and not has_non_pdb_meta_failure
    )

    # Exact stereo has zero eligible records; check whether an active stereoisomer/racemate exists!
    stereo_eligible_active = [
        r for r in stereo_indep if r.eligible_for_target_activity and r.outcome.lower() == "active"
    ]
    if stereo_eligible_active or stereo_direct_pdb:
        if coverage.omitted_by_cap > 0 or not effective_complete:
            prefix = (
                f"No exact single-API record located in checked subset ({coverage.omitted_by_cap} candidate(s) omitted by cap)"
            )
        else:
            prefix = "Exact stereoisomer has zero eligible direct records across searched sources"
        return (
            "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER",
            (
                f"{prefix}, while {len(stereo_eligible_active)} eligible "
                f"active record(s) and {len(stereo_direct_pdb)} direct-contact PDB hit(s) exist for a different "
                f"stereoisomer or racemate (not promoted to exact-stereo CONFIRMED_ACTIVE).{partial_cov_suffix}"
            ),
        )

    if ineligible_unverified_recs or (not effective_complete and not ineligible_conflict_recs):
        return (
            "INCOMPLETE_COVERAGE",
            (
                f"No exact single-API record located in checked subset ({len(ineligible_unverified_recs)} unverified due to "
                f"upstream failure, {len(coverage.failed_queries)} failed query(ies), {coverage.omitted_by_cap} omitted by cap)."
            ),
        )
    if ineligible_conflict_recs:
        return (
            "AMBIGUOUS_TARGET_ATTRIBUTION",
            f"Only {len(ineligible_conflict_recs)} record(s) exist, all quarantined due to HIGH TargetAnnotationConflict.{partial_cov_suffix}",
        )
    if not effective_complete:
        return (
            "INCOMPLETE_COVERAGE",
            f"No exact single-API record located in checked subset ({len(coverage.failed_queries)} upstream failure(s), {coverage.omitted_by_cap} omitted by cap).",
        )
    return (
        "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
        f"Zero eligible exact-stereo activity or direct-contact co-crystal records across all explicitly searched sources.{partial_cov_suffix}",
    )


def _fetch_chembl_target_activities_cached(
    tid: str,
    *,
    max_pages: int,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed: list[FailedQueryRecord],
    pagination_caps: list[str],
    chembl_checked: list[str],
) -> tuple[list[dict[str, Any]], int]:
    ckey = f"chembl_target_acts_v4:{tid}:{max_pages}"
    cached_bundle = local_cache.get_json("chembl_target_acts_v4", ckey)
    valid_cached_bundle = (
        isinstance(cached_bundle, dict)
        and isinstance(cached_bundle.get("acts"), list)
        and all(
            isinstance(x, dict)
            and isinstance(x.get("smiles"), str)
            and bool(x["smiles"].strip())
            for x in cached_bundle["acts"]
        )
        and (
            not cached_bundle.get("capped")
            or _parse_strict_nonneg_int(cached_bundle.get("omitted", 1)) is not None
        )
    )
    if valid_cached_bundle and isinstance(cached_bundle, dict):
        omitted = 0
        if cached_bundle.get("capped"):
            pagination_caps.append(str(cached_bundle["capped"]))
            omitted = int(cached_bundle.get("omitted", 1))
        chembl_checked.append(tid)
        return cached_bundle["acts"], omitted

    acts: list[dict[str, Any]] = []
    offset = 0
    page_failed = False
    capped_msg: str | None = None
    omitted_est = 0
    expected_total_cnt: int | None = None
    seen_analog_ids: set[str] = set()
    for _page in range(max_pages):
        res = http_get_json_resilient(
            sess,
            f"{CHEMBL_BASE}/activity.json",
            params={"target_chembl_id": tid, "limit": 500, "offset": offset},
            retries=2,
            timeout=30.0,
        )
        if not res.ok or not res.data:
            failed.append(
                FailedQueryRecord(source="chembl_activities", endpoint=f"{tid}:offset={offset}", error=res.error or "failed")
            )
            page_failed = True
            break
        if (
            not isinstance(res.data, dict)
            or not isinstance(res.data.get("activities"), list)
            or not isinstance(res.data.get("page_meta"), dict)
            or "total_count" not in res.data["page_meta"]
            or "next" not in res.data["page_meta"]
        ):
            failed.append(
                FailedQueryRecord(source="chembl_activities", endpoint=f"{tid}:offset={offset}", error="unexpected_chembl_schema")
            )
            page_failed = True
            break
        batch = res.data["activities"]
        pm = res.data["page_meta"]
        cur_tc = _parse_strict_nonneg_int(pm.get("total_count"))
        if cur_tc is None:
            failed.append(
                FailedQueryRecord(
                    source="chembl_activities",
                    endpoint=f"{tid}:offset={offset}",
                    error=f"invalid_total_count:{pm.get('total_count')!r}",
                )
            )
            page_failed = True
            break
        if expected_total_cnt is None:
            expected_total_cnt = cur_tc
        elif cur_tc != expected_total_cnt:
            failed.append(
                FailedQueryRecord(
                    source="chembl_activities",
                    endpoint=f"{tid}:offset={offset}",
                    error=f"total_count_drift:{expected_total_cnt}_to_{cur_tc}",
                )
            )
            page_failed = True
            break
        new_in_page = 0
        for a in batch:
            if not isinstance(a, dict) or a.get("target_chembl_id", tid) != tid:
                failed.append(
                    FailedQueryRecord(source="chembl_activities", endpoint=f"{tid}:offset={offset}", error="malformed_row_or_target_mismatch")
                )
                page_failed = True
                continue
            raw_aid = a.get("activity_id")
            if raw_aid is None or str(raw_aid).strip() == "":
                failed.append(
                    FailedQueryRecord(source="chembl_activities", endpoint=f"{tid}:offset={offset}", error="missing_activity_id")
                )
                page_failed = True
                continue
            aid_tok = str(raw_aid)
            if aid_tok in seen_analog_ids:
                continue
            seen_analog_ids.add(aid_tok)
            new_in_page += 1
            raw_smi = a.get("canonical_smiles")
            if raw_smi is not None and not isinstance(raw_smi, str):
                failed.append(
                    FailedQueryRecord(source="chembl_activities", endpoint=f"{tid}:offset={offset}", error="malformed_row_or_target_mismatch")
                )
                page_failed = True
                continue
            if not raw_smi or not raw_smi.strip():
                continue
            raw_sv = a.get("standard_value")
            if isinstance(raw_sv, float) and not math.isfinite(raw_sv):
                raw_sv = str(raw_sv)
            acts.append(
                {
                    "mol_id": a.get("molecule_chembl_id"),
                    "smiles": raw_smi.strip(),
                    "assay_id": a.get("assay_chembl_id"),
                    "std_type": a.get("standard_type"),
                    "std_rel": a.get("standard_relation"),
                    "std_val": raw_sv,
                    "units": a.get("standard_units"),
                    "pchembl": _parse_float(a.get("pchembl_value")),
                    "validity": a.get("data_validity_comment"),
                    "comment": a.get("activity_comment"),
                    "text_val": a.get("text_value"),
                    "std_text_val": a.get("standard_text_value"),
                    "assay_desc": str(a.get("assay_description") or "")[:200],
                }
            )
        has_next = bool(pm.get("next"))
        if not batch:
            if has_next or (expected_total_cnt is not None and len(seen_analog_ids) != expected_total_cnt):
                failed.append(
                    FailedQueryRecord(
                        source="chembl_activities",
                        endpoint=f"{tid}:offset={offset}",
                        error=f"truncated_pagination:unique_{len(seen_analog_ids)}_of_{expected_total_cnt}",
                    )
                )
                page_failed = True
            break
        if new_in_page == 0 and not page_failed:
            failed.append(
                FailedQueryRecord(
                    source="chembl_activities",
                    endpoint=f"{tid}:offset={offset}",
                    error=f"duplicate_or_nonadvancing_page:offset={offset}",
                )
            )
            page_failed = True
            break
        offset += len(batch)
        if not has_next:
            if expected_total_cnt is not None and len(seen_analog_ids) != expected_total_cnt:
                failed.append(
                    FailedQueryRecord(
                        source="chembl_activities",
                        endpoint=f"{tid}:offset={offset}",
                        error=f"incomplete_pagination:unique_{len(seen_analog_ids)}_of_{expected_total_cnt}",
                    )
                )
                page_failed = True
            break
        if _page == max_pages - 1 and has_next:
            capped_msg = f"chembl_target_activities:{tid}:capped_at_{offset}"
            omitted_est = max(1, expected_total_cnt - len(seen_analog_ids))
    if not page_failed:
        chembl_checked.append(tid)
        if capped_msg:
            pagination_caps.append(capped_msg)
        local_cache.set_json(
            "chembl_target_acts_v4",
            ckey,
            {"acts": acts, "capped": capped_msg, "omitted": omitted_est},
        )
        return acts, omitted_est
    return acts, 0


def _score_chembl_analog_rows(
    tid: str,
    acts: list[dict[str, Any]],
    identity: ChemicalIdentity,
    *,
    min_tanimoto: float,
    seen_conn: set[str],
    analogs: list[TestedAnalogHit],
) -> None:
    for a in acts:
        smi = a.get("smiles")
        if not isinstance(smi, str) or not smi.strip():
            continue
        try:
            fc = classify_mixture_fragments(smi)
        except ValueError:
            continue
        if fc.kind == "MULTI_API_MIXTURE" or not fc.parent_inchikey or not fc.parent_canonical_smiles:
            continue
        conn = fc.parent_inchikey.split("-")[0]
        if conn in seen_conn:
            continue
        sim = compute_morgan_tanimoto(identity.parent_canonical_smiles, fc.parent_canonical_smiles)
        if sim < min_tanimoto:
            continue
        seen_conn.add(conn)
        raw_val = a.get("std_val")
        units = str(a.get("units") or "").strip()
        pchembl = _parse_float(a.get("pchembl"))
        ac50_um = convert_potency_to_um(
            raw_val,
            units,
            pchembl_value=pchembl if units != "%" else None,
        )
        is_qhts = "pubchem bioassay" in str(a.get("assay_desc") or "").lower()
        outcome = parse_chembl_activity_outcome(
            activity_comment=a.get("comment"),
            standard_type=a.get("std_type"),
            standard_relation=a.get("std_rel"),
            ac50_um=ac50_um,
            pchembl_value=pchembl,
            data_validity_comment=a.get("validity"),
            is_qhts=is_qhts,
            standard_value=_parse_float(raw_val),
            standard_units=units,
            text_value=a.get("text_val"),
            standard_text_value=a.get("std_text_val"),
            assay_description=a.get("assay_desc"),
        )
        analogs.append(
            TestedAnalogHit(
                source="chembl",
                identifier=str(a.get("mol_id") or conn),
                smiles=fc.parent_canonical_smiles,
                inchikey=fc.parent_inchikey,
                tanimoto=sim,
                outcome=outcome,
                ac50_um=ac50_um,
                assay_id=str(a.get("assay_id") or tid),
                url=f"https://www.ebi.ac.uk/chembl/compound_report_card/{a.get('mol_id')}/",
            )
        )


def _collect_pdb_tested_analogs(
    uid: str,
    identity: ChemicalIdentity,
    *,
    min_tanimoto: float,
    sess: httpx.Client,
    local_cache: LitmusCache,
    seen_conn: set[str],
    failed: list[FailedQueryRecord],
    analogs: list[TestedAnalogHit],
) -> tuple[int, list[FailedQueryRecord]]:
    pdb_ligs, pdb_cnt, pdb_fail = fetch_pdb_cocrystals_for_uniprot(uid, client=sess, cache=local_cache)
    failed.extend(pdb_fail)
    for lig in pdb_ligs:
        pdb_id = str(lig.get("pdb_id") or "").strip().upper()
        ccd_label = str(lig.get("ccd_id") or "").strip().upper() or "UNKNOWN"
        lig_smi = lig.get("smiles")
        raw_ik = str(lig.get("inchikey") or "").strip().upper()
        valid_lig_ik = raw_ik if _INCHIKEY_RE.fullmatch(raw_ik) else None
        rec = reconcile_reference_structure(
            lig.get("inchikey"), lig.get("smiles"), require_raw_match=False
        )
        disag = lig.get("disagreement_reason") or rec.disagreement_reason
        if disag is not None:
            ref_conns = {
                k.split("-")[0]
                for k in (rec.deposited_inchikey, rec.derived_raw_inchikey, rec.parent_inchikey)
                if k
            }
            if disag == "deposited_inchikey_vs_smiles_mismatch" or (
                identity.inchikey_connectivity and identity.inchikey_connectivity in ref_conns
            ):
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_label}",
                        error=str(disag),
                    )
                )
                continue
        if not isinstance(lig_smi, str) or not lig_smi.strip():
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql",
                    endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_label}",
                    error=str(lig.get("unresolved_reason") or "missing_pdb_ligand_smiles"),
                )
            )
            continue
        smi_clean = lig_smi.strip()
        try:
            fc = classify_mixture_fragments(smi_clean)
        except ValueError:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql",
                    endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_label}",
                    error=str(lig.get("unresolved_reason") or "unparseable_pdb_ligand_smiles"),
                )
            )
            continue
        if fc.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
            continue
        if not fc.parent_canonical_smiles:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql",
                    endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_label}",
                    error=str(lig.get("unresolved_reason") or "unresolved_pdb_ligand_structure"),
                )
            )
            continue
        _, derived_lig_ik = _parse_smiles_with_inchikey(smi_clean)
        if derived_lig_ik is not None:
            eff_ik = (
                fc.parent_inchikey
                if (fc.parent_inchikey and _INCHIKEY_RE.fullmatch(fc.parent_inchikey))
                else valid_lig_ik
            )
        else:
            eff_ik = valid_lig_ik
        if not eff_ik:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql",
                    endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_label}",
                    error=str(lig.get("unresolved_reason") or "unresolved_pdb_ligand_inchikey"),
                )
            )
            continue
        conn = eff_ik.split("-")[0]
        if conn in seen_conn:
            continue
        sim = compute_morgan_tanimoto(identity.parent_canonical_smiles, fc.parent_canonical_smiles)
        if sim >= min_tanimoto:
            seen_conn.add(conn)
            analogs.append(
                TestedAnalogHit(
                    source="pdb",
                    identifier=f"{pdb_id}:{ccd_label}",
                    smiles=fc.parent_canonical_smiles,
                    inchikey=eff_ik,
                    tanimoto=sim,
                    outcome="Co-crystallized",
                    ac50_um=None,
                    assay_id=f"PDB:{pdb_id}",
                    url=f"https://www.rcsb.org/structure/{pdb_id}",
                )
            )
    return pdb_cnt, pdb_fail


def find_tested_analogs(
    uniprot_id: str,
    compound: str | ChemicalIdentity,
    *,
    min_tanimoto: float = 0.70,
    max_results: int = 15,
    max_pages: int = 4,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> tuple[list[TestedAnalogHit], CoverageManifest]:
    """Find closely related tested analogs (Morgan r=2 Tanimoto >= min_tanimoto) in ChEMBL + RCSB PDB."""
    uid = _normalize_uniprot_id(uniprot_id)
    min_tanimoto = validate_finite_float(
        min_tanimoto, field_name="min_tanimoto", min_value=0.0, max_value=1.0
    )
    max_results = _validate_positive_int(max_results, field_name="max_results")
    max_pages = _validate_positive_int(max_pages, field_name="max_pages")
    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        identity = (
            compound
            if isinstance(compound, ChemicalIdentity)
            else resolve_chemical_identity(compound, expand_related_cids=False, client=sess, cache=local_cache)
        )
        _, _, chembl_tids, _, _, _, failed = _resolve_target_metadata(uid, client=sess, cache=local_cache)
        for fl in identity.failed_lookups:
            failed.append(FailedQueryRecord(source="identity_resolution", endpoint=identity.query, error=fl))

        analogs: list[TestedAnalogHit] = []
        seen_conn: set[str] = {identity.inchikey_connectivity}
        pagination_caps: list[str] = []
        chembl_checked: list[str] = []
        omitted_by_cap = 0

        for tid in chembl_tids[:2]:
            acts, tid_omitted = _fetch_chembl_target_activities_cached(
                tid,
                max_pages=max_pages,
                sess=sess,
                local_cache=local_cache,
                failed=failed,
                pagination_caps=pagination_caps,
                chembl_checked=chembl_checked,
            )
            omitted_by_cap += tid_omitted
            _score_chembl_analog_rows(
                tid,
                acts,
                identity,
                min_tanimoto=min_tanimoto,
                seen_conn=seen_conn,
                analogs=analogs,
            )

        pdb_cnt, pdb_fail = _collect_pdb_tested_analogs(
            uid,
            identity,
            min_tanimoto=min_tanimoto,
            sess=sess,
            local_cache=local_cache,
            seen_conn=seen_conn,
            failed=failed,
            analogs=analogs,
        )

        analogs.sort(key=lambda x: -x.tanimoto)
        sources_searched: list[str] = []
        if chembl_checked:
            sources_searched.append("chembl_target_activities")
        if pdb_cnt > 0 or not pdb_fail:
            sources_searched.append("rcsb_pdb")

        cov = CoverageManifest(
            sources_searched=sources_searched,
            chembl_targets_checked=chembl_checked,
            pdb_entries_checked=pdb_cnt,
            omitted_by_cap=omitted_by_cap,
            quarantined_mixture_cids_excluded=[q.cid for q in identity.quarantined_mixtures],
            pagination_caps_hit=pagination_caps,
            failed_queries=failed,
            complete=(len(failed) == 0 and omitted_by_cap == 0),
        )
        return analogs[:max_results], cov
    finally:
        if own_client:
            sess.close()


def _collect_pubchem_provenance_evidence(
    uid: str,
    gene_symbol: str | None,
    curated: Mapping[str, Any],
    dynamic_aids: Sequence[tuple[int, str]],
    rel_by_cid: Mapping[int, str],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    batch_ctx: dict[str, Any] | None,
    failed: list[FailedQueryRecord],
    seen_ev: set[tuple[str, str, str]],
    evidence: list[AssayEvidenceItem],
) -> tuple[list[int], set[int], list[TargetAnnotationConflict], dict[int, str | None], int, int, int]:
    aid_role_pairs: list[tuple[int, str]] = (
        [(a, "primary_qhts") for a in curated.get("primary_qhts", [])]
        + [(a, "biophysical_dsf") for a in curated.get("biophysical_dsf", [])]
        + [(a, "confirmatory") for a in curated.get("confirmatory", [])]
    )
    known_aids = {a for a, _ in aid_role_pairs}
    for da, drole in dynamic_aids:
        if da not in known_aids:
            aid_role_pairs.append((da, drole))
            known_aids.add(da)

    aids_checked: list[int] = []
    aids_with_compound_obs: set[int] = set()
    target_conflicts: list[TargetAnnotationConflict] = []
    chembl_sourced_pubchem_aids: dict[int, str | None] = {}
    pre_conflicts = batch_ctx.get("aid_conflicts") if batch_ctx is not None else None
    pre_tables = batch_ctx.get("aid_tables") if batch_ctx is not None else None
    candidate_records = attempted_records = succeeded_records = 0

    for aid, role in aid_role_pairs:
        if pre_conflicts is not None and aid in pre_conflicts:
            c_list, c_err = pre_conflicts[aid]
            c_list = list(c_list)
        else:
            c_list, c_err = detect_target_annotation_conflicts(
                aid, requested_uniprot=uid, expected_gene=gene_symbol, client=sess, cache=local_cache
            )
        if c_err:
            failed.append(c_err)
        target_conflicts.extend(c_list)
        has_high_conflict = any(c.severity == "HIGH" for c in c_list)

        raw_aid_descr = local_cache.get_json("pubchem_aid_descr_v2", f"aid_descr_v2:{aid}")
        aid_descr = raw_aid_descr if _is_valid_pubchem_aid_descr(raw_aid_descr, aid) else {}
        aid_title = str(aid_descr.get("name") or f"AID {aid}")
        raw_desc_list = aid_descr.get("description") if isinstance(aid_descr.get("description"), list) else []
        raw_proto_list = aid_descr.get("protocol") if isinstance(aid_descr.get("protocol"), list) else []
        aid_full_desc = " ".join(str(x) for x in (list(raw_desc_list) + list(raw_proto_list)))[:1500]
        aid_readout = detect_assay_readout_technology(aid_title, assay_description=aid_full_desc)
        aid_source_obj = aid_descr.get("aid_source")
        src_db = aid_source_obj.get("db") if isinstance(aid_source_obj, dict) else None
        if isinstance(src_db, dict) and str(src_db.get("name") or "").strip().lower() == "chembl":
            src_id_obj = src_db.get("source_id")
            src_id = src_id_obj.get("str") if isinstance(src_id_obj, dict) else None
            chembl_sourced_pubchem_aids[aid] = str(src_id) if src_id else None

        modality, mech_cls, eligible, inelig_reason = classify_assay_modality_and_eligibility(
            assay_title=aid_title,
            has_high_target_conflict=has_high_conflict,
            unverified_due_to_upstream_failure=(c_err is not None),
        )
        tbl, err = (
            pre_tables[aid]
            if (pre_tables is not None and aid in pre_tables)
            else load_pubchem_aid_by_cid(aid, client=sess)
        )
        if err:
            failed.append(err)
            continue
        aids_checked.append(aid)
        for cid, rel in rel_by_cid.items():
            cid_rows = (tbl or {}).get(cid, [])
            if cid_rows:
                aids_with_compound_obs.add(aid)
            for row in cid_rows:
                candidate_records += 1
                attempted_records += 1
                sid = str(row.get("sid") or cid)
                k = ("pubchem_bioassay", f"AID:{aid}", sid)
                if k in seen_ev:
                    succeeded_records += 1
                    continue
                seen_ev.add(k)
                succeeded_records += 1
                evidence.append(
                    AssayEvidenceItem(
                        source="pubchem_bioassay",
                        assay_id=f"AID:{aid}",
                        assay_name=aid_title[:160],
                        assay_role=role,  # type: ignore[arg-type]
                        assay_modality=modality,
                        readout_technology=aid_readout,
                        mechanism_class=mech_cls,
                        eligible_for_target_activity=eligible,
                        ineligibility_reason=inelig_reason,
                        substance_or_activity_id=sid,
                        matched_cid=cid,
                        relationship=rel,
                        tanimoto=1.0,
                        outcome=str(row.get("outcome") or "Unspecified"),
                        endpoint_type=str(row.get("endpoint_type") or "").strip().upper() or None,
                        standard_relation=str(row.get("standard_relation") or "").strip() or None,
                        ac50_um=_parse_float(row.get("ac50_um")),
                        curve_class=row.get("curve_class"),
                        comment=row.get("comment"),
                        url=f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}",
                    )
                )
    return (
        aids_checked,
        aids_with_compound_obs,
        target_conflicts,
        chembl_sourced_pubchem_aids,
        candidate_records,
        attempted_records,
        succeeded_records,
    )


def _fetch_chembl_molecule_smiles(
    a: Mapping[str, Any],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
) -> tuple[str | None, str | None, str | None]:
    # Never fall back to identity.parent_canonical_smiles when ChEMBL omits or
    # supplies unparseable `canonical_smiles`: validate/fetch by molecule_chembl_id or fail closed.
    cand_smi: str | None = None
    smi_err: str | None = None
    raw_inline_smi = a.get("canonical_smiles")
    if raw_inline_smi is not None and str(raw_inline_smi).strip():
        inline_s = str(raw_inline_smi).strip()
        if Chem.MolFromSmiles(inline_s) is not None:
            cand_smi = inline_s
        else:
            smi_err = "invalid_canonical_smiles"
    mol_mid = str(a.get("molecule_chembl_id") or "").strip() or None
    if cand_smi or smi_err is not None or not mol_mid:
        return cand_smi, mol_mid, smi_err

    mol_mid_u = mol_mid.upper()
    cached_msmi = local_cache.get_json("chembl_mol_smiles_v1", mol_mid_u)
    if (
        isinstance(cached_msmi, dict)
        and str(cached_msmi.get("molecule_chembl_id") or "").strip().upper() == mol_mid_u
        and isinstance(cached_msmi.get("canonical_smiles"), str)
        and cached_msmi["canonical_smiles"].strip()
        and Chem.MolFromSmiles(cached_msmi["canonical_smiles"].strip()) is not None
    ):
        return cached_msmi["canonical_smiles"].strip(), mol_mid, None

    m_res = http_get_json_resilient(sess, f"{CHEMBL_BASE}/molecule/{mol_mid_u}.json", retries=2)
    if not m_res.ok or not isinstance(m_res.data, dict):
        return None, mol_mid, m_res.error or "chembl_molecule_fetch_failed"
    ret_mid = str(m_res.data.get("molecule_chembl_id") or "").strip().upper()
    if ret_mid != mol_mid_u:
        return None, mol_mid, f"chembl_molecule_id_mismatch:{ret_mid or 'missing'}"
    m_structs = m_res.data.get("molecule_structures")
    raw_msmi = m_structs.get("canonical_smiles") if isinstance(m_structs, dict) else None
    if not isinstance(raw_msmi, str) or not raw_msmi.strip():
        return None, mol_mid, "missing_canonical_smiles"
    if Chem.MolFromSmiles(raw_msmi.strip()) is None:
        return None, mol_mid, "invalid_canonical_smiles"
    cand_smi = raw_msmi.strip()
    local_cache.set_json(
        "chembl_mol_smiles_v1",
        mol_mid_u,
        {"molecule_chembl_id": mol_mid_u, "canonical_smiles": cand_smi},
    )
    return cand_smi, mol_mid, None


def _build_chembl_evidence_item(
    a: Mapping[str, Any],
    *,
    aid_str: str,
    act_id: str,
    identity: ChemicalIdentity,
    qhts_mirrors: Mapping[str, int],
    aids_with_compound_obs: set[int],
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed: list[FailedQueryRecord],
) -> AssayEvidenceItem | None:
    raw_val = a.get("standard_value")
    val = _parse_float(raw_val)
    units = str(a.get("standard_units") or "").strip()
    pchembl = _parse_float(a.get("pchembl_value"))
    ac50_um = convert_potency_to_um(raw_val, units, pchembl_value=pchembl if units != "%" else None)
    comment = str(a.get("activity_comment") or "")
    text_val = a.get("text_value")
    std_text_val = a.get("standard_text_value")
    assay_desc = str(a.get("assay_description") or "")
    low_desc = assay_desc.lower()

    mirror_aid: int | None = qhts_mirrors.get(aid_str)
    if mirror_aid is None and "pubchem bioassay" in low_desc:
        m_aid = re.search(r"\baid\s*[:#]?\s*(\d+)\b", low_desc)
        if m_aid:
            mirror_aid = int(m_aid.group(1))
    is_qhts = mirror_aid is not None or "pubchem bioassay" in low_desc or "qhts" in low_desc
    is_mirror_dup = mirror_aid is not None and mirror_aid in aids_with_compound_obs

    outcome = parse_chembl_activity_outcome(
        activity_comment=comment,
        standard_type=a.get("standard_type"),
        standard_relation=a.get("standard_relation"),
        ac50_um=ac50_um,
        pchembl_value=pchembl,
        data_validity_comment=a.get("data_validity_comment"),
        is_qhts=is_qhts,
        standard_value=val,
        standard_units=units,
        text_value=text_val,
        standard_text_value=std_text_val,
        assay_description=assay_desc,
    )
    modality, mech_cls, eligible, inelig_reason = classify_assay_modality_and_eligibility(
        assay_title=assay_desc,
        assay_type=a.get("assay_type"),
        standard_type=a.get("standard_type"),
        assay_organism=a.get("assay_organism") or a.get("target_organism"),
    )
    cand_smi, mol_mid, smi_err = _fetch_chembl_molecule_smiles(a, sess=sess, local_cache=local_cache)
    if cand_smi:
        try:
            rel, tan, _ = classify_relationship(
                identity.parent_canonical_smiles, identity.parent_inchikey, cand_smi
            )
        except ValueError:
            cand_smi = None
            smi_err = "invalid_canonical_smiles"
    if not cand_smi:
        rel = "UNRESOLVED_STRUCTURE"
        tan = None
        eligible = False
        inelig_reason = "unresolved_chembl_molecule_structure"
        failed.append(
            FailedQueryRecord(
                source="chembl_molecule_structure",
                endpoint=f"{mol_mid or 'unknown'}:{act_id}",
                error=smi_err or "missing_canonical_smiles",
            )
        )
    elif rel == "QUARANTINED_MULTI_API_MIXTURE":
        return None

    std_rel_clean = str(a.get("standard_relation") or "").strip() or None
    if comment:
        display_comment: str | None = comment
    elif text_val or std_text_val:
        display_comment = str(text_val or std_text_val)
    else:
        std_type_str = str(a.get("standard_type") or "").strip()
        val_str = f"{val} {units}".strip() if val is not None else ""
        if std_type_str and val_str:
            display_comment = (
                f"{std_type_str}{std_rel_clean}{val_str}"
                if std_rel_clean
                else f"{std_type_str} {val_str}"
            )
        else:
            display_comment = (
                " ".join(p for p in (std_type_str, std_rel_clean or "", val_str) if p) or None
            )
    return AssayEvidenceItem(
        source="chembl",
        assay_id=aid_str,
        assay_name=assay_desc[:160] or None,
        assay_role="primary_qhts" if is_qhts else "literature",
        assay_modality=modality,
        readout_technology=detect_assay_readout_technology(
            assay_desc, standard_type=a.get("standard_type"), comment=comment
        ),
        mechanism_class=mech_cls,
        eligible_for_target_activity=eligible,
        ineligibility_reason=inelig_reason,
        substance_or_activity_id=act_id,
        matched_chembl_id=mol_mid,
        relationship=rel,
        tanimoto=tan,
        outcome=outcome,
        endpoint_type=str(a.get("standard_type") or "").strip().upper() or None,
        standard_relation=std_rel_clean,
        ac50_um=ac50_um,
        pmid=str(a.get("pmid") or "").strip() or None,
        doi=str(a.get("doi") or "").strip() or None,
        comment=display_comment,
        is_mirror_duplicate=is_mirror_dup,
        mirror_of_assay_id=f"AID:{mirror_aid}" if mirror_aid is not None else None,
        url=f"https://www.ebi.ac.uk/chembl/assay_report_card/{aid_str}/",
    )


def _collect_chembl_provenance_evidence(
    identity: ChemicalIdentity,
    chembl_tids: Sequence[str],
    curated: Mapping[str, Any],
    aids_with_compound_obs: set[int],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed: list[FailedQueryRecord],
    seen_ev: set[tuple[str, str, str]],
    evidence: list[AssayEvidenceItem],
) -> tuple[list[str], list[str], int, int, int]:
    qhts_mirrors: dict[str, int] = dict(curated.get("qhts_mirror_chembl_assays") or {})
    chembl_mols_to_query = list(
        dict.fromkeys([m for m in ([identity.chembl_id, *identity.related_chembl_ids]) if m])
    )
    chembl_parents_to_query = list(dict.fromkeys([m for m in identity.parent_chembl_ids if m]))
    chembl_mols_checked = list(dict.fromkeys([*chembl_mols_to_query, *chembl_parents_to_query]))
    chembl_targets_queried: list[str] = []
    candidate_records = attempted_records = succeeded_records = 0

    if not ((chembl_mols_to_query or chembl_parents_to_query) and chembl_tids):
        return chembl_mols_checked, chembl_targets_queried, 0, 0, 0

    query_specs: list[tuple[str, list[str]]] = []
    for i in range(0, len(chembl_mols_to_query), 20):
        query_specs.append(("molecule_chembl_id", chembl_mols_to_query[i : i + 20]))
    for i in range(0, len(chembl_parents_to_query), 20):
        query_specs.append(("parent_molecule_chembl_id", chembl_parents_to_query[i : i + 20]))

    for tid in chembl_tids:
        tid_ok = False
        for filter_field, m_chunk in query_specs:
            offset = 0
            chunk_expected_total: int | None = None
            chunk_unique_keys: set[str] = set()
            while True:
                params: dict[str, Any] = {"target_chembl_id": tid, "limit": 200, "offset": offset}
                if len(m_chunk) == 1:
                    params[filter_field] = m_chunk[0]
                else:
                    params[f"{filter_field}__in"] = ",".join(m_chunk)
                res = http_get_json_resilient(sess, f"{CHEMBL_BASE}/activity.json", params=params, retries=2)
                if not res.ok or not res.data:
                    failed.append(
                        FailedQueryRecord(
                            source="chembl",
                            endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                            error=res.error or "failed",
                        )
                    )
                    break
                if (
                    not isinstance(res.data, dict)
                    or not isinstance(res.data.get("activities"), list)
                    or not isinstance(res.data.get("page_meta"), dict)
                    or "total_count" not in res.data["page_meta"]
                    or "next" not in res.data["page_meta"]
                ):
                    keys_preview = (
                        sorted(res.data.keys())[:5]
                        if isinstance(res.data, dict)
                        else [type(res.data).__name__]
                    )
                    failed.append(
                        FailedQueryRecord(
                            source="chembl",
                            endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                            error=f"unexpected_chembl_schema:{keys_preview}",
                        )
                    )
                    break
                batch = res.data["activities"]
                pm = res.data["page_meta"]
                cur_tc = _parse_strict_nonneg_int(pm.get("total_count"))
                if cur_tc is None:
                    failed.append(
                        FailedQueryRecord(
                            source="chembl",
                            endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                            error=f"invalid_total_count:{pm.get('total_count')!r}",
                        )
                    )
                    break
                if offset == 0:
                    chunk_expected_total = cur_tc
                    candidate_records += chunk_expected_total
                elif chunk_expected_total is not None and cur_tc != chunk_expected_total:
                    failed.append(
                        FailedQueryRecord(
                            source="chembl",
                            endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                            error=f"total_count_drift:{chunk_expected_total}_to_{cur_tc}",
                        )
                    )
                    break
                tid_ok = True
                new_in_page = 0
                for row_idx, a in enumerate(batch):
                    attempted_records += 1
                    if not isinstance(a, dict) or a.get("target_chembl_id", tid) != tid:
                        failed.append(
                            FailedQueryRecord(
                                source="chembl",
                                endpoint=f"{tid}:offset={offset}:row={row_idx}",
                                error="malformed_row_or_target_mismatch",
                            )
                        )
                        continue
                    aid_str = str(a.get("assay_chembl_id") or tid)
                    raw_act_id = a.get("activity_id")
                    if raw_act_id is None or str(raw_act_id).strip() == "":
                        failed.append(
                            FailedQueryRecord(
                                source="chembl",
                                endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}:row={row_idx}",
                                error="missing_activity_id",
                            )
                        )
                        act_id = f"missing_id:{offset}:{row_idx}"
                    else:
                        act_id = str(raw_act_id)
                    if act_id in chunk_unique_keys:
                        continue
                    chunk_unique_keys.add(act_id)
                    new_in_page += 1
                    k = ("chembl", aid_str, act_id)
                    if k in seen_ev:
                        continue
                    seen_ev.add(k)
                    succeeded_records += 1
                    ev_item = _build_chembl_evidence_item(
                        a,
                        aid_str=aid_str,
                        act_id=act_id,
                        identity=identity,
                        qhts_mirrors=qhts_mirrors,
                        aids_with_compound_obs=aids_with_compound_obs,
                        sess=sess,
                        local_cache=local_cache,
                        failed=failed,
                    )
                    if ev_item is not None:
                        evidence.append(ev_item)
                has_next = bool(pm.get("next"))
                if not batch:
                    if has_next or (chunk_expected_total is not None and len(chunk_unique_keys) != chunk_expected_total):
                        failed.append(
                            FailedQueryRecord(
                                source="chembl",
                                endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                                error=f"truncated_pagination:unique_{len(chunk_unique_keys)}_of_{chunk_expected_total}",
                            )
                        )
                    break
                if new_in_page == 0:
                    failed.append(
                        FailedQueryRecord(
                            source="chembl",
                            endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                            error=f"duplicate_or_nonadvancing_page:unique_{len(chunk_unique_keys)}_of_{chunk_expected_total}",
                        )
                    )
                    break
                offset += len(batch)
                if not has_next:
                    if chunk_expected_total is not None and len(chunk_unique_keys) != chunk_expected_total:
                        failed.append(
                            FailedQueryRecord(
                                source="chembl",
                                endpoint=f"{','.join(m_chunk)}:{tid}:offset={offset}",
                                error=f"duplicate_or_truncated_pagination:unique_{len(chunk_unique_keys)}_of_{chunk_expected_total}",
                            )
                        )
                    break
                time.sleep(0.03)
        if tid_ok:
            chembl_targets_queried.append(tid)

    if identity.chembl_hierarchy_unverified:
        failed.append(
            FailedQueryRecord(
                source="chembl_hierarchy",
                endpoint=f"{','.join(chembl_mols_to_query)}:{','.join(chembl_tids)}",
                error="missing_molecule_hierarchy_cannot_verify_salt_coverage",
            )
        )
    return chembl_mols_checked, chembl_targets_queried, candidate_records, attempted_records, succeeded_records


def _collect_pdb_provenance_hits(
    uid: str,
    identity: ChemicalIdentity,
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    batch_ctx: dict[str, Any] | None,
    failed: list[FailedQueryRecord],
    skipped_corrupted_out: list[dict[str, Any]] | None = None,
    collision_flag_out: list[bool] | None = None,
) -> tuple[list[PdbCoCrystalHit], int, list[FailedQueryRecord]]:
    if batch_ctx is not None and "pdb_cocrystals" in batch_ctx:
        pdb_ligs, pdb_entries_cnt, pdb_fail = batch_ctx["pdb_cocrystals"]
        pdb_ligs = list(pdb_ligs)
        pdb_fail = list(pdb_fail)
    else:
        pdb_ligs, pdb_entries_cnt, pdb_fail = fetch_pdb_cocrystals_for_uniprot(
            uid, client=sess, cache=local_cache
        )
    failed.extend(pdb_fail)
    all_pdb_hits: list[PdbCoCrystalHit] = []
    for lig in pdb_ligs:
        pdb_id = str(lig.get("pdb_id") or "").strip().upper()
        ccd_id = str(lig.get("ccd_id") or "").strip().upper()
        lig_smi = lig.get("smiles")
        raw_ik = str(lig.get("inchikey") or "").strip().upper() or None
        lig_ik = raw_ik if (raw_ik and _INCHIKEY_RE.fullmatch(raw_ik)) else None
        rec = reconcile_reference_structure(
            lig.get("inchikey"), lig.get("smiles"), require_raw_match=False
        )
        disag = lig.get("disagreement_reason") or rec.disagreement_reason
        if disag is not None:
            ref_conns = {
                k.split("-")[0]
                for k in (rec.deposited_inchikey, rec.derived_raw_inchikey, rec.parent_inchikey)
                if k
            }
            collides = bool(
                identity.inchikey_connectivity and identity.inchikey_connectivity in ref_conns
            )
            if disag == "deposited_inchikey_vs_smiles_mismatch" or collides:
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_id or 'unknown'}",
                        error=str(disag),
                    )
                )
                if str(disag) in _CORRUPTED_PDB_METADATA_ERRORS:
                    if skipped_corrupted_out is not None:
                        skipped_corrupted_out.append(
                            {
                                "pdb_id": pdb_id,
                                "comp_id": ccd_id,
                                "scope": "same_uniprot",
                                "release_date": lig.get("release_date"),
                                "deposited_inchikey": rec.deposited_inchikey,
                                "derived_inchikey": rec.derived_raw_inchikey,
                                "reason": str(disag),
                            }
                        )
                    if collides and collision_flag_out is not None:
                        collision_flag_out.append(True)
                continue
        rel: str | None = None
        tan: float | None = None
        has_valid_smiles = False
        if isinstance(lig_smi, str) and lig_smi.strip():
            smi_clean = lig_smi.strip()
            mol_lig, derived_lig_ik = _parse_smiles_with_inchikey(smi_clean)
            if mol_lig is not None and derived_lig_ik is not None:
                try:
                    rel, tan, _ = classify_relationship(
                        identity.parent_canonical_smiles, identity.parent_inchikey, smi_clean
                    )
                    has_valid_smiles = True
                except ValueError:
                    rel = None
            elif mol_lig is not None:
                try:
                    fc = classify_mixture_fragments(smi_clean)
                except ValueError:
                    fc = None
                if fc is not None and fc.kind == "MULTI_API_MIXTURE":
                    rel, tan = "QUARANTINED_MULTI_API_MIXTURE", None
                    has_valid_smiles = True
                elif lig_ik:
                    has_valid_smiles = True
                    if fc is not None and fc.kind == "STEREOISOMER_MIXTURE":
                        shared_conn = fc.api_inchikeys[0].split("-")[0] if fc.api_inchikeys else ""
                        if identity.inchikey_connectivity and (
                            lig_ik.split("-")[0] == identity.inchikey_connectivity
                            or shared_conn == identity.inchikey_connectivity
                        ):
                            rel, tan = "STEREOISOMER_OR_RACEMATE", None
                        else:
                            cand_smi = (
                                fc.api_smiles_list[0]
                                if fc.api_smiles_list
                                else Chem.MolToSmiles(mol_lig, canonical=True)
                            )
                            tan = compute_morgan_tanimoto(identity.parent_canonical_smiles, cand_smi)
                            rel = "TESTED_ANALOG_NEIGHBOR" if tan >= 0.70 else "UNRELATED"
                    elif (
                        fc is not None
                        and fc.enhanced_stereo_groups
                        and identity.inchikey_connectivity
                        and lig_ik.split("-")[0] == identity.inchikey_connectivity
                    ):
                        rel, tan = "STEREOISOMER_OR_RACEMATE", None
                    elif lig_ik == identity.parent_inchikey:
                        rel, tan = "EXACT_STEREO", 1.0
                    elif (
                        identity.inchikey_connectivity
                        and lig_ik.split("-")[0] == identity.inchikey_connectivity
                    ):
                        rel, tan = "STEREOISOMER_OR_RACEMATE", None
                    else:
                        cand_smi = (
                            fc.parent_canonical_smiles
                            if (fc is not None and fc.parent_canonical_smiles)
                            else Chem.MolToSmiles(mol_lig, canonical=True)
                        )
                        tan = compute_morgan_tanimoto(identity.parent_canonical_smiles, cand_smi)
                        rel = "TESTED_ANALOG_NEIGHBOR" if tan >= 0.70 else "UNRELATED"
        if rel is None and lig_ik:
            if lig_ik == identity.parent_inchikey:
                rel, tan = "EXACT_STEREO", 1.0
            elif (
                identity.inchikey_connectivity
                and lig_ik.split("-")[0] == identity.inchikey_connectivity
            ):
                rel, tan = "STEREOISOMER_OR_RACEMATE", None
        if not has_valid_smiles and rel is None:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql",
                    endpoint=f"{uid}:{pdb_id or 'unknown'}:{ccd_id or 'unknown'}",
                    error=str(lig.get("unresolved_reason") or "unresolved_pdb_ligand_structure"),
                )
            )
            continue
        if rel is None:
            continue
        smi_out = lig_smi if (has_valid_smiles and isinstance(lig_smi, str) and lig_smi.strip()) else None
        if rel in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE"):
            if not ccd_id:
                c_cls: PdbContactClass = "UNRESOLVED_CHAIN_CONTACT"
                min_d: float | None = None
                c_chains: list[str] = []
                c_elig = False
                c_inelig: str | None = "missing_ccd_id"
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_contact",
                        endpoint=f"{pdb_id or 'unknown'}:missing_ccd_id:{uid}",
                        error="missing_chem_comp_id_cannot_verify_chain_contact",
                    )
                )
            else:
                c_cls, min_d, c_chains, c_elig, c_inelig, c_err = verify_pdb_chain_contact(
                    pdb_id, ccd_id, uid, client=sess, cache=local_cache
                )
                if c_err is not None:
                    failed.append(c_err)
            all_pdb_hits.append(
                PdbCoCrystalHit(
                    pdb_id=pdb_id,
                    ligand_comp_id=ccd_id,
                    ligand_smiles=smi_out,
                    ligand_inchikey=lig_ik,
                    relationship=rel,
                    tanimoto=tan,
                    resolution_angstrom=lig.get("resolution"),
                    release_date=lig.get("release_date"),
                    contact_classification=c_cls,
                    min_heavy_atom_dist_angstrom=min_d,
                    contacting_chains=c_chains,
                    eligible_for_target_activity=c_elig,
                    ineligibility_reason=c_inelig,
                    url=f"https://www.rcsb.org/structure/{pdb_id}",
                )
            )
        elif rel == "TESTED_ANALOG_NEIGHBOR":
            all_pdb_hits.append(
                PdbCoCrystalHit(
                    pdb_id=pdb_id,
                    ligand_comp_id=ccd_id,
                    ligand_smiles=smi_out,
                    ligand_inchikey=lig_ik,
                    relationship=rel,
                    tanimoto=tan,
                    resolution_angstrom=lig.get("resolution"),
                    release_date=lig.get("release_date"),
                    contact_classification="UNRESOLVED_CHAIN_CONTACT",
                    eligible_for_target_activity=False,
                    ineligibility_reason="analog_neighbor_only",
                    url=f"https://www.rcsb.org/structure/{pdb_id}",
                )
            )
    return all_pdb_hits, pdb_entries_cnt, pdb_fail


def _adjudicate_provenance_verdict(
    *,
    uid: str,
    target_name: str | None,
    identity: ChemicalIdentity,
    evidence: list[AssayEvidenceItem],
    exact_evidence: list[AssayEvidenceItem],
    stereo_evidence: list[AssayEvidenceItem],
    all_pdb_hits: list[PdbCoCrystalHit],
    exact_pdb_hits: list[PdbCoCrystalHit],
    stereo_pdb_hits: list[PdbCoCrystalHit],
    analogs: list[TestedAnalogHit],
    target_conflicts: list[TargetAnnotationConflict],
    interference: Any,
    coverage: CoverageManifest,
    direct_evidence_complete: bool,
    direct_failed_queries: Sequence[FailedQueryRecord] | None = None,
    corrupted_pdb_collision: bool = False,
) -> ProvenanceAuditResult:
    verdict, rationale = _classify_provenance_verdict(
        exact_evidence,
        exact_pdb_hits,
        coverage,
        stereoisomer_records=stereo_evidence,
        stereoisomer_pdb_hits=stereo_pdb_hits,
        direct_failed_queries=direct_failed_queries,
        corrupted_pdb_collision=corrupted_pdb_collision,
    )
    eff_direct = (
        list(direct_failed_queries)
        if direct_failed_queries is not None
        else list(coverage.failed_queries)
    )
    _only_bdb_or_pdb_meta, only_pdb_meta = (
        _classify_direct_failure_mode(eff_direct, corrupted_pdb_collision=corrupted_pdb_collision)
        if not direct_evidence_complete
        else (False, False)
    )
    bioassay_direct_complete = direct_evidence_complete or only_pdb_meta
    indep = [r for r in exact_evidence if not r.is_mirror_duplicate and r.eligible_for_target_activity]
    exact_indep = [
        r for r in indep if r.relationship in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE")
    ]
    functional_modalities = {
        "direct_biochemical_inhibition",
        "functional_agonist_antagonist",
        "cellular_phenotypic",
    }
    biophysical_modalities = {"direct_biophysical_binding"}
    has_conf_functional_active = any(
        r.assay_role in ("confirmatory", "literature")
        and r.assay_modality in functional_modalities
        and r.outcome.lower() == "active"
        for r in exact_indep
    )
    has_conf_biophysical_active = any(
        r.assay_role in ("confirmatory", "biophysical_dsf", "literature")
        and r.assay_modality in biophysical_modalities
        and r.outcome.lower() == "active"
        for r in exact_indep
    )
    has_biophysical_inactive = any(
        r.assay_modality in biophysical_modalities and r.outcome.lower() == "inactive"
        for r in exact_indep
    )
    counts = {
        "active_records": sum(1 for r in indep if r.outcome.lower() == "active"),
        "inconclusive_records": sum(1 for r in indep if r.outcome.lower() in ("inconclusive", "unspecified", "probe")),
        "inactive_records": sum(1 for r in indep if r.outcome.lower() == "inactive"),
        "ineligible_records": sum(1 for r in exact_evidence if not r.eligible_for_target_activity),
        "mirror_duplicate_records": sum(1 for r in evidence if r.is_mirror_duplicate),
        "stereoisomer_or_racemate_records": len(stereo_evidence),
        "pdb_cocrystals": len(exact_pdb_hits),
        "direct_contact_pdb_cocrystals": sum(1 for p in exact_pdb_hits if p.contact_classification == "DIRECT_CHAIN_CONTACT"),
        "remote_chain_pdb_cocrystals": sum(1 for p in all_pdb_hits if p.contact_classification == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN"),
        "stereoisomer_pdb_cocrystals": len(stereo_pdb_hits),
        "tested_analogs": len(analogs),
        "target_annotation_conflicts": len(target_conflicts),
        "quarantined_mixtures": len(identity.quarantined_mixtures),
        "direct_counter_screen_hits": interference.direct_counter_screen_hits if interference else 0,
        "suspected_functional_cross_hits": interference.suspected_functional_cross_hits if interference else 0,
        "tested_clean_counter_screens": interference.tested_clean_count if interference else 0,
    }
    readout_advisory = build_readout_interference_advisory(exact_evidence, interference)
    reactivity_prof = identity.reactivity
    if reactivity_prof is None and identity.parent_canonical_smiles:
        try:
            reactivity_prof = profile_chemical_reactivity(identity.parent_canonical_smiles)
        except ValueError:
            reactivity_prof = None
    return ProvenanceAuditResult(
        uniprot_id=uid,
        target_name=target_name,
        identity=identity,
        verdict=verdict,
        verdict_rationale=rationale,
        functional_activity_confirmed=(
            verdict == "CONFIRMED_ACTIVE" and bioassay_direct_complete and has_conf_functional_active
        ),
        biophysical_binding_confirmed=(
            bioassay_direct_complete and has_conf_biophysical_active and not has_biophysical_inactive
        ),
        structural_direct_contact_confirmed=(counts["direct_contact_pdb_cocrystals"] > 0),
        evidence_records=exact_evidence,
        stereoisomer_or_racemate_records=stereo_evidence,
        pdb_cocrystals=exact_pdb_hits,
        stereoisomer_or_racemate_pdb_cocrystals=stereo_pdb_hits,
        tested_analogs=analogs,
        target_annotation_conflicts=target_conflicts,
        interference=interference,
        readout_interference_advisory=readout_advisory,
        reactivity=reactivity_prof,
        counts=counts,
        coverage=coverage,
    )


def audit_compound_target(
    uniprot_id: str,
    compound: str | ChemicalIdentity,
    *,
    supplied_name: str | None = None,
    include_interference: bool = True,
    include_analogs: bool = True,
    include_bindingdb: bool = True,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    _batch_ctx: dict[str, Any] | None = None,
) -> ProvenanceAuditResult:
    """Full experimental provenance audit for (UniProt_ID, compound) with eligibility gating & truthful coverage."""
    uid = _normalize_uniprot_id(uniprot_id)
    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        identity = (
            compound
            if isinstance(compound, ChemicalIdentity)
            else resolve_chemical_identity(compound, supplied_name=supplied_name, client=sess, cache=local_cache)
        )
        curated = CURATED_TARGET_AIDS.get(uid, {})
        if _batch_ctx is not None and "target_meta" in _batch_ctx:
            target_name, gene_symbol, chembl_tids, dynamic_aids, omitted_aids, meta_caps, meta_failed = (
                _batch_ctx["target_meta"]
            )
            chembl_tids = list(chembl_tids)
            dynamic_aids = list(dynamic_aids)
            meta_caps = list(meta_caps)
            failed = list(meta_failed)
        else:
            target_name, gene_symbol, chembl_tids, dynamic_aids, omitted_aids, meta_caps, failed = (
                _resolve_target_metadata(uid, client=sess, cache=local_cache)
            )
        for fl in identity.failed_lookups:
            failed.append(
                FailedQueryRecord(
                    source="identity_resolution",
                    endpoint=compound if isinstance(compound, str) else identity.query,
                    error=fl,
                )
            )

        rel_by_cid = {
            r.cid: r.relationship
            for r in identity.related_substances
            if r.relationship in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE")
        }
        if identity.pubchem_cid is not None and identity.pubchem_cid not in rel_by_cid:
            rel_by_cid[identity.pubchem_cid] = "EXACT_STEREO"

        evidence: list[AssayEvidenceItem] = []
        seen_ev: set[tuple[str, str, str]] = set()
        pagination_caps: list[str] = list(meta_caps)
        omitted_by_cap = int(omitted_aids) + int(identity.omitted_related_cids)
        if identity.omitted_related_cids > 0:
            pagination_caps.append(
                f"pubchem_related_cids:{identity.pubchem_cid}:omitted_{identity.omitted_related_cids}_of_{identity.candidate_related_cids}"
            )

        (
            aids_checked,
            aids_with_compound_obs,
            target_conflicts,
            chembl_sourced_pubchem_aids,
            pc_cand,
            pc_att,
            pc_ok,
        ) = _collect_pubchem_provenance_evidence(
            uid,
            gene_symbol,
            curated,
            dynamic_aids,
            rel_by_cid,
            sess=sess,
            local_cache=local_cache,
            batch_ctx=_batch_ctx,
            failed=failed,
            seen_ev=seen_ev,
            evidence=evidence,
        )
        chembl_mols_checked, chembl_targets_queried, ch_cand, ch_att, ch_ok = (
            _collect_chembl_provenance_evidence(
                identity,
                chembl_tids,
                curated,
                aids_with_compound_obs,
                sess=sess,
                local_cache=local_cache,
                failed=failed,
                seen_ev=seen_ev,
                evidence=evidence,
            )
        )
        candidate_records = pc_cand + ch_cand
        attempted_records = pc_att + ch_att
        succeeded_records = pc_ok + ch_ok
        _deduplicate_chembl_pubchem_mirrors(evidence, chembl_sourced_pubchem_aids)

        bindingdb_searched = False
        skipped_upstream_records: list[dict[str, Any]] = []
        cov_warnings: list[str] = []
        if include_bindingdb:
            bdb_skipped: list[dict[str, Any]] = []
            bdb_valid_count = 0
            if _batch_ctx is not None and "bindingdb_bundle" in _batch_ctx:
                bundle = _batch_ctx["bindingdb_bundle"]
                if len(bundle) == 4:
                    bdb_by_conn, bdb_err, bdb_skipped_raw, bdb_valid_count = bundle
                    bdb_skipped = list(bdb_skipped_raw)
                else:
                    bdb_by_conn, bdb_err = bundle
            else:
                bdb_rows, bdb_err = fetch_bindingdb_ligands_for_uniprot(
                    uid, client=sess, cache=local_cache, skipped_out=bdb_skipped
                )
                bdb_valid_count = len(bdb_rows)
                bdb_by_conn = index_bindingdb_rows_by_connectivity(bdb_rows) if bdb_err is None else {}
            if bdb_err is not None:
                failed.append(bdb_err)
            else:
                bindingdb_searched = True
                if bdb_skipped:
                    skipped_upstream_records.extend(bdb_skipped[:50])
                    cov_warnings.append(
                        f"BindingDB partial row coverage for {uid}: {bdb_valid_count}/"
                        f"{bdb_valid_count + len(bdb_skipped)} rows parsed "
                        f"({len(bdb_skipped)} upstream row(s) skipped due to missing/unparseable SMILES)."
                    )
                bdb_items = match_bindingdb_records_for_identity(uid, identity, bdb_by_conn)
                _deduplicate_bindingdb_mirrors(evidence, bdb_items)
                candidate_records += len(bdb_items)
                attempted_records += len(bdb_items)
                succeeded_records += len(bdb_items)
                evidence.extend(bdb_items)

        skipped_corrupted_pdb_ligands: list[dict[str, Any]] = []
        collision_flags: list[bool] = []
        all_pdb_hits, pdb_entries_cnt, pdb_fail = _collect_pdb_provenance_hits(
            uid,
            identity,
            sess=sess,
            local_cache=local_cache,
            batch_ctx=_batch_ctx,
            failed=failed,
            skipped_corrupted_out=skipped_corrupted_pdb_ligands,
            collision_flag_out=collision_flags,
        )
        corrupted_pdb_collision = bool(collision_flags)
        if skipped_corrupted_pdb_ligands:
            sample_ids = [
                f"{r['pdb_id']}:{r['comp_id']}" if r.get("comp_id") else str(r.get("pdb_id") or "")
                for r in skipped_corrupted_pdb_ligands[:5]
                if r.get("pdb_id")
            ]
            sample_txt = ", ".join(sample_ids) if sample_ids else "unspecified"
            cov_warnings.append(
                f"Skipped {len(skipped_corrupted_pdb_ligands)} legacy corrupted PDB ligand record(s) "
                f"due to deposited InChIKey vs SMILES mismatch ({sample_txt}); see coverage.skipped_corrupted_pdb_ligands."
            )
        exact_evidence = [r for r in evidence if r.relationship != "STEREOISOMER_OR_RACEMATE"]
        stereo_evidence = [r for r in evidence if r.relationship == "STEREOISOMER_OR_RACEMATE"]
        exact_pdb_hits = [p for p in all_pdb_hits if p.relationship != "STEREOISOMER_OR_RACEMATE"]
        stereo_pdb_hits = [p for p in all_pdb_hits if p.relationship == "STEREOISOMER_OR_RACEMATE"]
        direct_failed = list(failed)
        direct_evidence_complete = len(direct_failed) == 0

        interference = (
            profile_assay_interference(identity, client=sess, cache=local_cache)
            if include_interference
            else None
        )
        if interference:
            failed.extend(interference.coverage.failed_queries)
            omitted_by_cap += interference.coverage.omitted_by_cap

        analogs: list[TestedAnalogHit] = []
        if include_analogs:
            analogs, analog_cov = find_tested_analogs(uid, identity, client=sess, cache=local_cache)
            failed.extend(analog_cov.failed_queries)
            pagination_caps.extend(analog_cov.pagination_caps_hit)
            omitted_by_cap += analog_cov.omitted_by_cap

        sources_searched: list[str] = []
        if aids_checked:
            sources_searched.append("pubchem_bioassay")
        if chembl_targets_queried:
            sources_searched.append("chembl")
        if bindingdb_searched:
            sources_searched.append("bindingdb")
        if pdb_entries_cnt > 0 or not pdb_fail:
            sources_searched.append("rcsb_pdb")
        if include_interference and interference and interference.coverage.pubchem_aids_checked:
            sources_searched.append("pubchem_counter_screens")

        coverage = CoverageManifest(
            sources_searched=sources_searched,
            pubchem_aids_checked=sorted(set(aids_checked)),
            chembl_targets_checked=chembl_targets_queried,
            chembl_molecules_checked=chembl_mols_checked,
            pdb_entries_checked=pdb_entries_cnt,
            related_cids_checked=len(rel_by_cid) if aids_checked else 0,
            candidate_records=candidate_records,
            attempted_records=attempted_records,
            succeeded_records=succeeded_records,
            omitted_by_cap=omitted_by_cap,
            quarantined_mixture_cids_excluded=[q.cid for q in identity.quarantined_mixtures],
            pagination_caps_hit=sorted(set(pagination_caps)),
            failed_queries=failed,
            skipped_corrupted_pdb_ligands=skipped_corrupted_pdb_ligands,
            skipped_upstream_records=skipped_upstream_records,
            warnings=cov_warnings,
            direct_evidence_complete=direct_evidence_complete,
            complete=(len(failed) == 0 and omitted_by_cap == 0),
        )
        return _adjudicate_provenance_verdict(
            uid=uid,
            target_name=target_name,
            identity=identity,
            evidence=evidence,
            exact_evidence=exact_evidence,
            stereo_evidence=stereo_evidence,
            all_pdb_hits=all_pdb_hits,
            exact_pdb_hits=exact_pdb_hits,
            stereo_pdb_hits=stereo_pdb_hits,
            analogs=analogs,
            target_conflicts=target_conflicts,
            interference=interference,
            coverage=coverage,
            direct_evidence_complete=direct_evidence_complete,
            direct_failed_queries=direct_failed,
            corrupted_pdb_collision=corrupted_pdb_collision,
        )
    finally:
        if own_client:
            sess.close()


_TRIAGE_VERDICT_TO_ROLLUP: dict[str, str] = {
    "KNOWN_INACTIVE": "known_inactive",
    "CONFIRMED_ACTIVE": "confirmed_active",
    "STRUCTURAL_DIRECT_CONTACT_ONLY": "structural_contact_only",
    "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED": "primary_screen_unconfirmed",
    "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER": "stereoisomer_active_only",
    "CONFLICTING_EXPERIMENTAL_EVIDENCE": "conflicting_or_ambiguous",
    "AMBIGUOUS_TARGET_ATTRIBUTION": "conflicting_or_ambiguous",
    "PRIOR_INCONCLUSIVE_UNRESOLVED": "prior_inconclusive",
    "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES": "untested_in_checked_sources",
    "INCOMPLETE_COVERAGE": "incomplete_coverage",
}


def _first_nonblank_entry(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            s = str(val).strip()
            if s:
                return s
    return ""


def _prepare_batch_triage_entry(idx: int, entry: str | dict[str, Any]) -> dict[str, Any]:
    supplied_name: str | None = None
    lookup_name: str | None = None
    extra_fields: dict[str, str] = {}
    structure_warnings: list[str] = []
    smiles_conflicts: list[str] = []
    if isinstance(entry, dict):
        validate_unique_case_insensitive_keys(entry.keys(), f"triage row {idx + 1}")
        source = entry.get("_source_fields")
        if isinstance(source, dict):
            validate_unique_case_insensitive_keys(
                source.keys(), f"triage row {idx + 1} _source_fields"
            )
        raw_sw = entry.get("_structure_warnings")
        if isinstance(raw_sw, list):
            structure_warnings = [str(w) for w in raw_sw if w]
        elif isinstance(raw_sw, str) and raw_sw.strip():
            structure_warnings = [s.strip() for s in raw_sw.split(" | ") if s.strip()]
        low_entry = {str(k).strip().lower(): v for k, v in entry.items()}
        compound_raw = _first_nonblank_entry(low_entry, ("compound",))
        smiles_raw = _first_nonblank_entry(
            low_entry, ("smiles", "canonical_smiles", "litmus_smiles", "isomeric_smiles")
        )
        if compound_raw:
            query_val = compound_raw
        elif smiles_raw:
            query_val = (
                smiles_raw if smiles_raw.lower().startswith("smiles:") else f"smiles:{smiles_raw}"
            )
        else:
            query_val = _first_nonblank_entry(
                low_entry, ("query", "inchikey", "litmus_inchikey", "chembl_id", "cid")
            )
        # A sample label belongs in the report, not in a public synonym lookup.
        lookup_name = _first_nonblank_entry(low_entry, ("supplied_name", "name")) or None
        label = entry.get("_local_label")
        if label is None or not str(label).strip():
            label = low_entry.get("id")
        supplied_name = (
            lookup_name
            or (str(label).strip() if label is not None and str(label).strip() else None)
        )
        for k, v in (source if isinstance(source, dict) else entry).items():
            if v is not None:
                extra_fields[str(k)] = str(v)

        smiles_candidates: list[tuple[str, str]] = []
        if compound_raw:
            low_c = compound_raw.lower()
            if low_c.startswith("smiles:"):
                c_smi = compound_raw.split(":", 1)[1].strip()
                if c_smi:
                    smiles_candidates.append(("compound", c_smi))
            else:
                has_non_smiles_prefix = any(
                    low_c.startswith(p) for p in ("inchikey:", "chembl:", "cid:", "name:")
                )
                looks_like_id = (
                    has_non_smiles_prefix
                    or bool(_INCHIKEY_RE.fullmatch(compound_raw.upper()))
                    or bool(re.fullmatch(r"CHEMBL\d+", compound_raw.upper()))
                    or (compound_raw.isascii() and compound_raw.isdigit())
                )
                if not looks_like_id and Chem.MolFromSmiles(compound_raw) is not None:
                    smiles_candidates.append(("compound", compound_raw))
        smi_cols = ("smiles", "canonical_smiles", "litmus_smiles", "isomeric_smiles")
        for smi_col in smi_cols:
            raw_val = str(low_entry.get(smi_col) or "").strip()
            if raw_val.lower().startswith("smiles:"):
                raw_val = raw_val.split(":", 1)[1].strip()
            if raw_val:
                smiles_candidates.append((smi_col, raw_val))
        if isinstance(source, dict):
            low_source = {str(k).strip().lower(): v for k, v in source.items()}
            for smi_col in smi_cols:
                raw_val = str(low_source.get(smi_col) or "").strip()
                if raw_val.lower().startswith("smiles:"):
                    raw_val = raw_val.split(":", 1)[1].strip()
                if raw_val:
                    smiles_candidates.append((f"_source_fields.{smi_col}", raw_val))
        if len(smiles_candidates) > 1:
            parsed_cands: list[tuple[str, str, str | None]] = []
            for col_k, cand_smi in smiles_candidates:
                try:
                    part = classify_mixture_fragments(cand_smi)
                    cand_ik = part.parent_inchikey.upper() if part.parent_inchikey else None
                except ValueError:
                    cand_ik = None
                parsed_cands.append((col_k, cand_smi, cand_ik))
            first_col, first_smi, primary_ik = parsed_cands[0]
            if primary_ik is not None:
                for col_k, _sec_smi, sec_ik in parsed_cands[1:]:
                    if sec_ik is None or sec_ik != primary_ik:
                        smiles_conflicts.append(
                            f"Conflicting secondary SMILES column {col_k!r} "
                            f"({sec_ik or 'invalid'} != {primary_ik})"
                        )
            else:
                for col_k, sec_smi, sec_ik in parsed_cands[1:]:
                    if sec_ik is not None or sec_smi != first_smi:
                        smiles_conflicts.append(
                            f"Conflicting secondary SMILES column {col_k!r} "
                            f"({sec_ik or 'invalid'} != invalid in {first_col!r})"
                        )
    else:
        query_val = str(entry).strip()
    return {
        "idx": idx,
        "query_val": query_val,
        "supplied_name": supplied_name,
        "lookup_name": lookup_name,
        "extra_fields": extra_fields,
        "structure_warnings": structure_warnings,
        "smiles_conflicts": smiles_conflicts,
        "survives": bool(not smiles_conflicts and query_val),
    }


def _prefetch_triage_batch_context(
    uid: str,
    *,
    include_bindingdb: bool,
    sess: httpx.Client,
    local_cache: LitmusCache,
) -> tuple[str | None, dict[str, Any]]:
    curated = CURATED_TARGET_AIDS.get(uid, {})
    target_meta = _resolve_target_metadata(uid, client=sess, cache=local_cache)
    target_name, gene_symbol, _chembl_tids, dynamic_aids, _omitted, _caps, _meta_failed = target_meta
    aid_role_pairs: list[tuple[int, str]] = (
        [(a, "primary_qhts") for a in curated.get("primary_qhts", [])]
        + [(a, "biophysical_dsf") for a in curated.get("biophysical_dsf", [])]
        + [(a, "confirmatory") for a in curated.get("confirmatory", [])]
    )
    known_aids = {a for a, _ in aid_role_pairs}
    for da, drole in dynamic_aids:
        if da not in known_aids:
            aid_role_pairs.append((da, drole))
            known_aids.add(da)
    aid_conflicts: dict[int, tuple[list[TargetAnnotationConflict], FailedQueryRecord | None]] = {}
    aid_tables: dict[int, tuple[dict[int, list[dict[str, Any]]] | None, FailedQueryRecord | None]] = {}
    for aid, _role in aid_role_pairs:
        aid_conflicts[aid] = detect_target_annotation_conflicts(
            aid, requested_uniprot=uid, expected_gene=gene_symbol, client=sess, cache=local_cache
        )
        aid_tables[aid] = load_pubchem_aid_by_cid(aid, client=sess)
    batch_ctx: dict[str, Any] = {
        "target_meta": target_meta,
        "aid_conflicts": aid_conflicts,
        "aid_tables": aid_tables,
        "pdb_cocrystals": fetch_pdb_cocrystals_for_uniprot(uid, client=sess, cache=local_cache),
    }
    if include_bindingdb:
        bdb_skipped: list[dict[str, Any]] = []
        bdb_rows, bdb_err = fetch_bindingdb_ligands_for_uniprot(
            uid, client=sess, cache=local_cache, skipped_out=bdb_skipped
        )
        bdb_by_conn = index_bindingdb_rows_by_connectivity(bdb_rows) if bdb_err is None else {}
        batch_ctx["bindingdb_bundle"] = (bdb_by_conn, bdb_err, bdb_skipped, len(bdb_rows))
    return target_name, batch_ctx


def _build_triage_item_from_audit(
    idx: int,
    row_ctx: Mapping[str, Any],
    res: ProvenanceAuditResult,
    *,
    include_cns_mpo: bool,
    include_full_audit: bool,
    rollup: dict[str, int],
) -> TriageItemResult:
    hyg_ok = bool(res.identity.hygiene.passed)
    if not hyg_ok:
        rollup["hygiene_failed"] += 1
    rollup_key = _TRIAGE_VERDICT_TO_ROLLUP.get(res.verdict)
    if rollup_key is not None:
        rollup[rollup_key] += 1

    dir_hits = int(res.counts.get("direct_counter_screen_hits", 0))
    func_cross = int(res.counts.get("suspected_functional_cross_hits", 0))
    if dir_hits > 0 or func_cross > 0:
        rollup["interference_flagged"] += 1
    as_risk: AlphaScreenAdvisoryStatus = (
        res.readout_interference_advisory.status
        if res.readout_interference_advisory is not None
        else "NONE"
    )
    if as_risk != "NONE":
        rollup["alphascreen_flagged"] += 1
    react_prof = res.reactivity
    react_tier = react_prof.tier if react_prof is not None else "NOT_EVALUATED"
    warhead_list = (
        list(react_prof.warhead_names) + list(react_prof.indiscriminate_alert_names)
        if react_prof is not None
        else []
    )
    if react_prof is not None and react_prof.covalent_modeling_caveat:
        rollup["covalent_warhead_flagged"] += 1
    if react_prof is not None and react_prof.indiscriminate_reactivity_warning:
        rollup["indiscriminate_reactive_flagged"] += 1

    cns_mpo_val: float | None = None
    bbb_tier_val: Literal["FAVORABLE", "MODERATE", "LIABILITY"] | None = None
    if include_cns_mpo:
        from litmus_bio.chem.descriptors import compute_cns_mpo

        mpo_smi = res.identity.parent_canonical_smiles or res.identity.raw_smiles
        if mpo_smi:
            try:
                mpo = compute_cns_mpo(mpo_smi)
                cns_mpo_val = mpo.cns_mpo
                bbb_tier_val = mpo.bbb_tier
                rollup[f"cns_mpo_{mpo.bbb_tier.lower()}"] += 1
            except ValueError:
                pass

    return TriageItemResult(
        row_index=idx,
        input_query=row_ctx["query_val"],
        supplied_name=row_ctx["supplied_name"],
        extra_fields=row_ctx["extra_fields"],
        display_name=res.identity.display_name,
        synonym_warnings=res.identity.synonym_warnings,
        structure_warnings=row_ctx["structure_warnings"],
        parent_inchikey=res.identity.parent_inchikey,
        hygiene_passed=hyg_ok,
        hygiene_reasons=list(res.identity.hygiene.reasons),
        verdict=res.verdict,
        functional_activity_confirmed=res.functional_activity_confirmed,
        biophysical_binding_confirmed=res.biophysical_binding_confirmed,
        structural_direct_contact_confirmed=res.structural_direct_contact_confirmed,
        active_records=int(res.counts.get("active_records", 0)),
        inactive_records=int(res.counts.get("inactive_records", 0)),
        inconclusive_records=int(res.counts.get("inconclusive_records", 0)),
        direct_counter_screen_hits=dir_hits,
        suspected_functional_cross_hits=func_cross,
        alphascreen_risk=as_risk,
        reactivity_tier=react_tier,
        warheads=warhead_list,
        cns_mpo=cns_mpo_val,
        bbb_tier=bbb_tier_val,
        coverage_complete=res.coverage.complete,
        direct_evidence_complete=res.coverage.direct_evidence_complete,
        verdict_rationale=res.verdict_rationale,
        audit=res if include_full_audit else None,
    )


def triage_compound_batch(
    uniprot_id: str,
    compounds: Sequence[str | dict[str, Any]],
    *,
    include_interference: bool = True,
    include_analogs: bool = False,
    include_bindingdb: bool = True,
    include_cns_mpo: bool = False,
    include_full_audit: bool = False,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BatchTriageResult:
    """Batch hit-list triage for a list of compounds against a human UniProt target.

    Prefetches target metadata, target PubChem BioAssay concise tables, target annotation conflicts,
    and target RCSB PDB co-crystals ONCE per batch rather than repeating target-level queries N times.
    Handles malformed SMILES and quarantined multi-API mixtures per row without aborting the batch.
    For dictionary rows, id is a local label. Explicit name or supplied_name values request
    external synonym checks. Compound queries themselves still use public databases.
    """
    from litmus_bio.chem.identity import UnresolvedIdentityError

    uid = _normalize_uniprot_id(uniprot_id)
    prescreened = [_prepare_batch_triage_entry(idx, entry) for idx, entry in enumerate(compounds)]
    rollup: dict[str, int] = {
        "total": len(compounds),
        "hygiene_failed": 0,
        "known_inactive": 0,
        "confirmed_active": 0,
        "structural_contact_only": 0,
        "primary_screen_unconfirmed": 0,
        "stereoisomer_active_only": 0,
        "conflicting_or_ambiguous": 0,
        "prior_inconclusive": 0,
        "untested_in_checked_sources": 0,
        "incomplete_coverage": 0,
        "interference_flagged": 0,
        "alphascreen_flagged": 0,
        "covalent_warhead_flagged": 0,
        "indiscriminate_reactive_flagged": 0,
    }
    if include_cns_mpo:
        rollup["cns_mpo_favorable"] = 0
        rollup["cns_mpo_moderate"] = 0
        rollup["cns_mpo_liability"] = 0

    any_surviving = any(row["survives"] for row in prescreened)
    local_cache: LitmusCache | None = None
    own_client = client is None
    sess: httpx.Client | None = None
    target_name: str | None = None
    batch_ctx: dict[str, Any] = {}
    try:
        if any_surviving:
            local_cache = cache or LitmusCache()
            sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
            target_name, batch_ctx = _prefetch_triage_batch_context(
                uid, include_bindingdb=include_bindingdb, sess=sess, local_cache=local_cache
            )

        items: list[TriageItemResult] = []
        total_n = len(compounds)
        for row_ctx in prescreened:
            idx = row_ctx["idx"]
            query_val = row_ctx["query_val"]
            supplied_name = row_ctx["supplied_name"]
            structure_warnings = row_ctx["structure_warnings"]
            smiles_conflicts = row_ctx["smiles_conflicts"]
            if progress_callback is not None:
                progress_callback(idx + 1, total_n, supplied_name or query_val[:32])
            if smiles_conflicts:
                structure_warnings.extend(smiles_conflicts)
                rollup["hygiene_failed"] += 1
                conflict_msg = "; ".join(smiles_conflicts)
                items.append(
                    TriageItemResult(
                        row_index=idx,
                        input_query=query_val,
                        supplied_name=supplied_name,
                        extra_fields=row_ctx["extra_fields"],
                        structure_warnings=structure_warnings,
                        display_name=supplied_name or query_val[:40],
                        hygiene_passed=False,
                        hygiene_reasons=["conflicting_smiles_columns"],
                        verdict="HYGIENE_FAILED",
                        reactivity_tier="NOT_EVALUATED",
                        verdict_rationale=conflict_msg,
                        error=conflict_msg,
                    )
                )
                continue
            if not query_val:
                rollup["hygiene_failed"] += 1
                items.append(
                    TriageItemResult(
                        row_index=idx,
                        input_query="",
                        supplied_name=supplied_name,
                        extra_fields=row_ctx["extra_fields"],
                        structure_warnings=structure_warnings,
                        display_name=supplied_name or "",
                        hygiene_passed=False,
                        hygiene_reasons=["empty_query"],
                        verdict="HYGIENE_FAILED",
                        reactivity_tier="NOT_EVALUATED",
                        verdict_rationale="Empty compound query.",
                        error="empty_query",
                    )
                )
                continue
            try:
                res = audit_compound_target(
                    uid,
                    query_val,
                    supplied_name=row_ctx["lookup_name"],
                    include_interference=include_interference,
                    include_analogs=include_analogs,
                    include_bindingdb=include_bindingdb,
                    client=sess,
                    cache=local_cache,
                    _batch_ctx=batch_ctx,
                )
            except ValueError as exc:
                unresolved = isinstance(exc, UnresolvedIdentityError)
                rollup["incomplete_coverage" if unresolved else "hygiene_failed"] += 1
                items.append(
                    TriageItemResult(
                        row_index=idx,
                        input_query=query_val,
                        supplied_name=supplied_name,
                        extra_fields=row_ctx["extra_fields"],
                        structure_warnings=structure_warnings,
                        display_name=supplied_name or query_val[:40],
                        hygiene_passed=None if unresolved else False,
                        hygiene_reasons=[] if unresolved else [str(exc)[:180]],
                        verdict="INCOMPLETE_COVERAGE" if unresolved else "HYGIENE_FAILED",
                        reactivity_tier="NOT_EVALUATED",
                        verdict_rationale=str(exc),
                        error=str(exc),
                    )
                )
                continue
            items.append(
                _build_triage_item_from_audit(
                    idx,
                    row_ctx,
                    res,
                    include_cns_mpo=include_cns_mpo,
                    include_full_audit=include_full_audit,
                    rollup=rollup,
                )
            )
        return BatchTriageResult(
            uniprot_id=uid, target_name=target_name, total=total_n, rollup=rollup, items=items
        )
    finally:
        if own_client and sess is not None:
            sess.close()
