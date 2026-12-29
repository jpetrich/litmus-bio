"""ChEMBL cross-target selectivity profiling, paralog cross-reactivity, and safety pharmacology panel checks."""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import httpx
import typer
from pydantic import BaseModel, Field, model_validator
from rdkit import Chem
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.audit.models import CoverageManifest, FailedQueryRecord
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    classify_relationship,
    resolve_chemical_identity,
)
from litmus_bio.config import (
    CHEMBL_BASE,
    HTTP_TIMEOUT_SEC,
    UNIPROT_BASE,
    USER_AGENT,
    convert_potency_to_um,
    http_get_json_resilient,
    validate_finite_float,
)

# Curated core safety pharmacology anti-target panel (human UniProt accessions)
CORE_SAFETY_PANEL: dict[str, str] = {
    "Q12809": "hERG / KCNH2",
    "P41595": "5-HT2B / HTR2B",
    "P08684": "CYP3A4",
    "P10635": "CYP2D6",
    "O95342": "BSEP / ABCB11",
    "Q14524": "Nav1.5 / SCN5A",
}

_QUANTITATIVE_POTENCY_TYPES: frozenset[str] = frozenset(
    {"IC50", "KI", "KD", "EC50", "AC50", "GI50", "XC50", "IC90"}
)
_POTENCY_ENDPOINT_GROUPS: dict[str, str] = {
    "IC50": "ic50_ki",
    "KI": "ic50_ki",
    "KD": "kd",
    "EC50": "ec50_ac50",
    "AC50": "ec50_ac50",
    "GI50": "gi50",
    "XC50": "xc50",
    "IC90": "ic90",
}
_CANONICAL_ENDPOINT_TYPES: dict[str, str] = {
    "IC50": "IC50",
    "KI": "Ki",
    "KD": "Kd",
    "EC50": "EC50",
    "AC50": "AC50",
    "GI50": "GI50",
    "XC50": "XC50",
    "IC90": "IC90",
}
_VALID_TARGET_ASSAY_MODALITIES: frozenset[str] = frozenset(
    {
        "direct_biochemical_inhibition",
        "direct_biophysical_binding",
        "functional_agonist_antagonist",
        "cellular_phenotypic",
        "unspecified",
    }
)
_RELATION_SORT_RANK: dict[str, int] = {
    "<": 0,
    "<=": 1,
    "=": 2,
    "~": 3,
    ">=": 4,
    ">": 5,
}
_CENSORED_RELATIONS: frozenset[str] = frozenset({"<", "<=", ">", ">="})
_UPPER_BOUND_RELATIONS: frozenset[str] = frozenset({"<", "<="})
_UNDEFINED_MUTATION_LABELS: frozenset[str] = frozenset(
    {"UNDEFINED MUTATION", "UNDEFINED", "UNKNOWN", "UNKNOWN MUTATION", "MUTANT", "MUTATED"}
)
_WILD_TYPE_LABELS: frozenset[str] = frozenset(
    {"WT", "WILD TYPE", "WILD-TYPE", "WILD_TYPE", "WILDTYPE"}
)
_POINT_MUTANT_TOKEN_RE = re.compile(
    r"\b([ACDEFGHIKLMNPQRSTVWY]\d{2,4}[ACDEFGHIKLMNPQRSTVWY*])\b"
)
_EXCLUDED_MUTANT_TOKENS: frozenset[str] = frozenset(
    {"T47D", "C33A", "T98G", "M059K", "A101D", "L5178Y"}
)
_INDEL_MUTANT_TOKEN_RE = re.compile(
    r"(?i)\b("
    r"del(?:19|20|[a-z]?\d+(?:[-_][a-z]?\d+)?)"
    r"|ins(?:19|20)"
    r"|ex(?:on)?\s*(?:19|20)\s*(?:del(?:etion)?|ins(?:ertion)?)"
    r"|[acdefghiklmnpqrstvwy]\d{2,4}(?:_[acdefghiklmnpqrstvwy]\d{2,4})?(?:del|ins)"
    r")\b"
)
_NEGATED_MUTANT_DESC_RE = re.compile(
    r"(?i)\b(?:no\s+mutations?|without\s+mutations?|mutations?[- ]free|non[- ]mutants?)\b"
)
_UNSPECIFIED_MUTANT_DESC_RE = re.compile(
    r"(?i)\b(?:mutants?|mutated|mutations?|undefined\s+mutations?)\b"
)
_UNIPROT_ACCESSION_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$"
)

__all__ = [
    "CORE_SAFETY_PANEL",
    "OffTargetHit",
    "SelectivityProfile",
    "profile_target_selectivity",
    "selectivity_cmd",
]


class OffTargetHit(BaseModel):
    """Confirmed active off-target human single-protein hit from ChEMBL bioactivity records."""

    uniprot_id: str | None = None
    chembl_target_id: str
    target_name: str
    is_paralog: bool = False
    is_user_anti_target: bool = False
    is_safety_panel: bool = False
    best_potency_um: float | None = None
    potency_relation: str | None = None
    activity_type: str | None = None
    assay_modality: str | None = None
    variant_mutation: str | None = None
    construct_label: str | None = None
    outcome: str
    url: str
    activity_url: str | None = None


class SelectivityProfile(BaseModel):
    """Cross-target human single-protein selectivity profile with fail-closed CoverageManifest."""

    intended_uniprot_id: str
    parent_inchikey: str
    chembl_molecule_id: str | None = None
    intended_potency_um: float | None = None
    intended_potency_relation: str | None = None
    intended_endpoint_type: str | None = None
    intended_assay_modality: str | None = None
    intended_construct: str | None = None
    intended_activity_url: str | None = None
    distinct_human_targets_tested: int = 0
    distinct_human_targets_active: int = 0
    promiscuity_hit_rate: float | None = None
    paralog_hits: list[OffTargetHit] = Field(default_factory=list)
    anti_target_hits: list[OffTargetHit] = Field(default_factory=list)
    safety_panel_hits: list[OffTargetHit] = Field(default_factory=list)
    other_active_targets: list[OffTargetHit] = Field(default_factory=list)
    min_selectivity_fold: float | None = None
    coverage: CoverageManifest

    @model_validator(mode="before")
    @classmethod
    def _accept_selectivity_index_alias(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "selectivity_index_min" in data
            and "min_selectivity_fold" not in data
        ):
            copied = dict(data)
            copied["min_selectivity_fold"] = copied.pop("selectivity_index_min")
            return copied
        return data

    @property
    def selectivity_index_min(self) -> float | None:
        """Alias for `min_selectivity_fold` (`min(off_target_potency_um) / target_potency_um`)."""
        return self.min_selectivity_fold


@dataclass
class _ProteinFamilySignature:
    similarity_families: set[str] = field(default_factory=set)
    interpro_ids: set[str] = field(default_factory=set)
    pfam_ids: set[str] = field(default_factory=set)
    panther_stems: set[str] = field(default_factory=set)

    def is_empty(self) -> bool:
        return not (
            self.similarity_families
            or self.interpro_ids
            or self.pfam_ids
            or self.panther_stems
        )

    def merge(self, other: _ProteinFamilySignature) -> None:
        self.similarity_families.update(other.similarity_families)
        self.interpro_ids.update(other.interpro_ids)
        self.pfam_ids.update(other.pfam_ids)
        self.panther_stems.update(other.panther_stems)


def _shares_protein_family(
    intended: _ProteinFamilySignature,
    candidate: _ProteinFamilySignature,
) -> bool:
    if intended.is_empty() or candidate.is_empty():
        return False
    return bool(
        (intended.similarity_families & candidate.similarity_families)
        or (intended.panther_stems & candidate.panther_stems)
        or (intended.pfam_ids & candidate.pfam_ids)
        or (intended.interpro_ids & candidate.interpro_ids)
    )


def _parse_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        return validate_finite_float(raw)
    except ValueError:
        return None


def _parse_strict_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


def _parse_activity_id(raw: Any) -> str | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, str)):
        return None
    try:
        act_id = str(raw).strip()
    except ValueError:
        return None
    return act_id or None


_ACTIVITY_OPTIONAL_TEXT_FIELDS: tuple[str, ...] = (
    "standard_type",
    "standard_units",
    "standard_relation",
    "assay_type",
    "assay_organism",
    "assay_description",
    "assay_variant_mutation",
    "assay_variant_accession",
    "activity_comment",
    "data_validity_comment",
    "text_value",
    "standard_text_value",
    "target_organism",
    "molecule_chembl_id",
    "parent_molecule_chembl_id",
)
_ACTIVITY_OPTIONAL_NUMERIC_FIELDS: tuple[str, ...] = (
    "standard_value",
    "pchembl_value",
)


def _has_valid_activity_scalar_fields(row: dict[str, Any]) -> bool:
    """Return True iff optional bioactivity/assay/construct fields have valid scalar JSON types."""
    if not isinstance(row, dict):
        return False
    for field_name in _ACTIVITY_OPTIONAL_TEXT_FIELDS:
        val = row.get(field_name)
        if val is not None and not isinstance(val, str):
            return False
    for field_name in _ACTIVITY_OPTIONAL_NUMERIC_FIELDS:
        val = row.get(field_name)
        if val is None:
            continue
        if isinstance(val, str):
            if not val.strip():
                continue
            try:
                validate_finite_float(val, field_name=field_name)
            except ValueError:
                return False
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                validate_finite_float(val, field_name=field_name)
            except ValueError:
                return False
        else:
            return False
    return True


def _convert_to_um(
    standard_value: Any,
    standard_units: Any,
    pchembl_value: Any = None,
) -> float | None:
    return convert_potency_to_um(standard_value, standard_units, pchembl_value)


def _validate_target_endpoint_type(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Invalid target_endpoint_type {raw!r}; expected one of "
            f"{', '.join(_CANONICAL_ENDPOINT_TYPES.values())}."
        )
    canonical = _CANONICAL_ENDPOINT_TYPES.get(raw.strip().upper())
    if canonical is None:
        raise ValueError(
            f"Unsupported target_endpoint_type {raw!r}; expected one of "
            f"{', '.join(_CANONICAL_ENDPOINT_TYPES.values())}."
        )
    return canonical


def _validate_target_assay_modality(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Invalid target_assay_modality {raw!r}; expected one of "
            f"{', '.join(sorted(_VALID_TARGET_ASSAY_MODALITIES))}."
        )
    norm = raw.strip().lower()
    if norm not in _VALID_TARGET_ASSAY_MODALITIES:
        raise ValueError(
            f"Unsupported target_assay_modality {raw!r}; expected one of "
            f"{', '.join(sorted(_VALID_TARGET_ASSAY_MODALITIES))}."
        )
    return norm


@dataclass(frozen=True)
class _PotencyMeasurement:
    potency_um: float
    relation: str
    activity_type: str
    assay_modality: str
    activity_url: str | None
    construct: str
    activity_id: str


def _measurement_tie_key(
    m: _PotencyMeasurement,
) -> tuple[int, str, str, str, str, str, float]:
    rel_rank = _RELATION_SORT_RANK.get(m.relation, 6)
    return (
        rel_rank,
        m.relation,
        m.activity_type.upper(),
        m.assay_modality,
        m.activity_url or "",
        m.activity_id,
        m.potency_um,
    )


def _measurement_sort_key(
    m: _PotencyMeasurement,
) -> tuple[float, int, str, str, str, str, str]:
    rel_rank = _RELATION_SORT_RANK.get(m.relation, 6)
    return (
        m.potency_um,
        rel_rank,
        m.relation,
        m.activity_type.upper(),
        m.assay_modality,
        m.activity_url or "",
        m.activity_id,
    )


def _select_best_and_tied_measurements(
    measurements: Sequence[_PotencyMeasurement],
) -> tuple[_PotencyMeasurement, list[_PotencyMeasurement]]:
    sorted_m = sorted(measurements, key=_measurement_sort_key)
    min_pot = sorted_m[0].potency_um
    tied = [
        m
        for m in sorted_m
        if math.isclose(m.potency_um, min_pot, rel_tol=1e-12, abs_tol=0.0)
    ]
    best = min(tied, key=_measurement_tie_key)
    return best, tied


def _modality_group(modality: str | None) -> str:
    mod = (modality or "").strip().lower()
    if mod == "direct_biophysical_binding":
        return "binding"
    if mod in ("cellular_phenotypic", "functional_agonist_antagonist"):
        return "functional"
    if mod == "direct_biochemical_inhibition":
        return "biochemical"
    return "unspecified"


def _modalities_compatible(mod_a: str | None, mod_b: str | None) -> bool:
    ga = _modality_group(mod_a)
    gb = _modality_group(mod_b)
    if ga == gb:
        return True
    if ga == "binding" or gb == "binding":
        return False
    return {ga, gb} == {"biochemical", "unspecified"}


def _normalize_indel_token(raw_token: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_token.strip())
    low = cleaned.lower()
    ex_match = re.fullmatch(r"ex(?:on)?\s*(19|20)\s*(del(?:etion)?|ins(?:ertion)?)", low)
    if ex_match:
        prefix = "Del" if ex_match.group(2).startswith("del") else "Ins"
        return f"{prefix}{ex_match.group(1)}"
    if low.startswith(("del", "ins")):
        return cleaned[:3].title() + cleaned[3:]
    if low.endswith(("del", "ins")):
        return cleaned[:-3].upper() + cleaned[-3:].lower()
    return cleaned.upper()


def _extract_construct_identity(
    row: dict[str, Any],
    assay_desc: str,
    target_uniprot: str,
) -> tuple[str, str | None, bool]:
    """Return `(construct_key, variant_mutation, is_wild_type)` for an activity row."""
    raw_mut_val = row.get("assay_variant_mutation")
    raw_mut = raw_mut_val.strip() if isinstance(raw_mut_val, str) else ""
    raw_mut_upper = raw_mut.upper()
    raw_var_acc_val = row.get("assay_variant_accession")
    raw_var_acc = raw_var_acc_val.strip().upper() if isinstance(raw_var_acc_val, str) else ""
    desc = assay_desc or ""
    low_desc = desc.lower()

    tokens: set[str] = set()
    if raw_mut and raw_mut_upper not in _WILD_TYPE_LABELS and raw_mut_upper not in _UNDEFINED_MUTATION_LABELS:
        for part in re.split(r"[,;/]+", raw_mut):
            tok = part.strip()
            if not tok:
                continue
            tok_upper = tok.upper()
            if tok_upper in _WILD_TYPE_LABELS or tok_upper in _UNDEFINED_MUTATION_LABELS:
                continue
            if _INDEL_MUTANT_TOKEN_RE.fullmatch(tok):
                tokens.add(_normalize_indel_token(tok))
            else:
                tokens.add(tok_upper)

    for match in _POINT_MUTANT_TOKEN_RE.finditer(desc):
        tok = match.group(1)
        if tok not in _EXCLUDED_MUTANT_TOKENS:
            tokens.add(tok)

    for match in _INDEL_MUTANT_TOKEN_RE.finditer(desc):
        tokens.add(_normalize_indel_token(match.group(1)))

    if tokens:
        mut_str = ",".join(sorted(tokens))
        return (f"mutant:{mut_str}", mut_str, False)

    if raw_mut_upper in _UNDEFINED_MUTATION_LABELS or (raw_mut and raw_mut_upper not in _WILD_TYPE_LABELS):
        return ("mutant:unspecified", raw_mut or None, False)

    desc_for_unspec = _NEGATED_MUTANT_DESC_RE.sub("", desc)
    if _UNSPECIFIED_MUTANT_DESC_RE.search(desc_for_unspec):
        return ("mutant:unspecified", None, False)

    if raw_var_acc and raw_mut_upper not in _WILD_TYPE_LABELS:
        is_explicit_wt_desc = "wild type" in low_desc or "wild-type" in low_desc
        if raw_var_acc != target_uniprot.upper() or not is_explicit_wt_desc:
            return (f"variant:{raw_var_acc}", None, False)

    return ("wild_type", None, True)


def _extract_chembl_component_family(target_obj: dict[str, Any]) -> _ProteinFamilySignature | None:
    sig = _ProteinFamilySignature()
    raw_components = target_obj.get("target_components")
    if raw_components is not None and not isinstance(raw_components, list):
        return None
    for comp in raw_components or []:
        if not isinstance(comp, dict):
            return None
        raw_xrefs = comp.get("target_component_xrefs")
        if raw_xrefs is None:
            continue
        if not isinstance(raw_xrefs, list):
            return None
        for xr in raw_xrefs:
            if not isinstance(xr, dict):
                return None
            raw_db = xr.get("xref_src_db")
            raw_id = xr.get("xref_id")
            if (raw_db is not None and not isinstance(raw_db, str)) or (
                raw_id is not None and not isinstance(raw_id, str)
            ):
                return None
            db = (raw_db or "").strip()
            xid = (raw_id or "").strip().upper()
            if not xid:
                continue
            if db == "InterPro":
                sig.interpro_ids.add(xid)
            elif db == "Pfam":
                sig.pfam_ids.add(xid)
            elif db == "PANTHER":
                stem = xid.split(":")[0].strip()
                if stem:
                    sig.panther_stems.add(stem)
    return sig


def _is_valid_cached_uniprot_family(cached: Any, expected_uid: str) -> bool:
    if not isinstance(cached, dict):
        return False
    exp_uid = expected_uid.strip().upper()
    cached_uid = cached.get("uniprot_id")
    if not isinstance(cached_uid, str) or not cached_uid.strip() or cached_uid != exp_uid:
        return False
    raw_primary = cached.get("primary_accession")
    if (
        not isinstance(raw_primary, str)
        or not raw_primary.strip()
        or raw_primary != raw_primary.strip().upper()
    ):
        return False
    primary_acc = raw_primary
    raw_sec = cached.get("secondary_accessions")
    if raw_sec is not None:
        if not isinstance(raw_sec, list) or not all(
            isinstance(a, str) and bool(a.strip()) and a == a.strip().upper()
            for a in raw_sec
        ):
            return False
        sec_set = set(raw_sec)
    else:
        sec_set = set()
    if primary_acc != exp_uid and exp_uid not in sec_set:
        return False
    has_any = False
    for field_name in ("similarity_families", "interpro_ids", "pfam_ids", "panther_stems"):
        vals = cached.get(field_name)
        if not isinstance(vals, list):
            return False
        for v in vals:
            if not isinstance(v, str) or not v.strip():
                return False
            if field_name == "similarity_families":
                if v != re.sub(r"\s+", " ", v.strip().lower()):
                    return False
            elif field_name == "panther_stems":
                if v != v.strip().upper() or ":" in v:
                    return False
            elif v != v.strip().upper():
                return False
        if vals:
            has_any = True
    return has_any


def _fetch_uniprot_family_signature(
    uniprot_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[_ProteinFamilySignature, FailedQueryRecord | None]:
    uid = uniprot_id.strip().upper()
    cached = cache.get_json("uniprot_family_v1", uid)
    if _is_valid_cached_uniprot_family(cached, uid):
        return (
            _ProteinFamilySignature(
                similarity_families=set(cached["similarity_families"]),
                interpro_ids=set(cached["interpro_ids"]),
                pfam_ids=set(cached["pfam_ids"]),
                panther_stems=set(cached["panther_stems"]),
            ),
            None,
        )

    res = http_get_json_resilient(client, f"{UNIPROT_BASE}/{uid}.json", retries=2)
    if not res.ok:
        if res.status_code == 404:
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="uniprot_accession_not_found",
                ),
            )
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error=res.error or "uniprot_lookup_failed",
            ),
        )
    if not isinstance(res.data, dict):
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error="malformed_uniprot_payload",
            ),
        )
    raw_primary = res.data.get("primaryAccession")
    if not isinstance(raw_primary, str) or not raw_primary.strip():
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error="malformed_uniprot_payload",
            ),
        )
    primary_acc = raw_primary.strip().upper()

    raw_secondary = res.data.get("secondaryAccessions")
    if raw_secondary is not None and (
        not isinstance(raw_secondary, list) or not all(isinstance(a, str) for a in raw_secondary)
    ):
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error="malformed_uniprot_payload",
            ),
        )
    secondary_accs = {a.strip().upper() for a in (raw_secondary or []) if a.strip()}
    if primary_acc != uid and uid not in secondary_accs:
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error=f"uniprot_accession_mismatch:requested={uid}:got={primary_acc}",
            ),
        )

    raw_comments = res.data.get("comments")
    if raw_comments is not None and not isinstance(raw_comments, list):
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error="malformed_uniprot_payload",
            ),
        )
    raw_xrefs = res.data.get("uniProtKBCrossReferences")
    if raw_xrefs is not None and not isinstance(raw_xrefs, list):
        return (
            _ProteinFamilySignature(),
            FailedQueryRecord(
                source="uniprot_family",
                endpoint=uid,
                error="malformed_uniprot_payload",
            ),
        )

    sig = _ProteinFamilySignature()
    for comment in raw_comments or []:
        if not isinstance(comment, dict):
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="malformed_uniprot_payload",
                ),
            )
        raw_ctype = comment.get("commentType")
        if raw_ctype is not None and not isinstance(raw_ctype, str):
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="malformed_uniprot_payload",
                ),
            )
        if raw_ctype != "SIMILARITY":
            continue
        raw_texts = comment.get("texts")
        if raw_texts is not None and not isinstance(raw_texts, list):
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="malformed_uniprot_payload",
                ),
            )
        for txt in raw_texts or []:
            if not isinstance(txt, dict):
                return (
                    _ProteinFamilySignature(),
                    FailedQueryRecord(
                        source="uniprot_family",
                        endpoint=uid,
                        error="malformed_uniprot_payload",
                    ),
                )
            raw_val = txt.get("value")
            if raw_val is not None and not isinstance(raw_val, str):
                return (
                    _ProteinFamilySignature(),
                    FailedQueryRecord(
                        source="uniprot_family",
                        endpoint=uid,
                        error="malformed_uniprot_payload",
                    ),
                )
            val = (raw_val or "").strip().lower()
            if val:
                sig.similarity_families.add(re.sub(r"\s+", " ", val))

    for xr in raw_xrefs or []:
        if not isinstance(xr, dict):
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="malformed_uniprot_payload",
                ),
            )
        raw_db = xr.get("database")
        raw_id = xr.get("id")
        if (raw_db is not None and not isinstance(raw_db, str)) or (
            raw_id is not None and not isinstance(raw_id, str)
        ):
            return (
                _ProteinFamilySignature(),
                FailedQueryRecord(
                    source="uniprot_family",
                    endpoint=uid,
                    error="malformed_uniprot_payload",
                ),
            )
        db = (raw_db or "").strip()
        xid = (raw_id or "").strip().upper()
        if not xid:
            continue
        if db == "InterPro":
            sig.interpro_ids.add(xid)
        elif db == "Pfam":
            sig.pfam_ids.add(xid)
        elif db == "PANTHER":
            stem = xid.split(":")[0].strip()
            if stem:
                sig.panther_stems.add(stem)

    if not sig.is_empty():
        cache.set_json(
            "uniprot_family_v1",
            uid,
            {
                "uniprot_id": uid,
                "primary_accession": primary_acc,
                "secondary_accessions": sorted(secondary_accs),
                "similarity_families": sorted(sig.similarity_families),
                "interpro_ids": sorted(sig.interpro_ids),
                "pfam_ids": sorted(sig.pfam_ids),
                "panther_stems": sorted(sig.panther_stems),
            },
        )
    return sig, None


def _parse_chembl_target_record(raw_target: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw_target, dict):
        return None
    raw_tid = raw_target.get("target_chembl_id")
    if not isinstance(raw_tid, str) or not raw_tid.strip():
        return None
    tid = raw_tid.strip().upper()
    raw_ttype = raw_target.get("target_type")
    if not isinstance(raw_ttype, str) or not raw_ttype.strip():
        return None
    ttype = raw_ttype.strip().upper()
    raw_org = raw_target.get("organism")
    if raw_org is not None and not isinstance(raw_org, str):
        return None
    organism = raw_org.strip() if isinstance(raw_org, str) else ""
    raw_pref = raw_target.get("pref_name")
    if raw_pref is not None and not isinstance(raw_pref, str):
        return None
    pref_name = raw_pref.strip() if isinstance(raw_pref, str) and raw_pref.strip() else tid
    raw_components = raw_target.get("target_components")
    if ttype == "SINGLE PROTEIN":
        if not organism or not isinstance(raw_components, list) or not raw_components:
            return None
    elif raw_components is not None and not isinstance(raw_components, list):
        return None
    acc_set: set[str] = set()
    for comp in raw_components or []:
        if not isinstance(comp, dict):
            return None
        raw_acc = comp.get("accession")
        if raw_acc is not None and not isinstance(raw_acc, str):
            return None
        if isinstance(raw_acc, str) and raw_acc.strip():
            acc_set.add(raw_acc.strip().upper())
    accs = sorted(acc_set)
    if ttype == "SINGLE PROTEIN" and not accs:
        return None
    fam = _extract_chembl_component_family(raw_target)
    if fam is None:
        return None
    return {
        "target_chembl_id": tid,
        "pref_name": pref_name,
        "target_type": ttype,
        "organism": organism,
        "accessions": accs,
        "interpro_ids": sorted(fam.interpro_ids),
        "pfam_ids": sorted(fam.pfam_ids),
        "panther_stems": sorted(fam.panther_stems),
    }


def _is_valid_cached_target_meta(cached: Any, expected_tid: str) -> bool:
    if not isinstance(cached, dict):
        return False
    exp_tid = expected_tid.strip().upper()
    raw_tid = cached.get("target_chembl_id")
    if (
        not isinstance(raw_tid, str)
        or not raw_tid.strip()
        or raw_tid != raw_tid.strip().upper()
        or raw_tid != exp_tid
    ):
        return False
    raw_ttype = cached.get("target_type")
    if (
        not isinstance(raw_ttype, str)
        or not raw_ttype.strip()
        or raw_ttype != raw_ttype.strip().upper()
    ):
        return False
    ttype = raw_ttype
    raw_pref = cached.get("pref_name")
    if raw_pref is not None and not isinstance(raw_pref, str):
        return False
    raw_org = cached.get("organism")
    if raw_org is not None and not isinstance(raw_org, str):
        return False
    accs = cached.get("accessions")
    if ttype == "SINGLE PROTEIN":
        if not isinstance(raw_org, str) or not raw_org.strip():
            return False
        if (
            not isinstance(accs, list)
            or not accs
            or not all(isinstance(a, str) and bool(a.strip()) and a == a.strip().upper() for a in accs)
        ):
            return False
    elif accs is not None and (
        not isinstance(accs, list)
        or not all(isinstance(a, str) and bool(a.strip()) and a == a.strip().upper() for a in accs)
    ):
        return False
    for fam_field in ("interpro_ids", "pfam_ids", "panther_stems"):
        vals = cached.get(fam_field)
        if vals is not None:
            if not isinstance(vals, list) or not all(
                isinstance(v, str) and bool(v.strip()) and v == v.strip().upper()
                for v in vals
            ):
                return False
            if fam_field == "panther_stems" and any(":" in v for v in vals):
                return False
    return True


def _fetch_chembl_targets_metadata(
    target_ids: Sequence[str],
    *,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[dict[str, dict[str, Any]], list[FailedQueryRecord]]:
    """Fetch and cache ChEMBL target metadata (`SINGLE PROTEIN`, organism, UniProt accessions, family xrefs)."""
    resolved: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    failed: list[FailedQueryRecord] = []

    for raw_tid in sorted({t.strip().upper() for t in target_ids if t and t.strip()}):
        cached = cache.get_json("chembl_target_meta_v3", raw_tid)
        if _is_valid_cached_target_meta(cached, raw_tid):
            resolved[raw_tid] = cached
        else:
            missing.append(raw_tid)

    chunk_size = 40
    circuit_open = False
    consecutive_outage_failures = 0
    for start in range(0, len(missing), chunk_size):
        chunk = missing[start : start + chunk_size]
        if circuit_open:
            for tid in chunk:
                failed.append(
                    FailedQueryRecord(
                        source="chembl_target",
                        endpoint=tid,
                        error="chembl_target_outage_circuit_open",
                    )
                )
            continue
        chunk_set = set(chunk)
        joined = ",".join(chunk)
        res = http_get_json_resilient(
            client,
            f"{CHEMBL_BASE}/target.json",
            params={"target_chembl_id__in": joined, "limit": max(100, len(chunk))},
            retries=2,
            timeout=HTTP_TIMEOUT_SEC,
        )
        found_in_chunk: set[str] = set()
        malformed_in_chunk: set[str] = set()
        batch_ok = res.ok and isinstance(res.data, dict) and isinstance(res.data.get("targets"), list)
        if batch_ok:
            consecutive_outage_failures = 0
            for raw_t in res.data["targets"]:
                if not isinstance(raw_t, dict):
                    continue
                raw_tid_val = raw_t.get("target_chembl_id")
                if not isinstance(raw_tid_val, str):
                    continue
                raw_tid = raw_tid_val.strip().upper()
                if raw_tid not in chunk_set:
                    continue
                parsed = _parse_chembl_target_record(raw_t)
                if parsed is not None:
                    tid_key = parsed["target_chembl_id"]
                    resolved[tid_key] = parsed
                    found_in_chunk.add(tid_key)
                    cache.set_json("chembl_target_meta_v3", tid_key, parsed)
                elif raw_tid:
                    malformed_in_chunk.add(raw_tid)
                    failed.append(
                        FailedQueryRecord(
                            source="chembl_target",
                            endpoint=raw_tid,
                            error="malformed_chembl_target_record",
                        )
                    )
        else:
            consecutive_outage_failures += 1

        # Fallback per unresolved target ID: on a failed batch, send at most 1 probe and
        # trip the outage circuit breaker after 2 consecutive outage failures (batch + probe).
        probe_sent = False
        for tid in chunk:
            if tid in found_in_chunk or tid in malformed_in_chunk:
                continue
            if circuit_open or (not batch_ok and probe_sent):
                failed.append(
                    FailedQueryRecord(
                        source="chembl_target",
                        endpoint=tid,
                        error="chembl_target_outage_circuit_open"
                        if circuit_open
                        else (res.error or "target_lookup_failed"),
                    )
                )
                continue
            if not batch_ok:
                probe_sent = True
            single = http_get_json_resilient(
                client,
                f"{CHEMBL_BASE}/target/{tid}.json",
                retries=1 if not batch_ok else 2,
                timeout=HTTP_TIMEOUT_SEC,
            )
            if not single.ok or not isinstance(single.data, dict):
                # A partial batch can succeed while its single-record endpoint is down.
                # A valid 404 for one target must not block unrelated targets.
                if single.status_code is None or single.status_code in (408, 429) or single.status_code >= 500:
                    consecutive_outage_failures += 1
                    if consecutive_outage_failures >= 2:
                        circuit_open = True
                else:
                    consecutive_outage_failures = 0
                failed.append(
                    FailedQueryRecord(
                        source="chembl_target",
                        endpoint=tid,
                        error=single.error or res.error or "target_lookup_failed",
                    )
                )
                continue
            consecutive_outage_failures = 0
            parsed_single = _parse_chembl_target_record(single.data)
            if parsed_single is None or parsed_single["target_chembl_id"] != tid:
                failed.append(
                    FailedQueryRecord(
                        source="chembl_target",
                        endpoint=tid,
                        error="malformed_chembl_target_record",
                    )
                )
                continue
            resolved[tid] = parsed_single
            cache.set_json("chembl_target_meta_v3", tid, parsed_single)

    return resolved, failed


def _build_activity_cache_key(
    lookup_field: str,
    mol_norm: str,
    page_size: int,
    max_pages: int,
    allowed_mols: set[str],
) -> str:
    sorted_allowed = sorted(allowed_mols)
    base_key = f"{lookup_field}:{mol_norm}:{page_size}:{max_pages}"
    if sorted_allowed == [mol_norm]:
        return base_key
    digest = hashlib.sha256(",".join(sorted_allowed).encode("utf-8")).hexdigest()[:16]
    return f"{base_key}:mols={digest}"


def _is_valid_cached_activity_bundle(
    cached: Any,
    allowed_mols: set[str],
) -> tuple[list[dict[str, Any]], int] | None:
    if not isinstance(cached, dict):
        return None
    raw_acts = cached.get("activities")
    if not isinstance(raw_acts, list):
        return None
    cand_cnt = _parse_strict_nonneg_int(cached.get("candidate_records"))
    if cand_cnt is None or len(raw_acts) != cand_cnt:
        return None
    if "allowed_mols" in cached:
        cached_allowed = cached.get("allowed_mols")
        if (
            not isinstance(cached_allowed, list)
            or not all(isinstance(m, str) and m.strip() for m in cached_allowed)
            or {m.strip().upper() for m in cached_allowed} != allowed_mols
        ):
            return None
    seen_ids: set[str] = set()
    for row in raw_acts:
        if not isinstance(row, dict):
            return None
        act_id = _parse_activity_id(row.get("activity_id"))
        if act_id is None or act_id in seen_ids:
            return None
        seen_ids.add(act_id)
        raw_smi = row.get("canonical_smiles")
        if raw_smi is not None and not isinstance(raw_smi, str):
            return None
        smi_clean = raw_smi.strip() if isinstance(raw_smi, str) else ""
        if smi_clean:
            if Chem.MolFromSmiles(smi_clean) is None:
                return None
        else:
            raw_row_mol = row.get("molecule_chembl_id")
            row_mol_id = raw_row_mol.strip().upper() if isinstance(raw_row_mol, str) else ""
            if row_mol_id not in allowed_mols:
                return None
        raw_tid = row.get("target_chembl_id")
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            return None
        if not _has_valid_activity_scalar_fields(row):
            return None
    return raw_acts, cand_cnt


def _validate_chembl_activity_page_meta(
    res_data: Any,
    *,
    lookup_field: str,
    mol_id: str,
    offset: int,
    expected_total: int | None,
) -> tuple[list[Any] | None, dict[str, Any] | None, int | None, FailedQueryRecord | None]:
    """Validate ChEMBL activity page envelope and `total_count` monotonicity."""
    endpoint = f"{lookup_field}={mol_id}:offset={offset}"
    raw_acts = res_data.get("activities")
    page_meta = res_data.get("page_meta")
    if not isinstance(raw_acts, list) or not isinstance(page_meta, dict) or "total_count" not in page_meta or "next" not in page_meta:
        return None, None, expected_total, FailedQueryRecord(source="chembl_activities", endpoint=endpoint, error="malformed_chembl_activity_payload")
    cur_total = _parse_strict_nonneg_int(page_meta.get("total_count"))
    if cur_total is None:
        return None, None, expected_total, FailedQueryRecord(source="chembl_activities", endpoint=endpoint, error=f"invalid_total_count:{page_meta.get('total_count')!r}")
    if expected_total is not None and cur_total != expected_total:
        return None, None, expected_total, FailedQueryRecord(source="chembl_activities", endpoint=endpoint, error=f"total_count_drift:{expected_total}_to_{cur_total}")
    return raw_acts, page_meta, (cur_total if expected_total is None else expected_total), None


def _validate_chembl_activity_page_row(
    row: Any,
    *,
    row_idx: int,
    lookup_field: str,
    mol_id: str,
    offset: int,
    allowed_mols: set[str],
    seen_act_ids: set[str],
) -> tuple[str, dict[str, Any] | None, FailedQueryRecord | None]:
    """Validate one ChEMBL activity row; returns `(status, row, err)` where status in `keep|dup|page_fail|row_fail`."""
    offset_ep = f"{lookup_field}={mol_id}:offset={offset}"
    if not isinstance(row, dict):
        return "page_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=offset_ep, error=f"malformed_activity_row_{row_idx}")
    act_id = _parse_activity_id(row.get("activity_id"))
    if act_id is None:
        return "page_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=offset_ep, error=f"missing_activity_id_row_{row_idx}")
    if act_id in seen_act_ids:
        return "dup", None, None
    seen_act_ids.add(act_id)
    act_ep = f"{lookup_field}={mol_id}:activity_id={act_id}"
    raw_smi = row.get("canonical_smiles")
    if raw_smi is not None and not isinstance(raw_smi, str):
        return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="unparseable_activity_canonical_smiles")
    cand_smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
    if cand_smi:
        if Chem.MolFromSmiles(cand_smi) is None:
            return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="unparseable_activity_canonical_smiles")
    else:
        raw_row_mol, raw_row_par = row.get("molecule_chembl_id"), row.get("parent_molecule_chembl_id")
        if (raw_row_mol is not None and not isinstance(raw_row_mol, str)) or (raw_row_par is not None and not isinstance(raw_row_par, str)):
            return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="malformed_activity_fields")
        row_mol_id = raw_row_mol.strip().upper() if isinstance(raw_row_mol, str) else ""
        row_parent_id = raw_row_par.strip().upper() if isinstance(raw_row_par, str) else ""
        if row_mol_id not in allowed_mols and row_parent_id not in allowed_mols:
            return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="unlinked_activity_chemical_identity")
        if row_mol_id not in allowed_mols:
            return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="missing_activity_canonical_smiles")
    raw_tid = row.get("target_chembl_id")
    if not isinstance(raw_tid, str) or not raw_tid.strip():
        return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="missing_target_chembl_id")
    if not _has_valid_activity_scalar_fields(row):
        return "row_fail", None, FailedQueryRecord(source="chembl_activities", endpoint=act_ep, error="malformed_activity_fields")
    return "keep", row, None


def _fetch_molecule_activities(
    mol_id: str,
    *,
    lookup_field: Literal["molecule_chembl_id", "parent_molecule_chembl_id"] = "molecule_chembl_id",
    verified_mol_ids: Sequence[str] | None = None,
    page_size: int,
    max_pages: int,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[list[dict[str, Any]], int, int, list[str], list[FailedQueryRecord]]:
    """Fetch paginated human ChEMBL activity rows for `mol_id` via `lookup_field` fail-closed."""
    if not isinstance(mol_id, str) or not mol_id.strip():
        raise ValueError(f"mol_id must be a non-empty string (got {mol_id!r}).")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"page_size must be a positive integer (got {page_size!r}).")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages <= 0:
        raise ValueError(f"max_pages must be a positive integer (got {max_pages!r}).")

    mol_id = mol_id.strip().upper()
    allowed_mols = {m.strip().upper() for m in [mol_id, *(verified_mol_ids or ())] if isinstance(m, str) and m.strip()}
    cache_key = _build_activity_cache_key(lookup_field, mol_id, page_size, max_pages, allowed_mols)
    validated_cache = _is_valid_cached_activity_bundle(cache.get_json("chembl_selectivity_acts_v3", cache_key), allowed_mols)
    if validated_cache is not None:
        return list(validated_cache[0]), validated_cache[1], 0, [], []

    activities: list[dict[str, Any]] = []
    seen_act_ids: set[str] = set()
    failed: list[FailedQueryRecord] = []
    caps_hit: list[str] = []
    omitted_by_cap = offset = 0
    expected_total: int | None = None
    page_failed = False
    cacheable = True

    for page_idx in range(max_pages):
        res = http_get_json_resilient(
            client,
            f"{CHEMBL_BASE}/activity.json",
            params={lookup_field: mol_id, "target_organism": "Homo sapiens", "limit": page_size, "offset": offset},
            retries=2,
            timeout=HTTP_TIMEOUT_SEC,
        )
        if not res.ok or not isinstance(res.data, dict):
            failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mol_id}:offset={offset}", error=res.error or "activity_query_failed"))
            page_failed = True
            break
        raw_acts, page_meta, expected_total, meta_err = _validate_chembl_activity_page_meta(
            res.data, lookup_field=lookup_field, mol_id=mol_id, offset=offset, expected_total=expected_total
        )
        if meta_err is not None or raw_acts is None or page_meta is None:
            if meta_err is not None:
                failed.append(meta_err)
            page_failed = True
            break

        new_in_page = 0
        for row_idx, row in enumerate(raw_acts):
            st, valid_row, row_err = _validate_chembl_activity_page_row(
                row, row_idx=row_idx, lookup_field=lookup_field, mol_id=mol_id, offset=offset, allowed_mols=allowed_mols, seen_act_ids=seen_act_ids
            )
            if st == "dup":
                continue
            new_in_page += 1
            if row_err is not None:
                failed.append(row_err)
            if st == "page_fail":
                page_failed = True
            elif st == "row_fail":
                cacheable = False
            elif valid_row is not None:
                activities.append(valid_row)
        if page_failed:
            break
        if expected_total is not None and expected_total < len(seen_act_ids):
            failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mol_id}:offset={offset}", error="inconsistent_chembl_total_count"))
            page_failed = True
            break
        has_next = bool(page_meta.get("next"))
        if not raw_acts:
            if has_next or (expected_total is not None and len(seen_act_ids) < expected_total):
                failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mol_id}:offset={offset}", error=f"truncated_activity_pagination:{len(seen_act_ids)}_of_{expected_total}"))
                page_failed = True
            break
        if new_in_page == 0:
            failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mol_id}:offset={offset}", error="nonadvancing_activity_pagination"))
            page_failed = True
            break
        offset += len(raw_acts)
        if not has_next:
            if expected_total is not None and len(seen_act_ids) < expected_total:
                failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mol_id}:offset={offset}", error=f"incomplete_activity_pagination:{len(seen_act_ids)}_of_{expected_total}"))
                page_failed = True
            break
        if page_idx == max_pages - 1 and has_next:
            caps_hit.append(f"chembl_activities:{lookup_field}:{mol_id}:max_pages={max_pages}")
            omitted_by_cap = (expected_total - len(seen_act_ids)) if (expected_total is not None and expected_total > len(seen_act_ids)) else max(1, page_size)
            break

    candidate_records = expected_total if expected_total is not None else len(activities)
    if not page_failed and cacheable and not caps_hit and not failed:
        cache.set_json(
            "chembl_selectivity_acts_v3",
            cache_key,
            {"candidate_records": candidate_records, "allowed_mols": sorted(allowed_mols), "activities": activities},
        )
    return activities, candidate_records, omitted_by_cap, caps_hit, failed


def _collect_verified_selectivity_activities(
    verified_mol_ids: Sequence[str],
    verified_mol_set: set[str],
    identity: ChemicalIdentity,
    *,
    page_size: int,
    max_pages: int,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed: list[FailedQueryRecord],
) -> tuple[list[dict[str, Any]], int, int, int, list[str]]:
    """Gather deduplicated, same-stereo verified activity rows across molecule and parent IDs."""
    all_rows: list[dict[str, Any]] = []
    seen_global_act_ids: set[str] = set()
    candidate_records = attempted_records = omitted_total = 0
    pagination_caps: list[str] = []
    for mid in verified_mol_ids:
        for lookup_field in ("molecule_chembl_id", "parent_molecule_chembl_id"):
            rows, cand_cnt, omitted_cnt, caps, act_errs = _fetch_molecule_activities(
                mid,
                lookup_field=lookup_field,
                verified_mol_ids=verified_mol_ids,
                page_size=page_size,
                max_pages=max_pages,
                client=sess,
                cache=local_cache,
            )
            candidate_records += cand_cnt
            attempted_records += len(rows)
            omitted_total += omitted_cnt
            pagination_caps.extend(caps)
            failed.extend(act_errs)
            for row in rows:
                act_id = _parse_activity_id(row.get("activity_id")) or ""
                if act_id and act_id in seen_global_act_ids:
                    continue
                if act_id:
                    seen_global_act_ids.add(act_id)
                raw_smi = row.get("canonical_smiles")
                cand_smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
                if cand_smi:
                    try:
                        rel_tier, _, _ = classify_relationship(identity.parent_canonical_smiles, identity.parent_inchikey, cand_smi)
                    except ValueError:
                        failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mid}:activity_id={act_id or 'unknown'}", error="unparseable_activity_canonical_smiles"))
                        continue
                    if rel_tier not in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE"):
                        continue
                else:
                    raw_mol, raw_par = row.get("molecule_chembl_id"), row.get("parent_molecule_chembl_id")
                    row_mol_id = raw_mol.strip().upper() if isinstance(raw_mol, str) else ""
                    row_parent_id = raw_par.strip().upper() if isinstance(raw_par, str) else ""
                    if row_mol_id not in verified_mol_set and row_parent_id not in verified_mol_set:
                        failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mid}:activity_id={act_id or 'unknown'}", error="unlinked_activity_chemical_identity"))
                        continue
                    if row_mol_id not in verified_mol_set:
                        failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"{lookup_field}={mid}:activity_id={act_id or 'unknown'}", error="missing_activity_canonical_smiles"))
                        continue
                all_rows.append(row)
    return all_rows, candidate_records, attempted_records, omitted_total, pagination_caps


def _aggregate_target_potency_records(
    all_rows: Sequence[dict[str, Any]],
    targets_meta: dict[str, dict[str, Any]],
    intended_uid: str,
    failed: list[FailedQueryRecord],
) -> tuple[list[_PotencyMeasurement], bool, dict[tuple[str, str], dict[str, Any]], int]:
    """Filter eligible human SINGLE PROTEIN measurements and aggregate per `(uniprot, construct)`."""
    from litmus_bio.audit.provenance import (
        classify_assay_modality_and_eligibility,
        parse_chembl_activity_outcome,
    )

    intended_wt_measurements: list[_PotencyMeasurement] = []
    intended_wt_has_upper_bound = False
    per_off_target: dict[tuple[str, str], dict[str, Any]] = {}
    succeeded_records = 0

    for row in all_rows:
        raw_tid = row.get("target_chembl_id")
        tid = raw_tid.strip().upper() if isinstance(raw_tid, str) else ""
        if not tid:
            failed.append(FailedQueryRecord(source="chembl_activities", endpoint=f"activity_id={row.get('activity_id')}", error="missing_target_chembl_id"))
            continue
        tmeta = targets_meta.get(tid)
        if tmeta is None:
            continue
        succeeded_records += 1
        raw_org = tmeta.get("organism")
        accs = tmeta.get("accessions") or []
        if tmeta.get("target_type") != "SINGLE PROTEIN" or not isinstance(raw_org, str) or raw_org.strip().lower() != "homo sapiens" or len(accs) != 1 or not isinstance(accs[0], str):
            continue
        acc = accs[0].strip().upper()
        std_val = _parse_float(row.get("standard_value"))
        std_units = row.get("standard_units").strip() if isinstance(row.get("standard_units"), str) else ""
        pchembl = _parse_float(row.get("pchembl_value"))
        std_type = row.get("standard_type").strip() if isinstance(row.get("standard_type"), str) else ""
        std_rel = row.get("standard_relation").strip() if isinstance(row.get("standard_relation"), str) else ""
        pot_um = _convert_to_um(row.get("standard_value"), row.get("standard_units"), row.get("pchembl_value"))
        assay_desc = row.get("assay_description") if isinstance(row.get("assay_description"), str) else ""
        act_id_str = _parse_activity_id(row.get("activity_id")) or ""
        activity_url = f"{CHEMBL_BASE}/activity/{act_id_str}.json" if act_id_str else None
        construct_key, variant_mut, is_wt = _extract_construct_identity(row, assay_desc, acc)
        modality, _mech, is_eligible, _inelig_reason = classify_assay_modality_and_eligibility(
            assay_title=assay_desc, assay_type=row.get("assay_type"), standard_type=std_type, assay_organism=row.get("assay_organism"), requested_organism="Homo sapiens"
        )
        if not is_eligible:
            continue
        is_qhts = "pubchem bioassay" in assay_desc.lower() or "qhts" in assay_desc.lower()
        outcome = parse_chembl_activity_outcome(
            activity_comment=row.get("activity_comment"),
            standard_type=std_type,
            standard_relation=std_rel,
            ac50_um=pot_um,
            pchembl_value=pchembl,
            data_validity_comment=row.get("data_validity_comment"),
            is_qhts=is_qhts,
            standard_value=std_val,
            standard_units=std_units,
            text_value=row.get("text_value"),
            standard_text_value=row.get("standard_text_value"),
            assay_description=assay_desc,
        )
        if (
            outcome == "Unspecified"
            and not is_qhts
            and pot_um is not None
            and 0 < pot_um <= 30.0
            and ((std_rel in ("", "=", "<", "<=", "~") and std_type.upper() in _QUANTITATIVE_POTENCY_TYPES) or (std_rel == "~" and pchembl is not None and pchembl >= 5.0))
        ):
            outcome = "Active"
        quant_pot_um = (
            pot_um
            if (outcome == "Active" and pot_um is not None and pot_um > 0 and std_rel in ("", "=", "<", "<=", "~") and (std_type.upper() in _QUANTITATIVE_POTENCY_TYPES or pchembl is not None))
            else None
        )
        if acc == intended_uid:
            if is_wt and quant_pot_um is not None:
                intended_wt_measurements.append(
                    _PotencyMeasurement(potency_um=float(quant_pot_um), relation=std_rel, activity_type=std_type or "pChEMBL", assay_modality=modality, activity_url=activity_url, construct=construct_key, activity_id=act_id_str)
                )
                if std_rel in _UPPER_BOUND_RELATIONS:
                    intended_wt_has_upper_bound = True
            continue
        off_key = (acc, construct_key)
        raw_pref = tmeta.get("pref_name")
        cand_name = (raw_pref.strip() if isinstance(raw_pref, str) and raw_pref.strip() else None) or CORE_SAFETY_PANEL.get(acc) or tid
        agg = per_off_target.get(off_key)
        if agg is None:
            agg = {
                "uniprot_id": acc,
                "construct": construct_key,
                "variant_mutation": variant_mut,
                "is_wild_type": is_wt,
                "chembl_target_id": tid,
                "target_name": cand_name,
                "is_active": False,
                "has_upper_bound": False,
                "measurements": [],
                "fallback_active_meta": [],
                "interpro_ids": set(tmeta.get("interpro_ids") or []),
                "pfam_ids": set(tmeta.get("pfam_ids") or []),
                "panther_stems": set(tmeta.get("panther_stems") or []),
            }
            per_off_target[off_key] = agg
        else:
            if (tid, cand_name) < (agg["chembl_target_id"], agg["target_name"]):
                agg["chembl_target_id"] = tid
                agg["target_name"] = cand_name
            if variant_mut is not None and (agg["variant_mutation"] is None or variant_mut < agg["variant_mutation"]):
                agg["variant_mutation"] = variant_mut
            agg["interpro_ids"].update(tmeta.get("interpro_ids") or [])
            agg["pfam_ids"].update(tmeta.get("pfam_ids") or [])
            agg["panther_stems"].update(tmeta.get("panther_stems") or [])
        if outcome == "Active":
            agg["is_active"] = True
            if quant_pot_um is not None:
                agg["measurements"].append(
                    _PotencyMeasurement(potency_um=float(quant_pot_um), relation=std_rel, activity_type=std_type or "pChEMBL", assay_modality=modality, activity_url=activity_url, construct=construct_key, activity_id=act_id_str)
                )
                if std_rel in _UPPER_BOUND_RELATIONS:
                    agg["has_upper_bound"] = True
            else:
                agg["fallback_active_meta"].append((std_type.upper(), modality, std_rel, std_type, activity_url or "", act_id_str))
    return intended_wt_measurements, intended_wt_has_upper_bound, per_off_target, succeeded_records


def _classify_selectivity_panel_tiers(
    per_off_target: dict[tuple[str, str], dict[str, Any]],
    intended_family: _ProteinFamilySignature,
    explicit_anti: set[str],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    failed: list[FailedQueryRecord],
) -> tuple[list[OffTargetHit], list[OffTargetHit], list[OffTargetHit], list[OffTargetHit], list[_PotencyMeasurement], bool, bool]:
    """Classify active off-target constructs into paralog, anti-target, safety, and other tiers."""
    paralog_hits: list[OffTargetHit] = []
    anti_target_hits: list[OffTargetHit] = []
    safety_panel_hits: list[OffTargetHit] = []
    other_active_targets: list[OffTargetHit] = []
    all_wt_off_target_measurements: list[_PotencyMeasurement] = []
    off_target_wt_has_upper_bound = off_target_wt_has_unquantified_active = False
    uniprot_paralog_cache: dict[str, bool] = {}

    for (acc, construct_key), agg in sorted(per_off_target.items()):
        if not agg["is_active"]:
            continue
        cand_sig = _ProteinFamilySignature(interpro_ids=set(agg["interpro_ids"]), pfam_ids=set(agg["pfam_ids"]), panther_stems=set(agg["panther_stems"]))
        is_user_anti = acc in explicit_anti
        is_paralog = _shares_protein_family(intended_family, cand_sig)
        if not is_paralog and cand_sig.is_empty() and not intended_family.is_empty():
            if acc not in uniprot_paralog_cache:
                uni_sig, uni_err = _fetch_uniprot_family_signature(acc, client=sess, cache=local_cache)
                if uni_err is not None:
                    failed.append(uni_err)
                    uniprot_paralog_cache[acc] = False
                else:
                    uniprot_paralog_cache[acc] = _shares_protein_family(intended_family, uni_sig)
            is_paralog = uniprot_paralog_cache[acc]
        is_safety = acc in CORE_SAFETY_PANEL
        measurements: list[_PotencyMeasurement] = sorted(agg["measurements"], key=_measurement_sort_key)
        best_pot: float | None = None
        pot_rel = act_type = act_modality = act_url = None
        if measurements:
            best_m, _ = _select_best_and_tied_measurements(measurements)
            best_pot, pot_rel, act_type, act_modality, act_url = best_m.potency_um, best_m.relation or None, best_m.activity_type or None, best_m.assay_modality, best_m.activity_url
        elif agg["fallback_active_meta"]:
            _, fmod, frel, ftype, furl, _ = min(agg["fallback_active_meta"])
            pot_rel, act_type, act_modality, act_url = frel or None, ftype or None, fmod, furl or None
        if agg["is_wild_type"]:
            if agg["has_upper_bound"]:
                off_target_wt_has_upper_bound = True
            if measurements:
                all_wt_off_target_measurements.extend(measurements)
            elif agg["fallback_active_meta"]:
                off_target_wt_has_unquantified_active = True
        tname = agg["target_name"]
        if is_safety and CORE_SAFETY_PANEL[acc].split("/")[0].strip().lower() not in tname.lower():
            tname = f"{tname} ({CORE_SAFETY_PANEL[acc]})"
        hit = OffTargetHit(
            uniprot_id=acc,
            chembl_target_id=agg["chembl_target_id"],
            target_name=tname,
            is_paralog=is_paralog,
            is_user_anti_target=is_user_anti,
            is_safety_panel=is_safety,
            best_potency_um=best_pot,
            potency_relation=pot_rel,
            activity_type=act_type,
            assay_modality=act_modality,
            variant_mutation=agg["variant_mutation"],
            construct_label=construct_key,
            outcome="Active",
            url=f"https://www.ebi.ac.uk/chembl/target_report_card/{agg['chembl_target_id']}/",
            activity_url=act_url,
        )
        if is_paralog:
            paralog_hits.append(hit)
        if is_user_anti:
            anti_target_hits.append(hit)
        if is_safety:
            safety_panel_hits.append(hit)
        if not is_paralog and not is_user_anti and not is_safety:
            other_active_targets.append(hit)

    def _hit_sort_key(h: OffTargetHit) -> tuple[bool, float, str, str, str]:
        return (h.best_potency_um is None, h.best_potency_um if h.best_potency_um is not None else float("inf"), h.uniprot_id or "", h.chembl_target_id, h.construct_label or "")

    for bucket in (paralog_hits, anti_target_hits, safety_panel_hits, other_active_targets):
        bucket.sort(key=_hit_sort_key)
    return paralog_hits, anti_target_hits, safety_panel_hits, other_active_targets, all_wt_off_target_measurements, off_target_wt_has_upper_bound, off_target_wt_has_unquantified_active


def _compute_min_selectivity_fold(
    effective_target_pot: float | None,
    tied_intended: Sequence[_PotencyMeasurement],
    all_wt_off_target_measurements: Sequence[_PotencyMeasurement],
    *,
    has_manual_override: bool,
    intended_wt_has_upper_bound: bool,
    off_target_wt_has_upper_bound: bool,
    off_target_wt_has_unquantified_active: bool,
) -> float | None:
    """Compute exact endpoint- and modality-compatible WT selectivity fold when unambiguous."""
    if not (
        effective_target_pot is not None
        and effective_target_pot > 0
        and tied_intended
        and all_wt_off_target_measurements
        and not off_target_wt_has_upper_bound
        and not off_target_wt_has_unquantified_active
        and (has_manual_override or not intended_wt_has_upper_bound)
    ):
        return None
    sorted_off = sorted(all_wt_off_target_measurements, key=_measurement_sort_key)
    min_off_pot = sorted_off[0].potency_um
    tied_off = [m for m in sorted_off if math.isclose(m.potency_um, min_off_pot, rel_tol=1e-12, abs_tol=0.0)]
    off_groups = {_POTENCY_ENDPOINT_GROUPS.get(m.activity_type.upper()) for m in tied_off}
    int_groups = {_POTENCY_ENDPOINT_GROUPS.get(m.activity_type.upper()) for m in tied_intended}
    off_group = next(iter(off_groups)) if len(off_groups) == 1 else None
    int_group = next(iter(int_groups)) if len(int_groups) == 1 else None
    if (
        all(m.relation == "=" for m in tied_off)
        and off_group is not None
        and all(_modalities_compatible(a.assay_modality, b.assay_modality) for idx, a in enumerate(tied_off) for b in tied_off[idx + 1 :])
        and all(m.relation == "=" for m in tied_intended)
        and int_group == off_group
        and all(_modalities_compatible(a.assay_modality, b.assay_modality) for idx, a in enumerate(tied_intended) for b in tied_intended[idx + 1 :])
        and all(_modalities_compatible(im.assay_modality, om.assay_modality) for im in tied_intended for om in tied_off)
    ):
        return float(min_off_pot / effective_target_pot)
    return None


def profile_target_selectivity(
    uniprot_id: str,
    compound: str | ChemicalIdentity,
    *,
    anti_targets: Sequence[str] | None = None,
    target_potency_um: float | None = None,
    target_endpoint_type: str | None = None,
    target_assay_modality: str | None = None,
    page_size: int = 500,
    max_pages: int = 10,
    data_provider: Any = None,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> SelectivityProfile:
    """Profile off-target ChEMBL activity across human `SINGLE PROTEIN` targets (excluding `uniprot_id`)."""
    from litmus_bio.chem.hygiene import standardize_single_api_parent
    from litmus_bio.chem.identity import _parse_typed_query
    from litmus_bio.providers import get_data_provider

    if not isinstance(uniprot_id, str) or not uniprot_id.strip() or not _UNIPROT_ACCESSION_RE.fullmatch(uniprot_id.strip().upper()):
        raise ValueError(f"Invalid human UniProt accession {uniprot_id!r} (expected e.g. 'P15428' or 'A0A024RBG1').")
    intended_uid = uniprot_id.strip().upper().split("-")[0]
    validated_target_potency_um = (
        validate_finite_float(target_potency_um, field_name="target_potency_um", min_value=0.0, inclusive_min=False)
        if target_potency_um is not None
        else None
    )
    validated_ep = _validate_target_endpoint_type(target_endpoint_type) if target_endpoint_type is not None else None
    validated_mod = _validate_target_assay_modality(target_assay_modality) if target_assay_modality is not None else None
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"page_size must be a positive integer (got {page_size!r}).")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages <= 0:
        raise ValueError(f"max_pages must be a positive integer (got {max_pages!r}).")
    if anti_targets is not None and (isinstance(anti_targets, (str, bytes, Mapping)) or not isinstance(anti_targets, Iterable)):
        raise ValueError(f"anti_targets must be a sequence of UniProt accession strings, not {type(anti_targets).__name__}.")
    explicit_anti: set[str] = set()
    for tok in anti_targets or []:
        if not isinstance(tok, str):
            raise ValueError(f"Invalid anti-target UniProt accession {tok!r}.")  # noqa: TRY004
        if not tok.strip():
            continue
        norm_tok = tok.strip().upper()
        if not _UNIPROT_ACCESSION_RE.fullmatch(norm_tok):
            raise ValueError(f"Invalid anti-target UniProt accession {tok!r}.")
        stem_tok = norm_tok.split("-")[0]
        if stem_tok != intended_uid:
            explicit_anti.add(stem_tok)

    override_ep = override_mod = None
    if validated_target_potency_um is not None:
        override_ep = validated_ep if validated_ep is not None else "IC50"
        override_mod = validated_mod if validated_mod is not None else ("direct_biophysical_binding" if override_ep == "Kd" else "unspecified")

    provider = get_data_provider(data_provider) if (data_provider is None or isinstance(data_provider, str)) else data_provider
    if not provider.is_available() or not provider.uses_network:
        local_ik = compound.parent_inchikey if isinstance(compound, ChemicalIdentity) else ""
        if not isinstance(compound, ChemicalIdentity):
            qtype, qval = _parse_typed_query(str(compound or "").strip())
            if qtype == "smiles":
                with contextlib.suppress(ValueError):
                    _, _, local_ik, _ = standardize_single_api_parent(qval)
            elif qtype == "inchikey":
                local_ik = qval.upper()
        err_code = "data_provider_unavailable" if not provider.is_available() else "network_disabled_by_data_provider"
        return SelectivityProfile(
            intended_uniprot_id=intended_uid,
            parent_inchikey=local_ik,
            intended_potency_um=validated_target_potency_um,
            intended_potency_relation="=" if validated_target_potency_um is not None else None,
            intended_endpoint_type=override_ep,
            intended_assay_modality=override_mod,
            coverage=CoverageManifest(
                sources_searched=[f"data_provider:{provider.name}"],
                failed_queries=[FailedQueryRecord(source=f"data_provider:{provider.name}", endpoint=intended_uid, error=err_code)],
                direct_evidence_complete=False,
                complete=False,
            ),
        )

    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        identity = compound if isinstance(compound, ChemicalIdentity) else resolve_chemical_identity(compound, expand_related_cids=False, client=sess, cache=local_cache)
        failed: list[FailedQueryRecord] = [FailedQueryRecord(source="identity_resolution", endpoint=identity.query, error=e) for e in identity.failed_lookups]
        if identity.chembl_hierarchy_unverified:
            failed.append(FailedQueryRecord(source="chembl_hierarchy", endpoint=identity.parent_inchikey, error="unverified_chembl_molecule_hierarchy"))
        intended_family, fam_err = _fetch_uniprot_family_signature(intended_uid, client=sess, cache=local_cache)
        if fam_err is not None:
            failed.append(fam_err)
        verified_mol_ids = list(dict.fromkeys(m for m in [identity.chembl_id, *identity.parent_chembl_ids] if m))
        if not verified_mol_ids:
            if fam_err is None and intended_family.is_empty() and not explicit_anti:
                failed.append(FailedQueryRecord(source="uniprot_family", endpoint=intended_uid, error="paralog_family_signature_unavailable"))
            is_comp = len(failed) == 0
            return SelectivityProfile(
                intended_uniprot_id=intended_uid,
                parent_inchikey=identity.parent_inchikey,
                chembl_molecule_id=identity.chembl_id,
                intended_potency_um=validated_target_potency_um,
                intended_potency_relation="=" if validated_target_potency_um is not None else None,
                intended_endpoint_type=override_ep,
                intended_assay_modality=override_mod,
                coverage=CoverageManifest(
                    sources_searched=["chembl_activities", "chembl_target", "uniprot"],
                    chembl_molecules_checked=[],
                    chembl_targets_checked=[],
                    failed_queries=failed,
                    direct_evidence_complete=is_comp,
                    complete=is_comp,
                ),
            )

        all_rows, candidate_records, attempted_records, omitted_total, pagination_caps = _collect_verified_selectivity_activities(
            verified_mol_ids, {m.upper() for m in verified_mol_ids}, identity, page_size=page_size, max_pages=max_pages, sess=sess, local_cache=local_cache, failed=failed
        )
        candidate_tids = sorted({rt.strip().upper() for r in all_rows if isinstance((rt := r.get("target_chembl_id")), str) and rt.strip()})
        targets_meta, target_errs = _fetch_chembl_targets_metadata(candidate_tids, client=sess, cache=local_cache)
        failed.extend(target_errs)
        for tmeta in targets_meta.values():
            if tmeta.get("accessions") == [intended_uid]:
                intended_family.interpro_ids.update(tmeta.get("interpro_ids") or [])
                intended_family.pfam_ids.update(tmeta.get("pfam_ids") or [])
                intended_family.panther_stems.update(tmeta.get("panther_stems") or [])
        if fam_err is None and intended_family.is_empty() and not explicit_anti:
            failed.append(FailedQueryRecord(source="uniprot_family", endpoint=intended_uid, error="paralog_family_signature_unavailable"))

        intended_wt_measurements, intended_wt_has_ub, per_off_target, succeeded_records = _aggregate_target_potency_records(
            all_rows, targets_meta, intended_uid, failed
        )
        paralog_hits, anti_hits, safety_hits, other_hits, wt_off_ms, off_wt_has_ub, off_wt_unquant = _classify_selectivity_panel_tiers(
            per_off_target, intended_family, explicit_anti, sess=sess, local_cache=local_cache, failed=failed
        )
        distinct_tested = len({acc for acc, _ in per_off_target})
        distinct_active = len({acc for (acc, _), agg in per_off_target.items() if agg["is_active"]})
        effective_target_pot = intended_rel = intended_ep = intended_mod = intended_construct = intended_act_url = None
        tied_intended: list[_PotencyMeasurement] = []
        if validated_target_potency_um is not None:
            effective_target_pot, intended_rel, intended_ep, intended_mod = validated_target_potency_um, "=", override_ep, override_mod
            tied_intended = [_PotencyMeasurement(potency_um=effective_target_pot, relation="=", activity_type=override_ep or "IC50", assay_modality=override_mod or "unspecified", activity_url=None, construct="wild_type", activity_id="")]
        elif intended_wt_measurements:
            best_i, tied_intended = _select_best_and_tied_measurements(intended_wt_measurements)
            effective_target_pot, intended_rel, intended_ep, intended_mod, intended_construct, intended_act_url = (
                best_i.potency_um, best_i.relation or None, best_i.activity_type or None, best_i.assay_modality, best_i.construct, best_i.activity_url
            )
        min_fold = _compute_min_selectivity_fold(
            effective_target_pot,
            tied_intended,
            wt_off_ms,
            has_manual_override=validated_target_potency_um is not None,
            intended_wt_has_upper_bound=intended_wt_has_ub,
            off_target_wt_has_upper_bound=off_wt_has_ub,
            off_target_wt_has_unquantified_active=off_wt_unquant,
        )
        is_complete = (len(failed) == 0) and (len(pagination_caps) == 0) and (omitted_total == 0)
        return SelectivityProfile(
            intended_uniprot_id=intended_uid,
            parent_inchikey=identity.parent_inchikey,
            chembl_molecule_id=identity.chembl_id or verified_mol_ids[0],
            intended_potency_um=effective_target_pot,
            intended_potency_relation=intended_rel,
            intended_endpoint_type=intended_ep,
            intended_assay_modality=intended_mod,
            intended_construct=intended_construct,
            intended_activity_url=intended_act_url,
            distinct_human_targets_tested=distinct_tested,
            distinct_human_targets_active=distinct_active,
            promiscuity_hit_rate=round(distinct_active / distinct_tested, 4) if distinct_tested > 0 else None,
            paralog_hits=paralog_hits,
            anti_target_hits=anti_hits,
            safety_panel_hits=safety_hits,
            other_active_targets=other_hits,
            min_selectivity_fold=min_fold,
            coverage=CoverageManifest(
                sources_searched=["chembl_activities", "chembl_target", "uniprot"],
                chembl_targets_checked=sorted(targets_meta.keys()),
                chembl_molecules_checked=verified_mol_ids,
                candidate_records=candidate_records,
                attempted_records=attempted_records,
                succeeded_records=succeeded_records,
                omitted_by_cap=omitted_total,
                pagination_caps_hit=pagination_caps,
                failed_queries=failed,
                direct_evidence_complete=is_complete,
                complete=is_complete,
            ),
        )
    finally:
        if own_client:
            sess.close()


@contextlib.contextmanager
def _stderr_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    if as_json or not sys.stderr.isatty():
        yield
        return
    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def selectivity_cmd(
    uniprot: Annotated[
        str,
        typer.Option("--uniprot", "-u", help="Intended human UniProt accession (excluded from off-targets)."),
    ],
    compound: Annotated[
        str,
        typer.Option("--compound", "-c", help="Compound name, SMILES, InChIKey, ChEMBL ID, or CID."),
    ],
    anti_targets: Annotated[
        str | None,
        typer.Option("--anti-targets", help="Comma-separated user anti-target UniProt IDs (e.g., Q12809,P51659)."),
    ] = None,
    target_potency_um: Annotated[
        float | None,
        typer.Option(
            "--target-potency-um",
            help="Optional known intended-target potency (uM) for fold-selectivity (defaults to IC50/Ki endpoint).",
        ),
    ] = None,
    target_endpoint_type: Annotated[
        str | None,
        typer.Option(
            "--target-endpoint-type",
            help="Endpoint type for --target-potency-um (IC50, Ki, Kd, EC50, AC50, GI50, XC50, IC90; default: IC50).",
        ),
    ] = None,
    target_assay_modality: Annotated[
        str | None,
        typer.Option(
            "--target-assay-modality",
            help=(
                "Assay modality for --target-potency-um (direct_biochemical_inhibition, "
                "direct_biophysical_binding, functional_agonist_antagonist, cellular_phenotypic, unspecified)."
            ),
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict Pydantic JSON schema to stdout."),
    ] = False,
) -> None:
    """Profile ChEMBL cross-target selectivity, paralog cross-reactivity, and core safety panel hits."""
    parsed_anti = (
        [tok.strip().upper() for tok in anti_targets.split(",") if tok.strip()]
        if anti_targets
        else None
    )
    with _stderr_spinner(
        f"Querying ChEMBL cross-target human selectivity excluding {uniprot.upper()}...",
        as_json=as_json,
    ):
        try:
            prof = profile_target_selectivity(
                uniprot,
                compound,
                anti_targets=parsed_anti,
                target_potency_um=target_potency_um,
                target_endpoint_type=target_endpoint_type,
                target_assay_modality=target_assay_modality,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(prof.model_dump_json(indent=2))
        return

    out = Console()
    rate_txt = f"{prof.promiscuity_hit_rate:.1%}" if prof.promiscuity_hit_rate is not None else "N/A"
    fold_txt = f"{prof.min_selectivity_fold:.4g}x" if prof.min_selectivity_fold is not None else "N/A"
    if prof.intended_potency_um is not None:
        int_rel_prefix = f"{prof.intended_potency_relation} " if prof.intended_potency_relation else ""
        int_ep_suffix = f" ({prof.intended_endpoint_type})" if prof.intended_endpoint_type else ""
        intended_pot_txt = f"{int_rel_prefix}{prof.intended_potency_um:.4g} uM{int_ep_suffix}"
    else:
        intended_pot_txt = "N/A"
    out.print(
        Panel(
            f"[bold]Intended Target (Excluded):[/bold] {prof.intended_uniprot_id}\n"
            f"[bold]Parent InChIKey:[/bold] {prof.parent_inchikey} | "
            f"[bold]ChEMBL Molecule:[/bold] {prof.chembl_molecule_id or 'none'}\n"
            f"[bold]Intended Potency:[/bold] {intended_pot_txt}\n"
            f"[bold]Distinct Off-Target Human Proteins:[/bold] {prof.distinct_human_targets_active} active / "
            f"{prof.distinct_human_targets_tested} tested (promiscuity={rate_txt})\n"
            f"[bold]Paralog Hits:[/bold] {len(prof.paralog_hits)} | "
            f"[bold]Anti-Target Hits:[/bold] {len(prof.anti_target_hits)} | "
            f"[bold]Safety Panel Hits:[/bold] {len(prof.safety_panel_hits)} | "
            f"[bold]Min Selectivity Fold:[/bold] {fold_txt}\n"
            f"[bold]Coverage Complete:[/bold] {prof.coverage.complete}",
            title="litmus-bio Cross-Target Selectivity Profile",
        )
    )
    combined_hits: list[OffTargetHit] = []
    seen_targets: set[tuple[str, str]] = set()
    for hit in [
        *prof.safety_panel_hits,
        *prof.anti_target_hits,
        *prof.paralog_hits,
        *prof.other_active_targets,
    ]:
        key = (hit.uniprot_id or hit.chembl_target_id, hit.construct_label or "wild_type")
        if key in seen_targets:
            continue
        seen_targets.add(key)
        combined_hits.append(hit)

    if combined_hits:
        tbl = Table(title=f"Active Human Single-Protein Off-Targets ({len(combined_hits)})")
        tbl.add_column("UniProt")
        tbl.add_column("ChEMBL Target")
        tbl.add_column("Target Name")
        tbl.add_column("Flags")
        tbl.add_column("Best Potency (uM)", justify="right")
        tbl.add_column("Type")
        for hit in combined_hits[:30]:
            flags = []
            if hit.is_safety_panel:
                flags.append("SAFETY")
            if hit.is_user_anti_target:
                flags.append("ANTI_TARGET")
            if hit.is_paralog:
                flags.append("PARALOG")
            rel_prefix = f"{hit.potency_relation} " if hit.potency_relation else ""
            pot_txt = f"{rel_prefix}{hit.best_potency_um:.4g}" if hit.best_potency_um is not None else "-"
            display_name = hit.target_name
            if hit.construct_label and hit.construct_label != "wild_type":
                display_name = f"{display_name} [{hit.variant_mutation or hit.construct_label}]"
            tbl.add_row(
                hit.uniprot_id or "-",
                hit.chembl_target_id,
                display_name,
                ",".join(flags) or "-",
                pot_txt,
                hit.activity_type or "-",
            )
        out.print(tbl)


def _sync_models_rebuild() -> None:
    models_mod = sys.modules.get("litmus_bio.audit.models")
    rebuild_fn = getattr(models_mod, "_ensure_provenance_audit_rebuilt", None) if models_mod else None
    if callable(rebuild_fn):
        rebuild_fn()


_sync_models_rebuild()
