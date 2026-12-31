"""Patent prior-art signal via SureChEMBL REST API and PubChem Patent XRefs.

Provides two-tier chemical matching (exact stereo exemplification, salt/stereoisomer match,
and local RDKit Morgan r=2 2048-bit analog similarity), IPC/CPC pharmaceutical relevance
classification, BindingDB patent identifier cross-linking and deduplication, 30-day SQLite
caching, and fail-closed CoverageManifest reporting.

Network transmission disclosure: queries transmit the canonical parent SMILES (and the full
query SMILES, including salt/counterion structure, when the input is a salt/solvate) to the
external SureChEMBL REST API, and transmit InChIKeys to PubChem Patent XRefs.

Outputs represent informational prior-art signals from automated patent structure extraction
and do NOT constitute legal freedom-to-operate (FTO) opinions.
"""

from __future__ import annotations

import contextlib
import csv
import json
import numbers
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import httpx
import typer
from pydantic import BaseModel, Field, ValidationError
from rdkit import Chem
from rdkit.Chem import inchi
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.audit.attribution import (
    is_negated_patent_section,
    matches_bindingdb_patent_id,
)

if TYPE_CHECKING:
    from litmus_bio.audit.models import CoverageManifest
    from litmus_bio.providers import DataProvider

SURECHEMBL_CACHE_NAMESPACE = "surechembl_v5"
PUBCHEM_PATENT_XREF_CACHE_NAMESPACE = "pubchem_patent_xref_v4"
PATENT_CACHE_TTL_DAYS = 30
DEFAULT_MAX_PATENTS_PER_COMPOUND = 100
DEFAULT_MAX_CANDIDATE_STRUCTURES = 50

PATENT_DISCLAIMER = (
    "Informational prior-art signal derived from automated patent structure extraction; "
    "NOT a legal freedom-to-operate (FTO) opinion. Generic Markush claims are not exhaustively covered. "
    "SureChEMBL queries transmit canonical parent SMILES (and full query SMILES including salt "
    "structures when present) to the external SureChEMBL API; PubChem Patent XRefs receive InChIKeys."
)

PATENT_COVERAGE_CAVEAT = (
    "Results reflect only the explicitly listed public sources and cached/queried records; "
    "absence of records does not guarantee global novelty outside searched databases. "
    "SureChEMBL queries transmit canonical parent SMILES (and full query SMILES including "
    "salt/counterion structure for salts), and PubChem Patent XRef queries transmit InChIKeys."
)

PatentMatchTier = Literal[
    "EXACT_PATENT_EXEMPLIFIED",
    "EXACT_PATENT_CLAIMED",
    "EXACT_PATENT_MENTIONED",
    "EXACT_PATENT_CROSS_REFERENCE",
    "SALT_OR_STEREO_PATENT_MATCH",
    "CLOSE_PATENT_ANALOG",
]

PatentEvidenceLevel = Literal[
    "CLAIMS",
    "EXAMPLES",
    "CLAIMS_AND_EXAMPLES",
    "CLAIMS_OR_EXAMPLES",
    "SECTION_MENTION",
    "CROSS_REFERENCE_ONLY",
    "UNKNOWN",
]

PatentStatus = Literal[
    "PRIOR_PATENT_EXEMPLIFIED",
    "PRIOR_PATENT_CLAIMED",
    "EXACT_STRUCTURE_PATENT_MENTIONED",
    "PATENT_CROSS_REFERENCE_ONLY",
    "SALT_OR_STEREO_PATENT_ONLY",
    "CLOSE_PATENT_ANALOG_ONLY",
    "NON_PHARMA_PATENTS_ONLY",
    "NO_PATENT_HITS_IN_SEARCHED_SOURCES",
    "QUARANTINED_MIXTURE",
    "INCOMPLETE_COVERAGE",
]


class PatentDocumentRef(BaseModel):
    """Normalized patent document reference from SureChEMBL or PubChem Patent XRefs.

    `publication_date` records strictly this publication version's own publication date
    (for example `EP1234567B1` retains B1's date), while `earliest_stem_publication_date`
    records the earliest publication date observed across all retrieved publication versions
    sharing the same patent stem.
    """

    patent_id: str
    family_id: str | None = None
    title: str | None = None
    applicant_or_assignee: str | None = None
    priority_date: str | None = None
    publication_date: str | None = None
    earliest_stem_publication_date: str | None = None
    ipc_or_cpc_codes: list[str] = Field(default_factory=list)
    is_pharma_relevant: bool | None = None
    mentioned_in_claims_or_examples: bool | None = None
    evidence_level: PatentEvidenceLevel = "UNKNOWN"
    source: Literal["surechembl", "pubchem_patent_xref"]
    url: str
    also_in_bindingdb: bool = False


class PatentCompoundHit(BaseModel):
    """Matched chemical structure in the patent corpus and its associated documents."""

    surechembl_id: str | None = None
    inchikey: str
    smiles: str | None = None
    match_tier: PatentMatchTier
    tanimoto: float | None = None
    earliest_pharma_priority_date: str | None = None
    earliest_publication_date: str | None = None
    pharma_patent_count: int = 0
    non_pharma_patent_count: int = 0
    unknown_relevance_patent_count: int = 0
    documents: list[PatentDocumentRef] = Field(default_factory=list)


class PatentPriorArtReport(BaseModel):
    """Full-corpus patent prior-art report for a single compound query."""

    query_smiles: str | None = None
    parent_inchikey: str | None = None
    exact_stereo_inchikey: str | None = None
    status: PatentStatus
    min_tanimoto: float = 0.85
    pharma_only_filter: bool = True
    earliest_pharma_priority_date: str | None = None
    earliest_publication_date: str | None = None
    top_assignees: list[str] = Field(default_factory=list)
    exact_hits: list[PatentCompoundHit] = Field(default_factory=list)
    salt_or_stereo_hits: list[PatentCompoundHit] = Field(default_factory=list)
    analog_hits: list[PatentCompoundHit] = Field(default_factory=list)
    non_pharma_hits: list[PatentDocumentRef] = Field(default_factory=list)
    non_pharma_patent_count: int = 0
    unknown_relevance_patent_count: int = 0
    cross_linked_bindingdb_patents: list[str] = Field(default_factory=list)
    disclaimer: str = PATENT_DISCLAIMER
    coverage: CoverageManifest


class BatchPatentItemResult(BaseModel):
    """Per-row patent prior-art summary emitted by batch patent checks."""

    row_index: int
    input_query: str
    local_label: str | None = None
    extra_fields: dict[str, str] = Field(default_factory=dict)
    structure_warnings: list[str] = Field(default_factory=list)
    status: PatentStatus
    pharma_patent_hits: int = 0
    non_pharma_patent_hits: int = 0
    earliest_pharma_priority_date: str | None = None
    earliest_publication_date: str | None = None
    top_assignees: list[str] = Field(default_factory=list)
    coverage_complete: bool = False
    error: str | None = None
    report: PatentPriorArtReport


class BatchPatentPriorArtReport(BaseModel):
    """Batch patent prior-art report with rollup statistics."""

    total: int
    min_tanimoto: float = 0.85
    pharma_only_filter: bool = True
    rollup: dict[str, int] = Field(default_factory=dict)
    disclaimer: str = PATENT_DISCLAIMER
    items: list[BatchPatentItemResult] = Field(default_factory=list)


# Runtime imports placed after schema declarations so `litmus_bio.audit.models` and
# `litmus_bio.audit.patents` can import each other in either order without circularity.
from litmus_bio.audit.models import (
    AssayEvidenceItem as _AssayEvidenceItem,
)
from litmus_bio.audit.models import (
    CoverageManifest as _CoverageManifest,
)
from litmus_bio.audit.models import (
    FailedQueryRecord as _FailedQueryRecord,
)
from litmus_bio.cache import LitmusCache as _LitmusCache
from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    standardize_single_api_parent,
)
from litmus_bio.chem.identity import (
    AmbiguousIdentityError,
    UnresolvedIdentityError,
    _parse_typed_query,
    classify_relationship,
    compute_morgan_tanimoto,
    resolve_chemical_identity,
)
from litmus_bio.chem.identity import (
    ChemicalIdentity as _ChemicalIdentity,
)
from litmus_bio.chem.io import (
    is_parquet_path,
    is_sdf_path,
    read_tabular_records,
    select_first_alias_value,
    validate_unique_case_insensitive_keys,
)
from litmus_bio.config import (
    CHEMBL_MOL_CACHE_NAMESPACE,
    PUBCHEM_BASE,
    PUBCHEM_PROP_CID_CACHE_NAMESPACE,
    PUBCHEM_PROP_IK_CACHE_NAMESPACE,
    PUBCHEM_PROP_NAME_CACHE_NAMESPACE,
    SURECHEMBL_BASE,
    USER_AGENT,
    validate_finite_float,
    validate_iso_date,
)
from litmus_bio.providers import get_data_provider

PatentPriorArtReport.model_rebuild(_types_namespace={"CoverageManifest": _CoverageManifest})
BatchPatentItemResult.model_rebuild(_types_namespace={"CoverageManifest": _CoverageManifest})
BatchPatentPriorArtReport.model_rebuild(_types_namespace={"CoverageManifest": _CoverageManifest})


def _sync_models_rebuild() -> None:
    import sys

    models_mod = sys.modules.get("litmus_bio.audit.models")
    rebuild_fn = getattr(models_mod, "_ensure_provenance_audit_rebuilt", None) if models_mod else None
    if callable(rebuild_fn):
        rebuild_fn()


_sync_models_rebuild()

__all__ = [
    "DEFAULT_MAX_PATENTS_PER_COMPOUND",
    "PATENT_CACHE_TTL_DAYS",
    "PATENT_COVERAGE_CAVEAT",
    "PATENT_DISCLAIMER",
    "PUBCHEM_PATENT_XREF_CACHE_NAMESPACE",
    "SURECHEMBL_CACHE_NAMESPACE",
    "BatchPatentItemResult",
    "BatchPatentPriorArtReport",
    "PatentCompoundHit",
    "PatentDocumentRef",
    "PatentEvidenceLevel",
    "PatentMatchTier",
    "PatentPriorArtReport",
    "PatentStatus",
    "check_patent_prior_art",
    "check_patent_prior_art_batch",
    "classify_patent_pharma_relevance",
    "count_unique_pharma_patents",
    "normalize_patent_id",
    "patent_stem",
    "patents_cmd",
]

_PHARMA_IPC_CPC_PREFIXES: tuple[str, ...] = (
    "A61K",
    "A61P",
    "C07D",
    "C07C",
    "C07F",
    "C07J",
    "C07K",
)

_THERAPEUTIC_TITLE_RE = re.compile(
    r"\b(?:"
    r"inhibitor|inhibitors|inhibition|"
    r"agonist|agonists|antagonist|antagonists|"
    r"modulator|modulators|degrader|degraders|"
    r"pharmaceutical|pharmaceutically|biopharmaceutical|"
    r"treating|treatment|therapy|therapeutic|therapeutics|"
    r"medicine|medicament|medicinal|prophylaxis|"
    r"anti[\-\s]?fibrosis|antifibrotic|anti[\-\s]?cancer|anticancer|antitumor|"
    r"antiviral|antibacterial|antifungal|anti[\-\s]?inflammatory"
    r")\b",
    flags=re.IGNORECASE,
)

_NON_PHARMA_TITLE_RE = re.compile(
    r"\b(?:"
    r"dye|dyes|dyeing|pigment|pigments|"
    r"semiconductor|semiconductors|transistor|transistors|"
    r"integrated\s+circuit|gate[\-\s]all[\-\s]around|photoresist|"
    r"electroluminescent|oled|photovoltaic|solar\s+cell|"
    r"herbicide|herbicidal|insecticide|insecticidal|fungicide|pesticide|pesticidal|"
    r"lubricant|cement|concrete| vulcaniz|tire\s+tread"
    r")\b",
    flags=re.IGNORECASE,
)

_PATENT_CLEAN_RE = re.compile(r"[^A-Z0-9]+")
_PATENT_KIND_SUFFIX_RE = re.compile(r"^([A-Z]{2}[0-9]{4,13})([A-Z][0-9]?)$")
_XML_DATE_TAG_RE = re.compile(
    r"<date>\s*([0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2})\s*</date>", flags=re.IGNORECASE
)
_IPC_CODE_TOKEN_RE = re.compile(r"\b([A-H]\d{2}[A-Z](?:\s*\d+/\d+)?)\b")
_JURISDICTION_PRIORITY: dict[str, int] = {
    "WO": 0,
    "US": 1,
    "EP": 2,
    "JP": 3,
    "CN": 4,
    "GB": 5,
    "DE": 6,
}

_BATCH_QUERY_ALIASES: tuple[str, ...] = (
    "smiles",
    "canonical_smiles",
    "isomeric_smiles",
    "litmus_smiles",
    "compound",
    "query",
    "inchikey",
    "inchi_key",
    "litmus_inchikey",
    "parent_inchikey",
    "standard_inchi_key",
    "chembl_id",
    "cid",
    "pubchem_cid",
)
_BATCH_LABEL_ALIASES: tuple[str, ...] = (
    "_Name",
    "id",
    "compound_id",
    "mol_id",
    "molecule_id",
    "sample_id",
    "name",
    "compound_name",
    "mol_name",
    "title",
)

console = Console()


@contextlib.contextmanager
def _patent_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    """Render a stderr status spinner only on interactive TTY runs (never touches stdout)."""
    if as_json or not sys.stderr.isatty():
        yield
        return
    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def normalize_patent_id(raw_id: str) -> str:
    """Normalize a patent identifier (e.g. `'WO-2021123456-A1'` -> `'WO2021123456A1'`)."""
    cleaned = _PATENT_CLEAN_RE.sub("", str(raw_id or "").strip().upper())
    return cleaned


def patent_stem(normalized_id: str) -> str:
    """Return country+number stem without trailing publication kind code (`'US8592440B2'` -> `'US8592440'`)."""
    norm = normalize_patent_id(normalized_id)
    m = _PATENT_KIND_SUFFIX_RE.match(norm)
    return m.group(1) if m else norm


def _format_ucid_for_url(raw_id: str) -> str:
    s = str(raw_id or "").strip().upper()
    if "-" in s and re.fullmatch(r"[A-Z]{2}-[A-Z0-9]+(?:-[A-Z0-9]+)?", s):
        return s
    norm = normalize_patent_id(s)
    m = _PATENT_KIND_SUFFIX_RE.match(norm)
    if m:
        body, kind = m.group(1), m.group(2)
        return f"{body[:2]}-{body[2:]}-{kind}"
    if len(norm) > 2 and norm[:2].isalpha():
        return f"{norm[:2]}-{norm[2:]}"
    return norm


def _validate_positive_int(value: Any, *, field_name: str, min_value: int = 1) -> int:
    """Validate a strict non-boolean integer >= `min_value`; raise ValueError otherwise."""
    if (
        isinstance(value, bool)
        or (type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_"))
        or getattr(getattr(value, "dtype", None), "kind", None) == "b"
        or any(
            cls.__module__ == "numpy" and cls.__name__ == "ndarray"
            for cls in type(value).__mro__
        )
        or not isinstance(value, numbers.Integral)
    ):
        raise ValueError(f"{field_name} must be an integer >= {min_value} (got {value!r}).")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{field_name} must be >= {min_value} (got {value!r}).")
    return int_val


def _is_readonly_sqlite_error(cache: _LitmusCache, exc: sqlite3.OperationalError) -> bool:
    """Return True iff `exc` indicates a read-only SQLite DB or directory (never a locked DB)."""
    msg = str(exc).lower()
    if "readonly" in msg:
        return True
    if "unable to open" in msg:
        db_path = getattr(cache, "db_path", None)
        if db_path is not None:
            try:
                p = Path(db_path)
                resolved = p.resolve()
                return (
                    (p.exists() and not os.access(p, os.W_OK))
                    or not os.access(p.parent, os.W_OK)
                    or (resolved.exists() and not os.access(resolved, os.W_OK))
                    or not os.access(resolved.parent, os.W_OK)
                )
            except OSError:
                return False
    return False


def _cache_evict_best_effort(cache: _LitmusCache, namespace: str, cache_key: str) -> None:
    """Best-effort eviction of a structurally invalid cache entry (safe on read-only DBs)."""
    connect_fn = getattr(cache, "_connect", None)
    if connect_fn is None:
        return
    try:
        with contextlib.closing(connect_fn()) as con, con:
            con.execute(
                "DELETE FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, cache_key),
            )
    except sqlite3.OperationalError as exc:
        if not _is_readonly_sqlite_error(cache, exc):
            raise
    except sqlite3.Error:
        pass


_ISO_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ISO_DATETIME_RE = re.compile(
    r"^([0-9]{4}-[0-9]{2}-[0-9]{2})[Tt ]([0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?"
    r"(?:[Zz]|[+-][0-9]{2}:?[0-9]{2})?)$"
)


def _parse_iso_date(raw_val: Any) -> str | None:
    if raw_val is None or isinstance(raw_val, bool) or not isinstance(raw_val, str | int):
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9]{8}", s):
        candidate = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    elif _ISO_DATE_ONLY_RE.fullmatch(s):
        candidate = s
    else:
        m_dt = _ISO_DATETIME_RE.fullmatch(s)
        if not m_dt:
            return None
        candidate = m_dt.group(1)
        norm_time = re.sub(r"\.([0-9]{6})[0-9]+", r".\1", m_dt.group(2))
        if norm_time.endswith("z"):
            norm_time = f"{norm_time[:-1]}Z"
        try:
            datetime.fromisoformat(f"{candidate}T{norm_time}")
        except ValueError:
            return None
    try:
        return validate_iso_date(candidate, field_name="patent_date")
    except ValueError:
        return None


def _extract_ipc_or_cpc_codes(doc: dict[str, Any]) -> list[str]:
    raw_items: list[str] = []
    for key in (
        "ipc_or_cpc_codes",
        "ic",
        "ipc",
        "cpc",
        "ipc_codes",
        "cpc_codes",
        "classifications",
    ):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            raw_items.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    raw_items.append(item.strip())
                elif isinstance(item, dict):
                    raw_c = item.get("code") if item.get("code") is not None else item.get("symbol")
                    if isinstance(raw_c, str) and raw_c.strip():
                        raw_items.append(raw_c.strip())

    codes: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        if "<" in raw:
            for m in _IPC_CODE_TOKEN_RE.finditer(raw.upper()):
                tok = re.sub(r"\s+", " ", m.group(1).strip())
                compact = tok.replace(" ", "")
                if compact not in seen:
                    seen.add(compact)
                    codes.append(tok)
        else:
            tok = re.sub(r"\s+", " ", raw.strip().upper())
            compact = tok.replace(" ", "")
            if compact and compact not in seen:
                seen.add(compact)
                codes.append(tok)
    return codes


def classify_patent_pharma_relevance(
    *,
    ipc_or_cpc_codes: Sequence[str] = (),
    title: str | None = None,
    abstract: str | None = None,
    default_when_unannotated: bool | None = None,
) -> bool | None:
    """Classify whether a patent document is relevant to pharmaceutical / med-chem prior art.

    Retains non-pharma industrial filings (dyes, polymers, semiconductors, agrochemicals) as
    ``False`` so callers can separate and count them without inflating pharmaceutical alarms,
    and returns ``default_when_unannotated`` (default ``None`` / unknown) when a document lacks
    IPC/CPC codes and both therapeutic and non-pharma title/abstract cues.
    """
    if isinstance(ipc_or_cpc_codes, (str, bytes, bytearray)):
        raise ValueError(  # noqa: TRY004
            "ipc_or_cpc_codes must be a sequence of classification code strings, "
            "not a bare string/bytes."
        )
    non_empty_codes: list[str] = []
    for raw_code in ipc_or_cpc_codes:
        if not isinstance(raw_code, str):
            continue
        compact = re.sub(r"[^A-Z0-9]", "", raw_code.upper())
        if not compact:
            continue
        non_empty_codes.append(compact)
        if any(compact.startswith(pref) for pref in _PHARMA_IPC_CPC_PREFIXES):
            return True

    combined_text = " ".join(part.strip() for part in (title or "", abstract or "") if part and part.strip())
    if combined_text and _THERAPEUTIC_TITLE_RE.search(combined_text):
        return True

    if non_empty_codes:
        # Non-empty IPC/CPC codes with zero pharma prefixes and no therapeutic title/abstract match.
        return False

    if combined_text and _NON_PHARMA_TITLE_RE.search(combined_text):
        return False

    return default_when_unannotated


def _cache_get_with_ttl(
    cache: _LitmusCache,
    namespace: str,
    cache_key: str,
    *,
    ttl_days: int = PATENT_CACHE_TTL_DAYS,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    payload = cache.get_json(namespace, cache_key)
    if not isinstance(payload, dict):
        return None
    ts_raw = payload.get("cached_at_utc")
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        return None
    try:
        cached_dt = datetime.fromisoformat(ts_raw)
    except ValueError:
        return None
    if cached_dt.tzinfo is None:
        cached_dt = cached_dt.replace(tzinfo=UTC)
    ref_now = now_utc or datetime.now(UTC)
    if ref_now - cached_dt > timedelta(days=ttl_days):
        return None
    return payload


def _cache_set_with_ttl(
    cache: _LitmusCache,
    namespace: str,
    cache_key: str,
    data: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> None:
    ref_now = now_utc or datetime.now(UTC)
    try:
        cache.set_json(
            namespace,
            cache_key,
            {
                **data,
                "cached_at_utc": ref_now.isoformat(),
            },
        )
    except sqlite3.OperationalError as exc:
        if not _is_readonly_sqlite_error(cache, exc):
            raise


def _request_json_fail_closed(
    client: httpx.Client,
    method: Literal["GET", "POST"],
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    retries: int = 3,
    timeout: float = 25.0,
    base_backoff: float = 0.8,
) -> tuple[int | None, Any | None, str | None]:
    """Perform an HTTP JSON request with retry on 429/5xx and strict HTML/malformed detection."""
    retries = _validate_positive_int(retries, field_name="retries", min_value=1)
    timeout = validate_finite_float(timeout, field_name="timeout", min_value=0.0, inclusive_min=False)
    base_backoff = validate_finite_float(
        base_backoff, field_name="base_backoff", min_value=0.0, inclusive_min=True
    )
    last_status: int | None = None
    last_err: str | None = None
    for attempt in range(retries):
        try:
            if method == "POST":
                resp = client.post(url, params=params, json=json_body, timeout=timeout)
            else:
                resp = client.get(url, params=params, timeout=timeout)
            last_status = resp.status_code
            body = resp.text or ""
            stripped = body.lstrip()
            if resp.status_code == 200:
                if not stripped:
                    return 200, None, "empty_http_200_body"
                if stripped.startswith("<"):
                    return 200, None, "html_or_xml_body_with_http_200"
                try:
                    return 200, json.loads(body), None
                except ValueError as exc:
                    return 200, None, f"malformed_json:{exc}"
            if resp.status_code == 404:
                if stripped.startswith("<"):
                    return 404, None, "html_404_error_page"
                parsed_404: Any = None
                if stripped:
                    try:
                        parsed_404 = json.loads(body)
                    except ValueError:
                        return 404, None, "non_json_404_response"
                return 404, parsed_404, "HTTP 404 Not Found"
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                if attempt + 1 < retries:
                    time.sleep(base_backoff * (2**attempt))
                continue
            return resp.status_code, None, f"HTTP {resp.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(base_backoff * (2**attempt))
    return last_status, None, last_err or "request_failed"


def _format_surechembl_id(raw_id: Any) -> tuple[str, str] | None:
    """Return `(numeric_or_raw_query_id, formatted_SCHEMBL_id)` or `None` if invalid."""
    if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
        return None
    if isinstance(raw_id, int):
        if raw_id <= 0:
            return None
        s = str(raw_id)
        return s, f"SCHEMBL{s}"
    s = raw_id.strip()
    if not s:
        return None
    upper = s.upper()
    if upper.startswith("SCHEMBL"):
        rest = upper[len("SCHEMBL") :].strip()
        if not rest or not re.fullmatch(r"[A-Z0-9]+", rest) or (rest.isdigit() and int(rest) <= 0):
            return None
        return rest, f"SCHEMBL{rest}"
    if not re.fullmatch(r"[A-Za-z0-9]+", s) or (s.isdigit() and int(s) <= 0):
        return None
    return s, f"SCHEMBL{s}"


def _surechembl_structure_search(
    client: httpx.Client,
    cache: _LitmusCache,
    *,
    smiles: str,
    search_type: Literal["identical", "connectivity", "similarity"],
    threshold: float | None = None,
    max_items: int = DEFAULT_MAX_CANDIDATE_STRUCTURES,
    retries: int = 3,
    base_backoff: float = 0.8,
) -> tuple[list[str], int, _FailedQueryRecord | None]:
    """Query `POST {SURECHEMBL_BASE}/search/structure` with fail-closed validation and 30d cache."""
    thr_tok = f"{threshold:.4f}" if threshold is not None else "none"
    ckey = f"struct:{search_type}:{smiles}:thr={thr_tok}:cap={max_items}"
    cached = _cache_get_with_ttl(cache, SURECHEMBL_CACHE_NAMESPACE, ckey)
    if cached is not None:
        c_ids = cached.get("ids")
        c_total = cached.get("total")
        if (
            isinstance(c_ids, list)
            and not isinstance(c_total, bool)
            and isinstance(c_total, int)
            and c_total >= 0
            and c_total >= len(c_ids)
            and len(c_ids) >= min(c_total, max_items)
            and all(isinstance(x, str) for x in c_ids)
        ):
            parsed_c_ids: list[str] = []
            seen_c_ids: set[str] = set()
            valid_c_ids = True
            for raw_cid in c_ids:
                pair = _format_surechembl_id(raw_cid)
                if pair is None or pair[0] in seen_c_ids:
                    valid_c_ids = False
                    break
                seen_c_ids.add(pair[0])
                parsed_c_ids.append(pair[0])
            if valid_c_ids:
                return parsed_c_ids, int(c_total), None
        _cache_evict_best_effort(cache, SURECHEMBL_CACHE_NAMESPACE, ckey)

    body: dict[str, Any] = {
        "struct": smiles,
        "struct_search_type": search_type,
        "page": 1,
        "items_per_page": max_items,
    }
    if search_type == "similarity" and threshold is not None:
        body["threshold"] = round(float(threshold), 4)

    status, payload, err = _request_json_fail_closed(
        client,
        "POST",
        f"{SURECHEMBL_BASE}/search/structure",
        json_body=body,
        retries=retries,
        base_backoff=base_backoff,
    )
    if status != 200 or not isinstance(payload, dict):
        return (
            [],
            0,
            _FailedQueryRecord(
                source="surechembl",
                endpoint=f"search/structure:{search_type}",
                error=err or "unexpected_structure_search_response",
            ),
        )

    raw_ids = payload.get("chemical_ids")
    raw_total = payload.get("total")
    if (
        not isinstance(raw_ids, list)
        or isinstance(raw_total, bool)
        or not isinstance(raw_total, int)
        or raw_total < 0
    ):
        return (
            [],
            0,
            _FailedQueryRecord(
                source="surechembl",
                endpoint=f"search/structure:{search_type}",
                error="malformed_structure_search_schema",
            ),
        )

    parsed_ids: list[str] = []
    seen_ids: set[str] = set()
    for entry in raw_ids:
        cand_tok: Any = None
        if isinstance(entry, list | tuple):
            if not entry:
                return (
                    [],
                    0,
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"search/structure:{search_type}",
                        error="empty_similarity_tuple_in_chemical_ids",
                    ),
                )
            cand_tok = entry[0]
        elif isinstance(entry, dict):
            cand_tok = entry["chemical_id"] if "chemical_id" in entry else entry.get("id")
        else:
            cand_tok = entry
        norm_pair = _format_surechembl_id(cand_tok)
        if norm_pair is None:
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/structure:{search_type}",
                    error=f"invalid_chemical_id_entry:{entry!r}",
                ),
            )
        raw_num, _ = norm_pair
        if raw_num not in seen_ids:
            seen_ids.add(raw_num)
            parsed_ids.append(raw_num)

    expected_min = min(raw_total, max_items)
    if len(parsed_ids) < expected_min:
        return (
            [],
            0,
            _FailedQueryRecord(
                source="surechembl",
                endpoint=f"search/structure:{search_type}",
                error=(
                    f"short_structure_search_response:"
                    f"received_{len(parsed_ids)}_expected_at_least_{expected_min}_of_{raw_total}"
                ),
            ),
        )

    total_val = max(int(raw_total), len(parsed_ids))
    _cache_set_with_ttl(
        cache,
        SURECHEMBL_CACHE_NAMESPACE,
        ckey,
        {"ids": parsed_ids, "total": total_val},
    )
    return parsed_ids, total_val, None


def _chemical_inchikey_matches_smiles(smiles: str, supplied_inchikey: str) -> bool:
    """Return True iff supplied InChIKey matches the SMILES raw or standardized parent key."""
    norm_ik = supplied_inchikey.strip().upper()
    if not norm_ik:
        return True
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    expected_keys: set[str] = set()
    raw_ik = (inchi.MolToInchiKey(mol) or "").strip().upper()
    if raw_ik:
        expected_keys.add(raw_ik)
    try:
        _, _, parent_ik, _ = standardize_single_api_parent(smiles)
        if parent_ik:
            expected_keys.add(parent_ik.strip().upper())
    except ValueError:
        pass
    return norm_ik in expected_keys


def _surechembl_fetch_chemicals(
    client: httpx.Client,
    cache: _LitmusCache,
    chemical_ids: Sequence[str],
    *,
    retries: int = 3,
    base_backoff: float = 0.8,
) -> tuple[dict[str, dict[str, Any]], list[_FailedQueryRecord]]:
    """Fetch chemical SMILES/InChIKey metadata from `GET {SURECHEMBL_BASE}/chemical/id`."""
    resolved: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    failures: list[_FailedQueryRecord] = []

    for cid in chemical_ids:
        cached = _cache_get_with_ttl(cache, SURECHEMBL_CACHE_NAMESPACE, f"chem:{cid}")
        if cached is not None:
            raw_rec = cached.get("record")
            if isinstance(raw_rec, dict):
                raw_id = raw_rec.get("raw_id")
                sc_id = raw_rec.get("surechembl_id")
                smi_val = raw_rec.get("smiles")
                ik_val = raw_rec.get("inchikey")
                sc_pair = _format_surechembl_id(sc_id) if isinstance(sc_id, str) else None
                if (
                    (raw_id is None or (isinstance(raw_id, str) and raw_id.strip() == cid))
                    and sc_pair is not None
                    and sc_pair[0] == cid
                    and isinstance(smi_val, str)
                    and bool(smi_val.strip())
                    and (ik_val is None or isinstance(ik_val, str))
                ):
                    cached_rec = dict(raw_rec)
                    cached_smi = smi_val.strip()
                    cached_ik = ik_val.strip().upper() if isinstance(ik_val, str) else ""
                    cached_rec["smiles"] = cached_smi
                    cached_rec["inchikey"] = cached_ik
                    cached_rec["surechembl_id"] = sc_pair[1]
                    if Chem.MolFromSmiles(cached_smi) is None:
                        failures.append(
                            _FailedQueryRecord(
                                source="surechembl",
                                endpoint=f"chemical/id:{cid}",
                                error="unparseable_candidate_smiles",
                            )
                        )
                        continue
                    if cached_ik and not _chemical_inchikey_matches_smiles(cached_smi, cached_ik):
                        failures.append(
                            _FailedQueryRecord(
                                source="surechembl",
                                endpoint=f"chemical/id:{cid}",
                                error="chemical_inchikey_smiles_mismatch",
                            )
                        )
                        continue
                    resolved[cid] = cached_rec
                    continue
            _cache_evict_best_effort(cache, SURECHEMBL_CACHE_NAMESPACE, f"chem:{cid}")
        missing.append(cid)

    batch_size = 25
    for offset in range(0, len(missing), batch_size):
        chunk = missing[offset : offset + batch_size]
        chunk_set = set(chunk)
        ids_param = ",".join(chunk)
        status, payload, err = _request_json_fail_closed(
            client,
            "GET",
            f"{SURECHEMBL_BASE}/chemical/id",
            params={"ids": ids_param},
            retries=retries,
            base_backoff=base_backoff,
        )
        if status != 200 or not isinstance(payload, list):
            failures.append(
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"chemical/id:{ids_param}",
                    error=err or "malformed_chemical_id_payload",
                )
            )
            continue

        rows_by_id: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for item in payload:
            if not isinstance(item, dict):
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{ids_param}",
                        error="non_dict_entry_in_chemical_id_payload",
                    )
                )
                continue
            raw_id_tok = item["chemical_id"] if "chemical_id" in item else item.get("id")
            pair = _format_surechembl_id(raw_id_tok)
            if pair is None:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{ids_param}",
                        error="missing_id_or_smiles_in_chemical_metadata",
                    )
                )
                continue
            raw_num, schembl_id = pair
            if raw_num not in chunk_set:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error=f"unsolicited_chemical_id:{raw_num}",
                    )
                )
                continue
            rows_by_id.setdefault(raw_num, []).append((schembl_id, item))

        for raw_num in chunk:
            entries = rows_by_id.get(raw_num)
            if not entries:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error="chemical_id_missing_from_metadata_response",
                    )
                )
                continue
            if len(entries) > 1:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error="duplicate_chemical_id_in_metadata_response",
                    )
                )
                continue
            schembl_id, item = entries[0]
            raw_smi = item.get("smiles")
            smi = raw_smi.strip() if isinstance(raw_smi, str) else ""
            if not smi:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error="missing_id_or_smiles_in_chemical_metadata",
                    )
                )
                continue
            ik_vals = [
                v.strip()
                for k in ("inchi_key", "inchikey")
                if isinstance((v := item.get(k)), str) and v.strip()
            ]
            if Chem.MolFromSmiles(smi) is None:
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error="unparseable_candidate_smiles",
                    )
                )
                continue
            if any(not _chemical_inchikey_matches_smiles(smi, ik_v) for ik_v in ik_vals):
                failures.append(
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"chemical/id:{raw_num}",
                        error="chemical_inchikey_smiles_mismatch",
                    )
                )
                continue
            ik = ik_vals[0].upper() if ik_vals else ""
            raw_name = item.get("name")
            rec = {
                "raw_id": raw_num,
                "surechembl_id": schembl_id,
                "smiles": smi,
                "inchikey": ik,
                "name": raw_name.strip() or None if isinstance(raw_name, str) else None,
            }
            resolved[raw_num] = rec
            _cache_set_with_ttl(
                cache,
                SURECHEMBL_CACHE_NAMESPACE,
                f"chem:{raw_num}",
                {"record": rec},
            )

    return resolved, failures


def _extract_title_text(doc: dict[str, Any]) -> str | None:
    for key in ("ttl_en", "title", "ttl_de", "ttl_fr"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val:
            dict_en: str | None = None
            dict_any: str | None = None
            str_vals: list[str] = []
            for entry in val:
                if isinstance(entry, str) and entry.strip():
                    str_vals.append(entry.strip())
                elif isinstance(entry, dict):
                    txt = str(entry.get("text") or "").strip()
                    lang = str(entry.get("language") or "").strip().upper()
                    if txt:
                        if lang == "EN" and dict_en is None:
                            dict_en = txt
                        if dict_any is None:
                            dict_any = txt
            if dict_en:
                return dict_en
            if str_vals:
                return str_vals[0]
            if dict_any:
                return dict_any
    return None


def _extract_abstract_text(doc: dict[str, Any]) -> str | None:
    for key in ("ab_en", "abstract", "abstract_text"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, str) and entry.strip():
                    return entry.strip()
                if isinstance(entry, dict):
                    txt = str(entry.get("text") or "").strip()
                    if txt:
                        return txt
    return None


def _extract_assignee(doc: dict[str, Any]) -> str | None:
    for key in ("applicant_or_assignee", "assignee", "applicant", "pa", "assignees", "applicants"):
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list):
            cleaned = [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
            if cleaned:
                # Prefer clean corporate names over duplicates when multiple variants appear in Solr `pa`.
                return min(cleaned, key=lambda s: (not ("," in s or "." in s), -len(s), s))
    return None


def _extract_priority_date(doc: dict[str, Any]) -> str | None:
    for key in ("priority_date", "prd", "earliest_priority_date"):
        parsed = _parse_iso_date(doc.get(key))
        if parsed:
            return parsed
    claims_raw = doc.get("priority_claims")
    entries: list[Any] = (
        [claims_raw]
        if isinstance(claims_raw, str)
        else (claims_raw if isinstance(claims_raw, list) else [])
    )
    if entries:
        dates: list[str] = []
        for entry in entries:
            if isinstance(entry, str):
                for m in _XML_DATE_TAG_RE.finditer(entry):
                    iso = _parse_iso_date(m.group(1))
                    if iso:
                        dates.append(iso)
                direct = _parse_iso_date(entry)
                if direct:
                    dates.append(direct)
        if dates:
            return min(dates)
    return None


_CLAIM_SECTION_RE = re.compile(r"(?<![a-z])claims?(?![a-z])")
_EXAMPLE_SECTION_RE = re.compile(r"(?<![a-z])examples?(?![a-z])")
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|without|except|outside|exclud\w*)\b"
)
_EXCLUSION_PREP_RE = re.compile(r"\b(?:without|except|outside|exclud\w*)\b")
_NOUN_NEGATION_RE = re.compile(r"\b(?:non|comparative|reference|prior)\b")
_PROPHETIC_EXAMPLE_MODIFIER_RE = re.compile(
    r"\b(?:prophetic|hypothetical|theoretical|conceptual|predicted|paper|"
    r"constructive|prospective|unworked|simulated|virtual|in\s+silico)\b"
)
_NON_CE_SECTION_NOUN_RE = re.compile(
    r"\b(?:background|description|abstract|summary|disclosure|title|"
    r"specification|disclaimer|body|text|introduction|prior\s+art)\b"
)
_DISJUNCTION_RE = re.compile(r"\band\s*/\s*or\b|\bor\b")
_CONJUNCTION_RE = re.compile(r"\band\b|&|\+")
_SLASH_DISJ_RE = re.compile(r"(?<=[a-z0-9)])\s*(?:/\s*)+(?=[a-z0-9(])")
_BUT_RE = re.compile(r"\bbut\b")
_SEMI_NL_RE = re.compile(r"[;\n]+")
_PIPE_RE = re.compile(r"\|+")
_COMMA_RE = re.compile(r",+")
_HORIZ_WS_RE = re.compile(r"[ \t\f\v]+")
_DASH_CLASS_STR = r"\-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_SPACED_DASH_RE = re.compile(rf"(?<!\s)\s+[{_DASH_CLASS_STR}]+\s+")
_HYPHEN_UNDERSCORE_RE = re.compile(rf"[{_DASH_CLASS_STR}_]+")
_PAREN_TOKEN_RE = re.compile(r"[()]|[^()]+")
_PAREN_PREFIX_QUAL_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|without|except|outside|exclud\w*)"
    r"(?:\s+(?!and\b|or\b|but\b|claims?\b|examples?\b)[a-z0-9]+){0,3}"
    r"|\b(?:prophetic|hypothetical|theoretical|conceptual|predicted|paper|"
    r"constructive|prospective|unworked|simulated|virtual|in\s+silico|"
    r"non|comparative|reference|prior)"
    r"(?:\s+(?!and\b|or\b|but\b|claims?\b|examples?\b)[a-z0-9]+){0,2})\s*$"
)
_PAREN_CONJ_DISJ_START_RE = re.compile(r"^(?:(?:and\s*/\s*or|or)\b|[|/])")
_PREFIX_QUAL_SEP_RE = re.compile(r"[,;:\n|/&+]+|\b(?:and|or|but)\b")
_LEADING_DISJ_RE = re.compile(r"^(?:and\s*/\s*or|or)\b\s*")
_TRAILING_DISJ_RE = re.compile(r"(?:\band\s*/\s*or\b|\bor\b)\s*$")
_LEADING_CONJ_RE = re.compile(r"^(?:(?:\band\b(?!\s*/\s*or\b)|&|\+)\s*)+")
_TAIL_CLAUSE_SEP_RE = re.compile(r"[;,\n]+|\b(?:and|but)\b|&|\+")
_CLAUSE_SPLIT_RE = re.compile(r"[;,\n:|/&+]+|\b(?:and|or|but)\b")
_NEXT_CLAUSE_BOUNDARY_RE = re.compile(
    r"\band\b|&|\+|\b(?:not|no|never|neither|nor|without|except|outside|exclud\w*)\b"
)
_BARE_ENUM_RE = re.compile(
    r"^[0-9]+[a-z]?(?:\s+(?:(?:and\s*/\s*or|or)\s+)?[0-9]+[a-z]?)*$"
)
_MAX_SECTION_DEPTH = 12


def _ends_with_conj(text: str, end: int | None = None) -> bool:
    """Return True if `text[:end]` ends with a conjunctive token (`and`, `&`, `+`) in O(1)."""
    i = len(text) if end is None else end
    while i > 0 and text[i - 1].isspace():
        i -= 1
    if i <= 0:
        return False
    ch = text[i - 1]
    if ch == "&" or ch == "+":
        return True
    if i >= 3 and text[i - 3 : i] == "and":
        return i == 3 or not (text[i - 4].isalnum() or text[i - 4] == "_")
    return False


def _strip_trailing_conj(text: str) -> str:
    """Strip trailing conjunctive tokens (`and`, `&`, `+`) without regex backtracking."""
    i = len(text)
    while True:
        while i > 0 and text[i - 1].isspace():
            i -= 1
        if i <= 0:
            return ""
        ch = text[i - 1]
        if ch == "&" or ch == "+":
            i -= 1
            continue
        if (
            i >= 3
            and text[i - 3 : i] == "and"
            and (i == 3 or not (text[i - 4].isalnum() or text[i - 4] == "_"))
        ):
            i -= 3
            continue
        return text[:i]


def _strip_leading_connectives(text: str) -> str:
    """Strip leading conjunctive/contrastive tokens (`and`, `&`, `+`, `but`) in O(N)."""
    s = text.lstrip()
    while s:
        if s[0] in ("&", "+"):
            s = s[1:].lstrip()
            continue
        if s.startswith("and") and (len(s) == 3 or not (s[3].isalnum() or s[3] == "_")):
            rest = s[3:].lstrip()
            if rest.startswith("/"):
                after_slash = rest[1:].lstrip()
                if after_slash.startswith("or") and (
                    len(after_slash) == 2
                    or not (after_slash[2].isalnum() or after_slash[2] == "_")
                ):
                    break
            s = rest
            continue
        if s.startswith("but") and (len(s) == 3 or not (s[3].isalnum() or s[3] == "_")):
            s = s[3:].lstrip()
            continue
        break
    return s


def _normalize_section_text(doc: dict[str, Any]) -> str:
    for key in ("section", "sections", "field"):
        sec = doc.get(key)
        if isinstance(sec, str) and sec.strip():
            return sec.strip().lower()
        if isinstance(sec, list):
            parts = [x.strip().lower() for x in sec if isinstance(x, str) and x.strip()]
            if parts:
                return "; ".join(parts)
    return ""


def _paren_depths(text: str) -> list[int]:
    depths: list[int] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depths.append(depth)
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            depths.append(depth)
        else:
            depths.append(depth)
    return depths


def _strip_unmatched_parens(text: str) -> str:
    """Replace only unmatched '(' or ')' with spaces, preserving all balanced groups."""
    if "(" not in text and ")" not in text:
        return text
    stack: list[int] = []
    unmatched: set[int] = set()
    for idx, ch in enumerate(text):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                unmatched.add(idx)
    unmatched.update(stack)
    if not unmatched:
        return text
    return "".join(" " if idx in unmatched else ch for idx, ch in enumerate(text))


def _split_top_level_regex(text: str, pattern: re.Pattern[str]) -> list[str]:
    if pattern.search(text) is None:
        s = text.strip()
        return [s] if s else []
    if "(" not in text and ")" not in text:
        return [seg for seg in (s.strip() for s in pattern.split(text)) if seg]
    depths = _paren_depths(text)
    parts: list[str] = []
    last = 0
    for m in pattern.finditer(text):
        if m.start() < m.end() and all(depths[i] == 0 for i in range(m.start(), m.end())):
            seg = text[last : m.start()].strip()
            if seg:
                parts.append(seg)
            last = m.end()
    tail = text[last:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_first_top_level_regex(text: str, pattern: re.Pattern[str]) -> tuple[str, str] | None:
    if pattern.search(text) is None:
        return None
    if "(" not in text and ")" not in text:
        m = pattern.search(text)
        if m is None:
            return None
        return text[: m.start()].strip(), text[m.end() :].strip()
    depths = _paren_depths(text)
    for m in pattern.finditer(text):
        if m.start() < m.end() and all(depths[i] == 0 for i in range(m.start(), m.end())):
            return text[: m.start()].strip(), text[m.end() :].strip()
    return None


def _split_top_level_char(text: str, target: str) -> list[str]:
    if target not in text:
        return [text]
    parts: list[str] = []
    depth = 0
    last = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == target and depth == 0:
            parts.append(text[last:idx].strip())
            last = idx + 1
    parts.append(text[last:].strip())
    return parts


def _strip_outer_balanced_parens(text: str) -> str:
    s = text.strip()
    if len(s) < 2 or s[0] != "(" or s[-1] != ")":
        return s
    match_close: dict[int, int] = {}
    stack: list[int] = []
    next_open = s.find("(")
    next_close = s.find(")")
    while next_open != -1 or next_close != -1:
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            stack.append(next_open)
            next_open = s.find("(", next_open + 1)
        else:
            if stack:
                match_close[stack.pop()] = next_close
            next_close = s.find(")", next_close + 1)
    lo = 0
    hi = len(s) - 1
    while lo < hi:
        while lo <= hi and s[lo].isspace():
            lo += 1
        while hi >= lo and s[hi].isspace():
            hi -= 1
        if lo < hi and s[lo] == "(" and match_close.get(lo) == hi:
            lo += 1
            hi -= 1
        else:
            break
    return s[lo : hi + 1].strip()


def _collect_piece_tail(pieces: list[str], limit: int = 80) -> str:
    chunks: list[str] = []
    total = 0
    for idx in range(len(pieces) - 1, -1, -1):
        seg = pieces[idx]
        if not seg:
            continue
        if seg == "(" or seg == ")":
            break
        chunks.append(seg)
        total += len(seg)
        if total >= limit:
            break
    if not chunks:
        return ""
    if len(chunks) == 1:
        seg = chunks[0]
        return seg[-limit:] if len(seg) > limit else seg
    chunks.reverse()
    joined = "".join(chunks)
    return joined[-limit:] if len(joined) > limit else joined


def _append_head_preview(
    head_parts: list[str], head_len: int, snippet: str, limit: int = 32
) -> int:
    if head_len >= limit or not snippet:
        return head_len
    s = snippet.lstrip() if head_len == 0 else snippet
    if not s:
        return head_len
    take = s[: limit - head_len]
    head_parts.append(take)
    return head_len + len(take)


def _unwrap_qualifier_parens(text: str) -> str:
    """Unwrap negated, modifier-prefixed, disjunctive, and non-CE balanced parens in O(N)."""
    if "(" not in text or ")" not in text:
        return text
    pieces: list[str] = []
    # Stack frame layout: [open_idx, has_prefix_qual, has_ce, head_parts, head_len]
    stack: list[list[Any]] = []
    # Indices in `pieces` matching `_PREFIX_QUAL_SEP_RE` inside open parens (amortized O(N)).
    sep_indices: list[int] = []
    for m in _PAREN_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok == "(":
            if stack and stack[-1][1]:
                has_prefix_qual = True
            else:
                tail = _collect_piece_tail(pieces)
                has_prefix_qual = bool(tail and _PAREN_PREFIX_QUAL_RE.search(tail))
            open_idx = len(pieces)
            pieces.append("(")
            stack.append([open_idx, has_prefix_qual, False, [], 0])
        elif tok == ")":
            if not stack:
                pieces.append(")")
                continue
            open_idx, has_prefix_qual, has_ce, head_parts, _head_len = stack.pop()
            head_str = "".join(head_parts)
            starts_with_disj = bool(_PAREN_CONJ_DISJ_START_RE.match(head_str))
            if has_prefix_qual or starts_with_disj or not has_ce:
                pieces[open_idx] = " "
                if (has_prefix_qual and not (stack and stack[-1][1])) or (
                    not has_ce and not has_prefix_qual and not starts_with_disj
                ):
                    while sep_indices and sep_indices[-1] > open_idx:
                        j = sep_indices.pop()
                        pieces[j] = _PREFIX_QUAL_SEP_RE.sub(" ", pieces[j])
                pieces.append(" ")
                if stack:
                    parent = stack[-1]
                    parent[2] = parent[2] or has_ce
                    parent[4] = _append_head_preview(parent[3], parent[4], head_str)
            else:
                pieces.append(")")
                if stack:
                    parent = stack[-1]
                    parent[2] = True
                    parent[4] = _append_head_preview(parent[3], parent[4], f"({head_str})")
        else:
            piece_idx = len(pieces)
            pieces.append(tok)
            if stack:
                top = stack[-1]
                if not top[2] and (
                    ("claim" in tok and _CLAIM_SECTION_RE.search(tok))
                    or ("example" in tok and _EXAMPLE_SECTION_RE.search(tok))
                ):
                    top[2] = True
                if _PREFIX_QUAL_SEP_RE.search(tok):
                    sep_indices.append(piece_idx)
                top[4] = _append_head_preview(top[3], top[4], tok)
    return "".join(pieces)


def _extract_top_level_parens(text: str) -> tuple[str, list[str]]:
    host_parts: list[str] = []
    inners: list[str] = []
    depth = 0
    inner_start = -1
    host_start = 0
    next_open = text.find("(")
    next_close = text.find(")")
    while next_open != -1 or next_close != -1:
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            pos = next_open
            next_open = text.find("(", pos + 1)
            if depth == 0:
                if pos > host_start:
                    host_parts.append(text[host_start:pos])
                inner_start = pos + 1
            depth += 1
        else:
            pos = next_close
            next_close = text.find(")", pos + 1)
            if depth > 0:
                depth -= 1
                if depth == 0:
                    inner_s = text[inner_start:pos].strip()
                    if inner_s:
                        inners.append(inner_s)
                    host_start = pos + 1
            else:
                if pos > host_start:
                    host_parts.append(text[host_start:pos])
                host_start = pos + 1
    if depth == 0:
        if host_start < len(text):
            host_parts.append(text[host_start:])
    elif inner_start >= 0:
        host_parts.append(text[inner_start:])
    return " ".join(" ".join(host_parts).split()), inners


def _is_pure_modifier_clause(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if _LEADING_DISJ_RE.match(t):
        return False
    if _CLAIM_SECTION_RE.search(t) or _EXAMPLE_SECTION_RE.search(t):
        return False
    if _NON_CE_SECTION_NOUN_RE.search(t):
        return False
    return bool(
        _PROPHETIC_EXAMPLE_MODIFIER_RE.search(t)
        or _NOUN_NEGATION_RE.search(t)
        or _CLAUSE_NEGATION_RE.search(t)
    )


def _has_untargeted_modifier_clause(text: str) -> bool:
    """Return True if a sub-clause carries a modifier/negation not targeting a non-negated CE subject."""
    if not text:
        return False
    flat = re.sub(r"[()]+", " ", text)
    has_active_ce_subject = False
    for chunk in _CLAUSE_SPLIT_RE.split(flat):
        c = chunk.strip()
        if not c:
            continue
        pos = 0
        subclauses: list[str] = []
        for nm in _CLAUSE_NEGATION_RE.finditer(c):
            if nm.start() > pos:
                seg = c[pos : nm.start()].strip()
                if seg:
                    subclauses.append(seg)
                pos = nm.start()
        tail = c[pos:].strip()
        if tail:
            subclauses.append(tail)
        for seg in subclauses:
            ce_ends = [
                *(m.end() for m in _CLAIM_SECTION_RE.finditer(seg)),
                *(m.end() for m in _EXAMPLE_SECTION_RE.finditer(seg)),
            ]
            if ce_ends:
                if _CLAUSE_NEGATION_RE.match(seg):
                    has_active_ce_subject = False
                    after_ce = seg[max(ce_ends) :]
                    if (
                        _PROPHETIC_EXAMPLE_MODIFIER_RE.search(after_ce)
                        or _NOUN_NEGATION_RE.search(after_ce)
                        or _CLAUSE_NEGATION_RE.search(after_ce)
                    ):
                        return True
                else:
                    has_active_ce_subject = True
                continue
            if (
                _PROPHETIC_EXAMPLE_MODIFIER_RE.search(seg)
                or _NOUN_NEGATION_RE.search(seg)
                or _CLAUSE_NEGATION_RE.search(seg)
            ) and not has_active_ce_subject:
                return True
    return False


def _group_colon_comma_continuations(items: Sequence[str]) -> list[str]:
    """Keep comma-separated subtitle continuations attached to their preceding colon section."""
    grouped: list[list[str]] = []
    active_colon = False
    for item in items:
        s = item.strip()
        if not s:
            continue
        has_colon = len(_split_top_level_char(s, ":")) > 1
        if active_colon and not has_colon:
            s_clean = _strip_outer_balanced_parens(s)
            has_section_or_neg = bool(
                _CLAIM_SECTION_RE.search(s)
                or _EXAMPLE_SECTION_RE.search(s)
                or _NON_CE_SECTION_NOUN_RE.search(s)
                or _CLAUSE_NEGATION_RE.match(s_clean)
            )
            if not has_section_or_neg:
                if _LEADING_DISJ_RE.match(s_clean):
                    rem = _LEADING_DISJ_RE.sub("", s_clean).strip()
                    if (
                        rem
                        and not _TRAILING_DISJ_RE.search(rem)
                        and not _PROPHETIC_EXAMPLE_MODIFIER_RE.search(rem)
                        and not _NOUN_NEGATION_RE.search(rem)
                        and not _CLAUSE_NEGATION_RE.search(rem)
                    ):
                        grouped[-1].append(s)
                        continue
                elif not _PROPHETIC_EXAMPLE_MODIFIER_RE.search(
                    s_clean
                ) and not _NOUN_NEGATION_RE.search(s_clean):
                    grouped[-1].append(s)
                    continue
        grouped.append([s])
        active_colon = has_colon
    return [" ".join(group) for group in grouped]


def _merge_modifier_items(
    items: Sequence[str],
    *,
    preserve_comma_sep: bool = False,
) -> list[str]:
    merged_groups: list[list[str]] = []
    group_has_comma: list[bool] = []
    pending_prefix: list[str] = []
    last_non_neg_idx = -1
    for item in items:
        stripped = item.strip()
        if not stripped:
            continue
        if _is_pure_modifier_clause(stripped):
            if last_non_neg_idx >= 0:
                if preserve_comma_sep and group_has_comma[last_non_neg_idx]:
                    merged_groups[last_non_neg_idx].append(f", {stripped}")
                else:
                    merged_groups[last_non_neg_idx].append(stripped)
            else:
                pending_prefix.append(stripped)
        elif _BARE_ENUM_RE.fullmatch(stripped):
            if merged_groups:
                merged_groups[-1].append(stripped)
            elif pending_prefix:
                pending_prefix.append(stripped)
            else:
                merged_groups.append([stripped])
                group_has_comma.append("," in stripped)
                last_non_neg_idx = len(merged_groups) - 1
        else:
            if pending_prefix:
                pending_prefix.append(stripped)
                group = pending_prefix
                pending_prefix = []
            else:
                group = [stripped]
            merged_groups.append(group)
            group_has_comma.append(any("," in tok for tok in group))
            stripped_core = _strip_leading_connectives(_strip_outer_balanced_parens(stripped))
            if stripped_core and not _CLAUSE_NEGATION_RE.match(stripped_core):
                last_non_neg_idx = len(merged_groups) - 1
    if pending_prefix:
        merged_groups.append(pending_prefix)
    return [" ".join(group) for group in merged_groups]


def _eval_leaf_section_clause(leaf: str) -> tuple[bool, bool]:
    """Evaluate a single conjunctive leaf clause for affirmative `(has_claim, has_example)`."""
    text = leaf.strip()
    if not text:
        return False, False
    if (
        _CLAUSE_NEGATION_RE.search(text)
        or _NOUN_NEGATION_RE.search(text)
        or _NON_CE_SECTION_NOUN_RE.search(text)
        or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(text)
    ):
        return False, False
    return bool(_CLAIM_SECTION_RE.search(text)), bool(_EXAMPLE_SECTION_RE.search(text))


def _combine_conjunctive_parts(
    results: Sequence[tuple[bool, bool, bool, bool, bool]],
) -> tuple[bool, bool, bool, bool, bool]:
    hc = False
    he = False
    ha = False
    vc = False
    ve = False
    for c, e, a, nvc, nve in results:
        hc = hc or c
        he = he or e
        ha = ha or a
        vc = vc or nvc
        ve = ve or nve
    return hc and not vc, he and not ve, ha and not (vc or ve), vc, ve


def _combine_disjunction(
    branches: Sequence[tuple[bool, bool, bool, bool, bool]],
) -> tuple[bool, bool, bool, bool, bool]:
    if not branches:
        return False, False, False, False, False
    all_c = all(c for c, _, _, _, _ in branches)
    all_e = all(e for _, e, _, _, _ in branches)
    if all_c or all_e:
        return all_c, all_e, False, False, False
    if all(c or e or a for c, e, a, _, _ in branches):
        return False, False, True, False, False
    return False, False, False, False, False


def _tail_has_top_level_negation(branch: str) -> bool:
    """Return True if `branch`'s trailing top-level clause carries an active negation/exclusion."""
    if not _CLAUSE_NEGATION_RE.search(branch):
        return False
    top_text = (
        _extract_top_level_parens(branch)[0]
        if ("(" in branch and ")" in branch)
        else branch
    )
    if not top_text or not _CLAUSE_NEGATION_RE.search(top_text):
        return False
    tail_parts = [seg.strip() for seg in _TAIL_CLAUSE_SEP_RE.split(top_text) if seg.strip()]
    last_part = tail_parts[-1] if tail_parts else ""
    return bool(last_part and _CLAUSE_NEGATION_RE.search(last_part))


def _eval_disjunction_branches(
    branches: Sequence[str],
    *,
    _depth: int,
) -> tuple[bool, bool, bool, bool, bool]:
    branch_results: list[tuple[bool, bool, bool, bool, bool]] = []
    neg_active = False
    for branch in branches:
        if neg_active:
            branch_results.append(
                (
                    False,
                    False,
                    False,
                    bool(_CLAIM_SECTION_RE.search(branch)),
                    bool(_EXAMPLE_SECTION_RE.search(branch)),
                )
            )
        else:
            branch_results.append(_eval_section_expr(branch, _depth=_depth + 1))
            if _tail_has_top_level_negation(branch):
                neg_active = True
    hc, he, ha, vc, ve = _combine_disjunction(branch_results)
    if neg_active and not (hc or he or ha):
        return (
            False,
            False,
            False,
            any(r[3] for r in branch_results),
            any(r[4] for r in branch_results),
        )
    return hc, he, ha, vc, ve


def _eval_leading_disjunction_items(
    items: Sequence[str],
    *,
    _depth: int,
) -> tuple[bool, bool, bool, bool, bool] | None:
    if len(items) < 2:
        return None
    clean_items = [_strip_outer_balanced_parens(item) for item in items]
    if not any(_LEADING_DISJ_RE.match(c) for c in clean_items):
        return None
    if _LEADING_DISJ_RE.match(clean_items[0]):
        return False, False, False, False, False
    stripped = [_LEADING_DISJ_RE.sub("", c).strip() for c in clean_items]
    if not stripped[-1]:
        return False, False, False, False, False
    branches = [b for b in stripped if b]
    if len(branches) < 2:
        return False, False, False, False, False
    return _eval_disjunction_branches(branches, _depth=_depth)


def _eval_section_but_parts(
    merged_but: Sequence[str],
    *,
    _depth: int,
) -> tuple[bool, bool, bool, bool, bool]:
    """Evaluate `but`-separated section clauses preserving targeted/untargeted modifiers."""
    but_results: list[tuple[bool, bool, bool, bool, bool]] = []
    local_veto_all = False
    for idx, part in enumerate(merged_but):
        res = _eval_section_expr(part, _depth=_depth + 1)
        if idx > 0 and not (res[0] or res[1] or res[2]):
            pc, pe, pa, pvc, pve = res
            if _CLAUSE_NEGATION_RE.search(part) or _NOUN_NEGATION_RE.search(part) or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(part):
                part_has_c, part_has_e = bool(_CLAIM_SECTION_RE.search(part)), bool(_EXAMPLE_SECTION_RE.search(part))
                if part_has_c or part_has_e:
                    pvc, pve = pvc or part_has_c, pve or part_has_e
                    if _has_untargeted_modifier_clause(part):
                        local_veto_all = True
                else:
                    local_veto_all = True
            res = (pc, pe, pa, pvc, pve)
        but_results.append(res)
    hc, he, ha, vc, ve = _combine_conjunctive_parts(but_results)
    return (False, False, False, vc, ve) if local_veto_all else (hc, he, ha, vc, ve)


def _eval_section_colon_parts(
    non_empty_colons: Sequence[str],
    *,
    _depth: int,
) -> tuple[bool, bool, bool, bool, bool]:
    """Evaluate colon-delimited patent section segments."""
    colon_disj = _eval_leading_disjunction_items(non_empty_colons, _depth=_depth)
    if colon_disj is not None:
        return colon_disj
    acc_c = acc_e = acc_a = acc_vc = acc_ve = local_veto_all = False
    for seg_idx, seg in enumerate(non_empty_colons):
        if seg_idx > 0:
            conj_split = _split_first_top_level_regex(seg, _CONJUNCTION_RE)
            if conj_split is not None:
                head_seg, tail_seg = conj_split
                head_has_ce = bool(_CLAIM_SECTION_RE.search(head_seg) or _EXAMPLE_SECTION_RE.search(head_seg))
                head_has_mod = bool(_CLAUSE_NEGATION_RE.search(head_seg) or _NOUN_NEGATION_RE.search(head_seg) or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(head_seg))
                if head_seg and tail_seg and not head_has_ce and head_has_mod:
                    acc_c = acc_e = acc_a = False
                    seg = tail_seg
        sc, se, sa, svc, sve = _eval_section_expr(seg, _depth=_depth + 1)
        if seg_idx > 0 and sa and not (sc or se):
            acc_c = acc_e = False
            acc_a = True
        elif not (sc or se or sa):
            if _CLAUSE_NEGATION_RE.search(seg) or _NOUN_NEGATION_RE.search(seg) or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(seg):
                seg_has_c, seg_has_e = bool(_CLAIM_SECTION_RE.search(seg)), bool(_EXAMPLE_SECTION_RE.search(seg))
                if seg_has_c or seg_has_e:
                    svc, sve = svc or seg_has_c, sve or seg_has_e
                    if _has_untargeted_modifier_clause(seg):
                        local_veto_all = True
                else:
                    local_veto_all = True
            elif seg_idx > 0:
                seg_inner = _strip_outer_balanced_parens(seg)
                if (
                    len(_split_top_level_regex(seg_inner, _DISJUNCTION_RE)) >= 2
                    or len(_split_top_level_regex(seg_inner, _SLASH_DISJ_RE)) >= 2
                    or len(_split_top_level_regex(seg_inner, _PIPE_RE)) >= 2
                ) and (_CLAIM_SECTION_RE.search(seg_inner) or _EXAMPLE_SECTION_RE.search(seg_inner) or _NON_CE_SECTION_NOUN_RE.search(seg_inner)):
                    local_veto_all = True
        acc_c, acc_e, acc_a = acc_c or sc, acc_e or se, acc_a or sa
        acc_vc, acc_ve = acc_vc or svc, acc_ve or sve
    if local_veto_all:
        return False, False, False, acc_vc, acc_ve
    return acc_c and not acc_vc, acc_e and not acc_ve, acc_a and not (acc_vc or acc_ve), acc_vc, acc_ve


def _eval_section_atomic_clause(
    p: str,
    *,
    _depth: int,
) -> tuple[bool, bool, bool, bool, bool]:
    """Evaluate parenthesized, exclusion-preposition, trailing-negation, and leaf clauses."""
    if "(" in p and ")" in p:
        conj_parts = _split_top_level_regex(p, _CONJUNCTION_RE)
        if len(conj_parts) >= 2:
            merged_conj = _merge_modifier_items(conj_parts)
            if len(merged_conj) >= 2:
                return _combine_conjunctive_parts([_eval_section_expr(part, _depth=_depth + 1) for part in merged_conj])
        host, inners = _extract_top_level_parens(p)
        if inners:
            hc, he, ha, hvc, hve = _eval_section_expr(host, _depth=_depth + 1) if host else (False, False, False, False, False)
            local_veto_all = bool(
                host and not (hc or he or ha) and (
                    _PROPHETIC_EXAMPLE_MODIFIER_RE.search(host)
                    or _NOUN_NEGATION_RE.search(host)
                    or (_CLAUSE_NEGATION_RE.search(host) and (not (hvc or hve) or _has_untargeted_modifier_clause(host)))
                )
            )
            for inner in inners:
                ic, ie, ia, ivc, ive = _eval_section_expr(inner, _depth=_depth + 1)
                if ic or ie or ia:
                    hc, he, ha, hvc, hve = hc or ic, he or ie, ha or ia, hvc or ivc, hve or ive
                else:
                    hvc = hvc or ivc or bool(_CLAIM_SECTION_RE.search(inner))
                    hve = hve or ive or bool(_EXAMPLE_SECTION_RE.search(inner))
                    if _has_untargeted_modifier_clause(inner):
                        local_veto_all = True
            if local_veto_all:
                return False, False, False, hvc, hve
            return hc and not hvc, he and not hve, ha and not (hvc or hve), hvc, hve

    p_clean = re.sub(r"[()]+", " ", p).strip()
    if not p_clean:
        return False, False, False, False, False
    if p_clean != p:
        return _eval_section_expr(p_clean, _depth=_depth + 1)

    p_len = len(p_clean)
    for excl_m in _EXCLUSION_PREP_RE.finditer(p_clean):
        next_b = _NEXT_CLAUSE_BOUNDARY_RE.search(p_clean, excl_m.end())
        clause_end = next_b.start() if next_b is not None else p_len
        if _CLAIM_SECTION_RE.search(p_clean, excl_m.start(), clause_end) or _EXAMPLE_SECTION_RE.search(p_clean, excl_m.start(), clause_end):
            before_excl = _strip_trailing_conj(p_clean[: excl_m.start()]).strip()
            from_excl = p_clean[excl_m.start() :].strip()
            neg_has_c, neg_has_e = bool(_CLAIM_SECTION_RE.search(from_excl)), bool(_EXAMPLE_SECTION_RE.search(from_excl))
            if not before_excl:
                return False, False, False, neg_has_c, neg_has_e
            pc, pe, pa, pvc, pve = _eval_section_expr(before_excl, _depth=_depth + 1)
            vc, ve = pvc or neg_has_c, pve or neg_has_e
            if _has_untargeted_modifier_clause(from_excl):
                return False, False, False, vc, ve
            return pc and not vc, pe and not ve, pa and not (vc or ve), vc, ve

    for neg_m in _CLAUSE_NEGATION_RE.finditer(p_clean):
        next_b = _NEXT_CLAUSE_BOUNDARY_RE.search(p_clean, neg_m.end())
        clause_end = next_b.start() if next_b is not None else p_len
        first_has_ce = bool(_CLAIM_SECTION_RE.search(p_clean, neg_m.start(), clause_end) or _EXAMPLE_SECTION_RE.search(p_clean, neg_m.start(), clause_end))
        if not first_has_ce and (next_b is not None or not _ends_with_conj(p_clean, neg_m.start())):
            continue
        prefix = _strip_trailing_conj(p_clean[: neg_m.start()]).strip()
        from_neg = p_clean[neg_m.start() :].strip()
        neg_has_c, neg_has_e = bool(_CLAIM_SECTION_RE.search(from_neg)), bool(_EXAMPLE_SECTION_RE.search(from_neg))
        if not prefix:
            return False, False, False, neg_has_c, neg_has_e
        if not neg_has_c and not neg_has_e:
            return False, False, False, False, False
        pc, pe, pa, pvc, pve = _eval_section_expr(prefix, _depth=_depth + 1)
        vc, ve = pvc or neg_has_c, pve or neg_has_e
        if _has_untargeted_modifier_clause(from_neg):
            return False, False, False, vc, ve
        return pc and not vc, pe and not ve, pa and not (vc or ve), vc, ve

    has_c = has_e = False
    for leaf in _merge_modifier_items(_CONJUNCTION_RE.split(p_clean)):
        lc, le = _eval_leaf_section_clause(leaf)
        has_c, has_e = has_c or lc, has_e or le
    return has_c, has_e, False, False, False


def _eval_section_expr(
    expr: str,
    *,
    _depth: int = 0,
) -> tuple[bool, bool, bool, bool, bool]:
    """Recursively evaluate section syntax into `(has_c, has_e, has_amb, veto_c, veto_e)`."""
    p = _strip_outer_balanced_parens(expr)
    if not p:
        return False, False, False, False, False
    if is_negated_patent_section(p):
        return False, False, False, bool(_CLAIM_SECTION_RE.search(p)), bool(_EXAMPLE_SECTION_RE.search(p))
    if _depth >= _MAX_SECTION_DEPTH:
        has_neg_or_mod = bool(
            _CLAUSE_NEGATION_RE.search(p) or _NOUN_NEGATION_RE.search(p) or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(p) or _NON_CE_SECTION_NOUN_RE.search(p)
        )
        has_disj = bool(_DISJUNCTION_RE.search(p) or _PIPE_RE.search(p) or _SLASH_DISJ_RE.search(p))
        if has_neg_or_mod or has_disj:
            return False, False, False, has_neg_or_mod and bool(_CLAIM_SECTION_RE.search(p)), has_neg_or_mod and bool(_EXAMPLE_SECTION_RE.search(p))
        return bool(_CLAIM_SECTION_RE.search(p)), bool(_EXAMPLE_SECTION_RE.search(p)), False, False, False

    semi_parts = _split_top_level_regex(p, _SEMI_NL_RE)
    if len(semi_parts) > 1 or (len(semi_parts) == 1 and semi_parts[0] != p):
        merged_semi = _merge_modifier_items(semi_parts, preserve_comma_sep=True)
        if not merged_semi:
            return False, False, False, False, False
        if len(merged_semi) == 1:
            return _eval_section_expr(merged_semi[0], _depth=_depth + 1)
        semi_disj = _eval_leading_disjunction_items(merged_semi, _depth=_depth)
        return semi_disj if semi_disj is not None else _combine_conjunctive_parts([_eval_section_expr(part, _depth=_depth + 1) for part in merged_semi])

    but_parts = _split_top_level_regex(p, _BUT_RE)
    if len(but_parts) > 1 or (len(but_parts) == 1 and but_parts[0] != p):
        merged_but = _merge_modifier_items(but_parts, preserve_comma_sep=True) if but_parts else []
        if not merged_but:
            return False, False, False, False, False
        return _eval_section_expr(merged_but[0], _depth=_depth + 1) if len(merged_but) == 1 else _eval_section_but_parts(merged_but, _depth=_depth)

    pipe_parts = _split_top_level_regex(p, _PIPE_RE)
    if len(pipe_parts) > 1 or (len(pipe_parts) == 1 and pipe_parts[0] != p):
        if p.startswith("|") or p.endswith("|") or len(pipe_parts) < 2:
            return False, False, False, False, False
        return _eval_disjunction_branches(pipe_parts, _depth=_depth)

    if _LEADING_CONJ_RE.match(p):
        p_stripped = _LEADING_CONJ_RE.sub("", p).strip()
        return _eval_section_expr(p_stripped, _depth=_depth + 1) if p_stripped else (False, False, False, False, False)
    if _CLAUSE_NEGATION_RE.match(p):
        return False, False, False, bool(_CLAIM_SECTION_RE.search(p)), bool(_EXAMPLE_SECTION_RE.search(p))

    comma_parts = _split_top_level_regex(p, _COMMA_RE)
    if len(comma_parts) > 1 or (len(comma_parts) == 1 and comma_parts[0] != p):
        comma_items = _merge_modifier_items(_group_colon_comma_continuations(comma_parts))
        if not comma_items:
            return False, False, False, False, False
        if len(comma_items) == 1:
            return _eval_section_expr(comma_items[0], _depth=_depth + 1)
        comma_disj = _eval_leading_disjunction_items(comma_items, _depth=_depth)
        if comma_disj is not None:
            return comma_disj
        last_clean = _strip_outer_balanced_parens(comma_items[-1])
        if not _CLAUSE_NEGATION_RE.match(last_clean) and len(_split_top_level_char(last_clean, ":")) == 1:
            last_disj = _split_top_level_regex(last_clean, _DISJUNCTION_RE)
            if len(last_disj) >= 2:
                return _eval_disjunction_branches([*comma_items[:-1], *last_disj], _depth=_depth)
        return _combine_conjunctive_parts([_eval_section_expr(item, _depth=_depth + 1) for item in comma_items])

    colon_parts = _split_top_level_char(p, ":")
    if len(colon_parts) > 1:
        non_empty_colons = [seg for seg in colon_parts if seg]
        if not non_empty_colons:
            return False, False, False, False, False
        return _eval_section_expr(non_empty_colons[0], _depth=_depth + 1) if len(non_empty_colons) == 1 else _eval_section_colon_parts(non_empty_colons, _depth=_depth)

    if _LEADING_DISJ_RE.match(p) or _TRAILING_DISJ_RE.search(p):
        return False, False, False, False, False
    disj_parts = _split_top_level_regex(p, _DISJUNCTION_RE)
    if len(disj_parts) >= 2:
        return _eval_disjunction_branches(disj_parts, _depth=_depth)

    slash_branches = _split_top_level_regex(p, _SLASH_DISJ_RE)
    if len(slash_branches) >= 2:
        bh_c = [bool(_CLAIM_SECTION_RE.search(b)) for b in slash_branches]
        bh_e = [bool(_EXAMPLE_SECTION_RE.search(b)) for b in slash_branches]
        bh_o = [bool(_NON_CE_SECTION_NOUN_RE.search(b) or _PROPHETIC_EXAMPLE_MODIFIER_RE.search(b) or _NOUN_NEGATION_RE.search(b) or _CLAUSE_NEGATION_RE.search(b)) for b in slash_branches]
        if (any(bh_c) and any(bh_e)) or ((any(bh_c) or any(bh_e)) and any(bh_o)):
            return _eval_disjunction_branches(slash_branches, _depth=_depth)

    return _eval_section_atomic_clause(p, _depth=_depth)


def _detect_section_claim_example_flags(low_sec: str) -> tuple[bool, bool, bool]:
    """Return `(has_claim, has_example, has_ambiguous)` from normalized section labels.

    Semantics:
    - Disjunctive labels spanning claims and examples (e.g. `"Claims or Examples"`,
      `"Claims/Examples"`, `"Claims and/or Examples"`, `"Claims or Worked Examples"`,
      `"Claims, or Examples"`, `"Examples | Claims"`, `"Claim 1 / Example 2"`)
      report `has_ambiguous=True` (`CLAIMS_OR_EXAMPLES`) without asserting worked
      exemplification or affirmative claim coverage.
    - Disjunctive labels pairing claims/examples with non-claim/example or non-worked
      disclosures (e.g. `"Claims or Background"`, `"Examples or Description"`,
      `"Claims or Prophetic Examples"`, `"Example 1 / Background"`) are non-affirmative
      (`SECTION_MENTION`).
    - Prophetic, hypothetical, theoretical, conceptual, predicted, paper, constructive,
      prospective, unworked, simulated, virtual, and `in silico` examples (including
      parenthetical or comma-qualified forms such as `"Examples (prophetic)"` or
      `"Examples, prophetic"`) are excluded from worked `EXAMPLES` (`SECTION_MENTION`),
      while affirmative claims in compound conjunctions (`"Prophetic Examples and Claims"`)
      still classify as `CLAIMS`.
    - Clause-wide and self-targeted negations (`"not in claims and examples"`,
      `"neither claims nor examples"`, `"not (examples)"`, `"claims but not claims"`,
      `"claims and background except claims"`) reject the negated scope completely.
    """
    if not low_sec:
        return False, False, False

    normalized = low_sec.lower().replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("[", "(").replace("]", ")")
    normalized = _HORIZ_WS_RE.sub(" ", normalized)
    normalized = _SPACED_DASH_RE.sub(": ", normalized)
    normalized = _HYPHEN_UNDERSCORE_RE.sub(" ", normalized)
    normalized = _strip_unmatched_parens(normalized)
    normalized = _unwrap_qualifier_parens(normalized)
    has_claim, has_example, has_ambiguous, _, _ = _eval_section_expr(normalized)
    return has_claim, has_example, has_ambiguous


def _classify_claims_and_examples(doc: dict[str, Any]) -> tuple[bool | None, PatentEvidenceLevel]:
    """Compute consistent `(mentioned_in_claims_or_examples, evidence_level)` without overriding explicit False."""
    low_sec = _normalize_section_text(doc)
    combined_vals = [
        val
        for key in ("mentioned_in_claims_or_examples", "in_claims_or_examples")
        if isinstance((val := doc.get(key)), bool)
    ]
    if any(v is False for v in combined_vals):
        explicit_combined: bool | None = False
    elif any(v is True for v in combined_vals):
        explicit_combined = True
    else:
        explicit_combined = None

    in_claims = doc.get("in_claims")
    in_examples = doc.get("in_examples")
    if not isinstance(in_claims, bool):
        in_claims = None
    if not isinstance(in_examples, bool):
        in_examples = None

    if explicit_combined is False:
        return False, ("SECTION_MENTION" if low_sec else "UNKNOWN")
    if in_claims is False and in_examples is False:
        return False, ("SECTION_MENTION" if low_sec else "UNKNOWN")

    sec_claim, sec_example, sec_ambiguous = _detect_section_claim_example_flags(low_sec)
    has_claim = (in_claims is True) or (in_claims is None and sec_claim)
    has_example = (in_examples is True) or (in_examples is None and sec_example)

    if has_claim and has_example:
        return True, "CLAIMS_AND_EXAMPLES"
    if has_claim:
        return True, "CLAIMS"
    if has_example:
        return True, "EXAMPLES"
    if explicit_combined is True or sec_ambiguous:
        return True, "CLAIMS_OR_EXAMPLES"
    if low_sec:
        return None, "SECTION_MENTION"
    return None, "UNKNOWN"


def _extract_claims_or_examples_flag(doc: dict[str, Any]) -> bool | None:
    claims_flag, _ = _classify_claims_and_examples(doc)
    return claims_flag


def _extract_patent_evidence_level(
    doc: dict[str, Any],
    claims_flag: bool | None = None,
) -> PatentEvidenceLevel:
    derived_flag, ev_level = _classify_claims_and_examples(doc)
    if claims_flag is False and derived_flag is not False:
        return "SECTION_MENTION" if _normalize_section_text(doc) else "UNKNOWN"
    return ev_level


def _parse_surechembl_doc(doc: dict[str, Any]) -> PatentDocumentRef | None:
    raw_ucid = ""
    for id_key in ("ucid", "patent_id", "doc_id", "publication_number"):
        val = doc.get(id_key)
        if isinstance(val, str) and val.strip():
            raw_ucid = val.strip()
            break
    norm_pid = normalize_patent_id(raw_ucid)
    if not norm_pid:
        return None
    title = _extract_title_text(doc)
    abstract = _extract_abstract_text(doc)
    assignee = _extract_assignee(doc)
    pub_date = (
        _parse_iso_date(doc.get("pd"))
        or _parse_iso_date(doc.get("publication_date"))
        or _parse_iso_date(doc.get("published_date"))
    )
    prio_date = _extract_priority_date(doc)
    fam_raw = doc.get("fam") if doc.get("fam") is not None else doc.get("family_id")
    if isinstance(fam_raw, bool) or not isinstance(fam_raw, str | int):
        family_id = None
    else:
        family_id = str(fam_raw).strip() or None
    ipc_codes = _extract_ipc_or_cpc_codes(doc)
    is_pharma = classify_patent_pharma_relevance(
        ipc_or_cpc_codes=ipc_codes,
        title=title,
        abstract=abstract,
        default_when_unannotated=None,
    )
    claims_flag = _extract_claims_or_examples_flag(doc)
    ev_level = _extract_patent_evidence_level(doc, claims_flag)
    ucid_for_url = _format_ucid_for_url(raw_ucid)
    raw_url = doc.get("url")
    url = (
        raw_url.strip()
        if isinstance(raw_url, str) and raw_url.strip()
        else f"https://www.surechembl.org/document/{ucid_for_url}"
    )
    return PatentDocumentRef(
        patent_id=norm_pid,
        family_id=family_id,
        title=title,
        applicant_or_assignee=assignee,
        priority_date=prio_date,
        publication_date=pub_date,
        ipc_or_cpc_codes=ipc_codes,
        is_pharma_relevant=is_pharma,
        mentioned_in_claims_or_examples=claims_flag,
        evidence_level=ev_level,
        source="surechembl",
        url=url,
    )


def _surechembl_fetch_documents_for_chemical(
    client: httpx.Client,
    cache: _LitmusCache,
    raw_chemical_id: str,
    *,
    max_patents_per_compound: int = DEFAULT_MAX_PATENTS_PER_COMPOUND,
    retries: int = 3,
    base_backoff: float = 0.8,
) -> tuple[list[PatentDocumentRef], int, _FailedQueryRecord | None]:
    """Fetch patent documents for a SureChEMBL chemical ID up to `max_patents_per_compound`."""
    ckey = f"docs:{raw_chemical_id}:cap={max_patents_per_compound}"
    cached = _cache_get_with_ttl(cache, SURECHEMBL_CACHE_NAMESPACE, ckey)
    if cached is not None:
        c_docs = cached.get("docs")
        c_num = cached.get("num_found")
        if (
            isinstance(c_docs, list)
            and not isinstance(c_num, bool)
            and isinstance(c_num, int)
            and c_num >= 0
            and len(c_docs) <= max_patents_per_compound
            and c_num >= len(c_docs)
            and len(c_docs) >= min(c_num, max_patents_per_compound)
            and all(isinstance(d, dict) for d in c_docs)
        ):
            try:
                docs: list[PatentDocumentRef] = []
                seen_cached_pids: set[str] = set()
                for raw_d in c_docs:
                    for opt_bool_key in ("is_pharma_relevant", "mentioned_in_claims_or_examples"):
                        if (
                            opt_bool_key in raw_d
                            and raw_d[opt_bool_key] is not None
                            and not isinstance(raw_d[opt_bool_key], bool)
                        ):
                            raise ValueError(f"invalid_{opt_bool_key}_type")
                    if "also_in_bindingdb" in raw_d and not isinstance(
                        raw_d["also_in_bindingdb"], bool
                    ):
                        raise ValueError("invalid_also_in_bindingdb_type")
                    if "ipc_or_cpc_codes" in raw_d:
                        raw_codes = raw_d["ipc_or_cpc_codes"]
                        if not isinstance(raw_codes, list) or not all(
                            isinstance(c, str) for c in raw_codes
                        ):
                            raise ValueError("invalid_ipc_or_cpc_codes_type")
                    doc_obj = PatentDocumentRef.model_validate(raw_d)
                    norm_pid = normalize_patent_id(doc_obj.patent_id)
                    if not norm_pid or norm_pid in seen_cached_pids:
                        raise ValueError("invalid_or_duplicate_cached_patent_id")
                    seen_cached_pids.add(norm_pid)
                    if doc_obj.patent_id != norm_pid:
                        doc_obj = doc_obj.model_copy(update={"patent_id": norm_pid})
                    if doc_obj.source != "surechembl":
                        raise ValueError("invalid_cached_surechembl_doc_source")
                    if doc_obj.evidence_level == "CROSS_REFERENCE_ONLY":
                        raise ValueError("invalid_cached_surechembl_evidence_level")
                    if not doc_obj.url or not doc_obj.url.strip():
                        raise ValueError("empty_cached_doc_url")
                    if (
                        doc_obj.evidence_level
                        in ("CLAIMS", "EXAMPLES", "CLAIMS_AND_EXAMPLES", "CLAIMS_OR_EXAMPLES")
                        and doc_obj.mentioned_in_claims_or_examples is not True
                    ):
                        raise ValueError("contradictory_cached_evidence_level")
                    if (
                        doc_obj.evidence_level in ("SECTION_MENTION", "UNKNOWN")
                        and doc_obj.mentioned_in_claims_or_examples is True
                    ):
                        raise ValueError("contradictory_cached_evidence_level")
                    if doc_obj.priority_date is not None:
                        validate_iso_date(doc_obj.priority_date, field_name="priority_date")
                    if doc_obj.publication_date is not None:
                        validate_iso_date(doc_obj.publication_date, field_name="publication_date")
                    if doc_obj.earliest_stem_publication_date is not None:
                        validate_iso_date(
                            doc_obj.earliest_stem_publication_date,
                            field_name="earliest_stem_publication_date",
                        )
                    docs.append(doc_obj)
                return docs, int(c_num), None
            except (ValidationError, TypeError, ValueError):
                pass
        _cache_evict_best_effort(cache, SURECHEMBL_CACHE_NAMESPACE, ckey)

    docs_by_pid: dict[str, list[PatentDocumentRef]] = {}
    page = 1
    page_size = min(max_patents_per_compound, 100)
    num_found: int | None = None

    while len(docs_by_pid) < max_patents_per_compound:
        status, payload, err = _request_json_fail_closed(
            client,
            "GET",
            f"{SURECHEMBL_BASE}/search/documents_for_structures",
            params={
                "chemicalIds": raw_chemical_id,
                "page": page,
                "itemsPerPage": page_size,
            },
            retries=retries,
            base_backoff=base_backoff,
        )
        if status != 200 or not isinstance(payload, dict):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                    error=err or "unexpected_documents_response",
                ),
            )

        raw_docs = payload.get("docs")
        raw_num = payload.get("numFound")
        if (
            not isinstance(raw_docs, list)
            or isinstance(raw_num, bool)
            or not isinstance(raw_num, int)
            or raw_num < 0
        ):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                    error="malformed_documents_for_structures_schema",
                ),
            )

        if raw_docs and raw_num == 0:
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                    error=f"numFound_less_than_docs:{raw_num}_lt_{len(raw_docs)}",
                ),
            )

        num_found = int(raw_num) if num_found is None else max(num_found, int(raw_num))

        if not raw_docs:
            if num_found > len(docs_by_pid) and page == 1:
                return (
                    [],
                    0,
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                        error=f"empty_docs_with_positive_numFound:{num_found}",
                    ),
                )
            break

        added_this_page = 0
        page_unique_pids: set[str] = set()
        for row in raw_docs:
            if not isinstance(row, dict):
                return (
                    [],
                    0,
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                        error="non_dict_patent_doc_entry",
                    ),
                )
            parsed_doc = _parse_surechembl_doc(row)
            if parsed_doc is None:
                return (
                    [],
                    0,
                    _FailedQueryRecord(
                        source="surechembl",
                        endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                        error="missing_patent_ucid_in_doc_entry",
                    ),
                )
            pid = parsed_doc.patent_id
            page_unique_pids.add(pid)
            if pid in docs_by_pid:
                docs_by_pid[pid].append(parsed_doc)
            elif len(docs_by_pid) < max_patents_per_compound:
                docs_by_pid[pid] = [parsed_doc]
                added_this_page += 1

        if raw_num < len(page_unique_pids):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                    error=f"numFound_less_than_docs:{raw_num}_lt_{len(page_unique_pids)}",
                ),
            )

        if added_this_page == 0 and len(docs_by_pid) < min(max_patents_per_compound, num_found):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="surechembl",
                    endpoint=f"search/documents_for_structures:{raw_chemical_id}:page={page}",
                    error=(
                        f"pagination_no_progress:page={page}:"
                        f"collected_{len(docs_by_pid)}_of_{num_found}"
                    ),
                ),
            )

        if len(raw_docs) < page_size or len(docs_by_pid) >= (num_found or 0):
            break
        page += 1

    collected = [
        _merge_same_version_documents(pid, docs_by_pid[pid]) for pid in sorted(docs_by_pid)
    ]
    expected_min = min(max_patents_per_compound, num_found or 0)
    if len(collected) < expected_min:
        return (
            [],
            0,
            _FailedQueryRecord(
                source="surechembl",
                endpoint=f"search/documents_for_structures:{raw_chemical_id}",
                error="short_patent_document_page",
            ),
        )

    final_total = max(num_found or 0, len(collected))
    _cache_set_with_ttl(
        cache,
        SURECHEMBL_CACHE_NAMESPACE,
        ckey,
        {
            "num_found": final_total,
            "docs": [d.model_dump() for d in collected],
        },
    )
    return collected, final_total, None


def _prioritize_patent_ids(raw_ids: Iterable[str]) -> list[str]:
    """Deduplicate and deterministically prioritize major PCT/examination patent jurisdictions."""
    by_norm: dict[str, str] = {}
    for raw in raw_ids:
        s = str(raw or "").strip()
        norm = normalize_patent_id(s)
        if norm and norm not in by_norm:
            by_norm[norm] = norm

    def _sort_key(pid: str) -> tuple[int, str]:
        cc = pid[:2]
        return (_JURISDICTION_PRIORITY.get(cc, 99), pid)

    return sorted(by_norm.values(), key=_sort_key)


def _pubchem_fetch_patent_xrefs(
    client: httpx.Client,
    cache: _LitmusCache,
    inchikey: str,
    *,
    max_patents_per_compound: int = DEFAULT_MAX_PATENTS_PER_COMPOUND,
    retries: int = 3,
    base_backoff: float = 0.8,
) -> tuple[list[str], int, _FailedQueryRecord | None]:
    """Fetch PubChem PatentID cross-references (`GET {PUBCHEM_BASE}/compound/inchikey/{ik}/xrefs/PatentID/JSON`)."""
    ik = inchikey.strip().upper()
    ckey = f"xref:{ik}:cap={max_patents_per_compound}"
    cached = _cache_get_with_ttl(cache, PUBCHEM_PATENT_XREF_CACHE_NAMESPACE, ckey)
    if cached is not None:
        c_pids = cached.get("patent_ids")
        c_total = cached.get("total_count")
        if (
            isinstance(c_pids, list)
            and not isinstance(c_total, bool)
            and isinstance(c_total, int)
            and c_total >= 0
            and c_total >= len(c_pids)
            and len(c_pids) <= max_patents_per_compound
            and len(c_pids) >= min(c_total, max_patents_per_compound)
            and all(isinstance(x, str) for x in c_pids)
        ):
            norm_c_pids = [normalize_patent_id(x) for x in c_pids]
            if all(bool(p) for p in norm_c_pids) and len(set(norm_c_pids)) == len(norm_c_pids):
                return norm_c_pids, int(c_total), None
        _cache_evict_best_effort(cache, PUBCHEM_PATENT_XREF_CACHE_NAMESPACE, ckey)

    url = f"{PUBCHEM_BASE}/compound/inchikey/{ik}/xrefs/PatentID/JSON"
    status, payload, err = _request_json_fail_closed(
        client,
        "GET",
        url,
        retries=retries,
        base_backoff=base_backoff,
    )
    if status == 404:
        # Verify legitimate PubChem PUGREST.NotFound JSON Fault payload (never cache proxy 404s!).
        fault = payload.get("Fault") if isinstance(payload, dict) else None
        fault_code = fault.get("Code") if isinstance(fault, dict) else None
        if isinstance(fault_code, str) and fault_code.startswith("PUGREST.NotFound"):
            _cache_set_with_ttl(
                cache,
                PUBCHEM_PATENT_XREF_CACHE_NAMESPACE,
                ckey,
                {"patent_ids": [], "total_count": 0},
            )
            return [], 0, None
        return (
            [],
            0,
            _FailedQueryRecord(
                source="pubchem_patent_xref",
                endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                error=err or "unverified_404_payload",
            ),
        )

    if status != 200 or not isinstance(payload, dict):
        return (
            [],
            0,
            _FailedQueryRecord(
                source="pubchem_patent_xref",
                endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                error=err or "pubchem_patent_xref_failed",
            ),
        )

    info_list = payload.get("InformationList")
    infos = info_list.get("Information") if isinstance(info_list, dict) else None
    if not isinstance(infos, list):
        return (
            [],
            0,
            _FailedQueryRecord(
                source="pubchem_patent_xref",
                endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                error="malformed_pubchem_xref_schema",
            ),
        )

    if not infos:
        return (
            [],
            0,
            _FailedQueryRecord(
                source="pubchem_patent_xref",
                endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                error="empty_pubchem_information_list",
            ),
        )

    raw_pids: list[str] = []
    for entry in infos:
        if not isinstance(entry, dict):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="pubchem_patent_xref",
                    endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                    error="non_dict_entry_in_pubchem_information_list",
                ),
            )
        if "PatentID" not in entry:
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="pubchem_patent_xref",
                    endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                    error="missing_patent_id_key_in_pubchem_xref",
                ),
            )
        pids = entry["PatentID"]
        if not isinstance(pids, list) or any(not isinstance(p, str) for p in pids):
            return (
                [],
                0,
                _FailedQueryRecord(
                    source="pubchem_patent_xref",
                    endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                    error="malformed_patent_id_array_in_pubchem_xref",
                ),
            )
        for p in pids:
            if not p.strip() or not normalize_patent_id(p):
                return (
                    [],
                    0,
                    _FailedQueryRecord(
                        source="pubchem_patent_xref",
                        endpoint=f"compound/inchikey/{ik}/xrefs/PatentID/JSON",
                        error="invalid_or_blank_patent_id_in_pubchem_xref",
                    ),
                )
        raw_pids.extend(pids)

    prioritized = _prioritize_patent_ids(raw_pids)
    total_count = len(prioritized)
    capped = prioritized[:max_patents_per_compound]
    _cache_set_with_ttl(
        cache,
        PUBCHEM_PATENT_XREF_CACHE_NAMESPACE,
        ckey,
        {"patent_ids": capped, "total_count": total_count},
    )
    return capped, total_count, None


def _classify_candidate_patent_tier(
    *,
    query_parent_smiles: str,
    query_parent_ik: str,
    query_raw_ik: str | None,
    query_is_salt: bool,
    query_has_exact_single_stereo: bool,
    candidate_smiles: str,
    include_analogs: bool,
    min_tanimoto: float,
) -> tuple[PatentMatchTier | None, float | None, str | None, str | None]:
    """Classify a candidate patent structure into Tier 1a, Tier 1b, or Tier 2 strictly."""
    try:
        cand_fc = classify_mixture_fragments(candidate_smiles)
    except ValueError as exc:
        return None, None, None, f"unparseable_candidate_smiles:{exc}"

    if cand_fc.kind == "MULTI_API_MIXTURE":
        return None, None, None, None

    cand_mol = Chem.MolFromSmiles(candidate_smiles)
    if cand_mol is None:
        return None, None, None, "unparseable_candidate_smiles"
    cand_raw_ik = inchi.MolToInchiKey(cand_mol)

    try:
        rel, tan, _ = classify_relationship(
            query_parent_smiles,
            query_parent_ik,
            candidate_smiles,
            analog_tanimoto_threshold=min_tanimoto,
        )
    except ValueError as exc:
        return None, None, None, f"unparseable_candidate_smiles:{exc}"

    if rel == "EXACT_STEREO":
        # Guard 1: If the query itself lacked single-enantiomer absolute stereo (e.g. CXSMILES `|&1|`/`|r|`
        # or a stereoisomer mixture), never promote to EXACT_PATENT_EXEMPLIFIED.
        if not query_has_exact_single_stereo or cand_fc.enhanced_stereo_groups:
            return "SALT_OR_STEREO_PATENT_MATCH", 1.0, cand_fc.parent_inchikey or cand_raw_ik, None
        # Guard 2: Bilateral salt check — if query was an HCl salt and patent structure is the free base,
        # classify strictly as SALT_OR_STEREO_PATENT_MATCH rather than exact exemplification.
        if query_is_salt:
            if query_raw_ik and cand_raw_ik and query_raw_ik == cand_raw_ik:
                return "EXACT_PATENT_EXEMPLIFIED", 1.0, cand_raw_ik, None
            return "SALT_OR_STEREO_PATENT_MATCH", 1.0, cand_fc.parent_inchikey or cand_raw_ik, None
        return "EXACT_PATENT_EXEMPLIFIED", 1.0, cand_fc.parent_inchikey or cand_raw_ik, None

    if rel == "SINGLE_API_SALT_OR_SOLVATE":
        if (
            query_is_salt
            and query_has_exact_single_stereo
            and not cand_fc.enhanced_stereo_groups
            and query_raw_ik
            and cand_raw_ik
            and query_raw_ik == cand_raw_ik
        ):
            return "EXACT_PATENT_EXEMPLIFIED", 1.0, cand_raw_ik, None
        return "SALT_OR_STEREO_PATENT_MATCH", 1.0, cand_raw_ik or cand_fc.parent_inchikey, None

    if rel == "STEREOISOMER_OR_RACEMATE":
        cand_ik = (
            cand_fc.parent_inchikey
            or cand_raw_ik
            or (cand_fc.api_inchikeys[0] if cand_fc.api_inchikeys else query_parent_ik)
        )
        return "SALT_OR_STEREO_PATENT_MATCH", 1.0, cand_ik, None

    if rel == "TESTED_ANALOG_NEIGHBOR" and include_analogs:
        local_tan = (
            compute_morgan_tanimoto(query_parent_smiles, cand_fc.parent_canonical_smiles)
            if cand_fc.parent_canonical_smiles
            else (tan or 0.0)
        )
        if local_tan >= min_tanimoto:
            return "CLOSE_PATENT_ANALOG", local_tan, cand_fc.parent_inchikey or cand_raw_ik, None

    return None, tan, None, None


def _extract_bindingdb_patent_maps(
    existing_evidence: Sequence[_AssayEvidenceItem] | None,
    known_patent_ids: Iterable[str] | None = None,
) -> tuple[set[str], dict[str, str]]:
    """Build exact normalized IDs and stem->normalized lookup from BindingDB / existing evidence."""
    from litmus_bio.audit.bindingdb import extract_patent_id

    norm_ids: set[str] = set()
    stem_to_norm: dict[str, str] = {}
    raw_pool: list[str] = []
    if existing_evidence:
        for ev in existing_evidence:
            if ev.patent_id:
                extracted = extract_patent_id(ev.patent_id) or ev.patent_id
                raw_pool.append(extracted)
    if known_patent_ids:
        for pid in known_patent_ids:
            if pid:
                extracted = extract_patent_id(pid) or pid
                raw_pool.append(extracted)
    for raw in raw_pool:
        norm = normalize_patent_id(raw)
        if norm:
            norm_ids.add(norm)
            stem_to_norm.setdefault(patent_stem(norm), norm)
    return norm_ids, stem_to_norm


_EXACT_MATCH_TIERS: frozenset[PatentMatchTier] = frozenset(
    {
        "EXACT_PATENT_EXEMPLIFIED",
        "EXACT_PATENT_CLAIMED",
        "EXACT_PATENT_MENTIONED",
        "EXACT_PATENT_CROSS_REFERENCE",
    }
)

_EVIDENCE_LEVEL_RANK: dict[PatentEvidenceLevel, int] = {
    "CLAIMS_AND_EXAMPLES": 0,
    "EXAMPLES": 1,
    "CLAIMS": 2,
    "CLAIMS_OR_EXAMPLES": 3,
    "SECTION_MENTION": 4,
    "CROSS_REFERENCE_ONLY": 5,
    "UNKNOWN": 6,
}


def _derive_exact_match_tier(documents: Sequence[PatentDocumentRef]) -> PatentMatchTier:
    """Derive exact compound match_tier strictly from the strongest verified per-version evidence."""
    if any(
        d.is_pharma_relevant is True
        and d.evidence_level in ("EXAMPLES", "CLAIMS_AND_EXAMPLES")
        for d in documents
    ):
        return "EXACT_PATENT_EXEMPLIFIED"
    if any(
        d.is_pharma_relevant is True
        and d.evidence_level in ("CLAIMS", "CLAIMS_AND_EXAMPLES")
        for d in documents
    ):
        return "EXACT_PATENT_CLAIMED"
    if any(
        d.source == "surechembl" and d.is_pharma_relevant is not False
        for d in documents
    ):
        return "EXACT_PATENT_MENTIONED"
    if any(
        d.source == "pubchem_patent_xref" and d.is_pharma_relevant is not False
        for d in documents
    ):
        return "EXACT_PATENT_CROSS_REFERENCE"
    return "EXACT_PATENT_MENTIONED"


def _merge_same_version_documents(
    norm_pid: str,
    docs: Sequence[PatentDocumentRef],
) -> PatentDocumentRef:
    """Deduplicate identical publication-version records deterministically without cross-version pooling."""
    if any(d.is_pharma_relevant is True for d in docs):
        merged_pharma: bool | None = True
    elif any(d.is_pharma_relevant is False for d in docs):
        merged_pharma = False
    else:
        merged_pharma = None

    compatible_raw = [
        d for d in docs if d.is_pharma_relevant == merged_pharma or d.is_pharma_relevant is None
    ]

    source_rank = {"surechembl": 0, "pubchem_patent_xref": 1}
    rel_rank = {True: 0, False: 1, None: 2}
    flag_rank = {True: 0, False: 1, None: 2}
    compatible_docs = sorted(
        compatible_raw,
        key=lambda d: (
            source_rank.get(d.source, 9),
            rel_rank.get(d.is_pharma_relevant, 2),
            _EVIDENCE_LEVEL_RANK.get(d.evidence_level, 9),
            flag_rank.get(d.mentioned_in_claims_or_examples, 2),
            d.priority_date or "9999-99-99",
            d.publication_date or "9999-99-99",
            d.earliest_stem_publication_date or "9999-99-99",
            d.url,
            d.title or "",
            d.family_id or "",
            d.applicant_or_assignee or "",
            tuple(d.ipc_or_cpc_codes),
            not d.also_in_bindingdb,
            d.patent_id,
        ),
    )
    rep_doc = compatible_docs[0]

    merged_source: Literal["surechembl", "pubchem_patent_xref"] = (
        "surechembl"
        if any(d.source == "surechembl" for d in compatible_docs)
        else "pubchem_patent_xref"
    )
    merged_family = next((d.family_id for d in compatible_docs if d.family_id), None)
    merged_title = next((d.title for d in compatible_docs if d.title), None)
    merged_assignee = next(
        (d.applicant_or_assignee for d in compatible_docs if d.applicant_or_assignee), None
    )

    prio_dates = [d.priority_date for d in compatible_docs if d.priority_date is not None]
    merged_prio = min(prio_dates) if prio_dates else None
    pub_dates = [d.publication_date for d in compatible_docs if d.publication_date is not None]
    merged_pub = min(pub_dates) if pub_dates else None

    codes_by_compact: dict[str, str] = {}
    for d in compatible_docs:
        for raw_code in d.ipc_or_cpc_codes:
            tok = re.sub(r"\s+", " ", str(raw_code).strip().upper())
            compact = tok.replace(" ", "")
            if compact and compact not in codes_by_compact:
                codes_by_compact[compact] = tok
    merged_codes = [codes_by_compact[k] for k in sorted(codes_by_compact)]

    has_both = any(d.evidence_level == "CLAIMS_AND_EXAMPLES" for d in compatible_docs)
    has_claim = has_both or any(d.evidence_level == "CLAIMS" for d in compatible_docs)
    has_example = has_both or any(d.evidence_level == "EXAMPLES" for d in compatible_docs)
    has_ambiguous = any(d.evidence_level == "CLAIMS_OR_EXAMPLES" for d in compatible_docs)
    if has_claim and has_example:
        merged_ev: PatentEvidenceLevel = "CLAIMS_AND_EXAMPLES"
        merged_flag: bool | None = True
    elif has_example:
        merged_ev = "EXAMPLES"
        merged_flag = True
    elif has_claim:
        merged_ev = "CLAIMS"
        merged_flag = True
    elif has_ambiguous:
        merged_ev = "CLAIMS_OR_EXAMPLES"
        merged_flag = True
    else:
        if any(d.mentioned_in_claims_or_examples is True for d in compatible_docs):
            merged_flag = True
        elif any(d.mentioned_in_claims_or_examples is False for d in compatible_docs):
            merged_flag = False
        else:
            merged_flag = None
        if any(d.evidence_level == "SECTION_MENTION" for d in compatible_docs):
            merged_ev = "SECTION_MENTION"
        elif any(d.evidence_level == "CROSS_REFERENCE_ONLY" for d in compatible_docs):
            merged_ev = "CROSS_REFERENCE_ONLY"
        else:
            merged_ev = "UNKNOWN"

    return PatentDocumentRef(
        patent_id=norm_pid,
        family_id=merged_family,
        title=merged_title,
        applicant_or_assignee=merged_assignee,
        priority_date=merged_prio,
        publication_date=merged_pub,
        ipc_or_cpc_codes=merged_codes,
        is_pharma_relevant=merged_pharma,
        mentioned_in_claims_or_examples=merged_flag,
        evidence_level=merged_ev,
        source=merged_source,
        url=rep_doc.url,
        also_in_bindingdb=any(d.also_in_bindingdb for d in compatible_docs),
    )


def _finalize_stem_versions(
    stem: str,
    entries: Sequence[tuple[str, PatentDocumentRef]],
    *,
    bdb_norms: set[str],
    bdb_stems: dict[str, str],
    cross_linked_out: set[str],
) -> list[PatentDocumentRef]:
    """Preserve distinct publication versions within a patent stem without pooling dates or eligibility."""
    by_version: dict[str, list[PatentDocumentRef]] = {}
    for norm_pid, doc in entries:
        by_version.setdefault(norm_pid, []).append(doc)

    versions = [
        _merge_same_version_documents(norm_pid, v_docs)
        for norm_pid, v_docs in by_version.items()
    ]

    stem_pub_dates = [d.publication_date for d in versions if d.publication_date is not None]
    stem_earliest_pub = min(stem_pub_dates) if stem_pub_dates else None

    relevance_rank = {True: 0, None: 1, False: 2}
    source_rank = {"surechembl": 0, "pubchem_patent_xref": 1}
    versions.sort(
        key=lambda d: (
            relevance_rank.get(d.is_pharma_relevant, 1),
            _EVIDENCE_LEVEL_RANK.get(d.evidence_level, 9),
            source_rank.get(d.source, 9),
            d.priority_date or d.publication_date or "9999-99-99",
            _JURISDICTION_PRIORITY.get(d.patent_id[:2], 99),
            d.patent_id,
            d.url,
        )
    )

    bdb_bare_stems = {n for n in bdb_norms if patent_stem(n) == n}
    finalized: list[PatentDocumentRef] = []
    for d in versions:
        v_in_bdb = matches_bindingdb_patent_id(
            d.patent_id, bdb_norms, bdb_bare_stems, patent_stem
        ) or d.also_in_bindingdb
        finalized.append(
            d.model_copy(
                update={
                    "earliest_stem_publication_date": stem_earliest_pub,
                    "also_in_bindingdb": v_in_bdb,
                }
            )
        )

    matched_bdb_pids = [d.patent_id for d in finalized if d.also_in_bindingdb]
    if matched_bdb_pids:
        cross_linked_out.update(matched_bdb_pids)

    return finalized


def _finalize_compound_hit(
    *,
    surechembl_id: str | None,
    inchikey: str,
    smiles: str | None,
    match_tier: PatentMatchTier,
    tanimoto: float | None,
    documents: list[PatentDocumentRef],
    bdb_norms: set[str],
    bdb_stems: dict[str, str],
    cross_linked_out: set[str],
) -> PatentCompoundHit:
    """Finalize per-version documents, cross-link BindingDB IDs, and compute unique-stem counts/dates."""
    by_stem: dict[str, list[tuple[str, PatentDocumentRef]]] = {}
    for doc in documents:
        norm = normalize_patent_id(doc.patent_id)
        if not norm:
            continue
        stem = patent_stem(norm)
        by_stem.setdefault(stem, []).append((norm, doc))

    dedup_docs: list[PatentDocumentRef] = []
    for stem in sorted(by_stem):
        dedup_docs.extend(
            _finalize_stem_versions(
                stem,
                by_stem[stem],
                bdb_norms=bdb_norms,
                bdb_stems=bdb_stems,
                cross_linked_out=cross_linked_out,
            )
        )

    # Sort confirmed pharma first, unknown second, non-pharma last; strongest evidence then earliest date.
    relevance_rank = {True: 0, None: 1, False: 2}
    source_rank = {"surechembl": 0, "pubchem_patent_xref": 1}
    dedup_docs.sort(
        key=lambda d: (
            relevance_rank.get(d.is_pharma_relevant, 1),
            _EVIDENCE_LEVEL_RANK.get(d.evidence_level, 9),
            source_rank.get(d.source, 9),
            d.priority_date or d.publication_date or "9999-99-99",
            _JURISDICTION_PRIORITY.get(d.patent_id[:2], 99),
            d.patent_id,
            d.url,
        )
    )

    pharma_docs = [d for d in dedup_docs if d.is_pharma_relevant is True]
    non_pharma_docs = [d for d in dedup_docs if d.is_pharma_relevant is False]
    unknown_docs = [d for d in dedup_docs if d.is_pharma_relevant is None]

    # Compute earliest_pharma_priority_date ONLY from genuine priority_date fields on pharma versions.
    pharma_priority_dates = [d.priority_date for d in pharma_docs if d.priority_date is not None]
    earliest = min(pharma_priority_dates) if pharma_priority_dates else None

    # Track publication dates separately without mixing them into priority dates.
    pub_dates = [
        d.publication_date
        for d in (*pharma_docs, *unknown_docs)
        if d.publication_date is not None
    ]
    if not pub_dates and not pharma_docs and not unknown_docs:
        pub_dates = [d.publication_date for d in non_pharma_docs if d.publication_date is not None]
    earliest_pub = min(pub_dates) if pub_dates else None

    resolved_tier = (
        _derive_exact_match_tier(dedup_docs)
        if match_tier in _EXACT_MATCH_TIERS
        else match_tier
    )

    return PatentCompoundHit(
        surechembl_id=surechembl_id,
        inchikey=inchikey,
        smiles=smiles,
        match_tier=resolved_tier,
        tanimoto=tanimoto,
        earliest_pharma_priority_date=earliest,
        earliest_publication_date=earliest_pub,
        pharma_patent_count=len({patent_stem(d.patent_id) for d in pharma_docs}),
        non_pharma_patent_count=len({patent_stem(d.patent_id) for d in non_pharma_docs}),
        unknown_relevance_patent_count=len({patent_stem(d.patent_id) for d in unknown_docs}),
        documents=dedup_docs,
    )


def _normalize_assignee_key(name: str) -> str:
    s = re.sub(r"[^A-Z0-9]+", " ", name.upper()).strip()
    tokens = [
        t
        for t in s.split()
        if t not in {"INC", "INCORPORATED", "CORP", "CORPORATION", "LTD", "LIMITED", "LLC", "AG", "SA", "GMBH", "CO"}
    ]
    return " ".join(tokens) if tokens else s


def _compute_top_assignees(
    hits: Sequence[PatentCompoundHit],
    *,
    pharma_only: bool,
    limit: int = 5,
) -> list[str]:
    counts: Counter[str] = Counter()
    display_by_key: dict[str, str] = {}
    seen_patents: set[str] = set()

    for hit in hits:
        for doc in hit.documents:
            if pharma_only and doc.is_pharma_relevant is not True:
                continue
            if not doc.applicant_or_assignee:
                continue
            stem = patent_stem(doc.patent_id)
            if stem in seen_patents:
                continue
            seen_patents.add(stem)
            key = _normalize_assignee_key(doc.applicant_or_assignee)
            if not key:
                continue
            counts[key] += 1
            prev = display_by_key.get(key)
            if (
                prev is None
                or len(doc.applicant_or_assignee) > len(prev)
                or (
                    len(doc.applicant_or_assignee) == len(prev)
                    and doc.applicant_or_assignee < prev
                )
            ):
                display_by_key[key] = doc.applicant_or_assignee

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], display_by_key[kv[0]]))
    return [display_by_key[k] for k, _ in ranked[:limit]]


def count_unique_pharma_patents(
    report: PatentPriorArtReport,
    *,
    existing_evidence: Sequence[_AssayEvidenceItem] | None = None,
) -> int:
    """Count unique pharmaceutical patent stems across report tiers and optional BindingDB evidence."""
    stems: set[str] = set()
    for hit in (*report.exact_hits, *report.salt_or_stereo_hits, *report.analog_hits):
        for doc in hit.documents:
            if doc.is_pharma_relevant is True:
                stems.add(patent_stem(doc.patent_id))
    if existing_evidence:
        _, bdb_stems = _extract_bindingdb_patent_maps(existing_evidence)
        stems.update(bdb_stems.keys())
    return len(stems)


def _achiral_smiles_and_connectivity_ik(smiles: str) -> tuple[str, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    clean = Chem.Mol(mol)
    Chem.RemoveStereochemistry(clean)
    achiral_smi = Chem.MolToSmiles(clean, canonical=True, isomericSmiles=False)
    achiral_ik = inchi.MolToInchiKey(clean)
    return achiral_smi, achiral_ik


def _normalize_query_structure(
    raw_smiles: str,
) -> tuple[bool, str, str, str | None, str | None, bool, bool]:
    """Normalize raw query SMILES uniformly across SMILES, ChemicalIdentity, and name/ID paths.

    Returns:
        (is_multi_api_mixture, parent_smiles, parent_ik, raw_ik, exact_stereo_ik,
         query_is_salt, query_has_exact_single_stereo)
    """
    fc = classify_mixture_fragments(raw_smiles)
    if fc.kind == "MULTI_API_MIXTURE":
        return True, "", "", None, None, False, False
    if fc.kind == "STEREOISOMER_MIXTURE":
        first_api = fc.api_smiles_list[0]
        parent_smiles, parent_ik = _achiral_smiles_and_connectivity_ik(first_api)
        return False, parent_smiles, parent_ik, None, None, False, False

    _, parent_smiles, parent_ik, fc = standardize_single_api_parent(raw_smiles)
    raw_mol = Chem.MolFromSmiles(raw_smiles)
    raw_ik = inchi.MolToInchiKey(raw_mol) if raw_mol is not None else parent_ik
    query_is_salt = fc.kind == "SINGLE_API_SALT_OR_SOLVATE"
    query_has_exact_single_stereo = not bool(fc.enhanced_stereo_groups)
    exact_stereo_ik = (
        (raw_ik if query_is_salt else parent_ik) if query_has_exact_single_stereo else None
    )
    return (
        False,
        parent_smiles,
        parent_ik,
        raw_ik,
        exact_stereo_ik,
        query_is_salt,
        query_has_exact_single_stereo,
    )


def _recovered_smiles_matches_inchikey(smi: str, norm_ik: str) -> bool:
    if not norm_ik or not norm_ik.strip():
        return False
    if _chemical_inchikey_matches_smiles(smi, norm_ik):
        return True
    try:
        fc = classify_mixture_fragments(smi)
        if fc.kind == "STEREOISOMER_MIXTURE" and fc.api_smiles_list:
            _, achiral_ik = _achiral_smiles_and_connectivity_ik(fc.api_smiles_list[0])
            if achiral_ik.strip().upper() == norm_ik:
                return True
    except ValueError:
        pass
    return False


def _recover_cached_identity_smiles(
    cache: _LitmusCache,
    parsed_type: str,
    cleaned_q: str,
) -> str | None:
    """Recover validated SMILES from v2 identity caches before mixture/racemate rejection."""
    if parsed_type == "chembl_id":
        norm_mid = cleaned_q.strip().upper()
        if not norm_mid:
            return None
        cached = cache.get_json(CHEMBL_MOL_CACHE_NAMESPACE, norm_mid)
        if not isinstance(cached, dict):
            return None
        raw_mid = cached.get("molecule_chembl_id")
        if raw_mid is not None and (not isinstance(raw_mid, str) or raw_mid.strip().upper() != norm_mid):
            return None
        structs = cached.get("molecule_structures")
        if not isinstance(structs, dict):
            return None
        smi = structs.get("canonical_smiles")
        if isinstance(smi, str) and smi.strip() and Chem.MolFromSmiles(smi.strip()) is not None:
            return smi.strip()
        return None
    if parsed_type == "pubchem_cid":
        m_cid = re.fullmatch(
            r"(?:(?:PUBCHEM_?)?CID[:\s]*)?([0-9]+)", cleaned_q.strip(), re.IGNORECASE
        )
        if not m_cid:
            return None
        cid_int = int(m_cid.group(1))
        if cid_int <= 0:
            return None
        num_str = str(cid_int)
        cached = cache.get_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, num_str)
        if not isinstance(cached, dict):
            return None
        raw_cid = cached.get("CID")
        if raw_cid is not None and (
            isinstance(raw_cid, bool)
            or not isinstance(raw_cid, int)
            or raw_cid <= 0
            or raw_cid != cid_int
        ):
            return None
        smi = cached.get("SMILES")
        if isinstance(smi, str) and smi.strip() and Chem.MolFromSmiles(smi.strip()) is not None:
            return smi.strip()
        return None
    if parsed_type == "inchikey":
        norm_ik = cleaned_q.strip().upper()
        if not norm_ik:
            return None
        cached = cache.get_json(PUBCHEM_PROP_IK_CACHE_NAMESPACE, norm_ik)
        if not isinstance(cached, dict):
            return None
        raw_cid = cached.get("CID")
        if raw_cid is not None and (
            isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid <= 0
        ):
            return None
        raw_ik = cached.get("InChIKey")
        if raw_ik is not None and (not isinstance(raw_ik, str) or raw_ik.strip().upper() != norm_ik):
            return None
        smi = cached.get("SMILES")
        if (
            isinstance(smi, str)
            and smi.strip()
            and Chem.MolFromSmiles(smi.strip()) is not None
            and _recovered_smiles_matches_inchikey(smi.strip(), norm_ik)
        ):
            return smi.strip()
        return None
    norm_name = cleaned_q.strip().lower()
    if not norm_name:
        return None
    cached = cache.get_json(PUBCHEM_PROP_NAME_CACHE_NAMESPACE, norm_name)
    if not isinstance(cached, dict):
        return None
    raw_cid = cached.get("CID")
    if raw_cid is not None and (
        isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid <= 0
    ):
        return None
    smi = cached.get("SMILES")
    if isinstance(smi, str) and smi.strip() and Chem.MolFromSmiles(smi.strip()) is not None:
        return smi.strip()
    return None


def _resolve_patent_query_smiles(
    compound: str | _ChemicalIdentity,
    *,
    sess: httpx.Client,
    local_cache: _LitmusCache,
    min_tanimoto: float,
    pharma_only_filter: bool,
    failed_queries: list[_FailedQueryRecord],
) -> tuple[str | None, list[str], PatentPriorArtReport | None]:
    """Resolve input compound or query string to raw SMILES, or return an early terminal report."""
    if isinstance(compound, _ChemicalIdentity):
        return compound.raw_smiles, [], None
    q_str = compound.strip()
    parsed_type, cleaned_q = _parse_typed_query(q_str)
    if parsed_type == "smiles":
        return cleaned_q, [], None
    quarantine_sources = ["identity_resolution"]
    try:
        ident = resolve_chemical_identity(q_str, expand_related_cids=False, client=sess, cache=local_cache)
        for fl in ident.failed_lookups:
            failed_queries.append(_FailedQueryRecord(source="identity_resolution", endpoint=q_str, error=fl))
        return ident.raw_smiles, quarantine_sources, None
    except UnresolvedIdentityError as exc:
        return None, quarantine_sources, PatentPriorArtReport(
            status="INCOMPLETE_COVERAGE",
            min_tanimoto=min_tanimoto,
            pharma_only_filter=pharma_only_filter,
            coverage=_CoverageManifest(
                sources_searched=["identity_resolution"],
                failed_queries=[_FailedQueryRecord(source="identity_resolution", endpoint=q_str, error=str(exc))],
                direct_evidence_complete=False,
                complete=False,
            ),
        )
    except ValueError as exc:
        if isinstance(exc, AmbiguousIdentityError):
            raise
        recovered_smi = _recover_cached_identity_smiles(local_cache, parsed_type, cleaned_q)
        if recovered_smi:
            return recovered_smi, quarantine_sources, None
        if "multi-api mixture" in str(exc).lower():
            return None, quarantine_sources, PatentPriorArtReport(
                status="QUARANTINED_MIXTURE",
                min_tanimoto=min_tanimoto,
                pharma_only_filter=pharma_only_filter,
                coverage=_CoverageManifest(sources_searched=["identity_resolution"], complete=True),
            )
        raise


def _discover_and_classify_surechembl_candidates(
    sess: httpx.Client,
    local_cache: _LitmusCache,
    *,
    raw_smiles: str,
    parent_smiles: str,
    parent_ik: str,
    raw_ik: str | None,
    query_is_salt: bool,
    query_has_exact_single_stereo: bool,
    include_analogs: bool,
    min_tanimoto: float,
    max_candidate_structures: int,
    max_patents_per_compound: int,
    retries: int,
    base_backoff: float,
    failed_queries: list[_FailedQueryRecord],
    pagination_caps_hit: list[str],
) -> tuple[dict[PatentMatchTier, list[tuple[dict[str, Any], float | None, str, list[PatentDocumentRef]]]], int, int, int, int]:
    """Run SureChEMBL structure discovery, RDKit tiering, and patent document fetching."""
    discovered_ids: list[str] = []
    seen_chem_ids: set[str] = set()
    candidate_records = attempted_records = succeeded_records = omitted_by_cap = 0

    search_specs: list[tuple[str, Literal["identical", "connectivity", "similarity"], float | None]] = [
        (parent_smiles, "identical", None),
        (parent_smiles, "connectivity", None),
    ]
    if query_is_salt and raw_smiles != parent_smiles:
        search_specs.insert(0, (raw_smiles, "identical", None))
    if include_analogs:
        sim_floor = max(0.50, min(float(min_tanimoto) - 0.05, 0.80))
        search_specs.append((parent_smiles, "similarity", sim_floor))

    for s_smi, s_type, s_thr in search_specs:
        attempted_records += 1
        ids_found, total_found, s_err = _surechembl_structure_search(
            sess, local_cache, smiles=s_smi, search_type=s_type, threshold=s_thr,
            max_items=max_candidate_structures, retries=retries, base_backoff=base_backoff,
        )
        if s_err is not None:
            failed_queries.append(s_err)
            continue
        succeeded_records += 1
        candidate_records += len(ids_found)
        if total_found > len(ids_found):
            omitted = total_found - len(ids_found)
            omitted_by_cap += omitted
            pagination_caps_hit.append(f"surechembl:structure:{s_type}:omitted_{omitted}_of_{total_found}")
        for cid in ids_found:
            if cid not in seen_chem_ids:
                seen_chem_ids.add(cid)
                discovered_ids.append(cid)

    chem_meta_map: dict[str, dict[str, Any]] = {}
    if discovered_ids:
        attempted_records += 1
        chem_meta_map, meta_errs = _surechembl_fetch_chemicals(
            sess, local_cache, discovered_ids, retries=retries, base_backoff=base_backoff
        )
        if meta_errs:
            failed_queries.extend(meta_errs)
        else:
            succeeded_records += 1

    tier_rank_map: dict[PatentMatchTier, int] = {
        "EXACT_PATENT_EXEMPLIFIED": 0,
        "SALT_OR_STEREO_PATENT_MATCH": 1,
        "CLOSE_PATENT_ANALOG": 2,
    }
    classified: list[tuple[int, float, str, dict[str, Any], PatentMatchTier, str]] = []
    for cid in discovered_ids:
        rec = chem_meta_map.get(cid)
        if rec is None:
            continue
        tier, tan_val, resolved_ik, tier_err = _classify_candidate_patent_tier(
            query_parent_smiles=parent_smiles,
            query_parent_ik=parent_ik,
            query_raw_ik=raw_ik,
            query_is_salt=query_is_salt,
            query_has_exact_single_stereo=query_has_exact_single_stereo,
            candidate_smiles=rec["smiles"],
            include_analogs=include_analogs,
            min_tanimoto=min_tanimoto,
        )
        if tier_err is not None:
            failed_queries.append(_FailedQueryRecord(source="surechembl", endpoint=f"chemical/id:{cid}", error=tier_err))
            continue
        if tier is not None:
            classified.append((tier_rank_map[tier], -(tan_val if tan_val is not None else 0.0), cid, rec, tier, rec.get("inchikey") or resolved_ik or parent_ik))

    classified.sort(key=lambda x: (x[0], x[1], x[2]))
    raw_hits_by_tier: dict[PatentMatchTier, list[tuple[dict[str, Any], float | None, str, list[PatentDocumentRef]]]] = {
        "EXACT_PATENT_EXEMPLIFIED": [],
        "SALT_OR_STEREO_PATENT_MATCH": [],
        "CLOSE_PATENT_ANALOG": [],
    }
    for _, neg_tan, cid, rec, tier, eff_ik in classified:
        attempted_records += 1
        docs, num_found, d_err = _surechembl_fetch_documents_for_chemical(
            sess, local_cache, cid, max_patents_per_compound=max_patents_per_compound, retries=retries, base_backoff=base_backoff
        )
        if d_err is not None:
            failed_queries.append(d_err)
            continue
        succeeded_records += 1
        candidate_records += num_found
        if num_found > len(docs):
            omitted = num_found - len(docs)
            omitted_by_cap += omitted
            pagination_caps_hit.append(f"surechembl:documents:{rec['surechembl_id']}:omitted_{omitted}_of_{num_found}")
        if docs:
            raw_hits_by_tier[tier].append((rec, round(-neg_tan, 4), eff_ik, docs))
    return raw_hits_by_tier, candidate_records, attempted_records, succeeded_records, omitted_by_cap


def _fetch_and_merge_pubchem_patent_xrefs(
    sess: httpx.Client,
    local_cache: _LitmusCache,
    raw_hits_by_tier: dict[PatentMatchTier, list[tuple[dict[str, Any], float | None, str, list[PatentDocumentRef]]]],
    *,
    raw_smiles: str,
    parent_smiles: str,
    parent_ik: str,
    raw_ik: str | None,
    query_is_salt: bool,
    query_has_exact_single_stereo: bool,
    max_patents_per_compound: int,
    retries: int,
    base_backoff: float,
    failed_queries: list[_FailedQueryRecord],
    pagination_caps_hit: list[str],
) -> tuple[int, int, int, int]:
    """Fetch PubChem Patent XRefs and merge exact non-duplicate publication IDs into tier hits."""
    candidate_records = attempted_records = succeeded_records = omitted_by_cap = 0
    primary_tier: PatentMatchTier = "EXACT_PATENT_EXEMPLIFIED" if query_has_exact_single_stereo else "SALT_OR_STEREO_PATENT_MATCH"
    xref_lookups: list[tuple[str, PatentMatchTier]] = (
        [(raw_ik, primary_tier), *([(parent_ik, "SALT_OR_STEREO_PATENT_MATCH")] if parent_ik != raw_ik else [])]
        if (query_is_salt and raw_ik)
        else [(parent_ik, primary_tier)]
    )
    for x_ik, x_tier in xref_lookups:
        attempted_records += 1
        xref_pids, xref_total, x_err = _pubchem_fetch_patent_xrefs(
            sess, local_cache, x_ik, max_patents_per_compound=max_patents_per_compound, retries=retries, base_backoff=base_backoff
        )
        if x_err is not None:
            failed_queries.append(x_err)
            continue
        succeeded_records += 1
        if not xref_pids:
            continue
        existing_entries = raw_hits_by_tier[x_tier]
        target_idx = next((i for i, (_, _, ik_e, _) in enumerate(existing_entries) if ik_e == x_ik), None)
        if target_idx is None:
            candidate_records += xref_total
            if xref_total > len(xref_pids):
                omitted = xref_total - len(xref_pids)
                omitted_by_cap += omitted
                pagination_caps_hit.append(f"pubchem_patent_xref:{x_ik}:omitted_{omitted}_of_{xref_total}")
            xref_docs = [
                PatentDocumentRef(
                    patent_id=pid, is_pharma_relevant=None, mentioned_in_claims_or_examples=None,
                    evidence_level="CROSS_REFERENCE_ONLY", source="pubchem_patent_xref", url=f"https://patents.google.com/patent/{pid}",
                )
                for pid in xref_pids
            ]
            existing_entries.append(({"surechembl_id": None, "smiles": raw_smiles if (query_is_salt and x_ik == raw_ik) else parent_smiles}, 1.0, x_ik, xref_docs))
        else:
            docs_e = existing_entries[target_idx][3]
            existing_norms = {normalize_patent_id(d.patent_id) for d in docs_e}
            novel_pids = [pid for pid in xref_pids if normalize_patent_id(pid) not in existing_norms]
            added_pids = novel_pids[: max(0, max_patents_per_compound - len(docs_e))]
            extra_unpub = max(0, xref_total - len(xref_pids)) + max(0, len(novel_pids) - len(added_pids))
            if added_pids or extra_unpub > 0:
                candidate_records += len(added_pids) + extra_unpub
            for pid in added_pids:
                docs_e.append(
                    PatentDocumentRef(
                        patent_id=pid, is_pharma_relevant=None, mentioned_in_claims_or_examples=None,
                        evidence_level="CROSS_REFERENCE_ONLY", source="pubchem_patent_xref", url=f"https://patents.google.com/patent/{pid}",
                    )
                )
            if extra_unpub > 0:
                omitted_by_cap += extra_unpub
                pagination_caps_hit.append(f"pubchem_patent_xref:{x_ik}:omitted_{extra_unpub}_of_{xref_total}")
    return candidate_records, attempted_records, succeeded_records, omitted_by_cap


def _assemble_patent_prior_art_report(
    raw_hits_by_tier: dict[PatentMatchTier, list[tuple[dict[str, Any], float | None, str, list[PatentDocumentRef]]]],
    *,
    raw_smiles: str,
    parent_ik: str,
    exact_stereo_ik: str | None,
    min_tanimoto: float,
    pharma_only_filter: bool,
    bdb_norms: set[str],
    bdb_stems: set[str],
    candidate_records: int,
    attempted_records: int,
    succeeded_records: int,
    omitted_by_cap: int,
    pagination_caps_hit: list[str],
    failed_queries: list[_FailedQueryRecord],
) -> PatentPriorArtReport:
    """Finalize tier hits, status classification, priority/publication dates, and coverage."""
    cross_linked_bdb: set[str] = set()

    def _build_tier(tier_name: PatentMatchTier) -> list[PatentCompoundHit]:
        return [
            _finalize_compound_hit(
                surechembl_id=rec.get("surechembl_id"), inchikey=ik_e, smiles=rec.get("smiles"),
                match_tier=tier_name, tanimoto=tan_e, documents=docs_e,
                bdb_norms=bdb_norms, bdb_stems=bdb_stems, cross_linked_out=cross_linked_bdb,
            )
            for rec, tan_e, ik_e, docs_e in raw_hits_by_tier[tier_name]
        ]

    exact_hits = _build_tier("EXACT_PATENT_EXEMPLIFIED")
    salt_or_stereo_hits = _build_tier("SALT_OR_STEREO_PATENT_MATCH")
    analog_hits = _build_tier("CLOSE_PATENT_ANALOG")
    all_hits = [*exact_hits, *salt_or_stereo_hits, *analog_hits]

    non_pharma_docs_dedup: list[PatentDocumentRef] = []
    seen_non_pharma_stems: set[str] = set()
    seen_unknown_stems: set[str] = set()
    for hit in all_hits:
        for doc in hit.documents:
            stem = patent_stem(doc.patent_id)
            if doc.is_pharma_relevant is False:
                if stem not in seen_non_pharma_stems:
                    seen_non_pharma_stems.add(stem)
                    non_pharma_docs_dedup.append(doc)
            elif doc.is_pharma_relevant is None:
                seen_unknown_stems.add(stem)

    direct_complete = len(failed_queries) == 0
    is_complete = direct_complete and omitted_by_cap == 0 and len(pagination_caps_hit) == 0
    total_non_pharma, total_unknown = len(non_pharma_docs_dedup), len(seen_unknown_stems)
    has_exact_pharma = any(h.pharma_patent_count > 0 for h in exact_hits)
    has_salt_stereo_pharma = any(h.pharma_patent_count > 0 for h in salt_or_stereo_hits)

    if any(doc.is_pharma_relevant is True and doc.evidence_level in ("EXAMPLES", "CLAIMS_AND_EXAMPLES") for h in exact_hits for doc in h.documents):
        status_val: PatentStatus = "PRIOR_PATENT_EXEMPLIFIED"
    elif any(doc.is_pharma_relevant is True and doc.evidence_level in ("CLAIMS", "CLAIMS_AND_EXAMPLES") for h in exact_hits for doc in h.documents):
        status_val = "PRIOR_PATENT_CLAIMED"
    elif any(doc.source == "surechembl" and doc.is_pharma_relevant is not False for h in exact_hits for doc in h.documents):
        status_val = "EXACT_STRUCTURE_PATENT_MENTIONED"
    elif has_salt_stereo_pharma or any(doc.source == "surechembl" and doc.is_pharma_relevant is None for h in salt_or_stereo_hits for doc in h.documents):
        status_val = "SALT_OR_STEREO_PATENT_ONLY"
    elif any(doc.source == "pubchem_patent_xref" and doc.is_pharma_relevant is not False for h in exact_hits for doc in h.documents) or any(
        doc.source == "pubchem_patent_xref" and doc.is_pharma_relevant is None for h in salt_or_stereo_hits for doc in h.documents
    ):
        status_val = "PATENT_CROSS_REFERENCE_ONLY"
    elif any(h.pharma_patent_count > 0 or h.unknown_relevance_patent_count > 0 for h in analog_hits):
        status_val = "CLOSE_PATENT_ANALOG_ONLY"
    elif total_non_pharma > 0 and total_unknown == 0 and is_complete:
        status_val = "NON_PHARMA_PATENTS_ONLY"
    elif not is_complete:
        status_val = "INCOMPLETE_COVERAGE"
    else:
        status_val = "NO_PATENT_HITS_IN_SEARCHED_SOURCES"

    tier1_dates = [h.earliest_pharma_priority_date for h in (*exact_hits, *salt_or_stereo_hits) if h.earliest_pharma_priority_date is not None]
    all_dates = [h.earliest_pharma_priority_date for h in all_hits if h.earliest_pharma_priority_date is not None]
    earliest_pharma_date = min(tier1_dates) if tier1_dates else (min(all_dates) if all_dates else None)
    rel_t1 = [h for h in (*exact_hits, *salt_or_stereo_hits) if h.pharma_patent_count > 0 or h.unknown_relevance_patent_count > 0]
    rel_all = [h for h in all_hits if h.pharma_patent_count > 0 or h.unknown_relevance_patent_count > 0]
    pub_dates = [h.earliest_publication_date for h in (rel_t1 or rel_all or all_hits) if h.earliest_publication_date is not None]
    assignee_hits = [*exact_hits, *salt_or_stereo_hits] if (has_exact_pharma or has_salt_stereo_pharma) else all_hits
    return PatentPriorArtReport(
        query_smiles=raw_smiles,
        parent_inchikey=parent_ik,
        exact_stereo_inchikey=exact_stereo_ik,
        status=status_val,
        min_tanimoto=min_tanimoto,
        pharma_only_filter=pharma_only_filter,
        earliest_pharma_priority_date=earliest_pharma_date,
        earliest_publication_date=min(pub_dates) if pub_dates else None,
        top_assignees=_compute_top_assignees(assignee_hits if assignee_hits else all_hits, pharma_only=pharma_only_filter),
        exact_hits=exact_hits,
        salt_or_stereo_hits=salt_or_stereo_hits,
        analog_hits=analog_hits,
        non_pharma_hits=non_pharma_docs_dedup,
        non_pharma_patent_count=total_non_pharma,
        unknown_relevance_patent_count=total_unknown,
        cross_linked_bindingdb_patents=sorted(cross_linked_bdb),
        disclaimer=PATENT_DISCLAIMER,
        coverage=_CoverageManifest(
            sources_searched=["surechembl", "pubchem_patent_xref"],
            candidate_records=candidate_records,
            attempted_records=attempted_records,
            succeeded_records=succeeded_records,
            omitted_by_cap=omitted_by_cap,
            pagination_caps_hit=pagination_caps_hit,
            failed_queries=failed_queries,
            direct_evidence_complete=direct_complete,
            complete=is_complete,
            caveat=PATENT_COVERAGE_CAVEAT,
        ),
    )


def check_patent_prior_art(
    compound: str | _ChemicalIdentity,
    *,
    include_analogs: bool = True,
    min_tanimoto: float = 0.85,
    pharma_only_filter: bool = True,
    max_patents_per_compound: int = DEFAULT_MAX_PATENTS_PER_COMPOUND,
    max_candidate_structures: int = DEFAULT_MAX_CANDIDATE_STRUCTURES,
    existing_evidence: Sequence[_AssayEvidenceItem] | None = None,
    known_patent_ids: Iterable[str] | None = None,
    client: httpx.Client | None = None,
    cache: _LitmusCache | None = None,
    provider: DataProvider | None = None,
    retries: int = 3,
    base_backoff: float = 0.8,
) -> PatentPriorArtReport:
    """Check full-corpus patent prior art across SureChEMBL and PubChem Patent XRefs."""
    if not isinstance(compound, _ChemicalIdentity) and (not isinstance(compound, str) or not compound.strip()):
        raise ValueError("Compound query must be a non-empty string or ChemicalIdentity.")
    min_tanimoto = validate_finite_float(min_tanimoto, field_name="min_tanimoto", min_value=0.0, max_value=1.0, inclusive_min=False, inclusive_max=True)
    max_patents_per_compound = _validate_positive_int(max_patents_per_compound, field_name="max_patents_per_compound", min_value=1)
    max_candidate_structures = _validate_positive_int(max_candidate_structures, field_name="max_candidate_structures", min_value=1)
    retries = _validate_positive_int(retries, field_name="retries", min_value=1)
    base_backoff = validate_finite_float(base_backoff, field_name="base_backoff", min_value=0.0, inclusive_min=True)

    resolved_provider = provider if provider is not None else get_data_provider()
    custom_fn = getattr(resolved_provider, "check_patent_prior_art", None)
    if callable(custom_fn):
        delegated = custom_fn(
            compound, include_analogs=include_analogs, min_tanimoto=min_tanimoto, pharma_only_filter=pharma_only_filter,
            max_patents_per_compound=max_patents_per_compound, existing_evidence=existing_evidence, known_patent_ids=known_patent_ids,
        )
        return delegated if isinstance(delegated, PatentPriorArtReport) else PatentPriorArtReport.model_validate(delegated)

    if not resolved_provider.is_available() or not resolved_provider.uses_network:
        err = (
            f"Data provider {resolved_provider.name!r} is unavailable."
            if not resolved_provider.is_available()
            else f"Offline data provider {resolved_provider.name!r} does not implement patent prior-art lookup; outbound network queries blocked."
        )
        return PatentPriorArtReport(
            status="INCOMPLETE_COVERAGE", min_tanimoto=min_tanimoto, pharma_only_filter=pharma_only_filter,
            coverage=_CoverageManifest(
                sources_searched=[resolved_provider.name],
                failed_queries=[_FailedQueryRecord(source=resolved_provider.name, endpoint="patent_prior_art", error=err)],
                direct_evidence_complete=False, complete=False,
            ),
        )

    local_cache = cache or _LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    failed_queries: list[_FailedQueryRecord] = []
    pagination_caps_hit: list[str] = []
    try:
        raw_smiles, quarantine_sources, early_report = _resolve_patent_query_smiles(
            compound, sess=sess, local_cache=local_cache, min_tanimoto=min_tanimoto,
            pharma_only_filter=pharma_only_filter, failed_queries=failed_queries,
        )
        if early_report is not None or raw_smiles is None:
            return early_report  # type: ignore[return-value]
        is_multi_api, parent_smiles, parent_ik, raw_ik, exact_stereo_ik, query_is_salt, query_has_exact_stereo = _normalize_query_structure(raw_smiles)
        if is_multi_api:
            return PatentPriorArtReport(
                query_smiles=raw_smiles, status="QUARANTINED_MIXTURE", min_tanimoto=min_tanimoto,
                pharma_only_filter=pharma_only_filter, coverage=_CoverageManifest(sources_searched=quarantine_sources, complete=True),
            )
        bdb_norms, bdb_stems = _extract_bindingdb_patent_maps(existing_evidence, known_patent_ids)
        raw_hits_by_tier, c1, a1, s1, o1 = _discover_and_classify_surechembl_candidates(
            sess, local_cache, raw_smiles=raw_smiles, parent_smiles=parent_smiles, parent_ik=parent_ik, raw_ik=raw_ik,
            query_is_salt=query_is_salt, query_has_exact_single_stereo=query_has_exact_stereo, include_analogs=include_analogs,
            min_tanimoto=min_tanimoto, max_candidate_structures=max_candidate_structures, max_patents_per_compound=max_patents_per_compound,
            retries=retries, base_backoff=base_backoff, failed_queries=failed_queries, pagination_caps_hit=pagination_caps_hit,
        )
        c2, a2, s2, o2 = _fetch_and_merge_pubchem_patent_xrefs(
            sess, local_cache, raw_hits_by_tier, raw_smiles=raw_smiles, parent_smiles=parent_smiles, parent_ik=parent_ik,
            raw_ik=raw_ik, query_is_salt=query_is_salt, query_has_exact_single_stereo=query_has_exact_stereo,
            max_patents_per_compound=max_patents_per_compound, retries=retries, base_backoff=base_backoff,
            failed_queries=failed_queries, pagination_caps_hit=pagination_caps_hit,
        )
        return _assemble_patent_prior_art_report(
            raw_hits_by_tier, raw_smiles=raw_smiles, parent_ik=parent_ik, exact_stereo_ik=exact_stereo_ik,
            min_tanimoto=min_tanimoto, pharma_only_filter=pharma_only_filter, bdb_norms=bdb_norms, bdb_stems=bdb_stems,
            candidate_records=c1 + c2, attempted_records=a1 + a2, succeeded_records=s1 + s2, omitted_by_cap=o1 + o2,
            pagination_caps_hit=pagination_caps_hit, failed_queries=failed_queries,
        )
    finally:
        if own_client:
            sess.close()


def _read_patent_batch_file(
    input_path: Path,
    *,
    smiles_col: str | None = None,
    name_col: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read `.csv`, `.tsv`, `.smi`, `.sdf`, `.sdf.gz`, or `.parquet` batch input via `chem/io.py`."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in (".smi", ".smiles"):
        if name_col is not None and name_col.lower() != "name":
            raise ValueError("Use --name-col name to look up .smi titles as chemical names.")
        rows: list[dict[str, Any]] = []
        for line in input_path.read_text(encoding="utf-8-sig").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=1)
            smi = parts[0]
            nm = parts[1] if len(parts) > 1 else ""
            if nm.startswith("|"):
                block, end, tail = nm[1:].partition("|")
                if not end:
                    raise ValueError(f"Unterminated CXSMILES block on row {len(rows) + 1}.")
                smi += f" |{block}|"
                nm = tail.strip()
            rows.append(
                {
                    "query": smi if smi.lower().startswith("smiles:") else f"smiles:{smi}",
                    "local_label": nm or None,
                    "source_fields": {"smiles": smi, "name": nm},
                    "structure_warnings": [],
                }
            )
        return rows, ["smiles", "name"]

    raw_rows, headers = read_tabular_records(input_path)
    if not is_sdf_path(input_path):
        validate_unique_case_insensitive_keys(headers, str(input_path))

    if is_sdf_path(input_path):
        if name_col is not None:
            matched_n, _ = select_first_alias_value(
                {h: h for h in headers}, (), explicit_key=name_col
            )
            if matched_n is None:
                raise ValueError(f"Specified --name-col {name_col!r} not found in {headers}.")
        parsed_sdf: list[dict[str, Any]] = []
        for raw_row in raw_rows:
            smi_val = str(raw_row.get("smiles") or "").strip()
            _, lbl_val = select_first_alias_value(
                raw_row, _BATCH_LABEL_ALIASES, explicit_key=name_col
            )
            sw_raw = str(raw_row.get("_structure_warnings") or "").strip()
            sw_list = [s.strip() for s in sw_raw.split(" | ") if s.strip()] if sw_raw else []
            src_fields = {
                str(k): str(v or "")
                for k, v in raw_row.items()
                if k != "_structure_warnings"
            }
            parsed_sdf.append(
                {
                    "query": f"smiles:{smi_val}" if smi_val else "",
                    "local_label": lbl_val or None,
                    "source_fields": src_fields,
                    "structure_warnings": sw_list,
                }
            )
        return parsed_sdf, headers

    probe_headers = {h: h for h in headers}
    q_col, _ = select_first_alias_value(
        probe_headers, _BATCH_QUERY_ALIASES, explicit_key=smiles_col
    )
    if q_col is None:
        raise ValueError(
            f"Could not locate compound/SMILES column in {input_path} (headers={headers}; pass --smiles-col)."
        )
    n_col: str | None = None
    if name_col is not None:
        n_col, _ = select_first_alias_value(probe_headers, (), explicit_key=name_col)
        if n_col is None:
            raise ValueError(f"Specified --name-col {name_col!r} not found in {headers}.")
    else:
        n_col, _ = select_first_alias_value(probe_headers, _BATCH_LABEL_ALIASES)

    structural = smiles_col is not None or q_col.strip().lower() in {
        "smiles",
        "canonical_smiles",
        "isomeric_smiles",
        "litmus_smiles",
    }
    parsed_tab: list[dict[str, Any]] = []
    for raw_row in raw_rows:
        q_val = str(raw_row.get(q_col) or "").strip()
        lbl_val = str(raw_row.get(n_col) or "").strip() if n_col else ""
        if structural and q_val and not q_val.lower().startswith("smiles:"):
            q_formatted = f"smiles:{q_val}"
        else:
            q_formatted = q_val
        parsed_tab.append(
            {
                "query": q_formatted,
                "local_label": lbl_val or None,
                "source_fields": {str(k): str(v or "") for k, v in raw_row.items()},
                "structure_warnings": [],
            }
        )
    return parsed_tab, headers


_PATENT_STATUS_TO_ROLLUP: dict[str, str] = {
    "PRIOR_PATENT_EXEMPLIFIED": "prior_patent_exemplified",
    "PRIOR_PATENT_CLAIMED": "prior_patent_claimed",
    "EXACT_STRUCTURE_PATENT_MENTIONED": "exact_structure_patent_mentioned",
    "PATENT_CROSS_REFERENCE_ONLY": "patent_cross_reference_only",
    "SALT_OR_STEREO_PATENT_ONLY": "salt_or_stereo_patent_only",
    "CLOSE_PATENT_ANALOG_ONLY": "close_patent_analog_only",
    "NON_PHARMA_PATENTS_ONLY": "non_pharma_patents_only",
    "NO_PATENT_HITS_IN_SEARCHED_SOURCES": "no_patent_hits",
    "QUARANTINED_MIXTURE": "quarantined_mixture",
}


def _make_patent_incomplete_report(
    row_idx: int,
    err_msg: str,
    *,
    min_tanimoto: float,
    pharma_only_filter: bool,
) -> PatentPriorArtReport:
    return PatentPriorArtReport(
        status="INCOMPLETE_COVERAGE",
        min_tanimoto=min_tanimoto,
        pharma_only_filter=pharma_only_filter,
        coverage=_CoverageManifest(
            failed_queries=[
                _FailedQueryRecord(
                    source="input_validation",
                    endpoint=f"row_{row_idx + 1}",
                    error=err_msg,
                )
            ],
            direct_evidence_complete=False,
            complete=False,
            caveat=PATENT_COVERAGE_CAVEAT,
        ),
    )


def _parse_patent_batch_entry(
    entry: str | _ChemicalIdentity | dict[str, Any],
) -> tuple[str | _ChemicalIdentity | None, str, str | None, dict[str, str], list[str], str | None]:
    if isinstance(entry, dict):
        raw_lbl = (
            entry.get("local_label")
            if entry.get("local_label") is not None
            else entry.get("id")
        )
        local_lbl = (
            None
            if (raw_lbl is None or isinstance(raw_lbl, bool))
            else (str(raw_lbl).strip() or None)
        )
        raw_src = entry.get("source_fields")
        if raw_src is not None and not isinstance(raw_src, dict):
            return None, "", local_lbl, {}, [], "invalid_source_fields_type"
        src_fields = {
            str(k): ("" if v is None else str(v))
            for k, v in (raw_src if raw_src is not None else entry).items()
            if k not in ("source_fields", "structure_warnings")
        }
        raw_sw = entry.get("structure_warnings")
        if raw_sw is not None and not isinstance(raw_sw, (list, tuple)):
            return None, "", local_lbl, src_fields, [], "invalid_structure_warnings_type"
        sw_list = [str(w) for w in (raw_sw or []) if w]
        raw_q: Any = None
        for qk in ("query", "compound", "smiles"):
            if qk in entry and entry[qk] is not None:
                raw_q = entry[qk]
                break
        if raw_q is None:
            return None, "", local_lbl, src_fields, sw_list, "empty_compound_query"
        if isinstance(raw_q, _ChemicalIdentity):
            return raw_q, raw_q.query or raw_q.raw_smiles, local_lbl, src_fields, sw_list, None
        if isinstance(raw_q, str):
            q_display = raw_q.strip()
            if not q_display:
                return None, "", local_lbl, src_fields, sw_list, "empty_compound_query"
            return q_display, q_display, local_lbl, src_fields, sw_list, None
        return (
            None,
            "",
            local_lbl,
            src_fields,
            sw_list,
            f"invalid_compound_query_type:{type(raw_q).__name__}",
        )
    if isinstance(entry, _ChemicalIdentity):
        return entry, entry.query or entry.raw_smiles, entry.display_name or None, {}, [], None
    if isinstance(entry, str):
        q_display = entry.strip()
        if not q_display:
            return None, "", None, {}, [], "empty_compound_query"
        return q_display, q_display, None, {}, [], None
    return None, "", None, {}, [], f"invalid_compound_query_type:{type(entry).__name__}"


def _summarize_patent_batch_item(
    row_idx: int,
    q_display: str,
    local_lbl: str | None,
    src_fields: dict[str, str],
    sw_list: list[str],
    rep: PatentPriorArtReport,
    err_msg: str | None,
    rollup: dict[str, int],
) -> BatchPatentItemResult:
    st = rep.status
    rollup[_PATENT_STATUS_TO_ROLLUP.get(st, "incomplete_coverage")] += 1
    return BatchPatentItemResult(
        row_index=row_idx,
        input_query=q_display,
        local_label=local_lbl,
        extra_fields=src_fields,
        structure_warnings=sw_list,
        status=st,
        pharma_patent_hits=count_unique_pharma_patents(rep),
        non_pharma_patent_hits=rep.non_pharma_patent_count,
        earliest_pharma_priority_date=rep.earliest_pharma_priority_date,
        earliest_publication_date=rep.earliest_publication_date,
        top_assignees=list(rep.top_assignees),
        coverage_complete=rep.coverage.complete,
        error=err_msg,
        report=rep,
    )


def check_patent_prior_art_batch(
    rows: Sequence[str | _ChemicalIdentity | dict[str, Any]],
    *,
    include_analogs: bool = True,
    min_tanimoto: float = 0.85,
    pharma_only_filter: bool = True,
    max_patents_per_compound: int = DEFAULT_MAX_PATENTS_PER_COMPOUND,
    client: httpx.Client | None = None,
    cache: _LitmusCache | None = None,
    provider: DataProvider | None = None,
) -> BatchPatentPriorArtReport:
    """Evaluate patent prior art across a batch of compounds without aborting on per-row errors."""
    if isinstance(rows, (str, bytes, bytearray, dict)) or not isinstance(rows, Sequence):
        raise ValueError(  # noqa: TRY004
            "rows must be a sequence of compound queries or record dicts, not a bare string/bytes/dict."
        )
    min_tanimoto = validate_finite_float(
        min_tanimoto,
        field_name="min_tanimoto",
        min_value=0.0,
        max_value=1.0,
        inclusive_min=False,
        inclusive_max=True,
    )
    max_patents_per_compound = _validate_positive_int(
        max_patents_per_compound, field_name="max_patents_per_compound", min_value=1
    )
    local_cache = cache or _LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)

    rollup: dict[str, int] = {
        "total": len(rows),
        "prior_patent_exemplified": 0,
        "prior_patent_claimed": 0,
        "exact_structure_patent_mentioned": 0,
        "patent_cross_reference_only": 0,
        "salt_or_stereo_patent_only": 0,
        "close_patent_analog_only": 0,
        "non_pharma_patents_only": 0,
        "no_patent_hits": 0,
        "quarantined_mixture": 0,
        "incomplete_coverage": 0,
    }
    items: list[BatchPatentItemResult] = []
    try:
        for idx, entry in enumerate(rows):
            compound_arg, q_display, local_lbl, src_fields, sw_list, parse_err = (
                _parse_patent_batch_entry(entry)
            )
            if parse_err is not None or compound_arg is None:
                err_rep = _make_patent_incomplete_report(
                    idx,
                    parse_err or "empty_compound_query",
                    min_tanimoto=min_tanimoto,
                    pharma_only_filter=pharma_only_filter,
                )
                rollup["incomplete_coverage"] += 1
                items.append(
                    BatchPatentItemResult(
                        row_index=idx,
                        input_query=q_display,
                        local_label=local_lbl,
                        extra_fields=src_fields,
                        structure_warnings=sw_list,
                        status="INCOMPLETE_COVERAGE",
                        coverage_complete=False,
                        error=parse_err or "empty_compound_query",
                        report=err_rep,
                    )
                )
                continue

            try:
                rep = check_patent_prior_art(
                    compound_arg,
                    include_analogs=include_analogs,
                    min_tanimoto=min_tanimoto,
                    pharma_only_filter=pharma_only_filter,
                    max_patents_per_compound=max_patents_per_compound,
                    client=sess,
                    cache=local_cache,
                    provider=provider,
                )
                err_msg: str | None = None
            except ValueError as exc:
                err_msg = str(exc)
                rep = _make_patent_incomplete_report(
                    idx,
                    err_msg,
                    min_tanimoto=min_tanimoto,
                    pharma_only_filter=pharma_only_filter,
                )
            items.append(
                _summarize_patent_batch_item(
                    idx, q_display, local_lbl, src_fields, sw_list, rep, err_msg, rollup
                )
            )

        return BatchPatentPriorArtReport(
            total=len(rows),
            min_tanimoto=min_tanimoto,
            pharma_only_filter=pharma_only_filter,
            rollup=rollup,
            disclaimer=PATENT_DISCLAIMER,
            items=items,
        )
    finally:
        if own_client:
            sess.close()


def _render_single_patent_report(report: PatentPriorArtReport) -> None:
    status_color = {
        "PRIOR_PATENT_EXEMPLIFIED": "bold red",
        "PRIOR_PATENT_CLAIMED": "bold yellow",
        "EXACT_STRUCTURE_PATENT_MENTIONED": "yellow",
        "PATENT_CROSS_REFERENCE_ONLY": "cyan",
        "SALT_OR_STEREO_PATENT_ONLY": "yellow",
        "CLOSE_PATENT_ANALOG_ONLY": "yellow",
        "NON_PHARMA_PATENTS_ONLY": "cyan",
        "NO_PATENT_HITS_IN_SEARCHED_SOURCES": "green",
        "QUARANTINED_MIXTURE": "bold yellow",
        "INCOMPLETE_COVERAGE": "magenta",
    }.get(report.status, "white")

    pharma_total = count_unique_pharma_patents(report)
    assignees_txt = ", ".join(report.top_assignees) if report.top_assignees else "-"
    console.print(
        Panel(
            f"[{status_color}]STATUS: {report.status}[/{status_color}]\n"
            f"[bold]Parent InChIKey:[/bold] {report.parent_inchikey or '-'} | "
            f"[bold]Exact Stereo InChIKey:[/bold] {report.exact_stereo_inchikey or '-'}\n"
            f"[bold]Unique Pharma Patents:[/bold] {pharma_total} | "
            f"[bold]Non-Pharma Patents:[/bold] {report.non_pharma_patent_count} | "
            f"[bold]Unknown Relevance:[/bold] {report.unknown_relevance_patent_count}\n"
            f"[bold]Earliest Pharma Priority Date:[/bold] {report.earliest_pharma_priority_date or '-'} | "
            f"[bold]Earliest Publication Date:[/bold] {report.earliest_publication_date or '-'}\n"
            f"[bold]Top Assignees:[/bold] {assignees_txt}\n"
            f"[bold]Tier Counts (Compounds):[/bold] exact={len(report.exact_hits)} | "
            f"salt/stereo={len(report.salt_or_stereo_hits)} | "
            f"analogs(>={report.min_tanimoto:.2f})={len(report.analog_hits)}\n"
            f"[dim]{report.disclaimer}[/dim]",
            title="litmus-bio Patent Prior-Art Signal",
        )
    )

    shown_docs: list[tuple[str, str, PatentDocumentRef]] = []
    for hit in (*report.exact_hits, *report.salt_or_stereo_hits, *report.analog_hits):
        for doc in hit.documents:
            if report.pharma_only_filter and doc.is_pharma_relevant is not True:
                continue
            shown_docs.append((hit.match_tier, hit.surechembl_id or hit.inchikey[:14], doc))

    if shown_docs:
        tbl = Table(title=f"Patent Documents ({len(shown_docs)} shown)")
        tbl.add_column("Patent ID", no_wrap=True)
        tbl.add_column("Tier")
        tbl.add_column("Compound")
        tbl.add_column("Date")
        tbl.add_column("Evidence")
        tbl.add_column("Assignee")
        tbl.add_column("Pharma")
        tbl.add_column("Title")
        for tier, comp_lbl, doc in shown_docs[:25]:
            date_lbl = (
                f"{doc.priority_date} (prio)"
                if doc.priority_date
                else (f"{doc.publication_date} (pub)" if doc.publication_date else "-")
            )
            pharma_lbl = (
                "yes"
                if doc.is_pharma_relevant is True
                else ("no" if doc.is_pharma_relevant is False else "unknown")
            )
            tbl.add_row(
                doc.patent_id,
                tier,
                comp_lbl,
                date_lbl,
                doc.evidence_level,
                (doc.applicant_or_assignee or "-")[:28],
                pharma_lbl,
                (doc.title or "-")[:48],
            )
        console.print(tbl)

    cov = report.coverage
    console.print(
        f"[dim]CoverageManifest: complete={cov.complete} | sources={cov.sources_searched} | "
        f"omitted_by_cap={cov.omitted_by_cap} | failed_queries={len(cov.failed_queries)}[/dim]"
    )


def patents_cmd(
    compound: Annotated[
        str | None,
        typer.Option("--compound", "-c", help="Single compound SMILES, InChIKey, ChEMBL ID, CID, or name."),
    ] = None,
    input_file: Annotated[
        Path | None,
        typer.Option("--input", "-i", help="Batch hit-list file (.csv, .tsv, .smi, .sdf, .sdf.gz, or .parquet)."),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output CSV path (batch mode) or JSON file path."),
    ] = None,
    smiles_col: Annotated[
        str | None,
        typer.Option("--smiles-col", help="Structure/compound column override for tabular batch files."),
    ] = None,
    name_col: Annotated[
        str | None,
        typer.Option("--name-col", help="Optional label column for display in batch mode."),
    ] = None,
    min_tanimoto: Annotated[
        float,
        typer.Option("--min-tanimoto", help="Minimum local RDKit Morgan r=2 Tanimoto for Tier 2 analogs."),
    ] = 0.85,
    no_analogs: Annotated[
        bool,
        typer.Option("--no-analogs", help="Skip Tier 2 close-analog patent similarity search."),
    ] = False,
    include_non_pharma: Annotated[
        bool,
        typer.Option("--include-non-pharma", help="Include non-pharma industrial patents in document tables and top assignees."),
    ] = False,
    max_patents: Annotated[
        int,
        typer.Option("--max-patents", help="Maximum patent documents fetched per matched structure."),
    ] = DEFAULT_MAX_PATENTS_PER_COMPOUND,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict Pydantic JSON schema to stdout."),
    ] = False,
) -> None:
    """Check full-corpus patent prior art via SureChEMBL and PubChem Patent XRefs (non-FTO signal).

    Note: SureChEMBL structure queries transmit the full SMILES (including submitted salt/counterion
    structures when applicable); PubChem Patent XRef queries transmit the InChIKey.
    """
    if (compound is None) == (input_file is None):
        raise typer.BadParameter("Specify exactly one of --compound or --input.")
    try:
        min_tanimoto = validate_finite_float(
            min_tanimoto,
            field_name="--min-tanimoto",
            min_value=0.0,
            max_value=1.0,
            inclusive_min=False,
            inclusive_max=True,
        )
        max_patents = _validate_positive_int(
            max_patents, field_name="--max-patents", min_value=1
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    pharma_only = not include_non_pharma

    if compound is not None:
        with _patent_spinner(
            "Querying SureChEMBL & PubChem Patent XRefs...",
            as_json=as_json,
        ):
            try:
                report = check_patent_prior_art(
                    compound,
                    include_analogs=not no_analogs,
                    min_tanimoto=min_tanimoto,
                    pharma_only_filter=pharma_only,
                    max_patents_per_compound=max_patents,
                )
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc

        if output_file is not None:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

        if as_json:
            typer.echo(report.model_dump_json(indent=2))
            return

        _render_single_patent_report(report)
        return

    assert input_file is not None
    try:
        parsed_rows, orig_headers = _read_patent_batch_file(
            input_file,
            smiles_col=smiles_col,
            name_col=name_col,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if is_parquet_path(input_file) and not orig_headers:
        raise typer.BadParameter(f"Input file {input_file} has no columns.")

    with _patent_spinner(
        f"Checking SureChEMBL & PubChem Patent XRefs across {len(parsed_rows)} compound(s)...",
        as_json=as_json,
    ):
        batch_report = check_patent_prior_art_batch(
            parsed_rows,
            include_analogs=not no_analogs,
            min_tanimoto=min_tanimoto,
            pharma_only_filter=pharma_only,
            max_patents_per_compound=max_patents,
        )

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        patent_cols = [
            "litmus_patent_status",
            "litmus_pharma_patent_hits",
            "litmus_non_pharma_patent_hits",
            "litmus_earliest_pharma_priority_date",
            "litmus_earliest_publication_date",
            "litmus_top_assignees",
            "litmus_exact_patent_compounds",
            "litmus_salt_or_stereo_patent_compounds",
            "litmus_analog_patent_compounds",
            "litmus_patent_coverage_complete",
            "litmus_patent_disclaimer",
        ]
        fieldnames = list(orig_headers) + [c for c in patent_cols if c not in orig_headers]
        with output_file.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in batch_report.items:
                out_row = {h: item.extra_fields.get(h, "") for h in orig_headers}
                out_row.update(
                    {
                        "litmus_patent_status": item.status,
                        "litmus_pharma_patent_hits": item.pharma_patent_hits,
                        "litmus_non_pharma_patent_hits": item.non_pharma_patent_hits,
                        "litmus_earliest_pharma_priority_date": item.earliest_pharma_priority_date or "",
                        "litmus_earliest_publication_date": item.earliest_publication_date or "",
                        "litmus_top_assignees": "; ".join(item.top_assignees),
                        "litmus_exact_patent_compounds": len(item.report.exact_hits),
                        "litmus_salt_or_stereo_patent_compounds": len(item.report.salt_or_stereo_hits),
                        "litmus_analog_patent_compounds": len(item.report.analog_hits),
                        "litmus_patent_coverage_complete": item.coverage_complete,
                        "litmus_patent_disclaimer": item.report.disclaimer,
                    }
                )
                writer.writerow(out_row)

    if as_json:
        typer.echo(batch_report.model_dump_json(indent=2))
        return

    r = batch_report.rollup
    console.print(
        Panel(
            f"[bold]Total Compounds:[/bold] {r.get('total', 0)} | "
            f"[bold red]Exact Patent Exemplified:[/bold red] {r.get('prior_patent_exemplified', 0)} | "
            f"[bold yellow]Exact Patent Claimed:[/bold yellow] {r.get('prior_patent_claimed', 0)} | "
            f"[yellow]Exact Mentioned:[/yellow] {r.get('exact_structure_patent_mentioned', 0)} | "
            f"[cyan]Cross-Ref Only:[/cyan] {r.get('patent_cross_reference_only', 0)}\n"
            f"[yellow]Salt/Stereo Only:[/yellow] {r.get('salt_or_stereo_patent_only', 0)} | "
            f"[yellow]Close Analog Only:[/yellow] {r.get('close_patent_analog_only', 0)} | "
            f"[cyan]Non-Pharma Only:[/cyan] {r.get('non_pharma_patents_only', 0)}\n"
            f"[green]No Patent Hits:[/green] {r.get('no_patent_hits', 0)} | "
            f"[bold yellow]Quarantined Mixture:[/bold yellow] {r.get('quarantined_mixture', 0)} | "
            f"[magenta]Incomplete Coverage:[/magenta] {r.get('incomplete_coverage', 0)}"
            + (f"\n[dim]Wrote patent CSV: {output_file}[/dim]" if output_file is not None else "")
            + f"\n[dim]{batch_report.disclaimer}[/dim]",
            title="litmus-bio Batch Patent Prior-Art Triage",
        )
    )
    tbl = Table(title=f"Patent Prior-Art Summary ({len(batch_report.items)})")
    tbl.add_column("#", justify="right")
    tbl.add_column("Compound")
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Pharma Patents", justify="right")
    tbl.add_column("Non-Pharma", justify="right")
    tbl.add_column("Earliest Priority")
    tbl.add_column("Earliest Pub")
    tbl.add_column("Top Assignee")
    tbl.add_column("Complete")
    for item in batch_report.items[:50]:
        tbl.add_row(
            str(item.row_index + 1),
            (item.local_label or item.input_query)[:32],
            item.status,
            str(item.pharma_patent_hits),
            str(item.non_pharma_patent_hits),
            item.earliest_pharma_priority_date or "-",
            item.earliest_publication_date or "-",
            (item.top_assignees[0] if item.top_assignees else "-")[:26],
            "yes" if item.coverage_complete else "no",
        )
    console.print(tbl)
