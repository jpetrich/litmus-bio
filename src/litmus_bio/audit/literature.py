"""Upstream literature notices, PubPeer commentary, and ICLAC cell-line provenance auditing.

Evaluates backing references and assay cell-line annotations across:
1. Crossref REST API (including integrated Retraction Watch notices, expressions of concern,
   and publisher corrections/errata).
2. PubPeer post-publication peer commentary counts and links (fail-closed on rate limits,
   missing credentials, or network errors — errors are never cached as zero comments).
3. Bundled ICLAC Register of Misidentified Cell Lines (`iclac_register.json`) with short-alias
   collision protection (`<= 3`-character aliases match structured cell-line fields only).
4. Opt-in isolated subprocess forensic adapters (`--deep-forensics`) in `audit/forensics.py`.

All outputs report bibliographic record status or automated anomalies requiring human review of
primary data, and never emit verdicts of misconduct. Only public bibliographic/target identifiers
(DOIs, PMIDs, ChEMBL document/assay IDs, PubChem AIDs, PDB IDs, UniProt accessions) are sent over
the network; chemical structures (SMILES, InChIKeys) and local sample labels never leave the host.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import importlib.resources
import inspect
import json
import numbers
import os
import re
import sqlite3
import sys
import time
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.audit.attribution import (
    classify_crossref_update_kind,
    validate_europepmc_med_row,
)
from litmus_bio.audit.bindingdb import fetch_bindingdb_ligands_for_uniprot
from litmus_bio.audit.forensics import EUROPEPMC_REST_BASE, screen_papers_deep_forensics
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CellLineFlag,
    CoverageManifest,
    FailedQueryRecord,
    ForensicAnomalyFlag,
    IntegrityStatus,
    LiteratureIntegrityReport,
    PaperIntegrityRecord,
    PdbCoCrystalHit,
)
from litmus_bio.audit.provenance import CURATED_TARGET_AIDS, _resolve_target_metadata
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    CHEMBL_BASE,
    HTTP_TIMEOUT_SEC,
    PUBCHEM_BASE,
    RCSB_GRAPHQL_URL,
    RCSB_SEARCH_URL,
    USER_AGENT,
    http_get_json_resilient,
    http_post_json_resilient,
    validate_finite_float,
    validate_iso_date,
)
from litmus_bio.providers import get_data_provider

CROSSREF_WORKS_BASE = "https://api.crossref.org/works"
DEFAULT_PUBPEER_URL = "https://pubpeer.com/v3/publications"

CROSSREF_CACHE_NAMESPACE = "lit_crossref_v5"
PUBPEER_CACHE_NAMESPACE = "lit_pubpeer_v3"
CHEMBL_DOC_CACHE_NAMESPACE = "lit_chembl_doc_v4"
CHEMBL_ASSAY_CACHE_NAMESPACE = "lit_chembl_assay_v4"
PUBCHEM_AID_XREF_CACHE_NAMESPACE = "lit_pubchem_aid_xref_v3"
RCSB_CITATION_CACHE_NAMESPACE = "lit_rcsb_citation_v2"
PMID_TO_DOI_CACHE_NAMESPACE = "lit_pmid_to_doi_v3"

CROSSREF_CLEAN_TTL = timedelta(days=30)
PUBPEER_TTL = timedelta(days=7)
EMPTY_CITATION_TTL = timedelta(days=7)

BINDINGDB_DATASET_DOI_PREFIX = "10.7270/"

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|(?P<bare>(?:dx\.)?doi\.org/)|doi\s*:\s*)",
    flags=re.IGNORECASE,
)
_DOI_VALID_RE = re.compile(r"\A10\.[0-9]{4,9}/\S+\Z")
_PMID_PREFIX_RE = re.compile(
    r"^(?:https?://pubmed\.ncbi\.nlm\.nih\.gov/|pmid\s*:\s*)",
    flags=re.IGNORECASE,
)
_PUBCHEM_AID_RE = re.compile(r"\A(?:AID\s*:\s*)?([0-9]+)\Z", flags=re.IGNORECASE)
_CHEMBL_ID_RE = re.compile(r"\ACHEMBL[0-9]+\Z", flags=re.IGNORECASE)
_TRAILING_CELL_SUFFIX_RE = re.compile(
    r"\s+(?:cell\s+lines?|cells?)\s*$",
    flags=re.IGNORECASE,
)
_CATALOG_CODE_RE = re.compile(r"^(?:CCL|HTB|CRL|ATCC)[-\s]?\d+$", flags=re.IGNORECASE)
_RESIDUE_LIKE_COLLAPSED_RE = re.compile(r"^[a-z]\d+[a-z]?$")

_RCSB_PRIMARY_CITATION_GQL = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_primary_citation {
      pdbx_database_id_DOI
      pdbx_database_id_PubMed
      title
      rcsb_journal_abbrev
      year
    }
  }
}
"""

_STATUS_SEVERITY_ORDER: tuple[IntegrityStatus, ...] = (
    "RETRACTED",
    "EXPRESSION_OF_CONCERN",
    "FORENSIC_ANOMALY_NEEDS_REVIEW",
    "PUBPEER_FLAGGED",
    "MISIDENTIFIED_CELL_LINE",
    "CORRECTED",
    "INCOMPLETE_COVERAGE",
    "CLEAN_NO_FLAGS",
)
_SEVERITY_RANK: dict[IntegrityStatus, int] = {
    st: idx for idx, st in enumerate(_STATUS_SEVERITY_ORDER)
}

# Pure-alphabetic cell-line aliases that collide with common English prose or author surnames
# unless accompanied by explicit uppercase cell-line context in free text.
_PROSE_AMBIGUOUS_ALIASES: frozenset[str] = frozenset({"wish", "chang"})

_ICLAC_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}

console = Console()

__all__ = [
    "BINDINGDB_DATASET_DOI_PREFIX",
    "CROSSREF_CACHE_NAMESPACE",
    "CROSSREF_WORKS_BASE",
    "DEFAULT_PUBPEER_URL",
    "PUBPEER_CACHE_NAMESPACE",
    "CellLineFlag",
    "ForensicAnomalyFlag",
    "IntegrityStatus",
    "LiteratureIntegrityReport",
    "PaperIntegrityRecord",
    "audit_lit_cmd",
    "audit_literature",
    "has_pubpeer_devkey",
    "is_bindingdb_dataset_doi",
    "load_iclac_register",
    "match_cell_line_against_iclac",
    "normalize_doi",
    "normalize_pmid",
    "query_crossref_work",
    "query_pubpeer_publication",
    "resolve_iclac_register_path",
]


@contextlib.contextmanager
def _stderr_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    """Render an interactive status spinner on stderr only when `--json` is False and TTY active."""
    if as_json or not sys.stderr.isatty():
        yield
        return
    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def _collapse_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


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


def _validate_non_str_sequence(value: Any, *, field_name: str) -> None:
    """Reject bare strings, bytes, or non-iterables where a sequence of items is expected."""
    if isinstance(value, (str, bytes, bytearray)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{field_name} must be a sequence of items, not a bare string/bytes.")


def is_bindingdb_dataset_doi(raw_doi: str | None) -> bool:
    """Return True if `raw_doi` is BindingDB's generic `10.7270/<suffix>` DataCite dataset DOI."""
    if not isinstance(raw_doi, str):
        return False
    cleaned = raw_doi.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return False
    if cleaned.upper().startswith("US_PATENT_BDB:10.7270/"):
        suffix = cleaned.split("10.7270/", 1)[1].rstrip(". \t\r\n")
        return bool(suffix) and not any(ch.isspace() for ch in suffix)
    text = cleaned
    for _ in range(2):
        text = _DOI_PREFIX_RE.sub("", text).strip()
    stripped = text.rstrip(". \t\r\n").lower()
    return stripped.startswith(BINDINGDB_DATASET_DOI_PREFIX) and bool(_DOI_VALID_RE.match(stripped))


def normalize_doi(raw_doi: str | None) -> str | None:
    """Normalize a DOI string (lowercased, URL/prefix stripped) or return None if invalid."""
    if not isinstance(raw_doi, str):
        return None
    text = raw_doi.strip()
    if not text or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return None
    # Strip repeated prefixes such as "DOI: https://doi.org/10.1000/xyz"
    for _ in range(2):
        text = _DOI_PREFIX_RE.sub("", text).strip()
    # Preserve semicolons and commas inside Wiley SICI DOIs; strip only trailing periods/whitespace.
    text = text.rstrip(". \t\r\n")
    low = text.lower()
    if not _DOI_VALID_RE.match(low):
        return None
    return low


def normalize_pmid(raw_pmid: str | int | None) -> str | None:
    """Normalize a PubMed identifier to canonical positive ASCII decimal digits or return None."""
    if raw_pmid is None or isinstance(raw_pmid, bool):
        return None
    if isinstance(raw_pmid, int):
        return str(raw_pmid) if raw_pmid > 0 else None
    if not isinstance(raw_pmid, str):
        return None
    text = raw_pmid.strip()
    if not text:
        return None
    for _ in range(2):
        text = _PMID_PREFIX_RE.sub("", text).strip()
    text = text.rstrip("/")
    if not text or not (text.isascii() and text.isdigit()):
        return None
    val = int(text)
    if val <= 0:
        return None
    return str(val)


def _parse_optional_doi(
    raw: Any,
    *,
    allow_bindingdb: bool = True,
) -> tuple[str | None, bool]:
    """Three-valued DOI parser returning `(normalized_doi, is_malformed)`."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, False
    if not isinstance(raw, str):
        return None, True
    if allow_bindingdb and is_bindingdb_dataset_doi(raw):
        return None, False
    nd = normalize_doi(raw)
    if nd is not None:
        return nd, False
    return None, True


def _parse_optional_pmid(raw: Any) -> tuple[str | None, bool]:
    """Three-valued PMID parser returning `(normalized_pmid, is_malformed)`."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, False
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        return None, True
    np = normalize_pmid(raw)
    if np is not None:
        return np, False
    return None, True


def _parse_optional_chembl_id(raw: Any) -> tuple[str | None, bool]:
    """Three-valued ChEMBL ID parser returning `(normalized_chembl_id, is_malformed)`."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None, False
    if not isinstance(raw, str):
        return None, True
    up = raw.strip().upper()
    if _CHEMBL_ID_RE.match(up):
        return up, False
    return None, True


def _clean_optional_str(raw: Any) -> str | None:
    return raw.strip() or None if isinstance(raw, str) else None


def _parse_optional_year(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    yr: int | None = None
    if isinstance(raw, int):
        yr = raw
    elif isinstance(raw, str):
        s = raw.strip()
        if s.isascii() and s.isdigit():
            yr = int(s)
    if yr is not None and 1800 <= yr <= 2100:
        return yr
    return None


def _parse_iso_timestamp(ts_raw: Any) -> datetime | None:
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        return None
    ts = ts_raw.strip()
    if ts.endswith(("Z", "z")):
        ts = ts[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _is_valid_iso_timestamp(ts_raw: Any) -> bool:
    return _parse_iso_timestamp(ts_raw) is not None


def _is_readonly_sqlite_error(cache: Any, exc: sqlite3.OperationalError) -> bool:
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


def _cache_set_best_effort(
    cache: Any,
    namespace: str,
    cache_key: str,
    payload: Any,
) -> bool:
    """Write `payload` to `cache`, ignoring ONLY read-only SQLite errors (never locked DBs).

    Returns True if persisted to `cache`, False if skipped because the SQLite cache is read-only.
    """
    try:
        cache.set_json(namespace, cache_key, payload)
        return True
    except sqlite3.OperationalError as exc:
        if _is_readonly_sqlite_error(cache, exc):
            return False
        raise


def _cache_evict_best_effort(cache: Any, namespace: str, cache_key: str) -> None:
    """Best-effort eviction of a corrupt/expired kv_cache row (safe on read-only DBs & mocks)."""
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


class _RefreshBypassCache:
    """LitmusCache proxy with read-only SQLite write fallback and optional refresh read bypass."""

    def __init__(self, backing: LitmusCache, *, bypass_reads: bool = True) -> None:
        self._backing = backing
        self._bypass_reads = bypass_reads
        self._written_keys: set[tuple[str, str]] = set()
        self._mem_fallback: dict[tuple[str, str], Any] = {}

    def get_json(self, namespace: str, cache_key: str) -> Any | None:
        key = (namespace, cache_key)
        if key in self._mem_fallback:
            return copy.deepcopy(self._mem_fallback[key])
        if self._bypass_reads and key not in self._written_keys:
            return None
        return self._backing.get_json(namespace, cache_key)

    def set_json(self, namespace: str, cache_key: str, payload: Any) -> None:
        key = (namespace, cache_key)
        if _cache_set_best_effort(self._backing, namespace, cache_key, payload):
            self._written_keys.add(key)
            self._mem_fallback.pop(key, None)
        else:
            self._written_keys.discard(key)
            self._mem_fallback[key] = copy.deepcopy(payload)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backing, name)


def _call_with_optional_refresh(fn: Any, *args: Any, refresh: bool, **kwargs: Any) -> Any:
    """Forward `refresh=refresh` only if the callee explicitly declares a `refresh` parameter."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "refresh" in params:
        kwargs["refresh"] = refresh
    return fn(*args, **kwargs)


def _crossref_headers() -> dict[str, str]:
    mailto = (
        os.environ.get("LITMUS_CROSSREF_MAILTO")
        or os.environ.get("CROSSREF_MAILTO")
        or ""
    ).strip()
    if mailto:
        ua = f"{USER_AGENT} (https://github.com/jpetrich/litmus-bio; mailto:{mailto})"
    else:
        ua = USER_AGENT
    return {"User-Agent": ua, "Accept": "application/json"}


def _is_cache_fresh(payload: dict[str, Any], ttl: timedelta) -> bool:
    cached_dt = _parse_iso_timestamp(payload.get("cached_at_utc"))
    if cached_dt is None:
        return False
    age = datetime.now(UTC) - cached_dt
    return age <= ttl


def _is_mock_transport(client: httpx.Client) -> bool:
    transport = getattr(client, "_transport", None)
    return isinstance(transport, httpx.MockTransport)


def _polite_sleep(seconds: float, client: httpx.Client) -> None:
    if seconds > 0.0 and not _is_mock_transport(client):
        time.sleep(seconds)


# ---------------------------------------------------------------------------
# Problematic Cell Lines Snapshot (Cellosaurus CC BY 4.0 / --iclac-path)
# ---------------------------------------------------------------------------


def resolve_iclac_register_path(iclac_path: Path | None = None) -> Path:
    """Resolve explicit `--iclac-path` override or wheel-bundled Cellosaurus snapshot."""
    if iclac_path is not None:
        resolved = Path(iclac_path).expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"Cell-line register file not found: {resolved}")
        return resolved

    bundled = importlib.resources.files("litmus_bio").joinpath(
        "_bundled_data", "iclac_register.json"
    )
    bpath = Path(str(bundled))
    if bpath.is_file():
        return bpath
    raise FileNotFoundError("Bundled iclac_register.json not found in litmus_bio._bundled_data.")


@dataclass(frozen=True)
class _CompiledFreeTextAlias:
    pattern: re.Pattern[str]
    alias_display: str
    entry: dict[str, Any]


def _entry_unique_key(entry: dict[str, Any]) -> str:
    return str(
        entry.get("cellosaurus_id")
        or entry.get("iclac_id")
        or entry.get("canonical_name")
        or "unknown"
    )


def _cell_flag_dedup_id(flag: CellLineFlag) -> str:
    return str(flag.cellosaurus_id or flag.iclac_id or flag.canonical_name)


def _cell_flag_rank_key(
    flag: CellLineFlag,
) -> tuple[int, str, str, str, str, str, str, str]:
    return (
        0 if flag.confidence == "EXACT_FIELD_MATCH" else 1,
        flag.observed_cell_name,
        flag.matched_alias,
        flag.canonical_name,
        flag.problem_category or "",
        flag.contamination_note,
        flag.iclac_id or "",
        flag.cellosaurus_id or "",
    )


def _merge_cell_flags(
    target: dict[tuple[str | None, str], CellLineFlag],
    items: Sequence[CellLineFlag],
) -> None:
    for fl in items:
        key = (fl.assay_id, _cell_flag_dedup_id(fl))
        existing = target.get(key)
        if existing is None or _cell_flag_rank_key(fl) < _cell_flag_rank_key(existing):
            target[key] = fl


def _build_free_text_regex(alias: str) -> re.Pattern[str] | None:
    """Build a word-bounded free-text regex for an unambiguous cell-line alias (`> 3` alnum chars).

    Aliases with `<= 3` alphanumeric characters (e.g. `KB`, `FL`, `AV3`, `HSG`, `KU7`, `L02`),
    point-mutation/residue-like tokens (`^[A-Za-z]-?\\d+[A-Za-z]?$`, e.g. `L-132`, `E304`),
    repository catalog codes (`CCL-17`, `HTB-129`), digits-only strings, and bare prose words
    without cell-line context are excluded from free-text matching so assay titles like
    `"20 kb DNA ladder"` or `"EGFR L132 mutant"` never produce false cell-line mentions.
    """
    trimmed = alias.strip()
    if not trimmed or _CATALOG_CODE_RE.match(trimmed):
        return None
    collapsed = _collapse_alnum(trimmed)
    if (
        len(collapsed) <= 3
        or collapsed.isdigit()
        or _RESIDUE_LIKE_COLLAPSED_RE.match(collapsed)
    ):
        return None
    if collapsed in _PROSE_AMBIGUOUS_ALIASES:
        # Require explicit cell/cells/cell line suffix immediately following the alias
        esc = re.escape(trimmed)
        return re.compile(
            rf"(?<![A-Za-z0-9]){esc}\s+cells?(?:\s+line)?(?![A-Za-z0-9])",
            flags=re.IGNORECASE,
        )

    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", trimmed) if tok]
    if not tokens:
        return None
    if len(tokens) == 1:
        body = re.escape(tokens[0])
    else:
        body = r"[\s\-_/.]*".join(re.escape(tok) for tok in tokens)
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", flags=re.IGNORECASE)


def _parse_tabular_iclac_download(path: Path) -> dict[str, Any]:
    """Parse a user-supplied official ICLAC `.csv` or `.tsv` register file (`--iclac-path`)."""
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        headers = [h.strip() for h in (reader.fieldnames or []) if h]
        low_map = {h.lower(): h for h in headers}
        name_col = next(
            (
                low_map[k]
                for k in ("misidentified cell line", "cell line", "canonical_name", "name")
                if k in low_map
            ),
            None,
        )
        if name_col is None:
            raise ValueError(f"Unrecognized cell-line register columns in {path}: {headers}")
        id_col = next(
            (
                low_map[k]
                for k in ("iclac-id", "iclac_id", "iclac id", "registration number")
                if k in low_map
            ),
            None,
        )
        cvcl_col = next(
            (
                low_map[k]
                for k in ("cellosaurus_id", "cellosaurus id", "accession", "rrid")
                if k in low_map
            ),
            None,
        )
        syn_col = next(
            (low_map[k] for k in ("synonym(s)", "synonyms", "aliases") if k in low_map),
            None,
        )
        actual_col = next(
            (
                low_map[k]
                for k in ("actual cell line", "contaminating cell line", "contamination_note", "notes")
                if k in low_map
            ),
            None,
        )
        cat_col = next(
            (
                low_map[k]
                for k in ("problem_category", "problem category", "category", "status")
                if k in low_map
            ),
            None,
        )
        for row in reader:
            canon = str(row.get(name_col) or "").strip()
            if not canon:
                continue
            raw_iclac = str(row.get(id_col) or "").strip() if id_col else ""
            raw_cvcl = str(row.get(cvcl_col) or "").strip() if cvcl_col else ""
            if raw_cvcl.upper().startswith("RRID:"):
                raw_cvcl = raw_cvcl[5:].strip()
            raw_syns = str(row.get(syn_col) or "").strip() if syn_col else ""
            syns = [s.strip() for s in re.split(r"[;|,]", raw_syns) if s.strip()]
            actual_txt = str(row.get(actual_col) or "").strip() if actual_col else ""
            raw_cat_txt = str(row.get(cat_col) or "").strip() if cat_col else ""
            note = (
                f"Listed as problematic/misidentified ({actual_txt})."
                if actual_txt
                else "Listed in user-supplied misidentified cell-line register."
            )
            entries.append(
                {
                    "cellosaurus_id": raw_cvcl or None,
                    "iclac_id": raw_iclac or None,
                    "canonical_name": canon,
                    "synonyms": syns,
                    "cell_chembl_ids": [],
                    "problem_category": raw_cat_txt or "Misidentified",
                    "contamination_note": note,
                }
            )
    return {
        "register_version": f"user-file:{path.name}",
        "snapshot_date": "",
        "entries": entries,
    }


_ESCALATING_CELL_PROBLEM_CATEGORIES: frozenset[str] = frozenset(
    {"Misidentified", "Contaminated", "Misidentified/contaminated"}
)
_KNOWN_CELLOSAURUS_PROBLEM_PREFIXES: dict[str, str] = {
    "misidentified": "Misidentified",
    "contaminated": "Contaminated",
    "misidentified/contaminated": "Misidentified/contaminated",
    "misclassified": "Misclassified",
    "partially contaminated": "Partially contaminated",
    "partially misidentified": "Partially misidentified",
    "possibly contaminated": "Possibly contaminated",
    "probably contaminated": "Probably contaminated",
    "possibly misidentified": "Possibly misidentified",
    "probably misidentified": "Probably misidentified",
    "uncategorized": "Uncategorized",
}


def _resolve_entry_problem_category(entry: dict[str, Any]) -> str | None:
    if "problem_category" in entry:
        raw_cat = entry.get("problem_category")
        if isinstance(raw_cat, str) and raw_cat.strip():
            trimmed = raw_cat.strip()
            return _KNOWN_CELLOSAURUS_PROBLEM_PREFIXES.get(trimmed.lower(), trimmed)
        return None
    note = str(entry.get("contamination_note") or "").strip()
    if note:
        prefix = note.split(".", 1)[0].strip().lower()
        if prefix in _KNOWN_CELLOSAURUS_PROBLEM_PREFIXES:
            return _KNOWN_CELLOSAURUS_PROBLEM_PREFIXES[prefix]
    return None


def _is_escalating_cell_flag(flag: CellLineFlag) -> bool:
    return (
        flag.confidence == "EXACT_FIELD_MATCH"
        and flag.problem_category in _ESCALATING_CELL_PROBLEM_CATEGORIES
    )


def load_iclac_register(iclac_path: Path | None = None) -> dict[str, Any]:
    """Load and index the bundled Cellosaurus problematic cell-line snapshot or `--iclac-path`."""
    path = resolve_iclac_register_path(iclac_path)
    stat = path.stat()
    cache_key = (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))
    if cache_key in _ICLAC_CACHE:
        return _ICLAC_CACHE[cache_key]

    if path.suffix.lower() in {".csv", ".tsv"}:
        raw = _parse_tabular_iclac_download(path)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
            raise ValueError(f"Invalid cell-line register schema in {path}")

    reg_version = str(raw.get("register_version") or "unknown")
    by_collapsed: dict[str, tuple[str, dict[str, Any]]] = {}
    by_cell_chembl: dict[str, dict[str, Any]] = {}
    by_cvcl: dict[str, dict[str, Any]] = {}
    free_text_patterns: list[_CompiledFreeTextAlias] = []
    seen_ft: set[tuple[str, str]] = set()

    for entry in raw["entries"]:
        if not isinstance(entry, dict) or not entry.get("canonical_name"):
            continue
        if not entry.get("cellosaurus_id") and not entry.get("iclac_id"):
            continue
        canonical = str(entry["canonical_name"]).strip()
        raw_syns = entry.get("synonyms")
        synonyms = (
            [str(s).strip() for s in raw_syns if isinstance(s, str) and s.strip()]
            if isinstance(raw_syns, list)
            else []
        )
        all_aliases = [canonical, *synonyms]
        # Allow matching "U-87MG (ATCC)" against canonical "U-87MG ATCC" without ever stripping
        # distinct qualifiers such as "(Uppsala)" (since U-87MG Uppsala is authentic!).
        u_key = _entry_unique_key(entry)

        cvcl_raw = str(entry.get("cellosaurus_id") or "").strip().upper()
        if cvcl_raw:
            by_cvcl.setdefault(cvcl_raw, entry)

        raw_chembl_ids = entry.get("cell_chembl_ids")
        if isinstance(raw_chembl_ids, list):
            for cid in raw_chembl_ids:
                if isinstance(cid, str):
                    cid_u = cid.strip().upper()
                    if cid_u:
                        by_cell_chembl.setdefault(cid_u, entry)

        for alias in all_aliases:
            col = _collapse_alnum(alias)
            if col:
                by_collapsed.setdefault(col, (alias, entry))
            pat = _build_free_text_regex(alias)
            ft_key = (u_key, col)
            if pat is not None and ft_key not in seen_ft:
                seen_ft.add(ft_key)
                free_text_patterns.append(
                    _CompiledFreeTextAlias(pattern=pat, alias_display=alias, entry=entry)
                )

    compiled = {
        "register_version": reg_version,
        "snapshot_date": str(raw.get("snapshot_date") or ""),
        "entries": raw["entries"],
        "by_collapsed": by_collapsed,
        "by_cell_chembl": by_cell_chembl,
        "by_cvcl": by_cvcl,
        "free_text_patterns": free_text_patterns,
    }
    _ICLAC_CACHE[cache_key] = compiled
    return compiled


def _build_cell_flag(
    entry: dict[str, Any],
    *,
    assay_id: str | None,
    observed_cell_name: str,
    matched_alias: str,
    reg_ver: str,
    confidence: str,
) -> CellLineFlag:
    raw_iclac = entry.get("iclac_id")
    iclac_val = str(raw_iclac).strip() if isinstance(raw_iclac, str) and raw_iclac.strip() else None
    raw_cvcl = entry.get("cellosaurus_id")
    cvcl_val = str(raw_cvcl).strip() if isinstance(raw_cvcl, str) and raw_cvcl.strip() else None
    return CellLineFlag(
        assay_id=assay_id,
        observed_cell_name=observed_cell_name,
        iclac_id=iclac_val,
        cellosaurus_id=cvcl_val,
        canonical_name=str(entry["canonical_name"]),
        matched_alias=matched_alias,
        problem_category=_resolve_entry_problem_category(entry),
        contamination_note=str(
            entry.get("contamination_note") or "Listed in cell-line register."
        ).strip(),
        iclac_register_version=reg_ver,
        confidence=confidence,  # type: ignore[arg-type]
    )


def match_cell_line_against_iclac(
    *,
    cell_name: str | None = None,
    cell_chembl_id: str | None = None,
    free_text: str | None = None,
    assay_id: str | None = None,
    register: dict[str, Any] | None = None,
    iclac_path: Path | None = None,
) -> list[CellLineFlag]:
    """Match structured cell-line metadata and optional free-text assay descriptions.

    Short aliases (`<= 3` alphanumeric characters, e.g. `KB`, `FL`, `AV3`, `HSG`, `KU7`, `L02`)
    and residue-like tokens (`L-132`, `E304`) match ONLY when supplied in structured `cell_name`
    or `cell_chembl_id` fields (`confidence="EXACT_FIELD_MATCH"`). Free-text mentions emit
    `confidence="TEXT_MENTION_NEEDS_CONFIRMATION"` for human review without asserting confirmed
    misidentification.
    """
    reg = register if register is not None else load_iclac_register(iclac_path)
    reg_ver = str(reg["register_version"])
    by_collapsed: dict[str, tuple[str, dict[str, Any]]] = reg["by_collapsed"]
    by_cell_chembl: dict[str, dict[str, Any]] = reg["by_cell_chembl"]
    by_cvcl: dict[str, dict[str, Any]] = reg["by_cvcl"]
    free_text_patterns: list[_CompiledFreeTextAlias] = reg["free_text_patterns"]

    flags_by_key: dict[str, CellLineFlag] = {}

    if cell_name and cell_name.strip():
        obs = cell_name.strip()
        obs_up = obs.upper()
        if obs_up.startswith("RRID:"):
            obs_up = obs_up[5:].strip()
        if obs_up in by_cvcl:
            entry = by_cvcl[obs_up]
            flags_by_key[_entry_unique_key(entry)] = _build_cell_flag(
                entry,
                assay_id=assay_id,
                observed_cell_name=obs,
                matched_alias=obs_up,
                reg_ver=reg_ver,
                confidence="EXACT_FIELD_MATCH",
            )
        else:
            candidates = [
                obs,
                _TRAILING_CELL_SUFFIX_RE.sub("", obs).strip(),
            ]
            for cand in candidates:
                col = _collapse_alnum(cand)
                if col and col in by_collapsed:
                    matched_alias, entry = by_collapsed[col]
                    flags_by_key[_entry_unique_key(entry)] = _build_cell_flag(
                        entry,
                        assay_id=assay_id,
                        observed_cell_name=obs,
                        matched_alias=matched_alias,
                        reg_ver=reg_ver,
                        confidence="EXACT_FIELD_MATCH",
                    )
                    break

    if cell_chembl_id and cell_chembl_id.strip():
        cid_u = cell_chembl_id.strip().upper()
        matched_entry = by_cell_chembl.get(cid_u) or by_cvcl.get(cid_u)
        if matched_entry is not None:
            u_key = _entry_unique_key(matched_entry)
            if u_key not in flags_by_key:
                obs_name = (cell_name or "").strip() or cid_u
                flags_by_key[u_key] = _build_cell_flag(
                    matched_entry,
                    assay_id=assay_id,
                    observed_cell_name=obs_name,
                    matched_alias=cid_u,
                    reg_ver=reg_ver,
                    confidence="EXACT_FIELD_MATCH",
                )

    if free_text and free_text.strip():
        ft = free_text.strip()
        for compiled_pat in free_text_patterns:
            u_key = _entry_unique_key(compiled_pat.entry)
            if u_key in flags_by_key:
                continue
            m = compiled_pat.pattern.search(ft)
            if m:
                flags_by_key[u_key] = _build_cell_flag(
                    compiled_pat.entry,
                    assay_id=assay_id,
                    observed_cell_name=m.group(0),
                    matched_alias=compiled_pat.alias_display,
                    reg_ver=reg_ver,
                    confidence="TEXT_MENTION_NEEDS_CONFIRMATION",
                )

    return list(flags_by_key.values())


# ---------------------------------------------------------------------------
# Crossref + Retraction Watch & PubPeer Tier-1 Clients
# ---------------------------------------------------------------------------


_CHECKED_CROSSREF_RELATION_KEYS: tuple[str, ...] = (
    "is-retracted-by",
    "has-expression-of-concern",
    "is-corrected-by",
    "is-retraction-of",
    "is-expression-of-concern-of",
    "is-correction-of",
    "is-update-of",
)

_DOI_LIKE_PREFIXES: tuple[str, ...] = (
    "10.",
    "doi:",
    "http://doi.org/",
    "https://doi.org/",
    "http://dx.doi.org/",
    "https://dx.doi.org/",
    "doi.org/",
    "dx.doi.org/",
)

_URI_SCHEME_RE = re.compile(r"\A[A-Za-z][A-Za-z0-9+.-]*\Z")
_URN_RE = re.compile(r"\Aurn:[A-Za-z0-9][A-Za-z0-9-]{0,31}:[^\s]+\Z", flags=re.IGNORECASE)
_PARTIAL_YEAR_RE = re.compile(r"\A([0-9]{4})\Z")
_PARTIAL_YEAR_MONTH_RE = re.compile(r"\A([0-9]{4})-([0-9]{2})\Z")
_FULL_ISO_DATE_RE = re.compile(r"\A([0-9]{4})-([0-9]{2})-([0-9]{2})\Z")


def _is_doi_like_string(raw: str) -> bool:
    """Return True if `raw` begins with a DOI/URL/prefix pattern (including `doi : ...`)."""
    s = raw.strip()
    if not s:
        return False
    return s.lower().startswith(_DOI_LIKE_PREFIXES) or bool(_DOI_PREFIX_RE.match(s))


def _is_valid_relation_uri(raw_uri: str) -> bool:
    """Validate an RFC-3986-style URI (`scheme://target` or `urn:<nid>:<nss>`) with no whitespace."""
    uri = raw_uri.strip()
    if not uri or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in uri):
        return False
    if uri.lower().startswith("urn:"):
        if not _URN_RE.match(uri):
            return False
        nss = uri.split(":", 2)[2]
        return any(ch.isalnum() for ch in nss)
    if "://" not in uri:
        return False
    scheme, rest = uri.split("://", 1)
    if not _URI_SCHEME_RE.match(scheme) or not rest:
        return False
    try:
        parts = urllib.parse.urlsplit(uri)
        _ = parts.port
    except ValueError:
        return False
    if scheme.lower() in {"http", "https", "ftp"}:
        host = parts.hostname
        return bool(host and any(ch.isalnum() for ch in host))
    target = parts.netloc or parts.path
    return bool(target and any(ch.isalnum() for ch in target))


def _is_valid_crossref_partial_date(val: Any) -> bool:
    """Validate `YYYY` (1800..2100), `YYYY-MM`, or calendar-valid `YYYY-MM-DD` (1800..2100)."""
    if not isinstance(val, str):
        return False
    m_y = _PARTIAL_YEAR_RE.match(val)
    if m_y:
        return 1800 <= int(m_y.group(1)) <= 2100
    m_ym = _PARTIAL_YEAR_MONTH_RE.match(val)
    if m_ym:
        yr, mo = int(m_ym.group(1)), int(m_ym.group(2))
        return 1800 <= yr <= 2100 and 1 <= mo <= 12
    m_ymd = _FULL_ISO_DATE_RE.match(val)
    if m_ymd:
        if not (1800 <= int(m_ymd.group(1)) <= 2100):
            return False
        try:
            validate_iso_date(val, field_name="crossref_date")
        except ValueError:
            return False
        return True
    return False


def _extract_crossref_year(msg: dict[str, Any]) -> int | None:
    for field_name in ("published", "published-print", "published-online", "issued", "created"):
        node = msg.get(field_name)
        if not isinstance(node, dict):
            continue
        dp = node.get("date-parts")
        if isinstance(dp, list) and dp and isinstance(dp[0], list) and dp[0]:
            yr = _parse_optional_year(dp[0][0])
            if yr is not None:
                return yr
    return None


def _parse_crossref_update_date_checked(entry: dict[str, Any]) -> tuple[str | None, str | None]:
    """Validate and extract a Crossref update date, returning `(iso_or_partial_date, error_code)`."""
    if "updated" not in entry or entry["updated"] is None:
        return None, None
    upd = entry["updated"]
    if not isinstance(upd, dict):
        return None, "malformed_crossref_update_date"

    dt_date: str | None = None
    if "date-time" in upd and upd["date-time"] is not None:
        raw_dt = upd["date-time"]
        if not isinstance(raw_dt, str):
            return None, "malformed_crossref_update_date"
        dt_str = raw_dt.strip()
        if len(dt_str) < 10:
            return None, "malformed_crossref_update_date"
        try:
            dt_date = validate_iso_date(dt_str[:10], field_name="crossref_update_date")
        except ValueError:
            return None, "malformed_crossref_update_date"
        if not (1800 <= int(dt_date[:4]) <= 2100):
            return None, "malformed_crossref_update_date"
        if len(dt_str) > 10:
            if dt_str[10] not in ("T", "t", " "):
                return None, "malformed_crossref_update_date"
            if _parse_iso_timestamp(dt_str) is None:
                return None, "malformed_crossref_update_date"

    dp_date: str | None = None
    if "date-parts" in upd and upd["date-parts"] is not None:
        dp = upd["date-parts"]
        if not isinstance(dp, list):
            return None, "malformed_crossref_update_date"
        if dp:
            first_row = dp[0]
            if not isinstance(first_row, list):
                return None, "malformed_crossref_update_date"
            if first_row:
                if len(first_row) > 3:
                    return None, "malformed_crossref_update_date"
                raw_triple = first_row
                if not all(part is None for part in raw_triple):
                    parsed_parts: list[int] = []
                    saw_none = False
                    for part in raw_triple:
                        if part is None:
                            saw_none = True
                            continue
                        if saw_none:
                            return None, "malformed_crossref_update_date"
                        if isinstance(part, bool):
                            return None, "malformed_crossref_update_date"
                        if isinstance(part, int):
                            parsed_parts.append(part)
                        elif isinstance(part, str):
                            ps = part.strip()
                            if not ps or not (ps.isascii() and ps.isdigit()):
                                return None, "malformed_crossref_update_date"
                            parsed_parts.append(int(ps))
                        else:
                            return None, "malformed_crossref_update_date"
                    if not parsed_parts:
                        return None, "malformed_crossref_update_date"
                    yr = parsed_parts[0]
                    if not (1800 <= yr <= 2100):
                        return None, "malformed_crossref_update_date"
                    if len(parsed_parts) == 1:
                        dp_date = f"{yr:04d}"
                    elif len(parsed_parts) == 2:
                        mo = parsed_parts[1]
                        if not (1 <= mo <= 12):
                            return None, "malformed_crossref_update_date"
                        dp_date = f"{yr:04d}-{mo:02d}"
                    else:
                        mo, dy = parsed_parts[1], parsed_parts[2]
                        if not (1 <= mo <= 12 and 1 <= dy <= 31):
                            return None, "malformed_crossref_update_date"
                        cand = f"{yr:04d}-{mo:02d}-{dy:02d}"
                        try:
                            dp_date = validate_iso_date(cand, field_name="crossref_update_date")
                        except ValueError:
                            return None, "malformed_crossref_update_date"

    return dt_date or dp_date, None


def _extract_crossref_update_date(entry: dict[str, Any]) -> str | None:
    parsed_date, _err = _parse_crossref_update_date_checked(entry)
    return parsed_date


def _partial_date_sort_key(date_str: str) -> tuple[int, int, int, str]:
    parts = date_str.split("-")
    y = int(parts[0]) if parts and parts[0].isascii() and parts[0].isdigit() else 9999
    m = int(parts[1]) if len(parts) > 1 and parts[1].isascii() and parts[1].isdigit() else 99
    d = int(parts[2]) if len(parts) > 2 and parts[2].isascii() and parts[2].isdigit() else 99
    return (y, m, d, date_str)


def _pick_earliest_date(current: str | None, candidate: str | None) -> str | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    return candidate if _partial_date_sort_key(candidate) < _partial_date_sort_key(current) else current


def _extract_checked_crossref_doi(
    obj: dict[str, Any],
    *,
    required: bool,
    missing_err: str,
    malformed_err: str,
    conflict_err: str,
) -> tuple[str | None, str | None]:
    """Inspect both `DOI` and `doi` keys independently, rejecting malformed or contradictory values."""
    norm_upper: str | None = None
    norm_lower: str | None = None
    if "DOI" in obj and obj["DOI"] is not None:
        if not isinstance(obj["DOI"], str):
            return None, malformed_err
        norm_upper = normalize_doi(obj["DOI"])
        if norm_upper is None:
            return None, malformed_err
    if "doi" in obj and obj["doi"] is not None:
        if not isinstance(obj["doi"], str):
            return None, malformed_err
        norm_lower = normalize_doi(obj["doi"])
        if norm_lower is None:
            return None, malformed_err
    if norm_upper is not None and norm_lower is not None and norm_upper != norm_lower:
        return None, conflict_err
    norm = norm_upper or norm_lower
    if required and norm is None:
        return None, missing_err
    return norm, None


def _validate_crossref_update_fields(msg: dict[str, Any]) -> str | None:
    """Validate Crossref `updated-by`, `update-to`, and `relation` fields strictly before attribution."""
    for key in ("updated-by", "update-to"):
        if key not in msg or msg[key] is None:
            continue
        val = msg[key]
        if not isinstance(val, list) or any(not isinstance(item, dict) for item in val):
            return "malformed_crossref_updates"
        for item in val:
            raw_type = item.get("type")
            raw_label = item.get("label")
            if raw_type is not None and not isinstance(raw_type, str):
                return "malformed_crossref_update_kind"
            if raw_label is not None and not isinstance(raw_label, str):
                return "malformed_crossref_update_kind"
            utype = (raw_type or "").strip()
            ulabel = (raw_label or "").strip()
            has_valid_kind = (bool(utype) and any(ch.isalnum() for ch in utype)) or (
                bool(ulabel) and any(ch.isalnum() for ch in ulabel)
            )
            if not has_valid_kind:
                return "malformed_crossref_update_kind"

            if key == "update-to":
                _linked_doi, doi_err = _extract_checked_crossref_doi(
                    item,
                    required=True,
                    missing_err="missing_crossref_update_target_doi",
                    malformed_err="malformed_crossref_update_doi",
                    conflict_err="contradictory_crossref_update_doi",
                )
            else:
                _linked_doi, doi_err = _extract_checked_crossref_doi(
                    item,
                    required=False,
                    missing_err="",
                    malformed_err="malformed_crossref_update_doi",
                    conflict_err="contradictory_crossref_update_doi",
                )
            if doi_err is not None:
                return doi_err

            _udate, date_err = _parse_crossref_update_date_checked(item)
            if date_err is not None:
                return date_err

            raw_source = item.get("source")
            if raw_source is not None and not isinstance(raw_source, str):
                return "malformed_crossref_updates"

            for rk in ("reasons", "reason"):
                raw_reason = item.get(rk)
                if raw_reason is None:
                    continue
                if isinstance(raw_reason, str):
                    continue
                if isinstance(raw_reason, list) and all(isinstance(r, str) for r in raw_reason):
                    continue
                return "malformed_crossref_updates"

    if "relation" in msg and msg["relation"] is not None:
        rel_map = msg["relation"]
        if not isinstance(rel_map, dict):
            return "malformed_crossref_relation"
        for rel_key in _CHECKED_CROSSREF_RELATION_KEYS:
            if rel_key not in rel_map or rel_map[rel_key] is None:
                continue
            rel_val = rel_map[rel_key]
            if not isinstance(rel_val, list):
                return "malformed_crossref_relation"
            for rel_item in rel_val:
                if not isinstance(rel_item, dict):
                    return "malformed_crossref_relation"
                raw_id_type = rel_item.get("id-type")
                if raw_id_type is not None and (
                    not isinstance(raw_id_type, str) or not raw_id_type.strip()
                ):
                    return "malformed_crossref_relation"
                id_type = (raw_id_type or "").strip().lower()
                if rel_item.get("source") is not None and not isinstance(rel_item.get("source"), str):
                    return "malformed_crossref_relation"
                if rel_item.get("asserted-by") is not None and not isinstance(
                    rel_item.get("asserted-by"), str
                ):
                    return "malformed_crossref_relation"

                rel_doi, rel_doi_err = _extract_checked_crossref_doi(
                    rel_item,
                    required=False,
                    missing_err="",
                    malformed_err="malformed_crossref_relation",
                    conflict_err="malformed_crossref_relation",
                )
                if rel_doi_err is not None:
                    return "malformed_crossref_relation"

                raw_id = rel_item.get("id")
                valid_id = False
                id_as_doi: str | None = None
                if "id" in rel_item and raw_id is not None:
                    if not isinstance(raw_id, str):
                        return "malformed_crossref_relation"
                    stripped_id = raw_id.strip()
                    if (
                        not stripped_id
                        or not any(ch.isalnum() for ch in stripped_id)
                        or any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped_id)
                    ):
                        return "malformed_crossref_relation"
                    if id_type == "doi" or (not id_type and _is_doi_like_string(stripped_id)):
                        id_as_doi = normalize_doi(stripped_id)
                        if id_as_doi is None:
                            return "malformed_crossref_relation"
                        valid_id = True
                    elif id_type == "pmid":
                        if normalize_pmid(stripped_id) is None:
                            return "malformed_crossref_relation"
                        valid_id = True
                    elif id_type == "uri":
                        if not _is_valid_relation_uri(stripped_id):
                            return "malformed_crossref_relation"
                        id_as_doi = normalize_doi(stripped_id)
                        valid_id = True
                    else:
                        id_as_doi = normalize_doi(stripped_id)
                        valid_id = True

                if id_as_doi is not None and rel_doi is not None and id_as_doi != rel_doi:
                    return "malformed_crossref_relation"
                if not valid_id and rel_doi is None:
                    return "malformed_crossref_relation"

    return None


def _parse_crossref_message(norm_doi: str, msg: dict[str, Any]) -> dict[str, Any]:
    raw_title = msg.get("title")
    title: str | None = None
    if isinstance(raw_title, list):
        for t_item in raw_title:
            cleaned_t = _clean_optional_str(t_item)
            if cleaned_t:
                title = cleaned_t
                break
    else:
        title = _clean_optional_str(raw_title)

    raw_container = msg.get("container-title") or msg.get("short-container-title")
    journal: str | None = None
    if isinstance(raw_container, list):
        for c_item in raw_container:
            cleaned_c = _clean_optional_str(c_item)
            if cleaned_c:
                journal = cleaned_c
                break
    else:
        journal = _clean_optional_str(raw_container)

    year = _extract_crossref_year(msg)

    is_retracted = False
    has_eoc = False
    is_corrected = False
    retraction_date: str | None = None
    eoc_date: str | None = None
    reasons: list[str] = []
    sources_seen: set[str] = set()
    notes: list[str] = []

    tagged_update_entries: list[tuple[str, dict[str, Any]]] = []
    for key in ("updated-by", "update-to"):
        arr = msg.get(key)
        if isinstance(arr, list):
            for item in arr:
                if isinstance(item, dict):
                    tagged_update_entries.append((key, item))

    for field_origin, entry in tagged_update_entries:
        utype = (_clean_optional_str(entry.get("type")) or "").lower()
        ulabel = _clean_optional_str(entry.get("label")) or ""
        ulabel_low = ulabel.lower()
        usource = (_clean_optional_str(entry.get("source")) or "").lower()
        udate = _extract_crossref_update_date(entry)
        linked_doi, _doi_err = _extract_checked_crossref_doi(
            entry,
            required=False,
            missing_err="",
            malformed_err="malformed_crossref_update_doi",
            conflict_err="contradictory_crossref_update_doi",
        )

        update_kind = classify_crossref_update_kind(utype, ulabel)
        entry_is_retraction = update_kind == "retraction"
        entry_is_eoc = update_kind == "eoc"
        entry_is_correction = update_kind == "correction"

        # In Crossref metadata, `update-to` sits on the notice itself and points to the
        # target paper (`linked_doi`). Never self-retract when `linked_doi` is absent or
        # points to another work; only attribute an `update-to` entry to `norm_doi` when
        # `linked_doi == norm_doi`.
        if field_origin == "update-to":
            if linked_doi is None:
                continue
            if linked_doi != norm_doi:
                if entry_is_retraction:
                    note = f"This record is a retraction notice for {linked_doi}."
                elif entry_is_eoc:
                    note = f"This record is an expression of concern notice for {linked_doi}."
                elif entry_is_correction:
                    note = f"This record is a correction/erratum notice for {linked_doi}."
                else:
                    note = f"This record is an editorial update notice for {linked_doi}."
                if note not in notes:
                    notes.append(note)
                continue

        notice_doi = linked_doi if field_origin == "updated-by" else None

        if entry_is_retraction:
            is_retracted = True
            retraction_date = _pick_earliest_date(retraction_date, udate)
            if usource:
                sources_seen.add(usource)
            else:
                sources_seen.add("crossref")
            if notice_doi:
                note = f"Retraction notice DOI: {notice_doi}"
                if note not in notes:
                    notes.append(note)
        elif entry_is_eoc:
            has_eoc = True
            eoc_date = _pick_earliest_date(eoc_date, udate)
            if usource:
                sources_seen.add(usource)
            else:
                sources_seen.add("crossref")
            if notice_doi:
                note = f"Expression of concern DOI: {notice_doi}"
                if note not in notes:
                    notes.append(note)
        elif entry_is_correction:
            is_corrected = True
            if notice_doi:
                note = f"Correction/erratum DOI: {notice_doi}"
                if note not in notes:
                    notes.append(note)

        if entry_is_retraction or entry_is_eoc:
            added_explicit_reason = False
            for rk in ("reasons", "reason"):
                raw_reasons = entry.get(rk)
                if isinstance(raw_reasons, list):
                    for r in raw_reasons:
                        rs = _clean_optional_str(r)
                        if rs:
                            added_explicit_reason = True
                            if rs not in reasons:
                                reasons.append(rs)
                elif isinstance(raw_reasons, str) and raw_reasons.strip():
                    rs = raw_reasons.strip()
                    added_explicit_reason = True
                    if rs not in reasons:
                        reasons.append(rs)
            if (
                not added_explicit_reason
                and entry_is_retraction
                and ulabel
                and ulabel_low not in {"retraction", "retracted"}
                and ulabel not in reasons
            ):
                reasons.append(ulabel)

    rel_map = msg.get("relation")
    if isinstance(rel_map, dict):

        def _valid_relation_entries(rel_key: str) -> list[tuple[dict[str, Any], str]]:
            raw_list = rel_map.get(rel_key)
            if not isinstance(raw_list, list):
                return []
            valid: list[tuple[dict[str, Any], str]] = []
            for rel_item in raw_list:
                if not isinstance(rel_item, dict):
                    continue
                rid = _clean_optional_str(rel_item.get("id"))
                if rid is None:
                    rel_doi, _ = _extract_checked_crossref_doi(
                        rel_item,
                        required=False,
                        missing_err="",
                        malformed_err="",
                        conflict_err="",
                    )
                    rid = rel_doi
                if rid:
                    valid.append((rel_item, rid))
            return valid

        retracted_by = _valid_relation_entries("is-retracted-by")
        if retracted_by:
            is_retracted = True
            sources_seen.add("crossref")
            for rel_item, rid in retracted_by:
                src = (
                    _clean_optional_str(rel_item.get("source"))
                    or _clean_optional_str(rel_item.get("asserted-by"))
                    or ""
                ).lower()
                if "retraction-watch" in src:
                    sources_seen.add("retraction-watch")
                note = f"Crossref relation is-retracted-by: {rid}"
                if note not in notes:
                    notes.append(note)

        eoc_rel = _valid_relation_entries("has-expression-of-concern")
        if eoc_rel:
            has_eoc = True
            sources_seen.add("crossref")
            for _rel_item, rid in eoc_rel:
                note = f"Crossref relation has-expression-of-concern: {rid}"
                if note not in notes:
                    notes.append(note)

        corr_rel = _valid_relation_entries("is-corrected-by")
        if corr_rel:
            is_corrected = True
            for _rel_item, rid in corr_rel:
                note = f"Crossref relation is-corrected-by: {rid}"
                if note not in notes:
                    notes.append(note)

    retraction_source: str | None = None
    if is_retracted or has_eoc:
        if "retraction-watch" in sources_seen:
            retraction_source = "crossref+retraction-watch"
        else:
            retraction_source = "crossref"

    return {
        "doi": norm_doi,
        "title": title,
        "journal": journal,
        "year": year,
        "is_retracted": is_retracted,
        "has_expression_of_concern": has_eoc,
        "is_corrected": is_corrected,
        "retraction_date": retraction_date,
        "expression_of_concern_date": eoc_date,
        "retraction_reasons": sorted(reasons),
        "retraction_source": retraction_source,
        "notes": sorted(notes),
    }


def _is_valid_cached_crossref_payload(cached: Any, norm_doi: str) -> bool:
    if not isinstance(cached, dict) or cached.get("doi") != norm_doi:
        return False
    for flag_key in ("is_retracted", "has_expression_of_concern", "is_corrected"):
        if not isinstance(cached.get(flag_key), bool):
            return False
    if _parse_iso_timestamp(cached.get("cached_at_utc")) is None:
        return False
    if cached["is_retracted"] is False and cached.get("retraction_date") is not None:
        return False
    if (
        cached["has_expression_of_concern"] is False
        and cached.get("expression_of_concern_date") is not None
    ):
        return False
    if not cached["is_retracted"] and not cached["has_expression_of_concern"]:
        if cached.get("retraction_source") is not None:
            return False
        if cached.get("retraction_reasons"):
            return False
    for str_key in ("title", "journal", "retraction_source"):
        if str_key in cached and cached[str_key] is not None and not isinstance(cached[str_key], str):
            return False
    for date_key in ("retraction_date", "expression_of_concern_date"):
        if (
            date_key in cached
            and cached[date_key] is not None
            and not _is_valid_crossref_partial_date(cached[date_key])
        ):
            return False
    if "year" in cached and cached["year"] is not None:
        yr = cached["year"]
        if isinstance(yr, bool) or not isinstance(yr, int) or not (1800 <= yr <= 2100):
            return False
    for list_key in ("retraction_reasons", "notes"):
        if list_key in cached and cached[list_key] is not None:
            lv = cached[list_key]
            if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
                return False
    return True


def query_crossref_work(
    doi: str,
    *,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    refresh: bool = False,
    retries: int = 3,
    timeout: float = HTTP_TIMEOUT_SEC,
    base_backoff: float = 0.5,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Query Crossref REST API (incl. Retraction Watch metadata) for a normalized DOI."""
    retries = _validate_positive_int(retries, field_name="retries")
    timeout = validate_finite_float(timeout, field_name="timeout", min_value=0.0, inclusive_min=False)
    base_backoff = validate_finite_float(
        base_backoff, field_name="base_backoff", min_value=0.0, inclusive_min=True
    )

    if is_bindingdb_dataset_doi(doi):
        return None, None
    norm_doi = normalize_doi(doi)
    if norm_doi is None:
        return None, FailedQueryRecord(
            source="crossref", endpoint=str(doi), error="invalid_doi_format"
        )

    local_cache = cache or LitmusCache()
    if not refresh:
        cached = local_cache.get_json(CROSSREF_CACHE_NAMESPACE, norm_doi)
        if cached is not None:
            if _is_valid_cached_crossref_payload(cached, norm_doi):
                if cached["is_retracted"] is True or _is_cache_fresh(cached, CROSSREF_CLEAN_TTL):
                    return cached, None
            else:
                _cache_evict_best_effort(local_cache, CROSSREF_CACHE_NAMESPACE, norm_doi)

    encoded = urllib.parse.quote(norm_doi, safe="")
    url = f"{CROSSREF_WORKS_BASE}/{encoded}"
    headers = _crossref_headers()
    own_client = client is None
    sess = client or httpx.Client(headers=headers, timeout=timeout, follow_redirects=True)
    last_err: str | None = None
    try:
        for attempt in range(retries):
            try:
                resp = sess.get(url, headers=headers, timeout=timeout)
                if resp.status_code == 200:
                    body = resp.text.strip()
                    if not body or body.startswith("<"):
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error="empty_or_html_body_with_http_200",
                        )
                    try:
                        data = json.loads(body)
                    except ValueError as exc:
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error=f"malformed_json:{exc}",
                        )
                    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error="unexpected_crossref_schema",
                        )
                    if "status" in data and (
                        not isinstance(data["status"], str)
                        or data["status"].strip().lower() != "ok"
                    ):
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error="unexpected_crossref_schema",
                        )
                    msg = data["message"]
                    returned_doi, top_doi_err = _extract_checked_crossref_doi(
                        msg,
                        required=True,
                        missing_err="crossref_missing_or_invalid_doi",
                        malformed_err="crossref_missing_or_invalid_doi",
                        conflict_err="crossref_doi_mismatch",
                    )
                    if top_doi_err is not None or returned_doi is None:
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error=top_doi_err or "crossref_missing_or_invalid_doi",
                        )
                    if returned_doi != norm_doi:
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error=f"crossref_doi_mismatch:{returned_doi}",
                        )
                    update_err = _validate_crossref_update_fields(msg)
                    if update_err is not None:
                        return None, FailedQueryRecord(
                            source="crossref",
                            endpoint=norm_doi,
                            error=update_err,
                        )
                    parsed = _parse_crossref_message(norm_doi, msg)
                    parsed["cached_at_utc"] = datetime.now(UTC).isoformat()
                    _cache_set_best_effort(local_cache, CROSSREF_CACHE_NAMESPACE, norm_doi, parsed)
                    return parsed, None
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    _polite_sleep(base_backoff * (2**attempt), sess)
                    continue
                return None, FailedQueryRecord(
                    source="crossref",
                    endpoint=norm_doi,
                    error=f"HTTP {resp.status_code}",
                )
            except (httpx.HTTPError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                _polite_sleep(base_backoff * (2**attempt), sess)
        return None, FailedQueryRecord(
            source="crossref",
            endpoint=norm_doi,
            error=last_err or "crossref_request_failed",
        )
    finally:
        if own_client:
            sess.close()


def _extract_pubpeer_item_identifiers(
    item: dict[str, Any],
) -> tuple[set[str], set[str], bool]:
    """Extract `(item_dois, item_pmids, has_malformed_or_conflict)` from a PubPeer item."""
    malformed = False
    item_dois: set[str] = set()
    item_pmids: set[str] = set()

    for doi_key in ("doi", "DOI"):
        if doi_key in item:
            raw_doi_val = item.get(doi_key)
            if isinstance(raw_doi_val, str) and is_bindingdb_dataset_doi(raw_doi_val):
                malformed = True
                continue
            d_val, d_bad = _parse_optional_doi(raw_doi_val, allow_bindingdb=False)
            if d_bad:
                malformed = True
            elif d_val is not None:
                item_dois.add(d_val)

    if "id" in item:
        raw_id = item.get("id")
        if raw_id is not None and not (isinstance(raw_id, str) and not raw_id.strip()):
            if isinstance(raw_id, str):
                if is_bindingdb_dataset_doi(raw_id):
                    malformed = True
                else:
                    d2 = normalize_doi(raw_id)
                    if d2 is not None:
                        item_dois.add(d2)
                    elif _is_doi_like_string(raw_id) or any(
                        ord(ch) < 32 or ord(ch) == 127 for ch in raw_id.strip()
                    ):
                        malformed = True
            elif isinstance(raw_id, int) and not isinstance(raw_id, bool):
                # Opaque numeric PubPeer publication identifier.
                pass
            else:
                malformed = True

    for pmid_key in ("pmid", "pubmed_id", "PMID"):
        if pmid_key in item:
            p_val, p_bad = _parse_optional_pmid(item.get(pmid_key))
            if p_bad:
                malformed = True
            elif p_val is not None:
                item_pmids.add(p_val)

    if len(item_dois) > 1 or len(item_pmids) > 1:
        malformed = True

    return item_dois, item_pmids, malformed


def _parse_pubpeer_payload_checked(
    data: Any,
    *,
    norm_doi: str | None,
    norm_pmid: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize a PubPeer JSON response, enforcing identifier agreement and cardinality-1."""
    if not isinstance(data, dict):
        return None, "unexpected_pubpeer_schema"
    if "status" in data:
        raw_status = data["status"]
        if not isinstance(raw_status, str) or raw_status.strip().lower() not in {"ok", "success"}:
            return None, "unexpected_pubpeer_schema"
    if "error" in data:
        raw_err = data["error"]
        if raw_err is not None and raw_err is not False:
            return None, "unexpected_pubpeer_schema"
    if "errors" in data:
        raw_errs = data["errors"]
        if raw_errs is not None and not (isinstance(raw_errs, list) and len(raw_errs) == 0):
            return None, "unexpected_pubpeer_schema"

    candidates: list[dict[str, Any]] = []
    found_collection = False
    for list_key in ("publications", "feedbacks", "items", "results", "data"):
        if list_key in data:
            val = data[list_key]
            if isinstance(val, list):
                found_collection = True
                for item in val:
                    if not isinstance(item, dict):
                        return None, "unexpected_pubpeer_schema"
                    candidates.append(item)
                break
            if isinstance(val, dict):
                found_collection = True
                for item in val.values():
                    if not isinstance(item, dict):
                        return None, "unexpected_pubpeer_schema"
                    candidates.append(item)
                break
            return None, "unexpected_pubpeer_schema"

    if not found_collection:
        if any(
            k in data
            for k in ("total_comments", "pubpeer_comment_count", "comment_count", "comments_count")
        ):
            candidates = [data]
            found_collection = True
        else:
            return None, "unexpected_pubpeer_schema"

    if not candidates:
        return {
            "doi": norm_doi,
            "pmid": None if norm_doi else norm_pmid,
            "pubpeer_comment_count": 0,
            "total_comments": 0,
            "has_active_comments": False,
            "pubpeer_url": None,
        }, None

    matched: list[tuple[dict[str, Any], str | None, str | None]] = []
    for item in candidates:
        item_dois, item_pmids, item_bad = _extract_pubpeer_item_identifiers(item)
        doi_matches = norm_doi is not None and norm_doi in item_dois
        pmid_matches = norm_pmid is not None and norm_pmid in item_pmids
        if doi_matches or pmid_matches:
            doi_contradicts = norm_doi is not None and any(d != norm_doi for d in item_dois)
            pmid_contradicts = norm_pmid is not None and any(p != norm_pmid for p in item_pmids)
            if (
                item_bad
                or len(item_dois) > 1
                or len(item_pmids) > 1
                or doi_contradicts
                or pmid_contradicts
            ):
                return None, "pubpeer_identifier_mismatch"
            chosen_doi = next(iter(item_dois), None)
            chosen_pmid = next(iter(item_pmids), None)
            matched.append((item, chosen_doi, chosen_pmid))

    if len(matched) != 1:
        return None, "pubpeer_identifier_mismatch"

    chosen, chosen_doi, chosen_pmid = matched[0]

    count_vals: set[int] = set()
    for cnt_key in ("total_comments", "pubpeer_comment_count", "comment_count", "comments_count"):
        if cnt_key in chosen and chosen[cnt_key] is not None:
            cv = chosen[cnt_key]
            if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                return None, "unexpected_pubpeer_schema"
            count_vals.add(cv)
    if len(count_vals) != 1:
        return None, "unexpected_pubpeer_schema"
    count = next(iter(count_vals))

    raw_url = ""
    for url_key in ("pubpeer_url", "url", "link"):
        if url_key in chosen and chosen[url_key] is not None:
            uv = chosen[url_key]
            if not isinstance(uv, str):
                return None, "unexpected_pubpeer_schema"
            if not raw_url and uv.strip():
                raw_url = uv.strip()
    if raw_url.startswith("/"):
        raw_url = f"https://pubpeer.com{raw_url}"
    pubpeer_url = raw_url or None

    raw_active = chosen.get("has_active_comments")
    if raw_active is not None and not isinstance(raw_active, bool):
        return None, "unexpected_pubpeer_schema"
    has_active = bool(raw_active) or (count > 0)

    return {
        "doi": chosen_doi,
        "pmid": chosen_pmid,
        "pubpeer_comment_count": count,
        "total_comments": count,
        "has_active_comments": has_active,
        "pubpeer_url": pubpeer_url,
    }, None


def _parse_pubpeer_payload(
    data: Any,
    *,
    norm_doi: str | None,
    norm_pmid: str | None,
) -> dict[str, Any] | None:
    """Normalize a PubPeer JSON response; return None on unexpected or mismatched envelopes."""
    parsed, _err = _parse_pubpeer_payload_checked(data, norm_doi=norm_doi, norm_pmid=norm_pmid)
    return parsed


def _is_structurally_valid_cached_pubpeer(cached: Any) -> bool:
    if not isinstance(cached, dict) or not _is_cache_fresh(cached, PUBPEER_TTL):
        return False
    cnt = cached.get("pubpeer_comment_count")
    if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 0:
        return False
    if "total_comments" in cached:
        tot = cached["total_comments"]
        if isinstance(tot, bool) or not isinstance(tot, int) or tot != cnt:
            return False
    has_active = cached.get("has_active_comments")
    if not isinstance(has_active, bool):
        return False
    if cnt > 0 and not has_active:
        return False
    url_val = cached.get("pubpeer_url")
    if url_val is not None and not isinstance(url_val, str):
        return False
    cached_doi = cached.get("doi")
    if cached_doi is not None and (
        not isinstance(cached_doi, str)
        or is_bindingdb_dataset_doi(cached_doi)
        or normalize_doi(cached_doi) != cached_doi
    ):
        return False
    cached_pmid = cached.get("pmid")
    if cached_pmid is not None and (
        not isinstance(cached_pmid, str) or normalize_pmid(cached_pmid) != cached_pmid
    ):
        return False
    return cached_doi is not None or cached_pmid is not None


def _is_valid_cached_pubpeer(
    cached: Any,
    *,
    norm_doi: str | None,
    norm_pmid: str | None,
) -> bool:
    if not _is_structurally_valid_cached_pubpeer(cached):
        return False
    cached_doi = cached.get("doi")
    cached_pmid = cached.get("pmid")
    matches_one = (norm_doi is not None and cached_doi == norm_doi) or (
        norm_pmid is not None and cached_pmid == norm_pmid
    )
    if not matches_one:
        return False
    if norm_doi is not None and cached_doi is not None and cached_doi != norm_doi:
        return False
    return not (norm_pmid is not None and cached_pmid is not None and cached_pmid != norm_pmid)


def is_pubpeer_enabled() -> bool:
    """Return False only when `LITMUS_PUBPEER_ENABLED` is explicitly set to 0/false/no/off."""
    val = os.environ.get("LITMUS_PUBPEER_ENABLED", "1").strip().lower()
    return val not in {"0", "false", "no", "off"}


def has_pubpeer_devkey() -> bool:
    """Return True when `LITMUS_PUBPEER_DEVKEY` is configured in the environment."""
    return bool(os.environ.get("LITMUS_PUBPEER_DEVKEY", "").strip())


def query_pubpeer_publication(
    *,
    doi: str | None = None,
    pmid: str | None = None,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    refresh: bool = False,
    politeness_delay_sec: float = 0.20,
    retries: int = 2,
    timeout: float = HTTP_TIMEOUT_SEC,
    base_backoff: float = 0.5,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Query PubPeer post-publication commentary for a DOI or PMID (strictly fail-closed)."""
    politeness_delay_sec = validate_finite_float(
        politeness_delay_sec, field_name="politeness_delay_sec", min_value=0.0, inclusive_min=True
    )
    retries = _validate_positive_int(retries, field_name="retries")
    timeout = validate_finite_float(timeout, field_name="timeout", min_value=0.0, inclusive_min=False)
    base_backoff = validate_finite_float(
        base_backoff, field_name="base_backoff", min_value=0.0, inclusive_min=True
    )

    norm_doi, doi_malformed = _parse_optional_doi(doi, allow_bindingdb=True)
    if doi_malformed:
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=str(doi),
            error="invalid_doi_format",
        )
    norm_pmid, pmid_malformed = _parse_optional_pmid(pmid)
    if pmid_malformed:
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=str(pmid),
            error="invalid_pmid_format",
        )
    if not norm_doi and not norm_pmid:
        if is_bindingdb_dataset_doi(doi):
            return None, None
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=str(doi or pmid or "unknown"),
            error="missing_valid_doi_or_pmid",
        )

    cache_key = f"doi:{norm_doi}" if norm_doi else f"pmid:{norm_pmid}"
    if not is_pubpeer_enabled():
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=cache_key,
            error="pubpeer_disabled_by_LITMUS_PUBPEER_ENABLED",
        )

    local_cache = cache or LitmusCache()
    if not refresh:
        cached = local_cache.get_json(PUBPEER_CACHE_NAMESPACE, cache_key)
        if cached is not None:
            if _is_valid_cached_pubpeer(cached, norm_doi=norm_doi, norm_pmid=norm_pmid):
                return cached, None
            if not _is_structurally_valid_cached_pubpeer(cached):
                _cache_evict_best_effort(local_cache, PUBPEER_CACHE_NAMESPACE, cache_key)

    devkey = os.environ.get("LITMUS_PUBPEER_DEVKEY", "").strip()
    if not devkey:
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=cache_key,
            error="pubpeer_devkey_not_configured",
        )

    url = os.environ.get("LITMUS_PUBPEER_URL", DEFAULT_PUBPEER_URL).strip() or DEFAULT_PUBPEER_URL
    body: dict[str, Any] = {"dois": [norm_doi]} if norm_doi else {"pmids": [norm_pmid]}
    body["devkey"] = devkey

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    own_client = client is None
    sess = client or httpx.Client(headers=headers, timeout=timeout, follow_redirects=True)
    last_err: str | None = None
    try:
        _polite_sleep(politeness_delay_sec, sess)
        for attempt in range(retries):
            try:
                resp = sess.post(url, json=body, headers=headers, timeout=timeout)
                if resp.status_code == 200:
                    text = resp.text.strip()
                    if not text or text.startswith("<"):
                        return None, FailedQueryRecord(
                            source="pubpeer",
                            endpoint=cache_key,
                            error="empty_or_html_body_with_http_200",
                        )
                    try:
                        parsed_json = json.loads(text)
                    except ValueError as exc:
                        return None, FailedQueryRecord(
                            source="pubpeer",
                            endpoint=cache_key,
                            error=f"malformed_json:{exc}",
                        )
                    normalized, parse_err = _parse_pubpeer_payload_checked(
                        parsed_json, norm_doi=norm_doi, norm_pmid=norm_pmid
                    )
                    if normalized is None:
                        return None, FailedQueryRecord(
                            source="pubpeer",
                            endpoint=cache_key,
                            error=parse_err or "unexpected_pubpeer_schema",
                        )
                    normalized["cached_at_utc"] = datetime.now(UTC).isoformat()
                    _cache_set_best_effort(local_cache, PUBPEER_CACHE_NAMESPACE, cache_key, normalized)
                    return normalized, None
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    _polite_sleep(base_backoff * (2**attempt), sess)
                    continue
                return None, FailedQueryRecord(
                    source="pubpeer",
                    endpoint=cache_key,
                    error=f"HTTP {resp.status_code}",
                )
            except (httpx.HTTPError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                _polite_sleep(base_backoff * (2**attempt), sess)
        return None, FailedQueryRecord(
            source="pubpeer",
            endpoint=cache_key,
            error=last_err or "pubpeer_request_failed",
        )
    finally:
        if own_client:
            sess.close()


# ---------------------------------------------------------------------------
# Reference Resolution Helpers (ChEMBL Document/Assay, PubChem AID, PDB, PMID)
# ---------------------------------------------------------------------------


def _parse_chembl_document_row(
    expected_id: str,
    data: dict[str, Any],
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Validate and normalize a single ChEMBL document JSON object."""
    raw_doc_id = data.get("document_chembl_id")
    returned_id = raw_doc_id.strip().upper() if isinstance(raw_doc_id, str) else ""
    if not returned_id:
        return None, FailedQueryRecord(
            source="chembl_document",
            endpoint=expected_id,
            error="chembl_document_missing_id",
        )
    if returned_id != expected_id:
        return None, FailedQueryRecord(
            source="chembl_document",
            endpoint=expected_id,
            error=f"chembl_document_id_mismatch:{returned_id}",
        )
    doi, doi_malformed = _parse_optional_doi(data.get("doi"), allow_bindingdb=True)
    if doi_malformed:
        return None, FailedQueryRecord(
            source="chembl_document",
            endpoint=expected_id,
            error="malformed_chembl_document_doi",
        )
    pmid, pmid_malformed = _parse_optional_pmid(data.get("pubmed_id"))
    if pmid_malformed:
        return None, FailedQueryRecord(
            source="chembl_document",
            endpoint=expected_id,
            error="malformed_chembl_document_pmid",
        )
    payload = {
        "chembl_document_id": expected_id,
        "doi": doi,
        "pmid": pmid,
        "title": _clean_optional_str(data.get("title")),
        "journal": _clean_optional_str(data.get("journal_full_title"))
        or _clean_optional_str(data.get("journal")),
        "year": _parse_optional_year(data.get("year")),
        "citation_present": bool(doi or pmid),
        "cached_at_utc": datetime.now(UTC).isoformat(),
    }
    return payload, None


def _is_valid_cached_chembl_document(cached: Any, expected_id: str) -> bool:
    if not isinstance(cached, dict) or cached.get("chembl_document_id") != expected_id:
        return False
    doi = cached.get("doi")
    if doi is not None and (
        not isinstance(doi, str) or is_bindingdb_dataset_doi(doi) or normalize_doi(doi) != doi
    ):
        return False
    pmid = cached.get("pmid")
    if pmid is not None and (not isinstance(pmid, str) or normalize_pmid(pmid) != pmid):
        return False
    for sk in ("title", "journal"):
        if cached.get(sk) is not None and not isinstance(cached.get(sk), str):
            return False
    yr = cached.get("year")
    if yr is not None and (
        isinstance(yr, bool) or not isinstance(yr, int) or not (1800 <= yr <= 2100)
    ):
        return False
    cit_present = cached.get("citation_present")
    if not isinstance(cit_present, bool) or cit_present != bool(doi or pmid):
        return False
    if not _is_valid_iso_timestamp(cached.get("cached_at_utc")):
        return False
    return cit_present or _is_cache_fresh(cached, EMPTY_CITATION_TTL)


def resolve_chembl_document(
    doc_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool = False,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Resolve a ChEMBL document ID (`CHEMBL...`) to `{doi, pmid, title, journal, year}`."""
    if not isinstance(doc_id, str):
        return None, FailedQueryRecord(
            source="chembl_document", endpoint=str(doc_id), error="invalid_chembl_document_id"
        )
    norm_id = doc_id.strip().upper()
    if not _CHEMBL_ID_RE.match(norm_id):
        return None, FailedQueryRecord(
            source="chembl_document", endpoint=doc_id, error="invalid_chembl_document_id"
        )
    if not refresh:
        cached = cache.get_json(CHEMBL_DOC_CACHE_NAMESPACE, norm_id)
        if cached is not None:
            if _is_valid_cached_chembl_document(cached, norm_id):
                return cached, None
            _cache_evict_best_effort(cache, CHEMBL_DOC_CACHE_NAMESPACE, norm_id)

    res = http_get_json_resilient(client, f"{CHEMBL_BASE}/document/{norm_id}.json", retries=2)
    if not res.ok or not isinstance(res.data, dict):
        return None, FailedQueryRecord(
            source="chembl_document",
            endpoint=norm_id,
            error=res.error or "chembl_document_fetch_failed",
        )
    payload, err = _parse_chembl_document_row(norm_id, res.data)
    if err is not None or payload is None:
        return None, err
    _cache_set_best_effort(cache, CHEMBL_DOC_CACHE_NAMESPACE, norm_id, payload)
    return payload, None


def _is_valid_cached_chembl_assay(cached: Any, expected_id: str) -> bool:
    if not isinstance(cached, dict) or cached.get("assay_chembl_id") != expected_id:
        return False
    doc_id = cached.get("document_chembl_id")
    if doc_id is not None and (
        not isinstance(doc_id, str) or not _CHEMBL_ID_RE.match(doc_id) or doc_id != doc_id.upper()
    ):
        return False
    for sk in ("cell_name", "cell_chembl_id", "description"):
        if cached.get(sk) is not None and not isinstance(cached.get(sk), str):
            return False
    doc_present = cached.get("document_present")
    if not isinstance(doc_present, bool) or doc_present != bool(doc_id):
        return False
    if not _is_valid_iso_timestamp(cached.get("cached_at_utc")):
        return False
    return doc_present or _is_cache_fresh(cached, EMPTY_CITATION_TTL)


def resolve_chembl_assay_metadata(
    assay_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool = False,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Resolve a ChEMBL assay ID to `{document_chembl_id, cell_name, cell_chembl_id, description}`."""
    if not isinstance(assay_id, str):
        return None, FailedQueryRecord(
            source="chembl_assay", endpoint=str(assay_id), error="invalid_chembl_assay_id"
        )
    norm_id = assay_id.strip().upper()
    if not _CHEMBL_ID_RE.match(norm_id):
        return None, FailedQueryRecord(
            source="chembl_assay", endpoint=assay_id, error="invalid_chembl_assay_id"
        )
    if not refresh:
        cached = cache.get_json(CHEMBL_ASSAY_CACHE_NAMESPACE, norm_id)
        if cached is not None:
            if _is_valid_cached_chembl_assay(cached, norm_id):
                return cached, None
            _cache_evict_best_effort(cache, CHEMBL_ASSAY_CACHE_NAMESPACE, norm_id)

    res = http_get_json_resilient(client, f"{CHEMBL_BASE}/assay/{norm_id}.json", retries=2)
    if not res.ok or not isinstance(res.data, dict):
        return None, FailedQueryRecord(
            source="chembl_assay",
            endpoint=norm_id,
            error=res.error or "chembl_assay_fetch_failed",
        )
    data = res.data
    raw_assay_id = data.get("assay_chembl_id")
    returned_id = raw_assay_id.strip().upper() if isinstance(raw_assay_id, str) else ""
    if not returned_id:
        return None, FailedQueryRecord(
            source="chembl_assay",
            endpoint=norm_id,
            error="chembl_assay_missing_id",
        )
    if returned_id != norm_id:
        return None, FailedQueryRecord(
            source="chembl_assay",
            endpoint=norm_id,
            error=f"chembl_assay_id_mismatch:{returned_id}",
        )
    doc_chembl_id, doc_malformed = _parse_optional_chembl_id(data.get("document_chembl_id"))
    if doc_malformed:
        return None, FailedQueryRecord(
            source="chembl_assay",
            endpoint=norm_id,
            error="malformed_chembl_assay_document_id",
        )
    cell_cid_raw = _clean_optional_str(data.get("cell_chembl_id"))
    payload = {
        "assay_chembl_id": norm_id,
        "document_chembl_id": doc_chembl_id,
        "cell_name": _clean_optional_str(data.get("assay_cell_type")),
        "cell_chembl_id": cell_cid_raw.upper() if cell_cid_raw else None,
        "description": _clean_optional_str(data.get("description")),
        "document_present": bool(doc_chembl_id),
        "cached_at_utc": datetime.now(UTC).isoformat(),
    }
    _cache_set_best_effort(cache, CHEMBL_ASSAY_CACHE_NAMESPACE, norm_id, payload)
    return payload, None


def _extract_pubchem_descr_aid(descr: dict[str, Any]) -> int | None:
    aid_node = descr.get("aid")
    raw_aid: Any = None
    if isinstance(aid_node, dict):
        raw_aid = aid_node.get("id")
    elif aid_node is not None and not isinstance(aid_node, bool):
        raw_aid = aid_node
    if raw_aid is None or isinstance(raw_aid, bool):
        return None
    if isinstance(raw_aid, int):
        return raw_aid if raw_aid > 0 else None
    if isinstance(raw_aid, str):
        s = raw_aid.strip()
        if s.isascii() and s.isdigit():
            val = int(s)
            return val if val > 0 else None
    return None


def _parse_pubchem_descr_xrefs_checked(
    descr: dict[str, Any],
) -> tuple[tuple[list[str], list[str], str | None] | None, str | None]:
    """Validate and extract `(dois, pmids, name)` from a PubChem BioAssay `descr` dict."""
    raw_name = descr.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        return None, "malformed_pubchem_descr_name"
    title = _clean_optional_str(raw_name)

    raw_xref = descr.get("xref")
    if raw_xref is None:
        xref_list: list[Any] = []
    elif isinstance(raw_xref, list):
        xref_list = raw_xref
    else:
        return None, "malformed_pubchem_aid_xref_schema"

    pmids: list[str] = []
    dois: list[str] = []
    for entry in xref_list:
        if not isinstance(entry, dict):
            return None, "malformed_pubchem_aid_xref_entry"
        inner_raw = entry.get("xref")
        if inner_raw is None:
            inner: dict[str, Any] = {}
        elif isinstance(inner_raw, dict):
            inner = inner_raw
        else:
            return None, "malformed_pubchem_aid_xref_inner"

        for cand_pmid in (
            entry.get("pubmed_id"),
            entry.get("pmid"),
            inner.get("pmid"),
            inner.get("pubmed_id"),
        ):
            np, p_bad = _parse_optional_pmid(cand_pmid)
            if p_bad:
                return None, "malformed_pubchem_xref_pmid"
            if np and np not in pmids:
                pmids.append(np)

        for cand_doi in (entry.get("doi"), inner.get("doi")):
            nd, d_bad = _parse_optional_doi(cand_doi, allow_bindingdb=True)
            if d_bad:
                return None, "malformed_pubchem_xref_doi"
            if nd and nd not in dois:
                dois.append(nd)

    return (dois, pmids, title), None


def _extract_xrefs_from_pubchem_descr(descr: dict[str, Any]) -> tuple[list[str], list[str], str | None]:
    parsed, err = _parse_pubchem_descr_xrefs_checked(descr)
    if err is not None or parsed is None:
        return [], [], None
    return parsed


def _is_valid_cached_pubchem_aid_xref(cached: Any, expected_aid: int) -> bool:
    if not isinstance(cached, dict):
        return False
    c_aid = cached.get("aid")
    if isinstance(c_aid, bool) or not isinstance(c_aid, int) or c_aid != expected_aid:
        return False
    dois = cached.get("dois")
    pmids = cached.get("pmids")
    if not isinstance(dois, list) or not isinstance(pmids, list):
        return False
    for d in dois:
        if not isinstance(d, str) or is_bindingdb_dataset_doi(d) or normalize_doi(d) != d:
            return False
    for p in pmids:
        if not isinstance(p, str) or normalize_pmid(p) != p:
            return False
    if len(set(dois)) != len(dois) or len(set(pmids)) != len(pmids):
        return False
    if cached.get("name") is not None and not isinstance(cached.get("name"), str):
        return False
    cit_present = cached.get("citation_present")
    if not isinstance(cit_present, bool) or cit_present != bool(dois or pmids):
        return False
    if not _is_valid_iso_timestamp(cached.get("cached_at_utc")):
        return False
    return cit_present or _is_cache_fresh(cached, EMPTY_CITATION_TTL)


def resolve_pubchem_aid_citations(
    aid: int,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool = False,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Resolve a PubChem BioAssay AID description to linked `{dois, pmids, name}`."""
    if isinstance(aid, bool) or not isinstance(aid, int) or aid <= 0:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error="invalid_pubchem_aid",
        )
    ck = f"aid:{aid}"
    if not refresh:
        cached = cache.get_json(PUBCHEM_AID_XREF_CACHE_NAMESPACE, ck)
        if cached is not None:
            if _is_valid_cached_pubchem_aid_xref(cached, aid):
                return cached, None
            _cache_evict_best_effort(cache, PUBCHEM_AID_XREF_CACHE_NAMESPACE, ck)
        existing_descr = cache.get_json("pubchem_aid_descr_v2", f"aid_descr_v2:{aid}")
        if isinstance(existing_descr, dict) and _extract_pubchem_descr_aid(existing_descr) == aid:
            parsed_existing, existing_err = _parse_pubchem_descr_xrefs_checked(existing_descr)
            if existing_err is None and parsed_existing is not None:
                dois, pmids, name = parsed_existing
                # Reuse cross-module descr cache only on verified positive citation hits.
                if dois or pmids:
                    payload = {
                        "aid": aid,
                        "dois": dois,
                        "pmids": pmids,
                        "name": name,
                        "citation_present": True,
                        "cached_at_utc": datetime.now(UTC).isoformat(),
                    }
                    _cache_set_best_effort(cache, PUBCHEM_AID_XREF_CACHE_NAMESPACE, ck, payload)
                    return payload, None

    res = http_get_json_resilient(
        client, f"{PUBCHEM_BASE}/assay/aid/{aid}/description/JSON", retries=2
    )
    if not res.ok or not isinstance(res.data, dict):
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error=res.error or "pubchem_aid_description_failed",
        )

    descr: dict[str, Any] | None = None
    if "PC_AssayContainer" in res.data:
        containers = res.data.get("PC_AssayContainer")
        if isinstance(containers, list) and len(containers) == 1 and isinstance(containers[0], dict):
            assay_obj = containers[0].get("assay")
            if isinstance(assay_obj, dict) and isinstance(assay_obj.get("descr"), dict):
                descr = assay_obj["descr"]
    elif isinstance(res.data.get("PC_AssayDescription"), dict):
        descr = res.data["PC_AssayDescription"]

    if descr is None:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error="unexpected_pubchem_description_schema",
        )

    returned_aid = _extract_pubchem_descr_aid(descr)
    if returned_aid is None:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error="pubchem_aid_missing_id",
        )
    if returned_aid != aid:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error=f"pubchem_aid_mismatch:{returned_aid}",
        )

    parsed_xrefs, xref_err = _parse_pubchem_descr_xrefs_checked(descr)
    if xref_err is not None or parsed_xrefs is None:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error=xref_err or "malformed_pubchem_aid_xref_schema",
        )
    dois, pmids, name = parsed_xrefs
    payload = {
        "aid": aid,
        "dois": dois,
        "pmids": pmids,
        "name": name,
        "citation_present": bool(dois or pmids),
        "cached_at_utc": datetime.now(UTC).isoformat(),
    }
    _cache_set_best_effort(cache, PUBCHEM_AID_XREF_CACHE_NAMESPACE, ck, payload)
    return payload, None


def _is_valid_cached_rcsb_citation(cached: Any, expected_pid: str) -> bool:
    if not isinstance(cached, dict) or cached.get("pdb_id") != expected_pid:
        return False
    doi = cached.get("doi")
    if doi is not None and (
        not isinstance(doi, str) or is_bindingdb_dataset_doi(doi) or normalize_doi(doi) != doi
    ):
        return False
    pmid = cached.get("pmid")
    if pmid is not None and (not isinstance(pmid, str) or normalize_pmid(pmid) != pmid):
        return False
    for sk in ("title", "journal"):
        if cached.get(sk) is not None and not isinstance(cached.get(sk), str):
            return False
    yr = cached.get("year")
    if yr is not None and (
        isinstance(yr, bool) or not isinstance(yr, int) or not (1800 <= yr <= 2100)
    ):
        return False
    cit_present = cached.get("citation_present")
    if not isinstance(cit_present, bool) or cit_present != bool(doi or pmid):
        return False
    if not _is_valid_iso_timestamp(cached.get("cached_at_utc")):
        return False
    return cit_present or _is_cache_fresh(cached, EMPTY_CITATION_TTL)


def resolve_pdb_primary_citations(
    pdb_ids: Sequence[str],
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[FailedQueryRecord]]:
    """Resolve primary citation DOIs/PMIDs for one or more PDB entry IDs via RCSB GraphQL."""
    _validate_non_str_sequence(pdb_ids, field_name="pdb_ids")
    out: dict[str, dict[str, Any]] = {}
    failed: list[FailedQueryRecord] = []
    missing: list[str] = []

    for raw_id in pdb_ids:
        if raw_id is None or not isinstance(raw_id, str):
            raise ValueError(f"pdb_ids entries must be strings (got {raw_id!r}).")
        pid = raw_id.strip().upper()
        if not pid:
            continue
        if not refresh:
            cached = cache.get_json(RCSB_CITATION_CACHE_NAMESPACE, pid)
            if cached is not None:
                if _is_valid_cached_rcsb_citation(cached, pid):
                    out[pid] = cached
                    continue
                _cache_evict_best_effort(cache, RCSB_CITATION_CACHE_NAMESPACE, pid)
        if pid not in missing:
            missing.append(pid)

    for idx in range(0, len(missing), 40):
        chunk = missing[idx : idx + 40]
        chunk_set = set(chunk)
        gr = http_post_json_resilient(
            client,
            RCSB_GRAPHQL_URL,
            {"query": _RCSB_PRIMARY_CITATION_GQL, "variables": {"ids": chunk}},
            retries=2,
        )
        if not gr.ok or not isinstance(gr.data, dict):
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=",".join(chunk[:5]),
                    error=gr.error or "rcsb_graphql_failed",
                )
            )
            continue
        raw_errors = gr.data.get("errors")
        if raw_errors:
            if isinstance(raw_errors, list):
                err_msg = "; ".join(
                    str(e.get("message") or e) if isinstance(e, dict) else str(e)
                    for e in raw_errors
                )[:240]
            else:
                err_msg = str(raw_errors)[:240]
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=",".join(chunk[:5]),
                    error=f"graphql_error:{err_msg}",
                )
            )
            continue
        data_node = gr.data.get("data")
        entries = data_node.get("entries") if isinstance(data_node, dict) else None
        if not isinstance(entries, list):
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=",".join(chunk[:5]),
                    error="unexpected_rcsb_graphql_schema",
                )
            )
            continue

        # Pass 1: detect malformed entry objects and duplicate requested PDB IDs in the chunk.
        malformed_entries = 0
        pid_counts: dict[str, int] = {}
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("rcsb_id"), str)
                or not entry["rcsb_id"].strip()
            ):
                malformed_entries += 1
                continue
            pid = entry["rcsb_id"].strip().upper()
            if pid not in chunk_set:
                continue
            pid_counts[pid] = pid_counts.get(pid, 0) + 1

        if malformed_entries:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=",".join(chunk[:5]),
                    error=f"malformed_rcsb_graphql_entry:count={malformed_entries}",
                )
            )

        dup_pids = {p for p, cnt in pid_counts.items() if cnt > 1}
        seen_in_chunk: set[str] = set()
        for pid in sorted(dup_pids):
            seen_in_chunk.add(pid)
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=pid,
                    error="duplicate_rcsb_graphql_entry",
                )
            )

        # Pass 2: validate and cache each unique requested entry.
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("rcsb_id"), str)
                or not entry["rcsb_id"].strip()
            ):
                continue
            pid = entry["rcsb_id"].strip().upper()
            if pid not in chunk_set or pid in dup_pids:
                continue
            seen_in_chunk.add(pid)
            if "rcsb_primary_citation" not in entry:
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql_citation",
                        endpoint=pid,
                        error="missing_rcsb_primary_citation_field",
                    )
                )
                continue
            cit_raw = entry["rcsb_primary_citation"]
            if cit_raw is None:
                cit: dict[str, Any] = {}
            elif isinstance(cit_raw, dict):
                cit = cit_raw
            else:
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql_citation",
                        endpoint=pid,
                        error="invalid_rcsb_primary_citation_field",
                    )
                )
                continue
            doi, doi_malformed = _parse_optional_doi(
                cit.get("pdbx_database_id_DOI"), allow_bindingdb=True
            )
            if doi_malformed:
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql_citation",
                        endpoint=pid,
                        error="malformed_rcsb_citation_doi",
                    )
                )
                continue
            pmid, pmid_malformed = _parse_optional_pmid(cit.get("pdbx_database_id_PubMed"))
            if pmid_malformed:
                failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql_citation",
                        endpoint=pid,
                        error="malformed_rcsb_citation_pmid",
                    )
                )
                continue
            rec = {
                "pdb_id": pid,
                "doi": doi,
                "pmid": pmid,
                "title": _clean_optional_str(cit.get("title")),
                "journal": _clean_optional_str(cit.get("rcsb_journal_abbrev")),
                "year": _parse_optional_year(cit.get("year")),
                "citation_present": bool(doi or pmid),
                "cached_at_utc": datetime.now(UTC).isoformat(),
            }
            _cache_set_best_effort(cache, RCSB_CITATION_CACHE_NAMESPACE, pid, rec)
            out[pid] = rec

        missing_from_resp = sorted(chunk_set - seen_in_chunk)
        if missing_from_resp:
            failed.append(
                FailedQueryRecord(
                    source="rcsb_graphql_citation",
                    endpoint=",".join(missing_from_resp[:5]),
                    error=f"missing_entries_in_graphql:{missing_from_resp[:5]}",
                )
            )

    return out, failed


def _is_valid_cached_pmid_to_doi(cached: Any, norm_pmid: str) -> bool:
    if not isinstance(cached, dict) or cached.get("pmid") != norm_pmid:
        return False
    doi = cached.get("doi")
    if (
        not isinstance(doi, str)
        or is_bindingdb_dataset_doi(doi)
        or normalize_doi(doi) != doi
    ):
        return False
    for sk in ("title", "journal"):
        if cached.get(sk) is not None and not isinstance(cached.get(sk), str):
            return False
    yr = cached.get("year")
    if yr is not None and (
        isinstance(yr, bool) or not isinstance(yr, int) or not (1800 <= yr <= 2100)
    ):
        return False
    return _is_valid_iso_timestamp(cached.get("cached_at_utc"))


def resolve_pmid_to_doi(
    pmid: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool = False,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Convert a PMID to `{doi, title, journal, year}` via Europe PMC REST search (fail-closed)."""
    norm_pmid = normalize_pmid(pmid)
    if norm_pmid is None:
        return None, FailedQueryRecord(
            source="pmid_id_converter", endpoint=str(pmid), error="invalid_pmid_format"
        )
    if not refresh:
        cached = cache.get_json(PMID_TO_DOI_CACHE_NAMESPACE, norm_pmid)
        if cached is not None:
            if _is_valid_cached_pmid_to_doi(cached, norm_pmid):
                return cached, None
            _cache_evict_best_effort(cache, PMID_TO_DOI_CACHE_NAMESPACE, norm_pmid)

    res = http_get_json_resilient(
        client,
        f"{EUROPEPMC_REST_BASE}/search",
        params={
            "query": f"EXT_ID:{norm_pmid} AND SRC:MED",
            "format": "json",
            "resultType": "lite",
            "pageSize": 5,
        },
        retries=2,
    )
    if not res.ok or not isinstance(res.data, dict):
        return None, FailedQueryRecord(
            source="pmid_id_converter",
            endpoint=f"PMID:{norm_pmid}",
            error=res.error or "europepmc_id_lookup_failed",
        )
    rl = res.data.get("resultList")
    results = rl.get("result") if isinstance(rl, dict) else None
    if not isinstance(results, list):
        return None, FailedQueryRecord(
            source="pmid_id_converter",
            endpoint=f"PMID:{norm_pmid}",
            error="unexpected_europepmc_schema",
        )

    matched_rows_by_doi: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        if not isinstance(row, dict):
            return None, FailedQueryRecord(
                source="pmid_id_converter",
                endpoint=f"PMID:{norm_pmid}",
                error="unexpected_europepmc_schema",
            )
        if normalize_pmid(row.get("pmid")) != norm_pmid:
            continue
        med_err = validate_europepmc_med_row(row, norm_pmid, normalize_pmid)
        if med_err is not None:
            return None, FailedQueryRecord(
                source="pmid_id_converter",
                endpoint=f"PMID:{norm_pmid}",
                error=med_err,
            )
        doi, doi_malformed = _parse_optional_doi(row.get("doi"), allow_bindingdb=True)
        if doi_malformed:
            return None, FailedQueryRecord(
                source="pmid_id_converter",
                endpoint=f"PMID:{norm_pmid}",
                error="malformed_europepmc_doi",
            )
        if doi is not None:
            matched_rows_by_doi.setdefault(doi, []).append(row)

    if len(matched_rows_by_doi) > 1:
        return None, FailedQueryRecord(
            source="pmid_id_converter",
            endpoint=f"PMID:{norm_pmid}",
            error="ambiguous_doi_for_pmid",
        )

    if len(matched_rows_by_doi) == 1:
        doi, rows_for_doi = next(iter(matched_rows_by_doi.items()))
        titles = sorted(
            {t for r in rows_for_doi if (t := _clean_optional_str(r.get("title"))) is not None}
        )
        journals = sorted(
            {
                j
                for r in rows_for_doi
                if (j := _clean_optional_str(r.get("journalTitle"))) is not None
            }
        )
        years = sorted(
            {y for r in rows_for_doi if (y := _parse_optional_year(r.get("pubYear"))) is not None}
        )
        payload = {
            "pmid": norm_pmid,
            "doi": doi,
            "title": titles[0] if titles else None,
            "journal": journals[0] if journals else None,
            "year": years[0] if years else None,
            "cached_at_utc": datetime.now(UTC).isoformat(),
        }
        _cache_set_best_effort(cache, PMID_TO_DOI_CACHE_NAMESPACE, norm_pmid, payload)
        return payload, None

    return None, FailedQueryRecord(
        source="pmid_id_converter",
        endpoint=f"PMID:{norm_pmid}",
        error="doi_not_found_for_pmid",
    )


# ---------------------------------------------------------------------------
# Target-Centric Reference & Cell-Line Discovery (`--uniprot`)
# ---------------------------------------------------------------------------


@dataclass
class _PaperAccumulator:
    doi: str | None = None
    pmid: str | None = None
    chembl_document_id: str | None = None
    title: str | None = None
    journal: str | None = None
    year: int | None = None
    assay_ids: list[str] = field(default_factory=list)
    pdb_ids: list[str] = field(default_factory=list)
    incomplete_reason: str | None = None

    def add_assay(self, assay_id: str | None) -> None:
        if assay_id and assay_id not in self.assay_ids:
            self.assay_ids.append(assay_id)

    def add_pdb(self, pdb_id: str | None) -> None:
        if pdb_id:
            up = pdb_id.upper()
            if up not in self.pdb_ids:
                self.pdb_ids.append(up)

    def merge_metadata(
        self,
        *,
        pmid: str | None = None,
        chembl_document_id: str | None = None,
        title: str | None = None,
        journal: str | None = None,
        year: int | None = None,
    ) -> None:
        if pmid and not self.pmid:
            self.pmid = pmid
        if chembl_document_id and not self.chembl_document_id:
            self.chembl_document_id = chembl_document_id
        if title and not self.title:
            self.title = title
        if journal and not self.journal:
            self.journal = journal
        if year is not None and self.year is None:
            self.year = year


def _collect_chembl_target_references(
    chembl_tids: Sequence[str],
    *,
    client: httpx.Client,
    cache: LitmusCache,
    iclac_register: dict[str, Any],
    refresh: bool,
    max_chembl_assays_per_target: int,
    cell_flags_by_key: dict[tuple[str | None, str], CellLineFlag],
    raw_refs: list[_PaperAccumulator],
    failed: list[FailedQueryRecord],
    caps_hit: list[str],
) -> int:
    """Paginate ChEMBL target assays and fetch linked documents into `raw_refs`."""
    omitted_by_cap = 0
    doc_to_assays: dict[str, list[str]] = {}
    for tid in chembl_tids:
        offset = 0
        seen_assay_ids: set[str] = set()
        expected_total: int | None = None
        while True:
            page_limit = min(200, max(0, max_chembl_assays_per_target - len(seen_assay_ids)))
            if page_limit <= 0:
                break
            ar = http_get_json_resilient(client, f"{CHEMBL_BASE}/assay.json", params={"target_chembl_id": tid, "limit": page_limit, "offset": offset}, retries=2)
            if not ar.ok or not isinstance(ar.data, dict):
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=ar.error or "chembl_assay_page_failed"))
                break
            assays, pmeta = ar.data.get("assays"), ar.data.get("page_meta")
            if not isinstance(assays, list) or not isinstance(pmeta, dict):
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error="unexpected_chembl_assay_schema"))
                break
            tot: int | None = None
            if "total_count" in pmeta and pmeta["total_count"] is not None:
                raw_tot = pmeta["total_count"]
                if isinstance(raw_tot, bool) or not isinstance(raw_tot, int) or raw_tot < 0:
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error="malformed_chembl_assay_total_count"))
                    break
                tot = raw_tot
            if expected_total is None and tot is not None:
                expected_total = tot
            elif expected_total is not None and tot is not None and tot != expected_total:
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=f"chembl_assay_total_count_drift:{expected_total}_to_{tot}"))
                break
            added_this_page = 0
            for row in assays:
                if not isinstance(row, dict):
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error="unexpected_chembl_assay_row"))
                    continue
                row_tid = row.get("target_chembl_id").strip().upper() if isinstance(row.get("target_chembl_id"), str) else ""
                if row_tid != tid:
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=f"chembl_assay_target_mismatch:{row_tid or 'missing'}"))
                    continue
                raw_aid_val = row.get("assay_chembl_id")
                aid_str = raw_aid_val.strip().upper() if isinstance(raw_aid_val, str) and _CHEMBL_ID_RE.match(raw_aid_val.strip()) else None
                if not aid_str:
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error="chembl_assay_missing_id"))
                    continue
                if aid_str in seen_assay_ids:
                    continue
                seen_assay_ids.add(aid_str)
                added_this_page += 1
                doc_id, doc_malformed = _parse_optional_chembl_id(row.get("document_chembl_id"))
                _merge_cell_flags(
                    cell_flags_by_key,
                    match_cell_line_against_iclac(
                        cell_name=_clean_optional_str(row.get("assay_cell_type")),
                        cell_chembl_id=(c.upper() if (c := _clean_optional_str(row.get("cell_chembl_id"))) else None),
                        free_text=_clean_optional_str(row.get("description")),
                        assay_id=aid_str,
                        register=iclac_register,
                    ),
                )
                if doc_malformed:
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=aid_str, error=f"malformed_chembl_assay_document_id:{row.get('document_chembl_id')!r}"))
                elif doc_id:
                    lst = doc_to_assays.setdefault(doc_id, [])
                    if aid_str not in lst:
                        lst.append(aid_str)
            unique_count = len(seen_assay_ids)
            offset += len(assays)
            raw_next = pmeta.get("next")
            if raw_next is not None and not isinstance(raw_next, str):
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error="unexpected_chembl_assay_schema"))
                break
            has_next = bool(raw_next and raw_next.strip())
            eff_tot = expected_total if expected_total is not None else tot
            if eff_tot is not None and unique_count > eff_tot:
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=f"inconsistent_chembl_assay_total_count:{unique_count}_exceeds_{eff_tot}"))
                break
            if unique_count >= max_chembl_assays_per_target and (has_next or (eff_tot is not None and eff_tot > unique_count)):
                omitted_by_cap += max(1, eff_tot - unique_count) if eff_tot is not None and eff_tot > unique_count else 1
                caps_hit.append(f"chembl_assays:{tid}:capped_{unique_count}_of_{eff_tot or 'unknown'}")
                break
            if assays and added_this_page == 0 and (has_next or (eff_tot is not None and unique_count < min(eff_tot, max_chembl_assays_per_target))):
                failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=f"chembl_assay_pagination_no_progress:{unique_count}_of_{eff_tot or 'unknown'}"))
                break
            if not assays or not has_next:
                if (not assays and has_next) or (eff_tot is not None and unique_count < min(eff_tot, max_chembl_assays_per_target)):
                    failed.append(FailedQueryRecord(source="chembl_assay", endpoint=f"{tid}:offset={offset}", error=f"truncated_chembl_assay_pagination:{unique_count}_of_{eff_tot if eff_tot is not None else 'unknown'}"))
                break

    doc_ids = sorted(doc_to_assays.keys())
    for idx in range(0, len(doc_ids), 25):
        unresolved: list[str] = []
        for did in doc_ids[idx : idx + 25]:
            if not refresh:
                cached_doc = cache.get_json(CHEMBL_DOC_CACHE_NAMESPACE, did)
                if cached_doc is not None:
                    if _is_valid_cached_chembl_document(cached_doc, did):
                        if cached_doc.get("doi") or cached_doc.get("pmid"):
                            acc = _PaperAccumulator(doi=cached_doc.get("doi"), pmid=cached_doc.get("pmid"), chembl_document_id=did, title=cached_doc.get("title"), journal=cached_doc.get("journal"), year=cached_doc.get("year"))
                            for a_id in doc_to_assays.get(did, []):
                                acc.add_assay(a_id)
                            raw_refs.append(acc)
                        continue
                    _cache_evict_best_effort(cache, CHEMBL_DOC_CACHE_NAMESPACE, did)
            unresolved.append(did)
        if not unresolved:
            continue
        unresolved_set = set(unresolved)
        dr = http_get_json_resilient(client, f"{CHEMBL_BASE}/document.json", params={"document_chembl_id__in": ",".join(unresolved), "limit": 50}, retries=2)
        if not dr.ok or not isinstance(dr.data, dict) or not isinstance(dr.data.get("documents"), list):
            failed.append(FailedQueryRecord(source="chembl_document", endpoint=",".join(unresolved[:5]), error=dr.error or "chembl_document_batch_failed"))
            continue
        malformed_rows = 0
        doc_counts: dict[str, int] = {}
        for drow in dr.data["documents"]:
            if not isinstance(drow, dict) or not isinstance(drow.get("document_chembl_id"), str) or not drow["document_chembl_id"].strip():
                malformed_rows += 1
                continue
            did = drow["document_chembl_id"].strip().upper()
            if did in unresolved_set:
                doc_counts[did] = doc_counts.get(did, 0) + 1
        if malformed_rows:
            failed.append(FailedQueryRecord(source="chembl_document", endpoint=",".join(unresolved[:5]), error=f"malformed_chembl_document_row:count={malformed_rows}"))
        dup_dids = {d for d, cnt in doc_counts.items() if cnt > 1}
        seen_docs: set[str] = set(dup_dids)
        for did in sorted(dup_dids):
            failed.append(FailedQueryRecord(source="chembl_document", endpoint=did, error="duplicate_chembl_document_in_batch"))
        for drow in dr.data["documents"]:
            if not isinstance(drow, dict) or not isinstance(drow.get("document_chembl_id"), str) or not drow["document_chembl_id"].strip():
                continue
            did = drow["document_chembl_id"].strip().upper()
            if did not in unresolved_set or did in dup_dids:
                continue
            seen_docs.add(did)
            doc_payload, doc_err = _parse_chembl_document_row(did, drow)
            if doc_err is not None or doc_payload is None:
                if doc_err is not None:
                    failed.append(doc_err)
                continue
            _cache_set_best_effort(cache, CHEMBL_DOC_CACHE_NAMESPACE, did, doc_payload)
            if doc_payload["doi"] or doc_payload["pmid"]:
                acc = _PaperAccumulator(doi=doc_payload["doi"], pmid=doc_payload["pmid"], chembl_document_id=did, title=doc_payload["title"], journal=doc_payload["journal"], year=doc_payload["year"])
                for a_id in doc_to_assays.get(did, []):
                    acc.add_assay(a_id)
                raw_refs.append(acc)
        missing_docs = sorted(unresolved_set - seen_docs)
        if missing_docs:
            failed.append(FailedQueryRecord(source="chembl_document", endpoint=",".join(missing_docs[:5]), error=f"missing_documents_in_batch:{missing_docs[:5]}"))
    return omitted_by_cap


def _collect_pubchem_aid_references(
    uid: str,
    dynamic_aids: Sequence[tuple[int, str]],
    *,
    client: httpx.Client,
    cache: LitmusCache,
    iclac_register: dict[str, Any],
    refresh: bool,
    cell_flags_by_key: dict[tuple[str | None, str], CellLineFlag],
    raw_refs: list[_PaperAccumulator],
    failed: list[FailedQueryRecord],
) -> list[int]:
    """Resolve citations and ICLAC cell lines for curated and dynamic PubChem AIDs."""
    curated = CURATED_TARGET_AIDS.get(uid, {})
    pubchem_aids = list(
        dict.fromkeys(
            [*(int(a) for role_key in ("primary_qhts", "biophysical_dsf", "confirmatory") for a in curated.get(role_key, [])), *(int(da) for da, _ in dynamic_aids)]
        )
    )
    aids_checked: list[int] = []
    for aid_num in pubchem_aids:
        aid_info, aid_err = resolve_pubchem_aid_citations(aid_num, client=client, cache=cache, refresh=refresh)
        if aid_err is not None:
            failed.append(aid_err)
            continue
        aids_checked.append(aid_num)
        if aid_info is None:
            continue
        aid_tag = f"AID:{aid_num}"
        _merge_cell_flags(cell_flags_by_key, match_cell_line_against_iclac(free_text=aid_info.get("name"), assay_id=aid_tag, register=iclac_register))
        for d_val in aid_info.get("dois") or []:
            acc = _PaperAccumulator(doi=d_val)
            acc.add_assay(aid_tag)
            raw_refs.append(acc)
        for p_val in aid_info.get("pmids") or []:
            acc = _PaperAccumulator(pmid=p_val)
            acc.add_assay(aid_tag)
            raw_refs.append(acc)
    return aids_checked


def _collect_bindingdb_target_references(
    uid: str,
    *,
    client: httpx.Client,
    downstream_cache: Any,
    refresh: bool,
    raw_refs: list[_PaperAccumulator],
    failed: list[FailedQueryRecord],
) -> None:
    """Collect paper DOIs and PMIDs from BindingDB target rows."""
    bdb_rows, bdb_err = _call_with_optional_refresh(fetch_bindingdb_ligands_for_uniprot, uid, refresh=refresh, client=client, cache=downstream_cache)
    if bdb_err is not None:
        failed.append(bdb_err)
        return
    for brow in bdb_rows:
        if not isinstance(brow, dict):
            failed.append(FailedQueryRecord(source="bindingdb", endpoint=uid, error="unexpected_bindingdb_row_schema"))
            continue
        doi = None if is_bindingdb_dataset_doi(brow.get("doi")) else normalize_doi(brow.get("doi"))
        pmid = normalize_pmid(brow.get("pmid"))
        if doi or pmid:
            acc = _PaperAccumulator(doi=doi, pmid=pmid)
            acc.add_assay(f"BDB:{brow.get('patent_id') or (f'PMID:{pmid}' if pmid else f'DOI:{doi}')}")
            raw_refs.append(acc)


def _collect_rcsb_target_references(
    uid: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    refresh: bool,
    max_pdb_entries: int,
    raw_refs: list[_PaperAccumulator],
    failed: list[FailedQueryRecord],
    caps_hit: list[str],
) -> tuple[int, int]:
    """Paginate RCSB PDB entries for a UniProt ID and resolve their primary citations."""
    pdb_ids: list[str] = []
    seen_pdb_ids: set[str] = set()
    expected_total: int | None = None
    start = omitted_by_cap = 0
    while len(pdb_ids) < max_pdb_entries:
        q = {
            "query": {
                "type": "terminal", "service": "text",
                "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": uid},
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": start, "rows": min(100, max_pdb_entries - len(pdb_ids))}},
        }
        sr = http_post_json_resilient(client, RCSB_SEARCH_URL, q, retries=2)
        if not sr.ok:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=sr.error or "rcsb_search_failed"))
            break
        if sr.status_code == 204:
            if start > 0 or (expected_total is not None and expected_total > len(pdb_ids)):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"rcsb_search_early_204:{len(pdb_ids)}_of_{expected_total or 'unknown'}"))
            break
        if not isinstance(sr.data, dict) or not isinstance(sr.data.get("result_set"), list):
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error="unexpected_rcsb_search_schema"))
            break
        raw_tot_cnt = sr.data.get("total_count")
        if isinstance(raw_tot_cnt, bool) or not isinstance(raw_tot_cnt, int) or raw_tot_cnt < 0:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error="malformed_rcsb_search_total_count"))
            break
        if expected_total is None:
            expected_total = raw_tot_cnt
        elif raw_tot_cnt != expected_total:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"rcsb_search_total_count_drift:{expected_total}_to_{raw_tot_cnt}"))
            break
        batch_ids: list[str] = []
        bad_item = False
        for item in sr.data["result_set"]:
            if not isinstance(item, dict) or not isinstance(item.get("identifier"), str) or not item["identifier"].strip():
                bad_item = True
                break
            batch_ids.append(item["identifier"].strip().upper())
        if bad_item:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error="malformed_rcsb_search_item"))
            break
        if not batch_ids:
            if len(pdb_ids) < min(expected_total, max_pdb_entries):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"truncated_rcsb_search_pagination:{len(pdb_ids)}_of_{expected_total}"))
            break
        projected = len(seen_pdb_ids | set(batch_ids))
        if projected > expected_total or len(batch_ids) > expected_total:
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"inconsistent_rcsb_search_total_count:{max(projected, len(batch_ids))}_exceeds_{expected_total}"))
            break
        added = 0
        for pid in batch_ids:
            if pid not in seen_pdb_ids:
                seen_pdb_ids.add(pid)
                pdb_ids.append(pid)
                added += 1
        start += len(batch_ids)
        if added == 0 and len(pdb_ids) < min(expected_total, max_pdb_entries):
            failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"rcsb_search_pagination_no_progress:{len(pdb_ids)}_of_{expected_total}"))
            break
        if len(pdb_ids) >= expected_total:
            break
        if len(pdb_ids) >= max_pdb_entries and expected_total > len(pdb_ids):
            omitted_by_cap += expected_total - len(pdb_ids)
            caps_hit.append(f"rcsb_pdb:{uid}:capped_{len(pdb_ids)}_of_{expected_total}")
            break
        if start >= expected_total:
            if len(pdb_ids) < min(expected_total, max_pdb_entries):
                failed.append(FailedQueryRecord(source="rcsb_search", endpoint=f"{uid}:start={start}", error=f"truncated_rcsb_search_pagination:{len(pdb_ids)}_of_{expected_total}"))
            break

    pdb_checked_count = 0
    if pdb_ids:
        sorted_pdb_ids = sorted(pdb_ids)
        cit_map, cit_failed = resolve_pdb_primary_citations(sorted_pdb_ids, client=client, cache=cache, refresh=refresh)
        pdb_checked_count = len(cit_map)
        failed.extend(cit_failed)
        for pid in sorted_pdb_ids:
            cit = cit_map.get(pid)
            if cit and (cit.get("doi") or cit.get("pmid")):
                acc = _PaperAccumulator(doi=cit.get("doi"), pmid=cit.get("pmid"), title=cit.get("title"), journal=cit.get("journal"), year=cit.get("year"))
                acc.add_pdb(pid)
                raw_refs.append(acc)
    return pdb_checked_count, omitted_by_cap


def _discover_target_references(
    uniprot_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    iclac_register: dict[str, Any],
    refresh: bool = False,
    max_chembl_assays_per_target: int = 600,
    max_pdb_entries: int = 400,
) -> tuple[
    list[_PaperAccumulator],
    list[CellLineFlag],
    list[str],
    list[int],
    list[str],
    int,
    int,
    list[str],
    list[FailedQueryRecord],
]:
    """Discover target-level backing papers and cell lines without transmitting any chemical queries."""
    max_chembl_assays_per_target = _validate_positive_int(max_chembl_assays_per_target, field_name="max_chembl_assays_per_target")
    max_pdb_entries = _validate_positive_int(max_pdb_entries, field_name="max_pdb_entries")
    uid = uniprot_id.strip().upper()
    raw_refs: list[_PaperAccumulator] = []
    cell_flags_by_key: dict[tuple[str | None, str], CellLineFlag] = {}
    sources_searched = ["uniprot", "chembl", "pubchem_bioassay", "bindingdb", "rcsb_pdb"]
    downstream_cache: Any = _RefreshBypassCache(cache, bypass_reads=refresh)
    _tname, _gene, chembl_tids, dynamic_aids, omitted_aids, pagination_caps, failed = _call_with_optional_refresh(
        _resolve_target_metadata, uid, refresh=refresh, client=client, cache=downstream_cache
    )
    caps_hit = list(pagination_caps)
    omitted_by_cap = int(omitted_aids) + _collect_chembl_target_references(
        chembl_tids, client=client, cache=cache, iclac_register=iclac_register, refresh=refresh,
        max_chembl_assays_per_target=max_chembl_assays_per_target, cell_flags_by_key=cell_flags_by_key,
        raw_refs=raw_refs, failed=failed, caps_hit=caps_hit,
    )
    aids_checked = _collect_pubchem_aid_references(
        uid, dynamic_aids, client=client, cache=cache, iclac_register=iclac_register, refresh=refresh,
        cell_flags_by_key=cell_flags_by_key, raw_refs=raw_refs, failed=failed,
    )
    _collect_bindingdb_target_references(uid, client=client, downstream_cache=downstream_cache, refresh=refresh, raw_refs=raw_refs, failed=failed)
    pdb_checked_count, pdb_omitted = _collect_rcsb_target_references(
        uid, client=client, cache=cache, refresh=refresh, max_pdb_entries=max_pdb_entries,
        raw_refs=raw_refs, failed=failed, caps_hit=caps_hit,
    )
    return raw_refs, list(cell_flags_by_key.values()), sources_searched, aids_checked, chembl_tids, pdb_checked_count, omitted_by_cap + pdb_omitted, caps_hit, failed


# ---------------------------------------------------------------------------
# Main Literature Integrity Orchestrator
# ---------------------------------------------------------------------------


def _select_highest_severity(flags: Sequence[IntegrityStatus]) -> IntegrityStatus:
    if not flags:
        return "CLEAN_NO_FLAGS"
    return min(flags, key=lambda fl: _SEVERITY_RANK.get(fl, 99))


def _sort_flags_by_severity(flags: Sequence[IntegrityStatus]) -> list[IntegrityStatus]:
    unique = list(dict.fromkeys(flags))
    return sorted(unique, key=lambda fl: _SEVERITY_RANK.get(fl, 99))


def _ingest_literature_evidence_items(
    evidence_items: Sequence[AssayEvidenceItem],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    iclac_register: list[dict[str, Any]],
    refresh: bool,
    sources_searched: list[str],
    pubchem_aids_checked: list[int],
    failed_queries: list[FailedQueryRecord],
    cell_flags_by_key: dict[tuple[str | None, str], CellLineFlag],
    raw_refs: list[_PaperAccumulator],
) -> None:
    for ev in evidence_items:
        cell_nm = ev.cell_name
        cell_cid = ev.cell_chembl_id
        doc_id, doc_bad = _parse_optional_chembl_id(ev.chembl_document_id)
        if doc_bad:
            failed_queries.append(
                FailedQueryRecord(
                    source="evidence_document",
                    endpoint=f"{ev.assay_id}:{ev.chembl_document_id}",
                    error="invalid_chembl_document_id",
                )
            )
        ev_doi, ev_doi_bad = _parse_optional_doi(ev.doi, allow_bindingdb=True)
        if ev_doi_bad:
            failed_queries.append(
                FailedQueryRecord(
                    source="evidence_doi",
                    endpoint=f"{ev.assay_id}:{ev.doi}",
                    error="invalid_doi_format",
                )
            )
        ev_pmid, ev_pmid_bad = _parse_optional_pmid(ev.pmid)
        if ev_pmid_bad:
            failed_queries.append(
                FailedQueryRecord(
                    source="evidence_pmid",
                    endpoint=f"{ev.assay_id}:{ev.pmid}",
                    error="invalid_pmid_format",
                )
            )

        ev_title: str | None = None
        ev_journal: str | None = None
        ev_year: int | None = None
        ev_incomplete_reason: str | None = None
        extra_free_text = ev.assay_name

        if (
            ev.source == "chembl"
            and not ev_doi
            and not ev_pmid
            and not doc_id
            and not doc_bad
            and _CHEMBL_ID_RE.match(ev.assay_id.strip())
        ):
            if "chembl" not in sources_searched:
                sources_searched.append("chembl")
            ameta, aerr = resolve_chembl_assay_metadata(
                ev.assay_id, client=sess, cache=local_cache, refresh=refresh
            )
            if aerr is not None:
                failed_queries.append(aerr)
            elif ameta is not None:
                doc_id = ameta.get("document_chembl_id")
                cell_nm = cell_nm or ameta.get("cell_name")
                cell_cid = cell_cid or ameta.get("cell_chembl_id")
                extra_free_text = extra_free_text or ameta.get("description")

        _merge_cell_flags(
            cell_flags_by_key,
            match_cell_line_against_iclac(
                cell_name=cell_nm,
                cell_chembl_id=cell_cid,
                free_text=extra_free_text,
                assay_id=ev.assay_id,
                register=iclac_register,
            ),
        )

        if doc_id and not ev_doi:
            if "chembl" not in sources_searched:
                sources_searched.append("chembl")
            dmeta, derr = resolve_chembl_document(
                doc_id, client=sess, cache=local_cache, refresh=refresh
            )
            if derr is not None:
                failed_queries.append(derr)
            elif dmeta is not None:
                ev_doi = dmeta.get("doi") or ev_doi
                doc_pmid = dmeta.get("pmid")
                if ev_pmid and doc_pmid and doc_pmid != ev_pmid:
                    failed_queries.append(
                        FailedQueryRecord(
                            source="paper_identifier_conflict",
                            endpoint=f"{ev.assay_id}:{doc_id}",
                            error=f"conflicting_pmids_for_evidence:{ev_pmid}_vs_{doc_pmid}",
                        )
                    )
                    ev_incomplete_reason = (
                        f"Conflicting PMIDs for {ev.assay_id} ({doc_id}): "
                        f"{ev_pmid} vs {doc_pmid}."
                    )
                    ev_pmid = None
                elif doc_pmid:
                    ev_pmid = doc_pmid
                ev_title = dmeta.get("title")
                ev_journal = dmeta.get("journal")
                ev_year = dmeta.get("year")

        if ev.source == "pubchem_bioassay" and not ev_doi and not ev_pmid:
            m_aid = _PUBCHEM_AID_RE.match(ev.assay_id.strip())
            if m_aid:
                if "pubchem_bioassay" not in sources_searched:
                    sources_searched.append("pubchem_bioassay")
                aid_int = int(m_aid.group(1))
                pinfo, perr = resolve_pubchem_aid_citations(
                    aid_int, client=sess, cache=local_cache, refresh=refresh
                )
                if perr is not None:
                    failed_queries.append(perr)
                else:
                    if aid_int not in pubchem_aids_checked:
                        pubchem_aids_checked.append(aid_int)
                    if pinfo is not None:
                        for d_val in pinfo.get("dois") or []:
                            acc = _PaperAccumulator(doi=d_val)
                            acc.add_assay(ev.assay_id)
                            raw_refs.append(acc)
                        for p_val in pinfo.get("pmids") or []:
                            acc = _PaperAccumulator(pmid=p_val)
                            acc.add_assay(ev.assay_id)
                            raw_refs.append(acc)
                        continue

        if ev_doi or ev_pmid:
            acc = _PaperAccumulator(
                doi=ev_doi,
                pmid=ev_pmid,
                chembl_document_id=doc_id,
                title=ev_title,
                journal=ev_journal,
                year=ev_year,
                incomplete_reason=ev_incomplete_reason,
            )
            acc.add_assay(ev.assay_id)
            raw_refs.append(acc)


def _ingest_literature_pdb_hits(
    pdb_hits: Sequence[PdbCoCrystalHit],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    refresh: bool,
    sources_searched: list[str],
    failed_queries: list[FailedQueryRecord],
    raw_refs: list[_PaperAccumulator],
) -> int:
    unresolved_pdb_hits: list[PdbCoCrystalHit] = []
    for ph in pdb_hits:
        p_doi, p_doi_bad = _parse_optional_doi(ph.primary_citation_doi, allow_bindingdb=True)
        if p_doi_bad:
            failed_queries.append(
                FailedQueryRecord(
                    source="pdb_citation_doi",
                    endpoint=f"{ph.pdb_id}:{ph.primary_citation_doi}",
                    error="invalid_doi_format",
                )
            )
        p_pmid, p_pmid_bad = _parse_optional_pmid(ph.primary_citation_pmid)
        if p_pmid_bad:
            failed_queries.append(
                FailedQueryRecord(
                    source="pdb_citation_pmid",
                    endpoint=f"{ph.pdb_id}:{ph.primary_citation_pmid}",
                    error="invalid_pmid_format",
                )
            )
        has_raw_doi = isinstance(ph.primary_citation_doi, str) and bool(
            ph.primary_citation_doi.strip()
        )
        has_raw_pmid = ph.primary_citation_pmid is not None and not (
            isinstance(ph.primary_citation_pmid, str)
            and not ph.primary_citation_pmid.strip()
        )
        if p_doi or p_pmid:
            acc = _PaperAccumulator(doi=p_doi, pmid=p_pmid)
            acc.add_pdb(ph.pdb_id)
            raw_refs.append(acc)
        elif (
            ph.pdb_id
            and ph.pdb_id.strip()
            and not has_raw_doi
            and not has_raw_pmid
            and not p_doi_bad
            and not p_pmid_bad
        ):
            unresolved_pdb_hits.append(ph)

    if not unresolved_pdb_hits:
        return 0
    if "rcsb_pdb" not in sources_searched:
        sources_searched.append("rcsb_pdb")
    req_pids = sorted({ph.pdb_id.strip().upper() for ph in unresolved_pdb_hits})
    cit_map, cit_errs = resolve_pdb_primary_citations(
        req_pids, client=sess, cache=local_cache, refresh=refresh
    )
    failed_queries.extend(cit_errs)
    for pid in req_pids:
        cit = cit_map.get(pid)
        if cit and (cit.get("doi") or cit.get("pmid")):
            acc = _PaperAccumulator(
                doi=cit.get("doi"),
                pmid=cit.get("pmid"),
                title=cit.get("title"),
                journal=cit.get("journal"),
                year=cit.get("year"),
            )
            acc.add_pdb(pid)
            raw_refs.append(acc)
    return len(cit_map)


def _convert_unresolved_pmids_to_dois(
    raw_refs: list[_PaperAccumulator],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    refresh: bool,
    sources_searched: list[str],
    failed_queries: list[FailedQueryRecord],
) -> None:
    unique_unresolved_pmids = sorted(
        {ref.pmid for ref in raw_refs if ref.doi is None and ref.pmid is not None}
    )
    if not unique_unresolved_pmids:
        return
    if "europepmc" not in sources_searched:
        sources_searched.append("europepmc")
    pmid_resolutions: dict[str, tuple[dict[str, Any] | None, FailedQueryRecord | None]] = {}
    for unresolved_pmid in unique_unresolved_pmids:
        conv, conv_err = resolve_pmid_to_doi(
            unresolved_pmid, client=sess, cache=local_cache, refresh=refresh
        )
        pmid_resolutions[unresolved_pmid] = (conv, conv_err)
        if conv_err is not None:
            failed_queries.append(conv_err)
    for ref in raw_refs:
        if ref.doi is None and ref.pmid is not None:
            conv, conv_err = pmid_resolutions[ref.pmid]
            if conv_err is not None:
                if not ref.incomplete_reason:
                    ref.incomplete_reason = (
                        f"PMID {ref.pmid} could not be resolved to a DOI for Crossref check."
                    )
            elif conv is not None:
                ref.doi = conv.get("doi")
                ref.merge_metadata(
                    title=conv.get("title"),
                    journal=conv.get("journal"),
                    year=conv.get("year"),
                )


def _merge_ref_group(
    refs: Sequence[_PaperAccumulator],
    *,
    doi: str | None,
    pmid: str | None,
    extra_reasons: Sequence[str] = (),
) -> _PaperAccumulator:
    doc_ids = sorted({r.chembl_document_id for r in refs if r.chembl_document_id})
    titles = sorted({r.title for r in refs if r.title})
    journals = sorted({r.journal for r in refs if r.journal})
    years = sorted({r.year for r in refs if r.year is not None})
    all_reasons = sorted(
        {
            *(r.incomplete_reason for r in refs if r.incomplete_reason),
            *(er for er in extra_reasons if er),
        }
    )
    merged = _PaperAccumulator(
        doi=doi,
        pmid=pmid,
        chembl_document_id=doc_ids[0] if doc_ids else None,
        title=titles[0] if titles else None,
        journal=journals[0] if journals else None,
        year=years[0] if years else None,
        incomplete_reason=" ".join(all_reasons) if all_reasons else None,
    )
    for a_id in sorted({a for r in refs for a in r.assay_ids}):
        merged.add_assay(a_id)
    for p_id in sorted({p.upper() for r in refs for p in r.pdb_ids}):
        merged.add_pdb(p_id)
    return merged


def _deduplicate_literature_refs(
    raw_refs: list[_PaperAccumulator],
    failed_queries: list[FailedQueryRecord],
) -> list[_PaperAccumulator]:
    doi_to_pmids: dict[str, set[str]] = {}
    pmid_to_dois: dict[str, set[str]] = {}
    for ref in raw_refs:
        if ref.doi and ref.pmid:
            doi_to_pmids.setdefault(ref.doi, set()).add(ref.pmid)
            pmid_to_dois.setdefault(ref.pmid, set()).add(ref.doi)

    conflicting_dois = {d for d, ps in doi_to_pmids.items() if len(ps) > 1}
    conflicting_pmids = {p for p, ds in pmid_to_dois.items() if len(ds) > 1}
    for d in sorted(conflicting_dois):
        failed_queries.append(
            FailedQueryRecord(
                source="paper_identifier_conflict",
                endpoint=f"DOI:{d}",
                error=f"conflicting_pmids_for_doi:{','.join(sorted(doi_to_pmids[d]))}",
            )
        )
    for p in sorted(conflicting_pmids):
        failed_queries.append(
            FailedQueryRecord(
                source="paper_identifier_conflict",
                endpoint=f"PMID:{p}",
                error=f"conflicting_dois_for_pmid:{','.join(sorted(pmid_to_dois[p]))}",
            )
        )

    known_pmid_to_doi = {p: next(iter(ds)) for p, ds in pmid_to_dois.items() if len(ds) == 1}
    doi_groups: dict[str, list[_PaperAccumulator]] = {}
    pmid_only_groups: dict[str, list[_PaperAccumulator]] = {}
    for ref in raw_refs:
        if ref.doi:
            doi_groups.setdefault(ref.doi, []).append(ref)
    for ref in raw_refs:
        if not ref.doi and ref.pmid:
            mapped_doi = known_pmid_to_doi.get(ref.pmid)
            if mapped_doi and mapped_doi in doi_groups:
                doi_groups[mapped_doi].append(ref)
            else:
                pmid_only_groups.setdefault(ref.pmid, []).append(ref)

    unique_accumulators: list[_PaperAccumulator] = []
    for d in sorted(doi_groups):
        group = doi_groups[d]
        extra_reasons: list[str] = []
        group_pmids = sorted({r.pmid for r in group if r.pmid})
        if d in conflicting_dois:
            resolved_pmid: str | None = None
            extra_reasons.append(
                f"Conflicting PMIDs associated with DOI {d}: "
                f"{', '.join(sorted(doi_to_pmids[d]))}."
            )
        elif any(p in conflicting_pmids for p in group_pmids):
            resolved_pmid = None
            for cp_id in sorted(p for p in group_pmids if p in conflicting_pmids):
                extra_reasons.append(
                    f"PMID {cp_id} is mapped to conflicting DOIs: "
                    f"{', '.join(sorted(pmid_to_dois[cp_id]))}."
                )
        else:
            resolved_pmid = group_pmids[0] if len(group_pmids) == 1 else None
        unique_accumulators.append(
            _merge_ref_group(group, doi=d, pmid=resolved_pmid, extra_reasons=extra_reasons)
        )
    for p in sorted(pmid_only_groups):
        extra_reasons = (
            [
                (
                    f"PMID {p} is mapped to conflicting DOIs: "
                    f"{', '.join(sorted(pmid_to_dois[p]))}."
                )
            ]
            if p in conflicting_pmids
            else []
        )
        unique_accumulators.append(
            _merge_ref_group(
                pmid_only_groups[p], doi=None, pmid=p, extra_reasons=extra_reasons
            )
        )
    unique_accumulators.sort(
        key=lambda acc: (0 if acc.doi else 1, acc.doi or "", acc.pmid or "")
    )
    return unique_accumulators


def _resolve_and_enrich_literature_papers(
    unique_accumulators: Sequence[_PaperAccumulator],
    *,
    sess: httpx.Client,
    local_cache: LitmusCache,
    refresh: bool,
    pubpeer_ready: bool,
    failed_queries: list[FailedQueryRecord],
    flagged_assay_ids: set[str],
    advisory_cell_flags_by_assay: dict[str, list[CellLineFlag]],
) -> tuple[list[PaperIntegrityRecord], int, bool, str | None]:
    succeeded_records = 0
    pubpeer_used_cache = False
    pubpeer_aggregate_reason: str | None = None
    papers: list[PaperIntegrityRecord] = []

    for acc in unique_accumulators:
        paper_flags: list[IntegrityStatus] = []
        paper_notes: list[str] = []
        paper_complete = True
        is_retracted = has_eoc = is_corrected = False
        retraction_date: str | None = None
        retraction_reasons: list[str] = []
        retraction_source: str | None = None

        if acc.doi:
            cr_data, cr_err = query_crossref_work(
                acc.doi, client=sess, cache=local_cache, refresh=refresh
            )
            if cr_err is not None or cr_data is None:
                if cr_err is not None:
                    failed_queries.append(cr_err)
                paper_complete = False
                paper_flags.append("INCOMPLETE_COVERAGE")
            else:
                acc.merge_metadata(
                    title=cr_data.get("title"),
                    journal=cr_data.get("journal"),
                    year=cr_data.get("year"),
                )
                is_retracted = bool(cr_data.get("is_retracted"))
                has_eoc = bool(cr_data.get("has_expression_of_concern"))
                is_corrected = bool(cr_data.get("is_corrected"))
                retraction_date = cr_data.get("retraction_date")
                retraction_reasons = sorted(set(cr_data.get("retraction_reasons") or []))
                retraction_source = cr_data.get("retraction_source")
                for n in cr_data.get("notes") or []:
                    if n not in paper_notes:
                        paper_notes.append(n)
                if is_retracted:
                    paper_flags.append("RETRACTED")
                if has_eoc:
                    paper_flags.append("EXPRESSION_OF_CONCERN")
                if is_corrected:
                    paper_flags.append("CORRECTED")
        else:
            paper_complete = False
            paper_flags.append("INCOMPLETE_COVERAGE")

        if acc.incomplete_reason:
            paper_complete = False
            paper_flags.append("INCOMPLETE_COVERAGE")
            if acc.incomplete_reason not in paper_notes:
                paper_notes.append(acc.incomplete_reason)

        pp_count: int | None = None
        pp_url: str | None = None
        if not is_pubpeer_enabled():
            pubpeer_aggregate_reason = "pubpeer_disabled_by_LITMUS_PUBPEER_ENABLED"
            paper_complete = False
            paper_flags.append("INCOMPLETE_COVERAGE")
        elif not pubpeer_ready:
            pp_ck = f"doi:{acc.doi}" if acc.doi else f"pmid:{acc.pmid}"
            cached_pp = (
                None if refresh else local_cache.get_json(PUBPEER_CACHE_NAMESPACE, pp_ck)
            )
            if cached_pp is not None and _is_valid_cached_pubpeer(
                cached_pp, norm_doi=acc.doi, norm_pmid=acc.pmid
            ):
                pubpeer_used_cache = True
                pp_count = int(cached_pp["pubpeer_comment_count"])
                pp_url = cached_pp.get("pubpeer_url")
                if cached_pp.get("has_active_comments") or pp_count > 0:
                    paper_flags.append("PUBPEER_FLAGGED")
            else:
                if cached_pp is not None and not _is_structurally_valid_cached_pubpeer(cached_pp):
                    _cache_evict_best_effort(local_cache, PUBPEER_CACHE_NAMESPACE, pp_ck)
                pubpeer_aggregate_reason = "pubpeer_devkey_not_configured"
                paper_complete = False
                paper_flags.append("INCOMPLETE_COVERAGE")
        else:
            pp_data, pp_err = query_pubpeer_publication(
                doi=acc.doi, pmid=acc.pmid, client=sess, cache=local_cache, refresh=refresh
            )
            if pp_err is not None or pp_data is None:
                if pp_err is not None:
                    failed_queries.append(pp_err)
                paper_complete = False
                paper_flags.append("INCOMPLETE_COVERAGE")
            else:
                pp_count = int(pp_data.get("pubpeer_comment_count") or 0)
                pp_url = pp_data.get("pubpeer_url")
                if pp_data.get("has_active_comments") or pp_count > 0:
                    paper_flags.append("PUBPEER_FLAGGED")

        if any(a_id in flagged_assay_ids for a_id in acc.assay_ids):
            paper_flags.append("MISIDENTIFIED_CELL_LINE")
        for a_id in sorted(acc.assay_ids):
            for adv_cf in advisory_cell_flags_by_assay.get(a_id, []):
                if adv_cf.confidence == "TEXT_MENTION_NEEDS_CONFIRMATION":
                    adv_note = (
                        f"Unconfirmed text mention of problematic cell line "
                        f"{adv_cf.canonical_name!r} ({adv_cf.observed_cell_name!r}) in {a_id}; "
                        f"confirm structured cell-line identity."
                    )
                else:
                    cat_lbl = adv_cf.problem_category or "Uncategorized"
                    adv_note = (
                        f"Cell line {adv_cf.canonical_name!r} ({cat_lbl}) in {a_id}: "
                        f"stock-dependent / classification issue; verify source & STR."
                    )
                if adv_note not in paper_notes:
                    paper_notes.append(adv_note)

        if paper_complete:
            succeeded_records += 1
        sorted_flags = _sort_flags_by_severity(paper_flags)
        papers.append(
            PaperIntegrityRecord(
                doi=acc.doi,
                pmid=acc.pmid,
                chembl_document_id=acc.chembl_document_id,
                title=acc.title,
                journal=acc.journal,
                year=acc.year,
                referenced_by_assay_ids=sorted(acc.assay_ids),
                referenced_by_pdb_ids=sorted(acc.pdb_ids),
                status=_select_highest_severity(sorted_flags),
                flags=sorted_flags,
                is_retracted=is_retracted,
                has_expression_of_concern=has_eoc,
                is_corrected=is_corrected,
                retraction_date=retraction_date,
                retraction_reasons=retraction_reasons,
                retraction_source=retraction_source,
                pubpeer_comment_count=pp_count,
                pubpeer_url=pp_url,
                notes=sorted(set(paper_notes)),
            )
        )
    return papers, succeeded_records, pubpeer_used_cache, pubpeer_aggregate_reason


def _build_literature_integrity_report(
    *,
    norm_uid: str | None,
    papers: list[PaperIntegrityRecord],
    cell_flags: list[CellLineFlag],
    confirmed_cell_flags: list[CellLineFlag],
    deep_forensics: bool,
    sources_searched: list[str],
    pubchem_aids_checked: list[int],
    chembl_targets_checked: list[str],
    pdb_entries_checked: int,
    candidate_records: int,
    attempted_records: int,
    succeeded_records: int,
    omitted_by_cap: int,
    pagination_caps_hit: list[str],
    failed_queries: list[FailedQueryRecord],
) -> LiteratureIntegrityReport:
    papers.sort(key=lambda p: (_SEVERITY_RANK.get(p.status, 99), p.doi or "", p.pmid or ""))
    cell_flags.sort(
        key=lambda cf: (
            cf.assay_id or "",
            0 if cf.confidence == "EXACT_FIELD_MATCH" else 1,
            cf.canonical_name,
            _cell_flag_dedup_id(cf),
            cf.observed_cell_name,
            cf.matched_alias,
        )
    )
    is_complete = (
        len(failed_queries) == 0
        and omitted_by_cap == 0
        and len(pagination_caps_hit) == 0
        and all("INCOMPLETE_COVERAGE" not in p.flags for p in papers)
    )
    cov = CoverageManifest(
        sources_searched=sources_searched,
        pubchem_aids_checked=sorted(set(pubchem_aids_checked)),
        chembl_targets_checked=sorted(set(chembl_targets_checked)),
        pdb_entries_checked=pdb_entries_checked,
        candidate_records=candidate_records,
        attempted_records=attempted_records,
        succeeded_records=succeeded_records,
        omitted_by_cap=omitted_by_cap,
        pagination_caps_hit=pagination_caps_hit,
        failed_queries=failed_queries,
        direct_evidence_complete=is_complete,
        complete=is_complete,
    )
    return LiteratureIntegrityReport(
        uniprot_id=norm_uid,
        total_unique_papers=len(papers),
        retracted_count=sum(1 for p in papers if p.is_retracted),
        expression_of_concern_count=sum(1 for p in papers if p.has_expression_of_concern),
        pubpeer_flagged_count=sum(1 for p in papers if "PUBPEER_FLAGGED" in p.flags),
        misidentified_cell_line_count=len(confirmed_cell_flags),
        forensic_anomaly_count=sum(len(p.forensic_anomalies) for p in papers),
        papers=papers,
        cell_line_flags=cell_flags,
        deep_forensics_ran=deep_forensics,
        coverage=cov,
    )


def audit_literature(
    *,
    uniprot_id: str | None = None,
    dois: Sequence[str] = (),
    pmids: Sequence[str] = (),
    evidence_items: Sequence[AssayEvidenceItem] = (),
    pdb_hits: Sequence[PdbCoCrystalHit] = (),
    deep_forensics: bool = False,
    max_forensics_papers: int = 20,
    iclac_path: Path | None = None,
    cache: LitmusCache | None = None,
    refresh: bool = False,
    client: httpx.Client | None = None,
) -> LiteratureIntegrityReport:
    """Audit backing literature notices, PubPeer commentary, ICLAC cell lines, and optional forensics."""
    max_forensics_papers = _validate_positive_int(
        max_forensics_papers, field_name="max_forensics_papers"
    )
    if uniprot_id is not None and not isinstance(uniprot_id, str):
        raise ValueError(f"uniprot_id must be a string or None (got {uniprot_id!r}).")
    _validate_non_str_sequence(dois, field_name="dois")
    _validate_non_str_sequence(pmids, field_name="pmids")
    _validate_non_str_sequence(evidence_items, field_name="evidence_items")
    _validate_non_str_sequence(pdb_hits, field_name="pdb_hits")

    provider = get_data_provider()
    local_cache = cache or LitmusCache()
    iclac_register = load_iclac_register(iclac_path)
    failed_queries: list[FailedQueryRecord] = []
    sources_searched: list[str] = ["iclac_register"]
    pubchem_aids_checked: list[int] = []
    chembl_targets_checked: list[str] = []
    pdb_entries_checked = omitted_by_cap = 0
    pagination_caps_hit: list[str] = []
    norm_uid = uniprot_id.strip().upper() if (uniprot_id and uniprot_id.strip()) else None

    if not provider.is_available():
        failed_queries.append(
            FailedQueryRecord(
                source="data_provider",
                endpoint=provider.name,
                error="data_provider_unavailable",
            )
        )
        cov = CoverageManifest(
            sources_searched=sources_searched,
            failed_queries=failed_queries,
            direct_evidence_complete=False,
            complete=False,
        )
        return LiteratureIntegrityReport(uniprot_id=norm_uid, coverage=cov)

    own_client = client is None
    if client is not None:
        sess = client
    elif not provider.uses_network:
        def _offline_provider_transport(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                f"network_disabled_by_data_provider:{provider.name}", request=request
            )

        sess = httpx.Client(transport=httpx.MockTransport(_offline_provider_transport))
    else:
        sess = httpx.Client(
            headers=_crossref_headers(), timeout=HTTP_TIMEOUT_SEC, follow_redirects=True
        )
    try:
        raw_refs: list[_PaperAccumulator] = []
        cell_flags_by_key: dict[tuple[str | None, str], CellLineFlag] = {}

        if norm_uid is not None and not evidence_items and not pdb_hits:
            (
                t_refs,
                t_cflags,
                t_sources,
                t_aids,
                t_chembl,
                t_pdb_cnt,
                t_omitted,
                t_caps,
                t_failed,
            ) = _discover_target_references(
                norm_uid,
                client=sess,
                cache=local_cache,
                iclac_register=iclac_register,
                refresh=refresh,
            )
            raw_refs.extend(t_refs)
            _merge_cell_flags(cell_flags_by_key, t_cflags)
            for s in t_sources:
                if s not in sources_searched:
                    sources_searched.append(s)
            pubchem_aids_checked.extend(t_aids)
            chembl_targets_checked.extend(t_chembl)
            pdb_entries_checked += t_pdb_cnt
            omitted_by_cap += t_omitted
            pagination_caps_hit.extend(t_caps)
            failed_queries.extend(t_failed)

        for raw_d in dois:
            nd, d_bad = _parse_optional_doi(raw_d, allow_bindingdb=True)
            if d_bad:
                failed_queries.append(
                    FailedQueryRecord(
                        source="doi_input",
                        endpoint=str(raw_d).strip(),
                        error="invalid_doi_format",
                    )
                )
            elif nd is not None:
                raw_refs.append(_PaperAccumulator(doi=nd))

        for raw_p in pmids:
            np, p_bad = _parse_optional_pmid(raw_p)
            if p_bad:
                failed_queries.append(
                    FailedQueryRecord(
                        source="pmid_input",
                        endpoint=str(raw_p).strip(),
                        error="invalid_pmid_format",
                    )
                )
            elif np is not None:
                raw_refs.append(_PaperAccumulator(pmid=np))

        _ingest_literature_evidence_items(
            evidence_items,
            sess=sess,
            local_cache=local_cache,
            iclac_register=iclac_register,
            refresh=refresh,
            sources_searched=sources_searched,
            pubchem_aids_checked=pubchem_aids_checked,
            failed_queries=failed_queries,
            cell_flags_by_key=cell_flags_by_key,
            raw_refs=raw_refs,
        )
        pdb_entries_checked += _ingest_literature_pdb_hits(
            pdb_hits,
            sess=sess,
            local_cache=local_cache,
            refresh=refresh,
            sources_searched=sources_searched,
            failed_queries=failed_queries,
            raw_refs=raw_refs,
        )
        _convert_unresolved_pmids_to_dois(
            raw_refs,
            sess=sess,
            local_cache=local_cache,
            refresh=refresh,
            sources_searched=sources_searched,
            failed_queries=failed_queries,
        )
        unique_accumulators = _deduplicate_literature_refs(raw_refs, failed_queries)

        pubpeer_ready = is_pubpeer_enabled() and has_pubpeer_devkey()
        if unique_accumulators:
            if any(acc.doi for acc in unique_accumulators) and "crossref" not in sources_searched:
                sources_searched.append("crossref")
            if pubpeer_ready and "pubpeer" not in sources_searched:
                sources_searched.append("pubpeer")

        cell_flags = list(cell_flags_by_key.values())
        confirmed_cell_flags = [cf for cf in cell_flags if _is_escalating_cell_flag(cf)]
        advisory_cell_flags_by_assay: dict[str, list[CellLineFlag]] = {}
        for cf in cell_flags:
            if not _is_escalating_cell_flag(cf) and cf.assay_id:
                advisory_cell_flags_by_assay.setdefault(cf.assay_id, []).append(cf)
        for adv_list in advisory_cell_flags_by_assay.values():
            adv_list.sort(
                key=lambda cf: (
                    0 if cf.confidence == "EXACT_FIELD_MATCH" else 1,
                    cf.canonical_name,
                    _cell_flag_dedup_id(cf),
                    cf.observed_cell_name,
                    cf.matched_alias,
                )
            )
        flagged_assay_ids = {cf.assay_id for cf in confirmed_cell_flags if cf.assay_id}

        papers, succeeded_records, pubpeer_used_cache, pubpeer_aggregate_reason = (
            _resolve_and_enrich_literature_papers(
                unique_accumulators,
                sess=sess,
                local_cache=local_cache,
                refresh=refresh,
                pubpeer_ready=pubpeer_ready,
                failed_queries=failed_queries,
                flagged_assay_ids=flagged_assay_ids,
                advisory_cell_flags_by_assay=advisory_cell_flags_by_assay,
            )
        )
        if pubpeer_used_cache and "pubpeer" not in sources_searched:
            sources_searched.append("pubpeer")
        if pubpeer_aggregate_reason is not None:
            failed_queries.append(
                FailedQueryRecord(
                    source="pubpeer",
                    endpoint=DEFAULT_PUBPEER_URL,
                    error=pubpeer_aggregate_reason,
                )
            )

        if deep_forensics:
            for src_name in ("europepmc_fulltext", "forensics_rngdetect", "forensics_figure_screen"):
                if src_name not in sources_searched:
                    sources_searched.append(src_name)
            f_summary = screen_papers_deep_forensics(
                papers, max_forensics_papers=max_forensics_papers, client=sess
            )
            omitted_by_cap += f_summary.omitted_by_cap
            if f_summary.pagination_caps_hit:
                pagination_caps_hit.extend(f_summary.pagination_caps_hit)
            if f_summary.failed_queries:
                failed_queries.extend(f_summary.failed_queries)
            for p in papers:
                p.flags = _sort_flags_by_severity(p.flags)
                p.status = _select_highest_severity(p.flags)

        return _build_literature_integrity_report(
            norm_uid=norm_uid,
            papers=papers,
            cell_flags=cell_flags,
            confirmed_cell_flags=confirmed_cell_flags,
            deep_forensics=deep_forensics,
            sources_searched=sources_searched,
            pubchem_aids_checked=pubchem_aids_checked,
            chembl_targets_checked=chembl_targets_checked,
            pdb_entries_checked=pdb_entries_checked,
            candidate_records=len(unique_accumulators),
            attempted_records=len(unique_accumulators),
            succeeded_records=succeeded_records,
            omitted_by_cap=omitted_by_cap,
            pagination_caps_hit=pagination_caps_hit,
            failed_queries=failed_queries,
        )
    finally:
        if own_client:
            sess.close()


# ---------------------------------------------------------------------------
# Reference File Parsing & CLI Command (`litmus audit-lit`)
# ---------------------------------------------------------------------------


def _read_references_file(path: Path) -> tuple[list[str], list[str]]:
    """Parse DOIs and PMIDs from a newline-delimited `.txt` or `.csv`/`.tsv` file.

    DOI cells/lines split only on whitespace or `|` so Wiley SICI DOIs containing `;` or `,`
    remain intact.
    """
    if not path.is_file():
        raise typer.BadParameter(f"References file not found: {path}")

    suffix = path.suffix.lower()
    dois_out: list[str] = []
    pmids_out: list[str] = []

    if suffix in {".csv", ".tsv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            headers = [h.strip() for h in (reader.fieldnames or []) if h]
            low_map = {h.lower(): h for h in headers}
            d_col = next(
                (low_map[a] for a in ("doi", "dois", "reference_doi", "paper_doi") if a in low_map),
                None,
            )
            p_col = next(
                (low_map[a] for a in ("pmid", "pmids", "pubmed_id") if a in low_map),
                None,
            )
            if d_col is not None or p_col is not None:
                for row in reader:
                    if d_col and row.get(d_col):
                        for tok in re.split(r"[\s|]+", str(row[d_col]).strip()):
                            if tok:
                                dois_out.append(tok)
                    if p_col and row.get(p_col):
                        for tok in re.split(r"[;,\s|]+", str(row[p_col]).strip()):
                            if tok:
                                pmids_out.append(tok)
                return dois_out, pmids_out

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for tok in re.split(r"[\s|]+", stripped):
            if not tok:
                continue
            if tok.lower().startswith("pmid:") or (tok.isascii() and tok.isdigit()):
                pmids_out.append(tok)
            else:
                dois_out.append(tok)
    return dois_out, pmids_out


def render_literature_report_rich(report: LiteratureIntegrityReport, out_console: Console) -> None:
    """Render a `LiteratureIntegrityReport` to a Rich console (never called in `--json` mode)."""
    has_alerts = (
        report.retracted_count > 0
        or report.expression_of_concern_count > 0
        or report.pubpeer_flagged_count > 0
        or report.misidentified_cell_line_count > 0
        or report.forensic_anomaly_count > 0
    )
    if report.retracted_count > 0 or report.expression_of_concern_count > 0:
        header_style = "bold red"
        headline = "NOTICES REQUIRING PRIMARY-DATA VERIFICATION"
    elif has_alerts or not report.coverage.complete:
        header_style = "bold yellow"
        headline = (
            "ANOMALIES / COMMENTARY FLAGGED FOR HUMAN REVIEW"
            if has_alerts
            else "INCOMPLETE COVERAGE"
        )
    else:
        header_style = "bold green"
        headline = "NO LITERATURE OR CELL-LINE FLAGS IN CHECKED SOURCES"

    out_console.print(
        Panel(
            f"[{header_style}]{headline}[/{header_style}]\n"
            f"[bold]Target:[/bold] {report.uniprot_id or '(explicit reference list)'} | "
            f"[bold]Unique Papers:[/bold] {report.total_unique_papers} | "
            f"[bold]Deep Forensics:[/bold] {'yes' if report.deep_forensics_ran else 'no'}\n"
            f"[red]Retracted:[/red] {report.retracted_count} | "
            f"[yellow]Expression of Concern:[/yellow] {report.expression_of_concern_count} | "
            f"[yellow]PubPeer Commentary:[/yellow] {report.pubpeer_flagged_count} | "
            f"[magenta]Confirmed Cell-Line Flags:[/magenta] {report.misidentified_cell_line_count} | "
            f"[cyan]Forensic Anomalies:[/cyan] {report.forensic_anomaly_count}\n"
            f"[dim]{report.disclaimer}[/dim]",
            title="litmus-bio Literature & Cell-Line Provenance Audit",
        )
    )

    if report.papers:
        ptbl = Table(title=f"Audited Source Papers ({len(report.papers)})")
        ptbl.add_column("DOI / PMID")
        ptbl.add_column("Status")
        ptbl.add_column("PubPeer", justify="right")
        ptbl.add_column("Referenced By")
        ptbl.add_column("Title / Journal")
        for p in report.papers[:40]:
            ident = p.doi or (f"PMID:{p.pmid}" if p.pmid else (p.chembl_document_id or "-"))
            refs = [*p.referenced_by_assay_ids[:3], *p.referenced_by_pdb_ids[:3]]
            ref_str = ", ".join(refs) if refs else "-"
            cite_bits = [b for b in (p.title, p.journal, str(p.year) if p.year else None) if b]
            ptbl.add_row(
                ident,
                p.status,
                "-" if p.pubpeer_comment_count is None else str(p.pubpeer_comment_count),
                ref_str,
                " — ".join(cite_bits)[:80] or "-",
            )
        out_console.print(ptbl)

    if report.cell_line_flags:
        ctbl = Table(title=f"Problematic Cell-Line Matches ({len(report.cell_line_flags)})")
        ctbl.add_column("Assay")
        ctbl.add_column("Observed")
        ctbl.add_column("Registry ID")
        ctbl.add_column("Canonical")
        ctbl.add_column("Confidence")
        ctbl.add_column("Note")
        for cf in report.cell_line_flags[:30]:
            ctbl.add_row(
                cf.assay_id or "-",
                cf.observed_cell_name,
                cf.iclac_id or cf.cellosaurus_id or "-",
                cf.canonical_name,
                cf.confidence,
                cf.contamination_note,
            )
        out_console.print(ctbl)

    cov = report.coverage
    out_console.print(
        f"[dim]CoverageManifest: complete={cov.complete} | sources={cov.sources_searched} | "
        f"attempted={cov.attempted_records} | succeeded={cov.succeeded_records} | "
        f"omitted_by_cap={cov.omitted_by_cap} | failed_queries={len(cov.failed_queries)}[/dim]"
    )


def audit_lit_cmd(
    uniprot: Annotated[
        str | None,
        typer.Option("--uniprot", "-u", help="Human UniProt accession (e.g., P15428)."),
    ] = None,
    doi: Annotated[
        list[str] | None,
        typer.Option("--doi", help="Explicit DOI to audit (repeatable)."),
    ] = None,
    dois_file: Annotated[
        Path | None,
        typer.Option(
            "--dois",
            "--dois-file",
            help="Path to whitespace/newline-delimited or CSV/TSV file containing DOIs/PMIDs.",
        ),
    ] = None,
    pmid: Annotated[
        list[str] | None,
        typer.Option("--pmid", help="Explicit PubMed ID to audit (repeatable)."),
    ] = None,
    iclac_path: Annotated[
        Path | None,
        typer.Option(
            "--iclac-path",
            help="Optional custom cell-line register path (.json, .csv, or .tsv).",
        ),
    ] = None,
    deep_forensics: Annotated[
        bool,
        typer.Option(
            "--deep-forensics",
            help="Run opt-in isolated rngdetect and figure-screen checks on Europe PMC full texts.",
        ),
    ] = False,
    max_forensics_papers: Annotated[
        int,
        typer.Option(
            "--max-forensics-papers",
            min=1,
            help="Maximum open-access papers to inspect when --deep-forensics is active.",
        ),
    ] = 20,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Bypass cached Crossref and PubPeer responses."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict Pydantic JSON report to stdout."),
    ] = False,
) -> None:
    """Audit backing literature notices, PubPeer commentary (`LITMUS_PUBPEER_DEVKEY`), and cell lines."""
    collected_dois: list[str] = list(doi or [])
    collected_pmids: list[str] = list(pmid or [])
    if dois_file is not None:
        file_dois, file_pmids = _read_references_file(dois_file)
        collected_dois.extend(file_dois)
        collected_pmids.extend(file_pmids)

    if not (uniprot and uniprot.strip()) and not collected_dois and not collected_pmids:
        raise typer.BadParameter(
            "Provide at least one of --uniprot, --doi, --dois/--dois-file, or --pmid."
        )

    with _stderr_spinner(
        "Auditing Crossref/Retraction Watch, PubPeer, and cell-line provenance...",
        as_json=as_json,
    ):
        try:
            report = audit_literature(
                uniprot_id=uniprot,
                dois=collected_dois,
                pmids=collected_pmids,
                deep_forensics=deep_forensics,
                max_forensics_papers=max_forensics_papers,
                iclac_path=iclac_path,
                refresh=refresh,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    render_literature_report_rich(report, console)
