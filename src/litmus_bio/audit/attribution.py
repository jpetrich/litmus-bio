"""Shared publication and patent attribution validation helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

_NEGATED_SECTION_RE = re.compile(
    r"^\s*(?:claims?|examples?|worked\s+examples?)\s*(?::|-|=|\bis\b|\bare\b)?\s*"
    r"(?:none|absent|0|zero|nil|n/?a|not\s+(?:present|found|applicable|claimed|exemplified|provided))\s*[.;]?\s*$",
    re.IGNORECASE,
)


def classify_crossref_update_kind(
    utype: str,
    ulabel: str,
) -> Literal["retraction", "eoc", "correction", "other"]:
    """Classify a Crossref editorial update edge using structured ``type`` before label text.

    A typed ``correction``/``erratum``/``corrigendum``/``addendum`` remains a correction
    even if its human-readable label mentions a retraction (e.g., ``"Correction to
    Retraction Notice"``).
    """
    t = (utype or "").strip().lower()
    lbl = (ulabel or "").strip().lower()

    if t:
        if "retract" in t or t in {"withdrawal", "removal"}:
            return "retraction"
        if "concern" in t or t in {"expression_of_concern", "expression-of-concern"}:
            return "eoc"
        if t in {"correction", "erratum", "corrigendum", "addendum"} or "correction" in t:
            return "correction"

    if any(tok in lbl for tok in ("correction", "erratum", "corrigendum")):
        return "correction"
    if "retract" in lbl:
        return "retraction"
    if "concern" in lbl:
        return "eoc"
    return "other"


def validate_europepmc_med_row(
    row: Mapping[str, Any],
    expected_pmid: str,
    normalize_pmid_fn: Callable[[Any], str | None],
) -> str | None:
    """Return an error code when a Europe PMC ``MED`` row's native ``id`` contradicts its PMID."""
    src = str(row.get("source") or "").strip().upper()
    if src != "MED":
        return None
    raw_id = row.get("id")
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        return None
    norm_id = normalize_pmid_fn(raw_id)
    if norm_id != expected_pmid:
        return "contradictory_europepmc_med_id"
    return None


def is_negated_patent_section(text: str) -> bool:
    """Return True when a patent section value explicitly states claims or examples are absent."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return bool(_NEGATED_SECTION_RE.fullmatch(cleaned))


def matches_bindingdb_patent_id(
    pub_id: str,
    bdb_exact_norms: set[str],
    bdb_bare_stems: set[str],
    patent_stem_fn: Callable[[str], str],
) -> bool:
    """Match BindingDB patent support strictly by exact publication ID, or by bare stemless ID.

    Prevents a BindingDB link for ``EP1234567A1`` from being transferred onto ``EP1234567B1``.
    """
    if pub_id in bdb_exact_norms:
        return True
    return patent_stem_fn(pub_id) in bdb_bare_stems
