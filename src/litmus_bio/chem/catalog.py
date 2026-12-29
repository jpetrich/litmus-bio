"""Commercial buy-vs-make triage via PubChem Vendor XRefs, SA Score complexity, and CatalogProvider plugins."""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import re
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

import httpx
import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

from litmus_bio.audit.models import CoverageManifest, FailedQueryRecord
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene, standardize_single_api_parent
from litmus_bio.chem.identity import (
    ChemicalIdentity,
    UnresolvedIdentityError,
    _parse_typed_query,
    resolve_chemical_identity,
)
from litmus_bio.chem.medchem import (
    compute_sa_score,
    count_chiral_centers,
    profile_medchem,
)
from litmus_bio.config import (
    HTTP_TIMEOUT_SEC,
    PUBCHEM_BASE,
    USER_AGENT,
    http_get_json_resilient,
    is_pubchem_not_found_fault,
)

CATALOG_ENTRY_POINT_GROUP = "litmus_bio.catalog"
CATALOG_ENV_VAR = "LITMUS_CATALOG_PROVIDER"
PUBCHEM_VENDOR_XREFS_TTL_SECONDS: int = 7 * 24 * 3600

BuyVsMakeClass = Literal[
    "IN_STOCK_COMMERCIAL",
    "MAKE_ON_DEMAND_VIRTUAL",
    "CUSTOM_SYNTHESIS_LIKELY",
    "UNKNOWN_AVAILABILITY",
]

# Make-on-demand virtual library collections (evaluated BEFORE in-stock vendors so "Enamine REAL"
# never collapses onto building-block "Enamine").
MAKE_ON_DEMAND_VENDOR_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Enamine REAL", ("enamine real", "enamine real database", "enamine real space")),
    ("WuXi GalaXi", ("wuxi galaxi", "galaxi")),
    ("Chemspace", ("chemspace", "chemspace.com")),
)

# Curated off-the-shelf / in-stock commercial chemical suppliers
IN_STOCK_VENDOR_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Sigma-Aldrich", ("sigma-aldrich", "sigma aldrich", "milliporesigma")),
    ("Enamine", ("enamine", "enamine ltd", "enamine ltd.", "enamine building blocks")),
    ("ChemBridge", ("chembridge", "chembridge corporation")),
    ("Vitas-M", ("vitas-m", "vitas-m laboratory", "vitas m")),
    ("Combi-Blocks", ("combi-blocks", "combi blocks", "combi-blocks, inc.")),
    ("Matrix Scientific", ("matrix scientific",)),
    ("Selleckchem", ("selleckchem", "selleck chemicals", "selleck")),
    ("MedChemExpress", ("medchemexpress", "medchemexpress mce", "medchem express")),
    ("Tocris", ("tocris", "tocris bioscience")),
    ("Cayman", ("cayman", "cayman chemical", "cayman chemical company")),
    ("AK Scientific", ("ak scientific", "ak scientific, inc.", "ak scientific, inc. (aksci)", "aksci")),
    ("Alfa Aesar", ("alfa aesar",)),
    ("Maybridge", ("maybridge", "maybridge chemical", "maybridge chemical company")),
    ("Asinex", ("asinex", "asinex ltd", "asinex ltd.")),
)

IN_STOCK_VENDORS: frozenset[str] = frozenset(name for name, _ in IN_STOCK_VENDOR_ALIASES)
MAKE_ON_DEMAND_VENDORS: frozenset[str] = frozenset(name for name, _ in MAKE_ON_DEMAND_VENDOR_ALIASES)

__all__ = [
    "CATALOG_ENTRY_POINT_GROUP",
    "CATALOG_ENV_VAR",
    "IN_STOCK_VENDORS",
    "MAKE_ON_DEMAND_VENDORS",
    "BuyVsMakeClass",
    "BuyabilityReport",
    "CatalogLookupResult",
    "CatalogProvider",
    "buyability_cmd",
    "classify_buy_vs_make",
    "classify_vendor_sources",
    "discover_catalog_providers",
    "evaluate_buyability",
    "get_catalog_provider",
    "list_catalog_providers",
    "profile_medchem_and_buyability",
]


class BuyabilityReport(BaseModel):
    """Commercial availability and synthetic difficulty triage report with fail-closed CoverageManifest.

    Note: `total_vendor_sources` counts all distinct public PubChem `SourceName` depositors (plus any
    `CatalogProvider` sources), which includes reference databases (`ChEMBL`, `BindingDB`, `DrugBank`)
    and uncurated aggregators in addition to curated commercial/make-on-demand suppliers.
    """

    parent_inchikey: str
    classification: BuyVsMakeClass
    sa_score: float | None = None
    n_chiral_centers: int = 0
    in_stock_vendors: list[str] = Field(default_factory=list)
    make_on_demand_vendors: list[str] = Field(default_factory=list)
    total_vendor_sources: int = Field(
        default=0,
        description=(
            "Total distinct public depositor/source names observed across PubChem XRefs and "
            "registered CatalogProvider adapters (includes non-vendor reference depositors)."
        ),
    )
    pubchem_cid: int | None = None
    caveat: str = (
        "Supplier names are public xref listing leads only, not verified inventory; confirm current stock, "
        "salt form, purity (>=95% LC-MS), and enantiomeric excess (ee) directly with the supplier."
    )
    coverage: CoverageManifest


@dataclass(frozen=True)
class CatalogLookupResult:
    """Normalized vendor hit lists returned by a pluggable `CatalogProvider`."""

    in_stock_vendors: list[str] = field(default_factory=list)
    make_on_demand_vendors: list[str] = field(default_factory=list)
    total_sources: int = 0


@runtime_checkable
class CatalogProvider(Protocol):
    """Protocol implemented by optional commercial/virtual catalog adapters (`litmus_bio.catalog`)."""

    @property
    def name(self) -> str:
        """Stable identifier for this catalog provider."""
        ...

    def is_available(self) -> bool:
        """Return True when this catalog adapter is configured and ready."""
        ...

    def lookup_inchikey(self, inchikey: str) -> CatalogLookupResult:
        """Look up commercial and make-on-demand vendor availability by Standard InChIKey."""
        ...


def _normalize_source_token(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower())


def _matches_alias(norm_source: str, alias: str) -> bool:
    if norm_source == alias:
        return True
    # Match prefix bounded by punctuation/parentheses/whitespace (prevents "chemical genetic matrix"
    # from matching "matrix scientific" and keeps "enamine real" distinct from "enamine").
    if norm_source.startswith(alias):
        tail = norm_source[len(alias) :]
        if tail and tail[0] in (" ", ",", "(", "/", "-"):
            return True
    return False


def classify_vendor_sources(raw_sources: Sequence[str]) -> tuple[list[str], list[str], int]:
    """Match deduplicated PubChem `SourceName` strings into canonical in-stock and make-on-demand sets."""
    unique_sources = sorted({str(s).strip() for s in raw_sources if s is not None and str(s).strip()})
    in_stock: set[str] = set()
    make_on_demand: set[str] = set()

    for src in unique_sources:
        norm = _normalize_source_token(src)
        matched_mod = False
        for canonical_mod, mod_aliases in MAKE_ON_DEMAND_VENDOR_ALIASES:
            if any(_matches_alias(norm, alias) for alias in mod_aliases):
                make_on_demand.add(canonical_mod)
                matched_mod = True
                break
        if matched_mod:
            continue

        for canonical_stock, stock_aliases in IN_STOCK_VENDOR_ALIASES:
            if any(_matches_alias(norm, alias) for alias in stock_aliases):
                in_stock.add(canonical_stock)
                break

    return sorted(in_stock), sorted(make_on_demand), len(unique_sources)


def classify_buy_vs_make(
    *,
    in_stock_vendors: Sequence[str],
    make_on_demand_vendors: Sequence[str],
    total_vendor_sources: int,
    sa_score: float | None,
    n_chiral_centers: int,
    coverage_complete: bool,
) -> BuyVsMakeClass:
    """Combine vendor tier, Ertl & Schuffenhauer SA Score, and stereocenter count into BuyVsMakeClass.

    Decision rules:
    - Incomplete coverage -> `UNKNOWN_AVAILABILITY` (fail-closed).
    - Curated in-stock supplier matched -> `IN_STOCK_COMMERCIAL`.
    - Curated make-on-demand virtual library matched -> `CUSTOM_SYNTHESIS_LIKELY` if extreme
      synthetic complexity (`sa_score > 6.0` or `n_chiral_centers >= 4`), else `MAKE_ON_DEMAND_VIRTUAL`.
    - Zero curated vendor matches:
      - `sa_score is None` -> `UNKNOWN_AVAILABILITY` (cannot assess synthetic accessibility).
      - High synthetic complexity (`sa_score > 5.0` or `n_chiral_centers >= 4`) or zero public
        xref depositors (`total_vendor_sources == 0`) -> `CUSTOM_SYNTHESIS_LIKELY`.
      - Non-empty uncurated/other public xref depositors (`total_vendor_sources > 0`, e.g.,
        aggregators or specialty suppliers outside the curated list) -> `UNKNOWN_AVAILABILITY`.
    """
    if not coverage_complete:
        return "UNKNOWN_AVAILABILITY"
    if in_stock_vendors:
        return "IN_STOCK_COMMERCIAL"
    if make_on_demand_vendors:
        if (sa_score is not None and sa_score > 6.0) or n_chiral_centers >= 4:
            return "CUSTOM_SYNTHESIS_LIKELY"
        return "MAKE_ON_DEMAND_VIRTUAL"
    if sa_score is None:
        return "UNKNOWN_AVAILABILITY"
    if sa_score > 5.0 or n_chiral_centers >= 4 or total_vendor_sources == 0:
        return "CUSTOM_SYNTHESIS_LIKELY"
    return "UNKNOWN_AVAILABILITY"


def _iter_catalog_entry_points() -> list[importlib.metadata.EntryPoint]:
    return list(importlib.metadata.entry_points(group=CATALOG_ENTRY_POINT_GROUP))


def list_catalog_providers() -> list[str]:
    """Return sorted unique names of entry-point-registered catalog providers."""
    names: set[str] = set()
    for ep in _iter_catalog_entry_points():
        ep_name = getattr(ep, "name", "")
        if isinstance(ep_name, str) and ep_name.strip():
            names.add(ep_name.strip())
    return sorted(names)


def _validate_catalog_provider_instance(
    instance: Any,
    requested_name: str | None = None,
) -> CatalogProvider:
    label = requested_name or getattr(instance, "name", None) or type(instance).__name__
    try:
        is_provider = isinstance(instance, CatalogProvider)
        if is_provider:
            provider_name = instance.name
            is_available_fn = instance.is_available
            lookup_fn = instance.lookup_inchikey
    except Exception as exc:
        raise ValueError(f"Catalog provider {label!r} is invalid: {exc}") from exc

    if not is_provider:
        raise ValueError(
            f"Catalog provider {label!r} returned {type(instance).__name__}, "
            "which does not implement the CatalogProvider protocol."
        )
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ValueError(f"Catalog provider {label!r} must expose a non-empty string `name`.")
    if requested_name is not None and provider_name.strip() != requested_name:
        raise ValueError(
            f"Catalog provider entry point {requested_name!r} returned provider "
            f"with mismatched name {provider_name!r}."
        )
    if not callable(is_available_fn):
        raise ValueError(  # noqa: TRY004
            f"Catalog provider {label!r} must expose a callable `is_available()` method."
        )
    if not callable(lookup_fn):
        raise ValueError(  # noqa: TRY004
            f"Catalog provider {label!r} must expose a callable `lookup_inchikey(inchikey)` method."
        )
    return instance


def _load_catalog_entry_point(
    ep: importlib.metadata.EntryPoint,
    expected_name: str,
) -> CatalogProvider:
    try:
        target = ep.load()
    except Exception as exc:
        raise ValueError(f"Failed to load catalog provider {expected_name!r}: {exc}") from exc
    if not callable(target):
        raise ValueError(  # noqa: TRY004
            f"Catalog provider entry point {expected_name!r} must resolve to a callable "
            f"factory or class (got {type(target).__name__})."
        )
    try:
        instance = target()
    except Exception as exc:
        raise ValueError(f"Failed to instantiate catalog provider {expected_name!r}: {exc}") from exc
    return _validate_catalog_provider_instance(instance, expected_name)


def get_catalog_provider(name: str) -> CatalogProvider:
    """Resolve and instantiate a named `CatalogProvider` from `litmus_bio.catalog` entry points."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Catalog provider name must be a non-empty string.")
    resolved = name.strip()
    matches = [
        ep
        for ep in _iter_catalog_entry_points()
        if isinstance(getattr(ep, "name", None), str) and ep.name.strip() == resolved
    ]
    if not matches:
        available = ", ".join(list_catalog_providers()) or "none"
        raise ValueError(f"Unknown catalog provider {resolved!r}. Registered providers: {available}.")
    if len(matches) > 1:
        raise ValueError(f"Multiple entry points registered for catalog provider {resolved!r}.")
    return _load_catalog_entry_point(matches[0], resolved)


def discover_catalog_providers() -> list[CatalogProvider]:
    """Load and validate all entry-point-registered `CatalogProvider` plugins fail-closed."""
    eps = _iter_catalog_entry_points()
    if not eps:
        return []
    seen: set[str] = set()
    providers: list[CatalogProvider] = []
    for ep in eps:
        raw_name = getattr(ep, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Registered catalog provider entry point has an empty name.")
        ep_name = raw_name.strip()
        if ep_name in seen:
            raise ValueError(f"Multiple entry points registered for catalog provider {ep_name!r}.")
        seen.add(ep_name)
        providers.append(_load_catalog_entry_point(ep, ep_name))
    return providers


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _get_kv_updated_at_utc(
    cache: LitmusCache,
    namespace: str,
    cache_key: str,
) -> datetime | None:
    try:
        with contextlib.closing(cache._connect()) as con:
            row = con.execute(
                "SELECT updated_at FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, cache_key),
            ).fetchone()
    except sqlite3.OperationalError as exc:
        ro_con = cache._connect_immutable_ro(exc) if hasattr(cache, "_connect_immutable_ro") else None
        if ro_con is None:
            return None
        try:
            with contextlib.closing(ro_con) as con:
                row = con.execute(
                    "SELECT updated_at FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                    (namespace, cache_key),
                ).fetchone()
        except sqlite3.Error:
            return None
    except sqlite3.Error:
        return None
    if row is None:
        return None
    return _parse_iso_utc(row["updated_at"])


def _parse_cached_vendor_xrefs(
    cached: Any,
    cache: LitmusCache,
    ik: str,
    *,
    ttl_seconds: float = PUBCHEM_VENDOR_XREFS_TTL_SECONDS,
) -> tuple[int | None, list[str]] | None:
    if not isinstance(cached, dict):
        return None
    raw_sources = cached.get("sources")
    if not isinstance(raw_sources, list) or not all(isinstance(s, str) for s in raw_sources):
        return None
    raw_cid = cached.get("cid")
    if raw_cid is not None and (isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid <= 0):
        return None
    now = datetime.now(UTC)
    if "cached_at_utc" in cached:
        ts = _parse_iso_utc(cached.get("cached_at_utc"))
        if ts is None or (now - ts).total_seconds() > ttl_seconds:
            return None
    elif hasattr(cache, "_connect"):
        db_ts = _get_kv_updated_at_utc(cache, "pubchem_vendor_xrefs_v2", ik)
        if db_ts is None or (now - db_ts).total_seconds() > ttl_seconds:
            return None
    return raw_cid, [s.strip() for s in raw_sources if s.strip()]


def _fetch_pubchem_vendor_xrefs(
    inchikey: str,
    *,
    retries: int,
    timeout: float,
    refresh: bool = False,
    client: httpx.Client,
    cache: LitmusCache,
) -> tuple[int | None, list[str], FailedQueryRecord | None]:
    """Query PubChem `xrefs/SourceName/JSON` by InChIKey; never caches timeouts, 429s, 5xx, or errors."""
    ik = inchikey.strip().upper()
    if not refresh:
        cached = cache.get_json("pubchem_vendor_xrefs_v2", ik)
        parsed_cache = _parse_cached_vendor_xrefs(cached, cache, ik)
        if parsed_cache is not None:
            return parsed_cache[0], parsed_cache[1], None

    url = f"{PUBCHEM_BASE}/compound/inchikey/{ik}/xrefs/SourceName/JSON"
    res = http_get_json_resilient(
        client,
        url,
        retries=retries,
        timeout=timeout,
    )
    if is_pubchem_not_found_fault(res):
        # Confirmed PubChem PUGREST.NotFound JSON fault: InChIKey is absent from PubChem.
        return None, [], None

    if not res.ok or not isinstance(res.data, dict):
        return (
            None,
            [],
            FailedQueryRecord(
                source="pubchem_vendor_xrefs",
                endpoint=ik,
                error=res.error or "pubchem_xrefs_request_failed",
            ),
        )

    info_list = res.data.get("InformationList")
    rows = info_list.get("Information") if isinstance(info_list, dict) else None
    if not isinstance(rows, list) or not rows:
        return (
            None,
            [],
            FailedQueryRecord(
                source="pubchem_vendor_xrefs",
                endpoint=ik,
                error=(
                    "malformed_pubchem_xrefs_payload"
                    if not isinstance(rows, list)
                    else "empty_pubchem_xrefs_information_list"
                ),
            ),
        )

    first_cid: int | None = None
    sources: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            return (
                None,
                [],
                FailedQueryRecord(
                    source="pubchem_vendor_xrefs",
                    endpoint=ik,
                    error="malformed_pubchem_xrefs_information_row",
                ),
            )
        raw_cid = row.get("CID")
        if raw_cid is not None:
            if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid <= 0:
                return (
                    None,
                    [],
                    FailedQueryRecord(
                        source="pubchem_vendor_xrefs",
                        endpoint=ik,
                        error="malformed_pubchem_cid",
                    ),
                )
            if first_cid is None:
                first_cid = raw_cid
        if "SourceName" not in row or row["SourceName"] is None:
            return (
                None,
                [],
                FailedQueryRecord(
                    source="pubchem_vendor_xrefs",
                    endpoint=ik,
                    error="missing_pubchem_source_name",
                ),
            )
        raw_srcs = row["SourceName"]
        if not isinstance(raw_srcs, list):
            return (
                None,
                [],
                FailedQueryRecord(
                    source="pubchem_vendor_xrefs",
                    endpoint=ik,
                    error="malformed_pubchem_source_name_list",
                ),
            )
        for s in raw_srcs:
            if s is None:
                continue
            if not isinstance(s, str):
                return (
                    None,
                    [],
                    FailedQueryRecord(
                        source="pubchem_vendor_xrefs",
                        endpoint=ik,
                        error="malformed_pubchem_source_name_entry",
                    ),
                )
            if s.strip():
                sources.add(s.strip())

    sorted_sources = sorted(sources)
    cache.set_json(
        "pubchem_vendor_xrefs_v2",
        ik,
        {
            "cid": first_cid,
            "sources": sorted_sources,
            "cached_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    return first_cid, sorted_sources, None


def evaluate_buyability(
    compound: str | ChemicalIdentity,
    *,
    catalog_provider: CatalogProvider | str | None = None,
    data_provider: Any = None,
    retries: int = 2,
    timeout: float = HTTP_TIMEOUT_SEC,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> BuyabilityReport:
    """Evaluate commercial buy-vs-make availability combining PubChem Vendor XRefs, SA Score, and chirality."""
    from litmus_bio.providers import get_data_provider

    provider = (
        get_data_provider(data_provider)
        if (data_provider is None or isinstance(data_provider, str))
        else data_provider
    )
    if not provider.is_available() or not provider.uses_network:
        local_ik = ""
        local_smi: str | None = None
        if isinstance(compound, ChemicalIdentity):
            local_ik = compound.parent_inchikey
            local_smi = compound.parent_canonical_smiles
        else:
            raw_q = str(compound or "").strip()
            if not raw_q:
                raise ValueError("Empty compound query supplied to evaluate_buyability.")
            qtype, qval = _parse_typed_query(raw_q)
            if qtype == "smiles":
                hyg = evaluate_chemical_hygiene(qval)
                if "invalid_smiles" in hyg.reasons:
                    raise ValueError(f"Invalid SMILES supplied to evaluate_buyability: {compound!r}")
                if hyg.fragment_kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
                    raise ValueError(
                        f"Mixture quarantined ({hyg.fragment_kind}): {hyg.reasons}. "
                        "Supply a single-API structure for buyability lookup."
                    )
                _, local_smi, local_ik, _ = standardize_single_api_parent(qval)
            elif qtype == "inchikey":
                local_ik = qval.upper()
        err_code = (
            "data_provider_unavailable"
            if not provider.is_available()
            else "network_disabled_by_data_provider"
        )
        return BuyabilityReport(
            parent_inchikey=local_ik,
            classification="UNKNOWN_AVAILABILITY",
            sa_score=compute_sa_score(local_smi) if local_smi else None,
            n_chiral_centers=count_chiral_centers(local_smi) if local_smi else 0,
            coverage=CoverageManifest(
                sources_searched=[f"data_provider:{provider.name}"],
                failed_queries=[
                    FailedQueryRecord(
                        source=f"data_provider:{provider.name}",
                        endpoint=local_ik or str(compound),
                        error=err_code,
                    )
                ],
                direct_evidence_complete=False,
                complete=False,
            ),
        )

    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)

    try:
        failed: list[FailedQueryRecord] = []
        parent_ik = ""
        parent_smiles: str | None = None
        pubchem_cid: int | None = None

        if isinstance(compound, ChemicalIdentity):
            parent_ik = compound.parent_inchikey
            parent_smiles = compound.parent_canonical_smiles
            pubchem_cid = compound.pubchem_cid
            for err_msg in compound.failed_lookups:
                failed.append(
                    FailedQueryRecord(
                        source="identity_resolution",
                        endpoint=compound.query,
                        error=err_msg,
                    )
                )
        else:
            raw_query = str(compound or "").strip()
            if not raw_query:
                raise ValueError("Empty compound query supplied to evaluate_buyability.")
            qtype, qval = _parse_typed_query(raw_query)
            if qtype == "smiles":
                hygiene = evaluate_chemical_hygiene(qval)
                if "invalid_smiles" in hygiene.reasons:
                    raise ValueError(f"Invalid SMILES supplied to evaluate_buyability: {compound!r}")
                if hygiene.fragment_kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
                    raise ValueError(
                        f"Mixture quarantined ({hygiene.fragment_kind}): {hygiene.reasons}. "
                        "Supply a single-API structure for buyability lookup."
                    )
                _, parent_smiles, parent_ik, _ = standardize_single_api_parent(qval)
            else:
                try:
                    ident = resolve_chemical_identity(
                        raw_query,
                        expand_related_cids=False,
                        client=sess,
                        cache=local_cache,
                    )
                    parent_ik = ident.parent_inchikey
                    parent_smiles = ident.parent_canonical_smiles
                    pubchem_cid = ident.pubchem_cid
                    for err_msg in ident.failed_lookups:
                        if err_msg.startswith("ChEMBL:") and qtype != "chembl_id":
                            continue
                        failed.append(
                            FailedQueryRecord(
                                source="identity_resolution",
                                endpoint=ident.query,
                                error=err_msg,
                            )
                        )
                except UnresolvedIdentityError as exc:
                    fallback_ik = qval.upper() if qtype == "inchikey" else ""
                    failed.append(
                        FailedQueryRecord(
                            source="identity_resolution",
                            endpoint=raw_query,
                            error=str(exc),
                        )
                    )
                    cov_fail = CoverageManifest(
                        sources_searched=["pubchem_vendor_xrefs"],
                        failed_queries=failed,
                        direct_evidence_complete=False,
                        complete=False,
                    )
                    return BuyabilityReport(
                        parent_inchikey=fallback_ik,
                        classification="UNKNOWN_AVAILABILITY",
                        coverage=cov_fail,
                    )

        sa_val = compute_sa_score(parent_smiles) if parent_smiles else None
        n_chiral = count_chiral_centers(parent_smiles) if parent_smiles else 0

        sources_searched = ["pubchem_vendor_xrefs"]
        attempted = 1
        succeeded = 0
        xref_cid, raw_sources, xref_err = _fetch_pubchem_vendor_xrefs(
            parent_ik,
            retries=retries,
            timeout=timeout,
            client=sess,
            cache=local_cache,
        )
        if xref_err is not None:
            failed.append(xref_err)
        else:
            succeeded += 1
            if pubchem_cid is None and xref_cid is not None:
                pubchem_cid = xref_cid

        in_stock_set, mod_set, total_sources = classify_vendor_sources(raw_sources)
        merged_in_stock = set(in_stock_set)
        merged_mod = set(mod_set)

        # Optional pluggable CatalogProvider integration (`litmus_bio.catalog`)
        providers: list[CatalogProvider] = []
        explicit_provider = catalog_provider is not None
        if isinstance(catalog_provider, str):
            providers = [get_catalog_provider(catalog_provider)]
        elif catalog_provider is not None:
            providers = [_validate_catalog_provider_instance(catalog_provider)]
        else:
            env_name = os.environ.get(CATALOG_ENV_VAR)
            if env_name is not None and env_name.strip():
                explicit_provider = True
                providers = [get_catalog_provider(env_name.strip())]
            else:
                # Never auto-invoke unselected plugins with compound identifiers.
                providers = []

        for provider in providers:
            avail = provider.is_available()
            if not isinstance(avail, bool):
                raise ValueError(  # noqa: TRY004
                    f"Catalog provider {provider.name!r}.is_available() must return bool."
                )
            if not avail:
                if explicit_provider:
                    raise ValueError(f"Requested catalog provider {provider.name!r} is not available.")
                continue
            src_tag = f"catalog_provider:{provider.name}"
            sources_searched.append(src_tag)
            attempted += 1
            try:
                extra = provider.lookup_inchikey(parent_ik)
                if not isinstance(extra, CatalogLookupResult):
                    raise ValueError(  # noqa: TRY004
                        f"Catalog provider {provider.name!r}.lookup_inchikey() must return CatalogLookupResult."
                    )
                merged_in_stock.update(s.strip() for s in extra.in_stock_vendors if s and s.strip())
                merged_mod.update(s.strip() for s in extra.make_on_demand_vendors if s and s.strip())
                total_sources += max(0, int(extra.total_sources))
                succeeded += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(
                    FailedQueryRecord(
                        source=src_tag,
                        endpoint=parent_ik,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )

        is_complete = len(failed) == 0
        sorted_in_stock = sorted(merged_in_stock)
        sorted_mod = sorted(merged_mod)
        classification = classify_buy_vs_make(
            in_stock_vendors=sorted_in_stock,
            make_on_demand_vendors=sorted_mod,
            total_vendor_sources=total_sources,
            sa_score=sa_val,
            n_chiral_centers=n_chiral,
            coverage_complete=is_complete,
        )

        coverage = CoverageManifest(
            sources_searched=sources_searched,
            candidate_records=total_sources,
            attempted_records=attempted,
            succeeded_records=succeeded,
            failed_queries=failed,
            direct_evidence_complete=is_complete,
            complete=is_complete,
        )
        return BuyabilityReport(
            parent_inchikey=parent_ik,
            classification=classification,
            sa_score=sa_val,
            n_chiral_centers=n_chiral,
            in_stock_vendors=sorted_in_stock,
            make_on_demand_vendors=sorted_mod,
            total_vendor_sources=total_sources,
            pubchem_cid=pubchem_cid,
            coverage=coverage,
        )
    finally:
        if own_client:
            sess.close()


def profile_medchem_and_buyability(
    compound: str,
    *,
    uniprot_id: str | None = None,
    anti_targets: Sequence[str] | None = None,
    include_buyability: bool = True,
    include_selectivity: bool = False,
    include_admet: bool = True,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> dict[str, Any]:
    """Combined medicinal-chemistry, commercial buyability, and optional ChEMBL selectivity profile."""
    from litmus_bio.audit.selectivity import profile_target_selectivity

    raw_query = str(compound or "").strip()
    if not raw_query:
        raise ValueError("Empty compound query supplied to profile_medchem_and_buyability.")
    if include_selectivity and (not uniprot_id or not uniprot_id.strip()):
        raise ValueError("uniprot_id is required when include_selectivity=True.")

    qtype, qval = _parse_typed_query(raw_query)

    # Purely offline fast path when given a SMILES string and network enrichments are disabled
    if qtype == "smiles" and not include_buyability and not include_selectivity:
        hygiene = evaluate_chemical_hygiene(qval)
        if "invalid_smiles" in hygiene.reasons:
            raise ValueError(f"Invalid SMILES supplied: {compound!r}")
        if hygiene.fragment_kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
            raise ValueError(f"Mixture quarantined ({hygiene.fragment_kind}): {hygiene.reasons}.")
        _, parent_smiles, parent_ik, _ = standardize_single_api_parent(qval)
        mc = profile_medchem(parent_smiles, include_admet=include_admet)
        return {
            "compound": compound,
            "parent_inchikey": parent_ik,
            "medchem": mc.model_dump(),
            "buyability": None,
            "selectivity": None,
        }

    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        resolved_identity: ChemicalIdentity | None = None
        if qtype == "smiles" and not include_selectivity:
            mc = profile_medchem(qval, include_admet=include_admet)
            _, _, parent_ik, _ = standardize_single_api_parent(qval)
        else:
            resolved_identity = resolve_chemical_identity(
                raw_query,
                expand_related_cids=False,
                client=sess,
                cache=local_cache,
            )
            parent_ik = resolved_identity.parent_inchikey
            mc = profile_medchem(
                resolved_identity.parent_canonical_smiles,
                include_admet=include_admet,
            )

        buy_report: BuyabilityReport | None = None
        if include_buyability:
            buy_target: str | ChemicalIdentity = (
                resolved_identity if resolved_identity is not None else raw_query
            )
            buy_report = evaluate_buyability(buy_target, client=sess, cache=local_cache)

        sel_report = None
        if include_selectivity and uniprot_id:
            sel_target: str | ChemicalIdentity = (
                resolved_identity if resolved_identity is not None else raw_query
            )
            sel_report = profile_target_selectivity(
                uniprot_id,
                sel_target,
                anti_targets=anti_targets,
                client=sess,
                cache=local_cache,
            )

        return {
            "compound": compound,
            "parent_inchikey": parent_ik,
            "medchem": mc.model_dump(),
            "buyability": buy_report.model_dump() if buy_report is not None else None,
            "selectivity": sel_report.model_dump() if sel_report is not None else None,
        }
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


def buyability_cmd(
    compound: Annotated[
        str,
        typer.Option("--compound", "-c", help="Compound name, SMILES, InChIKey, ChEMBL ID, or CID."),
    ],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict Pydantic JSON schema to stdout."),
    ] = False,
) -> None:
    """Evaluate commercial buy-vs-make availability from PubChem Vendor XRefs and SA Score complexity."""
    with _stderr_spinner(
        "Querying PubChem Vendor XRefs and computing SA Score complexity...",
        as_json=as_json,
    ):
        try:
            report = evaluate_buyability(compound)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    out = Console()
    cls_color = {
        "IN_STOCK_COMMERCIAL": "green",
        "MAKE_ON_DEMAND_VIRTUAL": "cyan",
        "CUSTOM_SYNTHESIS_LIKELY": "yellow",
        "UNKNOWN_AVAILABILITY": "magenta",
    }.get(report.classification, "white")
    sa_txt = f"{report.sa_score:.2f}" if report.sa_score is not None else "N/A"
    out.print(
        Panel(
            f"[bold {cls_color}]CLASSIFICATION: {report.classification}[/bold {cls_color}]\n"
            f"[bold]Parent InChIKey:[/bold] {report.parent_inchikey} | "
            f"[bold]PubChem CID:[/bold] {report.pubchem_cid or 'none'}\n"
            f"[bold]SA Score:[/bold] {sa_txt} | "
            f"[bold]Chiral Centers:[/bold] {report.n_chiral_centers} | "
            f"[bold]Total XRef Sources:[/bold] {report.total_vendor_sources}\n"
            f"[bold]In-Stock Vendors ({len(report.in_stock_vendors)}):[/bold] "
            f"{', '.join(report.in_stock_vendors) or 'none'}\n"
            f"[bold]Make-on-Demand Vendors ({len(report.make_on_demand_vendors)}):[/bold] "
            f"{', '.join(report.make_on_demand_vendors) or 'none'}\n"
            f"[bold]Coverage Complete:[/bold] {report.coverage.complete}",
            title="litmus-bio Buy-vs-Make Triage",
        )
    )
    out.print(f"[dim]{report.caveat}[/dim]")


def _sync_models_rebuild() -> None:
    models_mod = sys.modules.get("litmus_bio.audit.models")
    rebuild_fn = getattr(models_mod, "_ensure_provenance_audit_rebuilt", None) if models_mod else None
    if callable(rebuild_fn):
        rebuild_fn()


_sync_models_rebuild()
