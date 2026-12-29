"""Contextual assay-interference profiling against live-verified NIH/NCGC counter-screens.

Never auto-deletes hits:
- Preserves assay AID, live-verified readout wavelengths & protocol snippet, concentration, detergent,
  and direct PubChem URL.
- Separates ACTIVE_INTERFERENCE, INCONCLUSIVE_INTERFERENCE, and TESTED_CLEAN_INACTIVE (so clean UV
  channels like Pirfenidone AID 589/590 Inactive are visible alongside visible-channel Inconclusives).
- Strictly distinguishes compound-only DIRECT_COUNTER_SCREEN plates from SUSPECTED_FUNCTIONAL_CROSS_HIT
  enzymatic screens (e.g., AID 1030 ALDH1A1).
- Queries ALL non-quarantined single-API CIDs without silent truncation and never caches failed calls.
"""

from __future__ import annotations

import gzip
import json
import math
import numbers
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import httpx

import litmus_bio.config as _config
from litmus_bio.audit.models import (
    CoverageManifest,
    FailedQueryRecord,
    InterferenceHit,
    InterferenceHitStatus,
    InterferenceProfile,
)
from litmus_bio.cache import LitmusCache, atomic_write_bytes, read_gzip_json_safe
from litmus_bio.chem.identity import ChemicalIdentity, resolve_chemical_identity
from litmus_bio.config import (
    PUBCHEM_AID_CACHE_DIR,
    PUBCHEM_BASE,
    USER_AGENT,
    default_pubchem_aid_cache_dir,
    http_get_json_resilient,
    is_pubchem_not_found_fault,
    resolve_alphascreen_aids_path,
    validate_finite_float,
)

_IMPORT_TIME_PUBCHEM_AID_CACHE_DIR: Path = Path(PUBCHEM_AID_CACHE_DIR)
_VALID_INTERFERENCE_CLASSIFICATIONS: frozenset[str] = frozenset(
    get_args(InterferenceHit.model_fields["classification"].annotation)
)
_VALID_INTERFERENCE_MECHANISMS: frozenset[str] = frozenset(
    get_args(InterferenceHit.model_fields["mechanism"].annotation)
)

# Verified verbatim against PubChem PUG-REST /assay/aid/{aid}/description/JSON protocols
COUNTER_SCREEN_SPECS: list[dict[str, Any]] = [
    # Dedicated compound-only optical autofluorescence profiling plates (NCGC ViewLux filter sets)
    {"aid": 587, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 547 / Em 618 nm (Texas Red)", "detergent": "none", "expected_token": "texas red"},
    {"aid": 588, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 547 / Em 598 nm (Resorufin)", "detergent": "none", "expected_token": "resorufin"},
    {"aid": 589, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 340 / Em 450 nm (4-MU UV)", "detergent": "none", "expected_token": "4-mu"},
    {"aid": 590, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 340 / Em 450 nm (A350 UV)", "detergent": "none", "expected_token": "a350"},
    {"aid": 591, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 480 / Em 540 nm (A488 green)", "detergent": "none", "expected_token": "a488"},
    {"aid": 592, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 570 / Em 671 nm (A647 far-red)", "detergent": "none", "expected_token": "a647"},
    {"aid": 593, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 480 / Em 540 nm (Fluorescein)", "detergent": "none", "expected_token": "fluorescein"},
    {"aid": 594, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "optical_autofluorescence", "wavelength_nm": "Ex 547 / Em 598 nm (Rhodamine)", "detergent": "none", "expected_token": "rhodamine"},
    # Detergent-shift colloidal aggregation pairs (Shoichet / NCGC: nitrocefin absorbance 480-490 nm)
    {"aid": 585, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_no_detergent", "wavelength_nm": "Abs 480-490 nm (Nitrocefin / AmpC)", "detergent": "0.0001% (no-detergent control)", "expected_token": "without detergent"},
    {"aid": 584, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_with_detergent", "wavelength_nm": "Abs 480-490 nm (Nitrocefin / AmpC)", "detergent": "0.01% Triton X-100", "expected_token": "with detergent"},
    {"aid": 485341, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_no_detergent", "wavelength_nm": "Abs 480-490 nm (Nitrocefin / AmpC qHTS)", "detergent": "0.0001% (no-detergent control)", "expected_token": "without detergent"},
    {"aid": 485294, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_with_detergent", "wavelength_nm": "Abs 480-490 nm (Nitrocefin / AmpC qHTS)", "detergent": "0.01% Triton X-100", "expected_token": "with detergent"},
    {"aid": 1476, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_no_detergent", "wavelength_nm": "Ex 360 / Em 450 nm (Cruzain AMC)", "detergent": "0% (no detergent)", "expected_token": "without detergent"},
    {"aid": 1478, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "colloidal_aggregation_with_detergent", "wavelength_nm": "Ex 360 / Em 450 nm (Cruzain AMC)", "detergent": "0.01% Triton X-100", "expected_token": "with detergent"},
    # Firefly luciferase reporter interference
    {"aid": 411, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "firefly_luciferase", "wavelength_nm": "Luminescence (ViewLux)", "detergent": "0.01% Tween-20", "expected_token": "firefly luciferase"},
    {"aid": 1379, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "firefly_luciferase", "wavelength_nm": "Luminescence (Kinase-Glo)", "detergent": "0.01% Tween-20", "expected_token": "luciferase"},
    {"aid": 588342, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "firefly_luciferase", "wavelength_nm": "Luminescence (purified P. pyralis)", "detergent": "0.01% Tween-20", "expected_token": "firefly luciferase"},
    # Redox cycling H2O2 generation (Phenol Red-HRP absorbance at 610 nm)
    {"aid": 878, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "redox_h2o2_cycling", "wavelength_nm": "Abs 610 nm (Phenol Red-HRP / DTT)", "detergent": "DTT redox buffer (HBSS)", "expected_token": "redox"},
    # Functional NADH dehydrogenase enzyme assay (NEVER merged with compound-only autofluorescence!)
    {"aid": 1030, "classification": "SUSPECTED_FUNCTIONAL_CROSS_HIT", "mechanism": "functional_nadh_dehydrogenase", "wavelength_nm": "Ex 360 / Em 450 nm (ALDH1A1 NADH)", "detergent": "0.01% Tween-20", "expected_token": "aldh1a1"},
]

ALPHASCREEN_MECHANISMS: frozenset[str] = frozenset(
    {
        "alphascreen_truhits_singlet_oxygen_or_color_quench",
        "alphascreen_biotin_mimetic",
        "alphascreen_tag_capture_gst_or_his",
    }
)


def _load_verified_alphascreen_specs() -> list[dict[str, Any]]:
    path = resolve_alphascreen_aids_path()
    if path is not None and path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            specs = []
            for row in payload.get("assays") or []:
                specs.append(
                    {
                        "aid": int(row["aid"]),
                        "classification": str(row.get("classification") or "DIRECT_COUNTER_SCREEN"),
                        "mechanism": str(row["mechanism"]),
                        "wavelength_nm": row.get("wavelength_nm"),
                        "detergent": row.get("detergent"),
                        "expected_token": str(row.get("expected_token") or "alphascreen"),
                        "reagent_configuration": row.get("reagent_configuration"),
                    }
                )
            if specs:
                return specs
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return [
        {"aid": 1159604, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench", "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen TruHits)", "detergent": "standard AlphaScreen buffer", "expected_token": "truhits"},
        {"aid": 1259339, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench", "wavelength_nm": "Ex 680 / Em 615 nm (AlphaLISA TruHits)", "detergent": "standard AlphaScreen buffer", "expected_token": "truhit"},
        {"aid": 1259376, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_truhits_singlet_oxygen_or_color_quench", "wavelength_nm": "Ex 680 / Em 615 nm (AlphaScreen Optical Interference)", "detergent": "0.1% BSA", "expected_token": "alphascreen"},
        {"aid": 1053174, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_biotin_mimetic", "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen Biotin-Peptide)", "detergent": "0.01% Tween 20", "expected_token": "biotinylated"},
        {"aid": 720494, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_biotin_mimetic", "wavelength_nm": "Ex 680 / Em 615 nm (AlphaScreen Biotin Capture)", "detergent": "0.1% BSA", "expected_token": "biotinylated"},
        {"aid": 588346, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_biotin_mimetic", "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-rIgG)", "detergent": "standard AlphaScreen buffer", "expected_token": "b-rigg"},
        {"aid": 602224, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_tag_capture_gst_or_his", "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-His6 / Ni-NTA)", "detergent": "standard AlphaScreen buffer", "expected_token": "hexahistidine"},
        {"aid": 588859, "classification": "DIRECT_COUNTER_SCREEN", "mechanism": "alphascreen_tag_capture_gst_or_his", "wavelength_nm": "Ex 680 / Em 520-620 nm (AlphaScreen b-His6 / Ni-NTA)", "detergent": "standard AlphaScreen buffer", "expected_token": "hexahistidine"},
    ]


ALPHASCREEN_COUNTER_SCREEN_SPECS: list[dict[str, Any]] = _load_verified_alphascreen_specs()
ALPHASCREEN_COUNTER_SCREEN_AIDS: frozenset[int] = frozenset(
    int(s["aid"]) for s in ALPHASCREEN_COUNTER_SCREEN_SPECS
)
COUNTER_SCREEN_SPECS.extend(ALPHASCREEN_COUNTER_SCREEN_SPECS)

_SPEC_BY_AID: dict[int, dict[str, Any]] = {int(s["aid"]): s for s in COUNTER_SCREEN_SPECS}
_DETERGENT_PAIRS: list[tuple[int, int, str]] = [
    (585, 584, "AmpC"),
    (485341, 485294, "AmpC_qHTS"),
    (1476, 1478, "Cruzain"),
]

_READOUT_SNIP_RE = re.compile(
    r"[^\.\n]{0,90}(?:\b\d{3}\s*nm\b|nitrocefin|phenol red|luminesc\w*|excitation\s+and\s+emission|truhits?|alphascreen|alphalisa|hexahistidine|b-rigg|biotinylated)[^\.\n]{0,90}",
    flags=re.IGNORECASE,
)


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return validate_finite_float(val)
    except ValueError:
        return None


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


def _extract_pubchem_descr_aid(descr: Mapping[str, Any]) -> int | None:
    raw_aid = descr.get("aid")
    if isinstance(raw_aid, Mapping):
        return _parse_positive_int_id(raw_aid.get("id"))
    return _parse_positive_int_id(raw_aid)


def _resolve_aid_cache_dir(cache_dir: Path | None = None) -> Path:
    cfg_default = Path(_config.PUBCHEM_AID_CACHE_DIR)
    mod_default = Path(PUBCHEM_AID_CACHE_DIR)
    if cache_dir is not None:
        p = Path(cache_dir)
        if p not in (cfg_default, _IMPORT_TIME_PUBCHEM_AID_CACHE_DIR):
            return p
    if mod_default != _IMPORT_TIME_PUBCHEM_AID_CACHE_DIR and mod_default != cfg_default:
        return mod_default
    return default_pubchem_aid_cache_dir()


def _is_valid_cached_counter_screen_meta(cached: Any, expected_aid: int) -> bool:
    if not isinstance(cached, dict):
        return False
    if _parse_positive_int_id(cached.get("aid")) != expected_aid:
        return False
    name = cached.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    classification = cached.get("classification")
    if not isinstance(classification, str) or classification not in _VALID_INTERFERENCE_CLASSIFICATIONS:
        return False
    mechanism = cached.get("mechanism")
    if not isinstance(mechanism, str) or mechanism not in _VALID_INTERFERENCE_MECHANISMS:
        return False
    for opt_field in ("description", "wavelength_nm", "detergent", "protocol_snippet"):
        val = cached.get(opt_field)
        if val is not None and not isinstance(val, str):
            return False
    return True


def _parse_cached_aid_by_cid(raw: Any) -> dict[int, list[dict[str, Any]]] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[int, list[dict[str, Any]]] = {}
    for k, v in raw.items():
        cid = _parse_positive_int_id(k)
        if cid is None or not isinstance(v, list):
            return None
        for row in v:
            if not isinstance(row, dict):
                return None
            for str_field in ("comment", "outcome", "sid"):
                fval = row.get(str_field)
                if fval is not None and not isinstance(fval, str):
                    return None
            raw_ac50 = row.get("ac50_um")
            if raw_ac50 is not None:
                dtype = getattr(raw_ac50, "dtype", None)
                if (
                    isinstance(raw_ac50, bool)
                    or getattr(dtype, "kind", None) == "b"
                    or not isinstance(raw_ac50, (int, float))
                ):
                    return None
                try:
                    val = float(raw_ac50)
                except (TypeError, ValueError, OverflowError):
                    return None
                if not math.isfinite(val):
                    return None
        out[cid] = v
    return out


def _validate_assaysummary_payload(payload: Any) -> tuple[bool, str | None]:
    if isinstance(payload, dict) and not payload:
        return True, None
    if not isinstance(payload, dict):
        return False, "malformed_assaysummary_payload_missing_table"
    tbl = payload.get("Table")
    cols_obj = tbl.get("Columns") if isinstance(tbl, dict) else None
    cols_list = cols_obj.get("Column") if isinstance(cols_obj, dict) else None
    rows_list = tbl.get("Row") if isinstance(tbl, dict) else None
    if (
        not isinstance(cols_list, list)
        or not all(isinstance(c, str) for c in cols_list)
        or (rows_list is not None and not isinstance(rows_list, list))
    ):
        return False, "malformed_assaysummary_payload_missing_table"
    col_idx_map = {c.strip().lower(): i for i, c in enumerate(cols_list)}
    aid_idx = col_idx_map.get("aid")
    outcome_idx = col_idx_map.get("activity outcome")
    if outcome_idx is None:
        outcome_idx = col_idx_map.get("outcome")
    if aid_idx is None or outcome_idx is None:
        return False, "malformed_assaysummary_payload_missing_required_columns"
    for rw in rows_list or []:
        if not isinstance(rw, dict) or not isinstance(rw.get("Cell"), list):
            return False, "malformed_assaysummary_payload_truncated_row"
        cells = rw["Cell"]
        if len(cells) < len(cols_list) or cells[aid_idx] is None or cells[outcome_idx] is None:
            return False, "malformed_assaysummary_payload_truncated_row"
        if _parse_positive_int_id(cells[aid_idx]) is None:
            return False, "malformed_assaysummary_payload_invalid_aid"
        if not isinstance(cells[outcome_idx], str):
            return False, "malformed_assaysummary_payload_invalid_outcome"
    return True, None


def _extract_protocol_readout_snippet(protocol_lines: list[Any], desc_lines: list[Any]) -> str | None:
    text = " ".join(str(x) for x in (protocol_lines + desc_lines))
    m = _READOUT_SNIP_RE.search(text)
    if not m:
        return None
    return " ".join(m.group(0).split())[:220]


def _classify_hit_status(outcome: str) -> InterferenceHitStatus | None:
    low = outcome.strip().lower()
    if low in ("active", "probe"):
        return "ACTIVE_INTERFERENCE"
    if low == "inconclusive":
        return "INCONCLUSIVE_INTERFERENCE"
    if low == "inactive":
        return "TESTED_CLEAN_INACTIVE"
    return None


def verify_counter_screen_metadata(
    aid: int,
    *,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> tuple[dict[str, Any] | None, FailedQueryRecord | None]:
    """Verify a PubChem counter-screen AID protocol live via PUG-REST and store verbatim readout snippet."""
    aid_int = _parse_positive_int_id(aid)
    if aid_int is None:
        return None, FailedQueryRecord(
            source="pubchem_aid_description",
            endpoint=f"AID:{aid}",
            error="invalid_pubchem_aid",
        )
    local_cache = cache or LitmusCache()
    ck = f"cs_meta_v2:{aid_int}"
    cached = local_cache.get_json("aid_metadata_v2", ck)
    if _is_valid_cached_counter_screen_meta(cached, aid_int):
        return cached, None

    spec = _SPEC_BY_AID.get(aid_int)
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        res = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/assay/aid/{aid_int}/description/JSON")
        if not res.ok or not isinstance(res.data, dict):
            return None, FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error=res.error or "fetch_failed",
            )
        descr: Any = None
        container = res.data.get("PC_AssayContainer")
        if isinstance(container, list) and container and isinstance(container[0], dict):
            assay_obj = container[0].get("assay")
            if isinstance(assay_obj, dict):
                descr = assay_obj.get("descr")
        elif isinstance(res.data.get("PC_AssayDescription"), dict):
            descr = res.data["PC_AssayDescription"]
        if not isinstance(descr, dict):
            return None, FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="unexpected_pubchem_description_schema",
            )

        raw_name = descr.get("name")
        raw_desc = descr.get("description")
        raw_proto = descr.get("protocol")
        if (
            (raw_name is not None and not isinstance(raw_name, str))
            or (
                raw_desc is not None
                and (not isinstance(raw_desc, list) or not all(isinstance(x, str) for x in raw_desc))
            )
            or (
                raw_proto is not None
                and (not isinstance(raw_proto, list) or not all(isinstance(x, str) for x in raw_proto))
            )
        ):
            return None, FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="unexpected_pubchem_description_schema",
            )

        has_aid_field = "aid" in descr and descr.get("aid") is not None
        returned_aid = _extract_pubchem_descr_aid(descr)
        if has_aid_field:
            if returned_aid is None:
                return None, FailedQueryRecord(
                    source="pubchem_aid_description",
                    endpoint=f"AID:{aid_int}",
                    error="pubchem_aid_missing_id",
                )
            if returned_aid != aid_int:
                return None, FailedQueryRecord(
                    source="pubchem_aid_description",
                    endpoint=f"AID:{aid_int}",
                    error=f"pubchem_aid_mismatch:{returned_aid}",
                )

        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else f"AID {aid_int}"
        desc_lines = list(raw_desc or [])
        proto_lines = list(raw_proto or [])
        desc_text = " ".join(desc_lines)[:500]
        full_verify_text = (name + " " + " ".join(desc_lines + proto_lines)).lower()
        snippet = _extract_protocol_readout_snippet(proto_lines, desc_lines)

        if spec:
            tok = str(spec["expected_token"]).lower()
            if tok not in full_verify_text:
                return None, FailedQueryRecord(
                    source="pubchem_aid_description",
                    endpoint=f"AID:{aid_int}",
                    error=f"verification_token_mismatch: expected '{tok}' in '{name}'",
                )

        if returned_aid != aid_int:
            return None, FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid_int}",
                error="pubchem_aid_missing_id",
            )

        # Parse excitation/emission wavelengths dynamically if explicitly stated in protocol
        wavelength = spec.get("wavelength_nm") if spec else None
        if snippet:
            em_m = re.search(r"(\d{3})\s*nm\s*(?:and|[Ee]xcitation\s+and)\s*(\d{3})\s*nm", snippet)
            if em_m and spec and spec["mechanism"] == "optical_autofluorescence":
                label = name.split("in ")[-1].replace(" Spectral Region", "").strip() if "in " in name else ""
                wavelength = f"Ex {em_m.group(1)} / Em {em_m.group(2)} nm" + (f" ({label})" if label else "")

        meta = {
            "aid": aid_int,
            "name": name,
            "description": desc_text,
            "classification": spec["classification"] if spec else "DIRECT_COUNTER_SCREEN",
            "mechanism": spec["mechanism"] if spec else "optical_autofluorescence",
            "wavelength_nm": wavelength,
            "detergent": spec.get("detergent") if spec else None,
            "protocol_snippet": snippet,
        }
        local_cache.set_json("aid_metadata_v2", ck, meta)
        local_cache.upsert_aid_metadata(meta)
        return meta, None
    finally:
        if own_client:
            sess.close()


def _load_or_fetch_aid_concise(
    aid: int,
    *,
    client: httpx.Client,
    cache_dir: Path | None = PUBCHEM_AID_CACHE_DIR,
    _explicit_cache_dir: bool = False,
) -> tuple[dict[int, list[dict[str, Any]]] | None, FailedQueryRecord | None]:
    cdir = (
        Path(cache_dir)
        if (_explicit_cache_dir and cache_dir is not None)
        else _resolve_aid_cache_dir(cache_dir)
    )
    cache_path = cdir / f"aid_{aid}_by_cid.json.gz"
    if cache_path.is_file():
        raw = read_gzip_json_safe(cache_path, unlink_on_error=True)
        parsed = _parse_cached_aid_by_cid(raw) if raw is not None else None
        if parsed is not None:
            return parsed, None
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            pass

    res = http_get_json_resilient(
        client, f"{PUBCHEM_BASE}/assay/aid/{aid}/concise/JSON", retries=3, timeout=75.0
    )
    if not res.ok or not isinstance(res.data, dict) or not isinstance(res.data.get("Table"), dict):
        return None, FailedQueryRecord(
            source="pubchem_bioassay_concise",
            endpoint=f"AID:{aid}",
            error=res.error or "empty_table",
        )

    tbl = res.data["Table"]
    cols_obj = tbl.get("Columns")
    cols = cols_obj.get("Column") if isinstance(cols_obj, dict) else None
    raw_rows = tbl.get("Row")
    if (
        not isinstance(cols, list)
        or not cols
        or not all(isinstance(c, str) for c in cols)
        or (raw_rows is not None and not isinstance(raw_rows, list))
    ):
        return None, FailedQueryRecord(
            source="pubchem_bioassay_concise",
            endpoint=f"AID:{aid}",
            error="malformed_concise_table_schema",
        )
    if "CID" not in cols or "Activity Outcome" not in cols:
        return None, FailedQueryRecord(
            source="pubchem_bioassay_concise",
            endpoint=f"AID:{aid}",
            error="malformed_concise_table_missing_required_columns",
        )
    rows = raw_rows or []
    by_cid: dict[int, list[dict[str, Any]]] = {}
    for rw in rows:
        if (
            not isinstance(rw, dict)
            or not isinstance(rw.get("Cell"), list)
            or len(rw["Cell"]) < len(cols)
        ):
            return None, FailedQueryRecord(
                source="pubchem_bioassay_concise",
                endpoint=f"AID:{aid}",
                error="malformed_concise_table_row",
            )
        rec = dict(zip(cols, rw["Cell"], strict=False))
        cid_raw = rec.get("CID")
        if cid_raw is None or cid_raw == "":
            continue
        cid = _parse_positive_int_id(cid_raw)
        if cid is None:
            return None, FailedQueryRecord(
                source="pubchem_bioassay_concise",
                endpoint=f"AID:{aid}",
                error=f"malformed_concise_table_cid:{cid_raw!r}",
            )
        raw_outcome = rec.get("Activity Outcome")
        if raw_outcome is not None and not isinstance(raw_outcome, str):
            return None, FailedQueryRecord(
                source="pubchem_bioassay_concise",
                endpoint=f"AID:{aid}",
                error="malformed_concise_table_row",
            )
        ac50 = _parse_float(rec.get("Activity Value [uM]"))
        comment_parts = [
            f"{k}={v}"
            for k, v in rec.items()
            if v and any(t in k.lower() for t in ("comment", "curve", "class", "phenotype", "fluores"))
        ]
        by_cid.setdefault(cid, []).append(
            {
                "sid": str(rec.get("SID") or ""),
                "outcome": (raw_outcome.strip() if isinstance(raw_outcome, str) and raw_outcome.strip() else "Unspecified"),
                "ac50_um": ac50,
                "comment": "; ".join(comment_parts) if comment_parts else None,
            }
        )
    if rows and not by_cid:
        return None, FailedQueryRecord(
            source="pubchem_bioassay_concise",
            endpoint=f"AID:{aid}",
            error=f"malformed_concise_table:0_valid_cids_from_{len(rows)}_rows",
        )
    atomic_write_bytes(cache_path, gzip.compress(json.dumps(by_cid).encode("utf-8")))
    return by_cid, None


def profile_assay_interference(
    compound: str | ChemicalIdentity,
    *,
    aids: list[int] | None = None,
    use_assaysummary_fastpath: bool = True,
    aid_cache_dir: Path | None = None,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> InterferenceProfile:
    """Profile a compound across verified NIH/NCGC counter-screens, reporting active, inconclusive, and tested-clean channels."""
    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        identity = (
            compound
            if isinstance(compound, ChemicalIdentity)
            else resolve_chemical_identity(compound, client=sess, cache=local_cache)
        )
        raw_target_aids = aids if aids is not None else [int(s["aid"]) for s in COUNTER_SCREEN_SPECS]
        failed: list[FailedQueryRecord] = [
            FailedQueryRecord(
                source="identity_resolution",
                endpoint=identity.query,
                error=fl,
            )
            for fl in identity.failed_lookups
        ]

        # Verify AID metadata for all target counter-screens
        meta_by_aid: dict[int, dict[str, Any]] = {}
        valid_target_aids: list[int] = []
        valid_target_aid_set: set[int] = set()
        for raw_aid in raw_target_aids:
            aid_int = _parse_positive_int_id(raw_aid)
            meta, err = verify_counter_screen_metadata(raw_aid, client=sess, cache=local_cache)
            if err:
                failed.append(err)
            elif meta and aid_int is not None:
                meta_by_aid[aid_int] = meta
            if aid_int is not None and aid_int not in valid_target_aid_set:
                valid_target_aid_set.add(aid_int)
                valid_target_aids.append(aid_int)

        # Collect ALL non-quarantined single-API CIDs (NO silent truncation!)
        rel_map = {
            r.cid: r.relationship
            for r in identity.related_substances
            if r.relationship in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE")
        }
        if identity.pubchem_cid is not None and identity.pubchem_cid not in rel_map:
            rel_map[identity.pubchem_cid] = "EXACT_STEREO"

        active_hits: list[InterferenceHit] = []
        inconclusive_hits: list[InterferenceHit] = []
        clean_inactive: list[InterferenceHit] = []
        seen_keys: set[tuple[int, int, str, str]] = set()
        aid_outcomes_by_cid: dict[tuple[int, int], set[str]] = {}
        aid_outcomes: dict[int, set[str]] = {}
        cids_actually_queried: set[int] = set()

        def _record_row(
            *,
            aid: int,
            cid: int,
            sid: str,
            outcome: str,
            ac50: float | None,
            comment: str | None,
            fallback_name: str | None = None,
        ) -> None:
            aid_outcomes.setdefault(aid, set()).add(outcome.strip().lower())
            aid_outcomes_by_cid.setdefault((aid, cid), set()).add(outcome.strip().lower())
            status = _classify_hit_status(outcome)
            if status is None:
                return
            k = (aid, cid, sid, status)
            if k in seen_keys:
                return
            seen_keys.add(k)
            meta = meta_by_aid.get(aid, _SPEC_BY_AID.get(aid, {}))
            item = InterferenceHit(
                assay_aid=aid,
                assay_name=str(meta.get("name") or fallback_name or f"AID {aid}"),
                classification=meta.get("classification", "DIRECT_COUNTER_SCREEN"),
                hit_status=status,
                mechanism=meta.get("mechanism", "optical_autofluorescence"),
                wavelength_nm=meta.get("wavelength_nm"),
                detergent=meta.get("detergent"),
                protocol_snippet=meta.get("protocol_snippet"),
                concentration_um=ac50,
                outcome=outcome,
                ac50_um=ac50,
                matched_cid=cid,
                relationship=rel_map[cid],
                comment=comment,
                url=f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}",
            )
            if status == "ACTIVE_INTERFERENCE":
                active_hits.append(item)
            elif status == "INCONCLUSIVE_INTERFERENCE":
                inconclusive_hits.append(item)
            else:
                clean_inactive.append(item)

        # 1. Check any locally cached concise AID files first
        aid_dir = Path(aid_cache_dir) if aid_cache_dir is not None else _resolve_aid_cache_dir(None)
        cached_aids_checked: set[int] = set()
        for aid in valid_target_aids:
            cache_path = aid_dir / f"aid_{aid}_by_cid.json.gz"
            if cache_path.is_file():
                tbl, err = _load_or_fetch_aid_concise(
                    aid, client=sess, cache_dir=aid_dir, _explicit_cache_dir=True
                )
                if err:
                    failed.append(err)
                    continue
                cached_aids_checked.add(aid)
                for cid in sorted(rel_map.keys()):
                    cids_actually_queried.add(cid)
                    for row in (tbl or {}).get(cid, []):
                        _record_row(
                            aid=aid,
                            cid=cid,
                            sid=str(row.get("sid") or row.get("outcome") or ""),
                            outcome=str(row.get("outcome") or "Unspecified"),
                            ac50=_parse_float(row.get("ac50_um")),
                            comment=row.get("comment"),
                        )

        # 2. Query PubChem per-CID assaysummary/JSON across ALL non-quarantined single-API CIDs
        remaining_aids = valid_target_aid_set - cached_aids_checked
        if remaining_aids and not use_assaysummary_fastpath:
            for aid in sorted(remaining_aids):
                failed.append(
                    FailedQueryRecord(
                        source="pubchem_counter_screens",
                        endpoint=f"AID:{aid}",
                        error="local_aid_cache_missing_and_assaysummary_fastpath_disabled",
                    )
                )
        if remaining_aids and use_assaysummary_fastpath:
            cids_to_query = sorted(rel_map.keys())
            for cid in cids_to_query:
                ckey = f"assaysummary:{cid}"
                asum = local_cache.get_json("pubchem_assaysummary_v3", ckey)
                if asum is not None:
                    cache_ok, _cache_err = _validate_assaysummary_payload(asum)
                    if not cache_ok:
                        asum = None
                if asum is None:
                    res = http_get_json_resilient(
                        sess, f"{PUBCHEM_BASE}/compound/cid/{cid}/assaysummary/JSON", retries=4, timeout=25.0
                    )
                    if res.ok and isinstance(res.data, dict):
                        payload_ok, payload_err = _validate_assaysummary_payload(res.data)
                        if not payload_ok or not res.data:
                            failed.append(
                                FailedQueryRecord(
                                    source="pubchem_assaysummary",
                                    endpoint=f"CID:{cid}",
                                    error=payload_err or "malformed_assaysummary_payload_missing_table",
                                )
                            )
                            continue
                        asum = res.data
                        local_cache.set_json("pubchem_assaysummary_v3", ckey, asum)
                    elif is_pubchem_not_found_fault(res):
                        asum = {}
                        local_cache.set_json("pubchem_assaysummary_v3", ckey, asum)
                    else:
                        # NEVER cache failed responses or unverified HTTP 404s!
                        failed.append(
                            FailedQueryRecord(
                                source="pubchem_assaysummary",
                                endpoint=f"CID:{cid}",
                                error=res.error or "request_failed",
                            )
                        )
                        continue
                    time.sleep(0.22)
                cids_actually_queried.add(cid)
                if not asum or "Table" not in asum:
                    continue
                cols_norm = [str(c).strip().lower() for c in asum["Table"]["Columns"]["Column"]]
                for rw in asum["Table"].get("Row") or []:
                    vals = dict(zip(cols_norm, rw.get("Cell") or [], strict=False))
                    aid = _parse_positive_int_id(vals.get("aid"))
                    if aid is None or aid not in remaining_aids:
                        continue
                    raw_outcome = vals.get("activity outcome")
                    if raw_outcome is None:
                        raw_outcome = vals.get("outcome")
                    _record_row(
                        aid=aid,
                        cid=cid,
                        sid=str(vals.get("sid") or raw_outcome or ""),
                        outcome=str(raw_outcome or "Unspecified"),
                        ac50=_parse_float(vals.get("activity value [um]")),
                        comment=str(vals.get("activity name") or "") or None,
                        fallback_name=str(vals.get("assay name") or "") or None,
                    )

        # Deduplicate tested_clean_inactive to one concise summary per (AID, CID) when that SAME
        # (AID, CID) is not active/inconclusive — never let a different stereoisomer CID suppress exact clean!
        flagged_aid_cids = {(h.assay_aid, h.matched_cid) for h in (active_hits + inconclusive_hits)}
        dedup_clean: list[InterferenceHit] = []
        seen_clean_aid_cid: set[tuple[int, int]] = set()
        for c_hit in clean_inactive:
            key_ac = (c_hit.assay_aid, c_hit.matched_cid)
            if key_ac in flagged_aid_cids:
                continue
            if key_ac not in seen_clean_aid_cid:
                seen_clean_aid_cid.add(key_ac)
                dedup_clean.append(c_hit)

        # Evaluate paired detergent-shift colloidal aggregation (require same-CID comparable sample for confirmed flag!)
        detergent_shift = False
        notes: list[str] = []
        for no_det_aid, with_det_aid, label in _DETERGENT_PAIRS:
            same_cid_shift = False
            for cid in sorted(cids_actually_queried):
                no_det_c = aid_outcomes_by_cid.get((no_det_aid, cid), set())
                with_det_c = aid_outcomes_by_cid.get((with_det_aid, cid), set())
                if "active" in no_det_c and "inactive" in with_det_c and "active" not in with_det_c:
                    same_cid_shift = True
                    break
            if same_cid_shift:
                detergent_shift = True
                notes.append(
                    f"Suggestive detergent-sensitive colloidal aggregation in {label} pair for matched CID "
                    f"(Active in AID {no_det_aid} without detergent; Inactive in AID {with_det_aid} with 0.01% Triton X-100)."
                )
            else:
                no_det = aid_outcomes.get(no_det_aid, set())
                with_det = aid_outcomes.get(with_det_aid, set())
                if "active" in no_det and "inactive" in with_det and "active" not in with_det:
                    notes.append(
                        f"Cross-form detergent difference observed in {label} pair across distinct salt/CID forms "
                        f"(AID {no_det_aid} vs AID {with_det_aid}); not confirmed because tested samples differ."
                    )

        hits = active_hits + inconclusive_hits
        direct_cnt = sum(1 for h in hits if h.classification == "DIRECT_COUNTER_SCREEN")
        func_cnt = sum(1 for h in hits if h.classification == "SUSPECTED_FUNCTIONAL_CROSS_HIT")
        if func_cnt > 0:
            notes.append(
                f"{func_cnt} hit(s) occurred in functional NADH enzymatic assays (e.g., AID 1030 ALDH1A1), "
                "which may reflect either spectral interference or genuine dehydrogenase polypharmacology; not auto-deleted."
            )
        if direct_cnt > 0:
            notes.append(
                f"{direct_cnt} direct counter-screen hit(s) preserved with live-verified spectral/detergent context."
            )
        alpha_hits = [h for h in hits if h.mechanism in ALPHASCREEN_MECHANISMS]
        alpha_clean = [c for c in dedup_clean if c.mechanism in ALPHASCREEN_MECHANISMS]
        if alpha_hits:
            aids_txt = ", ".join(f"AID {a}" for a in sorted({h.assay_aid for h in alpha_hits}))
            notes.append(
                f"AlphaScreen/TruHits/tag-capture interference hit(s) in {aids_txt}; verify AlphaScreen actives with an orthogonal readout (e.g., TR-FRET, SPR, or LC-MS)."
            )
        elif alpha_clean:
            aids_txt = ", ".join(f"AID {a}" for a in sorted({c.assay_aid for c in alpha_clean}))
            notes.append(
                f"Tested clean (Inactive) in AlphaScreen counter-screen(s): {aids_txt}."
            )
        if dedup_clean:
            clean_aids = ", ".join(f"AID {a}" for a in sorted({c.assay_aid for c in dedup_clean})[:6])
            notes.append(
                f"Tested clean (Inactive) in {len({c.assay_aid for c in dedup_clean})} counter-screen channel(s): {clean_aids}."
            )

        sources_searched: list[str] = []
        if meta_by_aid:
            sources_searched.append("pubchem_aid_descriptions")
        if cids_actually_queried and valid_target_aids:
            sources_searched.append("pubchem_bioassay_counter_screens")

        coverage = CoverageManifest(
            sources_searched=sources_searched,
            pubchem_aids_checked=sorted(valid_target_aids) if cids_actually_queried else [],
            related_cids_checked=len(cids_actually_queried),
            quarantined_mixture_cids_excluded=[q.cid for q in identity.quarantined_mixtures],
            failed_queries=failed,
            complete=len(failed) == 0,
        )
        return InterferenceProfile(
            identity_inchikey=identity.parent_inchikey,
            display_name=identity.display_name,
            hits=hits,
            active_interference_hits=active_hits,
            inconclusive_interference_hits=inconclusive_hits,
            tested_clean_inactive=dedup_clean,
            direct_counter_screen_hits=direct_cnt,
            suspected_functional_cross_hits=func_cnt,
            tested_clean_count=len(dedup_clean),
            detergent_shift_aggregator_detected=detergent_shift,
            summary_notes=notes,
            coverage=coverage,
        )
    finally:
        if own_client:
            sess.close()
