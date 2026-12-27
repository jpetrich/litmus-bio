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
import re
import time
from pathlib import Path
from typing import Any

import httpx

from litmus_bio.audit.models import (
    CoverageManifest,
    FailedQueryRecord,
    InterferenceHit,
    InterferenceHitStatus,
    InterferenceProfile,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.identity import ChemicalIdentity, resolve_chemical_identity
from litmus_bio.config import (
    PUBCHEM_AID_CACHE_DIR,
    PUBCHEM_BASE,
    USER_AGENT,
    http_get_json_resilient,
    resolve_alphascreen_aids_path,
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
        return float(val)
    except (TypeError, ValueError):
        return None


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
    local_cache = cache or LitmusCache()
    ck = f"cs_meta_v2:{aid}"
    cached = local_cache.get_json("aid_metadata_v2", ck)
    if cached is not None:
        return cached, None

    spec = _SPEC_BY_AID.get(aid)
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        res = http_get_json_resilient(sess, f"{PUBCHEM_BASE}/assay/aid/{aid}/description/JSON")
        if not res.ok or not res.data:
            return None, FailedQueryRecord(
                source="pubchem_aid_description",
                endpoint=f"AID:{aid}",
                error=res.error or "fetch_failed",
            )
        descr = res.data["PC_AssayContainer"][0]["assay"]["descr"]
        name = str(descr.get("name") or f"AID {aid}")
        desc_lines = list(descr.get("description") or [])
        proto_lines = list(descr.get("protocol") or [])
        desc_text = " ".join(str(x) for x in desc_lines)[:500]
        full_verify_text = (name + " " + " ".join(str(x) for x in desc_lines + proto_lines)).lower()
        snippet = _extract_protocol_readout_snippet(proto_lines, desc_lines)

        if spec:
            tok = str(spec["expected_token"]).lower()
            if tok not in full_verify_text:
                return None, FailedQueryRecord(
                    source="pubchem_aid_description",
                    endpoint=f"AID:{aid}",
                    error=f"verification_token_mismatch: expected '{tok}' in '{name}'",
                )

        # Parse excitation/emission wavelengths dynamically if explicitly stated in protocol
        wavelength = spec.get("wavelength_nm") if spec else None
        if snippet:
            em_m = re.search(r"(\d{3})\s*nm\s*(?:and|[Ee]xcitation\s+and)\s*(\d{3})\s*nm", snippet)
            if em_m and spec and spec["mechanism"] == "optical_autofluorescence":
                label = name.split("in ")[-1].replace(" Spectral Region", "").strip() if "in " in name else ""
                wavelength = f"Ex {em_m.group(1)} / Em {em_m.group(2)} nm" + (f" ({label})" if label else "")

        meta = {
            "aid": aid,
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
    cache_dir: Path = PUBCHEM_AID_CACHE_DIR,
) -> tuple[dict[int, list[dict[str, Any]]] | None, FailedQueryRecord | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"aid_{aid}_by_cid.json.gz"
    if cache_path.exists():
        raw = json.loads(gzip.decompress(cache_path.read_bytes()).decode("utf-8"))
        return {int(k): v for k, v in raw.items()}, None

    res = http_get_json_resilient(
        client, f"{PUBCHEM_BASE}/assay/aid/{aid}/concise/JSON", retries=3, timeout=75.0
    )
    if not res.ok or not res.data or "Table" not in res.data:
        return None, FailedQueryRecord(
            source="pubchem_bioassay_concise",
            endpoint=f"AID:{aid}",
            error=res.error or "empty_table",
        )

    cols = res.data["Table"]["Columns"]["Column"]
    rows = res.data["Table"].get("Row") or []
    by_cid: dict[int, list[dict[str, Any]]] = {}
    for rw in rows:
        rec = dict(zip(cols, rw.get("Cell") or [], strict=False))
        cid_raw = rec.get("CID")
        if not cid_raw:
            continue
        try:
            cid = int(cid_raw)
        except ValueError:
            continue
        ac50 = _parse_float(rec.get("Activity Value [uM]"))
        comment_parts = [
            f"{k}={v}"
            for k, v in rec.items()
            if v and any(t in k.lower() for t in ("comment", "curve", "class", "phenotype", "fluores"))
        ]
        by_cid.setdefault(cid, []).append(
            {
                "sid": str(rec.get("SID") or ""),
                "outcome": str(rec.get("Activity Outcome") or "Unspecified"),
                "ac50_um": ac50,
                "comment": "; ".join(comment_parts) if comment_parts else None,
            }
        )
    cache_path.write_bytes(gzip.compress(json.dumps(by_cid).encode("utf-8")))
    return by_cid, None


def profile_assay_interference(
    compound: str | ChemicalIdentity,
    *,
    aids: list[int] | None = None,
    use_assaysummary_fastpath: bool = True,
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
        target_aids = aids if aids is not None else [int(s["aid"]) for s in COUNTER_SCREEN_SPECS]
        target_aid_set = set(target_aids)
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
        for aid in target_aids:
            meta, err = verify_counter_screen_metadata(aid, client=sess, cache=local_cache)
            if err:
                failed.append(err)
            elif meta:
                meta_by_aid[aid] = meta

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
        cached_aids_checked: set[int] = set()
        for aid in target_aids:
            cache_path = PUBCHEM_AID_CACHE_DIR / f"aid_{aid}_by_cid.json.gz"
            if cache_path.exists():
                tbl, err = _load_or_fetch_aid_concise(aid, client=sess)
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
                            ac50=row.get("ac50_um"),
                            comment=row.get("comment"),
                        )

        # 2. Query PubChem per-CID assaysummary/JSON across ALL non-quarantined single-API CIDs
        remaining_aids = target_aid_set - cached_aids_checked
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
                if asum is None:
                    res = http_get_json_resilient(
                        sess, f"{PUBCHEM_BASE}/compound/cid/{cid}/assaysummary/JSON", retries=4, timeout=25.0
                    )
                    if res.ok and isinstance(res.data, dict):
                        tbl = res.data.get("Table")
                        cols_obj = tbl.get("Columns") if isinstance(tbl, dict) else None
                        cols_list = cols_obj.get("Column") if isinstance(cols_obj, dict) else None
                        rows_list = tbl.get("Row") if isinstance(tbl, dict) else None
                        if not isinstance(cols_list, list) or (rows_list is not None and not isinstance(rows_list, list)):
                            failed.append(
                                FailedQueryRecord(
                                    source="pubchem_assaysummary",
                                    endpoint=f"CID:{cid}",
                                    error="malformed_assaysummary_payload_missing_table",
                                )
                            )
                            continue
                        col_idx_map = {str(c).strip().lower(): i for i, c in enumerate(cols_list)}
                        aid_idx = col_idx_map.get("aid")
                        outcome_idx = col_idx_map.get("activity outcome")
                        if outcome_idx is None:
                            outcome_idx = col_idx_map.get("outcome")
                        if aid_idx is None or outcome_idx is None:
                            failed.append(
                                FailedQueryRecord(
                                    source="pubchem_assaysummary",
                                    endpoint=f"CID:{cid}",
                                    error="malformed_assaysummary_payload_missing_required_columns",
                                )
                            )
                            continue
                        rows_valid = True
                        for rw in rows_list or []:
                            if not isinstance(rw, dict) or not isinstance(rw.get("Cell"), list):
                                rows_valid = False
                                break
                            cells = rw["Cell"]
                            if len(cells) < len(cols_list) or cells[aid_idx] is None or cells[outcome_idx] is None:
                                rows_valid = False
                                break
                        if not rows_valid:
                            # Reject truncated/malformed rows (fail closed, NEVER cache!)
                            failed.append(
                                FailedQueryRecord(
                                    source="pubchem_assaysummary",
                                    endpoint=f"CID:{cid}",
                                    error="malformed_assaysummary_payload_truncated_row",
                                )
                            )
                            continue
                        asum = res.data
                        local_cache.set_json("pubchem_assaysummary_v3", ckey, asum)
                    elif res.status_code == 404:
                        asum = {}
                        local_cache.set_json("pubchem_assaysummary_v3", ckey, asum)
                    else:
                        # NEVER cache failed responses!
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
                    aid_str = str(vals.get("aid") or "")
                    if not aid_str.isdigit():
                        continue
                    aid = int(aid_str)
                    if aid not in remaining_aids:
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
        if cids_actually_queried and target_aids:
            sources_searched.append("pubchem_bioassay_counter_screens")

        coverage = CoverageManifest(
            sources_searched=sources_searched,
            pubchem_aids_checked=sorted(target_aids) if cids_actually_queried else [],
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
