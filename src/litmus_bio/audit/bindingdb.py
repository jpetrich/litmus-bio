"""Privacy-preserving target-centric BindingDB provenance & US Patent SAR client.

Design guarantees:
1. Target-centric retrieval ONLY (`GET .../getLigandsByUniprots?uniprot={UNIPROT}&cutoff=10000000&response=application/json`),
   cached in `LitmusCache` under namespace `bindingdb_uniprot_v3`. Candidate SMILES, InChIKeys, and local
   sample IDs are NEVER transmitted to bindingdb.org — all structure matching runs 100% locally via RDKit!
2. Fail-closed wire handling:
   - Empty HTTP-200 body `""` is BindingDB's valid zero-match response -> `([], None)` (cached).
   - HTML/XML error pages, malformed JSON, unexpected schema, HTTP 4xx/5xx, or timeouts ->
     `([], FailedQueryRecord(...))` and NEVER cached!
3. Strict qualifier & endpoint semantics:
   - Parses whitespace-padded and censored nM values (`" >10000"`, `"<0.5"`, `" 42.0"`) -> µM.
   - Censored weak bounds (`> 10 µM` / `>= 50 µM`) are NEVER classified as `Active`.
   - `Ki` and `Kd` map to `direct_biophysical_binding` (sets `biophysical_binding_confirmed`, NEVER
     `functional_activity_confirmed`), while protocol-free `IC50`/`EC50` rows stay `unspecified`
     modality so cellular readouts are not overclaimed as purified biochemical inhibition.
   - Extracts ONLY explicit US/WO/EP patent identifiers (never infers patents from BindingDB's
     general `10.7270/...` DataCite dataset DOI prefix).
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from rdkit import Chem, rdBase

from litmus_bio.audit.models import AssayEvidenceItem, AssayModality, FailedQueryRecord
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, sanitize_cxsmiles_display_tokens
from litmus_bio.chem.identity import ChemicalIdentity, classify_relationship
from litmus_bio.config import BINDINGDB_BASE, USER_AGENT

_AFFINITY_RE = re.compile(r"^\s*(<=|>=|<|>|=|~)?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*$")
_PATENT_RE = re.compile(
    r"\b((?:US|WO|EP)\s*[0-9]{4,12}(?:\s*[/\-]\s*[0-9]{4,10})?(?:[\s\-/]?[A-Z][0-9]?)?)\b",
    flags=re.IGNORECASE,
)
_MUTANT_TOKEN_RE = re.compile(r"\b([A-Z]\d{2,4}[A-Z])\b")
_UNIPROT_ACC_RE = re.compile(
    r"\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b"
)
_RECOGNIZED_BINDINGDB_ENDPOINTS: frozenset[str] = frozenset({"KI", "KD", "IC50", "EC50", "KON", "KOFF"})

BINDINGDB_CACHE_NAMESPACE = "bindingdb_uniprot_v3"
BINDINGDB_EMPTY_CACHE_TTL_SECONDS: int = 7 * 24 * 3600


def extract_patent_id(*fields: str | None) -> str | None:
    """Extract an explicit US/WO/EP patent identifier (never infers patents from bare `10.7270/` DOIs)."""
    for f in fields:
        if not f:
            continue
        s = str(f).strip()
        if s.lower().startswith("10.7270/") or s.upper().startswith("US_PATENT_BDB:10.7270/"):
            continue
        m = _PATENT_RE.search(s)
        if m:
            norm = re.sub(r"\s+", "", m.group(1).upper())
            return norm
    return None


def parse_bindingdb_affinity(
    raw_value: Any,
    affinity_type: str | None = None,
) -> tuple[str | None, float | None, str]:
    """Parse a BindingDB nanomolar affinity string into `(relation, value_um, outcome)`.

    Never promotes censored weak bounds (`> 10 µM`, `>= 50 µM`), approximate (`~`), or
    uninformative ceilings (`< 100 µM`) to `Active`. Preserves full float64 precision.
    """
    if isinstance(raw_value, bool):
        return None, None, "Unspecified"
    text = str(raw_value or "").strip()
    if not text:
        return None, None, "Unspecified"
    m = _AFFINITY_RE.match(text)
    if not m:
        return None, None, "Unspecified"
    rel = (m.group(1) or "=").strip()
    try:
        nm_val = float(m.group(2))
    except ValueError:
        return None, None, "Unspecified"
    if not math.isfinite(nm_val) or nm_val <= 0.0:
        return rel, None, "Unspecified"

    um_val = nm_val / 1000.0
    if not math.isfinite(um_val) or um_val <= 0.0:
        return rel, None, "Unspecified"
    if rel in (">", ">="):
        if um_val >= 10.0:
            return rel, um_val, "Inactive"
        return rel, um_val, "Inconclusive"
    if rel in ("<", "<="):
        if um_val <= 10.0:
            return rel, um_val, "Active"
        return rel, um_val, "Inconclusive"
    if rel == "~":
        return "~", um_val, "Inconclusive"
    # Exact "=" measurement
    if um_val <= 10.0:
        return "=", um_val, "Active"
    if um_val > 50.0:
        return "=", um_val, "Inactive"
    return "=", um_val, "Inconclusive"


def _normalize_bindingdb_payload_with_diagnostics(
    data: Any,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """Extract and normalize affinity rows from either BindingDB REST JSON envelope.

    Fails closed (`returns (None, skipped)`) whenever the envelope, `bdb.hit`, row container,
    or SMILES field type is malformed, or when a non-empty payload yields zero parseable rows.
    Individual rows with missing/empty or RDKit-unparseable SMILES are quarantined in `skipped`
    rather than discarding thousands of valid rows for a target; ChemAxon `THB:`/`TLB:` visual
    display tokens are stripped strictly without dropping enhanced stereo markers.
    """
    if not isinstance(data, dict):
        return None, []
    raw_affs: Any = None
    expected_hits: int | None = None
    for env_key in (
        "getLindsByUniprotsResponse",
        "getLigandsByUniprotsResponse",
        "getLindsByUniprotResponse",
        "getLigandsByUniprotResponse",
    ):
        if env_key in data and isinstance(data[env_key], dict):
            inner = data[env_key]
            if "bdb.hit" in inner and inner.get("bdb.hit") not in (None, ""):
                raw_hit = inner["bdb.hit"]
                if isinstance(raw_hit, bool):
                    return None, []
                if isinstance(raw_hit, int):
                    expected_hits = raw_hit
                elif isinstance(raw_hit, str) and raw_hit.strip().isascii() and raw_hit.strip().isdigit():
                    expected_hits = int(raw_hit.strip())
                else:
                    return None, []
                if expected_hits < 0:
                    return None, []
            if "affinities" in inner:
                raw_affs = inner["affinities"]
            elif "bdb.affinities" in inner:
                raw_affs = inner["bdb.affinities"]
            elif expected_hits == 0:
                raw_affs = []
            break
    if raw_affs is None:
        return None, []
    if isinstance(raw_affs, dict):
        # Single-item XML->JSON edge case where BindingDB emits a dict instead of 1-element list
        raw_affs = [raw_affs]
    if not isinstance(raw_affs, list):
        return None, []
    if expected_hits is not None and expected_hits != len(raw_affs):
        return None, []

    normalized: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in raw_affs:
        if not isinstance(row, dict):
            return None, []
        smi = ""
        for smi_key in ("smile", "smiles", "bdb.smile"):
            if smi_key in row and row[smi_key] is not None:
                cand_smi = row[smi_key]
                if not isinstance(cand_smi, str):
                    return None, []
                if cand_smi.strip():
                    smi = cand_smi.strip()
                    break
        monomer_id = str(row.get("monomerid") or row.get("bdb.monomerid") or "").strip()
        pmid = str(row.get("pmid") or row.get("bdb.pmid") or "").strip() or None
        doi = str(row.get("doi") or row.get("bdb.doi") or "").strip() or None
        if smi:
            smi = sanitize_cxsmiles_display_tokens(smi)
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smi) if smi else None
        if not smi or mol is None:
            skipped.append(
                {
                    "source": "bindingdb",
                    "monomer_id": monomer_id,
                    "reason": "missing_smiles" if not smi else "unparseable_smiles",
                    "pmid": pmid,
                    "doi": doi,
                }
            )
            continue
        aff_type = str(row.get("affinity_type") or row.get("bdb.affinity_type") or "").strip()
        aff_raw = str(row.get("affinity") or row.get("bdb.affinity") or "").strip()
        query_raw = str(row.get("query") or "").strip()
        target_name = str(
            row.get("target_name") or row.get("bdb.target") or query_raw or ""
        ).strip()
        patent_raw = str(row.get("patent") or row.get("patent_id") or row.get("bdb.patent") or "").strip() or None
        patent_id = extract_patent_id(patent_raw, pmid, doi)
        normalized.append(
            {
                "monomer_id": monomer_id,
                "smiles": smi,
                "affinity_type": aff_type,
                "affinity_raw": aff_raw,
                "query_raw": query_raw or None,
                "target_name": target_name,
                "pmid": pmid,
                "doi": doi,
                "patent_id": patent_id,
            }
        )
    if len(raw_affs) > 0 and len(normalized) == 0:
        return None, skipped
    if expected_hits is not None and expected_hits > 0 and len(normalized) == 0:
        return None, skipped
    return normalized, skipped


def _normalize_bindingdb_payload(data: Any) -> list[dict[str, Any]] | None:
    """Extract and normalize affinity rows from either BindingDB REST JSON envelope."""
    rows, _skipped = _normalize_bindingdb_payload_with_diagnostics(data)
    return rows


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


def _is_valid_cached_bindingdb_row(row: Any) -> bool:
    if not isinstance(row, dict):
        return False
    raw_smi = row.get("smiles")
    if not isinstance(raw_smi, str) or not raw_smi.strip():
        return False
    if Chem.MolFromSmiles(raw_smi.strip()) is None:
        return False
    for key in (
        "monomer_id",
        "affinity_type",
        "affinity_raw",
        "query_raw",
        "target_name",
        "pmid",
        "doi",
        "patent_id",
    ):
        val = row.get(key)
        if val is not None and not isinstance(val, str):
            return False
    return True


def _is_bindingdb_empty_cache_fresh(
    cached: dict[str, Any],
    *,
    ttl_seconds: float,
) -> bool:
    now = datetime.now(UTC)
    for ts_key in ("cached_at_utc", "cached_at"):
        if ts_key in cached:
            ts = _parse_iso_utc(cached.get(ts_key))
            return ts is not None and (now - ts).total_seconds() <= ttl_seconds
    return False


def fetch_bindingdb_ligands_for_uniprot(
    uniprot_id: str,
    *,
    cutoff_nm: int = 10_000_000,
    refresh: bool = False,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    retries: int = 3,
    timeout: float = 90.0,
    skipped_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], FailedQueryRecord | None]:
    """Fetch all BindingDB target-ligand measurements for a UniProt ID (zero candidate data leaves machine)."""
    if not isinstance(uniprot_id, str) or not uniprot_id.strip():
        raise ValueError(f"Invalid UniProt accession for BindingDB lookup: {uniprot_id!r}")
    if isinstance(cutoff_nm, bool) or not isinstance(cutoff_nm, int) or cutoff_nm <= 0:
        raise ValueError(f"Invalid BindingDB cutoff_nm: {cutoff_nm!r}")
    uid = uniprot_id.strip().upper()
    local_cache = cache or LitmusCache()
    ckey = f"bdb:{uid}:{cutoff_nm}"
    if not refresh:
        cached = local_cache.get_json(BINDINGDB_CACHE_NAMESPACE, ckey)
        if isinstance(cached, dict) and isinstance(cached.get("rows"), list):
            cached_rows = cached["rows"]
            has_skipped = "skipped_rows" in cached
            cached_skipped = cached.get("skipped_rows")
            skipped_valid = (not has_skipped) or (
                isinstance(cached_skipped, list)
                and all(isinstance(s, dict) for s in cached_skipped)
                and _is_bindingdb_empty_cache_fresh(
                    cached,
                    ttl_seconds=BINDINGDB_EMPTY_CACHE_TTL_SECONDS,
                )
            )
            if skipped_valid:
                if len(cached_rows) == 0:
                    if _is_bindingdb_empty_cache_fresh(
                        cached,
                        ttl_seconds=BINDINGDB_EMPTY_CACHE_TTL_SECONDS,
                    ):
                        if skipped_out is not None and isinstance(cached_skipped, list):
                            skipped_out.extend(cached_skipped)
                        return [], None
                elif all(_is_valid_cached_bindingdb_row(r) for r in cached_rows):
                    if skipped_out is not None and isinstance(cached_skipped, list):
                        skipped_out.extend(cached_skipped)
                    return list(cached_rows), None

    url = f"{BINDINGDB_BASE}/getLigandsByUniprots"
    params = {"uniprot": uid, "cutoff": str(cutoff_nm), "response": "application/json"}
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    last_err: str | None = None
    try:
        for attempt in range(retries):
            try:
                resp = sess.get(url, params=params, timeout=timeout)
                if resp.status_code == 200:
                    body = resp.text
                    if not body or not body.strip():
                        # Valid zero-match response from BindingDB (bounded TTL)
                        local_cache.set_json(
                            BINDINGDB_CACHE_NAMESPACE,
                            ckey,
                            {"rows": [], "cached_at_utc": datetime.now(UTC).isoformat()},
                        )
                        return [], None
                    stripped = body.lstrip()
                    if stripped.startswith("<"):
                        # HTML/XML error page returned with HTTP 200 -> fail closed, never cache
                        return [], FailedQueryRecord(
                            source="bindingdb",
                            endpoint=f"{uid}:cutoff={cutoff_nm}",
                            error="html_or_xml_error_body_with_http_200",
                        )
                    try:
                        parsed = json.loads(body)
                    except ValueError as exc:
                        return [], FailedQueryRecord(
                            source="bindingdb",
                            endpoint=f"{uid}:cutoff={cutoff_nm}",
                            error=f"malformed_json:{exc}",
                        )
                    rows, skipped_rows = _normalize_bindingdb_payload_with_diagnostics(parsed)
                    if rows is None:
                        return [], FailedQueryRecord(
                            source="bindingdb",
                            endpoint=f"{uid}:cutoff={cutoff_nm}",
                            error="unexpected_bindingdb_schema",
                        )
                    if skipped_out is not None and skipped_rows:
                        skipped_out.extend(skipped_rows)
                    payload_to_cache: dict[str, Any] = {"rows": rows}
                    if skipped_rows:
                        payload_to_cache["skipped_rows"] = skipped_rows
                        payload_to_cache["cached_at_utc"] = datetime.now(UTC).isoformat()
                    elif len(rows) == 0:
                        payload_to_cache["cached_at_utc"] = datetime.now(UTC).isoformat()
                    local_cache.set_json(BINDINGDB_CACHE_NAMESPACE, ckey, payload_to_cache)
                    return rows, None
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {resp.status_code}"
                    time.sleep(1.0 * (2**attempt))
                    continue
                return [], FailedQueryRecord(
                    source="bindingdb",
                    endpoint=f"{uid}:cutoff={cutoff_nm}",
                    error=f"HTTP {resp.status_code}",
                )
            except (httpx.HTTPError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(1.0 * (2**attempt))
        return [], FailedQueryRecord(
            source="bindingdb",
            endpoint=f"{uid}:cutoff={cutoff_nm}",
            error=last_err or "bindingdb_request_failed",
        )
    finally:
        if own_client:
            sess.close()


def index_bindingdb_rows_by_connectivity(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Index BindingDB target rows locally by 14-char parent InChIKey connectivity for fast batch lookup."""
    by_conn: dict[str, list[dict[str, Any]]] = {}
    smi_conn_cache: dict[str, str | None] = {}
    for row in rows:
        smi = str(row.get("smiles") or "").strip()
        if not smi:
            continue
        if smi not in smi_conn_cache:
            try:
                part = classify_mixture_fragments(smi)
                if part.kind == "MULTI_API_MIXTURE":
                    smi_conn_cache[smi] = None
                elif part.kind == "STEREOISOMER_MIXTURE":
                    first_ik = part.api_inchikeys[0] if part.api_inchikeys else ""
                    shared_conn = first_ik.split("-")[0] if first_ik else ""
                    smi_conn_cache[smi] = shared_conn if len(shared_conn) == 14 else None
                elif part.parent_inchikey:
                    parent_conn = part.parent_inchikey.split("-")[0]
                    smi_conn_cache[smi] = parent_conn if len(parent_conn) == 14 else None
                else:
                    smi_conn_cache[smi] = None
            except ValueError:
                smi_conn_cache[smi] = None
        conn = smi_conn_cache[smi]
        if conn:
            by_conn.setdefault(conn, []).append(row)
    return by_conn


def _classify_bindingdb_modality_and_mechanism(
    affinity_type: str,
    target_name: str,
) -> tuple[AssayModality, str, bool, str | None]:
    """Classify BindingDB endpoint without overclaiming protocol-free IC50/EC50 as purified biochemical assays."""
    atype = affinity_type.strip().upper()
    if atype not in _RECOGNIZED_BINDINGDB_ENDPOINTS:
        return "unspecified", "unspecified", False, "unrecognized_or_missing_endpoint"
    if atype in ("KON", "KOFF"):
        return "direct_biophysical_binding", "biophysical_binding", False, "kinetic_rate_not_potency_threshold"

    low_t = target_name.lower()
    mut_m = _MUTANT_TOKEN_RE.search(target_name)
    if mut_m and mut_m.group(1) not in {"H2O2", "IC50", "EC50", "AC50"}:
        mech = f"mutant:{mut_m.group(1)}"
    elif "mutant" in low_t:
        mech = "mutant"
    elif atype == "EC50":
        mech = "agonist"
    elif atype in ("KI", "KD"):
        mech = "biophysical_binding"
    else:
        mech = "inhibition"

    if atype in ("KI", "KD"):
        return "direct_biophysical_binding", mech, True, None
    # BindingDB REST omits assay protocol text: IC50/EC50 may be cellular or multi-readout,
    # so keep modality="unspecified" rather than claiming verified direct biochemical inhibition.
    return "unspecified", mech, True, None


def _has_conflicting_uniprot_token(requested_uniprot: str, *texts: str | None) -> str | None:
    uid = requested_uniprot.strip().upper()
    for text in texts:
        if not text:
            continue
        for m in _UNIPROT_ACC_RE.finditer(str(text).upper()):
            tok = m.group(1)
            if tok != uid:
                return tok
    return None


def match_bindingdb_records_for_identity(
    uniprot_id: str,
    identity: ChemicalIdentity,
    rows_by_conn: dict[str, list[dict[str, Any]]],
) -> list[AssayEvidenceItem]:
    """Match a resolved candidate locally against indexed BindingDB target records (zero network calls)."""
    cand_rows = rows_by_conn.get(identity.inchikey_connectivity, [])
    if not cand_rows:
        return []

    out: list[AssayEvidenceItem] = []
    seen: set[tuple[Any, ...]] = set()
    for row in cand_rows:
        row_smi = str(row.get("smiles") or "").strip()
        try:
            rel, tan, _ = classify_relationship(
                identity.parent_canonical_smiles, identity.parent_inchikey, row_smi
            )
        except ValueError:
            continue
        if rel not in ("EXACT_STEREO", "SINGLE_API_SALT_OR_SOLVATE", "STEREOISOMER_OR_RACEMATE"):
            continue

        atype = str(row.get("affinity_type") or "").strip()
        aff_raw = str(row.get("affinity_raw") or "").strip()
        std_rel, um_val, outcome = parse_bindingdb_affinity(aff_raw, atype)
        query_raw = str(row.get("query_raw") or row.get("query") or "").strip()
        target_name = str(row.get("target_name") or query_raw or "").strip()
        modality, mech, eligible, inelig_reason = _classify_bindingdb_modality_and_mechanism(atype, target_name)

        conflicting_uid = _has_conflicting_uniprot_token(uniprot_id, query_raw, target_name)
        if conflicting_uid:
            eligible = False
            inelig_reason = "high_target_annotation_conflict"

        monomer_id = str(row.get("monomer_id") or "").strip()
        pmid = row.get("pmid") or None
        doi = row.get("doi") or None
        raw_pat = row.get("patent_id")
        if isinstance(raw_pat, str) and raw_pat.upper().startswith("US_PATENT_BDB:10.7270/"):
            raw_pat = None
        patent_id = extract_patent_id(raw_pat, pmid, doi)

        dedup_key = (
            monomer_id,
            query_raw,
            target_name,
            modality,
            mech,
            eligible,
            str(inelig_reason or ""),
            rel,
            atype.upper(),
            str(std_rel or ""),
            aff_raw,
            str(pmid or ""),
            str(doi or ""),
            str(patent_id or ""),
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        ref_tag = patent_id or (f"PMID:{pmid}" if pmid else (f"DOI:{doi}" if doi else f"BDBM{monomer_id}"))
        assay_id = f"BDB:{ref_tag}"
        m_aff = _AFFINITY_RE.match(aff_raw)
        if m_aff and std_rel:
            aff_disp = f"{std_rel}{m_aff.group(2)} nM"
        elif aff_raw:
            aff_disp = f" {aff_raw} nM"
        else:
            aff_disp = ""
        comment_bits = [f"{atype or 'UNKNOWN'}{aff_disp}"]
        if patent_id:
            comment_bits.append(f"Patent={patent_id}")
        if pmid:
            comment_bits.append(f"PMID={pmid}")
        if doi:
            comment_bits.append(f"DOI={doi}")
        if conflicting_uid:
            comment_bits.append(f"TargetMismatch={conflicting_uid}")

        url = (
            f"https://www.bindingdb.org/rwd/bind/chemsearch/marvin/MolStructure.jsp?monomerid={monomer_id}"
            if monomer_id
            else f"https://www.bindingdb.org/rwd/bind/ByUniprot.jsp?uniprot={uniprot_id.upper()}"
        )
        out.append(
            AssayEvidenceItem(
                source="bindingdb",
                assay_id=assay_id,
                assay_name=(f"BindingDB {target_name}" if target_name else f"BindingDB {uniprot_id.upper()}")[:160],
                assay_role="literature",
                assay_modality=modality,
                readout_technology="UNSPECIFIED",
                mechanism_class=mech,
                eligible_for_target_activity=eligible,
                ineligibility_reason=inelig_reason,
                substance_or_activity_id=f"BDBM{monomer_id}" if monomer_id else None,
                relationship=rel,
                tanimoto=tan,
                outcome=outcome,
                endpoint_type=atype.upper() or None,
                standard_relation=std_rel,
                ac50_um=um_val,
                pmid=pmid,
                doi=doi,
                patent_id=patent_id,
                comment="; ".join(comment_bits),
                url=url,
            )
        )
    out.sort(
        key=lambda r: (
            r.assay_id,
            r.endpoint_type or "",
            r.mechanism_class or "",
            r.outcome,
            r.ac50_um if r.ac50_um is not None else -1.0,
            not r.eligible_for_target_activity,
            r.ineligibility_reason or "",
            r.substance_or_activity_id or "",
            r.assay_name or "",
        )
    )
    return out
