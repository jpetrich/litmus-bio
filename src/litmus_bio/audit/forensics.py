"""Opt-in isolated subprocess adapters for statistical and figure forensic screening.

Invokes optional external CLI tools (`rngdetect` and `figure-screen`) in isolated subprocesses
with wall-clock timeout and recursive RSS memory guards on open-access Europe PMC full texts.
Never imports heavy optional dependencies at module import time and fails closed whenever a
binary, open-access full text, or subprocess execution is unavailable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil

from litmus_bio.audit.attribution import validate_europepmc_med_row
from litmus_bio.audit.models import (
    FailedQueryRecord,
    ForensicAnomalyFlag,
    IntegrityStatus,
    PaperIntegrityRecord,
)
from litmus_bio.config import HTTP_HEADERS, HTTP_TIMEOUT_SEC, PROJECT_ROOT, http_get_json_resilient

EUROPEPMC_REST_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
FORENSICS_VENV_DIR = PROJECT_ROOT / ".venv-forensics"

DEFAULT_FORENSICS_TIMEOUT_SEC = 120.0
DEFAULT_FORENSICS_MAX_RSS_MB = 4096.0

RNGDETECT_CAVEAT = (
    "Automated statistical/PRNG anomaly only — not a finding of misconduct. "
    "Benign plotting jitter, simulated benchmark controls, or rounding can trigger matches; "
    "verify against primary raw data and methods."
)
FIGURE_SCREEN_CAVEAT = (
    "Automated image-similarity anomaly only — not a finding of misconduct. "
    "Legitimate shared control panels, reference blots, or multi-panel zoom views can match; "
    "verify against figure captions and original source files."
)

__all__ = [
    "DEFAULT_FORENSICS_MAX_RSS_MB",
    "DEFAULT_FORENSICS_TIMEOUT_SEC",
    "EUROPEPMC_REST_BASE",
    "FIGURE_SCREEN_CAVEAT",
    "FORENSICS_VENV_DIR",
    "RNGDETECT_CAVEAT",
    "ForensicsRunSummary",
    "SubprocessGuardResult",
    "fetch_europepmc_open_access_pdf",
    "fetch_europepmc_open_access_xml",
    "is_forensics_available",
    "resolve_forensics_binaries",
    "run_figure_screen_cli",
    "run_rngdetect_cli",
    "screen_papers_deep_forensics",
]


@dataclass(frozen=True)
class SubprocessGuardResult:
    """Outcome of a guarded isolated subprocess invocation."""

    ok: bool
    returncode: int | None
    stdout: str
    stderr: str
    wall_clock_sec: float
    peak_rss_mb: float
    error: str | None = None


@dataclass
class ForensicsRunSummary:
    """Aggregated outcome of running deep forensic checks across candidate papers."""

    attempted_papers: int = 0
    succeeded_papers: int = 0
    omitted_by_cap: int = 0
    pagination_caps_hit: list[str] | None = None
    failed_queries: list[FailedQueryRecord] | None = None


def _resolve_tool_binary(env_var: str, binary_names: Sequence[str]) -> Path | None:
    env_override = os.environ.get(env_var, "").strip()
    if env_override:
        cand = Path(env_override).expanduser()
        return cand if (cand.is_file() and os.access(cand, os.X_OK)) else None

    for bname in binary_names:
        venv_cand = FORENSICS_VENV_DIR / "bin" / bname
        if venv_cand.is_file() and os.access(venv_cand, os.X_OK):
            return venv_cand
        which_hit = shutil.which(bname)
        if which_hit:
            return Path(which_hit)
    return None


def resolve_forensics_binaries() -> dict[str, Path | None]:
    """Locate optional `rngdetect` and `figure-screen` CLI binaries without importing them."""
    return {
        "rngdetect": _resolve_tool_binary("LITMUS_RNGDETECT_BIN", ("rngdetect",)),
        "figure_screen": _resolve_tool_binary(
            "LITMUS_FIGURE_SCREEN_BIN", ("figure-screen", "figure_screen")
        ),
    }


def is_forensics_available() -> bool:
    """Return True iff both optional forensic CLI binaries are installed and executable."""
    bins = resolve_forensics_binaries()
    return bins["rngdetect"] is not None and bins["figure_screen"] is not None


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    try:
        ps_proc = psutil.Process(proc.pid)
        children = ps_proc.children(recursive=True)
        for child in children:
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        ps_proc.kill()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.communicate(timeout=2.0)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _run_subprocess_with_guards(
    cmd: list[str],
    *,
    timeout_sec: float = DEFAULT_FORENSICS_TIMEOUT_SEC,
    max_rss_mb: float = DEFAULT_FORENSICS_MAX_RSS_MB,
    poll_interval_sec: float = 0.05,
    env: dict[str, str] | None = None,
) -> SubprocessGuardResult:
    """Execute an external CLI binary in an isolated subprocess with timeout and RSS caps."""
    t0 = time.perf_counter()
    run_env = os.environ.copy() if env is None else dict(env)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=run_env,
        )
    except OSError as exc:
        return SubprocessGuardResult(
            ok=False,
            returncode=None,
            stdout="",
            stderr="",
            wall_clock_sec=time.perf_counter() - t0,
            peak_rss_mb=0.0,
            error=f"os_error:{type(exc).__name__}:{exc}",
        )

    peak_rss_mb = 0.0
    deadline = t0 + timeout_sec
    ps_proc: psutil.Process | None = None
    try:
        ps_proc = psutil.Process(proc.pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        ps_proc = None

    while proc.poll() is None:
        now = time.perf_counter()
        if now > deadline:
            _terminate_process_tree(proc)
            return SubprocessGuardResult(
                ok=False,
                returncode=None,
                stdout="",
                stderr="",
                wall_clock_sec=now - t0,
                peak_rss_mb=round(peak_rss_mb, 1),
                error=f"timeout_exceeded:{timeout_sec}s",
            )
        if ps_proc is not None:
            try:
                rss_bytes = ps_proc.memory_info().rss
                for child in ps_proc.children(recursive=True):
                    try:
                        rss_bytes += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                cur_rss_mb = rss_bytes / (1024.0 * 1024.0)
                peak_rss_mb = max(peak_rss_mb, cur_rss_mb)
                if cur_rss_mb > max_rss_mb:
                    _terminate_process_tree(proc)
                    return SubprocessGuardResult(
                        ok=False,
                        returncode=None,
                        stdout="",
                        stderr="",
                        wall_clock_sec=time.perf_counter() - t0,
                        peak_rss_mb=round(peak_rss_mb, 1),
                        error=f"rss_limit_exceeded:{cur_rss_mb:.1f}MB>{max_rss_mb:.1f}MB",
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        time.sleep(poll_interval_sec)

    stdout, stderr = proc.communicate()
    wall_sec = time.perf_counter() - t0
    if proc.returncode != 0:
        err_tail = (stderr or stdout or "").strip()[-240:]
        return SubprocessGuardResult(
            ok=False,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            wall_clock_sec=wall_sec,
            peak_rss_mb=round(peak_rss_mb, 1),
            error=f"exit_code_{proc.returncode}:{err_tail}" if err_tail else f"exit_code_{proc.returncode}",
        )
    return SubprocessGuardResult(
        ok=True,
        returncode=0,
        stdout=stdout,
        stderr=stderr,
        wall_clock_sec=wall_sec,
        peak_rss_mb=round(peak_rss_mb, 1),
        error=None,
    )


def _paper_endpoint_label(paper: PaperIntegrityRecord) -> str:
    if paper.doi:
        return f"DOI:{paper.doi}"
    if paper.pmid:
        return f"PMID:{paper.pmid}"
    if paper.chembl_document_id:
        return f"CHEMBL_DOC:{paper.chembl_document_id}"
    return "unknown_paper"


def _xml_local_name(tag_or_attr: str) -> str:
    if "}" in tag_or_attr:
        return tag_or_attr.split("}", 1)[1].lower()
    if ":" in tag_or_attr:
        return tag_or_attr.split(":", 1)[-1].lower()
    return tag_or_attr.lower()


def _extract_jats_article_meta_ids(xml_body: str) -> tuple[list[str], list[str], list[str]]:
    """Parse JATS XML strictly and extract normalized IDs from primary `<article-meta>`.

    Raises `xml.etree.ElementTree.ParseError` on truncated or malformed XML, and
    `ValueError("non_jats_root")` when the document root is not `<article>`.
    """
    import xml.etree.ElementTree as ET

    from litmus_bio.audit.literature import normalize_doi, normalize_pmid

    root = ET.fromstring(xml_body)
    if _xml_local_name(root.tag) != "article":
        raise ValueError("non_jats_root")

    front_el = next((el for el in root if _xml_local_name(el.tag) == "front"), None)
    if front_el is None:
        return [], [], []
    meta_el = next((el for el in front_el if _xml_local_name(el.tag) == "article-meta"), None)
    if meta_el is None:
        return [], [], []

    dois: list[str] = []
    pmids: list[str] = []
    pmcids: list[str] = []
    for elem in meta_el:
        if _xml_local_name(elem.tag) != "article-id":
            continue
        id_type = ""
        for attr_name, attr_val in elem.attrib.items():
            if _xml_local_name(attr_name) == "pub-id-type":
                id_type = attr_val.strip().lower()
                break
        raw_val = "".join(elem.itertext()).strip()
        if not id_type or not raw_val:
            continue
        if id_type == "doi":
            nd = normalize_doi(raw_val)
            if nd and nd not in dois:
                dois.append(nd)
        elif id_type == "pmid":
            np = normalize_pmid(raw_val)
            if np and np not in pmids:
                pmids.append(np)
        elif id_type in {"pmc", "pmcid"}:
            up = raw_val.upper()
            norm_pmc = up if up.startswith("PMC") else (f"PMC{up}" if up.isdigit() else "")
            if norm_pmc and norm_pmc not in pmcids:
                pmcids.append(norm_pmc)
    return dois, pmids, pmcids


def fetch_europepmc_open_access_xml(
    *,
    doi: str | None = None,
    pmid: str | None = None,
    client: httpx.Client | None = None,
    timeout: float = HTTP_TIMEOUT_SEC,
) -> tuple[str | None, str | None, FailedQueryRecord | None]:
    """Fetch open-access JATS XML from Europe PMC for a DOI or PMID (fail-closed)."""
    from litmus_bio.audit.literature import normalize_doi, normalize_pmid

    endpoint_label = f"DOI:{doi}" if doi else f"PMID:{pmid or 'unknown'}"
    if not doi and not pmid:
        return (
            None,
            None,
            FailedQueryRecord(
                source="europepmc_fulltext",
                endpoint=endpoint_label,
                error="missing_doi_and_pmid",
            ),
        )

    norm_doi = normalize_doi(doi) if doi else None
    norm_pmid = normalize_pmid(pmid) if pmid else None
    if doi and norm_doi is None:
        return (
            None,
            None,
            FailedQueryRecord(
                source="europepmc_fulltext",
                endpoint=endpoint_label,
                error="invalid_doi_format",
            ),
        )
    if pmid and norm_pmid is None and norm_doi is None:
        return (
            None,
            None,
            FailedQueryRecord(
                source="europepmc_fulltext",
                endpoint=endpoint_label,
                error="invalid_pmid_format",
            ),
        )

    endpoint_label = f"DOI:{norm_doi}" if norm_doi else f"PMID:{norm_pmid}"
    query = f'DOI:"{norm_doi}"' if norm_doi else f"EXT_ID:{norm_pmid} AND SRC:MED"
    own_client = client is None
    sess = client or httpx.Client(headers=HTTP_HEADERS, timeout=timeout, follow_redirects=True)
    try:
        meta_res = http_get_json_resilient(
            sess,
            f"{EUROPEPMC_REST_BASE}/search",
            params={"query": query, "format": "json", "resultType": "lite", "pageSize": 5},
            retries=2,
            timeout=timeout,
        )
        if not meta_res.ok or not isinstance(meta_res.data, dict):
            return (
                None,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=endpoint_label,
                    error=meta_res.error or "europepmc_search_failed",
                ),
            )
        res_list = (meta_res.data.get("resultList") or {}).get("result")
        if not isinstance(res_list, list):
            return (
                None,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=endpoint_label,
                    error="unexpected_europepmc_schema",
                ),
            )

        pmcid: str | None = None
        saw_identifier_mismatch = False
        for row in res_list:
            if not isinstance(row, dict):
                continue
            cand_pmcid = str(row.get("pmcid") or "").strip().upper()
            is_oa = str(row.get("isOpenAccess") or "").strip().upper() == "Y"
            if not (cand_pmcid.startswith("PMC") and is_oa):
                continue
            row_doi = normalize_doi(row.get("doi"))
            row_pmid = normalize_pmid(row.get("pmid"))
            if norm_doi is not None:
                if row_doi == norm_doi:
                    pmcid = cand_pmcid
                    break
                if row_doi is None and norm_pmid is not None and row_pmid == norm_pmid:
                    if validate_europepmc_med_row(row, norm_pmid, normalize_pmid) is not None:
                        saw_identifier_mismatch = True
                        continue
                    pmcid = cand_pmcid
                    break
                saw_identifier_mismatch = True
                continue
            if norm_pmid is not None:
                if row_pmid == norm_pmid:
                    if validate_europepmc_med_row(row, norm_pmid, normalize_pmid) is not None:
                        saw_identifier_mismatch = True
                        continue
                    pmcid = cand_pmcid
                    break
                saw_identifier_mismatch = True
                continue

        if not pmcid:
            return (
                None,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=endpoint_label,
                    error=(
                        "europepmc_identifier_mismatch"
                        if saw_identifier_mismatch
                        else "open_access_fulltext_unavailable"
                    ),
                ),
            )

        xml_url = f"{EUROPEPMC_REST_BASE}/{pmcid}/fullTextXML"
        try:
            resp = sess.get(xml_url, timeout=timeout)
        except httpx.HTTPError as exc:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"{type(exc).__name__}:{exc}",
                ),
            )
        if resp.status_code != 200:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"HTTP {resp.status_code}",
                ),
            )
        import xml.etree.ElementTree as ET

        xml_body = resp.text.strip()
        if not xml_body:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error="non_jats_or_html_body",
                ),
            )
        try:
            xml_dois, xml_pmids, xml_pmcids = _extract_jats_article_meta_ids(xml_body)
        except ET.ParseError as exc:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"malformed_jats_xml:{exc}",
                ),
            )
        except ValueError:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error="non_jats_or_html_body",
                ),
            )
        if len(xml_dois) > 1:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"contradictory_fulltext_dois:{','.join(xml_dois)}",
                ),
            )
        if len(xml_pmids) > 1:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"contradictory_fulltext_pmids:{','.join(xml_pmids)}",
                ),
            )
        if len(xml_pmcids) > 1:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"contradictory_fulltext_pmcids:{','.join(xml_pmcids)}",
                ),
            )
        if xml_pmcids and pmcid not in xml_pmcids:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"fulltext_pmcid_mismatch:{','.join(xml_pmcids)}",
                ),
            )
        if norm_doi is not None and xml_dois and norm_doi not in xml_dois:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"fulltext_doi_mismatch:{','.join(xml_dois)}",
                ),
            )
        if norm_pmid is not None and xml_pmids and norm_pmid not in xml_pmids:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error=f"fulltext_pmid_mismatch:{','.join(xml_pmids)}",
                ),
            )
        has_verifying_id = (
            (norm_doi is not None and norm_doi in xml_dois)
            or (norm_pmid is not None and norm_pmid in xml_pmids)
        )
        if not has_verifying_id:
            return (
                pmcid,
                None,
                FailedQueryRecord(
                    source="europepmc_fulltext",
                    endpoint=f"{endpoint_label}:{pmcid}",
                    error="fulltext_missing_verifying_article_id",
                ),
            )
        return pmcid, xml_body, None
    finally:
        if own_client:
            sess.close()


def _parse_forensic_cli_output(
    raw_stdout: str,
    *,
    tool: Literal["rngdetect", "figure_screen"],
    default_caveat: str,
) -> list[ForensicAnomalyFlag] | None:
    """Parse JSON stdout from `rngdetect` or `figure-screen` into `ForensicAnomalyFlag` records.

    Returns `None` when stdout is malformed or does not match an expected JSON dictionary/list,
    ensuring corrupt tool output fails closed rather than reporting zero anomalies.
    """
    stripped = raw_stdout.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
    except ValueError:
        return None

    tool_version: str | None = None
    raw_items: Any = None
    if isinstance(data, dict):
        ver = data.get("tool_version") or data.get("version")
        if ver is not None:
            tool_version = str(ver).strip() or None
        for key in ("anomalies", "findings", "matches", "flags", "results"):
            if key in data:
                raw_items = data[key]
                break
    elif isinstance(data, list):
        raw_items = data

    if not isinstance(raw_items, list):
        return None

    flags: list[ForensicAnomalyFlag] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            return None
        location = str(
            entry.get("location")
            or entry.get("table")
            or entry.get("figure")
            or entry.get("panel")
            or "unspecified_location"
        ).strip()
        summary = str(
            entry.get("signal_summary")
            or entry.get("summary")
            or entry.get("description")
            or entry.get("signal")
            or ""
        ).strip()
        if not summary:
            return None
        raw_score_val = entry.get("raw_score")
        if raw_score_val is None:
            raw_score_val = entry.get("p_value")
        if raw_score_val is None:
            raw_score_val = entry.get("similarity")
        if raw_score_val is None:
            raw_score_val = entry.get("score")
        score_float: float | None = None
        if raw_score_val is not None:
            try:
                score_float = float(raw_score_val)
            except (TypeError, ValueError):
                return None
        entry_ver = str(entry.get("tool_version") or "").strip() or tool_version
        flags.append(
            ForensicAnomalyFlag(
                tool=tool,
                tool_version=entry_ver,
                location=location,
                signal_summary=summary,
                raw_score=score_float,
                caveat=default_caveat,
            )
        )
    return flags


def run_rngdetect_cli(
    target_file: Path,
    *,
    endpoint_label: str,
    binary_path: Path | None = None,
    timeout_sec: float = DEFAULT_FORENSICS_TIMEOUT_SEC,
    max_rss_mb: float = DEFAULT_FORENSICS_MAX_RSS_MB,
) -> tuple[list[ForensicAnomalyFlag], FailedQueryRecord | None]:
    """Run `rngdetect --json <file>` in a guarded subprocess."""
    resolved = binary_path or resolve_forensics_binaries()["rngdetect"]
    if resolved is None:
        return [], FailedQueryRecord(
            source="forensics_rngdetect",
            endpoint=endpoint_label,
            error="optional dependency not installed",
        )
    res = _run_subprocess_with_guards(
        [str(resolved), "--json", str(target_file)],
        timeout_sec=timeout_sec,
        max_rss_mb=max_rss_mb,
    )
    if not res.ok:
        return [], FailedQueryRecord(
            source="forensics_rngdetect",
            endpoint=endpoint_label,
            error=res.error or "rngdetect_failed",
        )
    parsed = _parse_forensic_cli_output(
        res.stdout, tool="rngdetect", default_caveat=RNGDETECT_CAVEAT
    )
    if parsed is None:
        return [], FailedQueryRecord(
            source="forensics_rngdetect",
            endpoint=endpoint_label,
            error="malformed_rngdetect_json_output",
        )
    return parsed, None


def run_figure_screen_cli(
    target_file: Path,
    *,
    endpoint_label: str,
    binary_path: Path | None = None,
    timeout_sec: float = DEFAULT_FORENSICS_TIMEOUT_SEC,
    max_rss_mb: float = DEFAULT_FORENSICS_MAX_RSS_MB,
) -> tuple[list[ForensicAnomalyFlag], FailedQueryRecord | None]:
    """Run `figure-screen --json <file>` in a guarded subprocess."""
    resolved = binary_path or resolve_forensics_binaries()["figure_screen"]
    if resolved is None:
        return [], FailedQueryRecord(
            source="forensics_figure_screen",
            endpoint=endpoint_label,
            error="optional dependency not installed",
        )
    res = _run_subprocess_with_guards(
        [str(resolved), "--json", str(target_file)],
        timeout_sec=timeout_sec,
        max_rss_mb=max_rss_mb,
    )
    if not res.ok:
        return [], FailedQueryRecord(
            source="forensics_figure_screen",
            endpoint=endpoint_label,
            error=res.error or "figure_screen_failed",
        )
    parsed = _parse_forensic_cli_output(
        res.stdout, tool="figure_screen", default_caveat=FIGURE_SCREEN_CAVEAT
    )
    if parsed is None:
        return [], FailedQueryRecord(
            source="forensics_figure_screen",
            endpoint=endpoint_label,
            error="malformed_figure_screen_json_output",
        )
    return parsed, None


def _add_flag_unique(paper: PaperIntegrityRecord, flag: IntegrityStatus) -> None:
    if flag not in paper.flags:
        paper.flags.append(flag)


def fetch_europepmc_open_access_pdf(
    pmcid: str,
    *,
    endpoint_label: str,
    client: httpx.Client | None = None,
    timeout: float = HTTP_TIMEOUT_SEC,
) -> tuple[bytes | None, FailedQueryRecord | None]:
    """Fetch open-access article PDF containing rendered figures from Europe PMC (fail-closed)."""
    pdf_url = f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf"
    own_client = client is None
    sess = client or httpx.Client(headers=HTTP_HEADERS, timeout=timeout, follow_redirects=True)
    try:
        try:
            resp = sess.get(pdf_url, timeout=timeout)
        except httpx.HTTPError:
            return None, FailedQueryRecord(
                source="forensics_figure_screen",
                endpoint=endpoint_label,
                error="figure_images_not_retrieved",
            )
        if resp.status_code != 200 or not resp.content.startswith(b"%PDF-"):
            return None, FailedQueryRecord(
                source="forensics_figure_screen",
                endpoint=endpoint_label,
                error="figure_images_not_retrieved",
            )
        return resp.content, None
    finally:
        if own_client:
            sess.close()


def screen_papers_deep_forensics(
    papers: Sequence[PaperIntegrityRecord],
    *,
    max_forensics_papers: int = 20,
    client: httpx.Client | None = None,
    timeout_sec: float = DEFAULT_FORENSICS_TIMEOUT_SEC,
    max_rss_mb: float = DEFAULT_FORENSICS_MAX_RSS_MB,
) -> ForensicsRunSummary:
    """Run opt-in deep forensic screeners across papers up to `max_forensics_papers` (fail-closed)."""
    if max_forensics_papers < 1:
        raise ValueError("max_forensics_papers must be >= 1.")

    failed_queries: list[FailedQueryRecord] = []
    pagination_caps: list[str] = []

    if not papers:
        return ForensicsRunSummary(
            attempted_papers=0,
            succeeded_papers=0,
            omitted_by_cap=0,
            pagination_caps_hit=pagination_caps,
            failed_queries=failed_queries,
        )

    # Prioritize already-flagged papers first so the cap inspects highest-concern references first.
    ordered_indices = sorted(
        range(len(papers)),
        key=lambda idx: (papers[idx].status == "CLEAN_NO_FLAGS", idx),
    )
    selected_indices = ordered_indices[:max_forensics_papers]
    omitted_indices = ordered_indices[max_forensics_papers:]
    omitted_by_cap = len(omitted_indices)
    if omitted_by_cap > 0:
        pagination_caps.append(
            f"deep_forensics:capped_{max_forensics_papers}_of_{len(papers)}"
        )
        for o_idx in omitted_indices:
            omitted_paper = papers[o_idx]
            _add_flag_unique(omitted_paper, "INCOMPLETE_COVERAGE")
            omitted_paper.notes.append(
                f"Deep forensic check omitted due to max_forensics_papers={max_forensics_papers} cap."
            )

    bins = resolve_forensics_binaries()
    rng_bin = bins["rngdetect"]
    fig_bin = bins["figure_screen"]

    attempted = 0
    succeeded = 0

    for idx in selected_indices:
        paper = papers[idx]
        attempted += 1
        ep_label = _paper_endpoint_label(paper)
        paper_had_failure = False

        if rng_bin is None:
            failed_queries.append(
                FailedQueryRecord(
                    source="forensics_rngdetect",
                    endpoint=ep_label,
                    error="optional dependency not installed",
                )
            )
            paper_had_failure = True
        if fig_bin is None:
            failed_queries.append(
                FailedQueryRecord(
                    source="forensics_figure_screen",
                    endpoint=ep_label,
                    error="optional dependency not installed",
                )
            )
            paper_had_failure = True

        if rng_bin is None and fig_bin is None:
            _add_flag_unique(paper, "INCOMPLETE_COVERAGE")
            continue

        pmcid, xml_body, ft_err = fetch_europepmc_open_access_xml(
            doi=paper.doi, pmid=paper.pmid, client=client
        )
        if ft_err is not None or not xml_body:
            if ft_err is not None:
                failed_queries.append(ft_err)
            _add_flag_unique(paper, "INCOMPLETE_COVERAGE")
            continue

        with tempfile.TemporaryDirectory(prefix="litmus_forensics_") as tmp_dir:
            xml_path = Path(tmp_dir) / f"{pmcid or 'article'}.xml"
            xml_path.write_text(xml_body, encoding="utf-8")

            if rng_bin is not None:
                rng_flags, rng_err = run_rngdetect_cli(
                    xml_path,
                    endpoint_label=ep_label,
                    binary_path=rng_bin,
                    timeout_sec=timeout_sec,
                    max_rss_mb=max_rss_mb,
                )
                if rng_err is not None:
                    failed_queries.append(rng_err)
                    paper_had_failure = True
                elif rng_flags:
                    paper.forensic_anomalies.extend(rng_flags)
                    _add_flag_unique(paper, "FORENSIC_ANOMALY_NEEDS_REVIEW")

            if fig_bin is not None:
                if not pmcid:
                    failed_queries.append(
                        FailedQueryRecord(
                            source="forensics_figure_screen",
                            endpoint=ep_label,
                            error="figure_images_not_retrieved",
                        )
                    )
                    paper_had_failure = True
                else:
                    pdf_bytes, pdf_err = fetch_europepmc_open_access_pdf(
                        pmcid, endpoint_label=ep_label, client=client
                    )
                    if pdf_err is not None or not pdf_bytes:
                        failed_queries.append(
                            pdf_err
                            or FailedQueryRecord(
                                source="forensics_figure_screen",
                                endpoint=ep_label,
                                error="figure_images_not_retrieved",
                            )
                        )
                        paper_had_failure = True
                    else:
                        pdf_path = Path(tmp_dir) / f"{pmcid}.pdf"
                        pdf_path.write_bytes(pdf_bytes)
                        fig_flags, fig_err = run_figure_screen_cli(
                            pdf_path,
                            endpoint_label=ep_label,
                            binary_path=fig_bin,
                            timeout_sec=timeout_sec,
                            max_rss_mb=max_rss_mb,
                        )
                        if fig_err is not None:
                            failed_queries.append(fig_err)
                            paper_had_failure = True
                        elif fig_flags:
                            paper.forensic_anomalies.extend(fig_flags)
                            _add_flag_unique(paper, "FORENSIC_ANOMALY_NEEDS_REVIEW")

        if paper_had_failure:
            _add_flag_unique(paper, "INCOMPLETE_COVERAGE")
        else:
            succeeded += 1

    return ForensicsRunSummary(
        attempted_papers=attempted,
        succeeded_papers=succeeded,
        omitted_by_cap=omitted_by_cap,
        pagination_caps_hit=pagination_caps,
        failed_queries=failed_queries,
    )
