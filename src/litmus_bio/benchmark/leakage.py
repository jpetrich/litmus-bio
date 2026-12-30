"""Pre-cutoff RCSB PDB and sequence-homolog training-leakage auditor (`litmus check-leakage`)."""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import numpy as np
import typer
from pydantic import BaseModel, Field, ValidationError
from rdkit import Chem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.audit.models import CoverageManifest, FailedQueryRecord
from litmus_bio.audit.provenance import (
    _CORRUPTED_PDB_METADATA_ERRORS,
    _parse_iso_date_prefix,
    _parse_rcsb_nonpolymer_entities,
    _parse_smiles_with_inchikey,
)
from litmus_bio.benchmark.baselines import (
    _NONDRUG_CCD_ALL,
    _is_valid_cached_pdb_payload,
    _validate_int_param,
    fetch_pre_cutoff_pdb_ligands,
    morgan_fp,
)
from litmus_bio.benchmark.stats import bootstrap_roc_auc_ci
from litmus_bio.benchmark.validation import resolve_leakage_column_roles
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    standardize_single_api_parent,
)
from litmus_bio.chem.io import (
    SWAP_SMILES_ALIASES,
    is_sdf_path,
    read_tabular_records,
    validate_unique_case_insensitive_keys,
)
from litmus_bio.chem.reconcile import reconcile_reference_structure
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    RCSB_GRAPHQL_URL,
    RCSB_SEARCH_URL,
    UNIPROT_BASE,
    http_post_json_resilient,
    validate_finite_float,
    validate_iso_date,
)
from litmus_bio.providers import get_data_provider

MODEL_CUTOFF_PRESETS: dict[str, str] = {
    "boltz2": BOLTZ2_PDB_CUTOFF_DATE,
    "af3": "2021-09-30",
    "chai1": "2021-09-30",
    "protenix": "2021-09-30",
}

LeakageClass = Literal[
    "EXACT_PRE_CUTOFF_PDB_MATCH",
    "HIGH_SIMILARITY_LEAK",
    "MODERATE_ANALOG",
    "NOVEL_SCAFFOLD",
    "OUT_OF_DOMAIN_SMALL_MOLECULE",
    "UNRESOLVED_INCOMPLETE_COVERAGE",
]

_INCHIKEY_RE = re.compile(r"\A[A-Z]{14}-[A-Z]{10}-[A-Z]\Z")
_MIN_SIMILARITY_HEAVY_ATOMS = 8
_AA_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZJUO]+$")
_LABEL_ALIASES: tuple[str, ...] = ("label", "active", "y", "is_active", "activity", "class", "outcome")

_HOMOLOG_LIGANDS_GQL = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info {
      initial_release_date
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        reference_sequence_identifiers {
          database_name
          database_accession
        }
      }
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


class CompoundLeakageItem(BaseModel):
    row_index: int
    smiles: str
    parent_inchikey: str | None = None
    leakage_class: LeakageClass
    max_tanimoto: float
    nearest_pdb_id: str | None = None
    nearest_comp_id: str | None = None
    nearest_release_date: str | None = None
    nearest_scope: Literal["same_uniprot", "homolog"] | None = None
    nearest_seq_identity: float | None = None
    murcko_scaffold_match: bool = False
    label: int | None = None
    model_score: float | None = None


class LeakageAuditReport(BaseModel):
    uniprot_id: str
    model_preset: str | None = None
    cutoff_date: str
    include_homologs: bool = True
    min_seq_identity: float = 0.70
    n_pre_cutoff_same_target_ligands: int = 0
    n_pre_cutoff_homolog_ligands: int = 0
    counts_by_class: dict[str, int] = Field(default_factory=dict)
    items: list[CompoundLeakageItem] = Field(default_factory=list)
    stratified_roc_auc: dict[str, Any] | None = None
    coverage: CoverageManifest


def _resolve_cutoff_and_preset(
    model_preset: str | None,
    cutoff_date: str | None,
) -> tuple[str | None, str]:
    norm_preset: str | None = None
    if model_preset is not None:
        if not isinstance(model_preset, str):
            valid = ", ".join(sorted(MODEL_CUTOFF_PRESETS))
            raise ValueError(
                f"Invalid model_preset {model_preset!r}; expected one of: {valid}."
            )
        key = model_preset.strip().lower()
        if key not in MODEL_CUTOFF_PRESETS:
            valid = ", ".join(sorted(MODEL_CUTOFF_PRESETS))
            raise ValueError(f"Unknown model_preset {model_preset!r} (expected one of: {valid}).")
        norm_preset = key

    if cutoff_date is not None:
        return norm_preset, validate_iso_date(cutoff_date, field_name="cutoff_date")

    if norm_preset is not None:
        return norm_preset, MODEL_CUTOFF_PRESETS[norm_preset]

    return "boltz2", BOLTZ2_PDB_CUTOFF_DATE


def _ring_murcko_scaffold(mol: Chem.Mol) -> str:
    """Return canonical achiral Bemis-Murcko ring scaffold SMILES (empty string if acyclic)."""
    try:
        return str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or "").strip()
    except (ValueError, RuntimeError):
        return ""


def _is_nontrivial_murcko_scaffold(scaffold_smiles: str) -> bool:
    """Return True only for multi-ring scaffolds (>= 2 rings and >= 10 heavy atoms), excluding bare phenyl/pyridyl."""
    if not scaffold_smiles:
        return False
    scaf_mol = Chem.MolFromSmiles(scaffold_smiles)
    if scaf_mol is None:
        return False
    return scaf_mol.GetRingInfo().NumRings() >= 2 and scaf_mol.GetNumHeavyAtoms() >= 10


def _parse_strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        return None
    iv = int(val)
    return iv if iv >= 0 else None


_UNIPROT_FASTA_HEADER_RE = re.compile(
    r"^>(?:(?:sp|tr)\|([A-Za-z0-9-]+)(?:\|[^\s]*)?|([A-Za-z0-9-]+))(?:\s|$)"
)


def _fetch_uniprot_fasta_sequence(
    uniprot_id: str,
    *,
    client: httpx.Client,
    cache: LitmusCache,
    retries: int = 2,
    base_backoff: float = 0.25,
) -> tuple[str | None, FailedQueryRecord | None]:
    uid = uniprot_id.strip().upper()
    cached = cache.get_json("uniprot_fasta_v2", uid)
    if (
        isinstance(cached, dict)
        and isinstance(cached.get("sequence"), str)
        and bool(cached["sequence"])
        and bool(_AA_SEQ_RE.fullmatch(cached["sequence"]))
        and cached.get("accession") in (None, uid)
    ):
        return str(cached["sequence"]), None

    url = f"{UNIPROT_BASE}/{uid}.fasta"
    last_err = "request_failed"
    for attempt in range(retries):
        try:
            resp = client.get(url, timeout=20.0)
            if resp.status_code == 200:
                text = resp.text.strip()
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                if not lines or not lines[0].startswith(">"):
                    return (
                        None,
                        FailedQueryRecord(
                            source="uniprot_fasta",
                            endpoint=url,
                            error="malformed_fasta_missing_header",
                        ),
                    )
                header_indices = [i for i, ln in enumerate(lines) if ln.startswith(">")]
                if len(header_indices) != 1:
                    return (
                        None,
                        FailedQueryRecord(
                            source="uniprot_fasta",
                            endpoint=url,
                            error=f"malformed_fasta_multiple_records:{len(header_indices)}",
                        ),
                    )
                m_hdr = _UNIPROT_FASTA_HEADER_RE.match(lines[0])
                hdr_acc = (
                    (m_hdr.group(1) or m_hdr.group(2) or "").strip().upper()
                    if m_hdr
                    else ""
                )
                if hdr_acc != uid:
                    return (
                        None,
                        FailedQueryRecord(
                            source="uniprot_fasta",
                            endpoint=url,
                            error=(
                                f"uniprot_fasta_accession_mismatch:"
                                f"expected_{uid}_got_{hdr_acc or 'unknown'}"
                            ),
                        ),
                    )
                seq = "".join(lines[1:]).upper()
                if not seq or not _AA_SEQ_RE.fullmatch(seq):
                    return (
                        None,
                        FailedQueryRecord(
                            source="uniprot_fasta",
                            endpoint=url,
                            error="malformed_or_empty_protein_sequence",
                        ),
                    )
                cache.set_json("uniprot_fasta_v2", uid, {"accession": uid, "sequence": seq})
                return seq, None
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                if attempt + 1 < retries:
                    time.sleep(base_backoff * (2**attempt))
                continue
            return (
                None,
                FailedQueryRecord(
                    source="uniprot_fasta",
                    endpoint=url,
                    error=f"HTTP {resp.status_code}",
                ),
            )
        except httpx.HTTPError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < retries:
                time.sleep(base_backoff * (2**attempt))

    return None, FailedQueryRecord(source="uniprot_fasta", endpoint=url, error=last_err)


def _parse_search_seq_identity(raw: Any) -> tuple[float | None, bool]:
    """Parse an RCSB search sequence_identity value into `[0.0, 1.0]`."""
    if raw is None:
        return None, True
    if isinstance(raw, (bool, np.bool_, np.ndarray)):
        return None, False
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        return None, False
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        return None, False
    if val > 1.0:
        val = val / 100.0
    return val, True


def _parse_unit_seq_identity(raw: Any) -> tuple[float | None, bool]:
    """Validate an already-normalized `[0.0, 1.0]` sequence identity (or `None`)."""
    if raw is None:
        return None, True
    if isinstance(raw, (bool, np.bool_, np.ndarray)):
        return None, False
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        return None, False
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None, False
    return val, True


def _extract_hit_seq_identity(hit: Mapping[str, Any]) -> tuple[float | None, str | None]:
    best_id, direct_ok = _parse_search_seq_identity(hit.get("sequence_identity"))
    if not direct_ok:
        return None, "malformed_search_hit_sequence_identity"

    services = hit.get("services")
    if services is not None and not isinstance(services, list):
        return None, "malformed_search_hit_sequence_identity"
    if isinstance(services, list):
        for svc in services:
            if not isinstance(svc, Mapping):
                return None, "malformed_search_hit_sequence_identity"
            nodes = svc.get("nodes")
            if nodes is not None and not isinstance(nodes, list):
                return None, "malformed_search_hit_sequence_identity"
            for node in nodes or []:
                if not isinstance(node, Mapping):
                    return None, "malformed_search_hit_sequence_identity"
                contexts = node.get("match_context")
                if contexts is not None and not isinstance(contexts, list):
                    return None, "malformed_search_hit_sequence_identity"
                for ctx in contexts or []:
                    if not isinstance(ctx, Mapping):
                        return None, "malformed_search_hit_sequence_identity"
                    sval, ctx_ok = _parse_search_seq_identity(ctx.get("sequence_identity"))
                    if not ctx_ok:
                        return None, "malformed_search_hit_sequence_identity"
                    if sval is not None and (best_id is None or sval > best_id):
                        best_id = sval

    return (round(best_id, 4) if best_id is not None else None), None


def _is_valid_cached_homolog_payload(cached: Any, *, cutoff_date: str) -> bool:
    """Validate `leakage_homolog_pdb_v4` payload schema and per-row invariants on cache read."""
    if not isinstance(cached, dict):
        return False
    pre_ligs = cached.get("pre_cutoff_ligands")
    exact_ligs = cached.get("pre_cutoff_exact_ligands")
    if not isinstance(pre_ligs, list) or not all(isinstance(x, dict) for x in pre_ligs):
        return False
    if not isinstance(exact_ligs, list) or not all(isinstance(x, dict) for x in exact_ligs):
        return False
    if "unresolved_pre_cutoff_ligands" in cached:
        unres = cached.get("unresolved_pre_cutoff_ligands")
        if not isinstance(unres, list) or len(unres) != 0:
            return False
    if (
        _parse_strict_nonneg_int(cached.get("candidate_entries")) is None
        or _parse_strict_nonneg_int(cached.get("attempted_entries")) is None
        or _parse_strict_nonneg_int(cached.get("succeeded_entries")) is None
    ):
        return False

    for row in pre_ligs:
        pid = row.get("pdb_id")
        cid = row.get("comp_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        rel = _parse_iso_date_prefix(row.get("release_date"))
        _, sid_ok = _parse_unit_seq_identity(row.get("seq_identity"))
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
            or rel is None
            or rel >= cutoff_date
            or not sid_ok
        ):
            return False
        mol, derived_ik = _parse_smiles_with_inchikey(smi.strip())
        if mol is None or (not has_valid_ik and derived_ik is None):
            return False
        if has_valid_ik and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    for row in exact_ligs:
        pid = row.get("pdb_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        rel = _parse_iso_date_prefix(row.get("release_date"))
        _, sid_ok = _parse_unit_seq_identity(row.get("seq_identity"))
        has_valid_ik = False
        if ik is not None:
            if not isinstance(ik, str):
                return False
            ik_s = ik.strip().upper()
            if ik_s:
                if not _INCHIKEY_RE.fullmatch(ik_s):
                    return False
                has_valid_ik = True
        has_smi = False
        if smi is not None:
            if not isinstance(smi, str):
                return False
            smi_s = smi.strip()
            if smi_s:
                mol, derived_ik = _parse_smiles_with_inchikey(smi_s)
                if mol is None or (not has_valid_ik and derived_ik is None):
                    return False
                has_smi = True
        if (
            not isinstance(pid, str)
            or not pid.strip()
            or not (has_smi or has_valid_ik)
            or rel is None
            or rel >= cutoff_date
            or not sid_ok
        ):
            return False
        if has_valid_ik and has_smi and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    return True


def _fetch_same_target_pre_cutoff(
    uid: str,
    *,
    cutoff_date: str,
    client: httpx.Client | None,
    cache: LitmusCache,
    allow_network: bool = True,
    provider_name: str = "public_http",
    same_target_fetcher: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch same-UniProt pre-cutoff PDB ligands, using supplied `client` or injectable fetcher."""
    if same_target_fetcher is not None:
        return same_target_fetcher(uid, cutoff_date=cutoff_date, cache=cache)

    cache_key = f"pdb_pre_cutoff_v5:{uid}:{cutoff_date}"
    if not allow_network and client is None:
        cached = cache.get_json("benchmark_pdb_v5", cache_key)
        if _is_valid_cached_pdb_payload(cached, cutoff_date=cutoff_date):
            return cached
        err = FailedQueryRecord(
            source=provider_name,
            endpoint=f"rcsb_pdb:{uid}",
            error="network_disabled_by_data_provider_cache_miss",
        )
        return {
            "uniprot_id": uid,
            "cutoff_date": cutoff_date,
            "total_pdb_entries": 0,
            "pre_cutoff_ligands": [],
            "pre_cutoff_exact_ligands": [],
            "post_cutoff_ligands": [],
            "unresolved_pre_cutoff_ligands": [],
            "errors": [err.model_dump()],
        }

    if client is None:
        return fetch_pre_cutoff_pdb_ligands(uid, cutoff_date=cutoff_date, cache=cache)
    return fetch_pre_cutoff_pdb_ligands(uid, cutoff_date=cutoff_date, cache=cache, client=client)


def _empty_homolog_result(failed_recs: list[FailedQueryRecord]) -> dict[str, Any]:
    return {
        "pre_cutoff_ligands": [], "pre_cutoff_exact_ligands": [],
        "unresolved_pre_cutoff_ligands": [], "candidate_entries": 0,
        "attempted_entries": 0, "succeeded_entries": 0,
        "omitted_by_cap": 0, "pagination_caps_hit": [], "failed": failed_recs,
    }


def _paginate_rcsb_sequence_homologs(
    uid: str, seq: str, *, cutoff_date: str, min_seq_identity: float,
    excl_set: set[str], client: httpx.Client,
) -> tuple[list[str], dict[str, float | None], list[FailedQueryRecord], bool]:
    best_identity_by_pdb: dict[str, float | None] = {}
    pdb_order: list[str] = []
    seen_identifiers: set[str] = set()
    failed: list[FailedQueryRecord] = []
    start, page_size, max_search_pages = 0, 100, 25
    total_count: int | None = None
    for page_idx in range(max_search_pages):
        query_body = {
            "query": {
                "type": "group", "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "sequence", "parameters": {"evalue_cutoff": 1e-5, "identity_cutoff": min_seq_identity, "sequence_type": "protein", "value": seq}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": cutoff_date}},
                ],
            },
            "return_type": "polymer_entity",
            "request_options": {"paginate": {"start": start, "rows": page_size}, "results_verbosity": "verbose"},
        }
        sr = http_post_json_resilient(client, RCSB_SEARCH_URL, query_body, retries=2, base_backoff=0.25)
        if not sr.ok:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=sr.error or "request_failed"))
            return [], {}, failed, True
        if sr.status_code == 204:
            if start > 0 or (total_count is not None and total_count > 0):
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"premature_empty_204_page:{start}_of_{total_count}"))
            elif total_count is None:
                total_count = 0
            break
        data = sr.data
        if not isinstance(data, dict) or not isinstance(data.get("result_set"), list):
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error="unexpected_rcsb_sequence_search_schema"))
            return [], {}, failed, True
        cur_tc = _parse_strict_nonneg_int(data.get("total_count"))
        if cur_tc is None:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"invalid_or_missing_total_count:{data.get('total_count')!r}"))
            return [], {}, failed, True
        if total_count is None:
            total_count = cur_tc
        elif cur_tc != total_count:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"total_count_drift:{total_count}_to_{cur_tc}"))
            break
        result_set = data["result_set"]
        if total_count == 0 and result_set:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"inconsistent_total_count_zero_with_hits:{len(result_set)}"))
            return [], {}, failed, True
        if not result_set:
            if total_count > start:
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"premature_page_end:{start}_of_{total_count}"))
            break
        if start + len(result_set) > total_count:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"duplicate_or_oversized_search_result_set:{start + len(result_set)}_of_{total_count}"))
            return [], {}, failed, True
        page_new = 0
        for hit in result_set:
            if not isinstance(hit, Mapping):
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error="malformed_search_hit_non_mapping"))
                return [], {}, failed, True
            raw_val = hit.get("identifier")
            if not isinstance(raw_val, str) or not raw_val.strip():
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error="malformed_search_hit_missing_identifier"))
                return [], {}, failed, True
            raw_ident = raw_val.strip().upper()
            if raw_ident in seen_identifiers:
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"duplicate_or_oversized_search_result_set:duplicate_{raw_ident}"))
                return [], {}, failed, True
            seen_identifiers.add(raw_ident)
            page_new += 1
            pdb_id = raw_ident.split("_")[0].strip().upper()
            if not pdb_id:
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error="malformed_search_hit_missing_identifier"))
                return [], {}, failed, True
            seq_id, seq_err = _extract_hit_seq_identity(hit)
            if seq_err is not None:
                failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=seq_err))
                return [], {}, failed, True
            if pdb_id in excl_set or (seq_id is not None and seq_id < min_seq_identity):
                continue
            if pdb_id not in best_identity_by_pdb:
                pdb_order.append(pdb_id)
                best_identity_by_pdb[pdb_id] = seq_id
            elif seq_id is not None and (best_identity_by_pdb[pdb_id] is None or seq_id > (best_identity_by_pdb[pdb_id] or 0.0)):
                best_identity_by_pdb[pdb_id] = seq_id
        if page_new == 0:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"non_progressing_repeated_page:{len(seen_identifiers)}_of_{total_count}"))
            break
        start += len(result_set)
        if start >= total_count:
            break
        if page_idx == max_search_pages - 1 and start < total_count:
            failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"sequence_search_page_cap_hit:{start}_of_{total_count}"))
    if not failed and total_count is not None and len(seen_identifiers) != total_count:
        failed.append(FailedQueryRecord(source="rcsb_sequence_search", endpoint=f"{uid}:start={start}", error=f"incomplete_unique_hits:{len(seen_identifiers)}_of_{total_count}"))
    ordered = sorted(pdb_order, key=lambda pid: (-(best_identity_by_pdb[pid] if best_identity_by_pdb[pid] is not None else -1.0), pid))
    return ordered, best_identity_by_pdb, failed, False


def _index_homolog_nonpolymer_ligands(
    entry: Mapping[str, Any], *, pdb_id: str, uid: str, rel_date: str, seq_id: float | None,
    pre_cutoff_ligands: list[dict[str, Any]], pre_cutoff_exact_ligands: list[dict[str, Any]],
    unresolved_pre_cutoff_ligands: list[dict[str, Any]], seen_lig_key: set[tuple[str, str]],
    seen_exact_key: set[tuple[str, str, str, str]], seen_unres_key: set[tuple[str, str, str, str]],
    failed: list[FailedQueryRecord],
) -> bool:
    entry_ligs, entry_nondrugs, ent_failed, entry_ok, _ = _parse_rcsb_nonpolymer_entities(
        entry.get("nonpolymer_entities"), pdb_id=pdb_id, uid=uid, source="rcsb_homolog_graphql",
        rel_date=rel_date, common_nondrug_ccds=_NONDRUG_CCD_ALL, strict_missing_smiles_as_failed=True,
    )
    failed.extend(ent_failed)
    for item in entry_nondrugs:
        comp_id = str(item.get("ccd_id") or "").strip().upper()
        rec = reconcile_reference_structure(item.get("inchikey"), item.get("smiles"), require_raw_match=False)
        disag = item.get("disagreement_reason") or rec.disagreement_reason
        if disag is not None:
            ukey = (pdb_id, comp_id, rec.deposited_inchikey or "", rec.derived_raw_inchikey or "")
            if ukey not in seen_unres_key:
                seen_unres_key.add(ukey)
                unresolved_pre_cutoff_ligands.append({"pdb_id": pdb_id, "comp_id": comp_id, "inchikey": rec.deposited_inchikey, "derived_inchikey": rec.derived_raw_inchikey, "release_date": rel_date, "seq_identity": seq_id, "reason": str(disag), "disagreement_reason": str(disag)})
            continue
        if rec.canonical_smiles is not None or rec.deposited_inchikey is not None:
            ekey = (pdb_id, comp_id, rec.canonical_smiles or "", rec.deposited_inchikey or "")
            if ekey not in seen_exact_key:
                seen_exact_key.add(ekey)
                pre_cutoff_exact_ligands.append({"pdb_id": pdb_id, "comp_id": comp_id, "smiles": rec.canonical_smiles, "inchikey": rec.deposited_inchikey, "release_date": rel_date, "seq_identity": seq_id, "heavy_atoms": rec.heavy_atoms, "is_common_nondrug": True})
    for item in entry_ligs:
        comp_id = str(item.get("ccd_id") or "").strip().upper()
        rec = reconcile_reference_structure(item.get("inchikey"), item.get("smiles"), require_raw_match=False)
        disag = item.get("disagreement_reason") or rec.disagreement_reason
        unres_reason = item.get("unresolved_reason") or disag
        valid_ik, canon_smi, n_ha = rec.deposited_inchikey, rec.canonical_smiles, rec.heavy_atoms
        if unres_reason is not None:
            ukey = (pdb_id, comp_id, valid_ik or "", canon_smi or "")
            if ukey not in seen_unres_key:
                seen_unres_key.add(ukey)
                u_item: dict[str, Any] = {"pdb_id": pdb_id, "comp_id": comp_id, "inchikey": valid_ik, "release_date": rel_date, "seq_identity": seq_id, "reason": str(unres_reason)}
                if disag is not None:
                    u_item["derived_inchikey"] = rec.derived_raw_inchikey
                    u_item["disagreement_reason"] = str(disag)
                unresolved_pre_cutoff_ligands.append(u_item)
        if disag is None and (canon_smi is not None or valid_ik is not None):
            ekey = (pdb_id, comp_id, canon_smi or "", valid_ik or "")
            if ekey not in seen_exact_key:
                seen_exact_key.add(ekey)
                pre_cutoff_exact_ligands.append({"pdb_id": pdb_id, "comp_id": comp_id, "smiles": canon_smi, "inchikey": valid_ik, "release_date": rel_date, "seq_identity": seq_id, "heavy_atoms": n_ha, "is_common_nondrug": False})
        if unres_reason is None and comp_id and canon_smi is not None and n_ha is not None and n_ha >= _MIN_SIMILARITY_HEAVY_ATOMS:
            lkey = (pdb_id, comp_id)
            if lkey not in seen_lig_key:
                seen_lig_key.add(lkey)
                row_out: dict[str, Any] = {"pdb_id": pdb_id, "comp_id": comp_id, "smiles": canon_smi, "release_date": rel_date, "seq_identity": seq_id}
                if valid_ik is not None:
                    row_out["inchikey"] = valid_ik
                pre_cutoff_ligands.append(row_out)
    return entry_ok


def _entry_maps_to_uniprot(raw_polymers: list[Any], uid: str) -> tuple[bool, bool]:
    """Return ``(polymers_ok, matches_uid)`` for RCSB GraphQL ``polymer_entities``."""
    for pe in raw_polymers:
        if not isinstance(pe, Mapping):
            return False, False
        cids = pe.get("rcsb_polymer_entity_container_identifiers")
        if not isinstance(cids, Mapping):
            return False, False
        refs = cids.get("reference_sequence_identifiers")
        if refs is None:
            continue
        if not isinstance(refs, list):
            return False, False
        for ref in refs:
            if not isinstance(ref, Mapping):
                return False, False
            db, acc = ref.get("database_name"), ref.get("database_accession")
            if (db is not None and not isinstance(db, str)) or (acc is not None and not isinstance(acc, str)):
                return False, False
            if db and db.strip().lower() == "uniprot" and acc and acc.strip().upper() == uid:
                return True, True
    return True, False


def _fetch_and_parse_homolog_graphql_entries(
    uid: str, selected_pdbs: Sequence[str], *, cutoff_date: str,
    best_identity_by_pdb: Mapping[str, float | None], client: httpx.Client,
    failed: list[FailedQueryRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int, bool]:
    pre_ligs: list[dict[str, Any]] = []
    exact_ligs: list[dict[str, Any]] = []
    unres_ligs: list[dict[str, Any]] = []
    seen_lig: set[tuple[str, str]] = set()
    seen_exact: set[tuple[str, str, str, str]] = set()
    seen_unres: set[tuple[str, str, str, str]] = set()
    succeeded = 0
    saw_omitted_polymers = False
    for i in range(0, len(selected_pdbs), 40):
        chunk = list(selected_pdbs[i : i + 40])
        chunk_set = {cid.upper() for cid in chunk}
        gr = http_post_json_resilient(client, RCSB_GRAPHQL_URL, {"query": _HOMOLOG_LIGANDS_GQL, "variables": {"ids": chunk}}, retries=2, base_backoff=0.25)
        if not gr.ok or not isinstance(gr.data, dict):
            failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error=gr.error or "request_failed"))
            continue
        raw_errs = gr.data.get("errors")
        if raw_errs:
            err_msg = ("; ".join(str(e.get("message") if isinstance(e, dict) and e.get("message") else e) for e in raw_errs) if isinstance(raw_errs, list) else str(raw_errs))[:300]
            failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error=f"graphql_error: {err_msg}"))
            continue
        gdata = gr.data.get("data")
        if not isinstance(gdata, dict) or not isinstance(gdata.get("entries"), list):
            failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error="unexpected_graphql_schema:missing_entries"))
            continue
        entries = gdata["entries"]
        id_counts: dict[str, int] = {}
        for raw_entry in entries:
            if isinstance(raw_entry, Mapping) and isinstance(raw_entry.get("rcsb_id"), str) and raw_entry["rcsb_id"].strip():
                npid = raw_entry["rcsb_id"].strip().upper()
                id_counts[npid] = id_counts.get(npid, 0) + 1
        dup_ids = {pid for pid, cnt in id_counts.items() if cnt > 1 and pid in chunk_set}
        reported_dup: set[str] = set()
        returned_ids: set[str] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error="malformed_graphql_entry_non_dict"))
                continue
            pdb_id = entry["rcsb_id"].strip().upper() if isinstance(entry.get("rcsb_id"), str) else ""
            if not pdb_id:
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error="malformed_graphql_entry_missing_rcsb_id"))
                continue
            if pdb_id not in chunk_set:
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error="unsolicited_graphql_entry"))
                continue
            if pdb_id in dup_ids or pdb_id in returned_ids:
                if pdb_id not in reported_dup:
                    failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error="duplicate_graphql_entry"))
                    reported_dup.add(pdb_id)
                    returned_ids.add(pdb_id)
                continue
            if "nonpolymer_entities" not in entry:
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error="missing_requested_field:nonpolymer_entities"))
                continue
            returned_ids.add(pdb_id)
            if "polymer_entities" not in entry:
                saw_omitted_polymers = True
                raw_polymers: list[Any] = []
            else:
                raw_polymers = entry.get("polymer_entities")
                if not isinstance(raw_polymers, list) or not raw_polymers:
                    failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error="empty_polymer_entities" if isinstance(raw_polymers, list) else "malformed_polymer_entities_not_list"))
                    continue
            polymers_ok, same_uid = _entry_maps_to_uniprot(raw_polymers, uid)
            if not polymers_ok:
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error="malformed_polymer_entity"))
                continue
            if same_uid:
                succeeded += 1
                continue
            acc_info = entry.get("rcsb_accession_info")
            raw_rel = acc_info.get("initial_release_date") if isinstance(acc_info, Mapping) else None
            rel_date = _parse_iso_date_prefix(raw_rel)
            if rel_date is None:
                failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{pdb_id}", error=f"missing_or_invalid_release_date:{raw_rel!r}"))
                continue
            if rel_date >= cutoff_date:
                succeeded += 1
                continue
            if _index_homolog_nonpolymer_ligands(
                entry, pdb_id=pdb_id, uid=uid, rel_date=rel_date, seq_id=best_identity_by_pdb.get(pdb_id),
                pre_cutoff_ligands=pre_ligs, pre_cutoff_exact_ligands=exact_ligs,
                unresolved_pre_cutoff_ligands=unres_ligs, seen_lig_key=seen_lig,
                seen_exact_key=seen_exact, seen_unres_key=seen_unres, failed=failed,
            ):
                succeeded += 1
        missing_ids = sorted(chunk_set - returned_ids)
        if missing_ids:
            failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{i}", error=f"missing_graphql_entries:{len(missing_ids)}:{missing_ids[:5]}"))
    return pre_ligs, exact_ligs, unres_ligs, succeeded, saw_omitted_polymers


def _fetch_homolog_pre_cutoff_pdb_ligands(
    uid: str, *, cutoff_date: str, min_seq_identity: float, max_homolog_entries: int,
    exclude_pdb_ids: set[str], client: httpx.Client | None, cache: LitmusCache,
    allow_network: bool = True, provider_name: str = "public_http",
) -> dict[str, Any]:
    """Discover pre-cutoff sequence-homolog PDB ligands via UniProt FASTA + RCSB Search/GraphQL."""
    uid = str(uid or "").strip().upper()
    excl_sorted = sorted({str(p).strip().upper() for p in exclude_pdb_ids if str(p).strip()})
    excl_set = set(excl_sorted)
    excl_tag = hashlib.sha256(",".join(excl_sorted).encode("utf-8")).hexdigest()[:12] if excl_sorted else "none"
    norm_min_id = 0.0 if float(min_seq_identity) == 0.0 else float(min_seq_identity)
    cache_key = f"{uid}:{cutoff_date}:{norm_min_id!r}:{max_homolog_entries}:{excl_tag}"
    cached = cache.get_json("leakage_homolog_pdb_v4", cache_key)
    if _is_valid_cached_homolog_payload(cached, cutoff_date=cutoff_date):
        return {
            "pre_cutoff_ligands": [r for r in cached["pre_cutoff_ligands"] if str(r.get("pdb_id") or "").upper() not in excl_set],
            "pre_cutoff_exact_ligands": [r for r in cached["pre_cutoff_exact_ligands"] if str(r.get("pdb_id") or "").upper() not in excl_set],
            "unresolved_pre_cutoff_ligands": [r for r in (cached.get("unresolved_pre_cutoff_ligands") or []) if str(r.get("pdb_id") or "").upper() not in excl_set],
            "candidate_entries": int(cached["candidate_entries"]), "attempted_entries": int(cached["attempted_entries"]),
            "succeeded_entries": int(cached["succeeded_entries"]), "omitted_by_cap": 0, "pagination_caps_hit": [], "failed": [],
        }
    if not allow_network or client is None:
        return _empty_homolog_result([FailedQueryRecord(source=provider_name, endpoint=f"rcsb_sequence_homologs:{uid}", error="network_disabled_by_data_provider_cache_miss")])
    seq, seq_err = _fetch_uniprot_fasta_sequence(uid, client=client, cache=cache)
    if seq_err is not None or not seq:
        return _empty_homolog_result([seq_err] if seq_err is not None else [])
    ordered_homolog_pdbs, best_identity_by_pdb, failed, fatal = _paginate_rcsb_sequence_homologs(
        uid, seq, cutoff_date=cutoff_date, min_seq_identity=min_seq_identity, excl_set=excl_set, client=client,
    )
    if fatal:
        return _empty_homolog_result(failed)
    candidate_entries = len(ordered_homolog_pdbs)
    omitted_by_cap = max(0, candidate_entries - max_homolog_entries)
    pagination_caps_hit = [f"homolog_pdb_entries:{max_homolog_entries}_of_{candidate_entries}"] if omitted_by_cap > 0 else []
    selected_pdbs = ordered_homolog_pdbs[:max_homolog_entries]
    if not selected_pdbs:
        if not failed and omitted_by_cap == 0:
            cache.set_json("leakage_homolog_pdb_v4", cache_key, {"pre_cutoff_ligands": [], "pre_cutoff_exact_ligands": [], "unresolved_pre_cutoff_ligands": [], "candidate_entries": 0, "attempted_entries": 0, "succeeded_entries": 0})
        return {"pre_cutoff_ligands": [], "pre_cutoff_exact_ligands": [], "unresolved_pre_cutoff_ligands": [], "candidate_entries": candidate_entries, "attempted_entries": 0, "succeeded_entries": 0, "omitted_by_cap": omitted_by_cap, "pagination_caps_hit": pagination_caps_hit, "failed": failed}
    pre_ligs, exact_ligs, unres_ligs, succeeded_entries, saw_omitted_polymers = _fetch_and_parse_homolog_graphql_entries(
        uid, selected_pdbs, cutoff_date=cutoff_date, best_identity_by_pdb=best_identity_by_pdb, client=client, failed=failed,
    )
    if not failed and not unres_ligs and omitted_by_cap == 0 and not saw_omitted_polymers:
        cache.set_json("leakage_homolog_pdb_v4", cache_key, {"pre_cutoff_ligands": pre_ligs, "pre_cutoff_exact_ligands": exact_ligs, "unresolved_pre_cutoff_ligands": unres_ligs, "candidate_entries": candidate_entries, "attempted_entries": len(selected_pdbs), "succeeded_entries": succeeded_entries})
    return {
        "pre_cutoff_ligands": pre_ligs, "pre_cutoff_exact_ligands": exact_ligs,
        "unresolved_pre_cutoff_ligands": unres_ligs, "candidate_entries": candidate_entries,
        "attempted_entries": len(selected_pdbs), "succeeded_entries": succeeded_entries,
        "omitted_by_cap": omitted_by_cap, "pagination_caps_hit": pagination_caps_hit, "failed": failed,
    }


def _normalize_structure_for_leakage(raw_smiles: str) -> tuple[Chem.Mol, str, str, bool]:
    """Normalize a single-API structure or stereoisomer mixture; quarantine multi-API mixtures.

    Returns `(mol, parent_canonical_smiles, parent_inchikey, non_absolute_stereo)`.
    """
    fc = classify_mixture_fragments(raw_smiles)
    if fc.kind == "MULTI_API_MIXTURE":
        raise ValueError(
            f"Multi-API mixture quarantined ({fc.api_fragment_count} distinct APIs): {fc.api_smiles_list}"
        )
    if fc.kind == "STEREOISOMER_MIXTURE":
        if not fc.api_smiles_list:
            raise ValueError(f"Could not extract component from stereoisomer mixture: {raw_smiles!r}")
        comp_mol = Chem.MolFromSmiles(fc.api_smiles_list[0])
        if comp_mol is None:
            raise ValueError(f"Invalid component SMILES in stereoisomer mixture: {raw_smiles!r}")
        achiral_smi = Chem.MolToSmiles(comp_mol, canonical=True, isomericSmiles=False)
        achiral_mol = Chem.MolFromSmiles(achiral_smi) or comp_mol
        achiral_ik = Chem.MolToInchiKey(achiral_mol) or ""
        return achiral_mol, achiral_smi, achiral_ik, True

    mol, parent_smi, parent_ik, _ = standardize_single_api_parent(raw_smiles)
    return mol, parent_smi, parent_ik, bool(fc.enhanced_stereo_groups)


def _prepare_reference_ligand(
    raw_item: Mapping[str, Any],
    *,
    scope: Literal["same_uniprot", "homolog"],
    seq_identity: float | None,
) -> tuple[dict[str, Any] | None, str | None]:
    rec = reconcile_reference_structure(
        raw_item.get("inchikey"),
        raw_item.get("smiles"),
        require_raw_match=False,
    )
    disag = raw_item.get("disagreement_reason") or rec.disagreement_reason
    if disag is not None:
        return None, str(disag)
    smi = str(raw_item.get("smiles") or "").strip()
    if not smi:
        return None, "missing_reference_smiles"
    non_abs = False
    try:
        mol, parent_smi, parent_ik, non_abs = _normalize_structure_for_leakage(smi)
    except ValueError:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None, "unparseable_reference_smiles"
        parent_smi = Chem.MolToSmiles(mol, canonical=True)
        parent_ik = (Chem.MolToInchiKey(mol) or "").upper()

    fp = morgan_fp(parent_smi)
    if fp is None:
        return None, "failed_reference_fingerprint"
    scaf = _ring_murcko_scaffold(mol)
    return (
        {
            "pdb_id": str(raw_item.get("pdb_id") or "").strip().upper(),
            "comp_id": str(raw_item.get("comp_id") or "").strip().upper(),
            "release_date": _parse_iso_date_prefix(raw_item.get("release_date")) or "",
            "scope": scope,
            "seq_identity": round(float(seq_identity), 4) if seq_identity is not None else None,
            "parent_smiles": parent_smi,
            "parent_inchikey": parent_ik.upper(),
            "non_absolute_stereo": non_abs,
            "fp": fp,
            "murcko_scaffold": scaf,
            "murcko_nontrivial": _is_nontrivial_murcko_scaffold(scaf),
        },
        None,
    )


def _prepare_exact_reference_ligand(
    raw_item: Mapping[str, Any],
    *,
    scope: Literal["same_uniprot", "homolog"],
    seq_identity: float | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Prepare an unfiltered pre-cutoff exact-identity reference record (any heavy-atom count or CCD class)."""
    rec = reconcile_reference_structure(
        raw_item.get("inchikey"),
        raw_item.get("smiles"),
        require_raw_match=False,
    )
    disag = raw_item.get("disagreement_reason") or rec.disagreement_reason
    if disag is not None:
        return None, str(disag)
    smi = raw_item.get("smiles")
    parent_ik = ""
    non_abs = False
    scaf = ""
    smi_invalid = False
    if smi is not None and not isinstance(smi, str):
        smi_invalid = True
    elif isinstance(smi, str) and smi.strip():
        s_clean = smi.strip()
        try:
            mol, _psmi, pik, non_abs = _normalize_structure_for_leakage(s_clean)
            pik_s = (pik or "").strip().upper()
            parent_ik = pik_s if _INCHIKEY_RE.fullmatch(pik_s) else ""
            scaf = _ring_murcko_scaffold(mol)
        except ValueError:
            mol, derived_ik = _parse_smiles_with_inchikey(s_clean)
            if mol is not None:
                parent_ik = derived_ik or ""
                scaf = _ring_murcko_scaffold(mol)
            else:
                smi_invalid = True
    if not parent_ik and not non_abs:
        parent_ik = rec.deposited_inchikey or ""
    if non_abs:
        return None, None
    if not parent_ik:
        err = (
            "unparseable_exact_reference_smiles"
            if smi_invalid
            else "missing_or_invalid_exact_reference_structure"
        )
        return None, err
    return (
        {
            "pdb_id": str(raw_item.get("pdb_id") or "").strip().upper(),
            "comp_id": str(raw_item.get("comp_id") or "").strip().upper(),
            "release_date": _parse_iso_date_prefix(raw_item.get("release_date")) or "",
            "scope": scope,
            "seq_identity": round(float(seq_identity), 4) if seq_identity is not None else None,
            "parent_inchikey": parent_ik,
            "murcko_scaffold": scaf,
            "is_common_nondrug": bool(raw_item.get("is_common_nondrug")),
        },
        None,
    )


def _ref_sort_key(
    *,
    exact_hit: bool,
    sim_val: float,
    scope: str,
    seq_id: float | None,
    scaf_match: bool,
    release_date: str,
    pdb_id: str,
    comp_id: str,
) -> tuple[int, float, int, float, int, str, str, str]:
    """Deterministic total-order minimization key for selecting the nearest PDB reference hit."""
    return (
        0 if exact_hit else 1,
        -round(float(sim_val), 6),
        0 if scope == "same_uniprot" else 1,
        -(float(seq_id) if seq_id is not None else -1.0),
        0 if scaf_match else 1,
        release_date or "9999-99-99",
        pdb_id or "~",
        comp_id or "~",
    )


def _compute_stratified_roc_auc(
    items: Sequence[CompoundLeakageItem],
    *,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    if not items:
        return None
    if not all(it.label is not None and it.model_score is not None for it in items):
        return None

    y = np.asarray([int(it.label) for it in items], dtype=int)
    raw_s = np.asarray([float(it.model_score) for it in items], dtype=float)
    s = raw_s if higher_is_better else -raw_s

    novel_mask = np.asarray([it.leakage_class == "NOVEL_SCAFFOLD" for it in items], dtype=bool)
    unresolved_mask = np.asarray(
        [it.leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE" for it in items], dtype=bool
    )
    ood_mask = np.asarray(
        [it.leakage_class == "OUT_OF_DOMAIN_SMALL_MOLECULE" for it in items], dtype=bool
    )
    leaked_mask = ~(novel_mask | unresolved_mask | ood_mask)
    high_mask = np.asarray(
        [it.leakage_class in ("EXACT_PRE_CUTOFF_PDB_MATCH", "HIGH_SIMILARITY_LEAK") for it in items],
        dtype=bool,
    )
    all_mask = np.ones(len(items), dtype=bool)

    def _summarize_subset(mask: np.ndarray) -> dict[str, Any]:
        y_sub = y[mask]
        s_sub = s[mask]
        ci = bootstrap_roc_auc_ci(y_sub, s_sub, n_boot=n_boot, seed=seed)
        return {
            "count": int(np.sum(mask)),
            "n_pos": int(np.sum(y_sub == 1)),
            "n_neg": int(np.sum(y_sub == 0)),
            "roc_auc": ci.model_dump(),
        }

    overall_res = _summarize_subset(all_mask)
    novel_res = _summarize_subset(novel_mask) if bool(np.any(novel_mask)) else None
    leaked_res = _summarize_subset(leaked_mask)
    high_res = _summarize_subset(high_mask)
    unresolved_res = _summarize_subset(unresolved_mask) if bool(np.any(unresolved_mask)) else None
    ood_res = _summarize_subset(ood_mask) if bool(np.any(ood_mask)) else None

    nov_est = novel_res["roc_auc"].get("estimate") if novel_res is not None else None
    leak_est = leaked_res["roc_auc"].get("estimate")
    delta_auc = (
        round(float(leak_est) - float(nov_est), 4)
        if nov_est is not None and leak_est is not None
        else None
    )
    out: dict[str, Any] = {
        "score_direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "overall": overall_res,
        "novel_scaffold": novel_res,
        "leaked_or_similar": leaked_res,
        "high_or_exact_leak": high_res,
        "delta_leaked_minus_novel_auc": delta_auc,
    }
    if unresolved_res is not None:
        out["unresolved_incomplete_coverage"] = unresolved_res
    if ood_res is not None:
        out["out_of_domain_small_molecule"] = ood_res
    return out


def _parse_binary_label(raw: Any) -> int:
    s = str(raw if raw is not None else "").strip().lower()
    if s in ("1", "1.0", "true", "t", "yes", "y", "active", "pos", "positive"):
        return 1
    if s in ("0", "0.0", "false", "f", "no", "n", "inactive", "neg", "negative"):
        return 0
    raise ValueError(f"Unrecognized binary label value: {raw!r} (expected 0/1 or active/inactive).")


def _parse_leakage_query_compounds(
    compounds: Sequence[str | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate, standardize, and fingerprint all query compounds upfront."""
    parsed_queries: list[dict[str, Any]] = []
    for idx, entry in enumerate(compounds):
        if isinstance(entry, str):
            raw_smi = entry.strip()
            lbl: int | None = None
            score: float | None = None
        elif isinstance(entry, Mapping):
            raw_smi = str(entry.get("smiles") or "").strip()
            raw_lbl = entry.get("label")
            lbl = (
                _parse_binary_label(raw_lbl)
                if raw_lbl is not None and str(raw_lbl).strip() != ""
                else None
            )
            raw_sc = entry.get("model_score")
            if raw_sc is not None and str(raw_sc).strip() != "":
                if isinstance(raw_sc, (bool, np.bool_, np.ndarray)):
                    raise ValueError(f"Invalid model_score at row {idx + 1}: {raw_sc!r}")
                try:
                    sc_val = float(raw_sc)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid numeric model_score at row {idx + 1}: {raw_sc!r}") from exc
                if not math.isfinite(sc_val):
                    raise ValueError(f"Non-finite model_score at row {idx + 1}: {raw_sc!r}")
                score = sc_val
            else:
                score = None
        else:
            raise TypeError(f"Compound entry at index {idx} must be a SMILES string or mapping.")

        if not raw_smi:
            raise ValueError(f"Empty SMILES string at row {idx + 1}.")
        q_mol, parent_smi, parent_ik, non_abs_stereo = _normalize_structure_for_leakage(raw_smi)
        q_fp = morgan_fp(parent_smi)
        if q_fp is None:
            raise ValueError(f"Could not compute Morgan fingerprint for SMILES at row {idx + 1}: {raw_smi!r}")
        q_scaf = _ring_murcko_scaffold(q_mol)
        parsed_queries.append(
            {
                "row_index": idx,
                "raw_smiles": raw_smi,
                "parent_smiles": parent_smi,
                "parent_inchikey": parent_ik.upper(),
                "non_absolute_stereo": non_abs_stereo,
                "heavy_atoms": int(q_mol.GetNumHeavyAtoms()),
                "fp": q_fp,
                "murcko_scaffold": q_scaf,
                "murcko_nontrivial": _is_nontrivial_murcko_scaffold(q_scaf),
                "label": lbl,
                "model_score": score,
            }
        )
    return parsed_queries


def _filter_pre_cutoff_leakage_rows(
    uid: str,
    raw_rows: Any,
    *,
    resolved_cutoff: str,
    source: str,
    failed_out: list[FailedQueryRecord],
    seen_bad_date_pdbs: set[str],
) -> list[dict[str, Any]]:
    """Keep only mapping rows with valid ISO release dates strictly before cutoff."""
    out_rows: list[dict[str, Any]] = []
    if raw_rows is None:
        return out_rows
    if not isinstance(raw_rows, (list, tuple)):
        failed_out.append(FailedQueryRecord(source=source, endpoint=uid, error="malformed_ligand_rows_not_list"))
        return out_rows
    for row in raw_rows:
        if not isinstance(row, Mapping):
            failed_out.append(FailedQueryRecord(source=source, endpoint=uid, error="malformed_ligand_row_non_mapping"))
            continue
        raw_rel = row.get("release_date")
        rel_date = _parse_iso_date_prefix(raw_rel)
        if rel_date is None:
            pid = str(row.get("pdb_id") or "").strip().upper() or "unknown"
            if pid not in seen_bad_date_pdbs:
                seen_bad_date_pdbs.add(pid)
                failed_out.append(
                    FailedQueryRecord(
                        source=source,
                        endpoint=f"{uid}:{pid}",
                        error=f"missing_or_invalid_release_date:{raw_rel!r}",
                    )
                )
            continue
        if rel_date < resolved_cutoff:
            norm_row = dict(row)
            norm_row["release_date"] = rel_date
            out_rows.append(norm_row)
    return out_rows


def _load_same_target_leakage_inventory(
    uid: str,
    resolved_cutoff: str,
    same_info: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], set[str], int, list[FailedQueryRecord]]:
    """Validate same-target pre-cutoff PDB ligand payload and extract rows and errors."""
    if not isinstance(same_info, Mapping):
        same_info = {
            "errors": [FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="malformed_same_target_payload").model_dump()]
        }
    same_failed: list[FailedQueryRecord] = []
    raw_same_errors = same_info.get("errors")
    if raw_same_errors is not None:
        if not isinstance(raw_same_errors, (list, tuple)):
            same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="malformed_errors_not_list"))
        else:
            for err in raw_same_errors:
                try:
                    same_failed.append(FailedQueryRecord.model_validate(err))
                except (ValidationError, TypeError, ValueError):
                    same_failed.append(
                        FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error=f"malformed_error_record:{type(err).__name__}")
                    )

    seen_bad: set[str] = set()
    same_pre = _filter_pre_cutoff_leakage_rows(
        uid, same_info.get("pre_cutoff_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_graphql", failed_out=same_failed, seen_bad_date_pdbs=seen_bad
    )
    same_exact = _filter_pre_cutoff_leakage_rows(
        uid, same_info.get("pre_cutoff_exact_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_graphql", failed_out=same_failed, seen_bad_date_pdbs=seen_bad
    )
    same_unresolved = _filter_pre_cutoff_leakage_rows(
        uid, same_info.get("unresolved_pre_cutoff_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_graphql", failed_out=same_failed, seen_bad_date_pdbs=seen_bad
    )
    same_post_rows: list[Mapping[str, Any]] = []
    raw_post = same_info.get("post_cutoff_ligands")
    if raw_post is not None:
        if not isinstance(raw_post, (list, tuple)):
            same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="malformed_ligand_rows_not_list"))
        else:
            for row in raw_post:
                if isinstance(row, Mapping):
                    same_post_rows.append(row)
                else:
                    same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="malformed_ligand_row_non_mapping"))

    same_known_pdbs = {
        str(row.get("pdb_id") or "").strip().upper()
        for row in (*same_pre, *same_exact, *same_post_rows, *same_unresolved)
        if isinstance(row, Mapping) and row.get("pdb_id")
    }
    raw_total = same_info.get("total_pdb_entries")
    if raw_total is None:
        same_entries_checked = 0
    else:
        parsed_total = _parse_strict_nonneg_int(raw_total)
        if parsed_total is None:
            same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="malformed_total_pdb_entries"))
            same_entries_checked = 0
        else:
            same_entries_checked = parsed_total
    return same_pre, same_exact, same_unresolved, same_known_pdbs, same_entries_checked, same_failed


def _count_nonbuffer_pre_cutoff_ligands(
    rows: Iterable[Mapping[str, Any]],
    *,
    exclude_pdbs: set[str] | None = None,
) -> int:
    keys: set[tuple[str, str]] = set()
    for row in rows:
        cid = str(row.get("comp_id") or "").strip().upper()
        pid = str(row.get("pdb_id") or "").strip().upper()
        if (
            pid
            and cid
            and (exclude_pdbs is None or pid not in exclude_pdbs)
            and not row.get("is_common_nondrug")
            and cid not in _NONDRUG_CCD_ALL
            and isinstance(row.get("smiles"), str)
            and row["smiles"].strip()
        ):
            keys.add((pid, cid))
    return len(keys)


def _build_leakage_reference_indices(
    uid: str,
    same_pre_raw: Sequence[Mapping[str, Any]],
    same_exact_raw: Sequence[Mapping[str, Any]],
    same_unresolved_pre: Sequence[Mapping[str, Any]],
    same_known_pdbs: set[str],
    homolog_pre_raw: Sequence[Mapping[str, Any]],
    homolog_exact_raw: Sequence[Mapping[str, Any]],
    homolog_unresolved_pre: Sequence[Mapping[str, Any]],
    same_failed: list[FailedQueryRecord],
    homolog_failed: list[FailedQueryRecord],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], int, int]:
    """Build similarity (>=8 HA non-buffer) and exact-identity reference indices."""
    ref_records: list[dict[str, Any]] = []
    for row in same_pre_raw:
        prep, prep_err = _prepare_reference_ligand(row, scope="same_uniprot", seq_identity=1.0)
        if prep is not None:
            ref_records.append(prep)
        elif prep_err is not None:
            same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=f"{uid}:{row.get('pdb_id') or ''}:{row.get('comp_id') or ''}", error=prep_err))

    same_pdb_set = same_known_pdbs | {r["pdb_id"] for r in ref_records if r["pdb_id"]}
    for row in homolog_pre_raw:
        if str(row.get("pdb_id") or "").strip().upper() in same_pdb_set:
            continue
        hom_sid, sid_ok = _parse_unit_seq_identity(row.get("seq_identity"))
        if not sid_ok:
            homolog_failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{row.get('pdb_id') or ''}:{row.get('comp_id') or ''}", error="malformed_homolog_seq_identity"))
            continue
        prep, prep_err = _prepare_reference_ligand(row, scope="homolog", seq_identity=hom_sid)
        if prep is not None:
            ref_records.append(prep)
        elif prep_err is not None:
            homolog_failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{row.get('pdb_id') or ''}:{row.get('comp_id') or ''}", error=prep_err))

    exact_refs_by_ik: dict[str, list[dict[str, Any]]] = {}
    seen_exact: set[tuple[str, str, str, str, str]] = set()

    def _index_exact(
        row: Mapping[str, Any],
        *,
        scope: Literal["same_uniprot", "homolog"],
        seq_identity: float | None,
        failed_out: list[FailedQueryRecord] | None = None,
        source: str = "rcsb_graphql",
    ) -> None:
        rec, exact_err = _prepare_exact_reference_ligand(row, scope=scope, seq_identity=seq_identity)
        if rec is None:
            if exact_err is not None and failed_out is not None:
                failed_out.append(FailedQueryRecord(source=source, endpoint=f"{uid}:{row.get('pdb_id') or ''}:{row.get('comp_id') or ''}", error=exact_err))
            return
        dedup_k = (rec["parent_inchikey"], scope, rec["pdb_id"], rec["comp_id"], rec["release_date"])
        if dedup_k not in seen_exact:
            seen_exact.add(dedup_k)
            exact_refs_by_ik.setdefault(rec["parent_inchikey"], []).append(rec)

    for row in same_exact_raw:
        _index_exact(row, scope="same_uniprot", seq_identity=1.0, failed_out=same_failed, source="rcsb_graphql")
    for row in (*same_pre_raw, *same_unresolved_pre):
        _index_exact(row, scope="same_uniprot", seq_identity=1.0)

    for rows_seq, err_sink in ((homolog_exact_raw, homolog_failed), ((*homolog_pre_raw, *homolog_unresolved_pre), None)):
        for row in rows_seq:
            if str(row.get("pdb_id") or "").strip().upper() in same_pdb_set:
                continue
            hom_sid, sid_ok = _parse_unit_seq_identity(row.get("seq_identity"))
            if not sid_ok:
                homolog_failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=f"{uid}:{row.get('pdb_id') or ''}:{row.get('comp_id') or ''}", error="malformed_homolog_seq_identity"))
                continue
            _index_exact(row, scope="homolog", seq_identity=hom_sid, failed_out=err_sink, source="rcsb_homolog_graphql")

    n_same = _count_nonbuffer_pre_cutoff_ligands((*same_exact_raw, *same_pre_raw))
    n_hom = _count_nonbuffer_pre_cutoff_ligands((*homolog_exact_raw, *homolog_pre_raw), exclude_pdbs=same_pdb_set)
    return ref_records, exact_refs_by_ik, n_same, n_hom


def _rank_similarity_references(
    q: Mapping[str, Any],
    ref_records: Sequence[dict[str, Any]],
    ref_fps: Sequence[Any],
) -> tuple[float, dict[str, Any], bool, bool]:
    """Compute max Tanimoto, nearest reference record, and Murcko scaffold flags."""
    q_scaf = q["murcko_scaffold"]
    q_scaf_nontrivial = bool(q["murcko_nontrivial"])
    sims = DataStructs.BulkTanimotoSimilarity(q["fp"], ref_fps)
    max_tan = round(float(max(sims)), 4)
    any_murcko = False
    any_nontrivial = False
    best_idx = 0
    best_key: tuple[int, float, int, float, int, str, str, str] | None = None
    for r_idx, (ref, sim_val) in enumerate(zip(ref_records, sims, strict=True)):
        scaf_match = bool(q_scaf and q_scaf == ref["murcko_scaffold"])
        if scaf_match:
            any_murcko = True
            if q_scaf_nontrivial:
                any_nontrivial = True
        rkey = _ref_sort_key(
            exact_hit=False,
            sim_val=sim_val,
            scope=ref["scope"],
            seq_id=ref["seq_identity"],
            scaf_match=scaf_match,
            release_date=ref["release_date"],
            pdb_id=ref["pdb_id"],
            comp_id=ref["comp_id"],
        )
        if best_key is None or rkey < best_key:
            best_key = rkey
            best_idx = r_idx
    return max_tan, ref_records[best_idx], any_murcko, any_nontrivial


def _classify_single_leakage_query(
    q: Mapping[str, Any],
    exact_refs_by_ik: dict[str, list[dict[str, Any]]],
    ref_records: Sequence[dict[str, Any]],
    ref_fps: Sequence[Any],
    coverage: CoverageManifest,
    *,
    allow_partial_pdb_classification: bool = False,
    corrupted_pdb_conns: set[str] | None = None,
) -> CompoundLeakageItem:
    """Classify one query compound against exact and similarity pre-cutoff indices."""
    q_ik = str(q["parent_inchikey"] or "")
    q_scaf = q["murcko_scaffold"]
    q_collides_corrupted = bool(
        q_ik and corrupted_pdb_conns and q_ik.split("-")[0] in corrupted_pdb_conns
    )
    can_classify_q = coverage.complete or (
        allow_partial_pdb_classification and not q_collides_corrupted
    )
    exact_candidates = exact_refs_by_ik.get(q_ik, []) if (q_ik and not q["non_absolute_stereo"]) else []
    if exact_candidates:
        best_exact = min(
            exact_candidates,
            key=lambda r: _ref_sort_key(
                exact_hit=True,
                sim_val=1.0,
                scope=r["scope"],
                seq_id=r["seq_identity"],
                scaf_match=bool(q_scaf and q_scaf == r["murcko_scaffold"]),
                release_date=r["release_date"],
                pdb_id=r["pdb_id"],
                comp_id=r["comp_id"],
            ),
        )
        any_murcko = bool(q_scaf and any(q_scaf == r["murcko_scaffold"] for r in (*exact_candidates, *ref_records)))
        return CompoundLeakageItem(
            row_index=q["row_index"],
            smiles=q["raw_smiles"],
            parent_inchikey=q_ik,
            leakage_class="EXACT_PRE_CUTOFF_PDB_MATCH",
            max_tanimoto=1.0,
            nearest_pdb_id=best_exact["pdb_id"] or None,
            nearest_comp_id=best_exact["comp_id"] or None,
            nearest_release_date=best_exact["release_date"] or None,
            nearest_scope=best_exact["scope"],
            nearest_seq_identity=best_exact["seq_identity"],
            murcko_scaffold_match=any_murcko,
            label=q["label"],
            model_score=q["model_score"],
        )

    if int(q["heavy_atoms"]) < _MIN_SIMILARITY_HEAVY_ATOMS:
        lclass: LeakageClass = "OUT_OF_DOMAIN_SMALL_MOLECULE" if can_classify_q else "UNRESOLVED_INCOMPLETE_COVERAGE"
        diag_tan, diag_nearest, diag_murcko = 0.0, None, False
        if ref_records:
            diag_tan, diag_nearest, diag_murcko, _ = _rank_similarity_references(q, ref_records, ref_fps)
        return CompoundLeakageItem(
            row_index=q["row_index"],
            smiles=q["raw_smiles"],
            parent_inchikey=q_ik,
            leakage_class=lclass,
            max_tanimoto=diag_tan,
            nearest_pdb_id=diag_nearest["pdb_id"] if diag_nearest is not None else None,
            nearest_comp_id=diag_nearest["comp_id"] if diag_nearest is not None else None,
            nearest_release_date=(diag_nearest["release_date"] or None) if diag_nearest is not None else None,
            nearest_scope=diag_nearest["scope"] if diag_nearest is not None else None,
            nearest_seq_identity=diag_nearest["seq_identity"] if diag_nearest is not None else None,
            murcko_scaffold_match=diag_murcko,
            label=q["label"],
            model_score=q["model_score"],
        )

    if not ref_records:
        lclass = "NOVEL_SCAFFOLD" if can_classify_q else "UNRESOLVED_INCOMPLETE_COVERAGE"
        return CompoundLeakageItem(
            row_index=q["row_index"],
            smiles=q["raw_smiles"],
            parent_inchikey=q_ik,
            leakage_class=lclass,
            max_tanimoto=0.0,
            murcko_scaffold_match=False,
            label=q["label"],
            model_score=q["model_score"],
        )

    max_tan, nearest, any_murcko, any_nontrivial = _rank_similarity_references(q, ref_records, ref_fps)
    if max_tan >= 0.70 or any_nontrivial:
        lclass = "HIGH_SIMILARITY_LEAK"
    elif not can_classify_q:
        lclass = "UNRESOLVED_INCOMPLETE_COVERAGE"
    elif max_tan >= 0.40:
        lclass = "MODERATE_ANALOG"
    else:
        lclass = "NOVEL_SCAFFOLD"
    return CompoundLeakageItem(
        row_index=q["row_index"],
        smiles=q["raw_smiles"],
        parent_inchikey=q_ik,
        leakage_class=lclass,
        max_tanimoto=max_tan,
        nearest_pdb_id=nearest["pdb_id"],
        nearest_comp_id=nearest["comp_id"],
        nearest_release_date=nearest["release_date"] or None,
        nearest_scope=nearest["scope"],
        nearest_seq_identity=nearest["seq_identity"],
        murcko_scaffold_match=any_murcko,
        label=q["label"],
        model_score=q["model_score"],
    )


def _collect_skipped_corrupted_pdb_ligands(
    same_unresolved_pre: Sequence[Mapping[str, Any]],
    homolog_unresolved_pre: Sequence[Mapping[str, Any]],
    same_failed: Sequence[FailedQueryRecord],
    homolog_failed: Sequence[FailedQueryRecord],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect deduplicated legacy corrupted PDB metadata entries and their connectivity blocks."""
    skipped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str, str, str]] = set()
    corrupted_conns: set[str] = set()

    def _add_entry(
        *,
        scope: Literal["same_uniprot", "homolog"],
        pdb_id: str,
        comp_id: str,
        release_date: str | None,
        deposited_inchikey: str | None,
        derived_inchikey: str | None,
        reason: str,
    ) -> None:
        dep_ik = str(deposited_inchikey or "").strip().upper() or None
        der_ik = str(derived_inchikey or "").strip().upper() or None
        dedup_k = (scope, pdb_id, comp_id, reason, dep_ik or "", der_ik or "")
        if dedup_k in seen_keys:
            return
        seen_keys.add(dedup_k)
        skipped.append(
            {
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "scope": scope,
                "release_date": release_date,
                "deposited_inchikey": dep_ik,
                "derived_inchikey": der_ik,
                "reason": reason,
            }
        )
        for ik_val in (dep_ik, der_ik):
            if ik_val and _INCHIKEY_RE.fullmatch(ik_val):
                corrupted_conns.add(ik_val.split("-")[0])

    for scope_lbl, rows in (("same_uniprot", same_unresolved_pre), ("homolog", homolog_unresolved_pre)):
        for row in rows:
            reason = str(row.get("disagreement_reason") or row.get("reason") or "")
            if reason in _CORRUPTED_PDB_METADATA_ERRORS:
                _add_entry(
                    scope=scope_lbl,
                    pdb_id=str(row.get("pdb_id") or "").strip().upper(),
                    comp_id=str(row.get("comp_id") or "").strip().upper(),
                    release_date=_parse_iso_date_prefix(row.get("release_date")),
                    deposited_inchikey=row.get("inchikey"),
                    derived_inchikey=row.get("derived_inchikey"),
                    reason=reason,
                )

    for scope_lbl, fails in (("same_uniprot", same_failed), ("homolog", homolog_failed)):
        for fq in fails:
            if fq.error in _CORRUPTED_PDB_METADATA_ERRORS:
                parts = fq.endpoint.split(":")
                pdb_id = parts[1].strip().upper() if len(parts) >= 2 else ""
                comp_id = parts[2].strip().upper() if len(parts) >= 3 else ""
                # Only add fallback record if unresolved rows didn't already record this (scope, pdb, comp, reason).
                if not any(
                    r["scope"] == scope_lbl
                    and r["pdb_id"] == pdb_id
                    and r["comp_id"] == comp_id
                    and r["reason"] == fq.error
                    for r in skipped
                ):
                    _add_entry(
                        scope=scope_lbl,
                        pdb_id=pdb_id,
                        comp_id=comp_id,
                        release_date=None,
                        deposited_inchikey=None,
                        derived_inchikey=None,
                        reason=fq.error,
                    )

    return skipped, corrupted_conns


def audit_training_leakage(
    uniprot_id: str,
    compounds: Sequence[str | Mapping[str, Any]],
    *,
    model_preset: str | None = None,
    cutoff_date: str | None = None,
    include_homologs: bool = True,
    min_seq_identity: float = 0.70,
    max_homolog_entries: int = 100,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    same_target_fetcher: Callable[..., dict[str, Any]] | None = None,
) -> LeakageAuditReport:
    """Audit candidate compounds for pre-cutoff same-target and sequence-homolog PDB leakage."""
    uid = str(uniprot_id or "").strip().upper()
    if not uid:
        raise ValueError("uniprot_id must be a non-empty UniProt accession.")
    min_seq_identity = validate_finite_float(
        min_seq_identity,
        field_name="min_seq_identity",
        min_value=0.0,
        max_value=1.0,
        inclusive_min=False,
        inclusive_max=True,
    )
    max_homolog_entries = _validate_int_param(max_homolog_entries, field_name="max_homolog_entries", min_value=1)
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")

    provider = get_data_provider()
    if not provider.is_available():
        raise ValueError(f"Configured data provider {provider.name!r} is not available.")
    resolved_preset, resolved_cutoff = _resolve_cutoff_and_preset(model_preset, cutoff_date)
    parsed_queries = _parse_leakage_query_compounds(compounds)

    local_cache = cache or LitmusCache()
    allow_network = bool(provider.uses_network or client is not None)
    own_client = client is None and allow_network
    sess = (
        client
        if client is not None
        else (httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC, follow_redirects=True) if allow_network else None)
    )
    try:
        same_info = _fetch_same_target_pre_cutoff(
            uid,
            cutoff_date=resolved_cutoff,
            client=sess,
            cache=local_cache,
            allow_network=allow_network,
            provider_name=provider.name,
            same_target_fetcher=same_target_fetcher,
        )
        same_pre_raw, same_exact_raw, same_unresolved_pre, same_known_pdbs, same_entries_checked, same_failed = (
            _load_same_target_leakage_inventory(uid, resolved_cutoff, same_info)
        )
        homolog_pre_raw: list[dict[str, Any]] = []
        homolog_exact_raw: list[dict[str, Any]] = []
        homolog_unresolved_pre: list[dict[str, Any]] = []
        homolog_failed: list[FailedQueryRecord] = []
        homolog_candidate_entries = homolog_attempted_entries = homolog_succeeded_entries = omitted_by_cap = 0
        pagination_caps_hit: list[str] = []
        sources_searched = ["rcsb_pdb"]
        if include_homologs:
            sources_searched.extend(["uniprot_fasta", "rcsb_sequence_homologs"])
            hom_info = _fetch_homolog_pre_cutoff_pdb_ligands(
                uid,
                cutoff_date=resolved_cutoff,
                min_seq_identity=min_seq_identity,
                max_homolog_entries=max_homolog_entries,
                exclude_pdb_ids=same_known_pdbs,
                client=sess,
                cache=local_cache,
                allow_network=allow_network,
                provider_name=provider.name,
            )
            homolog_failed = list(hom_info["failed"])
            seen_hom_bad: set[str] = set()
            homolog_pre_raw = _filter_pre_cutoff_leakage_rows(
                uid, hom_info.get("pre_cutoff_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_homolog_graphql", failed_out=homolog_failed, seen_bad_date_pdbs=seen_hom_bad
            )
            homolog_exact_raw = _filter_pre_cutoff_leakage_rows(
                uid, hom_info.get("pre_cutoff_exact_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_homolog_graphql", failed_out=homolog_failed, seen_bad_date_pdbs=seen_hom_bad
            )
            homolog_unresolved_pre = _filter_pre_cutoff_leakage_rows(
                uid, hom_info.get("unresolved_pre_cutoff_ligands"), resolved_cutoff=resolved_cutoff, source="rcsb_homolog_graphql", failed_out=homolog_failed, seen_bad_date_pdbs=seen_hom_bad
            )
            homolog_candidate_entries = int(hom_info["candidate_entries"])
            homolog_attempted_entries = int(hom_info["attempted_entries"])
            homolog_succeeded_entries = int(hom_info["succeeded_entries"])
            omitted_by_cap = int(hom_info["omitted_by_cap"])
            pagination_caps_hit = list(hom_info["pagination_caps_hit"])
    finally:
        if own_client and sess is not None:
            sess.close()

    ref_records, exact_refs_by_ik, n_same_ligs, n_homolog_ligs = _build_leakage_reference_indices(
        uid,
        same_pre_raw,
        same_exact_raw,
        same_unresolved_pre,
        same_known_pdbs,
        homolog_pre_raw,
        homolog_exact_raw,
        homolog_unresolved_pre,
        same_failed,
        homolog_failed,
    )
    if same_unresolved_pre and not same_failed:
        for u_row in same_unresolved_pre:
            u_reason = str(u_row.get("disagreement_reason") or u_row.get("reason") or "")
            if u_reason in _CORRUPTED_PDB_METADATA_ERRORS:
                same_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{str(u_row.get('pdb_id') or '').strip().upper()}:{str(u_row.get('comp_id') or '').strip().upper()}",
                        error=u_reason,
                    )
                )
            else:
                same_failed.append(FailedQueryRecord(source="rcsb_graphql", endpoint=uid, error="unresolved_pre_cutoff_ligands"))
                break
    if homolog_unresolved_pre and not homolog_failed:
        for u_row in homolog_unresolved_pre:
            u_reason = str(u_row.get("disagreement_reason") or u_row.get("reason") or "")
            if u_reason in _CORRUPTED_PDB_METADATA_ERRORS:
                homolog_failed.append(
                    FailedQueryRecord(
                        source="rcsb_homolog_graphql",
                        endpoint=f"{uid}:{str(u_row.get('pdb_id') or '').strip().upper()}:{str(u_row.get('comp_id') or '').strip().upper()}",
                        error=u_reason,
                    )
                )
            else:
                homolog_failed.append(FailedQueryRecord(source="rcsb_homolog_graphql", endpoint=uid, error="unresolved_pre_cutoff_ligands"))
                break

    all_failed = [*same_failed, *homolog_failed]
    skipped_corrupted, corrupted_conns = _collect_skipped_corrupted_pdb_ligands(
        same_unresolved_pre, homolog_unresolved_pre, same_failed, homolog_failed
    )
    has_hard_coverage_failure = (
        omitted_by_cap > 0
        or any(
            f.source not in ("rcsb_graphql", "rcsb_homolog_graphql")
            or f.error not in _CORRUPTED_PDB_METADATA_ERRORS
            for f in all_failed
        )
        or any(
            str(u.get("disagreement_reason") or u.get("reason") or "") not in _CORRUPTED_PDB_METADATA_ERRORS
            for u in (*same_unresolved_pre, *homolog_unresolved_pre)
        )
    )
    if not same_failed:
        same_succeeded = same_entries_checked
    elif all(
        f.source == "rcsb_graphql" and f.error in _CORRUPTED_PDB_METADATA_ERRORS
        for f in same_failed
    ):
        same_corrupted_pdbs = {
            r["pdb_id"] for r in skipped_corrupted if r["scope"] == "same_uniprot" and r["pdb_id"]
        }
        same_succeeded = max(0, same_entries_checked - len(same_corrupted_pdbs))
    else:
        same_succeeded = 0

    warnings: list[str] = []
    if skipped_corrupted:
        n_valid = n_same_ligs + n_homolog_ligs
        if n_valid == 0 and exact_refs_by_ik:
            n_valid = len(
                {(r["pdb_id"], r["comp_id"]) for refs in exact_refs_by_ik.values() for r in refs}
            )
        n_skipped = len(skipped_corrupted)
        n_total = n_valid + n_skipped
        sample_ids = [
            f"{r['pdb_id']}:{r['comp_id']}" if r["comp_id"] else r["pdb_id"]
            for r in skipped_corrupted[:5]
            if r["pdb_id"]
        ]
        sample_txt = ", ".join(sample_ids) if sample_ids else "unspecified"
        warnings.append(
            f"Partial PDB coverage: {n_valid}/{n_total} valid pre-cutoff PDB ligands "
            f"({n_skipped} legacy corrupted PDB ligand record(s) skipped due to deposited InChIKey vs SMILES mismatch: "
            f"{sample_txt}; see coverage.skipped_corrupted_pdb_ligands)."
        )

    coverage = CoverageManifest(
        sources_searched=sources_searched,
        pdb_entries_checked=same_succeeded + homolog_succeeded_entries,
        candidate_records=same_entries_checked + homolog_candidate_entries,
        attempted_records=same_entries_checked + homolog_attempted_entries,
        succeeded_records=same_succeeded + homolog_succeeded_entries,
        omitted_by_cap=omitted_by_cap,
        pagination_caps_hit=pagination_caps_hit,
        failed_queries=all_failed,
        skipped_corrupted_pdb_ligands=skipped_corrupted,
        warnings=warnings,
        direct_evidence_complete=(len(same_failed) == 0),
        complete=(len(all_failed) == 0 and omitted_by_cap == 0),
    )

    allow_partial_pdb = (
        not has_hard_coverage_failure and (len(ref_records) > 0 or len(exact_refs_by_ik) > 0)
    )
    ref_fps = [r["fp"] for r in ref_records]
    counts_by_class: dict[str, int] = {
        "EXACT_PRE_CUTOFF_PDB_MATCH": 0,
        "HIGH_SIMILARITY_LEAK": 0,
        "MODERATE_ANALOG": 0,
        "NOVEL_SCAFFOLD": 0,
        "OUT_OF_DOMAIN_SMALL_MOLECULE": 0,
        "UNRESOLVED_INCOMPLETE_COVERAGE": 0,
    }
    items: list[CompoundLeakageItem] = []
    for q in parsed_queries:
        item = _classify_single_leakage_query(
            q,
            exact_refs_by_ik,
            ref_records,
            ref_fps,
            coverage,
            allow_partial_pdb_classification=allow_partial_pdb,
            corrupted_pdb_conns=corrupted_conns,
        )
        counts_by_class[item.leakage_class] += 1
        items.append(item)

    stratified = _compute_stratified_roc_auc(items, higher_is_better=higher_is_better, n_boot=n_boot, seed=seed)
    return LeakageAuditReport(
        uniprot_id=uid,
        model_preset=resolved_preset,
        cutoff_date=resolved_cutoff,
        include_homologs=include_homologs,
        min_seq_identity=min_seq_identity,
        n_pre_cutoff_same_target_ligands=n_same_ligs,
        n_pre_cutoff_homolog_ligands=n_homolog_ligs,
        counts_by_class=counts_by_class,
        items=items,
        stratified_roc_auc=stratified,
        coverage=coverage,
    )


@contextlib.contextmanager
def _stderr_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    if as_json or not sys.stderr.isatty():
        yield
        return
    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def _match_header(headers: Sequence[str], explicit: str | None, aliases: Sequence[str]) -> str | None:
    if explicit is not None:
        if explicit in headers:
            return explicit
        low_map = {h.strip().lower(): h for h in headers}
        return low_map.get(explicit.strip().lower())
    low_map: dict[str, str] = {}
    for h in headers:
        low_map.setdefault(h.strip().lower(), h)
    for alias in aliases:
        if alias.lower() in low_map:
            return low_map[alias.lower()]
    return None


def _read_leakage_input_rows(
    input_path: Path,
    *,
    smiles_col: str | None = None,
    score_col: str | None = None,
    label_col: str | None = None,
) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise typer.BadParameter(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in (".smi", ".smiles"):
        if score_col is not None or label_col is not None:
            raise typer.BadParameter(".smi files do not carry score/label columns; pass a .csv/.tsv/.sdf/.parquet.")
        smi_rows: list[dict[str, Any]] = []
        for line_no, line in enumerate(input_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=1)
            smi = parts[0]
            tail = parts[1] if len(parts) > 1 else ""
            if tail.startswith("|"):
                block, end, _rest = tail[1:].partition("|")
                if not end:
                    raise typer.BadParameter(f"Unterminated CXSMILES block on line {line_no}.")
                smi = f"{smi} |{block}|"
            smi_rows.append({"smiles": smi})
        return smi_rows

    try:
        raw_rows, headers = read_tabular_records(input_path)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    try:
        validate_unique_case_insensitive_keys(headers, str(input_path))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    effective_headers = list(headers)
    effective_smiles_col = smiles_col
    if is_sdf_path(input_path) and smiles_col is None:
        effective_smiles_col = "smiles"
        if not any(h.strip().lower() == "smiles" for h in effective_headers):
            effective_headers.append("smiles")
    s_col, sc_col, l_col = resolve_leakage_column_roles(
        effective_headers,
        smiles_col=effective_smiles_col,
        score_col=score_col,
        label_col=label_col,
        smiles_aliases=SWAP_SMILES_ALIASES,
        label_aliases=_LABEL_ALIASES,
    )

    rows: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(raw_rows, 1):
        rec: dict[str, Any] = {"smiles": str(raw_row.get(s_col) or "").strip()}
        if l_col is not None:
            try:
                rec["label"] = _parse_binary_label(raw_row.get(l_col))
            except ValueError as exc:
                raise typer.BadParameter(f"Row {idx}: {exc}") from exc
        if sc_col is not None:
            raw_v = str(raw_row.get(sc_col) or "").strip()
            if not raw_v:
                raise typer.BadParameter(f"Row {idx}: missing score in column {sc_col!r}.")
            try:
                rec["model_score"] = float(raw_v)
            except ValueError as exc:
                raise typer.BadParameter(f"Row {idx}: invalid numeric score {raw_v!r} in {sc_col!r}.") from exc
        rows.append(rec)
    return rows


def check_leakage_cmd(
    uniprot: Annotated[
        str,
        typer.Option("--uniprot", "-u", help="Target UniProt accession (e.g., P15428)."),
    ],
    input_file: Annotated[
        Path,
        typer.Option("--input", "-i", help="Input hit list or scored benchmark (.csv, .tsv, .smi, .sdf, .parquet)."),
    ],
    model_preset: Annotated[
        str | None,
        typer.Option("--model-preset", help="Model training-cutoff preset (boltz2, af3, chai1, protenix)."),
    ] = None,
    cutoff_date: Annotated[
        str | None,
        typer.Option("--cutoff-date", help="Explicit YYYY-MM-DD cutoff override."),
    ] = None,
    min_seq_identity: Annotated[
        float,
        typer.Option("--min-seq-identity", help="Minimum RCSB sequence identity for homolog search (0-1)."),
    ] = 0.70,
    no_homologs: Annotated[
        bool,
        typer.Option("--no-homologs", help="Check only exact same-UniProt PDB structures."),
    ] = False,
    max_homolog_entries: Annotated[
        int,
        typer.Option("--max-homolog-entries", help="Maximum homolog PDB entries to inspect via GraphQL."),
    ] = 100,
    smiles_col: Annotated[
        str | None,
        typer.Option("--smiles-col", help="SMILES column name (auto-detected if omitted)."),
    ] = None,
    score_col: Annotated[
        str | None,
        typer.Option("--score-col", help="Optional model score column for stratified ROC-AUC."),
    ] = None,
    label_col: Annotated[
        str | None,
        typer.Option("--label-col", help="Optional binary label column for stratified ROC-AUC."),
    ] = None,
    higher_is_better: Annotated[
        bool,
        typer.Option("--higher-is-better/--lower-is-better", help="Score polarity for stratified ROC-AUC."),
    ] = True,
    output_file: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON path to save full leakage report."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict JSON leakage report to stdout."),
    ] = False,
) -> None:
    """Audit hit lists or scored benchmarks for pre-cutoff PDB and sequence-homolog leakage."""
    rows = _read_leakage_input_rows(
        input_file,
        smiles_col=smiles_col,
        score_col=score_col,
        label_col=label_col,
    )
    with _stderr_spinner(
        f"Auditing pre-cutoff PDB & homolog leakage for {uniprot.upper()} ({len(rows)} compound(s))...",
        as_json=as_json,
    ):
        try:
            report = audit_training_leakage(
                uniprot,
                rows,
                model_preset=model_preset,
                cutoff_date=cutoff_date,
                include_homologs=not no_homologs,
                min_seq_identity=min_seq_identity,
                max_homolog_entries=max_homolog_entries,
                higher_is_better=higher_is_better,
            )
        except (ValueError, TypeError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    out = Console()
    c = report.counts_by_class
    out.print(
        Panel(
            f"[bold]Target:[/bold] {report.uniprot_id} | "
            f"[bold]Cutoff:[/bold] {report.cutoff_date}"
            + (f" ({report.model_preset})" if report.model_preset else "")
            + f" | [bold]Homologs:[/bold] {'ON (>=' + str(int(report.min_seq_identity * 100)) + '% id)' if report.include_homologs else 'OFF'}\n"
            f"[bold]Pre-Cutoff Reference Ligands:[/bold] same_target={report.n_pre_cutoff_same_target_ligands} | "
            f"homolog={report.n_pre_cutoff_homolog_ligands}\n"
            f"[bold red]EXACT_PRE_CUTOFF_PDB_MATCH:[/bold red] {c.get('EXACT_PRE_CUTOFF_PDB_MATCH', 0)} | "
            f"[red]HIGH_SIMILARITY_LEAK:[/red] {c.get('HIGH_SIMILARITY_LEAK', 0)} | "
            f"[yellow]MODERATE_ANALOG:[/yellow] {c.get('MODERATE_ANALOG', 0)} | "
            f"[green]NOVEL_SCAFFOLD:[/green] {c.get('NOVEL_SCAFFOLD', 0)} | "
            f"[magenta]OUT_OF_DOMAIN_SMALL_MOLECULE:[/magenta] {c.get('OUT_OF_DOMAIN_SMALL_MOLECULE', 0)} | "
            f"[cyan]UNRESOLVED_INCOMPLETE_COVERAGE:[/cyan] {c.get('UNRESOLVED_INCOMPLETE_COVERAGE', 0)}\n"
            f"[dim]Coverage complete={report.coverage.complete} "
            f"(omitted_by_cap={report.coverage.omitted_by_cap}, failed={len(report.coverage.failed_queries)}"
            + (
                f", skipped_corrupted={len(report.coverage.skipped_corrupted_pdb_ligands)}"
                if report.coverage.skipped_corrupted_pdb_ligands
                else ""
            )
            + ")[/dim]",
            title="litmus-bio Training-Cutoff & Homolog Leakage Audit",
        )
    )
    for warn in report.coverage.warnings:
        out.print(f"[yellow]Warning:[/yellow] {warn}")

    tbl = Table(title=f"Compound Leakage Stratification ({len(report.items)})")
    tbl.add_column("#", justify="right")
    tbl.add_column("Class")
    tbl.add_column("Max Tanimoto", justify="right")
    tbl.add_column("Murcko Match")
    tbl.add_column("Nearest PDB (CCD)")
    tbl.add_column("Scope (Seq ID)")
    tbl.add_column("Release Date")
    for item in report.items[:50]:
        pdb_txt = f"{item.nearest_pdb_id} ({item.nearest_comp_id})" if item.nearest_pdb_id else "-"
        if item.nearest_scope and item.nearest_seq_identity is not None:
            scope_txt = f"{item.nearest_scope} ({item.nearest_seq_identity:.0%})"
        elif item.nearest_scope:
            scope_txt = f"{item.nearest_scope} (unknown)"
        else:
            scope_txt = "-"
        tbl.add_row(
            str(item.row_index + 1),
            item.leakage_class,
            f"{item.max_tanimoto:.3f}",
            "YES" if item.murcko_scaffold_match else "no",
            pdb_txt,
            scope_txt,
            item.nearest_release_date or "-",
        )
    out.print(tbl)

    if report.stratified_roc_auc:
        st = report.stratified_roc_auc
        nov_entry = st.get("novel_scaffold")
        nov_txt = (
            f"{nov_entry['roc_auc'].get('estimate')} (n={nov_entry['count']})"
            if isinstance(nov_entry, dict)
            else "unavailable (n=0)"
        )
        leak = st["leaked_or_similar"]["roc_auc"]
        out.print(
            f"[bold]Stratified ROC-AUC:[/bold] novel_scaffold={nov_txt} vs "
            f"leaked_or_similar={leak.get('estimate')} "
            f"(n={st['leaked_or_similar']['count']}) | "
            f"delta={st.get('delta_leaked_minus_novel_auc')}"
        )
