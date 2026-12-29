"""Model-agnostic benchmark prediction runner with pluggable backends, cache isolation, and disk hygiene."""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from litmus_bio.benchmark.backends.base import (
    PredictionRequest,
    ScoreDirection,
    StructureBackend,
)
from litmus_bio.benchmark.backends.registry import get_backend
from litmus_bio.benchmark.boltz_backend import (
    MSA_CACHE_DIR,
    CoFoldRequest,
    LocalBoltzMPSRunner,
    extract_affinity_metrics,
    extract_confidence_details,
)
from litmus_bio.benchmark.dataset import validate_target_design_invariants
from litmus_bio.benchmark.geometry import (
    analyze_cif_binding_geometry,
    normalize_active_site_resnums,
)
from litmus_bio.benchmark.validation import validate_comparable_model_scores
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.descriptors import compute_pose_strain
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.config import (
    DATA_DIR,
    MIN_FREE_DISK_GIB,
    PROJECT_ROOT,
    TARGET_SPECS_PATH,
    free_disk_gib,
    resolve_target_specs_path,
)

BOLTZ_OUT_ROOT = DATA_DIR / "boltz_outputs"
MODEL_RUNS_ROOT = DATA_DIR / "model_runs"
BOLTZ_MODEL_VERSION = "boltz-2.2.1"


class BenchmarkHoldError(RuntimeError):
    """Raised when a benchmark design fails mandatory pre-fold hold, invariant, or protein-blind shortcut checks."""


def relativize_repo_path(path: str | Path | None) -> str | None:
    """Convert an absolute path inside PROJECT_ROOT into a portable repo-relative POSIX string."""
    if path is None:
        return None
    p = Path(path)
    try:
        rel = p.resolve().relative_to(PROJECT_ROOT.resolve())
        return rel.as_posix()
    except ValueError:
        return str(path)


def resolve_repo_path(path: str | Path | None) -> Path | None:
    """Resolve a stored repo-relative or absolute path back to an existing local Path."""
    if path is None:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_target_spec(target_slug: str, specs_path: Path | None = None) -> dict[str, Any]:
    """Load portable target sequence, hash, cofactors, and active-site metadata without touching legacy DBs."""
    resolved_path = Path(specs_path) if specs_path is not None else resolve_target_specs_path()
    if resolved_path is None or not resolved_path.exists():
        raise FileNotFoundError(
            f"Portable target_specs.json not found at {specs_path or TARGET_SPECS_PATH} or wheel _bundled_data"
        )
    try:
        specs = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BenchmarkHoldError(
            f"Unreadable or corrupt target_specs.json at {resolved_path}: {exc}"
        ) from exc
    if not isinstance(specs, dict):
        raise BenchmarkHoldError(
            f"Invalid target_specs.json format at {resolved_path}: expected JSON object."
        )
    if target_slug not in specs:
        raise KeyError(f"Target slug {target_slug!r} not found in {resolved_path} (available: {sorted(specs)})")
    if not isinstance(specs[target_slug], dict):
        raise BenchmarkHoldError(f"Invalid target spec entry for {target_slug!r}: expected JSON object.")
    spec = dict(specs[target_slug])
    # The intended and control targets both need an independent input check.
    try:
        expected = compute_target_hash(
            target_slug=target_slug, sequence=spec["sequence"], cofactors=spec["cofactors"]
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise BenchmarkHoldError(f"Invalid target inputs for {target_slug!r}.") from exc
    if spec.get("target_hash") != expected:
        raise BenchmarkHoldError(f"Target hash disagrees with sequence or cofactors for {target_slug!r}.")
    return spec


def _extract_finite_auc(raw_auc: Any) -> float:
    """Extract a finite float ROC-AUC from either a scalar or nested `{'estimate': float}` schema."""
    if isinstance(raw_auc, dict):
        raw_auc = raw_auc.get("estimate")
    if raw_auc is None or isinstance(raw_auc, bool):
        raise BenchmarkHoldError(
            "Refusing to fold design with missing `roc_auc` inside `protein_blind_pre_fold_check`."
        )
    try:
        val = float(raw_auc)
    except (TypeError, ValueError) as exc:
        raise BenchmarkHoldError(
            f"Refusing to fold design with non-numeric protein-blind `roc_auc`: {raw_auc!r}."
        ) from exc
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise BenchmarkHoldError(
            f"Refusing to fold design with non-finite or out-of-range protein-blind `roc_auc`: {raw_auc!r}."
        )
    return val


def enforce_preflight_guard(
    design_or_path: dict[str, Any] | Path | str,
    *,
    max_protein_blind_auc: float = 0.65,
    max_reciprocal_pdb_tanimoto: float = 0.40,
    expected_uniprot_id: str | None = None,
    require_reciprocal_swap: bool = False,
) -> dict[str, Any]:
    """Hard central pre-fold gate: blocks ON_HOLD designs, target/hash tampering, invariant failures, and shortcuts.

    Must pass BEFORE any Boltz-2 fold executes or benchmark artifact is written.
    """
    if isinstance(design_or_path, (str, Path)):
        p = Path(design_or_path)
        if not p.exists():
            raise BenchmarkHoldError(f"Design manifest does not exist: {p}")
        try:
            design = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BenchmarkHoldError(f"Corrupt or unreadable design manifest at {p}: {exc}") from exc
    else:
        design = design_or_path
    if not isinstance(design, dict):
        raise BenchmarkHoldError("Design manifest must be a JSON object.")

    design_uid = str(design.get("uniprot_id") or "").strip().upper()
    if expected_uniprot_id is not None:
        exp_uid = expected_uniprot_id.strip().upper()
        if not design_uid or design_uid != exp_uid:
            raise BenchmarkHoldError(
                f"Manifest uniprot_id mismatch: expected {exp_uid!r}, got {design_uid!r}."
            )

    status = str(design.get("status") or "").strip().upper()
    if status != "APPROVED_FOR_FOLDING":
        reason = design.get("hold_reason") or design.get("selection_note") or "Design status is not APPROVED_FOR_FOLDING."
        raise BenchmarkHoldError(
            f"Refusing to fold design {design.get('uniprot_id') or design.get('target_slug')}: "
            f"status={status!r} ({reason})"
        )

    # Verify target_slug, target_specs UniProt mapping, and sequence/cofactor target_hash consistency!
    target_slug = str(design.get("target_slug") or "").strip()
    manifest_hash = str(design.get("target_hash") or "").strip()
    if target_slug:
        spec: dict[str, Any] | None = None
        try:
            spec = load_target_spec(target_slug)
        except (FileNotFoundError, KeyError) as exc:
            if require_reciprocal_swap or manifest_hash:
                raise BenchmarkHoldError(f"Unknown or unavailable target_slug {target_slug!r}: {exc}") from exc
        if spec is not None:
            spec_uid = str(spec.get("uniprot_id") or "").strip().upper()
            if design_uid and spec_uid and spec_uid != design_uid:
                raise BenchmarkHoldError(
                    f"Target slug mismatch: target_slug={target_slug!r} maps to {spec_uid!r}, "
                    f"not manifest uniprot_id={design_uid!r}."
                )
            spec_hash = str(spec.get("target_hash") or "").strip()
            if manifest_hash and spec_hash and manifest_hash != spec_hash:
                raise BenchmarkHoldError(
                    f"Target hash mismatch for {target_slug!r}: manifest has {manifest_hash[:12]}, "
                    f"target_specs.json has {spec_hash[:12]}."
                )
            manifest_seq = str(design.get("sequence") or "").strip()
            if manifest_seq and spec.get("sequence") and manifest_seq != str(spec["sequence"]).strip():
                raise BenchmarkHoldError(
                    f"Target sequence mismatch between manifest and target_specs.json for {target_slug!r}."
                )
    elif require_reciprocal_swap:
        raise BenchmarkHoldError("Reciprocal swap design is missing required `target_slug`.")

    try:
        validate_target_design_invariants(design)
    except (AssertionError, ValueError) as exc:
        raise BenchmarkHoldError(f"Design failed data-hygiene invariants: {exc}") from exc

    pb = design.get("protein_blind_pre_fold_check")
    if not isinstance(pb, dict):
        raise BenchmarkHoldError(
            "Refusing to fold design without mandatory `protein_blind_pre_fold_check` diagnostic."
        )
    if pb.get("shortcut_warning") is not False:
        raise BenchmarkHoldError(
            f"Refusing to fold design with protein-blind shortcut warning: "
            f"roc_auc={pb.get('roc_auc')}, shortcut_warning={pb.get('shortcut_warning')!r}."
        )
    pb_auc_val = _extract_finite_auc(pb.get("roc_auc"))
    if pb_auc_val > max_protein_blind_auc:
        raise BenchmarkHoldError(
            f"Refusing to fold design whose protein-blind ROC-AUC ({pb_auc_val:.3f}) exceeds cap ({max_protein_blind_auc:.2f})."
        )

    # Re-verify compound-level structure/InChIKey integrity, same-assay provenance, and reciprocal swap controls!
    ra_compounds = list((design.get("regime_a") or {}).get("compounds") or [])
    rb_compounds: list[dict[str, Any]] = []
    for pair in design.get("regime_b_pairs") or []:
        if isinstance(pair, dict):
            if isinstance(pair.get("active"), dict):
                rb_compounds.append(pair["active"])
            if isinstance(pair.get("inactive"), dict):
                rb_compounds.append(pair["inactive"])
    all_compounds = ra_compounds + rb_compounds

    for idx, comp in enumerate(all_compounds):
        smi = str(comp.get("smiles") or "").strip()
        claimed_ik = str(comp.get("inchikey") or "").strip()
        if not smi or not claimed_ik:
            raise BenchmarkHoldError(f"Compound #{idx} missing required `smiles` or `inchikey`.")
        try:
            _, _, computed_ik, _ = standardize_single_api_parent(smi)
        except ValueError as exc:
            raise BenchmarkHoldError(f"Compound #{idx} has invalid or multi-API SMILES: {exc}") from exc
        if computed_ik != claimed_ik:
            raise BenchmarkHoldError(
                f"Compound #{idx} structure/InChIKey mismatch: smiles resolves to {computed_ik}, "
                f"but manifest claims {claimed_ik}."
            )

    primary_aid = design.get("primary_pubchem_aid")
    is_same_assay_design = require_reciprocal_swap or any(
        str(c.get("source_family") or "") == "same_assay_qhts" for c in all_compounds if isinstance(c, dict)
    )
    if is_same_assay_design and primary_aid is not None:
        expected_source = f"pubchem_aid{int(primary_aid)}"
        for idx, comp in enumerate(all_compounds):
            src = str(comp.get("source") or "").strip()
            if src != expected_source:
                raise BenchmarkHoldError(
                    f"Same-assay source mismatch on compound #{idx} ({comp.get('inchikey')}): "
                    f"expected {expected_source!r}, got {src!r}."
                )

    is_reciprocal_swap = require_reciprocal_swap or bool(design.get("reciprocal_control_target")) or any(
        "aid894_15pgdh_status" in c for c in all_compounds if isinstance(c, dict)
    )
    if is_reciprocal_swap:
        if require_reciprocal_swap and not str(design.get("reciprocal_control_target") or "").strip():
            raise BenchmarkHoldError(
                "Reciprocal swap design missing required `reciprocal_control_target` attestation."
            )
        for idx, comp in enumerate(all_compounds):
            st894 = str(comp.get("aid894_15pgdh_status") or "").strip().upper()
            if st894 not in ("CLEAN_INACTIVE", "INACTIVE"):
                raise BenchmarkHoldError(
                    f"Reciprocal swap invariant violated on compound #{idx} ({comp.get('inchikey')}): "
                    f"aid894_15pgdh_status={comp.get('aid894_15pgdh_status')!r} (must be CLEAN_INACTIVE/INACTIVE)."
                )
            raw_pdb = comp.get("max_pdb_tanimoto")
            if raw_pdb is None or isinstance(raw_pdb, bool):
                raise BenchmarkHoldError(
                    f"Reciprocal swap invariant violated on compound #{idx} ({comp.get('inchikey')}): "
                    "missing `max_pdb_tanimoto`."
                )
            try:
                pdb_sim = float(raw_pdb)
            except (TypeError, ValueError) as exc:
                raise BenchmarkHoldError(
                    f"Reciprocal swap invariant violated on compound #{idx}: non-numeric max_pdb_tanimoto={raw_pdb!r}."
                ) from exc
            if not math.isfinite(pdb_sim) or not (0.0 <= pdb_sim < max_reciprocal_pdb_tanimoto):
                raise BenchmarkHoldError(
                    f"Reciprocal swap PDB novelty invariant violated on compound #{idx} ({comp.get('inchikey')}): "
                    f"max_pdb_tanimoto={pdb_sim!r} (required 0.0 <= sim < {max_reciprocal_pdb_tanimoto:.2f})."
                )
    return design


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_TRANSIENT_ERR_MARKERS: tuple[str, ...] = (
    "timeout",
    "timed out",
    "temporar",
    "connection reset",
    "connection refused",
    "connection aborted",
    "out of memory",
    "cuda error",
    "resource temporarily",
    "try again",
    "busy",
    "unavailable",
    "is not available",
    "not found",
    "killed",
    "no space left",
    "exited with code -9",
    "exited with code 137",
    "exited with code -15",
    "permission denied",
    "too many open files",
    "i/o error",
    "rate limit",
    "http 429",
    "http 502",
    "http 503",
    "http 504",
    "missing or non-finite",
    "mismatched primary_score_key",
    "mismatched prediction attribution",
)
_IGNORED_EXTRA_PARAM_KEYS: frozenset[str] = frozenset(
    {"candidate_id", "candidate_identifiers", "uniprot_id"}
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_score(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(float(val))
    )


def _normalize_backend_settings(backend_obj: Any) -> dict[str, Any]:
    if backend_obj is None:
        return {}
    settings: dict[str, Any] = {}
    for attr in ("accelerator", "devices", "no_kernels", "allow_rigid_fallback", "use_msa_server", "scores_file_sha256"):
        if hasattr(backend_obj, attr):
            val = getattr(backend_obj, attr)
            if isinstance(val, (bool, int, float, str)) or val is None:
                if attr == "accelerator" and isinstance(val, str):
                    val = val.strip().lower()
                settings[attr] = val
    caps = getattr(backend_obj, "capabilities", None)
    if caps is not None:
        dps = getattr(caps, "default_primary_score", None)
        sdir = getattr(caps, "score_direction", None)
        if isinstance(dps, str):
            settings["default_primary_score"] = dps
        if isinstance(sdir, str):
            settings["score_direction"] = sdir
    return settings


_DEFAULT_LEGACY_BOLTZ_SETTINGS: dict[str, Any] = {
    "accelerator": "gpu",
    "devices": 1,
    "no_kernels": None,
    "default_primary_score": "affinity_probability",
    "score_direction": "higher_is_better",
}


def _hash_msa_path(mp: Path) -> dict[str, Any] | None:
    if mp.is_file():
        return {"sha256": _sha256_file(mp)}
    if mp.is_dir():
        entries = [
            (p.relative_to(mp).as_posix(), _sha256_file(p))
            for p in sorted(mp.rglob("*"))
            if p.is_file()
        ]
        digest = hashlib.sha256(
            json.dumps(entries, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        return {"dir_sha256": digest}
    return None


def _has_explicit_alignment(
    *,
    msa_path: Path | None,
    protein_chains: list[dict[str, Any]] | None,
    target_slug: str,
    target_hash: str,
) -> bool:
    """Return True when the request supplies an explicit global or chain-specific alignment."""
    if msa_path is not None:
        if msa_path.exists():
            return True
        try:
            if msa_path.resolve() != default_msa_path(target_slug, target_hash).resolve():
                return True
        except OSError:
            return True
    for ch in protein_chains or ():
        if isinstance(ch, dict):
            raw_ch_msa = ch.get("msa") or ch.get("msa_path")
            if raw_ch_msa is not None and str(raw_ch_msa).strip():
                return True
    return False


def _can_use_legacy_fold_fallback(
    *,
    backend_name: str,
    target_slug: str,
    target_hash: str,
    msa_path: Path | None,
    protein_chains: list[dict[str, Any]] | None,
    ligand_chain_id: str,
    default_ligand_chain_id: str,
    receptor_path: Path | None,
    pocket_center: tuple[float, float, float] | None,
    pocket_box_size: tuple[float, float, float] | None,
    extra_params: dict[str, Any] | None,
    backend_settings: dict[str, Any],
) -> bool:
    """Permit hashless legacy Boltz-2 fallback only for unmodified default monomer requests."""
    if backend_name != "boltz2":
        return False
    if receptor_path is not None or pocket_center is not None or pocket_box_size is not None:
        return False
    if _has_explicit_alignment(
        msa_path=msa_path,
        protein_chains=protein_chains,
        target_slug=target_slug,
        target_hash=target_hash,
    ):
        return False
    if protein_chains:
        return False
    if ligand_chain_id != default_ligand_chain_id:
        return False
    eff_extra = {
        k: v
        for k, v in (extra_params or {}).items()
        if k not in _IGNORED_EXTRA_PARAM_KEYS
    }
    if eff_extra:
        return False
    return not any(
        k not in _DEFAULT_LEGACY_BOLTZ_SETTINGS
        or backend_settings[k] != _DEFAULT_LEGACY_BOLTZ_SETTINGS[k]
        for k in backend_settings
    )


def compute_request_hash(
    *,
    target_slug: str,
    target_hash: str,
    sequence: str,
    protein_chains: list[dict[str, Any]] | None,
    cofactors: list[dict[str, str]] | None,
    inchikey: str,
    canonical_smiles: str,
    backend_name: str,
    model_version: str,
    preset: str,
    ligand_chain_id: str,
    msa_path: Path | str | None = None,
    receptor_path: Path | str | None = None,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_box_size: tuple[float, float, float] | None = None,
    extra_params: dict[str, Any] | None = None,
    backend_settings: dict[str, Any] | None = None,
) -> str:
    """Compute a canonical SHA-256 fingerprint for an effective prediction request."""
    msa_fp: dict[str, Any] | None = None
    if msa_path is not None and str(msa_path).strip():
        msa_fp = _hash_msa_path(Path(msa_path))

    receptor_fp: dict[str, Any] | None = None
    if receptor_path is not None and str(receptor_path).strip():
        rp = Path(receptor_path)
        if rp.is_file():
            receptor_fp = {"sha256": _sha256_file(rp)}
        else:
            receptor_fp = {"missing_path": str(rp.resolve())}

    eff_extra = {
        k: v
        for k, v in (extra_params or {}).items()
        if k not in _IGNORED_EXTRA_PARAM_KEYS
    }
    norm_cofs = [
        {"chain_id": str(c.get("chain_id") or ""), "ccd": str(c.get("ccd") or "").strip().upper()}
        for c in (cofactors or [])
    ]
    norm_chains: list[dict[str, Any]] | None = None
    if protein_chains:
        norm_chains = []
        for ch in protein_chains:
            raw_ch_msa = ch.get("msa") or ch.get("msa_path")
            ch_msa_fp: dict[str, Any] | None = None
            if raw_ch_msa is not None and str(raw_ch_msa).strip():
                ch_msa_fp = _hash_msa_path(Path(raw_ch_msa))
                if ch_msa_fp is None:
                    ch_msa_fp = {"path": str(raw_ch_msa).strip()}
            norm_chains.append(
                {
                    "id": str(ch.get("id") or ch.get("chain_id") or ""),
                    "sequence_sha256": hashlib.sha256(str(ch.get("sequence") or "").encode("utf-8")).hexdigest(),
                    "msa": ch_msa_fp,
                }
            )
    payload = {
        "target_slug": target_slug,
        "target_hash": target_hash,
        "sequence_sha256": hashlib.sha256((sequence or "").encode("utf-8")).hexdigest(),
        "protein_chains": norm_chains,
        "cofactors": norm_cofs,
        "inchikey": inchikey.strip().upper(),
        "canonical_smiles": canonical_smiles.strip(),
        "backend_name": backend_name,
        "model_version": model_version,
        "preset": preset,
        "ligand_chain_id": ligand_chain_id,
        "msa": msa_fp,
        "receptor": receptor_fp,
        "pocket_center": [round(float(x), 6) for x in pocket_center] if pocket_center is not None else None,
        "pocket_box_size": [round(float(x), 6) for x in pocket_box_size] if pocket_box_size is not None else None,
        "extra_params": eff_extra,
        "backend_settings": backend_settings or {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_transient_prediction_error(exc: Exception) -> bool:
    """Return True when a backend error should be retried instead of cached as a permanent failure."""
    if isinstance(exc, (TimeoutError, FileNotFoundError)):
        return True
    if isinstance(exc, OSError) and exc.errno in (
        errno.EAGAIN,
        errno.EBUSY,
        errno.EINTR,
        errno.ETIMEDOUT,
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ENOMEM,
        errno.ENOSPC,
        errno.EIO,
        errno.EACCES,
        errno.EMFILE,
        errno.ENFILE,
    ):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(tok in msg for tok in _TRANSIENT_ERR_MARKERS)
    return False


def compute_target_hash(
    *,
    target_slug: str,
    sequence: str,
    cofactors: list[dict[str, str] | str] | None = None,
    explicit_hash: str | None = None,
) -> str:
    """Compute canonical target_hash compatible with cached graveyard.db rows."""
    if explicit_hash:
        return explicit_hash
    if not cofactors:
        return hashlib.sha256(sequence.encode("utf-8")).hexdigest()
    cof_codes = [
        (str(c["ccd"]) if isinstance(c, dict) else str(c)).strip().upper()
        for c in cofactors
        if (c.get("ccd") if isinstance(c, dict) else str(c).strip())
    ]
    if not cof_codes:
        return hashlib.sha256(sequence.encode("utf-8")).hexdigest()
    cof_tag = "+".join(cof_codes)
    return hashlib.sha256(f"{target_slug}:{cof_tag}:{sequence}".encode()).hexdigest()


def prune_transient_boltz_scratch(min_free_gib: float = MIN_FREE_DISK_GIB) -> dict[str, Any]:
    """Prune transient Boltz intermediate pickle/msa scratch files if disk drops below threshold.

    NEVER deletes `.cif` structures, `confidence_*.json`, or `affinity_*.json`.
    """
    before = free_disk_gib()
    if before >= min_free_gib:
        return {"pruned": False, "free_gib_before": round(before, 2), "free_gib_after": round(before, 2), "files_removed": 0}

    removed = 0
    for scratch_root in (BOLTZ_OUT_ROOT, MODEL_RUNS_ROOT / "boltz2"):
        if not scratch_root.exists():
            continue
        for pattern in ("processed", "msa", "*.npz", "*.pkl"):
            for p in scratch_root.rglob(pattern):
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                        removed += 1
                    elif p.is_file():
                        p.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    removed += 0
    after = free_disk_gib()
    return {
        "pruned": True,
        "free_gib_before": round(before, 2),
        "free_gib_after": round(after, 2),
        "files_removed": removed,
    }


def _sanitize_cached_msa(raw_a3m: Path, dest_a3m: Path) -> Path | None:
    """Copy a Boltz-generated .a3m MSA into data/msas/, stripping NUL bytes, comment headers, and blank lines."""
    if not raw_a3m.exists():
        return None
    dest_a3m.parent.mkdir(parents=True, exist_ok=True)
    text = raw_a3m.read_text(encoding="utf-8", errors="ignore").replace("\x00", "")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 2:
        return None
    dest_a3m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest_a3m


def _recover_disk_boltz_output(
    *,
    target_slug: str,
    target_hash: str,
    inchikey: str,
    canonical_smiles: str,
    model_version: str,
    preset: str,
    binder_chain_index: int,
    protein_chain_indices: Sequence[int] | None = None,
    request_hash: str | None = None,
    allow_legacy_fallback: bool = True,
) -> dict[str, Any] | None:
    """Recover an already-completed Boltz-2 run from disk ONLY when a matching provenance attestation exists.

    Checks ``DATA_DIR / 'model_runs' / 'boltz2' / <request_hash[:16]>`` first and falls back
    read-only to unscoped ``model_runs/boltz2`` and legacy ``BOLTZ_OUT_ROOT`` only when
    ``allow_legacy_fallback`` is True. Refuses to import unattested or stale-hash disk artifacts.
    """
    roots: list[Path] = []
    if request_hash:
        roots.extend(
            [
                MODEL_RUNS_ROOT / "boltz2" / request_hash[:16],
                BOLTZ_OUT_ROOT / request_hash[:16],
            ]
        )
    if allow_legacy_fallback:
        roots.extend([MODEL_RUNS_ROOT / "boltz2", BOLTZ_OUT_ROOT])
    for root in roots:
        run_dir = root / f"{target_slug}_{inchikey}_{preset}"
        out_dir = run_dir / "out"
        att_path = run_dir / "litmus_provenance.json"
        if not out_dir.exists() or not att_path.exists():
            continue
        try:
            att = json.loads(att_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(att, dict):
            continue
        if (
            att.get("target_slug") != target_slug
            or att.get("target_hash") != target_hash
            or att.get("inchikey") != inchikey
            or att.get("canonical_smiles") != canonical_smiles
            or att.get("model_version") != model_version
            or att.get("preset") != preset
        ):
            continue
        att_backend = att.get("backend_name")
        if att_backend is not None and att_backend != "boltz2":
            continue
        raw_att_hash = att.get("request_hash")
        if raw_att_hash is None:
            att_req_hash = None
        elif isinstance(raw_att_hash, str) and raw_att_hash.strip():
            att_req_hash = raw_att_hash.strip()
        else:
            continue
        if request_hash is not None:
            if att_req_hash is not None:
                if att_req_hash != request_hash:
                    continue
            elif not allow_legacy_fallback:
                continue
        cifs = sorted(out_dir.rglob("*_model_0.cif"))
        if not cifs:
            continue
        affs = sorted(out_dir.rglob("affinity_*.json"))
        confs = sorted(out_dir.rglob("confidence_*_model_0.json"))
        if not affs or not confs:
            continue
        try:
            aff_data = json.loads(affs[0].read_text(encoding="utf-8"))
            conf_data = json.loads(confs[0].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(aff_data, dict) or not isinstance(conf_data, dict):
            continue
        val, prob = extract_affinity_metrics(aff_data)
        if prob is None:
            continue
        conf_details = extract_confidence_details(
            conf_data,
            binder_chain_index=binder_chain_index,
            protein_chain_indices=protein_chain_indices,
        )
        pose_str = str(cifs[0])
        scores: dict[str, float] = {"affinity_probability": prob}
        if val is not None:
            scores["affinity_pred_value"] = val
        if conf_details["iptm"] is not None:
            scores["iptm"] = conf_details["iptm"]
        if conf_details["plddt_ligand"] is not None:
            scores["plddt_ligand"] = conf_details["plddt_ligand"]
        return {
            "backend_name": "boltz2",
            "request_hash": att_req_hash,
            "cif_path": pose_str,
            "pose_path": pose_str,
            "primary_score": prob,
            "primary_score_key": "affinity_probability",
            "score_direction": "higher_is_better",
            "scores_json": json.dumps(scores),
            "affinity_probability": prob,
            "affinity_pred_value": val,
            "iptm": conf_details["iptm"],
            "plddt_ligand": conf_details["plddt_ligand"],
            "confidence_json": conf_data,
            "source_db": "disk_recovery",
            "run_id": att.get("run_id"),
            "first_folded_at_utc": att.get("first_folded_at_utc"),
        }
    return None


_PREDICTED_PLDDT_BACKENDS: frozenset[str] = frozenset({"boltz2", "chai1", "protenix"})
_CIF_POSE_SUFFIXES: tuple[str, ...] = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
_PDB_POSE_SUFFIXES: tuple[str, ...] = (".pdb", ".pdb.gz", ".ent")
_COMPLEX_POSE_SUFFIXES: tuple[str, ...] = _CIF_POSE_SUFFIXES + _PDB_POSE_SUFFIXES


def _read_cached_site_resnums(geom: dict[str, Any]) -> tuple[bool, list[int] | None]:
    """Return `(is_valid, value)` for `geom['active_site_resnums_evaluated']`."""
    raw = geom["active_site_resnums_evaluated"]
    if raw is None:
        return True, None
    if not isinstance(raw, list):
        return False, None
    parsed: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return False, None
        parsed.append(item)
    if parsed != sorted(set(parsed)):
        return False, None
    return True, parsed


def _has_recorded_active_site_contacts(geom: dict[str, Any]) -> bool:
    if geom.get("active_site_hbonds") not in (None, 0):
        return True
    if geom.get("active_site_heavy_contacts_4a") not in (None, 0):
        return True
    if geom.get("active_site_residues_contacted"):
        return True
    raw_hbonds = geom.get("hbonds")
    if isinstance(raw_hbonds, list):
        for hb in raw_hbonds:
            if isinstance(hb, dict) and hb.get("in_active_site"):
                return True
    return False


def _needs_pose_geometry_recompute(
    geom: dict[str, Any],
    requested_site_resnums: list[int] | None,
) -> bool:
    """Return True when cached complex pose geometry is missing or stale for `requested_site_resnums`."""
    if geom.get("geometry_status") == "skipped_pdb_geometry":
        return False
    if "total_hbonds" not in geom:
        return True
    if "active_site_resnums_evaluated" in geom:
        valid, stored_site = _read_cached_site_resnums(geom)
        if not valid:
            return True
        return stored_site != requested_site_resnums
    if requested_site_resnums is not None:
        return True
    return _has_recorded_active_site_contacts(geom)


def _evaluate_pose_geometry_safe(
    pose_path: Path | None,
    canonical_smiles: str,
    *,
    ligand_chain_id: str | None,
    cofactor_chain_ids: tuple[str, ...],
    active_site_resnums: Iterable[int] | None,
    b_factor_is_plddt: bool = False,
) -> tuple[dict[str, Any], float | None, float | None, float | None]:
    """Analyze 3D binding geometry across ``.cif``, ``.pdb``, and ``.sdf`` poses gracefully."""
    evaluated_site = normalize_active_site_resnums(active_site_resnums)
    if pose_path is None:
        return (
            {
                "pose_format": None,
                "geometry_status": "no_pose_file",
                "geometry_note": "Score-only prediction imported without a 3D pose file.",
            },
            None,
            None,
            None,
        )

    low_name = pose_path.name.lower()
    if low_name.endswith((".sdf", ".sdf.gz")):
        strain_local: float | None = None
        strain_global: float | None = None
        try:
            import gzip

            from rdkit import Chem

            opener = gzip.open if low_name.endswith(".gz") else open
            with opener(pose_path, "rb") as fh:
                for mol in Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True):
                    if mol is not None and mol.GetNumConformers() > 0:
                        st = compute_pose_strain(mol, n_conformers=25, random_seed=42)
                        strain_local = round(float(st.delta_e_local_kcal), 2)
                        strain_global = round(float(st.delta_e_global_kcal), 2)
                        break
        except (OSError, ValueError, RuntimeError):
            strain_local = None
            strain_global = None
        return (
            {
                "pose_format": "sdf",
                "geometry_status": "skipped_ligand_only_sdf",
                "geometry_note": (
                    "Protein-ligand H-bond geometry requires a co-folded complex (.cif/.pdb); "
                    "skipped complex contact analysis for ligand-only .sdf pose."
                ),
            },
            None,
            strain_local,
            strain_global,
        )

    if low_name.endswith(_PDB_POSE_SUFFIXES):
        try:
            gs = analyze_cif_binding_geometry(
                str(pose_path),
                canonical_smiles,
                ligand_chain_id=ligand_chain_id,
                cofactor_chain_ids=cofactor_chain_ids,
                active_site_resnums=evaluated_site,
                b_factor_is_plddt=b_factor_is_plddt,
            )
            geom_dict = dict(gs.model_dump())
            geom_dict["active_site_resnums_evaluated"] = evaluated_site
            return geom_dict, gs.ligand_plddt, gs.strain_local_kcal, gs.strain_global_kcal
        except (ValueError, RuntimeError) as exc:
            return (
                {
                    "pose_format": "pdb",
                    "geometry_status": "skipped_pdb_geometry",
                    "geometry_note": f"Complex geometry analysis deferred for .pdb pose: {str(exc)[:240]}",
                },
                None,
                None,
                None,
            )

    gs = analyze_cif_binding_geometry(
        str(pose_path),
        canonical_smiles,
        ligand_chain_id=ligand_chain_id,
        cofactor_chain_ids=cofactor_chain_ids,
        active_site_resnums=evaluated_site,
        b_factor_is_plddt=b_factor_is_plddt,
    )
    geom_dict = dict(gs.model_dump())
    geom_dict["active_site_resnums_evaluated"] = evaluated_site
    return geom_dict, gs.ligand_plddt, gs.strain_local_kcal, gs.strain_global_kcal


def _resolve_fold_backend_context(
    *,
    backend: StructureBackend | str,
    backend_kwargs: dict[str, Any] | None,
    runner: LocalBoltzMPSRunner | None,
) -> tuple[StructureBackend | None, str, str, str, ScoreDirection, Path, dict[str, Any]]:
    if runner is not None:
        inner_backend = getattr(runner, "_backend", None)
        settings = _normalize_backend_settings(inner_backend) or _normalize_backend_settings(runner)
        return (
            None,
            "boltz2",
            str(getattr(runner, "model_version", BOLTZ_MODEL_VERSION)),
            "affinity_probability",
            "higher_is_better",
            BOLTZ_OUT_ROOT,
            settings,
        )
    backend_obj = (
        get_backend(backend, **(backend_kwargs or {})) if isinstance(backend, str) else backend
    )
    bname = backend_obj.name
    return (
        backend_obj,
        bname,
        backend_obj.model_version,
        backend_obj.capabilities.default_primary_score,
        backend_obj.capabilities.score_direction,
        MODEL_RUNS_ROOT / bname,
        _normalize_backend_settings(backend_obj),
    )


def _try_reuse_cached_fold(
    cached: dict[str, Any],
    *,
    target_slug: str,
    target_hash: str,
    inchikey: str,
    canonical_smiles: str,
    model_version: str,
    preset: str,
    backend_name: str,
    default_primary_key: str,
    default_direction: ScoreDirection,
    ligand_chain_id: str,
    cof_chain_ids: tuple[str, ...],
    requested_site_resnums: list[int] | None,
    run_id: str | None,
    cache: LitmusCache,
) -> dict[str, Any] | None:
    if str(cached.get("source_db") or "").endswith("_failed"):
        cached_geom_raw = cached.get("geometry_json")
        geom_corrupt = False
        if isinstance(cached_geom_raw, str):
            try:
                parsed_failed_geom = json.loads(cached_geom_raw)
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed_failed_geom = None
                geom_corrupt = True
            if isinstance(parsed_failed_geom, dict):
                cached_geom = parsed_failed_geom
            else:
                cached_geom = {}
                geom_corrupt = True
        elif isinstance(cached.get("geometry"), dict):
            cached_geom = dict(cached["geometry"])
        else:
            cached_geom = {}
        cached_err_txt = str(cached_geom.get("fold_error") or "").lower()
        is_cached_transient = geom_corrupt or bool(cached_geom.get("transient")) or any(
            tok in cached_err_txt for tok in _TRANSIENT_ERR_MARKERS
        )
        if is_cached_transient:
            return None
        raw_cached_req = cached.get("request_hash")
        stored_req_hash = (
            raw_cached_req.strip()
            if isinstance(raw_cached_req, str) and raw_cached_req.strip()
            else None
        )
        cached["geometry"] = cached_geom
        cached["smiles"] = canonical_smiles
        cached["execution_status"] = "failed"
        cached["request_hash"] = stored_req_hash
        cached["first_folded_at_utc"] = cached.get("first_folded_at_utc") or cached.get("created_at")
        cached["run_id"] = cached.get("run_id")
        cached["invocation_run_id"] = run_id
        cached["was_cached_in_this_invocation"] = True
        return cached

    raw_stored_pose = cached.get("pose_path") or cached.get("cif_path")
    cached_pose_resolved = resolve_repo_path(raw_stored_pose) if raw_stored_pose else None
    has_valid_pose = cached_pose_resolved is not None and cached_pose_resolved.exists()
    cached_pkey = cached.get("primary_score_key")
    raw_cached_primary = (
        cached.get("primary_score")
        if cached.get("primary_score") is not None
        else (
            cached.get("affinity_probability")
            if backend_name == "boltz2" and cached_pkey in (None, "affinity_probability")
            else None
        )
    )
    cached_primary = float(raw_cached_primary) if _is_finite_score(raw_cached_primary) else None
    key_ok = cached_pkey is None or cached_pkey == default_primary_key
    if not (has_valid_pose and cached_primary is not None and key_ok):
        return None

    rel_pose = relativize_repo_path(cached_pose_resolved) if cached_pose_resolved else None
    low_rel_pose = rel_pose.lower() if rel_pose else ""
    is_cif_pose = bool(low_rel_pose.endswith(_CIF_POSE_SUFFIXES))
    is_complex_pose = bool(low_rel_pose.endswith(_COMPLEX_POSE_SUFFIXES))
    rel_cif = rel_pose if is_cif_pose else cached.get("cif_path")
    first_folded_at = cached.get("first_folded_at_utc")
    orig_run_id = cached.get("run_id")
    raw_cached_req = cached.get("request_hash")
    stored_req_hash = (
        raw_cached_req.strip()
        if isinstance(raw_cached_req, str) and raw_cached_req.strip()
        else None
    )
    geom_raw = cached.get("geometry_json")
    geom: dict[str, Any] = {}
    if isinstance(geom_raw, str) and geom_raw.strip() not in ("", "{}"):
        try:
            parsed_geom = json.loads(geom_raw)
            geom = parsed_geom if isinstance(parsed_geom, dict) else {}
        except (json.JSONDecodeError, TypeError, ValueError):
            geom = {}

    needs_pose_enrichment = (
        has_valid_pose
        and is_complex_pose
        and _needs_pose_geometry_recompute(geom, requested_site_resnums)
    )
    if needs_pose_enrichment and cached_pose_resolved is not None:
        eff_backend = str(cached.get("backend_name") or backend_name)
        geom, g_plddt, g_s_loc, g_s_glob = _evaluate_pose_geometry_safe(
            cached_pose_resolved,
            canonical_smiles,
            ligand_chain_id=ligand_chain_id,
            cofactor_chain_ids=cof_chain_ids,
            active_site_resnums=requested_site_resnums,
            b_factor_is_plddt=(eff_backend in _PREDICTED_PLDDT_BACKENDS),
        )
        rec = {
            "target_slug": target_slug,
            "target_hash": target_hash,
            "inchikey": inchikey,
            "model_version": model_version,
            "preset": preset,
            "smiles": canonical_smiles,
            "backend_name": cached.get("backend_name") or backend_name,
            "request_hash": stored_req_hash,
            "pose_path": rel_pose,
            "cif_path": rel_cif,
            "primary_score": cached_primary,
            "primary_score_key": cached_pkey or default_primary_key,
            "score_direction": cached.get("score_direction") or default_direction,
            "scores_json": cached.get("scores_json"),
            "affinity_probability": cached.get("affinity_probability"),
            "affinity_pred_value": cached.get("affinity_pred_value"),
            "iptm": cached.get("iptm"),
            "plddt_ligand": g_plddt if g_plddt is not None else cached.get("plddt_ligand"),
            "strain_local_kcal": g_s_loc if g_s_loc is not None else cached.get("strain_local_kcal"),
            "strain_global_kcal": g_s_glob if g_s_glob is not None else cached.get("strain_global_kcal"),
            "geometry": geom,
            "confidence": cached.get("confidence_json") or {},
            "wall_clock_sec": cached.get("wall_clock_sec"),
            "peak_rss_mb": cached.get("peak_rss_mb"),
            "source_db": cached.get("source_db", "litmus_bio"),
            "execution_status": "reused_cache",
            "first_folded_at_utc": first_folded_at,
            "run_id": orig_run_id,
            "invocation_run_id": run_id,
            "was_cached_in_this_invocation": True,
        }
        try:
            cache.save_fold(rec)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            ro_access = (
                not os.access(cache.db_path, os.W_OK)
                or not os.access(cache.db_path.parent, os.W_OK)
            )
            if not ("readonly" in msg or ("unable to open" in msg and ro_access)):
                raise
        return rec

    cached["pose_path"] = rel_pose
    cached["cif_path"] = rel_cif
    cached["backend_name"] = cached.get("backend_name") or backend_name
    cached["request_hash"] = stored_req_hash
    cached["primary_score"] = cached_primary
    cached["primary_score_key"] = cached_pkey or default_primary_key
    cached["score_direction"] = cached.get("score_direction") or default_direction
    cached["geometry"] = geom
    cached["smiles"] = canonical_smiles
    cached["execution_status"] = "reused_cache"
    cached["first_folded_at_utc"] = first_folded_at
    cached["run_id"] = orig_run_id
    cached["invocation_run_id"] = run_id
    cached["was_cached_in_this_invocation"] = True
    return cached


def _execute_fresh_fold_request(
    *,
    runner: LocalBoltzMPSRunner | None,
    backend_obj: StructureBackend | None,
    backend_name: str,
    model_version: str,
    default_primary_key: str,
    default_direction: ScoreDirection,
    target_slug: str,
    target_hash: str,
    sequence: str,
    protein_chains: list[dict[str, Any]] | None,
    inchikey: str,
    canonical_smiles: str,
    preset: str,
    out_root: Path,
    msa_path_obj: Path | None,
    cofactors: list[dict[str, str]],
    ligand_chain_id: str,
    receptor_path_obj: Path | None,
    pocket_center: tuple[float, float, float] | None,
    pocket_box_size: tuple[float, float, float] | None,
    extra_params: dict[str, Any] | None,
) -> dict[str, Any]:
    if runner is not None:
        legacy_req = CoFoldRequest(
            target_slug=target_slug,
            target_hash=target_hash,
            protein_sequence=sequence,
            protein_chains=protein_chains,
            inchikey=inchikey,
            ligand_smiles=canonical_smiles,
            preset=preset,  # type: ignore[arg-type]
            output_dir=out_root,
            msa_path=msa_path_obj if (msa_path_obj and msa_path_obj.exists()) else None,
            cofactors=cofactors,
            ligand_chain_id=ligand_chain_id,
        )
        legacy_res = runner.cofold(legacy_req)
        scores_payload: dict[str, Any] = {}
        for k, v in (
            ("affinity_probability", legacy_res.affinity_probability),
            ("affinity_pred_value", legacy_res.affinity_pred_value),
            ("iptm", legacy_res.iptm),
            ("plddt_ligand", legacy_res.plddt_ligand),
        ):
            if v is not None:
                scores_payload[k] = v
        out: dict[str, Any] = {
            "pose_out": legacy_res.cif_path,
            "gen_msa_out": legacy_res.generated_msa_path,
            "aff_prob": legacy_res.affinity_probability,
            "aff_val": legacy_res.affinity_pred_value,
            "iptm_val": legacy_res.iptm,
            "plddt_val": legacy_res.plddt_ligand,
            "scores_payload": scores_payload,
            "pred_warnings": [],
            "raw_metrics_out": {},
            "primary_score": legacy_res.affinity_probability,
            "primary_key": default_primary_key,
            "score_dir": default_direction,
            "conf_payload": getattr(legacy_res, "confidence_json", None) or {},
            "wall_sec": float(legacy_res.wall_clock_sec),
            "peak_rss": legacy_res.peak_rss_mb,
        }
    else:
        assert backend_obj is not None
        pred_req = PredictionRequest(
            target_slug=target_slug,
            target_hash=target_hash,
            protein_sequence=sequence,
            protein_chains=protein_chains,
            inchikey=inchikey,
            ligand_smiles=canonical_smiles,
            preset=preset,  # type: ignore[arg-type]
            msa_path=msa_path_obj if (msa_path_obj and msa_path_obj.exists()) else None,
            cofactors=cofactors,
            ligand_chain_id=ligand_chain_id,
            receptor_path=receptor_path_obj,
            pocket_center=pocket_center,
            pocket_box_size=pocket_box_size,
            output_dir=out_root,
            extra_params=dict(extra_params or {}),
        )
        pred_res = backend_obj.predict(pred_req)
        mismatches: list[str] = []
        if str(pred_res.target_hash) != str(target_hash):
            mismatches.append(f"target_hash={pred_res.target_hash!r} != {target_hash!r}")
        if str(pred_res.inchikey).strip().upper() != inchikey.strip().upper():
            mismatches.append(f"inchikey={pred_res.inchikey!r} != {inchikey!r}")
        if str(pred_res.backend) != str(backend_name):
            mismatches.append(f"backend={pred_res.backend!r} != {backend_name!r}")
        if str(pred_res.model_version) != str(model_version):
            mismatches.append(f"model_version={pred_res.model_version!r} != {model_version!r}")
        if str(pred_res.preset) != str(preset):
            mismatches.append(f"preset={pred_res.preset!r} != {preset!r}")
        if str(pred_res.score_direction) != str(default_direction):
            mismatches.append(f"score_direction={pred_res.score_direction!r} != {default_direction!r}")
        if mismatches:
            raise RuntimeError(
                f"Backend {backend_name!r} returned mismatched prediction attribution: "
                + "; ".join(mismatches)
            )
        scores_payload = dict(pred_res.scores)
        pred_warnings = list(pred_res.warnings)
        raw_metrics_out = dict(pred_res.raw_metrics or {})
        if raw_metrics_out.get("ligand_prep") is not None:
            scores_payload["_ligand_prep"] = raw_metrics_out["ligand_prep"]
        if pred_warnings:
            scores_payload["_warnings"] = list(pred_warnings)
        out = {
            "pose_out": pred_res.pose_path,
            "gen_msa_out": pred_res.generated_msa_path,
            "aff_prob": pred_res.affinity_probability,
            "aff_val": pred_res.affinity_pred_value,
            "iptm_val": pred_res.iptm,
            "plddt_val": pred_res.plddt_ligand,
            "scores_payload": scores_payload,
            "pred_warnings": pred_warnings,
            "raw_metrics_out": raw_metrics_out,
            "primary_score": pred_res.primary_score,
            "primary_key": pred_res.primary_score_key,
            "score_dir": pred_res.score_direction,
            "conf_payload": dict(raw_metrics_out.get("confidence") or raw_metrics_out or {}),
            "wall_sec": float(pred_res.wall_clock_sec),
            "peak_rss": pred_res.peak_rss_mb,
        }

    primary_score = out["primary_score"]
    primary_key = out["primary_key"]
    if (
        primary_score is None
        or isinstance(primary_score, bool)
        or not math.isfinite(float(primary_score))
    ):
        raise RuntimeError(
            f"Backend {backend_name!r} returned missing or non-finite {default_primary_key!r} "
            f"(got primary_score={primary_score!r}, primary_score_key={primary_key!r})."
        )
    if primary_key != default_primary_key:
        raise RuntimeError(
            f"Backend {backend_name!r} returned mismatched primary_score_key={primary_key!r}; "
            f"expected {default_primary_key!r}."
        )
    return out


def _write_fold_provenance_sidecar(
    *,
    out_root: Path,
    target_slug: str,
    target_hash: str,
    inchikey: str,
    canonical_smiles: str,
    backend_name: str,
    model_version: str,
    preset: str,
    request_hash: str,
    effective_run_id: str,
    folded_now: str,
) -> None:
    try:
        att_dir = out_root / f"{target_slug}_{inchikey}_{preset}"
        att_dir.mkdir(parents=True, exist_ok=True)
        (att_dir / "litmus_provenance.json").write_text(
            json.dumps(
                {
                    "target_slug": target_slug,
                    "target_hash": target_hash,
                    "inchikey": inchikey,
                    "canonical_smiles": canonical_smiles,
                    "backend_name": backend_name,
                    "model_version": model_version,
                    "preset": preset,
                    "request_hash": request_hash,
                    "run_id": effective_run_id,
                    "first_folded_at_utc": folded_now,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def fold_or_reuse_complex(
    *,
    target_slug: str,
    target_hash: str,
    sequence: str,
    inchikey: str,
    canonical_smiles: str,
    cofactors: list[dict[str, str]] | None = None,
    ligand_chain_id: str | None = None,
    msa_path: Path | str | None = None,
    active_site_resnums: Iterable[int] | None = None,
    preset: str = "full",
    backend: StructureBackend | str = "boltz2",
    backend_kwargs: dict[str, Any] | None = None,
    protein_chains: list[dict[str, Any]] | None = None,
    receptor_path: Path | str | None = None,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_box_size: tuple[float, float, float] | None = None,
    extra_params: dict[str, Any] | None = None,
    cache: LitmusCache | None = None,
    runner: LocalBoltzMPSRunner | None = None,
    design_gate: dict[str, Any] | Path | str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Return cached prediction from ``LitmusCache`` or execute using the selected ``StructureBackend``.

    Enforces ``design_gate`` BEFORE any cache read or model execution, isolates cache entries by
    ``(target_hash, inchikey, backend.model_version, preset)``, preserves raw un-negated physical
    scores alongside ``score_direction``, and checks legacy ``boltz_outputs`` read-only on ``boltz2``.
    """
    if design_gate is not None:
        enforce_preflight_guard(design_gate)

    requested_site_resnums = normalize_active_site_resnums(active_site_resnums)
    msa_path_obj = Path(msa_path) if (msa_path is not None and str(msa_path).strip()) else None
    receptor_path_obj = (
        Path(receptor_path)
        if (receptor_path is not None and str(receptor_path).strip())
        else None
    )

    cache = cache or LitmusCache()
    cofactors = cofactors or []
    n_prot = len(protein_chains) if protein_chains else 1
    default_ligand_chain_id = chr(ord("A") + n_prot + len(cofactors))
    if ligand_chain_id is None:
        ligand_chain_id = default_ligand_chain_id
    cof_chain_ids = tuple(c["chain_id"] for c in cofactors)

    (
        backend_obj,
        backend_name,
        model_version,
        default_primary_key,
        default_direction,
        out_root,
        backend_settings,
    ) = _resolve_fold_backend_context(
        backend=backend, backend_kwargs=backend_kwargs, runner=runner
    )

    request_hash = compute_request_hash(
        target_slug=target_slug,
        target_hash=target_hash,
        sequence=sequence,
        protein_chains=protein_chains,
        cofactors=cofactors,
        inchikey=inchikey,
        canonical_smiles=canonical_smiles,
        backend_name=backend_name,
        model_version=model_version,
        preset=preset,
        ligand_chain_id=ligand_chain_id,
        msa_path=msa_path_obj,
        receptor_path=receptor_path_obj,
        pocket_center=pocket_center,
        pocket_box_size=pocket_box_size,
        extra_params=extra_params,
        backend_settings=backend_settings,
    )
    allow_legacy_fallback = _can_use_legacy_fold_fallback(
        backend_name=backend_name,
        target_slug=target_slug,
        target_hash=target_hash,
        msa_path=msa_path_obj,
        protein_chains=protein_chains,
        ligand_chain_id=ligand_chain_id,
        default_ligand_chain_id=default_ligand_chain_id,
        receptor_path=receptor_path_obj,
        pocket_center=pocket_center,
        pocket_box_size=pocket_box_size,
        extra_params=extra_params,
        backend_settings=backend_settings,
    )
    if (runner is None and backend_name != "external") or (
        runner is not None and not allow_legacy_fallback
    ):
        out_root = out_root / request_hash[:16]

    cached = (
        None
        if backend_name == "external"
        else cache.get_cached_fold(
            target_hash=target_hash,
            inchikey=inchikey,
            model_version=model_version,
            preset=preset,
            backend_name=backend_name,
            request_hash=request_hash,
            allow_legacy_fallback=allow_legacy_fallback,
        )
    )
    if cached is None and backend_name == "boltz2":
        cached = _recover_disk_boltz_output(
            target_slug=target_slug,
            target_hash=target_hash,
            inchikey=inchikey,
            canonical_smiles=canonical_smiles,
            model_version=model_version,
            preset=preset,
            binder_chain_index=n_prot + len(cofactors),
            protein_chain_indices=list(range(n_prot)),
            request_hash=request_hash,
            allow_legacy_fallback=allow_legacy_fallback,
        )
    if cached is not None and backend_name != "external":
        reused = _try_reuse_cached_fold(
            cached,
            target_slug=target_slug,
            target_hash=target_hash,
            inchikey=inchikey,
            canonical_smiles=canonical_smiles,
            model_version=model_version,
            preset=preset,
            backend_name=backend_name,
            default_primary_key=default_primary_key,
            default_direction=default_direction,
            ligand_chain_id=ligand_chain_id,
            cof_chain_ids=cof_chain_ids,
            requested_site_resnums=requested_site_resnums,
            run_id=run_id,
            cache=cache,
        )
        if reused is not None:
            return reused

    if backend_name != "external":
        prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)

    fail_source = "boltz_failed" if backend_name == "boltz2" else f"{backend_name}_failed"
    try:
        res = _execute_fresh_fold_request(
            runner=runner, backend_obj=backend_obj, backend_name=backend_name,
            model_version=model_version, default_primary_key=default_primary_key,
            default_direction=default_direction, target_slug=target_slug,
            target_hash=target_hash, sequence=sequence, protein_chains=protein_chains,
            inchikey=inchikey, canonical_smiles=canonical_smiles, preset=preset,
            out_root=out_root, msa_path_obj=msa_path_obj, cofactors=cofactors,
            ligand_chain_id=ligand_chain_id, receptor_path_obj=receptor_path_obj,
            pocket_center=pocket_center, pocket_box_size=pocket_box_size,
            extra_params=extra_params,
        )
    except (RuntimeError, TimeoutError, ValueError, FileNotFoundError, KeyError, OSError) as exc:
        if backend_name == "external" and isinstance(exc, ValueError):
            raise
        return _record_fold_failure(
            cache, exc, target_slug=target_slug, target_hash=target_hash,
            inchikey=inchikey, canonical_smiles=canonical_smiles,
            backend_name=backend_name, model_version=model_version, preset=preset,
            request_hash=request_hash, default_primary_key=default_primary_key,
            default_direction=default_direction, fail_source=fail_source,
        )

    return _finalize_fresh_fold_record(
        cache, res, runner=runner, out_root=out_root, msa_path_obj=msa_path_obj,
        target_slug=target_slug, target_hash=target_hash, inchikey=inchikey,
        canonical_smiles=canonical_smiles, backend_name=backend_name,
        model_version=model_version, preset=preset, request_hash=request_hash,
        ligand_chain_id=ligand_chain_id, cof_chain_ids=cof_chain_ids,
        requested_site_resnums=requested_site_resnums, run_id=run_id,
    )


def _record_fold_failure(
    cache: LitmusCache, exc: Exception, *, target_slug: str, target_hash: str,
    inchikey: str, canonical_smiles: str, backend_name: str, model_version: str,
    preset: str, request_hash: str, default_primary_key: str,
    default_direction: ScoreDirection, fail_source: str,
) -> dict[str, Any]:
    is_transient = _is_transient_prediction_error(exc)
    err_rec = {
        "target_slug": target_slug, "target_hash": target_hash, "inchikey": inchikey,
        "model_version": model_version, "preset": preset, "smiles": canonical_smiles,
        "backend_name": backend_name, "request_hash": request_hash,
        "pose_path": None, "cif_path": None, "primary_score": None,
        "primary_score_key": default_primary_key, "score_direction": default_direction,
        "scores": {}, "affinity_probability": None, "affinity_pred_value": None,
        "iptm": None, "plddt_ligand": None, "strain_local_kcal": None, "strain_global_kcal": None,
        "geometry": {"fold_error": str(exc)[:500], "transient": is_transient},
        "confidence": {}, "wall_clock_sec": None, "peak_rss_mb": None,
        "source_db": fail_source, "execution_status": "failed", "transient_failure": is_transient,
    }
    if backend_name != "external" and not is_transient:
        cache.save_fold(err_rec)
    return err_rec


def _finalize_fresh_fold_record(
    cache: LitmusCache, res: dict[str, Any], *, runner: LocalBoltzMPSRunner | None,
    out_root: Path, msa_path_obj: Path | None, target_slug: str, target_hash: str,
    inchikey: str, canonical_smiles: str, backend_name: str, model_version: str,
    preset: str, request_hash: str, ligand_chain_id: str, cof_chain_ids: tuple[str, ...],
    requested_site_resnums: list[int] | None, run_id: str | None,
) -> dict[str, Any]:
    if msa_path_obj is not None and not msa_path_obj.exists() and res["gen_msa_out"] is not None:
        _sanitize_cached_msa(res["gen_msa_out"], msa_path_obj)
    geom, g_plddt, g_s_loc, g_s_glob = _evaluate_pose_geometry_safe(
        res["pose_out"], canonical_smiles, ligand_chain_id=ligand_chain_id,
        cofactor_chain_ids=cof_chain_ids, active_site_resnums=requested_site_resnums,
        b_factor_is_plddt=(backend_name in _PREDICTED_PLDDT_BACKENDS),
    )
    folded_now = datetime.now(UTC).isoformat()
    effective_run_id = run_id or f"run_{folded_now}"
    if backend_name != "external":
        _write_fold_provenance_sidecar(
            out_root=out_root, target_slug=target_slug, target_hash=target_hash,
            inchikey=inchikey, canonical_smiles=canonical_smiles,
            backend_name=backend_name, model_version=model_version, preset=preset,
            request_hash=request_hash, effective_run_id=effective_run_id, folded_now=folded_now,
        )
    rel_pose_out = relativize_repo_path(res["pose_out"])
    rel_cif_out = rel_pose_out if (rel_pose_out and rel_pose_out.lower().endswith(_CIF_POSE_SUFFIXES)) else None
    rec = {
        "target_slug": target_slug, "target_hash": target_hash, "inchikey": inchikey,
        "model_version": model_version, "preset": preset, "smiles": canonical_smiles,
        "backend_name": backend_name, "request_hash": request_hash,
        "pose_path": rel_pose_out, "cif_path": rel_cif_out,
        "primary_score": res["primary_score"], "primary_score_key": res["primary_key"],
        "score_direction": res["score_dir"], "scores": res["scores_payload"],
        "warnings": res["pred_warnings"], "affinity_probability": res["aff_prob"],
        "affinity_pred_value": res["aff_val"], "iptm": res["iptm_val"],
        "plddt_ligand": g_plddt if g_plddt is not None else res["plddt_val"],
        "strain_local_kcal": g_s_loc, "strain_global_kcal": g_s_glob,
        "geometry": geom, "confidence": res["conf_payload"], "raw_metrics": res["raw_metrics_out"],
        "wall_clock_sec": round(res["wall_sec"], 2), "peak_rss_mb": res["peak_rss"],
        "source_db": "litmus_bio_mps" if runner is not None else f"litmus_bio_{backend_name}",
        "execution_status": "executed_fresh", "first_folded_at_utc": folded_now,
        "run_id": effective_run_id, "invocation_run_id": effective_run_id,
        "was_cached_in_this_invocation": False,
    }
    cache.save_fold(rec)
    return rec


predict_or_reuse_complex = fold_or_reuse_complex


def _resolve_manifest_target_inputs(
    target_meta: dict[str, Any],
    fallback_label: str,
    *,
    cache: LitmusCache | None = None,
) -> dict[str, Any]:
    uid = str(target_meta.get("uniprot_id") or "").strip().upper()
    slug = str(target_meta.get("target_slug") or (uid.lower() if uid else fallback_label)).strip()
    raw_meta_seq = target_meta.get("sequence")
    seq = raw_meta_seq.strip() if isinstance(raw_meta_seq, str) and raw_meta_seq.strip() else ""
    has_explicit_cofactors = "cofactors" in target_meta and target_meta["cofactors"] is not None
    raw_cofs = target_meta.get("cofactors") if has_explicit_cofactors else []
    spec_data: dict[str, Any] | None = None
    if slug:
        try:
            spec_data = load_target_spec(slug)
        except (FileNotFoundError, KeyError, BenchmarkHoldError):
            spec_data = None
    if spec_data is None and uid:
        specs_path = resolve_target_specs_path()
        if specs_path is not None and specs_path.is_file():
            try:
                all_specs = json.loads(specs_path.read_text(encoding="utf-8"))
                if isinstance(all_specs, dict):
                    valid_matches: list[tuple[str, dict[str, Any]]] = []
                    for s_slug, s_val in all_specs.items():
                        if not isinstance(s_val, dict):
                            continue
                        if str(s_val.get("uniprot_id") or "").strip().upper() != uid:
                            continue
                        raw_s_seq = s_val.get("sequence")
                        if isinstance(raw_s_seq, str) and raw_s_seq.strip():
                            valid_matches.append((str(s_slug), dict(s_val)))
                    exact_match = next(
                        ((s_slug, s_val) for s_slug, s_val in valid_matches if s_slug == slug),
                        None,
                    )
                    chosen_match = exact_match or (valid_matches[0] if valid_matches else None)
                    if chosen_match is not None:
                        s_slug, s_val = chosen_match
                        slug = str(target_meta.get("target_slug") or s_slug).strip()
                        spec_data = s_val
            except (OSError, ValueError):
                spec_data = None

    if not seq and spec_data is not None:
        raw_spec_seq = spec_data.get("sequence")
        if isinstance(raw_spec_seq, str) and raw_spec_seq.strip():
            seq = raw_spec_seq.strip()
    if not seq and uid and cache is not None:
        cached_uniprot = cache.get_json("uniprot_swap_target_v1", f"uniprot_seq_v1:{uid}")
        if isinstance(cached_uniprot, dict):
            raw_cached_seq = cached_uniprot.get("sequence")
            if isinstance(raw_cached_seq, str) and raw_cached_seq.strip():
                seq = raw_cached_seq.strip()

    cofactors: list[dict[str, str]] = []
    if not has_explicit_cofactors and spec_data is not None and isinstance(spec_data.get("cofactors"), list):
        cofactors = [dict(c) for c in spec_data["cofactors"] if isinstance(c, dict)]
    else:
        for idx, c in enumerate(raw_cofs or []):
            if isinstance(c, dict) and c.get("ccd"):
                cofactors.append(
                    {
                        "chain_id": str(c.get("chain_id") or chr(ord("B") + idx)),
                        "ccd": str(c["ccd"]).strip().upper(),
                    }
                )
            elif isinstance(c, str) and c.strip():
                cofactors.append({"chain_id": chr(ord("B") + idx), "ccd": c.strip().upper()})

    thash = str(target_meta.get("target_hash") or "").strip()
    if seq:
        computed_hash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=cofactors)
        if not thash:
            thash = computed_hash
        elif _SHA256_HEX_RE.fullmatch(thash.lower()) and thash.lower() != computed_hash.lower():
            raise ValueError(
                f"Target hash mismatch for {slug!r}: manifest supplied {thash[:12]} "
                f"but effective sequence/cofactors hash to {computed_hash[:12]}."
            )
    elif not thash:
        thash = hashlib.sha256(slug.encode("utf-8")).hexdigest()

    active_res = (
        {int(r) for r in (spec_data.get("active_site_resnums") or [])}
        if spec_data is not None
        else None
    )
    return {
        "uniprot_id": uid or None,
        "target_slug": slug,
        "target_hash": thash,
        "sequence": seq,
        "cofactors": cofactors,
        "active_site_resnums": active_res,
    }


_PAIRED_ROW_RESERVED_COLS: frozenset[str] = frozenset(
    {
        "inchikey",
        "smiles",
        "score_intended",
        "score_control",
        "pose_intended",
        "pose_control",
        "affinity_intended",
        "affinity_control",
        "source_row_intended",
        "source_row_control",
    }
)


def _normalize_swap_id_mapping(raw_map: Any, *, label: str) -> dict[str, str]:
    if not isinstance(raw_map, Mapping):
        return {}
    out: dict[str, str] = {}
    for raw_k, raw_v in raw_map.items():
        key = str(raw_k).strip().lower()
        if key == "pubchem_cid":
            key = "cid"
        val = "" if raw_v is None else str(raw_v).strip()
        if not key or not val:
            continue
        if key in out and out[key] != val:
            raise ValueError(
                f"{label} has contradictory identifiers for {key!r}: {out[key]!r} vs {val!r}."
            )
        out[key] = val
    return out


def _load_and_verify_swap_manifest(
    manifest_or_path: dict[str, Any] | Path | str,
    *,
    allow_exploratory: bool,
) -> dict[str, Any]:
    """Load, verify SHA-256 signature, and check approval status for a swap manifest."""
    from litmus_bio.benchmark.swap_workflow import verify_manifest_signature

    if isinstance(manifest_or_path, (str, Path)):
        try:
            loaded_manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Unreadable or corrupt swap manifest JSON at {manifest_or_path}: {exc}"
            ) from exc
        if not isinstance(loaded_manifest, dict):
            raise ValueError("Swap manifest JSON must be a JSON object.")  # noqa: TRY004
        manifest = loaded_manifest
    else:
        if not isinstance(manifest_or_path, Mapping):
            raise ValueError("Swap manifest must be a mapping or path to a JSON object.")  # noqa: TRY004
        manifest = dict(manifest_or_path)

    if not verify_manifest_signature(manifest):
        raise ValueError("Swap manifest SHA-256 integrity check failed.")
    status = str(manifest.get("status") or "")
    if not allow_exploratory and status != "APPROVED_FOR_FOLDING":
        raise BenchmarkHoldError(
            f"Refusing to execute swap manifest with status={status!r} "
            f"(hold_reasons={manifest.get('hold_reasons')})."
        )
    return manifest


def _merge_paired_swap_prediction_row(
    cid: str,
    ik: str,
    smi: str,
    cand_idents: dict[str, str],
    rec_i: dict[str, Any],
    rec_c: dict[str, Any],
) -> dict[str, Any]:
    """Validate and merge intended and control prediction records for one candidate."""
    row_out: dict[str, Any] = {}
    if cand_idents:
        for id_k in sorted(cand_idents):
            if id_k not in _PAIRED_ROW_RESERVED_COLS:
                row_out[id_k] = cand_idents[id_k]
    else:
        row_out["id"] = cid
    row_out.update(
        {
            "inchikey": ik,
            "smiles": smi,
            "score_intended": rec_i.get("primary_score"),
            "score_control": rec_c.get("primary_score"),
            "pose_intended": rec_i.get("pose_path") or "",
            "pose_control": rec_c.get("pose_path") or "",
        }
    )
    raw_m_i = rec_i.get("raw_metrics") or rec_i.get("confidence") or {}
    raw_m_c = rec_c.get("raw_metrics") or rec_c.get("confidence") or {}
    ids_i = (
        _normalize_swap_id_mapping(
            raw_m_i.get("id_fields"), label=f"Intended prediction {cid!r} ({ik})"
        )
        if isinstance(raw_m_i, dict)
        else {}
    )
    ids_c = (
        _normalize_swap_id_mapping(
            raw_m_c.get("id_fields"), label=f"Control prediction {cid!r} ({ik})"
        )
        if isinstance(raw_m_c, dict)
        else {}
    )
    for id_k in sorted(set(ids_i) | set(ids_c)):
        vi = ids_i.get(id_k)
        vc = ids_c.get(id_k)
        if vi is not None and vc is not None and vi != vc:
            raise ValueError(
                f"Intended and control prediction rows disagree on identifier {id_k!r} "
                f"for candidate {cid!r} ({ik}): {vi!r} vs {vc!r}."
            )
        merged_v = vi if vi is not None else vc
        if not merged_v:
            continue
        expected_v = cand_idents.get(id_k)
        if expected_v is not None:
            if merged_v != expected_v:
                raise ValueError(
                    f"Prediction row identifier {id_k!r}={merged_v!r} contradicts manifest "
                    f"candidate {id_k!r}={expected_v!r} for {cid!r} ({ik})."
                )
        elif id_k == "id" and cid and not cid.startswith("row_") and merged_v != cid:
            raise ValueError(
                f"Prediction row identifier 'id'={merged_v!r} contradicts manifest candidate "
                f"id={cid!r} ({ik})."
            )
        if id_k not in _PAIRED_ROW_RESERVED_COLS:
            row_out[id_k] = merged_v
    if isinstance(raw_m_i, dict) and raw_m_i.get("source_row"):
        row_out["source_row_intended"] = raw_m_i["source_row"]
    if isinstance(raw_m_c, dict) and raw_m_c.get("source_row"):
        row_out["source_row_control"] = raw_m_c["source_row"]
    if rec_i.get("affinity_pred_value") is not None and rec_c.get("affinity_pred_value") is not None:
        row_out["affinity_intended"] = rec_i["affinity_pred_value"]
        row_out["affinity_control"] = rec_c["affinity_pred_value"]
    return row_out


def _write_paired_predictions_csv(
    output_predictions_csv: Path,
    paired_rows: Sequence[dict[str, Any]],
) -> None:
    """Write paired swap predictions CSV with stable column ordering."""
    output_predictions_csv.parent.mkdir(parents=True, exist_ok=True)
    has_aff = any("affinity_intended" in r for r in paired_rows)
    has_id = any("id" in r for r in paired_rows)
    base_cols = (
        *(("id",) if has_id else ()),
        "inchikey",
        "smiles",
        "score_intended",
        "score_control",
        *(("affinity_intended", "affinity_control") if has_aff else ()),
        "pose_intended",
        "pose_control",
    )
    extra_cols = [
        k for k in dict.fromkeys(k for r in paired_rows for k in r) if k not in base_cols
    ]
    cols = [*base_cols, *extra_cols]
    with output_predictions_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in paired_rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def run_swap_manifest_with_backend(
    manifest_or_path: dict[str, Any] | Path | str,
    *,
    backend: StructureBackend | str = "boltz2",
    backend_kwargs: dict[str, Any] | None = None,
    control_backend: StructureBackend | str | None = None,
    control_backend_kwargs: dict[str, Any] | None = None,
    preset: str = "full",
    receptor_intended: Path | None = None,
    receptor_control: Path | None = None,
    pocket_center_intended: tuple[float, float, float] | None = None,
    pocket_center_control: tuple[float, float, float] | None = None,
    pocket_box_size: tuple[float, float, float] | None = None,
    output_predictions_csv: Path | None = None,
    score: bool = False,
    n_boot: int = 2000,
    n_perm: int = 5000,
    allow_exploratory: bool = False,
    cache: LitmusCache | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute a signed ``swap_manifest.json`` on both intended and control targets with any backend."""
    from litmus_bio.benchmark.swap_workflow import evaluate_paired_swap

    manifest = _load_and_verify_swap_manifest(manifest_or_path, allow_exploratory=allow_exploratory)
    backend_obj = (
        get_backend(backend, **(backend_kwargs or {})) if isinstance(backend, str) else backend
    )
    if control_backend is not None or control_backend_kwargs is not None:
        ctrl_spec = control_backend if control_backend is not None else backend
        ctrl_backend_obj = (
            get_backend(ctrl_spec, **(control_backend_kwargs or {}))
            if isinstance(ctrl_spec, str)
            else ctrl_spec
        )
    else:
        ctrl_backend_obj = backend_obj

    if backend_obj.name == "external" and ctrl_backend_obj.name == "external":
        int_path = getattr(backend_obj, "scores_path", None)
        ctrl_path = getattr(ctrl_backend_obj, "scores_path", None)
        same_table = (backend_obj is ctrl_backend_obj) or (
            int_path is not None
            and ctrl_path is not None
            and Path(int_path).resolve() == Path(ctrl_path).resolve()
        )
        if same_table and not getattr(backend_obj, "has_target_scoping", False):
            raise ValueError(
                "Refusing to run paired swap from a single unscoped external scores table lacking a "
                "`target_slug` (or `uniprot_id`) column: serving identical unscoped scores to both intended "
                "and control targets would collapse Delta-AUC to 0.0. Include a `target_slug`/`uniprot_id` "
                "column or supply separate `--scores-csv-intended` and `--scores-csv-control` tables."
            )

    local_cache = cache or LitmusCache()
    int_t = _resolve_manifest_target_inputs(
        dict(manifest.get("intended_target") or {}), "intended", cache=local_cache
    )
    ctrl_t = _resolve_manifest_target_inputs(
        dict(manifest.get("control_target") or {}), "control", cache=local_cache
    )
    if (
        (
            backend_obj.name != "external"
            and not backend_obj.capabilities.requires_receptor_structure
            and not int_t["sequence"]
        )
        or (
            ctrl_backend_obj.name != "external"
            and not ctrl_backend_obj.capabilities.requires_receptor_structure
            and not ctrl_t["sequence"]
        )
    ):
        raise ValueError(
            f"Backend {backend_obj.name!r} requires amino-acid target sequences for both "
            f"intended ({int_t['target_slug']}) and control ({ctrl_t['target_slug']}) targets."
        )

    paired_rows: list[dict[str, Any]] = []
    n_failed = n_reused = n_fresh = 0
    for cand in manifest.get("candidates") or []:
        cid = str(cand.get("id") or cand["inchikey"])
        ik = str(cand["inchikey"])
        smi = str(cand["smiles"])
        cand_idents = _normalize_swap_id_mapping(
            cand.get("identifiers"), label=f"Manifest candidate {cid!r} ({ik})"
        )
        rec_i = predict_or_reuse_complex(
            target_slug=int_t["target_slug"],
            target_hash=int_t["target_hash"],
            sequence=int_t["sequence"],
            inchikey=ik,
            canonical_smiles=smi,
            cofactors=int_t["cofactors"],
            msa_path=default_msa_path(int_t["target_slug"], int_t["target_hash"])
            if backend_obj.capabilities.supports_msa
            else None,
            active_site_resnums=int_t["active_site_resnums"],
            preset=preset,
            backend=backend_obj,
            receptor_path=receptor_intended,
            pocket_center=pocket_center_intended,
            pocket_box_size=pocket_box_size,
            extra_params={"uniprot_id": int_t["uniprot_id"], "candidate_id": cid, "candidate_identifiers": cand_idents},
            cache=local_cache,
            run_id=run_id,
        )
        rec_c = predict_or_reuse_complex(
            target_slug=ctrl_t["target_slug"],
            target_hash=ctrl_t["target_hash"],
            sequence=ctrl_t["sequence"],
            inchikey=ik,
            canonical_smiles=smi,
            cofactors=ctrl_t["cofactors"],
            msa_path=default_msa_path(ctrl_t["target_slug"], ctrl_t["target_hash"])
            if ctrl_backend_obj.capabilities.supports_msa
            else None,
            active_site_resnums=ctrl_t["active_site_resnums"],
            preset=preset,
            backend=ctrl_backend_obj,
            receptor_path=receptor_control,
            pocket_center=pocket_center_control,
            pocket_box_size=pocket_box_size,
            extra_params={"uniprot_id": ctrl_t["uniprot_id"], "candidate_id": cid, "candidate_identifiers": cand_idents},
            cache=local_cache,
            run_id=run_id,
        )
        for r in (rec_i, rec_c):
            st = r.get("execution_status")
            if st == "failed":
                n_failed += 1
            elif st == "reused_cache":
                n_reused += 1
            else:
                n_fresh += 1
        paired_rows.append(_merge_paired_swap_prediction_row(cid, ik, smi, cand_idents, rec_i, rec_c))

    if output_predictions_csv is not None:
        export_rows = [
            {
                **row,
                "_litmus_direction_intended": backend_obj.capabilities.score_direction,
                "_litmus_direction_control": ctrl_backend_obj.capabilities.score_direction,
            }
            for row in paired_rows
        ]
        _write_paired_predictions_csv(output_predictions_csv, export_rows)

    swap_eval: dict[str, Any] | None = None
    if score:
        has_all_aff = bool(paired_rows) and all("affinity_intended" in r for r in paired_rows)
        swap_eval = evaluate_paired_swap(
            manifest,
            paired_rows,
            higher_is_better=(backend_obj.capabilities.score_direction == "higher_is_better"),
            higher_is_better_control=(
                ctrl_backend_obj.capabilities.score_direction == "higher_is_better"
            ),
            affinity_intended_col="affinity_intended" if has_all_aff else None,
            affinity_control_col="affinity_control" if has_all_aff else None,
            n_boot=n_boot,
            n_perm=n_perm,
            allow_exploratory=allow_exploratory,
        )

    quarantined_mixtures = list(getattr(backend_obj, "quarantined_mixtures", None) or [])
    if ctrl_backend_obj is not backend_obj:
        quarantined_mixtures.extend(list(getattr(ctrl_backend_obj, "quarantined_mixtures", None) or []))
    same_dir = backend_obj.capabilities.score_direction == ctrl_backend_obj.capabilities.score_direction
    return {
        "backend": backend_obj.name,
        "model_version": backend_obj.model_version,
        "intended_model_version": backend_obj.model_version,
        "control_model_version": ctrl_backend_obj.model_version,
        "score_direction": backend_obj.capabilities.score_direction if same_dir else "mixed",
        "score_direction_intended": backend_obj.capabilities.score_direction,
        "score_direction_control": ctrl_backend_obj.capabilities.score_direction,
        "primary_score_key": backend_obj.capabilities.default_primary_score,
        "preset": preset,
        "intended_target": {
            "uniprot_id": int_t["uniprot_id"],
            "target_slug": int_t["target_slug"],
            "target_hash": int_t["target_hash"],
        },
        "control_target": {
            "uniprot_id": ctrl_t["uniprot_id"],
            "target_slug": ctrl_t["target_slug"],
            "target_hash": ctrl_t["target_hash"],
        },
        "execution_counts": {
            "n_candidates": len(paired_rows),
            "n_executed_fresh": n_fresh,
            "n_reused_cache": n_reused,
            "n_failed": n_failed,
            "n_quarantined_mixtures": len(quarantined_mixtures),
        },
        "quarantined_mixtures": quarantined_mixtures,
        "output_predictions_csv": str(output_predictions_csv) if output_predictions_csv else None,
        "predictions": paired_rows,
        "swap_evaluation": swap_eval,
    }


def _resolve_compare_target_filters(
    uniprot_id: str | None,
    target_hash: str | None,
    target_slug: str | None,
) -> tuple[str | None, str | None, str | None, list[tuple[str, dict[str, Any]]], dict[str, list[tuple[str, dict[str, Any]]]]]:
    """Validate and reconcile target filters against bundled target_specs.json."""
    resolved_slug = target_slug.strip() if target_slug and target_slug.strip() else None
    resolved_hash = target_hash.strip() if target_hash and target_hash.strip() else None
    uid = uniprot_id.strip().upper() if uniprot_id and uniprot_id.strip() else None

    specs: dict[str, dict[str, Any]] = {}
    specs_path = resolve_target_specs_path()
    if specs_path is not None and specs_path.is_file():
        try:
            loaded = json.loads(specs_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                specs = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
        except (OSError, ValueError):
            specs = {}

    hash_to_specs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for s_slug, sp in specs.items():
        sp_hash = str(sp.get("target_hash") or "").strip()
        if sp_hash:
            hash_to_specs.setdefault(sp_hash, []).append((s_slug, sp))

    uid_matches: list[tuple[str, dict[str, Any]]] = []
    if uid is not None:
        uid_matches = [
            (slug, sp)
            for slug, sp in specs.items()
            if str(sp.get("uniprot_id") or "").strip().upper() == uid
        ]
        if uid_matches:
            uid_slugs = {slug for slug, _ in uid_matches}
            uid_hashes = {
                str(sp.get("target_hash") or "").strip()
                for _, sp in uid_matches
                if sp.get("target_hash")
            }
            if resolved_slug is not None and resolved_slug not in uid_slugs:
                slug_owner = (
                    str(specs[resolved_slug].get("uniprot_id") or "").strip().upper()
                    if resolved_slug in specs
                    else "unknown"
                )
                raise ValueError(
                    f"Conflicting target filters: uniprot_id={uid!r} does not match "
                    f"target_slug={resolved_slug!r} (maps to {slug_owner!r})."
                )
            if resolved_hash is not None and resolved_hash not in uid_hashes:
                hash_owners = sorted(
                    {
                        str(sp.get("uniprot_id") or "").strip().upper()
                        for _, sp in hash_to_specs.get(resolved_hash, [])
                    }
                )
                raise ValueError(
                    f"Conflicting target filters: uniprot_id={uid!r} does not match "
                    f"target_hash={resolved_hash!r}"
                    + (f" (maps to {hash_owners})." if hash_owners else ".")
                )
            if resolved_slug is not None and resolved_hash is not None:
                slug_hash = str(specs[resolved_slug].get("target_hash") or "").strip()
                if slug_hash and slug_hash != resolved_hash:
                    raise ValueError(
                        f"Conflicting target filters: target_slug={resolved_slug!r} has "
                        f"target_hash={slug_hash!r}, not {resolved_hash!r}."
                    )
            if resolved_slug is not None:
                resolved_hash = resolved_hash or (
                    str(specs[resolved_slug].get("target_hash") or "").strip() or None
                )
            elif resolved_hash is not None:
                matched_slugs = [
                    s for s, sp in uid_matches if str(sp.get("target_hash") or "").strip() == resolved_hash
                ]
                resolved_slug = matched_slugs[0] if matched_slugs else None
            else:
                chosen_slug, chosen = next(
                    ((s, sp) for s, sp in uid_matches if "holo" in s.lower()),
                    uid_matches[0],
                )
                resolved_slug = chosen_slug
                resolved_hash = str(chosen.get("target_hash") or "").strip() or None
        else:
            if resolved_slug is not None and resolved_slug in specs:
                slug_owner = str(specs[resolved_slug].get("uniprot_id") or "").strip().upper()
                raise ValueError(
                    f"Conflicting target filters: uniprot_id={uid!r} is not in bundled target_specs.json, "
                    f"while target_slug={resolved_slug!r} maps to {slug_owner!r}."
                )
            if resolved_hash is not None and resolved_hash in hash_to_specs:
                hash_owners = sorted(
                    {
                        str(sp.get("uniprot_id") or "").strip().upper()
                        for _, sp in hash_to_specs[resolved_hash]
                    }
                )
                raise ValueError(
                    f"Conflicting target filters: uniprot_id={uid!r} is not in bundled target_specs.json, "
                    f"while target_hash={resolved_hash!r} maps to {hash_owners}."
                )
            if resolved_hash is None and resolved_slug is None:
                raise ValueError(
                    f"Unresolved uniprot_id={uid!r}: not found in bundled target_specs.json. "
                    "Provide --target-hash or --target-slug explicitly."
                )
    elif resolved_slug is not None and resolved_hash is not None:
        if resolved_slug in specs:
            slug_hash = str(specs[resolved_slug].get("target_hash") or "").strip()
            if slug_hash and slug_hash != resolved_hash:
                raise ValueError(
                    f"Conflicting target filters: target_slug={resolved_slug!r} has "
                    f"target_hash={slug_hash!r}, not {resolved_hash!r}."
                )
        if resolved_hash in hash_to_specs:
            matching_slugs = {s for s, _ in hash_to_specs[resolved_hash]}
            if resolved_slug not in matching_slugs:
                raise ValueError(
                    f"Conflicting target filters: target_hash={resolved_hash!r} maps to "
                    f"{sorted(matching_slugs)}, not target_slug={resolved_slug!r}."
                )
    return uid, resolved_slug, resolved_hash, uid_matches, hash_to_specs


def _select_best_cached_model_rows(
    rows: Sequence[dict[str, Any]],
    clean_models: Sequence[str],
) -> tuple[dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any], float | None]], dict[str, set[str]]]:
    """Select the canonical highest-priority cached fold row per (inchikey, model_version)."""
    def _preset_rank(raw_preset: Any) -> tuple[int, str]:
        p = str(raw_preset or "").strip().lower()
        return ({"full": 0, "fast": 1, "mock": 3}.get(p, 2), p)

    selected_rows: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any], float | None]] = {}
    fallback_smiles_by_ik: dict[str, set[str]] = {}
    for r in rows:
        if str(r.get("source_db") or "").endswith("_failed"):
            continue
        mv = str(r["model_version"])
        if mv not in clean_models:
            continue
        ik = str(r["inchikey"])
        smi_candidate = r.get("smiles")
        if isinstance(smi_candidate, str) and smi_candidate.strip():
            fallback_smiles_by_ik.setdefault(ik, set()).add(smi_candidate)
        bname_raw = r.get("backend_name")
        pkey_raw = r.get("primary_score_key")
        allow_aff_fallback = (
            bname_raw in (None, "boltz2") or mv.startswith("boltz")
        ) and pkey_raw in (None, "affinity_probability")
        raw_primary = (
            r.get("primary_score")
            if r.get("primary_score") is not None
            else (r.get("affinity_probability") if allow_aff_fallback else None)
        )
        finite_primary = float(raw_primary) if _is_finite_score(raw_primary) else None
        p_rank, p_norm = _preset_rank(r.get("preset"))
        cand_rank = (
            0 if finite_primary is not None else 1,
            p_rank,
            p_norm,
            str(r.get("preset") or ""),
            str(r.get("target_hash") or ""),
            str(r.get("request_hash") or ""),
            str(r.get("pose_path") or r.get("cif_path") or ""),
            finite_primary if finite_primary is not None else 0.0,
            str(r.get("smiles") or ""),
        )
        key = (ik, mv)
        prev = selected_rows.get(key)
        if prev is None or cand_rank < prev[0]:
            selected_rows[key] = (cand_rank, r, finite_primary)
    return selected_rows, fallback_smiles_by_ik


def _summarize_compared_model_scores(
    clean_models: Sequence[str],
    selected_rows: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any], float | None]],
    fallback_smiles_by_ik: dict[str, set[str]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Validate score comparability and compute per-compound and per-model summary tables."""
    by_compound: dict[str, dict[str, Any]] = {}
    for ik in sorted({ik for ik, _ in selected_rows}):
        chosen_smiles: str | None = None
        for mv in clean_models:
            sel = selected_rows.get((ik, mv))
            if sel is not None:
                smi_val = sel[1].get("smiles")
                if isinstance(smi_val, str) and smi_val.strip():
                    chosen_smiles = smi_val
                    break
        if chosen_smiles is None and fallback_smiles_by_ik.get(ik):
            chosen_smiles = min(fallback_smiles_by_ik[ik])
        by_compound[ik] = {"inchikey": ik, "smiles": chosen_smiles, "models": {}}

    per_model_scores: dict[str, list[float]] = {mv: [] for mv in clean_models}
    per_model_meta: dict[str, dict[str, Any]] = {
        mv: {
            "model_version": mv,
            "backend_name": None,
            "primary_score_key": None,
            "score_direction": None,
            "n_cached": 0,
        }
        for mv in clean_models
    }
    for ik, mv in sorted(selected_rows):
        _, r, finite_primary = selected_rows[(ik, mv)]
        direction = r.get("score_direction") or "higher_is_better"
        pkey = r.get("primary_score_key") or "affinity_probability"
        bname = r.get("backend_name") or ("boltz2" if mv.startswith("boltz") else None)
        meta = per_model_meta[mv]
        validate_comparable_model_scores(
            mv, meta, backend_name=bname, primary_score_key=pkey, score_direction=direction
        )
        meta["n_cached"] += 1
        if finite_primary is not None:
            per_model_scores[mv].append(finite_primary)
        by_compound[ik]["models"][mv] = {
            "primary_score": finite_primary,
            "primary_score_key": pkey,
            "score_direction": direction,
            "pose_path": r.get("pose_path") or r.get("cif_path"),
            "preset": r.get("preset"),
        }

    summaries: list[dict[str, Any]] = []
    for mv in clean_models:
        vals = per_model_scores[mv]
        meta = dict(per_model_meta[mv])
        if vals:
            sorted_v = sorted(vals)
            mid = len(sorted_v) // 2
            med = (
                sorted_v[mid]
                if len(sorted_v) % 2 == 1
                else 0.5 * (sorted_v[mid - 1] + sorted_v[mid])
            )
            best = min(vals) if meta["score_direction"] == "lower_is_better" else max(vals)
            meta["mean_raw_score"] = round(sum(vals) / len(vals), 4)
            meta["median_raw_score"] = round(med, 4)
            meta["best_raw_score"] = round(best, 4)
        else:
            meta["mean_raw_score"] = None
            meta["median_raw_score"] = None
            meta["best_raw_score"] = None
        summaries.append(meta)
    return by_compound, summaries


def compare_cached_models(
    *,
    uniprot_id: str | None = None,
    target_hash: str | None = None,
    target_slug: str | None = None,
    models: Sequence[str],
    preset: str | None = None,
    cache: LitmusCache | None = None,
) -> dict[str, Any]:
    """Build a side-by-side raw-score comparison table across cached ``model_version`` entries."""
    clean_models = list(dict.fromkeys(m.strip() for m in models if m and m.strip()))
    if not clean_models:
        raise ValueError("Specify at least one model_version in `models`.")
    uid, resolved_slug, resolved_hash, uid_matches, hash_to_specs = _resolve_compare_target_filters(
        uniprot_id, target_hash, target_slug
    )
    local_cache = cache or LitmusCache()
    rows = local_cache.list_folds_for_target(
        target_hash=resolved_hash,
        target_slug=resolved_slug,
        model_versions=clean_models,
        preset=preset,
    )
    if uid is not None and not uid_matches:
        for r in rows:
            rh = str(r.get("target_hash") or "").strip()
            if rh in hash_to_specs:
                owners = sorted(
                    {
                        str(sp.get("uniprot_id") or "").strip().upper()
                        for _, sp in hash_to_specs[rh]
                    }
                )
                if uid not in owners:
                    raise ValueError(
                        f"Cached row target_hash={rh!r} belongs to {owners}, not uniprot_id={uid!r}."
                    )
    selected_rows, fallback_smiles_by_ik = _select_best_cached_model_rows(rows, clean_models)
    by_compound, summaries = _summarize_compared_model_scores(
        clean_models, selected_rows, fallback_smiles_by_ik
    )
    return {
        "uniprot_id": uid,
        "target_slug": resolved_slug,
        "target_hash": resolved_hash,
        "models_requested": clean_models,
        "n_compounds": len(by_compound),
        "per_model_summary": summaries,
        "compounds": [by_compound[k] for k in sorted(by_compound)],
    }


def default_msa_path(target_slug: str, target_hash: str) -> Path:
    return MSA_CACHE_DIR / f"{target_slug}_{target_hash[:12]}.a3m"


def _parse_xyz_triple(raw: str | None, flag_name: str) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3 or not all(parts):
        raise typer.BadParameter(f"{flag_name} must be three comma-separated numbers 'x,y,z' (got {raw!r}).")
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise typer.BadParameter(f"{flag_name} contains non-numeric coordinates: {raw!r}.") from exc
    if not all(math.isfinite(v) for v in vals):
        raise typer.BadParameter(f"{flag_name} contains non-finite coordinates: {raw!r}.")
    return vals


def _build_benchmark_subapp() -> Any:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    from litmus_bio.benchmark.backends.registry import describe_backends

    sub = typer.Typer(no_args_is_help=True)
    sub_console = Console()

    @sub.command("backends")
    def benchmark_backends_cmd(
        as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON backend registry to stdout.")] = False,
    ) -> None:
        """List registered structure-prediction backends, availability, and capabilities."""
        payload = {"backends": describe_backends()}
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        tbl = Table(title="litmus-bio Registered Structure Backends")
        tbl.add_column("Backend")
        tbl.add_column("Model Version")
        tbl.add_column("Available")
        tbl.add_column("Primary Score")
        tbl.add_column("Direction")
        tbl.add_column("Poses")
        for item in payload["backends"]:
            caps = item["capabilities"]
            tbl.add_row(
                item["name"],
                item["model_version"],
                "[green]yes[/green]" if item["available"] else "[dim]no[/dim]",
                caps["default_primary_score"],
                caps["score_direction"],
                ",".join(caps["supported_pose_formats"]),
            )
        sub_console.print(tbl)

    @sub.command("run")
    def benchmark_run_cmd(
        manifest_file: Annotated[Path, typer.Option("--manifest", "-m", help="Signed swap_manifest.json from `litmus swap-plan`.")],
        backend: Annotated[str, typer.Option("--backend", "-b", help="Registered backend name (boltz2, external, chai1, protenix, vina, gnina).")] = "boltz2",
        preset: Annotated[str, typer.Option("--preset", help="Execution preset (fast or full).")] = "full",
        accelerator: Annotated[str | None, typer.Option("--accelerator", help="Accelerator override (mps, cuda, gpu, cpu).")] = None,
        model_version: Annotated[str | None, typer.Option("--model-version", help="Explicit model_version tag (required for --backend external).")] = None,
        score_direction: Annotated[str | None, typer.Option("--score-direction", help="Score direction for external imports (higher or lower).")] = None,
        scores_csv: Annotated[Path | None, typer.Option("--scores-csv", help="Target-scoped scores table (containing target_slug/uniprot_id) for --backend external.")] = None,
        scores_csv_intended: Annotated[Path | None, typer.Option("--scores-csv-intended", help="Separate intended-target scores table for --backend external.")] = None,
        scores_csv_control: Annotated[Path | None, typer.Option("--scores-csv-control", help="Separate control-target scores table for --backend external.")] = None,
        poses_dir: Annotated[Path | None, typer.Option("--poses-dir", help="Optional directory containing 3D pose files for --backend external.")] = None,
        poses_dir_intended: Annotated[Path | None, typer.Option("--poses-dir-intended", help="Optional intended-target 3D pose directory for --backend external.")] = None,
        poses_dir_control: Annotated[Path | None, typer.Option("--poses-dir-control", help="Optional control-target 3D pose directory for --backend external.")] = None,
        primary_score_col: Annotated[str, typer.Option("--primary-score-col", "--score-col", help="Primary score column for --backend external.")] = "score",
        receptor_intended: Annotated[Path | None, typer.Option("--receptor-intended", help="Intended receptor structure for docking backends.")] = None,
        receptor_control: Annotated[Path | None, typer.Option("--receptor-control", help="Control receptor structure for docking backends.")] = None,
        pocket_center_intended: Annotated[str | None, typer.Option("--pocket-center-intended", help="Intended pocket box center 'x,y,z'.")] = None,
        pocket_center_control: Annotated[str | None, typer.Option("--pocket-center-control", help="Control pocket box center 'x,y,z'.")] = None,
        pocket_box: Annotated[str | None, typer.Option("--pocket-box", help="Docking box dimensions 'sx,sy,sz'.")] = None,
        output_file: Annotated[Path | None, typer.Option("--output", "-o", help="Optional CSV path to write paired swap predictions.")] = None,
        score: Annotated[bool, typer.Option("--score", help="Immediately evaluate paired swap ROC-AUC, DiD, and calibration.")] = False,
        allow_exploratory: Annotated[bool, typer.Option("--allow-exploratory", help="Allow running held manifests for exploratory diagnostics.")] = False,
        as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON run report to stdout.")] = False,
    ) -> None:
        """Run a signed swap manifest across intended and control targets with any registered backend."""
        b_kwargs: dict[str, Any] = {}
        ctrl_b_kwargs: dict[str, Any] | None = None
        if model_version is not None:
            b_kwargs["model_version"] = model_version
        if accelerator is not None and backend.strip() in ("boltz2", "gnina"):
            b_kwargs["accelerator"] = accelerator
        if backend.strip() == "external":
            has_split = scores_csv_intended is not None or scores_csv_control is not None
            if scores_csv is not None and has_split:
                raise typer.BadParameter(
                    "Specify either --scores-csv (target-scoped) OR --scores-csv-intended + --scores-csv-control, not both."
                )
            if (scores_csv_intended is None) != (scores_csv_control is None):
                raise typer.BadParameter(
                    "Provide both --scores-csv-intended and --scores-csv-control together."
                )
            b_kwargs["primary_score_col"] = primary_score_col
            if score_direction is not None:
                b_kwargs["score_direction"] = score_direction
            if has_split:
                ctrl_b_kwargs = dict(b_kwargs)
                b_kwargs["scores_path"] = scores_csv_intended
                b_kwargs["poses_dir"] = poses_dir_intended if poses_dir_intended is not None else poses_dir
                ctrl_b_kwargs["scores_path"] = scores_csv_control
                ctrl_b_kwargs["poses_dir"] = poses_dir_control if poses_dir_control is not None else poses_dir
            else:
                b_kwargs["scores_path"] = scores_csv
                b_kwargs["poses_dir"] = poses_dir

        c_int = _parse_xyz_triple(pocket_center_intended, "--pocket-center-intended")
        c_ctrl = _parse_xyz_triple(pocket_center_control, "--pocket-center-control")
        box_sz = _parse_xyz_triple(pocket_box, "--pocket-box")

        try:
            report = run_swap_manifest_with_backend(
                manifest_file,
                backend=backend,
                backend_kwargs=b_kwargs,
                control_backend_kwargs=ctrl_b_kwargs,
                preset=preset,
                receptor_intended=receptor_intended,
                receptor_control=receptor_control,
                pocket_center_intended=c_int,
                pocket_center_control=c_ctrl,
                pocket_box_size=box_sz,
                output_predictions_csv=output_file,
                score=score,
                allow_exploratory=allow_exploratory,
            )
        except (BenchmarkHoldError, ValueError, FileNotFoundError, KeyError) as exc:
            raise typer.BadParameter(str(exc)) from exc

        if as_json:
            typer.echo(json.dumps(report, indent=2))
            return
        from rich.markup import escape as escape_markup

        ec = report["execution_counts"]
        sub_console.print(
            Panel(
                f"[bold]Backend:[/bold] {escape_markup(str(report['backend']))} ({escape_markup(str(report['model_version']))}) | "
                f"[bold]Direction:[/bold] {escape_markup(str(report['score_direction']))}\n"
                f"[bold]Candidates:[/bold] {ec['n_candidates']} | "
                f"fresh={ec['n_executed_fresh']} | cached={ec['n_reused_cache']} | failed={ec['n_failed']} | "
                f"quarantined_mixtures={ec.get('n_quarantined_mixtures', 0)}"
                + (
                    f"\n[dim]Wrote predictions CSV: {escape_markup(str(output_file))}[/dim]"
                    if output_file
                    else ""
                ),
                title="litmus-bio Swap Manifest Run",
            )
        )

    @sub.command("compare")
    def benchmark_compare_cmd(
        models: Annotated[str, typer.Option("--models", help="Comma-separated model_version list (e.g. boltz-2.2.1,chai-1-0.5,glide-sp-2026).")],
        uniprot: Annotated[str | None, typer.Option("--uniprot", "-u", help="Human UniProt accession.")] = None,
        target_hash: Annotated[str | None, typer.Option("--target-hash", help="Explicit target_hash override.")] = None,
        target_slug: Annotated[str | None, typer.Option("--target-slug", help="Optional target_slug filter.")] = None,
        preset: Annotated[str | None, typer.Option("--preset", help="Optional preset filter (fast or full).")] = None,
        as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON comparison payload to stdout.")] = False,
    ) -> None:
        """Compare cached raw predictions side-by-side across multiple model_version entries."""
        if not uniprot and not target_hash and not target_slug:
            raise typer.BadParameter("Provide at least one of --uniprot, --target-hash, or --target-slug.")
        model_list = [m.strip() for m in models.split(",") if m.strip()]
        try:
            comp = compare_cached_models(
                uniprot_id=uniprot,
                target_hash=target_hash,
                target_slug=target_slug,
                models=model_list,
                preset=preset,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

        if as_json:
            typer.echo(json.dumps(comp, indent=2))
            return

        from rich.markup import escape as escape_markup

        comp_label = escape_markup(
            str(comp["uniprot_id"] or comp["target_slug"] or comp["target_hash"])
        )
        tbl = Table(title=f"Cached Multi-Model Comparison ({comp_label})")
        tbl.add_column("Model Version")
        tbl.add_column("Backend")
        tbl.add_column("Score Key")
        tbl.add_column("Direction")
        tbl.add_column("Cached", justify="right")
        tbl.add_column("Median Raw", justify="right")
        tbl.add_column("Best Raw", justify="right")
        for s in comp["per_model_summary"]:
            tbl.add_row(
                escape_markup(str(s["model_version"])),
                escape_markup(str(s["backend_name"] or "-")),
                escape_markup(str(s["primary_score_key"] or "-")),
                escape_markup(str(s["score_direction"] or "-")),
                str(s["n_cached"]),
                "-" if s["median_raw_score"] is None else f"{s['median_raw_score']:.4f}",
                "-" if s["best_raw_score"] is None else f"{s['best_raw_score']:.4f}",
            )
        sub_console.print(tbl)

    return sub


def make_benchmark_command_group() -> type[Any]:
    """Build a hybrid TyperGroup supporting both ``litmus benchmark -u ...`` and subcommands."""
    from typer.core import TyperGroup
    from typer.main import get_group

    sub_group = get_group(_build_benchmark_subapp())

    class BenchmarkCommandGroup(TyperGroup):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["invoke_without_command"] = True
            super().__init__(*args, **kwargs)
            for cmd_name, cmd_obj in sub_group.commands.items():
                self.add_command(cmd_obj, name=cmd_name)

    return BenchmarkCommandGroup
