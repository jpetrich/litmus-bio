"""Resilient Boltz-2 MPS benchmark fold runner with legacy cache reuse and disk hygiene."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litmus_bio.benchmark.boltz_backend import (
    MSA_CACHE_DIR,
    CoFoldRequest,
    LocalBoltzMPSRunner,
    extract_affinity_metrics,
    extract_confidence_metrics,
)
from litmus_bio.benchmark.dataset import validate_target_design_invariants
from litmus_bio.benchmark.geometry import analyze_cif_binding_geometry
from litmus_bio.cache import LitmusCache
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
    specs = json.loads(resolved_path.read_text(encoding="utf-8"))
    if target_slug not in specs:
        raise KeyError(f"Target slug {target_slug!r} not found in {resolved_path} (available: {sorted(specs)})")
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
        design = json.loads(p.read_text(encoding="utf-8"))
    else:
        design = design_or_path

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
    if BOLTZ_OUT_ROOT.exists():
        for pattern in ("processed", "msa", "*.npz", "*.pkl"):
            for p in BOLTZ_OUT_ROOT.rglob(pattern):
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
) -> dict[str, Any] | None:
    """Recover an already-completed Boltz-2 run from disk ONLY when a matching provenance attestation exists.

    Refuses to import unattested or stale-hash disk artifacts (prevents importing an old sequence's scores
    under a modified `target_hash`!).
    """
    run_dir = BOLTZ_OUT_ROOT / f"{target_slug}_{inchikey}_{preset}"
    out_dir = run_dir / "out"
    att_path = run_dir / "litmus_provenance.json"
    if not out_dir.exists() or not att_path.exists():
        return None
    try:
        att = json.loads(att_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        att.get("target_slug") != target_slug
        or att.get("target_hash") != target_hash
        or att.get("inchikey") != inchikey
        or att.get("canonical_smiles") != canonical_smiles
        or att.get("model_version") != model_version
        or att.get("preset") != preset
    ):
        return None
    cifs = sorted(out_dir.rglob("*_model_0.cif"))
    if not cifs:
        return None
    affs = sorted(out_dir.rglob("affinity_*.json"))
    confs = sorted(out_dir.rglob("confidence_*_model_0.json"))
    if not affs or not confs:
        return None
    aff_data = json.loads(affs[0].read_text(encoding="utf-8"))
    conf_data = json.loads(confs[0].read_text(encoding="utf-8"))
    val, prob = extract_affinity_metrics(aff_data)
    iptm, plddt = extract_confidence_metrics(conf_data, binder_chain_index=binder_chain_index)
    return {
        "cif_path": str(cifs[0]),
        "affinity_probability": prob,
        "affinity_pred_value": val,
        "iptm": iptm,
        "plddt_ligand": plddt,
        "confidence_json": conf_data,
        "source_db": "disk_recovery",
        "run_id": att.get("run_id"),
        "first_folded_at_utc": att.get("first_folded_at_utc"),
    }


def fold_or_reuse_complex(
    *,
    target_slug: str,
    target_hash: str,
    sequence: str,
    inchikey: str,
    canonical_smiles: str,
    cofactors: list[dict[str, str]] | None = None,
    ligand_chain_id: str | None = None,
    msa_path: Path | None = None,
    active_site_resnums: set[int] | None = None,
    preset: str = "full",
    cache: LitmusCache | None = None,
    runner: LocalBoltzMPSRunner | None = None,
    design_gate: dict[str, Any] | Path | str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Return cached Boltz-2 fold (from litmus_bio.db) or execute locally on MPS.

    Enforces `design_gate` BEFORE any cache read or fold execution, relativizes stored `cif_path`,
    and explicitly populates `execution_status` (`reused_cache`, `executed_fresh`, or `failed`).
    """
    if design_gate is not None:
        enforce_preflight_guard(design_gate)

    cache = cache or LitmusCache()
    cofactors = cofactors or []
    if ligand_chain_id is None:
        # Chain A = protein; cofactors take B, C, ...; ligand takes next chain letter
        ligand_chain_id = chr(ord("B") + len(cofactors))
    cof_chain_ids = tuple(c["chain_id"] for c in cofactors)

    cached = cache.get_cached_fold(
        target_hash=target_hash,
        inchikey=inchikey,
        model_version=BOLTZ_MODEL_VERSION,
        preset=preset,
    )
    if cached is None:
        cached = _recover_disk_boltz_output(
            target_slug=target_slug,
            target_hash=target_hash,
            inchikey=inchikey,
            canonical_smiles=canonical_smiles,
            model_version=BOLTZ_MODEL_VERSION,
            preset=preset,
            binder_chain_index=1 + len(cofactors),
        )

    if cached is not None and cached.get("source_db") == "boltz_failed":
        cached["geometry"] = (
            json.loads(cached["geometry_json"])
            if isinstance(cached.get("geometry_json"), str)
            else (cached.get("geometry") or {})
        )
        cached["smiles"] = canonical_smiles
        cached["execution_status"] = "failed"
        cached["first_folded_at_utc"] = cached.get("first_folded_at_utc") or cached.get("created_at")
        cached["run_id"] = cached.get("run_id")
        cached["invocation_run_id"] = run_id
        cached["was_cached_in_this_invocation"] = True
        return cached

    cached_cif_resolved = resolve_repo_path(cached.get("cif_path")) if cached else None
    if cached is not None and cached_cif_resolved is not None and cached_cif_resolved.exists():
        rel_cif = relativize_repo_path(cached_cif_resolved)
        # Preserve persisted original execution provenance explicitly (never fabricate a fresh timestamp!)
        first_folded_at = cached.get("first_folded_at_utc")
        orig_run_id = cached.get("run_id")
        geom_raw = cached.get("geometry_json")
        geom: dict[str, Any] = {}
        if isinstance(geom_raw, str) and geom_raw.strip() not in ("", "{}"):
            try:
                geom = json.loads(geom_raw)
            except json.JSONDecodeError:
                geom = {}
        # Compute angle-typed ChemicalFeatures geometry if not already stored
        if "total_hbonds" not in geom or (active_site_resnums and "active_site_hbonds" not in geom):
            gs = analyze_cif_binding_geometry(
                str(cached_cif_resolved),
                canonical_smiles,
                ligand_chain_id=ligand_chain_id,
                cofactor_chain_ids=cof_chain_ids,
                active_site_resnums=active_site_resnums,
            )
            geom = gs.model_dump()
            # Persist enriched row into litmus_bio.db
            rec = {
                "target_slug": target_slug,
                "target_hash": target_hash,
                "inchikey": inchikey,
                "model_version": BOLTZ_MODEL_VERSION,
                "preset": preset,
                "smiles": canonical_smiles,
                "cif_path": rel_cif,
                "affinity_probability": cached.get("affinity_probability"),
                "affinity_pred_value": cached.get("affinity_pred_value"),
                "iptm": cached.get("iptm"),
                "plddt_ligand": gs.ligand_plddt if gs.ligand_plddt is not None else cached.get("plddt_ligand"),
                "strain_local_kcal": gs.strain_local_kcal if gs.strain_local_kcal is not None else cached.get("strain_local_kcal"),
                "strain_global_kcal": gs.strain_global_kcal if gs.strain_global_kcal is not None else cached.get("strain_global_kcal"),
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
            cache.save_fold(rec)
            return rec
        cached["cif_path"] = rel_cif
        cached["geometry"] = geom
        cached["smiles"] = canonical_smiles
        cached["execution_status"] = "reused_cache"
        cached["first_folded_at_utc"] = first_folded_at
        cached["run_id"] = orig_run_id
        cached["invocation_run_id"] = run_id
        cached["was_cached_in_this_invocation"] = True
        return cached

    # Ensure sufficient disk space before invoking Boltz-2
    prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)

    runner = runner or LocalBoltzMPSRunner()
    req = CoFoldRequest(
        target_slug=target_slug,
        target_hash=target_hash,
        protein_sequence=sequence,
        inchikey=inchikey,
        ligand_smiles=canonical_smiles,
        preset=preset,
        output_dir=BOLTZ_OUT_ROOT,
        msa_path=msa_path if (msa_path and msa_path.exists()) else None,
        cofactors=cofactors,
        ligand_chain_id=ligand_chain_id,
    )
    try:
        res = runner.cofold(req)
    except (RuntimeError, TimeoutError, ValueError) as exc:
        err_rec = {
            "target_slug": target_slug,
            "target_hash": target_hash,
            "inchikey": inchikey,
            "model_version": BOLTZ_MODEL_VERSION,
            "preset": preset,
            "smiles": canonical_smiles,
            "cif_path": None,
            "affinity_probability": None,
            "affinity_pred_value": None,
            "iptm": None,
            "plddt_ligand": None,
            "strain_local_kcal": None,
            "strain_global_kcal": None,
            "geometry": {"fold_error": str(exc)[:500]},
            "confidence": {},
            "wall_clock_sec": None,
            "peak_rss_mb": None,
            "source_db": "boltz_failed",
            "execution_status": "failed",
        }
        cache.save_fold(err_rec)
        return err_rec

    # Cache freshly generated MSA if none existed yet so subsequent ligands skip MSA server
    if msa_path is not None and not msa_path.exists() and res.generated_msa_path is not None:
        _sanitize_cached_msa(res.generated_msa_path, msa_path)

    geom_summary = analyze_cif_binding_geometry(
        res.cif_path,
        canonical_smiles,
        ligand_chain_id=ligand_chain_id,
        cofactor_chain_ids=cof_chain_ids,
        active_site_resnums=active_site_resnums,
    )
    geom = geom_summary.model_dump()

    folded_now = datetime.now(UTC).isoformat()
    effective_run_id = run_id or f"run_{folded_now}"
    # Write disk provenance attestation alongside the fold output dir so disk recovery only imports verified inputs
    try:
        att_dir = BOLTZ_OUT_ROOT / f"{target_slug}_{inchikey}_{preset}"
        att_dir.mkdir(parents=True, exist_ok=True)
        (att_dir / "litmus_provenance.json").write_text(
            json.dumps(
                {
                    "target_slug": target_slug,
                    "target_hash": target_hash,
                    "inchikey": inchikey,
                    "canonical_smiles": canonical_smiles,
                    "model_version": BOLTZ_MODEL_VERSION,
                    "preset": preset,
                    "run_id": effective_run_id,
                    "first_folded_at_utc": folded_now,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    rec = {
        "target_slug": target_slug,
        "target_hash": target_hash,
        "inchikey": inchikey,
        "model_version": BOLTZ_MODEL_VERSION,
        "preset": preset,
        "smiles": canonical_smiles,
        "cif_path": relativize_repo_path(res.cif_path),
        "affinity_probability": res.affinity_probability,
        "affinity_pred_value": res.affinity_pred_value,
        "iptm": res.iptm,
        "plddt_ligand": geom_summary.ligand_plddt if geom_summary.ligand_plddt is not None else res.plddt_ligand,
        "strain_local_kcal": geom_summary.strain_local_kcal,
        "strain_global_kcal": geom_summary.strain_global_kcal,
        "geometry": geom,
        "confidence": res.confidence_json,
        "wall_clock_sec": round(float(res.wall_clock_sec), 2),
        "peak_rss_mb": res.peak_rss_mb,
        "source_db": "litmus_bio_mps",
        "execution_status": "executed_fresh",
        "first_folded_at_utc": folded_now,
        "run_id": effective_run_id,
        "invocation_run_id": effective_run_id,
        "was_cached_in_this_invocation": False,
    }
    cache.save_fold(rec)
    return rec


def default_msa_path(target_slug: str, target_hash: str) -> Path:
    return MSA_CACHE_DIR / f"{target_slug}_{target_hash[:12]}.a3m"
