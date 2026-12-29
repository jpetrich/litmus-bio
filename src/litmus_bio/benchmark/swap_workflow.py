"""Model-agnostic paired protein-swap & score calibration workflow (`litmus swap-plan` / `litmus score-swap`).

Works with ANY 3D docking or co-folding model (Boltz-2, Chai-1, GNINA, AutoDock Vina, AlphaFold3):
- `build_swap_manifest`: validates hygiene, parent-vs-salt consistency, pre-cutoff RCSB PDB leakage
  on BOTH intended and control targets (fail-closed on RCSB errors), reciprocal control-target
  inactivity across PubChem + ChEMBL + BindingDB (blocks dual-actives), and protein-blind/property
  shortcuts (`check_benchmark_shortcuts`), emitting a SHA-256 signed `swap_manifest.json`.
- `evaluate_paired_swap`: evaluates paired `(score_intended, score_control)` tables (supporting both
  `higher_is_better=True` probabilities and `higher_is_better=False` Vina kcal/mol energies),
  computing Intended/Control ROC-AUC [95% CI], group-aware paired bootstrap ΔAUC + permutation p-value,
  close-analog Difference-in-Differences (ΔΔscore) with leave-one-cluster-out sensitivity, and a
  Target Score Calibration Table comparing fixed cutoffs vs. inactive-decoy-calibrated Z-scores.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from litmus_bio.audit.provenance import (
    _COMMON_PDB_NONDRUG_CCD,
    _INCHIKEY_RE,
    _parse_iso_date_prefix,
    _parse_smiles_with_inchikey,
    fetch_pdb_cocrystals_for_uniprot,
    triage_compound_batch,
)
from litmus_bio.benchmark.backends.external import validate_single_compound_smiles
from litmus_bio.benchmark.baselines import check_benchmark_shortcuts
from litmus_bio.benchmark.runner import compute_target_hash
from litmus_bio.benchmark.stats import (
    assess_sar_probability_saturation,
    bootstrap_roc_auc_ci,
    clopper_pearson_ci,
    evaluate_did_pairs,
    orient_scores_higher_is_better,
    paired_bootstrap_delta_auc,
)
from litmus_bio.benchmark.validation import partition_swap_groups
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    evaluate_chemical_hygiene,
    standardize_single_api_parent,
)
from litmus_bio.chem.identity import compute_morgan_tanimoto
from litmus_bio.chem.io import (
    SWAP_ID_ALIASES,
    SWAP_INCHIKEY_ALIASES,
    SWAP_SMILES_ALIASES,
    extract_swap_identifiers,
    read_tabular_records,
    select_first_alias_value,
    validate_unique_case_insensitive_keys,
)
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.chem.reconcile import reconcile_reference_structure
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    UNIPROT_BASE,
    USER_AGENT,
    http_get_json_resilient,
    resolve_target_specs_path,
    validate_finite_float,
    validate_iso_date,
)

_ACTIVE_CONTROL_VERDICTS = {
    "CONFIRMED_ACTIVE",
    "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED",
    "STRUCTURAL_DIRECT_CONTACT_ONLY",
}
_RESERVED_CUSTOM_ID_COLS: frozenset[str] = frozenset(
    {
        *(a.lower() for a in SWAP_SMILES_ALIASES),
        *(a.lower() for a in SWAP_INCHIKEY_ALIASES),
        "label",
        "group",
        "cluster",
        "score_intended",
        "score_control",
        "pose_intended",
        "pose_control",
        "affinity_intended",
        "affinity_control",
        "source_row_intended",
        "source_row_control",
        "_structure_warnings",
        "_primary_id_col",
        "_primary_smiles_col",
    }
)


def _validate_int_param(
    value: Any,
    *,
    field_name: str,
    min_value: int | None = None,
) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Invalid {field_name} {value!r}; expected an integer.")  # noqa: TRY004
    iv = int(value)
    if min_value is not None and iv < min_value:
        raise ValueError(f"Invalid {field_name} {value!r}; expected >= {min_value}.")
    return iv


def _parse_strict_binary_label(raw: Any) -> int | None:
    """Parse strict binary label 0/1 (accepts int/np.integer 0/1 or stripped '0'/'1'; rejects bool/float/other)."""
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        return iv if iv in (0, 1) else None
    if isinstance(raw, str):
        s = raw.strip()
        if s in ("0", "1"):
            return int(s)
    return None


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest over a swap manifest (excluding `manifest_sha256` itself)."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest_signature(manifest: Mapping[str, Any]) -> bool:
    """Verify that a swap manifest carries a valid, non-empty SHA-256 integrity digest."""
    if not isinstance(manifest, Mapping):
        return False
    expected = manifest.get("manifest_sha256")
    if not isinstance(expected, str) or not expected:
        return False
    try:
        computed = compute_manifest_sha256(manifest)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, computed)


def _normalize_cofactor_codes(cofactors: Sequence[Any] | None) -> list[str]:
    if isinstance(cofactors, (str, bytes)):
        raise ValueError("cofactors must be a sequence of CCD codes, not a bare string.")  # noqa: TRY004
    out: list[str] = []
    for c in cofactors or []:
        if isinstance(c, dict):
            code = str(c.get("ccd") or "").strip().upper()
        else:
            code = str(c).strip().upper()
        if code:
            out.append(code)
    return out


def resolve_target_for_swap(
    uniprot_id: str,
    *,
    cofactors: list[str] | None = None,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve target sequence, name, and target_hash from bundled target_specs.json or live UniProt."""
    if not isinstance(uniprot_id, str) or not uniprot_id.strip():
        raise ValueError("uniprot_id must be a non-empty UniProt accession.")
    uid = uniprot_id.strip().upper()
    requested_cofactors = _normalize_cofactor_codes(cofactors)

    specs_path = resolve_target_specs_path()
    if specs_path is not None and specs_path.is_file():
        try:
            specs = json.loads(specs_path.read_text(encoding="utf-8"))
            if isinstance(specs, dict):
                # Prefer a bundled spec matching both uniprot_id and cofactors (or holo spec if cofactors omitted)
                candidates: list[tuple[str, dict[str, Any]]] = [
                    (slug, spec)
                    for slug, spec in specs.items()
                    if isinstance(spec, dict) and str(spec.get("uniprot_id") or "").strip().upper() == uid
                ]
                if candidates:
                    chosen_slug, chosen = candidates[0]
                    if cofactors is None:
                        for slug, spec in candidates:
                            if "holo" in slug.lower():
                                chosen_slug, chosen = slug, spec
                                break
                    elif not requested_cofactors:
                        apo_match = next(
                            (
                                (slug, spec)
                                for slug, spec in candidates
                                if not _normalize_cofactor_codes(spec.get("cofactors"))
                                and "holo" not in slug.lower()
                            ),
                            None,
                        )
                        if apo_match is not None:
                            chosen_slug, chosen = apo_match
                        else:
                            non_holo = next(
                                ((slug, spec) for slug, spec in candidates if "holo" not in slug.lower()),
                                None,
                            )
                            if non_holo is not None:
                                chosen_slug, chosen = non_holo
                            elif chosen_slug.lower().endswith("-holo"):
                                chosen_slug = f"{chosen_slug[:-5]}-apo"
                            else:
                                chosen_slug = f"{chosen_slug}-apo"
                    else:
                        for slug, spec in candidates:
                            spec_cofs = _normalize_cofactor_codes(spec.get("cofactors"))
                            if spec_cofs == requested_cofactors:
                                chosen_slug, chosen = slug, spec
                                break
                    eff_cofs = (
                        requested_cofactors
                        if cofactors is not None
                        else _normalize_cofactor_codes(chosen.get("cofactors"))
                    )
                    raw_seq = chosen.get("sequence")
                    if isinstance(raw_seq, str) and raw_seq.strip():
                        seq = raw_seq.strip()
                        raw_tname = chosen.get("target_name")
                        raw_gene = chosen.get("gene")
                        tname = (
                            raw_tname.strip()
                            if isinstance(raw_tname, str) and raw_tname.strip()
                            else (
                                raw_gene.strip()
                                if isinstance(raw_gene, str) and raw_gene.strip()
                                else uid
                            )
                        )
                        thash = compute_target_hash(target_slug=chosen_slug, sequence=seq, cofactors=eff_cofs)
                        return {
                            "uniprot_id": uid,
                            "target_slug": chosen_slug,
                            "target_name": tname,
                            "sequence_length": len(seq),
                            "cofactors": eff_cofs,
                            "target_hash": thash,
                            "source": "bundled_target_specs",
                        }, None
        except (OSError, ValueError, KeyError, TypeError):
            pass

    # Fallback: live UniProt REST JSON
    local_cache = cache or LitmusCache()
    ckey = f"uniprot_seq_v1:{uid}"
    cached = local_cache.get_json("uniprot_swap_target_v1", ckey)
    if (
        isinstance(cached, dict)
        and isinstance(cached.get("sequence"), str)
        and cached["sequence"].strip()
        and (cached.get("target_name") is None or isinstance(cached.get("target_name"), str))
    ):
        seq = cached["sequence"].strip()
        slug = f"{uid.lower()}-uniprot"
        thash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=requested_cofactors)
        raw_tname = cached.get("target_name")
        tname = raw_tname.strip() if isinstance(raw_tname, str) and raw_tname.strip() else uid
        return {
            "uniprot_id": uid,
            "target_slug": slug,
            "target_name": tname,
            "sequence": seq,
            "sequence_length": len(seq),
            "cofactors": requested_cofactors,
            "target_hash": thash,
            "source": "uniprot_rest_cached",
        }, None

    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    try:
        res = http_get_json_resilient(sess, f"{UNIPROT_BASE}/{uid}.json", retries=2, timeout=20.0)
        if not res.ok or not isinstance(res.data, dict):
            return None, f"uniprot_lookup_failed:{uid}:{res.error or res.status_code}"
        primary_acc = str(res.data.get("primaryAccession") or "").strip().upper()
        raw_sec = res.data.get("secondaryAccessions")
        secondary_accs = (
            {
                str(acc).strip().upper()
                for acc in raw_sec
                if acc is not None and str(acc).strip()
            }
            if isinstance(raw_sec, list)
            else set()
        )
        if primary_acc != uid and uid not in secondary_accs:
            return None, f"uniprot_accession_mismatch:requested={uid}:got={primary_acc or 'missing'}"
        seq_obj = res.data.get("sequence")
        raw_seq = seq_obj.get("value") if isinstance(seq_obj, dict) else None
        seq = raw_seq.strip() if isinstance(raw_seq, str) else ""
        if not seq:
            return None, f"uniprot_missing_sequence:{uid}"
        desc = res.data.get("proteinDescription")
        rec_name_obj = desc.get("recommendedName") if isinstance(desc, dict) else None
        full_name_obj = rec_name_obj.get("fullName") if isinstance(rec_name_obj, dict) else None
        rec_name = full_name_obj.get("value") if isinstance(full_name_obj, dict) else None
        tname = rec_name.strip() if isinstance(rec_name, str) and rec_name.strip() else uid
        local_cache.set_json("uniprot_swap_target_v1", ckey, {"sequence": seq, "target_name": tname})
        slug = f"{uid.lower()}-uniprot"
        thash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=requested_cofactors)
        return {
            "uniprot_id": uid,
            "target_slug": slug,
            "target_name": tname,
            "sequence": seq,
            "sequence_length": len(seq),
            "cofactors": requested_cofactors,
            "target_hash": thash,
            "source": "uniprot_rest_live",
        }, None
    finally:
        if own_client:
            sess.close()


def _find_unresolved_pdb_ligands(
    pdb_ligs: Sequence[dict[str, Any]],
    cutoff_date: str,
) -> list[dict[str, Any]]:
    """Return pre-cutoff or unknown-date PDB ligands whose structure or release date cannot be verified."""
    cutoff_date = validate_iso_date(cutoff_date, field_name="cutoff_date")
    unresolved: list[dict[str, Any]] = []
    for lig in pdb_ligs:
        rel_date = _parse_iso_date_prefix(lig.get("release_date"))
        if rel_date is not None and rel_date >= cutoff_date:
            continue
        pdb_id = str(lig.get("pdb_id") or "").strip()
        ccd_id = str(lig.get("ccd_id") or "").strip().upper()
        rec = reconcile_reference_structure(
            lig.get("inchikey"),
            lig.get("smiles"),
            require_raw_match=False,
        )
        raw_ik = lig.get("inchikey")
        ik_norm = raw_ik.strip().upper() if isinstance(raw_ik, str) and raw_ik.strip() else ""
        lig_ik = rec.deposited_inchikey or (ik_norm or None)
        reason = lig.get("unresolved_reason") or lig.get("disagreement_reason") or rec.disagreement_reason
        if reason:
            entry: dict[str, Any] = {
                "pdb_id": pdb_id,
                "ccd_id": ccd_id,
                "inchikey": lig_ik,
                "release_date": rel_date,
                "reason": str(reason),
            }
            if rec.derived_raw_inchikey is not None and rec.disagreement_reason is not None:
                entry["derived_inchikey"] = rec.derived_raw_inchikey
            unresolved.append(entry)
            continue
        if rel_date is None:
            unresolved.append(
                {
                    "pdb_id": pdb_id,
                    "ccd_id": ccd_id,
                    "inchikey": lig_ik,
                    "release_date": None,
                    "reason": "missing_release_date",
                }
            )
            continue
        if bool(lig.get("is_common_nondrug")) or ccd_id in _COMMON_PDB_NONDRUG_CCD:
            continue
        if rec.unresolved_reason is not None:
            unresolved.append(
                {
                    "pdb_id": pdb_id,
                    "ccd_id": ccd_id,
                    "inchikey": lig_ik,
                    "release_date": rel_date,
                    "reason": rec.unresolved_reason,
                }
            )
    unresolved.sort(key=lambda u: (u["pdb_id"], u["ccd_id"], u["reason"], u["inchikey"] or ""))
    return unresolved


def _max_pre_cutoff_pdb_tanimoto(
    smiles: str,
    pdb_ligs: Sequence[dict[str, Any]],
    cutoff_date: str,
    *,
    inchikey: str | None = None,
) -> tuple[float, str | None]:
    cutoff_date = validate_iso_date(cutoff_date, field_name="cutoff_date")
    cand_ik: str | None = None
    if isinstance(inchikey, str) and inchikey.strip():
        cand_ik = inchikey.strip().upper()
    elif isinstance(smiles, str) and smiles.strip():
        mol_c, derived_c = _parse_smiles_with_inchikey(smiles.strip())
        if derived_c:
            cand_ik = derived_c
        if mol_c is not None and "." in smiles:
            try:
                part_c = classify_mixture_fragments(smiles.strip())
                if part_c.parent_inchikey:
                    cand_ik = part_c.parent_inchikey.upper()
            except ValueError:
                pass

    best_exact_tie: tuple[str, str, str] | None = None
    best_exact_pdb: str | None = None
    max_t = 0.0
    max_pdb: str | None = None
    best_fuzzy_tie: tuple[str, str, str] | None = None

    for lig in pdb_ligs:
        rel_date = _parse_iso_date_prefix(lig.get("release_date"))
        if rel_date is not None and rel_date >= cutoff_date:
            continue
        pdb_id = str(lig.get("pdb_id") or "").strip()
        ccd_id = str(lig.get("ccd_id") or "").strip().upper()
        tie_key = (rel_date or "9999-99-99", pdb_id.upper(), ccd_id)

        rec = reconcile_reference_structure(
            lig.get("inchikey"),
            lig.get("smiles"),
            require_raw_match=False,
        )
        # Do not silently treat disagreeing structures as clean matches.
        if rec.disagreement_reason is not None or lig.get("disagreement_reason"):
            continue

        # Stage 1: exact pre-cutoff identity BEFORE non-drug / size filtering.
        exact_keys = {k for k in (rec.deposited_inchikey, rec.derived_raw_inchikey, rec.parent_inchikey) if k}
        if cand_ik and cand_ik in exact_keys:
            if best_exact_tie is None or tie_key < best_exact_tie:
                best_exact_tie = tie_key
                best_exact_pdb = pdb_id
            continue

        # Stage 2: fuzzy structural similarity (non-buffer drug-like ligands only).
        if bool(lig.get("is_common_nondrug")) or ccd_id in _COMMON_PDB_NONDRUG_CCD:
            continue
        if rec.unresolved_reason is not None or not rec.raw_smiles:
            continue
        t = compute_morgan_tanimoto(smiles, rec.raw_smiles)
        if t > max_t or (
            t == max_t and t > 0.0 and (best_fuzzy_tie is None or tie_key < best_fuzzy_tie)
        ):
            max_t = t
            max_pdb = pdb_id
            best_fuzzy_tie = tie_key

    if best_exact_pdb is not None:
        return 1.0, best_exact_pdb
    return round(max_t, 4), max_pdb


def _typed_identifiers(fields: Iterable[tuple[str, str]], row_label: str) -> dict[str, str]:
    """Use one PubChem CID namespace. Keep sample, lab and other IDs distinct."""
    result: dict[str, str] = {}
    for column, raw in fields:
        key = str(column).strip().lower()
        if key == "pubchem_cid":
            key = "cid"
        value = "" if raw is None else str(raw).strip()
        if not key or not value:
            continue
        if key in result and result[key] != value:
            raise ValueError(f"{row_label} has contradictory identifiers for {key!r}.")
        result[key] = value
    return result


def _parse_and_validate_swap_candidates(
    candidates: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], list[str], list[str]]:
    parsed_rows: list[dict[str, Any]] = []
    hygiene_failures: list[dict[str, Any]] = []
    structure_conflicts: list[str] = []
    identifier_conflicts: list[str] = []
    label_errors: list[str] = []
    group_conflicts: list[str] = []
    for idx, raw in enumerate(candidates):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Candidate row {idx + 1} must be a mapping (got {type(raw).__name__}).")  # noqa: TRY004
        primary_id_hint = raw.get("_primary_id_col")
        primary_smiles_hint = raw.get("_primary_smiles_col")
        clean_raw = {k: v for k, v in raw.items() if k not in ("_primary_id_col", "_primary_smiles_col")}
        extracted = extract_swap_identifiers(clean_raw, row_label=f"Candidate row {idx + 1}")
        try:
            ident_map = _typed_identifiers(extracted["ids"], f"Candidate row {idx + 1}")
        except ValueError as exc:
            identifier_conflicts.append(str(exc))
            continue
        primary_col_key: str | None = None
        if isinstance(primary_id_hint, str) and primary_id_hint.strip():
            _, explicit_id_val = select_first_alias_value(clean_raw, SWAP_ID_ALIASES, explicit_key=primary_id_hint)
            pk_low = primary_id_hint.strip().lower()
            primary_col_key = "cid" if pk_low == "pubchem_cid" else pk_low
            if explicit_id_val and primary_col_key not in _RESERVED_CUSTOM_ID_COLS:
                if primary_col_key in ident_map and ident_map[primary_col_key] != explicit_id_val:
                    identifier_conflicts.append(f"Candidate row {idx + 1} has contradictory identifiers for {primary_col_key!r}.")
                    continue
                ident_map[primary_col_key] = explicit_id_val
            row_display = explicit_id_val or f"row_{idx + 1}"
        else:
            _, explicit_id_val = select_first_alias_value(clean_raw, SWAP_ID_ALIASES)
            row_display = explicit_id_val or f"row_{idx + 1}"
        primary_smi_key, smi = select_first_alias_value(
            clean_raw,
            SWAP_SMILES_ALIASES,
            explicit_key=primary_smiles_hint if (isinstance(primary_smiles_hint, str) and primary_smiles_hint.strip()) else None,
        )
        low_raw = {str(k).strip().lower(): v for k, v in clean_raw.items()}
        lbl_raw = low_raw.get("label")
        if lbl_raw is None:
            label_errors.append(f"Row {idx + 1} ({row_display}) is missing binary `label`.")
            continue
        lbl = _parse_strict_binary_label(lbl_raw)
        if lbl is None:
            label_errors.append(f"Row {idx + 1} ({row_display}) has invalid binary `label`: {lbl_raw!r}.")
            continue
        g_raw = "" if low_raw.get("group") is None else str(low_raw.get("group")).strip()
        c_raw = "" if low_raw.get("cluster") is None else str(low_raw.get("cluster")).strip()
        if g_raw and c_raw and g_raw != c_raw:
            group_conflicts.append(f"row {idx + 1} ({row_display}): conflicting group={g_raw!r} vs cluster={c_raw!r}")
            continue
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
        if mol is None or mol.GetNumAtoms() == 0:
            hygiene_failures.append({"id": row_display, "smiles": smi, "reasons": ["invalid_smiles"]})
            continue
        hyg = evaluate_chemical_hygiene(smi)
        part = classify_mixture_fragments(smi)
        if not hyg.passed or part.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE") or not part.parent_inchikey or not part.parent_canonical_smiles:
            hygiene_failures.append({"id": row_display, "smiles": smi, "reasons": list(hyg.reasons) or [part.kind]})
            continue
        p_ik = part.parent_inchikey.upper()
        row_conflict = False
        for col_k, ik_val in extracted["inchikeys"]:
            if ik_val.upper() != p_ik:
                structure_conflicts.append(f"row {idx + 1} ({row_display}): {col_k}={ik_val!r} != standardized InChIKey {p_ik!r}")
                row_conflict = True
        for col_k, other_smi in extracted["smiles"]:
            if primary_smi_key is not None and col_k == primary_smi_key:
                continue
            other_mol = Chem.MolFromSmiles(other_smi) if isinstance(other_smi, str) and other_smi.strip() else None
            if other_mol is None or other_mol.GetNumAtoms() == 0:
                structure_conflicts.append(f"row {idx + 1} ({row_display}): secondary SMILES column {col_k!r} is invalid ({other_smi!r})")
                row_conflict = True
                continue
            try:
                other_part = classify_mixture_fragments(other_smi)
            except ValueError:
                structure_conflicts.append(f"row {idx + 1} ({row_display}): secondary SMILES column {col_k!r} failed standardization")
                row_conflict = True
                continue
            if other_part.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE") or not other_part.parent_inchikey or other_part.parent_inchikey.upper() != p_ik:
                structure_conflicts.append(f"row {idx + 1} ({row_display}): {col_k} resolves to {other_part.parent_inchikey!r} != {p_ik!r}")
                row_conflict = True
        if row_conflict:
            continue
        parsed_rows.append({
            "idx": idx, "p_ik": p_ik, "p_smi": part.parent_canonical_smiles, "raw_smiles": smi,
            "label": lbl, "group": g_raw or c_raw or None, "ident_map": ident_map,
            "primary_col_key": primary_col_key,
        })
    return parsed_rows, hygiene_failures, structure_conflicts, identifier_conflicts, label_errors, group_conflicts


def _deduplicate_swap_candidates_by_parent(
    parsed_rows: Sequence[dict[str, Any]],
    group_conflicts: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str], list[str], int]:
    rows_by_parent: dict[str, list[dict[str, Any]]] = {}
    typed_id_to_parents: dict[tuple[str, str], set[str]] = {}
    for pr in parsed_rows:
        p_ik = pr["p_ik"]
        rows_by_parent.setdefault(p_ik, []).append(pr)
        for col_low, id_val in pr["ident_map"].items():
            typed_id_to_parents.setdefault((col_low, id_val), set()).add(p_ik)
    duplicate_typed_ids = sorted(
        f"{col_low}={id_val!r}" for (col_low, id_val), parents in typed_id_to_parents.items() if len(parents) > 1
    )
    cleaned: list[dict[str, Any]] = []
    salt_conflicts: list[str] = []
    within_parent_id_conflicts: list[str] = []
    benign_duplicate_count = 0
    for p_ik, p_rows in rows_by_parent.items():
        labs = {r["label"] for r in p_rows}
        if len(labs) > 1:
            salt_conflicts.append(p_ik)
        merged_ident_map: dict[str, str] = {}
        fallback_display_vals: dict[str, str] = {}
        parent_has_id_conflict = False
        for col_low in sorted({k for r in p_rows for k in r["ident_map"]}):
            vals = sorted({r["ident_map"][col_low] for r in p_rows if col_low in r["ident_map"]})
            if len(vals) > 1:
                within_parent_id_conflicts.append(f"{p_ik}: conflicting {col_low}={vals}")
                parent_has_id_conflict = True
                fallback_display_vals[col_low] = vals[0]
            elif vals:
                merged_ident_map[col_low] = vals[0]
                fallback_display_vals[col_low] = vals[0]
        groups_seen = {r["group"] for r in p_rows}
        parent_has_group_conflict = len(groups_seen) > 1
        if parent_has_group_conflict:
            pretty = sorted("None" if g is None else repr(g) for g in groups_seen)
            group_conflicts.append(f"{p_ik}: conflicting group/cluster values {pretty}")
            non_none_groups = sorted(g for g in groups_seen if g is not None)
            merged_group: str | None = non_none_groups[0] if non_none_groups else None
        else:
            merged_group = next(iter(groups_seen))
        if len(p_rows) > 1 and len(labs) == 1 and not parent_has_id_conflict and not parent_has_group_conflict:
            benign_duplicate_count += len(p_rows) - 1
        explicit_pkeys = sorted({r["primary_col_key"] for r in p_rows if r["primary_col_key"]})
        cid_label = ""
        if explicit_pkeys:
            pk = explicit_pkeys[0]
            cid_label = merged_ident_map.get(pk) or fallback_display_vals.get(pk) or ""
        else:
            for alias in SWAP_ID_ALIASES:
                norm_a = "cid" if alias.lower() == "pubchem_cid" else alias.lower()
                if norm_a in merged_ident_map:
                    cid_label = merged_ident_map[norm_a]
                    break
                if norm_a in fallback_display_vals:
                    cid_label = fallback_display_vals[norm_a]
                    break
        if not cid_label:
            cid_label = f"row_{p_rows[0]['idx'] + 1}"
        p_smi = p_rows[0]["p_smi"]
        raw_smiles = p_smi if any(r["raw_smiles"] == p_smi for r in p_rows) else min(r["raw_smiles"] for r in p_rows)
        react = profile_chemical_reactivity(p_smi)
        cand_entry: dict[str, Any] = {
            "id": cid_label, "smiles": p_smi, "raw_smiles": raw_smiles, "inchikey": p_ik,
            "connectivity": p_ik[:14], "label": min(labs), "group": merged_group,
            "reactivity_tier": react.tier,
            "warheads": list(react.warhead_names) + list(react.indiscriminate_alert_names),
            "max_pdb_tanimoto_intended": None, "max_pdb_tanimoto_control": None,
            "control_target_verdict": None,
        }
        if merged_ident_map:
            cand_entry["identifiers"] = dict(sorted(merged_ident_map.items()))
        cleaned.append(cand_entry)
    return cleaned, duplicate_typed_ids, salt_conflicts, within_parent_id_conflicts, benign_duplicate_count


def _run_swap_pdb_leakage_preflight(
    cleaned: list[dict[str, Any]], *, int_uid: str, ctrl_uid: str,
    pdb_cutoff_date: str, max_pdb_tanimoto: float, sess: httpx.Client,
    local_cache: LitmusCache, hold_reasons: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    int_ligs, int_cnt, int_fail = fetch_pdb_cocrystals_for_uniprot(int_uid, client=sess, cache=local_cache, include_common_nondrugs=True)
    ctrl_ligs, ctrl_cnt, ctrl_fail = fetch_pdb_cocrystals_for_uniprot(ctrl_uid, client=sess, cache=local_cache, include_common_nondrugs=True)
    int_unresolved = _find_unresolved_pdb_ligands(int_ligs, pdb_cutoff_date)
    ctrl_unresolved = _find_unresolved_pdb_ligands(ctrl_ligs, pdb_cutoff_date)
    summary: dict[str, Any] = {
        "checked": True, "cutoff_date": pdb_cutoff_date,
        "intended_pdb_entries": int_cnt, "control_pdb_entries": ctrl_cnt,
        "intended_errors": [f.model_dump() for f in int_fail],
        "control_errors": [f.model_dump() for f in ctrl_fail],
        "intended_unresolved_ligands": int_unresolved,
        "control_unresolved_ligands": ctrl_unresolved,
    }
    if int_fail or ctrl_fail:
        hold_reasons.append(f"RCSB PDB pre-cutoff leakage check failed closed (intended_errors={len(int_fail)}, control_errors={len(ctrl_fail)}).")
    hits: list[dict[str, Any]] = []
    for row in cleaned:
        t_int, pdb_int = None, None
        if not int_fail:
            t_int, pdb_int = _max_pre_cutoff_pdb_tanimoto(row["smiles"], int_ligs, pdb_cutoff_date, inchikey=row["inchikey"])
            row["max_pdb_tanimoto_intended"] = t_int
        elif int_ligs:
            ti, pi = _max_pre_cutoff_pdb_tanimoto(row["smiles"], int_ligs, pdb_cutoff_date, inchikey=row["inchikey"])
            if pi is not None and ti >= max_pdb_tanimoto:
                t_int, pdb_int = ti, pi
                row["max_pdb_tanimoto_intended"] = ti
        t_ctrl, pdb_ctrl = None, None
        if not ctrl_fail:
            t_ctrl, pdb_ctrl = _max_pre_cutoff_pdb_tanimoto(row["smiles"], ctrl_ligs, pdb_cutoff_date, inchikey=row["inchikey"])
            row["max_pdb_tanimoto_control"] = t_ctrl
        elif ctrl_ligs:
            tc, pc = _max_pre_cutoff_pdb_tanimoto(row["smiles"], ctrl_ligs, pdb_cutoff_date, inchikey=row["inchikey"])
            if pc is not None and tc >= max_pdb_tanimoto:
                t_ctrl, pdb_ctrl = tc, pc
                row["max_pdb_tanimoto_control"] = tc
        if (pdb_int is not None and t_int is not None and t_int >= max_pdb_tanimoto) or (pdb_ctrl is not None and t_ctrl is not None and t_ctrl >= max_pdb_tanimoto):
            hits.append({"id": row["id"], "inchikey": row["inchikey"], "max_pdb_tanimoto_intended": t_int, "pdb_intended": pdb_int, "max_pdb_tanimoto_control": t_ctrl, "pdb_control": pdb_ctrl})
    if hits:
        hold_reasons.append(f"{len(hits)} candidate(s) exceed pre-cutoff PDB Tanimoto cap ({max_pdb_tanimoto:.2f}).")
    if int_unresolved or ctrl_unresolved:
        hold_reasons.append(f"RCSB PDB pre-cutoff leakage check found unresolved ligand(s) (intended_unresolved={len(int_unresolved)}, control_unresolved={len(ctrl_unresolved)}).")
    return summary, hits


def _run_swap_reciprocal_control_preflight(
    cleaned: list[dict[str, Any]], *, ctrl_uid: str, include_bindingdb: bool,
    sess: httpx.Client, local_cache: LitmusCache, hold_reasons: list[str], warnings: list[str],
) -> dict[str, Any]:
    dual_actives: list[dict[str, Any]] = []
    control_active_negatives: list[dict[str, Any]] = []
    control_conflicting_positives: list[dict[str, Any]] = []
    control_conflicting_negatives: list[dict[str, Any]] = []
    control_incomplete: list[str] = []
    control_unresolved: list[dict[str, Any]] = []
    control_stereoisomer_active: list[dict[str, Any]] = []
    n_inactive = 0
    n_untested = 0
    ctrl_triage = triage_compound_batch(
        ctrl_uid, [{"compound": f"smiles:{r['smiles']}", "id": r["id"]} for r in cleaned],
        include_interference=False, include_analogs=False, include_bindingdb=include_bindingdb,
        include_full_audit=False, client=sess, cache=local_cache,
    )
    for row, item in zip(cleaned, ctrl_triage.items, strict=False):
        row["control_target_verdict"] = item.verdict
        rec = {"id": row["id"], "inchikey": row["inchikey"], "control_uniprot": ctrl_uid, "control_verdict": item.verdict}
        if not item.direct_evidence_complete:
            control_incomplete.append(row["id"])
        if item.verdict == "KNOWN_INACTIVE":
            n_inactive += 1
        elif item.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES":
            n_untested += 1
        elif item.verdict == "PRIOR_INCONCLUSIVE_UNRESOLVED":
            control_unresolved.append(rec)
        elif item.verdict == "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER":
            control_stereoisomer_active.append(rec)
        if row["label"] == 1 and item.verdict in _ACTIVE_CONTROL_VERDICTS:
            dual_actives.append(rec)
        elif row["label"] == 0 and item.verdict in _ACTIVE_CONTROL_VERDICTS:
            control_active_negatives.append(rec)
        elif item.verdict in ("CONFLICTING_EXPERIMENTAL_EVIDENCE", "AMBIGUOUS_TARGET_ATTRIBUTION"):
            (control_conflicting_positives if row["label"] == 1 else control_conflicting_negatives).append(rec)
    if n_untested:
        warnings.append(f"{n_untested}/{len(cleaned)} candidate(s) are UNTESTED (not experimentally confirmed inactive) on control target {ctrl_uid}; treat control inactivity as assumed rather than experimentally verified.")
    if control_stereoisomer_active:
        warnings.append(f"{len(control_stereoisomer_active)}/{len(cleaned)} candidate(s) are untested at exact stereochemistry but have an active stereoisomer on control target {ctrl_uid} (UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER).")
    if control_unresolved:
        warnings.append(f"{len(control_unresolved)}/{len(cleaned)} candidate(s) have unresolved/inconclusive prior evidence on control target {ctrl_uid} (PRIOR_INCONCLUSIVE_UNRESOLVED).")
        hold_reasons.append(f"{len(control_unresolved)} candidate(s) have PRIOR_INCONCLUSIVE_UNRESOLVED control-target evidence on {ctrl_uid}.")
    for lst, msg in (
        (control_incomplete, f"Reciprocal control-target provenance check incomplete for {len(control_incomplete)} compound(s)."),
        (dual_actives, f"{len(dual_actives)} intended active(s) are also active on control target {ctrl_uid} (dual-actives)."),
        (control_active_negatives, f"{len(control_active_negatives)} intended negative(s) are active on control target {ctrl_uid} (confounds control ROC-AUC)."),
        (control_conflicting_positives, f"{len(control_conflicting_positives)} intended active(s) have conflicting/ambiguous control-target provenance on {ctrl_uid}."),
        (control_conflicting_negatives, f"{len(control_conflicting_negatives)} intended negative(s) have conflicting/ambiguous control-target provenance on {ctrl_uid}."),
    ):
        if lst:
            hold_reasons.append(msg)
    return {
        "dual_actives": dual_actives, "n_control_confirmed_inactive": n_inactive,
        "n_control_untested": n_untested, "n_control_unresolved": len(control_unresolved),
        "n_control_stereoisomer_active": len(control_stereoisomer_active),
        "n_control_active_negatives": len(control_active_negatives),
        "n_control_conflicting_positives": len(control_conflicting_positives),
        "n_control_conflicting_negatives": len(control_conflicting_negatives),
    }


def _run_swap_shortcut_preflight(
    cleaned: Sequence[dict[str, Any]], *, max_protein_blind_auc: float, prop_null_tol: float,
    n_boot: int, hold_reasons: list[str], warnings: list[str],
) -> tuple[dict[str, Any], list[str], int]:
    any_have_groups, all_have_groups, known_group_rows, n_missing_group = partition_swap_groups(cleaned)
    sorted_all = sorted(cleaned, key=lambda r: (r["inchikey"], r["label"], r.get("group") or ""))
    checks_run: list[str] = []
    if all_have_groups:
        sc_rows = [{"smiles": r["smiles"], "label": r["label"], "group": r["group"]} for r in sorted_all]
        report = check_benchmark_shortcuts(sc_rows, shortcut_auc_threshold=max_protein_blind_auc, prop_null_tol=prop_null_tol, n_boot=n_boot)
        checks_run.append("pooled_and_group")
    elif any_have_groups:
        warnings.append(f"Partial group/cluster metadata across distinct candidates ({n_missing_group}/{len(cleaned)} missing); ran both pooled and known-group shortcut lints and placed manifest ON_HOLD.")
        hold_reasons.append(f"Incomplete group/cluster metadata ({n_missing_group}/{len(cleaned)} candidates missing group); supply group labels for every row or remove partial groups.")
        report = check_benchmark_shortcuts([{"smiles": r["smiles"], "label": r["label"]} for r in sorted_all], shortcut_auc_threshold=max_protein_blind_auc, prop_null_tol=prop_null_tol, n_boot=n_boot)
        checks_run.append("pooled")
        if sum(1 for r in known_group_rows if r["label"] == 1) >= 2 and sum(1 for r in known_group_rows if r["label"] == 0) >= 2:
            sorted_known = sorted(known_group_rows, key=lambda r: (r["inchikey"], r["label"], r.get("group") or ""))
            known_report = check_benchmark_shortcuts([{"smiles": r["smiles"], "label": r["label"], "group": r["group"]} for r in sorted_known], shortcut_auc_threshold=max_protein_blind_auc, prop_null_tol=prop_null_tol, n_boot=n_boot)
            checks_run.append("known_groups")
            report["known_groups_shortcut_lint"] = known_report
            if known_report.get("shortcut_warning"):
                hold_reasons.append("Known-group shortcut linter failed: " + "; ".join(known_report.get("warnings") or ["shortcut_warning"]))
    else:
        report = check_benchmark_shortcuts([{"smiles": r["smiles"], "label": r["label"]} for r in sorted_all], shortcut_auc_threshold=max_protein_blind_auc, prop_null_tol=prop_null_tol, n_boot=n_boot)
        checks_run.append("pooled")
    if not report.get("evaluable"):
        hold_reasons.append("Benchmark shortcut check was NOT EVALUABLE (insufficient non-overlapping compounds).")
    elif report.get("shortcut_warning"):
        hold_reasons.append("Shortcut linter failed: " + "; ".join(report.get("warnings") or ["shortcut_warning"]))
    return report, checks_run, n_missing_group


def _find_close_analog_pairs(
    cleaned: Sequence[dict[str, Any]], close_analog_min_tanimoto: float,
) -> list[dict[str, Any]]:
    actives = sorted((r for r in cleaned if r["label"] == 1), key=lambda r: (r["inchikey"], r["id"]))
    inactives = sorted((r for r in cleaned if r["label"] == 0), key=lambda r: (r["inchikey"], r["id"]))
    close_pairs: list[dict[str, Any]] = []
    for act in actives:
        best_inact: dict[str, Any] | None = None
        best_t = -1.0
        for inact in inactives:
            t = compute_morgan_tanimoto(act["smiles"], inact["smiles"])
            if best_inact is None or t > best_t or (t == best_t and (inact["inchikey"], inact["id"]) < (best_inact["inchikey"], best_inact["id"])):
                best_t = t
                best_inact = inact
        if best_inact is not None and best_t >= close_analog_min_tanimoto:
            close_pairs.append({
                "pair_id": f"{act['id']}__vs__{best_inact['id']}",
                "active_id": act["id"], "active_inchikey": act["inchikey"],
                "inactive_id": best_inact["id"], "inactive_inchikey": best_inact["inchikey"],
                "tanimoto": round(best_t, 4),
                "cluster": act.get("group") or best_inact.get("group") or "default",
            })
    return close_pairs


def build_swap_manifest(
    candidates: Sequence[dict[str, Any]],
    *,
    intended_uniprot: str,
    control_uniprot: str,
    intended_cofactors: list[str] | None = None,
    control_cofactors: list[str] | None = None,
    pdb_cutoff_date: str = BOLTZ2_PDB_CUTOFF_DATE,
    max_pdb_tanimoto: float = 0.40,
    max_protein_blind_auc: float = 0.62,
    prop_null_tol: float = 0.05,
    close_analog_min_tanimoto: float = 0.50,
    check_pdb_leakage: bool = True,
    check_reciprocal_provenance: bool = True,
    include_bindingdb: bool = True,
    n_boot: int = 400,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
) -> dict[str, Any]:
    """Audit and lock a model-agnostic paired protein-swap evaluation manifest (`swap_manifest.json`)."""
    if not isinstance(intended_uniprot, str) or not intended_uniprot.strip():
        raise ValueError("intended_uniprot must be a non-empty UniProt accession.")
    if not isinstance(control_uniprot, str) or not control_uniprot.strip():
        raise ValueError("control_uniprot must be a non-empty UniProt accession.")
    pdb_cutoff_date = validate_iso_date(pdb_cutoff_date, field_name="pdb_cutoff_date")
    max_pdb_tanimoto = validate_finite_float(max_pdb_tanimoto, field_name="max_pdb_tanimoto", min_value=0.0, max_value=1.0)
    max_protein_blind_auc = validate_finite_float(max_protein_blind_auc, field_name="max_protein_blind_auc", min_value=0.0, max_value=1.0)
    prop_null_tol = validate_finite_float(prop_null_tol, field_name="prop_null_tol", min_value=0.0, max_value=0.5)
    close_analog_min_tanimoto = validate_finite_float(close_analog_min_tanimoto, field_name="close_analog_min_tanimoto", min_value=0.0, max_value=1.0)
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    if intended_cofactors is not None:
        _normalize_cofactor_codes(intended_cofactors)
    if control_cofactors is not None:
        _normalize_cofactor_codes(control_cofactors)
    int_uid = intended_uniprot.strip().upper()
    ctrl_uid = control_uniprot.strip().upper()
    local_cache = cache or LitmusCache()
    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    hold_reasons: list[str] = []
    warnings: list[str] = []
    try:
        if int_uid == ctrl_uid:
            hold_reasons.append(f"Intended and control UniProt IDs must differ (both {int_uid}).")
        intended_spec, int_err = resolve_target_for_swap(int_uid, cofactors=intended_cofactors, client=sess, cache=local_cache)
        control_spec, ctrl_err = resolve_target_for_swap(ctrl_uid, cofactors=control_cofactors, client=sess, cache=local_cache)
        if int_err or intended_spec is None:
            hold_reasons.append(f"Failed to resolve intended target {int_uid}: {int_err}")
        if ctrl_err or control_spec is None:
            hold_reasons.append(f"Failed to resolve control target {ctrl_uid}: {ctrl_err}")
        parsed_rows, hygiene_failures, structure_conflicts, identifier_conflicts, label_errors, group_conflicts = _parse_and_validate_swap_candidates(candidates)
        cleaned, duplicate_typed_ids, salt_conflicts, within_parent_id_conflicts, benign_duplicate_count = _deduplicate_swap_candidates_by_parent(parsed_rows, group_conflicts)
        hold_reasons.extend(label_errors)
        if structure_conflicts:
            s_sc = sorted(structure_conflicts)
            hold_reasons.append(f"{len(s_sc)} candidate structural column conflict(s): {'; '.join(s_sc[:3])}.")
        if identifier_conflicts:
            s_ic = sorted(identifier_conflicts)
            hold_reasons.append(f"{len(s_ic)} candidate ID conflict(s). {' '.join(s_ic[:3])}")
        if duplicate_typed_ids:
            hold_reasons.append(f"Ambiguous duplicate identifier value(s) across distinct candidates: {duplicate_typed_ids[:5]}.")
        if within_parent_id_conflicts:
            hold_reasons.append(f"Conflicting identifier value(s) across duplicate parent rows: {sorted(within_parent_id_conflicts)[:5]}.")
        if group_conflicts:
            hold_reasons.append(f"Conflicting group/cluster metadata across candidate rows: {sorted(group_conflicts)[:5]}.")
        if hygiene_failures:
            hold_reasons.append(f"{len(hygiene_failures)} candidate(s) failed RDKit hygiene or mixture quarantine.")
        if salt_conflicts:
            s_salt = sorted(salt_conflicts)
            hold_reasons.append(f"Parent-vs-salt label discordance detected for {len(s_salt)} parent InChIKey(s): {s_salt[:5]}.")
        if benign_duplicate_count > 0:
            warnings.append(f"Deduplicated {benign_duplicate_count} duplicate parent/salt row(s) with agreeing labels.")
        n_pos = sum(1 for r in cleaned if r["label"] == 1)
        n_neg = sum(1 for r in cleaned if r["label"] == 0)
        if n_pos < 2 or n_neg < 2:
            hold_reasons.append(f"Insufficient class counts after hygiene (n_pos={n_pos}, n_neg={n_neg}; need >=2 each).")
        pdb_leakage_hits: list[dict[str, Any]] = []
        pdb_check_summary: dict[str, Any] = {"checked": check_pdb_leakage, "cutoff_date": pdb_cutoff_date}
        if check_pdb_leakage and cleaned:
            pdb_check_summary, pdb_leakage_hits = _run_swap_pdb_leakage_preflight(
                cleaned, int_uid=int_uid, ctrl_uid=ctrl_uid, pdb_cutoff_date=pdb_cutoff_date,
                max_pdb_tanimoto=max_pdb_tanimoto, sess=sess, local_cache=local_cache, hold_reasons=hold_reasons,
            )
        ctrl_stats = {
            "dual_actives": [], "n_control_confirmed_inactive": 0, "n_control_untested": 0,
            "n_control_unresolved": 0, "n_control_stereoisomer_active": 0,
            "n_control_active_negatives": 0, "n_control_conflicting_positives": 0,
            "n_control_conflicting_negatives": 0,
        }
        if check_reciprocal_provenance and cleaned:
            ctrl_stats = _run_swap_reciprocal_control_preflight(
                cleaned, ctrl_uid=ctrl_uid, include_bindingdb=include_bindingdb,
                sess=sess, local_cache=local_cache, hold_reasons=hold_reasons, warnings=warnings,
            )
        shortcut_report: dict[str, Any] | None = None
        shortcut_checks_run: list[str] = []
        n_missing_group = 0
        if n_pos >= 2 and n_neg >= 2:
            shortcut_report, shortcut_checks_run, n_missing_group = _run_swap_shortcut_preflight(
                cleaned, max_protein_blind_auc=max_protein_blind_auc, prop_null_tol=prop_null_tol,
                n_boot=n_boot, hold_reasons=hold_reasons, warnings=warnings,
            )
        close_pairs = _find_close_analog_pairs(cleaned, close_analog_min_tanimoto)
        status = "APPROVED_FOR_FOLDING" if not hold_reasons else "ON_HOLD_FAILED_PREFLIGHT"
        manifest: dict[str, Any] = {
            "schema_version": "litmus_swap_manifest_v1", "created_at_utc": datetime.now(UTC).isoformat(),
            "status": status, "hold_reasons": hold_reasons, "warnings": warnings,
            "shortcut_checks_run": shortcut_checks_run,
            "intended_target": intended_spec or {"uniprot_id": int_uid},
            "control_target": control_spec or {"uniprot_id": ctrl_uid},
            "thresholds": {
                "pdb_cutoff_date": pdb_cutoff_date, "max_pdb_tanimoto": max_pdb_tanimoto,
                "max_protein_blind_auc": max_protein_blind_auc, "prop_null_tol": prop_null_tol,
                "close_analog_min_tanimoto": close_analog_min_tanimoto,
            },
            "counts": {
                "n_input": len(candidates), "n_clean": len(cleaned), "n_pos": n_pos, "n_neg": n_neg,
                "n_missing_group": n_missing_group, "n_hygiene_failed": len(hygiene_failures),
                "n_pdb_leakage_flagged": len(pdb_leakage_hits),
                "n_dual_actives": len(ctrl_stats["dual_actives"]),
                **{k: v for k, v in ctrl_stats.items() if k != "dual_actives"},
                "n_close_analog_pairs": len(close_pairs),
            },
            "pdb_leakage_check": pdb_check_summary, "pdb_leakage_flagged": pdb_leakage_hits,
            "dual_actives": ctrl_stats["dual_actives"], "hygiene_failures": hygiene_failures,
            "shortcut_lint": shortcut_report, "candidates": cleaned, "close_analog_pairs": close_pairs,
        }
        manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
        return manifest
    finally:
        if own_client:
            sess.close()


def _paired_swap_permutation_p(
    y: np.ndarray,
    s_int: np.ndarray,
    s_ctrl: np.ndarray,
    *,
    groups: Sequence[str] | None = None,
    n_perm: int = 5000,
    seed: int = 42,
) -> float | None:
    """Two-sided paired permutation p-value for ΔAUC = AUC(intended) - AUC(control).

    Randomly flips intended vs control labels per compound (or per cluster when groups has >=4 clusters).
    Uses exact finite-sample `(k + 1) / (n_perm + 1)` floor so p=0.0000 is never emitted.
    """
    if len(np.unique(y)) < 2 or len(y) < 4:
        return None
    obs = abs(float(roc_auc_score(y, s_int)) - float(roc_auc_score(y, s_ctrl)))
    rng = np.random.default_rng(seed)

    uniq_groups = sorted(set(groups)) if groups is not None else []
    use_group_flip = groups is not None and len(uniq_groups) >= 4
    group_arr = np.asarray(list(groups)) if use_group_flip and groups is not None else None

    ge_cnt = 0
    for _ in range(n_perm):
        if use_group_flip and group_arr is not None:
            flip_g = {g for g, b in zip(uniq_groups, rng.integers(0, 2, size=len(uniq_groups)), strict=False) if b == 1}
            flips = np.array([g in flip_g for g in group_arr], dtype=bool)
        else:
            flips = rng.integers(0, 2, size=len(y)).astype(bool)
        pa = np.where(flips, s_ctrl, s_int)
        pb = np.where(flips, s_int, s_ctrl)
        d = abs(float(roc_auc_score(y, pa)) - float(roc_auc_score(y, pb)))
        if d >= obs - 1e-12:
            ge_cnt += 1
    return round((ge_cnt + 1) / (n_perm + 1), 5)


_LOGIT_DELTA_Z_WARNING = (
    "Linear Delta-Z (Z_intended - Z_control) is computed strictly on the raw linear score scale. "
    "Do NOT apply logit-transformed Delta-Z to [0, 1] probability outputs: logit stretching near p -> 0 "
    "artificially magnifies sub-0.05 paralog noise-floor jitter into multi-sigma selectivity swings."
)


def _ingest_oos_calibration_decoys(
    calibration_decoys: Sequence[dict[str, Any]] | Path | str,
    *,
    manifest_parent_iks: set[str],
    sign: float,
    sign_ctrl: float | None = None,
    fail_on_decoy_overlap: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any], list[str]]:
    """Load, standardize, and de-overlap an independent out-of-sample calibration decoy deck."""
    if isinstance(calibration_decoys, (str, Path)):
        decoy_path = Path(calibration_decoys)
        raw_rows, headers = read_tabular_records(decoy_path)
        validate_unique_case_insensitive_keys(headers, str(decoy_path))
    else:
        raw_rows = list(calibration_decoys)

    if not raw_rows:
        raise ValueError("Calibration decoy deck is empty (expected >= 4 non-overlapping decoys; recommended >= 50).")

    eff_sign_ctrl = sign if sign_ctrl is None else sign_ctrl
    manifest_conn_blocks = {ik[:14] for ik in manifest_parent_iks if len(ik) >= 14}
    warnings_out: list[str] = []
    overlapping_iks: list[str] = []
    stereo_connectivity_iks: list[str] = []
    duplicate_decoy_iks: list[str] = []
    quarantined_mixtures: list[dict[str, Any]] = []
    grouped_obs: dict[str, list[tuple[int, float, float | None]]] = {}
    clean_raw_int: list[float] = []
    clean_raw_ctrl: list[float] = []
    all_have_ctrl = True

    for d_num, d_row in enumerate(raw_rows, 1):
        label = f"Calibration decoy row {d_num}"
        if not isinstance(d_row, Mapping):
            raise ValueError(f"{label} must be a mapping (got {type(d_row).__name__}).")  # noqa: TRY004
        extracted = extract_swap_identifiers(d_row, row_label=label)
        ik_fields = extracted["inchikeys"]
        smi_fields = extracted["smiles"]
        if not ik_fields and not smi_fields:
            raise ValueError(
                f"{label} is missing required `inchikey` or `smiles` needed to verify zero parent_inchikey overlap."
            )
        distinct_iks = {v.upper() for _, v in ik_fields}
        if len(distinct_iks) > 1:
            raise ValueError(f"{label} has contradictory InChIKey columns: {dict(ik_fields)}.")

        if smi_fields:
            _, primary_smi = smi_fields[0]
            if Chem.MolFromSmiles(primary_smi) is None:
                raise ValueError(f"{label} has invalid SMILES: {primary_smi!r}.")
            fc = classify_mixture_fragments(primary_smi)
            if fc.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE") or not fc.parent_inchikey:
                row_id = extracted["ids"][0][1] if extracted["ids"] else f"decoy_{d_num}"
                quarantined_mixtures.append(
                    {
                        "row_number": d_num,
                        "id": row_id,
                        "smiles": primary_smi,
                        "kind": fc.kind,
                        "api_fragment_count": fc.api_fragment_count,
                    }
                )
                continue
            _, _, parent_ik, _ = standardize_single_api_parent(primary_smi)
            dec_ik = parent_ik.upper()
            for sec_col, sec_smi in smi_fields[1:]:
                if Chem.MolFromSmiles(sec_smi) is None:
                    raise ValueError(f"{label} has invalid secondary SMILES in {sec_col!r}: {sec_smi!r}.")
                _, _, sec_ik, _ = standardize_single_api_parent(sec_smi)
                if sec_ik.upper() != dec_ik:
                    raise ValueError(f"{label} has contradictory SMILES columns ({dec_ik} vs {sec_ik.upper()}).")
            if distinct_iks and next(iter(distinct_iks)) != dec_ik:
                raise ValueError(
                    f"{label} InChIKey {next(iter(distinct_iks))!r} disagrees with SMILES parent InChIKey {dec_ik!r}."
                )
        else:
            dec_ik = next(iter(distinct_iks))
            if not _INCHIKEY_RE.fullmatch(dec_ik):
                raise ValueError(f"{label} has malformed InChIKey {dec_ik!r}.")

        if dec_ik in manifest_parent_iks:
            overlapping_iks.append(dec_ik)
            if fail_on_decoy_overlap:
                raise ValueError(
                    f"Calibration decoy {dec_ik} overlaps with a swap manifest candidate parent_inchikey."
                )
            continue

        low_d = {str(k).strip().lower(): v for k, v in d_row.items()}
        raw_si = low_d.get("score_intended")
        if raw_si is None:
            raw_si = low_d.get("score")
        if raw_si is None or (isinstance(raw_si, str) and not raw_si.strip()):
            raise ValueError(
                f"{label} ({dec_ik}) is missing required `score_intended` (or `score`) value."
            )
        f_si = validate_finite_float(raw_si, field_name=f"{label} ({dec_ik}) decoy score")

        raw_sc = low_d.get("score_control")
        f_sc: float | None = None
        if raw_sc is not None and not (isinstance(raw_sc, str) and not raw_sc.strip()):
            f_sc = validate_finite_float(raw_sc, field_name=f"{label} ({dec_ik}) `score_control`")

        grouped_obs.setdefault(dec_ik, []).append((d_num, f_si, f_sc))

    for dec_ik in sorted(grouped_obs):
        obs = grouped_obs[dec_ik]
        si_vals = [si for _, si, _ in obs]
        min_si = min(obs, key=lambda item: (item[1], item[0]))
        max_si = max(obs, key=lambda item: (item[1], item[0]))
        if not math.isclose(max_si[1], min_si[1], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Conflicting duplicate calibration decoy score_intended for {dec_ik} "
                f"(row {min_si[0]}={min_si[1]!r} vs row {max_si[0]}={max_si[1]!r})."
            )
        ref_si = math.fsum(sorted(si_vals)) / len(si_vals)
        ctrl_obs = [(d_num, sc) for d_num, _, sc in obs if sc is not None]
        merged_sc: float | None = None
        if ctrl_obs:
            min_sc = min(ctrl_obs, key=lambda item: (item[1], item[0]))
            max_sc = max(ctrl_obs, key=lambda item: (item[1], item[0]))
            if not math.isclose(max_sc[1], min_sc[1], rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"Conflicting duplicate calibration decoy score_control for {dec_ik} "
                    f"(row {min_sc[0]}={min_sc[1]!r} vs row {max_sc[0]}={max_sc[1]!r})."
                )
            merged_sc = math.fsum(sorted(sc for _, sc in ctrl_obs)) / len(ctrl_obs)
        else:
            all_have_ctrl = False

        if dec_ik[:14] in manifest_conn_blocks:
            stereo_connectivity_iks.append(dec_ik)
        if len(obs) > 1:
            duplicate_decoy_iks.extend([dec_ik] * (len(obs) - 1))

        clean_raw_int.append(ref_si)
        if merged_sc is not None:
            clean_raw_ctrl.append(merged_sc)

    if quarantined_mixtures:
        warnings_out.append(
            f"Quarantined {len(quarantined_mixtures)} multi-component/stereoisomer mixture row(s) "
            "from calibration decoy deck."
        )
    if overlapping_iks:
        uniq_ov = sorted(set(overlapping_iks))
        warnings_out.append(
            f"Excluded {len(overlapping_iks)} calibration decoy row(s) overlapping swap manifest "
            f"parent_inchikey(s): {uniq_ov[:5]}."
        )
    if stereo_connectivity_iks:
        uniq_st = sorted(set(stereo_connectivity_iks))
        warnings_out.append(
            f"{len(stereo_connectivity_iks)} calibration decoy row(s) share 2D connectivity "
            f"(14-char InChIKey block) with swap manifest candidate(s) while differing in stereochemistry: "
            f"{uniq_st[:5]}."
        )
    if duplicate_decoy_iks:
        warnings_out.append(
            f"Deduplicated {len(duplicate_decoy_iks)} repeated parent_inchikey row(s) inside calibration decoy deck."
        )

    n_clean = len(clean_raw_int)
    if n_clean < 4:
        raise ValueError(
            f"Insufficient non-overlapping OOS calibration decoys ({n_clean} remaining after filtering; need >= 4)."
        )
    if n_clean < 50:
        warnings_out.append(
            f"OOS calibration decoy deck has n={n_clean} non-overlapping decoys "
            "(recommended n >= 50 for low-variance Emp_p90/Emp_p95 tail quantiles)."
        )

    arr_raw_int = np.asarray(clean_raw_int, dtype=float)
    arr_rank_int = sign * arr_raw_int
    arr_rank_ctrl = (
        eff_sign_ctrl * np.asarray(clean_raw_ctrl, dtype=float)
        if all_have_ctrl and len(clean_raw_ctrl) == n_clean
        else None
    )
    meta = {
        "n_input_decoys": len(raw_rows),
        "n_clean_decoys": n_clean,
        "n_quarantined_mixtures": len(quarantined_mixtures),
        "quarantined_mixtures": quarantined_mixtures,
        "n_overlapping_excluded": len(overlapping_iks),
        "overlapping_inchikeys": sorted(set(overlapping_iks)),
        "n_stereoisomer_connectivity_matches": len(stereo_connectivity_iks),
        "stereoisomer_connectivity_inchikeys": sorted(set(stereo_connectivity_iks)),
        "n_duplicates_excluded": len(duplicate_decoy_iks),
        "has_paired_control_scores": arr_rank_ctrl is not None,
    }
    return arr_raw_int, arr_rank_int, arr_rank_ctrl, meta, warnings_out


def _validate_evaluate_swap_params(
    *,
    higher_is_better: bool,
    higher_is_better_control: bool | None,
    fixed_thresholds: Sequence[float] | None,
    z_thresholds: Sequence[float],
    noise_floor_cutoff: float,
    affinity_intended_col: str | None,
    affinity_control_col: str | None,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> tuple[bool, bool, float, int, int, int, list[float] | None, list[float], str | None, str | None]:
    """Validate and normalize numeric, threshold, direction, and affinity parameters."""
    if not isinstance(higher_is_better, (bool, np.bool_)):
        raise ValueError(f"higher_is_better must be a boolean; got {higher_is_better!r}.")  # noqa: TRY004
    if higher_is_better_control is not None and not isinstance(higher_is_better_control, (bool, np.bool_)):
        raise ValueError(f"higher_is_better_control must be a boolean or None; got {higher_is_better_control!r}.")
    hib = bool(higher_is_better)
    hib_ctrl = hib if higher_is_better_control is None else bool(higher_is_better_control)
    nf_cut = validate_finite_float(
        noise_floor_cutoff,
        field_name="noise_floor_cutoff",
        min_value=0.0,
        max_value=1.0,
        inclusive_min=False,
        inclusive_max=True,
    )
    nb = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    np_ = _validate_int_param(n_perm, field_name="n_perm", min_value=1)
    sd = _validate_int_param(seed, field_name="seed", min_value=0)

    def _is_seq(val: Any) -> bool:
        return not (
            isinstance(val, (str, bytes, bytearray, memoryview, Mapping))
            or (isinstance(val, np.ndarray) and val.ndim == 0)
            or not isinstance(val, Iterable)
        )

    val_fixed: list[float] | None = None
    if fixed_thresholds is not None:
        if not _is_seq(fixed_thresholds):
            raise ValueError("fixed_thresholds must be a sequence of finite floats.")
        val_fixed = [validate_finite_float(t, field_name=f"fixed_thresholds[{i}]") for i, t in enumerate(fixed_thresholds)]
    if not _is_seq(z_thresholds):
        raise ValueError("z_thresholds must be a sequence of finite floats.")
    val_z = [validate_finite_float(z, field_name=f"z_thresholds[{i}]") for i, z in enumerate(z_thresholds)]

    if (affinity_intended_col is None) != (affinity_control_col is None):
        raise ValueError("Both `affinity_intended_col` and `affinity_control_col` must be provided together.")
    if affinity_intended_col is not None and (
        not isinstance(affinity_intended_col, str) or not isinstance(affinity_control_col, str)
    ):
        raise ValueError("Continuous affinity column names must be non-empty strings.")
    aff_int_key = affinity_intended_col.strip().lower() if affinity_intended_col is not None else None
    aff_ctrl_key = affinity_control_col.strip().lower() if affinity_control_col is not None else None
    if (aff_int_key is not None and not aff_int_key) or (aff_ctrl_key is not None and not aff_ctrl_key):
        raise ValueError("Continuous affinity column names must be non-empty strings.")
    if aff_int_key is not None and aff_int_key == aff_ctrl_key:
        raise ValueError("`affinity_intended_col` and `affinity_control_col` must refer to distinct columns.")
    return hib, hib_ctrl, nf_cut, nb, np_, sd, val_fixed, val_z, aff_int_key, aff_ctrl_key


def _index_manifest_candidates(cands: Sequence[Any]) -> dict[str, Any]:
    """Build unambiguous lookup indices over manifest candidates."""
    cand_by_ik: dict[str, int] = {}
    cand_by_id: dict[str, int] = {}
    cand_by_smi: dict[str, int] = {}
    ambiguous_iks: set[str] = set()
    ambiguous_ids: set[str] = set()
    ambiguous_smis: set[str] = set()
    cand_by_typed_id: dict[str, dict[str, int]] = {}
    ambiguous_typed_vals: dict[str, set[str]] = {}
    identifiers_by_idx: list[dict[str, str]] = []
    cand_labels: list[int] = []
    manifest_parent_iks: set[str] = set()
    for idx, cand in enumerate(cands):
        if not isinstance(cand, Mapping):
            raise ValueError(f"Manifest candidate {idx + 1} must be a mapping.")  # noqa: TRY004
        ik = str(cand.get("inchikey") or "").strip().upper()
        cid = str(cand.get("id") or "").strip()
        smi = str(cand.get("smiles") or "").strip()
        lbl_c = _parse_strict_binary_label(cand.get("label"))
        if lbl_c is None:
            raise ValueError(f"Manifest candidate {idx + 1} ({cid or ik}) has invalid binary label {cand.get('label')!r}.")
        cand_labels.append(lbl_c)
        if ik:
            if ik in cand_by_ik and cand_by_ik[ik] != idx:
                ambiguous_iks.add(ik)
            else:
                cand_by_ik[ik] = idx
            manifest_parent_iks.add(ik)
        if cid:
            if cid in cand_by_id and cand_by_id[cid] != idx:
                ambiguous_ids.add(cid)
            else:
                cand_by_id[cid] = idx
        if smi:
            if smi in cand_by_smi and cand_by_smi[smi] != idx:
                ambiguous_smis.add(smi)
            else:
                cand_by_smi[smi] = idx
            try:
                _, _, std_cand_ik, _ = standardize_single_api_parent(smi)
                manifest_parent_iks.add(std_cand_ik.upper())
            except ValueError:
                pass
        raw_idents = cand.get("identifiers")
        ids = _typed_identifiers(raw_idents.items() if isinstance(raw_idents, Mapping) else (), f"Manifest candidate {idx + 1}")
        identifiers_by_idx.append(ids)
        for k_low, v_str in ids.items():
            bucket = cand_by_typed_id.setdefault(k_low, {})
            if v_str in bucket and bucket[v_str] != idx:
                ambiguous_typed_vals.setdefault(k_low, set()).add(v_str)
            else:
                bucket[v_str] = idx
    for bad_ik in ambiguous_iks:
        cand_by_ik.pop(bad_ik, None)
    for bad_id in ambiguous_ids:
        cand_by_id.pop(bad_id, None)
    for bad_smi in ambiguous_smis:
        cand_by_smi.pop(bad_smi, None)
    for k_low, bad_vals in ambiguous_typed_vals.items():
        for bv in bad_vals:
            cand_by_typed_id.get(k_low, {}).pop(bv, None)
    return {
        "cands": cands,
        "cand_by_ik": cand_by_ik,
        "cand_by_id": cand_by_id,
        "cand_by_smi": cand_by_smi,
        "ambiguous_iks": ambiguous_iks,
        "ambiguous_ids": ambiguous_ids,
        "ambiguous_smis": ambiguous_smis,
        "cand_by_typed_id": cand_by_typed_id,
        "ambiguous_typed_vals": ambiguous_typed_vals,
        "custom_manifest_id_keys": set(cand_by_typed_id) | set(ambiguous_typed_vals),
        "identifiers_by_idx": identifiers_by_idx,
        "cand_labels": cand_labels,
        "manifest_parent_iks": manifest_parent_iks,
    }


def _match_swap_prediction_rows(
    predictions: Sequence[dict[str, Any]],
    midx: dict[str, Any],
    *,
    sign_int: float,
    sign_ctrl: float,
    aff_int_key: str | None,
    aff_ctrl_key: str | None,
    affinity_intended_col: str | None,
    affinity_control_col: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Enforce strict 1-to-1 bijection between prediction rows and manifest candidates."""
    cands = midx["cands"]
    cand_by_ik, cand_by_id, cand_by_smi = midx["cand_by_ik"], midx["cand_by_id"], midx["cand_by_smi"]
    amb_iks, amb_ids, amb_smis = midx["ambiguous_iks"], midx["ambiguous_ids"], midx["ambiguous_smis"]
    cand_by_typed, amb_typed = midx["cand_by_typed_id"], midx["ambiguous_typed_vals"]
    custom_keys, idents_by_idx, cand_labels = midx["custom_manifest_id_keys"], midx["identifiers_by_idx"], midx["cand_labels"]

    seen_indices: set[int] = set()
    matched_by_idx: dict[int, dict[str, Any]] = {}
    for row_num, row in enumerate(predictions, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Prediction row {row_num} must be a mapping (got {type(row).__name__}).")  # noqa: TRY004
        extracted = extract_swap_identifiers(row, row_label=f"Prediction row {row_num}")
        low_row = {str(k).strip().lower(): v for k, v in row.items()}
        s_i, s_c = low_row.get("score_intended"), low_row.get("score_control")
        s_i_blank = s_i is None or (isinstance(s_i, str) and not s_i.strip())
        s_c_blank = s_c is None or (isinstance(s_c, str) and not s_c.strip())
        fi = None if s_i_blank else validate_finite_float(s_i, field_name=f"Prediction row {row_num} score_intended")
        fc = None if s_c_blank else validate_finite_float(s_c, field_name=f"Prediction row {row_num} score_control")
        is_blank = s_i_blank or s_c_blank

        raw_aff_i: float | None = None
        raw_aff_c: float | None = None
        if aff_int_key is not None and aff_ctrl_key is not None:
            a_i, a_c = low_row.get(aff_int_key), low_row.get(aff_ctrl_key)
            a_i_blank = a_i is None or (isinstance(a_i, str) and not a_i.strip())
            a_c_blank = a_c is None or (isinstance(a_c, str) and not a_c.strip())
            if not a_i_blank:
                raw_aff_i = validate_finite_float(a_i, field_name=f"Prediction row {row_num} {affinity_intended_col!r}")
            if not a_c_blank:
                raw_aff_c = validate_finite_float(a_c, field_name=f"Prediction row {row_num} {affinity_control_col!r}")
            if not is_blank and (a_i_blank or a_c_blank):
                raise ValueError(
                    f"Prediction row {row_num} is missing required continuous affinity column(s) "
                    f"{affinity_intended_col!r} / {affinity_control_col!r}."
                )

        typed_ids = _typed_identifiers(extracted["ids"], f"Prediction row {row_num}")
        for ck in sorted(custom_keys):
            if ck not in typed_ids and ck not in _RESERVED_CUSTOM_ID_COLS and ck in low_row:
                raw_cv = low_row.get(ck)
                val_cv = "" if raw_cv is None else str(raw_cv).strip()
                if val_cv:
                    typed_ids[ck] = val_cv
        id_fields, ik_fields, smi_fields = list(typed_ids.items()), extracted["inchikeys"], extracted["smiles"]
        if len({v for _, v in ik_fields}) > 1:
            raise ValueError(f"Prediction row {row_num} has contradictory InChIKey values: {dict(ik_fields)}")
        parsed_smiles = [
            (ck, sv, *validate_single_compound_smiles(sv, row_label=f"Prediction row {row_num}", col_name=ck)[:2])
            for ck, sv in smi_fields
        ]
        distinct_smi_iks = {sik for _, _, _, sik in parsed_smiles}
        if len(distinct_smi_iks) > 1:
            raise ValueError(
                f"Prediction row {row_num} has contradictory SMILES columns resolving to different InChIKeys: "
                f"{sorted(distinct_smi_iks)}"
            )

        resolved_hits: dict[str, int] = {}
        ambiguous_hits: list[str] = []
        for col_k, rid_val in id_fields:
            col_low = col_k.strip().lower()
            if col_low in cand_by_typed or col_low in amb_typed:
                if rid_val in amb_typed.get(col_low, ()):
                    ambiguous_hits.append(f"{col_k}={rid_val!r}")
                elif rid_val in cand_by_typed.get(col_low, {}):
                    resolved_hits[col_k] = cand_by_typed[col_low][rid_val]
            elif rid_val in amb_ids:
                ambiguous_hits.append(f"{col_k}={rid_val!r}")
            elif rid_val in cand_by_id:
                resolved_hits[col_k] = cand_by_id[rid_val]
        for col_k, ik_val in ik_fields:
            if ik_val in amb_iks:
                ambiguous_hits.append(f"{col_k}={ik_val!r}")
            elif ik_val in cand_by_ik:
                resolved_hits[col_k] = cand_by_ik[ik_val]
        for col_k, _sv, smi_canon, smi_ik in parsed_smiles:
            if smi_ik and smi_ik in amb_iks:
                ambiguous_hits.append(f"{col_k}_inchikey={smi_ik!r}")
            elif smi_ik and smi_ik in cand_by_ik:
                resolved_hits[f"{col_k}_inchikey"] = cand_by_ik[smi_ik]
            elif smi_canon and smi_canon in amb_smis:
                ambiguous_hits.append(f"{col_k}={smi_canon!r}")
            elif smi_canon and smi_canon in cand_by_smi:
                resolved_hits[col_k] = cand_by_smi[smi_canon]

        if not resolved_hits:
            if ambiguous_hits:
                raise ValueError(f"Prediction row {row_num} matched ambiguous manifest identifier(s): {', '.join(ambiguous_hits)}.")
            continue
        distinct_indices = set(resolved_hits.values())
        if len(distinct_indices) > 1:
            conflict_desc = {k: cands[v].get("id") or cands[v].get("inchikey") for k, v in resolved_hits.items()}
            raise ValueError(f"Prediction row {row_num} has contradictory identifiers matching different manifest candidates: {conflict_desc}")

        cand_idx = next(iter(distinct_indices))
        cand = cands[cand_idx]
        cand_ik, cand_id = str(cand.get("inchikey") or "").strip().upper(), str(cand.get("id") or "").strip()
        cand_idents = idents_by_idx[cand_idx]
        for col_k, ik_val in ik_fields:
            if cand_ik and ik_val != cand_ik:
                raise ValueError(f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), which contradicts supplied {col_k}={ik_val!r}.")
        for col_k, _sv, _sc, smi_ik in parsed_smiles:
            if smi_ik and cand_ik and smi_ik != cand_ik:
                raise ValueError(f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), which contradicts supplied {col_k} InChIKey={smi_ik!r}.")
        for col_k, id_val in id_fields:
            col_low = col_k.strip().lower()
            expected_typed = str(cand_idents.get(col_low) or "").strip()
            if expected_typed and id_val != expected_typed:
                raise ValueError(
                    f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), "
                    f"which contradicts supplied {col_k}={id_val!r} (manifest expects {expected_typed!r})."
                )
            if col_low == "id" and not expected_typed and cand_id and not cand_id.startswith("row_") and id_val != cand_id:
                raise ValueError(f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), which contradicts supplied {col_k}={id_val!r}.")
        matched_id_cols = {k for k in resolved_hits if k in {ck for ck, _ in id_fields}}
        if id_fields and not matched_id_cols and cand_id and not cand_id.startswith("row_"):
            strict_id_cols = [(ck, iv) for ck, iv in id_fields if ck.strip().lower() not in ("name", "_name") and iv != cand_id]
            if strict_id_cols:
                bad_desc = ", ".join(f"{ck}={v!r}" for ck, v in strict_id_cols)
                raise ValueError(f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), which contradicts supplied identifier column(s): {bad_desc}.")
        if cand_idx in seen_indices:
            raise ValueError(
                f"Duplicate prediction row {row_num} targeting manifest candidate {cand_id!r} ({cand_ik}); "
                "prediction rows must be strictly 1-to-1 with manifest candidates."
            )
        seen_indices.add(cand_idx)
        if is_blank:
            continue
        assert fi is not None and fc is not None
        entry: dict[str, Any] = {
            "id": cand_id,
            "inchikey": cand_ik,
            "label": cand_labels[cand_idx],
            "group": cand.get("group"),
            "raw_score_intended": fi,
            "raw_score_control": fc,
            "rank_score_intended": sign_int * fi,
            "rank_score_control": sign_ctrl * fc,
        }
        if raw_aff_i is not None and raw_aff_c is not None:
            entry["raw_affinity_intended"] = raw_aff_i
            entry["raw_affinity_control"] = raw_aff_c
        matched_by_idx[cand_idx] = entry

    matched = [matched_by_idx[i] for i in range(len(cands)) if i in matched_by_idx]
    missing_ids = [
        str(c.get("id") or c.get("inchikey") or f"row_{i + 1}")
        for i, c in enumerate(cands)
        if i not in matched_by_idx
    ]
    return matched, missing_ids


def _compute_swap_group_and_did_metrics(
    matched: Sequence[dict[str, Any]],
    manifest: Mapping[str, Any],
    groups_all: list[str],
    has_groups: bool,
    *,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Compute per-group AUCs, close-analog DiD, and leave-one-cluster-out sensitivity."""
    group_breakdown: dict[str, Any] = {}
    if has_groups:
        for grp in sorted(set(groups_all)):
            g_rows = [m for m in matched if str(m.get("group")) == grp]
            gy = [m["label"] for m in g_rows]
            if len(set(gy)) < 2:
                continue
            gi = [m["rank_score_intended"] for m in g_rows]
            gc = [m["rank_score_control"] for m in g_rows]
            group_breakdown[grp] = {
                "n": len(g_rows),
                "intended_roc_auc": bootstrap_roc_auc_ci(gy, gi, n_boot=min(n_boot, 1000), seed=seed).model_dump(),
                "control_roc_auc": bootstrap_roc_auc_ci(gy, gc, n_boot=min(n_boot, 1000), seed=seed).model_dump(),
                "paired_delta_auc": paired_bootstrap_delta_auc(gy, gi, gc, n_boot=min(n_boot, 1000), seed=seed).model_dump(),
            }

    matched_by_ik = {m["inchikey"]: m for m in matched if m["inchikey"]}
    matched_id_counts: dict[str, int] = {}
    for m in matched:
        if m["id"]:
            matched_id_counts[m["id"]] = matched_id_counts.get(m["id"], 0) + 1
    matched_by_id = {m["id"]: m for m in matched if m["id"] and matched_id_counts.get(m["id"]) == 1}
    pair_evals: list[dict[str, Any]] = []
    for pair in manifest.get("close_analog_pairs") or []:
        ma = matched_by_ik.get(str(pair.get("active_inchikey") or "").upper()) or matched_by_id.get(str(pair.get("active_id") or ""))
        mi = matched_by_ik.get(str(pair.get("inactive_inchikey") or "").upper()) or matched_by_id.get(str(pair.get("inactive_id") or ""))
        if ma is None or mi is None:
            continue
        pair_item: dict[str, Any] = {
            "pair_id": pair.get("pair_id"),
            "cluster": str(pair.get("cluster") or ma.get("group") or "default"),
            "raw_ia": ma["raw_score_intended"],
            "ia": ma["rank_score_intended"],
            "ii": mi["rank_score_intended"],
            "ca": ma["rank_score_control"],
            "ci": mi["rank_score_control"],
        }
        if "raw_affinity_intended" in ma and "raw_affinity_intended" in mi:
            pair_item.update({
                "raw_aff_ia": ma["raw_affinity_intended"],
                "raw_aff_ii": mi["raw_affinity_intended"],
                "raw_aff_ca": ma["raw_affinity_control"],
                "raw_aff_ci": mi["raw_affinity_control"],
            })
        pair_evals.append(pair_item)

    did_summary: dict[str, Any] = {
        "n_pairs": len(pair_evals),
        "pooled": (
            evaluate_did_pairs(
                [p["ia"] for p in pair_evals],
                [p["ii"] for p in pair_evals],
                [p["ca"] for p in pair_evals],
                [p["ci"] for p in pair_evals],
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed,
            )
            if pair_evals
            else None
        ),
        "leave_one_cluster_out": {},
    }
    clusters = sorted({p["cluster"] for p in pair_evals})
    if len(clusters) >= 2:
        for cl in clusters:
            sub = [p for p in pair_evals if p["cluster"] != cl]
            if sub:
                did_summary["leave_one_cluster_out"][f"without_{cl}"] = evaluate_did_pairs(
                    [p["ia"] for p in sub],
                    [p["ii"] for p in sub],
                    [p["ca"] for p in sub],
                    [p["ci"] for p in sub],
                    n_perm=min(n_perm, 2000),
                    n_boot=min(n_boot, 1000),
                    seed=seed,
                )
    return group_breakdown, pair_evals, did_summary


def _build_swap_calibration_table(
    matched: Sequence[dict[str, Any]],
    y: np.ndarray,
    s_int: np.ndarray,
    s_ctrl: np.ndarray,
    pos_raw: np.ndarray,
    neg_raw: np.ndarray,
    *,
    manifest_parent_iks: set[str],
    higher_is_better: bool,
    sign_int: float,
    sign_ctrl: float,
    validated_fixed_thresholds: list[float] | None,
    validated_z_thresholds: list[float],
    calibration_decoys: Sequence[dict[str, Any]] | Path | str | None,
    fail_on_decoy_overlap: bool,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Build fixed, Gaussian Z, empirical quantile, and linear-Delta-Z calibration blocks."""
    pos_mask, neg_mask = y == 1, y == 0
    n_pos, n_neg = int(np.sum(pos_mask)), int(np.sum(neg_mask))
    pos_rank, neg_rank, neg_rank_ctrl = s_int[pos_mask], s_int[neg_mask], s_ctrl[neg_mask]
    warns: list[str] = []
    decoy_meta: dict[str, Any] | None = None
    if calibration_decoys is not None:
        ref_raw_int, ref_rank_int, oos_rank_ctrl, decoy_meta, decoy_warns = _ingest_oos_calibration_decoys(
            calibration_decoys,
            manifest_parent_iks=manifest_parent_iks,
            sign=sign_int,
            sign_ctrl=sign_ctrl,
            fail_on_decoy_overlap=fail_on_decoy_overlap,
        )
        cal_mode = "out_of_sample_decoy_deck"
        cal_note = (
            f"Out-of-sample calibration computed on n={decoy_meta['n_clean_decoys']} independent "
            "non-overlapping decoys (`Emp_p90`/`Emp_p95` non-parametric quantiles and Gaussian Z)."
        )
        warns.extend(decoy_warns)
        ref_rank_ctrl = oos_rank_ctrl if oos_rank_ctrl is not None else neg_rank_ctrl
        z_ctrl_source = "out_of_sample_decoy_deck" if oos_rank_ctrl is not None else "in_sample_panel_inactives"
    else:
        ref_raw_int, ref_rank_int, ref_rank_ctrl = neg_raw, neg_rank, neg_rank_ctrl
        cal_mode = "in_sample_panel_diagnostic"
        cal_note = (
            "In-sample descriptive diagnostic computed on this panel's own inactives; "
            "supply independent calibration decoys before making out-of-sample threshold claims."
        )
        z_ctrl_source = "in_sample_panel_inactives"

    n_ref = len(ref_rank_int)
    is_oos = cal_mode == "out_of_sample_decoy_deck"
    thresholds = (
        validated_fixed_thresholds
        if validated_fixed_thresholds is not None
        else ([0.50, 0.65, 0.80] if higher_is_better else [-7.0, -8.0, -9.0])
    )
    fixed_rows = []
    for thr in thresholds:
        tp = int(np.sum(pos_raw >= thr)) if higher_is_better else int(np.sum(pos_raw <= thr))
        fp = int(np.sum(neg_raw >= thr)) if higher_is_better else int(np.sum(neg_raw <= thr))
        fixed_rows.append({
            "threshold_type": "fixed",
            "rule": f"score >= {thr:.2f}" if higher_is_better else f"score <= {thr:.2f}",
            "raw_cutoff": float(thr),
            "tp_surviving": tp,
            "n_pos": n_pos,
            "tpr": clopper_pearson_ci(tp, n_pos).model_dump(),
            "fp_passing": fp,
            "n_neg": n_neg,
            "fpr": clopper_pearson_ci(fp, n_neg).model_dump(),
        })

    ref_mean = float(np.mean(ref_rank_int))
    ref_sd = float(np.std(ref_rank_int, ddof=1)) if n_ref > 1 else 0.0
    z_thr_type = "oos_decoy_calibrated_z" if is_oos else "inactive_calibrated_z"
    z_rows = []
    for z_thr in validated_z_thresholds:
        if ref_sd > 1e-12:
            rank_cut = ref_mean + float(z_thr) * ref_sd
            raw_cut: float | None = round(sign_int * rank_cut, 4)
            tp_z: int | None = int(np.sum(pos_rank >= rank_cut))
            fp_z: int | None = int(np.sum(ref_rank_int >= rank_cut))
            fp_panel_z: int | None = int(np.sum(neg_rank >= rank_cut))
            tpr_z: dict[str, Any] | None = clopper_pearson_ci(tp_z, n_pos).model_dump()
            fpr_z: dict[str, Any] | None = clopper_pearson_ci(fp_z, n_ref).model_dump()
            panel_fpr_z: dict[str, Any] | None = clopper_pearson_ci(fp_panel_z, n_neg).model_dump()
        else:
            raw_cut = tp_z = fp_z = fp_panel_z = tpr_z = fpr_z = panel_fpr_z = None
        z_entry: dict[str, Any] = {
            "threshold_type": z_thr_type,
            "rule": f"Z >= {z_thr:.1f}",
            "z_cutoff": float(z_thr),
            "implied_raw_cutoff": raw_cut,
            "tp_surviving": tp_z,
            "n_pos": n_pos,
            "tpr": tpr_z,
            "fp_passing": fp_z,
            "n_neg": n_ref,
            "fpr": fpr_z,
        }
        if is_oos:
            z_entry.update({"panel_fp_passing": fp_panel_z, "panel_n_neg": n_neg, "panel_fpr": panel_fpr_z})
        z_rows.append(z_entry)

    emp_thr_type = "oos_empirical_quantile" if is_oos else "in_sample_empirical_quantile"
    rng_emp = np.random.default_rng(seed + 17)
    emp_draws = rng_emp.integers(0, n_ref, size=(min(max(200, n_boot), 1000), n_ref))
    emp_rows: list[dict[str, Any]] = []
    emp_by_label: dict[str, dict[str, Any]] = {}
    cmp_op = ">=" if higher_is_better else "<="
    for q_label, q_val in (("Emp_p90", 0.90), ("Emp_p95", 0.95)):
        q_rank = float(np.quantile(ref_rank_int, q_val))
        raw_q_cut = round(sign_int * q_rank, 4)
        boot_qs_raw = sign_int * np.quantile(ref_rank_int[emp_draws], q_val, axis=1)
        ci_vals = sorted([round(float(np.quantile(boot_qs_raw, 0.025)), 4), round(float(np.quantile(boot_qs_raw, 0.975)), 4)])
        tp_q, fp_ref_q, fp_panel_q = int(np.sum(pos_rank >= q_rank)), int(np.sum(ref_rank_int >= q_rank)), int(np.sum(neg_rank >= q_rank))
        emp_entry: dict[str, Any] = {
            "threshold_type": emp_thr_type,
            "quantile_label": q_label,
            "quantile": q_val,
            "rule": f"{q_label} (score {cmp_op} {raw_q_cut:.4f})",
            "implied_raw_cutoff": raw_q_cut,
            "cutoff_ci_95": ci_vals,
            "tp_surviving": tp_q,
            "n_pos": n_pos,
            "tpr": clopper_pearson_ci(tp_q, n_pos).model_dump(),
            "fp_passing": fp_ref_q,
            "n_neg": n_ref,
            "fpr": clopper_pearson_ci(fp_ref_q, n_ref).model_dump(),
        }
        if is_oos:
            emp_entry.update({"panel_fp_passing": fp_panel_q, "panel_n_neg": n_neg, "panel_fpr": clopper_pearson_ci(fp_panel_q, n_neg).model_dump()})
        emp_rows.append(emp_entry)
        emp_by_label[q_label.lower()] = emp_entry

    ctrl_ref_mean = float(np.mean(ref_rank_ctrl)) if len(ref_rank_ctrl) > 0 else 0.0
    ctrl_ref_sd = float(np.std(ref_rank_ctrl, ddof=1)) if len(ref_rank_ctrl) > 1 else 0.0
    if ref_sd > 1e-12 and ctrl_ref_sd > 1e-12:
        z_int_vec = (s_int - ref_mean) / ref_sd
        z_ctrl_vec = (s_ctrl - ctrl_ref_mean) / ctrl_ref_sd
        lin_dz_vec = z_int_vec - z_ctrl_vec
        pos_dz, neg_dz = lin_dz_vec[pos_mask], lin_dz_vec[neg_mask]
        linear_delta_z_block: dict[str, Any] = {
            "evaluable": True,
            "scale": "linear",
            "z_intended_calibration_source": cal_mode,
            "z_control_calibration_source": z_ctrl_source,
            "active_mean_z_intended": round(float(np.mean(z_int_vec[pos_mask])), 4),
            "active_median_z_intended": round(float(np.median(z_int_vec[pos_mask])), 4),
            "active_mean_z_control": round(float(np.mean(z_ctrl_vec[pos_mask])), 4),
            "active_median_z_control": round(float(np.median(z_ctrl_vec[pos_mask])), 4),
            "active_mean_linear_delta_z": round(float(np.mean(pos_dz)), 4),
            "active_median_linear_delta_z": round(float(np.median(pos_dz)), 4),
            "inactive_mean_linear_delta_z": round(float(np.mean(neg_dz)), 4),
            "inactive_median_linear_delta_z": round(float(np.median(neg_dz)), 4),
            "active_positive_delta_z_rate": clopper_pearson_ci(int(np.sum(pos_dz > 0.0)), n_pos).model_dump(),
            "linear_delta_z_roc_auc": bootstrap_roc_auc_ci(y, lin_dz_vec, n_boot=n_boot, seed=seed).model_dump(),
            "logit_delta_z_warning": _LOGIT_DELTA_Z_WARNING,
            "per_compound": [
                {"id": m["id"], "inchikey": m["inchikey"], "label": m["label"], "z_intended": round(float(zi), 4), "z_control": round(float(zc), 4), "linear_delta_z": round(float(dz), 4)}
                for m, zi, zc, dz in zip(matched, z_int_vec, z_ctrl_vec, lin_dz_vec, strict=True)
            ],
        }
    else:
        linear_delta_z_block = {
            "evaluable": False,
            "scale": "linear",
            "z_intended_calibration_source": cal_mode,
            "z_control_calibration_source": z_ctrl_source,
            "logit_delta_z_warning": _LOGIT_DELTA_Z_WARNING,
            "per_compound": [],
        }

    cal_table: dict[str, Any] = {
        "calibration_mode": cal_mode,
        "calibration_note": cal_note,
        "inactive_mean_raw": round(float(np.mean(neg_raw)), 4),
        "inactive_sd_raw": round(float(np.std(neg_raw, ddof=1)) if n_neg > 1 else 0.0, 4),
        "reference_mean_raw": round(float(np.mean(ref_raw_int)), 4),
        "reference_sd_raw": round(float(np.std(ref_raw_int, ddof=1)) if n_ref > 1 else 0.0, 4),
        "positive_max_best_raw": round(float(np.max(pos_raw) if higher_is_better else np.min(pos_raw)), 4),
        "fixed_thresholds": fixed_rows,
        "z_calibrated_thresholds": z_rows,
        "empirical_quantile_thresholds": emp_rows,
        "emp_p90": emp_by_label["emp_p90"],
        "emp_p95": emp_by_label["emp_p95"],
        "linear_delta_z": linear_delta_z_block,
    }
    if decoy_meta is not None:
        cal_table["oos_decoy_deck"] = decoy_meta
    return cal_table, linear_delta_z_block, warns


def _compute_noise_floor_and_sar_diagnostics(
    matched: Sequence[dict[str, Any]],
    y: np.ndarray,
    raw_int: np.ndarray,
    raw_ctrl: np.ndarray,
    s_ctrl: np.ndarray,
    pair_evals: Sequence[dict[str, Any]],
    did_summary: dict[str, Any],
    *,
    intended_uid_label: str,
    control_uid_label: str,
    ctrl_auc_est: float,
    same_direction: bool,
    higher_is_better: bool,
    noise_floor_cutoff: float,
    aff_int_key: str | None,
    aff_ctrl_key: str | None,
    affinity_intended_col: str | None,
    affinity_control_col: str | None,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, list[str]]:
    """Evaluate noise-floor rank inflation, probability saturation, and optional affinity DiD."""
    pos_mask, neg_mask = y == 1, y == 0
    n_pos, n_neg = int(np.sum(pos_mask)), int(np.sum(neg_mask))
    pos_raw, pos_raw_ctrl = raw_int[pos_mask], raw_ctrl[pos_mask]
    all_raw = np.concatenate([raw_int, raw_ctrl])
    is_prob_bounded = bool(
        same_direction and higher_is_better and float(np.min(all_raw)) >= -1e-9 and float(np.max(all_raw)) <= 1.0 + 1e-9
    )
    warns: list[str] = [_LOGIT_DELTA_Z_WARNING] if is_prob_bounded else []
    unrounded_ctrl_max = float(np.max(raw_ctrl)) if len(raw_ctrl) > 0 else None
    unrounded_ctrl_auc = float(roc_auc_score(y, s_ctrl)) if (n_pos > 0 and n_neg > 0) else None
    int_med_pos_raw = round(float(np.median(pos_raw)), 4) if (is_prob_bounded and n_pos > 0) else None
    ctrl_med_pos_raw = round(float(np.median(pos_raw_ctrl)), 4) if (is_prob_bounded and n_pos > 0) else None
    ctrl_max_raw = round(unrounded_ctrl_max, 4) if (is_prob_bounded and unrounded_ctrl_max is not None) else None

    prob_fold_margin: float | None = None
    prob_fold_margin_unbounded = False
    prob_fold_margin_vs_max: float | None = None
    if is_prob_bounded and n_pos > 0:
        raw_med_i, raw_med_c = float(np.median(pos_raw)), float(np.median(pos_raw_ctrl))
        if raw_med_c > 1e-9:
            prob_fold_margin = round(raw_med_i / raw_med_c, 4)
        elif raw_med_i > 0.0:
            prob_fold_margin_unbounded = True
        if unrounded_ctrl_max is not None and unrounded_ctrl_max > 1e-9:
            prob_fold_margin_vs_max = round(raw_med_i / unrounded_ctrl_max, 4)

    nf_triggered = bool(
        is_prob_bounded
        and unrounded_ctrl_max is not None
        and unrounded_ctrl_max <= noise_floor_cutoff
        and unrounded_ctrl_auc is not None
        and unrounded_ctrl_auc >= 0.65
    )
    nf_warning: str | None = None
    if nf_triggered:
        margin_txt = (
            f"{prob_fold_margin:.2f}x"
            if prob_fold_margin is not None
            else ("unbounded (control median = 0.0)" if prob_fold_margin_unbounded else "n/a")
        )
        nf_warning = (
            f"Scale-invariance noise-floor warning: control target ({control_uid_label}) achieved "
            f"rank ROC-AUC={ctrl_auc_est:.4f} while every control probability remained trapped in the "
            f"noise floor (control_max_raw={unrounded_ctrl_max:.4f} <= {noise_floor_cutoff:.2f}; "
            f"intended_median_pos_raw={int_med_pos_raw:.4f}, control_median_pos_raw={ctrl_med_pos_raw:.4f}, "
            f"probability_fold_margin={margin_txt}). Rank-only control AUC understates absolute selectivity."
        )
        warns.append(nf_warning)

    noise_floor_diagnostics: dict[str, Any] = {
        "applicable": is_prob_bounded,
        "status": (
            "NOISE_FLOOR_RANK_INFLATION_DETECTED"
            if nf_triggered
            else ("WITHIN_NORMAL_PROBABILITY_SCALE" if is_prob_bounded else "NOT_APPLICABLE_NON_PROBABILITY_SCORE")
        ),
        "triggered": nf_triggered,
        "noise_floor_cutoff": noise_floor_cutoff if is_prob_bounded else None,
        "min_control_roc_auc_trigger": 0.65 if is_prob_bounded else None,
        "control_roc_auc": ctrl_auc_est if is_prob_bounded else None,
        "intended_median_pos_raw": int_med_pos_raw,
        "control_median_pos_raw": ctrl_med_pos_raw,
        "control_max_raw": ctrl_max_raw,
        "probability_fold_margin": prob_fold_margin,
        "probability_fold_margin_unbounded": prob_fold_margin_unbounded,
        "probability_fold_margin_vs_control_max": prob_fold_margin_vs_max,
        "warning": nf_warning,
    }

    sar_diag = assess_sar_probability_saturation(
        pos_raw,
        close_pair_active_scores=[float(p["raw_ia"]) for p in pair_evals],
        all_raw_scores=all_raw,
        higher_is_better=higher_is_better and same_direction,
    )
    if sar_diag.get("saturated"):
        warns.append(str(sar_diag["note"]))

    cont_aff: dict[str, Any] | None = None
    if aff_int_key is not None and aff_ctrl_key is not None:
        raw_aff_int_arr = [float(m["raw_affinity_intended"]) for m in matched]
        raw_aff_ctrl_arr = [float(m["raw_affinity_control"]) for m in matched]
        neg_aff_int = np.asarray(orient_scores_higher_is_better(raw_aff_int_arr, "lower_is_better"), dtype=float)
        neg_aff_ctrl = np.asarray(orient_scores_higher_is_better(raw_aff_ctrl_arr, "lower_is_better"), dtype=float)
        aff_did_pooled = (
            evaluate_did_pairs(
                orient_scores_higher_is_better([float(p["raw_aff_ia"]) for p in pair_evals], "lower_is_better"),  # type: ignore[arg-type]
                orient_scores_higher_is_better([float(p["raw_aff_ii"]) for p in pair_evals], "lower_is_better"),  # type: ignore[arg-type]
                orient_scores_higher_is_better([float(p["raw_aff_ca"]) for p in pair_evals], "lower_is_better"),  # type: ignore[arg-type]
                orient_scores_higher_is_better([float(p["raw_aff_ci"]) for p in pair_evals], "lower_is_better"),  # type: ignore[arg-type]
                n_perm=n_perm,
                n_boot=n_boot,
                seed=seed,
            )
            if pair_evals
            else None
        )
        cont_aff = {
            "affinity_intended_col": affinity_intended_col,
            "affinity_control_col": affinity_control_col,
            "raw_score_direction": "lower_is_better",
            "ranking_transform": "-affinity_pred_value",
            "saturation_triggered": bool(sar_diag.get("saturated")),
            "recommended_did_regime": "neg_affinity_did" if sar_diag.get("saturated") else "probability_did",
            "intended_median_pos_raw_affinity": round(float(np.median(np.asarray(raw_aff_int_arr, dtype=float)[pos_mask])), 4),
            "control_median_pos_raw_affinity": round(float(np.median(np.asarray(raw_aff_ctrl_arr, dtype=float)[pos_mask])), 4),
            "intended_roc_auc": bootstrap_roc_auc_ci(y, neg_aff_int, n_boot=n_boot, seed=seed).model_dump(),
            "control_roc_auc": bootstrap_roc_auc_ci(y, neg_aff_ctrl, n_boot=n_boot, seed=seed).model_dump(),
            "paired_delta_auc": paired_bootstrap_delta_auc(
                y, neg_aff_int, neg_aff_ctrl, score_a_name=intended_uid_label, score_b_name=control_uid_label, n_boot=n_boot, seed=seed
            ).model_dump(),
            "probability_did": did_summary["pooled"],
            "neg_affinity_did": aff_did_pooled,
        }
    return noise_floor_diagnostics, sar_diag, cont_aff, warns


def evaluate_paired_swap(
    manifest_or_path: dict[str, Any] | Path | str,
    predictions: Sequence[dict[str, Any]],
    *,
    higher_is_better: bool = True,
    higher_is_better_control: bool | None = None,
    fixed_thresholds: Sequence[float] | None = None,
    z_thresholds: Sequence[float] = (1.5, 2.0),
    calibration_decoys: Sequence[dict[str, Any]] | Path | str | None = None,
    fail_on_decoy_overlap: bool = False,
    noise_floor_cutoff: float = 0.25,
    affinity_intended_col: str | None = None,
    affinity_control_col: str | None = None,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
    require_approved_manifest: bool = True,
    require_complete_predictions: bool = True,
    allow_exploratory: bool = False,
) -> dict[str, Any]:
    """Score paired `(score_intended, score_control)` predictions from ANY 3D model against a swap manifest.

    Enforces strict 1-to-1 bijection between prediction rows and manifest candidates:
    - Rejects contradictory multi-key rows (`id` matching candidate A while `inchikey`/`smiles` matches candidate B).
    - Rejects duplicate prediction rows targeting the same manifest candidate (never file-order dependent).
    - Blocks scoring `ON_HOLD_FAILED_PREFLIGHT` manifests or partial prediction subsets unless `allow_exploratory=True`.
    """
    hib, hib_ctrl, nf_cut, n_boot, n_perm, seed, val_fixed, val_z, aff_int_key, aff_ctrl_key = (
        _validate_evaluate_swap_params(
            higher_is_better=higher_is_better,
            higher_is_better_control=higher_is_better_control,
            fixed_thresholds=fixed_thresholds,
            z_thresholds=z_thresholds,
            noise_floor_cutoff=noise_floor_cutoff,
            affinity_intended_col=affinity_intended_col,
            affinity_control_col=affinity_control_col,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
    )
    if isinstance(manifest_or_path, (str, Path)):
        try:
            loaded_manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Unreadable or corrupt swap manifest JSON at {manifest_or_path}: {exc}") from exc
        if not isinstance(loaded_manifest, Mapping):
            raise ValueError("Swap manifest JSON must be a JSON object.")  # noqa: TRY004
        manifest = dict(loaded_manifest)
    else:
        if not isinstance(manifest_or_path, Mapping):
            raise ValueError("Swap manifest must be a mapping or path to a JSON object.")  # noqa: TRY004
        manifest = dict(manifest_or_path)

    if not verify_manifest_signature(manifest):
        raise ValueError("Swap manifest SHA-256 integrity check failed (manifest was tampered with after creation).")
    manifest_status = str(manifest.get("status") or "")
    hold_reasons = list(manifest.get("hold_reasons") or [])
    if not allow_exploratory and require_approved_manifest and manifest_status != "APPROVED_FOR_FOLDING":
        raise ValueError(
            f"Swap manifest status is {manifest_status!r} (pass allow_exploratory=True / --allow-exploratory "
            f"to score a held manifest); hold reasons: {hold_reasons}"
        )

    cands = list(manifest.get("candidates") or [])
    midx = _index_manifest_candidates(cands)
    sign_int, sign_ctrl = (1.0 if hib else -1.0), (1.0 if hib_ctrl else -1.0)
    matched, missing_ids = _match_swap_prediction_rows(
        predictions,
        midx,
        sign_int=sign_int,
        sign_ctrl=sign_ctrl,
        aff_int_key=aff_int_key,
        aff_ctrl_key=aff_ctrl_key,
        affinity_intended_col=affinity_intended_col,
        affinity_control_col=affinity_control_col,
    )
    if not allow_exploratory and require_complete_predictions and missing_ids:
        raise ValueError(
            f"Incomplete predictions: matched {len(matched)}/{len(cands)} manifest candidates "
            f"({len(missing_ids)} missing: {missing_ids[:5]}). Pass allow_exploratory=True / --allow-exploratory "
            "for partial exploratory scoring."
        )
    if len(matched) < 4:
        raise ValueError(f"Too few matched predictions ({len(matched)}); missing {len(missing_ids)} manifest candidate(s).")
    n_pos_m = sum(1 for m in matched if m["label"] == 1)
    n_neg_m = len(matched) - n_pos_m
    if n_pos_m == 0 or n_neg_m == 0:
        raise ValueError(f"Matched predictions require both positive (1) and negative (0) classes (got n_pos={n_pos_m}, n_neg={n_neg_m}).")

    dir_int = "higher_is_better" if hib else "lower_is_better"
    dir_ctrl = "higher_is_better" if hib_ctrl else "lower_is_better"
    same_direction = hib == hib_ctrl
    y = np.asarray([m["label"] for m in matched], dtype=int)
    raw_int = np.asarray([m["raw_score_intended"] for m in matched], dtype=float)
    raw_ctrl = np.asarray([m["raw_score_control"] for m in matched], dtype=float)
    s_int = np.asarray(orient_scores_higher_is_better([float(v) for v in raw_int], dir_int), dtype=float)
    s_ctrl = np.asarray(orient_scores_higher_is_better([float(v) for v in raw_ctrl], dir_ctrl), dtype=float)
    groups_all = [str(m["group"]) for m in matched if m.get("group")]
    has_groups = len(groups_all) == len(matched) and len(set(groups_all)) >= 2

    intended_uid_label = str((manifest.get("intended_target") or {}).get("uniprot_id") or "intended")
    control_uid_label = str((manifest.get("control_target") or {}).get("uniprot_id") or "control")
    int_auc = bootstrap_roc_auc_ci(y, s_int, n_boot=n_boot, seed=seed)
    ctrl_auc = bootstrap_roc_auc_ci(y, s_ctrl, n_boot=n_boot, seed=seed)
    paired_delta = paired_bootstrap_delta_auc(
        y, s_int, s_ctrl, score_a_name=intended_uid_label, score_b_name=control_uid_label, n_boot=n_boot, seed=seed
    )
    perm_p = _paired_swap_permutation_p(y, s_int, s_ctrl, groups=groups_all if has_groups else None, n_perm=n_perm, seed=seed)
    group_breakdown, pair_evals, did_summary = _compute_swap_group_and_did_metrics(
        matched, manifest, groups_all, has_groups, n_boot=n_boot, n_perm=n_perm, seed=seed
    )
    cal_table, linear_dz, cal_warns = _build_swap_calibration_table(
        matched,
        y,
        s_int,
        s_ctrl,
        raw_int[y == 1],
        raw_int[y == 0],
        manifest_parent_iks=midx["manifest_parent_iks"],
        higher_is_better=hib,
        sign_int=sign_int,
        sign_ctrl=sign_ctrl,
        validated_fixed_thresholds=val_fixed,
        validated_z_thresholds=val_z,
        calibration_decoys=calibration_decoys,
        fail_on_decoy_overlap=fail_on_decoy_overlap,
        n_boot=n_boot,
        seed=seed,
    )
    nf_diag, sar_diag, cont_aff, diag_warns = _compute_noise_floor_and_sar_diagnostics(
        matched,
        y,
        raw_int,
        raw_ctrl,
        s_ctrl,
        pair_evals,
        did_summary,
        intended_uid_label=intended_uid_label,
        control_uid_label=control_uid_label,
        ctrl_auc_est=ctrl_auc.estimate,
        same_direction=same_direction,
        higher_is_better=hib,
        noise_floor_cutoff=nf_cut,
        aff_int_key=aff_int_key,
        aff_ctrl_key=aff_ctrl_key,
        affinity_intended_col=affinity_intended_col,
        affinity_control_col=affinity_control_col,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    manifest_counts = manifest.get("counts") or {}
    return {
        "schema_version": "litmus_swap_score_v1",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_status": manifest_status,
        "exploratory_only": bool(manifest_status != "APPROVED_FOR_FOLDING" or len(missing_ids) > 0),
        "hold_reasons": hold_reasons,
        "manifest_warnings": list(manifest.get("warnings") or []),
        "evaluation_warnings": [*cal_warns, *diag_warns],
        "control_provenance": {
            "n_control_confirmed_inactive": manifest_counts.get("n_control_confirmed_inactive"),
            "n_control_untested": manifest_counts.get("n_control_untested"),
        },
        "manifest_sha256": manifest.get("manifest_sha256"),
        "intended_uniprot": (manifest.get("intended_target") or {}).get("uniprot_id"),
        "control_uniprot": (manifest.get("control_target") or {}).get("uniprot_id"),
        "score_direction": dir_int if same_direction else "mixed",
        "score_direction_intended": dir_int,
        "score_direction_control": dir_ctrl,
        "counts": {
            "n_manifest": len(cands),
            "n_matched": len(matched),
            "n_missing": len(missing_ids),
            "n_pos": n_pos_m,
            "n_neg": n_neg_m,
            "missing_ids": missing_ids[:20],
        },
        "intended_roc_auc": int_auc.model_dump(),
        "control_roc_auc": ctrl_auc.model_dump(),
        "paired_delta_auc": paired_delta.model_dump(),
        "paired_permutation_p_value": perm_p,
        "group_breakdown": group_breakdown,
        "close_analog_did": did_summary,
        "paralog_selectivity_delta_z": linear_dz,
        "noise_floor_diagnostics": nf_diag,
        "sar_regime_advisory": sar_diag["advisory"],
        "sar_regime_diagnostics": sar_diag,
        "continuous_affinity_comparison": cont_aff,
        "calibration_table": cal_table,
    }
