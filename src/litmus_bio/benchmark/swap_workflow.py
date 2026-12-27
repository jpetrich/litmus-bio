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
import json
import math
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from litmus_bio.audit.provenance import (
    fetch_pdb_cocrystals_for_uniprot,
    triage_compound_batch,
)
from litmus_bio.benchmark.baselines import check_benchmark_shortcuts
from litmus_bio.benchmark.runner import compute_target_hash
from litmus_bio.benchmark.stats import (
    bootstrap_roc_auc_ci,
    clopper_pearson_ci,
    evaluate_did_pairs,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import classify_mixture_fragments, evaluate_chemical_hygiene
from litmus_bio.chem.identity import compute_morgan_tanimoto
from litmus_bio.chem.io import (
    SWAP_ID_ALIASES,
    SWAP_SMILES_ALIASES,
    extract_swap_identifiers,
    select_first_alias_value,
)
from litmus_bio.chem.reactivity import profile_chemical_reactivity
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    UNIPROT_BASE,
    USER_AGENT,
    http_get_json_resilient,
    resolve_target_specs_path,
)

_ACTIVE_CONTROL_VERDICTS = {
    "CONFIRMED_ACTIVE",
    "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED",
    "STRUCTURAL_DIRECT_CONTACT_ONLY",
}


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest over a swap manifest (excluding `manifest_sha256` itself)."""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest_signature(manifest: dict[str, Any]) -> bool:
    expected = manifest.get("manifest_sha256")
    if not expected:
        return True
    return str(expected) == compute_manifest_sha256(manifest)


def _normalize_cofactor_codes(cofactors: Sequence[Any] | None) -> list[str]:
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
    uid = uniprot_id.strip().upper()
    requested_cofactors = _normalize_cofactor_codes(cofactors)

    specs_path = resolve_target_specs_path()
    if specs_path is not None and specs_path.is_file():
        try:
            specs = json.loads(specs_path.read_text(encoding="utf-8"))
            # Prefer a bundled spec matching both uniprot_id and cofactors (or holo spec if cofactors omitted)
            candidates: list[tuple[str, dict[str, Any]]] = [
                (slug, spec)
                for slug, spec in specs.items()
                if str(spec.get("uniprot_id") or "").upper() == uid
            ]
            if candidates:
                chosen_slug, chosen = candidates[0]
                for slug, spec in candidates:
                    spec_cofs = _normalize_cofactor_codes(spec.get("cofactors"))
                    if requested_cofactors and spec_cofs == requested_cofactors:
                        chosen_slug, chosen = slug, spec
                        break
                    if not requested_cofactors and "holo" in slug:
                        chosen_slug, chosen = slug, spec
                        break
                eff_cofs = (
                    requested_cofactors
                    if cofactors is not None
                    else _normalize_cofactor_codes(chosen.get("cofactors"))
                )
                seq = str(chosen["sequence"])
                thash = compute_target_hash(target_slug=chosen_slug, sequence=seq, cofactors=eff_cofs)
                return {
                    "uniprot_id": uid,
                    "target_slug": chosen_slug,
                    "target_name": chosen.get("target_name") or chosen.get("gene") or uid,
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
    if isinstance(cached, dict) and cached.get("sequence"):
        seq = str(cached["sequence"])
        slug = f"{uid.lower()}-uniprot"
        thash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=requested_cofactors)
        return {
            "uniprot_id": uid,
            "target_slug": slug,
            "target_name": cached.get("target_name") or uid,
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
        seq = str((res.data.get("sequence") or {}).get("value") or "").strip()
        if not seq:
            return None, f"uniprot_missing_sequence:{uid}"
        desc = res.data.get("proteinDescription") or {}
        rec_name = ((desc.get("recommendedName") or {}).get("fullName") or {}).get("value")
        tname = str(rec_name or uid)
        local_cache.set_json("uniprot_swap_target_v1", ckey, {"sequence": seq, "target_name": tname})
        slug = f"{uid.lower()}-uniprot"
        thash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=requested_cofactors)
        return {
            "uniprot_id": uid,
            "target_slug": slug,
            "target_name": tname,
            "sequence_length": len(seq),
            "cofactors": requested_cofactors,
            "target_hash": thash,
            "source": "uniprot_rest_live",
        }, None
    finally:
        if own_client:
            sess.close()


def _max_pre_cutoff_pdb_tanimoto(
    smiles: str,
    pdb_ligs: list[dict[str, Any]],
    cutoff_date: str,
) -> tuple[float, str | None]:
    max_t = 0.0
    max_pdb: str | None = None
    for lig in pdb_ligs:
        rel_date = str(lig.get("release_date") or "")
        if rel_date and rel_date >= cutoff_date:
            continue
        lsmi = str(lig.get("smiles") or "").strip()
        if not lsmi:
            continue
        t = compute_morgan_tanimoto(smiles, lsmi)
        if t > max_t:
            max_t = t
            max_pdb = str(lig.get("pdb_id") or "")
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

        intended_spec, int_err = resolve_target_for_swap(
            int_uid, cofactors=intended_cofactors, client=sess, cache=local_cache
        )
        control_spec, ctrl_err = resolve_target_for_swap(
            ctrl_uid, cofactors=control_cofactors, client=sess, cache=local_cache
        )
        if int_err or intended_spec is None:
            hold_reasons.append(f"Failed to resolve intended target {int_uid}: {int_err}")
        if ctrl_err or control_spec is None:
            hold_reasons.append(f"Failed to resolve control target {ctrl_uid}: {ctrl_err}")

        # 1. Chemical hygiene, parent standardization, parent-vs-salt label conflict, and reactivity
        cleaned: list[dict[str, Any]] = []
        seen_parent_labels: dict[str, set[int]] = {}
        seen_parent_ik: set[str] = set()
        hygiene_failures: list[dict[str, Any]] = []
        duplicate_parents: list[str] = []
        structure_conflicts: list[str] = []
        seen_typed_ids: dict[str, dict[str, str]] = {}
        duplicate_typed_ids: list[str] = []
        identifier_conflicts: list[str] = []

        for idx, raw in enumerate(candidates):
            primary_id_hint = raw.get("_primary_id_col")
            clean_raw = {k: v for k, v in raw.items() if k != "_primary_id_col"}
            extracted = extract_swap_identifiers(clean_raw, row_label=f"Candidate row {idx + 1}")
            try:
                ident_map = _typed_identifiers(extracted["ids"], f"Candidate row {idx + 1}")
            except ValueError as exc:
                identifier_conflicts.append(str(exc))
                continue
            _, smi = select_first_alias_value(clean_raw, SWAP_SMILES_ALIASES)
            if isinstance(primary_id_hint, str) and primary_id_hint:
                _, cid_label = select_first_alias_value(
                    clean_raw, SWAP_ID_ALIASES, explicit_key=primary_id_hint
                )
            else:
                _, cid_label = select_first_alias_value(clean_raw, SWAP_ID_ALIASES)
            if not cid_label:
                cid_label = f"row_{idx + 1}"
            low_raw = {str(k).strip().lower(): v for k, v in clean_raw.items()}
            lbl_raw = low_raw.get("label")
            if lbl_raw is None:
                hold_reasons.append(f"Row {idx + 1} ({cid_label}) is missing binary `label`.")
                continue
            lbl = int(lbl_raw)
            if lbl not in (0, 1):
                hold_reasons.append(f"Row {idx + 1} ({cid_label}) has non-binary label {lbl!r}.")
                continue

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                hygiene_failures.append({"id": cid_label, "smiles": smi, "reasons": ["invalid_smiles"]})
                continue
            hyg = evaluate_chemical_hygiene(smi)
            part = classify_mixture_fragments(smi)
            if not hyg.passed or part.kind == "MULTI_API_MIXTURE":
                hygiene_failures.append(
                    {"id": cid_label, "smiles": smi, "reasons": list(hyg.reasons) or [part.kind]}
                )
                continue

            p_ik = part.parent_inchikey
            p_smi = part.parent_canonical_smiles
            assert p_ik and p_smi

            # Validate ALL supplied structural columns (InChIKeys + secondary SMILES) against standardized structure!
            row_struct_conflict = False
            for col_k, ik_val in extracted["inchikeys"]:
                if ik_val.upper() != p_ik.upper():
                    structure_conflicts.append(
                        f"row {idx + 1} ({cid_label}): {col_k}={ik_val!r} != standardized InChIKey {p_ik!r}"
                    )
                    row_struct_conflict = True
            for col_k, other_smi in extracted["smiles"][1:]:
                other_mol = Chem.MolFromSmiles(other_smi)
                if other_mol is None:
                    structure_conflicts.append(
                        f"row {idx + 1} ({cid_label}): secondary SMILES column {col_k!r} is invalid ({other_smi!r})"
                    )
                    row_struct_conflict = True
                    continue
                try:
                    other_part = classify_mixture_fragments(other_smi)
                except ValueError:
                    structure_conflicts.append(
                        f"row {idx + 1} ({cid_label}): secondary SMILES column {col_k!r} failed standardization"
                    )
                    row_struct_conflict = True
                    continue
                if not other_part.parent_inchikey or other_part.parent_inchikey.upper() != p_ik.upper():
                    structure_conflicts.append(
                        f"row {idx + 1} ({cid_label}): {col_k} resolves to {other_part.parent_inchikey!r} != {p_ik!r}"
                    )
                    row_struct_conflict = True
            if row_struct_conflict:
                continue

            seen_parent_labels.setdefault(p_ik, set()).add(lbl)
            if p_ik in seen_parent_ik:
                duplicate_parents.append(p_ik)
                continue
            seen_parent_ik.add(p_ik)

            # Preserve ALL recognized identifiers under their normalized column type in the hashed manifest
            for col_low, id_val in ident_map.items():
                prev_ik = seen_typed_ids.setdefault(col_low, {}).get(id_val)
                if prev_ik is not None and prev_ik != p_ik:
                    duplicate_typed_ids.append(f"{col_low}={id_val!r}")
                else:
                    seen_typed_ids[col_low][id_val] = p_ik

            react = profile_chemical_reactivity(p_smi)
            group_val = str(low_raw.get("group") or low_raw.get("cluster") or "").strip() or None
            cand_entry: dict[str, Any] = {
                "id": cid_label,
                "smiles": p_smi,
                "raw_smiles": smi,
                "inchikey": p_ik,
                "connectivity": p_ik[:14],
                "label": lbl,
                "group": group_val,
                "reactivity_tier": react.tier,
                "warheads": list(react.warhead_names) + list(react.indiscriminate_alert_names),
                "max_pdb_tanimoto_intended": None,
                "max_pdb_tanimoto_control": None,
                "control_target_verdict": None,
            }
            if ident_map:
                cand_entry["identifiers"] = ident_map
            cleaned.append(cand_entry)

        if structure_conflicts:
            hold_reasons.append(
                f"{len(structure_conflicts)} candidate structural column conflict(s): {'; '.join(structure_conflicts[:3])}."
            )
        if identifier_conflicts:
            hold_reasons.append(
                f"{len(identifier_conflicts)} candidate ID conflict(s). {' '.join(identifier_conflicts[:3])}"
            )
        if duplicate_typed_ids:
            hold_reasons.append(
                f"Ambiguous duplicate identifier value(s) across distinct candidates: {sorted(set(duplicate_typed_ids))[:5]}."
            )
        if hygiene_failures:
            hold_reasons.append(f"{len(hygiene_failures)} candidate(s) failed RDKit hygiene or mixture quarantine.")
        salt_conflicts = [ik for ik, labs in seen_parent_labels.items() if len(labs) > 1]
        if salt_conflicts:
            hold_reasons.append(
                f"Parent-vs-salt label discordance detected for {len(salt_conflicts)} parent InChIKey(s): {salt_conflicts[:5]}."
            )
        if duplicate_parents:
            warnings.append(f"Deduplicated {len(duplicate_parents)} duplicate parent/salt row(s) with agreeing labels.")

        n_pos = sum(1 for r in cleaned if r["label"] == 1)
        n_neg = sum(1 for r in cleaned if r["label"] == 0)
        if n_pos < 2 or n_neg < 2:
            hold_reasons.append(f"Insufficient class counts after hygiene (n_pos={n_pos}, n_neg={n_neg}; need >=2 each).")

        # 2. Pre-cutoff RCSB PDB leakage checks on BOTH intended and control targets (fail-closed!)
        pdb_leakage_hits: list[dict[str, Any]] = []
        pdb_check_summary: dict[str, Any] = {"checked": check_pdb_leakage, "cutoff_date": pdb_cutoff_date}
        if check_pdb_leakage and cleaned:
            int_ligs, int_cnt, int_fail = fetch_pdb_cocrystals_for_uniprot(int_uid, client=sess, cache=local_cache)
            ctrl_ligs, ctrl_cnt, ctrl_fail = fetch_pdb_cocrystals_for_uniprot(ctrl_uid, client=sess, cache=local_cache)
            pdb_check_summary.update(
                {
                    "intended_pdb_entries": int_cnt,
                    "control_pdb_entries": ctrl_cnt,
                    "intended_errors": [f.model_dump() for f in int_fail],
                    "control_errors": [f.model_dump() for f in ctrl_fail],
                }
            )
            if int_fail or ctrl_fail:
                hold_reasons.append(
                    f"RCSB PDB pre-cutoff leakage check failed closed (intended_errors={len(int_fail)}, control_errors={len(ctrl_fail)})."
                )
            else:
                for row in cleaned:
                    t_int, pdb_int = _max_pre_cutoff_pdb_tanimoto(row["smiles"], int_ligs, pdb_cutoff_date)
                    t_ctrl, pdb_ctrl = _max_pre_cutoff_pdb_tanimoto(row["smiles"], ctrl_ligs, pdb_cutoff_date)
                    row["max_pdb_tanimoto_intended"] = t_int
                    row["max_pdb_tanimoto_control"] = t_ctrl
                    if t_int >= max_pdb_tanimoto or t_ctrl >= max_pdb_tanimoto:
                        pdb_leakage_hits.append(
                            {
                                "id": row["id"],
                                "inchikey": row["inchikey"],
                                "max_pdb_tanimoto_intended": t_int,
                                "pdb_intended": pdb_int,
                                "max_pdb_tanimoto_control": t_ctrl,
                                "pdb_control": pdb_ctrl,
                            }
                        )
                if pdb_leakage_hits:
                    hold_reasons.append(
                        f"{len(pdb_leakage_hits)} candidate(s) exceed pre-cutoff PDB Tanimoto cap ({max_pdb_tanimoto:.2f})."
                    )

        # 3. Reciprocal control-target inactivity check across PubChem + ChEMBL + BindingDB (blocks dual-actives!)
        dual_actives: list[dict[str, Any]] = []
        control_active_negatives: list[dict[str, Any]] = []
        control_conflicting_positives: list[dict[str, Any]] = []
        control_conflicting_negatives: list[dict[str, Any]] = []
        control_incomplete: list[str] = []
        n_control_confirmed_inactive = 0
        n_control_untested = 0
        if check_reciprocal_provenance and cleaned:
            batch_entries = [{"compound": f"smiles:{r['smiles']}", "id": r["id"]} for r in cleaned]
            ctrl_triage = triage_compound_batch(
                ctrl_uid,
                batch_entries,
                include_interference=False,
                include_analogs=False,
                include_bindingdb=include_bindingdb,
                include_full_audit=False,
                client=sess,
                cache=local_cache,
            )
            for row, item in zip(cleaned, ctrl_triage.items, strict=False):
                row["control_target_verdict"] = item.verdict
                if not item.direct_evidence_complete:
                    control_incomplete.append(row["id"])
                if item.verdict == "KNOWN_INACTIVE":
                    n_control_confirmed_inactive += 1
                elif item.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES":
                    n_control_untested += 1
                if row["label"] == 1 and item.verdict in _ACTIVE_CONTROL_VERDICTS:
                    dual_actives.append(
                        {
                            "id": row["id"],
                            "inchikey": row["inchikey"],
                            "control_uniprot": ctrl_uid,
                            "control_verdict": item.verdict,
                        }
                    )
                elif row["label"] == 0 and item.verdict in _ACTIVE_CONTROL_VERDICTS:
                    control_active_negatives.append(
                        {
                            "id": row["id"],
                            "inchikey": row["inchikey"],
                            "control_uniprot": ctrl_uid,
                            "control_verdict": item.verdict,
                        }
                    )
                elif item.verdict in (
                    "CONFLICTING_EXPERIMENTAL_EVIDENCE",
                    "AMBIGUOUS_TARGET_ATTRIBUTION",
                ):
                    target_list = control_conflicting_positives if row["label"] == 1 else control_conflicting_negatives
                    target_list.append(
                        {
                            "id": row["id"],
                            "inchikey": row["inchikey"],
                            "control_uniprot": ctrl_uid,
                            "control_verdict": item.verdict,
                        }
                    )
            if n_control_untested > 0:
                warnings.append(
                    f"{n_control_untested}/{len(cleaned)} candidate(s) are UNTESTED (not experimentally confirmed inactive) "
                    f"on control target {ctrl_uid}; treat control inactivity as assumed rather than experimentally verified."
                )
            if control_incomplete:
                hold_reasons.append(
                    f"Reciprocal control-target provenance check incomplete for {len(control_incomplete)} compound(s)."
                )
            if dual_actives:
                hold_reasons.append(
                    f"{len(dual_actives)} intended active(s) are also active on control target {ctrl_uid} (dual-actives)."
                )
            if control_active_negatives:
                hold_reasons.append(
                    f"{len(control_active_negatives)} intended negative(s) are active on control target {ctrl_uid} "
                    f"(confounds control ROC-AUC)."
                )
            if control_conflicting_positives:
                hold_reasons.append(
                    f"{len(control_conflicting_positives)} intended active(s) have conflicting/ambiguous control-target "
                    f"provenance on {ctrl_uid}."
                )
            if control_conflicting_negatives:
                hold_reasons.append(
                    f"{len(control_conflicting_negatives)} intended negative(s) have conflicting/ambiguous control-target "
                    f"provenance on {ctrl_uid}."
                )

        # 4. Property-null & protein-blind shortcut lint (pooled + per-group)
        shortcut_report: dict[str, Any] | None = None
        if n_pos >= 2 and n_neg >= 2:
            sc_rows = [
                {
                    "smiles": r["smiles"],
                    "label": r["label"],
                    **({"group": r["group"]} if r.get("group") else {}),
                }
                for r in cleaned
            ]
            shortcut_report = check_benchmark_shortcuts(
                sc_rows,
                shortcut_auc_threshold=max_protein_blind_auc,
                prop_null_tol=prop_null_tol,
                n_boot=n_boot,
            )
            if not shortcut_report.get("evaluable"):
                hold_reasons.append("Benchmark shortcut check was NOT EVALUABLE (insufficient non-overlapping compounds).")
            elif shortcut_report.get("shortcut_warning"):
                hold_reasons.append(
                    "Shortcut linter failed: " + "; ".join(shortcut_report.get("warnings") or ["shortcut_warning"])
                )

        # 5. Identify close-analog pairs (active vs closest inactive with Morgan r=2 Tanimoto >= close_analog_min_tanimoto)
        actives = [r for r in cleaned if r["label"] == 1]
        inactives = [r for r in cleaned if r["label"] == 0]
        close_pairs: list[dict[str, Any]] = []
        for act in actives:
            best_inact: dict[str, Any] | None = None
            best_t = 0.0
            for inact in inactives:
                t = compute_morgan_tanimoto(act["smiles"], inact["smiles"])
                if t > best_t:
                    best_t = t
                    best_inact = inact
            if best_inact is not None and best_t >= close_analog_min_tanimoto:
                close_pairs.append(
                    {
                        "pair_id": f"{act['id']}__vs__{best_inact['id']}",
                        "active_id": act["id"],
                        "active_inchikey": act["inchikey"],
                        "inactive_id": best_inact["id"],
                        "inactive_inchikey": best_inact["inchikey"],
                        "tanimoto": round(best_t, 4),
                        "cluster": act.get("group") or best_inact.get("group") or "default",
                    }
                )

        status = "APPROVED_FOR_FOLDING" if len(hold_reasons) == 0 else "ON_HOLD_FAILED_PREFLIGHT"
        manifest: dict[str, Any] = {
            "schema_version": "litmus_swap_manifest_v1",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "status": status,
            "hold_reasons": hold_reasons,
            "warnings": warnings,
            "intended_target": intended_spec or {"uniprot_id": int_uid},
            "control_target": control_spec or {"uniprot_id": ctrl_uid},
            "thresholds": {
                "pdb_cutoff_date": pdb_cutoff_date,
                "max_pdb_tanimoto": max_pdb_tanimoto,
                "max_protein_blind_auc": max_protein_blind_auc,
                "prop_null_tol": prop_null_tol,
                "close_analog_min_tanimoto": close_analog_min_tanimoto,
            },
            "counts": {
                "n_input": len(candidates),
                "n_clean": len(cleaned),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_hygiene_failed": len(hygiene_failures),
                "n_pdb_leakage_flagged": len(pdb_leakage_hits),
                "n_dual_actives": len(dual_actives),
                "n_control_confirmed_inactive": n_control_confirmed_inactive,
                "n_control_untested": n_control_untested,
                "n_control_active_negatives": len(control_active_negatives),
                "n_control_conflicting_positives": len(control_conflicting_positives),
                "n_control_conflicting_negatives": len(control_conflicting_negatives),
                "n_close_analog_pairs": len(close_pairs),
            },
            "pdb_leakage_check": pdb_check_summary,
            "pdb_leakage_flagged": pdb_leakage_hits,
            "dual_actives": dual_actives,
            "hygiene_failures": hygiene_failures,
            "shortcut_lint": shortcut_report,
            "candidates": cleaned,
            "close_analog_pairs": close_pairs,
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


def evaluate_paired_swap(
    manifest_or_path: dict[str, Any] | Path | str,
    predictions: Sequence[dict[str, Any]],
    *,
    higher_is_better: bool = True,
    fixed_thresholds: Sequence[float] | None = None,
    z_thresholds: Sequence[float] = (1.5, 2.0),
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
    if isinstance(manifest_or_path, (str, Path)):
        manifest = json.loads(Path(manifest_or_path).read_text(encoding="utf-8"))
    else:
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
    cand_by_ik: dict[str, int] = {}
    cand_by_id: dict[str, int] = {}
    cand_by_smi: dict[str, int] = {}
    cand_by_typed_id: dict[str, dict[str, int]] = {}
    ambiguous_typed_vals: dict[str, set[str]] = {}
    identifiers_by_idx: list[dict[str, str]] = []
    for idx, cand in enumerate(cands):
        ik = str(cand.get("inchikey") or "").strip().upper()
        cid = str(cand.get("id") or "").strip()
        smi = str(cand.get("smiles") or "").strip()
        if ik:
            cand_by_ik[ik] = idx
        if cid:
            cand_by_id[cid] = idx
        if smi:
            cand_by_smi[smi] = idx
        # Normalize a view of legacy manifests without modifying the original.
        raw_idents = cand.get("identifiers")
        ids = _typed_identifiers(
            raw_idents.items() if isinstance(raw_idents, dict) else (),
            f"Manifest candidate {idx + 1}",
        )
        identifiers_by_idx.append(ids)
        for k_low, v_str in ids.items():
            bucket = cand_by_typed_id.setdefault(k_low, {})
            if v_str in bucket and bucket[v_str] != idx:
                ambiguous_typed_vals.setdefault(k_low, set()).add(v_str)
            else:
                bucket[v_str] = idx
    for k_low, bad_vals in ambiguous_typed_vals.items():
        for bv in bad_vals:
            cand_by_typed_id.get(k_low, {}).pop(bv, None)

    matched_by_idx: dict[int, dict[str, Any]] = {}
    sign = 1.0 if higher_is_better else -1.0

    for row_num, row in enumerate(predictions, 1):
        extracted = extract_swap_identifiers(row, row_label=f"Prediction row {row_num}")
        low_row = {str(k).strip().lower(): v for k, v in row.items()}
        s_i = low_row.get("score_intended")
        s_c = low_row.get("score_control")
        if s_i is None or s_c is None:
            continue
        try:
            fi, fc = float(s_i), float(s_c)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(fi) and math.isfinite(fc)):
            continue

        id_fields = _typed_identifiers(extracted["ids"], f"Prediction row {row_num}").items()
        ik_fields = extracted["inchikeys"]
        smi_fields = extracted["smiles"]

        # Reject internal disagreements among multiple InChIKey columns on the same row
        distinct_iks = {v for _, v in ik_fields}
        if len(distinct_iks) > 1:
            raise ValueError(
                f"Prediction row {row_num} has contradictory InChIKey values: {dict(ik_fields)}"
            )

        parsed_smiles: list[tuple[str, str, str | None, str | None]] = []
        for col_k, smi_val in smi_fields:
            smi_canon: str | None = None
            smi_ik: str | None = None
            mol = Chem.MolFromSmiles(smi_val)
            if mol is not None:
                smi_canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                try:
                    p_ik = classify_mixture_fragments(smi_val).parent_inchikey
                    smi_ik = p_ik.upper() if p_ik else None
                except ValueError:
                    pass
            parsed_smiles.append((col_k, smi_val, smi_canon, smi_ik))

        distinct_smi_iks = {sik for _, _, _, sik in parsed_smiles if sik}
        if len(distinct_smi_iks) > 1:
            raise ValueError(
                f"Prediction row {row_num} has contradictory SMILES columns resolving to different InChIKeys: "
                f"{sorted(distinct_smi_iks)}"
            )

        resolved_hits: dict[str, int] = {}
        for col_k, rid_val in id_fields:
            col_low = col_k.strip().lower()
            if col_low in cand_by_typed_id:
                if rid_val in cand_by_typed_id[col_low]:
                    resolved_hits[col_k] = cand_by_typed_id[col_low][rid_val]
            elif rid_val in cand_by_id:
                resolved_hits[col_k] = cand_by_id[rid_val]
        for col_k, ik_val in ik_fields:
            if ik_val in cand_by_ik:
                resolved_hits[col_k] = cand_by_ik[ik_val]
        for col_k, _smi_val, smi_canon, smi_ik in parsed_smiles:
            if smi_ik and smi_ik in cand_by_ik:
                resolved_hits[f"{col_k}_inchikey"] = cand_by_ik[smi_ik]
            elif smi_canon and smi_canon in cand_by_smi:
                resolved_hits[col_k] = cand_by_smi[smi_canon]

        if not resolved_hits:
            continue

        distinct_indices = set(resolved_hits.values())
        if len(distinct_indices) > 1:
            conflict_desc = {k: cands[v].get("id") or cands[v].get("inchikey") for k, v in resolved_hits.items()}
            raise ValueError(
                f"Prediction row {row_num} has contradictory identifiers matching different manifest candidates: "
                f"{conflict_desc}"
            )
        cand_idx = next(iter(distinct_indices))
        cand = cands[cand_idx]
        # Verify EVERY supplied recognized identifier/structure column against the matched candidate!
        cand_ik = str(cand.get("inchikey") or "").strip().upper()
        cand_id = str(cand.get("id") or "").strip()
        cand_idents = identifiers_by_idx[cand_idx]
        for col_k, ik_val in ik_fields:
            if cand_ik and ik_val != cand_ik:
                raise ValueError(
                    f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), "
                    f"which contradicts supplied {col_k}={ik_val!r}."
                )
        for col_k, _smi_val, _smi_canon, smi_ik in parsed_smiles:
            if smi_ik and cand_ik and smi_ik != cand_ik:
                raise ValueError(
                    f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), "
                    f"which contradicts supplied {col_k} InChIKey={smi_ik!r}."
                )
        for col_k, id_val in id_fields:
            col_low = col_k.strip().lower()
            expected_typed = str(cand_idents.get(col_low) or "").strip()
            if expected_typed and id_val != expected_typed:
                raise ValueError(
                    f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), "
                    f"which contradicts supplied {col_k}={id_val!r} (manifest expects {expected_typed!r})."
                )
        matched_id_cols = {k for k in resolved_hits if k in {ck for ck, _ in id_fields}}
        if id_fields and not matched_id_cols and cand_id and not cand_id.startswith("row_"):
            strict_id_cols = [
                (col_k, id_val)
                for col_k, id_val in id_fields
                if col_k.strip().lower() not in ("name", "_name") and id_val != cand_id
            ]
            if strict_id_cols:
                bad_desc = ", ".join(f"{ck}={v!r}" for ck, v in strict_id_cols)
                raise ValueError(
                    f"Prediction row {row_num} resolved to {cand_id!r} ({cand_ik}), "
                    f"which contradicts supplied identifier column(s): {bad_desc}."
                )

        if cand_idx in matched_by_idx:
            raise ValueError(
                f"Duplicate prediction row {row_num} targeting manifest candidate {cand_id!r} ({cand_ik}); "
                "prediction rows must be strictly 1-to-1 with manifest candidates."
            )

        matched_by_idx[cand_idx] = {
            "id": cand_id,
            "inchikey": cand_ik,
            "label": int(cand["label"]),
            "group": cand.get("group"),
            "raw_score_intended": fi,
            "raw_score_control": fc,
            "rank_score_intended": sign * fi,
            "rank_score_control": sign * fc,
        }

    matched: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for idx, cand in enumerate(cands):
        if idx in matched_by_idx:
            matched.append(matched_by_idx[idx])
        else:
            missing_ids.append(str(cand.get("id") or cand.get("inchikey") or f"row_{idx + 1}"))

    if not allow_exploratory and require_complete_predictions and missing_ids:
        raise ValueError(
            f"Incomplete predictions: matched {len(matched)}/{len(cands)} manifest candidates "
            f"({len(missing_ids)} missing: {missing_ids[:5]}). Pass allow_exploratory=True / --allow-exploratory "
            "for partial exploratory scoring."
        )

    if len(matched) < 4:
        raise ValueError(f"Too few matched predictions ({len(matched)}); missing {len(missing_ids)} manifest candidate(s).")

    y = np.asarray([m["label"] for m in matched], dtype=int)
    s_int = np.asarray([m["rank_score_intended"] for m in matched], dtype=float)
    s_ctrl = np.asarray([m["rank_score_control"] for m in matched], dtype=float)
    raw_int = np.asarray([m["raw_score_intended"] for m in matched], dtype=float)
    groups_all = [str(m["group"]) for m in matched if m.get("group")]
    has_groups = len(groups_all) == len(matched) and len(set(groups_all)) >= 2

    int_auc = bootstrap_roc_auc_ci(y, s_int, n_boot=n_boot, seed=seed)
    ctrl_auc = bootstrap_roc_auc_ci(y, s_ctrl, n_boot=n_boot, seed=seed)
    paired_delta = paired_bootstrap_delta_auc(
        y,
        s_int,
        s_ctrl,
        score_a_name=str((manifest.get("intended_target") or {}).get("uniprot_id") or "intended"),
        score_b_name=str((manifest.get("control_target") or {}).get("uniprot_id") or "control"),
        n_boot=n_boot,
        seed=seed,
    )
    perm_p = _paired_swap_permutation_p(
        y, s_int, s_ctrl, groups=groups_all if has_groups else None, n_perm=n_perm, seed=seed
    )

    # Group breakdown (when group metadata exists)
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

    # Close-analog Difference-in-Differences (ΔΔscore) + leave-one-cluster-out sensitivity
    matched_by_ik = {m["inchikey"]: m for m in matched}
    matched_by_id = {m["id"]: m for m in matched}
    pair_evals: list[dict[str, Any]] = []
    for pair in manifest.get("close_analog_pairs") or []:
        ma = matched_by_ik.get(str(pair.get("active_inchikey") or "").upper()) or matched_by_id.get(
            str(pair.get("active_id") or "")
        )
        mi = matched_by_ik.get(str(pair.get("inactive_inchikey") or "").upper()) or matched_by_id.get(
            str(pair.get("inactive_id") or "")
        )
        if ma is None or mi is None:
            continue
        pair_evals.append(
            {
                "pair_id": pair.get("pair_id"),
                "cluster": str(pair.get("cluster") or ma.get("group") or "default"),
                "ia": ma["rank_score_intended"],
                "ii": mi["rank_score_intended"],
                "ca": ma["rank_score_control"],
                "ci": mi["rank_score_control"],
            }
        )

    did_summary: dict[str, Any] = {
        "n_pairs": len(pair_evals),
        "pooled": evaluate_did_pairs(
            [p["ia"] for p in pair_evals],
            [p["ii"] for p in pair_evals],
            [p["ca"] for p in pair_evals],
            [p["ci"] for p in pair_evals],
            n_perm=n_perm,
            n_boot=n_boot,
            seed=seed,
        )
        if pair_evals
        else None,
        "leave_one_cluster_out": {},
    }
    clusters = sorted({p["cluster"] for p in pair_evals})
    if len(clusters) >= 2:
        for cl in clusters:
            sub = [p for p in pair_evals if p["cluster"] != cl]
            if not sub:
                continue
            did_summary["leave_one_cluster_out"][f"without_{cl}"] = evaluate_did_pairs(
                [p["ia"] for p in sub],
                [p["ii"] for p in sub],
                [p["ca"] for p in sub],
                [p["ci"] for p in sub],
                n_perm=min(n_perm, 2000),
                n_boot=min(n_boot, 1000),
                seed=seed,
            )

    # Target Score Calibration Table: Fixed cutoffs vs Inactive-Decoy-Calibrated Z-score cutoffs!
    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    pos_raw = raw_int[pos_mask]
    neg_raw = raw_int[neg_mask]
    pos_rank = s_int[pos_mask]
    neg_rank = s_int[neg_mask]

    thresholds = (
        list(fixed_thresholds)
        if fixed_thresholds is not None
        else ([0.50, 0.65, 0.80] if higher_is_better else [-7.0, -8.0, -9.0])
    )
    fixed_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        if higher_is_better:
            tp = int(np.sum(pos_raw >= thr))
            fp = int(np.sum(neg_raw >= thr))
            rule_str = f"score >= {thr:.2f}"
        else:
            tp = int(np.sum(pos_raw <= thr))
            fp = int(np.sum(neg_raw <= thr))
            rule_str = f"score <= {thr:.2f}"
        fixed_rows.append(
            {
                "threshold_type": "fixed",
                "rule": rule_str,
                "raw_cutoff": float(thr),
                "tp_surviving": tp,
                "n_pos": n_pos,
                "tpr": clopper_pearson_ci(tp, n_pos).model_dump(),
                "fp_passing": fp,
                "n_neg": n_neg,
                "fpr": clopper_pearson_ci(fp, n_neg).model_dump(),
            }
        )

    neg_mean = float(np.mean(neg_rank))
    neg_sd = float(np.std(neg_rank, ddof=1)) if n_neg > 1 else 0.0
    z_rows: list[dict[str, Any]] = []
    for z_thr in z_thresholds:
        if neg_sd > 1e-12:
            rank_cut = neg_mean + float(z_thr) * neg_sd
            raw_cut = round(sign * rank_cut, 4)
            tp = int(np.sum(pos_rank >= rank_cut))
            fp = int(np.sum(neg_rank >= rank_cut))
        else:
            raw_cut = None
            tp = 0
            fp = 0
        z_rows.append(
            {
                "threshold_type": "inactive_calibrated_z",
                "rule": f"Z >= {z_thr:.1f}",
                "z_cutoff": float(z_thr),
                "implied_raw_cutoff": raw_cut,
                "tp_surviving": tp,
                "n_pos": n_pos,
                "tpr": clopper_pearson_ci(tp, n_pos).model_dump(),
                "fp_passing": fp,
                "n_neg": n_neg,
                "fpr": clopper_pearson_ci(fp, n_neg).model_dump(),
            }
        )

    exploratory_only = bool(manifest_status != "APPROVED_FOR_FOLDING" or len(missing_ids) > 0)
    manifest_counts = manifest.get("counts") or {}
    manifest_warnings = list(manifest.get("warnings") or [])
    return {
        "schema_version": "litmus_swap_score_v1",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "manifest_status": manifest_status,
        "exploratory_only": exploratory_only,
        "hold_reasons": hold_reasons,
        "manifest_warnings": manifest_warnings,
        "control_provenance": {
            "n_control_confirmed_inactive": manifest_counts.get("n_control_confirmed_inactive"),
            "n_control_untested": manifest_counts.get("n_control_untested"),
        },
        "manifest_sha256": manifest.get("manifest_sha256"),
        "intended_uniprot": (manifest.get("intended_target") or {}).get("uniprot_id"),
        "control_uniprot": (manifest.get("control_target") or {}).get("uniprot_id"),
        "score_direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "counts": {
            "n_manifest": len(cands),
            "n_matched": len(matched),
            "n_missing": len(missing_ids),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "missing_ids": missing_ids[:20],
        },
        "intended_roc_auc": int_auc.model_dump(),
        "control_roc_auc": ctrl_auc.model_dump(),
        "paired_delta_auc": paired_delta.model_dump(),
        "paired_permutation_p_value": perm_p,
        "group_breakdown": group_breakdown,
        "close_analog_did": did_summary,
        "calibration_table": {
            "calibration_note": (
                "In-sample descriptive diagnostic computed on this panel's own inactives; "
                "supply independent calibration decoys before making out-of-sample threshold claims."
            ),
            "inactive_mean_raw": round(float(np.mean(neg_raw)), 4),
            "inactive_sd_raw": round(float(np.std(neg_raw, ddof=1)) if n_neg > 1 else 0.0, 4),
            "positive_max_best_raw": round(float(np.max(pos_raw) if higher_is_better else np.min(pos_raw)), 4),
            "fixed_thresholds": fixed_rows,
            "z_calibrated_thresholds": z_rows,
        },
    }
