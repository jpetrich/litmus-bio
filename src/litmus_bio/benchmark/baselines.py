"""Cheminformatics baselines, property null checks, and PDB training-overlap stratification.

Implements:
1. Murcko-scaffold-split 5-fold CV ECFP4 (Morgan r=2, 2048-bit) baselines:
   - LogisticRegression (L2, class_weight='balanced')
   - 1-NN and 5-NN Tanimoto similarity to train actives
   Zero Bemis-Murcko scaffold overlap between train and validation folds.
2. Univariate physicochemical property null-model ROC-AUC checks (MW, cLogP, TPSA, HBD, HBA, RotBonds).
3. RCSB PDB pre-cutoff co-crystal ligand similarity stratification (Morgan r=2 Tanimoto to any
   non-cofactor PDB ligand released prior to Boltz-2's training cutoff `2023-06-01`).
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression

from litmus_bio.audit.models import FailedQueryRecord
from litmus_bio.audit.provenance import (
    _COMMON_PDB_NONDRUG_CCD,
    _parse_iso_date_prefix,
    _parse_smiles_with_inchikey,
    fetch_pdb_cocrystals_for_uniprot,
)
from litmus_bio.benchmark.stats import (
    MetricCI,
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.chem.medchem import evaluate_pains_class_imbalance
from litmus_bio.chem.reconcile import reconcile_reference_structure
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    resolve_benchmarks_dir,
    validate_finite_float,
    validate_iso_date,
)

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_INCHIKEY_RE = re.compile(r"\A[A-Z]{14}-[A-Z]{10}-[A-Z]\Z")
_MIN_SIMILARITY_HEAVY_ATOMS = 8

# Ubiquitous buffers, ions, cryoprotectants, and cofactors excluded from fuzzy PDB similarity leakage checks
_PDB_NON_DRUG_LIGANDS: set[str] = set(_COMMON_PDB_NONDRUG_CCD)
_NONDRUG_CCD_ALL: frozenset[str] = _COMMON_PDB_NONDRUG_CCD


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


def _parse_strict_binary_label(raw: Any, *, context: str) -> int:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"Invalid binary label {raw!r} in {context}; expected 0 or 1.")
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        if iv in (0, 1):
            return iv
        raise ValueError(f"Invalid binary label {raw!r} in {context}; expected 0 or 1.")
    if isinstance(raw, str):
        s = raw.strip()
        if s in ("0", "1"):
            return int(s)
    raise ValueError(f"Invalid binary label {raw!r} in {context}; expected 0 or 1.")


def compute_physchem_descriptors(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"mw": float("nan"), "clogp": float("nan"), "tpsa": float("nan"), "hbd": float("nan"), "hba": float("nan"), "rotb": float("nan")}
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 2),
        "clogp": round(float(Descriptors.MolLogP(mol)), 3),
        "tpsa": round(float(Descriptors.TPSA(mol)), 2),
        "hbd": float(Descriptors.NumHDonors(mol)),
        "hba": float(Descriptors.NumHAcceptors(mol)),
        "rotb": float(Descriptors.NumRotatableBonds(mol)),
    }


def murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except (ValueError, RuntimeError):
        return smiles


def morgan_fp(smiles: str) -> Any | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _MORGAN_GEN.GetFingerprint(mol)


def morgan_bit_matrix(smiles_list: Sequence[str]) -> np.ndarray:
    arr = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            arr[i] = _MORGAN_GEN.GetFingerprintAsNumPy(mol)
    return arr


def assign_murcko_scaffold_folds(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_folds: int = 5,
) -> list[int]:
    """Deterministic greedy stratified Bemis-Murcko scaffold k-fold assignment (ZERO scaffold leakage).

    Every molecule sharing a Bemis-Murcko scaffold is placed into the exact same fold,
    balancing active and inactive counts across folds.
    """
    n_folds = _validate_int_param(n_folds, field_name="n_folds", min_value=1)
    if len(smiles_list) != len(y_true):
        raise ValueError(
            f"smiles_list and y_true must have identical length, got {len(smiles_list)} and {len(y_true)}."
        )
    y_parsed = [
        _parse_strict_binary_label(lbl, context=f"y_true[{i}]")
        for i, lbl in enumerate(y_true)
    ]
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        groups[murcko_scaffold_smiles(smi)].append(idx)

    # Sort scaffold groups deterministically: actives-bearing groups first, then largest groups first
    ordered_groups = sorted(
        groups.items(),
        key=lambda kv: (
            -sum(y_parsed[i] for i in kv[1]),
            -len(kv[1]),
            kv[0],
        ),
    )

    fold_pos = [0] * n_folds
    fold_tot = [0] * n_folds
    fold_of = [-1] * len(smiles_list)

    for _scaf, indices in ordered_groups:
        g_pos = sum(y_parsed[i] for i in indices)
        if g_pos > 0:
            best_f = min(range(n_folds), key=lambda f: (fold_pos[f], fold_tot[f], f))
        else:
            best_f = min(range(n_folds), key=lambda f: (fold_tot[f], fold_pos[f], f))
        for idx in indices:
            fold_of[idx] = best_f
        fold_pos[best_f] += g_pos
        fold_tot[best_f] += len(indices)

    return fold_of


def verify_zero_scaffold_leakage(smiles_list: Sequence[str], fold_ids: Sequence[int]) -> bool:
    """Assert no Bemis-Murcko scaffold appears in more than one CV fold."""
    seen: dict[str, int] = {}
    for smi, f in zip(smiles_list, fold_ids, strict=True):
        scaf = murcko_scaffold_smiles(smi)
        if scaf in seen and seen[scaf] != f:
            return False
        seen[scaf] = f
    return True


def evaluate_scaffold_split_ecfp4_baselines(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_folds: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strict Murcko-scaffold-split 5-fold CV for ECFP4 LogisticRegression and 1-NN/5-NN Tanimoto."""
    n_folds = _validate_int_param(n_folds, field_name="n_folds", min_value=2)
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")
    if len(smiles_list) != len(y_true):
        raise ValueError(
            f"smiles_list and y_true must have identical length, got {len(smiles_list)} and {len(y_true)}."
        )
    y_parsed = [
        _parse_strict_binary_label(lbl, context=f"y_true[{i}]")
        for i, lbl in enumerate(y_true)
    ]
    y = np.asarray(y_parsed, dtype=int)
    n = len(y)
    fold_ids = assign_murcko_scaffold_folds(smiles_list, y_parsed, n_folds=n_folds)
    assert verify_zero_scaffold_leakage(smiles_list, fold_ids), "Scaffold leakage detected in CV split!"

    x_bits = morgan_bit_matrix(smiles_list)
    fps = [morgan_fp(s) for s in smiles_list]

    oof_logreg = np.full(n, np.nan, dtype=float)
    oof_1nn = np.full(n, np.nan, dtype=float)
    oof_5nn = np.full(n, np.nan, dtype=float)

    for fold in range(n_folds):
        val_idx = [i for i, f in enumerate(fold_ids) if f == fold]
        trn_idx = [i for i, f in enumerate(fold_ids) if f != fold]
        if not val_idx or not trn_idx:
            continue
        y_trn = y[trn_idx]
        if len(set(y_trn.tolist())) < 2:
            continue

        # 1. ECFP4 L2 Logistic Regression
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(x_bits[trn_idx], y_trn)
        oof_logreg[val_idx] = clf.predict_proba(x_bits[val_idx])[:, 1]

        # 2. Tanimoto kNN to training actives
        trn_act_fps = [fps[i] for i in trn_idx if y[i] == 1 and fps[i] is not None]
        for vi in val_idx:
            fp_v = fps[vi]
            if fp_v is None or not trn_act_fps:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fp_v, trn_act_fps)
            sims_sorted = sorted(sims, reverse=True)
            oof_1nn[vi] = sims_sorted[0]
            oof_5nn[vi] = float(np.mean(sims_sorted[: min(5, len(sims_sorted))]))

    def _summarize(scores: np.ndarray) -> dict[str, Any]:
        return {
            "roc_auc": bootstrap_roc_auc_ci(y, scores, n_boot=n_boot, seed=seed).model_dump(),
            "pr_auc": bootstrap_pr_auc_ci(y, scores, n_boot=n_boot, seed=seed).model_dump(),
            "ef10": bootstrap_ef_ci(y, scores, frac=0.10, n_boot=n_boot, seed=seed).model_dump(),
            "oof_scores": [round(float(v), 4) if np.isfinite(v) else None for v in scores],
        }

    return {
        "n_folds": n_folds,
        "zero_scaffold_leakage_verified": True,
        "unique_scaffolds": len({murcko_scaffold_smiles(s) for s in smiles_list}),
        "ecfp4_logreg": _summarize(oof_logreg),
        "ecfp4_1nn_tanimoto": _summarize(oof_1nn),
        "ecfp4_5nn_tanimoto": _summarize(oof_5nn),
    }


def evaluate_property_null_checks(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute univariate ROC-AUC + 95% CI for MW, cLogP, TPSA, HBD, HBA, RotBonds."""
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")
    if len(smiles_list) != len(y_true):
        raise ValueError(
            f"smiles_list and y_true must have identical length, got {len(smiles_list)} and {len(y_true)}."
        )
    y_parsed = [
        _parse_strict_binary_label(lbl, context=f"y_true[{i}]")
        for i, lbl in enumerate(y_true)
    ]
    descs = [compute_physchem_descriptors(s) for s in smiles_list]
    out: dict[str, dict[str, Any]] = {}
    for prop in ("mw", "clogp", "tpsa", "hbd", "hba", "rotb"):
        vals = [d[prop] for d in descs]
        ci = bootstrap_roc_auc_ci(y_parsed, vals, n_boot=n_boot, seed=seed)
        out[prop] = ci.model_dump()
    return out


def _parse_iso_release_date(raw: Any) -> str | None:
    return _parse_iso_date_prefix(raw)


def _is_valid_cached_pdb_payload(
    cached: Any,
    *,
    cutoff_date: str | None = None,
) -> bool:
    if not isinstance(cached, dict):
        return False
    for list_key in (
        "pre_cutoff_ligands",
        "pre_cutoff_exact_ligands",
        "post_cutoff_ligands",
        "unresolved_pre_cutoff_ligands",
    ):
        val = cached.get(list_key)
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            return False
    if not (
        len(cached["unresolved_pre_cutoff_ligands"]) == 0
        and isinstance(cached.get("errors"), list)
        and len(cached["errors"]) == 0
        and isinstance(cached.get("total_pdb_entries"), int)
        and not isinstance(cached.get("total_pdb_entries"), bool)
        and cached["total_pdb_entries"] >= 0
    ):
        return False

    eff_cutoff = cutoff_date
    if eff_cutoff is None:
        raw_cut = cached.get("cutoff_date")
        if raw_cut is not None:
            eff_cutoff = _parse_iso_release_date(raw_cut)
            if eff_cutoff is None:
                return False
    elif (
        cached.get("cutoff_date") is not None
        and _parse_iso_release_date(cached.get("cutoff_date")) != eff_cutoff
    ):
        return False

    for row in cached["pre_cutoff_ligands"]:
        pid = row.get("pdb_id")
        cid = row.get("comp_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        rel = _parse_iso_release_date(row.get("release_date"))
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
            or (eff_cutoff is not None and rel >= eff_cutoff)
        ):
            return False
        mol, derived_ik = _parse_smiles_with_inchikey(smi.strip())
        if mol is None or (not has_valid_ik and derived_ik is None):
            return False
        if has_valid_ik and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    for row in cached["pre_cutoff_exact_ligands"]:
        pid = row.get("pdb_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        rel = _parse_iso_release_date(row.get("release_date"))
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
            or (eff_cutoff is not None and rel >= eff_cutoff)
        ):
            return False
        if has_valid_ik and has_smi and reconcile_reference_structure(ik, smi, require_raw_match=False).disagreement_reason is not None:
            return False

    for row in cached["post_cutoff_ligands"]:
        pid = row.get("pdb_id")
        smi = row.get("smiles")
        ik = row.get("inchikey")
        rel = _parse_iso_release_date(row.get("release_date"))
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
            or rel is None
            or (eff_cutoff is not None and rel < eff_cutoff)
        ):
            return False
        if smi is not None:
            if not isinstance(smi, str):
                return False
            smi_s = smi.strip()
            if smi_s:
                mol, derived_ik = _parse_smiles_with_inchikey(smi_s)
                if mol is None or (not has_valid_ik and derived_ik is None):
                    return False

    return True


def fetch_pre_cutoff_pdb_ligands(
    uniprot_id: str,
    *,
    cutoff_date: str = BOLTZ2_PDB_CUTOFF_DATE,
    cache: LitmusCache | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch pre-cutoff PDB co-crystal ligands, indexing exact identities before size/buffer filters."""
    uid = str(uniprot_id or "").strip().upper()
    if not uid:
        raise ValueError("uniprot_id must be a non-empty UniProt accession.")
    cutoff_date = validate_iso_date(cutoff_date, field_name="cutoff_date")

    cache = cache or LitmusCache()
    cache_key = f"pdb_pre_cutoff_v5:{uid}:{cutoff_date}"
    cached = cache.get_json("benchmark_pdb_v5", cache_key)
    if _is_valid_cached_pdb_payload(cached, cutoff_date=cutoff_date):
        return cached

    if client is not None:
        lig_rows, n_entries, failed = fetch_pdb_cocrystals_for_uniprot(
            uid, client=client, cache=cache, include_common_nondrugs=True
        )
    else:
        with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as own_client:
            lig_rows, n_entries, failed = fetch_pdb_cocrystals_for_uniprot(
                uid, client=own_client, cache=cache, include_common_nondrugs=True
            )

    all_failed: list[FailedQueryRecord] = list(failed)
    pre_cutoff_ligands: list[dict[str, Any]] = []
    pre_cutoff_exact_ligands: list[dict[str, Any]] = []
    post_cutoff_ligands: list[dict[str, Any]] = []
    unresolved_pre_cutoff_ligands: list[dict[str, Any]] = []
    seen_key: set[tuple[str, str]] = set()
    seen_exact_key: set[tuple[str, str, str, str]] = set()
    seen_missing_date_pdbs: set[str] = set()
    seen_unresolved_key: set[tuple[str, str, str, str]] = set()

    def _add_exact(
        *,
        pdb_id: str,
        comp_id: str,
        smiles: str | None,
        inchikey: str | None,
        release_date: str,
        heavy_atoms: int | None,
        is_common_nondrug: bool,
    ) -> None:
        ekey = (pdb_id, comp_id, smiles or "", inchikey or "")
        if ekey in seen_exact_key:
            return
        seen_exact_key.add(ekey)
        pre_cutoff_exact_ligands.append(
            {
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "smiles": smiles,
                "inchikey": inchikey,
                "release_date": release_date,
                "heavy_atoms": heavy_atoms,
                "is_common_nondrug": is_common_nondrug,
            }
        )

    for row in lig_rows:
        comp_id = str(row.get("ccd_id") or "").strip().upper()
        pdb_id = str(row.get("pdb_id") or "").strip().upper()
        is_nondrug = bool(row.get("is_common_nondrug")) or (comp_id in _NONDRUG_CCD_ALL)

        rel_date = _parse_iso_release_date(row.get("release_date"))
        if not rel_date:
            if pdb_id not in seen_missing_date_pdbs:
                seen_missing_date_pdbs.add(pdb_id)
                if not any(
                    f.endpoint == f"{uid}:{pdb_id}" and f.error == "missing_initial_release_date"
                    for f in all_failed
                ):
                    all_failed.append(
                        FailedQueryRecord(
                            source="rcsb_graphql",
                            endpoint=f"{uid}:{pdb_id}",
                            error="missing_initial_release_date",
                        )
                    )
            continue

        smi_raw = row.get("smiles")
        smi = str(smi_raw).strip() if isinstance(smi_raw, str) and smi_raw.strip() else None
        raw_ik = row.get("inchikey")
        ik = str(raw_ik).strip().upper() if isinstance(raw_ik, str) and raw_ik.strip() else None
        unresolved_reason = row.get("unresolved_reason")

        ik_valid = ik is not None and bool(_INCHIKEY_RE.fullmatch(ik))
        valid_ik = ik if ik_valid else None

        if rel_date >= cutoff_date:
            # Post-cutoff entries are outside pre-cutoff leakage scope; do not flag unresolved SMILES.
            if not comp_id or is_nondrug or smi is None:
                continue
            mol_post, derived_ik_post = _parse_smiles_with_inchikey(smi)
            if (
                mol_post is None
                or (derived_ik_post is None and not ik_valid)
                or mol_post.GetNumHeavyAtoms() < _MIN_SIMILARITY_HEAVY_ATOMS
            ):
                continue
            key = (pdb_id, comp_id)
            if key in seen_key:
                continue
            seen_key.add(key)
            post_row: dict[str, Any] = {
                "pdb_id": pdb_id,
                "comp_id": comp_id,
                "smiles": Chem.MolToSmiles(mol_post, canonical=True),
                "release_date": rel_date,
            }
            if valid_ik is not None:
                post_row["inchikey"] = valid_ik
            post_cutoff_ligands.append(post_row)
            continue

        rec = reconcile_reference_structure(ik, smi, require_raw_match=False)
        mol_raw, derived_ik = (
            _parse_smiles_with_inchikey(smi) if smi is not None else (None, None)
        )
        mol = mol_raw if (mol_raw is not None and (derived_ik is not None or ik_valid)) else None
        canon_smi = Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
        n_ha = int(mol.GetNumHeavyAtoms()) if mol is not None else None
        disagreement = row.get("disagreement_reason") or rec.disagreement_reason

        # Branch 1: Known buffer/ion/cofactor CCDs never fail closed on absent descriptors,
        # but explicit unusable or disagreeing descriptors must fail closed.
        if is_nondrug:
            if smi is not None and mol is None and not ik_valid:
                all_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id}:{comp_id}",
                        error="invalid_smiles",
                    )
                )
                continue
            if ik is not None and not ik_valid and canon_smi is None:
                all_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id}:{comp_id}",
                        error="malformed_inchikey",
                    )
                )
                continue
            if disagreement is not None:
                err_code = str(disagreement)
                all_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id}:{comp_id}",
                        error=err_code,
                    )
                )
                unresolved_pre_cutoff_ligands.append(
                    {
                        "pdb_id": pdb_id,
                        "comp_id": comp_id,
                        "inchikey": valid_ik,
                        "derived_inchikey": rec.derived_raw_inchikey,
                        "release_date": rel_date,
                        "reason": err_code,
                        "disagreement_reason": err_code,
                    }
                )
                continue
            if canon_smi is not None or ik_valid:
                _add_exact(
                    pdb_id=pdb_id,
                    comp_id=comp_id,
                    smiles=canon_smi,
                    inchikey=valid_ik,
                    release_date=rel_date,
                    heavy_atoms=n_ha,
                    is_common_nondrug=True,
                )
            continue

        # Branch 2: Missing CCD identifier (e.g. malformed chem_comp / id) fails closed while preserving usable structure.
        if not comp_id:
            err_code = str(disagreement or unresolved_reason or "missing_chem_comp_id")
            if not any(f.endpoint == f"{uid}:{pdb_id}" and f.error == err_code for f in all_failed):
                all_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id}",
                        error=err_code,
                    )
                )
            ukey = (pdb_id, "", valid_ik or "", canon_smi or "")
            if ukey not in seen_unresolved_key:
                seen_unresolved_key.add(ukey)
                u_entry: dict[str, Any] = {
                    "pdb_id": pdb_id,
                    "comp_id": "",
                    "inchikey": valid_ik,
                    "release_date": rel_date,
                    "reason": err_code,
                }
                if disagreement is not None:
                    u_entry["derived_inchikey"] = rec.derived_raw_inchikey
                    u_entry["disagreement_reason"] = str(disagreement)
                unresolved_pre_cutoff_ligands.append(u_entry)
            if disagreement is None and (canon_smi is not None or ik_valid):
                _add_exact(
                    pdb_id=pdb_id,
                    comp_id="",
                    smiles=canon_smi,
                    inchikey=valid_ik,
                    release_date=rel_date,
                    heavy_atoms=n_ha,
                    is_common_nondrug=False,
                )
            continue

        # Branch 3: Valid non-buffer CCD with missing, unparseable, or disagreeing descriptors fails closed.
        if mol is None or canon_smi is None or n_ha is None or disagreement is not None:
            ukey = (pdb_id, comp_id, valid_ik or "", rec.derived_raw_inchikey or "")
            if ukey not in seen_unresolved_key:
                seen_unresolved_key.add(ukey)
                err_code = (
                    str(disagreement)
                    if disagreement is not None
                    else (
                        str(unresolved_reason)
                        if unresolved_reason
                        else ("unresolved_ligand_smiles" if smi is None else "invalid_smiles")
                    )
                )
                all_failed.append(
                    FailedQueryRecord(
                        source="rcsb_graphql",
                        endpoint=f"{uid}:{pdb_id}:{comp_id}",
                        error=err_code,
                    )
                )
                u_row: dict[str, Any] = {
                    "pdb_id": pdb_id,
                    "comp_id": comp_id,
                    "inchikey": valid_ik,
                    "release_date": rel_date,
                    "reason": err_code,
                }
                if disagreement is not None:
                    u_row["derived_inchikey"] = rec.derived_raw_inchikey
                    u_row["disagreement_reason"] = str(disagreement)
                unresolved_pre_cutoff_ligands.append(u_row)
            continue

        # Branch 4: Valid non-buffer ligand -> ALWAYS index exact identity BEFORE <8 heavy-atom similarity filter.
        _add_exact(
            pdb_id=pdb_id,
            comp_id=comp_id,
            smiles=canon_smi,
            inchikey=valid_ik,
            release_date=rel_date,
            heavy_atoms=n_ha,
            is_common_nondrug=False,
        )
        if n_ha < _MIN_SIMILARITY_HEAVY_ATOMS:
            continue
        key = (pdb_id, comp_id)
        if key in seen_key:
            continue
        seen_key.add(key)
        pre_row: dict[str, Any] = {
            "pdb_id": pdb_id,
            "comp_id": comp_id,
            "smiles": canon_smi,
            "release_date": rel_date,
        }
        if valid_ik is not None:
            pre_row["inchikey"] = valid_ik
        pre_cutoff_ligands.append(pre_row)

    payload = {
        "uniprot_id": uid,
        "cutoff_date": cutoff_date,
        "total_pdb_entries": n_entries,
        "pre_cutoff_ligands": pre_cutoff_ligands,
        "pre_cutoff_exact_ligands": pre_cutoff_exact_ligands,
        "post_cutoff_ligands": post_cutoff_ligands,
        "unresolved_pre_cutoff_ligands": unresolved_pre_cutoff_ligands,
        "errors": [f.model_dump() for f in all_failed],
    }
    if not all_failed and not unresolved_pre_cutoff_ligands:
        cache.set_json("benchmark_pdb_v5", cache_key, payload)
    return payload


_COVALENT_WARHEAD_SMARTS: dict[str, str] = {
    "chloro_or_bromo_acetamide": "[Cl,Br][CH2]C(=O)[NX3,OX2]",
    "alpha_halo_ketone": "[Cl,Br,I][CH2]C(=O)[#6]",
    "acrylamide_or_methacrylamide": "[NX3]C(=O)C=C",
    "vinyl_sulfone_or_sulfonamide": "S(=O)(=O)C=C",
    "sulfolane_sulfopin_like_chloroacetamide": "[Cl,Br][CH2]S(=O)(=O)",
    "propiolamide_alkynyl": "C#CC(=O)[NX3]",
    "cyanoacrylamide": "N#CC(=C)C(=O)[NX3]",
    "epoxide_or_aziridine": "C1[O,N]C1",
    "maleimide_or_quinone": "O=C1C=CC(=O)N1",
    "michael_enone": "[#6]=C-C(=O)[#6]",
}
_COMPILED_WARHEADS = {k: Chem.MolFromSmarts(v) for k, v in _COVALENT_WARHEAD_SMARTS.items()}


def detect_covalent_electrophile(smiles: str) -> tuple[bool, list[str]]:
    """Detect reactive covalent electrophile motifs (e.g., PIN1 Cys113 chloroacetamides, acrylamides, enones)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, []
    matched = [name for name, pat in _COMPILED_WARHEADS.items() if pat is not None and mol.HasSubstructMatch(pat)]
    return (len(matched) > 0), matched


def infer_source_family(source: str | None) -> str:
    """Classify a compound row's experimental library origin (`qhts_deck` vs `medchem_lit`)."""
    s = str(source or "").lower()
    if any(tok in s for tok in ("aid", "pubchem", "qhts", "ncgc", "mlpcn")):
        return "qhts_deck"
    if "chembl" in s or "lit" in s or "paper" in s:
        return "medchem_lit"
    return "unknown"


def evaluate_protein_blind_shortcut(
    panels_by_target: dict[str, list[dict[str, Any]]],
    *,
    shortcut_auc_threshold: float = 0.65,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Mandatory pre-fold Leave-One-Target-Out (LOTO) protein-blind ECFP4 shortcut diagnostic.

    Trains an L2 ECFP4 (2048-bit, r=2) LogisticRegression classifier strictly on ALL OTHER targets
    (removing any training molecule sharing an InChIKey connectivity block OR Bemis-Murcko scaffold
    with the held-out target) and predicts labels on the held-out target with ZERO protein information.

    If a ligand-only cross-target classifier achieves ROC-AUC > 0.65 (e.g., 0.785 when mixing ChEMBL
    med-chem positives against PubChem qHTS commercial-deck negatives), the panel has a severe
    library-origin shortcut and MUST be deconfounded before spending GPU hours.
    """
    shortcut_auc_threshold = validate_finite_float(
        shortcut_auc_threshold,
        field_name="shortcut_auc_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")
    target_ids = sorted(panels_by_target.keys())
    per_target: dict[str, Any] = {}
    aucs: list[float] = []

    # Precompute fingerprints, connectivity blocks, and Murcko scaffolds once per target
    prepared: dict[str, dict[str, Any]] = {}
    for tid in target_ids:
        rows = panels_by_target[tid]
        smiles = [str(r["smiles"]) for r in rows]
        y = np.asarray(
            [
                _parse_strict_binary_label(r.get("label"), context=f"target {tid} row {i + 1}")
                for i, r in enumerate(rows)
            ],
            dtype=int,
        )
        conns = []
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi)
            key = Chem.MolToInchiKey(mol) if mol is not None else ""
            if not key:
                raise ValueError(f"Cannot determine connectivity for target {tid}: {smi!r}")
            conns.append(key.split("-")[0])
        scafs = [murcko_scaffold_smiles(s) for s in smiles]
        src_fams = [str(r.get("source_family") or infer_source_family(r.get("source"))) for r in rows]
        x_bits = morgan_bit_matrix(smiles)
        prepared[tid] = {
            "smiles": smiles,
            "y": y,
            "conns": conns,
            "scafs": scafs,
            "src_fams": src_fams,
            "x": x_bits,
        }

    for held_out in target_ids:
        ho = prepared[held_out]
        ho_conns = {c for c in ho["conns"] if c}
        ho_scafs = set(ho["scafs"])

        trn_x_list: list[np.ndarray] = []
        trn_y_list: list[np.ndarray] = []
        n_removed_overlap = 0

        for other in target_ids:
            if other == held_out:
                continue
            od = prepared[other]
            keep_idx: list[int] = []
            for idx, (c, sc) in enumerate(zip(od["conns"], od["scafs"], strict=True)):
                if (c and c in ho_conns) or (sc in ho_scafs):
                    n_removed_overlap += 1
                    continue
                keep_idx.append(idx)
            if keep_idx:
                trn_x_list.append(od["x"][keep_idx])
                trn_y_list.append(od["y"][keep_idx])

        # Source-family contingency breakdown
        src_breakdown: dict[str, dict[str, int]] = {}
        for fam, lbl in zip(ho["src_fams"], ho["y"].tolist(), strict=True):
            b = src_breakdown.setdefault(fam, {"pos": 0, "neg": 0})
            if lbl == 1:
                b["pos"] += 1
            else:
                b["neg"] += 1

        y_trn = np.concatenate(trn_y_list) if trn_y_list else np.array([], dtype=int)
        if len(np.unique(y_trn)) < 2 or len(np.unique(ho["y"])) < 2:
            per_target[held_out] = {
                "n_pos": int(np.sum(ho["y"] == 1)),
                "n_neg": int(np.sum(ho["y"] == 0)),
                "train_molecules_used": 0,
                "train_molecules_removed_for_overlap": n_removed_overlap,
                "roc_auc": None,
                "shortcut_warning": False,
                "source_family_breakdown": src_breakdown,
                "note": "LOTO requires both classes in training and test after overlap removal.",
            }
            continue

        x_trn = np.vstack(trn_x_list)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(x_trn, y_trn)
        scores = clf.predict_proba(ho["x"])[:, 1]
        roc = bootstrap_roc_auc_ci(ho["y"], scores, n_boot=n_boot, seed=seed)
        est = float(roc.estimate) if roc.estimate is not None else float("nan")
        if np.isfinite(est):
            aucs.append(est)
        per_target[held_out] = {
            "n_pos": int(np.sum(ho["y"] == 1)),
            "n_neg": int(np.sum(ho["y"] == 0)),
            "train_molecules_used": len(y_trn),
            "train_molecules_removed_for_overlap": n_removed_overlap,
            "roc_auc": roc.model_dump(),
            "shortcut_warning": bool(np.isfinite(est) and est > shortcut_auc_threshold),
            "source_family_breakdown": src_breakdown,
        }

    mean_auc = round(float(np.mean(aucs)), 4) if aucs else None
    return {
        "method": "leave_one_target_out_ecfp4_logreg_zero_scaffold_overlap",
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "available": bool(aucs) and len(aucs) == len(target_ids),
        "mean_protein_blind_roc_auc": mean_auc,
        "any_shortcut_warning": any(v.get("shortcut_warning") for v in per_target.values()),
        "per_target": per_target,
    }


_FROZEN_REFERENCE_DESIGNS: tuple[str, ...] = (
    "P30305_design.json",
    "Q96KQ7_design.json",
    "P27695_design.json",
    "P00338_design.json",
)


def score_with_frozen_reference_shortcut_detector(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    shortcut_auc_threshold: float = 0.62,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score a single-target benchmark against the bundled frozen 4-target mixed-source reference classifier.

    Removes any reference training molecule sharing an InChIKey connectivity block or Bemis-Murcko scaffold
    with the query benchmark so the score purely reflects medchem-vs-qHTS library-origin separability.
    """
    shortcut_auc_threshold = validate_finite_float(
        shortcut_auc_threshold,
        field_name="shortcut_auc_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")
    if len(smiles_list) != len(y_true):
        raise ValueError(
            f"smiles_list and y_true must have identical length, got {len(smiles_list)} and {len(y_true)}."
        )
    y_parsed = [
        _parse_strict_binary_label(lbl, context=f"y_true[{i}]")
        for i, lbl in enumerate(y_true)
    ]
    bdir = resolve_benchmarks_dir()
    if bdir is None:
        return {
            "method": "frozen_4target_mixed_source_ecfp4_logreg",
            "available": False,
            "roc_auc": None,
            "shortcut_warning": False,
            "note": "Bundled reference benchmark designs not found.",
        }

    q_scafs = {murcko_scaffold_smiles(s) for s in smiles_list}
    q_conns: set[str] = set()
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            q_conns.add(Chem.MolToInchiKey(mol).split("-")[0])

    trn_smiles: list[str] = []
    trn_y: list[int] = []
    removed = 0
    for fn in _FROZEN_REFERENCE_DESIGNS:
        p = bdir / fn
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        for comp in (doc.get("regime_a") or {}).get("compounds") or []:
            csmi = str(comp.get("smiles") or "")
            cik = str(comp.get("inchikey") or "").split("-")[0]
            cscaf = murcko_scaffold_smiles(csmi)
            if (cik and cik in q_conns) or (cscaf in q_scafs):
                removed += 1
                continue
            trn_smiles.append(csmi)
            trn_y.append(int(comp["label"]))

    if len(set(trn_y)) < 2 or len(set(y_parsed)) < 2:
        return {
            "method": "frozen_4target_mixed_source_ecfp4_logreg",
            "available": False,
            "roc_auc": None,
            "shortcut_warning": False,
            "note": "Insufficient class diversity to evaluate frozen reference detector.",
        }

    x_trn = morgan_bit_matrix(trn_smiles)
    y_trn = np.asarray(trn_y, dtype=int)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    clf.fit(x_trn, y_trn)

    x_q = morgan_bit_matrix(smiles_list)
    scores = clf.predict_proba(x_q)[:, 1]
    roc = bootstrap_roc_auc_ci(y_parsed, scores, n_boot=n_boot, seed=seed)
    est = float(roc.estimate) if roc.estimate is not None else float("nan")
    return {
        "method": "frozen_4target_mixed_source_ecfp4_logreg",
        "available": True,
        "train_molecules_used": len(trn_y),
        "train_molecules_removed_for_overlap": removed,
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "roc_auc": roc.model_dump(),
        "shortcut_warning": bool(np.isfinite(est) and est > shortcut_auc_threshold),
    }


def _safe_scaffold_cv(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    y_int = [int(v) for v in y_true]
    n_pos = sum(1 for v in y_int if v == 1)
    n_neg = sum(1 for v in y_int if v == 0)
    n_scafs = len({murcko_scaffold_smiles(s) for s in smiles_list})
    n_folds = min(5, n_scafs, n_pos, n_neg)
    if n_folds < 2:
        return {
            "n_folds": 0,
            "zero_scaffold_leakage_verified": True,
            "unique_scaffolds": n_scafs,
            "ecfp4_logreg": {"roc_auc": {"estimate": None, "ci_low": None, "ci_high": None}},
            "note": "Fewer than 2 positives, negatives, or unique scaffolds for scaffold-split CV.",
        }
    return evaluate_scaffold_split_ecfp4_baselines(
        smiles_list, y_int, n_folds=n_folds, n_boot=n_boot, seed=seed
    )


def _extract_row_reference_tokens(
    row: dict[str, Any],
    keys: tuple[str, ...],
    *,
    allow_comma_semicolon_split: bool = False,
) -> list[str]:
    tokens: list[str] = []
    for key in keys:
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, (list, tuple, set)):
            items = [str(x).strip() for x in raw if x is not None and str(x).strip()]
        else:
            text = str(raw).strip()
            if not text:
                continue
            normalized_sep = text.replace("|", " ")
            if allow_comma_semicolon_split:
                normalized_sep = normalized_sep.replace(";", " ").replace(",", " ")
            items = [tok for tok in normalized_sep.split() if tok]
        for item in items:
            if item not in tokens:
                tokens.append(item)
    return tokens


def check_benchmark_shortcuts(
    rows: Sequence[dict[str, Any]],
    *,
    shortcut_auc_threshold: float = 0.62,
    prop_null_tol: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
    check_literature: bool = False,
    cache: LitmusCache | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Standalone zero-GPU benchmark shortcut linter for active/inactive SMILES datasets.

    Runs:
    1. Univariate physicochemical property null checks (MW, cLogP, TPSA, HBD, HBA, RotB with 95% CIs).
    2. Within-dataset Murcko-scaffold-split 5-fold CV ECFP4 baselines (zero scaffold overlap).
    3. Protein-blind ECFP4 shortcut check:
       - Leave-One-Target-Out (LOTO) when >= 2 targets are supplied via `target`.
       - Frozen 4-target mixed-source library-origin reference detector when single-target.
    4. Independent per-sub-arm evaluation when `group` values are provided (catching Simpson's Paradox
       sub-arm shortcuts that cancel out in aggregate).
    """
    shortcut_auc_threshold = validate_finite_float(
        shortcut_auc_threshold,
        field_name="shortcut_auc_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    prop_null_tol = validate_finite_float(
        prop_null_tol,
        field_name="prop_null_tol",
        min_value=0.0,
        max_value=0.5,
    )
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")

    clean_rows = list(rows)
    required = [k for k in ("target", "group") if any(k in r for r in clean_rows)]
    y_all: list[int] = []
    for i, row in enumerate(clean_rows, 1):
        smi = str(row.get("smiles") or "").strip()
        if not smi or Chem.MolFromSmiles(smi) is None:
            raise ValueError(f"Missing or invalid SMILES in data row {i}.")
        y_all.append(_parse_strict_binary_label(row.get("label"), context=f"data row {i}"))
        for k in required:
            if not str(row.get(k) or "").strip():
                raise ValueError(f"Missing {k} in data row {i}.")
    smiles_all = [str(r["smiles"]).strip() for r in clean_rows]
    n_pos = sum(1 for v in y_all if v == 1)
    n_neg = sum(1 for v in y_all if v == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Benchmark requires both active (1) and inactive (0) rows (got pos={n_pos}, neg={n_neg}).")

    warnings: list[str] = []

    prop_nulls = evaluate_property_null_checks(smiles_all, y_all, n_boot=n_boot, seed=seed)
    mw_est = prop_nulls["mw"].get("estimate")
    lp_est = prop_nulls["clogp"].get("estimate")
    prop_warning = False
    if mw_est is not None and abs(float(mw_est) - 0.50) > prop_null_tol:
        prop_warning = True
        warnings.append(
            f"MW property imbalance: univariate ROC-AUC={mw_est:.3f} outside [0.50 +/- {prop_null_tol:.2f}]."
        )
    if lp_est is not None and abs(float(lp_est) - 0.50) > prop_null_tol:
        prop_warning = True
        warnings.append(
            f"cLogP property imbalance: univariate ROC-AUC={lp_est:.3f} outside [0.50 +/- {prop_null_tol:.2f}]."
        )

    scaffold_cv = _safe_scaffold_cv(smiles_all, y_all, n_boot=n_boot, seed=seed)

    targets = [str(r.get("target") or "").strip() for r in clean_rows]
    distinct_targets = sorted({t for t in targets if t})
    if len(distinct_targets) >= 2:
        mode = "multi_target_loto"
        panels: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r, t in zip(clean_rows, targets, strict=True):
            if t:
                panels[t].append(r)
        pb_res = evaluate_protein_blind_shortcut(
            dict(panels), shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
        )
        pb_warning = bool(pb_res.get("any_shortcut_warning"))
        if pb_warning:
            warnings.append(
                f"Multi-target LOTO protein-blind ECFP4 shortcut detected (mean ROC-AUC={pb_res.get('mean_protein_blind_roc_auc')}, cap={shortcut_auc_threshold:.2f})."
            )
    else:
        mode = "single_target_frozen_reference"
        pb_res = score_with_frozen_reference_shortcut_detector(
            smiles_all, y_all, shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
        )
        pb_warning = bool(pb_res.get("shortcut_warning"))
        if pb_warning:
            pb_est = (pb_res.get("roc_auc") or {}).get("estimate")
            warnings.append(
                f"Single-target frozen protein-blind library-origin shortcut detected (ROC-AUC={pb_est}, cap={shortcut_auc_threshold:.2f})."
            )

    evaluable = bool(pb_res.get("available"))
    if not evaluable:
        warnings.append("Protein-blind check unavailable for one or more targets. See protein_blind.")

    # Sub-arm / group breakdown (catches Simpson's Paradox shortcuts hiding inside an aggregate!)
    groups = [str(r.get("group") or "").strip() for r in clean_rows]
    distinct_groups = sorted({g for g in groups if g})
    sub_arms: dict[str, Any] = {}
    sub_arm_warning = False
    for grp in distinct_groups:
        g_rows = [r for r, g in zip(clean_rows, groups, strict=True) if g == grp]
        g_smis = [str(r["smiles"]).strip() for r in g_rows]
        g_y = [
            _parse_strict_binary_label(r.get("label"), context=f"sub-arm {grp} row {i + 1}")
            for i, r in enumerate(g_rows)
        ]
        g_pos = sum(1 for v in g_y if v == 1)
        g_neg = sum(1 for v in g_y if v == 0)
        if g_pos == 0 or g_neg == 0:
            sub_arms[grp] = {
                "n": len(g_rows),
                "n_pos": g_pos,
                "n_neg": g_neg,
                "shortcut_warning": True,
                "note": "Single-class sub-arm (source/group perfectly separates labels!).",
            }
            sub_arm_warning = True
            warnings.append(f"Sub-arm '{grp}' contains only one class (pos={g_pos}, neg={g_neg}) — complete group confounding!")
            continue

        g_props = evaluate_property_null_checks(g_smis, g_y, n_boot=n_boot, seed=seed)
        g_mw = g_props["mw"].get("estimate")
        g_lp = g_props["clogp"].get("estimate")
        g_prop_warn = bool(
            (g_mw is not None and abs(float(g_mw) - 0.50) > prop_null_tol)
            or (g_lp is not None and abs(float(g_lp) - 0.50) > prop_null_tol)
        )
        g_scaf = _safe_scaffold_cv(g_smis, g_y, n_boot=n_boot, seed=seed)
        g_targets = sorted({str(r.get("target") or "").strip() for r in g_rows if str(r.get("target") or "").strip()})
        if len(g_targets) >= 2:
            g_panels: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in g_rows:
                gt = str(r.get("target") or "").strip()
                if gt:
                    g_panels[gt].append(r)
            g_pb = evaluate_protein_blind_shortcut(
                dict(g_panels), shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
            )
            g_pb_warn = bool(g_pb.get("any_shortcut_warning"))
        else:
            g_pb = score_with_frozen_reference_shortcut_detector(
                g_smis, g_y, shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
            )
            g_pb_warn = bool(g_pb.get("shortcut_warning"))

        if not g_pb.get("available"):
            evaluable = False
            warnings.append(f"Sub-arm '{grp}' has an unavailable protein-blind check.")
        g_warn = g_prop_warn or g_pb_warn or not g_pb.get("available")
        if g_warn:
            sub_arm_warning = True
            warnings.append(
                f"Sub-arm '{grp}' shortcut warning (MW={g_mw}, cLogP={g_lp}, protein_blind_warning={g_pb_warn})."
            )
        sub_arms[grp] = {
            "n": len(g_rows),
            "n_pos": g_pos,
            "n_neg": g_neg,
            "property_null_checks": g_props,
            "property_null_warning": g_prop_warn,
            "scaffold_split_ecfp4_roc_auc": (g_scaf.get("ecfp4_logreg") or {}).get("roc_auc"),
            "protein_blind": g_pb,
            "shortcut_warning": g_warn,
        }

    lit_warning = False
    literature_flags: dict[str, Any] | None = None
    if check_literature:
        from litmus_bio.audit.literature import audit_literature

        row_dois: list[str] = []
        row_pmids: list[str] = []
        for r in clean_rows:
            for d_tok in _extract_row_reference_tokens(
                r, ("doi", "dois", "reference_doi", "paper_doi")
            ):
                if d_tok not in row_dois:
                    row_dois.append(d_tok)
            for p_tok in _extract_row_reference_tokens(
                r, ("pmid", "pmids", "pubmed_id"), allow_comma_semicolon_split=True
            ):
                if p_tok not in row_pmids:
                    row_pmids.append(p_tok)

        lit_report = audit_literature(
            dois=row_dois, pmids=row_pmids, cache=cache, client=client
        )
        flagged_papers = [p for p in lit_report.papers if p.status != "CLEAN_NO_FLAGS"]
        lit_warning = bool(
            lit_report.retracted_count > 0
            or lit_report.expression_of_concern_count > 0
            or lit_report.pubpeer_flagged_count > 0
            or lit_report.misidentified_cell_line_count > 0
            or lit_report.forensic_anomaly_count > 0
            or not lit_report.coverage.complete
        )
        if lit_report.retracted_count > 0:
            warnings.append(
                f"Backing literature notice: {lit_report.retracted_count} retracted paper(s) "
                "detected in benchmark references."
            )
        if lit_report.expression_of_concern_count > 0:
            warnings.append(
                f"Backing literature notice: {lit_report.expression_of_concern_count} paper(s) "
                "carry an expression of concern."
            )
        if lit_report.pubpeer_flagged_count > 0:
            warnings.append(
                f"Backing literature notice: {lit_report.pubpeer_flagged_count} paper(s) have "
                "active PubPeer commentary requiring primary-data review."
            )
        if not lit_report.coverage.complete:
            warnings.append(
                "Backing literature check had incomplete coverage; verify failed reference queries."
            )
        literature_flags = {
            "checked": True,
            "literature_warning": lit_warning,
            "total_unique_papers": lit_report.total_unique_papers,
            "retracted_count": lit_report.retracted_count,
            "expression_of_concern_count": lit_report.expression_of_concern_count,
            "pubpeer_flagged_count": lit_report.pubpeer_flagged_count,
            "misidentified_cell_line_count": lit_report.misidentified_cell_line_count,
            "forensic_anomaly_count": lit_report.forensic_anomaly_count,
            "flagged_dois": [p.doi for p in flagged_papers if p.doi],
            "flagged_pmids": [p.pmid for p in flagged_papers if p.pmid],
            "coverage_complete": lit_report.coverage.complete,
            "report": lit_report.model_dump(),
        }


    pains_balance = evaluate_pains_class_imbalance(smiles_all, y_all)
    if pains_balance.warning:
        warnings.append(
            f"PAINS class-imbalance warning (non-deleting): actives={pains_balance.pains_pos_count}/{pains_balance.n_pos} "
            f"({pains_balance.pains_pos_rate:.1%}) vs inactives={pains_balance.pains_neg_count}/{pains_balance.n_neg} "
            f"({pains_balance.pains_neg_rate:.1%}), rate_diff={pains_balance.rate_diff:+.3f}, "
            f"Fisher exact p={pains_balance.fisher_exact_p:.4f}."
        )


    result_payload: dict[str, Any] = {
        "mode": mode,
        "n_compounds": len(clean_rows),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "targets": distinct_targets,
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "prop_null_tol": prop_null_tol,
        "evaluable": evaluable,
        "shortcut_warning": bool(
            not evaluable
            or prop_warning
            or pb_warning
            or sub_arm_warning
            or lit_warning
            or pains_balance.warning
        ),
        "property_null_warning": prop_warning,
        "protein_blind_warning": pb_warning,
        "sub_arm_shortcut_warning": sub_arm_warning,
        "pains_class_balance_warning": pains_balance.warning,
        "warnings": warnings,
        "property_null_checks": prop_nulls,
        "pains_class_balance": pains_balance.model_dump(),
        "scaffold_split_ecfp4": {
            "n_folds": scaffold_cv.get("n_folds"),
            "unique_scaffolds": scaffold_cv.get("unique_scaffolds"),
            "zero_scaffold_leakage_verified": scaffold_cv.get("zero_scaffold_leakage_verified"),
            "ecfp4_logreg_roc_auc": (scaffold_cv.get("ecfp4_logreg") or {}).get("roc_auc"),
            "ecfp4_1nn_roc_auc": (scaffold_cv.get("ecfp4_1nn_tanimoto") or {}).get("roc_auc"),
        },
        "protein_blind": pb_res,
        "sub_arms": sub_arms,
    }
    if literature_flags is not None:
        result_payload["literature_flags"] = literature_flags
    return result_payload


def stratify_by_pdb_similarity(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    model_scores: Sequence[float],
    uniprot_id: str,
    *,
    sim_threshold: float = 0.40,
    cutoff_date: str = BOLTZ2_PDB_CUTOFF_DATE,
    n_boot: int = 2000,
    seed: int = 42,
    cache: LitmusCache | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Compute exact pre-cutoff PDB identity and max Morgan r=2 Tanimoto, stratifying ROC-AUC."""
    uid = str(uniprot_id or "").strip().upper()
    if not uid:
        raise ValueError("uniprot_id must be a non-empty UniProt accession.")
    cutoff_date = validate_iso_date(cutoff_date, field_name="cutoff_date")
    sim_threshold = validate_finite_float(
        sim_threshold,
        field_name="sim_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    n_boot = _validate_int_param(n_boot, field_name="n_boot", min_value=1)
    seed = _validate_int_param(seed, field_name="seed")

    if not (len(smiles_list) == len(y_true) == len(model_scores)):
        raise ValueError(
            "smiles_list, y_true, and model_scores must have equal length "
            f"(got {len(smiles_list)}, {len(y_true)}, {len(model_scores)})."
        )

    y_parsed: list[int] = [
        _parse_strict_binary_label(lbl, context=f"y_true[{i}]")
        for i, lbl in enumerate(y_true)
    ]
    scores_parsed: list[float] = []
    for i, sc in enumerate(model_scores):
        if isinstance(sc, (bool, np.bool_, np.ndarray)):
            raise ValueError(f"Invalid score at model_scores[{i}]: {sc!r}.")  # noqa: TRY004
        try:
            fsc = float(sc)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid numeric score at model_scores[{i}]: {sc!r}.") from exc
        if math.isinf(fsc):
            raise ValueError(f"Infinite score at model_scores[{i}]: {sc!r}.")
        scores_parsed.append(fsc)

    query_meta: list[tuple[Any, str, int]] = []
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi.strip():
            raise ValueError(f"Empty or invalid SMILES at index {i}: {smi!r}.")
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi!r}.")
        try:
            p_mol, p_smi, p_ik, _ = standardize_single_api_parent(smi.strip())
            fp = morgan_fp(p_smi)
            n_ha = int(p_mol.GetNumHeavyAtoms())
        except ValueError:
            p_smi = Chem.MolToSmiles(mol, canonical=True)
            p_ik = (Chem.MolToInchiKey(mol) or "").upper()
            fp = morgan_fp(p_smi)
            n_ha = int(mol.GetNumHeavyAtoms())
        if fp is None:
            raise ValueError(f"Could not compute Morgan fingerprint at index {i}: {smi!r}.")
        query_meta.append((fp, p_ik, n_ha))

    pdb_info = fetch_pre_cutoff_pdb_ligands(
        uid, cutoff_date=cutoff_date, cache=cache, client=client
    )
    errors = list(pdb_info.get("errors") or [])
    unresolved = list(pdb_info.get("unresolved_pre_cutoff_ligands") or [])
    coverage_complete = (len(errors) == 0 and len(unresolved) == 0)

    # Index exact pre-cutoff InChIKeys before <8 heavy-atom or non-drug filtering
    exact_iks: set[str] = set()
    for item in (
        *(pdb_info.get("pre_cutoff_exact_ligands") or []),
        *(pdb_info.get("pre_cutoff_ligands") or []),
    ):
        if not isinstance(item, Mapping):
            coverage_complete = False
            errors.append(
                {
                    "source": "rcsb_graphql",
                    "endpoint": uid,
                    "error": "malformed_pre_cutoff_ligand_row",
                }
            )
            continue
        rsmi = item.get("smiles")
        smi_bad = False
        if rsmi is not None and not isinstance(rsmi, str):
            smi_bad = True
        elif isinstance(rsmi, str) and rsmi.strip():
            try:
                _, _, rik, _ = standardize_single_api_parent(rsmi.strip())
                rik_s = (rik or "").strip().upper()
                if _INCHIKEY_RE.fullmatch(rik_s):
                    exact_iks.add(rik_s)
                    continue
            except ValueError:
                rmol, derived_ik = _parse_smiles_with_inchikey(rsmi.strip())
                if rmol is not None and derived_ik is not None:
                    exact_iks.add(derived_ik)
                    continue
                smi_bad = True
            else:
                smi_bad = True
        raw_ik = item.get("inchikey")
        raw_ik_s = raw_ik.strip().upper() if isinstance(raw_ik, str) else ""
        if raw_ik_s and _INCHIKEY_RE.fullmatch(raw_ik_s):
            exact_iks.add(raw_ik_s)
        else:
            coverage_complete = False
            pid = str(item.get("pdb_id") or "").strip().upper()
            cid = str(item.get("comp_id") or "").strip().upper()
            errors.append(
                {
                    "source": "rcsb_graphql",
                    "endpoint": f"{uid}:{pid}:{cid}",
                    "error": (
                        "unparseable_pre_cutoff_exact_ligand_smiles"
                        if smi_bad
                        else "missing_or_invalid_exact_reference_structure"
                    ),
                }
            )
    for item in unresolved:
        if not isinstance(item, Mapping):
            continue
        raw_ik = item.get("inchikey")
        raw_ik_s = raw_ik.strip().upper() if isinstance(raw_ik, str) else ""
        if raw_ik_s and _INCHIKEY_RE.fullmatch(raw_ik_s):
            exact_iks.add(raw_ik_s)

    ref_fps: list[Any] = []
    for item in pdb_info.get("pre_cutoff_ligands") or []:
        if not isinstance(item, Mapping):
            continue
        rsmi = item.get("smiles")
        fp = morgan_fp(rsmi.strip()) if isinstance(rsmi, str) and rsmi.strip() else None
        if fp is None:
            coverage_complete = False
            pid = str(item.get("pdb_id") or "").strip().upper()
            cid = str(item.get("comp_id") or "").strip().upper()
            errors.append(
                {
                    "source": "rcsb_graphql",
                    "endpoint": f"{uid}:{pid}:{cid}",
                    "error": "unparseable_pre_cutoff_ligand_smiles",
                }
            )
        else:
            ref_fps.append(fp)

    max_sims: list[float] = []
    novel_flags: list[bool] = []
    sim_flags: list[bool] = []
    unresolved_flags: list[bool] = []
    ood_flags: list[bool] = []

    for fp, p_ik, n_ha in query_meta:
        if p_ik and p_ik in exact_iks:
            max_sims.append(1.0)
            sim_flags.append(True)
            novel_flags.append(False)
            unresolved_flags.append(False)
            ood_flags.append(False)
            continue

        sim_val = (
            round(float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))), 4)
            if ref_fps
            else 0.0
        )
        max_sims.append(sim_val)
        if n_ha < _MIN_SIMILARITY_HEAVY_ATOMS:
            sim_flags.append(False)
            novel_flags.append(False)
            if coverage_complete:
                unresolved_flags.append(False)
                ood_flags.append(True)
            else:
                unresolved_flags.append(True)
                ood_flags.append(False)
        elif sim_val >= sim_threshold:
            sim_flags.append(True)
            novel_flags.append(False)
            unresolved_flags.append(False)
            ood_flags.append(False)
        elif not coverage_complete:
            sim_flags.append(False)
            novel_flags.append(False)
            unresolved_flags.append(True)
            ood_flags.append(False)
        else:
            sim_flags.append(False)
            novel_flags.append(True)
            unresolved_flags.append(False)
            ood_flags.append(False)

    y = np.asarray(y_parsed, dtype=int)
    s = np.asarray(scores_parsed, dtype=float)
    novel_mask = np.asarray(novel_flags, dtype=bool)
    sim_mask = np.asarray(sim_flags, dtype=bool)
    unresolved_mask = np.asarray(unresolved_flags, dtype=bool)
    ood_mask = np.asarray(ood_flags, dtype=bool)

    def _subset_summary(mask: np.ndarray) -> dict[str, Any]:
        ci: MetricCI = bootstrap_roc_auc_ci(y[mask], s[mask], n_boot=n_boot, seed=seed)
        return {
            "count": int(np.sum(mask)),
            "n_pos": int(np.sum(y[mask] == 1)),
            "n_neg": int(np.sum(y[mask] == 0)),
            "roc_auc": ci.model_dump(),
        }

    return {
        "uniprot_id": uid,
        "cutoff_date": cutoff_date,
        "sim_threshold": sim_threshold,
        "coverage_complete": coverage_complete,
        "errors": errors,
        "n_unresolved_pre_cutoff_ligands": len(unresolved),
        "n_pre_cutoff_pdb_ligands": len(pdb_info.get("pre_cutoff_ligands") or []),
        "n_post_cutoff_pdb_ligands": len(pdb_info.get("post_cutoff_ligands") or []),
        "max_pdb_tanimoto_per_compound": max_sims,
        "novel_scaffold_subset": _subset_summary(novel_mask),
        "pdb_similar_subset": _subset_summary(sim_mask),
        "unresolved_subset": _subset_summary(unresolved_mask),
        "out_of_domain_small_subset": _subset_summary(ood_mask),
    }
