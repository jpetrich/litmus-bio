"""Reusable 3-regime dataset builder & evaluator for litmus-bio discrimination benchmarks.

Constructs scientifically rigorous, leak-free benchmark cohorts for any human protein target:
- Regime A: Property-matched, scaffold-distinct actives vs clean primary-screen inactives,
  enforcing univariate MW and cLogP null ROC-AUCs strictly inside [0.47, 0.55] BEFORE folding.
- Regime B: Experimental activity-cliff matched molecular pairs (Morgan r=2 Tanimoto >= 0.50)
  mined via PubChem fastsimilarity_2d intersected against raw primary-screen Curve-Class-4 inactives.
- Regime C: Holo vs Apo paired ablation + potency Spearman rho against confirmatory AC50/IC50s.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rdkit import DataStructs

from litmus_bio.benchmark.baselines import (
    compute_physchem_descriptors,
    evaluate_property_null_checks,
    evaluate_scaffold_split_ecfp4_baselines,
    morgan_fp,
    murcko_scaffold_smiles,
    stratify_by_pdb_similarity,
)
from litmus_bio.benchmark.stats import (
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
    bootstrap_spearman_ci,
    evaluate_mmp_pairs,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.descriptors import estimate_charge_state_ph74
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.config import (
    CHEMBL_BASE,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    PUBCHEM_BASE,
    http_get_json_resilient,
    http_post_form_json_resilient,
)


def load_aid_cid_map(gz_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Load a cached `aid_<N>_by_cid.json.gz` PubChem BioAssay CID -> records map."""
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {int(k): v for k, v in raw.items()}


def extract_clean_inactive_cids(aid_map: dict[int, list[dict[str, Any]]]) -> set[int]:
    """Return CIDs where EVERY sample in the primary qHTS assay was strictly 'Inactive'."""
    out: set[int] = set()
    for cid, recs in aid_map.items():
        if not recs:
            continue
        outcomes = {str(r.get("outcome") or "").strip().lower() for r in recs}
        if outcomes == {"inactive"}:
            out.add(cid)
    return out


def extract_confirmed_active_cids(
    aid_map: dict[int, list[dict[str, Any]]],
    *,
    max_ac50_um: float = 25.0,
) -> dict[int, float | None]:
    """Return CID -> median AC50 (µM) for CIDs confirmed Active in a confirmatory AID."""
    out: dict[int, float | None] = {}
    for cid, recs in aid_map.items():
        act_recs = [r for r in recs if str(r.get("outcome") or "").strip().lower() == "active"]
        if not act_recs:
            continue
        ac50s = [float(r["ac50_um"]) for r in act_recs if r.get("ac50_um") is not None and float(r["ac50_um"]) > 0]
        med = float(np.median(ac50s)) if ac50s else None
        if med is not None and med > max_ac50_um:
            continue
        out[cid] = round(med, 4) if med is not None else None
    return out


def batch_fetch_pubchem_props(
    cids: list[int],
    *,
    cache: LitmusCache,
    batch_size: int = 120,
) -> dict[int, dict[str, Any]]:
    """Fetch canonical SMILES, InChIKey, and clean chemical-hygiene metadata for a list of CIDs."""
    results: dict[int, dict[str, Any]] = {}
    missing: list[int] = []

    for cid in dict.fromkeys(int(c) for c in cids):
        cached = cache.get_json("pubchem_cid_props_v1", str(cid))
        if cached is not None:
            if cached.get("valid"):
                results[cid] = cached
        else:
            missing.append(cid)

    if missing:
        with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
            for i in range(0, len(missing), batch_size):
                chunk = missing[i : i + batch_size]
                url = f"{PUBCHEM_BASE}/compound/cid/property/SMILES,ConnectivitySMILES,InChIKey,Title/JSON"
                res = http_post_form_json_resilient(
                    client,
                    url,
                    {"cid": ",".join(str(c) for c in chunk)},
                    retries=3,
                )
                found_cids: set[int] = set()
                if res.ok and res.data:
                    props = (res.data.get("PropertyTable") or {}).get("Properties") or []
                    for row in props:
                        cid = int(row["CID"])
                        found_cids.add(cid)
                        smi = row.get("SMILES") or row.get("CanonicalSMILES") or row.get("ConnectivitySMILES")
                        if not smi:
                            cache.set_json("pubchem_cid_props_v1", str(cid), {"valid": False})
                            continue
                        hyg = evaluate_chemical_hygiene(smi)
                        if not hyg.passed or not hyg.parent_canonical_smiles or not hyg.parent_inchikey:
                            cache.set_json(
                                "pubchem_cid_props_v1",
                                str(cid),
                                {"valid": False, "reasons": hyg.reasons},
                            )
                            continue
                        psmi = hyg.parent_canonical_smiles
                        desc = compute_physchem_descriptors(psmi)
                        try:
                            charge = estimate_charge_state_ph74(psmi)
                        except (ValueError, RuntimeError):
                            charge = "neutral"
                        entry = {
                            "valid": True,
                            "cid": cid,
                            "title": row.get("Title") or f"CID_{cid}",
                            "smiles": psmi,
                            "inchikey": hyg.parent_inchikey,
                            "conn": hyg.parent_inchikey.split("-")[0],
                            "scaffold": murcko_scaffold_smiles(psmi),
                            "charge": charge,
                            **desc,
                        }
                        cache.set_json("pubchem_cid_props_v1", str(cid), entry)
                        results[cid] = entry
                    # ONLY mark missing CIDs invalid on an actual HTTP 200 response (NEVER on HTTP 503/429/outage!)
                    for cid in chunk:
                        if cid not in found_cids:
                            cache.set_json("pubchem_cid_props_v1", str(cid), {"valid": False})
                elif res.status_code == 404:
                    for cid in chunk:
                        cache.set_json("pubchem_cid_props_v1", str(cid), {"valid": False})

    return results


def fetch_chembl_target_actives(
    uniprot_id: str,
    *,
    cache: LitmusCache,
    max_ic50_um: float = 20.0,
    max_records: int = 400,
) -> list[dict[str, Any]]:
    """Fetch clean single-API confirmed biochemical actives from ChEMBL for a UniProt target."""
    uid = uniprot_id.upper()
    cache_key = f"chembl_actives_v2:{uid}:{max_ic50_um}"
    cached = cache.get_json("benchmark_chembl", cache_key)
    if cached is not None:
        return list(cached)

    actives_by_ik: dict[str, dict[str, Any]] = {}
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        t_url = f"{CHEMBL_BASE}/target.json?target_components__accession={uid}&limit=20"
        tr = http_get_json_resilient(client, t_url, retries=3)
        if not tr.ok or not tr.data:
            return []
        target_ids = [
            t["target_chembl_id"]
            for t in tr.data.get("targets") or []
            if t.get("target_type") == "SINGLE PROTEIN"
        ]
        for tid in target_ids:
            offset = 0
            while offset < max_records:
                a_url = (
                    f"{CHEMBL_BASE}/activity.json?target_chembl_id={tid}"
                    f"&standard_type__in=IC50,Ki,Kd,EC50&standard_units=nM"
                    f"&standard_value__lte={int(max_ic50_um * 1000)}&limit=100&offset={offset}"
                )
                ar = http_get_json_resilient(client, a_url, retries=3)
                if not ar.ok or not ar.data:
                    break
                acts = ar.data.get("activities") or []
                if not acts:
                    break
                for a in acts:
                    if a.get("standard_relation") not in ("=", "<", "<="):
                        continue
                    if a.get("assay_type") not in ("B", "F"):
                        continue
                    smi = a.get("canonical_smiles")
                    val_nm = a.get("standard_value")
                    if not smi or val_nm is None:
                        continue
                    try:
                        ac50_um = float(val_nm) / 1000.0
                    except (ValueError, TypeError):
                        continue
                    if ac50_um <= 0 or ac50_um > max_ic50_um:
                        continue
                    hyg = evaluate_chemical_hygiene(smi)
                    if not hyg.passed or not hyg.parent_canonical_smiles or not hyg.parent_inchikey:
                        continue
                    ik = hyg.parent_inchikey
                    psmi = hyg.parent_canonical_smiles
                    desc = compute_physchem_descriptors(psmi)
                    if not (150.0 <= desc["mw"] <= 600.0):
                        continue
                    try:
                        charge = estimate_charge_state_ph74(psmi)
                    except (ValueError, RuntimeError):
                        charge = "neutral"
                    prev = actives_by_ik.get(ik)
                    if prev is None or ac50_um < prev["ac50_um"]:
                        actives_by_ik[ik] = {
                            "chembl_id": a.get("molecule_chembl_id"),
                            "cid": None,
                            "label_name": a.get("molecule_pref_name") or a.get("molecule_chembl_id") or ik[:14],
                            "smiles": psmi,
                            "inchikey": ik,
                            "conn": ik.split("-")[0],
                            "scaffold": murcko_scaffold_smiles(psmi),
                            "charge": charge,
                            "ac50_um": round(ac50_um, 5),
                            "standard_type": a.get("standard_type"),
                            "source_assay_id": str(a.get("assay_chembl_id") or tid),
                            "source": f"chembl:{tid}:{a.get('assay_chembl_id') or ''}",
                            **desc,
                        }
                offset += len(acts)
                if not (ar.data.get("page_meta") or {}).get("next"):
                    break

    out = sorted(actives_by_ik.values(), key=lambda x: (x["ac50_um"], x["inchikey"]))
    cache.set_json("benchmark_chembl", cache_key, out)
    return out


def fetch_pubchem_similar_cids(
    cid: int,
    *,
    cache: LitmusCache,
    threshold: int = 65,
    max_records: int = 400,
) -> list[int]:
    """Query PubChem fastsimilarity_2d for structural neighbors of a CID (cached)."""
    ck = f"sim2d:{cid}:{threshold}:{max_records}"
    cached = cache.get_json("pubchem_sim2d_v1", ck)
    if cached is not None:
        return [int(x) for x in cached]

    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        url = (
            f"{PUBCHEM_BASE}/compound/fastsimilarity_2d/cid/{cid}/cids/JSON"
            f"?Threshold={threshold}&MaxRecords={max_records}"
        )
        res = http_get_json_resilient(client, url, retries=2)
        if res.ok and res.data:
            cids = [int(x) for x in (res.data.get("IdentifierList") or {}).get("CID") or []]
        else:
            cids = []
    cache.set_json("pubchem_sim2d_v1", ck, cids)
    return cids


def select_regime_a_property_matched(
    active_pool: list[dict[str, Any]],
    inactive_pool: list[dict[str, Any]],
    *,
    n_actives: int = 30,
    inactives_per_active: int = 2,
    max_tanimoto: float = 0.35,
    mw_tol: float = 20.0,
    clogp_tol: float = 0.75,
    null_auc_bounds: tuple[float, float] = (0.47, 0.55),
) -> dict[str, Any]:
    """Select scaffold-distinct actives + property-matched clean inactives with strict null-AUC verification."""
    # Precompute fingerprints & deduplicate by connectivity block
    act_fps: list[tuple[dict[str, Any], Any]] = []
    seen_act_conn: set[str] = set()
    for a in active_pool:
        conn = a["inchikey"].split("-")[0]
        if conn in seen_act_conn:
            continue
        if not (150.0 <= a["mw"] <= 550.0):
            continue
        fp = morgan_fp(a["smiles"])
        if fp is None:
            continue
        seen_act_conn.add(conn)
        act_fps.append((a, fp))

    inact_fps: list[tuple[dict[str, Any], Any]] = []
    seen_inact_conn: set[str] = set()
    for d in inactive_pool:
        conn = d["inchikey"].split("-")[0]
        if conn in seen_inact_conn or conn in seen_act_conn:
            continue
        fp = morgan_fp(d["smiles"])
        if fp is None:
            continue
        seen_inact_conn.add(conn)
        inact_fps.append((d, fp))

    # 1. Select up to n_actives scaffold-diverse actives (pairwise Tanimoto < max_tanimoto)
    #    requiring at least `inactives_per_active` property-matched inactives available!
    selected_acts: list[dict[str, Any]] = []
    selected_act_fps: list[Any] = []
    selected_inacts: list[dict[str, Any]] = []
    selected_inact_fps: list[Any] = []
    used_inact_conns: set[str] = set()

    # Keep candidate backup inactives per selected active for null-AUC balancing
    candidate_decoy_lists: list[list[tuple[dict[str, Any], Any]]] = []

    for a, fp_a in act_fps:
        if len(selected_acts) >= n_actives:
            break
        if selected_act_fps and max(DataStructs.BulkTanimotoSimilarity(fp_a, selected_act_fps)) >= max_tanimoto:
            continue
        if selected_inact_fps and max(DataStructs.BulkTanimotoSimilarity(fp_a, selected_inact_fps)) >= max_tanimoto:
            continue

        # Find all property-matched, charge-matched, scaffold-distinct inactives for this active
        matches: list[tuple[float, dict[str, Any], Any]] = []
        all_existing_fps = selected_act_fps + [fp_a] + selected_inact_fps
        for d, fp_d in inact_fps:
            d_conn = d["inchikey"].split("-")[0]
            if d_conn in used_inact_conns:
                continue
            if d["charge"] != a["charge"]:
                continue
            dmw = abs(d["mw"] - a["mw"])
            dlp = abs(d["clogp"] - a["clogp"])
            if dmw > mw_tol or dlp > clogp_tol:
                continue
            if max(DataStructs.BulkTanimotoSimilarity(fp_d, all_existing_fps)) >= max_tanimoto:
                continue
            score = (dmw / mw_tol) + (dlp / clogp_tol)
            matches.append((score, d, fp_d))

        if len(matches) < inactives_per_active:
            continue

        matches.sort(key=lambda x: x[0])
        chosen_for_a: list[tuple[dict[str, Any], Any]] = []
        backup_for_a: list[tuple[dict[str, Any], Any]] = []
        for _sc, d, fp_d in matches:
            if len(chosen_for_a) < inactives_per_active:
                if chosen_for_a and max(
                    DataStructs.BulkTanimotoSimilarity(fp_d, [x[1] for x in chosen_for_a])
                ) >= max_tanimoto:
                    continue
                chosen_for_a.append((d, fp_d))
            else:
                backup_for_a.append((d, fp_d))
                if len(backup_for_a) >= 12:
                    break

        if len(chosen_for_a) < inactives_per_active:
            continue

        selected_acts.append({**a, "label": 1})
        selected_act_fps.append(fp_a)
        for d, fp_d in chosen_for_a:
            selected_inacts.append({**d, "label": 0, "matched_to_active_ik": a["inchikey"]})
            selected_inact_fps.append(fp_d)
            used_inact_conns.add(d["inchikey"].split("-")[0])
        candidate_decoy_lists.append(backup_for_a)

    # 2. Verify MW and cLogP univariate ROC-AUCs are strictly inside null_auc_bounds [0.47, 0.55]
    lo_b, hi_b = null_auc_bounds

    def _current_null_aucs() -> tuple[float, float]:
        ys = [1] * len(selected_acts) + [0] * len(selected_inacts)
        mws = [x["mw"] for x in selected_acts] + [x["mw"] for x in selected_inacts]
        lps = [x["clogp"] for x in selected_acts] + [x["clogp"] for x in selected_inacts]
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(ys, mws)), float(roc_auc_score(ys, lps))

    # Iterative rebalancing swap if MW or cLogP AUC drifts slightly outside [0.47, 0.55]
    for _step in range(40):
        mw_auc, lp_auc = _current_null_aucs()
        if lo_b <= mw_auc <= hi_b and lo_b <= lp_auc <= hi_b:
            break
        # Pick which direction we want decoy properties to move
        best_swap: tuple[float, int, dict[str, Any], Any] | None = None
        cur_err = abs(mw_auc - 0.50) + abs(lp_auc - 0.50)
        for a_idx, backups in enumerate(candidate_decoy_lists):
            for slot in range(inactives_per_active):
                decoy_idx = a_idx * inactives_per_active + slot
                orig = selected_inacts[decoy_idx]
                for cand, fp_c in backups:
                    c_conn = cand["inchikey"].split("-")[0]
                    if c_conn in used_inact_conns:
                        continue
                    other_fps = selected_act_fps + [
                        selected_inact_fps[j] for j in range(len(selected_inact_fps)) if j != decoy_idx
                    ]
                    if max(DataStructs.BulkTanimotoSimilarity(fp_c, other_fps)) >= max_tanimoto:
                        continue
                    selected_inacts[decoy_idx] = {**cand, "label": 0, "matched_to_active_ik": orig["matched_to_active_ik"]}
                    new_mw, new_lp = _current_null_aucs()
                    new_err = abs(new_mw - 0.50) + abs(new_lp - 0.50)
                    selected_inacts[decoy_idx] = orig
                    if new_err < cur_err and (best_swap is None or new_err < best_swap[0]):
                        best_swap = (new_err, decoy_idx, cand, fp_c)
        if best_swap is None:
            break
        _, decoy_idx, cand, fp_c = best_swap
        old_conn = selected_inacts[decoy_idx]["inchikey"].split("-")[0]
        used_inact_conns.discard(old_conn)
        used_inact_conns.add(cand["inchikey"].split("-")[0])
        selected_inacts[decoy_idx] = {
            **cand,
            "label": 0,
            "matched_to_active_ik": selected_inacts[decoy_idx]["matched_to_active_ik"],
        }
        selected_inact_fps[decoy_idx] = fp_c

    all_rows = selected_acts + selected_inacts
    smis = [x["smiles"] for x in all_rows]
    ys = [x["label"] for x in all_rows]
    null_checks = evaluate_property_null_checks(smis, ys, n_boot=1000)

    mw_est = null_checks["mw"]["estimate"]
    lp_est = null_checks["clogp"]["estimate"]
    if mw_est is None or lp_est is None or not (lo_b <= mw_est <= hi_b and lo_b <= lp_est <= hi_b):
        raise ValueError(
            f"Regime A property null check FAILED: MW AUC={mw_est}, cLogP AUC={lp_est} "
            f"(required both in [{lo_b}, {hi_b}]). Selected {len(selected_acts)}:{len(selected_inacts)}."
        )

    return {
        "n_actives": len(selected_acts),
        "n_inactives": len(selected_inacts),
        "max_tanimoto_enforced": max_tanimoto,
        "mw_tol": mw_tol,
        "clogp_tol": clogp_tol,
        "property_null_checks": null_checks,
        "compounds": all_rows,
    }


def select_regime_b_activity_cliffs(
    potent_actives: list[dict[str, Any]],
    clean_inactive_cids: set[int],
    *,
    cache: LitmusCache,
    n_pairs: int = 20,
    min_tanimoto: float = 0.50,
    max_active_ac50_um: float = 5.0,
) -> list[dict[str, Any]]:
    """Mine experimental activity-cliff MMPs (active <= 5 uM vs primary-screen Curve-Class-4 inactive)."""
    pairs: list[dict[str, Any]] = []
    used_scaffolds: set[str] = set()
    used_inact_conns: set[str] = set()

    # Prefer actives that have a PubChem CID and VERIFIED numeric potency (0 < ac50_um <= max_active_ac50_um)
    # NEVER allow conflicting compounds (active CID in clean_inactive_cids) or null potencies!
    candidates = [
        a for a in potent_actives
        if a.get("cid") is not None
        and int(a["cid"]) not in clean_inactive_cids
        and a.get("ac50_um") is not None
        and 0.0 < float(a["ac50_um"]) <= max_active_ac50_um
    ]
    candidates.sort(key=lambda a: (float(a["ac50_um"]), int(a["cid"])))

    all_active_conns = {a["inchikey"].split("-")[0] for a in potent_actives}

    for a in candidates:
        if len(pairs) >= n_pairs:
            break
        scaf = a.get("scaffold") or murcko_scaffold_smiles(a["smiles"])
        if scaf in used_scaffolds:
            continue
        fp_a = morgan_fp(a["smiles"])
        if fp_a is None:
            continue
        act_conn = a["inchikey"].split("-")[0]

        sim_cids = fetch_pubchem_similar_cids(int(a["cid"]), cache=cache, threshold=85, max_records=500)
        inact_hits = [c for c in sim_cids if c in clean_inactive_cids and c != int(a["cid"])]
        if not inact_hits:
            sim_cids = fetch_pubchem_similar_cids(int(a["cid"]), cache=cache, threshold=78, max_records=500)
            inact_hits = [c for c in sim_cids if c in clean_inactive_cids and c != int(a["cid"])]
        if not inact_hits:
            continue

        props = batch_fetch_pubchem_props(inact_hits[:60], cache=cache)
        best_match: tuple[float, dict[str, Any]] | None = None
        for d in props.values():
            d_conn = d["inchikey"].split("-")[0]
            if d_conn == act_conn or d_conn in used_inact_conns or d_conn in all_active_conns:
                continue
            fp_d = morgan_fp(d["smiles"])
            if fp_d is None:
                continue
            tan = float(DataStructs.TanimotoSimilarity(fp_a, fp_d))
            if tan >= min_tanimoto and (best_match is None or tan > best_match[0]):
                best_match = (tan, d)

        if best_match is None:
            continue
        tan, d = best_match
        used_scaffolds.add(scaf)
        used_inact_conns.add(d["inchikey"].split("-")[0])
        pairs.append(
            {
                "pair_id": f"MMP_{len(pairs) + 1:02d}",
                "tanimoto": round(tan, 4),
                "active": {**a, "label": 1},
                "inactive": {**d, "label": 0},
            }
        )
    return pairs


def validate_target_design_invariants(
    design: dict[str, Any],
    *,
    clean_inactive_cids: set[int] | None = None,
    max_active_ac50_um: float = 10.0,
    max_mmp_active_ac50_um: float = 10.0,
) -> dict[str, Any]:
    """Enforce zero-conflict, zero-overlap, verified-potency invariants across an entire target design.

    Raises AssertionError if ANY active/inactive shares an InChIKey connectivity block across
    Regimes A/B/C, if ANY active has missing/out-of-range numeric potency, or if ANY active CID
    contradicts `clean_inactive_cids` (CONFLICTING_EXPERIMENTAL_EVIDENCE).
    """
    active_conns: set[str] = set()
    inactive_conns: set[str] = set()
    active_cids: set[int] = set()

    def _check_active(c: dict[str, Any], ctx: str, limit_um: float) -> None:
        conn = str(c["inchikey"]).split("-")[0]
        active_conns.add(conn)
        if c.get("cid") is not None:
            active_cids.add(int(c["cid"]))
            if clean_inactive_cids and int(c["cid"]) in clean_inactive_cids:
                raise AssertionError(
                    f"{ctx}: CONFLICTING_EXPERIMENTAL_EVIDENCE — active CID {c['cid']} ({c['inchikey']}) "
                    "is also marked Inactive in the primary qHTS screen!"
                )
        ac50 = c.get("ac50_um")
        if ac50 is None or not (0.0 < float(ac50) <= limit_um):
            raise AssertionError(
                f"{ctx}: active {c['inchikey']} missing verified numeric potency <= {limit_um} uM (got {ac50!r})"
            )
        if not (c.get("source_assay_id") or c.get("source")):
            raise AssertionError(f"{ctx}: active {c['inchikey']} missing source assay identifier")

    for c in design.get("regime_a", {}).get("compounds", []):
        if int(c["label"]) == 1:
            _check_active(c, "RegimeA", max_active_ac50_um)
        else:
            inactive_conns.add(str(c["inchikey"]).split("-")[0])

    for p in design.get("regime_b_pairs", []):
        _check_active(p["active"], f"RegimeB:{p['pair_id']}", max_mmp_active_ac50_um)
        inactive_conns.add(str(p["inactive"]["inchikey"]).split("-")[0])

    for c in design.get("regime_c_holo_apo", []):
        if int(c["label"]) == 1:
            _check_active(c, "RegimeC:HoloApo", max_active_ac50_um)
        else:
            inactive_conns.add(str(c["inchikey"]).split("-")[0])

    for c in design.get("regime_c_potency", []):
        _check_active(c, "RegimeC:Potency", max_active_ac50_um)

    overlap = active_conns & inactive_conns
    if overlap:
        raise AssertionError(
            f"Cross-regime connectivity conflict: {len(overlap)} scaffold(s) appear as BOTH Active and Inactive: {sorted(overlap)[:5]}"
        )

    return {
        "n_unique_active_conns": len(active_conns),
        "n_unique_inactive_conns": len(inactive_conns),
        "cross_regime_overlap": 0,
        "conflicting_active_cids": 0,
        "all_actives_have_numeric_potency": True,
    }


def summarize_regime_a_results(
    rows: list[dict[str, Any]],
    uniprot_id: str,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute all Regime A metrics (Boltz-2, geometry, ECFP4 scaffold-CV, property nulls, PDB overlap) with 95% CIs."""
    y = [int(r["label"]) for r in rows]
    smiles = [str(r["smiles"]) for r in rows]

    def _score_bundle(vals: list[float]) -> dict[str, Any]:
        return {
            "roc_auc": bootstrap_roc_auc_ci(y, vals, n_boot=n_boot, seed=seed).model_dump(),
            "pr_auc": bootstrap_pr_auc_ci(y, vals, n_boot=n_boot, seed=seed).model_dump(),
            "ef10": bootstrap_ef_ci(y, vals, frac=0.10, n_boot=n_boot, seed=seed).model_dump(),
        }

    probs = [float(r["affinity_probability"]) if r.get("affinity_probability") is not None else float("nan") for r in rows]
    neg_vals = [-float(r["affinity_pred_value"]) if r.get("affinity_pred_value") is not None else float("nan") for r in rows]
    iptms = [float(r["iptm"]) if r.get("iptm") is not None else float("nan") for r in rows]
    plddts = [float(r["plddt_ligand"]) if r.get("plddt_ligand") is not None else float("nan") for r in rows]
    neg_strains = [-float(r["strain_global_kcal"]) if r.get("strain_global_kcal") is not None else float("nan") for r in rows]
    hbonds = [float(r["active_site_hbonds"]) if r.get("active_site_hbonds") is not None else float("nan") for r in rows]

    boltz_metrics = {
        "affinity_probability": _score_bundle(probs),
        "neg_affinity_pred_value": _score_bundle(neg_vals),
        "iptm": _score_bundle(iptms),
        "plddt_ligand": _score_bundle(plddts),
        "neg_strain_global": _score_bundle(neg_strains),
        "active_site_hbonds": _score_bundle(hbonds),
    }

    ecfp4 = evaluate_scaffold_split_ecfp4_baselines(smiles, y, n_folds=5, n_boot=n_boot, seed=seed)
    prop_nulls = evaluate_property_null_checks(smiles, y, n_boot=n_boot, seed=seed)
    pdb_strat = stratify_by_pdb_similarity(smiles, y, probs, uniprot_id, sim_threshold=0.40, n_boot=n_boot, seed=seed)

    ecfp_oof = [
        float(v) if v is not None else float("nan")
        for v in ecfp4["ecfp4_logreg"]["oof_scores"]
    ]
    paired = {
        "boltz_prob_vs_ecfp4_logreg": paired_bootstrap_delta_auc(
            y, probs, ecfp_oof, score_a_name="Boltz-2 prob", score_b_name="ECFP4-LR (Scaffold-CV)", n_boot=n_boot, seed=seed
        ).model_dump(),
        "boltz_prob_vs_neg_pred_value": paired_bootstrap_delta_auc(
            y, probs, neg_vals, score_a_name="Boltz-2 prob", score_b_name="Boltz-2 -log10(uM)", n_boot=n_boot, seed=seed
        ).model_dump(),
    }

    # Attach max_pdb_tanimoto to each row for transparency
    for r, psim in zip(rows, pdb_strat["max_pdb_tanimoto_per_compound"], strict=True):
        r["max_pdb_tanimoto"] = psim

    return {
        "boltz_metrics": boltz_metrics,
        "ecfp4_baselines": ecfp4,
        "property_null_checks": prop_nulls,
        "pdb_overlap_stratification": pdb_strat,
        "paired_comparisons": paired,
        "rows": rows,
    }


def summarize_regime_b_results(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    act_p = [float(p["active"]["affinity_probability"]) for p in pairs if p["active"].get("affinity_probability") is not None and p["inactive"].get("affinity_probability") is not None]
    inact_p = [float(p["inactive"]["affinity_probability"]) for p in pairs if p["active"].get("affinity_probability") is not None and p["inactive"].get("affinity_probability") is not None]

    act_v = [-float(p["active"]["affinity_pred_value"]) for p in pairs if p["active"].get("affinity_pred_value") is not None and p["inactive"].get("affinity_pred_value") is not None]
    inact_v = [-float(p["inactive"]["affinity_pred_value"]) for p in pairs if p["active"].get("affinity_pred_value") is not None and p["inactive"].get("affinity_pred_value") is not None]

    return {
        "boltz_prob_mmp": evaluate_mmp_pairs(act_p, inact_p),
        "boltz_val_mmp": evaluate_mmp_pairs(act_v, inact_v),
        "pairs": pairs,
    }


def summarize_regime_c_results(
    paired_holo_apo_rows: list[dict[str, Any]],
    potency_active_rows: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if paired_holo_apo_rows:
        y = [int(r["label"]) for r in paired_holo_apo_rows]
        h_p = [float(r["holo_prob"]) for r in paired_holo_apo_rows]
        a_p = [float(r["apo_prob"]) for r in paired_holo_apo_rows]
        out["holo_roc_auc"] = bootstrap_roc_auc_ci(y, h_p, n_boot=n_boot, seed=seed).model_dump()
        out["apo_roc_auc"] = bootstrap_roc_auc_ci(y, a_p, n_boot=n_boot, seed=seed).model_dump()
        out["holo_vs_apo_delta_auc"] = paired_bootstrap_delta_auc(
            y, h_p, a_p, score_a_name="Holo (+cofactor)", score_b_name="Apo (-cofactor)", n_boot=n_boot, seed=seed
        ).model_dump()
        out["paired_rows"] = paired_holo_apo_rows

    if potency_active_rows:
        # Measured log10(AC50 uM) vs Boltz affinity_pred_value (both lower = more potent -> positive rho)
        meas_log10 = [math.log10(float(r["ac50_um"])) for r in potency_active_rows if r.get("ac50_um") and float(r["ac50_um"]) > 0 and r.get("affinity_pred_value") is not None]
        pred_val = [float(r["affinity_pred_value"]) for r in potency_active_rows if r.get("ac50_um") and float(r["ac50_um"]) > 0 and r.get("affinity_pred_value") is not None]
        out["potency_spearman_pred_value"] = bootstrap_spearman_ci(meas_log10, pred_val, n_boot=n_boot, seed=seed).model_dump()

        # Measured pAC50 (-log10 uM) vs Boltz prob (both higher = more potent -> positive rho)
        meas_pac50 = [-math.log10(float(r["ac50_um"])) for r in potency_active_rows if r.get("ac50_um") and float(r["ac50_um"]) > 0 and r.get("affinity_probability") is not None]
        pred_prob = [float(r["affinity_probability"]) for r in potency_active_rows if r.get("ac50_um") and float(r["ac50_um"]) > 0 and r.get("affinity_probability") is not None]
        out["potency_spearman_prob"] = bootstrap_spearman_ci(meas_pac50, pred_prob, n_boot=n_boot, seed=seed).model_dump()
        out["potency_rows"] = potency_active_rows

    return out
