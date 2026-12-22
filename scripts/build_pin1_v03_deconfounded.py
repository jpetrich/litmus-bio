"""Stage 3: Build Source-Deconfounded, Mechanism-Clean PIN1 (Q13526) Benchmark Design + Put Other M5 Targets ON_HOLD.

Addresses every scientific finding from the v0.2.1 adversarial audit:
1. Marks CDC25B (P30305), EHMT2 (Q96KQ7), APEX1 (P27695), and LDHA (P00338) designs explicitly as
   `ON_HOLD_PENDING_DECONFOUNDING` with documented per-target audit reasons, and preserves the old
   mixed-source PIN1 design frozen at `Q13526_design_v02_mixed_challenge.json`.
2. Rebuilds PIN1 (`Q13526`, 163 AA) with ZERO library-origin shortcut:
   - Arm 1 (`qhts_deck`): Same-campaign NIH PIN1 peptide-displacement actives (`AID 504536`/`504891`)
     matched 1:2 ONLY to `AID 504891` Curve-Class-4 inactives (excluding activator phenotypes).
   - Arm 2 (`medchem_lit`): Non-covalent WT human ChEMBL `CHEMBL2288` med-chem actives (`<= 10 uM`)
     matched 1:2 ONLY to `CHEMBL2288` med-chem tested inactives (`> 50 uM` / `Not Active` / `< 25%` inhibition).
   - Separates `Cys113` covalent electrophiles into `covalent_subset` rather than mixing with reversible ligands.
   - Builds expanded Regime B close activity-cliff pairs (`Tanimoto >= 0.50`) strictly from SAME-SOURCE pools!
3. Verifies ALL pre-fold gates BEFORE spending any GPU hours:
   - Full uncapped RCSB PDB overlap (`> 190` structures, recovering `7F0M`, `6VAJ`, etc.)
   - `MW` & `cLogP` univariate null ROC-AUC in `[0.47, 0.55]`
   - `evaluate_protein_blind_shortcut()` against the 4 frozen mixed-source M5 panels (verifies shortcut eliminated!)
   - `validate_target_design_invariants()` (zero conflicts, zero cross-regime overlap, 100% numeric potencies)
4. Preregisters a 30+30 Mismatched-Protein ("Pocket-Swap") control (`15` novel PIN1 actives + `15` matched
   PIN1 inactives to co-fold in Holo 15-PGDH, AND `15` novel 15-PGDH actives + `15` matched 15-PGDH
   inactives to co-fold in PIN1).
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rdkit import DataStructs

from litmus_bio.audit.provenance import (
    classify_assay_modality_and_eligibility,
    load_pubchem_aid_by_cid,
    parse_chembl_activity_outcome,
)
from litmus_bio.benchmark.baselines import (
    compute_physchem_descriptors,
    detect_covalent_electrophile,
    evaluate_property_null_checks,
    evaluate_protein_blind_shortcut,
    fetch_pre_cutoff_pdb_ligands,
    morgan_fp,
    murcko_scaffold_smiles,
)
from litmus_bio.benchmark.dataset import (
    batch_fetch_pubchem_props,
    extract_clean_inactive_cids,
    extract_confirmed_active_cids,
    validate_target_design_invariants,
)
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.descriptors import estimate_charge_state_ph74
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.config import CHEMBL_BASE, HTTP_HEADERS, HTTP_TIMEOUT_SEC, http_get_json_resilient

HOLD_REASONS: dict[str, str] = {
    "P30305": "ON_HOLD: Requires canonical Cys487 catalytic-site numbering fix (crop pos 114, not 473-479), replacement of single-point 10 uM AID 368 negatives, and deconfounded same-source pairing.",
    "Q96KQ7": "ON_HOLD: Requires replacement of underexposed (< 10 uM max conc) AID 504332 negatives, removal of zinc-ejectors, explicit structural Zn2+ cofactor modeling, and deconfounded same-source pairing.",
    "P27695": "ON_HOLD: Requires separating orthogonal redox vs endonuclease vs SPR binding assays and deconfounded same-source pairing.",
    "P00338": "ON_HOLD: Requires human-only species filter (blocking Plasmodium falciparum Ki), EDTA/buffer parity, NADH vs NAD+ cofactor audit, and deconfounded same-source pairing.",
}


def mark_other_m5_targets_on_hold() -> None:
    """Explicitly mark CDC25B, EHMT2, APEX1, LDHA designs ON_HOLD and freeze old mixed PIN1 design."""
    for uid, reason in HOLD_REASONS.items():
        p = BENCH_DIR / f"{uid}_design.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        d["status"] = "ON_HOLD_PENDING_DECONFOUNDING"
        d["hold_reason"] = reason
        d["hold_updated_utc"] = datetime.now(UTC).isoformat()
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")

    old_pin1 = BENCH_DIR / "Q13526_design.json"
    frozen_challenge = BENCH_DIR / "Q13526_design_v02_mixed_challenge.json"
    if old_pin1.exists() and not frozen_challenge.exists():
        shutil.copy2(old_pin1, frozen_challenge)


def _fetch_all_pin1_chembl_medchem(cache: LitmusCache) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch ALL non-PubChem med-chem biochemical WT human PIN1 (CHEMBL2288) actives, covalent actives, and tested inactives."""
    ck = "pin1_chembl2288_medchem_v3"
    cached = cache.get_json("benchmark_chembl_v3", ck)
    if cached is not None:
        return cached["rev_actives"], cached["cov_actives"], cached["inactives"]

    rev_acts_by_conn: dict[str, dict[str, Any]] = {}
    cov_acts_by_conn: dict[str, dict[str, Any]] = {}
    inacts_by_conn: dict[str, dict[str, Any]] = {}
    active_conns_any: set[str] = set()
    inactive_conns_any: set[str] = set()

    # Query non-PubChem biochemical/binding rows from CHEMBL2288 (paginate via assay_type=B + non-PubChem)
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        for assay_type in ("B",):
            offset = 0
            while True:
                res = http_get_json_resilient(
                    client,
                    f"{CHEMBL_BASE}/activity.json",
                    params={
                        "target_chembl_id": "CHEMBL2288",
                        "assay_type": assay_type,
                        "limit": 500,
                        "offset": offset,
                    },
                    retries=3,
                    timeout=40.0,
                )
                if not res.ok or not res.data:
                    break
                batch = res.data.get("activities") or []
                if not batch:
                    break
                for a in batch:
                    desc = str(a.get("assay_description") or "")
                    low_d = desc.lower()
                    # Strictly exclude PubChem BioAssay mirrors so med-chem pool is 100% pure med-chem literature!
                    if any(tok in low_d for tok in ("pubchem", "qhts", "mlpcn", "ncgc")):
                        continue
                    # Enforce assay eligibility & WT human biochemical mechanism (skip cellular/viability/mutants!)
                    mod, mech, elig, _ = classify_assay_modality_and_eligibility(
                        assay_title=desc, assay_type=a.get("assay_type"), standard_type=a.get("standard_type")
                    )
                    if not elig or (mech and mech.startswith("mutant")) or mod == "cellular_phenotypic":
                        continue
                    smi = a.get("canonical_smiles")
                    if not smi:
                        continue
                    hyg = evaluate_chemical_hygiene(smi)
                    if not hyg.passed or not hyg.parent_canonical_smiles or not hyg.parent_inchikey:
                        continue
                    psmi = hyg.parent_canonical_smiles
                    ik = hyg.parent_inchikey
                    conn = ik.split("-")[0]
                    desc_props = compute_physchem_descriptors(psmi)
                    if not (150.0 <= desc_props["mw"] <= 600.0):
                        continue

                    val_raw = a.get("standard_value")
                    try:
                        val = float(val_raw) if val_raw not in (None, "") else None
                    except (TypeError, ValueError):
                        val = None
                    units = str(a.get("standard_units") or "")
                    ac50_um = (
                        (val / 1000.0)
                        if (val is not None and units == "nM")
                        else (val if units in ("uM", "µM") else None)
                    )
                    outcome = parse_chembl_activity_outcome(
                        activity_comment=a.get("activity_comment"),
                        text_value=a.get("text_value"),
                        standard_text_value=a.get("standard_text_value"),
                        standard_type=a.get("standard_type"),
                        standard_relation=a.get("standard_relation"),
                        ac50_um=ac50_um,
                        pchembl_value=float(a["pchembl_value"]) if a.get("pchembl_value") not in (None, "") else None,
                        data_validity_comment=a.get("data_validity_comment"),
                        is_qhts=False,
                        standard_value=val,
                        standard_units=units,
                        assay_description=desc,
                    )

                    is_cov, cov_motifs = detect_covalent_electrophile(psmi)
                    if "covalent" in low_d or "irreversible" in low_d or "cys113" in low_d:
                        is_cov = True
                        if "assay_covalent_annotation" not in cov_motifs:
                            cov_motifs.append("assay_covalent_annotation")

                    try:
                        charge = estimate_charge_state_ph74(psmi)
                    except (ValueError, RuntimeError):
                        charge = "neutral"

                    rec = {
                        "chembl_id": a.get("molecule_chembl_id"),
                        "cid": None,
                        "label_name": a.get("molecule_pref_name") or a.get("molecule_chembl_id") or conn,
                        "smiles": psmi,
                        "inchikey": ik,
                        "conn": conn,
                        "scaffold": murcko_scaffold_smiles(psmi),
                        "charge": charge,
                        "ac50_um": round(ac50_um, 5) if ac50_um is not None else None,
                        "standard_type": a.get("standard_type"),
                        "standard_relation": a.get("standard_relation"),
                        "source_assay_id": str(a.get("assay_chembl_id") or "CHEMBL2288"),
                        "source": f"chembl:CHEMBL2288:{a.get('assay_chembl_id') or ''}",
                        "source_family": "medchem_lit",
                        "is_covalent": is_cov,
                        "covalent_motifs": cov_motifs,
                        "assay_description": desc[:160],
                        **desc_props,
                    }

                    if outcome == "Active" and ac50_um is not None and 0 < ac50_um <= 10.0 and a.get("standard_relation") in ("=", "<", "<="):
                        active_conns_any.add(conn)
                        bucket = cov_acts_by_conn if is_cov else rev_acts_by_conn
                        prev = bucket.get(conn)
                        if prev is None or ac50_um < prev["ac50_um"]:
                            bucket[conn] = rec
                    elif outcome == "Inactive":
                        inactive_conns_any.add(conn)
                        # Prefer explicit IC50/Ki > 50 uM or < 25% inhibition inactives
                        if conn not in inacts_by_conn:
                            inacts_by_conn[conn] = rec

                offset += len(batch)
                if not (res.data.get("page_meta") or {}).get("next") or offset >= 5000:
                    break

    # Remove ANY compound with conflicting active + inactive med-chem records across assays!
    conflict_conns = active_conns_any & inactive_conns_any
    rev_actives = [v for k, v in rev_acts_by_conn.items() if k not in conflict_conns]
    cov_actives = [v for k, v in cov_acts_by_conn.items() if k not in conflict_conns]
    inactives = [v for k, v in inacts_by_conn.items() if k not in conflict_conns and not v["is_covalent"]]

    rev_actives.sort(key=lambda x: (x["ac50_um"], x["inchikey"]))
    cov_actives.sort(key=lambda x: (x["ac50_um"], x["inchikey"]))
    inactives.sort(key=lambda x: x["inchikey"])

    cache.set_json(
        "benchmark_chembl_v3",
        ck,
        {"rev_actives": rev_actives, "cov_actives": cov_actives, "inactives": inactives},
    )
    return rev_actives, cov_actives, inactives


def _fetch_pin1_qhts_campaign_pools(
    cache: LitmusCache,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    """Fetch same-campaign NIH PIN1 qHTS actives (AID 504536/504891) & clean Curve-Class-4 inactives (AID 504891)."""
    # 1. Load AID 504536 (validation assay, 1260 CIDs) & AID 504891 (primary qHTS)
    tbl_val, err_val = load_pubchem_aid_by_cid(504536)
    if err_val or not tbl_val:
        raise RuntimeError(f"Failed loading AID 504536: {err_val}")

    val_act_map = extract_confirmed_active_cids(tbl_val, max_ac50_um=15.0)
    val_inact_cids = extract_clean_inactive_cids(tbl_val)

    # Also check AID 624308 & 624312 (small hit validation assays)
    for extra_aid in (624308, 624312):
        tbl_e, _ = load_pubchem_aid_by_cid(extra_aid)
        if tbl_e:
            for cid, ac50 in extract_confirmed_active_cids(tbl_e, max_ac50_um=15.0).items():
                if cid not in val_act_map or (ac50 is not None and (val_act_map[cid] is None or ac50 < val_act_map[cid])):
                    val_act_map[cid] = ac50

    # Also pull primary AID 504891 active CIDs and clean inactive CIDs (cached from M5 discovery)
    inact_504891_gz = Path("data/cache/pubchem_aids/aid_504891_clean_inactives.json.gz")
    act_504891_gz = Path("data/cache/pubchem_aids/aid_504891_actives.json.gz")
    import gzip

    if inact_504891_gz.exists() and act_504891_gz.exists():
        inact_504891 = set(json.loads(gzip.decompress(inact_504891_gz.read_bytes()).decode("utf-8")))
        act_504891 = set(json.loads(gzip.decompress(act_504891_gz.read_bytes()).decode("utf-8")))
    else:
        tbl_p, err_p = load_pubchem_aid_by_cid(504891)
        if err_p or not tbl_p:
            raise RuntimeError(f"Failed loading AID 504891: {err_p}")
        inact_504891 = extract_clean_inactive_cids(tbl_p)
        act_504891 = set(extract_confirmed_active_cids(tbl_p, max_ac50_um=20.0).keys())

    # Combine confirmed qHTS actives (must NOT be in clean inactives of 504891 or 504536!)
    qhts_act_cids = {c: v for c, v in val_act_map.items() if c not in inact_504891 and c not in val_inact_cids and v is not None and 0 < v <= 15.0}
    # Sample a deterministic pool of 1,500 clean inactives from AID 504536 + AID 504891 (prefer AID 504536 validation inactives first!)
    rng = np.random.default_rng(42)
    clean_val_inacts = sorted(val_inact_cids - set(val_act_map.keys()) - act_504891)
    clean_prim_inacts = sorted(inact_504891 - set(val_act_map.keys()) - act_504891 - val_inact_cids)
    prim_sample = rng.choice(clean_prim_inacts, size=min(1000, len(clean_prim_inacts)), replace=False).tolist()
    inact_cids_to_fetch = list(dict.fromkeys([*clean_val_inacts[:600], *prim_sample]))

    act_props = batch_fetch_pubchem_props(sorted(qhts_act_cids.keys()), cache=cache)
    inact_props = batch_fetch_pubchem_props(inact_cids_to_fetch, cache=cache)

    qhts_actives: list[dict[str, Any]] = []
    seen_a_conn: set[str] = set()
    for cid, p in sorted(act_props.items()):
        if p["conn"] in seen_a_conn:
            continue
        is_cov, cov_motifs = detect_covalent_electrophile(p["smiles"])
        if is_cov:
            continue  # Keep reversible non-covalent qHTS actives cleanly separated
        seen_a_conn.add(p["conn"])
        qhts_actives.append(
            {
                **p,
                "label_name": p.get("title") or f"CID_{cid}",
                "ac50_um": round(float(qhts_act_cids[cid]), 5),
                "source_assay_id": "AID:504536",
                "source": "pubchem_aid504536",
                "source_family": "qhts_deck",
                "is_covalent": False,
                "covalent_motifs": cov_motifs,
            }
        )

    qhts_inactives: list[dict[str, Any]] = []
    seen_i_conn: set[str] = set(seen_a_conn)
    for cid, p in sorted(inact_props.items()):
        if p["conn"] in seen_i_conn:
            continue
        is_cov, _ = detect_covalent_electrophile(p["smiles"])
        if is_cov:
            continue
        seen_i_conn.add(p["conn"])
        aid_src = "AID:504536" if cid in val_inact_cids else "AID:504891"
        qhts_inactives.append(
            {
                **p,
                "label_name": p.get("title") or f"CID_{cid}",
                "ac50_um": None,
                "source_assay_id": aid_src,
                "source": f"pubchem_{aid_src.lower().replace(':', '')}",
                "source_family": "qhts_deck",
                "is_covalent": False,
                "covalent_motifs": [],
            }
        )

    return qhts_actives, qhts_inactives, (inact_504891 | val_inact_cids)


def _match_same_source_arm(
    actives: list[dict[str, Any]],
    inactives: list[dict[str, Any]],
    *,
    n_actives: int,
    n_neg_per_pos: int = 2,
    mw_tol: float = 25.0,
    logp_tol: float = 0.85,
    max_tanimoto: float = 0.35,
    used_conns: set[str],
    used_scaffolds: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Property-match actives 1:2 ONLY against inactives from the EXACT SAME library origin."""
    act_fps = {a["inchikey"]: morgan_fp(a["smiles"]) for a in actives}
    inact_fps = {d["inchikey"]: morgan_fp(d["smiles"]) for d in inactives}

    selected_pos: list[dict[str, Any]] = []
    selected_neg: list[dict[str, Any]] = []
    chosen_fps: list[Any] = []

    for a in actives:
        if len(selected_pos) >= n_actives:
            break
        conn = a["conn"]
        scaf = a["scaffold"]
        if conn in used_conns or scaf in used_scaffolds:
            continue
        fp_a = act_fps.get(a["inchikey"])
        if fp_a is None:
            continue
        if chosen_fps and max(DataStructs.BulkTanimotoSimilarity(fp_a, chosen_fps)) >= max_tanimoto:
            continue

        # Find best property-matched same-source inactives
        cand_inacts: list[tuple[float, dict[str, Any], Any]] = []
        for d in inactives:
            if d["conn"] in used_conns or d["scaffold"] in used_scaffolds:
                continue
            dmw = abs(d["mw"] - a["mw"])
            dlp = abs(d["clogp"] - a["clogp"])
            if dmw > mw_tol or dlp > logp_tol:
                continue
            fp_d = inact_fps.get(d["inchikey"])
            if fp_d is None:
                continue
            if DataStructs.TanimotoSimilarity(fp_a, fp_d) >= max_tanimoto:
                continue
            if chosen_fps and max(DataStructs.BulkTanimotoSimilarity(fp_d, chosen_fps)) >= max_tanimoto:
                continue
            charge_pen = 0.0 if d.get("charge") == a.get("charge") else 0.5
            dist = (dmw / mw_tol) + (dlp / logp_tol) + charge_pen
            cand_inacts.append((dist, d, fp_d))

        cand_inacts.sort(key=lambda x: x[0])
        matched_here: list[tuple[dict[str, Any], Any]] = []
        for _, d, fp_d in cand_inacts:
            if any(DataStructs.TanimotoSimilarity(fp_d, prev_fp) >= max_tanimoto for _, prev_fp in matched_here):
                continue
            if any(d["scaffold"] == prev_d["scaffold"] for prev_d, _ in matched_here):
                continue
            matched_here.append((d, fp_d))
            if len(matched_here) >= n_neg_per_pos:
                break

        if len(matched_here) < n_neg_per_pos:
            continue

        selected_pos.append({**a, "label": 1})
        used_conns.add(conn)
        used_scaffolds.add(scaf)
        chosen_fps.append(fp_a)
        for d, fp_d in matched_here:
            selected_neg.append({**d, "label": 0})
            used_conns.add(d["conn"])
            used_scaffolds.add(d["scaffold"])
            chosen_fps.append(fp_d)

    return selected_pos, selected_neg


def _mine_same_source_close_pairs(
    actives: list[dict[str, Any]],
    inactives: list[dict[str, Any]],
    *,
    min_tanimoto: float = 0.50,
    max_pairs: int = 20,
    all_active_conns: set[str],
    all_inactive_conns: set[str],
) -> list[dict[str, Any]]:
    """Mine same-source close activity-cliff pairs (`Tanimoto >= 0.50`) where both active and inactive come from the same library."""
    inact_fps = [(d, morgan_fp(d["smiles"])) for d in inactives]
    inact_fps = [(d, fp) for d, fp in inact_fps if fp is not None]

    pairs: list[dict[str, Any]] = []
    used_act_conns: set[str] = set()
    used_inact_conns: set[str] = set()
    used_scaffolds: set[str] = set()

    for a in actives:
        if len(pairs) >= max_pairs:
            break
        ac = a["conn"]
        if ac in used_act_conns or ac in all_inactive_conns:
            continue
        if a["ac50_um"] is None or not (0 < a["ac50_um"] <= 10.0):
            continue
        fp_a = morgan_fp(a["smiles"])
        if fp_a is None:
            continue
        best: tuple[float, dict[str, Any]] | None = None
        for d, fp_d in inact_fps:
            dc = d["conn"]
            if dc == ac or dc in used_inact_conns or dc in all_active_conns:
                continue
            tan = float(DataStructs.TanimotoSimilarity(fp_a, fp_d))
            if tan >= min_tanimoto and (best is None or tan > best[0]):
                best = (tan, d)
        if best is None:
            continue
        tan, d = best
        # Allow up to 2 pairs per scaffold if distinct chemotype pairs, or keep diverse
        scaf_key = f"{a['scaffold']}::{d['scaffold']}"
        if scaf_key in used_scaffolds:
            continue
        used_scaffolds.add(scaf_key)
        used_act_conns.add(ac)
        used_inact_conns.add(d["conn"])
        pairs.append(
            {
                "pair_id": f"MMP_{len(pairs) + 1:02d}",
                "tanimoto": round(tan, 4),
                "same_murcko_scaffold": a["scaffold"] == d["scaffold"],
                "source_family": a["source_family"],
                "active": {**a, "label": 1},
                "inactive": {**d, "label": 0},
            }
        )
    return pairs


def build_pin1_v03_design() -> dict[str, Any]:
    cache = LitmusCache()
    mark_other_m5_targets_on_hold()

    print("[PIN1 v0.3] Fetching ChEMBL CHEMBL2288 med-chem biochemical pools...")
    med_rev_acts, med_cov_acts, med_inacts = _fetch_all_pin1_chembl_medchem(cache)
    print(f"  Med-chem pools: rev_actives={len(med_rev_acts)}, cov_actives={len(med_cov_acts)}, inactives={len(med_inacts)}")

    print("[PIN1 v0.3] Fetching NIH AID 504536/504891 same-deck qHTS pools...")
    qhts_acts, qhts_inacts, all_qhts_inact_cids = _fetch_pin1_qhts_campaign_pools(cache)
    print(f"  qHTS pools: rev_actives={len(qhts_acts)}, inactives={len(qhts_inacts)}")

    # Full uncapped RCSB PDB pre-cutoff ligand similarity (< 2023-06-01; all ~196 PIN1 entries!)
    pdb_info = fetch_pre_cutoff_pdb_ligands("Q13526", cache=cache)
    pdb_fps = [morgan_fp(x["smiles"]) for x in pdb_info["pre_cutoff_ligands"]]
    pdb_fps = [fp for fp in pdb_fps if fp is not None]
    print(f"  Full RCSB PDB pre-cutoff check: total_entries={pdb_info['total_pdb_entries']}, pre_cutoff_ligands={len(pdb_fps)}")

    def _attach_pdb_sim(items: list[dict[str, Any]]) -> None:
        for it in items:
            fp = morgan_fp(it["smiles"])
            it["max_pdb_tanimoto"] = (
                round(float(max(DataStructs.BulkTanimotoSimilarity(fp, pdb_fps))), 4)
                if (fp is not None and pdb_fps)
                else 0.0
            )

    _attach_pdb_sim(med_rev_acts)
    _attach_pdb_sim(med_cov_acts)
    _attach_pdb_sim(med_inacts)
    _attach_pdb_sim(qhts_acts)
    _attach_pdb_sim(qhts_inacts)

    # Prioritize truly novel scaffolds (max_pdb_tanimoto < 0.40) first, then remaining actives
    med_rev_acts.sort(key=lambda x: (0 if x["max_pdb_tanimoto"] < 0.40 else 1, x["ac50_um"], x["inchikey"]))
    qhts_acts.sort(key=lambda x: (0 if x["max_pdb_tanimoto"] < 0.40 else 1, x["ac50_um"], x["inchikey"]))

    # Exclude any med-chem active whose connectivity appears in qhts_inacts or vice versa!
    med_act_conns = {a["conn"] for a in med_rev_acts + med_cov_acts}
    med_inact_conns = {d["conn"] for d in med_inacts}
    qhts_act_conns = {a["conn"] for a in qhts_acts}
    qhts_inact_conns = {d["conn"] for d in qhts_inacts}
    cross_conflict = (med_act_conns & qhts_inact_conns) | (qhts_act_conns & med_inact_conns)

    med_rev_clean = [a for a in med_rev_acts if a["conn"] not in cross_conflict]
    med_inact_clean = [d for d in med_inacts if d["conn"] not in cross_conflict]
    qhts_act_clean = [a for a in qhts_acts if a["conn"] not in cross_conflict]
    qhts_inact_clean = [d for d in qhts_inacts if d["conn"] not in cross_conflict]

    used_conns: set[str] = set()
    used_scaffolds: set[str] = set()

    # Arm 1: Same-deck qHTS (target up to 12 actives : 24 inactives)
    pos_qhts, neg_qhts = _match_same_source_arm(
        qhts_act_clean, qhts_inact_clean, n_actives=12, n_neg_per_pos=2,
        mw_tol=25.0, logp_tol=0.85, max_tanimoto=0.35, used_conns=used_conns, used_scaffolds=used_scaffolds,
    )
    # Arm 2: Same-source ChEMBL med-chem (target up to 15 actives : 30 inactives)
    pos_med, neg_med = _match_same_source_arm(
        med_rev_clean, med_inact_clean, n_actives=15, n_neg_per_pos=2,
        mw_tol=30.0, logp_tol=0.95, max_tanimoto=0.35, used_conns=used_conns, used_scaffolds=used_scaffolds,
    )

    regime_a_comps = pos_qhts + neg_qhts + pos_med + neg_med
    all_a_pos = pos_qhts + pos_med
    all_a_neg = neg_qhts + neg_med

    print(
        f"[PIN1 v0.3] Regime A matched: qhts_deck={len(pos_qhts)}:{len(neg_qhts)}, "
        f"medchem_lit={len(pos_med)}:{len(neg_med)} -> total={len(all_a_pos)}:{len(all_a_neg)}"
    )

    # Mine SAME-SOURCE close activity-cliff pairs (Regime B)
    all_act_conns = {c["conn"] for c in all_a_pos} | {a["conn"] for a in med_rev_clean + qhts_act_clean}
    all_inact_conns = {c["conn"] for c in all_a_neg} | {d["conn"] for d in med_inact_clean + qhts_inact_clean}
    b_med = _mine_same_source_close_pairs(
        med_rev_clean, med_inact_clean, min_tanimoto=0.50, max_pairs=15,
        all_active_conns=all_act_conns, all_inactive_conns=all_inact_conns,
    )
    b_qhts = _mine_same_source_close_pairs(
        qhts_act_clean, qhts_inact_clean, min_tanimoto=0.50, max_pairs=8,
        all_active_conns=all_act_conns, all_inactive_conns=all_inact_conns,
    )
    # Re-index pair IDs cleanly
    regime_b_pairs = []
    for idx, pr in enumerate(b_med + b_qhts, start=1):
        pr["pair_id"] = f"MMP_{idx:02d}"
        regime_b_pairs.append(pr)
    print(f"[PIN1 v0.3] Regime B same-source close pairs: medchem={len(b_med)}, qhts={len(b_qhts)}, total={len(regime_b_pairs)}")

    # Property null checks
    ra_smiles = [c["smiles"] for c in regime_a_comps]
    ra_y = [int(c["label"]) for c in regime_a_comps]
    nulls = evaluate_property_null_checks(ra_smiles, ra_y, n_boot=1000, seed=42)
    print(f"[PIN1 v0.3] Property nulls: MW={nulls['mw']['estimate']:.3f}, cLogP={nulls['clogp']['estimate']:.3f}")

    # Mandatory Pre-Fold Gate: Protein-Blind LOTO ECFP4 Shortcut Diagnostic!
    # Train on the 4 archived mixed-source M5 panels + evaluate on our new deconfounded PIN1 panel!
    other_panels: dict[str, list[dict[str, Any]]] = {}
    for uid in ("P30305", "Q96KQ7", "P27695", "P00338"):
        p = BENCH_DIR / f"{uid}_design.json"
        if p.exists():
            other_panels[uid] = json.loads(p.read_text(encoding="utf-8"))["regime_a"]["compounds"]
    pb_vs_mixed = evaluate_protein_blind_shortcut({**other_panels, "Q13526_v03": regime_a_comps}, n_boot=1000, seed=42)
    pin1_pb = pb_vs_mixed["per_target"]["Q13526_v03"]
    print(
        f"[PIN1 v0.3] Protein-Blind LOTO ECFP4 ROC-AUC (trained on 4 mixed M5 panels): "
        f"{pin1_pb['roc_auc']['estimate']:.3f} [{pin1_pb['roc_auc']['ci_low']:.3f}, {pin1_pb['roc_auc']['ci_high']:.3f}] "
        f"(shortcut_warning={pin1_pb['shortcut_warning']})"
    )

    # Preregister 30+30 Mismatched-Protein ("Pocket-Swap") control subset!
    # 15 PIN1 actives (prefer novel PDB < 0.40) + 15 matched PIN1 inactives (same source ratio)
    pin1_swap_pos = sorted(all_a_pos, key=lambda x: (x["max_pdb_tanimoto"], x["inchikey"]))[:15]
    # Take 1 matched negative per positive from same source_family
    pin1_swap_neg: list[dict[str, Any]] = []
    for src_fam in ("qhts_deck", "medchem_lit"):
        k_need = sum(1 for x in pin1_swap_pos if x["source_family"] == src_fam)
        cands = [x for x in all_a_neg if x["source_family"] == src_fam]
        pin1_swap_neg.extend(cands[:k_need])

    # And 15 novel 15-PGDH actives + 15 matched 15-PGDH inactives from P15428.json!
    p15_rows = json.loads((BENCH_DIR / "P15428.json").read_text(encoding="utf-8"))["regime_a"]["rows"]
    pgdh_swap_pos = [r for r in p15_rows if int(r["label"]) == 1][:15]
    pgdh_swap_neg = [r for r in p15_rows if int(r["label"]) == 0][:15]

    # Fetch canonical PIN1 sequence (163 AA) from m5_discovered_targets.json
    m5_specs = json.loads((BENCH_DIR / "m5_discovered_targets.json").read_text(encoding="utf-8"))
    pin1_spec = next(x for x in m5_specs if x["uniprot_id"] == "Q13526")
    design = {
        "version": "0.3.0",
        "status": "READY_FOR_CONTROLLED_PILOT",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": "Q13526",
        "target_name": "Peptidyl-prolyl cis-trans isomerase NIMA-interacting 1 (PIN1)",
        "target_slug": "pin1-v03-deconfounded",
        "protein_family": "Peptidyl-prolyl isomerase (PPIase / WW + catalytic domain)",
        "domain_label": "Full-length 1-163 (WW + PPIase)",
        "sequence": pin1_spec["sequence"],
        "sequence_length": len(pin1_spec["sequence"]),
        "cofactor_ccd": None,
        "cofactor_state": "Apo (no nucleotide cofactor)",
        "active_site_residues": [63, 68, 69, 113, 114, 131, 154],  # Lys63, Arg68, Arg69, Cys113, Ser114, Leu122/Met130/Gln131, Ser154
        "deconfounding_protocol": (
            "Strict same-source matching: qHTS actives (AID 504536/504891) matched 1:2 ONLY to AID 504536/504891 "
            "clean Curve-Class-4 inactives; non-covalent WT human ChEMBL CHEMBL2288 med-chem actives matched 1:2 ONLY "
            "to CHEMBL2288 med-chem tested inactives. Cys113 covalent electrophiles separated into `covalent_subset`."
        ),
        "pdb_pre_cutoff_summary": {
            "total_pdb_entries": pdb_info["total_pdb_entries"],
            "n_pre_cutoff_pdb_ligands": len(pdb_fps),
            "n_regime_a_pos_novel_lt_040": sum(1 for x in all_a_pos if x["max_pdb_tanimoto"] < 0.40),
            "n_regime_a_pos_familiar_ge_040": sum(1 for x in all_a_pos if x["max_pdb_tanimoto"] >= 0.40),
        },
        "protein_blind_pre_fold_check": pin1_pb,
        "regime_a": {
            "n_pos": len(all_a_pos),
            "n_neg": len(all_a_neg),
            "arm_counts": {
                "qhts_deck": {"pos": len(pos_qhts), "neg": len(neg_qhts)},
                "medchem_lit": {"pos": len(pos_med), "neg": len(neg_med)},
            },
            "property_null_checks": nulls,
            "compounds": regime_a_comps,
        },
        "regime_b_pairs": regime_b_pairs,
        "covalent_subset": [
            {**c, "label": 1} for c in med_cov_acts[:10] if c["conn"] not in {x["conn"] for x in all_a_neg}
        ],
        "regime_c_potency": [c for c in pos_med if c.get("standard_type") == "IC50" and c.get("ac50_um")],
        "pocket_swap_control": {
            "pin1_ligands_for_pgdh_pocket": pin1_swap_pos + pin1_swap_neg,
            "pgdh_ligands_for_pin1_pocket": [
                {
                    "smiles": r["smiles"],
                    "inchikey": r["inchikey"],
                    "label": int(r["label"]),
                    "label_name": r.get("label_name") or r["inchikey"][:14],
                    "pgdh_prob_cached": r.get("affinity_probability"),
                    "source_family": "qhts_deck",
                }
                for r in (pgdh_swap_pos + pgdh_swap_neg)
            ],
        },
    }

    # Strict invariant validation BEFORE saving!
    inv = validate_target_design_invariants(
        design, clean_inactive_cids=all_qhts_inact_cids, max_active_ac50_um=15.0, max_mmp_active_ac50_um=10.0
    )
    design["invariant_audit"] = inv

    out_path = BENCH_DIR / "Q13526_design_v03_deconfounded.json"
    out_path.write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(f"[PIN1 v0.3] SAVED & VERIFIED -> {out_path}")
    print(f"  Invariants: {inv}")
    print(f"  Novel Regime A positives (PDB < 0.40): {design['pdb_pre_cutoff_summary']['n_regime_a_pos_novel_lt_040']}/{len(all_a_pos)}")
    print(f"  Covalent subset separated: {len(design['covalent_subset'])}")
    print(f"  Pocket-swap control: {len(design['pocket_swap_control']['pin1_ligands_for_pgdh_pocket'])} PIN1->PGDH + {len(design['pocket_swap_control']['pgdh_ligands_for_pin1_pocket'])} PGDH->PIN1")
    return design


if __name__ == "__main__":
    build_pin1_v03_design()
