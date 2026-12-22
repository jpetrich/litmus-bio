"""M3: Deep 3-Regime Discrimination Benchmark on Target #1 (Holo 15-PGDH + NAD+, P15428).

Regime A: 30 confirmed actives (AID 2427 / 2429 / ChEMBL) vs 60 property-matched, scaffold-distinct
          clean AID 894 Curve-Class-4 inactives (|dMW| <= 20 Da, |dcLogP| <= 0.75, matched charge,
          pairwise Tanimoto < 0.35; MW & cLogP null ROC-AUC strictly verified in [0.47, 0.55]).
Regime B: 20 experimental activity-cliff MMPs (Tanimoto >= 0.50; active <= 5 uM vs AID 894 Inactive).
Regime C: 15 actives + 15 matched inactives folded both Holo (+NAD+) and Apo (-NAD+),
          plus Spearman rho against measured AID 2429 confirmatory AC50s across all confirmed actives.

Fully resumable via SQLite checkpointing (`data/litmus_bio.db` + read-through reuse of `data/graveyard.db`).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from litmus_bio.benchmark.dataset import (
    batch_fetch_pubchem_props,
    extract_clean_inactive_cids,
    extract_confirmed_active_cids,
    fetch_chembl_target_actives,
    load_aid_cid_map,
    select_regime_a_property_matched,
    select_regime_b_activity_cliffs,
    summarize_regime_a_results,
    summarize_regime_b_results,
    summarize_regime_c_results,
)
from litmus_bio.benchmark.reporting import BENCH_DIR, generate_discrimination_report
from litmus_bio.benchmark.runner import compute_target_hash, fold_or_reuse_complex, load_target_spec
from litmus_bio.benchmark.viewer import generate_litmus_explorer
from litmus_bio.cache import LitmusCache
from litmus_bio.config import MSA_CACHE_DIR, PUBCHEM_AID_CACHE_DIR

UNIPROT_ID = "P15428"
TARGET_NAME = "15-PGDH (HPGD)"
HOLO_SLUG = "15-pgdh-holo"
APO_SLUG = "15-pgdh"
ACTIVE_SITE_RESNUMS = {138, 148, 151, 155, 185, 206}
COFACTORS_HOLO = [{"chain_id": "B", "ccd": "NAD"}]
DESIGN_PATH = BENCH_DIR / "P15428_design.json"
OUT_PATH = BENCH_DIR / "P15428.json"


def _load_15pgdh_sequence_and_hashes() -> tuple[str, str, str, Path]:
    apo = load_target_spec(APO_SLUG)
    holo = load_target_spec(HOLO_SLUG)
    seq = str(apo["sequence"])
    apo_hash = str(apo["target_hash"])
    holo_hash = str(holo["target_hash"])
    msa_path = MSA_CACHE_DIR / str(apo["msa_filename"])
    assert compute_target_hash(target_slug=APO_SLUG, sequence=seq) == apo_hash
    return seq, holo_hash, apo_hash, msa_path


def build_or_load_m3_design(cache: LitmusCache, *, rebuild: bool = False) -> dict[str, Any]:
    if DESIGN_PATH.exists() and not rebuild:
        return json.loads(DESIGN_PATH.read_text(encoding="utf-8"))

    print("[M3] Loading cached PubChem AID 894, AID 2427, and AID 2429...")
    aid894 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_894_by_cid.json.gz")
    aid2427 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_2427_by_cid.json.gz")
    aid2429 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_2429_by_cid.json.gz")

    clean_inactive_cids = extract_clean_inactive_cids(aid894)
    act_2427 = extract_confirmed_active_cids(aid2427, max_ac50_um=25.0)
    act_2429 = extract_confirmed_active_cids(aid2429, max_ac50_um=25.0)
    # Remove any CID that ever appeared active/inconclusive in confirmatory assays from clean inactives
    clean_inactive_cids -= set(aid2427.keys()) | set(aid2429.keys())

    print(
        f"[M3] Raw pools: AID 2427 actives={len(act_2427)}, AID 2429 actives={len(act_2429)}, "
        f"clean AID 894 inactives={len(clean_inactive_cids)}"
    )

    # Fetch properties for all confirmatory active CIDs
    conf_cids = sorted(set(act_2427.keys()) | set(act_2429.keys()))
    conf_props = batch_fetch_pubchem_props(conf_cids, cache=cache)

    active_pool_by_ik: dict[str, dict[str, Any]] = {}
    for cid, p in conf_props.items():
        ac50 = act_2429.get(cid)
        if ac50 is None:
            ac50 = act_2427.get(cid)
        src = []
        if cid in act_2427:
            src.append("AID_2427_DSF")
        if cid in act_2429:
            src.append("AID_2429_conf")
        ik = p["inchikey"]
        active_pool_by_ik[ik] = {
            **p,
            "label_name": p["title"],
            "ac50_um": ac50,
            "source": "+".join(src),
            "in_aid2429": cid in act_2429 and act_2429[cid] is not None,
        }

    # Supplement with ChEMBL P15428 confirmed actives (especially nanomolar literature series like SW033291)
    chembl_acts = fetch_chembl_target_actives(UNIPROT_ID, cache=cache, max_ic50_um=15.0)
    for a in chembl_acts:
        ik = a["inchikey"]
        if ik not in active_pool_by_ik:
            active_pool_by_ik[ik] = {**a, "in_aid2429": False}
        elif active_pool_by_ik[ik].get("ac50_um") is None and a.get("ac50_um") is not None:
            active_pool_by_ik[ik]["ac50_um"] = a["ac50_um"]

    # Sort active pool: prefer AID 2429/2427 confirmatory actives first (so Regime C potency correlation has high n),
    # then potent ChEMBL actives
    active_pool = sorted(
        active_pool_by_ik.values(),
        key=lambda a: (
            0 if a.get("in_aid2429") else (1 if "AID_" in str(a.get("source")) else 2),
            float(a["ac50_um"]) if a.get("ac50_um") is not None else 999.0,
            a["inchikey"],
        ),
    )
    print(f"[M3] Clean single-API active pool: {len(active_pool)} unique InChIKeys")

    # Sample a deterministic 2,500-CID pool from clean AID 894 Curve-Class-4 inactives to find tight MW/cLogP/charge matches
    rng = random.Random(42)
    sorted_inact = sorted(clean_inactive_cids)
    sampled_inact_cids = rng.sample(sorted_inact, k=min(2500, len(sorted_inact)))
    print(f"[M3] Fetching PubChem SMILES/properties for {len(sampled_inact_cids)} clean AID 894 inactives...")
    inact_props = batch_fetch_pubchem_props(sampled_inact_cids, cache=cache)
    inactive_pool = [
        {**p, "label_name": p["title"], "ac50_um": None, "source": "AID_894_CC4_Inactive"}
        for p in inact_props.values()
        if p["inchikey"] not in active_pool_by_ik
    ]
    print(f"[M3] Clean single-API inactive pool: {len(inactive_pool)}")

    # Regime A: 30 actives : 60 property-matched, scaffold-distinct inactives
    regime_a = select_regime_a_property_matched(
        active_pool,
        inactive_pool,
        n_actives=30,
        inactives_per_active=2,
        max_tanimoto=0.35,
        mw_tol=20.0,
        clogp_tol=0.75,
        null_auc_bounds=(0.47, 0.55),
    )
    print(
        f"[M3] Regime A LOCKED: {regime_a['n_actives']}:{regime_a['n_inactives']} | "
        f"MW null AUC={regime_a['property_null_checks']['mw']['estimate']} | "
        f"cLogP null AUC={regime_a['property_null_checks']['clogp']['estimate']}"
    )

    # Regime B: 20 experimental activity-cliff MMPs (active <= 5 uM vs AID 894 CC4 Inactive)
    # Include all AID 894 strong actives (<= 5 uM) + AID 2429/2427 actives as MMP query seeds
    aid894_potent = extract_confirmed_active_cids(aid894, max_ac50_um=5.0)
    extra_cids = [c for c in sorted(aid894_potent.keys()) if c not in conf_props][:180]
    extra_props = batch_fetch_pubchem_props(extra_cids, cache=cache)
    mmp_active_seeds = list(active_pool)
    for cid, p in extra_props.items():
        if p["inchikey"] not in active_pool_by_ik:
            mmp_active_seeds.append(
                {**p, "label_name": p["title"], "ac50_um": aid894_potent[cid], "source": "AID_894_Active_le5uM"}
            )

    print(f"[M3] Mining Regime B experimental activity cliffs from {len(mmp_active_seeds)} potent actives...")
    regime_b_pairs = select_regime_b_activity_cliffs(
        mmp_active_seeds,
        clean_inactive_cids,
        cache=cache,
        n_pairs=20,
        min_tanimoto=0.50,
        max_active_ac50_um=5.0,
    )
    print(f"[M3] Regime B LOCKED: {len(regime_b_pairs)} experimental MMP activity-cliff pairs")

    # Regime C: 15 actives + 15 matched inactives (1st matched decoy for each of first 15 Regime A actives)
    ra_acts = [c for c in regime_a["compounds"] if c["label"] == 1][:15]
    ra_inacts_by_act: dict[str, dict[str, Any]] = {}
    for d in regime_a["compounds"]:
        if d["label"] == 0 and d["matched_to_active_ik"] not in ra_inacts_by_act:
            ra_inacts_by_act[d["matched_to_active_ik"]] = d
    rc_inacts = [ra_inacts_by_act[a["inchikey"]] for a in ra_acts if a["inchikey"] in ra_inacts_by_act]
    regime_c_paired = ra_acts + rc_inacts

    # All AID 2429 quantitative actives for potency Spearman rho (up to 35 unique)
    aid2429_quant = [a for a in active_pool if a.get("in_aid2429") and a.get("ac50_um") is not None][:35]

    design = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": UNIPROT_ID,
        "target_name": TARGET_NAME,
        "regime_a": regime_a,
        "regime_b_pairs": regime_b_pairs,
        "regime_c_holo_apo": regime_c_paired,
        "regime_c_aid2429_potency": aid2429_quant,
    }
    DESIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
    DESIGN_PATH.write_text(json.dumps(design, indent=2), encoding="utf-8")
    return design


def _enrich_row(comp: dict[str, Any], fold: dict[str, Any]) -> dict[str, Any]:
    geom = fold.get("geometry") or {}
    return {
        "cid": comp.get("cid"),
        "chembl_id": comp.get("chembl_id"),
        "label_name": comp.get("label_name") or comp.get("title") or comp["inchikey"][:14],
        "smiles": comp["smiles"],
        "inchikey": comp["inchikey"],
        "scaffold": comp.get("scaffold"),
        "mw": comp.get("mw"),
        "clogp": comp.get("clogp"),
        "charge": comp.get("charge"),
        "ac50_um": comp.get("ac50_um"),
        "source": comp.get("source"),
        "label": comp.get("label"),
        "cif_path": fold.get("cif_path"),
        "affinity_probability": fold.get("affinity_probability"),
        "affinity_pred_value": fold.get("affinity_pred_value"),
        "iptm": fold.get("iptm"),
        "plddt_ligand": fold.get("plddt_ligand"),
        "strain_local_kcal": fold.get("strain_local_kcal"),
        "strain_global_kcal": fold.get("strain_global_kcal"),
        "total_hbonds": geom.get("total_hbonds"),
        "active_site_hbonds": geom.get("active_site_hbonds"),
        "active_site_heavy_contacts_4a": geom.get("active_site_heavy_contacts_4a"),
        "min_cofactor_dist_angstrom": geom.get("min_cofactor_dist_angstrom"),
        "wall_clock_sec": fold.get("wall_clock_sec"),
        "source_db": fold.get("source_db"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--design-only", action="store_true", help="Build & verify dataset design without folding")
    parser.add_argument("--rebuild-design", action="store_true")
    args = parser.parse_args()

    cache = LitmusCache()
    seq, holo_hash, apo_hash, msa_path = _load_15pgdh_sequence_and_hashes()
    design = build_or_load_m3_design(cache, rebuild=args.rebuild_design)

    # Deduplicate all required Holo and Apo folds and check cache hit counts
    holo_tasks: dict[str, dict[str, Any]] = {}
    for c in design["regime_a"]["compounds"]:
        holo_tasks[c["inchikey"]] = c
    for p in design["regime_b_pairs"]:
        holo_tasks[p["active"]["inchikey"]] = p["active"]
        holo_tasks[p["inactive"]["inchikey"]] = p["inactive"]
    for c in design["regime_c_holo_apo"]:
        holo_tasks[c["inchikey"]] = c
    for c in design["regime_c_aid2429_potency"]:
        holo_tasks[c["inchikey"]] = c

    apo_tasks: dict[str, dict[str, Any]] = {c["inchikey"]: c for c in design["regime_c_holo_apo"]}

    holo_cached = sum(
        1 for ik in holo_tasks
        if cache.get_cached_fold(target_hash=holo_hash, inchikey=ik, model_version="boltz-2.2.1", preset="full") is not None
    )
    apo_cached = sum(
        1 for ik in apo_tasks
        if cache.get_cached_fold(target_hash=apo_hash, inchikey=ik, model_version="boltz-2.2.1", preset="full") is not None
    )
    n_fresh = (len(holo_tasks) - holo_cached) + (len(apo_tasks) - apo_cached)
    print(
        f"[M3] Fold plan: Holo unique={len(holo_tasks)} (cached={holo_cached}, fresh={len(holo_tasks)-holo_cached}) | "
        f"Apo unique={len(apo_tasks)} (cached={apo_cached}, fresh={len(apo_tasks)-apo_cached}) | "
        f"Est fresh MPS time: ~{n_fresh * 145 / 3600:.2f} hrs"
    )

    if args.design_only:
        return

    t0 = time.perf_counter()
    holo_results: dict[str, dict[str, Any]] = {}
    apo_results: dict[str, dict[str, Any]] = {}
    fresh_times: list[float] = []
    n_reused = 0
    n_fresh_done = 0

    for idx, (ik, comp) in enumerate(holo_tasks.items(), start=1):
        was_cached = (
            cache.get_cached_fold(target_hash=holo_hash, inchikey=ik, model_version="boltz-2.2.1", preset="full")
            is not None
        )
        fold = fold_or_reuse_complex(
            target_slug=HOLO_SLUG,
            target_hash=holo_hash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=COFACTORS_HOLO,
            ligand_chain_id="C",
            msa_path=msa_path,
            active_site_resnums=ACTIVE_SITE_RESNUMS,
            preset="full",
            cache=cache,
        )
        holo_results[ik] = fold
        if was_cached:
            n_reused += 1
        else:
            n_fresh_done += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        if not was_cached or idx % 20 == 0 or idx == len(holo_tasks):
            tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
            print(
                f"[M3 Holo {idx}/{len(holo_tasks)}] {comp.get('label_name', ik[:14])[:28]:28s} "
                f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} "
                f"strain={fold.get('strain_global_kcal')} hb={fold.get('geometry', {}).get('active_site_hbonds')} "
                f"({tag})",
                flush=True,
            )

    for idx, (ik, comp) in enumerate(apo_tasks.items(), start=1):
        was_cached = (
            cache.get_cached_fold(target_hash=apo_hash, inchikey=ik, model_version="boltz-2.2.1", preset="full")
            is not None
        )
        fold = fold_or_reuse_complex(
            target_slug=APO_SLUG,
            target_hash=apo_hash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=[],
            ligand_chain_id="B",
            msa_path=msa_path,
            active_site_resnums=ACTIVE_SITE_RESNUMS,
            preset="full",
            cache=cache,
        )
        apo_results[ik] = fold
        if was_cached:
            n_reused += 1
        else:
            n_fresh_done += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        if not was_cached or idx % 10 == 0 or idx == len(apo_tasks):
            tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
            print(
                f"[M3 Apo {idx}/{len(apo_tasks)}] {comp.get('label_name', ik[:14])[:28]:28s} "
                f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} "
                f"({tag})",
                flush=True,
            )

    # Assemble & statistically evaluate all 3 regimes
    ra_rows = [_enrich_row(c, holo_results[c["inchikey"]]) for c in design["regime_a"]["compounds"]]
    ra_summary = summarize_regime_a_results(ra_rows, UNIPROT_ID)

    rb_pairs = []
    for p in design["regime_b_pairs"]:
        rb_pairs.append(
            {
                "pair_id": p["pair_id"],
                "tanimoto": p["tanimoto"],
                "active": _enrich_row(p["active"], holo_results[p["active"]["inchikey"]]),
                "inactive": _enrich_row(p["inactive"], holo_results[p["inactive"]["inchikey"]]),
            }
        )
    rb_summary = summarize_regime_b_results(rb_pairs)

    rc_paired = []
    for c in design["regime_c_holo_apo"]:
        hf = holo_results[c["inchikey"]]
        af = apo_results[c["inchikey"]]
        if hf.get("affinity_probability") is not None and af.get("affinity_probability") is not None:
            rc_paired.append(
                {
                    "inchikey": c["inchikey"],
                    "label_name": c.get("label_name"),
                    "label": c["label"],
                    "holo_prob": hf["affinity_probability"],
                    "apo_prob": af["affinity_probability"],
                    "holo_val": hf["affinity_pred_value"],
                    "apo_val": af["affinity_pred_value"],
                    "holo_strain": hf.get("strain_global_kcal"),
                    "apo_strain": af.get("strain_global_kcal"),
                }
            )
    rc_potency = [_enrich_row(c, holo_results[c["inchikey"]]) for c in design["regime_c_aid2429_potency"]]
    rc_summary = summarize_regime_c_results(rc_paired, rc_potency)

    out_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": UNIPROT_ID,
        "target_name": TARGET_NAME,
        "target_slug": HOLO_SLUG,
        "protein_family": "Short-chain dehydrogenase/reductase (SDR)",
        "domain_label": "Full catalytic domain (1-266)",
        "sequence_length": len(seq),
        "cofactor_state": "Holo (+NAD+)",
        "cofactors": COFACTORS_HOLO,
        "ligand_chain_id": "C",
        "preset": "full",
        "data_provenance": "PubChem AID 2427 (DSF) + AID 2429 (confirmatory) + ChEMBL P15428 actives vs AID 894 Curve-Class-4 inactives",
        "n_reused_from_cache": n_reused,
        "n_fresh_mps_folds": n_fresh_done,
        "median_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "regime_a": ra_summary,
        "regime_b": rb_summary,
        "regime_c": rc_summary,
    }
    OUT_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    md_path = generate_discrimination_report()
    html_path = generate_litmus_explorer()
    print(f"[M3 DONE] Saved {OUT_PATH}, updated {md_path} and {html_path}")


if __name__ == "__main__":
    main()
