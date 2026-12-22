"""M4: Target #2 (Holo HSD17B4 + NAD+, P51659 SDR Domain 1-305) + Cross-SDR Selectivity Matrix.

Runs the identical 3-regime benchmark on sister SDR dehydrogenase HSD17B4:
- Regime A: 25 confirmed/potent HSD17B4 actives vs 50 property-matched, scaffold-distinct clean AID 893
            Curve-Class-4 inactives (MW & cLogP null ROC-AUC strictly verified in [0.47, 0.55]).
- Regime B: 15 experimental activity-cliff MMPs (Tanimoto >= 0.50; active <= 5 uM vs AID 893 Inactive).
- Regime C: 12 actives + 12 matched inactives folded both Holo (+NAD+) and Apo (-NAD+),
            plus potency Spearman rho against measured HSD17B4 AC50s.
- Cross-SDR Selectivity Matrix: 10 15-PGDH-selective actives (AID 894/2429 Active, AID 893 Inactive) +
  10 HSD17B4-selective actives (AID 893 Active <= 5 uM, AID 894 Inactive) co-folded against BOTH
  15-pgdh-holo and hsd17b4-sdr-holo to measure true within-family selectivity (Delta prob ROC-AUC).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import UTC, datetime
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
from litmus_bio.benchmark.runner import fold_or_reuse_complex, load_target_spec
from litmus_bio.benchmark.stats import bootstrap_roc_auc_ci, clopper_pearson_ci
from litmus_bio.benchmark.viewer import generate_litmus_explorer
from litmus_bio.cache import LitmusCache
from litmus_bio.config import MSA_CACHE_DIR, PUBCHEM_AID_CACHE_DIR

UNIPROT_ID = "P51659"
TARGET_NAME = "HSD17B4 (17b-HSD4 SDR)"
HOLO_SLUG = "hsd17b4-sdr-holo"
APO_SLUG = "hsd17b4-sdr-apo"
ACTIVE_SITE_RESNUMS = {151, 153, 161, 164, 168}
COFACTORS_HOLO = [{"chain_id": "B", "ccd": "NAD"}]

DESIGN_PATH = BENCH_DIR / "P51659_design.json"
OUT_PATH = BENCH_DIR / "P51659.json"
CROSS_OUT_PATH = BENCH_DIR / "cross_P15428_vs_P51659.json"


def _load_sequences_and_hashes() -> dict[str, Any]:
    hsd = load_target_spec(HOLO_SLUG)
    hsd_apo = load_target_spec(APO_SLUG)
    pgdh = load_target_spec("15-pgdh")
    pgdh_holo = load_target_spec("15-pgdh-holo")
    return {
        "hsd_seq": str(hsd["sequence"]),
        "hsd_holo_hash": str(hsd["target_hash"]),
        "hsd_apo_hash": str(hsd_apo["target_hash"]),
        "hsd_msa": MSA_CACHE_DIR / str(hsd["msa_filename"]),
        "pgdh_seq": str(pgdh["sequence"]),
        "pgdh_holo_hash": str(pgdh_holo["target_hash"]),
        "pgdh_msa": MSA_CACHE_DIR / str(pgdh["msa_filename"]),
    }


def _select_diverse_cids(
    props_list: list[dict[str, Any]],
    n_target: int,
    max_tanimoto: float = 0.45,
) -> list[dict[str, Any]]:
    from rdkit import DataStructs

    from litmus_bio.benchmark.baselines import morgan_fp

    chosen: list[dict[str, Any]] = []
    chosen_fps: list[Any] = []
    seen_conn: set[str] = set()
    for p in props_list:
        if len(chosen) >= n_target:
            break
        conn = p["inchikey"].split("-")[0]
        if conn in seen_conn or not (160.0 <= p["mw"] <= 520.0):
            continue
        fp = morgan_fp(p["smiles"])
        if fp is None:
            continue
        if chosen_fps and max(DataStructs.BulkTanimotoSimilarity(fp, chosen_fps)) >= max_tanimoto:
            continue
        chosen.append(p)
        chosen_fps.append(fp)
        seen_conn.add(conn)
    return chosen


def build_or_load_m4_design(cache: LitmusCache, *, rebuild: bool = False) -> dict[str, Any]:
    if DESIGN_PATH.exists() and not rebuild:
        return json.loads(DESIGN_PATH.read_text(encoding="utf-8"))

    print("[M4] Loading cached PubChem AID 893 (HSD17B4), AID 894 & AID 2429 (15-PGDH)...")
    aid893 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_893_by_cid.json.gz")
    aid894 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_894_by_cid.json.gz")
    aid2429 = load_aid_cid_map(PUBCHEM_AID_CACHE_DIR / "aid_2429_by_cid.json.gz")

    hsd_clean_inact = extract_clean_inactive_cids(aid893)
    hsd_potent_act = extract_confirmed_active_cids(aid893, max_ac50_um=5.0)
    hsd_all_act = extract_confirmed_active_cids(aid893, max_ac50_um=20.0)

    pgdh_clean_inact = extract_clean_inactive_cids(aid894)
    pgdh_conf_act = extract_confirmed_active_cids(aid2429, max_ac50_um=15.0)
    pgdh_894_potent = extract_confirmed_active_cids(aid894, max_ac50_um=3.0)

    print(
        f"[M4] HSD17B4 AID 893: clean_inactive={len(hsd_clean_inact)}, "
        f"active<=5uM={len(hsd_potent_act)}, active<=20uM={len(hsd_all_act)}"
    )

    # Active pool: ChEMBL CHEMBL5814 confirmed actives + potent AID 893 actives (<= 5 uM)
    chembl_acts = fetch_chembl_target_actives(UNIPROT_ID, cache=cache, max_ic50_um=15.0)
    potent_cids_sorted = sorted(
        hsd_potent_act.keys(),
        key=lambda c: (hsd_potent_act[c] if hsd_potent_act[c] is not None else 99.0, c),
    )[:300]
    aid893_act_props = batch_fetch_pubchem_props(potent_cids_sorted, cache=cache)

    active_pool_by_ik: dict[str, dict[str, Any]] = {}
    for a in chembl_acts:
        active_pool_by_ik[a["inchikey"]] = {**a, "priority": 0}
    for cid, p in aid893_act_props.items():
        ik = p["inchikey"]
        if ik not in active_pool_by_ik:
            active_pool_by_ik[ik] = {
                **p,
                "label_name": p["title"],
                "ac50_um": hsd_potent_act.get(cid),
                "source": "AID_893_Active_le5uM",
                "priority": 1,
            }
        elif active_pool_by_ik[ik].get("cid") is None:
            active_pool_by_ik[ik]["cid"] = cid

    active_pool = sorted(
        active_pool_by_ik.values(),
        key=lambda a: (
            a["priority"],
            float(a["ac50_um"]) if a.get("ac50_um") is not None else 999.0,
            a["inchikey"],
        ),
    )

    # Sample 2,500 clean AID 893 Curve-Class-4 inactives
    rng = random.Random(101)
    sorted_inact = sorted(hsd_clean_inact)
    sampled_inact_cids = rng.sample(sorted_inact, k=min(2500, len(sorted_inact)))
    inact_props = batch_fetch_pubchem_props(sampled_inact_cids, cache=cache)
    inactive_pool = [
        {**p, "label_name": p["title"], "ac50_um": None, "source": "AID_893_CC4_Inactive"}
        for p in inact_props.values()
        if p["inchikey"] not in active_pool_by_ik
    ]

    regime_a = select_regime_a_property_matched(
        active_pool,
        inactive_pool,
        n_actives=25,
        inactives_per_active=2,
        max_tanimoto=0.35,
        mw_tol=20.0,
        clogp_tol=0.75,
        null_auc_bounds=(0.47, 0.55),
    )
    print(
        f"[M4] Regime A LOCKED: {regime_a['n_actives']}:{regime_a['n_inactives']} | "
        f"MW null AUC={regime_a['property_null_checks']['mw']['estimate']} | "
        f"cLogP null AUC={regime_a['property_null_checks']['clogp']['estimate']}"
    )

    # Regime B: 15 experimental activity-cliff MMPs on HSD17B4
    regime_b_pairs = select_regime_b_activity_cliffs(
        active_pool,
        hsd_clean_inact,
        cache=cache,
        n_pairs=15,
        min_tanimoto=0.50,
        max_active_ac50_um=5.0,
    )
    print(f"[M4] Regime B LOCKED: {len(regime_b_pairs)} experimental MMP activity-cliff pairs")

    # Regime C: 12 actives + 12 matched inactives Holo vs Apo + quantitative actives for Spearman rho
    ra_acts = [c for c in regime_a["compounds"] if c["label"] == 1][:12]
    ra_inacts_by_act: dict[str, dict[str, Any]] = {}
    for d in regime_a["compounds"]:
        if d["label"] == 0 and d["matched_to_active_ik"] not in ra_inacts_by_act:
            ra_inacts_by_act[d["matched_to_active_ik"]] = d
    rc_inacts = [ra_inacts_by_act[a["inchikey"]] for a in ra_acts if a["inchikey"] in ra_inacts_by_act]
    regime_c_paired = ra_acts + rc_inacts
    regime_c_potency = [c for c in regime_a["compounds"] if c["label"] == 1 and c.get("ac50_um") is not None]

    # Cross-SDR Selectivity Matrix:
    # 1) 15-PGDH-selective: confirmed in AID 2429 (or potent <= 3 uM in AID 894) AND clean Inactive in AID 893
    pgdh_sel_cids = sorted(
        (set(pgdh_conf_act.keys()) | set(pgdh_894_potent.keys())) & hsd_clean_inact,
        key=lambda c: (0 if c in pgdh_conf_act else 1, pgdh_conf_act.get(c) or pgdh_894_potent.get(c) or 99.0, c),
    )[:80]
    # 2) HSD17B4-selective: potent <= 5 uM in AID 893 AND clean Inactive in AID 894
    hsd_sel_cids = sorted(
        set(hsd_potent_act.keys()) & pgdh_clean_inact,
        key=lambda c: (hsd_potent_act.get(c) or 99.0, c),
    )[:80]
    sel_props = batch_fetch_pubchem_props(pgdh_sel_cids + hsd_sel_cids, cache=cache)

    pgdh_sel_list = _select_diverse_cids(
        [
            {
                **sel_props[c],
                "label_name": sel_props[c]["title"],
                "true_selective_for": "15-PGDH",
                "pgdh_ac50_um": pgdh_conf_act.get(c) or pgdh_894_potent.get(c),
                "hsd17b4_outcome": "Inactive (AID 893)",
            }
            for c in pgdh_sel_cids
            if c in sel_props
        ],
        n_target=10,
    )
    hsd_sel_list = _select_diverse_cids(
        [
            {
                **sel_props[c],
                "label_name": sel_props[c]["title"],
                "true_selective_for": "HSD17B4",
                "hsd17b4_ac50_um": hsd_potent_act.get(c),
                "pgdh_outcome": "Inactive (AID 894)",
            }
            for c in hsd_sel_cids
            if c in sel_props
        ],
        n_target=10,
    )
    print(
        f"[M4] Cross-SDR selectivity locked: {len(pgdh_sel_list)} 15-PGDH-selective + "
        f"{len(hsd_sel_list)} HSD17B4-selective"
    )

    design = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": UNIPROT_ID,
        "target_name": TARGET_NAME,
        "regime_a": regime_a,
        "regime_b_pairs": regime_b_pairs,
        "regime_c_holo_apo": regime_c_paired,
        "regime_c_potency": regime_c_potency,
        "cross_sdr_compounds": pgdh_sel_list + hsd_sel_list,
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
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--rebuild-design", action="store_true")
    args = parser.parse_args()

    cache = LitmusCache()
    meta = _load_sequences_and_hashes()
    design = build_or_load_m4_design(cache, rebuild=args.rebuild_design)

    hsd_holo_tasks: dict[str, dict[str, Any]] = {}
    for c in design["regime_a"]["compounds"]:
        hsd_holo_tasks[c["inchikey"]] = c
    for p in design["regime_b_pairs"]:
        hsd_holo_tasks[p["active"]["inchikey"]] = p["active"]
        hsd_holo_tasks[p["inactive"]["inchikey"]] = p["inactive"]
    for c in design["regime_c_holo_apo"]:
        hsd_holo_tasks[c["inchikey"]] = c
    for c in design["cross_sdr_compounds"]:
        hsd_holo_tasks[c["inchikey"]] = c

    hsd_apo_tasks: dict[str, dict[str, Any]] = {c["inchikey"]: c for c in design["regime_c_holo_apo"]}
    pgdh_cross_tasks: dict[str, dict[str, Any]] = {c["inchikey"]: c for c in design["cross_sdr_compounds"]}

    print(
        f"[M4] Fold plan: HSD17B4-Holo={len(hsd_holo_tasks)}, HSD17B4-Apo={len(hsd_apo_tasks)}, "
        f"Cross-15PGDH-Holo={len(pgdh_cross_tasks)}"
    )
    if args.design_only:
        return

    t0 = time.perf_counter()
    hsd_holo_res: dict[str, dict[str, Any]] = {}
    hsd_apo_res: dict[str, dict[str, Any]] = {}
    pgdh_cross_res: dict[str, dict[str, Any]] = {}
    fresh_times: list[float] = []
    n_reused = 0
    n_fresh = 0

    for idx, (ik, comp) in enumerate(hsd_holo_tasks.items(), start=1):
        was_cached = (
            cache.get_cached_fold(target_hash=meta["hsd_holo_hash"], inchikey=ik, model_version="boltz-2.2.1", preset="full")
            is not None
        )
        fold = fold_or_reuse_complex(
            target_slug=HOLO_SLUG,
            target_hash=meta["hsd_holo_hash"],
            sequence=meta["hsd_seq"],
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=COFACTORS_HOLO,
            ligand_chain_id="C",
            msa_path=meta["hsd_msa"],
            active_site_resnums=ACTIVE_SITE_RESNUMS,
            preset="full",
            cache=cache,
        )
        hsd_holo_res[ik] = fold
        if was_cached:
            n_reused += 1
        else:
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        if not was_cached or idx % 20 == 0 or idx == len(hsd_holo_tasks):
            tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
            print(
                f"[M4 HSD-Holo {idx}/{len(hsd_holo_tasks)}] {comp.get('label_name', ik[:14])[:28]:28s} "
                f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} ({tag})",
                flush=True,
            )

    for idx, (ik, comp) in enumerate(hsd_apo_tasks.items(), start=1):
        was_cached = (
            cache.get_cached_fold(target_hash=meta["hsd_apo_hash"], inchikey=ik, model_version="boltz-2.2.1", preset="full")
            is not None
        )
        fold = fold_or_reuse_complex(
            target_slug=APO_SLUG,
            target_hash=meta["hsd_apo_hash"],
            sequence=meta["hsd_seq"],
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=[],
            ligand_chain_id="B",
            msa_path=meta["hsd_msa"],
            active_site_resnums=ACTIVE_SITE_RESNUMS,
            preset="full",
            cache=cache,
        )
        hsd_apo_res[ik] = fold
        if was_cached:
            n_reused += 1
        else:
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        if not was_cached or idx % 10 == 0 or idx == len(hsd_apo_tasks):
            tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
            print(
                f"[M4 HSD-Apo {idx}/{len(hsd_apo_tasks)}] {comp.get('label_name', ik[:14])[:28]:28s} "
                f"prob={fold.get('affinity_probability')} ({tag})",
                flush=True,
            )

    for idx, (ik, comp) in enumerate(pgdh_cross_tasks.items(), start=1):
        was_cached = (
            cache.get_cached_fold(target_hash=meta["pgdh_holo_hash"], inchikey=ik, model_version="boltz-2.2.1", preset="full")
            is not None
        )
        fold = fold_or_reuse_complex(
            target_slug="15-pgdh-holo",
            target_hash=meta["pgdh_holo_hash"],
            sequence=meta["pgdh_seq"],
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=COFACTORS_HOLO,
            ligand_chain_id="C",
            msa_path=meta["pgdh_msa"],
            active_site_resnums={138, 148, 151, 155, 185, 206},
            preset="full",
            cache=cache,
        )
        pgdh_cross_res[ik] = fold
        if not was_cached or idx % 10 == 0 or idx == len(pgdh_cross_tasks):
            tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
            print(
                f"[M4 Cross-15PGDH {idx}/{len(pgdh_cross_tasks)}] {comp.get('label_name', ik[:14])[:28]:28s} "
                f"prob={fold.get('affinity_probability')} ({tag})",
                flush=True,
            )

    # Summarize HSD17B4 3 regimes
    ra_rows = [_enrich_row(c, hsd_holo_res[c["inchikey"]]) for c in design["regime_a"]["compounds"]]
    ra_summary = summarize_regime_a_results(ra_rows, UNIPROT_ID)

    rb_pairs = [
        {
            "pair_id": p["pair_id"],
            "tanimoto": p["tanimoto"],
            "active": _enrich_row(p["active"], hsd_holo_res[p["active"]["inchikey"]]),
            "inactive": _enrich_row(p["inactive"], hsd_holo_res[p["inactive"]["inchikey"]]),
        }
        for p in design["regime_b_pairs"]
    ]
    rb_summary = summarize_regime_b_results(rb_pairs)

    rc_paired = []
    for c in design["regime_c_holo_apo"]:
        hf = hsd_holo_res[c["inchikey"]]
        af = hsd_apo_res[c["inchikey"]]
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
                }
            )
    rc_potency = [_enrich_row(c, hsd_holo_res[c["inchikey"]]) for c in design["regime_c_potency"]]
    rc_summary = summarize_regime_c_results(rc_paired, rc_potency)

    out_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": UNIPROT_ID,
        "target_name": TARGET_NAME,
        "target_slug": HOLO_SLUG,
        "protein_family": "Short-chain dehydrogenase/reductase (SDR)",
        "domain_label": "SDR catalytic domain (1-305)",
        "sequence_length": len(meta["hsd_seq"]),
        "cofactor_state": "Holo (+NAD+)",
        "cofactors": COFACTORS_HOLO,
        "ligand_chain_id": "C",
        "preset": "full",
        "data_provenance": "ChEMBL CHEMBL5814 + PubChem AID 893 potent actives (<=5 uM) vs AID 893 Curve-Class-4 inactives",
        "n_reused_from_cache": n_reused,
        "n_fresh_mps_folds": n_fresh,
        "median_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "regime_a": ra_summary,
        "regime_b": rb_summary,
        "regime_c": rc_summary,
    }
    OUT_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Cross-SDR Selectivity Matrix evaluation
    cross_rows: list[dict[str, Any]] = []
    y_sel: list[int] = []
    d_prob_list: list[float] = []
    d_val_list: list[float] = []
    dir_wins = 0
    for c in design["cross_sdr_compounds"]:
        ik = c["inchikey"]
        fa = pgdh_cross_res[ik]
        fb = hsd_holo_res[ik]
        pa = fa.get("affinity_probability")
        pb = fb.get("affinity_probability")
        va = fa.get("affinity_pred_value")
        vb = fb.get("affinity_pred_value")
        is_pgdh = c["true_selective_for"] == "15-PGDH"
        dp = round(float(pa) - float(pb), 4) if (pa is not None and pb is not None) else None
        dv = round((-float(va)) - (-float(vb)), 4) if (va is not None and vb is not None) else None
        ok = (dp > 0) if is_pgdh else (dp < 0) if dp is not None else False
        if dp is not None:
            y_sel.append(1 if is_pgdh else 0)
            d_prob_list.append(dp)
            if ok:
                dir_wins += 1
        if dv is not None:
            d_val_list.append(dv)
        cross_rows.append(
            {
                "label": f"{c.get('label_name', ik[:12])} (CID {c.get('cid')})",
                "cid": c.get("cid"),
                "inchikey": ik,
                "true_selective_for": c["true_selective_for"],
                "prob_a": pa,
                "prob_b": pb,
                "val_a": va,
                "val_b": vb,
                "delta_prob": dp,
                "delta_neg_log10_um": dv,
                "direction_correct": ok,
            }
        )

    cross_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": "Within-Family SDR Selectivity: 15-PGDH (`P15428`) vs HSD17B4 (`P51659`)",
        "target_a_name": "15-PGDH",
        "target_a_slug": "15-pgdh-holo",
        "target_b_name": "HSD17B4",
        "target_b_slug": "hsd17b4-sdr-holo",
        "n_target_a_selective": sum(1 for c in design["cross_sdr_compounds"] if c["true_selective_for"] == "15-PGDH"),
        "n_target_b_selective": sum(1 for c in design["cross_sdr_compounds"] if c["true_selective_for"] == "HSD17B4"),
        "delta_prob_roc_auc": bootstrap_roc_auc_ci(y_sel, d_prob_list).model_dump(),
        "delta_val_roc_auc": bootstrap_roc_auc_ci(y_sel, d_val_list).model_dump() if len(d_val_list) == len(y_sel) else None,
        "direction_accuracy": clopper_pearson_ci(dir_wins, len(y_sel)).model_dump(),
        "rows": cross_rows,
    }
    CROSS_OUT_PATH.write_text(json.dumps(cross_payload, indent=2), encoding="utf-8")

    md_path = generate_discrimination_report()
    html_path = generate_litmus_explorer()
    print(f"[M4 DONE] Saved {OUT_PATH} + {CROSS_OUT_PATH}, updated {md_path} and {html_path}")


if __name__ == "__main__":
    main()
