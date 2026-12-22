"""Stage 4: Controlled Source-Deconfounded PIN1 (Q13526) Pilot + 60-Ligand Pocket-Swap Mismatched-Protein Control.

Executes `--use_potentials` (`preset="full"`) Boltz-2 MPS co-folds with SQLite checkpointing per fold:
1. PIN1 (`Q13526`, 163 AA, cached `pin1-apo` MSA):
   - Regime A (15:30 source-matched, 100% novel PDB < 0.40)
   - Regime B (16 same-source close activity-cliff pairs, Tanimoto >= 0.50)
   - Pocket-Swap Reverse Arm (15 novel 15-PGDH actives + 15 matched 15-PGDH inactives in PIN1 pocket)
2. Holo 15-PGDH + NAD+ (`P15428`, 266 AA, cached `15-pgdh` MSA):
   - Pocket-Swap Forward Arm (15 novel PIN1 actives + 15 matched PIN1 inactives in Holo 15-PGDH pocket)
   (The 30 15-PGDH ligands in Holo 15-PGDH are already cached in `P15428.json` -> zero extra folds!)

Outputs:
- `data/benchmarks/litmus_benchmarks/Q13526.json`
- `data/benchmarks/litmus_benchmarks/pocket_swap_Q13526_vs_P15428.json`
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

from litmus_bio.benchmark.dataset import (
    summarize_regime_a_results,
    summarize_regime_b_results,
    summarize_regime_c_results,
    validate_target_design_invariants,
)
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.benchmark.runner import (
    compute_target_hash,
    enforce_preflight_guard,
    fold_or_reuse_complex,
    load_target_spec,
    prune_transient_boltz_scratch,
)
from litmus_bio.benchmark.stats import (
    bootstrap_roc_auc_ci,
    clopper_pearson_ci,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.config import MSA_CACHE_DIR, REPO_LITMUS_DB_PATH, free_disk_gib

DESIGN_PATH = BENCH_DIR / "Q13526_design_v03_deconfounded.json"
OUT_PIN1_PATH = BENCH_DIR / "Q13526.json"
OUT_SWAP_PATH = BENCH_DIR / "pocket_swap_Q13526_vs_P15428.json"

PIN1_SLUG = "pin1-apo"
PIN1_MSA = MSA_CACHE_DIR / "pin1-apo_d8766228613d.a3m"
PIN1_ACTIVE_SITE = {63, 68, 69, 113, 114, 131, 154}

PGDH_SLUG = "15-pgdh-holo"
PGDH_MSA = MSA_CACHE_DIR / "15-pgdh_896d919bf653.a3m"
PGDH_ACTIVE_SITE = {138, 148, 151, 155, 185, 206}
PGDH_COFACTORS = [{"chain_id": "B", "ccd": "NAD"}]


def _load_pgdh_holo_seq_and_hash() -> tuple[str, str]:
    spec = load_target_spec("15-pgdh-holo")
    return str(spec["sequence"]), str(spec["target_hash"])


def _enrich(comp: dict[str, Any], fold: dict[str, Any]) -> dict[str, Any]:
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
        "source_family": comp.get("source_family"),
        "label": int(comp["label"]),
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
    design = enforce_preflight_guard(DESIGN_PATH)
    inv = validate_target_design_invariants(design, max_active_ac50_um=15.0, max_mmp_active_ac50_um=10.0)
    print(f"[STAGE 4 PILOT] Pre-run manifest preflight & invariant check PASSED: {inv}", flush=True)

    pin1_seq = str(design["sequence"])
    pin1_hash = compute_target_hash(target_slug=PIN1_SLUG, sequence=pin1_seq, cofactors=[])
    pgdh_seq, pgdh_hash = _load_pgdh_holo_seq_and_hash()

    cache = LitmusCache(REPO_LITMUS_DB_PATH)
    t_start = time.monotonic()

    # -------------------------------------------------------------------------
    # PART 1: Collect unique PIN1 ligands (Regime A + Regime B + Pocket-Swap PGDH->PIN1)
    # -------------------------------------------------------------------------
    pin1_unique: dict[str, dict[str, Any]] = {}
    for c in design["regime_a"]["compounds"]:
        pin1_unique.setdefault(c["inchikey"], c)
    for pr in design["regime_b_pairs"]:
        pin1_unique.setdefault(pr["active"]["inchikey"], pr["active"])
        pin1_unique.setdefault(pr["inactive"]["inchikey"], pr["inactive"])
    for c in design["pocket_swap_control"]["pgdh_ligands_for_pin1_pocket"]:
        pin1_unique.setdefault(c["inchikey"], c)

    pgdh_unique: dict[str, dict[str, Any]] = {}
    for c in design["pocket_swap_control"]["pin1_ligands_for_pgdh_pocket"]:
        pgdh_unique.setdefault(c["inchikey"], c)

    print(
        f"[STAGE 4 PILOT] Planned complexes (before cache reuse): "
        f"PIN1={len(pin1_unique)} + Holo-15-PGDH_swap={len(pgdh_unique)} = {len(pin1_unique) + len(pgdh_unique)}",
        flush=True,
    )

    pin1_folds: dict[str, dict[str, Any]] = {}
    n_fresh = 0
    n_reused = 0
    wall_secs: list[float] = []

    for idx, (ik, comp) in enumerate(pin1_unique.items(), start=1):
        prune_transient_boltz_scratch()
        fold = fold_or_reuse_complex(
            target_slug=PIN1_SLUG,
            target_hash=pin1_hash,
            sequence=pin1_seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=[],
            msa_path=PIN1_MSA if PIN1_MSA.exists() else None,
            active_site_resnums=PIN1_ACTIVE_SITE,
            preset="full",
            cache=cache,
        )
        pin1_folds[ik] = fold
        if fold.get("execution_status") == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                wall_secs.append(float(fold["wall_clock_sec"]))
        else:
            n_reused += 1
        med_s = float(np.median(wall_secs)) if wall_secs else 0.0
        print(
            f"[PIN1 {idx}/{len(pin1_unique)}] {comp.get('label_name', ik[:14])[:28]:28s} "
            f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} "
            f"src={fold.get('source_db')} wall={fold.get('wall_clock_sec')}s med={med_s:.1f}s "
            f"disk={free_disk_gib():.1f}GiB",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # PART 2: Fold 30 PIN1 ligands inside Holo 15-PGDH + NAD+ (Pocket-Swap Forward Arm)
    # -------------------------------------------------------------------------
    pgdh_folds: dict[str, dict[str, Any]] = {}
    pgdh_wall_secs: list[float] = []
    for idx, (ik, comp) in enumerate(pgdh_unique.items(), start=1):
        prune_transient_boltz_scratch()
        fold = fold_or_reuse_complex(
            target_slug=PGDH_SLUG,
            target_hash=pgdh_hash,
            sequence=pgdh_seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=PGDH_COFACTORS,
            msa_path=PGDH_MSA if PGDH_MSA.exists() else None,
            active_site_resnums=PGDH_ACTIVE_SITE,
            preset="full",
            cache=cache,
        )
        pgdh_folds[ik] = fold
        if fold.get("execution_status") == "executed_fresh" and fold.get("wall_clock_sec"):
            pgdh_wall_secs.append(float(fold["wall_clock_sec"]))
        med_p = float(np.median(pgdh_wall_secs)) if pgdh_wall_secs else 0.0
        print(
            f"[SWAP PIN1->PGDH {idx}/{len(pgdh_unique)}] {comp.get('label_name', ik[:14])[:28]:28s} "
            f"prob_pgdh={fold.get('affinity_probability')} prob_pin1={pin1_folds[ik].get('affinity_probability')} "
            f"src={fold.get('source_db')} wall={fold.get('wall_clock_sec')}s med={med_p:.1f}s "
            f"disk={free_disk_gib():.1f}GiB",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # PART 3: Summarize Deconfounded PIN1 Benchmark (Q13526.json)
    # -------------------------------------------------------------------------
    ra_rows = [_enrich(c, pin1_folds[c["inchikey"]]) for c in design["regime_a"]["compounds"]]
    ra_summary = summarize_regime_a_results(ra_rows, "Q13526", n_boot=2000, seed=42)
    ra_summary["protein_blind_pre_fold_check"] = design["protein_blind_pre_fold_check"]
    ra_summary["arm_counts"] = design["regime_a"]["arm_counts"]

    # Per-arm breakdown (qhts_deck vs medchem_lit)
    arm_metrics: dict[str, Any] = {}
    for arm in ("qhts_deck", "medchem_lit"):
        sub = [r for r in ra_rows if r.get("source_family") == arm and r.get("affinity_probability") is not None]
        y_a = [int(r["label"]) for r in sub]
        p_a = [float(r["affinity_probability"]) for r in sub]
        if len(set(y_a)) == 2:
            arm_metrics[arm] = {
                "n_pos": int(sum(y_a)),
                "n_neg": int(len(y_a) - sum(y_a)),
                "boltz_prob_roc_auc": bootstrap_roc_auc_ci(y_a, p_a, n_boot=2000, seed=42).model_dump(),
            }
    ra_summary["per_source_arm_metrics"] = arm_metrics

    rb_pairs = [
        {
            "pair_id": pr["pair_id"],
            "tanimoto": pr["tanimoto"],
            "same_murcko_scaffold": pr.get("same_murcko_scaffold"),
            "source_family": pr.get("source_family"),
            "active": _enrich(pr["active"], pin1_folds[pr["active"]["inchikey"]]),
            "inactive": _enrich(pr["inactive"], pin1_folds[pr["inactive"]["inchikey"]]),
        }
        for pr in design["regime_b_pairs"]
    ]
    rb_summary = summarize_regime_b_results(rb_pairs)

    rc_pot_rows = [
        _enrich(c, pin1_folds[c["inchikey"]])
        for c in design["regime_c_potency"]
        if c["inchikey"] in pin1_folds
    ]
    rc_summary = summarize_regime_c_results([], rc_pot_rows, n_boot=2000, seed=42)

    pin1_out = {
        "version": "0.3.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": "Q13526",
        "target_name": "PIN1 (Source-Deconfounded v0.3)",
        "target_slug": PIN1_SLUG,
        "protein_family": design["protein_family"],
        "domain_label": design["domain_label"],
        "sequence_length": design["sequence_length"],
        "cofactor_state": design["cofactor_state"],
        "data_provenance": design["deconfounding_protocol"],
        "preset": "full",
        "median_wall_sec": round(float(np.median(wall_secs)), 1) if wall_secs else None,
        "n_reused_from_cache": n_reused,
        "n_fresh_mps_folds": n_fresh,
        "target_annotation_conflicts": [],
        "regime_a": ra_summary,
        "regime_b": rb_summary,
        "regime_c": rc_summary,
    }
    OUT_PIN1_PATH.write_text(json.dumps(pin1_out, indent=2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # PART 4: Summarize 60-Ligand Mismatched-Protein ("Pocket-Swap") Control
    # -------------------------------------------------------------------------
    p15_json = json.loads((BENCH_DIR / "P15428.json").read_text(encoding="utf-8"))
    p15_inacts = [
        float(r["affinity_probability"])
        for r in p15_json["regime_a"]["rows"]
        if int(r["label"]) == 0 and r.get("affinity_probability") is not None
    ]
    pin1_inacts = [
        float(r["affinity_probability"])
        for r in ra_rows
        if int(r["label"]) == 0 and r.get("affinity_probability") is not None
    ]
    mu_pgdh, sd_pgdh = float(np.mean(p15_inacts)), float(np.std(p15_inacts, ddof=1))
    mu_pin1, sd_pin1 = float(np.mean(pin1_inacts)), float(np.std(pin1_inacts, ddof=1))

    # Arm A: 30 PIN1 ligands scored in PIN1 (correct) vs Holo 15-PGDH (wrong)
    arm_pin1_rows: list[dict[str, Any]] = []
    for c in design["pocket_swap_control"]["pin1_ligands_for_pgdh_pocket"]:
        ik = c["inchikey"]
        p_corr = pin1_folds[ik].get("affinity_probability")
        p_wrong = pgdh_folds[ik].get("affinity_probability")
        if p_corr is None or p_wrong is None:
            continue
        zc = (float(p_corr) - mu_pin1) / sd_pin1
        zw = (float(p_wrong) - mu_pgdh) / sd_pgdh
        arm_pin1_rows.append(
            {
                "inchikey": ik,
                "label_name": c.get("label_name") or ik[:14],
                "label": int(c["label"]),
                "source_family": c.get("source_family"),
                "prob_correct_target": round(float(p_corr), 4),
                "prob_wrong_target": round(float(p_wrong), 4),
                "delta_prob_correct_minus_wrong": round(float(p_corr) - float(p_wrong), 4),
                "z_correct_target": round(zc, 4),
                "z_wrong_target": round(zw, 4),
                "delta_z_correct_minus_wrong": round(zc - zw, 4),
            }
        )

    y_p = [r["label"] for r in arm_pin1_rows]
    pc_p = [r["prob_correct_target"] for r in arm_pin1_rows]
    pw_p = [r["prob_wrong_target"] for r in arm_pin1_rows]
    dp_p = [r["delta_prob_correct_minus_wrong"] for r in arm_pin1_rows]

    # Arm B: 30 15-PGDH ligands scored in Holo 15-PGDH (correct) vs PIN1 (wrong)
    arm_pgdh_rows: list[dict[str, Any]] = []
    for c in design["pocket_swap_control"]["pgdh_ligands_for_pin1_pocket"]:
        ik = c["inchikey"]
        p_corr = c.get("pgdh_prob_cached")
        p_wrong = pin1_folds[ik].get("affinity_probability")
        if p_corr is None or p_wrong is None:
            continue
        zc = (float(p_corr) - mu_pgdh) / sd_pgdh
        zw = (float(p_wrong) - mu_pin1) / sd_pin1
        arm_pgdh_rows.append(
            {
                "inchikey": ik,
                "label_name": c.get("label_name") or ik[:14],
                "label": int(c["label"]),
                "source_family": c.get("source_family"),
                "prob_correct_target": round(float(p_corr), 4),
                "prob_wrong_target": round(float(p_wrong), 4),
                "delta_prob_correct_minus_wrong": round(float(p_corr) - float(p_wrong), 4),
                "z_correct_target": round(zc, 4),
                "z_wrong_target": round(zw, 4),
                "delta_z_correct_minus_wrong": round(zc - zw, 4),
            }
        )

    y_g = [r["label"] for r in arm_pgdh_rows]
    pc_g = [r["prob_correct_target"] for r in arm_pgdh_rows]
    pw_g = [r["prob_wrong_target"] for r in arm_pgdh_rows]
    dp_g = [r["delta_prob_correct_minus_wrong"] for r in arm_pgdh_rows]

    # Combined 30 actives (15 PIN1 actives + 15 15-PGDH actives): true-target attribution accuracy!
    act_pin1 = [r for r in arm_pin1_rows if r["label"] == 1]
    act_pgdh = [r for r in arm_pgdh_rows if r["label"] == 1]
    y_comb = [1] * len(act_pin1) + [0] * len(act_pgdh)
    # Score = prob(PIN1) - prob(15-PGDH) (higher => prefers PIN1!)
    dprob_comb = [r["prob_correct_target"] - r["prob_wrong_target"] for r in act_pin1] + [
        r["prob_wrong_target"] - r["prob_correct_target"] for r in act_pgdh
    ]
    dz_comb = [r["z_correct_target"] - r["z_wrong_target"] for r in act_pin1] + [
        r["z_wrong_target"] - r["z_correct_target"] for r in act_pgdh
    ]
    raw_dir_ok = sum(1 for r in act_pin1 if r["delta_prob_correct_minus_wrong"] > 0) + sum(
        1 for r in act_pgdh if r["delta_prob_correct_minus_wrong"] > 0
    )
    z_dir_ok = sum(1 for r in act_pin1 if r["delta_z_correct_minus_wrong"] > 0) + sum(
        1 for r in act_pgdh if r["delta_z_correct_minus_wrong"] > 0
    )

    swap_out = {
        "version": "0.3.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": "Pocket-Swap Mismatched-Protein Control: PIN1 (`Q13526`) vs Holo 15-PGDH (`P15428`)",
        "inactive_baselines": {
            "PIN1": {"n": len(pin1_inacts), "mean_prob": round(mu_pin1, 4), "sd_prob": round(sd_pin1, 4)},
            "15-PGDH": {"n": len(p15_inacts), "mean_prob": round(mu_pgdh, 4), "sd_prob": round(sd_pgdh, 4)},
        },
        "arm_pin1_ligands": {
            "n_pos": int(sum(y_p)),
            "n_neg": int(len(y_p) - sum(y_p)),
            "correct_pocket_pin1_roc_auc": bootstrap_roc_auc_ci(y_p, pc_p, n_boot=2000, seed=42).model_dump(),
            "wrong_pocket_pgdh_roc_auc": bootstrap_roc_auc_ci(y_p, pw_p, n_boot=2000, seed=42).model_dump(),
            "delta_prob_roc_auc": bootstrap_roc_auc_ci(y_p, dp_p, n_boot=2000, seed=42).model_dump(),
            "paired_delta_auc_correct_minus_wrong": paired_bootstrap_delta_auc(
                y_p, pc_p, pw_p, score_a_name="Correct Pocket (PIN1)", score_b_name="Wrong Pocket (15-PGDH)", n_boot=2000, seed=42
            ).model_dump(),
            "rows": arm_pin1_rows,
        },
        "arm_pgdh_ligands": {
            "n_pos": int(sum(y_g)),
            "n_neg": int(len(y_g) - sum(y_g)),
            "correct_pocket_pgdh_roc_auc": bootstrap_roc_auc_ci(y_g, pc_g, n_boot=2000, seed=42).model_dump(),
            "wrong_pocket_pin1_roc_auc": bootstrap_roc_auc_ci(y_g, pw_g, n_boot=2000, seed=42).model_dump(),
            "delta_prob_roc_auc": bootstrap_roc_auc_ci(y_g, dp_g, n_boot=2000, seed=42).model_dump(),
            "paired_delta_auc_correct_minus_wrong": paired_bootstrap_delta_auc(
                y_g, pc_g, pw_g, score_a_name="Correct Pocket (15-PGDH)", score_b_name="Wrong Pocket (PIN1)", n_boot=2000, seed=42
            ).model_dump(),
            "rows": arm_pgdh_rows,
        },
        "combined_30_actives_target_attribution": {
            "n_pin1_actives": len(act_pin1),
            "n_pgdh_actives": len(act_pgdh),
            "delta_prob_roc_auc": bootstrap_roc_auc_ci(y_comb, dprob_comb, n_boot=2000, seed=42).model_dump(),
            "delta_z_prob_roc_auc": bootstrap_roc_auc_ci(y_comb, dz_comb, n_boot=2000, seed=42).model_dump(),
            "raw_direction_accuracy": clopper_pearson_ci(raw_dir_ok, len(y_comb)).model_dump(),
            "z_calibrated_direction_accuracy": clopper_pearson_ci(z_dir_ok, len(y_comb)).model_dump(),
        },
        "total_wall_clock_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    OUT_SWAP_PATH.write_text(json.dumps(swap_out, indent=2), encoding="utf-8")

    print("\n================ STAGE 4 PILOT SUMMARY ================")
    print(f"PIN1 Regime A (15:30): Boltz prob ROC-AUC = {ra_summary['boltz_metrics']['affinity_probability']['roc_auc']}")
    print(f"PIN1 Regime A per-arm: {arm_metrics}")
    print(f"PIN1 Regime B (16 same-source pairs): {rb_summary['boltz_prob_mmp']}")
    print(f"Pocket-Swap PIN1 ligands: Correct(PIN1)={swap_out['arm_pin1_ligands']['correct_pocket_pin1_roc_auc']['estimate']} vs Wrong(15-PGDH)={swap_out['arm_pin1_ligands']['wrong_pocket_pgdh_roc_auc']['estimate']}")
    print(f"Pocket-Swap 15-PGDH ligands: Correct(15-PGDH)={swap_out['arm_pgdh_ligands']['correct_pocket_pgdh_roc_auc']['estimate']} vs Wrong(PIN1)={swap_out['arm_pgdh_ligands']['wrong_pocket_pin1_roc_auc']['estimate']}")
    print(f"Pocket-Swap 30 actives attribution: Delta_prob AUC={swap_out['combined_30_actives_target_attribution']['delta_prob_roc_auc']['estimate']}, raw_dir={raw_dir_ok}/{len(y_comb)}, z_dir={z_dir_ok}/{len(y_comb)}")
    print(f"Total runtime: {swap_out['total_wall_clock_min']} min")


if __name__ == "__main__":
    main()
