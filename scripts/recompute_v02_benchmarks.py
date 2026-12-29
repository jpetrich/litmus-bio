"""Recompute P15428 and P51659 benchmark JSONs with v0.2 fixes (ZERO Boltz-2 folds!).

Recomputes on existing cached fold outputs:
1. Corrected RCSB PDB pre-cutoff (`< 2023-06-01`) ligand Tanimoto stratification (fetching 8CVN & 8CWL!).
2. Automated `TargetAnnotationConflict` audit (surfacing AID 893 HSD17B4 vs HADH2/HSD17B10 conflict!).
3. Out-of-sample subset analysis on P15428 stripping all v0.3/v0.4 calibration compounds by connectivity.
4. Top-K (K=10, 15, 20) purchasing overlap comparison between Boltz-2 `prob` and scaffold-CV `ECFP4-LR`.
5. Regenerates `docs/discrimination_benchmark.md`, `docs/case_study_15pgdh.md`, and `artifacts/legacy_benchmark_snapshot.md`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import httpx

from litmus_bio.audit.provenance import CURATED_TARGET_AIDS, detect_target_annotation_conflicts
from litmus_bio.benchmark.baselines import stratify_by_pdb_similarity
from litmus_bio.benchmark.reporting import BENCH_DIR, generate_discrimination_report
from litmus_bio.benchmark.stats import (
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
    clopper_pearson_ci,
)
from litmus_bio.benchmark.viewer import generate_litmus_explorer
from litmus_bio.cache import LitmusCache
from litmus_bio.config import DATA_DIR, HTTP_HEADERS, HTTP_TIMEOUT_SEC


def _compute_topk_purchasing_overlap(
    rows: list[dict[str, Any]],
    ecfp_oof_scores: list[float | None],
    ks: tuple[int, ...] = (10, 15, 20),
) -> list[dict[str, Any]]:
    valid: list[tuple[int, float, float, int]] = []
    for i, (r, es) in enumerate(zip(rows, ecfp_oof_scores, strict=True)):
        bp = r.get("affinity_probability")
        if bp is None or es is None:
            continue
        valid.append((i, float(bp), float(es), int(r["label"])))

    out: list[dict[str, Any]] = []
    for k in ks:
        kk = min(k, len(valid))
        by_boltz = sorted(valid, key=lambda x: -x[1])[:kk]
        by_ecfp = sorted(valid, key=lambda x: -x[2])[:kk]
        b_idx = {x[0] for x in by_boltz}
        e_idx = {x[0] for x in by_ecfp}
        b_acts = {x[0] for x in by_boltz if x[3] == 1}
        e_acts = {x[0] for x in by_ecfp if x[3] == 1}
        union_all = b_idx | e_idx
        jaccard = len(b_idx & e_idx) / len(union_all) if union_all else 0.0

        # Rank-fusion (average rank)
        b_rank = {x[0]: rank for rank, x in enumerate(sorted(valid, key=lambda x: -x[1]))}
        e_rank = {x[0]: rank for rank, x in enumerate(sorted(valid, key=lambda x: -x[2]))}
        by_fusion = sorted(valid, key=lambda x: b_rank[x[0]] + e_rank[x[0]])[:kk]
        f_acts = {x[0] for x in by_fusion if x[3] == 1}

        out.append(
            {
                "k": kk,
                "boltz_hits": len(b_acts),
                "boltz_precision_ci": clopper_pearson_ci(len(b_acts), kk).model_dump(),
                "ecfp4_hits": len(e_acts),
                "ecfp4_precision_ci": clopper_pearson_ci(len(e_acts), kk).model_dump(),
                "shared_picks_count": len(b_idx & e_idx),
                "jaccard_overlap": round(jaccard, 3),
                "shared_active_hits": len(b_acts & e_acts),
                "boltz_only_active_hits": len(b_acts - e_acts),
                "ecfp4_only_active_hits": len(e_acts - b_acts),
                "rank_fusion_hits": len(f_acts),
            }
        )
    return out


def _load_v03_v04_calibration_conns() -> set[str]:
    conns: set[str] = set()
    for fname in ("calibration_15pgdh_v04.json", "phase2_calibration_results.json"):
        p = DATA_DIR / "benchmarks" / fname
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        items: list[dict[str, Any]] = []
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            for key in ("compounds", "rows", "results", "actives", "inactives", "inconclusives"):
                if isinstance(raw.get(key), list):
                    items.extend(raw[key])
        for it in items:
            if isinstance(it, dict) and it.get("inchikey"):
                conns.add(str(it["inchikey"]).split("-")[0])
    return conns


def recompute_target(uniprot_id: str, *, cache: LitmusCache, client: httpx.Client) -> None:
    p = BENCH_DIR / f"{uniprot_id}.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    ra = data["regime_a"]
    rows = ra["rows"]
    smiles = [str(r["smiles"]) for r in rows]
    y = [int(r["label"]) for r in rows]
    probs = [
        float(r["affinity_probability"]) if r.get("affinity_probability") is not None else float("nan")
        for r in rows
    ]

    # 1. Recompute PDB overlap using fixed RCSB GraphQL SMILES_stereo (`benchmark_pdb_v2`)
    pdb_strat = stratify_by_pdb_similarity(smiles, y, probs, uniprot_id, sim_threshold=0.40, n_boot=2000, seed=42)
    ra["pdb_overlap_stratification"] = pdb_strat
    for r, psim in zip(rows, pdb_strat["max_pdb_tanimoto_per_compound"], strict=True):
        r["max_pdb_tanimoto"] = psim

    # 2. Target annotation conflict audit across all curated PubChem AIDs for this target
    cur = CURATED_TARGET_AIDS.get(uniprot_id, {})
    aids = list(cur.get("primary_qhts", [])) + list(cur.get("biophysical_dsf", [])) + list(cur.get("confirmatory", []))
    conflicts: list[dict[str, Any]] = []
    for aid in aids:
        c_list, _ = detect_target_annotation_conflicts(
            aid,
            requested_uniprot=uniprot_id,
            expected_gene=cur.get("gene_symbol"),
            client=client,
            cache=cache,
        )
        conflicts.extend(c.model_dump() for c in c_list)
    data["target_annotation_conflicts"] = conflicts

    # 3. Top-K purchasing overlap (Boltz-2 vs ECFP4-LR Scaffold-CV)
    ecfp_oof = ra["ecfp4_baselines"]["ecfp4_logreg"]["oof_scores"]
    ra["topk_purchasing_overlap"] = _compute_topk_purchasing_overlap(rows, ecfp_oof, ks=(10, 15, 20))

    # 4. Out-of-sample subset analysis for P15428 stripping all prior v0.3/v0.4 calibration compounds
    if uniprot_id == "P15428":
        cal_conns = _load_v03_v04_calibration_conns()
        oos_idx = [i for i, r in enumerate(rows) if str(r["inchikey"]).split("-")[0] not in cal_conns]
        in_cal_count = len(rows) - len(oos_idx)
        y_oos = [y[i] for i in oos_idx]
        p_oos = [probs[i] for i in oos_idx]
        e_oos = [float(ecfp_oof[i]) if ecfp_oof[i] is not None else float("nan") for i in oos_idx]
        ra["out_of_sample_subset"] = {
            "excluded_prior_calibration_count": in_cal_count,
            "remaining_count": len(oos_idx),
            "n_pos": int(sum(y_oos)),
            "n_neg": int(len(y_oos) - sum(y_oos)),
            "boltz_prob_roc_auc": bootstrap_roc_auc_ci(y_oos, p_oos, n_boot=2000, seed=42).model_dump(),
            "boltz_prob_pr_auc": bootstrap_pr_auc_ci(y_oos, p_oos, n_boot=2000, seed=42).model_dump(),
            "boltz_prob_ef10": bootstrap_ef_ci(y_oos, p_oos, frac=0.10, n_boot=2000, seed=42).model_dump(),
            "ecfp4_logreg_roc_auc": bootstrap_roc_auc_ci(y_oos, e_oos, n_boot=2000, seed=42).model_dump(),
        }

    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"[RECOMPUTED] {uniprot_id}: pre_cutoff_pdb_ligands={pdb_strat['n_pre_cutoff_pdb_ligands']}, "
        f"conflicts={len(conflicts)}, top15_boltz_only_hits={ra['topk_purchasing_overlap'][1]['boltz_only_active_hits']}"
    )
    if "out_of_sample_subset" in ra:
        oos = ra["out_of_sample_subset"]
        print(
            f"  P15428 Out-of-Sample (stripped {oos['excluded_prior_calibration_count']} prior cal compounds; "
            f"n={oos['n_pos']}:{oos['n_neg']}): Boltz ROC-AUC={oos['boltz_prob_roc_auc']['estimate']} "
            f"[{oos['boltz_prob_roc_auc']['ci_low']}, {oos['boltz_prob_roc_auc']['ci_high']}] vs "
            f"ECFP4={oos['ecfp4_logreg_roc_auc']['estimate']}"
        )


def recompute_cross_selectivity_zscore() -> None:
    """Add per-target Regime-A inactive-calibrated Z-score selectivity (`Delta Z_prob`) to cross-target JSON."""
    cross_path = BENCH_DIR / "cross_P15428_vs_P51659.json"
    p_a_path = BENCH_DIR / "P15428.json"
    p_b_path = BENCH_DIR / "P51659.json"
    if not (cross_path.exists() and p_a_path.exists() and p_b_path.exists()):
        return

    import numpy as np

    ca = json.loads(cross_path.read_text(encoding="utf-8"))
    ta = json.loads(p_a_path.read_text(encoding="utf-8"))
    tb = json.loads(p_b_path.read_text(encoding="utf-8"))

    inact_a = [
        float(r["affinity_probability"])
        for r in ta["regime_a"]["rows"]
        if int(r["label"]) == 0 and r.get("affinity_probability") is not None
    ]
    inact_b = [
        float(r["affinity_probability"])
        for r in tb["regime_a"]["rows"]
        if int(r["label"]) == 0 and r.get("affinity_probability") is not None
    ]
    mean_a, sd_a = float(np.mean(inact_a)), float(np.std(inact_a, ddof=1))
    mean_b, sd_b = float(np.mean(inact_b)), float(np.std(inact_b, ddof=1))

    y: list[int] = []
    dz_vals: list[float] = []
    z_correct = 0
    for r in ca["rows"]:
        pa = float(r["prob_a"])
        pb = float(r["prob_b"])
        za = (pa - mean_a) / sd_a
        zb = (pb - mean_b) / sd_b
        dz = za - zb
        is_a = r["true_selective_for"] == ca["target_a_name"]
        ok_z = (dz > 0.0) if is_a else (dz < 0.0)
        r["z_prob_a"] = round(za, 4)
        r["z_prob_b"] = round(zb, 4)
        r["delta_z_prob"] = round(dz, 4)
        r["z_direction_correct"] = bool(ok_z)
        y.append(1 if is_a else 0)
        dz_vals.append(dz)
        if ok_z:
            z_correct += 1

    ca["inactive_calibration_baselines"] = {
        "target_a": {"uniprot_id": "P15428", "n_inactives": len(inact_a), "mean_prob": round(mean_a, 4), "sd_prob": round(sd_a, 4)},
        "target_b": {"uniprot_id": "P51659", "n_inactives": len(inact_b), "mean_prob": round(mean_b, 4), "sd_prob": round(sd_b, 4)},
    }
    ca["delta_z_prob_roc_auc"] = bootstrap_roc_auc_ci(y, dz_vals, n_boot=2000, seed=42).model_dump()
    ca["z_direction_accuracy"] = clopper_pearson_ci(z_correct, len(ca["rows"])).model_dump()
    cross_path.write_text(json.dumps(ca, indent=2), encoding="utf-8")
    z_acc = ca["z_direction_accuracy"]
    z_roc = ca["delta_z_prob_roc_auc"]
    print(
        f"[RECOMPUTED CROSS Z-SCORE] P15428 inact={mean_a:.3f}±{sd_a:.3f}, P51659 inact={mean_b:.3f}±{sd_b:.3f} -> "
        f"sign(Delta Z_prob)={z_acc['k']}/{z_acc['n']} ({z_acc['rate']*100:.1f}%, [{z_acc['ci_low']*100:.1f}%, {z_acc['ci_high']*100:.1f}%]), "
        f"Delta Z_prob ROC-AUC={z_roc['estimate']:.3f} [{z_roc['ci_low']:.3f}, {z_roc['ci_high']:.3f}]"
    )


def main() -> None:
    cache = LitmusCache()
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        for uid in ("P15428", "P51659"):
            recompute_target(uid, cache=cache, client=client)

    recompute_cross_selectivity_zscore()
    generate_discrimination_report()
    generate_litmus_explorer()
    subprocess.run([sys.executable, "scripts/generate_m2_case_study.py"], check=True)
    subprocess.run([sys.executable, "scripts/update_readme_metrics.py"], check=True)
    print("[RECOMPUTE DONE] All v0.2.1 benchmark JSONs, reports, case study, viewer, and legacy benchmark snapshot refreshed.")


if __name__ == "__main__":
    main()
