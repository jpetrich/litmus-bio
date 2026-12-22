"""Litmus-Swap-v1 Experiment 4B Runner: 100% Same-Assay Reciprocal Pocket-Swap Benchmark.

Given an APPROVED `{UID}_design_v031_same_assay.json` (100% same NIH qHTS campaign, 100% AID 894
15-PGDH clean-inactive verified, PDB_sim < 0.40 on BOTH actives & inactives, frozen Protein-Blind
ROC-AUC <= 0.62):
1. Enforces `enforce_preflight_guard(design)` BEFORE any fold executes.
2. Folds every unique Regime-A (15:15) and Regime-B (up to 10 close-similarity pairs) ligand on BOTH:
   - Intended Holo target pocket (e.g., `ldha-nad-holo`, `ehmt2-set-holo`, or `ape1-mg-holo`)
   - Control Holo pocket (`15-pgdh-holo`, `Holo 15-PGDH + NAD+`, experimentally confirmed Inactive in AID 894!)
3. Computes Regime-A intended vs control ROC-AUC, paired bootstrap Delta-AUC (non-zero (k+1)/(B+1) floor),
   scaffold-split ECFP4 CV baseline, Frozen 4-Target Protein-Blind ROC-AUC, Regime-B paired
   Difference-in-Differences (`evaluate_did_pairs`), and Regime-C same-assay AC50 Spearman rho.
4. Writes `data/benchmarks/litmus_benchmarks/exp4b_swap_{UID}_vs_P15428.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

import litmus_bio
from litmus_bio.benchmark.baselines import (
    evaluate_scaffold_split_ecfp4_baselines,
    morgan_bit_matrix,
)
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.benchmark.runner import (
    enforce_preflight_guard,
    fold_or_reuse_complex,
    load_target_spec,
    prune_transient_boltz_scratch,
)
from litmus_bio.benchmark.stats import (
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
    bootstrap_spearman_ci,
    clopper_pearson_ci,
    evaluate_did_pairs,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    MIN_FREE_DISK_GIB,
    MSA_CACHE_DIR,
    REPO_LITMUS_DB_PATH,
    free_disk_gib,
)


def _fit_frozen_4target_pb() -> LogisticRegression:
    xs, ys = [], []
    for uid in ("P30305", "Q96KQ7", "P27695", "P00338"):
        d = json.loads((BENCH_DIR / f"{uid}_design.json").read_text(encoding="utf-8"))
        comps = d["regime_a"]["compounds"]
        xs.append(morgan_bit_matrix([c["smiles"] for c in comps]))
        ys.extend(int(c["label"]) for c in comps)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(np.vstack(xs), np.asarray(ys, dtype=int))
    return clf


def run_exp4b_target(uniprot_id: str, *, include_regime_b: bool = True) -> dict[str, Any]:
    uid = uniprot_id.upper()
    design_path = BENCH_DIR / f"{uid}_design_v031_same_assay.json"
    design = enforce_preflight_guard(
        design_path,
        max_protein_blind_auc=0.62,
        expected_uniprot_id=uid,
        require_reciprocal_swap=True,
    )

    gene = str(design["gene"])
    target_slug = str(design["target_slug"])
    target_spec = load_target_spec(target_slug)
    pgdh_spec = load_target_spec("15-pgdh-holo")

    target_msa = MSA_CACHE_DIR / str(target_spec["msa_filename"])
    pgdh_msa = MSA_CACHE_DIR / str(pgdh_spec["msa_filename"])
    target_as = set(design.get("active_site_resnums") or target_spec.get("active_site_resnums") or [])
    pgdh_as = set(pgdh_spec.get("active_site_resnums") or [138, 148, 151, 155, 185, 206])

    cache = LitmusCache(REPO_LITMUS_DB_PATH)
    t0 = time.monotonic()

    unique_ligs: dict[str, dict[str, Any]] = {}
    for c in design["regime_a"]["compounds"]:
        unique_ligs.setdefault(c["inchikey"], c)
    rb_pairs = design.get("regime_b_pairs", []) if include_regime_b else []
    for p in rb_pairs:
        unique_ligs.setdefault(p["active"]["inchikey"], p["active"])
        unique_ligs.setdefault(p["inactive"]["inchikey"], p["inactive"])

    print(
        f"\n[EXP 4B: {gene} ({uid})] Folding {len(unique_ligs)} unique ligands on BOTH "
        f"{target_slug} AND 15-pgdh-holo (up to {2 * len(unique_ligs)} folds; disk={free_disk_gib():.1f} GiB)",
        flush=True,
    )

    intended_folds: dict[str, dict[str, Any]] = {}
    control_folds: dict[str, dict[str, Any]] = {}
    n_fresh = 0
    n_reused = 0
    n_failed = 0
    fresh_times: list[float] = []

    # Fold on intended pocket first (MSA cached on fold #1)
    for idx, (ik, comp) in enumerate(unique_ligs.items(), start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        fold = fold_or_reuse_complex(
            target_slug=target_slug,
            target_hash=str(target_spec["target_hash"]),
            sequence=str(target_spec["sequence"]),
            inchikey=ik,
            canonical_smiles=str(comp["smiles"]),
            cofactors=target_spec["cofactors"],
            msa_path=target_msa,
            active_site_resnums=target_as,
            preset="full",
            cache=cache,
            design_gate=design,
        )
        intended_folds[ik] = fold
        ex_status = fold.get("execution_status")
        if ex_status == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec") is not None:
                fresh_times.append(float(fold["wall_clock_sec"]))
        elif ex_status == "failed":
            n_failed += 1
        else:
            n_reused += 1
        print(
            f"[EXP4B {gene} INTENDED {idx:2d}/{len(unique_ligs)}] lbl={comp['label']} cid={comp.get('cid')} "
            f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} "
            f"({ex_status}, {fold.get('wall_clock_sec')}s) disk={free_disk_gib():.1f}GiB",
            flush=True,
        )

    # Fold on reciprocal control pocket (Holo 15-PGDH + NAD+, confirmed AID 894 Inactive!)
    for idx, (ik, comp) in enumerate(unique_ligs.items(), start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        fold = fold_or_reuse_complex(
            target_slug="15-pgdh-holo",
            target_hash=str(pgdh_spec["target_hash"]),
            sequence=str(pgdh_spec["sequence"]),
            inchikey=ik,
            canonical_smiles=str(comp["smiles"]),
            cofactors=pgdh_spec["cofactors"],
            msa_path=pgdh_msa if pgdh_msa.exists() else None,
            active_site_resnums=pgdh_as,
            preset="full",
            cache=cache,
            design_gate=design,
        )
        control_folds[ik] = fold
        ex_status = fold.get("execution_status")
        if ex_status == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec") is not None:
                fresh_times.append(float(fold["wall_clock_sec"]))
        elif ex_status == "failed":
            n_failed += 1
        else:
            n_reused += 1
        print(
            f"[EXP4B {gene}->PGDH_CTL {idx:2d}/{len(unique_ligs)}] lbl={comp['label']} cid={comp.get('cid')} "
            f"prob_int={intended_folds[ik].get('affinity_probability')} prob_ctl={fold.get('affinity_probability')} "
            f"({fold.get('execution_status')}, {fold.get('wall_clock_sec')}s) disk={free_disk_gib():.1f}GiB",
            flush=True,
        )

    clf = _fit_frozen_4target_pb()

    # Summarize Regime A
    ra_rows: list[dict[str, Any]] = []
    for c in design["regime_a"]["compounds"]:
        ik = c["inchikey"]
        fi = intended_folds[ik]
        fc = control_folds[ik]
        pi = fi.get("affinity_probability")
        pc = fc.get("affinity_probability")
        ra_rows.append(
            {
                **c,
                "prob_intended": pi,
                "val_intended": fi.get("affinity_pred_value"),
                "iptm_intended": fi.get("iptm"),
                "plddt_intended": fi.get("plddt_ligand"),
                "strain_global_intended": fi.get("strain_global_kcal"),
                "cif_path_intended": fi.get("cif_path"),
                "prob_control_15pgdh": pc,
                "val_control_15pgdh": fc.get("affinity_pred_value"),
                "cif_path_control": fc.get("cif_path"),
                "delta_prob_intended_minus_control": round(pi - pc, 4) if (pi is not None and pc is not None) else None,
                "intended_provenance": {
                    "run_id": fi.get("run_id"),
                    "first_folded_at_utc": fi.get("first_folded_at_utc"),
                    "was_cached_in_this_invocation": fi.get("was_cached_in_this_invocation"),
                    "execution_status": fi.get("execution_status"),
                },
                "control_provenance": {
                    "run_id": fc.get("run_id"),
                    "first_folded_at_utc": fc.get("first_folded_at_utc"),
                    "was_cached_in_this_invocation": fc.get("was_cached_in_this_invocation"),
                    "execution_status": fc.get("execution_status"),
                },
            }
        )

    valid_ra = [r for r in ra_rows if r["prob_intended"] is not None and r["prob_control_15pgdh"] is not None]
    y_ra = [int(r["label"]) for r in valid_ra]
    s_int = [float(r["prob_intended"]) for r in valid_ra]
    s_ctl = [float(r["prob_control_15pgdh"]) for r in valid_ra]
    s_delta = [float(r["delta_prob_intended_minus_control"]) for r in valid_ra]
    s_pb = [round(float(p), 4) for p in clf.predict_proba(morgan_bit_matrix([r["smiles"] for r in valid_ra]))[:, 1]]
    for r, pbs in zip(valid_ra, s_pb, strict=True):
        r["frozen_protein_blind_prob"] = pbs

    ecfp4_cv = evaluate_scaffold_split_ecfp4_baselines([r["smiles"] for r in valid_ra], y_ra, n_folds=5, n_boot=2000, seed=42)

    regime_a_summary = {
        "n": len(valid_ra),
        "n_pos": sum(y_ra),
        "n_neg": len(y_ra) - sum(y_ra),
        "mw_null_roc_auc": design["regime_a"]["mw_null_roc_auc"],
        "clogp_null_roc_auc": design["regime_a"]["clogp_null_roc_auc"],
        "roc_auc_intended": bootstrap_roc_auc_ci(y_ra, s_int, n_boot=2000, seed=42).model_dump(),
        "pr_auc_intended": bootstrap_pr_auc_ci(y_ra, s_int, n_boot=2000, seed=42).model_dump(),
        "roc_auc_control_15pgdh": bootstrap_roc_auc_ci(y_ra, s_ctl, n_boot=2000, seed=42).model_dump(),
        "roc_auc_delta_intended_minus_control": bootstrap_roc_auc_ci(y_ra, s_delta, n_boot=2000, seed=42).model_dump(),
        "roc_auc_frozen_protein_blind": bootstrap_roc_auc_ci(y_ra, s_pb, n_boot=2000, seed=42).model_dump(),
        "ecfp4_scaffold_cv": ecfp4_cv["ecfp4_logreg"],
        "paired_intended_minus_control": paired_bootstrap_delta_auc(
            y_ra, s_int, s_ctl, score_a_name=f"Intended_{target_slug}", score_b_name="Control_15pgdh_holo", n_boot=2000, seed=42
        ).model_dump(),
        "paired_intended_minus_protein_blind": paired_bootstrap_delta_auc(
            y_ra, s_int, s_pb, score_a_name=f"Intended_{target_slug}", score_b_name="Frozen_4Target_ProteinBlind", n_boot=2000, seed=42
        ).model_dump(),
        "mean_prob_by_class": {
            "intended": {
                "active": round(float(np.mean([r["prob_intended"] for r in valid_ra if r["label"] == 1])), 4),
                "inactive": round(float(np.mean([r["prob_intended"] for r in valid_ra if r["label"] == 0])), 4),
            },
            "control_15pgdh": {
                "active": round(float(np.mean([r["prob_control_15pgdh"] for r in valid_ra if r["label"] == 1])), 4),
                "inactive": round(float(np.mean([r["prob_control_15pgdh"] for r in valid_ra if r["label"] == 0])), 4),
            },
        },
        "rows": ra_rows,
    }

    # Summarize Regime B Difference-in-Differences
    rb_rows: list[dict[str, Any]] = []
    for p in rb_pairs:
        a, b = p["active"], p["inactive"]
        aik, bik = a["inchikey"], b["inchikey"]
        ia = intended_folds[aik].get("affinity_probability")
        ii = intended_folds[bik].get("affinity_probability")
        ca = control_folds[aik].get("affinity_probability")
        ci_v = control_folds[bik].get("affinity_probability")
        pb_pair = [round(float(x), 4) for x in clf.predict_proba(morgan_bit_matrix([a["smiles"], b["smiles"]]))[:, 1]]
        d_int = (ia - ii) if (ia is not None and ii is not None) else None
        d_ctl = (ca - ci_v) if (ca is not None and ci_v is not None) else None
        did = (d_int - d_ctl) if (d_int is not None and d_ctl is not None) else None
        rb_rows.append(
            {
                "pair_id": p["pair_id"],
                "tanimoto": p["tanimoto"],
                "active_cid": a.get("cid"),
                "inactive_cid": b.get("cid"),
                "active_inchikey": aik,
                "inactive_inchikey": bik,
                "active_ac50_um": a.get("ac50_um"),
                "prob_intended_active": ia,
                "prob_intended_inactive": ii,
                "prob_control_active": ca,
                "prob_control_inactive": ci_v,
                "delta_intended": round(d_int, 4) if d_int is not None else None,
                "delta_control": round(d_ctl, 4) if d_ctl is not None else None,
                "did_prob": round(did, 4) if did is not None else None,
                "protein_blind_delta": round(pb_pair[0] - pb_pair[1], 4),
            }
        )

    valid_rb = [
        r for r in rb_rows
        if r["prob_intended_active"] is not None
        and r["prob_intended_inactive"] is not None
        and r["prob_control_active"] is not None
        and r["prob_control_inactive"] is not None
    ]
    rb_did = evaluate_did_pairs(
        [r["prob_intended_active"] for r in valid_rb],
        [r["prob_intended_inactive"] for r in valid_rb],
        [r["prob_control_active"] for r in valid_rb],
        [r["prob_control_inactive"] for r in valid_rb],
    )
    rb_pb_wins = sum(1 for r in valid_rb if r["protein_blind_delta"] > 0)
    rb_did["frozen_protein_blind_pair_accuracy"] = clopper_pearson_ci(rb_pb_wins, len(valid_rb)).model_dump()
    rb_did["frozen_protein_blind_did"] = 0.0

    # Regime C potency Spearman rho on all same-assay actives with numeric AC50
    act_rows_all = [r for r in valid_ra if r["label"] == 1 and r.get("ac50_um") is not None and r.get("val_intended") is not None]
    potency_spearman = bootstrap_spearman_ci(
        [float(np.log10(float(r["ac50_um"]))) for r in act_rows_all],
        [float(r["val_intended"]) for r in act_rows_all],
        n_boot=2000,
        seed=42,
    ).model_dump()

    all_folds = list(intended_folds.values()) + list(control_folds.values())
    mps_folds_in_exp = [f for f in all_folds if f.get("source_db") == "litmus_bio_mps"]
    all_mps_walls = [float(f["wall_clock_sec"]) for f in mps_folds_in_exp if f.get("wall_clock_sec") is not None]

    complex_provenance = [
        {
            "role": role,
            "target_slug": target_slug if role == "intended" else "15-pgdh-holo",
            "inchikey": ik,
            "run_id": f.get("run_id"),
            "first_folded_at_utc": f.get("first_folded_at_utc"),
            "was_cached_in_this_invocation": f.get("was_cached_in_this_invocation"),
            "execution_status": f.get("execution_status"),
            "source_db": f.get("source_db"),
        }
        for role, fold_map in (("intended", intended_folds), ("control", control_folds))
        for ik, f in fold_map.items()
    ]

    out = {
        "version": litmus_bio.__version__,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": f"Litmus-Swap-v1 Exp 4B: 100% Same-Assay Reciprocal Swap ({gene} [{uid}] vs Holo 15-PGDH + NAD+)",
        "uniprot_id": uid,
        "gene": gene,
        "target_name": design["target_name"],
        "target_slug": target_slug,
        "protein_family": design["protein_family"],
        "primary_pubchem_aid": design["primary_pubchem_aid"],
        "reciprocal_control": "15-pgdh-holo (P15428, all ligands confirmed AID 894 Inactive)",
        "n_boltz_mps_folds_in_experiment": len(mps_folds_in_exp),
        "n_fresh_mps_folds": n_fresh,
        "n_fresh_this_invocation": n_fresh,
        "n_reused_from_cache": n_reused,
        "n_failed_folds": n_failed,
        "median_mps_wall_sec": round(float(np.median(all_mps_walls)), 1) if all_mps_walls else None,
        "median_fresh_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "protein_blind_pre_fold_check": design["protein_blind_pre_fold_check"],
        "regime_a": regime_a_summary,
        "regime_b_did": {
            "summary": rb_did,
            "pairs": rb_rows,
        },
        "regime_c_potency_spearman_log10_ac50_vs_boltz_val": potency_spearman,
        "complex_provenance": complex_provenance,
    }
    out_path = BENCH_DIR / f"exp4b_swap_{uid}_vs_P15428.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[EXP 4B {gene} DONE] Wrote {out_path} in {out['total_elapsed_min']} min (fresh={n_fresh}, reused={n_reused})", flush=True)
    print(
        f"  Regime A ({gene} 15:15): Intended={regime_a_summary['roc_auc_intended']['estimate']} | "
        f"Control(15-PGDH)={regime_a_summary['roc_auc_control_15pgdh']['estimate']} | "
        f"PB={regime_a_summary['roc_auc_frozen_protein_blind']['estimate']} | "
        f"dAUC(Int-Ctl)={regime_a_summary['paired_intended_minus_control']['delta_a_minus_b']} "
        f"(p={regime_a_summary['paired_intended_minus_control']['p_value_two_sided']})",
        flush=True,
    )
    print(
        f"  Regime B DiD ({gene} {rb_did['n_pairs']} pairs): Intended={rb_did['intended_pair_accuracy']['k']}/{rb_did['n_pairs']} | "
        f"Control={rb_did['control_pair_accuracy']['k']}/{rb_did['n_pairs']} | "
        f"DiD>0={rb_did['did_positive_rate']['k']}/{rb_did['n_pairs']} | "
        f"mean_DiD={rb_did['mean_did']} {rb_did['mean_did_ci_95']} | perm_p={rb_did['permutation_p_two_sided']}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("uniprots", nargs="+", help="One or more UniProt IDs with approved v031_same_assay designs")
    parser.add_argument("--no-regime-b", action="store_true", help="Skip Regime B pairs (Regime A only)")
    args = parser.parse_args()
    for uid in args.uniprots:
        run_exp4b_target(uid, include_regime_b=not args.no_regime_b)


if __name__ == "__main__":
    main()
