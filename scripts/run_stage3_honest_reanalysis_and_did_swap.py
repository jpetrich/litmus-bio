"""Stage 3: Honest Re-Analysis of PIN1/15-PGDH + Adjudicated Regime-B Difference-in-Differences Swap.

Part 1 (Zero GPU folds, ~5 sec):
- Runs the frozen 4-target Protein-Blind ECFP4 classifier on EVERY reported subset & sub-arm
  (PIN1 pooled 45, qhts_deck 4:8, medchem_lit 11:22, swap 15:15 & sub-arms; 15-PGDH full 30:59 & swap 15:15).
- Fixes PIN1 qHTS source AID ledger (AID 624308 vs 504536), quarantines CID 1263816 (TAMRA inactive/fluorescent),
  flags CID 107794 (AID 894 dual-active 4.47 uM), and computes clean sensitivity tables.
- Samples complete matched 1:2 anchor-control trios by group_id, enforces non-zero bootstrap p-value floor,
  and transparently reports `-prob(15-PGDH)` = 0.942 alongside active-only `Delta prob` (dropping the 0.920 claim).

Part 2 (~48 Boltz-2 --use_potentials MPS folds, SQLite-checkpointed per fold):
- Adjudicates all 16 PIN1 close-similarity pairs (same-assay CHEMBL5589507 FP IC50s for Liu et al.,
  unassigned stereocenter audit, study clustering) and folds all missing members in Holo 15-PGDH + NAD+ (29 folds).
- Folds 12 clean same-assay 15-PGDH (AID 2429/894) close-similarity pairs in Apo PIN1 (19 folds).
- Computes paired Difference-in-Differences `dd_prob = (act - inact)_intended - (act - inact)_control`
  with exact sign & permutation p-values, leave-one-study-out clustering, and frozen protein-blind comparison.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
from rdkit import Chem
from sklearn.linear_model import LogisticRegression

from litmus_bio.benchmark.baselines import morgan_bit_matrix
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.benchmark.runner import (
    fold_or_reuse_complex,
    load_target_spec,
    prune_transient_boltz_scratch,
)
from litmus_bio.benchmark.stats import (
    bootstrap_roc_auc_ci,
    clopper_pearson_ci,
    evaluate_did_pairs,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    CHEMBL_BASE,
    HTTP_HEADERS,
    MIN_FREE_DISK_GIB,
    MSA_CACHE_DIR,
    REPO_LITMUS_DB_PATH,
    free_disk_gib,
    http_get_json_resilient,
)

OUT_REANALYSIS = BENCH_DIR / "stage3_honest_reanalysis_v031.json"
OUT_DID_SWAP = BENCH_DIR / "regime_b_did_swap_Q13526_vs_P15428.json"
SWAP_PATH = BENCH_DIR / "pocket_swap_Q13526_vs_P15428.json"

# Verified true source AIDs & adjudications for the 4 PIN1 qHTS actives
PIN1_QHTS_LEDGER: dict[int, dict[str, Any]] = {
    235598: {"true_aid": "AID:624308", "status": "clean", "note": "Active in PIN1 fluorescence-polarization qHTS AID 624308"},
    263058: {"true_aid": "AID:624308", "status": "clean", "note": "Active in PIN1 fluorescence-polarization qHTS AID 624308"},
    107794: {
        "true_aid": "AID:504536",
        "status": "flagged_dual_active_15pgdh",
        "note": "Active in PIN1 AID 504536 AND also active in 15-PGDH AID 894 (AC50 = 4.47 uM); non-selective across swap targets.",
    },
    1263816: {
        "true_aid": "AID:624308",
        "status": "quarantined_fluorescent_tamra_inactive",
        "note": "Inactive in orthogonal TAMRA counter-assay AID 624312 and fluorescent/inconclusive in AID 504891; quarantined from clean qHTS sensitivity analysis.",
    },
}


def fit_frozen_4target_protein_blind() -> LogisticRegression:
    """Fit the exact frozen 4-target Protein-Blind ECFP4 classifier on the 4 mixed-source M5 designs."""
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    for uid in ("P30305", "Q96KQ7", "P27695", "P00338"):
        dp = BENCH_DIR / f"{uid}_design.json"
        d = json.loads(dp.read_text(encoding="utf-8"))
        comps = d["regime_a"]["compounds"]
        x_list.append(morgan_bit_matrix([c["smiles"] for c in comps]))
        y_list.extend(int(c["label"]) for c in comps)
    x_train = np.vstack(x_list)
    y_train = np.asarray(y_list, dtype=int)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(x_train, y_train)
    return clf


def score_protein_blind(clf: LogisticRegression, smiles_list: list[str]) -> list[float]:
    if not smiles_list:
        return []
    x = morgan_bit_matrix(smiles_list)
    return [round(float(p), 4) for p in clf.predict_proba(x)[:, 1]]


def _count_unassigned_chiral(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -1
    return sum(
        1
        for _, ch in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
        if ch == "?"
    )


def _eval_subset(
    name: str,
    rows: list[dict[str, Any]],
    clf: LogisticRegression,
    prob_key: str = "affinity_probability",
) -> dict[str, Any]:
    valid = [r for r in rows if r.get(prob_key) is not None and r.get("smiles")]
    y = [int(r["label"]) for r in valid]
    boltz_s = [float(r[prob_key]) for r in valid]
    pb_s = score_protein_blind(clf, [str(r["smiles"]) for r in valid])
    n_pos = sum(1 for v in y if v == 1)
    n_neg = sum(1 for v in y if v == 0)
    b_ci = bootstrap_roc_auc_ci(y, boltz_s, n_boot=2000, seed=42).model_dump()
    p_ci = bootstrap_roc_auc_ci(y, pb_s, n_boot=2000, seed=42).model_dump()
    delta = paired_bootstrap_delta_auc(
        y, boltz_s, pb_s, score_a_name="Boltz-2", score_b_name="Frozen_4Target_ProteinBlind", n_boot=2000, seed=42
    ).model_dump()
    return {
        "subset": name,
        "n": len(valid),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "boltz_roc_auc": b_ci,
        "frozen_protein_blind_roc_auc": p_ci,
        "boltz_minus_protein_blind": delta,
    }


def run_part1_honest_reanalysis(clf: LogisticRegression) -> dict[str, Any]:
    """Re-analyze existing Q13526, P15428, and pocket-swap data with full sub-arm transparency & fixed ledger."""
    d_pin1 = json.loads((BENCH_DIR / "Q13526.json").read_text(encoding="utf-8"))
    d_pgdh = json.loads((BENCH_DIR / "P15428.json").read_text(encoding="utf-8"))
    d_pgdh_des = json.loads((BENCH_DIR / "P15428_design.json").read_text(encoding="utf-8"))
    d_swap = json.loads(SWAP_PATH.read_text(encoding="utf-8"))

    pin1_ra = d_pin1["regime_a"]["rows"]
    pgdh_ra = d_pgdh["regime_a"]["rows"]

    # Map matched_to_active_ik group_id onto 15-PGDH Regime-A compounds for complete 1:2 trio integrity
    des_by_ik = {c["inchikey"]: c for c in d_pgdh_des["regime_a"]["compounds"]}
    for r in pgdh_ra:
        src = des_by_ik.get(r["inchikey"], {})
        r["group_id"] = r["inchikey"] if int(r["label"]) == 1 else src.get("matched_to_active_ik")

    # Apply true qHTS ledger to PIN1 Regime-A rows
    for r in pin1_ra:
        cid = r.get("cid")
        if cid in PIN1_QHTS_LEDGER:
            r["true_source_aid"] = PIN1_QHTS_LEDGER[cid]["true_aid"]
            r["ledger_status"] = PIN1_QHTS_LEDGER[cid]["status"]
            r["ledger_note"] = PIN1_QHTS_LEDGER[cid]["note"]

    pin1_qhts = [r for r in pin1_ra if r.get("source_family") == "qhts_deck"]
    pin1_med = [r for r in pin1_ra if r.get("source_family") == "medchem_lit"]
    pin1_ra_clean = [r for r in pin1_ra if r.get("cid") not in (1263816, 107794)]
    pin1_qhts_clean = [r for r in pin1_qhts if r.get("cid") not in (1263816, 107794)]

    # Enrich pocket-swap arms with smiles, cid, prob_pin1, and prob_pgdh by inchikey
    pin1_by_ik = {r["inchikey"]: r for r in pin1_ra}
    pgdh_by_ik = {r["inchikey"]: r for r in pgdh_ra}
    swap_pin1_rows = []
    for r in d_swap["arm_pin1_ligands"]["rows"]:
        base = pin1_by_ik.get(r["inchikey"], {})
        swap_pin1_rows.append(
            {
                **r,
                "smiles": base.get("smiles"),
                "cid": base.get("cid"),
                "prob_pin1": r["prob_correct_target"],
                "prob_pgdh": r["prob_wrong_target"],
            }
        )
    swap_pgdh_rows = []
    for r in d_swap["arm_pgdh_ligands"]["rows"]:
        base = pgdh_by_ik.get(r["inchikey"], {})
        swap_pgdh_rows.append(
            {
                **r,
                "smiles": base.get("smiles"),
                "cid": base.get("cid"),
                "prob_pgdh": r["prob_correct_target"],
                "prob_pin1": r["prob_wrong_target"],
            }
        )
    swap_pin1_qhts = [r for r in swap_pin1_rows if r.get("source_family") == "qhts_deck"]
    swap_pin1_med = [r for r in swap_pin1_rows if r.get("source_family") == "medchem_lit"]
    swap_pin1_clean = [r for r in swap_pin1_rows if r.get("cid") not in (1263816, 107794)]

    # Build complete 1:2 matched-trio subset for 15-PGDH swap actives
    swap_pgdh_act_iks = {r["inchikey"] for r in swap_pgdh_rows if int(r["label"]) == 1}
    complete_pgdh_trios = [
        r for r in pgdh_ra if r.get("group_id") in swap_pgdh_act_iks
    ]

    sub_arm_reports = [
        _eval_subset("PIN1_RegimeA_pooled_all_45", pin1_ra, clf),
        _eval_subset("PIN1_RegimeA_qhts_deck_4v8", pin1_qhts, clf),
        _eval_subset("PIN1_RegimeA_medchem_lit_11v22", pin1_med, clf),
        _eval_subset("PIN1_RegimeA_clean_excl_1263816_107794", pin1_ra_clean, clf),
        _eval_subset("PIN1_RegimeA_qhts_clean_2v8", pin1_qhts_clean, clf),
        _eval_subset("PIN1_SwapArm_all_15v15_in_PIN1", swap_pin1_rows, clf, prob_key="prob_pin1"),
        _eval_subset("PIN1_SwapArm_all_15v15_in_PGDH", swap_pin1_rows, clf, prob_key="prob_pgdh"),
        _eval_subset("PIN1_SwapArm_qhts_4v4_in_PIN1", swap_pin1_qhts, clf, prob_key="prob_pin1"),
        _eval_subset("PIN1_SwapArm_medchem_11v11_in_PIN1", swap_pin1_med, clf, prob_key="prob_pin1"),
        _eval_subset("PIN1_SwapArm_clean_13v15_in_PIN1", swap_pin1_clean, clf, prob_key="prob_pin1"),
        _eval_subset("PGDH_RegimeA_full_30v59", pgdh_ra, clf),
        _eval_subset("PGDH_SwapArm_15v15_in_PGDH", swap_pgdh_rows, clf, prob_key="prob_pgdh"),
        _eval_subset("PGDH_SwapArm_15v15_in_PIN1", swap_pgdh_rows, clf, prob_key="prob_pin1"),
        _eval_subset("PGDH_SwapActives_Complete_1to2_Trios_45_in_PGDH", complete_pgdh_trios, clf),
    ]

    # Active-only attribution artifact audit: explicitly document why `-prob(15-PGDH)` = 0.942 invalidates 0.920!
    act_rows = [
        {**r, "true_is_pin1": 1} for r in swap_pin1_rows if int(r["label"]) == 1
    ] + [
        {**r, "true_is_pin1": 0} for r in swap_pgdh_rows if int(r["label"]) == 1
    ]
    y_attr = [r["true_is_pin1"] for r in act_rows]
    s_delta = [float(r["prob_pin1"]) - float(r["prob_pgdh"]) for r in act_rows]
    s_neg_pgdh = [-float(r["prob_pgdh"]) for r in act_rows]
    s_pos_pin1 = [float(r["prob_pin1"]) for r in act_rows]
    s_pb_attr = score_protein_blind(clf, [str(r["smiles"]) for r in act_rows])

    active_only_artifact_audit = {
        "n_actives": len(act_rows),
        "delta_prob_pin1_minus_pgdh_auc": bootstrap_roc_auc_ci(y_attr, s_delta, n_boot=2000, seed=42).model_dump(),
        "single_protein_neg_prob_pgdh_auc": bootstrap_roc_auc_ci(y_attr, s_neg_pgdh, n_boot=2000, seed=42).model_dump(),
        "single_protein_pos_prob_pin1_auc": bootstrap_roc_auc_ci(y_attr, s_pos_pin1, n_boot=2000, seed=42).model_dump(),
        "frozen_protein_blind_auc": bootstrap_roc_auc_ci(y_attr, s_pb_attr, n_boot=2000, seed=42).model_dump(),
        "interpretation": (
            "RETRACTED as a standalone claim of target attribution: `-prob(15-PGDH)` alone achieves 0.942 ROC-AUC "
            "vs 0.920 for `prob(PIN1) - prob(15-PGDH)` because 15-PGDH rejects PIN1's chemical series while recognizing "
            "15-PGDH actives, whereas `prob(PIN1)` alone is near-random (~0.50). True pocket-specific attribution "
            "requires paired Difference-in-Differences on same-assay similarity pairs (`regime_b_did_swap_Q13526_vs_P15428.json`) "
            "and cofactor-matched controls (`Exp 4A`/`Exp 4B`)."
        ),
    }

    # Recompute paired bootstrap on pocket swap with non-zero (k+1)/(B+1) floor
    y_pgdh_sw = [int(r["label"]) for r in swap_pgdh_rows]
    pgdh_paired = paired_bootstrap_delta_auc(
        y_pgdh_sw,
        [float(r["prob_pgdh"]) for r in swap_pgdh_rows],
        [float(r["prob_pin1"]) for r in swap_pgdh_rows],
        score_a_name="Correct_Holo_15PGDH",
        score_b_name="Wrong_Apo_PIN1",
        n_boot=2000,
        seed=42,
    ).model_dump()

    y_pin1_sw = [int(r["label"]) for r in swap_pin1_rows]
    pin1_paired = paired_bootstrap_delta_auc(
        y_pin1_sw,
        [float(r["prob_pin1"]) for r in swap_pin1_rows],
        [float(r["prob_pgdh"]) for r in swap_pin1_rows],
        score_a_name="Correct_Apo_PIN1",
        score_b_name="Wrong_Holo_15PGDH",
        n_boot=2000,
        seed=42,
    ).model_dump()

    out = {
        "version": "0.3.1a1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "pin1_qhts_ledger": {str(k): v for k, v in PIN1_QHTS_LEDGER.items()},
        "sub_arm_protein_blind_audit": sub_arm_reports,
        "pocket_swap_paired_recomputed": {
            "pgdh_ligands_correct_vs_wrong": pgdh_paired,
            "pin1_ligands_correct_vs_wrong": pin1_paired,
        },
        "active_only_attribution_artifact_audit": active_only_artifact_audit,
    }
    OUT_REANALYSIS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[STAGE 3.1] Wrote honest re-analysis to {OUT_REANALYSIS}", flush=True)
    for row in sub_arm_reports:
        print(
            f"  {row['subset']:48s} n={row['n']:2d} ({row['n_pos']}:{row['n_neg']}) | "
            f"Boltz={row['boltz_roc_auc']['estimate']} | PB={row['frozen_protein_blind_roc_auc']['estimate']} | "
            f"dAUC={row['boltz_minus_protein_blind']['delta_a_minus_b']} (p={row['boltz_minus_protein_blind']['p_value_two_sided']})",
            flush=True,
        )
    print(
        f"  [Active-only artifact check] Delta={active_only_artifact_audit['delta_prob_pin1_minus_pgdh_auc']['estimate']} "
        f"vs -prob(PGDH)={active_only_artifact_audit['single_protein_neg_prob_pgdh_auc']['estimate']} "
        f"vs +prob(PIN1)={active_only_artifact_audit['single_protein_pos_prob_pin1_auc']['estimate']}",
        flush=True,
    )
    return out


def _fetch_liu_chembl5589507_map(mols: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch exact same-assay CHEMBL5589507 (FP IC50) and CHEMBL5589506 (Kd) values for Liu et al. molecules."""
    out: dict[str, dict[str, Any]] = {}
    if not mols:
        return out
    with httpx.Client(headers=HTTP_HEADERS, timeout=30.0) as client:
        r = http_get_json_resilient(
            client,
            f"{CHEMBL_BASE}/activity.json",
            params={
                "molecule_chembl_id__in": ",".join(sorted(set(mols))),
                "target_chembl_id": "CHEMBL2288",
                "limit": 200,
            },
            retries=3,
        )
        if r.ok and r.data:
            for a in r.data.get("activities") or []:
                mid = str(a.get("molecule_chembl_id") or "")
                aid = str(a.get("assay_chembl_id") or "")
                val = a.get("standard_value")
                units = str(a.get("standard_units") or "")
                rel = str(a.get("standard_relation") or "")
                val_um = (float(val) / 1000.0) if (val is not None and units == "nM") else (float(val) if val is not None else None)
                rec = out.setdefault(mid, {})
                if aid == "CHEMBL5589507":
                    rec["fp_ic50_relation"] = rel
                    rec["fp_ic50_um"] = round(val_um, 4) if val_um is not None else None
                elif aid == "CHEMBL5589506" and a.get("standard_type") == "Kd":
                    rec["kd_um"] = round(val_um, 4) if val_um is not None else None
    return out


def _study_cluster(pair: dict[str, Any]) -> str:
    src = str(pair["active"].get("source") or "")
    if "CHEMBL5589506" in src or "CHEMBL5589507" in src:
        return "Liu_2024_JMedChem_CHEMBL5589507"
    if "CHEMBL6101196" in src:
        return "CHEMBL6101196"
    if "CHEMBL3379139" in src:
        return "CHEMBL3379139"
    if "CHEMBL4688201" in src:
        return "CHEMBL4688201"
    if "aid504536" in src.lower():
        return "PubChem_AID504536"
    return src or "unknown"


def run_part2_regime_b_did_swap(clf: LogisticRegression) -> dict[str, Any]:
    """Adjudicate & pocket-swap complete Regime-B close-similarity pairs (PIN1 <-> Holo 15-PGDH + NAD+)."""
    pin1_design = json.loads((BENCH_DIR / "Q13526_design_v03_deconfounded.json").read_text(encoding="utf-8"))
    pgdh_design = json.loads((BENCH_DIR / "P15428_design.json").read_text(encoding="utf-8"))

    pin1_spec = load_target_spec("pin1-apo")
    pgdh_spec = load_target_spec("15-pgdh-holo")
    pin1_msa = MSA_CACHE_DIR / str(pin1_spec["msa_filename"])
    pgdh_msa = MSA_CACHE_DIR / str(pgdh_spec["msa_filename"])
    pin1_active_site = set(pin1_spec.get("active_site_resnums") or [63, 68, 69, 113, 114, 131, 154])
    pgdh_active_site = set(pgdh_spec.get("active_site_resnums") or [138, 148, 151, 155, 185, 206])

    cache = LitmusCache(REPO_LITMUS_DB_PATH)
    t0 = time.monotonic()

    # Adjudicate Liu et al. CHEMBL5589507 FP IC50 values
    pin1_pairs = pin1_design["regime_b_pairs"]
    liu_mols = [
        str(x.get("chembl_id"))
        for p in pin1_pairs
        for x in (p["active"], p["inactive"])
        if str(x.get("chembl_id") or "").startswith(("CHEMBL558", "CHEMBL559"))
    ]
    liu_map = _fetch_liu_chembl5589507_map(liu_mols)

    # Select first 12 clean same-assay 15-PGDH (AID 2429 / AID 894) close-similarity pairs
    pgdh_pairs = pgdh_design["regime_b_pairs"][:12]

    # Collect unique ligands needed on each pocket
    need_pgdh: dict[str, dict[str, Any]] = {}
    for p in pin1_pairs:
        need_pgdh.setdefault(p["active"]["inchikey"], p["active"])
        need_pgdh.setdefault(p["inactive"]["inchikey"], p["inactive"])
    for p in pgdh_pairs:
        need_pgdh.setdefault(p["active"]["inchikey"], p["active"])
        need_pgdh.setdefault(p["inactive"]["inchikey"], p["inactive"])

    need_pin1: dict[str, dict[str, Any]] = {}
    for p in pin1_pairs:
        need_pin1.setdefault(p["active"]["inchikey"], p["active"])
        need_pin1.setdefault(p["inactive"]["inchikey"], p["inactive"])
    for p in pgdh_pairs:
        need_pin1.setdefault(p["active"]["inchikey"], p["active"])
        need_pin1.setdefault(p["inactive"]["inchikey"], p["inactive"])

    pgdh_folds: dict[str, dict[str, Any]] = {}
    pin1_folds: dict[str, dict[str, Any]] = {}
    n_fresh = 0
    n_reused = 0
    fresh_times: list[float] = []

    print(
        f"[STAGE 3.2] Folding Regime-B DiD Swap: {len(need_pgdh)} in Holo 15-PGDH + {len(need_pin1)} in Apo PIN1 "
        f"(most already cached; disk={free_disk_gib():.1f} GiB)",
        flush=True,
    )

    for idx, (ik, comp) in enumerate(need_pgdh.items(), start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        fold = fold_or_reuse_complex(
            target_slug="15-pgdh-holo",
            target_hash=str(pgdh_spec["target_hash"]),
            sequence=str(pgdh_spec["sequence"]),
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=pgdh_spec["cofactors"],
            msa_path=pgdh_msa if pgdh_msa.exists() else None,
            active_site_resnums=pgdh_active_site,
            preset="full",
            cache=cache,
        )
        pgdh_folds[ik] = fold
        if fold.get("execution_status") == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
            print(
                f"[DiD->PGDH {idx}/{len(need_pgdh)}] FRESH {comp.get('chembl_id') or comp.get('cid') or ik[:14]} "
                f"prob={fold.get('affinity_probability')} wall={fold.get('wall_clock_sec')}s disk={free_disk_gib():.1f}GiB",
                flush=True,
            )
        else:
            n_reused += 1

    for idx, (ik, comp) in enumerate(need_pin1.items(), start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        fold = fold_or_reuse_complex(
            target_slug="pin1-apo",
            target_hash=str(pin1_spec["target_hash"]),
            sequence=str(pin1_spec["sequence"]),
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=[],
            msa_path=pin1_msa if pin1_msa.exists() else None,
            active_site_resnums=pin1_active_site,
            preset="full",
            cache=cache,
        )
        pin1_folds[ik] = fold
        if fold.get("execution_status") == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
            print(
                f"[DiD->PIN1 {idx}/{len(need_pin1)}] FRESH {comp.get('chembl_id') or comp.get('cid') or ik[:14]} "
                f"prob={fold.get('affinity_probability')} wall={fold.get('wall_clock_sec')}s disk={free_disk_gib():.1f}GiB",
                flush=True,
            )
        else:
            n_reused += 1

    # Assemble adjudicated PIN1 similarity-pair DiD rows
    pin1_pair_rows: list[dict[str, Any]] = []
    for idx, p in enumerate(pin1_pairs, start=1):
        a, b = p["active"], p["inactive"]
        a_ik, b_ik = a["inchikey"], b["inchikey"]
        study = _study_cluster(p)
        a_ch = str(a.get("chembl_id") or "")
        b_ch = str(b.get("chembl_id") or "")
        pb_scores = score_protein_blind(clf, [a["smiles"], b["smiles"]])

        p_act_pin1 = pin1_folds[a_ik].get("affinity_probability")
        p_inact_pin1 = pin1_folds[b_ik].get("affinity_probability")
        p_act_pgdh = pgdh_folds[a_ik].get("affinity_probability")
        p_inact_pgdh = pgdh_folds[b_ik].get("affinity_probability")
        d_int = (p_act_pin1 - p_inact_pin1) if (p_act_pin1 is not None and p_inact_pin1 is not None) else None
        d_ctl = (p_act_pgdh - p_inact_pgdh) if (p_act_pgdh is not None and p_inact_pgdh is not None) else None
        did = (d_int - d_ctl) if (d_int is not None and d_ctl is not None) else None

        ua_act = _count_unassigned_chiral(a["smiles"])
        ua_inact = _count_unassigned_chiral(b["smiles"])

        pin1_pair_rows.append(
            {
                "pair_id": f"PIN1_SP_{idx:02d}",
                "pair_type": "similarity_pair",
                "study_cluster": study,
                "tanimoto": p["tanimoto"],
                "active_id": a_ch or str(a.get("cid")),
                "inactive_id": b_ch or str(b.get("cid")),
                "active_inchikey": a_ik,
                "inactive_inchikey": b_ik,
                "active_ac50_um": a.get("ac50_um"),
                "same_assay_adjudication": {
                    "active_fp_ic50": liu_map.get(a_ch) if a_ch in liu_map else None,
                    "inactive_fp_ic50": liu_map.get(b_ch) if b_ch in liu_map else None,
                    "note": (
                        "Adjudicated on same-assay CHEMBL5589507 FP IC50 (doi:10.1021/acs.jmedchem.4c01412)"
                        if study.startswith("Liu_")
                        else f"Same-assay source: {a.get('source')}"
                    ),
                },
                "unassigned_stereocenters": {"active": ua_act, "inactive": ua_inact, "any_unassigned": (ua_act > 0 or ua_inact > 0)},
                "prob_intended_pin1_active": p_act_pin1,
                "prob_intended_pin1_inactive": p_inact_pin1,
                "prob_control_pgdh_active": p_act_pgdh,
                "prob_control_pgdh_inactive": p_inact_pgdh,
                "delta_intended": round(d_int, 4) if d_int is not None else None,
                "delta_control": round(d_ctl, 4) if d_ctl is not None else None,
                "did_prob": round(did, 4) if did is not None else None,
                "protein_blind_active": pb_scores[0],
                "protein_blind_inactive": pb_scores[1],
                "protein_blind_delta": round(pb_scores[0] - pb_scores[1], 4),
            }
        )

    # Assemble 12 clean same-assay 15-PGDH similarity-pair DiD rows
    pgdh_pair_rows: list[dict[str, Any]] = []
    for idx, p in enumerate(pgdh_pairs, start=1):
        a, b = p["active"], p["inactive"]
        a_ik, b_ik = a["inchikey"], b["inchikey"]
        pb_scores = score_protein_blind(clf, [a["smiles"], b["smiles"]])

        p_act_pgdh = pgdh_folds[a_ik].get("affinity_probability")
        p_inact_pgdh = pgdh_folds[b_ik].get("affinity_probability")
        p_act_pin1 = pin1_folds[a_ik].get("affinity_probability")
        p_inact_pin1 = pin1_folds[b_ik].get("affinity_probability")
        d_int = (p_act_pgdh - p_inact_pgdh) if (p_act_pgdh is not None and p_inact_pgdh is not None) else None
        d_ctl = (p_act_pin1 - p_inact_pin1) if (p_act_pin1 is not None and p_inact_pin1 is not None) else None
        did = (d_int - d_ctl) if (d_int is not None and d_ctl is not None) else None

        pgdh_pair_rows.append(
            {
                "pair_id": f"PGDH_SP_{idx:02d}",
                "pair_type": "similarity_pair",
                "study_cluster": "NIH_15PGDH_AID894_AID2429",
                "tanimoto": p["tanimoto"],
                "active_id": str(a.get("cid") or a.get("chembl_id")),
                "inactive_id": str(b.get("cid") or b.get("chembl_id")),
                "active_inchikey": a_ik,
                "inactive_inchikey": b_ik,
                "active_ac50_um": a.get("ac50_um"),
                "prob_intended_pgdh_active": p_act_pgdh,
                "prob_intended_pgdh_inactive": p_inact_pgdh,
                "prob_control_pin1_active": p_act_pin1,
                "prob_control_pin1_inactive": p_inact_pin1,
                "delta_intended": round(d_int, 4) if d_int is not None else None,
                "delta_control": round(d_ctl, 4) if d_ctl is not None else None,
                "did_prob": round(did, 4) if did is not None else None,
                "protein_blind_active": pb_scores[0],
                "protein_blind_inactive": pb_scores[1],
                "protein_blind_delta": round(pb_scores[0] - pb_scores[1], 4),
            }
        )

    def _summarize_did(rows: list[dict[str, Any]], int_a: str, int_i: str, ctl_a: str, ctl_i: str) -> dict[str, Any]:
        valid = [
            r for r in rows
            if r[int_a] is not None and r[int_i] is not None and r[ctl_a] is not None and r[ctl_i] is not None
        ]
        res = evaluate_did_pairs(
            [r[int_a] for r in valid],
            [r[int_i] for r in valid],
            [r[ctl_a] for r in valid],
            [r[ctl_i] for r in valid],
        )
        pb_wins = sum(1 for r in valid if r["protein_blind_delta"] > 0)
        res["frozen_protein_blind_pair_accuracy"] = clopper_pearson_ci(pb_wins, len(valid)).model_dump()
        res["frozen_protein_blind_did"] = 0.0
        return res

    pin1_did_all = _summarize_did(
        pin1_pair_rows,
        "prob_intended_pin1_active",
        "prob_intended_pin1_inactive",
        "prob_control_pgdh_active",
        "prob_control_pgdh_inactive",
    )
    pin1_liu_only = _summarize_did(
        [r for r in pin1_pair_rows if r["study_cluster"].startswith("Liu_")],
        "prob_intended_pin1_active",
        "prob_intended_pin1_inactive",
        "prob_control_pgdh_active",
        "prob_control_pgdh_inactive",
    )
    pin1_non_liu = _summarize_did(
        [r for r in pin1_pair_rows if not r["study_cluster"].startswith("Liu_")],
        "prob_intended_pin1_active",
        "prob_intended_pin1_inactive",
        "prob_control_pgdh_active",
        "prob_control_pgdh_inactive",
    )
    pin1_assigned_stereo_only = _summarize_did(
        [r for r in pin1_pair_rows if not r["unassigned_stereocenters"]["any_unassigned"]],
        "prob_intended_pin1_active",
        "prob_intended_pin1_inactive",
        "prob_control_pgdh_active",
        "prob_control_pgdh_inactive",
    )

    # Leave-one-study-out clustered DiD on PIN1
    studies = sorted({r["study_cluster"] for r in pin1_pair_rows})
    loso_pin1: dict[str, Any] = {}
    for st in studies:
        sub = [r for r in pin1_pair_rows if r["study_cluster"] != st]
        loso_pin1[f"drop_{st}"] = _summarize_did(
            sub,
            "prob_intended_pin1_active",
            "prob_intended_pin1_inactive",
            "prob_control_pgdh_active",
            "prob_control_pgdh_inactive",
        )

    pgdh_did_all = _summarize_did(
        pgdh_pair_rows,
        "prob_intended_pgdh_active",
        "prob_intended_pgdh_inactive",
        "prob_control_pin1_active",
        "prob_control_pin1_inactive",
    )

    # Pooled 28-pair bidirectional DiD (16 PIN1 + 12 15-PGDH)
    pooled_did = evaluate_did_pairs(
        [r["prob_intended_pin1_active"] for r in pin1_pair_rows] + [r["prob_intended_pgdh_active"] for r in pgdh_pair_rows],
        [r["prob_intended_pin1_inactive"] for r in pin1_pair_rows] + [r["prob_intended_pgdh_inactive"] for r in pgdh_pair_rows],
        [r["prob_control_pgdh_active"] for r in pin1_pair_rows] + [r["prob_control_pin1_active"] for r in pgdh_pair_rows],
        [r["prob_control_pgdh_inactive"] for r in pin1_pair_rows] + [r["prob_control_pin1_inactive"] for r in pgdh_pair_rows],
    )

    out = {
        "version": "0.3.1a1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": "Adjudicated Regime-B Close-Similarity Pair Difference-in-Differences Swap (PIN1 <-> Holo 15-PGDH + NAD+)",
        "n_fresh_mps_folds": n_fresh,
        "n_reused_from_cache": n_reused,
        "median_fresh_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "pin1_similarity_pairs_in_pin1_vs_pgdh": {
            "summary_all_16": pin1_did_all,
            "summary_liu_2024_10_pairs": pin1_liu_only,
            "summary_non_liu_6_pairs": pin1_non_liu,
            "summary_assigned_stereocenters_only": pin1_assigned_stereo_only,
            "leave_one_study_out": loso_pin1,
            "pairs": pin1_pair_rows,
        },
        "pgdh_similarity_pairs_in_pgdh_vs_pin1": {
            "summary_12_pairs": pgdh_did_all,
            "pairs": pgdh_pair_rows,
        },
        "pooled_bidirectional_28_pairs": pooled_did,
    }
    OUT_DID_SWAP.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[STAGE 3.2 DONE] Wrote {OUT_DID_SWAP} in {out['total_elapsed_min']} min (fresh={n_fresh}, reused={n_reused})", flush=True)
    print(f"  PIN1 16 pairs DiD: intended={pin1_did_all['intended_pair_accuracy']['k']}/{pin1_did_all['n_pairs']}, control={pin1_did_all['control_pair_accuracy']['k']}/{pin1_did_all['n_pairs']}, DiD>0={pin1_did_all['did_positive_rate']['k']}/{pin1_did_all['n_pairs']}, mean_DiD={pin1_did_all['mean_did']} {pin1_did_all['mean_did_ci_95']}, perm_p={pin1_did_all['permutation_p_two_sided']}", flush=True)
    print(f"  PGDH 12 pairs DiD: intended={pgdh_did_all['intended_pair_accuracy']['k']}/{pgdh_did_all['n_pairs']}, control={pgdh_did_all['control_pair_accuracy']['k']}/{pgdh_did_all['n_pairs']}, DiD>0={pgdh_did_all['did_positive_rate']['k']}/{pgdh_did_all['n_pairs']}, mean_DiD={pgdh_did_all['mean_did']} {pgdh_did_all['mean_did_ci_95']}, perm_p={pgdh_did_all['permutation_p_two_sided']}", flush=True)
    print(f"  POOLED 28 pairs DiD: DiD>0={pooled_did['did_positive_rate']['k']}/{pooled_did['n_pairs']}, mean_DiD={pooled_did['mean_did']} {pooled_did['mean_did_ci_95']}, perm_p={pooled_did['permutation_p_two_sided']}", flush=True)
    return out


def main() -> None:
    clf = fit_frozen_4target_protein_blind()
    run_part1_honest_reanalysis(clf)
    run_part2_regime_b_did_swap(clf)


if __name__ == "__main__":
    main()
