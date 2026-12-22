"""Litmus-Swap-v1 Experiment 4A: Cofactor-Matched 3-Pocket Control on 15-PGDH (30 Folds).

Tests whether Boltz-2's strong discrimination on Holo 15-PGDH + NAD+ (P15428, ROC-AUC = 0.956 on the 30-ligand
swap arm) vs Apo PIN1 (Q13526, ROC-AUC = 0.467) reflects genuine 15-PGDH active-site recognition or merely a
generic NAD+-cofactor / Rossmann-fold dehydrogenase bias.

Folds all 30 15-PGDH swap ligands (15 novel PDB<0.40 actives + 15 matched AID 894 inactives) inside a second
NAD+-dependent Rossmann-fold dehydrogenase: Holo LDHA + NAD+ (P00338, 332 AA, cofactors=[NAD]).
Cross-checks every ligand against PubChem AID 1347041 (LDHA qHTS) to separate any dual-actives from
experimentally confirmed LDHA-inactive 15-PGDH actives (28/30 experimentally confirmed LDHA-inactive, 0 dual!).

Outputs:
- `data/benchmarks/litmus_benchmarks/exp4a_cofactor_control_P15428_vs_P00338_vs_Q13526.json`
"""

from __future__ import annotations

import gzip
import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

import litmus_bio
from litmus_bio.audit.provenance import load_pubchem_aid_by_cid
from litmus_bio.benchmark.baselines import morgan_bit_matrix
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.benchmark.runner import (
    fold_or_reuse_complex,
    load_target_spec,
    prune_transient_boltz_scratch,
)
from litmus_bio.benchmark.stats import (
    bootstrap_roc_auc_ci,
    paired_bootstrap_delta_auc,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    MIN_FREE_DISK_GIB,
    MSA_CACHE_DIR,
    REPO_LITMUS_DB_PATH,
    REPO_PUBCHEM_AID_CACHE_DIR,
    free_disk_gib,
)

OUT_PATH = BENCH_DIR / "exp4a_cofactor_control_P15428_vs_P00338_vs_Q13526.json"
SWAP_PATH = BENCH_DIR / "pocket_swap_Q13526_vs_P15428.json"
PGDH_PATH = BENCH_DIR / "P15428.json"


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


def main() -> None:
    d_swap = json.loads(SWAP_PATH.read_text(encoding="utf-8"))
    d_pgdh = json.loads(PGDH_PATH.read_text(encoding="utf-8"))
    pgdh_by_ik = {r["inchikey"]: r for r in d_pgdh["regime_a"]["rows"]}

    ldha_spec = load_target_spec("ldha-nad-holo")
    ldha_msa = MSA_CACHE_DIR / str(ldha_spec["msa_filename"])
    ldha_active_site = set(ldha_spec.get("active_site_resnums") or [106, 166, 169, 193, 248])

    act_path = REPO_PUBCHEM_AID_CACHE_DIR / "aid_1347041_actives.json.gz"
    inact_path = REPO_PUBCHEM_AID_CACHE_DIR / "aid_1347041_clean_inactives.json.gz"
    inconc_path = REPO_PUBCHEM_AID_CACHE_DIR / "aid_1347041_inconclusive.json.gz"
    ldha_table_available = True
    ldha_act_cids: set[int] = set()
    ldha_inact_cids: set[int] = set()
    ldha_inconc_cids: set[int] = set()
    if act_path.exists() and inact_path.exists() and inconc_path.exists():
        ldha_act_cids = set(json.loads(gzip.decompress(act_path.read_bytes())))
        ldha_inact_cids = set(json.loads(gzip.decompress(inact_path.read_bytes())))
        ldha_inconc_cids = set(json.loads(gzip.decompress(inconc_path.read_bytes())))
    else:
        tbl, err = load_pubchem_aid_by_cid(1347041, cache_dir=REPO_PUBCHEM_AID_CACHE_DIR)
        if err or not tbl:
            ldha_table_available = False
        else:
            for cid_k, rows_k in tbl.items():
                outcomes = {str(r.get("outcome") or "").strip().lower() for r in rows_k if r.get("outcome")}
                if outcomes == {"inactive"}:
                    ldha_inact_cids.add(int(cid_k))
                elif "active" in outcomes:
                    ldha_act_cids.add(int(cid_k))
                elif outcomes:
                    ldha_inconc_cids.add(int(cid_k))
            REPO_PUBCHEM_AID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            act_path.write_bytes(gzip.compress(json.dumps(sorted(ldha_act_cids)).encode("utf-8")))
            inact_path.write_bytes(gzip.compress(json.dumps(sorted(ldha_inact_cids)).encode("utf-8")))
            inconc_path.write_bytes(gzip.compress(json.dumps(sorted(ldha_inconc_cids)).encode("utf-8")))

    cache = LitmusCache(REPO_LITMUS_DB_PATH)
    swap_rows = d_swap["arm_pgdh_ligands"]["rows"]
    t0 = time.monotonic()

    print(
        f"[EXP 4A] Cofactor-Matched 3-Pocket Control: folding {len(swap_rows)} 15-PGDH ligands in "
        f"Holo LDHA + NAD+ (P00338, 332 AA; disk={free_disk_gib():.1f} GiB)",
        flush=True,
    )

    enriched_rows: list[dict[str, Any]] = []
    n_fresh = 0
    n_reused = 0
    fresh_times: list[float] = []

    for idx, r in enumerate(swap_rows, start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        ik = r["inchikey"]
        base = pgdh_by_ik[ik]
        cid = base.get("cid")
        if not ldha_table_available:
            ldha_exp_status = "LDHA_UPSTREAM_UNAVAILABLE"
        elif cid in ldha_act_cids:
            ldha_exp_status = "LDHA_ACTIVE_DUAL"
        elif cid in ldha_inact_cids:
            ldha_exp_status = "LDHA_CONFIRMED_INACTIVE"
        elif cid in ldha_inconc_cids:
            ldha_exp_status = "LDHA_INCONCLUSIVE"
        else:
            ldha_exp_status = "LDHA_UNTESTED"

        fold = fold_or_reuse_complex(
            target_slug="ldha-nad-holo",
            target_hash=str(ldha_spec["target_hash"]),
            sequence=str(ldha_spec["sequence"]),
            inchikey=ik,
            canonical_smiles=str(base["smiles"]),
            cofactors=ldha_spec["cofactors"],
            msa_path=ldha_msa,
            active_site_resnums=ldha_active_site,
            preset="full",
            cache=cache,
        )
        if fold.get("execution_status") == "executed_fresh":
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        else:
            n_reused += 1
        print(
            f"[EXP4A {idx:2d}/{len(swap_rows)}] lbl={r['label']} {r['label_name'][:24]:24s} "
            f"PGDH={r['prob_correct_target']} LDHA={fold.get('affinity_probability')} PIN1={r['prob_wrong_target']} "
            f"exp={ldha_exp_status} ({fold.get('execution_status')}, {fold.get('wall_clock_sec')}s) "
            f"disk={free_disk_gib():.1f}GiB",
            flush=True,
        )
        enriched_rows.append(
            {
                "inchikey": ik,
                "cid": cid,
                "label_name": r["label_name"],
                "smiles": base["smiles"],
                "label_15pgdh": int(r["label"]),
                "aid1347041_ldha_status": ldha_exp_status,
                "prob_holo_15pgdh_nad": r["prob_correct_target"],
                "prob_holo_ldha_nad": fold.get("affinity_probability"),
                "prob_apo_pin1": r["prob_wrong_target"],
                "val_holo_ldha_nad": fold.get("affinity_pred_value"),
                "iptm_holo_ldha_nad": fold.get("iptm"),
                "plddt_holo_ldha_nad": fold.get("plddt_ligand"),
                "strain_global_ldha_kcal": fold.get("strain_global_kcal"),
                "cif_path_ldha": fold.get("cif_path"),
                "wall_clock_sec_ldha": fold.get("wall_clock_sec"),
            }
        )

    clf = _fit_frozen_4target_pb()
    pb_all = [round(float(p), 4) for p in clf.predict_proba(morgan_bit_matrix([r["smiles"] for r in enriched_rows]))[:, 1]]
    for r, pbs in zip(enriched_rows, pb_all, strict=True):
        r["frozen_protein_blind_prob"] = pbs

    def _summarize(subset_name: str, sub: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [r for r in sub if r["prob_holo_ldha_nad"] is not None]
        y = [int(r["label_15pgdh"]) for r in valid]
        s_pgdh = [float(r["prob_holo_15pgdh_nad"]) for r in valid]
        s_ldha = [float(r["prob_holo_ldha_nad"]) for r in valid]
        s_pin1 = [float(r["prob_apo_pin1"]) for r in valid]
        s_pb = [float(r["frozen_protein_blind_prob"]) for r in valid]
        s_delta_pgdh_ldha = [a - b for a, b in zip(s_pgdh, s_ldha, strict=True)]
        return {
            "subset": subset_name,
            "n": len(valid),
            "n_pos": sum(y),
            "n_neg": len(y) - sum(y),
            "roc_auc_holo_15pgdh_nad": bootstrap_roc_auc_ci(y, s_pgdh, n_boot=2000, seed=42).model_dump(),
            "roc_auc_holo_ldha_nad": bootstrap_roc_auc_ci(y, s_ldha, n_boot=2000, seed=42).model_dump(),
            "roc_auc_apo_pin1": bootstrap_roc_auc_ci(y, s_pin1, n_boot=2000, seed=42).model_dump(),
            "roc_auc_delta_pgdh_minus_ldha": bootstrap_roc_auc_ci(y, s_delta_pgdh_ldha, n_boot=2000, seed=42).model_dump(),
            "roc_auc_frozen_protein_blind": bootstrap_roc_auc_ci(y, s_pb, n_boot=2000, seed=42).model_dump(),
            "paired_pgdh_minus_ldha": paired_bootstrap_delta_auc(
                y, s_pgdh, s_ldha, score_a_name="Holo_15PGDH_NAD", score_b_name="Holo_LDHA_NAD", n_boot=2000, seed=42
            ).model_dump(),
            "paired_ldha_minus_pin1": paired_bootstrap_delta_auc(
                y, s_ldha, s_pin1, score_a_name="Holo_LDHA_NAD", score_b_name="Apo_PIN1", n_boot=2000, seed=42
            ).model_dump(),
            "paired_pgdh_minus_pin1": paired_bootstrap_delta_auc(
                y, s_pgdh, s_pin1, score_a_name="Holo_15PGDH_NAD", score_b_name="Apo_PIN1", n_boot=2000, seed=42
            ).model_dump(),
            "mean_prob_by_class": {
                "holo_15pgdh_nad": {
                    "active": round(float(np.mean([r["prob_holo_15pgdh_nad"] for r in valid if r["label_15pgdh"] == 1])), 4),
                    "inactive": round(float(np.mean([r["prob_holo_15pgdh_nad"] for r in valid if r["label_15pgdh"] == 0])), 4),
                },
                "holo_ldha_nad": {
                    "active": round(float(np.mean([r["prob_holo_ldha_nad"] for r in valid if r["label_15pgdh"] == 1])), 4),
                    "inactive": round(float(np.mean([r["prob_holo_ldha_nad"] for r in valid if r["label_15pgdh"] == 0])), 4),
                },
                "apo_pin1": {
                    "active": round(float(np.mean([r["prob_apo_pin1"] for r in valid if r["label_15pgdh"] == 1])), 4),
                    "inactive": round(float(np.mean([r["prob_apo_pin1"] for r in valid if r["label_15pgdh"] == 0])), 4),
                },
            },
        }

    confirmed_ldha_inact = [r for r in enriched_rows if r["aid1347041_ldha_status"] == "LDHA_CONFIRMED_INACTIVE"]
    out = {
        "version": litmus_bio.__version__,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "title": "Litmus-Swap-v1 Exp 4A: Cofactor-Matched 3-Pocket Control (Holo 15-PGDH + NAD+ vs Holo LDHA + NAD+ vs Apo PIN1)",
        "n_fresh_mps_folds": n_fresh,
        "n_reused_from_cache": n_reused,
        "median_fresh_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "all_30_ligands": _summarize("all_30_15pgdh_swap_ligands", enriched_rows),
        "confirmed_ldha_inactive_28_ligands": _summarize("confirmed_aid1347041_ldha_inactive_only", confirmed_ldha_inact),
        "rows": enriched_rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    s_all = out["all_30_ligands"]
    s_clean = out["confirmed_ldha_inactive_28_ligands"]
    print(f"\n[EXP 4A DONE] Wrote {OUT_PATH} in {out['total_elapsed_min']} min (fresh={n_fresh}, reused={n_reused})", flush=True)
    print(
        f"  All 30:    Holo 15-PGDH={s_all['roc_auc_holo_15pgdh_nad']['estimate']} | "
        f"Holo LDHA={s_all['roc_auc_holo_ldha_nad']['estimate']} | "
        f"Apo PIN1={s_all['roc_auc_apo_pin1']['estimate']} | "
        f"dAUC(PGDH-LDHA)={s_all['paired_pgdh_minus_ldha']['delta_a_minus_b']} (p={s_all['paired_pgdh_minus_ldha']['p_value_two_sided']})",
        flush=True,
    )
    print(
        f"  Clean 28:  Holo 15-PGDH={s_clean['roc_auc_holo_15pgdh_nad']['estimate']} | "
        f"Holo LDHA={s_clean['roc_auc_holo_ldha_nad']['estimate']} | "
        f"Apo PIN1={s_clean['roc_auc_apo_pin1']['estimate']} | "
        f"dAUC(PGDH-LDHA)={s_clean['paired_pgdh_minus_ldha']['delta_a_minus_b']} (p={s_clean['paired_pgdh_minus_ldha']['p_value_two_sided']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
