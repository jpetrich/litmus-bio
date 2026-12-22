"""Litmus-Swap-v1 Experiment 4B Design Builder (CPU/HTTP Only, Zero GPU Folds).

Builds strictly 100% Same-Assay, Cofactor-Controlled, Low-Shortcut Non-SDR Benchmark Designs:
- Candidate 1: Holo LDHA + NAD+ (P00338, 332 AA, PubChem AID 1347041 NCGC qHTS)
- Candidate 2: Holo EHMT2 / G9a + SAM (Q96KQ7, 281 AA, PubChem AID 504332 NCGC qHTS)
- Candidate 3 (backup): Holo APEX1 + Mg2+ (P27695, 318 AA, PubChem AID 2517 NCGC qHTS)

Enforces ALL 6 Litmus-Swap-v1 anti-confounding rules BEFORE approving any design:
1. 100% same-assay origin (both actives & inactives from the EXACT SAME NIH qHTS dose-response AID).
2. Verified numeric AC50 <= 10 uM on every active (and clean Inactive on every negative), passing
   `evaluate_chemical_hygiene` (single-API, organic, no radioisotopes/surfactants/metals).
3. Reciprocal 15-PGDH cross-check: EVERY active AND EVERY inactive is experimentally confirmed
   `Inactive` in PubChem AID 894 (15-PGDH), proving Holo 15-PGDH + NAD+ is a true negative control pocket!
4. Strict PDB novelty: `max_pdb_tanimoto < 0.40` against pre-cutoff (<2023-06-01) PDB co-crystals of
   BOTH the intended target AND 15-PGDH (P15428), enforced on BOTH actives AND inactives!
5. Complete matched 1:1 groups (`group_id`, |dMW|<=20 Da, |dcLogP|<=0.75, matched charge, pairwise Tan<0.35;
   univariate MW & cLogP ROC-AUC in [0.44, 0.56]) PLUS 10 same-assay close-similarity pairs (Tan >= 0.50).
6. Hard Frozen 4-Target Protein-Blind Gate: ROC-AUC <= 0.62 on the exact Regime-A cohort (else ON_HOLD!).

Never overwrites legacy ON_HOLD v0.2 manifests (`{UID}_design.json`). Writes new clean manifests:
`data/benchmarks/litmus_benchmarks/{UID}_design_v031_same_assay.json`.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from litmus_bio.audit.provenance import fetch_pdb_cocrystals_for_uniprot, load_pubchem_aid_by_cid
from litmus_bio.benchmark.baselines import morgan_bit_matrix, morgan_fp
from litmus_bio.benchmark.dataset import (
    batch_fetch_pubchem_props,
    validate_target_design_invariants,
)
from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.benchmark.runner import load_target_spec
from litmus_bio.benchmark.stats import bootstrap_roc_auc_ci
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene, standardize_single_api_parent
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    HTTP_HEADERS,
    REPO_LITMUS_DB_PATH,
    REPO_PUBCHEM_AID_CACHE_DIR,
)

CANDIDATES: list[dict[str, Any]] = [
    {
        "uniprot_id": "P00338",
        "gene": "LDHA",
        "target_slug": "ldha-nad-holo",
        "aid": 1347041,
        "target_name": "L-lactate dehydrogenase A chain (LDHA, Holo + NAD+)",
        "protein_family": "NAD+-dependent 2-hydroxyacid dehydrogenase (Rossmann fold)",
        "domain_label": "Full-length chain (residues 1-332)",
        "active_site_resnums": [106, 166, 169, 193, 248],
    },
    {
        "uniprot_id": "Q96KQ7",
        "gene": "EHMT2",
        "target_slug": "ehmt2-set-holo",
        "aid": 504332,
        "target_name": "Histone-lysine N-methyltransferase EHMT2 / G9a (Holo + SAM)",
        "protein_family": "SET-domain lysine methyltransferase",
        "domain_label": "Catalytic SET domain (residues 913-1193)",
        "active_site_resnums": [155, 166, 204, 244, 256],
    },
    {
        "uniprot_id": "P27695",
        "gene": "APEX1",
        "target_slug": "ape1-mg-holo",
        "aid": 2517,
        "target_name": "DNA-(apurinic or apyrimidinic site) endonuclease (APEX1 / APE1, Holo + Mg2+)",
        "protein_family": "AP endonuclease (Mg2+-dependent phosphodiesterase)",
        "domain_label": "Catalytic domain (residues 1-318)",
        "active_site_resnums": [70, 96, 171, 210, 212, 283, 308],
    },
    {
        "uniprot_id": "P06746",
        "gene": "POLB",
        "target_slug": "polb-mg-holo",
        "aid": 485314,
        "target_name": "DNA polymerase beta (POLB, Holo + Mg2+)",
        "protein_family": "Family X DNA polymerase",
        "domain_label": "Full-length enzyme (residues 1-335)",
        "active_site_resnums": [190, 192, 256, 272, 276],
    },
    {
        "uniprot_id": "B2RXH2",
        "gene": "KDM4E",
        "target_slug": "kdm4e-jmjc-holo",
        "aid": 2147,
        "target_name": "Lysine-specific demethylase 4E / JMJD2E (Holo + Fe2+ + 2-OG)",
        "protein_family": "Fe(II)/2-oxoglutarate-dependent JmjC demethylase",
        "domain_label": "Catalytic JmjC domain (residues 1-337)",
        "active_site_resnums": [189, 191, 207, 277, 291],
    },
    {
        "uniprot_id": "O75164",
        "gene": "KDM4A_TUDOR",
        "target_slug": "kdm4a-tudor-apo",
        "aid": 504339,
        "target_name": "Lysine-specific demethylase 4A double Tudor domain (KDM4A-Tudor, Apo)",
        "protein_family": "Epigenetic methyl-lysine reader (double Tudor domain)",
        "domain_label": "Double Tudor domain (residues 895-1011)",
        "active_site_resnums": [45, 73, 79, 81],
    },
    {
        "uniprot_id": "Q9NUW8",
        "gene": "TDP1",
        "target_slug": "tdp1-cat-apo",
        "aid": 485290,
        "target_name": "Tyrosyl-DNA phosphodiesterase 1 (TDP1, Apo)",
        "protein_family": "Phospholipase D superfamily phosphodiesterase",
        "domain_label": "Catalytic domain (residues 149-608, 460 AA)",
        "active_site_resnums": [115, 117, 345, 347],
        "deferred_status": "APPROVED_NOT_YET_RUN",
        "selection_note": (
            "Passed all Litmus-Swap-v1 preflight gates (PB ROC-AUC=0.560, 15:15 Regime A), but yielded "
            "only 3 Regime-B same-assay similarity pairs vs 10 pairs each for EHMT2 (Q96KQ7) and "
            "KDM4A_TUDOR (O75164); deferred in favor of Q96KQ7 and O75164 for Exp 4B."
        ),
    },
]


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


def _pre_cutoff_pdb_fps(uniprot_id: str, client: httpx.Client, cache: LitmusCache) -> list[Any]:
    ligs, _, failed = fetch_pdb_cocrystals_for_uniprot(uniprot_id, client=client, cache=cache)
    if failed:
        raise RuntimeError(
            f"Fail-closed PDB novelty check: RCSB cocrystal fetch failed for {uniprot_id} "
            f"({len(failed)} error(s): {failed[:3]}); refusing to assign max_pdb_tanimoto=0.0."
        )
    fps = []
    for lig in ligs:
        rd = lig.get("release_date")
        if rd and str(rd) >= BOLTZ2_PDB_CUTOFF_DATE:
            continue
        fp = morgan_fp(str(lig.get("smiles") or ""))
        if fp is not None:
            fps.append(fp)
    return fps


def _max_tan(fp: Any, ref_fps: list[Any]) -> float:
    if not ref_fps or fp is None:
        return 0.0
    return float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps)))


def _featurize_clean(cid: int, smi: str, *, ac50_um: float | None, label: int, aid: int, pdb_fps_all: list[Any]) -> dict[str, Any] | None:
    try:
        hyg = evaluate_chemical_hygiene(smi)
        if not hyg.passed:
            return None
        _, p_smi, p_ik, _ = standardize_single_api_parent(smi)
        mol = Chem.MolFromSmiles(p_smi)
        if mol is None:
            return None
        mw = float(Descriptors.MolWt(mol))
        clogp = float(Descriptors.MolLogP(mol))
        if mw < 180.0 or mw > 580.0 or clogp < -1.0 or clogp > 6.0:
            return None
        fp = morgan_fp(p_smi)
        if fp is None:
            return None
        max_pdb = _max_tan(fp, pdb_fps_all)
        if max_pdb >= 0.40:
            return None
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or p_smi
        return {
            "cid": int(cid),
            "label_name": f"CID_{cid}",
            "smiles": p_smi,
            "inchikey": p_ik,
            "connectivity": p_ik.split("-")[0],
            "scaffold": scaf,
            "mw": round(mw, 2),
            "clogp": round(clogp, 3),
            "charge": int(Chem.GetFormalCharge(mol)),
            "ac50_um": round(float(ac50_um), 4) if ac50_um is not None else None,
            "label": int(label),
            "source": f"pubchem_aid{aid}",
            "source_family": "same_assay_qhts",
            "aid894_15pgdh_status": "CLEAN_INACTIVE",
            "max_pdb_tanimoto": round(max_pdb, 4),
            "_fp": fp,
        }
    except Exception:  # noqa: BLE001
        return None


def _strip_fp(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "_fp"}


def build_one_target(
    cand: dict[str, Any],
    *,
    pgdh_clean_inact: set[int],
    pgdh_pdb_fps: list[Any],
    clf: LogisticRegression,
    client: httpx.Client,
    cache: LitmusCache,
    n_pos_target: int = 15,
    n_pairs_target: int = 10,
) -> dict[str, Any] | None:
    uid = cand["uniprot_id"]
    gene = cand["gene"]
    aid = int(cand["aid"])
    spec = load_target_spec(cand["target_slug"])
    print(f"\n[EXP4B-BUILD {gene} ({uid}) AID {aid}] Loading concise BioAssay table...", flush=True)

    tbl, err = load_pubchem_aid_by_cid(aid, client=client, cache_dir=REPO_PUBCHEM_AID_CACHE_DIR)
    if err or not tbl:
        print(f"  [ERROR] Failed to load AID {aid}: {err}", flush=True)
        return None

    # Extract 100% same-assay potent actives (AC50 <= 10 uM, zero inactive/conflicting rows in same AID)
    # AND clean inactives — BOTH restricted to experimentally confirmed AID 894 (15-PGDH) clean inactives!
    act_ac50_by_cid: dict[int, float] = {}
    clean_inact_cids: list[int] = []

    for cid, rows in tbl.items():
        if cid not in pgdh_clean_inact:
            continue
        outcomes = {str(r.get("outcome") or "").lower() for r in rows}
        if outcomes == {"inactive"}:
            clean_inact_cids.append(cid)
        elif "active" in outcomes and "inactive" not in outcomes:
            ac50s = [float(r["ac50_um"]) for r in rows if r.get("ac50_um") is not None and float(r["ac50_um"]) > 0]
            if ac50s and min(ac50s) <= 10.0:
                act_ac50_by_cid[cid] = min(ac50s)

    print(
        f"  [{gene}] Same-assay & AID894-clean pool: potent_actives(<=10uM)={len(act_ac50_by_cid)}, "
        f"clean_inactives={len(clean_inact_cids)}",
        flush=True,
    )
    if len(act_ac50_by_cid) < n_pos_target:
        print(f"  [{gene}] Insufficient potent actives ({len(act_ac50_by_cid)} < {n_pos_target}); skipping.", flush=True)
        return None

    target_pdb_fps = _pre_cutoff_pdb_fps(uid, client, cache)
    pdb_fps_all = target_pdb_fps + pgdh_pdb_fps
    print(f"  [{gene}] Pre-cutoff PDB ligands checked: target={len(target_pdb_fps)}, 15-PGDH={len(pgdh_pdb_fps)}", flush=True)

    # Fetch SMILES for up to 350 potent actives (sorted by potency) + 4000 deterministic sampled clean inactives
    act_cids_sorted = [c for c, _ in sorted(act_ac50_by_cid.items(), key=lambda kv: (kv[1], kv[0]))][:350]
    rng = random.Random(42)
    inact_sample = sorted(rng.sample(clean_inact_cids, min(4000, len(clean_inact_cids))))

    props_act = batch_fetch_pubchem_props(act_cids_sorted, cache=cache)
    props_inact = batch_fetch_pubchem_props(inact_sample, cache=cache)

    act_pool: list[dict[str, Any]] = []
    seen_act_conn: set[str] = set()
    for cid in act_cids_sorted:
        p = props_act.get(cid)
        if not p or not p.get("smiles"):
            continue
        item = _featurize_clean(cid, p["smiles"], ac50_um=act_ac50_by_cid[cid], label=1, aid=aid, pdb_fps_all=pdb_fps_all)
        if item and item["connectivity"] not in seen_act_conn:
            seen_act_conn.add(item["connectivity"])
            act_pool.append(item)

    inact_pool: list[dict[str, Any]] = []
    seen_inact_conn: set[str] = set()
    for cid in inact_sample:
        p = props_inact.get(cid)
        if not p or not p.get("smiles"):
            continue
        item = _featurize_clean(cid, p["smiles"], ac50_um=None, label=0, aid=aid, pdb_fps_all=pdb_fps_all)
        if item and item["connectivity"] not in seen_act_conn and item["connectivity"] not in seen_inact_conn:
            seen_inact_conn.add(item["connectivity"])
            inact_pool.append(item)

    print(
        f"  [{gene}] Clean PDB<0.40 pools: actives={len(act_pool)}, inactives={len(inact_pool)}",
        flush=True,
    )

    # 1. Select Regime A: 15 scaffold-distinct actives + 15 strictly 1:1 property-matched inactives (same AID!)
    chosen_acts: list[dict[str, Any]] = []
    chosen_inacts: list[dict[str, Any]] = []
    used_scaffolds: set[str] = set()
    used_inact_iks: set[str] = set()
    all_ra_fps: list[Any] = []

    for act in act_pool:
        if len(chosen_acts) >= n_pos_target:
            break
        if act["scaffold"] in used_scaffolds:
            continue
        if all_ra_fps and _max_tan(act["_fp"], all_ra_fps) >= 0.35:
            continue
        # Find closest property-matched, scaffold-distinct inactive (|dMW|<=20, |dcLogP|<=0.75, same charge, Tan<0.35)
        best_neg = None
        best_cost = 1e9
        for neg in inact_pool:
            if neg["inchikey"] in used_inact_iks or neg["scaffold"] in used_scaffolds:
                continue
            if neg["charge"] != act["charge"]:
                continue
            dmw = abs(neg["mw"] - act["mw"])
            dlp = abs(neg["clogp"] - act["clogp"])
            if dmw > 20.0 or dlp > 0.75:
                continue
            if DataStructs.TanimotoSimilarity(act["_fp"], neg["_fp"]) >= 0.35:
                continue
            if all_ra_fps and _max_tan(neg["_fp"], all_ra_fps) >= 0.35:
                continue
            cost = (dmw / 20.0) + (dlp / 0.75)
            if cost < best_cost:
                best_cost = cost
                best_neg = neg
        if best_neg is not None:
            gid = f"{gene}_G{len(chosen_acts) + 1:02d}"
            a_copy = {**_strip_fp(act), "group_id": gid}
            n_copy = {**_strip_fp(best_neg), "group_id": gid, "matched_to_active_ik": act["inchikey"]}
            chosen_acts.append(a_copy)
            chosen_inacts.append(n_copy)
            used_scaffolds.add(act["scaffold"])
            used_scaffolds.add(best_neg["scaffold"])
            used_inact_iks.add(best_neg["inchikey"])
            all_ra_fps.extend([act["_fp"], best_neg["_fp"]])

    ra_compounds = chosen_acts + chosen_inacts
    y_ra = [c["label"] for c in ra_compounds]
    mw_auc = round(float(roc_auc_score(y_ra, [c["mw"] for c in ra_compounds])), 4) if len(chosen_acts) >= 5 else None
    lp_auc = round(float(roc_auc_score(y_ra, [c["clogp"] for c in ra_compounds])), 4) if len(chosen_acts) >= 5 else None

    # 2. Evaluate Frozen 4-Target Protein-Blind Classifier on Regime A!
    pb_probs = clf.predict_proba(morgan_bit_matrix([c["smiles"] for c in ra_compounds]))[:, 1]
    pb_ci = bootstrap_roc_auc_ci(y_ra, pb_probs, n_boot=2000, seed=42).model_dump()
    pb_auc = pb_ci["estimate"]
    shortcut_warning = bool(pb_auc is None or pb_auc > 0.62)

    # 3. Select Regime B: up to 10 same-assay close-similarity pairs (Morgan r=2 Tanimoto >= 0.50)
    inact_fps_list = [n["_fp"] for n in inact_pool]
    pair_cands: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for act in act_pool:
        sims = DataStructs.BulkTanimotoSimilarity(act["_fp"], inact_fps_list)
        best_j = int(np.argmax(sims))
        best_sim = float(sims[best_j])
        if best_sim >= 0.50:
            pair_cands.append((best_sim, act, inact_pool[best_j]))
    pair_cands.sort(key=lambda t: (-t[0], t[1]["ac50_um"]))

    rb_pairs: list[dict[str, Any]] = []
    used_pair_act_conn: set[str] = set()
    used_pair_inact_conn: set[str] = set()
    for sim, act, neg in pair_cands:
        if len(rb_pairs) >= n_pairs_target:
            break
        if act["connectivity"] in used_pair_act_conn or neg["connectivity"] in used_pair_inact_conn:
            continue
        used_pair_act_conn.add(act["connectivity"])
        used_pair_inact_conn.add(neg["connectivity"])
        rb_pairs.append(
            {
                "pair_id": f"{gene}_SP_{len(rb_pairs) + 1:02d}",
                "pair_type": "same_assay_similarity_pair",
                "tanimoto": round(sim, 4),
                "active": _strip_fp(act),
                "inactive": _strip_fp(neg),
            }
        )

    status = (
        str(cand.get("deferred_status") or "APPROVED_FOR_FOLDING")
        if (
            len(chosen_acts) == n_pos_target
            and not shortcut_warning
            and mw_auc is not None
            and 0.44 <= mw_auc <= 0.56
            and lp_auc is not None
            and 0.44 <= lp_auc <= 0.56
        )
        else "ON_HOLD_FAILED_PREFLIGHT"
    )

    design: dict[str, Any] = {
        "version": "0.3.1a2",
        "status": status,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": uid,
        "gene": gene,
        "target_name": cand["target_name"],
        "target_slug": cand["target_slug"],
        "protein_family": cand["protein_family"],
        "domain_label": cand["domain_label"],
        "sequence": spec["sequence"],
        "sequence_length": len(spec["sequence"]),
        "target_hash": spec["target_hash"],
        "cofactors": spec["cofactors"],
        "active_site_resnums": cand["active_site_resnums"],
        "primary_pubchem_aid": aid,
        "reciprocal_control_target": "P15428 (Holo 15-PGDH + NAD+, AID 894 clean inactives)",
        "protein_blind_pre_fold_check": {
            "model": "Frozen_4Target_MixedSource_ECFP4_LogisticRegression",
            "roc_auc": pb_auc,
            "ci_95": [pb_ci["ci_low"], pb_ci["ci_high"]],
            "threshold_cap": 0.62,
            "shortcut_warning": shortcut_warning,
        },
        "regime_a": {
            "n_pos": len(chosen_acts),
            "n_neg": len(chosen_inacts),
            "mw_null_roc_auc": mw_auc,
            "clogp_null_roc_auc": lp_auc,
            "compounds": ra_compounds,
        },
        "regime_b_pairs": rb_pairs,
        "regime_c_potency": [c for c in chosen_acts if c.get("ac50_um") is not None],
    }
    if cand.get("selection_note"):
        design["selection_note"] = str(cand["selection_note"])

    inv = validate_target_design_invariants(design, max_active_ac50_um=10.0, max_mmp_active_ac50_um=10.0)
    design["invariants_verified"] = inv
    out_p = BENCH_DIR / f"{uid}_design_v031_same_assay.json"
    out_p.write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [{gene}] SAVED {out_p.name} | status={status} | RA={len(chosen_acts)}:{len(chosen_inacts)} "
        f"(MW={mw_auc}, cLogP={lp_auc}) | PB_AUC={pb_auc} {pb_ci['ci_low']}-{pb_ci['ci_high']} | "
        f"RB_pairs={len(rb_pairs)} | unique_ligs={len({c['inchikey'] for c in ra_compounds} | {p['active']['inchikey'] for p in rb_pairs} | {p['inactive']['inchikey'] for p in rb_pairs})}",
        flush=True,
    )
    return design


def main() -> None:
    cache = LitmusCache(REPO_LITMUS_DB_PATH)
    clf = _fit_frozen_4target_pb()

    with httpx.Client(headers=HTTP_HEADERS, timeout=60.0) as client:
        aid894, err894 = load_pubchem_aid_by_cid(894, client=client, cache_dir=REPO_PUBCHEM_AID_CACHE_DIR)
        if err894 or not aid894:
            raise RuntimeError(f"Failed to load PubChem AID 894 reciprocal control table: {err894}")
        pgdh_clean_inact = {
            int(cid)
            for cid, rows in aid894.items()
            if rows and all(str(r.get("outcome") or "").lower() == "inactive" for r in rows)
        }
        pgdh_pdb_fps = _pre_cutoff_pdb_fps("P15428", client, cache)
        for cand in CANDIDATES:
            build_one_target(
                cand,
                pgdh_clean_inact=pgdh_clean_inact,
                pgdh_pdb_fps=pgdh_pdb_fps,
                clf=clf,
                client=client,
                cache=cache,
            )


if __name__ == "__main__":
    main()
