"""M5 Generic Target Expansion Runner: 3-regime benchmark for any discovered non-SDR human target.

Given a verified target entry from `m5_discovered_targets.json`:
  1. Fetches clean primary-screen Inactive CIDs from PubChem PUG-REST (`cids_type=inactive` minus `active`).
  2. Fetches confirmed ChEMBL single-protein actives (`IC50/Ki/Kd <= 10 uM`) + resolves their PubChem CIDs.
  3. Locks Regime A (25:50 property-matched, scaffold-distinct, verifying MW & cLogP null AUC in [0.47, 0.55])
     and Regime B (15 experimental activity-cliff MMPs, Tanimoto >= 0.50) + Regime C (potency Spearman rho,
     and Holo vs Apo 10:10 ablation if target has a cofactor).
  4. Folds in checkpointed batches of 15 with automatic MSA caching and disk-headroom pruning (>= 25 GiB).
  5. Writes `data/benchmarks/litmus_benchmarks/{UNIPROT}.json` and updates `docs/discrimination_benchmark.md`
     and `viewer/litmus_explorer.html`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from litmus_bio.benchmark.dataset import (
    batch_fetch_pubchem_props,
    fetch_chembl_target_actives,
    select_regime_a_property_matched,
    select_regime_b_activity_cliffs,
    summarize_regime_a_results,
    summarize_regime_b_results,
    summarize_regime_c_results,
    validate_target_design_invariants,
)
from litmus_bio.benchmark.reporting import BENCH_DIR, generate_discrimination_report
from litmus_bio.benchmark.runner import (
    compute_target_hash,
    default_msa_path,
    enforce_preflight_guard,
    fold_or_reuse_complex,
    prune_transient_boltz_scratch,
)
from litmus_bio.benchmark.viewer import generate_litmus_explorer
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    MIN_FREE_DISK_GIB,
    PUBCHEM_AID_CACHE_DIR,
    PUBCHEM_BASE,
    free_disk_gib,
    http_get_json_resilient,
)

DISCOVERY_PATH = BENCH_DIR / "m5_discovered_targets.json"


def fetch_clean_aid_cids(aid: int) -> tuple[set[int], list[int]]:
    """Download and cache clean Inactive CIDs (minus Active) and Active CIDs for a PubChem qHTS AID."""
    PUBCHEM_AID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    inact_gz = PUBCHEM_AID_CACHE_DIR / f"aid_{aid}_clean_inactives.json.gz"
    act_gz = PUBCHEM_AID_CACHE_DIR / f"aid_{aid}_actives.json.gz"
    if inact_gz.exists() and act_gz.exists():
        with gzip.open(inact_gz, "rt", encoding="utf-8") as fh:
            inact_set = {int(x) for x in json.load(fh)}
        with gzip.open(act_gz, "rt", encoding="utf-8") as fh:
            act_list = [int(x) for x in json.load(fh)]
        return inact_set, act_list

    with httpx.Client(headers=HTTP_HEADERS, timeout=60.0) as client:
        r_inact = http_get_json_resilient(
            client, f"{PUBCHEM_BASE}/assay/aid/{aid}/cids/JSON?cids_type=inactive", retries=3, timeout=60.0
        )
        r_act = http_get_json_resilient(
            client, f"{PUBCHEM_BASE}/assay/aid/{aid}/cids/JSON?cids_type=active", retries=3, timeout=60.0
        )

    if not (r_inact.ok and r_inact.data and r_act.ok and r_act.data):
        raise RuntimeError(
            f"PubChem AID {aid} CID fetch incomplete (inact={r_inact.error}, act={r_act.error}); refusing to write partial cache."
        )

    inact_list: list[int] = []
    for block in (r_inact.data.get("InformationList") or {}).get("Information") or []:
        inact_list.extend(int(c) for c in block.get("CID") or [])
    act_set: set[int] = set()
    for block in (r_act.data.get("InformationList") or {}).get("Information") or []:
        act_set.update(int(c) for c in block.get("CID") or [])

    clean = sorted(set(inact_list) - act_set)
    act_sorted = sorted(act_set)
    with gzip.open(inact_gz, "wt", encoding="utf-8") as fh:
        json.dump(clean, fh)
    with gzip.open(act_gz, "wt", encoding="utf-8") as fh:
        json.dump(act_sorted, fh)
    return set(clean), act_sorted


def attach_pubchem_cids_to_actives(
    actives: list[dict[str, Any]],
    *,
    cache: LitmusCache,
    max_lookup: int = 80,
) -> None:
    """Resolve PubChem CID by InChIKey for top ChEMBL actives so Regime B MMP mining can query fastsimilarity_2d."""
    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        for a in actives[:max_lookup]:
            if a.get("cid") is not None:
                continue
            ik = a["inchikey"]
            cached = cache.get_json("ik_to_cid_v1", ik)
            if cached is not None:
                a["cid"] = cached.get("cid")
                continue
            r = http_get_json_resilient(
                client, f"{PUBCHEM_BASE}/compound/inchikey/{ik}/cids/JSON", retries=2
            )
            cid: int | None = None
            if r.ok and r.data:
                cids = (r.data.get("IdentifierList") or {}).get("CID") or []
                if cids:
                    cid = int(cids[0])
            cache.set_json("ik_to_cid_v1", ik, {"cid": cid})
            a["cid"] = cid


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


def run_target(uniprot_id: str, *, design_only: bool = False, rebuild_design: bool = False) -> Path:
    targets = json.loads(DISCOVERY_PATH.read_text(encoding="utf-8"))
    spec = next((t for t in targets if t["uniprot_id"].upper() == uniprot_id.upper()), None)
    if spec is None:
        raise ValueError(f"UniProt {uniprot_id} not found in {DISCOVERY_PATH}")

    uid = spec["uniprot_id"].upper()
    gene = spec["gene"]
    seq = spec["sequence"]
    slug = spec["target_slug"]
    cofactors = spec.get("cofactors") or []
    ligand_chain = chr(ord("B") + len(cofactors))
    active_site_resnums = {int(x) - int(spec["crop_start"]) + 1 for x in spec.get("active_site_resnums", [])}
    aid = int(spec["primary_qhts_aid"]["aid"])

    target_hash = compute_target_hash(target_slug=slug, sequence=seq, cofactors=cofactors)
    apo_hash = compute_target_hash(target_slug=f"{slug}-apo", sequence=seq, cofactors=[])
    msa_path = default_msa_path(slug, target_hash)

    cache = LitmusCache()
    design_path = BENCH_DIR / f"{uid}_design.json"
    out_path = BENCH_DIR / f"{uid}.json"

    if design_path.exists() and not rebuild_design:
        design = json.loads(design_path.read_text(encoding="utf-8"))
    else:
        print(f"[M5:{gene}] Fetching clean Inactive + Active CIDs for PubChem AID {aid}...")
        clean_inact_cids, qhts_act_cids = fetch_clean_aid_cids(aid)
        print(f"[M5:{gene}] Clean AID {aid}: inactives={len(clean_inact_cids)}, qhts_actives={len(qhts_act_cids)}")

        chembl_acts_raw = fetch_chembl_target_actives(uid, cache=cache, max_ic50_um=10.0, max_records=800)
        print(f"[M5:{gene}] ChEMBL confirmed actives (<=10 uM): {len(chembl_acts_raw)}")
        attach_pubchem_cids_to_actives(chembl_acts_raw, cache=cache, max_lookup=350)

        # STRICT DECONFLICTION: Remove any CONFLICTING_EXPERIMENTAL_EVIDENCE compound
        # (ChEMBL Active <= 10 uM that is ALSO marked Inactive in the primary qHTS AID!) from BOTH pools!
        conflicting_cids: set[int] = set()
        conflicting_conns: set[str] = set()
        chembl_acts: list[dict[str, Any]] = []
        for a in chembl_acts_raw:
            cid_val = a.get("cid")
            if cid_val is not None and int(cid_val) in clean_inact_cids:
                conflicting_cids.add(int(cid_val))
                conflicting_conns.add(str(a["inchikey"]).split("-")[0])
                continue
            chembl_acts.append(a)
        if conflicting_cids:
            print(
                f"[M5:{gene}] Excluded {len(conflicting_cids)} CONFLICTING_EXPERIMENTAL_EVIDENCE "
                f"compound(s) present as Active in ChEMBL & Inactive in AID {aid}."
            )

        clean_inact_deconflicted = clean_inact_cids - conflicting_cids
        rng = random.Random(int(aid) % 10000)
        sampled_inact = rng.sample(sorted(clean_inact_deconflicted), k=min(2500, len(clean_inact_deconflicted)))
        inact_props = batch_fetch_pubchem_props(sampled_inact, cache=cache)
        all_act_conns = {str(a["inchikey"]).split("-")[0] for a in chembl_acts_raw} | conflicting_conns
        inactive_pool = [
            {**p, "label_name": p["title"], "ac50_um": None, "source": f"AID_{aid}_Inactive"}
            for p in inact_props.values()
            if p["inchikey"].split("-")[0] not in all_act_conns
        ]

        regime_a = select_regime_a_property_matched(
            chembl_acts,
            inactive_pool,
            n_actives=25,
            inactives_per_active=2,
            max_tanimoto=0.35,
            mw_tol=20.0,
            clogp_tol=0.75,
            null_auc_bounds=(0.47, 0.55),
        )
        print(
            f"[M5:{gene}] Regime A LOCKED: {regime_a['n_actives']}:{regime_a['n_inactives']} | "
            f"MW AUC={regime_a['property_null_checks']['mw']['estimate']} | "
            f"cLogP AUC={regime_a['property_null_checks']['clogp']['estimate']}"
        )

        # Regime B MMPs: STRICTLY require verified numeric potency (<= 10 uM) and zero conflict!
        regime_b_pairs = select_regime_b_activity_cliffs(
            chembl_acts,
            clean_inact_deconflicted,
            cache=cache,
            n_pairs=15,
            min_tanimoto=0.50,
            max_active_ac50_um=10.0,
        )
        print(f"[M5:{gene}] Regime B LOCKED: {len(regime_b_pairs)} verified numeric-potency MMP pairs")

        ra_acts = [c for c in regime_a["compounds"] if c["label"] == 1]
        rc_paired: list[dict[str, Any]] = []
        if cofactors:
            sub_acts = ra_acts[:10]
            inact_by_act: dict[str, dict[str, Any]] = {}
            for d in regime_a["compounds"]:
                if d["label"] == 0 and d["matched_to_active_ik"] not in inact_by_act:
                    inact_by_act[d["matched_to_active_ik"]] = d
            rc_paired = sub_acts + [inact_by_act[a["inchikey"]] for a in sub_acts if a["inchikey"] in inact_by_act]

        design = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "uniprot_id": uid,
            "gene": gene,
            "target_name": spec["target_name"],
            "conflicting_cids_excluded": sorted(conflicting_cids),
            "regime_a": regime_a,
            "regime_b_pairs": regime_b_pairs,
            "regime_c_holo_apo": rc_paired,
            "regime_c_potency": [c for c in ra_acts if c.get("ac50_um") is not None],
        }
        invariants = validate_target_design_invariants(
            design,
            clean_inactive_cids=clean_inact_cids,
            max_active_ac50_um=10.0,
            max_mmp_active_ac50_um=10.0,
        )
        design["invariants_verified"] = invariants
        design_path.write_text(json.dumps(design, indent=2), encoding="utf-8")

    # Collect unique folds
    holo_tasks: dict[str, dict[str, Any]] = {}
    for c in design["regime_a"]["compounds"]:
        holo_tasks[c["inchikey"]] = c
    for p in design["regime_b_pairs"]:
        holo_tasks[p["active"]["inchikey"]] = p["active"]
        holo_tasks[p["inactive"]["inchikey"]] = p["inactive"]
    apo_tasks: dict[str, dict[str, Any]] = {c["inchikey"]: c for c in design.get("regime_c_holo_apo", [])}

    print(
        f"[M5:{gene}] Fold plan: Primary={len(holo_tasks)}, Apo-ablation={len(apo_tasks)}, "
        f"Free disk={free_disk_gib():.1f} GiB"
    )
    if design_only:
        return design_path

    # Hard central preflight lock: blocks ON_HOLD designs, invariant errors, and protein-blind shortcuts!
    enforce_preflight_guard(design, expected_uniprot_id=uid)

    t0 = time.perf_counter()
    holo_res: dict[str, dict[str, Any]] = {}
    apo_res: dict[str, dict[str, Any]] = {}
    fresh_times: list[float] = []
    n_reused = 0
    n_fresh = 0

    for idx, (ik, comp) in enumerate(holo_tasks.items(), start=1):
        if idx % 15 == 1:
            prune_transient_boltz_scratch(MIN_FREE_DISK_GIB)
        fold = fold_or_reuse_complex(
            target_slug=slug,
            target_hash=target_hash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=cofactors,
            ligand_chain_id=ligand_chain,
            msa_path=msa_path,
            active_site_resnums=active_site_resnums,
            preset="full",
            cache=cache,
            design_gate=design,
        )
        holo_res[ik] = fold
        was_cached = fold.get("execution_status") != "executed_fresh"
        if was_cached:
            n_reused += 1
        else:
            n_fresh += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))
        tag = "CACHE" if was_cached else f"{fold.get('wall_clock_sec')}s"
        if not was_cached or idx % 15 == 0 or idx == len(holo_tasks):
            print(
                f"[M5:{gene} {idx}/{len(holo_tasks)}] {comp.get('label_name', ik[:14])[:26]:26s} "
                f"prob={fold.get('affinity_probability')} val={fold.get('affinity_pred_value')} ({tag})",
                flush=True,
            )

    for idx, (ik, comp) in enumerate(apo_tasks.items(), start=1):
        fold = fold_or_reuse_complex(
            target_slug=f"{slug}-apo",
            target_hash=apo_hash,
            sequence=seq,
            inchikey=ik,
            canonical_smiles=comp["smiles"],
            cofactors=[],
            ligand_chain_id="B",
            msa_path=msa_path,
            active_site_resnums=active_site_resnums,
            preset="full",
            cache=cache,
            design_gate=design,
        )
        apo_res[ik] = fold
        if fold.get("execution_status") == "executed_fresh":
            n_fresh += 1
        else:
            n_reused += 1
            if fold.get("wall_clock_sec"):
                fresh_times.append(float(fold["wall_clock_sec"]))

    ra_rows = [_enrich_row(c, holo_res[c["inchikey"]]) for c in design["regime_a"]["compounds"]]
    ra_summary = summarize_regime_a_results(ra_rows, uid)

    rb_pairs = [
        {
            "pair_id": p["pair_id"],
            "tanimoto": p["tanimoto"],
            "active": _enrich_row(p["active"], holo_res[p["active"]["inchikey"]]),
            "inactive": _enrich_row(p["inactive"], holo_res[p["inactive"]["inchikey"]]),
        }
        for p in design["regime_b_pairs"]
    ]
    rb_summary = summarize_regime_b_results(rb_pairs)

    rc_paired = []
    for c in design.get("regime_c_holo_apo", []):
        hf = holo_res[c["inchikey"]]
        af = apo_res[c["inchikey"]]
        if hf.get("affinity_probability") is not None and af.get("affinity_probability") is not None:
            rc_paired.append(
                {
                    "inchikey": c["inchikey"],
                    "label_name": c.get("label_name"),
                    "label": c["label"],
                    "holo_prob": hf["affinity_probability"],
                    "apo_prob": af["affinity_probability"],
                }
            )
    rc_potency = [_enrich_row(c, holo_res[c["inchikey"]]) for c in design.get("regime_c_potency", [])]
    rc_summary = summarize_regime_c_results(rc_paired, rc_potency)

    out_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "uniprot_id": uid,
        "target_name": spec["target_name"],
        "target_slug": slug,
        "protein_family": spec["protein_family"],
        "domain_label": f"Residues {spec['crop_start']}-{spec['crop_end']} ({len(seq)} AA)",
        "sequence_length": len(seq),
        "cofactor_state": spec["cofactor_state"],
        "cofactors": cofactors,
        "ligand_chain_id": ligand_chain,
        "preset": "full",
        "data_provenance": f"ChEMBL {spec['chembl_target_id']} actives (<=10 uM) vs PubChem AID {aid} clean inactives",
        "n_reused_from_cache": n_reused,
        "n_fresh_mps_folds": n_fresh,
        "median_wall_sec": round(float(np.median(fresh_times)), 1) if fresh_times else None,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "regime_a": ra_summary,
        "regime_b": rb_summary,
        "regime_c": rc_summary,
    }
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    generate_discrimination_report()
    generate_litmus_explorer()
    print(f"[M5:{gene} DONE] Saved {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uniprot", required=True)
    parser.add_argument("--design-only", action="store_true")
    parser.add_argument("--rebuild-design", action="store_true")
    args = parser.parse_args()
    run_target(args.uniprot, design_only=args.design_only, rebuild_design=args.rebuild_design)


if __name__ == "__main__":
    main()
