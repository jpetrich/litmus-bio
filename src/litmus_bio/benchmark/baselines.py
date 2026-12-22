"""Cheminformatics baselines, property null checks, and PDB training-overlap stratification.

Implements:
1. Murcko-scaffold-split 5-fold CV ECFP4 (Morgan r=2, 2048-bit) baselines:
   - LogisticRegression (L2, class_weight='balanced')
   - 1-NN and 5-NN Tanimoto similarity to train actives
   Zero Bemis-Murcko scaffold overlap between train and validation folds.
2. Univariate physicochemical property null-model ROC-AUC checks (MW, cLogP, TPSA, HBD, HBA, RotBonds).
3. RCSB PDB pre-cutoff co-crystal ligand similarity stratification (Morgan r=2 Tanimoto to any
   non-cofactor PDB ligand released prior to Boltz-2's training cutoff `2023-06-01`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression

from litmus_bio.audit.provenance import fetch_pdb_cocrystals_for_uniprot
from litmus_bio.benchmark.stats import (
    MetricCI,
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.config import (
    BOLTZ2_PDB_CUTOFF_DATE,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SEC,
    resolve_benchmarks_dir,
)

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# Ubiquitous buffers, ions, cryoprotectants, and cofactors excluded from PDB ligand similarity leakage checks
_PDB_NON_DRUG_LIGANDS = {
    "HOH", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "DMS", "DMSO", "ACT", "ACE", "ACY",
    "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "CU", "NI", "CO", "BR", "IOD", "FMT", "CIT",
    "TRS", "MES", "EPE", "MPD", "BME", "DTT", "NAD", "NAH", "NDP", "NAP", "FAD", "FMN", "ADP",
    "ATP", "AMP", "GTP", "GDP", "GMP", "SAM", "SAH", "COA", "ACO", "HEM", "HEC", "PLP", "TPP",
    "UNX", "UNL", "NO3", "SCN", "IMD", "URE", "BCT", "CO3", "TLA", "TAR", "MAL", "SUC", "GLC",
    "GAL", "MAN", "NAG", "BMA", "FUC", "SIA", "NHE", "HEP", "POP", "PE4", "1PE", "P6G",
}


def compute_physchem_descriptors(smiles: str) -> dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"mw": float("nan"), "clogp": float("nan"), "tpsa": float("nan"), "hbd": float("nan"), "hba": float("nan"), "rotb": float("nan")}
    return {
        "mw": round(float(Descriptors.MolWt(mol)), 2),
        "clogp": round(float(Descriptors.MolLogP(mol)), 3),
        "tpsa": round(float(Descriptors.TPSA(mol)), 2),
        "hbd": float(Descriptors.NumHDonors(mol)),
        "hba": float(Descriptors.NumHAcceptors(mol)),
        "rotb": float(Descriptors.NumRotatableBonds(mol)),
    }


def murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except (ValueError, RuntimeError):
        return smiles


def morgan_fp(smiles: str) -> Any | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _MORGAN_GEN.GetFingerprint(mol)


def morgan_bit_matrix(smiles_list: Sequence[str]) -> np.ndarray:
    arr = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            arr[i] = _MORGAN_GEN.GetFingerprintAsNumPy(mol)
    return arr


def assign_murcko_scaffold_folds(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_folds: int = 5,
) -> list[int]:
    """Deterministic greedy stratified Bemis-Murcko scaffold k-fold assignment (ZERO scaffold leakage).

    Every molecule sharing a Bemis-Murcko scaffold is placed into the exact same fold,
    balancing active and inactive counts across folds.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        groups[murcko_scaffold_smiles(smi)].append(idx)

    # Sort scaffold groups deterministically: actives-bearing groups first, then largest groups first
    ordered_groups = sorted(
        groups.items(),
        key=lambda kv: (
            -sum(int(y_true[i]) for i in kv[1]),
            -len(kv[1]),
            kv[0],
        ),
    )

    fold_pos = [0] * n_folds
    fold_tot = [0] * n_folds
    fold_of = [-1] * len(smiles_list)

    for _scaf, indices in ordered_groups:
        g_pos = sum(int(y_true[i]) for i in indices)
        if g_pos > 0:
            best_f = min(range(n_folds), key=lambda f: (fold_pos[f], fold_tot[f], f))
        else:
            best_f = min(range(n_folds), key=lambda f: (fold_tot[f], fold_pos[f], f))
        for idx in indices:
            fold_of[idx] = best_f
        fold_pos[best_f] += g_pos
        fold_tot[best_f] += len(indices)

    return fold_of


def verify_zero_scaffold_leakage(smiles_list: Sequence[str], fold_ids: Sequence[int]) -> bool:
    """Assert no Bemis-Murcko scaffold appears in more than one CV fold."""
    seen: dict[str, int] = {}
    for smi, f in zip(smiles_list, fold_ids, strict=True):
        scaf = murcko_scaffold_smiles(smi)
        if scaf in seen and seen[scaf] != f:
            return False
        seen[scaf] = f
    return True


def evaluate_scaffold_split_ecfp4_baselines(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_folds: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strict Murcko-scaffold-split 5-fold CV for ECFP4 LogisticRegression and 1-NN/5-NN Tanimoto."""
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    fold_ids = assign_murcko_scaffold_folds(smiles_list, y_true, n_folds=n_folds)
    assert verify_zero_scaffold_leakage(smiles_list, fold_ids), "Scaffold leakage detected in CV split!"

    x_bits = morgan_bit_matrix(smiles_list)
    fps = [morgan_fp(s) for s in smiles_list]

    oof_logreg = np.full(n, np.nan, dtype=float)
    oof_1nn = np.full(n, np.nan, dtype=float)
    oof_5nn = np.full(n, np.nan, dtype=float)

    for fold in range(n_folds):
        val_idx = [i for i, f in enumerate(fold_ids) if f == fold]
        trn_idx = [i for i, f in enumerate(fold_ids) if f != fold]
        if not val_idx or not trn_idx:
            continue
        y_trn = y[trn_idx]
        if len(set(y_trn.tolist())) < 2:
            continue

        # 1. ECFP4 L2 Logistic Regression
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(x_bits[trn_idx], y_trn)
        oof_logreg[val_idx] = clf.predict_proba(x_bits[val_idx])[:, 1]

        # 2. Tanimoto kNN to training actives
        trn_act_fps = [fps[i] for i in trn_idx if y[i] == 1 and fps[i] is not None]
        for vi in val_idx:
            fp_v = fps[vi]
            if fp_v is None or not trn_act_fps:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fp_v, trn_act_fps)
            sims_sorted = sorted(sims, reverse=True)
            oof_1nn[vi] = sims_sorted[0]
            oof_5nn[vi] = float(np.mean(sims_sorted[: min(5, len(sims_sorted))]))

    def _summarize(scores: np.ndarray) -> dict[str, Any]:
        return {
            "roc_auc": bootstrap_roc_auc_ci(y, scores, n_boot=n_boot, seed=seed).model_dump(),
            "pr_auc": bootstrap_pr_auc_ci(y, scores, n_boot=n_boot, seed=seed).model_dump(),
            "ef10": bootstrap_ef_ci(y, scores, frac=0.10, n_boot=n_boot, seed=seed).model_dump(),
            "oof_scores": [round(float(v), 4) if np.isfinite(v) else None for v in scores],
        }

    return {
        "n_folds": n_folds,
        "zero_scaffold_leakage_verified": True,
        "unique_scaffolds": len({murcko_scaffold_smiles(s) for s in smiles_list}),
        "ecfp4_logreg": _summarize(oof_logreg),
        "ecfp4_1nn_tanimoto": _summarize(oof_1nn),
        "ecfp4_5nn_tanimoto": _summarize(oof_5nn),
    }


def evaluate_property_null_checks(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute univariate ROC-AUC + 95% CI for MW, cLogP, TPSA, HBD, HBA, RotBonds."""
    descs = [compute_physchem_descriptors(s) for s in smiles_list]
    out: dict[str, dict[str, Any]] = {}
    for prop in ("mw", "clogp", "tpsa", "hbd", "hba", "rotb"):
        vals = [d[prop] for d in descs]
        ci = bootstrap_roc_auc_ci(y_true, vals, n_boot=n_boot, seed=seed)
        out[prop] = ci.model_dump()
    return out


def fetch_pre_cutoff_pdb_ligands(
    uniprot_id: str,
    *,
    cutoff_date: str = BOLTZ2_PDB_CUTOFF_DATE,
    cache: LitmusCache | None = None,
) -> dict[str, Any]:
    """Fetch non-cofactor PDB co-crystal ligands released before Boltz-2's training cutoff."""
    cache = cache or LitmusCache()
    cache_key = f"pdb_pre_cutoff_v3:{uniprot_id.upper()}:{cutoff_date}"
    cached = cache.get_json("benchmark_pdb_v3", cache_key)
    if cached is not None:
        return cached

    with httpx.Client(headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SEC) as client:
        lig_rows, n_entries, failed = fetch_pdb_cocrystals_for_uniprot(
            uniprot_id.upper(), client=client, cache=cache
        )

    pre_cutoff_ligands: list[dict[str, Any]] = []
    post_cutoff_ligands: list[dict[str, Any]] = []
    seen_key: set[tuple[str, str]] = set()

    for row in lig_rows:
        comp_id = str(row.get("ccd_id") or "").upper()
        smi = row.get("smiles")
        rel_date = str(row.get("release_date") or "")[:10]
        pdb_id = str(row.get("pdb_id") or "").upper()
        if not comp_id or comp_id in _PDB_NON_DRUG_LIGANDS or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumHeavyAtoms() < 8:
            continue
        key = (pdb_id, comp_id)
        if key in seen_key:
            continue
        seen_key.add(key)
        item = {
            "pdb_id": pdb_id,
            "comp_id": comp_id,
            "smiles": Chem.MolToSmiles(mol, canonical=True),
            "release_date": rel_date,
        }
        if rel_date and rel_date < cutoff_date:
            pre_cutoff_ligands.append(item)
        else:
            post_cutoff_ligands.append(item)

    payload = {
        "uniprot_id": uniprot_id.upper(),
        "cutoff_date": cutoff_date,
        "total_pdb_entries": n_entries,
        "pre_cutoff_ligands": pre_cutoff_ligands,
        "post_cutoff_ligands": post_cutoff_ligands,
        "errors": [f.model_dump() for f in failed],
    }
    if not failed:
        cache.set_json("benchmark_pdb_v3", cache_key, payload)
    return payload


_COVALENT_WARHEAD_SMARTS: dict[str, str] = {
    "chloro_or_bromo_acetamide": "[Cl,Br][CH2]C(=O)[NX3,OX2]",
    "alpha_halo_ketone": "[Cl,Br,I][CH2]C(=O)[#6]",
    "acrylamide_or_methacrylamide": "[NX3]C(=O)C=C",
    "vinyl_sulfone_or_sulfonamide": "S(=O)(=O)C=C",
    "sulfolane_sulfopin_like_chloroacetamide": "[Cl,Br][CH2]S(=O)(=O)",
    "propiolamide_alkynyl": "C#CC(=O)[NX3]",
    "cyanoacrylamide": "N#CC(=C)C(=O)[NX3]",
    "epoxide_or_aziridine": "C1[O,N]C1",
    "maleimide_or_quinone": "O=C1C=CC(=O)N1",
    "michael_enone": "[#6]=C-C(=O)[#6]",
}
_COMPILED_WARHEADS = {k: Chem.MolFromSmarts(v) for k, v in _COVALENT_WARHEAD_SMARTS.items()}


def detect_covalent_electrophile(smiles: str) -> tuple[bool, list[str]]:
    """Detect reactive covalent electrophile motifs (e.g., PIN1 Cys113 chloroacetamides, acrylamides, enones)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, []
    matched = [name for name, pat in _COMPILED_WARHEADS.items() if pat is not None and mol.HasSubstructMatch(pat)]
    return (len(matched) > 0), matched


def infer_source_family(source: str | None) -> str:
    """Classify a compound row's experimental library origin (`qhts_deck` vs `medchem_lit`)."""
    s = str(source or "").lower()
    if any(tok in s for tok in ("aid", "pubchem", "qhts", "ncgc", "mlpcn")):
        return "qhts_deck"
    if "chembl" in s or "lit" in s or "paper" in s:
        return "medchem_lit"
    return "unknown"


def evaluate_protein_blind_shortcut(
    panels_by_target: dict[str, list[dict[str, Any]]],
    *,
    shortcut_auc_threshold: float = 0.65,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Mandatory pre-fold Leave-One-Target-Out (LOTO) protein-blind ECFP4 shortcut diagnostic.

    Trains an L2 ECFP4 (2048-bit, r=2) LogisticRegression classifier strictly on ALL OTHER targets
    (removing any training molecule sharing an InChIKey connectivity block OR Bemis-Murcko scaffold
    with the held-out target) and predicts labels on the held-out target with ZERO protein information.

    If a ligand-only cross-target classifier achieves ROC-AUC > 0.65 (e.g., 0.785 when mixing ChEMBL
    med-chem positives against PubChem qHTS commercial-deck negatives), the panel has a severe
    library-origin shortcut and MUST be deconfounded before spending GPU hours.
    """
    target_ids = sorted(panels_by_target.keys())
    per_target: dict[str, Any] = {}
    aucs: list[float] = []

    # Precompute fingerprints, connectivity blocks, and Murcko scaffolds once per target
    prepared: dict[str, dict[str, Any]] = {}
    for tid in target_ids:
        rows = panels_by_target[tid]
        smiles = [str(r["smiles"]) for r in rows]
        y = np.asarray([int(r["label"]) for r in rows], dtype=int)
        conns = []
        for smi in smiles:
            mol = Chem.MolFromSmiles(smi)
            key = Chem.MolToInchiKey(mol) if mol is not None else ""
            if not key:
                raise ValueError(f"Cannot determine connectivity for target {tid}: {smi!r}")
            conns.append(key.split("-")[0])
        scafs = [murcko_scaffold_smiles(s) for s in smiles]
        src_fams = [str(r.get("source_family") or infer_source_family(r.get("source"))) for r in rows]
        x_bits = morgan_bit_matrix(smiles)
        prepared[tid] = {
            "smiles": smiles,
            "y": y,
            "conns": conns,
            "scafs": scafs,
            "src_fams": src_fams,
            "x": x_bits,
        }

    for held_out in target_ids:
        ho = prepared[held_out]
        ho_conns = {c for c in ho["conns"] if c}
        ho_scafs = set(ho["scafs"])

        trn_x_list: list[np.ndarray] = []
        trn_y_list: list[np.ndarray] = []
        n_removed_overlap = 0

        for other in target_ids:
            if other == held_out:
                continue
            od = prepared[other]
            keep_idx: list[int] = []
            for idx, (c, sc) in enumerate(zip(od["conns"], od["scafs"], strict=True)):
                if (c and c in ho_conns) or (sc in ho_scafs):
                    n_removed_overlap += 1
                    continue
                keep_idx.append(idx)
            if keep_idx:
                trn_x_list.append(od["x"][keep_idx])
                trn_y_list.append(od["y"][keep_idx])

        # Source-family contingency breakdown
        src_breakdown: dict[str, dict[str, int]] = {}
        for fam, lbl in zip(ho["src_fams"], ho["y"].tolist(), strict=True):
            b = src_breakdown.setdefault(fam, {"pos": 0, "neg": 0})
            if lbl == 1:
                b["pos"] += 1
            else:
                b["neg"] += 1

        y_trn = np.concatenate(trn_y_list) if trn_y_list else np.array([], dtype=int)
        if len(np.unique(y_trn)) < 2 or len(np.unique(ho["y"])) < 2:
            per_target[held_out] = {
                "n_pos": int(np.sum(ho["y"] == 1)),
                "n_neg": int(np.sum(ho["y"] == 0)),
                "train_molecules_used": 0,
                "train_molecules_removed_for_overlap": n_removed_overlap,
                "roc_auc": None,
                "shortcut_warning": False,
                "source_family_breakdown": src_breakdown,
                "note": "LOTO requires both classes in training and test after overlap removal.",
            }
            continue

        x_trn = np.vstack(trn_x_list)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(x_trn, y_trn)
        scores = clf.predict_proba(ho["x"])[:, 1]
        roc = bootstrap_roc_auc_ci(ho["y"], scores, n_boot=n_boot, seed=seed)
        est = float(roc.estimate) if roc.estimate is not None else float("nan")
        if np.isfinite(est):
            aucs.append(est)
        per_target[held_out] = {
            "n_pos": int(np.sum(ho["y"] == 1)),
            "n_neg": int(np.sum(ho["y"] == 0)),
            "train_molecules_used": len(y_trn),
            "train_molecules_removed_for_overlap": n_removed_overlap,
            "roc_auc": roc.model_dump(),
            "shortcut_warning": bool(np.isfinite(est) and est > shortcut_auc_threshold),
            "source_family_breakdown": src_breakdown,
        }

    mean_auc = round(float(np.mean(aucs)), 4) if aucs else None
    return {
        "method": "leave_one_target_out_ecfp4_logreg_zero_scaffold_overlap",
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "available": bool(aucs) and len(aucs) == len(target_ids),
        "mean_protein_blind_roc_auc": mean_auc,
        "any_shortcut_warning": any(v.get("shortcut_warning") for v in per_target.values()),
        "per_target": per_target,
    }


_FROZEN_REFERENCE_DESIGNS: tuple[str, ...] = (
    "P30305_design.json",
    "Q96KQ7_design.json",
    "P27695_design.json",
    "P00338_design.json",
)


def score_with_frozen_reference_shortcut_detector(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    shortcut_auc_threshold: float = 0.62,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score a single-target benchmark against the bundled frozen 4-target mixed-source reference classifier.

    Removes any reference training molecule sharing an InChIKey connectivity block or Bemis-Murcko scaffold
    with the query benchmark so the score purely reflects medchem-vs-qHTS library-origin separability.
    """
    bdir = resolve_benchmarks_dir()
    if bdir is None:
        return {
            "method": "frozen_4target_mixed_source_ecfp4_logreg",
            "available": False,
            "roc_auc": None,
            "shortcut_warning": False,
            "note": "Bundled reference benchmark designs not found.",
        }

    q_scafs = {murcko_scaffold_smiles(s) for s in smiles_list}
    q_conns: set[str] = set()
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            q_conns.add(Chem.MolToInchiKey(mol).split("-")[0])

    trn_smiles: list[str] = []
    trn_y: list[int] = []
    removed = 0
    for fn in _FROZEN_REFERENCE_DESIGNS:
        p = bdir / fn
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        for comp in (doc.get("regime_a") or {}).get("compounds") or []:
            csmi = str(comp.get("smiles") or "")
            cik = str(comp.get("inchikey") or "").split("-")[0]
            cscaf = murcko_scaffold_smiles(csmi)
            if (cik and cik in q_conns) or (cscaf in q_scafs):
                removed += 1
                continue
            trn_smiles.append(csmi)
            trn_y.append(int(comp["label"]))

    if len(set(trn_y)) < 2 or len({int(v) for v in y_true}) < 2:
        return {
            "method": "frozen_4target_mixed_source_ecfp4_logreg",
            "available": False,
            "roc_auc": None,
            "shortcut_warning": False,
            "note": "Insufficient class diversity to evaluate frozen reference detector.",
        }

    x_trn = morgan_bit_matrix(trn_smiles)
    y_trn = np.asarray(trn_y, dtype=int)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    clf.fit(x_trn, y_trn)

    x_q = morgan_bit_matrix(smiles_list)
    scores = clf.predict_proba(x_q)[:, 1]
    roc = bootstrap_roc_auc_ci(y_true, scores, n_boot=n_boot, seed=seed)
    est = float(roc.estimate) if roc.estimate is not None else float("nan")
    return {
        "method": "frozen_4target_mixed_source_ecfp4_logreg",
        "available": True,
        "train_molecules_used": len(trn_y),
        "train_molecules_removed_for_overlap": removed,
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "roc_auc": roc.model_dump(),
        "shortcut_warning": bool(np.isfinite(est) and est > shortcut_auc_threshold),
    }


def _safe_scaffold_cv(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    y_int = [int(v) for v in y_true]
    n_pos = sum(1 for v in y_int if v == 1)
    n_neg = sum(1 for v in y_int if v == 0)
    n_scafs = len({murcko_scaffold_smiles(s) for s in smiles_list})
    n_folds = min(5, n_scafs, n_pos, n_neg)
    if n_folds < 2:
        return {
            "n_folds": 0,
            "zero_scaffold_leakage_verified": True,
            "unique_scaffolds": n_scafs,
            "ecfp4_logreg": {"roc_auc": {"estimate": None, "ci_low": None, "ci_high": None}},
            "note": "Fewer than 2 positives, negatives, or unique scaffolds for scaffold-split CV.",
        }
    return evaluate_scaffold_split_ecfp4_baselines(
        smiles_list, y_int, n_folds=n_folds, n_boot=n_boot, seed=seed
    )


def check_benchmark_shortcuts(
    rows: Sequence[dict[str, Any]],
    *,
    shortcut_auc_threshold: float = 0.62,
    prop_null_tol: float = 0.05,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Standalone zero-GPU benchmark shortcut linter for active/inactive SMILES datasets.

    Runs:
    1. Univariate physicochemical property null checks (MW, cLogP, TPSA, HBD, HBA, RotB with 95% CIs).
    2. Within-dataset Murcko-scaffold-split 5-fold CV ECFP4 baselines (zero scaffold overlap).
    3. Protein-blind ECFP4 shortcut check:
       - Leave-One-Target-Out (LOTO) when >= 2 targets are supplied via `target`.
       - Frozen 4-target mixed-source library-origin reference detector when single-target.
    4. Independent per-sub-arm evaluation when `group` values are provided (catching Simpson's Paradox
       sub-arm shortcuts that cancel out in aggregate).
    """
    clean_rows = list(rows)
    required = [k for k in ("target", "group") if any(k in r for r in clean_rows)]
    for i, row in enumerate(clean_rows, 1):
        smi = str(row.get("smiles") or "").strip()
        if not smi or Chem.MolFromSmiles(smi) is None:
            raise ValueError(f"Missing or invalid SMILES in data row {i}.")
        for k in required:
            if not str(row.get(k) or "").strip():
                raise ValueError(f"Missing {k} in data row {i}.")
    smiles_all = [str(r["smiles"]).strip() for r in clean_rows]
    y_all = [int(r["label"]) for r in clean_rows]
    n_pos = sum(1 for v in y_all if v == 1)
    n_neg = sum(1 for v in y_all if v == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Benchmark requires both active (1) and inactive (0) rows (got pos={n_pos}, neg={n_neg}).")

    warnings: list[str] = []

    prop_nulls = evaluate_property_null_checks(smiles_all, y_all, n_boot=n_boot, seed=seed)
    mw_est = prop_nulls["mw"].get("estimate")
    lp_est = prop_nulls["clogp"].get("estimate")
    prop_warning = False
    if mw_est is not None and abs(float(mw_est) - 0.50) > prop_null_tol:
        prop_warning = True
        warnings.append(
            f"MW property imbalance: univariate ROC-AUC={mw_est:.3f} outside [0.50 +/- {prop_null_tol:.2f}]."
        )
    if lp_est is not None and abs(float(lp_est) - 0.50) > prop_null_tol:
        prop_warning = True
        warnings.append(
            f"cLogP property imbalance: univariate ROC-AUC={lp_est:.3f} outside [0.50 +/- {prop_null_tol:.2f}]."
        )

    scaffold_cv = _safe_scaffold_cv(smiles_all, y_all, n_boot=n_boot, seed=seed)

    targets = [str(r.get("target") or "").strip() for r in clean_rows]
    distinct_targets = sorted({t for t in targets if t})
    if len(distinct_targets) >= 2:
        mode = "multi_target_loto"
        panels: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r, t in zip(clean_rows, targets, strict=True):
            if t:
                panels[t].append(r)
        pb_res = evaluate_protein_blind_shortcut(
            dict(panels), shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
        )
        pb_warning = bool(pb_res.get("any_shortcut_warning"))
        if pb_warning:
            warnings.append(
                f"Multi-target LOTO protein-blind ECFP4 shortcut detected (mean ROC-AUC={pb_res.get('mean_protein_blind_roc_auc')}, cap={shortcut_auc_threshold:.2f})."
            )
    else:
        mode = "single_target_frozen_reference"
        pb_res = score_with_frozen_reference_shortcut_detector(
            smiles_all, y_all, shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
        )
        pb_warning = bool(pb_res.get("shortcut_warning"))
        if pb_warning:
            pb_est = (pb_res.get("roc_auc") or {}).get("estimate")
            warnings.append(
                f"Single-target frozen protein-blind library-origin shortcut detected (ROC-AUC={pb_est}, cap={shortcut_auc_threshold:.2f})."
            )

    evaluable = bool(pb_res.get("available"))
    if not evaluable:
        warnings.append("Protein-blind check unavailable for one or more targets. See protein_blind.")

    # Sub-arm / group breakdown (catches Simpson's Paradox shortcuts hiding inside an aggregate!)
    groups = [str(r.get("group") or "").strip() for r in clean_rows]
    distinct_groups = sorted({g for g in groups if g})
    sub_arms: dict[str, Any] = {}
    sub_arm_warning = False
    for grp in distinct_groups:
        g_rows = [r for r, g in zip(clean_rows, groups, strict=True) if g == grp]
        g_smis = [str(r["smiles"]).strip() for r in g_rows]
        g_y = [int(r["label"]) for r in g_rows]
        g_pos = sum(1 for v in g_y if v == 1)
        g_neg = sum(1 for v in g_y if v == 0)
        if g_pos == 0 or g_neg == 0:
            sub_arms[grp] = {
                "n": len(g_rows),
                "n_pos": g_pos,
                "n_neg": g_neg,
                "shortcut_warning": True,
                "note": "Single-class sub-arm (source/group perfectly separates labels!).",
            }
            sub_arm_warning = True
            warnings.append(f"Sub-arm '{grp}' contains only one class (pos={g_pos}, neg={g_neg}) — complete group confounding!")
            continue

        g_props = evaluate_property_null_checks(g_smis, g_y, n_boot=n_boot, seed=seed)
        g_mw = g_props["mw"].get("estimate")
        g_lp = g_props["clogp"].get("estimate")
        g_prop_warn = bool(
            (g_mw is not None and abs(float(g_mw) - 0.50) > prop_null_tol)
            or (g_lp is not None and abs(float(g_lp) - 0.50) > prop_null_tol)
        )
        g_scaf = _safe_scaffold_cv(g_smis, g_y, n_boot=n_boot, seed=seed)
        g_targets = sorted({str(r.get("target") or "").strip() for r in g_rows if str(r.get("target") or "").strip()})
        if len(g_targets) >= 2:
            g_panels: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in g_rows:
                gt = str(r.get("target") or "").strip()
                if gt:
                    g_panels[gt].append(r)
            g_pb = evaluate_protein_blind_shortcut(
                dict(g_panels), shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
            )
            g_pb_warn = bool(g_pb.get("any_shortcut_warning"))
        else:
            g_pb = score_with_frozen_reference_shortcut_detector(
                g_smis, g_y, shortcut_auc_threshold=shortcut_auc_threshold, n_boot=n_boot, seed=seed
            )
            g_pb_warn = bool(g_pb.get("shortcut_warning"))

        if not g_pb.get("available"):
            evaluable = False
            warnings.append(f"Sub-arm '{grp}' has an unavailable protein-blind check.")
        g_warn = g_prop_warn or g_pb_warn or not g_pb.get("available")
        if g_warn:
            sub_arm_warning = True
            warnings.append(
                f"Sub-arm '{grp}' shortcut warning (MW={g_mw}, cLogP={g_lp}, protein_blind_warning={g_pb_warn})."
            )
        sub_arms[grp] = {
            "n": len(g_rows),
            "n_pos": g_pos,
            "n_neg": g_neg,
            "property_null_checks": g_props,
            "property_null_warning": g_prop_warn,
            "scaffold_split_ecfp4_roc_auc": (g_scaf.get("ecfp4_logreg") or {}).get("roc_auc"),
            "protein_blind": g_pb,
            "shortcut_warning": g_warn,
        }

    return {
        "mode": mode,
        "n_compounds": len(clean_rows),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "targets": distinct_targets,
        "shortcut_auc_threshold": shortcut_auc_threshold,
        "prop_null_tol": prop_null_tol,
        "evaluable": evaluable,
        "shortcut_warning": bool(not evaluable or prop_warning or pb_warning or sub_arm_warning),
        "property_null_warning": prop_warning,
        "protein_blind_warning": pb_warning,
        "sub_arm_shortcut_warning": sub_arm_warning,
        "warnings": warnings,
        "property_null_checks": prop_nulls,
        "scaffold_split_ecfp4": {
            "n_folds": scaffold_cv.get("n_folds"),
            "unique_scaffolds": scaffold_cv.get("unique_scaffolds"),
            "zero_scaffold_leakage_verified": scaffold_cv.get("zero_scaffold_leakage_verified"),
            "ecfp4_logreg_roc_auc": (scaffold_cv.get("ecfp4_logreg") or {}).get("roc_auc"),
            "ecfp4_1nn_roc_auc": (scaffold_cv.get("ecfp4_1nn_tanimoto") or {}).get("roc_auc"),
        },
        "protein_blind": pb_res,
        "sub_arms": sub_arms,
    }


def stratify_by_pdb_similarity(
    smiles_list: Sequence[str],
    y_true: Sequence[int],
    model_scores: Sequence[float],
    uniprot_id: str,
    *,
    sim_threshold: float = 0.40,
    cutoff_date: str = BOLTZ2_PDB_CUTOFF_DATE,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute max Morgan r=2 Tanimoto to pre-cutoff PDB ligands and stratify ROC-AUC."""
    pdb_info = fetch_pre_cutoff_pdb_ligands(uniprot_id, cutoff_date=cutoff_date)
    ref_fps = [morgan_fp(x["smiles"]) for x in pdb_info["pre_cutoff_ligands"]]
    ref_fps = [fp for fp in ref_fps if fp is not None]

    max_sims: list[float] = []
    for smi in smiles_list:
        fp = morgan_fp(smi)
        if fp is None or not ref_fps:
            max_sims.append(0.0)
        else:
            max_sims.append(round(float(max(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))), 4))

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(model_scores, dtype=float)
    ms = np.asarray(max_sims, dtype=float)

    novel_mask = ms < sim_threshold
    sim_mask = ms >= sim_threshold

    def _subset_ci(mask: np.ndarray) -> MetricCI:
        return bootstrap_roc_auc_ci(y[mask], s[mask], n_boot=n_boot, seed=seed)

    return {
        "uniprot_id": uniprot_id.upper(),
        "cutoff_date": cutoff_date,
        "sim_threshold": sim_threshold,
        "n_pre_cutoff_pdb_ligands": len(pdb_info["pre_cutoff_ligands"]),
        "n_post_cutoff_pdb_ligands": len(pdb_info["post_cutoff_ligands"]),
        "max_pdb_tanimoto_per_compound": max_sims,
        "novel_scaffold_subset": {
            "count": int(np.sum(novel_mask)),
            "n_pos": int(np.sum(y[novel_mask] == 1)),
            "n_neg": int(np.sum(y[novel_mask] == 0)),
            "roc_auc": _subset_ci(novel_mask).model_dump(),
        },
        "pdb_similar_subset": {
            "count": int(np.sum(sim_mask)),
            "n_pos": int(np.sum(y[sim_mask] == 1)),
            "n_neg": int(np.sum(y[sim_mask] == 0)),
            "roc_auc": _subset_ci(sim_mask).model_dump(),
        },
    }
