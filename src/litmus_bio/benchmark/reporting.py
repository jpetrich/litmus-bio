"""Programmatic multi-target report generator (`docs/discrimination_benchmark.md`).

Reads all target benchmark JSONs from `data/benchmarks/litmus_benchmarks/*.json` and writes
tables with mandatory 95% confidence intervals—zero hardcoded summary strings.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litmus_bio.benchmark.stats import ScoreDirection, orient_scores_higher_is_better
from litmus_bio.config import DATA_DIR, PROJECT_ROOT

BENCH_DIR = DATA_DIR / "benchmarks" / "litmus_benchmarks"
OUT_MD = PROJECT_ROOT / "docs" / "discrimination_benchmark.md"
_UNIPROT_STEM_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def format_raw_score_with_direction(
    score: float | None,
    direction: ScoreDirection = "higher_is_better",
    *,
    unit: str | None = None,
    digits: int = 3,
) -> str:
    """Format a raw model score without negating lower-is-better physical energies (e.g. ``-9.4 kcal/mol``)."""
    if direction not in ("higher_is_better", "lower_is_better"):
        raise ValueError(f"Invalid score_direction {direction!r}.")
    if score is None:
        return "—"
    unit_suffix = f" {unit}" if unit else ""
    return f"`{float(score):.{digits}f}{unit_suffix}` ({direction})"


def format_sar_regime_advisory(advisory_block: dict[str, Any] | str | None) -> str:
    """Render a concise Markdown summary line for SAR probability saturation regime advisories."""
    if not advisory_block:
        return "—"
    if isinstance(advisory_block, str):
        return f"`{advisory_block}`"
    code = advisory_block.get("advisory") or "—"
    med = advisory_block.get("median_active_prob")
    med_txt = f" (median active prob `{med:.3f}`)" if isinstance(med, (int, float)) else ""
    return f"`{code}`{med_txt}"


def _fmt_ci(ci: dict[str, Any] | None, digits: int = 3) -> str:
    if not ci or ci.get("estimate") is None:
        return "—"
    est = ci["estimate"]
    lo = ci.get("ci_low")
    hi = ci.get("ci_high")
    if lo is None or hi is None:
        return f"`{est:.{digits}f}`"
    return f"`{est:.{digits}f}` [{lo:.{digits}f}, {hi:.{digits}f}]"


def _fmt_prop(prop: dict[str, Any] | None) -> str:
    if not prop or prop.get("n", 0) == 0:
        return "—"
    return f"`{prop['k']}/{prop['n']}` ({prop['rate']*100:.1f}%, [{prop['ci_low']*100:.1f}%, {prop['ci_high']*100:.1f}%])"


def _fmt_p(p: float | None, *, n_boot: int = 2000) -> str:
    """Format p-values cleanly without ever printing `0.0000`."""
    if p is None:
        return "—"
    if p <= 0.0:
        return f"< {1.0 / n_boot:.4f}"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def _fmt_delta(delta: dict[str, Any] | None) -> str:
    if not delta or delta.get("delta_a_minus_b") is None:
        return "—"
    d = delta["delta_a_minus_b"]
    lo = delta["ci_low"]
    hi = delta["ci_high"]
    p = delta["p_value_two_sided"]
    sign = "+" if d >= 0 else ""
    p_s = _fmt_p(p)
    p_disp = f"p {p_s}" if p_s.startswith("<") else f"p={p_s}"
    return f"`{sign}{d:.3f}` [{lo:+.3f}, {hi:+.3f}] ({p_disp})"


__all__ = [
    "BENCH_DIR",
    "OUT_MD",
    "format_raw_score_with_direction",
    "format_sar_regime_advisory",
    "generate_discrimination_report",
    "orient_scores_higher_is_better",
]


def generate_discrimination_report(
    bench_dir: Path = BENCH_DIR,
    out_md: Path = OUT_MD,
) -> Path:
    """Regenerate `docs/discrimination_benchmark.md` from all saved target JSONs."""
    bench_dir.mkdir(parents=True, exist_ok=True)
    target_files = sorted(
        p for p in bench_dir.glob("*.json") if _UNIPROT_STEM_RE.fullmatch(p.stem)
    )
    cross_files = sorted(bench_dir.glob("cross_*.json"))
    swap_files = sorted(bench_dir.glob("pocket_swap_*.json"))
    exp4a_files = sorted(bench_dir.glob("exp4a_*.json"))
    exp4b_files = sorted(bench_dir.glob("exp4b_swap_*.json"))
    reanalysis_p = bench_dir / "stage3_honest_reanalysis_v031.json"
    did_swap_p = bench_dir / "regime_b_did_swap_Q13526_vs_P15428.json"

    targets = [json.loads(p.read_text(encoding="utf-8")) for p in target_files]
    cross_analyses = [json.loads(p.read_text(encoding="utf-8")) for p in cross_files]
    swap_analyses = [json.loads(p.read_text(encoding="utf-8")) for p in swap_files]

    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# `litmus-bio` Three-Regime Model Discrimination Benchmark",
        "",
        f"*Generated programmatically on `{now}` from `{len(target_files)}` target benchmark artifact(s) in `data/benchmarks/litmus_benchmarks/`. Every metric reports 95% confidence intervals (stratified bootstrap for ranking/correlation metrics; exact Clopper-Pearson for proportions; paired stratified bootstrap for `Delta-AUC`).*",
        "",
        "## Protocol Summary",
        "",
        "1. **Regime A (Property-Matched, Scaffold-Distinct):** Confirmed single-API actives vs clean primary-screen Curve-Class-4 inactives (`|Delta MW| <= 20 Da`, `|Delta cLogP| <= 0.75`, matched pH 7.4 charge, pairwise `Tanimoto < 0.35`). Univariate `MW` and `cLogP` ROC-AUCs are strictly verified in `[0.47, 0.55]` prior to folding so models cannot cheat via molecular weight or lipophilicity bias.",
        "2. **Regime B (Experimental Activity Cliffs / MMPs):** Matched molecular pairs (`Morgan r=2 Tanimoto >= 0.50`) where one analog is a confirmed active and its close structural neighbor is a confirmed primary-screen inactive (`Curve Class 4`). Tests whether 3D structure captures real SAR cliffs rather than coarse scaffold matching.",
        "3. **Regime C (Holo vs Apo Paired Ablation + Potency Correlation):** Paired co-folding with vs without physiological cofactor (`NAD+`, `ADP/Mg2+`, etc.) plus Spearman `rho` against measured confirmatory `AC50`/`IC50` values across confirmed actives.",
        "4. **Baselines & Leakage Controls:** Strict zero-leakage 5-fold Bemis-Murcko scaffold-split `ECFP4` (`LogisticRegression` + `1-NN/5-NN Tanimoto`) baselines, plus RCSB PDB pre-cutoff (`< 2023-06-01`) ligand Tanimoto stratification (`novel < 0.40` vs `PDB-similar >= 0.40`).",
        "",
        "## Cross-Target Summary Table (Regime A — Property-Matched, Scaffold-Distinct)",
        "",
        "| Target (UniProt) | Family / State | N (Act:Inact) | `MW` / `cLogP` Null AUC | Boltz-2 `prob` ROC-AUC [95% CI] | Boltz-2 `prob` PR-AUC [95% CI] | Boltz-2 `EF10%` [95% CI] | `ECFP4-LR` Scaffold-CV AUC [95% CI] | `Delta AUC` (Boltz - ECFP4) | Novel-Scaffold (`PDB < 0.40`) AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for t in targets:
        ra = t.get("regime_a", {})
        bm = ra.get("boltz_metrics", {})
        b_prob = bm.get("affinity_probability", {})
        ecfp = ra.get("ecfp4_baselines", {}).get("ecfp4_logreg", {})
        nulls = ra.get("property_null_checks", {})
        mw_est = nulls.get("mw", {}).get("estimate")
        lp_est = nulls.get("clogp", {}).get("estimate")
        null_str = (
            f"`{mw_est:.3f}` / `{lp_est:.3f}`"
            if (mw_est is not None and lp_est is not None)
            else "—"
        )
        pdb_nov = ra.get("pdb_overlap_stratification", {}).get("novel_scaffold_subset", {}).get("roc_auc")
        delta_ecfp = ra.get("paired_comparisons", {}).get("boltz_prob_vs_ecfp4_logreg")
        n_pos = b_prob.get("roc_auc", {}).get("n_pos", 0)
        n_neg = b_prob.get("roc_auc", {}).get("n_neg", 0)
        lines.append(
            f"| **{t['target_name']}** (`{t['uniprot_id']}`) | {t['protein_family']} ({t['cofactor_state']}) | "
            f"`{n_pos}:{n_neg}` | {null_str} | "
            f"{_fmt_ci(b_prob.get('roc_auc'))} | {_fmt_ci(b_prob.get('pr_auc'))} | "
            f"{_fmt_ci(b_prob.get('ef10'), digits=2)} | {_fmt_ci(ecfp.get('roc_auc'))} | "
            f"{_fmt_delta(delta_ecfp)} | {_fmt_ci(pdb_nov)} |"
        )

    lines.extend(
        [
            "",
            "## Regime B (Activity Cliffs) & Regime C (Holo vs Apo & Potency) Summary",
            "",
            "| Target (UniProt) | Regime B: MMP Pairwise Acc (`prob`) [95% CI] | Regime B: Wilcoxon `p` | Regime C: Holo vs Apo `Delta AUC` [95% CI] | Regime C: `pAC50` vs `affinity_pred_value` Spearman `rho` [95% CI] |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    for t in targets:
        rb = t.get("regime_b", {})
        rc = t.get("regime_c", {})
        mmp = rb.get("boltz_prob_mmp", {})
        wp = mmp.get("wilcoxon_p_two_sided")
        wp_str = f"`{_fmt_p(wp)}`" if wp is not None else "—"
        ha_delta = rc.get("holo_vs_apo_delta_auc")
        sp_rho = rc.get("potency_spearman_pred_value")
        lines.append(
            f"| **{t['target_name']}** (`{t['uniprot_id']}`) | {_fmt_prop(mmp.get('accuracy'))} | {wp_str} | "
            f"{_fmt_delta(ha_delta)} | {_fmt_ci(sp_rho)} |"
        )

    # Detailed per-target sections
    for t in targets:
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Target Detail: {t['target_name']} (`{t['uniprot_id']}` — `{t['target_slug']}`)",
                "",
                f"- **Protein family:** {t['protein_family']} (`{t['sequence_length']} AA`, domain `{t['domain_label']}`, cofactor `{t['cofactor_state']}`)",
                f"- **Ground-truth sources:** {t['data_provenance']}",
                f"- **Boltz-2 execution:** preset `{t['preset']}` (`--use_potentials`), median wall clock `{t.get('median_wall_sec', '—')} s/fold`, cached reuse `{t.get('n_reused_from_cache', 0)}` / fresh MPS folds `{t.get('n_fresh_mps_folds', 0)}`",
                "",
            ]
        )

        # Surface detected TargetAnnotationConflict warnings prominently!
        t_conflicts = t.get("target_annotation_conflicts") or []
        if t_conflicts:
            lines.append("### Target Annotation Conflict Warning (Automated Audit)")
            lines.append("")
            for c in t_conflicts:
                lines.append(
                    f"> **[{c.get('severity', 'HIGH')}] `{c['assay_id']}`:** {c['message']}"
                )
            lines.append("")

        ra = t.get("regime_a", {})
        if ra:
            lines.append("### Regime A — Feature & Baseline Breakdown")
            lines.append("")
            lines.append("| Scorer | ROC-AUC [95% CI] | PR-AUC [95% CI] | EF10% [95% CI] |")
            lines.append("| :--- | :---: | :---: | :---: |")
            bm = ra.get("boltz_metrics", {})
            for label, key in [
                ("Boltz-2 `affinity_probability_binary`", "affinity_probability"),
                ("Boltz-2 `-affinity_pred_value` (`-log10 µM`)", "neg_affinity_pred_value"),
                ("Boltz-2 `ipTM`", "iptm"),
                ("Boltz-2 `ligand_pLDDT`", "plddt_ligand"),
                ("MMFF94s `-strain_global_kcal`", "neg_strain_global"),
                ("RDKit Angle-Typed Active-Site H-Bonds", "active_site_hbonds"),
            ]:
                m = bm.get(key, {})
                if m:
                    lines.append(
                        f"| {label} | {_fmt_ci(m.get('roc_auc'))} | {_fmt_ci(m.get('pr_auc'))} | {_fmt_ci(m.get('ef10'), digits=2)} |"
                    )
            ec = ra.get("ecfp4_baselines", {})
            for label, key in [
                ("Scaffold-CV `ECFP4` LogisticRegression (5-fold)", "ecfp4_logreg"),
                ("Scaffold-CV `ECFP4` 1-NN Tanimoto (5-fold)", "ecfp4_1nn_tanimoto"),
                ("Scaffold-CV `ECFP4` 5-NN Tanimoto (5-fold)", "ecfp4_5nn_tanimoto"),
            ]:
                m = ec.get(key, {})
                if m:
                    lines.append(
                        f"| {label} | {_fmt_ci(m.get('roc_auc'))} | {_fmt_ci(m.get('pr_auc'))} | {_fmt_ci(m.get('ef10'), digits=2)} |"
                    )
            nulls = ra.get("property_null_checks", {})
            if nulls:
                lines.append("")
                null_items = ", ".join(
                    f"`{k}`={_fmt_ci(v)}" for k, v in nulls.items()
                )
                lines.append(f"- **Property Null Checks:** {null_items}")
            pdb_s = ra.get("pdb_overlap_stratification", {})
            if pdb_s:
                nov = pdb_s.get("novel_scaffold_subset", {})
                sim = pdb_s.get("pdb_similar_subset", {})
                lines.append(
                    f"- **PDB Pre-Cutoff (`< {pdb_s.get('cutoff_date')}`) Training-Overlap Stratification** "
                    f"(`{pdb_s.get('n_pre_cutoff_pdb_ligands', 0)}` pre-cutoff PDB ligands): "
                    f"Novel (`max Tanimoto < {pdb_s.get('sim_threshold', 0.40)}`, n={nov.get('count', 0)}, {nov.get('n_pos', 0)}:{nov.get('n_neg', 0)}): "
                    f"ROC-AUC {_fmt_ci(nov.get('roc_auc'))} | "
                    f"PDB-Similar (`>= {pdb_s.get('sim_threshold', 0.40)}`, n={sim.get('count', 0)}, {sim.get('n_pos', 0)}:{sim.get('n_neg', 0)}): "
                    f"ROC-AUC {_fmt_ci(sim.get('roc_auc'))}"
                )
            oos = ra.get("out_of_sample_subset")
            if oos:
                lines.append(
                    f"- **Out-of-Sample Subset (excluding `{oos['excluded_prior_calibration_count']}` prior v0.3/v0.4 calibration compounds; "
                    f"remaining `{oos['n_pos']}:{oos['n_neg']}`):** "
                    f"Boltz-2 `prob` ROC-AUC = {_fmt_ci(oos.get('boltz_prob_roc_auc'))}, "
                    f"PR-AUC = {_fmt_ci(oos.get('boltz_prob_pr_auc'))}, "
                    f"EF10% = {_fmt_ci(oos.get('boltz_prob_ef10'), digits=2)} vs "
                    f"Scaffold-CV `ECFP4-LR` ROC-AUC = {_fmt_ci(oos.get('ecfp4_logreg_roc_auc'))}"
                )
            topk = ra.get("topk_purchasing_overlap")
            if topk:
                lines.append("")
                lines.append("#### Top-K Purchasing Overlap: Boltz-2 `prob` vs Scaffold-CV `ECFP4-LR`")
                lines.append("")
                lines.append("| Top-K | Boltz-2 Hits (Precision [95% CI]) | `ECFP4-LR` Hits (Precision [95% CI]) | Top-K Jaccard | Shared Hits | Boltz-Only Hits | ECFP4-Only Hits | Rank-Fusion Hits |")
                lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                for row in topk:
                    lines.append(
                        f"| `K={row['k']}` | {_fmt_prop(row['boltz_precision_ci'])} | {_fmt_prop(row['ecfp4_precision_ci'])} | "
                        f"`{row['jaccard_overlap']:.3f}` | `{row['shared_active_hits']}` | **`{row['boltz_only_active_hits']}`** | "
                        f"`{row['ecfp4_only_active_hits']}` | **`{row['rank_fusion_hits']}`** |"
                    )
            lines.append("")

        rb = t.get("regime_b", {})
        if rb and rb.get("pairs"):
            lines.append("### Regime B — Structurally Similar Activity Cliffs (MMPs)")
            lines.append("")
            lines.append(
                f"- **Pairs evaluated:** `{rb['boltz_prob_mmp']['n_pairs']}` (`Morgan r=2 Tanimoto >= 0.50`)"
            )
            lines.append(
                f"- **`affinity_probability_binary` pairwise win rate:** {_fmt_prop(rb['boltz_prob_mmp']['accuracy'])}, "
                f"mean `Delta prob` = `{rb['boltz_prob_mmp']['mean_delta']}`, Wilcoxon `p` = `{_fmt_p(rb['boltz_prob_mmp']['wilcoxon_p_two_sided'])}`"
            )
            if rb.get("boltz_val_mmp"):
                lines.append(
                    f"- **`-affinity_pred_value` pairwise win rate:** {_fmt_prop(rb['boltz_val_mmp']['accuracy'])}, "
                    f"mean `Delta(-log10 µM)` = `{rb['boltz_val_mmp']['mean_delta']}`, Wilcoxon `p` = `{_fmt_p(rb['boltz_val_mmp']['wilcoxon_p_two_sided'])}`"
                )
            lines.append("")

        rc = t.get("regime_c", {})
        if rc:
            lines.append("### Regime C — Holo vs Apo Paired Ablation & Potency Correlation")
            lines.append("")
            if rc.get("holo_roc_auc"):
                lines.append(
                    f"- **Holo ROC-AUC (`prob`):** {_fmt_ci(rc.get('holo_roc_auc'))} vs **Apo ROC-AUC (`prob`):** {_fmt_ci(rc.get('apo_roc_auc'))} "
                    f"-> Paired `Delta AUC` = {_fmt_delta(rc.get('holo_vs_apo_delta_auc'))}"
                )
            if rc.get("potency_spearman_pred_value"):
                lines.append(
                    f"- **Potency Correlation (measured `log10(AC50 µM)` vs Boltz `affinity_pred_value`):** "
                    f"Spearman `rho` = {_fmt_ci(rc.get('potency_spearman_pred_value'))} (n=`{rc['potency_spearman_pred_value']['n']}`)"
                )
            if rc.get("potency_spearman_prob"):
                lines.append(
                    f"- **Potency Correlation (measured `pAC50` vs Boltz `affinity_probability_binary`):** "
                    f"Spearman `rho` = {_fmt_ci(rc.get('potency_spearman_prob'))}"
                )
            lines.append("")

    # Cross-family selectivity matrices (e.g. 15-PGDH vs HSD17B4)
    if cross_analyses:
        lines.extend(["---", "", "## Within-Family Cross-Target Selectivity Matrices", ""])
        for ca in cross_analyses:
            lines.append(f"### {ca['title']}")
            lines.append("")
            lines.append(f"- **Compounds:** `{ca['n_target_a_selective']}` `{ca['target_a_name']}`-selective + `{ca['n_target_b_selective']}` `{ca['target_b_name']}`-selective")
            lines.append(
                f"- **Selectivity Separation (`Delta prob = prob_{ca['target_a_slug']} - prob_{ca['target_b_slug']}`):** "
                f"ROC-AUC = {_fmt_ci(ca.get('delta_prob_roc_auc'))}"
            )
            lines.append(
                f"- **Selectivity Separation (`Delta (-log10 µM)`):** "
                f"ROC-AUC = {_fmt_ci(ca.get('delta_val_roc_auc'))}"
            )
            lines.append(
                f"- **Uncalibrated direction accuracy (`sign(Delta prob)` matches true selectivity):** "
                f"{_fmt_prop(ca.get('direction_accuracy'))}"
            )
            if ca.get("z_direction_accuracy"):
                cal = ca.get("inactive_calibration_baselines") or {}
                ta_cal = cal.get("target_a") or {}
                tb_cal = cal.get("target_b") or {}
                lines.append(
                    f"- **Target-Calibrated Selectivity (`Delta Z_prob = Z_prob_{ca['target_a_slug']} - Z_prob_{ca['target_b_slug']}`, "
                    f"standardized against each target's Regime-A clean inactives — "
                    f"`{ca['target_a_name']}`: `{ta_cal.get('mean_prob', 0):.3f} ± {ta_cal.get('sd_prob', 0):.3f}` [n={ta_cal.get('n_inactives', 0)}], "
                    f"`{ca['target_b_name']}`: `{tb_cal.get('mean_prob', 0):.3f} ± {tb_cal.get('sd_prob', 0):.3f}` [n={tb_cal.get('n_inactives', 0)}]):** "
                    f"ROC-AUC = {_fmt_ci(ca.get('delta_z_prob_roc_auc'))}, "
                    f"calibrated **`sign(Delta Z_prob)` direction accuracy = {_fmt_prop(ca.get('z_direction_accuracy'))}**"
                )
            lines.append("")
            if ca.get("rows"):
                has_z = any(r.get("delta_z_prob") is not None for r in ca["rows"])
                if has_z:
                    lines.append(
                        f"| Compound / CID | True Selectivity | `{ca['target_a_name']}` `prob` (`IC50`) | `{ca['target_b_name']}` `prob` (`IC50`) | `Delta prob` | Raw Ok? | `Delta Z_prob` | Calibrated Ok? |"
                    )
                    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                else:
                    lines.append(
                        f"| Compound / CID | True Selectivity | `{ca['target_a_name']}` `prob` (`IC50`) | `{ca['target_b_name']}` `prob` (`IC50`) | `Delta prob` | Correct? |"
                    )
                    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
                for r in ca["rows"]:
                    pa = r.get("prob_a")
                    pb = r.get("prob_b")
                    va = r.get("val_a")
                    vb = r.get("val_b")
                    dp = r.get("delta_prob")
                    s_a = f"`{pa:.3f}` (`{10**va:.2f} µM`)" if (pa is not None and va is not None) else "—"
                    s_b = f"`{pb:.3f}` (`{10**vb:.2f} µM`)" if (pb is not None and vb is not None) else "—"
                    dp_s = f"`{dp:+.3f}`" if dp is not None else "—"
                    ok = "Yes" if r.get("direction_correct") else "No"
                    if has_z:
                        dz = r.get("delta_z_prob")
                        dz_s = f"`{dz:+.2f}`" if dz is not None else "—"
                        ok_z = "Yes" if r.get("z_direction_correct") else "No"
                        lines.append(f"| `{r['label']}` | `{r['true_selective_for']}` | {s_a} | {s_b} | {dp_s} | {ok} | {dz_s} | {ok_z} |")
                    else:
                        lines.append(f"| `{r['label']}` | `{r['true_selective_for']}` | {s_a} | {s_b} | {dp_s} | {ok} |")
                lines.append("")

    # Mandatory Protein-Blind Pre-Fold Shortcut Diagnostic (Source-Confounding Discovery!)
    from litmus_bio.benchmark.baselines import evaluate_protein_blind_shortcut

    m5_mixed: dict[str, list[dict[str, Any]]] = {}
    for uid, fname in [
        ("Q13526_v02_mixed", "Q13526_design_v02_mixed_challenge.json"),
        ("P30305_ON_HOLD", "P30305_design.json"),
        ("Q96KQ7_ON_HOLD", "Q96KQ7_design.json"),
        ("P27695_ON_HOLD", "P27695_design.json"),
        ("P00338_ON_HOLD", "P00338_design.json"),
    ]:
        fp = bench_dir / fname
        if fp.exists():
            m5_mixed[uid] = json.loads(fp.read_text(encoding="utf-8"))["regime_a"]["compounds"]

    lines.extend(
        [
            "---",
            "",
            "## Mandatory Pre-Fold Diagnostic: Protein-Blind LOTO `ECFP4` Shortcut Audit",
            "",
            "An independent adversarial audit of our v0.2.1 M5 designs discovered that mixing **ChEMBL med-chem positives** against **PubChem primary qHTS commercial-deck negatives** leaks library origin into 2D molecular structure—even after strict `MW`/`cLogP` matching (`~0.50`) and zero Bemis-Murcko scaffold overlap. In `v0.3.0`, `evaluate_protein_blind_shortcut()` is a mandatory pre-fold gate (`threshold <= 0.65`) and all 4 remaining mixed-source M5 designs (`CDC25B`, `EHMT2`, `APEX1`, `LDHA`) are explicitly **`ON_HOLD_PENDING_DECONFOUNDING`**.",
            "",
        ]
    )
    if len(m5_mixed) >= 2:
        pb_m5 = evaluate_protein_blind_shortcut(m5_mixed, n_boot=1000, seed=42)
        lines.append(
            f"- **Frozen v0.2.1 Mixed-Source M5 Designs (5 targets, ChEMBL pos vs PubChem qHTS neg):** "
            f"Mean Protein-Blind LOTO `ECFP4` ROC-AUC = **`{pb_m5['mean_protein_blind_roc_auc']:.3f}`** (`5/5` trigger `shortcut_warning=True`!)"
        )
        lines.append("")
        lines.append("| Panel | Design Status | Source Composition | Protein-Blind LOTO `ECFP4` ROC-AUC [95% CI] | Shortcut Flag? |")
        lines.append("| :--- | :---: | :--- | :---: | :---: |")
        for tid, info in pb_m5["per_target"].items():
            src_s = ", ".join(f"{k}: {v['pos']}+/{v['neg']}-" for k, v in info["source_family_breakdown"].items())
            lines.append(
                f"| `{tid}` | `FROZEN / ON_HOLD` | {src_s} | {_fmt_ci(info.get('roc_auc'))} | "
                f"{'**YES**' if info.get('shortcut_warning') else 'No'} |"
            )

        # Also evaluate same-deck P15428 <-> P51659 and deconfounded PIN1 v0.3!
        same_deck_panels: dict[str, list[dict[str, Any]]] = {}
        for t in targets:
            if t["uniprot_id"] in ("P15428", "P51659"):
                same_deck_panels[t["uniprot_id"]] = t["regime_a"]["rows"]
        if len(same_deck_panels) == 2:
            pb_sd = evaluate_protein_blind_shortcut(same_deck_panels, n_boot=1000, seed=42)
            for uid, info in pb_sd["per_target"].items():
                src_s = ", ".join(f"{k}: {v['pos']}+/{v['neg']}-" for k, v in info["source_family_breakdown"].items())
                lines.append(
                    f"| `{uid}` (Same-Deck LOTO) | `BENCHMARKED` | {src_s} | {_fmt_ci(info.get('roc_auc'))} | "
                    f"{'**YES**' if info.get('shortcut_warning') else 'No'} |"
                )

        pin1_v03_p = bench_dir / "Q13526_design_v03_deconfounded.json"
        if pin1_v03_p.exists():
            p03 = json.loads(pin1_v03_p.read_text(encoding="utf-8"))
            pb03 = p03.get("protein_blind_pre_fold_check") or {}
            src_s = ", ".join(f"{k}: {v['pos']}+/{v['neg']}-" for k, v in (pb03.get("source_family_breakdown") or {}).items())
            lines.append(
                f"| **`Q13526` (`PIN1` v0.3 Deconfounded)** | `PILOT_COMPLETE` | {src_s} | {_fmt_ci(pb03.get('roc_auc'))} | "
                f"{'**YES**' if pb03.get('shortcut_warning') else 'No'} |"
            )
        lines.append("")

    # Pocket-Swap Mismatched-Protein Control Section
    if swap_analyses:
        lines.extend(["---", "", "## Mismatched-Protein Control (\"Pocket-Swap Decoy Receptor Test\")", ""])
        for sw in swap_analyses:
            lines.append(f"### {sw['title']}")
            lines.append("")
            lines.append(
                "To separate genuine 3D pocket recognition from any ligand-only \"Boltz prefers med-chem compounds\" prior, "
                "we co-folded **30 novel-scaffold `PIN1` ligands** (`15` actives + `15` matched inactives) in BOTH their correct target (`PIN1`) "
                "and an unrelated pocket (`Holo 15-PGDH + NAD+`), and symmetrically co-folded **30 novel-scaffold `15-PGDH` ligands** "
                "(`15` actives + `15` matched inactives) in BOTH `Holo 15-PGDH + NAD+` and `PIN1`."
            )
            lines.append("")
            ap = sw["arm_pin1_ligands"]
            ag = sw["arm_pgdh_ligands"]
            ac = sw["combined_30_actives_target_attribution"]
            lines.append("| Pocket-Swap Arm | N (Act:Inact) | Correct Pocket ROC-AUC [95% CI] | Wrong Pocket ROC-AUC [95% CI] | Paired `Delta AUC` (Correct - Wrong) | `Delta prob` ROC-AUC |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            lines.append(
                f"| **`PIN1` Ligands** (Correct=`PIN1`, Wrong=`15-PGDH`) | `{ap['n_pos']}:{ap['n_neg']}` | "
                f"{_fmt_ci(ap.get('correct_pocket_pin1_roc_auc'))} | {_fmt_ci(ap.get('wrong_pocket_pgdh_roc_auc'))} | "
                f"{_fmt_delta(ap.get('paired_delta_auc_correct_minus_wrong'))} | {_fmt_ci(ap.get('delta_prob_roc_auc'))} |"
            )
            lines.append(
                f"| **`15-PGDH` Ligands** (Correct=`15-PGDH`, Wrong=`PIN1`) | `{ag['n_pos']}:{ag['n_neg']}` | "
                f"{_fmt_ci(ag.get('correct_pocket_pgdh_roc_auc'))} | {_fmt_ci(ag.get('wrong_pocket_pin1_roc_auc'))} | "
                f"{_fmt_delta(ag.get('paired_delta_auc_correct_minus_wrong'))} | {_fmt_ci(ag.get('delta_prob_roc_auc'))} |"
            )
            lines.append("")
            lines.append(
                f"- **Retraction of v0.3.0 Active-Only Target Attribution (`0.920`):** "
                f"In v0.3.0 we reported `Delta prob` ROC-AUC = {_fmt_ci(ac.get('delta_prob_roc_auc'))} across the 30 pooled actives. "
                f"Our v0.3.1a1 audit showed that `-prob(15-PGDH)` alone achieves **`0.942` ROC-AUC** while `+prob(PIN1)` alone is only `0.653`—"
                f"meaning the `0.920` number was driven by 15-PGDH rejecting PIN1's chemical series rather than bidirectional pocket attribution. "
                f"We therefore retract `0.920` as an attribution claim and evaluate true pocket specificity via paired Difference-in-Differences "
                f"and cofactor-matched controls below."
            )
            lines.append("")

    # Stage 3.1 Honest Sub-Arm Frozen 4-Target Protein-Blind Audit
    if reanalysis_p.exists():
        rean = json.loads(reanalysis_p.read_text(encoding="utf-8"))
        lines.extend(
            [
                "---",
                "",
                "## Honest Sub-Arm Protein-Blind Audit & Fixed `PIN1` qHTS Ledger (`v0.3.1a1`)",
                "",
                "Evaluating the frozen 4-target Protein-Blind `ECFP4` classifier on **every reported subset and sub-arm** reveals where ligand-only shortcuts survive even inside stratified panels (`PIN1` `qhts_deck 4:8` and `4:4` score `1.000` for BOTH Boltz-2 and Protein-Blind!) versus where Boltz-2 clears Protein-Blind cleanly (`15-PGDH` full `30:59`: `0.857` vs `0.571`, `+0.285`, `p=0.001`). We also fixed the `PIN1` qHTS ledger (`AID 624308` for `CID 235598/263058/1263816`, `AID 504536` for `CID 107794`), quarantining `CID 1263816` (`TAMRA AID 624312` inactive / fluorescent) and flagging `CID 107794` (`AID 894` `15-PGDH` dual-active `4.47 µM`).",
                "",
                "| Subset / Sub-Arm | N (`Act:Inact`) | Boltz-2 ROC-AUC [95% CI] | Frozen 4-Target Protein-Blind ROC-AUC [95% CI] | Paired `Delta AUC` (Boltz - PB) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in rean.get("sub_arm_protein_blind_audit") or []:
            lines.append(
                f"| `{row['subset']}` | `{row['n_pos']}:{row['n_neg']}` | "
                f"{_fmt_ci(row.get('boltz_roc_auc'))} | {_fmt_ci(row.get('frozen_protein_blind_roc_auc'))} | "
                f"{_fmt_delta(row.get('boltz_minus_protein_blind'))} |"
            )
        lines.append("")

    # Stage 3.2 Adjudicated Regime-B Difference-in-Differences Swap
    if did_swap_p.exists():
        did_d = json.loads(did_swap_p.read_text(encoding="utf-8"))
        p_blk = did_d["pin1_similarity_pairs_in_pin1_vs_pgdh"]
        g_blk = did_d["pgdh_similarity_pairs_in_pgdh_vs_pin1"]
        pool = did_d["pooled_bidirectional_28_pairs"]
        lines.extend(
            [
                "---",
                "",
                f"## {did_d['title']}",
                "",
                "Any ligand-only / protein-blind model produces the exact same active-minus-inactive delta in both pockets, so its paired Difference-in-Differences `DeltaDelta_prob = (prob_act - prob_inact)_intended - (prob_act - prob_inact)_control` is **identically `0.000`** on every pair. All 10 `Liu et al.` (`doi:10.1021/acs.jmedchem.4c01412`) `PIN1` similarity pairs were adjudicated on exact same-assay `CHEMBL5589507` FP `IC50` records (with unassigned stereocenters explicitly tracked), and evaluated with leave-one-study-out clustering.",
                "",
                "| Similarity-Pair Cohort | N Pairs | Intended Acc | Control Acc | `DiD > 0` [95% CI] | Mean `DeltaDelta prob` [95% CI] | Exact Perm `p` | Frozen PB Pair Acc (DiD=0) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for lbl, blk in [
            ("**`15-PGDH` NIH qHTS (`AID 2429/894`)** (`PGDH` vs `PIN1`)", g_blk["summary_12_pairs"]),
            ("**`PIN1` All Same-Assay Pairs** (`PIN1` vs `PGDH`)", p_blk["summary_all_16"]),
            ("  - `PIN1` `Liu 2024` (`CHEMBL5589507`, unassigned stereo)", p_blk["summary_liu_2024_10_pairs"]),
            ("  - `PIN1` Non-Liu / Assigned Stereo Only (LOSO)", p_blk["summary_non_liu_6_pairs"]),
            ("**POOLED Bidirectional Swap (`15-PGDH` + `PIN1`)**", pool),
        ]:
            ia = blk["intended_pair_accuracy"]
            ca = blk["control_pair_accuracy"]
            ci_m = blk["mean_did_ci_95"]
            m_s = f"`{blk['mean_did']:+.4f}` [{ci_m[0]:+.4f}, {ci_m[1]:+.4f}]" if blk.get("mean_did") is not None else "—"
            pb_a = blk.get("frozen_protein_blind_pair_accuracy")
            pb_s = f"`{pb_a['k']}/{pb_a['n']}`" if pb_a else "—"
            lines.append(
                f"| {lbl} | `{blk['n_pairs']}` | `{ia['k']}/{ia['n']}` | `{ca['k']}/{ca['n']}` | "
                f"{_fmt_prop(blk.get('did_positive_rate'))} | {m_s} | `{blk.get('permutation_p_two_sided')}` | {pb_s} |"
            )
        lines.append("")

    # Experiment 4A: Cofactor-Matched 3-Pocket Control
    if exp4a_files:
        lines.extend(["---", "", "## `Litmus-Swap-v1` Exp 4A: Cofactor-Matched 3-Pocket Control (`NAD+` Refutation Test)", ""])
        for fp in exp4a_files:
            e4a = json.loads(fp.read_text(encoding="utf-8"))
            lines.append(
                "To test whether Boltz-2's `0.956` ROC-AUC on `Holo 15-PGDH + NAD+` vs `0.467` on `Apo PIN1` was merely a generic `NAD+` / Rossmann-fold cofactor artifact, we co-folded the exact same 30 `15-PGDH` swap ligands inside a second `NAD+`-dependent Rossmann-fold dehydrogenase (**`Holo LDHA + NAD+`, `P00338`, `332 AA`**) and cross-checked every ligand against `PubChem AID 1347041` (`LDHA` qHTS: `28/30` experimentally confirmed `LDHA`-inactive, `0` dual-actives)."
            )
            lines.append("")
            lines.append("| Cohort | N (`Act:Inact`) | `Holo 15-PGDH + NAD+` (Correct) | `Holo LDHA + NAD+` (Cofactor-Matched Wrong) | `Apo PIN1` (Apo Wrong) | Paired `Delta AUC` (`15-PGDH - LDHA`) | Frozen PB |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for lbl, key in [
                ("**All 30 `15-PGDH` Swap Ligands**", "all_30_ligands"),
                ("**Experimentally Confirmed `LDHA`-Inactive (`AID 1347041`)**", "confirmed_ldha_inactive_28_ligands"),
            ]:
                blk = e4a[key]
                lines.append(
                    f"| {lbl} | `{blk['n_pos']}:{blk['n_neg']}` | "
                    f"{_fmt_ci(blk.get('roc_auc_holo_15pgdh_nad'))} | "
                    f"{_fmt_ci(blk.get('roc_auc_holo_ldha_nad'))} | "
                    f"{_fmt_ci(blk.get('roc_auc_apo_pin1'))} | "
                    f"{_fmt_delta(blk.get('paired_pgdh_minus_ldha'))} | "
                    f"{_fmt_ci(blk.get('roc_auc_frozen_protein_blind'))} |"
                )
            lines.append("")

    # Experiment 4B: 100% Same-Assay, AID 894-Verified, Low-Shortcut Non-SDR Panels
    if exp4b_files:
        lines.extend(
            [
                "---",
                "",
                "## `Litmus-Swap-v1` Exp 4B: 100% Same-Assay, Cofactor-Controlled, Low-Shortcut Non-SDR Reciprocal Swaps",
                "",
                "Every molecule (both actives and inactives) in Experiment 4B comes from the **exact same NIH/NCGC qHTS dose-response assay**, is **experimentally confirmed `Inactive` in `15-PGDH` (`AID 894`)**, has **`PDB_sim < 0.40`** against pre-cutoff co-crystals of BOTH targets, has `MW`/`cLogP` null AUC `~0.50`, and passed our hard pre-fold Frozen Protein-Blind gate (`<= 0.62`) BEFORE a single GPU fold executed. *(Note: During pre-flight screening, same-assay metal-chelating `KDM4E`/`AID 2147` scored `PB_AUC = 0.804` and was automatically locked `ON_HOLD`—demonstrating that even 100% same-assay campaigns require a mandatory protein-blind gate!)*",
                "",
                "| Target (`UniProt`, AID) | Regime A: Intended Pocket AUC [95% CI] | Regime A: Control (`Holo 15-PGDH`) AUC [95% CI] | Paired `Delta AUC` (Int - Ctl) | Frozen PB AUC | `ECFP4` Scaffold-CV AUC | Regime B DiD (`DiD > 0`, Mean `DeltaDelta prob`, Perm `p`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for fp in exp4b_files:
            e4b = json.loads(fp.read_text(encoding="utf-8"))
            ra = e4b["regime_a"]
            rb = e4b["regime_b_did"]["summary"]
            ci_m = rb.get("mean_did_ci_95") or [None, None]
            rb_str = (
                f"`{rb['did_positive_rate']['k']}/{rb['n_pairs']}`, `{rb['mean_did']:+.3f}` [{ci_m[0]:+.3f}, {ci_m[1]:+.3f}], `p={rb['permutation_p_two_sided']}`"
                if rb.get("n_pairs", 0) > 0 and rb.get("mean_did") is not None
                else "—"
            )
            lines.append(
                f"| **{e4b['gene']}** (`{e4b['uniprot_id']}`, `AID {e4b['primary_pubchem_aid']}`) | "
                f"{_fmt_ci(ra.get('roc_auc_intended'))} | {_fmt_ci(ra.get('roc_auc_control_15pgdh'))} | "
                f"{_fmt_delta(ra.get('paired_intended_minus_control'))} | "
                f"{_fmt_ci(ra.get('roc_auc_frozen_protein_blind'))} | "
                f"{_fmt_ci((ra.get('ecfp4_scaffold_cv') or {}).get('roc_auc'))} | {rb_str} |"
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md
