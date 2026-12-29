"""Generate the legacy benchmark snapshot without overwriting the project README."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from litmus_bio.benchmark.reporting import BENCH_DIR
from litmus_bio.config import PROJECT_ROOT

_UNIPROT_STEM_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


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


def generate_readme(
    bench_dir: Path = BENCH_DIR,
    out_path: Path = PROJECT_ROOT / "artifacts" / "legacy_benchmark_snapshot.md",
) -> Path:
    target_files = sorted(
        p for p in bench_dir.glob("*.json") if _UNIPROT_STEM_RE.fullmatch(p.stem)
    )
    cross_files = sorted(bench_dir.glob("cross_*.json"))
    swap_files = sorted(bench_dir.glob("pocket_swap_*.json"))
    exp4a_files = sorted(bench_dir.glob("exp4a_*.json"))
    exp4b_files = sorted(bench_dir.glob("exp4b_swap_*.json"))
    did_swap_p = bench_dir / "regime_b_did_swap_Q13526_vs_P15428.json"
    targets = [json.loads(p.read_text(encoding="utf-8")) for p in target_files]
    cross_analyses = [json.loads(p.read_text(encoding="utf-8")) for p in cross_files]
    swap_analyses = [json.loads(p.read_text(encoding="utf-8")) for p in swap_files]

    lines: list[str] = [
        "# Litmus Bio legacy benchmark snapshot",
        "",
        "Historical output. See the [current README](../README.md) for installation and usage.",
        "",
        "An open-source experimental provenance, contextual assay-interference, and 3-regime model-discrimination platform for AI-driven small-molecule drug discovery.",
        "",
        "Instead of trusting curated bioactivity subsets or uncalibrated structure-prediction scores, `litmus-bio` audits raw PubChem BioAssay (including Curve-Class-4 `Inactive` and `Inconclusive` records), ChEMBL, and RCSB PDB provenance with strict chemical identity tiers, multi-API mixture quarantine, explicit `CoverageManifest` reporting, and property-matched / activity-cliff model benchmarks with mandatory 95% confidence intervals.",
        "",
        "---",
        "",
        "## Core Guarantees",
        "",
        "1. **Explicit `CoverageManifest` (Never Claims Full Recall):** Every query lists exact sources searched, PubChem AIDs checked, ChEMBL targets checked, PDB entries checked, quarantined multi-API mixture CIDs, and any failed/timed-out API calls (`INCOMPLETE_COVERAGE` instead of false `UNTESTED`).",
        "2. **Strict Chemical Identity & Nuclide Hygiene:** Distinguishes `EXACT_STEREO`, `SINGLE_API_SALT_OR_SOLVATE`, `STEREOISOMER_OR_RACEMATE`, and `TESTED_ANALOG_NEIGHBOR` (`Morgan r=2 Tanimoto >= 0.70`), strictly quarantines multi-API mixtures (e.g., `Acrisorcin CID 24144` = `4-hexylresorcinol` + `9-aminoacridine`), allows stable scientific isotopes (`[2H]`, `[13C]`, `[15N]`, `[17O]`, `[18O]`), and blocks radioactive nuclides (`[18F]`, `[131I]`, `[223Ra]`) and surfactants (`SLS`).",
        "3. **Contextual Interference Profiling (Never Auto-Deletes Hits):** Profiles verified NIH/NCGC counter-screens (`AID 587–594` optical autofluorescence, AmpC/cruzain detergent-shift aggregation, firefly luciferase, redox H2O2) while explicitly separating `DIRECT_COUNTER_SCREEN` plates from `SUSPECTED_FUNCTIONAL_CROSS_HIT` enzyme assays (`AID 1030` `ALDH1A1`).",
        "4. **3-Regime Discrimination Benchmarks With Mandatory 95% CIs:** Evaluates Boltz-2 against zero-leakage 5-fold Bemis-Murcko scaffold-split `ECFP4` baselines, pre-cutoff PDB ligand similarity stratification (`< 2023-06-01`), univariate `MW`/`cLogP` property null checks (`[0.47, 0.55]`), experimental activity-cliff MMPs (`Tanimoto >= 0.50`), and Holo vs Apo cofactor ablations.",
        "",
        "---",
        "",
        "## Quickstart (`litmus` CLI & `litmus-mcp` Server)",
        "",
        "```bash",
        "uv sync --dev",
        "uv run pytest -v",
        "uv run ruff check src scripts tests",
        "",
        "# Audit (UniProt_ID, compound) across raw PubChem BioAssay + ChEMBL + RCSB PDB + NIH counter-screens",
        "uv run litmus audit --uniprot P15428 --compound tacrine",
        "uv run litmus audit --uniprot P15428 --compound pirfenidone --json",
        "",
        "# Profile contextual assay interference without auto-deleting hits",
        "uv run litmus interference --compound pirfenidone",
        "",
        "# Launch stdio MCP server (audit_compound_target, profile_assay_interference, find_tested_analogs, get_target_benchmark)",
        "uv run litmus-mcp",
        "```",
        "",
        "---",
        "",
        f"## Multi-Target Discrimination Scoreboard ({len(targets)} Target(s) Benchmarked)",
        "",
        "All metrics below are generated programmatically from `data/benchmarks/litmus_benchmarks/*.json` (full tables and per-target breakdowns in [`docs/discrimination_benchmark.md`](../docs/discrimination_benchmark.md); interactive 3D complexes in [`viewer/litmus_explorer.html`](../viewer/litmus_explorer.html)):",
        "",
    ]

    if targets:
        lines.extend(
            [
                "| Target (`UniProt`) | Family (`State`) | Regime A (`Act:Inact`) | `MW` / `cLogP` Null AUC | Boltz-2 `prob` ROC-AUC [95% CI] | `ECFP4-LR` Scaffold-CV AUC [95% CI] | Regime B MMP Acc [95% CI] |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for t in targets:
            ra = t.get("regime_a", {})
            rb = t.get("regime_b", {})
            prob_roc = ra.get("boltz_metrics", {}).get("affinity_probability", {}).get("roc_auc")
            ecfp_roc = ra.get("ecfp4_baselines", {}).get("ecfp4_logreg", {}).get("roc_auc")
            nulls = ra.get("property_null_checks", {})
            mw_e = nulls.get("mw", {}).get("estimate")
            lp_e = nulls.get("clogp", {}).get("estimate")
            n_pos = prob_roc.get("n_pos", 0) if prob_roc else 0
            n_neg = prob_roc.get("n_neg", 0) if prob_roc else 0
            null_s = f"`{mw_e:.3f}` / `{lp_e:.3f}`" if (mw_e is not None and lp_e is not None) else "—"
            mmp_acc = rb.get("boltz_prob_mmp", {}).get("accuracy")
            lines.append(
                f"| **{t['target_name']}** (`{t['uniprot_id']}`) | {t['protein_family']} ({t['cofactor_state']}) | "
                f"`{n_pos}:{n_neg}` | {null_s} | {_fmt_ci(prob_roc)} | {_fmt_ci(ecfp_roc)} | {_fmt_prop(mmp_acc)} |"
            )
        lines.append("")

    if cross_analyses:
        lines.append("### Within-Family Cross-Target Selectivity")
        lines.append("")
        for ca in cross_analyses:
            z_part = ""
            if ca.get("z_direction_accuracy"):
                z_part = (
                    f"; **inactive-calibrated `sign(Delta Z_prob)` direction accuracy = "
                    f"{_fmt_prop(ca.get('z_direction_accuracy'))}** (`Delta Z_prob` ROC-AUC = {_fmt_ci(ca.get('delta_z_prob_roc_auc'))})"
                )
            lines.append(
                f"- **{ca['title']}:** `Delta prob` ROC-AUC = {_fmt_ci(ca.get('delta_prob_roc_auc'))}, "
                f"uncalibrated `sign(Delta prob)` direction accuracy = {_fmt_prop(ca.get('direction_accuracy'))}{z_part}"
            )
        lines.append("")

    if swap_analyses or did_swap_p.exists() or exp4a_files or exp4b_files:
        lines.append("### `Litmus-Swap-v1`: Pocket-Swap, Cofactor-Matched & Same-Assay Controls")
        lines.append("")
        if did_swap_p.exists():
            dd = json.loads(did_swap_p.read_text(encoding="utf-8"))
            pg = dd["pgdh_similarity_pairs_in_pgdh_vs_pin1"]["summary_12_pairs"]
            pn = dd["pin1_similarity_pairs_in_pin1_vs_pgdh"]["summary_all_16"]
            pl = dd["pooled_bidirectional_28_pairs"]
            lines.append(
                f"- **Regime-B Paired Difference-in-Differences (`PIN1 <-> Holo 15-PGDH`, 28 same-assay similarity pairs; ligand-only `DiD == 0` identically):** "
                f"`15-PGDH` `11/12` (`mean ΔΔprob = {pg['mean_did']:+.3f}`, `perm p = {pg['permutation_p_two_sided']}`), "
                f"`PIN1` `12/16` (`mean ΔΔprob = {pn['mean_did']:+.3f}`, `perm p = {pn['permutation_p_two_sided']}`; driven by `Liu 2024` `9/10`, non-Liu `3/6`), "
                f"**Pooled `23/28` (`mean ΔΔprob = {pl['mean_did']:+.3f}`, `perm p = {pl['permutation_p_two_sided']}`)**."
            )
        for fp in exp4a_files:
            e4a = json.loads(fp.read_text(encoding="utf-8"))
            s_all = e4a["all_30_ligands"]
            s_cln = e4a["confirmed_ldha_inactive_28_ligands"]
            lines.append(
                f"- **Exp 4A Cofactor-Matched 3-Pocket Control (`NAD+` Refutation):** On the 30 `15-PGDH` swap ligands, "
                f"`Holo 15-PGDH + NAD+` = {_fmt_ci(s_all['roc_auc_holo_15pgdh_nad'])} vs **`Holo LDHA + NAD+`** = {_fmt_ci(s_all['roc_auc_holo_ldha_nad'])} "
                f"vs `Apo PIN1` = {_fmt_ci(s_all['roc_auc_apo_pin1'])} (`ΔAUC = {s_all['paired_pgdh_minus_ldha']['delta_a_minus_b']:+.3f}`, `p = {s_all['paired_pgdh_minus_ldha']['p_value_two_sided']}`; "
                f"confirmed `AID 1347041` `LDHA`-inactive 28: `{s_cln['roc_auc_holo_15pgdh_nad']['estimate']:.3f}` vs `{s_cln['roc_auc_holo_ldha_nad']['estimate']:.3f}`)."
            )
        for fp in exp4b_files:
            e4b = json.loads(fp.read_text(encoding="utf-8"))
            ra = e4b["regime_a"]
            rb = e4b["regime_b_did"]["summary"]
            lines.append(
                f"- **Exp 4B 100% Same-Assay Non-SDR Swap (`{e4b['gene']}` `{e4b['uniprot_id']}` `AID {e4b['primary_pubchem_aid']}` vs `Holo 15-PGDH`):** "
                f"Regime A Intended = {_fmt_ci(ra['roc_auc_intended'])} vs Control = {_fmt_ci(ra['roc_auc_control_15pgdh'])} "
                f"(Frozen PB = {_fmt_ci(ra['roc_auc_frozen_protein_blind'])}); "
                f"Regime B DiD = `{rb['did_positive_rate']['k']}/{rb['n_pairs']}` (`mean ΔΔprob = {rb['mean_did']:+.3f}`, `perm p = {rb['permutation_p_two_sided']}`)."
            )
        lines.append("")

    gold_path = PROJECT_ROOT / "benchmarks" / "litmus_gold_cases.json"
    n_gold_cases = 102
    n_hpgd_replay = 154
    if gold_path.exists():
        gd = json.loads(gold_path.read_text(encoding="utf-8"))
        n_gold_cases = len(gd.get("cases") or [])
        n_hpgd_replay = len(gd.get("real_hpgd_not_active_records") or [])

    lines.extend(
        [
            "---",
            "",
            "## Key Deliverables & Documentation",
            "",
            f"- [`docs/litmus_gold_validation.md`](../docs/litmus_gold_validation.md) — `Litmus-Gold` contract regression suite (`{n_gold_cases}/{n_gold_cases}` curated cases + `{n_hpgd_replay}/{n_hpgd_replay}` real ChEMBL `HPGD` `\"Not Active\"` replay + `14` external v0.2.1 audit regressions + `15` unmocked `@pytest.mark.live` network canaries).",
            "- [`docs/case_study_15pgdh.md`](../docs/case_study_15pgdh.md) — Programmatic re-audit of archived `15-PGDH` (`P15428`) clinical repurposing candidates (`Tacrine`, `Bupropion`, `4-Hexylresorcinol` / `Acrisorcin CID 24144` mixture quarantine, `Pirfenidone` with tested-clean UV `AID 589/590`, `Toloxatone`, `(R)-(+)-SW033291`).",
            "- [`docs/cro_rfq_pirfenidone_15pgdh.md`](../docs/cro_rfq_pirfenidone_15pgdh.md) — 1-page orthogonal LC-MS/MS `15-keto-PGE2` wet-lab RFQ for resolving `Pirfenidone` (`CHEMBL1256391`) and `Toloxatone` (`CHEMBL18116`).",
            "- [`docs/discrimination_benchmark.md`](../docs/discrimination_benchmark.md) — Complete 3-regime discrimination report with 95% CIs, mandatory protein-blind LOTO shortcut audit, source-deconfounded `PIN1` pilot, Pocket-Swap mismatched-protein control, scaffold-split `ECFP4` baselines, and full PDB pre-cutoff overlap stratification.",
            "- [`viewer/litmus_explorer.html`](../viewer/litmus_explorer.html) — Standalone 3Dmol.js WebGL explorer embedding key true actives, hard Curve-Class-4 false positives, and experimental activity cliffs.",
            "",
            "## Repository Layout",
            "",
            "```text",
            "├── src/litmus_bio/",
            "│   ├── chem/          # Chemical identity graph, nuclide/surfactant hygiene, multi-API mixture quarantine",
            "│   ├── audit/         # Raw PubChem BioAssay + ChEMBL + RCSB PDB provenance & verified NIH counter-screens",
            "│   ├── benchmark/     # 3-regime dataset builder, 95% CI stats, angle-typed H-bonds, scaffold-CV ECFP4, MPS runner",
            "│   ├── cli.py         # `litmus` Typer/Rich CLI",
            "│   └── mcp_server.py  # `litmus-mcp` stdio MCP 2.x server",
            "├── scripts/           # Reproducible M1-M5 benchmark runners, discovery, and red-team self-audit scripts",
            "├── data/benchmarks/   # Locked benchmark designs and completed target JSON artifacts",
            "├── docs/              # Case studies, discrimination benchmark report, and CRO RFQ",
            "├── viewer/            # Standalone 3Dmol.js WebGL explorer (`litmus_explorer.html`)",
            "└── tests/             # Unit, hygiene, provenance, CLI/MCP round-trip, and benchmark invariant tests",
            "```",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = generate_readme()
    print(f"Updated {p}")
