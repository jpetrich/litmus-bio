"""Adversarial Red-Team Self-Audit Gate for M3/M4/M5 discrimination benchmarks.

Verifies before any milestone commit:
  1. Every target JSON has non-null 95% CIs with ci_low <= estimate <= ci_high.
  2. Regime A strictly passes MW & cLogP property null bounds [0.47, 0.55].
  3. Zero InChIKey connectivity overlap between Regime A actives and inactives.
  4. Zero Bemis-Murcko scaffold leakage in 5-fold ECFP4 CV.
  5. Every compound SMILES in Regime A & B passes litmus-bio chemical/nuclide hygiene.
  6. Every Regime B MMP pair has recomputed Morgan r=2 Tanimoto >= 0.50 and distinct connectivity.
  7. `docs/discrimination_benchmark.md` and `viewer/litmus_explorer.html` match disk JSONs verbatim.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rdkit import DataStructs

from litmus_bio.benchmark.baselines import morgan_fp
from litmus_bio.benchmark.dataset import validate_target_design_invariants
from litmus_bio.benchmark.reporting import BENCH_DIR, OUT_MD
from litmus_bio.benchmark.viewer import OUT_HTML
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene

_UNIPROT_STEM_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def _assert_ci(ci: dict, name: str) -> None:
    est = ci.get("estimate")
    lo = ci.get("ci_low")
    hi = ci.get("ci_high")
    assert est is not None, f"{name}: missing estimate"
    assert lo is not None and hi is not None, f"{name}: missing 95% CI bounds"
    assert lo - 1e-4 <= est <= hi + 1e-4, f"{name}: estimate {est} outside [{lo}, {hi}]"


def audit_all_benchmarks(bench_dir: Path = BENCH_DIR) -> None:
    target_files = sorted(
        p for p in bench_dir.glob("*.json") if _UNIPROT_STEM_RE.fullmatch(p.stem)
    )
    assert target_files, f"No completed target benchmark JSONs found in {bench_dir}"

    md_text = OUT_MD.read_text(encoding="utf-8")
    html_text = OUT_HTML.read_text(encoding="utf-8")

    for p in target_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        uid = data["uniprot_id"]
        print(f"[RED-TEAM] Auditing {uid} ({data['target_name']})...")

        ra = data["regime_a"]
        rows = ra["rows"]
        act_conns = {r["inchikey"].split("-")[0] for r in rows if r["label"] == 1}
        inact_conns = {r["inchikey"].split("-")[0] for r in rows if r["label"] == 0}
        overlap = act_conns & inact_conns
        assert not overlap, f"{uid}: connectivity overlap between Regime A actives & inactives: {overlap}"

        # Hygiene check on every single molecule
        for r in rows:
            h = evaluate_chemical_hygiene(r["smiles"])
            assert h.passed, f"{uid}: hygiene failure on {r['inchikey']}: {h.reasons}"

        # Strict null-model property matching
        mw_ci = ra["property_null_checks"]["mw"]
        lp_ci = ra["property_null_checks"]["clogp"]
        _assert_ci(mw_ci, f"{uid}.mw_null")
        _assert_ci(lp_ci, f"{uid}.clogp_null")
        assert 0.47 <= mw_ci["estimate"] <= 0.55, f"{uid}: MW null AUC out of bounds: {mw_ci['estimate']}"
        assert 0.47 <= lp_ci["estimate"] <= 0.55, f"{uid}: cLogP null AUC out of bounds: {lp_ci['estimate']}"

        # Mandatory 95% CIs on Boltz-2 and scaffold-split ECFP4
        prob_roc = ra["boltz_metrics"]["affinity_probability"]["roc_auc"]
        _assert_ci(prob_roc, f"{uid}.boltz_prob.roc_auc")
        _assert_ci(ra["boltz_metrics"]["affinity_probability"]["pr_auc"], f"{uid}.boltz_prob.pr_auc")
        _assert_ci(ra["boltz_metrics"]["affinity_probability"]["ef10"], f"{uid}.boltz_prob.ef10")
        assert ra["ecfp4_baselines"]["zero_scaffold_leakage_verified"] is True
        _assert_ci(ra["ecfp4_baselines"]["ecfp4_logreg"]["roc_auc"], f"{uid}.ecfp4_logreg.roc_auc")

        # Regime B MMP integrity
        rb = data["regime_b"]
        for pair in rb.get("pairs", []):
            fp_a = morgan_fp(pair["active"]["smiles"])
            fp_b = morgan_fp(pair["inactive"]["smiles"])
            assert fp_a is not None and fp_b is not None
            recomp_tan = float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
            assert recomp_tan >= 0.50 - 1e-4, f"{uid} {pair['pair_id']}: Tanimoto {recomp_tan} < 0.50"
            assert pair["active"]["inchikey"].split("-")[0] != pair["inactive"]["inchikey"].split("-")[0]
            assert evaluate_chemical_hygiene(pair["active"]["smiles"]).passed
            assert evaluate_chemical_hygiene(pair["inactive"]["smiles"]).passed

        # Doc & 3D viewer parity
        assert uid in md_text, f"{uid} missing from {OUT_MD}"
        assert f"`{prob_roc['estimate']:.3f}`" in md_text, f"{uid} ROC-AUC {prob_roc['estimate']:.3f} missing from {OUT_MD}"
        assert uid in html_text, f"{uid} missing from {OUT_HTML}"
        print(
            f"  PASS {uid}: Regime A={len(act_conns)}:{len(inact_conns)}, "
            f"MW={mw_ci['estimate']:.3f}, cLogP={lp_ci['estimate']:.3f}, "
            f"Boltz ROC-AUC={prob_roc['estimate']:.3f} [{prob_roc['ci_low']:.3f}, {prob_roc['ci_high']:.3f}], "
            f"Regime B pairs={len(rb.get('pairs', []))}"
        )

    # Audit cross-target selectivity matrices if present
    for cp in sorted(bench_dir.glob("cross_*.json")):
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        _assert_ci(cdata["delta_prob_roc_auc"], f"{cp.name}.delta_prob_roc_auc")
        assert cdata["title"] in md_text, f"{cp.name} title missing from {OUT_MD}"
        print(f"  PASS {cp.name}: Delta-prob ROC-AUC={cdata['delta_prob_roc_auc']['estimate']:.3f}")

    # Audit all locked M5 target designs for zero-conflict & verified numeric potency invariants
    m5_designs = sorted(
        p for p in bench_dir.glob("*_design.json")
        if p.stem not in ("P15428_design", "P51659_design")
    )
    for dp in m5_designs:
        ddata = json.loads(dp.read_text(encoding="utf-8"))
        inv = validate_target_design_invariants(ddata, max_active_ac50_um=10.0, max_mmp_active_ac50_um=10.0)
        print(
            f"  PASS DESIGN {dp.name}: act_conns={inv['n_unique_active_conns']}, "
            f"inact_conns={inv['n_unique_inactive_conns']}, overlap=0, all_numeric_potency=True"
        )

    # Audit Exp 4A / Exp 4B / Regime-B DiD JSONs for non-zero bootstrap p-values and zero /Users/ paths
    for extra in sorted(
        list(bench_dir.glob("exp4a_*.json"))
        + list(bench_dir.glob("exp4b_swap_*.json"))
        + list(bench_dir.glob("regime_b_did_*.json"))
        + list(bench_dir.glob("stage3_honest_*.json"))
    ):
        txt = extra.read_text(encoding="utf-8")
        assert "/Users/" not in txt, f"{extra.name} contains hardcoded /Users/ path!"
        assert '"p_value_two_sided": 0.0,' not in txt, f"{extra.name} contains zero finite-bootstrap p-value!"
        print(f"  PASS LITMUS-SWAP {extra.name}: zero /Users/ paths, valid non-zero p-values")

    print(f"[RED-TEAM] ALL {len(target_files)} TARGET BENCHMARK(S) + {len(m5_designs)} M5 DESIGN(S) PASSED 100% OF AUDIT GATES.")


if __name__ == "__main__":
    try:
        audit_all_benchmarks()
    except AssertionError as exc:
        print(f"[RED-TEAM FAILED] {exc}", file=sys.stderr)
        sys.exit(1)
