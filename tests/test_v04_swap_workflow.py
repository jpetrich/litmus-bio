"""Stage 4 tests for model-agnostic `litmus swap-plan` and `litmus score-swap` CLI & SDK."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import litmus_bio
from litmus_bio.audit.models import BatchTriageResult, FailedQueryRecord, TriageItemResult
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.benchmark.swap_workflow import (
    build_swap_manifest,
    compute_manifest_sha256,
    evaluate_paired_swap,
)
from litmus_bio.cli import app
from litmus_bio.config import resolve_benchmarks_dir


def _archived_exp4b_data(filename: str) -> dict:
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    return json.loads((bdir / filename).read_text(encoding="utf-8"))


def test_top_level_exports_include_swap_workflow() -> None:
    assert "build_swap_manifest" in litmus_bio.__all__
    assert "evaluate_paired_swap" in litmus_bio.__all__


@pytest.mark.parametrize(
    ("filename", "exp_int_auc", "exp_ctrl_auc", "exp_tp_065"),
    [
        ("exp4b_swap_Q96KQ7_vs_P15428.json", 0.8844, 0.5733, 0),
        ("exp4b_swap_O75164_vs_P15428.json", 0.8489, 0.3556, 0),
    ],
)
def test_score_swap_reproduces_archived_exp4b_and_calibration(
    filename: str, exp_int_auc: float, exp_ctrl_auc: float, exp_tp_065: int
) -> None:
    d = _archived_exp4b_data(filename)
    rows = d["regime_a"]["rows"]
    pairs = d["regime_b_did"]["pairs"]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": d["uniprot_id"]},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": [
            {
                "id": str(r["cid"]),
                "inchikey": r["inchikey"],
                "smiles": r["smiles"],
                "label": int(r["label"]),
            }
            for r in rows
        ],
        "close_analog_pairs": [
            {
                "pair_id": p["pair_id"],
                "active_id": str(p["active_cid"]),
                "active_inchikey": p["active_inchikey"],
                "inactive_id": str(p["inactive_cid"]),
                "inactive_inchikey": p["inactive_inchikey"],
                "tanimoto": p["tanimoto"],
                "cluster": "study_A" if idx < 5 else "study_B",
            }
            for idx, p in enumerate(pairs)
        ],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    preds = [
        {
            "inchikey": r["inchikey"],
            "score_intended": r["prob_intended"],
            "score_control": r["prob_control_15pgdh"],
        }
        for r in rows
    ]

    rep = evaluate_paired_swap(manifest, preds, higher_is_better=True, n_boot=400, n_perm=400)
    assert rep["intended_roc_auc"]["estimate"] == pytest.approx(exp_int_auc, abs=1e-4)
    assert rep["control_roc_auc"]["estimate"] == pytest.approx(exp_ctrl_auc, abs=1e-4)
    assert rep["paired_delta_auc"]["delta_a_minus_b"] == pytest.approx(exp_int_auc - exp_ctrl_auc, abs=1e-3)
    assert rep["paired_permutation_p_value"] is not None and rep["paired_permutation_p_value"] < 0.05

    fixed = {r["raw_cutoff"]: r for r in rep["calibration_table"]["fixed_thresholds"]}
    assert fixed[0.65]["tp_surviving"] == exp_tp_065
    # Z >= 1.5 calibrated cutoff rescues true positives where fixed 0.65 caught 0/15!
    z_rows = {r["z_cutoff"]: r for r in rep["calibration_table"]["z_calibrated_thresholds"]}
    assert z_rows[1.5]["tp_surviving"] > 0


def test_score_swap_reproduces_exp4a_15pgdh_vs_ldha() -> None:
    d = _archived_exp4b_data("exp4a_cofactor_control_P15428_vs_P00338_vs_Q13526.json")
    rows = d["rows"]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "P15428"},
        "control_target": {"uniprot_id": "P00338"},
        "candidates": [
            {
                "id": str(r["cid"]),
                "inchikey": r["inchikey"],
                "smiles": r["smiles"],
                "label": int(r["label_15pgdh"]),
            }
            for r in rows
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    preds = [
        {
            "inchikey": r["inchikey"],
            "score_intended": r["prob_holo_15pgdh_nad"],
            "score_control": r["prob_holo_ldha_nad"],
        }
        for r in rows
    ]
    rep = evaluate_paired_swap(manifest, preds, higher_is_better=True, n_boot=400, n_perm=400)
    assert rep["intended_roc_auc"]["estimate"] == pytest.approx(0.9556, abs=1e-4)
    assert rep["control_roc_auc"]["estimate"] == pytest.approx(0.4578, abs=1e-4)
    fixed = {r["raw_cutoff"]: r for r in rep["calibration_table"]["fixed_thresholds"]}
    assert fixed[0.65]["tp_surviving"] == 13


def test_score_swap_lower_is_better_vina_kcal_mol_and_tamper_detection(tmp_path: Path) -> None:
    # AutoDock Vina energies (more negative = better binder!)
    cands = [
        {"id": f"pos_{i}", "inchikey": f"POSKEY0000000{i}-UHFFFAOYSA-N", "smiles": "c1ccccc1", "label": 1, "group": "g1" if i < 3 else "g2"}
        for i in range(6)
    ] + [
        {"id": f"neg_{i}", "inchikey": f"NEGKEY0000000{i}-UHFFFAOYSA-N", "smiles": "CCCCCC", "label": 0, "group": "g1" if i < 3 else "g2"}
        for i in range(6)
    ]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7"},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": cands,
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    preds = [
        {"id": f"pos_{i}", "score_intended": -9.5 - 0.1 * i, "score_control": -6.2 - 0.1 * i}
        for i in range(6)
    ] + [
        {"id": f"neg_{i}", "score_intended": -6.1 - 0.1 * i, "score_control": -6.3 - 0.1 * i}
        for i in range(6)
    ]
    rep = evaluate_paired_swap(manifest, preds, higher_is_better=False, n_boot=300, n_perm=300)
    assert rep["score_direction"] == "lower_is_better"
    assert rep["intended_roc_auc"]["estimate"] == 1.0
    assert rep["paired_delta_auc"]["delta_a_minus_b"] > 0.3
    assert set(rep["group_breakdown"].keys()) == {"g1", "g2"}
    fixed = {r["raw_cutoff"]: r for r in rep["calibration_table"]["fixed_thresholds"]}
    assert fixed[-9.0]["tp_surviving"] == 6
    assert fixed[-9.0]["fp_passing"] == 0

    # Tampered manifest must be rejected!
    tampered = dict(manifest, status="ON_HOLD_FAILED_PREFLIGHT")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate_paired_swap(tampered, preds, higher_is_better=False)

    # CLI score-swap --lower-is-better --json produces pure JSON on stdout
    mpath = tmp_path / "manifest.json"
    ppath = tmp_path / "preds.csv"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    with ppath.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "score_intended", "score_control"])
        w.writeheader()
        w.writerows(preds)
    res = CliRunner().invoke(
        app,
        ["score-swap", "-m", str(mpath), "-p", str(ppath), "--lower-is-better", "--json"],
    )
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed["intended_roc_auc"]["estimate"] == 1.0


def test_swap_plan_blocks_dual_actives_rcsb_errors_and_shortcuts() -> None:
    d = _archived_exp4b_data("exp4b_swap_Q96KQ7_vs_P15428.json")
    cands = [
        {"id": str(r["cid"]), "smiles": r["smiles"], "label": int(r["label"])}
        for r in d["regime_a"]["rows"]
    ]

    # 1. Dual-active on control target must hold manifest ON_HOLD_FAILED_PREFLIGHT!
    fake_items = [
        TriageItemResult(
            row_index=idx,
            input_query=c["smiles"],
            verdict="CONFIRMED_ACTIVE" if idx == 0 else "KNOWN_INACTIVE",
            coverage_complete=True,
            direct_evidence_complete=True,
        )
        for idx, c in enumerate(cands)
    ]
    fake_batch = BatchTriageResult(uniprot_id="P15428", total=len(cands), items=fake_items)
    with (
        patch.object(sw, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(sw, "triage_compound_batch", return_value=fake_batch),
    ):
        m_dual = build_swap_manifest(cands, intended_uniprot="Q96KQ7", control_uniprot="P15428", n_boot=50)
    assert m_dual["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert m_dual["counts"]["n_dual_actives"] == 1
    assert any("dual-active" in r.lower() for r in m_dual["hold_reasons"])

    # 2. RCSB failure fails closed!
    with (
        patch.object(
            sw,
            "fetch_pdb_cocrystals_for_uniprot",
            return_value=([], 0, [FailedQueryRecord(source="rcsb_search", endpoint="Q96KQ7", error="HTTP 503")]),
        ),
        patch.object(
            sw,
            "triage_compound_batch",
            return_value=BatchTriageResult(
                uniprot_id="P15428",
                total=len(cands),
                items=[
                    TriageItemResult(row_index=i, input_query=c["smiles"], verdict="KNOWN_INACTIVE", coverage_complete=True, direct_evidence_complete=True)
                    for i, c in enumerate(cands)
                ],
            ),
        ),
    ):
        m_rcsb = build_swap_manifest(cands, intended_uniprot="Q96KQ7", control_uniprot="P15428", n_boot=50)
    assert m_rcsb["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert any("rcsb" in r.lower() for r in m_rcsb["hold_reasons"])

    # 3. Clean run approves manifest and signs SHA-256!
    clean_batch = BatchTriageResult(
        uniprot_id="P15428",
        total=len(cands),
        items=[
            TriageItemResult(row_index=i, input_query=c["smiles"], verdict="KNOWN_INACTIVE", coverage_complete=True, direct_evidence_complete=True)
            for i, c in enumerate(cands)
        ],
    )
    with (
        patch.object(sw, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(sw, "triage_compound_batch", return_value=clean_batch),
    ):
        m_ok = build_swap_manifest(cands, intended_uniprot="Q96KQ7", control_uniprot="P15428", n_boot=50)
    assert m_ok["status"] == "APPROVED_FOR_FOLDING", m_ok["hold_reasons"]
    assert m_ok["manifest_sha256"] == compute_manifest_sha256(m_ok)
