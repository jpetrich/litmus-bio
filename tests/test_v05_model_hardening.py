"""Offline regression tests for v0.5 backend contracts, output attribution, caching, and calibration."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.benchmark import runner as r
from litmus_bio.benchmark import swap_workflow as sw
from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.benchmark.backends.boltz2 import Boltz2Backend
from litmus_bio.benchmark.backends.chai1 import Chai1Backend
from litmus_bio.benchmark.backends.docking import VinaBackend
from litmus_bio.benchmark.backends.external import ExternalImportBackend
from litmus_bio.benchmark.backends.protenix import ProtenixBackend
from litmus_bio.cache import LitmusCache
from litmus_bio.config import resolve_benchmarks_dir


def _ik(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return Chem.MolToInchiKey(mol)


def _req(smiles: str, out_dir: Path, **kwargs: Any) -> PredictionRequest:
    return PredictionRequest(
        target_slug=kwargs.pop("target_slug", "toy"),
        target_hash=kwargs.pop("target_hash", "toy_hash"),
        protein_sequence=kwargs.pop("protein_sequence", "MCCNK"),
        inchikey=_ik(smiles),
        ligand_smiles=smiles,
        output_dir=out_dir,
        **kwargs,
    )


def _ehmt2_manifest() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bdir = resolve_benchmarks_dir()
    assert bdir is not None
    rows = json.loads((bdir / "exp4b_swap_Q96KQ7_vs_P15428.json").read_text(encoding="utf-8"))[
        "regime_a"
    ]["rows"]
    intended, _ = sw.resolve_target_for_swap("Q96KQ7")
    control, _ = sw.resolve_target_for_swap("P15428")
    assert intended is not None and control is not None
    candidates = [
        {
            "id": str(v["cid"]),
            "identifiers": {"cid": str(v["cid"])},
            "inchikey": v["inchikey"],
            "smiles": v["smiles"],
            "label": int(v["label"]),
        }
        for v in rows
    ]
    manifest: dict[str, Any] = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": intended,
        "control_target": control,
        "candidates": candidates,
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = sw.compute_manifest_sha256(manifest)
    return manifest, rows


class _StubExecutor:
    def __init__(self, handler: Any) -> None:
        self._handler = handler

    def is_available(self) -> bool:
        return True

    def run(self, cmd: list[str], **kwargs: Any) -> tuple[int, str, str, float, float]:
        _ = kwargs
        self._handler(cmd)
        return 0, "", "", 0.0, 10.0


def test_compare_cached_models_rejects_unresolved_uniprot(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "cache.db")
    for slug, smi, score in (("pin1-apo", "CCO", 0.25), ("15-pgdh-holo", "CCN", 0.75)):
        spec = r.load_target_spec(slug)
        cache.save_fold(
            {
                "target_slug": slug,
                "target_hash": spec["target_hash"],
                "inchikey": _ik(smi),
                "smiles": smi,
                "preset": "full",
                "model_version": "ext-v1",
                "backend_name": "external",
                "primary_score": score,
            }
        )
    known = r.compare_cached_models(uniprot_id="P15428", models=["ext-v1"], cache=cache)
    assert known["n_compounds"] == 1
    with pytest.raises(ValueError, match="Unresolved uniprot_id"):
        r.compare_cached_models(uniprot_id="P00533", models=["ext-v1"], cache=cache)


@pytest.mark.parametrize(
    "change",
    ["receptor_content", "center", "box", "backend_name", "timeout_retry", "oom_retry"],
)
def test_request_hash_cache_isolation_and_transient_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    cache = LitmusCache(tmp_path / "cache.db")
    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("MODEL A\n", encoding="utf-8")
    calls: list[tuple[str, Any, Any, str]] = []
    backend = VinaBackend()

    def _predict(req: PredictionRequest) -> PredictionResult:
        calls.append((receptor.read_text(encoding="utf-8"), req.pocket_center, req.pocket_box_size, backend.name))
        if len(calls) == 1:
            if change == "timeout_retry":
                raise TimeoutError("subprocess timeout")
            if change == "oom_retry":
                raise RuntimeError("CUDA error: out of memory")
        pose = tmp_path / f"pose_{len(calls)}.sdf"
        Chem.MolToMolFile(Chem.MolFromSmiles("CCO"), str(pose))
        return PredictionResult(
            target_hash=req.target_hash,
            inchikey=req.inchikey,
            backend=backend.name,
            model_version=backend.model_version,
            preset=req.preset,
            pose_path=pose,
            primary_score=-5.5 if len(calls) == 1 else -9.2,
            primary_score_key="vina_affinity_kcal",
            score_direction="lower_is_better",
        )

    monkeypatch.setattr(backend, "predict", _predict)
    spec = r.load_target_spec("pin1-apo")
    base_args: dict[str, Any] = {
        "target_slug": "pin1-apo",
        "target_hash": spec["target_hash"],
        "sequence": spec["sequence"],
        "inchikey": _ik("CCO"),
        "canonical_smiles": "CCO",
        "receptor_path": receptor,
        "pocket_center": (0.0, 0.0, 0.0),
        "pocket_box_size": (20.0, 20.0, 20.0),
        "backend": backend,
        "cache": cache,
    }
    first = r.predict_or_reuse_complex(**base_args)
    if change not in ("timeout_retry", "oom_retry"):
        assert first["primary_score"] == pytest.approx(-5.5)
        assert r.predict_or_reuse_complex(**base_args)["execution_status"] == "reused_cache"
    else:
        assert first["execution_status"] == "failed"

    second_args = dict(base_args)
    if change == "receptor_content":
        receptor.write_text("MODEL B\n", encoding="utf-8")
    elif change == "center":
        second_args["pocket_center"] = (50.0, 50.0, 50.0)
    elif change == "box":
        second_args["pocket_box_size"] = (32.0, 32.0, 32.0)
    elif change == "backend_name":
        backend.name = "alt-vina"

    second = r.predict_or_reuse_complex(**second_args)
    assert len(calls) == 2
    assert second["primary_score"] == pytest.approx(-9.2)

    # First variant remains preserved and retrievable when switching back.
    if change not in ("timeout_retry", "oom_retry"):
        if change == "receptor_content":
            receptor.write_text("MODEL A\n", encoding="utf-8")
        elif change == "backend_name":
            backend.name = "vina"
        reused_first = r.predict_or_reuse_complex(**base_args)
        assert reused_first["execution_status"] == "reused_cache"
        assert reused_first["primary_score"] == pytest.approx(-5.5)
        assert len(calls) == 2


def test_permanent_failure_cached_and_legacy_fallback_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    db_path = tmp_path / "legacy.db"
    spec = r.load_target_spec("pin1-apo")
    ik = _ik("CCO")
    pose = tmp_path / "legacy.cif"
    pose.write_text("data_legacy\n#\n", encoding="utf-8")

    with sqlite3.connect(db_path) as con:
        con.execute(
            """
            CREATE TABLE benchmark_folds (
                target_slug TEXT NOT NULL,
                target_hash TEXT NOT NULL,
                inchikey TEXT NOT NULL,
                model_version TEXT NOT NULL,
                preset TEXT NOT NULL,
                smiles TEXT NOT NULL,
                cif_path TEXT,
                affinity_probability REAL,
                affinity_pred_value REAL,
                iptm REAL,
                plddt_ligand REAL,
                strain_local_kcal REAL,
                strain_global_kcal REAL,
                geometry_json TEXT,
                confidence_json TEXT,
                wall_clock_sec REAL,
                peak_rss_mb REAL,
                source_db TEXT NOT NULL DEFAULT 'litmus_bio',
                run_id TEXT,
                first_folded_at_utc TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY (target_hash, inchikey, model_version, preset)
            )
            """
        )
        con.execute(
            """
            INSERT INTO benchmark_folds (
                target_slug, target_hash, inchikey, model_version, preset, smiles,
                cif_path, affinity_probability, created_at
            ) VALUES (?, ?, ?, 'boltz-2.2.1', 'full', 'CCO', ?, 0.77, '2026-01-01T00:00:00+00:00')
            """,
            ("pin1-apo", spec["target_hash"], ik, str(pose)),
        )

    cache = LitmusCache(db_path)
    # Legacy row has NULL request_hash and NULL backend_name; valid for Boltz-2 without docking args.
    hit = cache.get_cached_fold(
        target_hash=spec["target_hash"],
        inchikey=ik,
        model_version="boltz-2.2.1",
        preset="full",
        backend_name="boltz2",
        request_hash="abc123",
        allow_legacy_fallback=True,
    )
    assert hit is not None and hit["affinity_probability"] == pytest.approx(0.77)

    # Must NOT satisfy a different backend or docking request.
    assert (
        cache.get_cached_fold(
            target_hash=spec["target_hash"],
            inchikey=ik,
            model_version="boltz-2.2.1",
            preset="full",
            backend_name="vina",
            request_hash="abc123",
            allow_legacy_fallback=False,
        )
        is None
    )
    assert (
        cache.get_cached_fold(
            target_hash=spec["target_hash"],
            inchikey=ik,
            model_version="boltz-2.2.1",
            preset="full",
            backend_name="boltz2",
            request_hash="abc123",
            allow_legacy_fallback=False,
        )
        is None
    )

    # Permanent ValueError is cached so retries skip re-executing the backend.
    calls = 0

    class _PermFailBackend:
        name = "vina"
        model_version = "vina-perm-test"
        capabilities = BackendCapabilities(
            default_primary_score="vina_affinity_kcal",
            score_direction="lower_is_better",
            supported_pose_formats=["sdf"],
        )

        def is_available(self) -> bool:
            return True

        def predict(self, request: PredictionRequest) -> PredictionResult:
            nonlocal calls
            calls += 1
            raise ValueError("invalid ligand valence")

        def predict_batch(self, requests: Any) -> list[PredictionResult]:
            return [self.predict(req) for req in requests]

    stub = _PermFailBackend()
    rec1 = r.predict_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash=spec["target_hash"],
        sequence=spec["sequence"],
        inchikey=ik,
        canonical_smiles="CCO",
        backend=stub,
        cache=cache,
    )
    rec2 = r.predict_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash=spec["target_hash"],
        sequence=spec["sequence"],
        inchikey=ik,
        canonical_smiles="CCO",
        backend=stub,
        cache=cache,
    )
    assert rec1["execution_status"] == "failed"
    assert rec2["execution_status"] == "failed"
    assert rec2["was_cached_in_this_invocation"] is True
    assert calls == 1


def test_explicit_apo_target_hash_check_and_uniprot_sequence_propagation(tmp_path: Path) -> None:
    signed, err = sw.resolve_target_for_swap("P15428", cofactors=[])
    assert err is None and signed is not None and signed["cofactors"] == []
    actual = r._resolve_manifest_target_inputs(signed, "intended")
    recomputed = r.compute_target_hash(
        target_slug=actual["target_slug"],
        sequence=actual["sequence"],
        cofactors=actual["cofactors"],
    )
    assert actual["cofactors"] == []
    assert recomputed == actual["target_hash"]

    # Tampered SHA-256 hash paired with conflicting cofactors must fail closed.
    holo, _ = sw.resolve_target_for_swap("P15428")
    assert holo is not None
    bad_meta = dict(signed, target_hash=holo["target_hash"])
    with pytest.raises(ValueError, match="Target hash mismatch"):
        r._resolve_manifest_target_inputs(bad_meta, "intended")

    # Unbundled UniProt target keeps sequence on resolved target metadata and cache fallback.
    cache = LitmusCache(tmp_path / "uniprot.db")
    cache.set_json(
        "uniprot_swap_target_v1",
        "uniprot_seq_v1:P00533",
        {"sequence": "MCCNK", "target_name": "synthetic-egfr"},
    )
    unbundled, u_err = sw.resolve_target_for_swap("P00533", cache=cache)
    assert u_err is None and unbundled is not None
    resolved = r._resolve_manifest_target_inputs(unbundled, "intended")
    assert resolved["sequence"] == "MCCNK"
    stripped = {k: v for k, v in unbundled.items() if k != "sequence"}
    recovered = r._resolve_manifest_target_inputs(stripped, "intended", cache=cache)
    assert recovered["sequence"] == "MCCNK"


@pytest.mark.parametrize(
    "mode",
    ["clean", "swapped_slug", "wrong_cid", "wrong_id", "unknown_id", "mixed_scales", "disagree_arms"],
)
def test_external_provenance_and_mixed_arm_orientations(tmp_path: Path, mode: str) -> None:
    manifest, rows = _ehmt2_manifest()
    int_t, ctrl_t = manifest["intended_target"], manifest["control_target"]
    backends: list[ExternalImportBackend] = []

    for i, target in enumerate((int_t, ctrl_t)):
        path = tmp_path / f"arm_{i}.csv"
        lower = mode == "mixed_scales" and i == 1
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "pubchem_cid", "target_slug", "uniprot_id", "inchikey", "score"])
            for j, row in enumerate(rows):
                cid = str(row["cid"])
                shifted_cid = str(rows[(j + 15) % len(rows)]["cid"])
                score = float(row["prob_control_15pgdh" if i else "prob_intended"])
                if lower:
                    score = -score
                if mode in ("wrong_cid", "wrong_id", "unknown_id"):
                    score = float(
                        rows[(j + 15) % len(rows)]["prob_control_15pgdh" if i else "prob_intended"]
                    )
                slug = (int_t if i else ctrl_t)["target_slug"] if mode == "swapped_slug" else target["target_slug"]
                row_id = cid
                row_cid = cid
                if mode == "wrong_id":
                    row_id = shifted_cid
                elif mode == "unknown_id":
                    row_id = f"NO_SUCH_{j}"
                elif mode == "wrong_cid" or (mode == "disagree_arms" and i == 1):
                    row_cid = shifted_cid
                w.writerow([row_id, row_cid, slug, target["uniprot_id"], row["inchikey"], score])
        backends.append(
            ExternalImportBackend(
                scores_path=path,
                model_version="ext-hardening",
                score_direction="lower" if lower else "higher",
            )
        )

    if mode == "swapped_slug":
        merged = tmp_path / "merged.csv"
        merged.write_text(
            (tmp_path / "arm_0.csv").read_text(encoding="utf-8")
            + (tmp_path / "arm_1.csv").read_text(encoding="utf-8").split("\n", 1)[1],
            encoding="utf-8",
        )
        shared = ExternalImportBackend(scores_path=merged, model_version="ext-hardening")
        backends = [shared, shared]

    out_csv = tmp_path / "paired.csv"
    if mode in ("clean", "mixed_scales"):
        rep = r.run_swap_manifest_with_backend(
            manifest,
            backend=backends[0],
            control_backend=backends[1],
            output_predictions_csv=out_csv,
            cache=LitmusCache(tmp_path / "cache.db"),
            score=True,
            n_boot=20,
            n_perm=20,
        )
        assert rep["swap_evaluation"]["paired_delta_auc"]["delta_a_minus_b"] == pytest.approx(
            0.3111, abs=0.001
        )
        first_pred = rep["predictions"][0]
        assert first_pred["cid"] == str(rows[0]["cid"])
        assert first_pred["source_row_intended"] == 1
        assert first_pred["source_row_control"] == 1
        assert out_csv.is_file()
        if mode == "mixed_scales":
            assert rep["score_direction"] == "mixed"
            assert rep["swap_evaluation"]["score_direction"] == "mixed"
            assert rep["swap_evaluation"]["score_direction_intended"] == "higher_is_better"
            assert rep["swap_evaluation"]["score_direction_control"] == "lower_is_better"
    else:
        with pytest.raises(ValueError):
            r.run_swap_manifest_with_backend(
                manifest,
                backend=backends[0],
                control_backend=backends[1],
                cache=LitmusCache(tmp_path / "cache.db"),
                score=False,
            )


def test_cli_external_rejects_shifted_pubchem_cid_and_direct_scorer_checks_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cli_cache"))
    manifest, rows = _ehmt2_manifest()
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    table = tmp_path / "table.csv"
    with table.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "pubchem_cid", "uniprot_id", "inchikey", "score"])
        for uid, col in (("Q96KQ7", "prob_intended"), ("P15428", "prob_control_15pgdh")):
            for j, row in enumerate(rows):
                shifted = rows[(j + 15) % len(rows)]
                w.writerow([row["cid"], shifted["cid"], uid, row["inchikey"], shifted[col]])

    res = CliRunner().invoke(
        cli.app,
        [
            "benchmark",
            "run",
            "--backend",
            "external",
            "--model-version",
            "ext-cli-test",
            "--manifest",
            str(mpath),
            "--scores-csv",
            str(table),
            "--score",
            "--json",
        ],
    )
    assert res.exit_code != 0

    direct_bad_id = [
        {
            "id": f"UNKNOWN_{j}",
            "pubchem_cid": str(row["cid"]),
            "inchikey": row["inchikey"],
            "score_intended": row["prob_intended"],
            "score_control": row["prob_control_15pgdh"],
        }
        for j, row in enumerate(rows)
    ]
    with pytest.raises(ValueError, match="contradict"):
        sw.evaluate_paired_swap(manifest, direct_bad_id, n_boot=20, n_perm=20)


def test_boltz_protenix_chai_strict_output_attribution_and_no_iptm_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boltz_missing_job(cmd: list[str]) -> None:
        inp = Path(cmd[2])
        out = Path(cmd[cmd.index("--out_dir") + 1])
        first_stem = min(inp.glob("*.yaml")).stem
        (out / f"{first_stem}_model_0.cif").write_text("data_first\n", encoding="utf-8")
        (out / f"confidence_{first_stem}_model_0.json").write_text('{"iptm": 0.93}', encoding="utf-8")
        (out / f"affinity_{first_stem}.json").write_text(
            '{"affinity_probability_binary": 0.81}', encoding="utf-8"
        )

    boltz_job = Boltz2Backend(boltz_bin=Path(__file__), executor=_StubExecutor(_boltz_missing_job))
    b_replies = boltz_job.predict_batch([_req("CCO", tmp_path / "b1"), _req("CCN", tmp_path / "b1")])
    assert b_replies[0].primary_score == pytest.approx(0.81)
    assert b_replies[1].pose_path is None
    assert b_replies[1].primary_score is None
    assert b_replies[1].primary_score_key == "affinity_probability"

    def _boltz_missing_score(cmd: list[str]) -> None:
        inp = Path(cmd[2])
        out = Path(cmd[cmd.index("--out_dir") + 1])
        jobs = sorted(inp.glob("*.yaml")) if inp.is_dir() else [inp]
        for j, path in enumerate(jobs):
            st = path.stem
            (out / f"{st}_model_0.cif").write_text("data_pose\n", encoding="utf-8")
            (out / f"confidence_{st}_model_0.json").write_text('{"iptm": 0.93}', encoding="utf-8")
            if j == 0 and len(jobs) > 1:
                (out / f"affinity_{st}.json").write_text(
                    '{"affinity_probability_binary": 0.81}', encoding="utf-8"
                )

    boltz_score = Boltz2Backend(
        boltz_bin=Path(__file__), executor=_StubExecutor(_boltz_missing_score)
    )
    bs_replies = boltz_score.predict_batch([_req("CCO", tmp_path / "b2"), _req("CCN", tmp_path / "b2")])
    assert bs_replies[0].primary_score == pytest.approx(0.81)
    assert bs_replies[1].pose_path is not None
    assert bs_replies[1].primary_score is None
    assert bs_replies[1].primary_score_key == "affinity_probability"
    assert bs_replies[1].iptm == pytest.approx(0.93)
    assert bs_replies[1].scores["iptm"] == pytest.approx(0.93)

    # Runner must mark iptm-only Boltz-2 outputs as failed and refuse to score affinity_probability.
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "BOLTZ_OUT_ROOT", tmp_path / "old")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    monkeypatch.setattr(r, "default_msa_path", lambda *a: tmp_path / "unused.a3m")
    monkeypatch.setattr(r, "_evaluate_pose_geometry_safe", lambda *a, **kw: ({}, None, None, None))
    cands = [
        {"id": str(i), "inchikey": _ik(sm), "smiles": sm, "label": i % 2}
        for i, sm in enumerate(("CCO", "CCN", "CCC", "CCCN"))
    ]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7"},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": cands,
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = sw.compute_manifest_sha256(manifest)
    run_res = r.run_swap_manifest_with_backend(
        manifest,
        backend=boltz_score,
        cache=LitmusCache(tmp_path / "iptm_guard.db"),
        score=False,
    )
    assert run_res["execution_counts"]["n_failed"] == 8
    assert all(p["score_intended"] is None for p in run_res["predictions"])

    # Protenix batch missing second job must not copy job 0 from shared out_dir.
    def _protenix_first_only(cmd: list[str]) -> None:
        job = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text(encoding="utf-8"))[0]["name"]
        out = Path(cmd[cmd.index("--out_dir") + 1])
        d = out / job
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{job}_sample_0.cif").write_text("data_p0\n", encoding="utf-8")
        (d / f"{job}_summary_confidence_0.json").write_text('{"ranking_score": 0.77}', encoding="utf-8")

    protenix = ProtenixBackend(
        protenix_bin=Path(__file__), executor=_StubExecutor(_protenix_first_only)
    )
    p_replies = protenix.predict_batch([_req("CCO", tmp_path / "p1"), _req("CCN", tmp_path / "p1")])
    assert p_replies[0].primary_score == pytest.approx(0.77)
    assert p_replies[1].pose_path is None
    assert p_replies[1].primary_score is None

    # Chai-1 must fail closed if pred.model_idx_0.cif is missing even when model_idx_1 exists.
    def _chai_wrong_idx(cmd: list[str]) -> None:
        out = Path(cmd[3])
        (out / "pred.model_idx_1.cif").write_text("data_wrong\n", encoding="utf-8")

    chai = Chai1Backend(chai_bin=Path(__file__), executor=_StubExecutor(_chai_wrong_idx))
    with pytest.raises(RuntimeError, match="pred.model_idx_0.cif"):
        chai.predict(_req("CCO", tmp_path / "c1"))

    # Stub backend returning mismatched primary_score_key must be marked failed by runner.
    class _WrongKeyBackend:
        name = "custom_stub"
        model_version = "stub-1"
        capabilities = BackendCapabilities(
            default_primary_score="affinity_probability",
            score_direction="higher_is_better",
            supported_pose_formats=["cif"],
        )

        def is_available(self) -> bool:
            return True

        def predict(self, request: PredictionRequest) -> PredictionResult:
            return PredictionResult(
                target_hash=request.target_hash,
                inchikey=request.inchikey,
                backend=self.name,
                model_version=self.model_version,
                preset=request.preset,
                primary_score=0.9,
                primary_score_key="iptm",
            )

        def predict_batch(self, requests: Any) -> list[PredictionResult]:
            return [self.predict(req) for req in requests]

    wk_rec = r.fold_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash=r.load_target_spec("pin1-apo")["target_hash"],
        sequence=r.load_target_spec("pin1-apo")["sequence"],
        inchikey=_ik("CCO"),
        canonical_smiles="CCO",
        backend=_WrongKeyBackend(),
        cache=LitmusCache(tmp_path / "wk.db"),
    )
    assert wk_rec["execution_status"] == "failed"
    assert wk_rec["primary_score"] is None


def test_oos_rejected_rows_and_zero_variance_decoys() -> None:
    manifest, rows = _ehmt2_manifest()
    preds = [
        {
            "inchikey": row["inchikey"],
            "score_intended": row["prob_intended"],
            "score_control": row["prob_control_15pgdh"],
        }
        for row in rows
    ]
    clean_deck = [
        {
            "smiles": "C" * (1 + i // 10) + "OC(=O)" + "C" * (1 + i % 10),
            "score_intended": 0.01 * i,
            "score_control": 0.5 + 0.0005 * i,
        }
        for i in range(1, 51)
    ]
    base_rep = sw.evaluate_paired_swap(
        manifest, preds, calibration_decoys=clean_deck, n_boot=20, n_perm=20
    )
    polluted = clean_deck + [
        {"inchikey": rows[0]["inchikey"], "score_intended": 0.5},
        {"smiles": clean_deck[0]["smiles"], "score_intended": clean_deck[0]["score_intended"]},
    ]
    pol_rep = sw.evaluate_paired_swap(
        manifest, preds, calibration_decoys=polluted, n_boot=20, n_perm=20
    )
    base_z = base_rep["paralog_selectivity_delta_z"]
    pol_z = pol_rep["paralog_selectivity_delta_z"]
    assert pol_z["z_control_calibration_source"] == "out_of_sample_decoy_deck"
    assert pol_z["active_median_linear_delta_z"] == base_z["active_median_linear_delta_z"]
    assert pol_z["linear_delta_z_roc_auc"]["estimate"] == base_z["linear_delta_z_roc_auc"]["estimate"]

    const_deck = [
        {
            "smiles": "C" * (1 + i // 10) + "OC(=O)" + "C" * (1 + i % 10),
            "score_intended": 0.05,
            "score_control": 0.5 + 0.0005 * i,
        }
        for i in range(1, 51)
    ]
    const_rep = sw.evaluate_paired_swap(
        manifest, preds, calibration_decoys=const_deck, n_boot=20, n_perm=20
    )
    z_rows = const_rep["calibration_table"]["z_calibrated_thresholds"]
    assert z_rows
    for row in z_rows:
        assert row["implied_raw_cutoff"] is None
        assert row["tp_surviving"] is None
        assert row["fp_passing"] is None
        assert row["tpr"] is None
        assert row["fpr"] is None
        assert row["panel_fp_passing"] is None
        assert row["panel_fpr"] is None


def test_variant_pose_directories_are_isolated_for_fixed_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    cache = LitmusCache(tmp_path / "variants.db")
    receptor = tmp_path / "rec.pdbqt"
    receptor.write_text("RECEPTOR A\n", encoding="utf-8")
    spec = r.load_target_spec("pin1-apo")
    ik = _ik("CCO")
    backend = VinaBackend()
    calls: list[tuple[float, float, float]] = []

    def _predict_fixed_name(req: PredictionRequest) -> PredictionResult:
        assert req.pocket_center is not None
        calls.append(req.pocket_center)
        run_dir = req.output_dir / f"{req.target_slug}_{req.inchikey}_{req.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        pose_path = run_dir / f"{req.target_slug}_{req.inchikey[:14]}_vina.sdf"
        pose_path.write_text(f"POSE_FOR_CENTER_{req.pocket_center}\n", encoding="utf-8")
        return PredictionResult(
            target_hash=req.target_hash,
            inchikey=req.inchikey,
            backend=backend.name,
            model_version=backend.model_version,
            preset=req.preset,
            pose_path=pose_path,
            primary_score=-6.0 if len(calls) == 1 else -9.0,
            primary_score_key="vina_affinity_kcal",
            score_direction="lower_is_better",
        )

    monkeypatch.setattr(backend, "predict", _predict_fixed_name)
    base_args: dict[str, Any] = {
        "target_slug": "pin1-apo",
        "target_hash": spec["target_hash"],
        "sequence": spec["sequence"],
        "inchikey": ik,
        "canonical_smiles": "CCO",
        "receptor_path": receptor,
        "pocket_box_size": (20.0, 20.0, 20.0),
        "backend": backend,
        "cache": cache,
    }
    first = r.predict_or_reuse_complex(**base_args, pocket_center=(1.0, 0.0, 0.0))
    second = r.predict_or_reuse_complex(**base_args, pocket_center=(9.0, 0.0, 0.0))
    reused_first = r.predict_or_reuse_complex(**base_args, pocket_center=(1.0, 0.0, 0.0))

    assert len(calls) == 2
    assert first["pose_path"] != second["pose_path"]
    assert reused_first["execution_status"] == "reused_cache"
    assert reused_first["primary_score"] == pytest.approx(-6.0)
    assert reused_first["pose_path"] == first["pose_path"]
    assert Path(reused_first["pose_path"]).read_text(encoding="utf-8") == (
        "POSE_FOR_CENTER_(1.0, 0.0, 0.0)\n"
    )
    assert Path(second["pose_path"]).read_text(encoding="utf-8") == (
        "POSE_FOR_CENTER_(9.0, 0.0, 0.0)\n"
    )


def test_environment_and_kill_failures_are_not_sticky_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "BOLTZ_OUT_ROOT", tmp_path / "old")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    spec = r.load_target_spec("pin1-apo")
    ik = _ik("CCO")
    cache = LitmusCache(tmp_path / "env_fail.db")

    missing_boltz = Boltz2Backend(venv_dir=tmp_path / "nonexistent_venv")
    rec1 = r.predict_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash=spec["target_hash"],
        sequence=spec["sequence"],
        inchikey=ik,
        canonical_smiles="CCO",
        backend=missing_boltz,
        cache=cache,
    )
    rec2 = r.predict_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash=spec["target_hash"],
        sequence=spec["sequence"],
        inchikey=ik,
        canonical_smiles="CCO",
        backend=missing_boltz,
        cache=cache,
    )
    assert rec1["execution_status"] == "failed"
    assert rec1["transient_failure"] is True
    assert rec2["execution_status"] == "failed"
    assert not rec2.get("was_cached_in_this_invocation")

    assert r._is_transient_prediction_error(FileNotFoundError("binary missing")) is True
    assert r._is_transient_prediction_error(OSError(errno.ENOSPC, "no space left")) is True
    assert r._is_transient_prediction_error(OSError(errno.EIO, "i/o error")) is True
    assert r._is_transient_prediction_error(OSError(errno.EACCES, "permission denied")) is True
    assert r._is_transient_prediction_error(OSError(errno.EMFILE, "too many open files")) is True
    assert r._is_transient_prediction_error(RuntimeError("Boltz-2 exited with code 137.")) is True
    assert r._is_transient_prediction_error(RuntimeError("Process exited with code -9.")) is True
    assert r._is_transient_prediction_error(RuntimeError("Killed")) is True
    assert r._is_transient_prediction_error(ValueError("invalid ligand valence")) is False


def test_boltz_single_predict_scopes_stem_and_disk_recovery_checks_request_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _write_stale_and_expected(cmd: list[str]) -> None:
        inp = Path(cmd[2])
        out = Path(cmd[cmd.index("--out_dir") + 1])
        stem = inp.stem
        # Write a stale file that sorts earlier alphabetically than the real stem.
        (out / "aaa_stale_model_0.cif").write_text("data_stale\n", encoding="utf-8")
        (out / "confidence_aaa_stale_model_0.json").write_text('{"iptm": 0.11}', encoding="utf-8")
        (out / "affinity_aaa_stale.json").write_text(
            '{"affinity_probability_binary": 0.05}', encoding="utf-8"
        )
        (out / f"{stem}_model_0.cif").write_text("data_expected\n", encoding="utf-8")
        (out / f"confidence_{stem}_model_0.json").write_text('{"iptm": 0.88}', encoding="utf-8")
        (out / f"affinity_{stem}.json").write_text(
            '{"affinity_probability_binary": 0.91}', encoding="utf-8"
        )

    boltz = Boltz2Backend(boltz_bin=Path(__file__), executor=_StubExecutor(_write_stale_and_expected))
    res = boltz.predict(_req("CCO", tmp_path / "single"))
    assert res.primary_score == pytest.approx(0.91)
    assert res.pose_path is not None and "aaa_stale" not in res.pose_path.name

    # Disk recovery rejects mismatched request_hash and accepts matching request_hash.
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "BOLTZ_OUT_ROOT", tmp_path / "old")
    ik = _ik("CCO")
    run_dir = tmp_path / "runs" / "boltz2" / "aaaa111122223333" / f"pin1-apo_{ik}_full"
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "pin1_model_0.cif").write_text("data_ok\n", encoding="utf-8")
    (out_dir / "confidence_pin1_model_0.json").write_text('{"iptm": 0.8}', encoding="utf-8")
    (out_dir / "affinity_pin1.json").write_text(
        '{"affinity_probability_binary": 0.72}', encoding="utf-8"
    )
    (run_dir / "litmus_provenance.json").write_text(
        json.dumps(
            {
                "target_slug": "pin1-apo",
                "target_hash": "th_pin1",
                "inchikey": ik,
                "canonical_smiles": "CCO",
                "model_version": "boltz-2.2.1",
                "preset": "full",
                "request_hash": "aaaa1111222233334444555566667777",
            }
        ),
        encoding="utf-8",
    )
    assert (
        r._recover_disk_boltz_output(
            target_slug="pin1-apo",
            target_hash="th_pin1",
            inchikey=ik,
            canonical_smiles="CCO",
            model_version="boltz-2.2.1",
            preset="full",
            binder_chain_index=1,
            request_hash="bbbb1111222233334444555566667777",
            allow_legacy_fallback=False,
        )
        is None
    )
    ok = r._recover_disk_boltz_output(
        target_slug="pin1-apo",
        target_hash="th_pin1",
        inchikey=ik,
        canonical_smiles="CCO",
        model_version="boltz-2.2.1",
        preset="full",
        binder_chain_index=1,
        request_hash="aaaa1111222233334444555566667777",
        allow_legacy_fallback=False,
    )
    assert ok is not None and ok["primary_score"] == pytest.approx(0.72)



_ENANTIOMER_LEFT = "C[C@H](O)C(=O)O"
_ENANTIOMER_RIGHT = "C[C@@H](O)C(=O)O"


@pytest.mark.parametrize(
    "supplied",
    [
        _ENANTIOMER_LEFT,
        _ENANTIOMER_RIGHT,
        "C1CCC",
        f"{_ENANTIOMER_LEFT}.{_ENANTIOMER_RIGHT}",
        "CCCc1ccccc1.Cc1ccc(=O)n(-c2ccccc2)c1",
    ],
    ids=["clean", "opposite", "invalid", "stereo-mixture", "unrelated-mixture"],
)
def test_evaluate_paired_swap_validates_smiles_before_id_join(supplied: str) -> None:
    candidates = [
        {"id": f"m{i}", "inchikey": _ik(s), "smiles": s, "label": int(i < 2)}
        for i, s in enumerate([_ENANTIOMER_LEFT, "CCN", "CCO", "CCCO"])
    ]
    manifest: dict[str, Any] = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "candidates": candidates,
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = sw.compute_manifest_sha256(manifest)
    rows = [
        {
            "id": c["id"],
            "smiles": c["smiles"],
            "score_intended": 0.9 - i * 0.2,
            "score_control": 0.2 + i * 0.1,
        }
        for i, c in enumerate(candidates)
    ]
    rows[0]["smiles"] = supplied
    if supplied == _ENANTIOMER_LEFT:
        report = sw.evaluate_paired_swap(manifest, rows, n_boot=10, n_perm=10)
        assert report["counts"]["n_matched"] == 4
    else:
        with pytest.raises(ValueError):
            sw.evaluate_paired_swap(manifest, rows, n_boot=10, n_perm=10)

    # Omitted structure columns still join cleanly by id/inchikey.
    omitted_rows = [
        {
            "id": c["id"],
            "inchikey": c["inchikey"],
            "score_intended": 0.9 - i * 0.2,
            "score_control": 0.2 + i * 0.1,
        }
        for i, c in enumerate(candidates)
    ]
    omitted_rep = sw.evaluate_paired_swap(manifest, omitted_rows, n_boot=10, n_perm=10)
    assert omitted_rep["counts"]["n_matched"] == 4


def test_cli_score_swap_mixture_and_pure_shift_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cli_cache"))
    manifest, rows = _ehmt2_manifest()
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    for variant in ("clean", "pure_shift", "mixture_shift"):
        scores_csv = tmp_path / f"{variant}.csv"
        with scores_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "smiles", "score_intended", "score_control"])
            for j, row in enumerate(rows):
                src = rows[(j + (0 if variant == "clean" else 15)) % len(rows)]
                smi = str(src["smiles"])
                if variant == "mixture_shift":
                    smi = f"{smi}.Cc1ccc(=O)n(-c2ccccc2)c1"
                w.writerow([row["cid"], smi, src["prob_intended"], src["prob_control_15pgdh"]])

        res = CliRunner().invoke(
            cli.app,
            [
                "score-swap",
                "--manifest",
                str(mpath),
                "--predictions",
                str(scores_csv),
                "--json",
            ],
        )
        if variant == "clean":
            assert res.exit_code == 0, res.output
            obj = json.loads(res.stdout)
            assert obj["paired_delta_auc"]["delta_a_minus_b"] == pytest.approx(0.3111, abs=0.001)
            assert obj["exploratory_only"] is False
        else:
            assert res.exit_code == 2


@pytest.mark.parametrize(
    "mode",
    ["identical", "blank-control", "all-blank-control", "conflicting-control", "conflicting-intended"],
)
def test_oos_decoy_duplicate_reconciliation_order_invariant(mode: str) -> None:
    manifest, rows = _ehmt2_manifest()
    preds = [
        {
            "inchikey": v["inchikey"],
            "score_intended": v["prob_intended"],
            "score_control": v["prob_control_15pgdh"],
        }
        for v in rows
    ]
    deck = [
        {
            "smiles": "C" * (1 + i // 10) + "OC(=O)" + "C" * (1 + i % 10),
            "score_intended": 0.01 * i,
            "score_control": 0.5 + 0.0005 * i,
        }
        for i in range(1, 51)
    ]
    if mode == "all-blank-control":
        deck[0] = {k: v for k, v in deck[0].items() if k != "score_control"}
    extra = dict(deck[0])
    if mode in ("blank-control", "all-blank-control"):
        extra.pop("score_control", None)
    elif mode == "conflicting-control":
        extra["score_control"] = 0.01
    elif mode == "conflicting-intended":
        extra["score_intended"] = 0.99

    def _run(decoys: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
        rep = sw.evaluate_paired_swap(
            manifest, preds, calibration_decoys=decoys, n_boot=10, n_perm=10
        )
        cal = rep["paralog_selectivity_delta_z"]
        return (
            cal["z_control_calibration_source"],
            cal["linear_delta_z_roc_auc"]["estimate"],
            cal["active_median_linear_delta_z"],
        )

    if mode in ("conflicting-control", "conflicting-intended"):
        with pytest.raises(ValueError, match="Conflicting duplicate calibration decoy"):
            _run([extra, *deck])
        with pytest.raises(ValueError, match="Conflicting duplicate calibration decoy"):
            _run([*deck, extra])
    else:
        first = _run([extra, *deck])
        last = _run([*deck, extra])
        reversed_order = _run(list(reversed([extra, *deck])))
        assert first == last == reversed_order
        if mode == "all-blank-control":
            assert first[0] == "in_sample_panel_inactives"
        else:
            assert first[0] == "out_of_sample_decoy_deck"


@pytest.mark.parametrize("backend_kind", ["boltz2", "protenix"])
@pytest.mark.parametrize("reuse", [False, True], ids=["fresh", "same-folder"])
def test_batch_isolation_and_full_inchikey_prevent_enantiomer_inheritance(
    tmp_path: Path, backend_kind: str, reuse: bool
) -> None:
    import yaml

    assert _ik(_ENANTIOMER_LEFT)[:14] == _ik(_ENANTIOMER_RIGHT)[:14]
    assert _ik(_ENANTIOMER_LEFT) != _ik(_ENANTIOMER_RIGHT)
    omit_second = False
    seen_names: list[str] = []
    seen_out_dirs: list[Path] = []

    def _handler(cmd: list[str]) -> None:
        out = Path(cmd[cmd.index("--out_dir") + 1])
        seen_out_dirs.append(out)
        if "--input" in cmd:
            jobs = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text(encoding="utf-8"))
            for idx, job in enumerate(jobs):
                if omit_second and idx == 1:
                    continue
                name = str(job["name"])
                seen_names.append(name)
                smi = job["sequences"][-1]["ligand"]["ligand"]
                dest = out / name
                dest.mkdir(parents=True, exist_ok=True)
                (dest / f"{name}_sample_0.cif").write_text(f"data_{_ik(smi)}\n", encoding="utf-8")
                (dest / f"{name}_summary_confidence_sample_0.json").write_text(
                    '{"ranking_score": 0.81}', encoding="utf-8"
                )
        else:
            src = Path(cmd[2])
            for path in sorted(src.glob("*.yaml")) if src.is_dir() else [src]:
                if omit_second and path.stem.startswith("b0001"):
                    continue
                seen_names.append(path.stem)
                smi = yaml.safe_load(path.read_text(encoding="utf-8"))["sequences"][-1]["ligand"]["smiles"]
                (out / f"{path.stem}_model_0.cif").write_text(f"data_{_ik(smi)}\n", encoding="utf-8")
                (out / f"affinity_{path.stem}.json").write_text(
                    '{"affinity_probability_binary": 0.81}', encoding="utf-8"
                )

    ex = _StubExecutor(_handler)
    backend: Any = (
        Boltz2Backend(boltz_bin=Path(__file__), executor=ex)
        if backend_kind == "boltz2"
        else ProtenixBackend(protenix_bin=Path(__file__), executor=ex)
    )
    first = backend.predict_batch([_req("CCO", tmp_path), _req(_ENANTIOMER_LEFT, tmp_path)])
    assert first[1].primary_score == pytest.approx(0.81)
    assert any(_ik(_ENANTIOMER_LEFT) in n for n in seen_names)
    omit_second = True
    dest = tmp_path if reuse else (tmp_path / "fresh")
    second = backend.predict_batch([_req("CCO", dest), _req(_ENANTIOMER_RIGHT, dest)])
    assert second[0].primary_score == pytest.approx(0.81)
    assert second[1].primary_score is None
    assert second[1].pose_path is None
    assert len(set(seen_out_dirs)) == 2


def test_protenix_sample_confidence_pairing_and_mixed_preset_batching(tmp_path: Path) -> None:
    def _sample_mismatch(cmd: list[str]) -> None:
        jobs = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text(encoding="utf-8"))
        out = Path(cmd[cmd.index("--out_dir") + 1])
        name = str(jobs[0]["name"])
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{name}_sample_0.cif").write_text("data_s0\n", encoding="utf-8")
        (dest / f"{name}_summary_confidence_sample_1.json").write_text(
            '{"ranking_score": 0.99}', encoding="utf-8"
        )
        (dest / f"{name}_confidence_extra.json").write_text(
            '{"ranking_score": 0.88}', encoding="utf-8"
        )

    mismatch_backend = ProtenixBackend(
        protenix_bin=Path(__file__), executor=_StubExecutor(_sample_mismatch)
    )
    m_res = mismatch_backend.predict(_req("CCO", tmp_path / "mismatch"))
    assert m_res.primary_score is None

    steps_by_ik: dict[str, int] = {}

    def _mixed_handler(cmd: list[str]) -> None:
        jobs = json.loads(Path(cmd[cmd.index("--input") + 1]).read_text(encoding="utf-8"))
        out = Path(cmd[cmd.index("--out_dir") + 1])
        n_step = int(cmd[cmd.index("--N_step") + 1])
        for job in jobs:
            name = str(job["name"])
            smi = job["sequences"][-1]["ligand"]["ligand"]
            ik = _ik(smi)
            steps_by_ik[ik] = n_step
            dest = out / name
            dest.mkdir(parents=True, exist_ok=True)
            (dest / f"{name}_sample_0.cif").write_text(f"data_{ik}\n", encoding="utf-8")
            (dest / f"{name}_summary_confidence_sample_0.json").write_text(
                '{"ranking_score": 0.75}', encoding="utf-8"
            )

    mixed_backend = ProtenixBackend(
        protenix_bin=Path(__file__), executor=_StubExecutor(_mixed_handler)
    )
    reqs = [
        _req("CCO", tmp_path / "mixed", preset="fast"),
        _req("CCN", tmp_path / "mixed", preset="full"),
        _req("CCCO", tmp_path / "mixed", preset="fast"),
        _req("CCCN", tmp_path / "mixed", preset="full"),
    ]
    results = mixed_backend.predict_batch(reqs)
    assert [res.inchikey for res in results] == [rq.inchikey for rq in reqs]
    assert [res.preset for res in results] == ["fast", "full", "fast", "full"]
    assert steps_by_ik[_ik("CCO")] == 50
    assert steps_by_ik[_ik("CCCO")] == 50
    assert steps_by_ik[_ik("CCN")] == 200
    assert steps_by_ik[_ik("CCCN")] == 200


@pytest.mark.parametrize("chain_specific", [False, True])
def test_msa_bytes_change_request_hash_and_invalidate_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chain_specific: bool
) -> None:
    import yaml

    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "BOLTZ_OUT_ROOT", tmp_path / "old")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)
    monkeypatch.setattr(
        r,
        "_evaluate_pose_geometry_safe",
        lambda *a, **kw: ({"total_hbonds": 0}, None, None, None),
    )

    def _msa_handler(cmd: list[str]) -> None:
        src = Path(cmd[2])
        out = Path(cmd[cmd.index("--out_dir") + 1])
        payload = yaml.safe_load(src.read_text(encoding="utf-8"))["sequences"]
        msa_file = payload[0]["protein"].get("msa")
        text = Path(msa_file).read_text(encoding="utf-8") if msa_file else ""
        score = 0.95 if "MCCNA" in text else 0.81
        (out / f"{src.stem}_model_0.cif").write_text("data_msa\n", encoding="utf-8")
        (out / f"affinity_{src.stem}.json").write_text(
            json.dumps({"affinity_probability_binary": score}), encoding="utf-8"
        )

    boltz = Boltz2Backend(boltz_bin=Path(__file__), executor=_StubExecutor(_msa_handler))
    msa = tmp_path / "align.a3m"
    msa.write_text(">query\nMCCNK\n>homolog\nMCCNY\n", encoding="utf-8")
    params: dict[str, Any] = {
        "target_slug": "toy",
        "target_hash": "toy-hash",
        "sequence": "MCCNK",
        "inchikey": _ik("CCO"),
        "canonical_smiles": "CCO",
        "cache": LitmusCache(tmp_path / "msa.db"),
        "backend": boltz,
    }
    if chain_specific:
        params["protein_chains"] = [{"id": "A", "sequence": "MCCNK", "msa_path": str(msa)}]
    else:
        params["msa_path"] = msa

    first = r.predict_or_reuse_complex(**params)
    assert first["primary_score"] == pytest.approx(0.81)
    assert r.predict_or_reuse_complex(**params)["execution_status"] == "reused_cache"
    msa.write_text(">query\nMCCNK\n>homolog\nMCCNA\n", encoding="utf-8")
    second = r.predict_or_reuse_complex(**params)
    assert second["request_hash"] != first["request_hash"]
    assert second["primary_score"] == pytest.approx(0.95)


def test_target_identity_uniprot_apo_slug_compare_filters_and_external_hash(
    tmp_path: Path,
) -> None:
    import httpx

    # 1. Live UniProt accession mismatch must fail closed and never populate cache; secondaryAccession passes.
    cache = LitmusCache(tmp_path / "uniprot.db")

    def _bad_acc(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"primaryAccession": "P00534", "sequence": {"value": "MCCNK"}})

    with httpx.Client(transport=httpx.MockTransport(_bad_acc)) as client:
        spec, err = sw.resolve_target_for_swap("P00533", client=client, cache=cache)
    assert spec is None and err and "uniprot_accession_mismatch" in err
    assert cache.get_json("uniprot_swap_target_v1", "uniprot_seq_v1:P00533") is None

    def _sec_acc(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "primaryAccession": "P99999",
                "secondaryAccessions": ["P00533"],
                "sequence": {"value": "MCVNK"},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_sec_acc)) as client:
        spec_ok, err_ok = sw.resolve_target_for_swap("P00533", client=client, cache=cache)
    assert err_ok is None and spec_ok is not None and spec_ok["sequence"] == "MCVNK"

    # 2. Explicit apo requests never resolve to a holo slug.
    pgdh_apo, _ = sw.resolve_target_for_swap("P15428", cofactors=[])
    pgdh_holo, _ = sw.resolve_target_for_swap("P15428", cofactors=["NAD"])
    assert pgdh_apo is not None and pgdh_holo is not None
    assert "holo" not in pgdh_apo["target_slug"]
    assert pgdh_apo["cofactors"] == []
    assert pgdh_apo["target_hash"] != pgdh_holo["target_hash"]
    ehmt2_apo, _ = sw.resolve_target_for_swap("Q96KQ7", cofactors=[])
    assert ehmt2_apo is not None and ehmt2_apo["target_slug"] == "ehmt2-set-apo"
    assert ehmt2_apo["cofactors"] == []

    # 3. ExternalImportBackend rejects mismatched target_hash even when target_slug is spoofed.
    spoof_csv = tmp_path / "spoof_hash.csv"
    spoof_csv.write_text(
        f"id,inchikey,target_slug,uniprot_id,target_hash,score\n"
        f"c0,{_ik('CCO')},{pgdh_apo['target_slug']},P15428,{pgdh_holo['target_hash']},0.9\n",
        encoding="utf-8",
    )
    ext = ExternalImportBackend(scores_path=spoof_csv, model_version="test-hash")
    with pytest.raises(ValueError, match="target_hash"):
        ext.predict(
            PredictionRequest(
                target_slug=pgdh_apo["target_slug"],
                target_hash=pgdh_apo["target_hash"],
                protein_sequence="",
                inchikey=_ik("CCO"),
                ligand_smiles="CCO",
                output_dir=tmp_path,
                extra_params={"uniprot_id": "P15428"},
            )
        )

    hash_only_csv = tmp_path / "hash_only.csv"
    hash_only_csv.write_text(
        f"id,inchikey,target_hash,score\nc0,{_ik('CCO')},{pgdh_apo['target_hash']},0.7\n",
        encoding="utf-8",
    )
    ext_h = ExternalImportBackend(scores_path=hash_only_csv, model_version="test-hash-only")
    h_res = ext_h.predict(
        PredictionRequest(
            target_slug=pgdh_apo["target_slug"],
            target_hash=pgdh_apo["target_hash"],
            protein_sequence="",
            inchikey=_ik("CCO"),
            ligand_smiles="CCO",
            output_dir=tmp_path,
        )
    )
    assert h_res.primary_score == pytest.approx(0.7)

    # 4. compare_cached_models validates all filter combinations before returning results.
    cmp_cache = LitmusCache(tmp_path / "cmp.db")
    pin = r.load_target_spec("pin1-apo")
    hpgd = r.load_target_spec("15-pgdh-holo")
    for slug, sp, smi, score in (("pin1-apo", pin, "CCO", 0.81), ("15-pgdh-holo", hpgd, "CCN", 0.21)):
        cmp_cache.save_fold(
            {
                "target_slug": slug,
                "target_hash": sp["target_hash"],
                "inchikey": _ik(smi),
                "smiles": smi,
                "preset": "full",
                "backend_name": "external",
                "model_version": "cmp-v1",
                "primary_score": score,
            }
        )
    ok_cmp = r.compare_cached_models(
        uniprot_id="P15428", target_slug="15-pgdh-holo", models=["cmp-v1"], cache=cmp_cache
    )
    assert ok_cmp["n_compounds"] == 1
    for bad_kwargs in (
        {"uniprot_id": "P15428", "target_slug": "pin1-apo"},
        {"uniprot_id": "P15428", "target_hash": pin["target_hash"]},
        {"uniprot_id": "P00533", "target_slug": "pin1-apo"},
        {"uniprot_id": "P00533", "target_hash": pin["target_hash"]},
        {"target_slug": "15-pgdh-holo", "target_hash": pin["target_hash"]},
    ):
        with pytest.raises(ValueError, match="Conflicting target filters"):
            r.compare_cached_models(models=["cmp-v1"], cache=cmp_cache, **bad_kwargs)

    # Unknown uniprot_id + custom slug must also reject cached rows whose hash belongs to another UniProt.
    cmp_cache.save_fold(
        {
            "target_slug": "custom-alias",
            "target_hash": pin["target_hash"],
            "inchikey": _ik("CCCO"),
            "smiles": "CCCO",
            "preset": "full",
            "backend_name": "external",
            "model_version": "cmp-v1",
            "primary_score": 0.5,
        }
    )
    with pytest.raises(ValueError, match="belongs to"):
        r.compare_cached_models(
            uniprot_id="P00533", target_slug="custom-alias", models=["cmp-v1"], cache=cmp_cache
        )


@pytest.mark.parametrize(
    "mismatch",
    [None, "target_hash", "inchikey", "model_version", "backend", "preset", "score_direction"],
)
def test_fold_or_reuse_complex_verifies_third_party_response_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mismatch: str | None
) -> None:
    monkeypatch.setattr(r, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(r, "prune_transient_boltz_scratch", lambda *a: None)

    class _AttrStub:
        name = "test"
        model_version = "test-v1"
        capabilities = BackendCapabilities(default_primary_score="score")

        def is_available(self) -> bool:
            return True

        def predict(self, req: PredictionRequest) -> PredictionResult:
            attrs: dict[str, Any] = {
                "inchikey": req.inchikey,
                "target_hash": req.target_hash,
                "backend": self.name,
                "model_version": self.model_version,
                "preset": req.preset,
                "score_direction": "higher_is_better",
            }
            if mismatch is not None:
                attrs[mismatch] = {
                    "inchikey": _ik("CCN"),
                    "target_hash": "wrong",
                    "model_version": "other-version",
                    "backend": "other-backend",
                    "preset": "fast",
                    "score_direction": "lower_is_better",
                }[mismatch]
            pose = Path(req.output_dir) / "pose.sdf"
            pose.parent.mkdir(parents=True, exist_ok=True)
            Chem.MolToMolFile(Chem.MolFromSmiles("CCO"), str(pose))
            return PredictionResult(
                **attrs, primary_score=0.81, primary_score_key="score", pose_path=pose
            )

        def predict_batch(self, requests: Any) -> list[PredictionResult]:
            return [self.predict(req) for req in requests]

    cache = LitmusCache(tmp_path / "attr.db")
    kwargs: dict[str, Any] = {
        "backend": _AttrStub(),
        "cache": cache,
        "target_slug": "toy",
        "target_hash": "t",
        "sequence": "MCCNK",
        "inchikey": _ik("CCO"),
        "canonical_smiles": "CCO",
    }
    first = r.predict_or_reuse_complex(**kwargs)
    second = r.predict_or_reuse_complex(**kwargs)
    if mismatch is None:
        assert first["execution_status"] == "executed_fresh"
        assert second["execution_status"] == "reused_cache"
    else:
        assert first["execution_status"] == "failed" and first["primary_score"] is None
        assert second["execution_status"] == "failed" and second["primary_score"] is None
        assert cache.get_cached_fold(
            target_hash="t",
            inchikey=_ik("CCO"),
            model_version="test-v1",
            preset="full",
            backend_name="test",
            request_hash=first["request_hash"],
            allow_legacy_fallback=False,
        ) is None


def test_preflight_pdb_unresolved_and_deposited_inchikey_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litmus_bio.audit.models import BatchTriageResult, TriageItemResult

    _, rows = _ehmt2_manifest()
    cands = [{"id": str(v["cid"]), "smiles": v["smiles"], "label": int(v["label"])} for v in rows]
    target_ik = _ik(cands[0]["smiles"])

    # Direct helper checks deposited InChIKey matching without SMILES and post-cutoff exclusion.
    assert sw._max_pre_cutoff_pdb_tanimoto(
        cands[0]["smiles"],
        [{"pdb_id": "1AAA", "inchikey": target_ik, "smiles": None, "release_date": "2018-06-01"}],
        "2021-09-30",
        inchikey=target_ik,
    ) == (1.0, "1AAA")
    assert sw._max_pre_cutoff_pdb_tanimoto(
        cands[0]["smiles"],
        [{"pdb_id": "2BBB", "inchikey": target_ik, "smiles": None, "release_date": None}],
        "2021-09-30",
        inchikey=target_ik,
    ) == (1.0, "2BBB")
    assert sw._max_pre_cutoff_pdb_tanimoto(
        cands[0]["smiles"],
        [{"pdb_id": "3CCC", "inchikey": target_ik, "smiles": None, "release_date": "2024-01-01"}],
        "2021-09-30",
        inchikey=target_ik,
    ) == (0.0, None)

    batch = BatchTriageResult(
        uniprot_id="P15428",
        total=len(cands),
        items=[
            TriageItemResult(
                row_index=i,
                input_query=c["smiles"],
                verdict="KNOWN_INACTIVE",
                coverage_complete=True,
                direct_evidence_complete=True,
            )
            for i, c in enumerate(cands)
        ],
    )
    monkeypatch.setattr(sw, "triage_compound_batch", lambda *a, **kw: batch)

    def _run_with_ligs(name: str, int_ligs: list[dict[str, Any]]) -> dict[str, Any]:
        monkeypatch.setattr(
            sw,
            "fetch_pdb_cocrystals_for_uniprot",
            lambda uid, **kw: (int_ligs if uid == "Q96KQ7" else [], 1 if uid == "Q96KQ7" else 0, []),
        )
        return sw.build_swap_manifest(
            cands,
            intended_uniprot="Q96KQ7",
            control_uniprot="P15428",
            cache=LitmusCache(tmp_path / f"{name}.db"),
            n_boot=20,
        )

    missing_smi = _run_with_ligs(
        "missing_smi",
        [
            {
                "pdb_id": "1ABC",
                "ccd_id": "GS1",
                "inchikey": target_ik,
                "smiles": None,
                "release_date": "2018-06-01",
                "unresolved_reason": "missing_smiles",
            }
        ],
    )
    assert missing_smi["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert missing_smi["candidates"][0]["max_pdb_tanimoto_intended"] == 1.0
    assert missing_smi["pdb_leakage_check"]["intended_unresolved_ligands"]

    invalid_smi = _run_with_ligs(
        "invalid_smi",
        [
            {
                "pdb_id": "1DEF",
                "ccd_id": "BAD",
                "inchikey": "ZZZZZZZZZZZZZZ-ZZZZZZZZZZ-Z",
                "smiles": "C(1CCC",
                "release_date": "2018-06-01",
                "unresolved_reason": "invalid_smiles",
            }
        ],
    )
    assert invalid_smi["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert any("unresolved ligand" in h for h in invalid_smi["hold_reasons"])

    missing_date = _run_with_ligs(
        "missing_date",
        [
            {
                "pdb_id": "1GHI",
                "ccd_id": "UNK",
                "inchikey": _ik("CCO"),
                "smiles": "CCO",
                "release_date": None,
                "unresolved_reason": None,
            }
        ],
    )
    assert missing_date["status"] == "ON_HOLD_FAILED_PREFLIGHT"
    assert missing_date["pdb_leakage_check"]["intended_unresolved_ligands"][0]["reason"] == "missing_release_date"

    post_cutoff = _run_with_ligs(
        "post_cutoff",
        [
            {
                "pdb_id": "9NEW",
                "ccd_id": "NEW",
                "inchikey": None,
                "smiles": None,
                "release_date": "2024-06-01",
                "unresolved_reason": "missing_smiles",
            }
        ],
    )
    assert post_cutoff["pdb_leakage_check"]["intended_unresolved_ligands"] == []
