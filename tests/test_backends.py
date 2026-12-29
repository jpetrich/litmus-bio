"""Offline deterministic tests for pluggable structure backends, cache isolation, and swap hardening."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.benchmark import boltz_backend as legacy_boltz
from litmus_bio.benchmark.backends import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendCapabilities,
    Boltz2Backend,
    Chai1Backend,
    DockerExecutor,
    ExternalImportBackend,
    GninaBackend,
    PredictionRequest,
    PredictionResult,
    ProtenixBackend,
    StructureBackend,
    VinaBackend,
    build_boltz_yaml_dict,
    describe_backends,
    extract_confidence_details,
    extract_confidence_metrics,
    get_backend,
    list_backends,
)
from litmus_bio.benchmark.reporting import (
    format_raw_score_with_direction,
    format_sar_regime_advisory,
)
from litmus_bio.benchmark.runner import (
    compare_cached_models,
    fold_or_reuse_complex,
    predict_or_reuse_complex,
    run_swap_manifest_with_backend,
)
from litmus_bio.benchmark.stats import (
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
    orient_scores_higher_is_better,
)
from litmus_bio.benchmark.swap_workflow import (
    compute_manifest_sha256,
    evaluate_paired_swap,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import standardize_single_api_parent


@dataclass
class _FakeEntryPoint:
    name: str
    value: Any
    fail_load: Exception | None = None

    def load(self) -> Any:
        if self.fail_load is not None:
            raise self.fail_load
        return self.value


class _MockExecutor:
    """Deterministic in-memory ``ComputeExecutor`` recording invocations and staging output artifacts."""

    name = "mock_exec"

    def __init__(self, handler: Callable[[list[str]], tuple[int, str, str]]) -> None:
        self._handler = handler
        self.calls: list[tuple[list[str], dict[str, str] | None, Path | None, int]] = []

    def is_available(self) -> bool:
        return True

    def run(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout_sec: int = 1800,
    ) -> tuple[int, str, str, float, float]:
        self.calls.append((list(cmd), env, cwd, timeout_sec))
        rc, out, err = self._handler(cmd)
        return rc, out, err, 1.25, 128.4


def _make_distinct_smiles(count: int, *, prefix: str = "c1ccccc1") -> list[tuple[str, str]]:
    """Generate distinct valid organic SMILES and their standardized parent InChIKeys."""
    scaffolds = [
        "c1ccccc1",
        "c1ccncc1",
        "c1cncnc1",
        "c1ccc2ccccc2c1",
        "c1ccc2ncccc2c1",
        "c1ccc2[nH]ccc2c1",
        "c1ccc2occc2c1",
        "c1ccc2sccc2c1",
        "c1ccoc1c2ccccc2",
        "c1ccsc1c2ccccc2",
    ]
    tails = ["C", "CC", "CCC", "CCCC", "OC", "OCC", "N(C)C", "C(=O)N", "F", "Cl"]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    _ = prefix
    for sc in scaffolds:
        for tl in tails:
            cand = f"{tl}{sc}" if tl in ("F", "Cl") else f"{sc}{tl}"
            mol = Chem.MolFromSmiles(cand)
            if mol is None:
                continue
            _, std_smi, std_ik, _ = standardize_single_api_parent(cand)
            if std_ik not in seen:
                seen.add(std_ik)
                out.append((std_smi, std_ik))
                if len(out) >= count:
                    return out
    raise AssertionError(f"Generated only {len(out)}/{count} distinct molecules.")


def _write_3d_sdf(path: Path, records: Sequence[tuple[str, str, dict[str, Any]]]) -> None:
    writer = Chem.SDWriter(str(path))
    for idx, (smi, title, props) in enumerate(records):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42 + idx
        AllChem.EmbedMolecule(mol, params)
        mol_noh = Chem.RemoveHs(mol)
        mol_noh.SetProp("_Name", title)
        for k, v in props.items():
            mol_noh.SetProp(str(k), str(v))
        writer.write(mol_noh)
    writer.close()


def test_legacy_db_migration_preserves_existing_rows_and_primary_key(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_pre_backends.db"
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
                cif_path, affinity_probability, affinity_pred_value, iptm, plddt_ligand,
                created_at
            ) VALUES (
                '15-pgdh-holo', 'hash_pgdh', 'ISWRGOKTTBVCFA-UHFFFAOYSA-N',
                'boltz-2.2.1', 'full', 'Cc1ccc(=O)n(-c2ccccc2)c1',
                'data/boltz_outputs/sample.cif', 0.8123, -1.25, 0.88, 91.2,
                '2026-02-01T00:00:00+00:00'
            )
            """
        )

    first_cache = LitmusCache(db_path)
    assert first_cache.db_path == db_path
    # Second initialization verifies strict idempotency.
    cache_again = LitmusCache(db_path)

    row = cache_again.get_cached_fold(
        target_hash="hash_pgdh",
        inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        model_version="boltz-2.2.1",
        preset="full",
    )
    assert row is not None
    assert row["target_slug"] == "15-pgdh-holo"
    assert row["affinity_probability"] == pytest.approx(0.8123)
    assert row["cif_path"] == "data/boltz_outputs/sample.cif"
    assert row["backend_name"] is None
    assert row["primary_score"] is None

    with sqlite3.connect(db_path) as con:
        info = con.execute("PRAGMA table_info(benchmark_folds)").fetchall()
        col_names = {r[1] for r in info}
        pk_cols = [r[1] for r in sorted((r for r in info if r[5] > 0), key=lambda x: x[5])]
    assert {
        "backend_name",
        "pose_path",
        "primary_score",
        "primary_score_key",
        "score_direction",
        "scores_json",
    }.issubset(col_names)
    assert pk_cols == ["target_hash", "inchikey", "model_version", "preset"]


def test_multi_model_cache_isolation_and_raw_negative_score_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = LitmusCache(tmp_path / "multi_model.db")
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    _, std_smi, ik, _ = standardize_single_api_parent(smi)

    cif_pose = tmp_path / "boltz_pose.cif"
    cif_pose.write_text("data_test\n#\n", encoding="utf-8")
    sdf_pose = tmp_path / "vina_pose.sdf"
    _write_3d_sdf(sdf_pose, [(std_smi, "vina_lig", {"vina_affinity_kcal": "-10.4000"})])

    class _StubBoltz:
        name = "boltz2"
        model_version = "boltz-2.2.1"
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
                pose_path=cif_pose,
                scores={"affinity_probability": 0.9125, "affinity_pred_value": -2.1},
                primary_score=0.9125,
                primary_score_key="affinity_probability",
                score_direction="higher_is_better",
                affinity_probability=0.9125,
                affinity_pred_value=-2.1,
            )

        def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
            return [self.predict(r) for r in requests]

    class _StubVina:
        name = "vina"
        model_version = "vina-1.2.5"
        capabilities = BackendCapabilities(
            requires_receptor_structure=True,
            default_primary_score="vina_affinity_kcal",
            score_direction="lower_is_better",
            supported_pose_formats=["sdf"],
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
                pose_path=sdf_pose,
                scores={"vina_affinity_kcal": -10.4},
                primary_score=-10.4,
                primary_score_key="vina_affinity_kcal",
                score_direction="lower_is_better",
            )

        def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
            return [self.predict(r) for r in requests]

    from litmus_bio.benchmark import runner as runner_mod
    from litmus_bio.benchmark.geometry import PoseGeometrySummary

    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", tmp_path / "model_runs")
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {})
    monkeypatch.setattr(
        runner_mod,
        "analyze_cif_binding_geometry",
        lambda *a, **kw: PoseGeometrySummary(total_hbonds=2, ligand_plddt=89.5),
    )

    r_boltz = predict_or_reuse_complex(
        target_slug="ehmt2-set-holo",
        target_hash="shared_target_hash_01",
        sequence="M" * 40,
        inchikey=ik,
        canonical_smiles=std_smi,
        preset="full",
        backend=_StubBoltz(),
        cache=cache,
    )
    r_vina = fold_or_reuse_complex(
        target_slug="ehmt2-set-holo",
        target_hash="shared_target_hash_01",
        sequence="M" * 40,
        inchikey=ik,
        canonical_smiles=std_smi,
        preset="full",
        backend=_StubVina(),
        cache=cache,
    )

    assert r_boltz["execution_status"] == "executed_fresh"
    assert r_vina["execution_status"] == "executed_fresh"
    assert r_vina["primary_score"] == pytest.approx(-10.4)
    assert r_vina["score_direction"] == "lower_is_better"
    assert r_vina["geometry"]["geometry_status"] == "skipped_ligand_only_sdf"
    assert r_vina["cif_path"] is None

    db_boltz = cache.get_cached_fold(
        target_hash="shared_target_hash_01",
        inchikey=ik,
        model_version="boltz-2.2.1",
        preset="full",
    )
    db_vina = cache.get_cached_fold(
        target_hash="shared_target_hash_01",
        inchikey=ik,
        model_version="vina-1.2.5",
        preset="full",
    )
    assert db_boltz is not None and db_vina is not None
    assert db_boltz["primary_score"] == pytest.approx(0.9125)
    assert db_boltz["cif_path"] == db_boltz["pose_path"]
    assert db_vina["primary_score"] == pytest.approx(-10.4)
    assert db_vina["score_direction"] == "lower_is_better"
    assert db_vina["cif_path"] is None

    # Reuse hits the isolated model_version row without re-invoking the backend.
    r_vina_cached = predict_or_reuse_complex(
        target_slug="ehmt2-set-holo",
        target_hash="shared_target_hash_01",
        sequence="M" * 40,
        inchikey=ik,
        canonical_smiles=std_smi,
        preset="full",
        backend=_StubVina(),
        cache=cache,
    )
    assert r_vina_cached["execution_status"] == "reused_cache"
    assert r_vina_cached["primary_score"] == pytest.approx(-10.4)

    comp = compare_cached_models(
        target_hash="shared_target_hash_01",
        models=["boltz-2.2.1", "vina-1.2.5"],
        cache=cache,
    )
    assert comp["n_compounds"] == 1
    by_mv = {s["model_version"]: s for s in comp["per_model_summary"]}
    assert by_mv["vina-1.2.5"]["best_raw_score"] == pytest.approx(-10.4)
    assert by_mv["boltz-2.2.1"]["best_raw_score"] == pytest.approx(0.9125)


def test_score_direction_orientation_preserves_raw_kcal_and_yields_perfect_auc() -> None:
    actives = [-10.5, -9.8, -9.4, -9.1]
    inactives = [-5.2, -4.9, -4.7, -4.2]
    raw_scores = actives + inactives
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]

    oriented = orient_scores_higher_is_better(raw_scores, "lower_is_better")
    assert oriented == [10.5, 9.8, 9.4, 9.1, 5.2, 4.9, 4.7, 4.2]
    assert raw_scores == [-10.5, -9.8, -9.4, -9.1, -5.2, -4.9, -4.7, -4.2]
    assert orient_scores_higher_is_better([0.2, None, 0.8], "higher_is_better") == [0.2, None, 0.8]

    with pytest.raises(ValueError, match="Unsupported score direction"):
        orient_scores_higher_is_better([1.0], "sideways")  # type: ignore[arg-type]

    roc = bootstrap_roc_auc_ci(y_true, raw_scores, direction="lower_is_better", n_boot=200, seed=7)
    pr = bootstrap_pr_auc_ci(y_true, raw_scores, direction="lower_is_better", n_boot=200, seed=7)
    ef = bootstrap_ef_ci(y_true, raw_scores, direction="lower_is_better", frac=0.5, n_boot=200, seed=7)
    assert roc.estimate == 1.0
    assert pr.estimate == 1.0
    assert ef.estimate == 2.0

    formatted = format_raw_score_with_direction(-9.4, "lower_is_better", unit="kcal/mol", digits=1)
    assert formatted == "`-9.4 kcal/mol` (lower_is_better)"
    assert "CEILING_SATURATED" in format_sar_regime_advisory(
        {"advisory": "CEILING_SATURATED_SWITCH_TO_CONTINUOUS_AFFINITY", "median_active_prob": 0.91}
    )


def test_plugin_entry_point_discovery_and_fail_closed_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _ThirdPartyBackend:
        name = "custom_fep"

        def __init__(self, model_version: str = "custom-fep-2.0") -> None:
            self.model_version = model_version
            self.capabilities = BackendCapabilities(
                outputs_affinity=True,
                supported_pose_formats=["sdf"],
                default_primary_score="ddg_kcal",
                score_direction="lower_is_better",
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
                scores={"ddg_kcal": -3.25},
                primary_score=-3.25,
                primary_score_key="ddg_kcal",
                score_direction="lower_is_better",
            )

        def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
            return [self.predict(r) for r in requests]

    class _MismatchedNameBackend(_ThirdPartyBackend):
        name = "wrong_name"

    eps = [
        _FakeEntryPoint(name="custom_fep", value=_ThirdPartyBackend),
        _FakeEntryPoint(name="spoof_name", value=_MismatchedNameBackend),
        _FakeEntryPoint(name="dup_plugin", value=_ThirdPartyBackend),
        _FakeEntryPoint(name="dup_plugin", value=_ThirdPartyBackend),
        _FakeEntryPoint(name="not_callable", value="not_a_backend"),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: eps if group == BACKEND_ENTRY_POINT_GROUP else [],
    )

    registered = list_backends()
    assert {"boltz2", "chai1", "custom_fep", "external", "gnina", "protenix", "vina"}.issubset(
        registered
    )

    plugin = get_backend("custom_fep", model_version="custom-fep-2.1")
    assert isinstance(plugin, StructureBackend)
    assert plugin.model_version == "custom-fep-2.1"
    pred = plugin.predict(
        PredictionRequest(
            target_slug="pin1-apo",
            target_hash="h1",
            protein_sequence="M" * 20,
            inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            ligand_smiles="Cc1ccc(=O)n(-c2ccccc2)c1",
            output_dir=tmp_path,
        )
    )
    assert pred.primary_score == pytest.approx(-3.25)
    assert pred.score_direction == "lower_is_better"

    with pytest.raises(ValueError, match="Unknown structure backend"):
        get_backend("nonexistent_backend")
    with pytest.raises(ValueError, match="mismatched name"):
        get_backend("spoof_name")
    with pytest.raises(ValueError, match="Multiple entry points"):
        get_backend("dup_plugin")
    with pytest.raises(ValueError, match="callable"):
        get_backend("not_callable")

    # Attempting to shadow a built-in backend name must fail closed.
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: [_FakeEntryPoint(name="boltz2", value=_ThirdPartyBackend)],
    )
    with pytest.raises(ValueError, match="reserved"):
        get_backend("boltz2")


def test_multimer_pair_chains_iptm_and_boltz_backend_backwards_compat() -> None:
    assert legacy_boltz.extract_confidence_metrics is extract_confidence_metrics
    assert legacy_boltz.build_boltz_yaml_dict is build_boltz_yaml_dict

    # Homodimer where ligand ("2") binds Chain B ("1") at 0.78 while Chain A ("0") is 0.21,
    # and self-ipTM ("2" -> "2") is 0.99 (must NOT pollute protein pair ipTM).
    homodimer_conf = {
        "pair_chains_iptm": {
            "0": {"0": 0.94, "1": 0.86, "2": 0.21},
            "1": {"0": 0.85, "1": 0.95, "2": 0.78},
            "2": {"0": 0.21, "1": 0.78, "2": 0.99},
        },
        "ligand_iptm": 0.52,
        "protein_iptm": 0.88,
        "complex_iptm": 0.81,
        "complex_iplddt": 0.845,
    }
    iptm, plddt = legacy_boltz.extract_confidence_metrics(homodimer_conf, binder_chain_index=2)
    assert iptm == pytest.approx(0.78)
    assert plddt == pytest.approx(84.5)

    details = extract_confidence_details(
        homodimer_conf,
        binder_chain_index=2,
        protein_chain_indices=[0, 1],
    )
    assert details["max_protein_pair_iptm"] == pytest.approx(0.78)
    assert details["per_chain_pair_iptm"] == {"0": 0.21, "1": 0.78}
    assert details["ligand_iptm"] == pytest.approx(0.52)
    assert details["protein_iptm"] == pytest.approx(0.88)
    assert details["complex_iptm"] == pytest.approx(0.81)

    # Transposed-only dict orientation + integer keys + cofactor exclusion:
    # Chain 0 = protein (0.64), Chain 1 = NAD+ cofactor (0.97, excluded!), Chain 2 = binder.
    transposed_int_keys = {
        "pair_chains_iptm": {
            0: {2: 0.64},
            1: {2: 0.97},
        },
        "ligand_iptm": 0.40,
        "protein_iptm": 0.91,
    }
    cof_filtered = extract_confidence_details(
        transposed_int_keys,
        binder_chain_index=2,
        protein_chain_indices=[0],
    )
    assert cof_filtered["max_protein_pair_iptm"] == pytest.approx(0.64)
    assert cof_filtered["per_chain_pair_iptm"] == {"0": 0.64}

    # Letter chain keys ("A", "B" proteins, "C" binder)
    letter_conf = {"pair_chains_iptm": {"C": {"A": 0.19, "B": 0.83}}}
    assert extract_confidence_metrics(letter_conf, binder_chain_index="C")[0] == pytest.approx(0.83)

    # Missing pair_chains_iptm with 0.0 ligand_iptm (must preserve 0.0 rather than falling through truthiness)
    zero_conf = {"ligand_iptm": 0.0, "protein_iptm": 0.92}
    assert extract_confidence_metrics(zero_conf, binder_chain_index=1)[0] == pytest.approx(0.0)


def test_external_import_backend_formats_mixture_quarantine_stereo_and_swap_roundtrip(
    tmp_path: Path,
) -> None:
    mols = _make_distinct_smiles(6)
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()

    pose_cif = poses_dir / "cand_0.cif"
    pose_cif.write_text("data_cand0\n#\n", encoding="utf-8")
    pose_sdf = poses_dir / "cand_1.sdf"
    _write_3d_sdf(pose_sdf, [(mols[1][0], "cand_1", {})])

    # Multi-API mixture (Acrisorcin: 4-hexylresorcinol + 9-aminoacridine) must be quarantined!
    mixture_smi = "CCCCCCc1ccc(O)cc1O.Nc1c2ccccc2nc2ccccc12"

    scores_csv = tmp_path / "glide_panel.csv"
    csv_rows: list[dict[str, Any]] = []
    # 3 actives (strong negative Glide SP scores on intended, weak on control) + 3 inactives
    for idx, (smi, _ik) in enumerate(mols):
        is_act = idx < 3
        s_int = (-10.2 - 0.3 * idx) if is_act else (-5.5 - 0.2 * idx)
        s_ctl = -5.4 - 0.1 * idx
        p_col = "cand_0.cif" if idx == 0 else ("cand_1.sdf" if idx == 1 else "")
        # Represent candidate 0 as an HCl salt in the external table to verify single-API parent normalization
        row_smi = f"{smi}.Cl" if idx == 0 else smi
        csv_rows.append(
            {
                "id": f"cmpd_{idx}",
                "smiles": row_smi,
                "target_slug": "ehmt2-set-holo",
                "glide_sp": f"{s_int:.3f}",
                "glide_emodel": f"{s_int * 6.5:.2f}",
                "pose_path": p_col,
            }
        )
        csv_rows.append(
            {
                "id": f"cmpd_{idx}",
                "smiles": row_smi,
                "target_slug": "15-pgdh-holo",
                "glide_sp": f"{s_ctl:.3f}",
                "glide_emodel": f"{s_ctl * 6.5:.2f}",
                "pose_path": "",
            }
        )
    csv_rows.append(
        {
            "id": "mix_row",
            "smiles": mixture_smi,
            "target_slug": "ehmt2-set-holo",
            "glide_sp": "-11.500",
            "glide_emodel": "-80.0",
            "pose_path": "",
        }
    )

    with scores_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["id", "smiles", "target_slug", "glide_sp", "glide_emodel", "pose_path"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    ext = ExternalImportBackend(
        scores_path=scores_csv,
        poses_dir=poses_dir,
        model_version="glide-sp-2026",
        primary_score_col="glide_sp",
        score_direction="lower",
    )
    assert len(ext.quarantined_mixtures) == 1
    assert ext.quarantined_mixtures[0]["kind"] == "MULTI_API_MIXTURE"

    with pytest.raises(ValueError, match="mixture quarantined"):
        ext.predict(
            PredictionRequest(
                target_slug="ehmt2-set-holo",
                target_hash="h_ehmt2",
                protein_sequence="",
                inchikey="",
                ligand_smiles=mixture_smi,
                output_dir=tmp_path,
            )
        )

    res0 = ext.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h_ehmt2",
            protein_sequence="",
            inchikey=mols[0][1],
            ligand_smiles=mols[0][0],
            output_dir=tmp_path,
        )
    )
    assert res0.pose_path == pose_cif.resolve()
    assert res0.primary_score == pytest.approx(-10.2)
    assert res0.score_direction == "lower_is_better"
    assert "glide_emodel" in res0.scores

    res1 = ext.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h_ehmt2",
            protein_sequence="",
            inchikey=mols[1][1],
            ligand_smiles=mols[1][0],
            output_dir=tmp_path,
        )
    )
    assert res1.pose_path == pose_sdf.resolve()

    # Round-trip directly into evaluate_paired_swap()
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7", "target_slug": "ehmt2-set-holo", "target_hash": "h_ehmt2"},
        "control_target": {"uniprot_id": "P15428", "target_slug": "15-pgdh-holo", "target_hash": "h_pgdh"},
        "candidates": [
            {"id": f"cmpd_{i}", "inchikey": ik, "smiles": smi, "label": 1 if i < 3 else 0}
            for i, (smi, ik) in enumerate(mols)
        ],
        "close_analog_pairs": [
            {
                "pair_id": "p0",
                "active_id": "cmpd_0",
                "active_inchikey": mols[0][1],
                "inactive_id": "cmpd_3",
                "inactive_inchikey": mols[3][1],
                "tanimoto": 0.65,
            }
        ],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    paired_preds = ext.build_paired_swap_predictions(manifest)
    swap_rep = evaluate_paired_swap(
        manifest, paired_preds, higher_is_better=False, n_boot=200, n_perm=200
    )
    assert swap_rep["intended_roc_auc"]["estimate"] == 1.0
    assert swap_rep["score_direction"] == "lower_is_better"

    # Also test SDF input + CXSMILES |r| relative stereo preservation in .smi
    sdf_scores = tmp_path / "docked_scores.sdf"
    _write_3d_sdf(
        sdf_scores,
        [(mols[0][0], "mol_sdf_0", {"score": "0.875", "cnn_affinity": "7.42"})],
    )
    ext_sdf = ExternalImportBackend(
        scores_path=sdf_scores,
        model_version="gnina-rescore-v1",
        score_direction="higher",
    )
    pred_sdf = ext_sdf.predict(
        PredictionRequest(
            target_slug="any",
            target_hash="h_any",
            protein_sequence="",
            inchikey=mols[0][1],
            ligand_smiles=mols[0][0],
            output_dir=tmp_path,
        )
    )
    assert pred_sdf.primary_score == pytest.approx(0.875)
    assert pred_sdf.scores["cnn_affinity"] == pytest.approx(7.42)

    # CXSMILES |r| relative stereochemistry in .smi must NOT collapse onto absolute (R)/(S) enantiomer!
    rel_smi = "C[C@H](O)c1ccccc1 |r|"
    abs_smi = "C[C@H](O)c1ccccc1"
    _, _, rel_ik, _ = standardize_single_api_parent(rel_smi)
    _, _, abs_ik, _ = standardize_single_api_parent(abs_smi)
    assert rel_ik != abs_ik
    smi_file = tmp_path / "rel_stereo.smi"
    smi_file.write_text(f"{rel_smi} rel_sample 0.640\n", encoding="utf-8")
    ext_smi = ExternalImportBackend(
        scores_path=smi_file, model_version="rel-test-v1", score_direction="higher"
    )
    res_rel = ext_smi.predict(
        PredictionRequest(
            target_slug="t",
            target_hash="h",
            protein_sequence="",
            inchikey=rel_ik,
            ligand_smiles=rel_smi,
            output_dir=tmp_path,
        )
    )
    assert res_rel.inchikey == rel_ik
    assert "RELATIVE_STEREO_R" in res_rel.raw_metrics["enhanced_stereo_groups"]
    with pytest.raises(KeyError):
        ext_smi.predict(
            PredictionRequest(
                target_slug="t",
                target_hash="h",
                protein_sequence="",
                inchikey=abs_ik,
                ligand_smiles=abs_smi,
                output_dir=tmp_path,
            )
        )

    # Fail-closed checks: missing model_version, missing keys, duplicate keys
    with pytest.raises(ValueError, match="model_version"):
        ExternalImportBackend(scores_path=scores_csv)

    bad_missing_key = tmp_path / "missing_key.csv"
    bad_missing_key.write_text("id,score\nonly_id,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required `inchikey` or `smiles`"):
        ExternalImportBackend(scores_path=bad_missing_key, model_version="bad-v1")

    bad_dup = tmp_path / "dup_key.csv"
    bad_dup.write_text(f"smiles,score\n{mols[0][0]},0.5\n{mols[0][0]},0.6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous duplicate"):
        ExternalImportBackend(scores_path=bad_dup, model_version="bad-v1")


def test_mocked_subprocess_adapters_and_docker_executor(tmp_path: Path) -> None:
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    _, std_smi, ik, _ = standardize_single_api_parent(smi)

    # 1. Boltz2Backend (CUDA multimer + predict_batch YAML directory mode)
    fake_boltz_bin = tmp_path / "boltz"
    fake_boltz_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def _boltz_handler(cmd: list[str]) -> tuple[int, str, str]:
        in_arg = Path(cmd[2])
        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
        stems = [p.stem for p in sorted(in_arg.glob("*.yaml"))] if in_arg.is_dir() else [in_arg.stem]
        for st in stems:
            (out_dir / f"{st}_model_0.cif").write_text("data_boltz\n#\n", encoding="utf-8")
            (out_dir / f"confidence_{st}_model_0.json").write_text(
                json.dumps(
                    {
                        "pair_chains_iptm": {"2": {"0": 0.25, "1": 0.84}},
                        "ligand_iptm": 0.58,
                        "protein_iptm": 0.91,
                        "complex_iplddt": 0.87,
                    }
                ),
                encoding="utf-8",
            )
            (out_dir / f"affinity_{st}.json").write_text(
                json.dumps({"affinity_pred_value": -1.8, "affinity_probability_binary": 0.89}),
                encoding="utf-8",
            )
        return 0, "ok", ""

    boltz_exec = _MockExecutor(_boltz_handler)
    boltz = Boltz2Backend(
        boltz_bin=fake_boltz_bin,
        accelerator="cuda",
        executor=boltz_exec,
    )
    req_b1 = PredictionRequest(
        target_slug="sarm1-dimer",
        target_hash="h_sarm1",
        protein_sequence="M" * 30,
        protein_chains=[{"id": "A", "sequence": "M" * 30}, {"id": "B", "sequence": "M" * 30}],
        inchikey=ik,
        ligand_smiles=std_smi,
        output_dir=tmp_path / "boltz_runs",
    )
    smi2, ik2 = _make_distinct_smiles(2)[1]
    req_b2 = req_b1.model_copy(update={"inchikey": ik2, "ligand_smiles": smi2})
    batch_res = boltz.predict_batch([req_b1, req_b2])
    assert len(boltz_exec.calls) == 1  # Single batched directory subprocess invocation!
    boltz_cmd = boltz_exec.calls[0][0]
    assert "--accelerator" in boltz_cmd and boltz_cmd[boltz_cmd.index("--accelerator") + 1] == "gpu"
    assert "--no_kernels" not in boltz_cmd
    assert batch_res[0].iptm == pytest.approx(0.84)
    assert batch_res[0].affinity_probability == pytest.approx(0.89)
    assert batch_res[0].raw_metrics["per_chain_pair_iptm"] == {"0": 0.25, "1": 0.84}

    # 2. Chai1Backend
    fake_chai_bin = tmp_path / "chai-lab"
    fake_chai_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def _chai_handler(cmd: list[str]) -> tuple[int, str, str]:
        fasta = Path(cmd[2])
        assert ">protein|name=chain_A" in fasta.read_text(encoding="utf-8")
        out_dir = Path(cmd[3])
        (out_dir / "pred.model_idx_0.cif").write_text("data_chai\n#\n", encoding="utf-8")
        np.savez(
            out_dir / "scores.model_idx_0.npz",
            aggregate_score=np.array([0.7912]),
            iptm=np.array([0.7654]),
            ptm=np.array([0.8821]),
        )
        return 0, "chai ok", ""

    chai_exec = _MockExecutor(_chai_handler)
    chai = Chai1Backend(chai_bin=fake_chai_bin, executor=chai_exec)
    res_chai = chai.predict(
        PredictionRequest(
            target_slug="pin1-apo",
            target_hash="h_pin1",
            protein_sequence="M" * 25,
            inchikey=ik,
            ligand_smiles=std_smi,
            preset="fast",
            output_dir=tmp_path / "chai_runs",
        )
    )
    assert chai_exec.calls[0][0][:2] == [str(fake_chai_bin), "fold"]
    assert res_chai.primary_score_key == "aggregate_score"
    assert res_chai.primary_score == pytest.approx(0.7912)
    assert res_chai.iptm == pytest.approx(0.7654)

    # 3. ProtenixBackend
    fake_protenix_bin = tmp_path / "protenix"
    fake_protenix_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def _protenix_handler(cmd: list[str]) -> tuple[int, str, str]:
        in_json = Path(cmd[cmd.index("--input") + 1])
        jobs = json.loads(in_json.read_text(encoding="utf-8"))
        assert jobs[0]["sequences"][1]["ligand"]["ligand"] == "CCD_NAD"
        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
        (out_dir / f"{jobs[0]['name']}_sample_0.cif").write_text("data_protenix\n#\n", encoding="utf-8")
        (out_dir / f"{jobs[0]['name']}_summary_confidence_sample_0.json").write_text(
            json.dumps(
                {
                    "ranking_score": 0.854,
                    "ptm": 0.901,
                    "chain_pair_iptm": [[0.95, 0.90, 0.81], [0.90, 0.98, 0.40], [0.81, 0.40, 0.99]],
                }
            ),
            encoding="utf-8",
        )
        return 0, "protenix ok", ""

    prot_exec = _MockExecutor(_protenix_handler)
    protenix = ProtenixBackend(protenix_bin=fake_protenix_bin, executor=prot_exec)
    res_prot = protenix.predict(
        PredictionRequest(
            target_slug="15-pgdh-holo",
            target_hash="h_pgdh",
            protein_sequence="M" * 35,
            cofactors=[{"chain_id": "B", "ccd": "NAD"}],
            ligand_chain_id="C",
            inchikey=ik,
            ligand_smiles=std_smi,
            output_dir=tmp_path / "protenix_runs",
        )
    )
    assert prot_exec.calls[0][0][:2] == [str(fake_protenix_bin), "predict"]
    assert res_prot.primary_score == pytest.approx(0.854)
    assert res_prot.scores["chain_pair_iptm"] == pytest.approx(0.81)

    # 4. VinaBackend & GninaBackend
    fake_vina_bin = tmp_path / "vina"
    fake_vina_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    receptor_pdbqt = tmp_path / "receptor.pdbqt"
    receptor_pdbqt.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n", encoding="utf-8")

    def _vina_handler(cmd: list[str]) -> tuple[int, str, str]:
        lig_in = Path(cmd[cmd.index("--ligand") + 1])
        out_p = Path(cmd[cmd.index("--out") + 1])
        out_p.write_text(
            "MODEL 1\nREMARK VINA RESULT:    -9.400      0.000      0.000\n"
            + lig_in.read_text(encoding="utf-8")
            + "ENDMDL\n",
            encoding="utf-8",
        )
        return 0, "   1       -9.4      0.000      0.000\n", ""

    vina_exec = _MockExecutor(_vina_handler)
    vina = VinaBackend(vina_bin=fake_vina_bin, executor=vina_exec)
    res_vina = vina.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h_ehmt2",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles=std_smi,
            receptor_path=receptor_pdbqt,
            pocket_center=(10.0, -4.5, 22.0),
            pocket_box_size=(20.0, 20.0, 20.0),
            preset="fast",
            output_dir=tmp_path / "vina_runs",
        )
    )
    assert "--center_x" in vina_exec.calls[0][0]
    assert res_vina.primary_score == pytest.approx(-9.4)
    assert res_vina.score_direction == "lower_is_better"
    assert res_vina.pose_path is not None and res_vina.pose_path.suffix == ".sdf"

    fake_gnina_bin = tmp_path / "gnina"
    fake_gnina_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    def _gnina_handler(cmd: list[str]) -> tuple[int, str, str]:
        out_sdf = Path(cmd[cmd.index("-o") + 1])
        _write_3d_sdf(
            out_sdf,
            [
                (
                    std_smi,
                    "gnina_top",
                    {"CNNscore": "0.8612", "CNNaffinity": "7.53", "minimizedAffinity": "-8.95"},
                )
            ],
        )
        return 0, "gnina ok", ""

    gnina_exec = _MockExecutor(_gnina_handler)
    gnina = GninaBackend(gnina_bin=fake_gnina_bin, accelerator="cpu", executor=gnina_exec)
    res_gnina = gnina.predict(
        PredictionRequest(
            target_slug="ehmt2-set-holo",
            target_hash="h_ehmt2",
            protein_sequence="",
            inchikey=ik,
            ligand_smiles=std_smi,
            receptor_path=receptor_pdbqt,
            pocket_center=(1.0, 2.0, 3.0),
            pocket_box_size=(18.0, 18.0, 18.0),
            output_dir=tmp_path / "gnina_runs",
        )
    )
    assert "--no_gpu" in gnina_exec.calls[0][0]
    assert res_gnina.primary_score_key == "cnn_score"
    assert res_gnina.primary_score == pytest.approx(0.8612)
    assert res_gnina.scores["vina_affinity_kcal"] == pytest.approx(-8.95)

    # 5. DockerExecutor command wrapping
    docker_inner = _MockExecutor(lambda _cmd: (0, "container ok", ""))
    d_exec = DockerExecutor(
        "ghcr.io/example/boltz2:2.2.1",
        gpus="all",
        mounts=[(tmp_path, Path("/work"))],
        inner_executor=docker_inner,
    )
    rc, out_txt, _, _, _ = d_exec.run(["boltz", "predict", "/work/in.yaml"], env={"SEED": "42"})
    assert rc == 0 and out_txt == "container ok"
    d_cmd = docker_inner.calls[0][0]
    assert d_cmd[:5] == ["docker", "run", "--rm", "--gpus", "all"]
    assert "ghcr.io/example/boltz2:2.2.1" in d_cmd


def test_oos_decoy_deck_n50_overlap_exclusion_emp_quantiles_and_linear_delta_z() -> None:
    all_mols = _make_distinct_smiles(62)
    panel_mols = all_mols[:10]  # 5 actives + 5 inactives
    oos_mols = all_mols[10:60]  # 50 independent OOS decoys

    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7"},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": [
            {"id": f"c_{i}", "inchikey": ik, "smiles": smi, "label": 1 if i < 5 else 0}
            for i, (smi, ik) in enumerate(panel_mols)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    preds = [
        {
            "inchikey": ik,
            "score_intended": (0.82 + 0.02 * i) if i < 5 else (0.15 + 0.02 * i),
            "score_control": 0.12 + 0.01 * i,
        }
        for i, (_smi, ik) in enumerate(panel_mols)
    ]

    # 50 clean OOS decoys uniformly spanning [0.01, 0.50] + 1 overlapping manifest salt!
    oos_scores = [round(0.01 * (k + 1), 4) for k in range(50)]
    decoys = [
        {
            "smiles": smi,
            "score_intended": oos_scores[idx],
            "score_control": round(0.05 + 0.004 * idx, 4),
        }
        for idx, (smi, _ik) in enumerate(oos_mols)
    ]
    # Inject manifest candidate 0 as its HCl salt to verify salt-aware parent_inchikey overlap detection!
    decoys.append(
        {
            "smiles": f"{panel_mols[0][0]}.Cl",
            "score_intended": 0.99,
            "score_control": 0.99,
        }
    )

    rep = evaluate_paired_swap(
        manifest,
        preds,
        calibration_decoys=decoys,
        n_boot=300,
        n_perm=300,
    )
    cal = rep["calibration_table"]
    assert cal["calibration_mode"] == "out_of_sample_decoy_deck"
    assert cal["oos_decoy_deck"]["n_clean_decoys"] == 50
    assert cal["oos_decoy_deck"]["n_overlapping_excluded"] == 1
    assert cal["oos_decoy_deck"]["overlapping_inchikeys"] == [panel_mols[0][1]]
    assert any("overlapping swap manifest" in w for w in rep["evaluation_warnings"])

    expected_p90 = round(float(np.quantile(oos_scores, 0.90)), 4)
    expected_p95 = round(float(np.quantile(oos_scores, 0.95)), 4)
    assert cal["emp_p90"]["implied_raw_cutoff"] == pytest.approx(expected_p90)
    assert cal["emp_p95"]["implied_raw_cutoff"] == pytest.approx(expected_p95)
    assert cal["emp_p95"]["tp_surviving"] == 5

    dz = rep["paralog_selectivity_delta_z"]
    assert dz["evaluable"] is True
    assert dz["scale"] == "linear"
    assert dz["active_median_linear_delta_z"] > 3.0
    assert "logit" in dz["logit_delta_z_warning"].lower()

    # Strict mode raises ValueError on overlap
    with pytest.raises(ValueError, match="overlaps with a swap manifest"):
        evaluate_paired_swap(
            manifest,
            preds,
            calibration_decoys=decoys,
            fail_on_decoy_overlap=True,
            n_boot=50,
            n_perm=50,
        )


def test_noise_floor_guard_and_zero_median_control_edge_case() -> None:
    mols = _make_distinct_smiles(10)
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q9Y572"},
        "control_target": {"uniprot_id": "Q13546"},
        "candidates": [
            {"id": f"r_{i}", "inchikey": ik, "smiles": smi, "label": 1 if i < 5 else 0}
            for i, (smi, ik) in enumerate(mols)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    # Control probabilities are all <= 0.144 (noise floor <= 0.25), yet rank actives slightly above
    # inactives producing control ROC-AUC = 0.76 >= 0.65!
    ctrl_pos = [0.144, 0.120, 0.082, 0.075, 0.040]
    ctrl_neg = [0.090, 0.080, 0.050, 0.030, 0.020]
    preds = [
        {
            "inchikey": mols[i][1],
            "score_intended": (0.84 + 0.02 * i) if i < 5 else (0.05 + 0.01 * i),
            "score_control": ctrl_pos[i] if i < 5 else ctrl_neg[i - 5],
        }
        for i in range(10)
    ]
    rep = evaluate_paired_swap(manifest, preds, noise_floor_cutoff=0.25, n_boot=200, n_perm=200)
    nf = rep["noise_floor_diagnostics"]
    assert rep["control_roc_auc"]["estimate"] == pytest.approx(0.76)
    assert nf["triggered"] is True
    assert nf["control_max_raw"] == pytest.approx(0.144)
    assert nf["intended_median_pos_raw"] == pytest.approx(0.88)
    assert nf["control_median_pos_raw"] == pytest.approx(0.082)
    assert nf["probability_fold_margin"] == pytest.approx(0.88 / 0.082, rel=1e-3)
    assert nf["warning"] is not None
    assert any("noise-floor warning" in w.lower() for w in rep["evaluation_warnings"])

    # Edge case: control_median_pos_raw == 0.0 must NEVER divide by zero or emit non-JSON inf/NaN!
    zero_ctrl_pos = [0.10, 0.05, 0.0, 0.0, 0.0]
    zero_ctrl_neg = [0.0, 0.0, 0.0, 0.0, 0.0]
    preds_zero = [
        {
            "inchikey": mols[i][1],
            "score_intended": (0.80 + 0.02 * i) if i < 5 else (0.05 + 0.01 * i),
            "score_control": zero_ctrl_pos[i] if i < 5 else zero_ctrl_neg[i - 5],
        }
        for i in range(10)
    ]
    rep_zero = evaluate_paired_swap(manifest, preds_zero, n_boot=200, n_perm=200)
    nf_zero = rep_zero["noise_floor_diagnostics"]
    assert nf_zero["triggered"] is True
    assert nf_zero["control_median_pos_raw"] == 0.0
    assert nf_zero["probability_fold_margin"] is None
    assert nf_zero["probability_fold_margin_unbounded"] is True
    # Strict RFC 8259 JSON check (rejects NaN / Infinity)
    strict_json = json.dumps(rep_zero, allow_nan=False)
    assert json.loads(strict_json)["noise_floor_diagnostics"]["triggered"] is True


def test_sar_regime_switching_guard_and_continuous_affinity_did() -> None:
    mols = _make_distinct_smiles(8)
    pairs = [
        {
            "pair_id": f"pair_{i}",
            "active_id": f"m_{i}",
            "active_inchikey": mols[i][1],
            "inactive_id": f"m_{i + 4}",
            "inactive_inchikey": mols[i + 4][1],
            "tanimoto": 0.72,
        }
        for i in range(4)
    ]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "P15428"},
        "control_target": {"uniprot_id": "Q13526"},
        "candidates": [
            {"id": f"m_{i}", "inchikey": ik, "smiles": smi, "label": 1 if i < 4 else 0}
            for i, (smi, ik) in enumerate(mols)
        ],
        "close_analog_pairs": pairs,
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    # 1. Ceiling-saturated pocket (active probs >= 0.88, close-analog inactives also high ~0.90 on prob,
    # while continuous affinity_pred_value cleanly separates active -2.8 vs inactive -0.4 log10 uM!)
    sat_preds = [
        {
            "inchikey": mols[i][1],
            "score_intended": (0.91 + 0.01 * i) if i < 4 else (0.92 - 0.01 * (i - 4)),
            "score_control": 0.15,
            "aff_int": (-2.8 - 0.2 * i) if i < 4 else (-0.4 + 0.1 * (i - 4)),
            "aff_ctrl": 1.2,
        }
        for i in range(8)
    ]
    rep_sat = evaluate_paired_swap(
        manifest,
        sat_preds,
        affinity_intended_col="aff_int",
        affinity_control_col="aff_ctrl",
        n_boot=200,
        n_perm=200,
    )
    assert rep_sat["sar_regime_advisory"] == "CEILING_SATURATED_SWITCH_TO_CONTINUOUS_AFFINITY"
    comp = rep_sat["continuous_affinity_comparison"]
    assert comp is not None
    assert comp["saturation_triggered"] is True
    assert comp["recommended_did_regime"] == "neg_affinity_did"
    assert comp["neg_affinity_did"]["did_positive_rate"]["rate"] == 1.0
    assert comp["neg_affinity_did"]["mean_did"] > 2.0

    # 2. Unsaturated pocket (active probs < 0.65)
    unsat_preds = [
        {
            "inchikey": mols[i][1],
            "score_intended": (0.52 + 0.03 * i) if i < 4 else (0.12 + 0.02 * (i - 4)),
            "score_control": 0.10,
        }
        for i in range(8)
    ]
    rep_unsat = evaluate_paired_swap(manifest, unsat_preds, n_boot=200, n_perm=200)
    assert rep_unsat["sar_regime_advisory"] == "UNSATURATED_STAY_ON_PROBABILITY"


def test_cli_benchmark_subcommands_backwards_compat_and_json_stdout_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from functools import partial

    from litmus_bio.benchmark import swap_workflow as sw_mod

    fast_eval = partial(evaluate_paired_swap, n_boot=100, n_perm=100)
    monkeypatch.setattr(cli, "evaluate_paired_swap", fast_eval)
    monkeypatch.setattr(sw_mod, "evaluate_paired_swap", fast_eval)
    monkeypatch.setattr(cli.sys.stderr, "isatty", lambda: True)
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cli_cache"))
    runner = CliRunner()

    # 1. Existing backwards-compatible `litmus benchmark --uniprot P15428 --json`
    r_legacy = runner.invoke(cli.app, ["benchmark", "--uniprot", "P15428", "--json"])
    assert r_legacy.exit_code == 0, r_legacy.output
    assert json.loads(r_legacy.stdout)["uniprot_id"] == "P15428"

    # 2. `litmus benchmark backends --json`
    r_backends = runner.invoke(cli.app, ["benchmark", "backends", "--json"])
    assert r_backends.exit_code == 0, r_backends.output
    b_names = {b["name"] for b in json.loads(r_backends.stdout)["backends"]}
    assert {"boltz2", "chai1", "external", "gnina", "protenix", "vina"} == b_names
    assert len(describe_backends()) >= 6

    # 3. `litmus benchmark run --backend external --score --json` + `litmus benchmark compare --json`
    mols = _make_distinct_smiles(6)
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7", "target_slug": "ehmt2-set-holo", "target_hash": "hash_ehmt2_cli"},
        "control_target": {"uniprot_id": "P15428", "target_slug": "15-pgdh-holo", "target_hash": "hash_pgdh_cli"},
        "candidates": [
            {"id": f"id_{i}", "inchikey": ik, "smiles": smi, "label": 1 if i < 3 else 0}
            for i, (smi, ik) in enumerate(mols)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    m_path = tmp_path / "swap_manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    ext_csv = tmp_path / "glide_scores.csv"
    with ext_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["inchikey", "target_slug", "score"])
        w.writeheader()
        for i, (_smi, ik) in enumerate(mols):
            w.writerow(
                {
                    "inchikey": ik,
                    "target_slug": "ehmt2-set-holo",
                    "score": f"{(-9.8 - 0.2 * i) if i < 3 else (-5.1 - 0.1 * i):.3f}",
                }
            )
            w.writerow(
                {
                    "inchikey": ik,
                    "target_slug": "15-pgdh-holo",
                    "score": f"{-5.0 - 0.1 * i:.3f}",
                }
            )

    out_preds = tmp_path / "emitted_preds.csv"
    r_run = runner.invoke(
        cli.app,
        [
            "benchmark",
            "run",
            "--manifest",
            str(m_path),
            "--backend",
            "external",
            "--model-version",
            "glide-sp-2026",
            "--score-direction",
            "lower",
            "--scores-csv",
            str(ext_csv),
            "--output",
            str(out_preds),
            "--score",
            "--json",
        ],
    )
    assert r_run.exit_code == 0, r_run.output
    run_payload = json.loads(r_run.stdout)
    assert run_payload["swap_evaluation"]["intended_roc_auc"]["estimate"] == 1.0
    assert out_preds.is_file()

    r_cmp = runner.invoke(
        cli.app,
        [
            "benchmark",
            "compare",
            "--target-hash",
            "hash_ehmt2_cli",
            "--models",
            "glide-sp-2026,boltz-2.2.1",
            "--json",
        ],
    )
    assert r_cmp.exit_code == 0, r_cmp.output
    cmp_payload = json.loads(r_cmp.stdout)
    by_m = {s["model_version"]: s for s in cmp_payload["per_model_summary"]}
    assert by_m["glide-sp-2026"]["n_cached"] == 6
    assert by_m["glide-sp-2026"]["best_raw_score"] < -9.0

    # 4. `litmus score-swap` CLI with `--calibration-decoys`, `--noise-floor-cutoff`, and affinity cols
    decoys_mols = _make_distinct_smiles(18)[6:]
    dec_csv = tmp_path / "decoys.csv"
    with dec_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles", "score_intended", "score_control"])
        w.writeheader()
        for idx, (smi, _ik) in enumerate(decoys_mols):
            w.writerow(
                {
                    "smiles": smi,
                    "score_intended": f"{-4.5 - 0.1 * idx:.3f}",
                    "score_control": f"{-4.4 - 0.1 * idx:.3f}",
                }
            )

    r_score = runner.invoke(
        cli.app,
        [
            "score-swap",
            "--manifest",
            str(m_path),
            "--predictions",
            str(out_preds),
            "--lower-is-better",
            "--calibration-decoys",
            str(dec_csv),
            "--json",
        ],
    )
    assert r_score.exit_code == 0, r_score.output
    score_payload = json.loads(r_score.stdout)
    assert score_payload["calibration_table"]["calibration_mode"] == "out_of_sample_decoy_deck"
    assert score_payload["intended_roc_auc"]["estimate"] == 1.0


def test_v3000_enhanced_stereo_sdf_and_legacy_boltz_disk_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. V3000 STERAC1 (STEREO_AND racemic enhanced stereogroup) in SDF must NOT collapse onto absolute (S)/(R)
    abs_mol = Chem.MolFromSmiles("C[C@H](O)c1ccccc1")
    assert abs_mol is not None
    chiral_idx = next(
        a.GetIdx() for a in abs_mol.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    )
    rac_rw = Chem.RWMol(abs_mol)
    sg = Chem.CreateStereoGroup(Chem.StereoGroupType.STEREO_AND, rac_rw, [chiral_idx])
    rac_rw.SetStereoGroups([sg])
    rac_mol = rac_rw.GetMol()
    rac_mol.SetProp("_Name", "racemic_v3000")
    rac_mol.SetProp("score", "0.715")

    v3k_sdf = tmp_path / "v3000_racemic.sdf"
    writer = Chem.SDWriter(str(v3k_sdf))
    writer.SetForceV3000(True)
    writer.write(rac_mol)
    writer.close()

    ext_v3k = ExternalImportBackend(
        scores_path=v3k_sdf,
        model_version="v3000-stereo-v1",
        score_direction="higher",
    )
    _, _, rac_ik, _ = standardize_single_api_parent("C[C@H](O)c1ccccc1 |&1:1|")
    _, _, abs_ik, _ = standardize_single_api_parent("C[C@H](O)c1ccccc1")
    assert rac_ik != abs_ik

    pred_v3k = ext_v3k.predict(
        PredictionRequest(
            target_slug="t",
            target_hash="h",
            protein_sequence="",
            inchikey=rac_ik,
            ligand_smiles="C[C@H](O)c1ccccc1 |&1:1|",
            output_dir=tmp_path,
        )
    )
    assert pred_v3k.primary_score == pytest.approx(0.715)
    assert "STEREO_AND" in pred_v3k.raw_metrics["enhanced_stereo_groups"]
    with pytest.raises(KeyError):
        ext_v3k.predict(
            PredictionRequest(
                target_slug="t",
                target_hash="h",
                protein_sequence="",
                inchikey=abs_ik,
                ligand_smiles="C[C@H](O)c1ccccc1",
                output_dir=tmp_path,
            )
        )

    # 2. Legacy `boltz_outputs` read-only fallback recovery when `model_runs/boltz2` is empty
    from litmus_bio.benchmark import runner as runner_mod
    from litmus_bio.benchmark.geometry import PoseGeometrySummary

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    _, std_smi, ik, _ = standardize_single_api_parent(smi)
    legacy_root = tmp_path / "legacy_boltz_outputs"
    new_root = tmp_path / "new_model_runs"
    run_dir = legacy_root / f"pin1-apo_{ik}_full"
    out_dir = run_dir / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "pin1_model_0.cif").write_text("data_legacy\n#\n", encoding="utf-8")
    (out_dir / "affinity_pin1.json").write_text(
        json.dumps({"affinity_probability_binary": 0.7712, "affinity_pred_value": -1.1}),
        encoding="utf-8",
    )
    (out_dir / "confidence_pin1_model_0.json").write_text(
        json.dumps({"pair_chains_iptm": {"1": {"0": 0.83}}, "complex_iplddt": 0.90}),
        encoding="utf-8",
    )
    (run_dir / "litmus_provenance.json").write_text(
        json.dumps(
            {
                "target_slug": "pin1-apo",
                "target_hash": "hash_pin1_legacy",
                "inchikey": ik,
                "canonical_smiles": std_smi,
                "model_version": "boltz-2.2.1",
                "preset": "full",
                "run_id": "legacy_run_01",
                "first_folded_at_utc": "2026-03-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(runner_mod, "BOLTZ_OUT_ROOT", legacy_root)
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", new_root)
    monkeypatch.setattr(
        runner_mod,
        "analyze_cif_binding_geometry",
        lambda *a, **kw: PoseGeometrySummary(total_hbonds=1, ligand_plddt=90.0),
    )

    cache = LitmusCache(tmp_path / "recovery.db")
    recovered = predict_or_reuse_complex(
        target_slug="pin1-apo",
        target_hash="hash_pin1_legacy",
        sequence="M" * 20,
        inchikey=ik,
        canonical_smiles=std_smi,
        preset="full",
        backend="boltz2",
        cache=cache,
    )
    assert recovered["execution_status"] == "reused_cache"
    assert recovered["primary_score"] == pytest.approx(0.7712)
    assert recovered["run_id"] == "legacy_run_01"

    # Also exercise run_swap_manifest_with_backend direct Python invocation
    mols = _make_distinct_smiles(4)
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7", "target_slug": "t_int", "target_hash": "h_int"},
        "control_target": {"uniprot_id": "P15428", "target_slug": "t_ctl", "target_hash": "h_ctl"},
        "candidates": [
            {"id": f"k_{i}", "inchikey": m_ik, "smiles": m_smi, "label": 1 if i < 2 else 0}
            for i, (m_smi, m_ik) in enumerate(mols)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    scores_p = tmp_path / "sdk_ext.csv"
    with scores_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["inchikey", "target_slug", "score"])
        w.writeheader()
        for i, (_ms, mik) in enumerate(mols):
            w.writerow({"inchikey": mik, "target_slug": "t_int", "score": 0.9 if i < 2 else 0.1})
            w.writerow({"inchikey": mik, "target_slug": "t_ctl", "score": 0.1})
    sdk_rep = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": scores_p, "model_version": "sdk-ext-1", "score_direction": "higher"},
        score=True,
        n_boot=100,
        n_perm=100,
        cache=cache,
    )
    assert sdk_rep["swap_evaluation"]["intended_roc_auc"]["estimate"] == 1.0


def test_external_unscoped_swap_guard_split_tables_and_fresh_cache_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "ext_cache"))
    cache = LitmusCache(tmp_path / "ext_cache" / "litmus_bio.db")
    mols = _make_distinct_smiles(4)
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7", "target_slug": "t_int", "target_hash": "h_int"},
        "control_target": {"uniprot_id": "P15428", "target_slug": "t_ctl", "target_hash": "h_ctl"},
        "candidates": [
            {"id": f"u_{i}", "inchikey": m_ik, "smiles": m_smi, "label": 1 if i < 2 else 0}
            for i, (m_smi, m_ik) in enumerate(mols)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Single unscoped table (no target_slug / uniprot_id) MUST fail closed for a paired swap!
    unscoped_csv = tmp_path / "unscoped.csv"
    with unscoped_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles", "score"])
        w.writeheader()
        for i, (ms, _mik) in enumerate(mols):
            w.writerow({"smiles": ms, "score": 0.9 if i < 2 else 0.1})

    ext_unscoped = ExternalImportBackend(
        scores_path=unscoped_csv, model_version="glide-v1", score_direction="higher"
    )
    assert ext_unscoped.has_target_scoping is False
    with pytest.raises(ValueError, match="unscoped external scores table"):
        ext_unscoped.build_paired_swap_predictions(manifest)
    with pytest.raises(ValueError, match="unscoped external scores table"):
        run_swap_manifest_with_backend(manifest, backend=ext_unscoped, cache=cache)

    cli_res_bad = CliRunner().invoke(
        cli.app,
        [
            "benchmark",
            "run",
            "--manifest",
            str(m_path),
            "--backend",
            "external",
            "--model-version",
            "glide-v1",
            "--scores-csv",
            str(unscoped_csv),
            "--json",
        ],
    )
    assert cli_res_bad.exit_code != 0

    # Separate --scores-csv-intended + --scores-csv-control unscoped tables work cleanly
    # and surface quarantined mixtures in `benchmark run --json`!
    ctrl_csv = tmp_path / "unscoped_ctrl.csv"
    with ctrl_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles", "score"])
        w.writeheader()
        for ms, _mik in mols:
            w.writerow({"smiles": ms, "score": 0.12})
        w.writerow(
            {
                "smiles": "CCCCCCc1ccc(O)cc1O.Nc1c2ccccc2nc2ccccc12",
                "score": 0.99,
            }
        )

    cli_res_split = CliRunner().invoke(
        cli.app,
        [
            "benchmark",
            "run",
            "--manifest",
            str(m_path),
            "--backend",
            "external",
            "--model-version",
            "glide-v1",
            "--scores-csv-intended",
            str(unscoped_csv),
            "--scores-csv-control",
            str(ctrl_csv),
            "--json",
        ],
    )
    assert cli_res_split.exit_code == 0, cli_res_split.output
    split_payload = json.loads(cli_res_split.stdout)
    assert split_payload["execution_counts"]["n_quarantined_mixtures"] == 1
    assert len(split_payload["quarantined_mixtures"]) == 1

    # 2. Updating scores in CSV under the SAME model_version returns fresh scores (no stale cache!)
    # and missing rows (KeyError) are NEVER sticky `external_failed` rows after fixing the CSV!
    partial_csv = tmp_path / "evolving.csv"
    with partial_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["inchikey", "target_slug", "score"])
        w.writeheader()
        # Omit mols[3] initially so it fails with KeyError
        for i, (_ms, mik) in enumerate(mols[:3]):
            w.writerow({"inchikey": mik, "target_slug": "t_int", "score": 0.90})
            w.writerow({"inchikey": mik, "target_slug": "t_ctl", "score": 0.10})

    rep_partial = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": partial_csv, "model_version": "same-ver-v1", "score_direction": "higher"},
        cache=cache,
    )
    assert rep_partial["execution_counts"]["n_failed"] == 2
    assert (
        cache.get_cached_fold(
            target_hash="h_int",
            inchikey=mols[3][1],
            model_version="same-ver-v1",
            preset="full",
        )
        is None
    )

    # Fix CSV by adding mols[3] AND changing mols[0] score from 0.90 -> 0.42 under the SAME model_version
    with partial_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["inchikey", "target_slug", "score"])
        w.writeheader()
        for i, (_ms, mik) in enumerate(mols):
            new_s = 0.42 if i == 0 else (0.85 if i == 1 else 0.10)
            w.writerow({"inchikey": mik, "target_slug": "t_int", "score": new_s})
            w.writerow({"inchikey": mik, "target_slug": "t_ctl", "score": 0.10})

    rep_fixed = run_swap_manifest_with_backend(
        manifest,
        backend="external",
        backend_kwargs={"scores_path": partial_csv, "model_version": "same-ver-v1", "score_direction": "higher"},
        cache=cache,
    )
    assert rep_fixed["execution_counts"]["n_failed"] == 0
    assert rep_fixed["execution_counts"]["n_reused_cache"] == 0
    by_ik = {r["inchikey"]: r for r in rep_fixed["predictions"]}
    assert by_ik[mols[0][1]]["score_intended"] == pytest.approx(0.42)
    assert by_ik[mols[3][1]]["score_intended"] == pytest.approx(0.10)

    # SQLite benchmark_folds was updated to 0.42 too
    db_updated = cache.get_cached_fold(
        target_hash="h_int",
        inchikey=mols[0][1],
        model_version="same-ver-v1",
        preset="full",
    )
    assert db_updated is not None and db_updated["primary_score"] == pytest.approx(0.42)


def test_vina_torsion_tree_reordered_pdbqt_and_rigid_fallback_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litmus_bio.benchmark import runner as runner_mod
    from litmus_bio.benchmark.backends.docking import (
        _bonds_physically_connected,
        _pdbqt_top_pose_to_sdf,
    )

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    mol_parent, std_smi, ik, _ = standardize_single_api_parent(smi)
    mol_h = Chem.AddHs(mol_parent)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol_h, params)
    AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=200)
    mol_3d = Chem.RemoveHs(mol_h)
    conf_3d = mol_3d.GetConformer(0)

    # Build a torsion-tree-permuted PDBQT (reversed atom order inside ROOT/BRANCH blocks)
    n_heavy = mol_3d.GetNumAtoms()
    permuted_order = list(reversed(range(n_heavy)))
    lines = ["MODEL 1", "REMARK VINA RESULT:   -8.750      0.000      0.000", "ROOT"]
    for serial, orig_idx in enumerate(permuted_order, 1):
        atom = mol_3d.GetAtomWithIdx(orig_idx)
        pos = conf_3d.GetAtomPosition(orig_idx)
        ad_t = "A" if (atom.GetSymbol() == "C" and atom.GetIsAromatic()) else atom.GetSymbol()
        aname = f"{atom.GetSymbol()}{serial}"[:4].ljust(4)
        lines.append(
            f"ATOM  {serial:5d} {aname} LIG A   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    +0.000 {ad_t:<2s}"
        )
    lines.extend(["ENDROOT", "TORSDOF 1", "ENDMDL", ""])
    reordered_pdbqt = "\n".join(lines)

    out_sdf = _pdbqt_top_pose_to_sdf(
        reordered_pdbqt,
        std_smi,
        tmp_path / "unscrambled.sdf",
        vina_affinity_kcal=-8.75,
    )
    loaded = next(iter(Chem.SDMolSupplier(str(out_sdf), removeHs=False)))
    assert loaded is not None
    assert _bonds_physically_connected(loaded)
    assert Chem.MolToInchiKey(Chem.RemoveHs(loaded)) == ik

    # Mismatched heavy-atom count MUST fail closed (never fabricate an embedded conformer!)
    truncated_pdbqt = "\n".join(lines[:8] + ["ENDROOT", "TORSDOF 0", "ENDMDL", ""])
    with pytest.raises(ValueError, match="heavy-atom count"):
        _pdbqt_top_pose_to_sdf(
            truncated_pdbqt,
            std_smi,
            tmp_path / "should_not_exist.sdf",
            vina_affinity_kcal=-8.75,
        )

    # Rigid Gasteiger fallback records ligand_prep + warnings on PredictionResult and SQLite scores_json
    fake_vina = tmp_path / "vina"
    fake_vina.write_text("#!/bin/sh\n", encoding="utf-8")
    rec_pdbqt = tmp_path / "rec.pdbqt"
    rec_pdbqt.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="requires optional `meeko`"):
        VinaBackend(vina_bin=fake_vina, allow_rigid_fallback=False, executor=_MockExecutor(lambda _c: (0, "", ""))).predict(
            PredictionRequest(
                target_slug="t",
                target_hash="h",
                protein_sequence="",
                inchikey=ik,
                ligand_smiles=std_smi,
                receptor_path=rec_pdbqt,
                pocket_center=(0.0, 0.0, 0.0),
                pocket_box_size=(20.0, 20.0, 20.0),
                output_dir=tmp_path / "strict_vina",
            )
        )

    def _vina_handler(cmd: list[str]) -> tuple[int, str, str]:
        lig_in = Path(cmd[cmd.index("--ligand") + 1])
        out_p = Path(cmd[cmd.index("--out") + 1])
        out_p.write_text(
            "MODEL 1\nREMARK VINA RESULT:   -9.100      0.000      0.000\n"
            + lig_in.read_text(encoding="utf-8")
            + "ENDMDL\n",
            encoding="utf-8",
        )
        return 0, "", ""

    vina_fb = VinaBackend(vina_bin=fake_vina, executor=_MockExecutor(_vina_handler))
    monkeypatch.setattr(runner_mod, "MODEL_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(runner_mod, "prune_transient_boltz_scratch", lambda *a, **kw: {})
    cache = LitmusCache(tmp_path / "vina_prov.db")
    rec = predict_or_reuse_complex(
        target_slug="ehmt2",
        target_hash="h_ehmt2_vina",
        sequence="",
        inchikey=ik,
        canonical_smiles=std_smi,
        receptor_path=rec_pdbqt,
        pocket_center=(0.0, 0.0, 0.0),
        pocket_box_size=(20.0, 20.0, 20.0),
        backend=vina_fb,
        cache=cache,
    )
    assert rec["warnings"] and "TORSDOF 0" in rec["warnings"][0]
    db_row = cache.get_cached_fold(
        target_hash="h_ehmt2_vina",
        inchikey=ik,
        model_version="vina-1.2.5",
        preset="full",
    )
    assert db_row is not None
    parsed_scores = json.loads(db_row["scores_json"])
    assert parsed_scores["_ligand_prep"] == "rigid_gasteiger_fallback"
    assert parsed_scores["_warnings"]


def test_chai_ccd_smiles_non_prob_advisories_unrounded_cutoff_enantiomer_oos_and_legacy_iptm(
    tmp_path: Path,
) -> None:
    from litmus_bio.benchmark.backends.chai1 import build_chai_fasta

    # 1. Chai cofactor CCD -> valid SMILES for known physiological CCDs, ValueError on unknown CCD
    fasta_ok = build_chai_fasta(
        PredictionRequest(
            target_slug="15-pgdh",
            target_hash="h",
            protein_sequence="M" * 20,
            cofactors=[{"chain_id": "B", "ccd": "NAP"}],
            ligand_chain_id="C",
            inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
            ligand_smiles="Cc1ccc(=O)n(-c2ccccc2)c1",
            output_dir=tmp_path,
        )
    )
    fasta_lines = [ln for ln in fasta_ok.splitlines() if ln.strip()]
    nap_smi_line = fasta_lines[fasta_lines.index(">ligand|name=cofactor_B_NAP") + 1]
    assert nap_smi_line != "NAP" and Chem.MolFromSmiles(nap_smi_line) is not None

    with pytest.raises(ValueError, match="not in the built-in CCD-to-SMILES table"):
        build_chai_fasta(
            PredictionRequest(
                target_slug="unknown-cof",
                target_hash="h",
                protein_sequence="M" * 20,
                cofactors=[{"chain_id": "B", "ccd": "ZZ9"}],
                inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
                ligand_smiles="Cc1ccc(=O)n(-c2ccccc2)c1",
                output_dir=tmp_path,
            )
        )

    # 2. Legacy default extract_confidence_metrics(conf) with binder_chain_index=1 prefers ligand_iptm
    legacy_conf = {"pair_chains_iptm": {"1": {"0": 0.30}}, "ligand_iptm": 0.70}
    assert extract_confidence_metrics(legacy_conf) == (pytest.approx(0.70), None)

    # 3. Unbounded higher_is_better scores (e.g. GNINA cnn_affinity 5.0..9.0):
    #    - sar_regime_advisory == NOT_APPLICABLE_NON_PROBABILITY_SCORE
    #    - noise_floor_diagnostics["status"] == NOT_APPLICABLE_NON_PROBABILITY_SCORE (applicable=False)
    #    - _LOGIT_DELTA_Z_WARNING NOT added to evaluation_warnings!
    base_mols = _make_distinct_smiles(9)
    chiral_s = "C[C@H](O)c1ccccc1"
    chiral_r = "C[C@@H](O)c1ccccc1"
    _, std_s, ik_s, _ = standardize_single_api_parent(chiral_s)
    _, std_r, ik_r, _ = standardize_single_api_parent(chiral_r)
    assert ik_s != ik_r and ik_s[:14] == ik_r[:14]

    panel = [(std_s, ik_s)] + base_mols[:9]
    manifest = {
        "schema_version": "litmus_swap_manifest_v1",
        "status": "APPROVED_FOR_FOLDING",
        "intended_target": {"uniprot_id": "Q96KQ7"},
        "control_target": {"uniprot_id": "P15428"},
        "candidates": [
            {"id": f"p_{i}", "inchikey": p_ik, "smiles": p_smi, "label": 1 if i < 5 else 0}
            for i, (p_smi, p_ik) in enumerate(panel)
        ],
        "close_analog_pairs": [],
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    unbounded_preds = [
        {
            "inchikey": panel[i][1],
            "score_intended": (8.2 + 0.1 * i) if i < 5 else (5.1 + 0.1 * i),
            "score_control": 5.0 + 0.05 * i,
        }
        for i in range(10)
    ]
    rep_unb = evaluate_paired_swap(manifest, unbounded_preds, higher_is_better=True, n_boot=100, n_perm=100)
    assert rep_unb["sar_regime_advisory"] == "NOT_APPLICABLE_NON_PROBABILITY_SCORE"
    assert rep_unb["sar_regime_diagnostics"]["applicable"] is False
    assert rep_unb["noise_floor_diagnostics"]["applicable"] is False
    assert rep_unb["noise_floor_diagnostics"]["status"] == "NOT_APPLICABLE_NON_PROBABILITY_SCORE"
    assert not any("logit" in w.lower() for w in rep_unb["evaluation_warnings"])

    # 4. Unrounded noise-floor cutoff boundary: 0.250004 > 0.25 must NOT trigger!
    boundary_preds = [
        {
            "inchikey": panel[i][1],
            "score_intended": (0.85 + 0.01 * i) if i < 5 else (0.05 + 0.01 * i),
            "score_control": ([0.250004, 0.18, 0.15, 0.12, 0.10][i] if i < 5 else [0.09, 0.07, 0.05, 0.04, 0.02][i - 5]),
        }
        for i in range(10)
    ]
    rep_bound = evaluate_paired_swap(
        manifest, boundary_preds, noise_floor_cutoff=0.25, n_boot=100, n_perm=100
    )
    assert rep_bound["noise_floor_diagnostics"]["triggered"] is False

    # 5. OOS decoy deck quarantines multi-API mixture rows without crashing AND warns (without excluding)
    #    on opposite-enantiomer decoys sharing 14-char connectivity with a manifest candidate!
    extra_decoys = _make_distinct_smiles(20)[10:16]
    oos_deck = [
        {"smiles": d_smi, "score_intended": 0.10 + 0.02 * idx, "score_control": 0.08}
        for idx, (d_smi, _dik) in enumerate(extra_decoys)
    ]
    oos_deck.append({"smiles": std_r, "score_intended": 0.15, "score_control": 0.09})
    oos_deck.append(
        {
            "smiles": "CCCCCCc1ccc(O)cc1O.Nc1c2ccccc2nc2ccccc12",
            "score_intended": 0.95,
            "score_control": 0.95,
        }
    )
    rep_oos = evaluate_paired_swap(
        manifest,
        boundary_preds,
        calibration_decoys=oos_deck,
        n_boot=100,
        n_perm=100,
    )
    oos_meta = rep_oos["calibration_table"]["oos_decoy_deck"]
    assert oos_meta["n_quarantined_mixtures"] == 1
    assert oos_meta["n_stereoisomer_connectivity_matches"] == 1
    assert oos_meta["stereoisomer_connectivity_inchikeys"] == [ik_r]
    assert oos_meta["n_clean_decoys"] == len(extra_decoys) + 1
    assert any("quarantined 1" in w.lower() for w in rep_oos["evaluation_warnings"])
    assert any("14-char inchikey block" in w.lower() for w in rep_oos["evaluation_warnings"])
