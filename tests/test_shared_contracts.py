"""Offline tests for shared data models, provider discovery, CLI extension hooks, and cache schema migrations."""

from __future__ import annotations

import importlib.metadata
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from litmus_bio.audit.models import AssayEvidenceItem, PdbCoCrystalHit
from litmus_bio.cache import LitmusCache
from litmus_bio.cli import app as root_cli_app
from litmus_bio.cli import register_extension
from litmus_bio.providers import (
    DEFAULT_PROVIDER_NAME,
    PROVIDER_ENTRY_POINT_GROUP,
    PROVIDER_ENV_VAR,
    DataProvider,
    PublicHTTPDataProvider,
    get_data_provider,
    list_data_providers,
)


@dataclass
class _FakeEntryPoint:
    name: str
    value: Any
    fail_load: Exception | None = None

    def load(self) -> Any:
        if self.fail_load is not None:
            raise self.fail_load
        return self.value


class _StubProvider:
    name = "stub_local"
    uses_network = False

    def is_available(self) -> bool:
        return True


def _sample_evidence_payload() -> dict[str, Any]:
    return {
        "source": "chembl",
        "assay_id": "CHEMBL12345",
        "relationship": "EXACT_STEREO",
        "outcome": "Active",
        "url": "https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL12345/",
    }


def _sample_pdb_payload() -> dict[str, Any]:
    return {
        "pdb_id": "1ABC",
        "ligand_comp_id": "LIG",
        "relationship": "EXACT_STEREO",
        "url": "https://www.rcsb.org/structure/1ABC",
    }


def test_assay_evidence_item_optional_metadata_defaults_and_roundtrip() -> None:
    assert "document_doi" not in AssayEvidenceItem.model_fields
    for existing in ("doi", "pmid", "patent_id"):
        assert existing in AssayEvidenceItem.model_fields

    legacy = AssayEvidenceItem.model_validate(_sample_evidence_payload())
    assert legacy.chembl_document_id is None
    assert legacy.cell_name is None
    assert legacy.cell_chembl_id is None
    assert legacy.doi is None
    assert legacy.pmid is None
    assert legacy.patent_id is None

    payload = {
        **_sample_evidence_payload(),
        "pmid": "12345678",
        "doi": "10.1021/acs.jmedchem.0000001",
        "patent_id": "US20250000001A1",
        "chembl_document_id": "CHEMBL999999",
        "cell_name": "HEK293",
        "cell_chembl_id": "CHEMBL3307241",
    }
    item = AssayEvidenceItem.model_validate(payload)
    reloaded = AssayEvidenceItem.model_validate_json(item.model_dump_json())
    assert reloaded == item
    assert reloaded.chembl_document_id == "CHEMBL999999"
    assert reloaded.cell_name == "HEK293"
    assert reloaded.cell_chembl_id == "CHEMBL3307241"
    assert reloaded.doi == "10.1021/acs.jmedchem.0000001"
    assert reloaded.pmid == "12345678"
    assert reloaded.patent_id == "US20250000001A1"

    with pytest.raises(ValueError):
        AssayEvidenceItem.model_validate({**_sample_evidence_payload(), "chembl_document_id": 123})


def test_pdb_cocrystal_hit_optional_citation_defaults_and_roundtrip() -> None:
    legacy = PdbCoCrystalHit.model_validate(_sample_pdb_payload())
    assert legacy.primary_citation_doi is None
    assert legacy.primary_citation_pmid is None

    payload = {
        **_sample_pdb_payload(),
        "primary_citation_doi": "10.1038/s41586-024-00000-0",
        "primary_citation_pmid": "87654321",
    }
    hit = PdbCoCrystalHit.model_validate(payload)
    reloaded = PdbCoCrystalHit.model_validate_json(hit.model_dump_json())
    assert reloaded == hit
    assert reloaded.primary_citation_doi == "10.1038/s41586-024-00000-0"
    assert reloaded.primary_citation_pmid == "87654321"


def test_default_public_http_provider_and_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_groups: list[str] = []

    def fake_entry_points(*, group: str) -> list[_FakeEntryPoint]:
        seen_groups.append(group)
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)

    provider = get_data_provider()
    assert isinstance(provider, PublicHTTPDataProvider)
    assert isinstance(provider, DataProvider)
    assert provider.name == DEFAULT_PROVIDER_NAME
    assert provider.uses_network is True
    assert provider.is_available() is True
    assert list_data_providers() == [DEFAULT_PROVIDER_NAME]
    assert seen_groups == [PROVIDER_ENTRY_POINT_GROUP, PROVIDER_ENTRY_POINT_GROUP]

    monkeypatch.setenv(PROVIDER_ENV_VAR, "   ")
    assert isinstance(get_data_provider(), PublicHTTPDataProvider)


def test_entry_point_discovery_factory_and_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    def _build_factory_provider() -> DataProvider:
        class _FactoryProvider:
            name = "factory_local"
            uses_network = False

            def is_available(self) -> bool:
                return True

        return _FactoryProvider()

    eps = [
        _FakeEntryPoint(name="stub_local", value=_StubProvider),
        _FakeEntryPoint(name="factory_local", value=_build_factory_provider),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: eps if group == PROVIDER_ENTRY_POINT_GROUP else [],
    )

    assert list_data_providers() == ["factory_local", "public_http", "stub_local"]

    monkeypatch.setenv(PROVIDER_ENV_VAR, "stub_local")
    from_env = get_data_provider()
    assert isinstance(from_env, _StubProvider)
    assert from_env.uses_network is False

    explicit = get_data_provider("factory_local")
    assert explicit.name == "factory_local"
    assert isinstance(explicit, DataProvider)

    explicit_default = get_data_provider("public_http")
    assert isinstance(explicit_default, PublicHTTPDataProvider)


def test_data_provider_fails_closed_on_invalid_registrations(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MissingProtocol:
        pass

    class _BadName:
        name = "   "
        uses_network = False

        def is_available(self) -> bool:
            return True

    class _BadUsesNetwork:
        name = "bad_net"
        uses_network = "no"

        def is_available(self) -> bool:
            return True

    class _BadAvailable:
        name = "bad_avail"
        uses_network = False
        is_available = True

    class _RaisingName:
        @property
        def name(self) -> str:
            raise RuntimeError("name boom")

        uses_network = False

        def is_available(self) -> bool:
            return True

    class _SpoofedProvider:
        name = "public_http"
        uses_network = False

        def is_available(self) -> bool:
            return True

    def _boom() -> DataProvider:
        raise RuntimeError("init failed")

    eps = [
        _FakeEntryPoint(name="dup", value=_StubProvider),
        _FakeEntryPoint(name="dup", value=_StubProvider),
        _FakeEntryPoint(name="broken_load", value=None, fail_load=ImportError("missing dep")),
        _FakeEntryPoint(name="not_callable", value=_StubProvider()),
        _FakeEntryPoint(name="boom", value=_boom),
        _FakeEntryPoint(name="missing_proto", value=_MissingProtocol),
        _FakeEntryPoint(name="bad_name", value=_BadName),
        _FakeEntryPoint(name="bad_net", value=_BadUsesNetwork),
        _FakeEntryPoint(name="bad_avail", value=_BadAvailable),
        _FakeEntryPoint(name="raising_name", value=_RaisingName),
        _FakeEntryPoint(name="spoof", value=_SpoofedProvider),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: eps if group == PROVIDER_ENTRY_POINT_GROUP else [],
    )
    monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)

    with pytest.raises(ValueError, match="Unknown data provider"):
        get_data_provider("does_not_exist")

    monkeypatch.setenv(PROVIDER_ENV_VAR, "does_not_exist")
    with pytest.raises(ValueError, match="Unknown data provider"):
        get_data_provider()
    monkeypatch.delenv(PROVIDER_ENV_VAR, raising=False)

    for bad_name, expected in [
        ("", "non-empty"),
        ("   ", "non-empty"),
        ("dup", "Multiple entry points"),
        ("broken_load", "Failed to load"),
        ("not_callable", "callable"),
        ("boom", "Failed to instantiate"),
        ("missing_proto", "DataProvider protocol"),
        ("bad_name", "non-empty string"),
        ("bad_net", "bool"),
        ("bad_avail", "callable"),
        ("raising_name", "is invalid"),
        ("spoof", "mismatched name"),
    ]:
        with pytest.raises(ValueError, match=expected):
            get_data_provider(bad_name)

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group: [_FakeEntryPoint(name="public_http", value=_StubProvider)],
    )
    with pytest.raises(ValueError, match="reserved"):
        get_data_provider("public_http")


def test_cli_register_extension_and_existing_commands() -> None:
    expected_commands = {
        "audit",
        "triage",
        "check-shortcut",
        "interference",
        "analogs",
        "benchmark",
        "swap-plan",
        "score-swap",
    }
    registered = {cmd.name for cmd in root_cli_app.registered_commands}
    assert expected_commands.issubset(registered)

    test_app = typer.Typer(no_args_is_help=True)

    def echo_json() -> None:
        typer.echo(json.dumps({"ok": True}))

    sub = typer.Typer()

    @sub.command("ping")
    def ping() -> None:
        typer.echo(json.dumps({"pong": True}))

    sub_with_help = typer.Typer(help="Original sub help text.")

    @sub_with_help.command("pong")
    def pong() -> None:
        typer.echo(json.dumps({"ok": "pong"}))

    register_extension(name="alpha", command=echo_json, target_app=test_app)
    register_extension(name="beta", sub_app=sub, help="Sub-app group.", target_app=test_app)
    register_extension(name="gamma", sub_app=sub_with_help, target_app=test_app)

    runner = CliRunner()
    res_help = runner.invoke(test_app, ["--help"])
    assert res_help.exit_code == 0, res_help.output
    assert "Sub-app group." in res_help.output
    assert "Original sub help text." in res_help.output

    res_cmd = runner.invoke(test_app, ["alpha"])
    assert res_cmd.exit_code == 0, res_cmd.output
    assert json.loads(res_cmd.output) == {"ok": True}

    res_sub = runner.invoke(test_app, ["beta", "ping"])
    assert res_sub.exit_code == 0, res_sub.output
    assert json.loads(res_sub.output) == {"pong": True}

    with pytest.raises(ValueError, match="exactly one"):
        register_extension(name="bad", target_app=test_app)
    with pytest.raises(ValueError, match="exactly one"):
        register_extension(name="bad", command=echo_json, sub_app=sub, target_app=test_app)
    with pytest.raises(ValueError, match="non-empty"):
        register_extension(name="   ", command=echo_json, target_app=test_app)
    with pytest.raises(ValueError, match="already registered"):
        register_extension(name="alpha", command=echo_json, target_app=test_app)
    with pytest.raises(ValueError, match="already registered"):
        register_extension(name="beta", command=echo_json, target_app=test_app)


def test_litmus_cache_schema_init_and_migration_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_cache.db"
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
                created_at TEXT NOT NULL,
                PRIMARY KEY (target_hash, inchikey, model_version, preset)
            )
            """
        )
        con.execute(
            """
            INSERT INTO benchmark_folds (
                target_slug, target_hash, inchikey, model_version, preset, smiles, created_at
            ) VALUES ('t1', 'h1', 'IK1', 'v1', 'fast', 'CCO', '2026-01-01T00:00:00+00:00')
            """
        )

    cache1 = LitmusCache(db_path)
    cache1.set_json("contracts_test_v1", "sample", {"ok": True, "count": 2})

    # Re-initializing on an already-migrated DB must remain idempotent and preserve data.
    cache2 = LitmusCache(db_path)
    assert cache2.get_json("contracts_test_v1", "sample") == {"ok": True, "count": 2}

    with sqlite3.connect(db_path) as con:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"kv_cache", "aid_metadata", "benchmark_folds", "work_queue"}.issubset(tables)
        cols = {row[1] for row in con.execute("PRAGMA table_info(benchmark_folds)").fetchall()}
        assert {"run_id", "first_folded_at_utc"}.issubset(cols)
        rows = con.execute("SELECT target_slug, smiles, run_id FROM benchmark_folds").fetchall()
        assert rows == [("t1", "CCO", None)]
