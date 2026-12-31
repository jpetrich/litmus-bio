"""Regression tests for lazy package exports, fast CLI startup, and completion drift guards."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import numpy as np
import pytest
import typer

from litmus_bio.chem.medchem import evaluate_pains_class_imbalance

_EXPECTED_CLI_COMMANDS = [
    "audit",
    "triage",
    "check-shortcut",
    "interference",
    "analogs",
    "benchmark",
    "swap-plan",
    "score-swap",
    "audit-lit",
    "buyability",
    "check-leakage",
    "check-pose",
    "medchem",
    "patents",
    "selectivity",
]


def _run_py(code: str, *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def _proc_maps_so_snippet() -> str:
    return (
        "from pathlib import Path\n"
        "def mapped_venv_sos():\n"
        "    p = Path('/proc/self/maps')\n"
        "    if not p.exists():\n"
        "        return None\n"
        "    sos = set()\n"
        "    for line in p.read_text(encoding='utf-8').splitlines():\n"
        "        parts = line.split()\n"
        "        if len(parts) >= 6 and '.so' in parts[5] and 'site-packages' in parts[5]:\n"
        "            sos.add(parts[5])\n"
        "    return sorted(sos)\n"
    )


def test_lazy_init_packages_and_public_api_contract() -> None:
    code = (
        "import importlib, sys\n"
        "import litmus_bio\n"
        "assert litmus_bio.__version__ == '0.5.1'\n"
        "assert len(litmus_bio.__all__) == 16\n"
        "assert set(litmus_bio.__all__).issubset(set(dir(litmus_bio)))\n"
        "for heavy in ('rdkit', 'scipy', 'sklearn', 'gemmi', 'numpy', 'httpx', 'pydantic', 'rich'):\n"
        "    assert heavy not in sys.modules, f'Unexpected eager import: {heavy}'\n"
        "for pkg_name in (\n"
        "    'litmus_bio.audit',\n"
        "    'litmus_bio.benchmark',\n"
        "    'litmus_bio.benchmark.backends',\n"
        "    'litmus_bio.chem',\n"
        "):\n"
        "    mod = importlib.import_module(pkg_name)\n"
        "    assert set(mod.__all__).issubset(set(dir(mod)))\n"
        "    for heavy in ('rdkit', 'scipy', 'sklearn', 'gemmi', 'numpy', 'httpx', 'pydantic', 'rich'):\n"
        "        assert heavy not in sys.modules, f'{pkg_name} eagerly imported {heavy}'\n"
        "try:\n"
        "    _ = litmus_bio.nonexistent_lazy_symbol\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown attribute')\n"
        "from litmus_bio import cli, config, cache, providers\n"
        "assert cli.app is not None and config.USER_AGENT.startswith('litmus-bio/')\n"
        "assert cache.LitmusCache is not None and providers is not None\n"
        "from litmus_bio import audit, benchmark, chem\n"
        "assert audit is not None and benchmark is not None and chem is not None\n"
    )
    _run_py(code)


def test_config_import_avoids_httpx_and_scientific_stack() -> None:
    code = (
        "import sys, litmus_bio.config as cfg\n"
        "bad = {'httpx', 'rdkit', 'scipy', 'sklearn', 'gemmi', 'numpy'} & set(sys.modules)\n"
        "assert not bad, f'Unexpected imports from litmus_bio.config: {sorted(bad)}'\n"
        "assert callable(cfg.http_get_json_resilient)\n"
        "assert callable(cfg.http_post_json_resilient)\n"
        "assert callable(cfg.http_post_form_json_resilient)\n"
    )
    _run_py(code)


def test_audit_models_and_medchem_avoid_scipy_sklearn_gemmi() -> None:
    models_code = (
        "import sys\n"
        "import litmus_bio.audit.models as m\n"
        "assert m.ProvenanceAuditResult.__pydantic_complete__ is True\n"
        "assert m.TriageItemResult.__pydantic_complete__ is True\n"
        "bad = {'scipy', 'sklearn', 'gemmi'} & set(sys.modules)\n"
        "assert not bad, f'Unexpected imports from audit.models: {sorted(bad)}'\n"
    )
    _run_py(models_code)

    medchem_code = (
        "import sys\n"
        "import litmus_bio.chem.medchem\n"
        "bad = {'scipy', 'sklearn', 'gemmi', 'httpx'} & set(sys.modules)\n"
        "assert not bad, f'Unexpected imports from chem.medchem: {sorted(bad)}'\n"
    )
    _run_py(medchem_code)


def test_formerly_cyclic_audit_modules_import_cleanly_first() -> None:
    for mod_name in (
        "litmus_bio.audit.bindingdb",
        "litmus_bio.audit.literature",
        "litmus_bio.audit.provenance",
        "litmus_bio.benchmark.swap_workflow",
    ):
        _run_py(f"import {mod_name}")


def test_litmus_help_subprocess_has_no_scientific_sos_or_rich() -> None:
    code = (
        "import io, sys, contextlib\n"
        + _proc_maps_so_snippet()
        + "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app(['--help'])\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0, exc.code\n"
        "out = buf.getvalue()\n"
        f"for cmd in {_EXPECTED_CLI_COMMANDS!r}:\n"
        "    assert cmd in out, f'Missing command {cmd!r} in --help output'\n"
        "assert 'rich' not in sys.modules, 'rich should not be imported for litmus --help'\n"
        "bad_mods = {'rdkit', 'scipy', 'sklearn', 'numpy', 'gemmi', 'httpx', 'pydantic'} & set(sys.modules)\n"
        "assert not bad_mods, f'Unexpected modules on litmus --help: {sorted(bad_mods)}'\n"
        "sos = mapped_venv_sos()\n"
        "if sos is not None:\n"
        "    # Match /scipy/ or scipy.libs, not numpy.libs/libscipy_openblas64_*.so.\n"
        "    sci = [s for s in sos if any(p in s for p in ('/rdkit/', 'rdkit.libs', '/scipy/', 'scipy.libs', '/sklearn/', 'scikit_learn.libs', '/numpy/', 'numpy.libs', '/gemmi/'))]\n"
        "    assert not sci, f'Unexpected scientific .so libs on litmus --help: {sci}'\n"
    )
    _run_py(code)


def test_litmus_medchem_json_avoids_scipy_sklearn_gemmi() -> None:
    code = (
        "import io, json, sys, contextlib\n"
        + _proc_maps_so_snippet()
        + "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app(['medchem', '--compound', 'Cc1ccc(=O)n(-c2ccccc2)c1', '--json'])\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (None, 0), exc.code\n"
        "payload = json.loads(buf.getvalue())\n"
        "assert payload['canonical_smiles']\n"
        "bad_mods = {'scipy', 'sklearn', 'gemmi'} & set(sys.modules)\n"
        "assert not bad_mods, f'Unexpected modules on litmus medchem: {sorted(bad_mods)}'\n"
        "sos = mapped_venv_sos()\n"
        "if sos is not None:\n"
        "    # Match /scipy/ or scipy.libs, not numpy.libs/libscipy_openblas64_*.so.\n"
        "    bad_sos = [s for s in sos if any(p in s for p in ('/scipy/', 'scipy.libs', '/sklearn/', 'scikit_learn.libs', '/gemmi/'))]\n"
        "    assert not bad_sos, f'Unexpected .so libs on litmus medchem: {bad_sos}'\n"
    )
    _run_py(code)


def test_lazy_extensions_and_benchmark_subcommands_match_real_definitions() -> None:
    import inspect

    from litmus_bio.benchmark.runner import make_benchmark_command_group
    from litmus_bio.cli import _LAZY_BENCHMARK_SUBCOMMANDS, _LAZY_EXTENSIONS

    for cmd_name, (mod_name, attr_name, help_text) in _LAZY_EXTENSIONS.items():
        callback = getattr(importlib.import_module(mod_name), attr_name)
        doc = inspect.getdoc(callback) or ""
        first_line = doc.splitlines()[0] if doc else ""
        assert help_text == first_line, f"Help drift for {cmd_name!r}: {help_text!r} != {first_line!r}"

    real_bench = make_benchmark_command_group()(name="benchmark")
    assert list(_LAZY_BENCHMARK_SUBCOMMANDS.keys()) == list(real_bench.commands.keys())
    for sub_name, help_text in _LAZY_BENCHMARK_SUBCOMMANDS.items():
        real_cmd = real_bench.commands[sub_name]
        assert help_text == (real_cmd.help or ""), f"Benchmark help drift for {sub_name!r}"


def test_bash_completion_stays_lazy_and_matches_commands() -> None:
    root_code = (
        "import io, sys, contextlib\n"
        "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app([], prog_name='litmus')\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (None, 0), exc.code\n"
        "vals = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]\n"
        f"assert vals == {_EXPECTED_CLI_COMMANDS!r}, vals\n"
        "assert 'litmus_bio.chem.medchem' not in sys.modules\n"
        "assert 'litmus_bio.benchmark.runner' not in sys.modules\n"
    )
    _run_py(
        root_code,
        extra_env={"_LITMUS_COMPLETE": "complete_bash", "COMP_WORDS": "litmus ", "COMP_CWORD": "1"},
    )

    bench_code = (
        "import io, sys, contextlib\n"
        "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app([], prog_name='litmus')\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (None, 0), exc.code\n"
        "vals = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]\n"
        "assert vals == ['backends', 'run', 'compare'], vals\n"
        "assert 'litmus_bio.benchmark.runner' not in sys.modules\n"
    )
    _run_py(
        bench_code,
        extra_env={
            "_LITMUS_COMPLETE": "complete_bash",
            "COMP_WORDS": "litmus benchmark ",
            "COMP_CWORD": "2",
        },
    )

    medchem_code = (
        "import io, contextlib\n"
        "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app([], prog_name='litmus')\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (None, 0), exc.code\n"
        "vals = {line.strip() for line in buf.getvalue().splitlines() if line.strip()}\n"
        "assert {'--compound', '--json', '--help'}.issubset(vals), vals\n"
    )
    _run_py(
        medchem_code,
        extra_env={
            "_LITMUS_COMPLETE": "complete_bash",
            "COMP_WORDS": "litmus medchem --",
            "COMP_CWORD": "2",
        },
    )


def test_register_extension_rejects_shadowing_lazy_extensions() -> None:
    from litmus_bio.cli import _LAZY_EXTENSIONS, app, register_extension

    def _dummy() -> None:
        return None

    for ext_name in _LAZY_EXTENSIONS:
        with pytest.raises(ValueError, match="already registered"):
            register_extension(name=ext_name, command=_dummy, target_app=app)

    isolated_app = typer.Typer()
    register_extension(name="medchem", command=_dummy, target_app=isolated_app)
    assert [cmd.name for cmd in isolated_app.registered_commands] == ["medchem"]


def test_lazy_cli_symbol_patching_before_first_access() -> None:
    code = (
        "import io, json, contextlib\n"
        "from types import SimpleNamespace\n"
        "from unittest.mock import patch\n"
        "import pytest\n"
        "import litmus_bio.cli as cli\n"
        "assert 'audit_compound_target' not in cli.__dict__\n"
        "assert 'resolve_benchmarks_dir' not in cli.__dict__\n"
        "fake_audit = SimpleNamespace(model_dump_json=lambda indent=2: json.dumps({'ok': True}))\n"
        "buf = io.StringIO()\n"
        "with patch('litmus_bio.cli.audit_compound_target', return_value=fake_audit):\n"
        "    with contextlib.redirect_stdout(buf):\n"
        "        try:\n"
        "            cli.app(['audit', '-u', 'P15428', '-c', 'CCO', '--json'])\n"
        "        except SystemExit as exc:\n"
        "            assert exc.code in (None, 0), exc.code\n"
        "assert json.loads(buf.getvalue()) == {'ok': True}\n"
        "from litmus_bio.audit.provenance import audit_compound_target as real_audit\n"
        "assert cli.audit_compound_target is real_audit\n"
        "with patch('litmus_bio.cli.resolve_benchmarks_dir', return_value=None):\n"
        "    data = cli.load_target_benchmark_json('P15428')\n"
        "assert data['status'] == 'data_unavailable'\n"
        "from litmus_bio.config import resolve_benchmarks_dir as real_resolve\n"
        "assert cli.resolve_benchmarks_dir is real_resolve\n"
        "mp = pytest.MonkeyPatch()\n"
        "mp.setattr(cli, 'resolve_benchmarks_dir', lambda: None)\n"
        "try:\n"
        "    assert cli.load_target_benchmark_json('P15428')['status'] == 'data_unavailable'\n"
        "finally:\n"
        "    mp.undo()\n"
        "assert cli.resolve_benchmarks_dir is real_resolve\n"
    )
    _run_py(code)


def test_evaluate_pains_class_imbalance_accepts_python_and_numpy_bools() -> None:
    smiles = ["O=C1CC(c2ccccc2)SC(=S)N1", "CCO", "CCC", "CCN"]
    py_res = evaluate_pains_class_imbalance(smiles, [True, True, False, False])
    np_res = evaluate_pains_class_imbalance(
        smiles,
        [np.bool_(True), np.bool_(True), np.bool_(False), np.bool_(False)],
    )
    int_res = evaluate_pains_class_imbalance(smiles, [1, 1, 0, 0])
    assert py_res == np_res == int_res
    assert py_res.n_pos == 2 and py_res.n_neg == 2
    assert 0.0 <= py_res.fisher_exact_p <= 1.0
