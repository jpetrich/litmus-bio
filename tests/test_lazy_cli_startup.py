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
        "scaffolding = {'_importlib', '_TYPE_CHECKING', '_LAZY_EXPORTS', 'importlib', 'TYPE_CHECKING'}\n"
        "packages = [\n"
        "    litmus_bio,\n"
        "    *(importlib.import_module(n) for n in (\n"
        "        'litmus_bio.audit',\n"
        "        'litmus_bio.benchmark',\n"
        "        'litmus_bio.benchmark.backends',\n"
        "        'litmus_bio.chem',\n"
        "    )),\n"
        "]\n"
        "for mod in packages:\n"
        "    assert set(mod._LAZY_EXPORTS) <= set(mod.__all__), mod.__name__\n"
        "    assert set(mod.__all__) <= set(dir(mod)), mod.__name__\n"
        "    assert not (scaffolding & set(dir(mod))), f'{mod.__name__} leaked {scaffolding & set(dir(mod))}'\n"
        "    for heavy in ('rdkit', 'scipy', 'sklearn', 'gemmi', 'numpy', 'httpx', 'pydantic', 'rich'):\n"
        "        assert heavy not in sys.modules, f'{mod.__name__} eagerly imported {heavy}'\n"
        "try:\n"
        "    _ = litmus_bio.nonexistent_lazy_symbol\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown attribute')\n"
        "for mod in packages:\n"
        "    for name in mod.__all__:\n"
        "        val = getattr(mod, name)\n"
        "        assert val is not None, f'{mod.__name__}.{name} resolved to None'\n"
        "        if name in mod._LAZY_EXPORTS:\n"
        "            tmod, tattr = mod._LAZY_EXPORTS[name]\n"
        "            assert val is getattr(importlib.import_module(tmod), tattr), f'{mod.__name__}.{name}'\n"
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
        "class FakeClient:\n"
        "    def get(self, *args, **kwargs):\n"
        "        import httpx\n"
        "        raise httpx.ConnectError('offline')\n"
        "res = cfg.http_get_json_resilient(FakeClient(), 'https://example.invalid', retries=1, base_backoff=0.0)\n"
        "assert not res.ok and 'ConnectError' in (res.error or ''), res\n"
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

    patents_code = (
        "import sys\n"
        "import litmus_bio.audit.patents as patents\n"
        "assert 'litmus_bio.audit.bindingdb' not in sys.modules\n"
        "norm_ids, stem_map = patents._extract_bindingdb_patent_maps(\n"
        "    None, ['US20200012345A1', 'WO2021123456A1']\n"
        ")\n"
        "assert 'litmus_bio.audit.bindingdb' in sys.modules\n"
        "assert norm_ids == {'US20200012345A1', 'WO2021123456A1'}, norm_ids\n"
        "assert stem_map['US20200012345'] == 'US20200012345A1', stem_map\n"
    )
    _run_py(patents_code)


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
        "assert payload['canonical_smiles'] == 'Cc1ccc(=O)n(-c2ccccc2)c1'\n"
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


def _run_shell_completion(extra_env: dict[str, str], check_code: str) -> str:
    code = (
        "import io, sys, contextlib\n"
        "from litmus_bio.cli import app\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    try:\n"
        "        app([], prog_name='litmus')\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (None, 0), exc.code\n"
        "out = buf.getvalue()\n"
        + check_code
    )
    return _run_py(code, extra_env=extra_env).stdout


@pytest.mark.parametrize(
    ("words", "cword", "expected", "unloaded"),
    [
        ("litmus ", "1", _EXPECTED_CLI_COMMANDS, ("litmus_bio.chem.medchem", "litmus_bio.benchmark.runner")),
        ("litmus benchmark ", "2", ["backends", "run", "compare"], ("litmus_bio.benchmark.runner",)),
        ("litmus medchem --", "2", ["--compound", "--json", "--help"], ()),
    ],
)
def test_bash_completion_stays_lazy_and_matches_commands(
    words: str,
    cword: str,
    expected: list[str],
    unloaded: tuple[str, ...],
) -> None:
    check = (
        "vals = [line.strip() for line in out.splitlines() if line.strip()]\n"
        + (
            f"assert vals == {expected!r}, vals\n"
            if unloaded
            else f"assert set({expected!r}).issubset(vals), vals\n"
        )
        + f"for mod in {unloaded!r}:\n"
        "    assert mod not in sys.modules, f'Unexpected import during bash completion: {mod}'\n"
    )
    _run_shell_completion(
        {"_LITMUS_COMPLETE": "complete_bash", "COMP_WORDS": words, "COMP_CWORD": cword},
        check,
    )


@pytest.mark.parametrize(
    ("shell", "args", "expected", "unloaded"),
    [
        ("fish", "litmus ", _EXPECTED_CLI_COMMANDS, ("litmus_bio.chem.medchem", "litmus_bio.benchmark.runner")),
        ("fish", "litmus benchmark ", ["backends", "run", "compare"], ("litmus_bio.benchmark.runner",)),
        ("zsh", "litmus ", _EXPECTED_CLI_COMMANDS, ("litmus_bio.chem.medchem", "litmus_bio.benchmark.runner")),
        ("zsh", "litmus benchmark ", ["backends", "run", "compare"], ("litmus_bio.benchmark.runner",)),
    ],
)
def test_fish_and_zsh_completion_stay_lazy_without_wrapped_newlines(
    shell: str,
    args: str,
    expected: list[str],
    unloaded: tuple[str, ...],
) -> None:
    env = {"_LITMUS_COMPLETE": f"complete_{shell}", "_TYPER_COMPLETE_ARGS": args}
    if shell == "fish":
        env["_TYPER_COMPLETE_FISH_ACTION"] = "get-args"
        parse_check = (
            "lines = [line for line in out.splitlines() if line]\n"
            f"assert len(lines) == {len(expected)}, lines\n"
            "assert all('\\t' in line for line in lines), lines\n"
            "names = [line.split('\\t', 1)[0] for line in lines]\n"
            f"assert names == {expected!r}, names\n"
        )
    else:
        parse_check = (
            "import re\n"
            "lines = [line for line in out.splitlines() if line]\n"
            f"assert len(lines) == {len(expected)}, lines\n"
            "names = [re.search(r'\"([^\"]+)\":\"[^\"]*\"', line).group(1) for line in lines]\n"
            f"assert names == {expected!r}, names\n"
        )
    check = (
        parse_check
        + f"for mod in {unloaded!r}:\n"
        "    assert mod not in sys.modules, f'Unexpected import during completion: {mod}'\n"
    )
    _run_shell_completion(env, check)


def test_shell_complete_order_short_help_and_no_eager_get_command() -> None:
    code = (
        "import sys\n"
        "from typer.core import TyperCommand\n"
        "from typer.main import get_command\n"
        "from litmus_bio.cli import _LAZY_EXTENSIONS, app\n"
        "root = get_command(app)\n"
        "ctx = root.make_context('litmus', [], resilient_parsing=True)\n"
        "calls = []\n"
        "orig_get = root.get_command\n"
        "root.get_command = lambda c, n: (calls.append(n), orig_get(c, n))[1]\n"
        "items = root.shell_complete(ctx, '')\n"
        "assert calls == [], f'shell_complete eagerly called get_command: {calls}'\n"
        "assert 'litmus_bio.chem.medchem' not in sys.modules\n"
        "vals = [it.value for it in items]\n"
        f"assert vals[:{len(_EXPECTED_CLI_COMMANDS)}] == {_EXPECTED_CLI_COMMANDS!r}, vals\n"
        f"assert all(v.startswith('-') for v in vals[{len(_EXPECTED_CLI_COMMANDS)}:]), vals\n"
        "unloaded_help = {it.value: it.help for it in items if it.value in _LAZY_EXTENSIONS}\n"
        "for name, (_, _, raw_help) in _LAZY_EXTENSIONS.items():\n"
        "    assert unloaded_help[name] == TyperCommand('_', help=raw_help).get_short_help_str()\n"
        "medchem_cmd = orig_get(ctx, 'medchem')\n"
        "assert unloaded_help['medchem'] == medchem_cmd.get_short_help_str()\n"
    )
    _run_py(code)


def test_typo_suggestions_include_lazy_commands_without_loading_them() -> None:
    cases = [
        (["medcem"], "No such command 'medcem'. Did you mean 'medchem'?"),
        (["benchmark", "rn"], "No such command 'rn'. Did you mean 'run'?"),
        (["audit-li"], "No such command 'audit-li'. Did you mean 'audit-lit', 'audit'?"),
        (["audt"], "No such command 'audt'. Did you mean 'audit', 'audit-lit'?"),
        (["nonexistent-cmd"], "No such command 'nonexistent-cmd'."),
    ]
    for argv, expected in cases:
        code = (
            "import io, sys, contextlib\n"
            + _proc_maps_so_snippet()
            + "from litmus_bio.cli import app\n"
            "err = io.StringIO()\n"
            "with contextlib.redirect_stderr(err):\n"
            "    try:\n"
            f"        app({argv!r}, prog_name='litmus')\n"
            "    except SystemExit as exc:\n"
            "        assert exc.code == 2, exc.code\n"
            "    else:\n"
            "        raise AssertionError('Expected SystemExit(2)')\n"
            "text = err.getvalue()\n"
            f"assert {expected!r} in text, text\n"
            "assert 'Did you mean' in text if 'Did you mean' in "
            f"{expected!r} else 'Did you mean' not in text, text\n"
            "assert 'litmus_bio.chem.medchem' not in sys.modules\n"
            "assert 'litmus_bio.benchmark.runner' not in sys.modules\n"
            "sos = mapped_venv_sos()\n"
            "if sos is not None and "
            f"{argv!r} == ['medcem']:\n"
            "    sci = [s for s in sos if any(p in s for p in ('/rdkit/', 'rdkit.libs', '/scipy/', 'scipy.libs', '/sklearn/', 'scikit_learn.libs', '/numpy/', 'numpy.libs', '/gemmi/'))]\n"
            "    assert not sci, sci\n"
        )
        _run_py(code)


def test_out_of_order_lazy_loading_preserves_command_order() -> None:
    code = (
        "from typer.main import get_command\n"
        "from litmus_bio.cli import app\n"
        "root = get_command(app)\n"
        "ctx = root.make_context('litmus', [], resilient_parsing=True)\n"
        "for name in ('selectivity', 'medchem', 'audit-lit'):\n"
        "    assert root.get_command(ctx, name) is not None\n"
        f"assert root.list_commands(ctx) == {_EXPECTED_CLI_COMMANDS!r}\n"
        "help_text = root.get_help(ctx)\n"
        f"positions = [help_text.index(f'  {{c}} ') for c in {_EXPECTED_CLI_COMMANDS!r}]\n"
        "assert positions == sorted(positions), positions\n"
        "bench = root.get_command(ctx, 'benchmark')\n"
        "bctx = bench.make_context('benchmark', [], resilient_parsing=True)\n"
        "assert bench.get_command(bctx, 'compare') is not None\n"
        "assert bench.list_commands(bctx) == ['backends', 'run', 'compare']\n"
        "bhelp = bench.get_help(bctx)\n"
        "bpos = [bhelp.index(f'  {c} ') for c in ('backends', 'run', 'compare')]\n"
        "assert bpos == sorted(bpos), bpos\n"
    )
    _run_py(code)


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
    smiles = ["O=C1NC(=S)SC1=Cc2ccccc2", "CCO", "CCC", "CCN"]
    py_res = evaluate_pains_class_imbalance(smiles, [True, False, False, False])
    np_res = evaluate_pains_class_imbalance(
        smiles,
        [np.bool_(True), np.bool_(False), np.bool_(False), np.bool_(False)],
    )
    int_res = evaluate_pains_class_imbalance(smiles, [1, 0, 0, 0])
    assert py_res == np_res == int_res
    assert py_res.n_pos == 1 and py_res.n_neg == 3
    assert py_res.pains_pos_count == 1
    assert 0.0 < py_res.fisher_exact_p < 1.0
    assert py_res.fisher_exact_p == 0.25

    _run_py(
        "import sys\n"
        "from litmus_bio.chem.medchem import evaluate_pains_class_imbalance\n"
        "res = evaluate_pains_class_imbalance(['O=C1NC(=S)SC1=Cc2ccccc2', 'CCO'], [True, True])\n"
        "assert res.n_pos == 2 and res.n_neg == 0 and res.fisher_exact_p == 1.0\n"
        "assert 'scipy' not in sys.modules, 'scipy should stay unloaded when n_neg == 0'\n"
    )
