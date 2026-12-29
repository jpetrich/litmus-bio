"""Test-suite hermeticity guards: socket blocking and per-test cache isolation for offline tests."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_BLOCKED_SOCKET_EVENTS = frozenset(
    {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.gethostbyname",
        "socket.gethostbyname_ex",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
        "socket.sendmsg",
    }
)
_NETWORK_BLOCKED = False
_HOOK_INSTALLED = False

_SAVED_ENV_SET = False
_ORIG_LITMUS_CACHE_DIR: str | None = None
_ORIG_XDG_CACHE_HOME: str | None = None
_SESSION_CACHE_ROOT: Path | None = None


def _offline_socket_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _NETWORK_BLOCKED and event in _BLOCKED_SOCKET_EVENTS:
        raise RuntimeError(
            f"Blocked network socket event {event!r} in non-live test (args={args!r}). "
            "Mock HTTP requests or mark the test with @pytest.mark.live."
        )


def _ensure_audit_hook_installed() -> None:
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_offline_socket_audit_hook)
        _HOOK_INSTALLED = True


_ensure_audit_hook_installed()


def _redirect_loaded_module_caches(cache_dir: Path) -> None:
    cfg_mod = sys.modules.get("litmus_bio.config")
    if cfg_mod is not None:
        cfg_mod.LITMUS_DB_PATH = cache_dir / "litmus_bio.db"
        cfg_mod.PUBCHEM_AID_CACHE_DIR = cache_dir / "pubchem_aids"
        cfg_mod.PDB_COORD_CACHE_DIR = cache_dir / "pdb_coords"
    inf_mod = sys.modules.get("litmus_bio.audit.interference")
    if inf_mod is not None:
        aid_dir = cache_dir / "pubchem_aids"
        inf_mod.PUBCHEM_AID_CACHE_DIR = aid_dir
        load_fn = getattr(inf_mod, "_load_or_fetch_aid_concise", None)
        kwdefaults = getattr(load_fn, "__kwdefaults__", None)
        if isinstance(kwdefaults, dict) and "cache_dir" in kwdefaults:
            kwdefaults["cache_dir"] = aid_dir


def pytest_configure(config: pytest.Config) -> None:
    """Isolate cache env vars before pytest collects and imports any test module."""
    global _SAVED_ENV_SET, _ORIG_LITMUS_CACHE_DIR, _ORIG_XDG_CACHE_HOME, _SESSION_CACHE_ROOT
    if _SAVED_ENV_SET:
        return
    _ORIG_LITMUS_CACHE_DIR = os.environ.get("LITMUS_CACHE_DIR")
    _ORIG_XDG_CACHE_HOME = os.environ.get("XDG_CACHE_HOME")
    _SAVED_ENV_SET = True

    session_root = Path(tempfile.mkdtemp(prefix="litmus_pytest_session_"))
    session_litmus = session_root / "litmus_cache"
    session_xdg = session_root / "xdg_cache"
    session_litmus.mkdir(parents=True, exist_ok=True)
    session_xdg.mkdir(parents=True, exist_ok=True)
    _SESSION_CACHE_ROOT = session_root

    os.environ["LITMUS_CACHE_DIR"] = str(session_litmus)
    os.environ["XDG_CACHE_HOME"] = str(session_xdg)
    _redirect_loaded_module_caches(session_litmus)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Restore saved cache env vars and remove the session temp cache directory."""
    global _SAVED_ENV_SET, _ORIG_LITMUS_CACHE_DIR, _ORIG_XDG_CACHE_HOME, _SESSION_CACHE_ROOT
    if _SAVED_ENV_SET:
        if _ORIG_LITMUS_CACHE_DIR is None:
            os.environ.pop("LITMUS_CACHE_DIR", None)
        else:
            os.environ["LITMUS_CACHE_DIR"] = _ORIG_LITMUS_CACHE_DIR
        if _ORIG_XDG_CACHE_HOME is None:
            os.environ.pop("XDG_CACHE_HOME", None)
        else:
            os.environ["XDG_CACHE_HOME"] = _ORIG_XDG_CACHE_HOME
        _SAVED_ENV_SET = False
        _ORIG_LITMUS_CACHE_DIR = None
        _ORIG_XDG_CACHE_HOME = None
    if _SESSION_CACHE_ROOT is not None:
        shutil.rmtree(_SESSION_CACHE_ROOT, ignore_errors=True)
        _SESSION_CACHE_ROOT = None


@pytest.fixture(autouse=True)
def _guard_offline_sockets_and_isolate_cache(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Block network sockets and isolate cache directories for every non-live test."""
    if request.node.get_closest_marker("live") is not None:
        if _SAVED_ENV_SET:
            if _ORIG_LITMUS_CACHE_DIR is None:
                monkeypatch.delenv("LITMUS_CACHE_DIR", raising=False)
            else:
                monkeypatch.setenv("LITMUS_CACHE_DIR", _ORIG_LITMUS_CACHE_DIR)
            if _ORIG_XDG_CACHE_HOME is None:
                monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
            else:
                monkeypatch.setenv("XDG_CACHE_HOME", _ORIG_XDG_CACHE_HOME)
        yield
        return

    iso_root = tmp_path_factory.mktemp("litmus_isolated_cache")
    cache_dir = iso_root / "litmus_cache"
    xdg_dir = iso_root / "xdg_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("LITMUS_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    # Redirect import-time module path constants and keyword defaults to the per-test isolated cache directory.
    cfg_mod = sys.modules.get("litmus_bio.config")
    if cfg_mod is not None:
        monkeypatch.setattr(cfg_mod, "LITMUS_DB_PATH", cache_dir / "litmus_bio.db", raising=False)
        monkeypatch.setattr(cfg_mod, "PUBCHEM_AID_CACHE_DIR", cache_dir / "pubchem_aids", raising=False)
        monkeypatch.setattr(cfg_mod, "PDB_COORD_CACHE_DIR", cache_dir / "pdb_coords", raising=False)
    inf_mod = sys.modules.get("litmus_bio.audit.interference")
    if inf_mod is not None:
        aid_dir = cache_dir / "pubchem_aids"
        monkeypatch.setattr(inf_mod, "PUBCHEM_AID_CACHE_DIR", aid_dir, raising=False)
        load_fn = getattr(inf_mod, "_load_or_fetch_aid_concise", None)
        kwdefaults = getattr(load_fn, "__kwdefaults__", None)
        if isinstance(kwdefaults, dict) and "cache_dir" in kwdefaults:
            monkeypatch.setitem(kwdefaults, "cache_dir", aid_dir)

    global _NETWORK_BLOCKED
    prev_blocked = _NETWORK_BLOCKED
    _NETWORK_BLOCKED = True
    try:
        yield
    finally:
        _NETWORK_BLOCKED = prev_blocked
