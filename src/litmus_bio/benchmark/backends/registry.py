"""Entry-point discovery and fail-closed registry for ``StructureBackend`` plugins."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from typing import Any

from litmus_bio.benchmark.backends.base import BackendCapabilities, StructureBackend
from litmus_bio.benchmark.backends.boltz2 import Boltz2Backend
from litmus_bio.benchmark.backends.chai1 import Chai1Backend
from litmus_bio.benchmark.backends.docking import GninaBackend, VinaBackend
from litmus_bio.benchmark.backends.external import ExternalImportBackend
from litmus_bio.benchmark.backends.protenix import ProtenixBackend

BACKEND_ENTRY_POINT_GROUP = "litmus_bio.backends"

_BUILTIN_BACKENDS: dict[str, Callable[..., Any]] = {
    "boltz2": Boltz2Backend,
    "chai1": Chai1Backend,
    "external": ExternalImportBackend,
    "gnina": GninaBackend,
    "protenix": ProtenixBackend,
    "vina": VinaBackend,
}


def _iter_entry_points() -> list[importlib.metadata.EntryPoint]:
    return list(importlib.metadata.entry_points(group=BACKEND_ENTRY_POINT_GROUP))


def list_backends() -> list[str]:
    """Return sorted unique names of built-in and entry-point-registered backends."""
    names = set(_BUILTIN_BACKENDS)
    for ep in _iter_entry_points():
        ep_name = getattr(ep, "name", "")
        if isinstance(ep_name, str) and ep_name.strip():
            names.add(ep_name.strip())
    return sorted(names)


def _validate_backend_instance(instance: Any, requested_name: str) -> StructureBackend:
    try:
        is_backend = isinstance(instance, StructureBackend)
        if is_backend:
            b_name = instance.name
            b_ver = instance.model_version
            b_caps = instance.capabilities
            b_avail = instance.is_available
            b_pred = instance.predict
            b_batch = instance.predict_batch
    except Exception as exc:
        raise ValueError(f"Structure backend {requested_name!r} is invalid: {exc}") from exc

    if not is_backend:
        raise ValueError(
            f"Structure backend {requested_name!r} returned {type(instance).__name__}, "
            "which does not implement the StructureBackend protocol."
        )
    if not isinstance(b_name, str) or not b_name.strip():
        raise ValueError(
            f"Structure backend {requested_name!r} must expose a non-empty string `name`."
        )
    if b_name.strip() != requested_name:
        raise ValueError(
            f"Structure backend entry point {requested_name!r} returned backend "
            f"with mismatched name {b_name!r}."
        )
    if not isinstance(b_ver, str) or not b_ver.strip():
        raise ValueError(
            f"Structure backend {requested_name!r} must expose a non-empty string `model_version`."
        )
    if not isinstance(b_caps, BackendCapabilities):
        raise ValueError(  # noqa: TRY004
            f"Structure backend {requested_name!r} must expose `capabilities: BackendCapabilities`."
        )
    if not (callable(b_avail) and callable(b_pred) and callable(b_batch)):
        raise ValueError(  # noqa: TRY004
            f"Structure backend {requested_name!r} must expose callable "
            "`is_available`, `predict`, and `predict_batch` methods."
        )
    return instance


def get_backend(name: str = "boltz2", **kwargs: Any) -> StructureBackend:
    """Resolve, instantiate, and validate a ``StructureBackend`` by registered name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Structure backend name must be a non-empty string.")
    resolved_name = name.strip()

    matches = [
        ep
        for ep in _iter_entry_points()
        if isinstance(getattr(ep, "name", None), str) and ep.name.strip() == resolved_name
    ]

    if resolved_name in _BUILTIN_BACKENDS:
        builtin_cls = _BUILTIN_BACKENDS[resolved_name]
        for ep in matches:
            try:
                loaded = ep.load()
            except Exception as exc:
                raise ValueError(
                    f"Failed to load entry point for built-in backend {resolved_name!r}: {exc}"
                ) from exc
            if loaded is not builtin_cls:
                raise ValueError(
                    f"Built-in backend name {resolved_name!r} is reserved and cannot be "
                    f"overridden by {loaded!r}."
                )
        try:
            instance = builtin_cls(**kwargs)
        except Exception as exc:
            raise ValueError(
                f"Failed to instantiate structure backend {resolved_name!r}: {exc}"
            ) from exc
        return _validate_backend_instance(instance, resolved_name)

    if not matches:
        available = ", ".join(list_backends())
        raise ValueError(
            f"Unknown structure backend {resolved_name!r}. Registered backends: {available}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple entry points registered for structure backend {resolved_name!r}."
        )

    try:
        factory = matches[0].load()
    except Exception as exc:
        raise ValueError(f"Failed to load structure backend {resolved_name!r}: {exc}") from exc

    if not callable(factory):
        raise ValueError(  # noqa: TRY004
            f"Structure backend entry point {resolved_name!r} must resolve to a callable "
            f"class or factory (got {type(factory).__name__})."
        )

    try:
        instance = factory(**kwargs)
    except Exception as exc:
        raise ValueError(
            f"Failed to instantiate structure backend {resolved_name!r}: {exc}"
        ) from exc

    return _validate_backend_instance(instance, resolved_name)


def describe_backends() -> list[dict[str, Any]]:
    """Return structured capability and availability descriptors for all registered backends."""
    items: list[dict[str, Any]] = []
    for name in list_backends():
        init_kwargs: dict[str, Any] = {"_allow_unconfigured": True} if name == "external" else {}
        backend = get_backend(name, **init_kwargs)
        items.append(
            {
                "name": backend.name,
                "model_version": backend.model_version,
                "available": bool(backend.is_available()),
                "capabilities": backend.capabilities.model_dump(),
            }
        )
    return items


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "describe_backends",
    "get_backend",
    "list_backends",
]
