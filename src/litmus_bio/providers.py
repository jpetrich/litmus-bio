"""Pluggable data-provider protocol and entry-point discovery."""

from __future__ import annotations

import importlib.metadata
import os
from typing import Any, Protocol, runtime_checkable

PROVIDER_ENTRY_POINT_GROUP = "litmus_bio.providers"
PROVIDER_ENV_VAR = "LITMUS_DATA_PROVIDER"
DEFAULT_PROVIDER_NAME = "public_http"

__all__ = [
    "DEFAULT_PROVIDER_NAME",
    "PROVIDER_ENTRY_POINT_GROUP",
    "PROVIDER_ENV_VAR",
    "DataProvider",
    "PublicHTTPDataProvider",
    "get_data_provider",
    "list_data_providers",
]


@runtime_checkable
class DataProvider(Protocol):
    """Protocol implemented by pluggable data-source providers."""

    @property
    def name(self) -> str:
        """Stable identifier for this provider."""
        ...

    @property
    def uses_network(self) -> bool:
        """Return True if lookups performed by this provider may access the network."""
        ...

    def is_available(self) -> bool:
        """Return True if this provider is ready to serve requests."""
        ...


class PublicHTTPDataProvider:
    """Default data provider backed by public HTTP biomedical APIs."""

    name: str = DEFAULT_PROVIDER_NAME
    uses_network: bool = True

    def is_available(self) -> bool:
        """Return True; public HTTP endpoints require no local index."""
        return True

    def __repr__(self) -> str:
        return f"PublicHTTPDataProvider(name={self.name!r}, uses_network={self.uses_network!r})"


def _iter_entry_points() -> list[importlib.metadata.EntryPoint]:
    eps = importlib.metadata.entry_points(group=PROVIDER_ENTRY_POINT_GROUP)
    return list(eps)


def list_data_providers() -> list[str]:
    """Return sorted unique names of built-in and entry-point-registered providers."""
    names = {DEFAULT_PROVIDER_NAME}
    for ep in _iter_entry_points():
        ep_name = getattr(ep, "name", "")
        if isinstance(ep_name, str) and ep_name.strip():
            names.add(ep_name.strip())
    return sorted(names)


def _validate_provider_instance(instance: Any, requested_name: str) -> DataProvider:
    # Keep a uniform ValueError contract across all invalid provider registrations.
    try:
        is_provider = isinstance(instance, DataProvider)
        if is_provider:
            provider_name = instance.name
            uses_network = instance.uses_network
            is_available = instance.is_available
    except Exception as exc:
        raise ValueError(f"Data provider {requested_name!r} is invalid: {exc}") from exc

    if not is_provider:
        raise ValueError(
            f"Data provider {requested_name!r} returned {type(instance).__name__}, "
            "which does not implement the DataProvider protocol."
        )
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ValueError(
            f"Data provider {requested_name!r} must expose a non-empty string `name`."
        )
    if provider_name.strip() != requested_name:
        raise ValueError(
            f"Data provider entry point {requested_name!r} returned provider "
            f"with mismatched name {provider_name!r}."
        )
    if not isinstance(uses_network, bool):
        raise ValueError(  # noqa: TRY004
            f"Data provider {requested_name!r} must expose a bool `uses_network` attribute."
        )
    if not callable(is_available):
        raise ValueError(  # noqa: TRY004
            f"Data provider {requested_name!r} must expose a callable `is_available()` method."
        )
    return instance


def get_data_provider(name: str | None = None) -> DataProvider:
    """Resolve and instantiate a registered ``DataProvider``.

    When ``name`` is ``None``, the ``LITMUS_DATA_PROVIDER`` environment variable is
    consulted, falling back to ``"public_http"`` if unset or blank. An explicit
    ``name`` takes precedence over the environment variable. Unknown, reserved,
    duplicate, non-callable, or invalid provider registrations raise ``ValueError``.
    """
    if name is None:
        env_value = os.environ.get(PROVIDER_ENV_VAR)
        resolved_name = (
            env_value.strip()
            if env_value is not None and env_value.strip()
            else DEFAULT_PROVIDER_NAME
        )
    else:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Data provider name must be a non-empty string.")
        resolved_name = name.strip()

    matches = [
        ep
        for ep in _iter_entry_points()
        if isinstance(getattr(ep, "name", None), str) and ep.name.strip() == resolved_name
    ]

    if resolved_name == DEFAULT_PROVIDER_NAME:
        if matches:
            raise ValueError(
                f"Data provider name {DEFAULT_PROVIDER_NAME!r} is reserved for the built-in "
                "default and cannot be overridden by an entry point."
            )
        return PublicHTTPDataProvider()

    if not matches:
        available = ", ".join(list_data_providers())
        raise ValueError(
            f"Unknown data provider {resolved_name!r}. Registered providers: {available}."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple entry points registered for data provider {resolved_name!r}."
        )

    entry_point = matches[0]
    try:
        target = entry_point.load()
    except Exception as exc:
        raise ValueError(f"Failed to load data provider {resolved_name!r}: {exc}") from exc

    if not callable(target):
        raise ValueError(  # noqa: TRY004
            f"Data provider entry point {resolved_name!r} must resolve to a callable "
            f"factory or class (got {type(target).__name__})."
        )

    try:
        instance = target()
    except Exception as exc:
        raise ValueError(f"Failed to instantiate data provider {resolved_name!r}: {exc}") from exc

    return _validate_provider_instance(instance, resolved_name)
