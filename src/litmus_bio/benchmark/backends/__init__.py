"""Pluggable 3D structure-prediction, docking, and external import backends."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from litmus_bio.benchmark.backends.base import (
        BackendCapabilities,
        ComputeExecutor,
        DockerExecutor,
        LocalVenvExecutor,
        PoseFormat,
        PredictionRequest,
        PredictionResult,
        ScoreDirection,
        StructureBackend,
        normalize_score_direction,
    )
    from litmus_bio.benchmark.backends.boltz2 import (
        Boltz2Backend,
        CoFoldRequest,
        CoFoldResult,
        LocalBoltzMPSRunner,
        build_boltz_yaml_dict,
        extract_affinity_metrics,
        extract_confidence_details,
        extract_confidence_metrics,
    )
    from litmus_bio.benchmark.backends.chai1 import Chai1Backend, build_chai_fasta
    from litmus_bio.benchmark.backends.docking import GninaBackend, VinaBackend
    from litmus_bio.benchmark.backends.external import ExternalImportBackend
    from litmus_bio.benchmark.backends.protenix import (
        ProtenixBackend,
        build_protenix_input_payload,
    )
    from litmus_bio.benchmark.backends.registry import (
        BACKEND_ENTRY_POINT_GROUP,
        describe_backends,
        get_backend,
        list_backends,
    )

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendCapabilities",
    "Boltz2Backend",
    "Chai1Backend",
    "CoFoldRequest",
    "CoFoldResult",
    "ComputeExecutor",
    "DockerExecutor",
    "ExternalImportBackend",
    "GninaBackend",
    "LocalBoltzMPSRunner",
    "LocalVenvExecutor",
    "PoseFormat",
    "PredictionRequest",
    "PredictionResult",
    "ProtenixBackend",
    "ScoreDirection",
    "StructureBackend",
    "VinaBackend",
    "build_boltz_yaml_dict",
    "build_chai_fasta",
    "build_protenix_input_payload",
    "describe_backends",
    "extract_affinity_metrics",
    "extract_confidence_details",
    "extract_confidence_metrics",
    "get_backend",
    "list_backends",
    "normalize_score_direction",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BACKEND_ENTRY_POINT_GROUP": (
        "litmus_bio.benchmark.backends.registry",
        "BACKEND_ENTRY_POINT_GROUP",
    ),
    "BackendCapabilities": ("litmus_bio.benchmark.backends.base", "BackendCapabilities"),
    "Boltz2Backend": ("litmus_bio.benchmark.backends.boltz2", "Boltz2Backend"),
    "Chai1Backend": ("litmus_bio.benchmark.backends.chai1", "Chai1Backend"),
    "CoFoldRequest": ("litmus_bio.benchmark.backends.boltz2", "CoFoldRequest"),
    "CoFoldResult": ("litmus_bio.benchmark.backends.boltz2", "CoFoldResult"),
    "ComputeExecutor": ("litmus_bio.benchmark.backends.base", "ComputeExecutor"),
    "DockerExecutor": ("litmus_bio.benchmark.backends.base", "DockerExecutor"),
    "ExternalImportBackend": ("litmus_bio.benchmark.backends.external", "ExternalImportBackend"),
    "GninaBackend": ("litmus_bio.benchmark.backends.docking", "GninaBackend"),
    "LocalBoltzMPSRunner": ("litmus_bio.benchmark.backends.boltz2", "LocalBoltzMPSRunner"),
    "LocalVenvExecutor": ("litmus_bio.benchmark.backends.base", "LocalVenvExecutor"),
    "PoseFormat": ("litmus_bio.benchmark.backends.base", "PoseFormat"),
    "PredictionRequest": ("litmus_bio.benchmark.backends.base", "PredictionRequest"),
    "PredictionResult": ("litmus_bio.benchmark.backends.base", "PredictionResult"),
    "ProtenixBackend": ("litmus_bio.benchmark.backends.protenix", "ProtenixBackend"),
    "ScoreDirection": ("litmus_bio.benchmark.backends.base", "ScoreDirection"),
    "StructureBackend": ("litmus_bio.benchmark.backends.base", "StructureBackend"),
    "VinaBackend": ("litmus_bio.benchmark.backends.docking", "VinaBackend"),
    "build_boltz_yaml_dict": ("litmus_bio.benchmark.backends.boltz2", "build_boltz_yaml_dict"),
    "build_chai_fasta": ("litmus_bio.benchmark.backends.chai1", "build_chai_fasta"),
    "build_protenix_input_payload": (
        "litmus_bio.benchmark.backends.protenix",
        "build_protenix_input_payload",
    ),
    "describe_backends": ("litmus_bio.benchmark.backends.registry", "describe_backends"),
    "extract_affinity_metrics": (
        "litmus_bio.benchmark.backends.boltz2",
        "extract_affinity_metrics",
    ),
    "extract_confidence_details": (
        "litmus_bio.benchmark.backends.boltz2",
        "extract_confidence_details",
    ),
    "extract_confidence_metrics": (
        "litmus_bio.benchmark.backends.boltz2",
        "extract_confidence_metrics",
    ),
    "get_backend": ("litmus_bio.benchmark.backends.registry", "get_backend"),
    "list_backends": ("litmus_bio.benchmark.backends.registry", "list_backends"),
    "normalize_score_direction": (
        "litmus_bio.benchmark.backends.base",
        "normalize_score_direction",
    ),
}


def __getattr__(name: str) -> object:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(_importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((set(globals()) | set(__all__)) - {"_importlib", "_TYPE_CHECKING", "_LAZY_EXPORTS"})
