"""Pluggable 3D structure-prediction, docking, and external import backends."""

from __future__ import annotations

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
