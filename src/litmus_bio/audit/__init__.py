"""Experimental provenance auditing and contextual assay interference profiling."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from litmus_bio.audit.interference import (
        COUNTER_SCREEN_SPECS,
        profile_assay_interference,
        verify_counter_screen_metadata,
    )
    from litmus_bio.audit.models import (
        AssayEvidenceItem,
        CoverageManifest,
        FailedQueryRecord,
        InterferenceHit,
        InterferenceProfile,
        PdbCoCrystalHit,
        PdbContactClass,
        ProvenanceAuditResult,
        ProvenanceVerdict,
        TestedAnalogHit,
    )
    from litmus_bio.audit.provenance import (
        audit_compound_target,
        find_tested_analogs,
        load_pubchem_aid_by_cid,
    )

__all__ = [
    "COUNTER_SCREEN_SPECS",
    "AssayEvidenceItem",
    "CoverageManifest",
    "FailedQueryRecord",
    "InterferenceHit",
    "InterferenceProfile",
    "PdbCoCrystalHit",
    "PdbContactClass",
    "ProvenanceAuditResult",
    "ProvenanceVerdict",
    "TestedAnalogHit",
    "audit_compound_target",
    "find_tested_analogs",
    "load_pubchem_aid_by_cid",
    "profile_assay_interference",
    "verify_counter_screen_metadata",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "COUNTER_SCREEN_SPECS": ("litmus_bio.audit.interference", "COUNTER_SCREEN_SPECS"),
    "AssayEvidenceItem": ("litmus_bio.audit.models", "AssayEvidenceItem"),
    "CoverageManifest": ("litmus_bio.audit.models", "CoverageManifest"),
    "FailedQueryRecord": ("litmus_bio.audit.models", "FailedQueryRecord"),
    "InterferenceHit": ("litmus_bio.audit.models", "InterferenceHit"),
    "InterferenceProfile": ("litmus_bio.audit.models", "InterferenceProfile"),
    "PdbCoCrystalHit": ("litmus_bio.audit.models", "PdbCoCrystalHit"),
    "PdbContactClass": ("litmus_bio.audit.models", "PdbContactClass"),
    "ProvenanceAuditResult": ("litmus_bio.audit.models", "ProvenanceAuditResult"),
    "ProvenanceVerdict": ("litmus_bio.audit.models", "ProvenanceVerdict"),
    "TestedAnalogHit": ("litmus_bio.audit.models", "TestedAnalogHit"),
    "audit_compound_target": ("litmus_bio.audit.provenance", "audit_compound_target"),
    "find_tested_analogs": ("litmus_bio.audit.provenance", "find_tested_analogs"),
    "load_pubchem_aid_by_cid": ("litmus_bio.audit.provenance", "load_pubchem_aid_by_cid"),
    "profile_assay_interference": ("litmus_bio.audit.interference", "profile_assay_interference"),
    "verify_counter_screen_metadata": (
        "litmus_bio.audit.interference",
        "verify_counter_screen_metadata",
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
