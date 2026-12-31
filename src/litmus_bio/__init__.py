"""litmus-bio: verification, experimental provenance, and model-discrimination platform."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from litmus_bio.audit.html_report import render_triage_html_report
    from litmus_bio.audit.interference import profile_assay_interference
    from litmus_bio.audit.provenance import (
        audit_compound_target,
        find_tested_analogs,
        triage_compound_batch,
    )
    from litmus_bio.benchmark.baselines import (
        check_benchmark_shortcuts,
        evaluate_property_null_checks,
        evaluate_protein_blind_shortcut,
        evaluate_scaffold_split_ecfp4_baselines,
    )
    from litmus_bio.benchmark.swap_workflow import (
        build_swap_manifest,
        evaluate_paired_swap,
    )
    from litmus_bio.chem.descriptors import compute_cns_mpo
    from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
    from litmus_bio.chem.identity import resolve_chemical_identity
    from litmus_bio.chem.reactivity import profile_chemical_reactivity

__version__ = "0.5.2"

__all__ = [
    "__version__",
    "audit_compound_target",
    "build_swap_manifest",
    "check_benchmark_shortcuts",
    "compute_cns_mpo",
    "evaluate_chemical_hygiene",
    "evaluate_paired_swap",
    "evaluate_property_null_checks",
    "evaluate_protein_blind_shortcut",
    "evaluate_scaffold_split_ecfp4_baselines",
    "find_tested_analogs",
    "profile_assay_interference",
    "profile_chemical_reactivity",
    "render_triage_html_report",
    "resolve_chemical_identity",
    "triage_compound_batch",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "audit_compound_target": ("litmus_bio.audit.provenance", "audit_compound_target"),
    "build_swap_manifest": ("litmus_bio.benchmark.swap_workflow", "build_swap_manifest"),
    "check_benchmark_shortcuts": ("litmus_bio.benchmark.baselines", "check_benchmark_shortcuts"),
    "compute_cns_mpo": ("litmus_bio.chem.descriptors", "compute_cns_mpo"),
    "evaluate_chemical_hygiene": ("litmus_bio.chem.hygiene", "evaluate_chemical_hygiene"),
    "evaluate_paired_swap": ("litmus_bio.benchmark.swap_workflow", "evaluate_paired_swap"),
    "evaluate_property_null_checks": (
        "litmus_bio.benchmark.baselines",
        "evaluate_property_null_checks",
    ),
    "evaluate_protein_blind_shortcut": (
        "litmus_bio.benchmark.baselines",
        "evaluate_protein_blind_shortcut",
    ),
    "evaluate_scaffold_split_ecfp4_baselines": (
        "litmus_bio.benchmark.baselines",
        "evaluate_scaffold_split_ecfp4_baselines",
    ),
    "find_tested_analogs": ("litmus_bio.audit.provenance", "find_tested_analogs"),
    "profile_assay_interference": ("litmus_bio.audit.interference", "profile_assay_interference"),
    "profile_chemical_reactivity": ("litmus_bio.chem.reactivity", "profile_chemical_reactivity"),
    "render_triage_html_report": ("litmus_bio.audit.html_report", "render_triage_html_report"),
    "resolve_chemical_identity": ("litmus_bio.chem.identity", "resolve_chemical_identity"),
    "triage_compound_batch": ("litmus_bio.audit.provenance", "triage_compound_batch"),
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
