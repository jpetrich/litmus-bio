"""litmus-bio: verification, experimental provenance, and model-discrimination platform."""

from __future__ import annotations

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

__version__ = "0.4.0a2"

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
