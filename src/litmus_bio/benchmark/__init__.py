"""Three-regime model-discrimination benchmark engine for litmus-bio."""

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from litmus_bio.benchmark.baselines import (
        assign_murcko_scaffold_folds,
        compute_physchem_descriptors,
        evaluate_property_null_checks,
        evaluate_scaffold_split_ecfp4_baselines,
        fetch_pre_cutoff_pdb_ligands,
        murcko_scaffold_smiles,
        stratify_by_pdb_similarity,
        verify_zero_scaffold_leakage,
    )
    from litmus_bio.benchmark.geometry import (
        AngleTypedHBond,
        PoseGeometrySummary,
        analyze_cif_binding_geometry,
        get_ligand_donor_acceptor_indices,
    )
    from litmus_bio.benchmark.stats import (
        MetricCI,
        PairedDeltaCI,
        ProportionCI,
        bootstrap_ef_ci,
        bootstrap_pr_auc_ci,
        bootstrap_roc_auc_ci,
        bootstrap_spearman_ci,
        clopper_pearson_ci,
        evaluate_mmp_pairs,
        paired_bootstrap_delta_auc,
    )

__all__ = [
    "AngleTypedHBond",
    "MetricCI",
    "PairedDeltaCI",
    "PoseGeometrySummary",
    "ProportionCI",
    "analyze_cif_binding_geometry",
    "assign_murcko_scaffold_folds",
    "bootstrap_ef_ci",
    "bootstrap_pr_auc_ci",
    "bootstrap_roc_auc_ci",
    "bootstrap_spearman_ci",
    "clopper_pearson_ci",
    "compute_physchem_descriptors",
    "evaluate_mmp_pairs",
    "evaluate_property_null_checks",
    "evaluate_scaffold_split_ecfp4_baselines",
    "fetch_pre_cutoff_pdb_ligands",
    "get_ligand_donor_acceptor_indices",
    "murcko_scaffold_smiles",
    "paired_bootstrap_delta_auc",
    "stratify_by_pdb_similarity",
    "verify_zero_scaffold_leakage",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AngleTypedHBond": ("litmus_bio.benchmark.geometry", "AngleTypedHBond"),
    "MetricCI": ("litmus_bio.benchmark.stats", "MetricCI"),
    "PairedDeltaCI": ("litmus_bio.benchmark.stats", "PairedDeltaCI"),
    "PoseGeometrySummary": ("litmus_bio.benchmark.geometry", "PoseGeometrySummary"),
    "ProportionCI": ("litmus_bio.benchmark.stats", "ProportionCI"),
    "analyze_cif_binding_geometry": (
        "litmus_bio.benchmark.geometry",
        "analyze_cif_binding_geometry",
    ),
    "assign_murcko_scaffold_folds": (
        "litmus_bio.benchmark.baselines",
        "assign_murcko_scaffold_folds",
    ),
    "bootstrap_ef_ci": ("litmus_bio.benchmark.stats", "bootstrap_ef_ci"),
    "bootstrap_pr_auc_ci": ("litmus_bio.benchmark.stats", "bootstrap_pr_auc_ci"),
    "bootstrap_roc_auc_ci": ("litmus_bio.benchmark.stats", "bootstrap_roc_auc_ci"),
    "bootstrap_spearman_ci": ("litmus_bio.benchmark.stats", "bootstrap_spearman_ci"),
    "clopper_pearson_ci": ("litmus_bio.benchmark.stats", "clopper_pearson_ci"),
    "compute_physchem_descriptors": (
        "litmus_bio.benchmark.baselines",
        "compute_physchem_descriptors",
    ),
    "evaluate_mmp_pairs": ("litmus_bio.benchmark.stats", "evaluate_mmp_pairs"),
    "evaluate_property_null_checks": (
        "litmus_bio.benchmark.baselines",
        "evaluate_property_null_checks",
    ),
    "evaluate_scaffold_split_ecfp4_baselines": (
        "litmus_bio.benchmark.baselines",
        "evaluate_scaffold_split_ecfp4_baselines",
    ),
    "fetch_pre_cutoff_pdb_ligands": (
        "litmus_bio.benchmark.baselines",
        "fetch_pre_cutoff_pdb_ligands",
    ),
    "get_ligand_donor_acceptor_indices": (
        "litmus_bio.benchmark.geometry",
        "get_ligand_donor_acceptor_indices",
    ),
    "murcko_scaffold_smiles": ("litmus_bio.benchmark.baselines", "murcko_scaffold_smiles"),
    "paired_bootstrap_delta_auc": ("litmus_bio.benchmark.stats", "paired_bootstrap_delta_auc"),
    "stratify_by_pdb_similarity": ("litmus_bio.benchmark.baselines", "stratify_by_pdb_similarity"),
    "verify_zero_scaffold_leakage": (
        "litmus_bio.benchmark.baselines",
        "verify_zero_scaffold_leakage",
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
