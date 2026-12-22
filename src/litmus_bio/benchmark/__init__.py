"""Three-regime model-discrimination benchmark engine for litmus-bio."""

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
