"""Chemical hygiene, stable-vs-radioactive nuclide filtering, salt/mixture classification, and identity graph."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from litmus_bio.chem.descriptors import CnsMpoResult, compute_cns_mpo
    from litmus_bio.chem.hygiene import (
        FragmentClassification,
        HygieneReport,
        classify_mixture_fragments,
        evaluate_chemical_hygiene,
        standardize_single_api_parent,
    )
    from litmus_bio.chem.identity import (
        ChemicalIdentity,
        RelatedSubstance,
        RelationshipTier,
        SynonymMismatchWarning,
        classify_relationship,
        compute_morgan_tanimoto,
        resolve_chemical_identity,
    )

__all__ = [
    "ChemicalIdentity",
    "CnsMpoResult",
    "FragmentClassification",
    "HygieneReport",
    "RelatedSubstance",
    "RelationshipTier",
    "SynonymMismatchWarning",
    "classify_mixture_fragments",
    "classify_relationship",
    "compute_cns_mpo",
    "compute_morgan_tanimoto",
    "evaluate_chemical_hygiene",
    "resolve_chemical_identity",
    "standardize_single_api_parent",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ChemicalIdentity": ("litmus_bio.chem.identity", "ChemicalIdentity"),
    "CnsMpoResult": ("litmus_bio.chem.descriptors", "CnsMpoResult"),
    "FragmentClassification": ("litmus_bio.chem.hygiene", "FragmentClassification"),
    "HygieneReport": ("litmus_bio.chem.hygiene", "HygieneReport"),
    "RelatedSubstance": ("litmus_bio.chem.identity", "RelatedSubstance"),
    "RelationshipTier": ("litmus_bio.chem.identity", "RelationshipTier"),
    "SynonymMismatchWarning": ("litmus_bio.chem.identity", "SynonymMismatchWarning"),
    "classify_mixture_fragments": ("litmus_bio.chem.hygiene", "classify_mixture_fragments"),
    "classify_relationship": ("litmus_bio.chem.identity", "classify_relationship"),
    "compute_cns_mpo": ("litmus_bio.chem.descriptors", "compute_cns_mpo"),
    "compute_morgan_tanimoto": ("litmus_bio.chem.identity", "compute_morgan_tanimoto"),
    "evaluate_chemical_hygiene": ("litmus_bio.chem.hygiene", "evaluate_chemical_hygiene"),
    "resolve_chemical_identity": ("litmus_bio.chem.identity", "resolve_chemical_identity"),
    "standardize_single_api_parent": ("litmus_bio.chem.hygiene", "standardize_single_api_parent"),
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
