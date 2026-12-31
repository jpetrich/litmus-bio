"""Local RDKit medicinal-chemistry profiling, heuristic alert catalogs, SA Score, and ADMET plugin hooks."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import numbers
import os
import re
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

import typer
from pydantic import BaseModel, Field, field_validator
from rdkit import Chem, RDConfig
from rdkit.Chem import QED, FilterCatalog, rdMolDescriptors
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.chem.descriptors import CnsMpoResult, compute_cns_mpo
from litmus_bio.chem.hygiene import (
    HygieneReport,
    evaluate_chemical_hygiene,
    standardize_single_api_parent,
)
from litmus_bio.chem.reactivity import ReactivityProfile, profile_chemical_reactivity

ADMET_ENTRY_POINT_GROUP = "litmus_bio.admet"
ADMET_ENV_VAR = "LITMUS_ADMET_PROVIDER"

AlertCatalogName = Literal["PAINS", "BRENK", "NIH", "LILLY_DEMERIT"]

__all__ = [
    "ADMET_ENTRY_POINT_GROUP",
    "ADMET_ENV_VAR",
    "ADMETPrediction",
    "ADMETProvider",
    "AlertCatalogName",
    "MedChemProfile",
    "PainsClassBalanceResult",
    "StructuralAlertHit",
    "compute_sa_score",
    "count_chiral_centers",
    "discover_admet_providers",
    "evaluate_pains_class_imbalance",
    "get_admet_provider",
    "has_pains_alert",
    "list_admet_providers",
    "medchem_cmd",
    "profile_medchem",
    "screen_secondary_alerts",
]


class StructuralAlertHit(BaseModel):
    """Heuristic 2D structural alert hit; never overrides empirical counter-screen measurements."""

    catalog: AlertCatalogName
    rule_name: str
    description: str
    heuristic_only: bool = True

    @field_validator("heuristic_only")
    @classmethod
    def _enforce_heuristic_only(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError(
                "StructuralAlertHit.heuristic_only must be True; 2D structural alerts are strictly heuristic."
            )
        return True


class PainsClassBalanceResult(BaseModel):
    """Non-deleting PAINS (A/B/C) class-imbalance diagnostic across active vs. inactive labels."""

    n_pos: int
    n_neg: int
    pains_pos_count: int
    pains_neg_count: int
    pains_pos_rate: float
    pains_neg_rate: float
    rate_diff: float
    fisher_exact_p: float
    warning: bool = False
    note: str = (
        "Diagnostic PAINS class-imbalance warning only; no compounds are auto-deleted. "
        "Confirm flagged structures against empirical counter-screens."
    )


class ADMETPrediction(BaseModel):
    """Single ADMET endpoint prediction emitted by an external ADMETProvider plugin."""

    endpoint: str
    value: float | str
    units: str | None = None
    model_name: str
    risk_flag: Literal["LOW", "MODERATE", "HIGH", "UNKNOWN"] = "UNKNOWN"


class MedChemProfile(BaseModel):
    """Local RDKit medicinal-chemistry descriptor, reactivity, complexity, and heuristic alert profile."""

    canonical_smiles: str
    hba: int
    rotb: int
    fsp3: float
    n_chiral_centers: int
    qed: float
    ro5_violations: int
    veber_pass: bool
    cns_mpo: CnsMpoResult
    reactivity: ReactivityProfile
    sa_score: float | None = None
    secondary_alerts: list[StructuralAlertHit] = Field(default_factory=list)
    admet_predictions: list[ADMETPrediction] = Field(default_factory=list)
    hygiene: HygieneReport | None = None
    note: str = (
        "2D structural alerts (PAINS/Brenk/NIH/Lilly) are heuristic triage signals and never override "
        "empirical NIH/NCGC/AlphaScreen counter-screen data."
    )


@runtime_checkable
class ADMETProvider(Protocol):
    """Protocol implemented by optional external ADMET model plugins (`litmus_bio.admet`)."""

    @property
    def name(self) -> str:
        """Stable identifier for this ADMET model provider."""
        ...

    def is_available(self) -> bool:
        """Return True when model weights/runtime are available to serve predictions."""
        ...

    def predict(self, smiles: str) -> list[ADMETPrediction]:
        """Return validated ADMET endpoint predictions for a canonical SMILES string."""
        ...


# Curated Lilly-inspired non-warhead medicinal chemistry demerit patterns (Bruns & Watson, J. Med. Chem. 2012),
# compiled into an RDKit FilterCatalog without duplicating targeted covalent warhead rules.
_LILLY_DEMERIT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "nitroarene",
        "[$(c[N+](=O)[O-]),$(cN(=O)=O)]",
        "Aromatic nitro group: mutagenic nitroreduction / idiosyncratic toxicity demerit.",
    ),
    (
        "hydrazone_or_acylhydrazone",
        "[#6]=[NX2][NX3]",
        "Hydrazone or acylhydrazone linkage: hydrolytic instability and assay interference demerit.",
    ),
    (
        "hydrazine_or_hydrazide",
        "[NX3;!$(N=*)]-[NX3;!$(N=*)]",
        "Hydrazine or hydrazide motif: oxidative bioactivation / hepatotoxicity demerit.",
    ),
    (
        "thiourea_or_thioamide",
        "[CX3](=[SX1])[NX3]",
        "Thiourea or thioamide group: CYP/FMO S-oxidation reactive metabolite demerit.",
    ),
    (
        "azo_linkage",
        "[#6][NX2]=[NX2][#6]",
        "Azo chromophore / reductive cleavage demerit.",
    ),
    (
        "unsubstituted_aniline",
        "[NX3H2]c1ccccc1",
        "Unsubstituted primary aniline: N-hydroxylation / quinone-imine bioactivation demerit.",
    ),
    (
        "catechol",
        "[OX2H1]c1c([OX2H1])cccc1",
        "Ortho-dihydroxybenzene (catechol): redox-cycling / metal-chelation demerit.",
    ),
    (
        "hydroquinone",
        "[OX2H1]c1ccc([OX2H1])cc1",
        "Para-dihydroxybenzene (hydroquinone): redox-cycling ortho/para-quinone precursor demerit.",
    ),
    (
        "aldehyde",
        "[CX3H1](=[OX1])[#6]",
        "Aldehyde group: reversible Schiff-base protein adduct and metabolic instability demerit.",
    ),
    (
        "perhaloalkyl_non_cf3",
        "[CX4]([Cl,Br,I])([Cl,Br,I])[Cl,Br,I]",
        "Trihalomethyl (Cl/Br/I) group: radical dehalogenation / reactive metabolite demerit.",
    ),
    (
        "linear_polyether_4plus",
        "[OX2][CX4][CX4][OX2][CX4][CX4][OX2][CX4][CX4][OX2]",
        "Extended polyether chain (>=4 ethyleneoxy units): surfactant / ionophore demerit.",
    ),
    (
        "unbranched_aliphatic_c8",
        "[CH2;R0][CH2;R0][CH2;R0][CH2;R0][CH2;R0][CH2;R0][CH2;R0][CH2,CH3;R0]",
        "Unbranched >=C8 aliphatic chain: high lipophilicity / colloidal aggregation demerit.",
    ),
    (
        "polycyclic_fused_arene_3plus",
        "[$(c1ccc2cc3ccccc3cc2c1),$(c1ccc2c(c1)ccc3ccccc23)]",
        "Tricyclic planar fused hydrocarbon (anthracene/phenanthrene): DNA intercalation / poor solubility demerit.",
    ),
)


def _build_builtin_filter_catalog(
    enum_attr: str,
) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, enum_attr))
    return FilterCatalog.FilterCatalog(params)


def _build_lilly_demerit_catalog() -> FilterCatalog.FilterCatalog:
    catalog = FilterCatalog.FilterCatalog()
    for rule_name, smarts, desc in _LILLY_DEMERIT_SPECS:
        matcher = FilterCatalog.SmartsMatcher(rule_name, smarts, 1)
        if not matcher.IsValid():
            raise RuntimeError(f"Invalid Lilly demerit SMARTS for {rule_name}: {smarts}")
        entry = FilterCatalog.FilterCatalogEntry(rule_name, matcher)
        entry.SetProp("FilterSet", "LILLY_DEMERIT")
        entry.SetProp("Scope", desc)
        catalog.AddEntry(entry)
    return catalog


_PAINS_CATALOG = _build_builtin_filter_catalog("PAINS")
_BRENK_CATALOG = _build_builtin_filter_catalog("BRENK")
_NIH_CATALOG = _build_builtin_filter_catalog("NIH")
_LILLY_CATALOG = _build_lilly_demerit_catalog()

_SECONDARY_CATALOGS: tuple[tuple[AlertCatalogName, FilterCatalog.FilterCatalog], ...] = (
    ("PAINS", _PAINS_CATALOG),
    ("BRENK", _BRENK_CATALOG),
    ("NIH", _NIH_CATALOG),
    ("LILLY_DEMERIT", _LILLY_CATALOG),
)

_SASCORER_MODULE: ModuleType | None = None
_SASCORER_LOAD_ATTEMPTED = False


def _load_rdkit_sascorer() -> ModuleType | None:
    """Load RDKit Contrib `SA_Score/sascorer.py` once if present in the RDKit distribution."""
    global _SASCORER_MODULE, _SASCORER_LOAD_ATTEMPTED
    if _SASCORER_LOAD_ATTEMPTED:
        return _SASCORER_MODULE
    _SASCORER_LOAD_ATTEMPTED = True

    contrib_dir = getattr(RDConfig, "RDContribDir", None)
    if not contrib_dir:
        return None
    sa_path = Path(str(contrib_dir)) / "SA_Score" / "sascorer.py"
    scores_path = Path(str(contrib_dir)) / "SA_Score" / "fpscores.pkl.gz"
    if not sa_path.is_file() or not scores_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location("_litmus_rdkit_sascorer", sa_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError, RuntimeError, SyntaxError, ValueError):
        return None
    _SASCORER_MODULE = module
    return _SASCORER_MODULE


def _strip_smiles_prefix(smiles: str) -> str:
    s = str(smiles or "").strip()
    m = re.match(r"^smiles\s*:\s*(.+)$", s, re.IGNORECASE)
    return m.group(1).strip() if m else s


def count_chiral_centers(mol_or_smiles: Chem.Mol | str) -> int:
    """Count tetrahedral chiral centers (assigned and unassigned) on a molecule."""
    if isinstance(mol_or_smiles, str):
        mol, _, _, _ = standardize_single_api_parent(_strip_smiles_prefix(mol_or_smiles))
    else:
        mol = mol_or_smiles
    return len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))


def compute_sa_score(mol_or_smiles: Chem.Mol | str) -> float | None:
    """Compute Ertl & Schuffenhauer Synthetic Accessibility (SA) Score in [1.0, 10.0].

    Returns `None` fail-closed if RDKit `Contrib/SA_Score` (`sascorer.py` + `fpscores.pkl.gz`)
    is unavailable in the local Python environment, avoiding uncalibrated heuristic substitutes.
    """
    if isinstance(mol_or_smiles, str):
        mol, _, _, _ = standardize_single_api_parent(_strip_smiles_prefix(mol_or_smiles))
    else:
        mol = mol_or_smiles
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    sascorer = _load_rdkit_sascorer()
    if sascorer is None:
        return None
    raw_val = sascorer.calculateScore(mol)
    if raw_val is None:
        return None
    return round(float(min(10.0, max(1.0, raw_val))), 3)


def screen_secondary_alerts(mol_or_smiles: Chem.Mol | str) -> list[StructuralAlertHit]:
    """Screen a molecule across PAINS (A/B/C), Brenk, NIH, and Lilly-inspired RDKit FilterCatalogs."""
    if isinstance(mol_or_smiles, str):
        mol, _, _, _ = standardize_single_api_parent(_strip_smiles_prefix(mol_or_smiles))
    else:
        mol = mol_or_smiles

    hits: list[StructuralAlertHit] = []
    seen: set[tuple[str, str]] = set()

    for catalog_name, catalog in _SECONDARY_CATALOGS:
        for entry in catalog.GetMatches(mol):
            rule_name = str(entry.GetDescription() or "").strip() or "unnamed_rule"
            key = (catalog_name, rule_name)
            if key in seen:
                continue
            seen.add(key)
            props = set(entry.GetPropList())
            filter_set = str(entry.GetProp("FilterSet")).strip() if "FilterSet" in props else ""
            scope = str(entry.GetProp("Scope")).strip() if "Scope" in props else ""
            if filter_set and scope and filter_set.lower() not in scope.lower():
                desc = f"{filter_set}: {scope}"
            elif scope:
                desc = scope
            elif filter_set:
                desc = f"{filter_set}: {rule_name}"
            else:
                desc = rule_name
            hits.append(
                StructuralAlertHit(
                    catalog=catalog_name,
                    rule_name=rule_name,
                    description=desc,
                    heuristic_only=True,
                )
            )
    return hits


def has_pains_alert(mol_or_smiles: Chem.Mol | str) -> bool:
    """Return True if a molecule matches any RDKit PAINS (A, B, or C) FilterCatalog pattern."""
    if isinstance(mol_or_smiles, str):
        raw = _strip_smiles_prefix(mol_or_smiles)
        if not raw:
            raise ValueError("Empty SMILES string supplied to has_pains_alert.")
        parsed = Chem.MolFromSmiles(raw)
        if parsed is None:
            raise ValueError(f"Invalid SMILES supplied to has_pains_alert: {mol_or_smiles!r}")
        try:
            mol, _, _, _ = standardize_single_api_parent(raw)
        except ValueError:
            mol = parsed
    else:
        mol = mol_or_smiles
    return bool(_PAINS_CATALOG.HasMatch(mol))


def evaluate_pains_class_imbalance(
    smiles_list: Sequence[str],
    labels: Sequence[int],
    *,
    min_abs_rate_diff: float = 0.15,
    fisher_p_threshold: float = 0.10,
) -> PainsClassBalanceResult:
    """Evaluate non-deleting PAINS (A/B/C) enrichment imbalance between actives (1) and inactives (0).

    Flags a diagnostic warning when PAINS alerts are disproportionately concentrated in either
    class (`abs(pains_pos_rate - pains_neg_rate) >= min_abs_rate_diff` or two-sided Fisher's exact
    `p <= fisher_p_threshold`), without deleting or altering any benchmark rows.
    """
    if len(smiles_list) != len(labels):
        raise ValueError(
            f"smiles_list ({len(smiles_list)}) and labels ({len(labels)}) must have identical length."
        )
    if min_abs_rate_diff < 0.0 or min_abs_rate_diff > 1.0:
        raise ValueError(f"min_abs_rate_diff must be in [0.0, 1.0] (got {min_abs_rate_diff}).")
    if fisher_p_threshold < 0.0 or fisher_p_threshold > 1.0:
        raise ValueError(f"fisher_p_threshold must be in [0.0, 1.0] (got {fisher_p_threshold}).")

    n_pos = 0
    n_neg = 0
    pains_pos_count = 0
    pains_neg_count = 0

    for idx, (smi, raw_lbl) in enumerate(zip(smiles_list, labels, strict=True), 1):
        if isinstance(raw_lbl, bool) or (
            type(raw_lbl).__module__ == "numpy" and type(raw_lbl).__name__ in ("bool", "bool_")
        ):
            lbl = int(bool(raw_lbl))
        elif isinstance(raw_lbl, numbers.Integral) and int(raw_lbl) in (0, 1):
            lbl = int(raw_lbl)
        else:
            raise ValueError(f"Binary label at index {idx} must be 0 or 1 (got {raw_lbl!r}).")

        matched = has_pains_alert(smi)
        if lbl == 1:
            n_pos += 1
            if matched:
                pains_pos_count += 1
        else:
            n_neg += 1
            if matched:
                pains_neg_count += 1

    pains_pos_rate = (pains_pos_count / n_pos) if n_pos > 0 else 0.0
    pains_neg_rate = (pains_neg_count / n_neg) if n_neg > 0 else 0.0
    raw_diff = pains_pos_rate - pains_neg_rate

    if n_pos > 0 and n_neg > 0:
        from scipy.stats import fisher_exact

        contingency = [
            [pains_pos_count, n_pos - pains_pos_count],
            [pains_neg_count, n_neg - pains_neg_count],
        ]
        _, p_val = fisher_exact(contingency, alternative="two-sided")
        fisher_p = float(p_val)
    else:
        fisher_p = 1.0

    total_pains = pains_pos_count + pains_neg_count
    warn = bool(
        n_pos > 0
        and n_neg > 0
        and total_pains > 0
        and (abs(raw_diff) >= min_abs_rate_diff or fisher_p <= fisher_p_threshold)
    )

    return PainsClassBalanceResult(
        n_pos=n_pos,
        n_neg=n_neg,
        pains_pos_count=pains_pos_count,
        pains_neg_count=pains_neg_count,
        pains_pos_rate=round(pains_pos_rate, 6),
        pains_neg_rate=round(pains_neg_rate, 6),
        rate_diff=round(raw_diff, 6),
        fisher_exact_p=round(fisher_p, 6),
        warning=warn,
    )


def _iter_admet_entry_points() -> list[importlib.metadata.EntryPoint]:
    return list(importlib.metadata.entry_points(group=ADMET_ENTRY_POINT_GROUP))


def list_admet_providers() -> list[str]:
    """Return sorted unique names of entry-point-registered ADMET providers."""
    names: set[str] = set()
    for ep in _iter_admet_entry_points():
        ep_name = getattr(ep, "name", "")
        if isinstance(ep_name, str) and ep_name.strip():
            names.add(ep_name.strip())
    return sorted(names)


def _validate_admet_provider_instance(
    instance: Any,
    requested_name: str | None = None,
) -> ADMETProvider:
    label = requested_name or getattr(instance, "name", None) or type(instance).__name__
    try:
        is_provider = isinstance(instance, ADMETProvider)
        if is_provider:
            provider_name = instance.name
            is_available_fn = instance.is_available
            predict_fn = instance.predict
    except Exception as exc:
        raise ValueError(f"ADMET provider {label!r} is invalid: {exc}") from exc

    if not is_provider:
        raise ValueError(
            f"ADMET provider {label!r} returned {type(instance).__name__}, "
            "which does not implement the ADMETProvider protocol."
        )
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise ValueError(
            f"ADMET provider {label!r} must expose a non-empty string `name`."
        )
    if requested_name is not None and provider_name.strip() != requested_name:
        raise ValueError(
            f"ADMET provider entry point {requested_name!r} returned provider "
            f"with mismatched name {provider_name!r}."
        )
    if not callable(is_available_fn):
        raise ValueError(  # noqa: TRY004
            f"ADMET provider {label!r} must expose a callable `is_available()` method."
        )
    if not callable(predict_fn):
        raise ValueError(  # noqa: TRY004
            f"ADMET provider {label!r} must expose a callable `predict(smiles)` method."
        )
    return instance


def _load_admet_entry_point(ep: importlib.metadata.EntryPoint, expected_name: str) -> ADMETProvider:
    try:
        target = ep.load()
    except Exception as exc:
        raise ValueError(f"Failed to load ADMET provider {expected_name!r}: {exc}") from exc

    if not callable(target):
        raise ValueError(  # noqa: TRY004
            f"ADMET provider entry point {expected_name!r} must resolve to a callable "
            f"factory or class (got {type(target).__name__})."
        )

    try:
        instance = target()
    except Exception as exc:
        raise ValueError(f"Failed to instantiate ADMET provider {expected_name!r}: {exc}") from exc

    return _validate_admet_provider_instance(instance, expected_name)


def get_admet_provider(name: str) -> ADMETProvider:
    """Resolve and instantiate a named `ADMETProvider` from `litmus_bio.admet` entry points."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("ADMET provider name must be a non-empty string.")
    resolved = name.strip()

    matches = [
        ep
        for ep in _iter_admet_entry_points()
        if isinstance(getattr(ep, "name", None), str) and ep.name.strip() == resolved
    ]
    if not matches:
        available = ", ".join(list_admet_providers()) or "none"
        raise ValueError(
            f"Unknown ADMET provider {resolved!r}. Registered providers: {available}."
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple entry points registered for ADMET provider {resolved!r}.")

    return _load_admet_entry_point(matches[0], resolved)


def discover_admet_providers() -> list[ADMETProvider]:
    """Load and validate all entry-point-registered `ADMETProvider` plugins fail-closed."""
    eps = _iter_admet_entry_points()
    if not eps:
        return []

    seen_names: set[str] = set()
    providers: list[ADMETProvider] = []
    for ep in eps:
        raw_name = getattr(ep, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Registered ADMET provider entry point has an empty name.")
        ep_name = raw_name.strip()
        if ep_name in seen_names:
            raise ValueError(f"Multiple entry points registered for ADMET provider {ep_name!r}.")
        seen_names.add(ep_name)
        providers.append(_load_admet_entry_point(ep, ep_name))
    return providers


def _run_admet_predictions(
    canonical_smiles: str,
    *,
    admet_provider: ADMETProvider | str | None,
) -> list[ADMETPrediction]:
    providers: list[ADMETProvider]
    explicit_request = admet_provider is not None
    if isinstance(admet_provider, str):
        providers = [get_admet_provider(admet_provider)]
    elif admet_provider is not None:
        providers = [_validate_admet_provider_instance(admet_provider)]
    else:
        env_name = os.environ.get(ADMET_ENV_VAR)
        if env_name is not None and env_name.strip():
            explicit_request = True
            providers = [get_admet_provider(env_name.strip())]
        else:
            # Never auto-invoke unselected plugins with compound structures.
            providers = []

    predictions: list[ADMETPrediction] = []
    for provider in providers:
        avail = provider.is_available()
        if not isinstance(avail, bool):
            raise ValueError(  # noqa: TRY004
                f"ADMET provider {provider.name!r}.is_available() must return bool."
            )
        if not avail:
            if explicit_request:
                raise ValueError(f"Requested ADMET provider {provider.name!r} is not available.")
            continue
        raw_preds = provider.predict(canonical_smiles)
        if not isinstance(raw_preds, Sequence) or isinstance(raw_preds, (str, bytes)):
            raise ValueError(  # noqa: TRY004
                f"ADMET provider {provider.name!r}.predict() must return a sequence of ADMETPrediction items."
            )
        for item in raw_preds:
            predictions.append(
                item
                if isinstance(item, ADMETPrediction)
                else ADMETPrediction.model_validate(item)
            )
    return predictions


def profile_medchem(
    smiles: str,
    *,
    admet_provider: ADMETProvider | str | None = None,
    include_admet: bool = True,
) -> MedChemProfile:
    """Compute local RDKit medicinal-chemistry descriptors, reactivity, SA score, and heuristic alerts.

    Delegates CNS-MPO calculation directly to `compute_cns_mpo()`, covalent/electrophilic reactivity
    directly to `profile_chemical_reactivity()`, and salt/mixture standardization directly to
    `evaluate_chemical_hygiene()` / `standardize_single_api_parent()`.
    """
    raw = _strip_smiles_prefix(smiles)
    if not raw:
        raise ValueError("Empty SMILES string supplied for med-chem profiling.")

    hygiene = evaluate_chemical_hygiene(raw)
    if "invalid_smiles" in hygiene.reasons:
        raise ValueError(f"Invalid SMILES string supplied for med-chem profiling: {smiles!r}")
    if hygiene.fragment_kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE"):
        raise ValueError(
            f"Mixture quarantined ({hygiene.fragment_kind}): {hygiene.reasons}. "
            "Supply a single-API structure for med-chem profiling."
        )

    parent_mol, canonical_smiles, _, _ = standardize_single_api_parent(raw)

    # Direct delegation to shipped CNS-MPO and reactivity modules (zero duplicated SMARTS or math)
    cns_mpo = compute_cns_mpo(parent_mol)
    reactivity = profile_chemical_reactivity(canonical_smiles)

    hba = int(rdMolDescriptors.CalcNumHBA(parent_mol))
    rotb = int(rdMolDescriptors.CalcNumRotatableBonds(parent_mol))
    fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(parent_mol)), 4)
    n_chiral = count_chiral_centers(parent_mol)
    qed_val = round(float(QED.qed(parent_mol)), 4)

    ro5_violations = int(
        (cns_mpo.mw > 500.0)
        + (cns_mpo.clogp > 5.0)
        + (cns_mpo.hbd > 5)
        + (hba > 10)
    )
    veber_pass = bool(rotb <= 10 and cns_mpo.tpsa <= 140.0)
    sa_score = compute_sa_score(parent_mol)
    secondary_alerts = screen_secondary_alerts(parent_mol)
    admet_preds = (
        _run_admet_predictions(canonical_smiles, admet_provider=admet_provider)
        if include_admet
        else []
    )

    return MedChemProfile(
        canonical_smiles=canonical_smiles,
        hba=hba,
        rotb=rotb,
        fsp3=fsp3,
        n_chiral_centers=n_chiral,
        qed=qed_val,
        ro5_violations=ro5_violations,
        veber_pass=veber_pass,
        cns_mpo=cns_mpo,
        reactivity=reactivity,
        sa_score=sa_score,
        secondary_alerts=secondary_alerts,
        admet_predictions=admet_preds,
        hygiene=hygiene,
    )


def medchem_cmd(
    compound: Annotated[
        str,
        typer.Option("--compound", "-c", help="Single-API SMILES string to profile locally via RDKit."),
    ],
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit strict Pydantic JSON schema to stdout."),
    ] = False,
) -> None:
    """Profile local RDKit med-chem properties, CNS-MPO, reactivity, SA score, and heuristic alerts."""
    try:
        prof = profile_medchem(compound)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(prof.model_dump_json(indent=2))
        return

    out = Console()
    mpo = prof.cns_mpo
    react = prof.reactivity
    sa_txt = f"{prof.sa_score:.2f}" if prof.sa_score is not None else "N/A"
    out.print(
        Panel(
            f"[bold]Canonical SMILES:[/bold] {prof.canonical_smiles}\n"
            f"[bold]MW:[/bold] {mpo.mw:.2f} | [bold]cLogP:[/bold] {mpo.clogp:.2f} | "
            f"[bold]cLogD (pH 7.4):[/bold] {mpo.clogd_ph74:.2f} | [bold]TPSA:[/bold] {mpo.tpsa:.1f}\n"
            f"[bold]HBD / HBA:[/bold] {mpo.hbd} / {prof.hba} | [bold]RotB:[/bold] {prof.rotb} | "
            f"[bold]Fsp3:[/bold] {prof.fsp3:.3f} | [bold]Chiral Centers:[/bold] {prof.n_chiral_centers}\n"
            f"[bold]QED:[/bold] {prof.qed:.3f} | [bold]Lipinski Ro5 Violations:[/bold] {prof.ro5_violations} | "
            f"[bold]Veber Pass:[/bold] {prof.veber_pass} | [bold]SA Score:[/bold] {sa_txt}\n"
            f"[bold]CNS MPO:[/bold] {mpo.cns_mpo:.2f} ({mpo.bbb_tier}) | "
            f"[bold]Reactivity Tier:[/bold] {react.tier}"
            + (f" ({', '.join(react.warhead_names + react.indiscriminate_alert_names)})" if react.alerts else ""),
            title="litmus-bio Med-Chem Profile",
        )
    )
    if prof.secondary_alerts:
        atbl = Table(title=f"Secondary Heuristic Alerts ({len(prof.secondary_alerts)})")
        atbl.add_column("Catalog")
        atbl.add_column("Rule")
        atbl.add_column("Description")
        atbl.add_column("Heuristic Only")
        for hit in prof.secondary_alerts:
            atbl.add_row(hit.catalog, hit.rule_name, hit.description, str(hit.heuristic_only))
        out.print(atbl)

    if prof.admet_predictions:
        ptbl = Table(title=f"ADMET Predictions ({len(prof.admet_predictions)})")
        ptbl.add_column("Endpoint")
        ptbl.add_column("Value", justify="right")
        ptbl.add_column("Units")
        ptbl.add_column("Risk")
        ptbl.add_column("Model")
        for pred in prof.admet_predictions:
            ptbl.add_row(
                pred.endpoint,
                str(pred.value),
                pred.units or "-",
                pred.risk_flag,
                pred.model_name,
            )
        out.print(ptbl)
    out.print(f"[dim]{prof.note}[/dim]")
