"""Pydantic schemas for provenance auditing, target-annotation conflicts, coverage manifests, and interference profiling."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from litmus_bio.chem.identity import ChemicalIdentity, RelationshipTier, SynonymMismatchWarning
from litmus_bio.chem.reactivity import ReactivityProfile, ReactivityTier

if TYPE_CHECKING:
    from litmus_bio.audit.patents import PatentPriorArtReport
    from litmus_bio.audit.selectivity import SelectivityProfile
    from litmus_bio.chem.catalog import BuyabilityReport
    from litmus_bio.chem.medchem import MedChemProfile

ProvenanceVerdict = Literal[
    "CONFIRMED_ACTIVE",
    "STRUCTURAL_DIRECT_CONTACT_ONLY",
    "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED",
    "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER",
    "CONFLICTING_EXPERIMENTAL_EVIDENCE",
    "AMBIGUOUS_TARGET_ATTRIBUTION",
    "PRIOR_INCONCLUSIVE_UNRESOLVED",
    "KNOWN_INACTIVE",
    "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
    "INCOMPLETE_COVERAGE",
]

PdbContactClass = Literal[
    "DIRECT_CHAIN_CONTACT",
    "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN",
    "UNRESOLVED_CHAIN_CONTACT",
]

AssayModality = Literal[
    "direct_biochemical_inhibition",
    "direct_biophysical_binding",
    "functional_agonist_antagonist",
    "cellular_phenotypic",
    "counterscreen_viability_toxicity",
    "off_target_selectivity",
    "unspecified",
]

AssayReadoutTechnology = Literal[
    "ALPHASCREEN_ALPHALISA",
    "TR_FRET_HTRF",
    "FLUORESCENCE_UV_VIS",
    "LUCIFERASE_REPORTER",
    "RADIOMETRIC_OR_LCMS_ORTHOGONAL",
    "LABEL_FREE_BIOPHYSICAL",
    "ABSORBANCE_COLORIMETRIC",
    "CELLULAR_VIABILITY_OR_REPORTER",
    "UNSPECIFIED",
]

AlphaScreenAdvisoryStatus = Literal[
    "NONE",
    "ALPHASCREEN_COUNTER_SCREEN_HIT",
    "ALPHASCREEN_COUNTER_SCREEN_HIT_WITH_ORTHOGONAL_SUPPORT",
    "ALPHASCREEN_UNVERIFIED_READOUT",
]

InterferenceClassification = Literal[
    "DIRECT_COUNTER_SCREEN",
    "SUSPECTED_FUNCTIONAL_CROSS_HIT",
]

InterferenceHitStatus = Literal[
    "ACTIVE_INTERFERENCE",
    "INCONCLUSIVE_INTERFERENCE",
    "TESTED_CLEAN_INACTIVE",
]


class FailedQueryRecord(BaseModel):
    source: str
    endpoint: str
    error: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class TargetAnnotationConflict(BaseModel):
    """Detected mismatch between an assay's title/literature target and its deposited database protein target."""

    assay_id: str
    requested_uniprot: str
    assay_title: str
    deposited_target_accession: str | None = None
    deposited_target_name: str | None = None
    chembl_mirror_target: str | None = None
    severity: Literal["HIGH", "MEDIUM"] = "HIGH"
    message: str


class CoverageManifest(BaseModel):
    """Explicit record of what was searched, what succeeded, and what failed (never claims full recall)."""

    sources_searched: list[str] = Field(default_factory=list)
    pubchem_aids_checked: list[int] = Field(default_factory=list)
    chembl_targets_checked: list[str] = Field(default_factory=list)
    chembl_molecules_checked: list[str] = Field(default_factory=list)
    pdb_entries_checked: int = 0
    related_cids_checked: int = 0
    candidate_records: int = 0
    attempted_records: int = 0
    succeeded_records: int = 0
    omitted_by_cap: int = 0
    quarantined_mixture_cids_excluded: list[int] = Field(default_factory=list)
    pagination_caps_hit: list[str] = Field(default_factory=list)
    failed_queries: list[FailedQueryRecord] = Field(default_factory=list)
    skipped_corrupted_pdb_ligands: list[dict[str, Any]] = Field(default_factory=list)
    skipped_upstream_records: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    direct_evidence_complete: bool = True
    complete: bool = True
    caveat: str = (
        "Results reflect only the explicitly listed public sources and cached/queried assays; "
        "absence of records does not guarantee global novelty outside searched databases."
    )


class AssayEvidenceItem(BaseModel):
    source: Literal["pubchem_bioassay", "chembl", "bindingdb"]
    assay_id: str
    assay_name: str | None = None
    assay_role: Literal["primary_qhts", "confirmatory", "biophysical_dsf", "literature", "other"] = "other"
    assay_modality: AssayModality = "unspecified"
    readout_technology: AssayReadoutTechnology = "UNSPECIFIED"
    mechanism_class: str | None = None
    eligible_for_target_activity: bool = True
    ineligibility_reason: str | None = None
    substance_or_activity_id: str | None = None
    matched_cid: int | None = None
    matched_chembl_id: str | None = None
    relationship: RelationshipTier
    tanimoto: float | None = None
    outcome: str
    endpoint_type: str | None = None
    standard_relation: str | None = None
    ac50_um: float | None = None
    max_tested_conc_um: float | None = None
    curve_class: str | None = None
    detergent: str | None = None
    wavelength_nm: str | None = None
    pmid: str | None = None
    doi: str | None = None
    patent_id: str | None = None
    comment: str | None = None
    is_mirror_duplicate: bool = False
    mirror_of_assay_id: str | None = None
    url: str
    chembl_document_id: str | None = None
    cell_name: str | None = None
    cell_chembl_id: str | None = None


class PdbCoCrystalHit(BaseModel):
    pdb_id: str
    ligand_comp_id: str
    ligand_smiles: str | None = None
    ligand_inchikey: str | None = None
    relationship: RelationshipTier
    tanimoto: float | None = None
    resolution_angstrom: float | None = None
    release_date: str | None = None
    contact_classification: PdbContactClass = "UNRESOLVED_CHAIN_CONTACT"
    min_heavy_atom_dist_angstrom: float | None = None
    contacting_chains: list[str] = Field(default_factory=list)
    eligible_for_target_activity: bool = False
    ineligibility_reason: str | None = None
    url: str
    primary_citation_doi: str | None = None
    primary_citation_pmid: str | None = None


class TestedAnalogHit(BaseModel):
    source: Literal["pubchem_bioassay", "chembl", "pdb"]
    identifier: str
    smiles: str
    inchikey: str
    tanimoto: float
    outcome: str
    ac50_um: float | None = None
    assay_id: str
    url: str


class InterferenceHit(BaseModel):
    assay_aid: int
    assay_name: str
    classification: InterferenceClassification
    hit_status: InterferenceHitStatus = "ACTIVE_INTERFERENCE"
    mechanism: Literal[
        "optical_autofluorescence",
        "colloidal_aggregation_no_detergent",
        "colloidal_aggregation_with_detergent",
        "firefly_luciferase",
        "redox_h2o2_cycling",
        "functional_nadh_dehydrogenase",
        "alphascreen_truhits_singlet_oxygen_or_color_quench",
        "alphascreen_biotin_mimetic",
        "alphascreen_tag_capture_gst_or_his",
    ]
    wavelength_nm: str | None = None
    detergent: str | None = None
    protocol_snippet: str | None = None
    concentration_um: float | None = None
    outcome: str
    ac50_um: float | None = None
    matched_cid: int
    relationship: RelationshipTier
    comment: str | None = None
    url: str


class InterferenceProfile(BaseModel):
    identity_inchikey: str
    display_name: str
    hits: list[InterferenceHit] = Field(default_factory=list)
    active_interference_hits: list[InterferenceHit] = Field(default_factory=list)
    inconclusive_interference_hits: list[InterferenceHit] = Field(default_factory=list)
    tested_clean_inactive: list[InterferenceHit] = Field(default_factory=list)
    direct_counter_screen_hits: int = 0
    suspected_functional_cross_hits: int = 0
    tested_clean_count: int = 0
    detergent_shift_aggregator_detected: bool = False
    summary_notes: list[str] = Field(default_factory=list)
    coverage: CoverageManifest


class ReadoutInterferenceAdvisory(BaseModel):
    """Contextual readout-aware advisory (never auto-deletes hits)."""

    status: AlphaScreenAdvisoryStatus = "NONE"
    primary_readout_technologies: list[AssayReadoutTechnology] = Field(default_factory=list)
    alphascreen_only_positive_evidence: bool = False
    flagged_counter_screen_aids: list[int] = Field(default_factory=list)
    inconclusive_counter_screen_aids: list[int] = Field(default_factory=list)
    tested_clean_alphascreen_aids: list[int] = Field(default_factory=list)
    alphascreen_counter_screens_tested: int = 0
    alphascreen_counter_screens_total: int = 8
    message: str = ""


IntegrityStatus = Literal[
    "CLEAN_NO_FLAGS",
    "RETRACTED",
    "EXPRESSION_OF_CONCERN",
    "CORRECTED",
    "PUBPEER_FLAGGED",
    "MISIDENTIFIED_CELL_LINE",
    "FORENSIC_ANOMALY_NEEDS_REVIEW",
    "INCOMPLETE_COVERAGE",
]


class CellLineFlag(BaseModel):
    """Problematic/misidentified cell-line match requiring lineage verification."""

    assay_id: str | None = None
    observed_cell_name: str
    iclac_id: str | None = None
    cellosaurus_id: str | None = None
    canonical_name: str
    matched_alias: str
    problem_category: str | None = None
    contamination_note: str
    iclac_register_version: str
    confidence: Literal["EXACT_FIELD_MATCH", "TEXT_MENTION_NEEDS_CONFIRMATION"]


class ForensicAnomalyFlag(BaseModel):
    """Automated statistical or figure-duplication signal requiring primary-data review."""

    tool: Literal["rngdetect", "figure_screen"]
    tool_version: str | None = None
    location: str
    signal_summary: str
    raw_score: float | None = None
    caveat: str = (
        "Automated statistical/image anomaly only — not a finding of misconduct. "
        "Verify against primary source data, captions, and legitimate control reuse."
    )


class PaperIntegrityRecord(BaseModel):
    """Bibliographic status, community commentary, and forensic signals for one source paper."""

    doi: str | None = None
    pmid: str | None = None
    chembl_document_id: str | None = None
    title: str | None = None
    journal: str | None = None
    year: int | None = None
    referenced_by_assay_ids: list[str] = Field(default_factory=list)
    referenced_by_pdb_ids: list[str] = Field(default_factory=list)
    status: IntegrityStatus
    flags: list[IntegrityStatus] = Field(default_factory=list)
    is_retracted: bool = False
    has_expression_of_concern: bool = False
    is_corrected: bool = False
    retraction_date: str | None = None
    retraction_reasons: list[str] = Field(default_factory=list)
    retraction_source: str | None = None
    pubpeer_comment_count: int | None = None
    pubpeer_url: str | None = None
    forensic_anomalies: list[ForensicAnomalyFlag] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LiteratureIntegrityReport(BaseModel):
    """Aggregated upstream literature and cell-line provenance integrity report."""

    uniprot_id: str | None = None
    total_unique_papers: int = 0
    retracted_count: int = 0
    expression_of_concern_count: int = 0
    pubpeer_flagged_count: int = 0
    misidentified_cell_line_count: int = 0
    forensic_anomaly_count: int = 0
    papers: list[PaperIntegrityRecord] = Field(default_factory=list)
    cell_line_flags: list[CellLineFlag] = Field(default_factory=list)
    deep_forensics_ran: bool = False
    disclaimer: str = (
        "Flags indicate bibliographic notices, community commentary, cell-line registry matches, "
        "or automated anomalies requiring human review of primary data; they are never verdicts of "
        "fraud."
    )
    coverage: CoverageManifest


class ProvenanceAuditResult(BaseModel):
    uniprot_id: str
    target_name: str | None = None
    identity: ChemicalIdentity
    verdict: ProvenanceVerdict
    verdict_rationale: str
    functional_activity_confirmed: bool = False
    biophysical_binding_confirmed: bool = False
    structural_direct_contact_confirmed: bool = False
    evidence_records: list[AssayEvidenceItem] = Field(default_factory=list)
    stereoisomer_or_racemate_records: list[AssayEvidenceItem] = Field(default_factory=list)
    pdb_cocrystals: list[PdbCoCrystalHit] = Field(default_factory=list)
    stereoisomer_or_racemate_pdb_cocrystals: list[PdbCoCrystalHit] = Field(default_factory=list)
    tested_analogs: list[TestedAnalogHit] = Field(default_factory=list)
    target_annotation_conflicts: list[TargetAnnotationConflict] = Field(default_factory=list)
    interference: InterferenceProfile | None = None
    readout_interference_advisory: ReadoutInterferenceAdvisory | None = None
    reactivity: ReactivityProfile | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    coverage: CoverageManifest
    # Literature & cell-line provenance integrity (optional)
    literature_audit: LiteratureIntegrityReport | None = None
    # Patent prior-art signal (optional)
    patent_prior_art: PatentPriorArtReport | None = None
    # Medicinal-chemistry liabilities, cross-target selectivity, and buyability enrichments
    medchem_profile: MedChemProfile | None = None
    selectivity_profile: SelectivityProfile | None = None
    buyability: BuyabilityReport | None = None


class TriageItemResult(BaseModel):
    """Compact per-compound audit summary emitted by `triage_compound_batch` / `litmus triage`."""

    row_index: int
    input_query: str
    supplied_name: str | None = None
    extra_fields: dict[str, str] = Field(default_factory=dict)
    display_name: str | None = None
    parent_inchikey: str | None = None
    synonym_warnings: list[SynonymMismatchWarning] = Field(default_factory=list)
    structure_warnings: list[str] = Field(default_factory=list)
    hygiene_passed: bool | None = False
    hygiene_reasons: list[str] = Field(default_factory=list)
    verdict: str
    functional_activity_confirmed: bool = False
    biophysical_binding_confirmed: bool = False
    structural_direct_contact_confirmed: bool = False
    active_records: int = 0
    inactive_records: int = 0
    inconclusive_records: int = 0
    direct_counter_screen_hits: int = 0
    suspected_functional_cross_hits: int = 0
    alphascreen_risk: AlphaScreenAdvisoryStatus = "NONE"
    reactivity_tier: ReactivityTier = "NOT_EVALUATED"
    warheads: list[str] = Field(default_factory=list)
    cns_mpo: float | None = None
    bbb_tier: Literal["FAVORABLE", "MODERATE", "LIABILITY"] | None = None
    coverage_complete: bool = False
    direct_evidence_complete: bool = False
    verdict_rationale: str = ""
    error: str | None = None
    audit: ProvenanceAuditResult | None = None
    # Literature & cell-line provenance integrity (optional)
    flagged_source_papers: int | None = None
    # Patent prior-art summary fields (optional)
    patent_hits_count: int | None = None
    patent_status: str | None = None
    # Medicinal-chemistry complexity, buyability, and selectivity summary fields
    sa_score: float | None = None
    buyability_class: str | None = None
    off_target_actives: int | None = None


class BatchTriageResult(BaseModel):
    """Batch hit-list triage report with target-level prefetching and summary rollup counts."""

    uniprot_id: str
    target_name: str | None = None
    total: int
    rollup: dict[str, int] = Field(default_factory=dict)
    items: list[TriageItemResult] = Field(default_factory=list)


def _ensure_provenance_audit_rebuilt() -> None:
    if (
        ProvenanceAuditResult.__pydantic_complete__
        and TriageItemResult.__pydantic_complete__
        and BatchTriageResult.__pydantic_complete__
    ):
        return
    pat_mod = sys.modules.get("litmus_bio.audit.patents")
    if pat_mod is not None and not hasattr(pat_mod, "PatentPriorArtReport"):
        return
    sel_mod = sys.modules.get("litmus_bio.audit.selectivity")
    if sel_mod is not None and not hasattr(sel_mod, "SelectivityProfile"):
        return
    cat_mod = sys.modules.get("litmus_bio.chem.catalog")
    if cat_mod is not None and not hasattr(cat_mod, "BuyabilityReport"):
        return
    med_mod = sys.modules.get("litmus_bio.chem.medchem")
    if med_mod is not None and not hasattr(med_mod, "MedChemProfile"):
        return
    from litmus_bio.audit.patents import PatentPriorArtReport
    from litmus_bio.audit.selectivity import SelectivityProfile
    from litmus_bio.chem.catalog import BuyabilityReport
    from litmus_bio.chem.medchem import MedChemProfile

    PatentPriorArtReport.model_rebuild(_types_namespace={"CoverageManifest": CoverageManifest})
    ns = {
        "CoverageManifest": CoverageManifest,
        "PatentPriorArtReport": PatentPriorArtReport,
        "MedChemProfile": MedChemProfile,
        "SelectivityProfile": SelectivityProfile,
        "BuyabilityReport": BuyabilityReport,
        "ProvenanceAuditResult": ProvenanceAuditResult,
        "TriageItemResult": TriageItemResult,
    }
    ProvenanceAuditResult.model_rebuild(_types_namespace=ns)
    TriageItemResult.model_rebuild(_types_namespace=ns)
    BatchTriageResult.model_rebuild(_types_namespace=ns)


_ensure_provenance_audit_rebuilt()
