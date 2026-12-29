"""Stdio Model Context Protocol (MCP) server for litmus-bio (`litmus-mcp`).

Exposes eleven read-only scientific verification tools:
  - audit_compound_target
  - triage_compound_batch
  - profile_assay_interference
  - profile_chemical_reactivity
  - find_tested_analogs
  - get_target_benchmark
  - audit_target_literature
  - check_patent_prior_art
  - check_pose_plausibility
  - check_training_leakage
  - profile_medchem_and_buyability
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from litmus_bio.audit.interference import profile_assay_interference as _profile_interference
from litmus_bio.audit.patents import check_patent_prior_art as _check_patent_prior_art
from litmus_bio.audit.provenance import (
    audit_compound_target as _audit_compound_target,
)
from litmus_bio.audit.provenance import (
    find_tested_analogs as _find_tested_analogs,
)
from litmus_bio.audit.provenance import (
    triage_compound_batch as _triage_compound_batch,
)
from litmus_bio.benchmark.leakage import (
    audit_training_leakage as _audit_training_leakage,
)
from litmus_bio.chem.catalog import (
    profile_medchem_and_buyability as _profile_medchem_and_buyability,
)
from litmus_bio.chem.pose_checks import (
    check_pose_plausibility as _check_pose_plausibility,
)
from litmus_bio.chem.reactivity import (
    profile_chemical_reactivity as _profile_chemical_reactivity,
)
from litmus_bio.cli import load_target_benchmark_json

mcp = MCPServer("litmus-bio")


@mcp.tool()
def audit_compound_target(
    uniprot_id: str,
    compound: str,
    include_interference: bool = True,
    include_analogs: bool = True,
    include_bindingdb: bool = True,
) -> dict[str, Any]:
    """Audit raw PubChem BioAssay (incl. Inactive/Inconclusive), ChEMBL, BindingDB/US Patents, and PDB provenance.

    Includes AlphaScreen readout advisories, contextual covalent warhead/reactivity profiling,
    strict relationship tiers, multi-API mixture quarantine, and an explicit fail-closed CoverageManifest.
    """
    res = _audit_compound_target(
        uniprot_id,
        compound,
        include_interference=include_interference,
        include_analogs=include_analogs,
        include_bindingdb=include_bindingdb,
    )
    return res.model_dump()


@mcp.tool()
def triage_compound_batch(
    uniprot_id: str,
    compounds: list[str | dict[str, Any]],
    include_interference: bool = True,
    include_analogs: bool = False,
    include_bindingdb: bool = True,
) -> dict[str, Any]:
    """Privacy-preserving batch triage of compounds against a human UniProt target.

    Prefetches target metadata, PubChem BioAssay tables, BindingDB target records, annotation conflicts,
    and PDB co-crystals ONCE per batch. For dictionary rows, `id` stays strictly local and never leaves
    the machine; explicit `name` / `supplied_name` opts into external synonym checks.
    """
    res = _triage_compound_batch(
        uniprot_id,
        compounds,
        include_interference=include_interference,
        include_analogs=include_analogs,
        include_bindingdb=include_bindingdb,
        include_full_audit=False,
    )
    return res.model_dump()


@mcp.tool()
def profile_assay_interference(compound: str) -> dict[str, Any]:
    """Profile a compound across verified NIH/NCGC optical, aggregation, luciferase, redox, and AlphaScreen/TruHits counter-screens.

    Distinguishes DIRECT_COUNTER_SCREEN plates from SUSPECTED_FUNCTIONAL_CROSS_HIT enzymatic assays without auto-deleting hits.
    """
    prof = _profile_interference(compound)
    return prof.model_dump()


@mcp.tool()
def profile_chemical_reactivity(smiles: str) -> dict[str, Any]:
    """Profile a SMILES string for targeted covalent warheads and indiscriminate electrophiles (100% local RDKit).

    Separates TARGETED_COVALENT_WARHEAD (emitting non-covalent modeling caveats),
    INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE, NO_ALERT_MATCHED, and NOT_EVALUATED without auto-deleting hits.
    """
    prof = _profile_chemical_reactivity(smiles)
    return prof.model_dump()


@mcp.tool()
def find_tested_analogs(
    uniprot_id: str,
    compound: str,
    min_tanimoto: float = 0.70,
) -> dict[str, Any]:
    """Find closely related tested analogs (Morgan r=2 Tanimoto >= min_tanimoto) across ChEMBL and RCSB PDB."""
    hits, cov = _find_tested_analogs(uniprot_id, compound, min_tanimoto=min_tanimoto)
    return {
        "uniprot_id": uniprot_id.upper(),
        "min_tanimoto": min_tanimoto,
        "analogs": [h.model_dump() for h in hits],
        "coverage": cov.model_dump(),
    }


@mcp.tool()
def get_target_benchmark(uniprot_id: str) -> dict[str, Any]:
    """Retrieve the 3-regime model-discrimination benchmark (with 95% CIs and ECFP4/PDB baselines) for a UniProt target."""
    return load_target_benchmark_json(uniprot_id)


@mcp.tool()
def audit_target_literature(
    uniprot_id: str | None = None,
    dois: list[str] | None = None,
    pmids: list[str] | None = None,
    deep_forensics: bool = False,
) -> dict[str, Any]:
    """Audit backing literature notices (Crossref/Retraction Watch), PubPeer commentary, and problematic cell lines.

    Accepts a human UniProt accession and/or explicit DOIs/PMIDs. Reports bibliographic record status,
    cell-line registry matches, and fail-closed CoverageManifest without transmitting chemical structures.
    """
    from litmus_bio.audit.literature import audit_literature as _audit_literature

    clean_uid = uniprot_id.strip() if isinstance(uniprot_id, str) and uniprot_id.strip() else None
    clean_dois = [d for d in (dois or []) if isinstance(d, str) and d.strip()]
    clean_pmids = [str(p).strip() for p in (pmids or []) if p is not None and str(p).strip()]
    if clean_uid is None and not clean_dois and not clean_pmids:
        raise ValueError("Provide at least one of `uniprot_id`, `dois`, or `pmids`.")

    report = _audit_literature(
        uniprot_id=clean_uid,
        dois=clean_dois,
        pmids=clean_pmids,
        deep_forensics=deep_forensics,
    )
    return report.model_dump()


@mcp.tool()
def check_patent_prior_art(
    compound: str,
    include_analogs: bool = True,
    min_tanimoto: float = 0.85,
) -> dict[str, Any]:
    """Check full-corpus patent prior art via SureChEMBL and PubChem Patent XRefs (informational non-FTO signal).

    Note: SureChEMBL queries transmit the full SMILES (including submitted salt/counterion structures
    when applicable) and PubChem Patent XRef queries transmit the InChIKey. Separates exact-structure
    claims/examples, section mentions, bare cross-references, salt/stereoisomer matches, and local
    RDKit Morgan r=2 Tanimoto analogs (>= min_tanimoto); classifies IPC/CPC pharmaceutical relevance
    (leaving unannotated records as ``None``), separates priority dates from publication dates,
    quarantines multi-API mixtures, and returns a fail-closed CoverageManifest.
    """
    report = _check_patent_prior_art(
        compound,
        include_analogs=include_analogs,
        min_tanimoto=min_tanimoto,
    )
    return report.model_dump()


@mcp.tool()
def check_pose_plausibility(
    pose_path: str,
    template_smiles: str,
    receptor_path: str | None = None,
    ligand_chain_id: str | None = None,
    b_factor_is_plddt: bool = False,
) -> dict[str, Any]:
    """Run 10-check 3D physical and stereochemical pose plausibility on a `.cif`/`.pdb` complex or paired `.sdf` + receptor.

    Set ``b_factor_is_plddt=True`` only for predicted structures lacking confidence metadata tags;
    experimental structures with X-ray/cryo-EM metadata never report crystallographic B factors as pLDDT.
    """
    res = _check_pose_plausibility(
        pose_path,
        template_smiles,
        receptor_path=receptor_path,
        ligand_chain_id=ligand_chain_id,
        b_factor_is_plddt=b_factor_is_plddt,
    )
    return res.model_dump()


@mcp.tool()
def check_training_leakage(
    uniprot_id: str,
    smiles_list: list[str],
    cutoff_date: str = "2023-06-01",
    include_homologs: bool = True,
    min_seq_identity: float = 0.70,
) -> dict[str, Any]:
    """Audit SMILES structures for pre-cutoff same-target and sequence-homolog RCSB PDB training leakage."""
    res = _audit_training_leakage(
        uniprot_id,
        smiles_list,
        cutoff_date=cutoff_date,
        include_homologs=include_homologs,
        min_seq_identity=min_seq_identity,
    )
    return res.model_dump()


@mcp.tool()
def profile_medchem_and_buyability(
    compound: str,
    uniprot_id: str | None = None,
    anti_targets: list[str] | None = None,
    include_buyability: bool = True,
    include_selectivity: bool = False,
) -> dict[str, Any]:
    """Profile medicinal-chemistry properties (CNS-MPO, reactivity, SA Score, heuristic alerts), commercial buyability, and optional ChEMBL selectivity."""
    return _profile_medchem_and_buyability(
        compound,
        uniprot_id=uniprot_id,
        anti_targets=anti_targets,
        include_buyability=include_buyability,
        include_selectivity=include_selectivity,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
