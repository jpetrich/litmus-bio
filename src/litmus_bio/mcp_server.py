"""Stdio Model Context Protocol (MCP) server for litmus-bio (`litmus-mcp`).

Exposes six read-only scientific verification tools:
  - audit_compound_target
  - triage_compound_batch
  - profile_assay_interference
  - profile_chemical_reactivity
  - find_tested_analogs
  - get_target_benchmark
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from litmus_bio.audit.interference import profile_assay_interference as _profile_interference
from litmus_bio.audit.provenance import (
    audit_compound_target as _audit_compound_target,
)
from litmus_bio.audit.provenance import (
    find_tested_analogs as _find_tested_analogs,
)
from litmus_bio.audit.provenance import (
    triage_compound_batch as _triage_compound_batch,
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


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
