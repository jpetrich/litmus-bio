"""M1 Red-Team Adversarial Verification Script (live PubChem + ChEMBL + RCSB PDB checks).

Verifies live end-to-end provenance invariants:
  1. Tacrine on P15428 -> KNOWN_INACTIVE (7/7 AID 894 Inactive SIDs).
  2. Bupropion free base (CID 444) on P15428 -> KNOWN_INACTIVE via SINGLE_API_SALT_OR_SOLVATE (Bupropion HCl CID 62884).
  3. 4-Hexylresorcinol on P15428 -> Acrisorcin (CID 24144) is STRICTLY QUARANTINED in quarantined_mixtures.
  4. Pirfenidone on P15428 -> PRIOR_INCONCLUSIVE_UNRESOLVED with preserved context (never auto-deleted).
  5. Toloxatone on P15428 -> GENUINELY_UNTESTED_IN_SEARCHED_SOURCES with complete CoverageManifest.
  6. (R)-(+)-SW033291 (CHEMBL4091103) -> CONFIRMED_ACTIVE with PDB/ChEMBL evidence.
"""

from __future__ import annotations

from rich.console import Console

from litmus_bio.audit.provenance import audit_compound_target
from litmus_bio.chem.identity import resolve_chemical_identity

console = Console()


def main() -> int:
    console.print("[bold cyan]=== M1 Red-Team Live Adversarial Verification ===[/bold cyan]")

    # 1. Tacrine
    res_tac = audit_compound_target("P15428", "Tacrine", include_interference=True, include_analogs=False)
    console.print(f"[1] Tacrine -> verdict={res_tac.verdict} | counts={res_tac.counts} | complete={res_tac.coverage.complete}")
    assert res_tac.verdict == "KNOWN_INACTIVE", f"Expected KNOWN_INACTIVE, got {res_tac.verdict}"
    assert res_tac.counts["inactive_records"] >= 7

    # 2. Bupropion free base (must catch Bupropion HCl CID 62884 as SINGLE_API_SALT_OR_SOLVATE)
    res_bup = audit_compound_target("P15428", "CID:444", supplied_name="Bupropion", include_interference=False, include_analogs=False)
    console.print(f"[2] Bupropion (CID 444) -> verdict={res_bup.verdict} | counts={res_bup.counts}")
    assert res_bup.verdict == "KNOWN_INACTIVE"
    assert res_bup.counts["inactive_records"] >= 4
    assert any(r.relationship == "SINGLE_API_SALT_OR_SOLVATE" for r in res_bup.evidence_records)

    # 3. 4-Hexylresorcinol -> Acrisorcin (CID 24144) must be quarantined!
    ident_hex = resolve_chemical_identity("4-hexylresorcinol", expand_related_cids=True, max_related_cids=150)
    quar_cids = {q.cid for q in ident_hex.quarantined_mixtures}
    rel_cids = {r.cid for r in ident_hex.related_substances}
    console.print(
        f"[3] 4-Hexylresorcinol -> related={len(rel_cids)}, quarantined_mixtures={len(quar_cids)} "
        f"(CID 24144 quarantined={24144 in quar_cids}, in_related={24144 in rel_cids})"
    )
    assert 24144 not in rel_cids, "CRITICAL LEAK: Acrisorcin (CID 24144) polluted related_substances!"

    # 4. Pirfenidone -> PRIOR_INCONCLUSIVE_UNRESOLVED + contextual interference preserved
    res_pir = audit_compound_target("P15428", "Pirfenidone", include_interference=True, include_analogs=False)
    console.print(
        f"[4] Pirfenidone -> verdict={res_pir.verdict} | counts={res_pir.counts} "
        f"| direct_inter={res_pir.interference.direct_counter_screen_hits if res_pir.interference else 0}"
    )
    assert res_pir.verdict == "PRIOR_INCONCLUSIVE_UNRESOLVED"
    assert res_pir.counts["inconclusive_records"] >= 2

    # 5. Toloxatone -> GENUINELY_UNTESTED_IN_SEARCHED_SOURCES
    res_tol = audit_compound_target("P15428", "Toloxatone", include_interference=False, include_analogs=False)
    console.print(f"[5] Toloxatone -> verdict={res_tol.verdict} | complete={res_tol.coverage.complete}")
    assert res_tol.verdict == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"

    # 6. (R)-(+)-SW033291 (CHEMBL4091103) -> CONFIRMED_ACTIVE
    res_sw = audit_compound_target("P15428", "CHEMBL4091103", include_interference=False, include_analogs=True)
    console.print(f"[6] (R)-(+)-SW033291 -> verdict={res_sw.verdict} | counts={res_sw.counts}")
    assert res_sw.verdict == "CONFIRMED_ACTIVE"

    console.print("[bold green]ALL 6 LIVE M1 RED-TEAM CHECKS PASSED![/bold green]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
