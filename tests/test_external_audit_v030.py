"""Adversarial regression suite codifying EVERY release blocker from Litmus-v0.3.0-audit.md.

Covers:
1. Chain-specific heavy-atom PDB contact verification (9UUQ CUL4A/DDB1 remote vs CRBN direct, fail-closed).
2. Primary-only qHTS active -> PRIMARY_SCREEN_ACTIVE_UNCONFIRMED (never CONFIRMED_ACTIVE).
3. Exact-stereo vs STEREOISOMER_OR_RACEMATE separation (APEX1 S- vs R-enantiomer, authoritative name on mismatch).
4. All 5 fail-closed outage & pagination reconciliation probes (AID 893 503/GraphQL errors, 1IVO_Z chain miss,
   ChEMBL empty intermediate page, RCSB max_entries=0 & premature page end, discovery timeout & partial summary).
5. Non-human assay organism block (Plasmodium LDH), word-boundary FITC vs ITC, measurement-level ChEMBL/PubChem
   mirror dedup + cellular vs biochemical separation (CHEMBL1090715 x PIN1), RXRa agonist preservation.
6. Zero `/Users/` paths, read-only cache safety, clean `available_targets` filtering, and central
   `BenchmarkHoldError` preflight intercept blocking ON_HOLD & shortcut designs before Boltz-2.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from litmus_bio.audit import pdb_contacts
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    CoverageManifest,
    PdbCoCrystalHit,
)
from litmus_bio.benchmark.runner import (
    BenchmarkHoldError,
    enforce_preflight_guard,
    fold_or_reuse_complex,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene
from litmus_bio.chem.identity import ChemicalIdentity, resolve_chemical_identity
from litmus_bio.cli import load_target_benchmark_json
from litmus_bio.config import HttpResult, default_cache_dir

# Minimal valid two-chain mmCIF: Chain A (UNP Q13619) at x=50, Chain C (UNP Q96SW2) at x=0, Ligand EF2 at x=3.0
_SYNTHETIC_COMPLEX_CIF = """data_9SYN
_entry.id 9SYN
loop_
_entity.id
_entity.type
1 polymer
2 polymer
3 non-polymer
loop_
_struct_ref.id
_struct_ref.entity_id
_struct_ref.db_name
_struct_ref.pdbx_db_accession
1 1 UNP Q13619
2 2 UNP Q96SW2
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
C 2
D 3
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 1 ? 50.000 0.000 0.000 1.00 20.00 1 ALA A CA 1
ATOM 2 C CA . ALA C 2 1 ? 0.000 0.000 0.000 1.00 20.00 1 ALA C CA 1
HETATM 3 C C1 . EF2 D 3 . ? 3.077 0.000 0.000 1.00 20.00 101 EF2 D C1 1
"""


# =============================================================================
# 1. Chain-Specific Heavy-Atom PDB Contact Verification (9UUQ CUL4A vs CRBN)
# =============================================================================
def test_v030_01_pdb_chain_contact_remote_vs_direct_and_fail_closed(tmp_path: Path) -> None:
    # Direct contact on CRBN (Q96SW2, 3.077 A) vs remote co-occurrence on CUL4A (Q13619, 46.923 A)
    cls_crbn, d_crbn, chains_crbn, elig_crbn, inelig_crbn, err_crbn = (
        pdb_contacts.compute_pdb_contact_from_cif_bytes(
            _SYNTHETIC_COMPLEX_CIF.encode("utf-8"),
            pdb_id="9SYN",
            ligand_comp_id="EF2",
            requested_uniprot="Q96SW2",
        )
    )
    assert err_crbn is None
    assert cls_crbn == "DIRECT_CHAIN_CONTACT"
    assert d_crbn == pytest.approx(3.077, abs=0.01)
    assert chains_crbn == ["C"]
    assert elig_crbn is True
    assert inelig_crbn is None

    cls_cul, d_cul, chains_cul, elig_cul, inelig_cul, err_cul = (
        pdb_contacts.compute_pdb_contact_from_cif_bytes(
            _SYNTHETIC_COMPLEX_CIF.encode("utf-8"),
            pdb_id="9SYN",
            ligand_comp_id="EF2",
            requested_uniprot="Q13619",
        )
    )
    assert err_cul is None
    assert cls_cul == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN"
    assert d_cul is not None and d_cul > 40.0
    assert chains_cul == []
    assert elig_cul is False
    assert inelig_cul == "remote_chain_complex_cooccurrence"

    # Remote-chain PDB co-occurrence must NEVER confirm target activity!
    remote_hit = PdbCoCrystalHit(
        pdb_id="9UUQ",
        ligand_comp_id="EF2",
        relationship="EXACT_STEREO",
        tanimoto=1.0,
        contact_classification="COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN",
        min_heavy_atom_dist_angstrom=47.185,
        contacting_chains=[],
        eligible_for_target_activity=False,
        ineligibility_reason="remote_chain_complex_cooccurrence",
        url="https://www.rcsb.org/structure/9UUQ",
    )
    verdict_remote, _ = prov._classify_provenance_verdict([], [remote_hit], CoverageManifest(complete=True))
    assert verdict_remote == "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"

    # Unresolved chain contact (HTTP 503 on .cif.gz) must fail closed and NEVER cache
    cache = LitmusCache(tmp_path / "pdb_503.db")

    def _fail_503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with (
        httpx.Client(transport=httpx.MockTransport(_fail_503)) as client,
        patch("litmus_bio.audit.pdb_contacts.time.sleep", return_value=None),
    ):
        cls_err, d_err, _, elig_err, _, fq = pdb_contacts.verify_pdb_chain_contact(
            "9UUQ", "EF2", "Q13619", client=client, cache=cache, coord_cache_dir=tmp_path / "coords"
        )
    assert cls_err == "UNRESOLVED_CHAIN_CONTACT"
    assert d_err is None and elig_err is False
    assert fq is not None and "503" in fq.error
    assert cache.get_json("pdb_chain_contact_v3", "9UUQ:EF2:Q13619") is None


# =============================================================================
# 2. Primary-Only qHTS Active -> PRIMARY_SCREEN_ACTIVE_UNCONFIRMED
# =============================================================================
def test_v030_02_primary_only_qhts_is_unconfirmed() -> None:
    ev = [
        AssayEvidenceItem(
            source="pubchem_bioassay",
            assay_id="AID:894",
            assay_role="primary_qhts",
            relationship="EXACT_STEREO",
            outcome="Active",
            ac50_um=2.1,
            url="https://pubchem.ncbi.nlm.nih.gov/bioassay/894",
        )
    ]
    verdict, _ = prov._classify_provenance_verdict(ev, [], CoverageManifest(complete=True))
    assert verdict == "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED"


# =============================================================================
# 3. Exact-Stereo vs Opposite-Enantiomer Separation + Authoritative Name
# =============================================================================
def test_v030_03_opposite_enantiomer_cannot_inherit_id_or_vote(tmp_path: Path) -> None:
    # (S)-enantiomer queried while ChEMBL only has (R)-enantiomer
    s_smi = "C[C@H](O)c1ccccc1"
    r_smi = "C[C@@H](O)c1ccccc1"
    cache = LitmusCache(tmp_path / "stereo.db")

    def _fake_get(_client: Any, url: str, params: dict[str, Any] | None = None, **_kw: Any) -> HttpResult:
        if "/compound/inchikey/" in url and "/cids/JSON" in url:
            return HttpResult(ok=False, status_code=404, data=None, error="HTTP 404", url=url)
        if "/molecule.json" in url:
            return HttpResult(
                ok=True,
                status_code=200,
                data={
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL999001",
                            "pref_name": "R-ENANTIOMER-DRUG",
                            "molecule_structures": {
                                "canonical_smiles": r_smi,
                                "standard_inchi_key": "WAPNOHKVXSQRX-MRXNPFEDSA-N",
                            },
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
                error=None,
                url=url,
            )
        return HttpResult(ok=False, status_code=404, data=None, error="404", url=url)

    with patch("litmus_bio.chem.identity.http_get_json_resilient", side_effect=_fake_get):
        ident = resolve_chemical_identity(s_smi, expand_related_cids=False, cache=cache)

    assert ident.parsed_query_type == "smiles"
    # Primary chembl_id MUST stay None (never inherited from opposite enantiomer!)
    assert ident.chembl_id is None
    assert ident.authoritative_name is None
    assert "CHEMBL999001" in ident.related_chembl_ids

    # Opposite-enantiomer active record -> UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER (NOT CONFIRMED_ACTIVE!)
    stereo_rec = AssayEvidenceItem(
        source="chembl",
        assay_id="CHEMBL12345",
        assay_role="literature",
        relationship="STEREOISOMER_OR_RACEMATE",
        outcome="Active",
        ac50_um=2.0,
        url="https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL12345/",
    )
    verdict, _ = prov._classify_provenance_verdict(
        [], [], CoverageManifest(complete=True), stereoisomer_records=[stereo_rec]
    )
    assert verdict == "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER"


def test_v030_03b_mismatched_supplied_name_uses_authoritative_name(tmp_path: Path) -> None:
    aspirin_smi = "CC(=O)Oc1ccccc1C(=O)O"
    cache = LitmusCache(tmp_path / "aspirin.db")

    def _fake_get(_client: Any, url: str, params: dict[str, Any] | None = None, **_kw: Any) -> HttpResult:
        if "/compound/inchikey/" in url and "/cids/JSON" in url:
            return HttpResult(ok=True, status_code=200, data={"IdentifierList": {"CID": [2244]}}, error=None, url=url)
        if "/molecule.json" in url:
            return HttpResult(
                ok=True,
                status_code=200,
                data={
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL25",
                            "pref_name": "ASPIRIN",
                            "molecule_structures": {
                                "canonical_smiles": aspirin_smi,
                                "standard_inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                            },
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
                error=None,
                url=url,
            )
        if "/compound/name/atorvastatin/" in url:
            return HttpResult(
                ok=True,
                status_code=200,
                data={"PropertyTable": {"Properties": [{"CID": 60823, "InChIKey": "XUKUURHRXDUEBC-KAYWLYCHSA-N"}]}},
                error=None,
                url=url,
            )
        return HttpResult(ok=False, status_code=404, data=None, error="404", url=url)

    with patch("litmus_bio.chem.identity.http_get_json_resilient", side_effect=_fake_get):
        ident = resolve_chemical_identity(
            aspirin_smi, supplied_name="atorvastatin", expand_related_cids=False, cache=cache
        )
    assert any(w.code == "NAME_VS_SMILES_DISAGREEMENT" for w in ident.synonym_warnings)
    assert ident.display_name == "ASPIRIN"
    assert ident.authoritative_name == "ASPIRIN"
    assert ident.parsed_query_type == "smiles"


# =============================================================================
# 4. All 5 Fail-Closed Outage & Pagination Reconciliation Probes
# =============================================================================
def test_v030_04_aid893_outage_fails_closed_twice_and_recovers(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "outage893.db")
    descr_893 = {
        "aid": {"id": 893},
        "name": "qHTS Assay for Inhibitors of 17-beta-Hydroxysteroid Dehydrogenase Type 4 (HSD17B4)",
        "target": [{"name": "Chain B, Human Hadh2", "mol_id": {"protein_accession": "2O23_B"}}],
    }
    cache.set_json("pubchem_aid_descr_v2", "aid_descr_v2:893", descr_893)
    cache.set_json("uniprot_xrefs_v2", "P51659", {"uniprot_id": "P51659", "gene_names": ["HSD17B4"], "refseq_proteins": [], "pdb_ids": []})

    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ident = ChemicalIdentity(
        query=smi, query_type="smiles", parsed_query_type="smiles", display_name="probe",
        raw_smiles=smi, parent_canonical_smiles=smi, parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity="ISWRGOKTTBVCFA", inchikey_stereo_layer="UHFFFAOYSA",
        pubchem_cid=40632, hygiene=evaluate_chemical_hygiene(smi),
    )

    # Probe 1a: RCSB GraphQL HTTP 503 -> must fail closed TWICE (never CONFIRMED_ACTIVE, never cached!)
    for _ in range(2):
        with (
            patch.object(prov, "http_post_json_resilient", return_value=HttpResult(ok=False, status_code=503, data=None, error="HTTP 503", url="gql")),
            patch.object(prov, "_resolve_target_metadata", return_value=("HSD17B4", "HSD17B4", [], [], 0, [], [])),
            patch.object(prov, "load_pubchem_aid_by_cid", return_value=({40632: [{"sid": "1", "outcome": "Active", "ac50_um": 1.0}]}, None)),
            patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
            patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
        ):
            res = prov.audit_compound_target(
                "P51659", ident, include_interference=False, include_analogs=False, client=object(), cache=cache  # type: ignore[arg-type]
            )
        assert res.verdict == "INCOMPLETE_COVERAGE"
        assert res.coverage.complete is False
        assert res.evidence_records[0].eligible_for_target_activity is False
        assert res.evidence_records[0].ineligibility_reason == "UNVERIFIED_DUE_TO_UPSTREAM_FAILURE"

    # Probe 1b: GraphQL HTTP-200 {"errors": [...]} -> ALSO fails closed!
    with (
        patch.object(prov, "http_post_json_resilient", return_value=HttpResult(ok=True, status_code=200, data={"errors": [{"message": "internal"}]}, error=None, url="gql")),
        patch.object(prov, "_resolve_target_metadata", return_value=("HSD17B4", "HSD17B4", [], [], 0, [], [])),
        patch.object(prov, "load_pubchem_aid_by_cid", return_value=({40632: [{"sid": "1", "outcome": "Active", "ac50_um": 1.0}]}, None)),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res_gql_err = prov.audit_compound_target(
            "P51659", ident, include_interference=False, include_analogs=False, client=object(), cache=cache  # type: ignore[arg-type]
        )
    assert res_gql_err.verdict == "INCOMPLETE_COVERAGE"
    assert res_gql_err.coverage.complete is False

    # Probe 1c: Recovery once GraphQL returns real 2O23_B -> Q99714 mapping -> AMBIGUOUS_TARGET_ATTRIBUTION
    ok_2o23 = {
        "data": {
            "entry": {
                "polymer_entities": [
                    {
                        "rcsb_polymer_entity_container_identifiers": {
                            "auth_asym_ids": ["A", "B", "C", "D"],
                            "reference_sequence_identifiers": [{"database_name": "UniProt", "database_accession": "Q99714"}],
                        }
                    }
                ]
            }
        }
    }
    cache.set_json("uniprot_xrefs_v2", "Q99714", {"uniprot_id": "Q99714", "gene_names": ["HSD17B10"], "refseq_proteins": [], "pdb_ids": ["2O23"]})
    with (
        patch.object(prov, "http_post_json_resilient", return_value=HttpResult(ok=True, status_code=200, data=ok_2o23, error=None, url="gql")),
        patch.object(prov, "_resolve_target_metadata", return_value=("HSD17B4", "HSD17B4", [], [], 0, [], [])),
        patch.object(prov, "load_pubchem_aid_by_cid", return_value=({40632: [{"sid": "1", "outcome": "Active", "ac50_um": 1.0}]}, None)),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res_rec = prov.audit_compound_target(
            "P51659", ident, include_interference=False, include_analogs=False, client=object(), cache=cache  # type: ignore[arg-type]
        )
    assert res_rec.verdict == "AMBIGUOUS_TARGET_ATTRIBUTION"
    assert res_rec.coverage.complete is True
    assert any(c.severity == "HIGH" for c in res_rec.target_annotation_conflicts)


def test_v030_05_nonexistent_chain_1ivo_z_and_pagination_reconciliation(tmp_path: Path) -> None:
    cache = LitmusCache(tmp_path / "probes.db")

    # Probe 2: 1IVO_Z must NOT fall back to chains A/B/C/D!
    gql_1ivo = {
        "data": {
            "entry": {
                "polymer_entities": [
                    {
                        "rcsb_polymer_entity_container_identifiers": {
                            "auth_asym_ids": ["A", "B"],
                            "reference_sequence_identifiers": [{"database_name": "UniProt", "database_accession": "P00533"}],
                        }
                    },
                    {
                        "rcsb_polymer_entity_container_identifiers": {
                            "auth_asym_ids": ["C", "D"],
                            "reference_sequence_identifiers": [{"database_name": "UniProt", "database_accession": "P01133"}],
                        }
                    },
                ]
            }
        }
    }
    with patch.object(prov, "http_post_json_resilient", return_value=HttpResult(ok=True, status_code=200, data=gql_1ivo, error=None, url="gql")):
        uids, _, err = prov._resolve_deposited_accession_to_uniprot("1IVO_Z", client=object(), cache=cache)  # type: ignore[arg-type]
    assert uids == []
    assert err is not None and "chain_not_found:1IVO_Z" in err.error

    # Probe 3: ChEMBL empty intermediate page when total_count=1 and next='page2' -> INCOMPLETE_COVERAGE!
    smi = "Cc1ccc(=O)n(-c2ccccc2)c1"
    ident = ChemicalIdentity(
        query=smi, query_type="smiles", parsed_query_type="smiles", display_name="probe",
        raw_smiles=smi, parent_canonical_smiles=smi, parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
        inchikey_connectivity="ISWRGOKTTBVCFA", inchikey_stereo_layer="UHFFFAOYSA",
        chembl_id="CHEMBL1256391", hygiene=evaluate_chemical_hygiene(smi),
    )
    trunc_page = HttpResult(
        ok=True, status_code=200, data={"activities": [], "page_meta": {"total_count": 1, "next": "page2"}}, error=None, url="chembl"
    )
    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("Target", "TGT", ["CHEMBL203"], [], 0, [], [])),
        patch.object(prov, "http_get_json_resilient", return_value=trunc_page),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch.object(prov, "fetch_bindingdb_ligands_for_uniprot", return_value=([], None)),
    ):
        res_trunc = prov.audit_compound_target(
            "P00533", ident, include_interference=False, include_analogs=False, client=object(), cache=cache  # type: ignore[arg-type]
        )
    assert res_trunc.verdict == "INCOMPLETE_COVERAGE"
    assert res_trunc.coverage.complete is False
    assert any("truncated_pagination" in f.error for f in res_trunc.coverage.failed_queries)

    # Probe 4: RCSB max_entries=0 fails closed & doesn't poison :all; premature page end fails closed!
    ligs0, n0, fail0 = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=object(), cache=cache, max_entries=0)  # type: ignore[arg-type]
    assert ligs0 == [] and n0 == 0 and len(fail0) == 1
    assert cache.get_json("rcsb_cocrystals_v6", "P00533:all") is None

    premature = HttpResult(ok=True, status_code=200, data={"total_count": 10, "result_set": []}, error=None, url="rcsb")
    with patch.object(prov, "http_post_json_resilient", return_value=premature):
        _, _, fail_prem = prov.fetch_pdb_cocrystals_for_uniprot("P00533", client=object(), cache=cache)  # type: ignore[arg-type]
    assert any("premature_page_end" in f.error for f in fail_prem)
    assert cache.get_json("rcsb_cocrystals_v6", "P00533:all") is None

    # Probe 5: Discovery timeout (status_code=None) & partial /summary/JSON (missing requested AID) -> fail closed!
    cache.set_json("uniprot_xrefs_v2", "P99999", {"uniprot_id": "P99999", "full_name": "Test Prot", "gene_names": ["TST1"], "refseq_proteins": [], "pdb_ids": []})

    def _fake_disc(_c: Any, url: str, **_kw: Any) -> HttpResult:
        if "/target.json" in url:
            return HttpResult(ok=True, status_code=200, data={"targets": []}, error=None, url=url)
        if "/target/accession/" in url:
            return HttpResult(ok=False, status_code=None, data=None, error="ReadTimeout", url=url)
        if "esearch.fcgi" in url:
            return HttpResult(ok=True, status_code=200, data={"esearchresult": {"count": "2", "idlist": ["1001", "1002"]}}, error=None, url=url)
        if "/summary/JSON" in url:
            # Missing AID 1002 in HTTP 200 summary!
            return HttpResult(ok=True, status_code=200, data={"AssaySummaries": {"AssaySummary": [{"AID": 1001, "Name": "TST1 qHTS", "CIDCountAll": 5000}]}}, error=None, url=url)
        return HttpResult(ok=False, status_code=404, data=None, error="404", url=url)

    with patch.object(prov, "http_get_json_resilient", side_effect=_fake_disc):
        _, _, _, _, _, _, disc_fail = prov._resolve_target_metadata("P99999", client=object(), cache=cache)  # type: ignore[arg-type]
    assert any(f.source == "pubchem_target_aids" and "ReadTimeout" in f.error for f in disc_fail)
    assert any(f.source == "pubchem_assay_summary" and "partial_summary_200" in f.error for f in disc_fail)
    assert cache.get_json("target_meta_v7", "P99999:homo sapiens") is None


# =============================================================================
# 5. Organism Filter, FITC Word Boundary, Mirror Dedup & Cellular Separation
# =============================================================================
def test_v030_06_organism_fitc_mirror_dedup_and_rxra() -> None:
    # Plasmodium falciparum LDH must be ineligible for human LDHA, while E. coli expression host is allowed!
    _, _, elig_pf, reason_pf = prov.classify_assay_modality_and_eligibility(
        assay_title="Inhibition of Plasmodium falciparum lactate dehydrogenase (PfLDH)",
        assay_organism="Plasmodium falciparum",
    )
    assert elig_pf is False and reason_pf is not None and "non_human_assay_organism" in reason_pf

    _, _, elig_ecoli_host, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Inhibition of full length pin1 (unknown origin) expressed in Escherichia coli",
    )
    assert elig_ecoli_host is True

    # FITC (fluorescein isothiocyanate) must NOT match biophysical ITC!
    mod_fitc, mech_fitc, elig_fitc, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Binding to Pin1 using FITC-labeled phosphopeptide fluorescence polarization assay"
    )
    assert elig_fitc is True
    assert mech_fitc != "biophysical_binding"
    assert mod_fitc == "direct_biochemical_inhibition"

    # Real ITC still matches biophysical_binding
    mod_itc, mech_itc, _, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Direct binding to human Pin1 measured by ITC"
    )
    assert mech_itc == "biophysical_binding" and mod_itc == "direct_biophysical_binding"

    # CHEMBL1090715 x PIN1: 6 nM Ki mirrored across AID 1693191 & CHEMBL4688201, plus distinct 90 nM IC50
    # and cellular > 50 uM inactive -> dedup 6 nM mirror, keep 90 nM, NO conflict with cellular > 50 uM!
    ev = [
        AssayEvidenceItem(
            source="pubchem_bioassay", assay_id="AID:1693191", assay_role="confirmatory",
            assay_modality="direct_biochemical_inhibition", mechanism_class="inhibition",
            relationship="EXACT_STEREO", outcome="Active", ac50_um=0.006, url="https://pubchem/1693191",
        ),
        AssayEvidenceItem(
            source="chembl", assay_id="CHEMBL4688201", assay_role="literature",
            assay_modality="direct_biochemical_inhibition", mechanism_class="inhibition",
            relationship="EXACT_STEREO", outcome="Active", ac50_um=0.006, url="https://chembl/4688201",
        ),
        AssayEvidenceItem(
            source="chembl", assay_id="CHEMBL4688202", assay_role="literature",
            assay_modality="direct_biochemical_inhibition", mechanism_class="inhibition",
            relationship="EXACT_STEREO", outcome="Active", ac50_um=0.090, url="https://chembl/4688202",
        ),
        AssayEvidenceItem(
            source="chembl", assay_id="CHEMBL4688209", assay_role="literature",
            assay_modality="cellular_phenotypic", mechanism_class="inhibition",
            relationship="EXACT_STEREO", outcome="Inactive", ac50_um=50.0, url="https://chembl/4688209",
        ),
    ]
    prov._deduplicate_chembl_pubchem_mirrors(ev, {1693191: "CHEMBL4688201"})
    assert ev[0].is_mirror_duplicate is True and ev[0].mirror_of_assay_id == "CHEMBL4688201"
    assert ev[1].is_mirror_duplicate is False
    assert ev[2].is_mirror_duplicate is False
    verdict, _ = prov._classify_provenance_verdict(ev, [], CoverageManifest(complete=True))
    assert verdict == "CONFIRMED_ACTIVE"

    # RXRa EC50 300 nM + 117% transactivation -> both mechanism_class == "agonist"
    _, mech_rxr1, _, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="RXRalpha transactivation EC50 in transfected cells", standard_type="EC50"
    )
    _, mech_rxr2, _, _ = prov.classify_assay_modality_and_eligibility(
        assay_title="Relative agonist activity on RXRa vs 9-cis-retinoic acid", standard_type="Activity"
    )
    assert mech_rxr1 == "agonist" and mech_rxr2 == "agonist"


# =============================================================================
# 6. Wheel Hygiene, Zero /Users/ Paths, Read-Only Cache & Hard Preflight Locks
# =============================================================================
def test_v030_07_zero_dev_home_paths_and_clean_available_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert not (repo_root / "data" / "benchmarks" / "litmus_benchmarks" / "Q13526_design.json").exists()

    offenders: list[str] = []
    for folder in (
        repo_root / "src",
        repo_root / "data" / "benchmarks" / "litmus_benchmarks",
        repo_root / "data" / "targets",
        repo_root / "docs",
    ):
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if "__pycache__" in p.parts or not p.is_file():
                continue
            if p.suffix in (".py", ".json", ".md", ".html") and "/Users/" in p.read_text(encoding="utf-8", errors="ignore"):
                offenders.append(str(p.relative_to(repo_root)))
    assert offenders == [], f"Found hardcoded /Users/ developer paths in: {offenders}"

    # available_targets must contain ONLY UniProt IDs (zero *_design* or pocket_swap_*)
    res_miss = load_target_benchmark_json("NOT_A_TARGET")
    avail = res_miss["available_targets"]
    assert isinstance(avail, list)
    assert all(not a.startswith(("pocket_swap", "cross_", "m5_")) and "design" not in a for a in avail)
    assert "P15428" in avail and "P51659" in avail

    # Writable XDG / $LITMUS_CACHE_DIR check
    custom_cache = tmp_path / "xdg_litmus"
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(custom_cache))
    assert default_cache_dir() == custom_cache
    c = LitmusCache()
    assert c.db_path == custom_cache / "litmus_bio.db"
    c.set_json("ns", "k", {"ok": True})
    assert c.get_json("ns", "k") == {"ok": True}


def test_v030_08_central_preflight_guard_blocks_on_hold_and_shortcut_designs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bdir = repo_root / "data" / "benchmarks" / "litmus_benchmarks"
    # Every ON_HOLD v0.2 M5 manifest must raise BenchmarkHoldError BEFORE Boltz-2 can be invoked!
    for uid in ("P00338", "P27695", "P30305", "Q96KQ7"):
        dp = bdir / f"{uid}_design.json"
        if dp.exists():
            with pytest.raises(BenchmarkHoldError):
                enforce_preflight_guard(dp)

    # Synthetic APPROVED_FOR_FOLDING design with shortcut_warning=True must also be blocked!
    pin1_design = json.loads((bdir / "Q13526_design_v03_deconfounded.json").read_text(encoding="utf-8"))
    bad_shortcut = dict(pin1_design)
    bad_shortcut["protein_blind_pre_fold_check"] = {"roc_auc": 1.0, "shortcut_warning": True}
    mock_runner = MagicMock()
    with pytest.raises(BenchmarkHoldError):
        fold_or_reuse_complex(
            target_slug="pin1-apo",
            target_hash="dummy",
            sequence="MADEEKLPPGWEKRMSRSSGRVYYFNHITNASQWERPSGN",
            inchikey="AAAAAAAAAAAAAAAA-UHFFFAOYSA-N",
            canonical_smiles="c1ccccc1",
            cache=LitmusCache(tmp_path / "guard.db"),
            runner=mock_runner,
            design_gate=bad_shortcut,
        )
    mock_runner.cofold.assert_not_called()
    assert os.path.exists(repo_root / "THIRD_PARTY_DATA.md")


@pytest.mark.live
def test_v030_live_9uuq_thalidomide_remote_cul4a_vs_direct_crbn(tmp_path: Path) -> None:
    """Live RCSB probe: S-thalidomide in 9UUQ contacts CRBN (~3.08 A) and is ~47.19 A from CUL4A."""
    cache = LitmusCache(tmp_path / "live_9uuq.db")
    with httpx.Client(headers={"User-Agent": "litmus-bio-live-test/0.3.1a1"}, follow_redirects=True) as client:
        res_cul4a = prov.audit_compound_target(
            "Q13619",
            "UEJJHQNACJXSKW-VIFPVBQESA-N",
            include_interference=False,
            include_analogs=False,
            client=client,
            cache=cache,
        )
        assert res_cul4a.verdict != "CONFIRMED_ACTIVE"
        hits_9uuq = [p for p in res_cul4a.pdb_cocrystals if p.pdb_id == "9UUQ"]
        assert hits_9uuq, "Expected 9UUQ to be detected and classified as remote chain"
        assert hits_9uuq[0].contact_classification == "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN"
        assert hits_9uuq[0].min_heavy_atom_dist_angstrom is not None
        assert hits_9uuq[0].min_heavy_atom_dist_angstrom > 40.0
        assert hits_9uuq[0].eligible_for_target_activity is False

        cls_crbn, d_crbn, chains_crbn, elig_crbn, _, err_crbn = pdb_contacts.verify_pdb_chain_contact(
            "9UUQ", "EF2", "Q96SW2", client=client, cache=cache, coord_cache_dir=tmp_path / "coords"
        )
        assert err_crbn is None
        assert cls_crbn == "DIRECT_CHAIN_CONTACT"
        assert d_crbn is not None and d_crbn < 3.5
        assert elig_crbn is True and len(chains_crbn) >= 1

