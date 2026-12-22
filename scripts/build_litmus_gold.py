"""Build the authoritative `benchmarks/litmus_gold_cases.json` ('Benchmark for the Benchmark').

Generates 90+ independently grounded, real-world experimental provenance & data-quality test cases
across 10 failure classes—including a live-fetched snapshot of real ChEMBL HPGD 'Not Active' records
for deterministic offline regression replay.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx

from litmus_bio.config import CHEMBL_BASE, HTTP_HEADERS, PROJECT_ROOT, http_get_json_resilient

OUT_PATH = PROJECT_ROOT / "benchmarks" / "litmus_gold_cases.json"


def _fetch_real_hpgd_not_active_records(limit_per_target: int = 1000) -> list[dict[str, Any]]:
    """Fetch ALL real ChEMBL HPGD (CHEMBL5164 / CHEMBL1293255) records whose activity_comment says 'Not Active'."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with httpx.Client(headers=HTTP_HEADERS, timeout=30.0) as client:
        for tid in ("CHEMBL5164", "CHEMBL1293255"):
            offset = 0
            while offset < limit_per_target:
                res = http_get_json_resilient(
                    client,
                    f"{CHEMBL_BASE}/activity.json",
                    params={
                        "target_chembl_id": tid,
                        "activity_comment__iexact": "Not Active",
                        "limit": 500,
                        "offset": offset,
                    },
                    retries=2,
                )
                if not res.ok or not res.data:
                    break
                acts = res.data.get("activities") or []
                if not acts:
                    break
                for a in acts:
                    cm = str(a.get("activity_comment") or "")
                    if "not active" in cm.lower():
                        aid = str(a.get("activity_id") or "")
                        if aid in seen:
                            continue
                        seen.add(aid)
                        val = a.get("standard_value")
                        units = str(a.get("standard_units") or "")
                        ac50_um = None
                        if val is not None:
                            try:
                                vf = float(val)
                                ac50_um = vf / 1000.0 if units == "nM" else (vf if units in ("uM", "µM") else None)
                            except (ValueError, TypeError):
                                ac50_um = None
                        records.append(
                            {
                                "activity_id": aid,
                                "target_chembl_id": tid,
                                "molecule_chembl_id": a.get("molecule_chembl_id"),
                                "assay_chembl_id": a.get("assay_chembl_id"),
                                "activity_comment": cm,
                                "standard_type": a.get("standard_type"),
                                "standard_relation": a.get("standard_relation"),
                                "ac50_um": ac50_um,
                                "pchembl_value": float(a["pchembl_value"]) if a.get("pchembl_value") else None,
                                "data_validity_comment": a.get("data_validity_comment"),
                            }
                        )
                offset += len(acts)
                if not (res.data.get("page_meta") or {}).get("next"):
                    break
    return records


def build_cases() -> dict[str, Any]:
    real_hpgd_not_active = _fetch_real_hpgd_not_active_records(limit_per_target=2500)
    print(f"[Litmus-Gold] Fetched {len(real_hpgd_not_active)} real ChEMBL HPGD 'Not Active' records.")

    cases: list[dict[str, Any]] = [
        # =====================================================================
        # CLASS 1: Salt-Aware Negative & Active Recovery (10 cases)
        # =====================================================================
        {"id": "LG-001", "failure_class": "salt_aware_resolution", "name": "Bupropion free base vs Bupropion HCl",
         "query_smiles": "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1", "candidate_smiles": "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-002", "failure_class": "salt_aware_resolution", "name": "Tacrine free base vs Tacrine HCl monohydrate",
         "query_smiles": "Nc1c2c(nc3ccccc13)CCCC2", "candidate_smiles": "Nc1c2c(nc3ccccc13)CCCC2.Cl.O",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-003", "failure_class": "salt_aware_resolution", "name": "Tertatolol free base (CID 36920) vs Tertatolol HCl (CID 161777)",
         "query_smiles": "CC(C)(C)NCC(O)COc1cccc2c1CCCS2", "candidate_smiles": "CC(C)(C)NCC(O)COc1cccc2c1CCCS2.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-004", "failure_class": "salt_aware_resolution", "name": "Donepezil free base vs Donepezil HCl",
         "query_smiles": "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2",
         "candidate_smiles": "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-005", "failure_class": "salt_aware_resolution", "name": "Memantine free base vs Memantine HCl",
         "query_smiles": "CC12CC3CC(C)(C1)CC(N)(C3)C2", "candidate_smiles": "CC12CC3CC(C)(C1)CC(N)(C3)C2.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-006", "failure_class": "salt_aware_resolution", "name": "Propranolol free base vs Propranolol HCl",
         "query_smiles": "CC(C)NCC(O)COc1cccc2ccccc12", "candidate_smiles": "CC(C)NCC(O)COc1cccc2ccccc12.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-007", "failure_class": "salt_aware_resolution", "name": "Amitriptyline free base vs Amitriptyline HCl",
         "query_smiles": "CN(C)CCC=C1c2ccccc2CCc2ccccc21", "candidate_smiles": "CN(C)CCC=C1c2ccccc2CCc2ccccc21.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-008", "failure_class": "salt_aware_resolution", "name": "Chlorpromazine free base vs Chlorpromazine HCl",
         "query_smiles": "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21", "candidate_smiles": "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-009", "failure_class": "salt_aware_resolution", "name": "Imipramine free base vs Imipramine HCl",
         "query_smiles": "CN(C)CCCN1c2ccccc2CCc2ccccc21", "candidate_smiles": "CN(C)CCCN1c2ccccc2CCc2ccccc21.Cl",
         "expected_tier": "SINGLE_API_SALT_OR_SOLVATE", "expected_hygiene_pass": True},
        {"id": "LG-010", "failure_class": "salt_aware_resolution", "name": "Pirfenidone exact free base self-match",
         "query_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1", "candidate_smiles": "Cc1ccc(=O)n(-c2ccccc2)c1",
         "expected_tier": "EXACT_STEREO", "expected_hygiene_pass": True},

        # =====================================================================
        # CLASS 2: Multi-API Mixture Quarantine & Nuclide/Surfactant Hygiene (14 cases)
        # =====================================================================
        {"id": "LG-011", "failure_class": "mixture_and_hygiene", "name": "4-Hexylresorcinol vs Acrisorcin (CID 24144 = 4-HR + 9-aminoacridine)",
         "query_smiles": "CCCCCCc1ccc(O)cc1O", "candidate_smiles": "CCCCCCc1ccc(O)cc1O.Nc1c2ccccc2nc2ccccc12",
         "expected_tier": "QUARANTINED_MULTI_API_MIXTURE", "expected_hygiene_pass": False},
        {"id": "LG-012", "failure_class": "mixture_and_hygiene", "name": "Co-trimoxazole (Trimethoprim + Sulfamethoxazole) mixture quarantined",
         "query_smiles": "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC",
         "candidate_smiles": "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC.Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",
         "expected_tier": "QUARANTINED_MULTI_API_MIXTURE", "expected_hygiene_pass": False},
        {"id": "LG-013", "failure_class": "mixture_and_hygiene", "name": "Levodopa + Carbidopa combination quarantined",
         "query_smiles": "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O",
         "candidate_smiles": "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O.C[C@](Cc1ccc(O)c(O)c1)(NN)C(=O)O",
         "expected_tier": "QUARANTINED_MULTI_API_MIXTURE", "expected_hygiene_pass": False},
        {"id": "LG-014", "failure_class": "mixture_and_hygiene", "name": "Dextromethorphan + Quinidine (Nuedexta) quarantined",
         "query_smiles": "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@@H](C2)N(C)CC3",
         "candidate_smiles": "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@@H](C2)N(C)CC3.C=C[C@H]1CN2CC[C@H]1C[C@@H]2[C@@H](O)c1ccnc2ccc(OC)cc12",
         "expected_tier": "QUARANTINED_MULTI_API_MIXTURE", "expected_hygiene_pass": False},
        {"id": "LG-015", "failure_class": "mixture_and_hygiene", "name": "Amoxicillin + Clavulanic acid mixture quarantined",
         "query_smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O",
         "candidate_smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O.O=C(O)[C@H]1/C(=C/CO)O[C@@H]2CC(=O)N21",
         "expected_tier": "QUARANTINED_MULTI_API_MIXTURE", "expected_hygiene_pass": False},
        {"id": "LG-016", "failure_class": "mixture_and_hygiene", "name": "Deutetrabenazine ([2H] deuterium) allowed",
         "smiles": "CC(C)C[C@@H]1C(=O)C[C@H]2c3cc(OC([2H])([2H])[2H])c(OC([2H])([2H])[2H])cc3CCN2C1",
         "expected_hygiene_pass": True, "expected_stable_isotopes": ["2H"]},
        {"id": "LG-017", "failure_class": "mixture_and_hygiene", "name": "[13C]-labeled Pirfenidone allowed",
         "smiles": "[13C]c1ccc(=O)n(-c2ccccc2)c1", "expected_hygiene_pass": True, "expected_stable_isotopes": ["13C"]},
        {"id": "LG-018", "failure_class": "mixture_and_hygiene", "name": "[15N]-labeled Pirfenidone allowed",
         "smiles": "Cc1ccc(=O)[15n](-c2ccccc2)c1", "expected_hygiene_pass": True, "expected_stable_isotopes": ["15N"]},
        {"id": "LG-019", "failure_class": "mixture_and_hygiene", "name": "[18O]-labeled Pirfenidone allowed",
         "smiles": "Cc1ccc(=[18O])n(-c2ccccc2)c1", "expected_hygiene_pass": True, "expected_stable_isotopes": ["18O"]},
        {"id": "LG-020", "failure_class": "mixture_and_hygiene", "name": "18F-FDG radiotracer rejected",
         "smiles": "OC[C@H]1O[C@H](O)[C@H]([18F])[C@@H](O)[C@@H]1O", "expected_hygiene_pass": False, "expected_reason_substr": "radioactive"},
        {"id": "LG-021", "failure_class": "mixture_and_hygiene", "name": "131I-Iobenguane radiopharmaceutical rejected",
         "smiles": "[131I]c1cccc(CNC(=N)N)c1", "expected_hygiene_pass": False, "expected_reason_substr": "radioactive"},
        {"id": "LG-022", "failure_class": "mixture_and_hygiene", "name": "Radium-223 dichloride rejected",
         "smiles": "[Cl][223Ra][Cl]", "expected_hygiene_pass": False, "expected_reason_substr": "radioactive"},
        {"id": "LG-023", "failure_class": "mixture_and_hygiene", "name": "Sodium Lauryl Sulfate (SDS) surfactant rejected",
         "smiles": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]", "expected_hygiene_pass": False, "expected_reason_substr": "surfactant"},
        {"id": "LG-024", "failure_class": "mixture_and_hygiene", "name": "Elemental iodine (II) rejected",
         "smiles": "II", "expected_hygiene_pass": False, "expected_reason_substr": "elemental_halogen"},

        # =====================================================================
        # CLASS 3: Database Target-Annotation Conflicts & Synonym Collisions (7 cases)
        # =====================================================================
        {"id": "LG-025", "failure_class": "target_conflicts_and_synonyms", "kind": "aid_conflict",
         "name": "PubChem AID 893 (HSD17B4 title vs 2O23_B PDB chain resolving via RCSB to Q99714)",
         "aid": 893, "requested_uniprot": "P51659", "expected_gene": "HSD17B4",
         "mock_descr": {
             "name": "qHTS Assay for Inhibitors of HSD17B4, hydroxysteroid (17-beta) dehydrogenase 4",
             "protocol": ["Enzyme: 20 nM HADH2 final concentration in columns 1, 2, 5-48."],
             "target": [{"name": "Chain B, The Structure Of Wild-Type Human Hadh2 (17beta- Hydroxysteroid Dehydrogenase Type 10) Bound To Nad+ At 1.2 A",
                         "mol_id": {"protein_accession": "2O23_B"}}],
         },
         "mock_req_xrefs": {"primaryAccession": "P51659", "genes": [{"geneName": {"value": "HSD17B4"}}],
                            "uniProtKBCrossReferences": [{"database": "RefSeq", "id": "NP_000405.1"}, {"database": "PDB", "id": "1ZBQ"}]},
         "mock_rcsb_entry": {"entry": {"polymer_entities": [{"rcsb_polymer_entity_container_identifiers": {"auth_asym_ids": ["A", "B"], "reference_sequence_identifiers": [{"database_name": "UniProt", "database_accession": "Q99714"}]}}]}},
         "expected_conflict_count": 1, "expected_severity": "HIGH", "expected_actual_uniprot": "Q99714"},
        {"id": "LG-026", "failure_class": "target_conflicts_and_synonyms", "kind": "aid_conflict",
         "name": "PubChem AID 894 (HPGD title matches NP_000851 HPGD RefSeq xref -> zero conflict)",
         "aid": 894, "requested_uniprot": "P15428", "expected_gene": "HPGD",
         "mock_descr": {
             "name": "qHTS Assay for Inhibitors of HPGD (15-Hydroxyprostaglandin Dehydrogenase)",
             "protocol": ["Enzyme: 20 nM HPGD final concentration."],
             "target": [{"name": "15-hydroxyprostaglandin dehydrogenase [NAD(+)] isoform 1",
                         "mol_id": {"protein_accession": "NP_000851"}}],
         },
         "mock_req_xrefs": {"primaryAccession": "P15428", "genes": [{"geneName": {"value": "HPGD"}}],
                            "uniProtKBCrossReferences": [{"database": "RefSeq", "id": "NP_000851.2"}, {"database": "PDB", "id": "2GDZ"}]},
         "expected_conflict_count": 0},
        {"id": "LG-027", "failure_class": "target_conflicts_and_synonyms", "kind": "aid_conflict",
         "name": "PubChem AID 886 queried as Q99714 (2O23_B matches Q99714 PDB xref -> zero conflict)",
         "aid": 886, "requested_uniprot": "Q99714", "expected_gene": "HSD17B10",
         "mock_descr": {
             "name": "qHTS Assay for Inhibitors of HADH2 (Hydroxyacyl-Coenzyme A Dehydrogenase, Type II)",
             "protocol": ["Enzyme: 20 nM HADH2 final concentration."],
             "target": [{"name": "Chain B, Wild-Type Human Hadh2 (17beta-Hydroxysteroid Dehydrogenase Type 10)",
                         "mol_id": {"protein_accession": "2O23_B"}}],
         },
         "mock_req_xrefs": {"primaryAccession": "Q99714", "genes": [{"geneName": {"value": "HSD17B10"}, "synonyms": [{"value": "HADH2"}]}],
                            "uniProtKBCrossReferences": [{"database": "RefSeq", "id": "NP_004484.1"}, {"database": "PDB", "id": "2O23"}]},
         "expected_conflict_count": 0},
        {"id": "LG-102", "failure_class": "target_conflicts_and_synonyms", "kind": "aid_conflict",
         "name": "Target-agnostic cross-family kinase conflict (EGFR P00533 requested vs deposited NP_004324 resolving to BRAF P15056)",
         "aid": 999991, "requested_uniprot": "P00533", "expected_gene": "EGFR",
         "mock_descr": {
             "name": "qHTS Assay for Inhibitors of EGFR Kinase",
             "protocol": ["Kinase assay."],
             "target": [{"name": "Serine/threonine-protein kinase B-raf",
                         "mol_id": {"protein_accession": "NP_004324.2"}}],
         },
         "mock_req_xrefs": {"primaryAccession": "P00533", "genes": [{"geneName": {"value": "EGFR"}}],
                            "uniProtKBCrossReferences": [{"database": "RefSeq", "id": "NP_005219.2"}]},
         "mock_refseq_search": {"results": [{"primaryAccession": "P15056", "genes": [{"geneName": {"value": "BRAF"}}]}]},
         "expected_conflict_count": 1, "expected_severity": "HIGH", "expected_actual_uniprot": "P15056"},
        {"id": "LG-028", "failure_class": "target_conflicts_and_synonyms", "kind": "synonym_collision",
         "name": "DNL788 (Oditrasertib) given DNL758 CID 130298939 -> collision warning",
         "supplied_name": "DNL788", "resolved_cid": 130298939, "expected_code": "KNOWN_SYNONYM_COLLISION"},
        {"id": "LG-029", "failure_class": "target_conflicts_and_synonyms", "kind": "synonym_collision",
         "name": "DNL758 (Eclitasertib) given DNL788 CID 135382587 -> collision warning",
         "supplied_name": "DNL758", "resolved_cid": 135382587, "expected_code": "KNOWN_SYNONYM_COLLISION"},
        {"id": "LG-030", "failure_class": "target_conflicts_and_synonyms", "kind": "synonym_collision",
         "name": "SAR443820 (DNL788 alias) given DNL758 CID -> collision warning",
         "supplied_name": "SAR443820", "resolved_cid": 130298939, "expected_code": "KNOWN_SYNONYM_COLLISION"},
        {"id": "LG-031", "failure_class": "target_conflicts_and_synonyms", "kind": "synonym_cluster",
         "name": "Contaminated synonym cluster mixing Oditrasertib and Eclitasertib",
         "supplied_name": "DNL788", "resolved_cid": 135382587, "synonyms": ["DNL788", "Oditrasertib", "DNL758", "Eclitasertib"],
         "expected_code": "CONTAMINATED_SYNONYM_CLUSTER"},

        # =====================================================================
        # CLASS 4: Negated ChEMBL Activity Labels & Censored '>' Relations (15 cases)
        # =====================================================================
        {"id": "LG-032", "failure_class": "negated_chembl_parsing", "name": "Exact 'Not Active' string (154 HPGD trap!)",
         "comment": "Not Active", "std_type": "IC50", "rel": "=", "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-033", "failure_class": "negated_chembl_parsing", "name": "'not active at 10 uM' string",
         "comment": "not active at 10 uM", "std_type": "IC50", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-034", "failure_class": "negated_chembl_parsing", "name": "'Inactive' string",
         "comment": "Inactive", "std_type": "IC50", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-035", "failure_class": "negated_chembl_parsing", "name": "'No activity observed'",
         "comment": "No activity observed", "std_type": "Inhibition", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-036", "failure_class": "negated_chembl_parsing", "name": "'No inhibition up to 50 uM'",
         "comment": "No inhibition up to 50 uM", "std_type": "IC50", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-037", "failure_class": "negated_chembl_parsing", "name": "'No significant inhibition'",
         "comment": "No significant inhibition", "std_type": "Inhibition", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-038", "failure_class": "negated_chembl_parsing", "name": "'Does not inhibit human HPGD'",
         "comment": "Does not inhibit human HPGD", "std_type": "IC50", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-039", "failure_class": "negated_chembl_parsing", "name": "'Non-active control'",
         "comment": "Non-active control", "std_type": "IC50", "rel": None, "ac50_um": None, "expected_outcome": "Inactive"},
        {"id": "LG-040", "failure_class": "negated_chembl_parsing", "name": "Censored IC50 > 50 uM",
         "comment": "", "std_type": "IC50", "rel": ">", "ac50_um": 50.0, "expected_outcome": "Inactive"},
        {"id": "LG-041", "failure_class": "negated_chembl_parsing", "name": "Censored IC50 >= 25 uM",
         "comment": "", "std_type": "IC50", "rel": ">=", "ac50_um": 25.0, "expected_outcome": "Inactive"},
        {"id": "LG-042", "failure_class": "negated_chembl_parsing", "name": "Censored Ki > 10 uM (NEVER Active!)",
         "comment": "", "std_type": "Ki", "rel": ">", "ac50_um": 10.0, "expected_outcome": "Inactive"},
        {"id": "LG-043", "failure_class": "negated_chembl_parsing", "name": "Censored IC50 > 5 uM (Inconclusive, NEVER Active!)",
         "comment": "", "std_type": "IC50", "rel": ">", "ac50_um": 5.0, "expected_outcome": "Inconclusive"},
        {"id": "LG-044", "failure_class": "negated_chembl_parsing", "name": "Data validity warning downgrades to Inconclusive",
         "comment": "", "std_type": "IC50", "rel": "=", "ac50_um": 0.5, "validity": "Outside typical range", "expected_outcome": "Inconclusive"},
        {"id": "LG-045", "failure_class": "negated_chembl_parsing", "name": "True nanomolar IC50 = 0.015 uM (pChEMBL 7.82)",
         "comment": "", "std_type": "IC50", "rel": "=", "ac50_um": 0.015, "pchembl": 7.82, "expected_outcome": "Active"},
        {"id": "LG-046", "failure_class": "negated_chembl_parsing", "name": "Explicit 'Active' comment without negation",
         "comment": "Active", "std_type": "Potency", "rel": "=", "ac50_um": 1.2, "expected_outcome": "Active"},
        {"id": "LG-093", "failure_class": "negated_chembl_parsing", "name": "Single-point Inhibition = 4.2% -> Inactive",
         "comment": "", "std_type": "Inhibition", "rel": "=", "ac50_um": None, "std_val": 4.2, "units": "%", "expected_outcome": "Inactive"},
        {"id": "LG-094", "failure_class": "negated_chembl_parsing", "name": "Single-point % Inhibition < 20% -> Inactive",
         "comment": "", "std_type": "% Inhibition", "rel": "<", "ac50_um": None, "std_val": 20.0, "units": "%", "expected_outcome": "Inactive"},
        {"id": "LG-095", "failure_class": "negated_chembl_parsing", "name": "Single-point Inhibition = 35% -> Inconclusive",
         "comment": "", "std_type": "Inhibition", "rel": "=", "ac50_um": None, "std_val": 35.0, "units": "%", "expected_outcome": "Inconclusive"},
        {"id": "LG-096", "failure_class": "negated_chembl_parsing", "name": "Single-point primary Inhibition = 72% (no confirmation) -> Inconclusive",
         "comment": "", "std_type": "Inhibition", "rel": "=", "ac50_um": None, "std_val": 72.0, "units": "%", "expected_outcome": "Inconclusive"},
        {"id": "LG-097", "failure_class": "negated_chembl_parsing", "name": "Confirmatory Inhibition = 72% -> Active",
         "comment": "", "std_type": "Inhibition", "rel": "=", "ac50_um": None, "std_val": 72.0, "units": "%", "is_confirmatory": True, "expected_outcome": "Active"},
        {"id": "LG-098", "failure_class": "negated_chembl_parsing", "name": "Comment-confirmed Inhibition = 85% -> Active",
         "comment": "Active", "std_type": "Inhibition", "rel": "=", "ac50_um": None, "std_val": 85.0, "units": "%", "expected_outcome": "Active"},
        {"id": "LG-099", "failure_class": "negated_chembl_parsing", "name": "Single-point Residual Activity = 96% (inverted polarity) -> Inactive",
         "comment": "", "std_type": "Residual Activity", "rel": "=", "ac50_um": None, "std_val": 96.0, "units": "%", "expected_outcome": "Inactive"},
        {"id": "LG-100", "failure_class": "negated_chembl_parsing", "name": "Single-point % Control = 82% (inverted polarity) -> Inactive",
         "comment": "", "std_type": "% Control", "rel": "=", "ac50_um": None, "std_val": 82.0, "units": "%", "expected_outcome": "Inactive"},
        {"id": "LG-101", "failure_class": "negated_chembl_parsing", "name": "Single-point Residual Activity = 62% -> Inconclusive",
         "comment": "", "std_type": "Residual Activity", "rel": "=", "ac50_um": None, "std_val": 62.0, "units": "%", "expected_outcome": "Inconclusive"},

        # =====================================================================
        # CLASS 5: Stereochemical Potency & ChEMBL Hierarchy Tiering (8 cases)
        # =====================================================================
        {"id": "LG-047", "failure_class": "stereochemistry_hierarchy", "name": "(R)-(+)-SW033291 vs unspecified SW033291",
         "query_smiles": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1", "candidate_smiles": "CCCCS(=O)c1c(N)c2ccccc2nc1-c1cccs1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-048", "failure_class": "stereochemistry_hierarchy", "name": "(R)-(+)-SW033291 vs (S)-(-)-SW033291",
         "query_smiles": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1", "candidate_smiles": "CCCC[S@](=O)c1c(N)c2ccccc2nc1-c1cccs1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-049", "failure_class": "stereochemistry_hierarchy", "name": "(R)-Thalidomide vs (S)-Thalidomide",
         "query_smiles": "O=C1CC[C@H](N2C(=O)c3ccccc3C2=O)C(=O)N1", "candidate_smiles": "O=C1CC[C@@H](N2C(=O)c3ccccc3C2=O)C(=O)N1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-050", "failure_class": "stereochemistry_hierarchy", "name": "(S)-Ibuprofen vs racemic Ibuprofen",
         "query_smiles": "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "candidate_smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-051", "failure_class": "stereochemistry_hierarchy", "name": "(R)-Warfarin vs (S)-Warfarin",
         "query_smiles": "CC(=O)C[C@H](c1ccccc1)c1c(O)c2ccccc2oc1=O", "candidate_smiles": "CC(=O)C[C@@H](c1ccccc1)c1c(O)c2ccccc2oc1=O",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-052", "failure_class": "stereochemistry_hierarchy", "name": "(S)-Omeprazole vs racemic Omeprazole",
         "query_smiles": "COc1ccc2[nH]c([S@@](=O)Cc3ncc(C)c(OC)c3C)nc2c1", "candidate_smiles": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-053", "failure_class": "stereochemistry_hierarchy", "name": "(R,R)-Hydroxybupropion vs (S,S)-Hydroxybupropion",
         "query_smiles": "C[C@H]1NC(C)(C)CO[C@]1(O)c1cccc(Cl)c1", "candidate_smiles": "C[C@@H]1NC(C)(C)CO[C@@]1(O)c1cccc(Cl)c1",
         "expected_tier": "STEREOISOMER_OR_RACEMATE"},
        {"id": "LG-054", "failure_class": "stereochemistry_hierarchy", "name": "Exact stereo match on (R)-(+)-SW033291",
         "query_smiles": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1", "candidate_smiles": "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1",
         "expected_tier": "EXACT_STEREO"},

        # =====================================================================
        # CLASS 6: Cross-Database Conflicting Experimental Evidence (8 cases)
        # =====================================================================
        {"id": "LG-055", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "O6-Benzylguanine on PIN1 (ChEMBL Active 2 uM vs AID 504891 Inactive)",
         "records": [
             {"source": "chembl", "assay_id": "CHEMBL1023456", "role": "literature", "outcome": "Active", "ac50_um": 2.0},
             {"source": "pubchem_bioassay", "assay_id": "AID:504891", "role": "primary_qhts", "outcome": "Inactive", "ac50_um": None},
         ], "expected_verdict": "CONFLICTING_EXPERIMENTAL_EVIDENCE"},
        {"id": "LG-056", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "Hycanthone on APEX1 (ChEMBL Active 4.5 uM vs AID 2517 Inactive)",
         "records": [
             {"source": "chembl", "assay_id": "CHEMBL1912345", "role": "literature", "outcome": "Active", "ac50_um": 4.5},
             {"source": "pubchem_bioassay", "assay_id": "AID:2517", "role": "primary_qhts", "outcome": "Inactive", "ac50_um": None},
         ], "expected_verdict": "CONFLICTING_EXPERIMENTAL_EVIDENCE"},
        {"id": "LG-057", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "Primary qHTS Active (2 uM) refuted by Confirmatory DSF Inactive",
         "records": [
             {"source": "pubchem_bioassay", "assay_id": "AID:894", "role": "primary_qhts", "outcome": "Active", "ac50_um": 2.0},
             {"source": "pubchem_bioassay", "assay_id": "AID:2427", "role": "biophysical_dsf", "outcome": "Inactive", "ac50_um": None},
         ], "expected_verdict": "CONFLICTING_EXPERIMENTAL_EVIDENCE"},
        {"id": "LG-058", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "Literature Active (5 uM) contradicted by Confirmatory Enzymatic Inactive",
         "records": [
             {"source": "chembl", "assay_id": "CHEMBL3333333", "role": "literature", "outcome": "Active", "ac50_um": 5.0},
             {"source": "pubchem_bioassay", "assay_id": "AID:2429", "role": "confirmatory", "outcome": "Inactive", "ac50_um": None},
         ], "expected_verdict": "CONFLICTING_EXPERIMENTAL_EVIDENCE"},
        {"id": "LG-059", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "Agreement: Primary Active + Confirmatory Active -> CONFIRMED_ACTIVE",
         "records": [
             {"source": "pubchem_bioassay", "assay_id": "AID:894", "role": "primary_qhts", "outcome": "Active", "ac50_um": 1.8},
             {"source": "pubchem_bioassay", "assay_id": "AID:2429", "role": "confirmatory", "outcome": "Active", "ac50_um": 1.2},
         ], "expected_verdict": "CONFIRMED_ACTIVE"},
        {"id": "LG-060", "failure_class": "conflicting_evidence", "kind": "verdict",
         "name": "PDB Co-Crystal overrides noisy primary qHTS Inactive -> CONFIRMED_ACTIVE",
         "records": [
             {"source": "pubchem_bioassay", "assay_id": "AID:894", "role": "primary_qhts", "outcome": "Inactive", "ac50_um": None},
         ], "has_pdb_hit": True, "expected_verdict": "CONFIRMED_ACTIVE"},
        {"id": "LG-061", "failure_class": "conflicting_evidence", "kind": "design_invariant",
         "name": "Dataset builder rejects design with active CID also in clean_inactive_cids (O6-Benzylguanine trap)",
         "trap": "conflicting_cid", "expected_raises": True},
        {"id": "LG-062", "failure_class": "conflicting_evidence", "kind": "design_invariant",
         "name": "Dataset builder rejects design with active having ac50_um=None",
         "trap": "null_potency", "expected_raises": True},

        # =====================================================================
        # CLASS 7: Full Contextual Interference & Tested-Clean Channels (10 cases)
        # =====================================================================
        {"id": "LG-063", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 589 (4-MU UV) verified wavelength Ex 340 / Em 450 nm", "aid": 589, "must_contain": ["340", "450"]},
        {"id": "LG-064", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 593 (Fluorescein) verified wavelength Ex 480 / Em 540 nm", "aid": 593, "must_contain": ["480", "540"]},
        {"id": "LG-065", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 585 AmpC uses Nitrocefin Abs 480-490 nm (NOT 405 nm)", "aid": 585, "must_contain": ["480", "Nitrocefin"], "must_not_contain": ["405"]},
        {"id": "LG-066", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 485294 AmpC qHTS uses Nitrocefin Abs 480-490 nm (NOT 405 nm)", "aid": 485294, "must_contain": ["480", "Nitrocefin"], "must_not_contain": ["405"]},
        {"id": "LG-067", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 878 Redox H2O2 uses Phenol Red-HRP Abs 610 nm (NOT Amplex)", "aid": 878, "must_contain": ["610", "Phenol Red"], "must_not_contain": ["Amplex"]},
        {"id": "LG-068", "failure_class": "contextual_interference", "kind": "spec_check",
         "name": "AID 1030 ALDH1A1 classified SUSPECTED_FUNCTIONAL_CROSS_HIT at 360/450 nm", "aid": 1030, "must_contain": ["360", "450"], "expected_class": "SUSPECTED_FUNCTIONAL_CROSS_HIT"},
        {"id": "LG-069", "failure_class": "contextual_interference", "kind": "profile_sim",
         "name": "Pirfenidone-like profile separates UV clean Inactive (589/590) from visible Inconclusive (587/593) & ALDH1A1 (1030)",
         "aid_rows": [(589, "Inactive", None), (590, "Inactive", None), (587, "Inconclusive", None), (593, "Inconclusive", None), (1030, "Inconclusive", 35.5)],
         "expected_clean_aids": [589, 590], "expected_direct": 2, "expected_func": 1, "expected_det_shift": False},
        {"id": "LG-070", "failure_class": "contextual_interference", "kind": "profile_sim",
         "name": "AmpC detergent-shift colloidal aggregator detected (585 Active + 584 Inactive)",
         "aid_rows": [(585, "Active", 4.2), (584, "Inactive", None)],
         "expected_clean_aids": [584], "expected_direct": 1, "expected_func": 0, "expected_det_shift": True},
        {"id": "LG-071", "failure_class": "contextual_interference", "kind": "profile_sim",
         "name": "Detergent-resistant AmpC binder NOT flagged as colloidal aggregator (585 Active + 584 Active)",
         "aid_rows": [(585, "Active", 2.0), (584, "Active", 2.5)],
         "expected_clean_aids": [], "expected_direct": 2, "expected_func": 0, "expected_det_shift": False},
        {"id": "LG-072", "failure_class": "contextual_interference", "kind": "uncapped_cids",
         "name": "Interference queries ALL 16 single-API related CIDs without silent [:12] truncation",
         "n_related_cids": 16, "expected_checked": 16},

        # =====================================================================
        # CLASS 8: Partial API Outages, Cache-Poisoning Immunity & CoverageManifest (8 cases)
        # =====================================================================
        {"id": "LG-073", "failure_class": "outages_and_cache_immunity", "kind": "cache_poison",
         "name": "PubChem component 503 failure on Run 1 is NOT cached -> Run 2 still reports incomplete",
         "scenario": "pubchem_related_503"},
        {"id": "LG-074", "failure_class": "outages_and_cache_immunity", "kind": "cache_poison",
         "name": "ChEMBL hierarchy 503 on Run 1 is NOT cached -> recovers cleanly on Run 2 when 200",
         "scenario": "chembl_hier_503_then_200"},
        {"id": "LG-075", "failure_class": "outages_and_cache_immunity", "kind": "cache_poison",
         "name": "PubChem assaysummary 504 timeout is NOT cached -> complete=False persists",
         "scenario": "assaysummary_504"},
        {"id": "LG-076", "failure_class": "outages_and_cache_immunity", "kind": "coverage_truth",
         "name": "Empty pubchem_aids_checked omits 'pubchem_bioassay' from sources_searched",
         "scenario": "no_pubchem_aids"},
        {"id": "LG-077", "failure_class": "outages_and_cache_immunity", "kind": "coverage_truth",
         "name": "find_tested_analogs logs pagination cap in CoverageManifest.pagination_caps_hit",
         "scenario": "pagination_cap"},
        {"id": "LG-078", "failure_class": "outages_and_cache_immunity", "kind": "verdict",
         "name": "Zero records + failed query -> INCOMPLETE_COVERAGE (never UNTESTED!)",
         "complete": False, "expected_verdict": "INCOMPLETE_COVERAGE"},
        {"id": "LG-079", "failure_class": "outages_and_cache_immunity", "kind": "verdict",
         "name": "Zero records + complete=True -> GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
         "complete": True, "expected_verdict": "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES"},
        {"id": "LG-080", "failure_class": "outages_and_cache_immunity", "kind": "cli_mcp_e2e",
         "name": "CLI --json & MCP audit_compound_target preserve CONFLICTING_EXPERIMENTAL_EVIDENCE & CoverageManifest",
         "scenario": "cli_mcp_roundtrip"},

        # =====================================================================
        # CLASS 9: RCSB GraphQL HTTP-200 Errors & Pre-Cutoff PDB Recovery (6 cases)
        # =====================================================================
        {"id": "LG-081", "failure_class": "rcsb_graphql_and_pdb", "kind": "gql_error_200",
         "name": "RCSB GraphQL HTTP 200 with {'errors': [...]} triggers FailedQueryRecord and is NEVER cached"},
        {"id": "LG-082", "failure_class": "rcsb_graphql_and_pdb", "kind": "gql_valid",
         "name": "Valid RCSB GraphQL with SMILES_stereo recovers 8CVN (2023-03-01) and 8CWL (2023-03-08)"},
        {"id": "LG-083", "failure_class": "rcsb_graphql_and_pdb", "kind": "gql_fallback_smiles",
         "name": "RCSB GraphQL falls back to SMILES when SMILES_stereo is null"},
        {"id": "LG-084", "failure_class": "rcsb_graphql_and_pdb", "kind": "pdb_buffer_filter",
         "name": "Buffer/cofactor CCDs (NAD, NAI, IOD, EDO, GOL) excluded while SWL & RLD retained"},
        {"id": "LG-085", "failure_class": "rcsb_graphql_and_pdb", "kind": "pdb_cutoff_split",
         "name": "Pre-cutoff (<2023-06-01) captures 8CVN/8CWL while excluding 9PFL/9PFM/12YV"},
        {"id": "LG-086", "failure_class": "rcsb_graphql_and_pdb", "kind": "pdb_exact_hit",
         "name": "Exact PDB co-crystal match yields CONFIRMED_ACTIVE"},

        # =====================================================================
        # CLASS 10: Cross-Database Mirror Deduplication (6 cases)
        # =====================================================================
        {"id": "LG-087", "failure_class": "mirror_deduplication", "kind": "mirror",
         "name": "AID 894 Active + ChEMBL mirror CHEMBL1614038 -> flagged is_mirror_duplicate=True, active_records=1",
         "aids_checked": [894], "chembl_assay": "CHEMBL1614038", "chembl_desc": "PubChem BioAssay AID 894",
         "expected_mirror": True, "expected_mirror_of": "AID:894"},
        {"id": "LG-088", "failure_class": "mirror_deduplication", "kind": "mirror",
         "name": "AID 894 Inconclusive + ChEMBL mirror CHEMBL1614422 -> flagged is_mirror_duplicate=True",
         "aids_checked": [894], "chembl_assay": "CHEMBL1614422", "chembl_desc": "PubChem BioAssay AID 894",
         "expected_mirror": True, "expected_mirror_of": "AID:894"},
        {"id": "LG-089", "failure_class": "mirror_deduplication", "kind": "mirror",
         "name": "AID 894 Active + Independent ChEMBL literature assay -> is_mirror_duplicate=False (2 independent)",
         "aids_checked": [894], "chembl_assay": "CHEMBL3888123", "chembl_desc": "Inhibition of recombinant human 15-PGDH",
         "expected_mirror": False, "expected_mirror_of": None},
        {"id": "LG-090", "failure_class": "mirror_deduplication", "kind": "mirror",
         "name": "Generic 'PubChem BioAssay AID 504891' description when AID 504891 checked -> is_mirror_duplicate=True",
         "aids_checked": [504891], "chembl_assay": "CHEMBL1963831", "chembl_desc": "PubChem BioAssay data set AID 504891",
         "expected_mirror": True, "expected_mirror_of": "AID:504891"},
        {"id": "LG-091", "failure_class": "mirror_deduplication", "kind": "mirror",
         "name": "ChEMBL mirror preserved as non-duplicate when direct PubChem AID 894 was NOT checked",
         "aids_checked": [], "chembl_assay": "CHEMBL1614038", "chembl_desc": "PubChem BioAssay AID 894",
         "expected_mirror": False, "expected_mirror_of": "AID:894"},
        {"id": "LG-092", "failure_class": "mirror_deduplication", "kind": "mirror_verdict",
         "name": "Mirror duplicate cannot double-count primary qHTS Active as independent confirmatory confirmation",
         "expected_independent_active": 1, "expected_mirror_count": 1},
    ]

    payload = {
        "suite_name": "Litmus-Gold",
        "version": "0.2.1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "n_cases": len(cases),
        "n_real_hpgd_not_active_replay_records": len(real_hpgd_not_active),
        "failure_classes": sorted({c["failure_class"] for c in cases}),
        "cases": cases,
        "real_hpgd_not_active_records": real_hpgd_not_active,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Litmus-Gold] Wrote {len(cases)} curated cases + {len(real_hpgd_not_active)} real HPGD 'Not Active' replay rows -> {OUT_PATH}")
    return payload


if __name__ == "__main__":
    build_cases()
