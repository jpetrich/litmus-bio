# Third-Party Data & Software Attributions

`litmus-bio` aggregates experimental provenance records, structural coordinates, and benchmark labels exclusively from publicly accessible scientific databases. Users redistributing bundled benchmark JSON artifacts or derived datasets must preserve the upstream database attributions and license terms below.

## Upstream Scientific Databases

| Resource | Maintainer | License / Terms | Usage in `litmus-bio` |
|---|---|---|---|
| **ChEMBL** (`ebi.ac.uk/chembl`) | EMBL-EBI | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | Single-protein bioactivity measurements, molecule hierarchy, assay descriptions, and curated benchmark pairs. Derived datasets redistributing ChEMBL annotations remain subject to CC BY-SA 3.0 share-alike terms. |
| **PubChem & PubChem BioAssay** (`pubchem.ncbi.nlm.nih.gov`) | NCBI / NIH (U.S. Government) + Third-Party Depositors | U.S. Gov. Public Domain (17 U.S.C. § 105) for NCBI/NIH compilation; third-party depositor records remain subject to their respective depositor terms/copyrights (see NCBI PubChem Data Usage policies) | Primary qHTS and confirmatory dose-response assays (e.g., AID 894, 2427, 2429, 893, 504332, 504339, 504536, 624308, 1347041), NIH/NCGC counter-screen panels, and compound-salt/mixture resolution. |
| **RCSB PDB** (`rcsb.org`) | Worldwide Protein Data Bank (wwPDB) | [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) | Experimental co-crystal ligands, release dates (Boltz-2 temporal cutoff stratification), and deposited mmCIF coordinates for heavy-atom chain-contact verification. |
| **UniProtKB** (`uniprot.org`) | UniProt Consortium | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Canonical human protein sequences, domain boundaries, gene symbols, RefSeq/PDB cross-references, and target annotation conflict verification. |
| **BindingDB** (`bindingdb.org`) | Skaggs School of Pharmacy & Pharmaceutical Sciences, UC San Diego (Liu et al., *Nucleic Acids Res.* 2025) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for BindingDB-curated records; third-party/ChEMBL-mirrored rows retain upstream depositor/source terms | Target-centric protein-ligand affinity records (`Ki`, `Kd`, `IC50`, `EC50`) and curated US Patent SAR datasets queried strictly by UniProt accession and matched locally via RDKit. |

## Third-Party Modeling & Cheminformatics Dependencies

- **Boltz-2** (MIT License): Executed in an optional isolated environment for local structure-based co-folding benchmarks; not bundled in the `litmus-bio` wheel.
- **RDKit** (BSD 3-Clause), **gemmi** (MPL 2.0), **scikit-learn** & **SciPy** (BSD 3-Clause), **Pydantic** & **httpx** & **Typer** (MIT / BSD).

## Literature & Cell-Line Provenance Sources (`litmus audit-lit`)

| Resource | Maintainer | License / Terms | Usage in `litmus-bio` |
|---|---|---|---|
| **Crossref REST API & Crossmark** (`api.crossref.org`) | Crossref | Public / [CC0 1.0](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) bibliographic metadata | Resolution of publication metadata, publisher errata/corrections, expressions of concern, and Crossmark update notices by DOI. |
| **Retraction Watch Database via Crossref** | Center for Scientific Integrity & Crossref | Open public bibliographic dataset distributed via Crossref REST API (`source: "retraction-watch"`) | Upstream retraction and expression-of-concern status metadata on DOIs backing biological assays and crystal structures. |
| **PubPeer** (`pubpeer.com`) | The PubPeer Foundation | PubPeer API Terms of Service (requires user-configured `LITMUS_PUBPEER_DEVKEY`; queried dynamically, never redistributed) | Post-publication peer-commentary thread counts and links for DOIs and PMIDs (`lit_pubpeer_v1` short-TTL local cache). |
| **Europe PMC** (`ebi.ac.uk/europepmc`) | EMBL-EBI | Public REST metadata; open-access JATS XML/PDF articles retain their individual publisher/author Creative Commons licenses | PMID-to-DOI identifier resolution and opt-in open-access full-text retrieval when `--deep-forensics` is explicitly requested. |
| **Cellosaurus Problematic Cell Lines Snapshot** (`litmus_bio/_bundled_data/iclac_register.json`) | Cellosaurus — SIB Swiss Institute of Bioinformatics (Bairoch, *J. Biomol. Tech.* 2018; `cellosaurus.org`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Bundled compact snapshot (`register_version: "Cellosaurus-57.0"`, `snapshot_date: "2026-10-22"`) of problematic (misidentified/contaminated) cell lines, `CVCL_*` accessions, source-stated `ICLAC-*` registration IDs, and ChEMBL-verified `cell_chembl_id` mappings. Users may also supply their own local register file via `--iclac-path` (without bundling CC BY-NC-ND ICLAC text in `litmus-bio`). |

- **Optional External Forensic Screeners (`--deep-forensics`)**: `rngdetect` (`The-Metascience-Observatory/metascience-observatory-rng-detector`) and `figure-screen` (`CHandmer/figure-screen`) are optional external command-line tools invoked in isolated subprocesses only when installed separately by the user; neither tool is bundled in the `litmus-bio` wheel.

## Patent Prior-Art Corpus Sources

- **SureChEMBL** (`surechembl.org`, EMBL-EBI; Papadatos et al., *Nucleic Acids Res.* 2016): Open patent chemistry corpus and REST API provided by EMBL-EBI under the [EMBL-EBI Terms of Use](https://www.ebi.ac.uk/about/terms-of-use) and Creative Commons / Open Data attribution terms. Queried for automated chemical structure extraction from patent literature and document bibliographic metadata (`PatentPriorArtReport`; informational prior-art signal only, not a legal freedom-to-operate opinion).
- **PubChem Patent Cross-References** (`pubchem.ncbi.nlm.nih.gov`): NCBI / NIH PUG-REST `PatentID` cross-reference index (U.S. Government Public Domain compilation under 17 U.S.C. § 105; underlying patent publications remain subject to their respective national and regional patent office terms). Used as a corroborating and fallback patent identifier index alongside SureChEMBL.

## Medicinal-Chemistry, Selectivity & Commercial Vendor Catalog Attributions

- **Ertl & Schuffenhauer Synthetic Accessibility (`SA Score`):** Computed locally via RDKit `Contrib/SA_Score` (Ertl & Schuffenhauer, *J. Cheminform.* 2009, 1:8; Copyright (c) 2013 Novartis Institutes for BioMedical Research Inc., BSD 3-Clause License).
- **Heuristic Structural Alert Catalogs:** Evaluated locally via RDKit `FilterCatalog` rulesets (`PAINS` A/B/C: Baell & Holloway, *J. Med. Chem.* 2010; `Brenk`: Brenk et al., *ChemMedChem* 2008; `NIH`: Jadhav et al., *J. Med. Chem.* 2009) and curated Lilly-inspired non-warhead structural demerits (Bruns & Watson, *J. Med. Chem.* 2012).
- **ChEMBL Cross-Target Selectivity & UniProt Protein Families:** Off-target human `SINGLE PROTEIN` bioactivity profiles and safety pharmacology hits are queried from ChEMBL (`ebi.ac.uk/chembl`, CC BY-SA 3.0) and cross-referenced with UniProtKB / InterPro family annotations (`uniprot.org`, CC BY 4.0).
- **PubChem Vendor Cross-References (`xrefs/SourceName`):** Commercial and make-on-demand supplier presence is queried via NCBI PubChem PUG-REST (U.S. Gov. Public Domain compilation; third-party depositor catalog names and records remain subject to individual supplier terms and do not guarantee real-time stock, salt form, purity, or enantiomeric excess).
