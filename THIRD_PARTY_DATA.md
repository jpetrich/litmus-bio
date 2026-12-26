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
