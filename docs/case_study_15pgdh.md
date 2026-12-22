# Case Study: Human 15-PGDH (`P15428` / `HPGD`) Provenance & Interference Re-Audit

*Generated programmatically on `2026-12-21T17:36:02Z` from archived v0.4 JSON artifacts and live `litmus-bio` audits.*

## 1. Why 15-PGDH Motivated `litmus-bio`

Our initial structure-based repurposing screen against human 15-hydroxyprostaglandin dehydrogenase (`P15428`, `HPGD`) surfaced plausible oral candidates when filtered against ChEMBL alone—only for raw PubChem BioAssay (`AID 894`, Niesen et al. 2010, ~148k tested CIDs) to expose major provenance traps:

- **Database curation blindspot:** ChEMBL omits the vast majority of negative qHTS outcomes from `AID 894`. `Tacrine` (`CHEMBL95`, 7/7 Inactive up to 57.5 µM) and `Bupropion` (`CHEMBL894`, 4/4 Inactive up to 57.5 µM) appeared untested in ChEMBL while receiving high Boltz-2 scores.
- **Multi-API mixture pollution:** `4-Hexylresorcinol` (`CHEMBL443605`) shares a connectivity block with `Acrisorcin` (`CID 24144`), a fixed-dose 2-API mixture containing `4-hexylresorcinol` + `9-aminoacridine`. Without strict fragment quarantine, mixture bioactivity leaks onto the single API.
- **Stereochemistry ambiguity:** ChEMBL assigns `(R)-(+)-SW033291` to `CHEMBL4091103` (`LCYAYKSMOVLVRL-HHHXNRCGSA-N`) and the unspecified stereoisomer to `CHEMBL4061483` (`LCYAYKSMOVLVRL-UHFFFAOYSA-N`); conflating them silently drops chiral potency provenance.
- **Uncontextualized interference flags:** `Pirfenidone` (`CHEMBL1256391`) has two unresolved `Inconclusive` dose-response curves in `AID 894` (apparent `AC50` 22.4 µM and 35.5 µM, within human unbound exposure of 15–17 µM fed / ~29 µM fasted) plus an assay-artifact comment—requiring explicit separation of dedicated compound-only optical counter-screens (`NCGC AID 587–594`) from functional NADH dehydrogenase cross-hits (`ALDH1A1 AID 1030`).

## 2. Exact Archived Screening Funnel Counts (Computed Directly From Disk JSONs)

All counts below are computed programmatically from `data/benchmarks/phase4_repurposing_library_v04.json` and `data/benchmarks/phase4_repurposing_results_v04.json`:

| Funnel Stage | Exact Count | Source Field |
| :--- | ---: | :--- |
| Post-2010 ChEMBL clinical molecules fetched | 393 | `stats.post2010_fetched` |
| Clean organic pool after pre-filter | 1658 | `stats.clean_pool` |
| Non-drug / radioisotope / surfactant excluded | 13 | `stats.hygiene_excluded` |
| Safe clinical pool entering PubChem audit | 520 | `stats.safe_v04_pool` |
| Rejected via raw `AID 894` Inactive records | 208 | `stats.rejected_aid894_inactive` |
| Rejected as already confirmed active | 4 | `stats.rejected_confirmed_active` |
| Selected Phase 4 library (`len(candidates)`) | 160 | `phase4_repurposing_library_v04.json` |
| Stage-1 Holo `15-PGDH + NAD+` fast folds (`len(stage1_rows)`) | 112 | `{'PRIOR_INCONCLUSIVE_RESCUE': 17, 'GENUINELY_UNTESTED': 95}` |
| Stage-2 Holo `15-PGDH + NAD+` full confirmation folds (`len(confirmed_rows)`) | 15 | `{'PRIOR_INCONCLUSIVE_RESCUE': 5, 'GENUINELY_UNTESTED': 10}` |
| Confirmed rows passing `litmus-bio` nuclide/hygiene filter | 15 / 15 | `evaluate_chemical_hygiene` |
| Cross-SDR selectivity counter-folds (`HSD17B4` + `CBR1`) | 2 | `phase4_selectivity` |

## 3. Live `litmus-bio` Provenance & Contextual Interference Re-Audit (`P15428`)

| Compound | ChEMBL ID | Relationship / Quarantine | `litmus-bio` Verdict | Holo Boltz-2 (`prob` / `IC50` / strain) | Raw Evidence Counts | Contextual Interference Profile |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **(R)-(+)-SW033291** | `CHEMBL4091103` | EXACT_STEREO, STEREOISOMER_OR_RACEMATE (**2 mixtures quarantined**) | `CONFIRMED_ACTIVE` | `0.935` / `0.02 µM` / `9.2` kcal/mol | Act: 17, Inact: 0, Inc: 30, PDB: 0 | None in checked NIH/NCGC panels |
| **Pirfenidone** | `CHEMBL1256391` | EXACT_STEREO (**57 mixtures quarantined**) | `PRIOR_INCONCLUSIVE_UNRESOLVED` | `0.657` / `0.81 µM` / `2.7` kcal/mol | Act: 0, Inact: 0, Inc: 2, PDB: 0 | **2 direct**: AID 587 (optical_autofluorescence), AID 593 (optical_autofluorescence); **1 functional**: AID 1030 (functional_nadh_dehydrogenase); Clean Inactive in 12 ch (411, 584, 585, 588…) |
| **Toloxatone** | `CHEMBL18116` | No exact/salt target hits (**7 mixtures quarantined**) | `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES` | `0.641` / `0.83 µM` / `6.2` kcal/mol | Act: 0, Inact: 0, Inc: 0, PDB: 0 | None in checked NIH/NCGC panels |
| **Tertatolol** | `CHEMBL434200` | No exact/salt target hits (**5 mixtures quarantined**) | `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES` | `0.679` / `0.43 µM` / `5.9` kcal/mol | Act: 0, Inact: 0, Inc: 0, PDB: 0 | None in checked NIH/NCGC panels |
| **4-Hexylresorcinol** | `CHEMBL443605` | EXACT_STEREO (**117 mixtures quarantined**) | `KNOWN_INACTIVE` | `0.797` / `0.47 µM` / `9.9` kcal/mol | Act: 0, Inact: 2, Inc: 0, PDB: 0 | **1 direct**: AID 485294 (colloidal_aggregation_with_detergent); Clean Inactive in 8 ch (584, 585, 1030, 1379…) |
| **Nicoboxil** | `CHEMBL2105161` | No exact/salt target hits (**8 mixtures quarantined**) | `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES` | `0.708` / `0.60 µM` / `6.7` kcal/mol | Act: 0, Inact: 0, Inc: 0, PDB: 0 | None in checked NIH/NCGC panels |
| **Methylene Blue** | `CHEMBL191083` | EXACT_STEREO, SINGLE_API_SALT_OR_SOLVATE (**85 mixtures quarantined**) | `PRIOR_INCONCLUSIVE_UNRESOLVED` | `0.651` / `0.84 µM` / `0.6` kcal/mol | Act: 0, Inact: 1, Inc: 1, PDB: 0 | **3 direct**: AID 1379 (firefly_luciferase), AID 588342 (firefly_luciferase), AID 1379 (firefly_luciferase); **1 functional**: AID 1030 (functional_nadh_dehydrogenase); Clean Inactive in 7 ch (584, 585, 878, 1476…) |
| **Tacrine** | `CHEMBL95` | EXACT_STEREO, SINGLE_API_SALT_OR_SOLVATE (**81 mixtures quarantined**) | `KNOWN_INACTIVE` | `0.673` / `0.14 µM` / `0.1` kcal/mol | Act: 0, Inact: 7, Inc: 0, PDB: 0 | **4 direct**: AID 593 (optical_autofluorescence), AID 485294 (colloidal_aggregation_with_detergent), AID 593 (optical_autofluorescence) +1 more; **2 functional**: AID 1030 (functional_nadh_dehydrogenase), AID 1030 (functional_nadh_dehydrogenase); Clean Inactive in 16 ch (411, 584, 585, 587…) |
| **Bupropion** | `CHEMBL894` | SINGLE_API_SALT_OR_SOLVATE, STEREOISOMER_OR_RACEMATE (**66 mixtures quarantined**) | `KNOWN_INACTIVE` | `0.638` / `0.71 µM` / `4.8` kcal/mol | Act: 0, Inact: 4, Inc: 0, PDB: 0 | **3 direct**: AID 587 (optical_autofluorescence), AID 593 (optical_autofluorescence), AID 593 (optical_autofluorescence); **2 functional**: AID 1030 (functional_nadh_dehydrogenase), AID 1030 (functional_nadh_dehydrogenase); Clean Inactive in 16 ch (411, 584, 585, 588…) |

## 4. Key Audit Findings & Explicit `CoverageManifest` Notes

### (R)-(+)-SW033291 (`CHEMBL4091103` — `CONFIRMED_ACTIVE`)
- **Role:** Positive control (chiral active enantiomer)
- **Parent InChIKey:** `LCYAYKSMOVLVRL-HHHXNRCGSA-N` (PubChem CID `92272562`)
- **Rationale:** Confirmed active/bound across 17 independent confirmatory/literature record(s) and 0 PDB co-crystal(s).
- **Quarantined Multi-API Mixtures:** `2` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 157864543, CID 159233282`).
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Pirfenidone (`CHEMBL1256391` — `PRIOR_INCONCLUSIVE_UNRESOLVED`)
- **Role:** Prior inconclusive rescue; IPF drug
- **Parent InChIKey:** `ISWRGOKTTBVCFA-UHFFFAOYSA-N` (PubChem CID `40632`)
- **Rationale:** 2 inconclusive record(s) with zero confirmatory follow-up.
- **Quarantined Multi-API Mixtures:** `57` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 45375849, CID 73291784, CID 118917410, CID 122622919, CID 129079669, CID 135463430`).
- **Interference Context (preserved, never auto-deleted):** `2` direct counter-screen hit(s), `1` suspected functional cross-hit(s).
  - `AID 587` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 547 / Em 618 nm (Texas Red)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/587
  - `AID 593` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 480 / Em 540 nm (Fluorescein)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/593
  - `AID 1030` [`INCONCLUSIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Inconclusive`, AC50=`35.4813` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
- **Tested Clean (`Inactive`) Counter-Screen Channels (12):** AID 411 (Luminescence (ViewLux)), AID 584 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 585 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 588 (Ex 547 / Em 598 nm (Resorufin)), AID 589 (Ex 340 / Em 450 nm (4-MU UV)), AID 590 (Ex 340 / Em 450 nm (A350 UV)), AID 591 (Ex 480 / Em 540 nm (A488 green)), AID 592 (Ex 570 / Em 671 nm (A647 far-red))
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Toloxatone (`CHEMBL18116` — `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES`)
- **Role:** Untested reversible MAO-A inhibitor
- **Parent InChIKey:** `MXUNKHLAEDCYJL-UHFFFAOYSA-N` (PubChem CID `34521`)
- **Rationale:** Zero single-API activity or co-crystal records across all explicitly searched sources.
- **Quarantined Multi-API Mixtures:** `7` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 21127770, CID 70976853, CID 118609532, CID 157100245, CID 173122178, CID 173132049`).
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Tertatolol (`CHEMBL434200` — `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES`)
- **Role:** Untested beta-blocker
- **Parent InChIKey:** `HTWFXPCUFWKXOP-UHFFFAOYSA-N` (PubChem CID `36920`)
- **Rationale:** Zero single-API activity or co-crystal records across all explicitly searched sources.
- **Quarantined Multi-API Mixtures:** `5` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 127573, CID 67782652, CID 156266673, CID 173165685, CID 173705144`).
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### 4-Hexylresorcinol (`CHEMBL443605` — `KNOWN_INACTIVE`)
- **Role:** Topical antiseptic; multi-API Acrisorcin trap
- **Parent InChIKey:** `WFJIVOKAWHGMBH-UHFFFAOYSA-N` (PubChem CID `3610`)
- **Rationale:** Tested and confirmed inactive in 2 independent single-API record(s) (confirmatory_inactive=0).
- **Quarantined Multi-API Mixtures:** `117` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 24144, CID 9833319, CID 10312643, CID 10395294, CID 22568617, CID 66938437`).
- **Interference Context (preserved, never auto-deleted):** `1` direct counter-screen hit(s), `0` suspected functional cross-hit(s).
  - `AID 485294` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `colloidal_aggregation_with_detergent`]: outcome=`Inconclusive`, AC50=`3.1623` µM, wavelength=`Abs 480-490 nm (Nitrocefin / AmpC qHTS)`, detergent=`0.01% Triton X-100` — https://pubchem.ncbi.nlm.nih.gov/bioassay/485294
- **Tested Clean (`Inactive`) Counter-Screen Channels (8):** AID 584 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 585 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 1030 (Ex 360 / Em 450 nm (ALDH1A1 NADH)), AID 1379 (Luminescence (Kinase-Glo)), AID 1476 (Ex 360 / Em 450 nm (Cruzain AMC)), AID 1478 (Ex 360 / Em 450 nm (Cruzain AMC)), AID 485341 (Abs 480-490 nm (Nitrocefin / AmpC qHTS)), AID 588342 (Luminescence (purified P. pyralis))
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Nicoboxil (`CHEMBL2105161` — `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES`)
- **Role:** Topical rubefacient ester
- **Parent InChIKey:** `IZJRISIINLJVBU-UHFFFAOYSA-N` (PubChem CID `14866`)
- **Rationale:** Zero single-API activity or co-crystal records across all explicitly searched sources.
- **Quarantined Multi-API Mixtures:** `8` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 192072, CID 193443, CID 44144829, CID 50987659, CID 69946209, CID 89542483`).
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Methylene Blue (`CHEMBL191083` — `PRIOR_INCONCLUSIVE_UNRESOLVED`)
- **Role:** Redox-active dye; interference stress test
- **Parent InChIKey:** `RBTBFTRPCNLSDE-UHFFFAOYSA-N` (PubChem CID `4139`)
- **Rationale:** 1 inconclusive record(s) with zero confirmatory follow-up.
- **Quarantined Multi-API Mixtures:** `85` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 11679141, CID 11786557, CID 14573707, CID 16211426, CID 16218618, CID 19756800`).
- **Interference Context (preserved, never auto-deleted):** `3` direct counter-screen hit(s), `1` suspected functional cross-hit(s).
  - `AID 1379` [`ACTIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `firefly_luciferase`]: outcome=`Active`, AC50=`12.5893` µM, wavelength=`Luminescence (Kinase-Glo)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1379
  - `AID 588342` [`ACTIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `firefly_luciferase`]: outcome=`Active`, AC50=`15.1014` µM, wavelength=`Luminescence (purified P. pyralis)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/588342
  - `AID 1030` [`ACTIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Active`, AC50=`6.3096` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
  - `AID 1379` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `firefly_luciferase`]: outcome=`Inconclusive`, AC50=`10.0` µM, wavelength=`Luminescence (Kinase-Glo)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1379
- **Tested Clean (`Inactive`) Counter-Screen Channels (7):** AID 584 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 585 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 878 (Abs 610 nm (Phenol Red-HRP / DTT)), AID 1476 (Ex 360 / Em 450 nm (Cruzain AMC)), AID 1478 (Ex 360 / Em 450 nm (Cruzain AMC)), AID 485294 (Abs 480-490 nm (Nitrocefin / AmpC qHTS)), AID 485341 (Abs 480-490 nm (Nitrocefin / AmpC qHTS))
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Tacrine (`CHEMBL95` — `KNOWN_INACTIVE`)
- **Role:** Known AID 894 inactive (7/7); Boltz-2 false positive
- **Parent InChIKey:** `YLJREFDVOIBQDA-UHFFFAOYSA-N` (PubChem CID `1935`)
- **Rationale:** Tested and confirmed inactive in 7 independent single-API record(s) (confirmatory_inactive=0).
- **Quarantined Multi-API Mixtures:** `81` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 370558, CID 3095481, CID 6610725, CID 6611742, CID 9819907, CID 9824144`).
- **Interference Context (preserved, never auto-deleted):** `4` direct counter-screen hit(s), `2` suspected functional cross-hit(s).
  - `AID 593` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 480 / Em 540 nm (Fluorescein)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/593
  - `AID 1030` [`INCONCLUSIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Inconclusive`, AC50=`19.9526` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
  - `AID 1030` [`INCONCLUSIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Inconclusive`, AC50=`28.1838` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
  - `AID 485294` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `colloidal_aggregation_with_detergent`]: outcome=`Inconclusive`, AC50=`14.1254` µM, wavelength=`Abs 480-490 nm (Nitrocefin / AmpC qHTS)`, detergent=`0.01% Triton X-100` — https://pubchem.ncbi.nlm.nih.gov/bioassay/485294
  - `AID 593` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 480 / Em 540 nm (Fluorescein)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/593
  - `AID 485294` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `colloidal_aggregation_with_detergent`]: outcome=`Inconclusive`, AC50=`2.8184` µM, wavelength=`Abs 480-490 nm (Nitrocefin / AmpC qHTS)`, detergent=`0.01% Triton X-100` — https://pubchem.ncbi.nlm.nih.gov/bioassay/485294
- **Tested Clean (`Inactive`) Counter-Screen Channels (16):** AID 411 (Luminescence (ViewLux)), AID 584 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 585 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 587 (Ex 547 / Em 618 nm (Texas Red)), AID 588 (Ex 547 / Em 598 nm (Resorufin)), AID 589 (Ex 340 / Em 450 nm (4-MU UV)), AID 590 (Ex 340 / Em 450 nm (A350 UV)), AID 591 (Ex 480 / Em 540 nm (A488 green))
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

### Bupropion (`CHEMBL894` — `KNOWN_INACTIVE`)
- **Role:** Known AID 894 inactive (4/4 via salt/base resolution)
- **Parent InChIKey:** `SNPPWIUOZRMYNY-UHFFFAOYSA-N` (PubChem CID `444`)
- **Rationale:** Tested and confirmed inactive in 4 independent single-API record(s) (confirmatory_inactive=0).
- **Quarantined Multi-API Mixtures:** `66` sibling mixture CIDs strictly excluded from single-API evidence (sample: `CID 9829703, CID 9890053, CID 9893838, CID 9936082, CID 9953177, CID 11248896`).
- **Interference Context (preserved, never auto-deleted):** `3` direct counter-screen hit(s), `2` suspected functional cross-hit(s).
  - `AID 1030` [`INCONCLUSIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Inconclusive`, AC50=`25.1189` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
  - `AID 587` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 547 / Em 618 nm (Texas Red)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/587
  - `AID 593` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 480 / Em 540 nm (Fluorescein)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/593
  - `AID 593` [`INCONCLUSIVE_INTERFERENCE` / `DIRECT_COUNTER_SCREEN` / `optical_autofluorescence`]: outcome=`Inconclusive`, AC50=`None` µM, wavelength=`Ex 480 / Em 540 nm (Fluorescein)`, detergent=`none` — https://pubchem.ncbi.nlm.nih.gov/bioassay/593
  - `AID 1030` [`INCONCLUSIVE_INTERFERENCE` / `SUSPECTED_FUNCTIONAL_CROSS_HIT` / `functional_nadh_dehydrogenase`]: outcome=`Inconclusive`, AC50=`11.2202` µM, wavelength=`Ex 360 / Em 450 nm (ALDH1A1 NADH)`, detergent=`0.01% Tween-20` — https://pubchem.ncbi.nlm.nih.gov/bioassay/1030
- **Tested Clean (`Inactive`) Counter-Screen Channels (16):** AID 411 (Luminescence (ViewLux)), AID 584 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 585 (Abs 480-490 nm (Nitrocefin / AmpC)), AID 588 (Ex 547 / Em 598 nm (Resorufin)), AID 589 (Ex 340 / Em 450 nm (4-MU UV)), AID 590 (Ex 340 / Em 450 nm (A350 UV)), AID 591 (Ex 480 / Em 540 nm (A488 green)), AID 592 (Ex 570 / Em 671 nm (A647 far-red))
- **CoverageManifest:** sources=`['pubchem_bioassay', 'chembl', 'rcsb_pdb', 'pubchem_counter_screens']`, PubChem AIDs=`[894, 2427, 2429]`, ChEMBL targets=`['CHEMBL1293255', 'CHEMBL5164']`, PDB entries=`7`, complete=`True`, failed_queries=`0`

## 5. Wet-Lab Follow-Up

Because `Pirfenidone` (`CHEMBL1256391`) remains `PRIOR_INCONCLUSIVE_UNRESOLVED` in `AID 894` with apparent potency (`22.4–35.5 µM`) overlapping unbound human clinical exposure (`15–17 µM` fed, `~29 µM` fasted), and `Toloxatone` (`CHEMBL18116`) remains `GENUINELY_UNTESTED_IN_SEARCHED_SOURCES`, the only defensible next step is an orthogonal non-optical enzymatic measurement. See [`docs/cro_rfq_pirfenidone_15pgdh.md`](./cro_rfq_pirfenidone_15pgdh.md) for the 1-page LC-MS/MS `15-keto-PGE2` RFQ using `(R)-(+)-SW033291` (`CHEMBL4091103`) as positive control and `Tacrine HCl` as negative control.
