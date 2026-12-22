# `litmus-bio` Three-Regime Model Discrimination Benchmark

*Generated programmatically on `2026-12-22 15:39 UTC` from `3` target benchmark artifact(s) in `data/benchmarks/litmus_benchmarks/`. Every metric reports 95% confidence intervals (stratified bootstrap for ranking/correlation metrics; exact Clopper-Pearson for proportions; paired stratified bootstrap for `Delta-AUC`).*

## Protocol Summary

1. **Regime A (Property-Matched, Scaffold-Distinct):** Confirmed single-API actives vs clean primary-screen Curve-Class-4 inactives (`|Delta MW| <= 20 Da`, `|Delta cLogP| <= 0.75`, matched pH 7.4 charge, pairwise `Tanimoto < 0.35`). Univariate `MW` and `cLogP` ROC-AUCs are strictly verified in `[0.47, 0.55]` prior to folding so models cannot cheat via molecular weight or lipophilicity bias.
2. **Regime B (Experimental Activity Cliffs / MMPs):** Matched molecular pairs (`Morgan r=2 Tanimoto >= 0.50`) where one analog is a confirmed active and its close structural neighbor is a confirmed primary-screen inactive (`Curve Class 4`). Tests whether 3D structure captures real SAR cliffs rather than coarse scaffold matching.
3. **Regime C (Holo vs Apo Paired Ablation + Potency Correlation):** Paired co-folding with vs without physiological cofactor (`NAD+`, `ADP/Mg2+`, etc.) plus Spearman `rho` against measured confirmatory `AC50`/`IC50` values across confirmed actives.
4. **Baselines & Leakage Controls:** Strict zero-leakage 5-fold Bemis-Murcko scaffold-split `ECFP4` (`LogisticRegression` + `1-NN/5-NN Tanimoto`) baselines, plus RCSB PDB pre-cutoff (`< 2023-06-01`) ligand Tanimoto stratification (`novel < 0.40` vs `PDB-similar >= 0.40`).

## Cross-Target Summary Table (Regime A — Property-Matched, Scaffold-Distinct)

| Target (UniProt) | Family / State | N (Act:Inact) | `MW` / `cLogP` Null AUC | Boltz-2 `prob` ROC-AUC [95% CI] | Boltz-2 `prob` PR-AUC [95% CI] | Boltz-2 `EF10%` [95% CI] | `ECFP4-LR` Scaffold-CV AUC [95% CI] | `Delta AUC` (Boltz - ECFP4) | Novel-Scaffold (`PDB < 0.40`) AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **15-PGDH (HPGD)** (`P15428`) | Short-chain dehydrogenase/reductase (SDR) (Holo (+NAD+)) | `30:59` | `0.500` / `0.503` | `0.857` [0.754, 0.944] | `0.843` [0.741, 0.931] | `2.97` [2.97, 2.97] | `0.764` [0.642, 0.872] | `+0.095` [-0.048, +0.243] (p=0.1960) | `0.857` [0.754, 0.944] |
| **HSD17B4 (17b-HSD4 SDR)** (`P51659`) | Short-chain dehydrogenase/reductase (SDR) (Holo (+NAD+)) | `25:50` | `0.497` / `0.506` | `0.818` [0.690, 0.922] | `0.768` [0.633, 0.892] | `2.62` [1.88, 3.00] | `0.726` [0.598, 0.843] | `+0.091` [-0.034, +0.229] (p=0.1720) | `0.818` [0.690, 0.922] |
| **PIN1 (Source-Deconfounded v0.3)** (`Q13526`) | Peptidyl-prolyl isomerase (PPIase / WW + catalytic domain) (Apo (no nucleotide cofactor)) | `15:30` | `0.504` / `0.489` | `0.676` [0.487, 0.847] | `0.645` [0.464, 0.828] | `2.40` [1.20, 3.00] | `0.491` [0.313, 0.662] | `+0.184` [+0.020, +0.351] (p=0.0280) | `0.714` [0.533, 0.873] |

## Regime B (Activity Cliffs) & Regime C (Holo vs Apo & Potency) Summary

| Target (UniProt) | Regime B: MMP Pairwise Acc (`prob`) [95% CI] | Regime B: Wilcoxon `p` | Regime C: Holo vs Apo `Delta AUC` [95% CI] | Regime C: `pAC50` vs `affinity_pred_value` Spearman `rho` [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **15-PGDH (HPGD)** (`P15428`) | `18/20` (90.0%, [68.3%, 98.8%]) | `1.0e-05` | `+0.018` [-0.102, +0.151] (p=0.8400) | `0.102` [-0.244, 0.425] |
| **HSD17B4 (17b-HSD4 SDR)** (`P51659`) | `8/15` (53.3%, [26.6%, 78.7%]) | `0.2293` | `-0.042` [-0.243, +0.167] (p=0.7090) | `-0.575` [-0.818, -0.217] |
| **PIN1 (Source-Deconfounded v0.3)** (`Q13526`) | `14/16` (87.5%, [61.7%, 98.5%]) | `0.0017` | — | `0.350` [-0.447, 0.896] |

---

## Target Detail: 15-PGDH (HPGD) (`P15428` — `15-pgdh-holo`)

- **Protein family:** Short-chain dehydrogenase/reductase (SDR) (`266 AA`, domain `Full catalytic domain (1-266)`, cofactor `Holo (+NAD+)`)
- **Ground-truth sources:** PubChem AID 2427 (DSF) + AID 2429 (confirmatory) + ChEMBL P15428 actives vs AID 894 Curve-Class-4 inactives
- **Boltz-2 execution:** preset `full` (`--use_potentials`), median wall clock `146.3 s/fold`, cached reuse `84` / fresh MPS folds `79`

### Regime A — Feature & Baseline Breakdown

| Scorer | ROC-AUC [95% CI] | PR-AUC [95% CI] | EF10% [95% CI] |
| :--- | :---: | :---: | :---: |
| Boltz-2 `affinity_probability_binary` | `0.857` [0.754, 0.944] | `0.843` [0.741, 0.931] | `2.97` [2.97, 2.97] |
| Boltz-2 `-affinity_pred_value` (`-log10 µM`) | `0.755` [0.633, 0.863] | `0.668` [0.535, 0.809] | `2.31` [1.32, 2.97] |
| Boltz-2 `ipTM` | `0.745` [0.618, 0.860] | `0.710` [0.580, 0.833] | `2.64` [1.98, 2.97] |
| Boltz-2 `ligand_pLDDT` | `0.594` [0.462, 0.718] | `0.441` [0.345, 0.609] | `1.65` [0.66, 2.64] |
| MMFF94s `-strain_global_kcal` | `0.646` [0.505, 0.764] | `0.543` [0.409, 0.694] | `1.98` [0.99, 2.97] |
| RDKit Angle-Typed Active-Site H-Bonds | `0.568` [0.447, 0.691] | `0.398` [0.325, 0.514] | `1.65` [0.66, 2.64] |
| Scaffold-CV `ECFP4` LogisticRegression (5-fold) | `0.764` [0.642, 0.872] | `0.719` [0.599, 0.838] | `3.00` [2.00, 3.00] |
| Scaffold-CV `ECFP4` 1-NN Tanimoto (5-fold) | `0.787` [0.676, 0.885] | `0.722` [0.590, 0.839] | `3.00` [2.00, 3.00] |
| Scaffold-CV `ECFP4` 5-NN Tanimoto (5-fold) | `0.736` [0.623, 0.843] | `0.673` [0.546, 0.801] | `3.00` [2.00, 3.00] |

- **Property Null Checks:** `mw`=`0.500` [0.376, 0.634], `clogp`=`0.503` [0.379, 0.628], `tpsa`=`0.472` [0.334, 0.623], `hbd`=`0.463` [0.339, 0.592], `hba`=`0.448` [0.319, 0.583], `rotb`=`0.347` [0.227, 0.474]
- **PDB Pre-Cutoff (`< 2023-06-01`) Training-Overlap Stratification** (`2` pre-cutoff PDB ligands): Novel (`max Tanimoto < 0.4`, n=90, 30:60): ROC-AUC `0.857` [0.754, 0.944] | PDB-Similar (`>= 0.4`, n=0, 0:0): ROC-AUC —
- **Out-of-Sample Subset (excluding `10` prior v0.3/v0.4 calibration compounds; remaining `20:60`):** Boltz-2 `prob` ROC-AUC = `0.865` [0.738, 0.966], PR-AUC = `0.829` [0.694, 0.944], EF10% = `3.95` [3.95, 3.95] vs Scaffold-CV `ECFP4-LR` ROC-AUC = `0.776` [0.630, 0.904]

#### Top-K Purchasing Overlap: Boltz-2 `prob` vs Scaffold-CV `ECFP4-LR`

| Top-K | Boltz-2 Hits (Precision [95% CI]) | `ECFP4-LR` Hits (Precision [95% CI]) | Top-K Jaccard | Shared Hits | Boltz-Only Hits | ECFP4-Only Hits | Rank-Fusion Hits |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K=10` | `10/10` (100.0%, [69.2%, 100.0%]) | `10/10` (100.0%, [69.2%, 100.0%]) | `0.538` | `7` | **`3`** | `3` | **`10`** |
| `K=15` | `15/15` (100.0%, [78.2%, 100.0%]) | `11/15` (73.3%, [44.9%, 92.2%]) | `0.429` | `9` | **`6`** | `2` | **`15`** |
| `K=20` | `17/20` (85.0%, [62.1%, 96.8%]) | `13/20` (65.0%, [40.8%, 84.6%]) | `0.333` | `10` | **`7`** | `3` | **`18`** |

### Regime B — Structurally Similar Activity Cliffs (MMPs)

- **Pairs evaluated:** `20` (`Morgan r=2 Tanimoto >= 0.50`)
- **`affinity_probability_binary` pairwise win rate:** `18/20` (90.0%, [68.3%, 98.8%]), mean `Delta prob` = `0.2824`, Wilcoxon `p` = `1.0e-05`
- **`-affinity_pred_value` pairwise win rate:** `18/20` (90.0%, [68.3%, 98.8%]), mean `Delta(-log10 µM)` = `0.7266`, Wilcoxon `p` = `0.0001`

### Regime C — Holo vs Apo Paired Ablation & Potency Correlation

- **Holo ROC-AUC (`prob`):** `0.960` [0.867, 1.000] vs **Apo ROC-AUC (`prob`):** `0.942` [0.822, 1.000] -> Paired `Delta AUC` = `+0.018` [-0.102, +0.151] (p=0.8400)
- **Potency Correlation (measured `log10(AC50 µM)` vs Boltz `affinity_pred_value`):** Spearman `rho` = `0.102` [-0.244, 0.425] (n=`35`)
- **Potency Correlation (measured `pAC50` vs Boltz `affinity_probability_binary`):** Spearman `rho` = `0.307` [0.013, 0.556]


---

## Target Detail: HSD17B4 (17b-HSD4 SDR) (`P51659` — `hsd17b4-sdr-holo`)

- **Protein family:** Short-chain dehydrogenase/reductase (SDR) (`305 AA`, domain `SDR catalytic domain (1-305)`, cofactor `Holo (+NAD+)`)
- **Ground-truth sources:** ChEMBL CHEMBL5814 + PubChem AID 893 potent actives (<=5 uM) vs AID 893 Curve-Class-4 inactives
- **Boltz-2 execution:** preset `full` (`--use_potentials`), median wall clock `166.3 s/fold`, cached reuse `0` / fresh MPS folds `130`

### Target Annotation Conflict Warning (Automated Audit)

> **[HIGH] `AID:893`:** PubChem AID 893 is titled 'qHTS Assay for Inhibitors of HSD17B4, hydroxysteroid (17-beta) dehydrogenase 4' (requested P51659), but its deposited protein accession (2O23_B) resolves to ERAB (Q99714) rather than P51659. Do not treat AID records as unambiguous evidence for the requested target without verification.

### Regime A — Feature & Baseline Breakdown

| Scorer | ROC-AUC [95% CI] | PR-AUC [95% CI] | EF10% [95% CI] |
| :--- | :---: | :---: | :---: |
| Boltz-2 `affinity_probability_binary` | `0.818` [0.690, 0.922] | `0.768` [0.633, 0.892] | `2.62` [1.88, 3.00] |
| Boltz-2 `-affinity_pred_value` (`-log10 µM`) | `0.702` [0.558, 0.832] | `0.628` [0.483, 0.779] | `2.25` [1.12, 3.00] |
| Boltz-2 `ipTM` | `0.340` [0.212, 0.483] | `0.267` [0.234, 0.366] | `0.38` [0.00, 1.12] |
| Boltz-2 `ligand_pLDDT` | `0.366` [0.234, 0.513] | `0.280` [0.241, 0.400] | `0.38` [0.00, 1.50] |
| MMFF94s `-strain_global_kcal` | `0.553` [0.396, 0.704] | `0.443` [0.330, 0.629] | `1.12` [0.00, 2.25] |
| RDKit Angle-Typed Active-Site H-Bonds | `0.495` [0.367, 0.631] | `0.340` [0.285, 0.445] | `2.25` [0.75, 3.00] |
| Scaffold-CV `ECFP4` LogisticRegression (5-fold) | `0.726` [0.598, 0.843] | `0.548` [0.426, 0.754] | `1.88` [0.75, 2.62] |
| Scaffold-CV `ECFP4` 1-NN Tanimoto (5-fold) | `0.575` [0.437, 0.716] | `0.480` [0.354, 0.648] | `1.50` [0.75, 2.62] |
| Scaffold-CV `ECFP4` 5-NN Tanimoto (5-fold) | `0.567` [0.431, 0.698] | `0.400` [0.321, 0.574] | `1.50` [0.38, 2.25] |

- **Property Null Checks:** `mw`=`0.497` [0.361, 0.634], `clogp`=`0.506` [0.367, 0.639], `tpsa`=`0.550` [0.404, 0.690], `hbd`=`0.510` [0.382, 0.652], `hba`=`0.529` [0.395, 0.664], `rotb`=`0.390` [0.256, 0.538]
- **PDB Pre-Cutoff (`< 2023-06-01`) Training-Overlap Stratification** (`3` pre-cutoff PDB ligands): Novel (`max Tanimoto < 0.4`, n=75, 25:50): ROC-AUC `0.818` [0.690, 0.922] | PDB-Similar (`>= 0.4`, n=0, 0:0): ROC-AUC —

#### Top-K Purchasing Overlap: Boltz-2 `prob` vs Scaffold-CV `ECFP4-LR`

| Top-K | Boltz-2 Hits (Precision [95% CI]) | `ECFP4-LR` Hits (Precision [95% CI]) | Top-K Jaccard | Shared Hits | Boltz-Only Hits | ECFP4-Only Hits | Rank-Fusion Hits |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K=10` | `9/10` (90.0%, [55.5%, 99.8%]) | `6/10` (60.0%, [26.2%, 87.8%]) | `0.250` | `3` | **`6`** | `3` | **`7`** |
| `K=15` | `13/15` (86.7%, [59.5%, 98.3%]) | `8/15` (53.3%, [26.6%, 78.7%]) | `0.250` | `4` | **`9`** | `4` | **`11`** |
| `K=20` | `13/20` (65.0%, [40.8%, 84.6%]) | `11/20` (55.0%, [31.5%, 76.9%]) | `0.333` | `6` | **`7`** | `5` | **`15`** |

### Regime B — Structurally Similar Activity Cliffs (MMPs)

- **Pairs evaluated:** `15` (`Morgan r=2 Tanimoto >= 0.50`)
- **`affinity_probability_binary` pairwise win rate:** `8/15` (53.3%, [26.6%, 78.7%]), mean `Delta prob` = `0.0546`, Wilcoxon `p` = `0.2293`
- **`-affinity_pred_value` pairwise win rate:** `9/15` (60.0%, [32.3%, 83.7%]), mean `Delta(-log10 µM)` = `0.0464`, Wilcoxon `p` = `0.8040`

### Regime C — Holo vs Apo Paired Ablation & Potency Correlation

- **Holo ROC-AUC (`prob`):** `0.812` [0.583, 1.000] vs **Apo ROC-AUC (`prob`):** `0.854` [0.667, 0.986] -> Paired `Delta AUC` = `-0.042` [-0.243, +0.167] (p=0.7090)
- **Potency Correlation (measured `log10(AC50 µM)` vs Boltz `affinity_pred_value`):** Spearman `rho` = `-0.575` [-0.818, -0.217] (n=`25`)
- **Potency Correlation (measured `pAC50` vs Boltz `affinity_probability_binary`):** Spearman `rho` = `-0.325` [-0.698, 0.088]


---

## Target Detail: PIN1 (Source-Deconfounded v0.3) (`Q13526` — `pin1-apo`)

- **Protein family:** Peptidyl-prolyl isomerase (PPIase / WW + catalytic domain) (`163 AA`, domain `Full-length 1-163 (WW + PPIase)`, cofactor `Apo (no nucleotide cofactor)`)
- **Ground-truth sources:** Strict same-source matching: qHTS actives (AID 504536/504891) matched 1:2 ONLY to AID 504536/504891 clean Curve-Class-4 inactives; non-covalent WT human ChEMBL CHEMBL2288 med-chem actives matched 1:2 ONLY to CHEMBL2288 med-chem tested inactives. Cys113 covalent electrophiles separated into `covalent_subset`.
- **Boltz-2 execution:** preset `full` (`--use_potentials`), median wall clock `None s/fold`, cached reuse `103` / fresh MPS folds `0`

### Regime A — Feature & Baseline Breakdown

| Scorer | ROC-AUC [95% CI] | PR-AUC [95% CI] | EF10% [95% CI] |
| :--- | :---: | :---: | :---: |
| Boltz-2 `affinity_probability_binary` | `0.676` [0.487, 0.847] | `0.645` [0.464, 0.828] | `2.40` [1.20, 3.00] |
| Boltz-2 `-affinity_pred_value` (`-log10 µM`) | `0.618` [0.440, 0.784] | `0.499` [0.345, 0.705] | `1.20` [0.00, 3.00] |
| Boltz-2 `ipTM` | `0.460` [0.278, 0.649] | `0.388` [0.273, 0.582] | `1.20` [0.00, 2.40] |
| Boltz-2 `ligand_pLDDT` | `0.498` [0.318, 0.676] | `0.401` [0.281, 0.602] | `1.20` [0.00, 2.40] |
| MMFF94s `-strain_global_kcal` | `0.518` [0.344, 0.687] | `0.341` [0.281, 0.515] | `0.60` [0.00, 1.80] |
| RDKit Angle-Typed Active-Site H-Bonds | `0.507` [0.328, 0.683] | `0.337` [0.281, 0.503] | `0.60` [0.00, 2.40] |
| Scaffold-CV `ECFP4` LogisticRegression (5-fold) | `0.491` [0.313, 0.662] | `0.342` [0.275, 0.539] | `0.60` [0.00, 2.40] |
| Scaffold-CV `ECFP4` 1-NN Tanimoto (5-fold) | `0.440` [0.251, 0.631] | `0.384` [0.267, 0.610] | `1.20` [0.00, 2.40] |
| Scaffold-CV `ECFP4` 5-NN Tanimoto (5-fold) | `0.349` [0.180, 0.522] | `0.280` [0.237, 0.437] | `0.60` [0.00, 1.80] |

- **Property Null Checks:** `mw`=`0.504` [0.318, 0.680], `clogp`=`0.489` [0.300, 0.680], `tpsa`=`0.624` [0.418, 0.811], `hbd`=`0.573` [0.378, 0.753], `hba`=`0.570` [0.380, 0.757], `rotb`=`0.388` [0.222, 0.569]
- **PDB Pre-Cutoff (`< 2023-06-01`) Training-Overlap Stratification** (`92` pre-cutoff PDB ligands): Novel (`max Tanimoto < 0.4`, n=36, 15:21): ROC-AUC `0.714` [0.533, 0.873] | PDB-Similar (`>= 0.4`, n=9, 0:9): ROC-AUC —

### Regime B — Structurally Similar Activity Cliffs (MMPs)

- **Pairs evaluated:** `16` (`Morgan r=2 Tanimoto >= 0.50`)
- **`affinity_probability_binary` pairwise win rate:** `14/16` (87.5%, [61.7%, 98.5%]), mean `Delta prob` = `0.1589`, Wilcoxon `p` = `0.0017`
- **`-affinity_pred_value` pairwise win rate:** `10/16` (62.5%, [35.4%, 84.8%]), mean `Delta(-log10 µM)` = `0.1957`, Wilcoxon `p` = `0.2522`

### Regime C — Holo vs Apo Paired Ablation & Potency Correlation

- **Potency Correlation (measured `log10(AC50 µM)` vs Boltz `affinity_pred_value`):** Spearman `rho` = `0.350` [-0.447, 0.896] (n=`9`)
- **Potency Correlation (measured `pAC50` vs Boltz `affinity_probability_binary`):** Spearman `rho` = `-0.467` [-0.930, 0.381]

---

## Within-Family Cross-Target Selectivity Matrices

### Within-Family SDR Selectivity: 15-PGDH (`P15428`) vs HSD17B4 (`P51659`)

- **Compounds:** `10` `15-PGDH`-selective + `10` `HSD17B4`-selective
- **Selectivity Separation (`Delta prob = prob_15-pgdh-holo - prob_hsd17b4-sdr-holo`):** ROC-AUC = `0.880` [0.680, 1.000]
- **Selectivity Separation (`Delta (-log10 µM)`):** ROC-AUC = `0.650` [0.390, 0.900]
- **Uncalibrated direction accuracy (`sign(Delta prob)` matches true selectivity):** `10/20` (50.0%, [27.2%, 72.8%])
- **Target-Calibrated Selectivity (`Delta Z_prob = Z_prob_15-pgdh-holo - Z_prob_hsd17b4-sdr-holo`, standardized against each target's Regime-A clean inactives — `15-PGDH`: `0.474 ± 0.157` [n=59], `HSD17B4`: `0.314 ± 0.113` [n=50]):** ROC-AUC = `0.830` [0.610, 1.000], calibrated **`sign(Delta Z_prob)` direction accuracy = `15/20` (75.0%, [50.9%, 91.3%])**

| Compound / CID | True Selectivity | `15-PGDH` `prob` (`IC50`) | `HSD17B4` `prob` (`IC50`) | `Delta prob` | Raw Ok? | `Delta Z_prob` | Calibrated Ok? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ML148 (CID 3243760)` | `15-PGDH` | `0.953` (`0.04 µM`) | `0.629` (`0.35 µM`) | `+0.324` | Yes | `+0.26` | Yes |
| `1,3-Benzodioxol-5-yl-1-piperidinylmethanone (CID 1370)` | `15-PGDH` | `0.915` (`0.62 µM`) | `0.635` (`4.91 µM`) | `+0.280` | Yes | `-0.03` | No |
| `3-(2,5-dimethyl-1-phenyl-3-pyrrolyl)-6,7,8,9-tetrahydro-5H-[1,2,4]triazolo[4,3-a]azepine (CID 2331284)` | `15-PGDH` | `0.785` (`0.13 µM`) | `0.509` (`0.60 µM`) | `+0.276` | Yes | `+0.26` | Yes |
| `2-oxo-N-[4-(6,7,8,9-tetrahydro-5H-[1,2,4]triazolo[4,3-a]azepin-3-yl)phenyl]-3H-1,3-benzoxazole-6-sulfonamide (CID 2997804)` | `15-PGDH` | `0.645` (`0.46 µM`) | `0.451` (`0.32 µM`) | `+0.194` | Yes | `-0.12` | No |
| `Ncyclopentyl3oxo24dihydro153 (CID 666679)` | `15-PGDH` | `0.850` (`0.19 µM`) | `0.367` (`1.10 µM`) | `+0.482` | Yes | `+1.93` | Yes |
| `(2,5-Dimethoxyphenyl)-[4-(piperidine-1-carbonyl)phenyl]methanone (CID 1069750)` | `15-PGDH` | `0.944` (`0.07 µM`) | `0.347` (`1.83 µM`) | `+0.597` | Yes | `+2.71` | Yes |
| `3-(azepan-1-ylcarbonyl)-7,8-dimethoxy-1H-isothiochromen-1-one (CID 3237640)` | `15-PGDH` | `0.954` (`0.01 µM`) | `0.589` (`0.48 µM`) | `+0.365` | Yes | `+0.63` | Yes |
| `1-[4-(Azepane-1-carbonyl)phenyl]pyrrolidin-2-one (CID 3241410)` | `15-PGDH` | `0.964` (`0.26 µM`) | `0.388` (`3.53 µM`) | `+0.576` | Yes | `+2.47` | Yes |
| `3-(2,5-Dimethyl-benzyl)-7-hydroxy-3H-[1,2,3]triazolo[4,5-d]pyrimidine-5-carboxylic acid (tetrahydro-furan-2-ylmethyl)-amide (CID 135450636)` | `15-PGDH` | `0.382` (`0.37 µM`) | `0.473` (`0.12 µM`) | `-0.091` | No | `-2.00` | No |
| `2,2'-Dihydroxy-4-methoxybenzophenone (CID 8569)` | `15-PGDH` | `0.835` (`0.26 µM`) | `0.666` (`0.47 µM`) | `+0.169` | Yes | `-0.81` | No |
| `[(5-cyclopropyl-4-phenyl-4H-1,2,4-triazol-3-yl)thio]acetic acid (CID 977800)` | `HSD17B4` | `0.164` (`61.74 µM`) | `0.138` (`182.89 µM`) | `+0.025` | No | `-0.42` | Yes |
| `5-(Ethylamino)-2-(naphthalen-1-yl)-1,3-oxazole-4-carbonitrile (CID 974197)` | `HSD17B4` | `0.563` (`0.45 µM`) | `0.446` (`4.32 µM`) | `+0.117` | No | `-0.60` | Yes |
| `1-ethoxy-4-oxo-3-phenyl-5H-pyrrolo[1,2-a]quinoxaline-2-carboxamide (CID 664844)` | `HSD17B4` | `0.412` (`0.14 µM`) | `0.412` (`0.17 µM`) | `+0.000` | No | `-1.26` | Yes |
| `(4Z)-4-[(E)-3-(furan-2-yl)prop-2-enylidene]-2-propylsulfanyl-1,3-thiazol-5-one (CID 2184820)` | `HSD17B4` | `0.790` (`0.15 µM`) | `0.635` (`2.76 µM`) | `+0.155` | No | `-0.82` | Yes |
| `2-(4-Chlorophenyl)-5-[2-(2-pyridinyl)ethylamino]-4-oxazolecarbonitrile (CID 2408627)` | `HSD17B4` | `0.493` (`2.42 µM`) | `0.455` (`8.61 µM`) | `+0.039` | No | `-1.12` | Yes |
| `2-((4,5-Diphenyl-1,3-oxazol-2-yl)thio)ethanamine (CID 324144)` | `HSD17B4` | `0.527` (`1.05 µM`) | `0.457` (`1.50 µM`) | `+0.070` | No | `-0.93` | Yes |
| `3-phenyl-5,6,7,8-tetrahydro-1H-pyrazolo[5,1-b]quinazolin-9-one (CID 804632)` | `HSD17B4` | `0.654` (`0.27 µM`) | `0.617` (`0.28 µM`) | `+0.037` | No | `-1.53` | Yes |
| `(4-oxobenzo[d][1,2,3]triazin-3(4H)-yl)methyl 2-phenoxypropanoate (CID 2920519)` | `HSD17B4` | `0.539` (`1.28 µM`) | `0.291` (`1.50 µM`) | `+0.248` | No | `+0.62` | No |
| `3-[8-(2-Cyanoethyl)-2-(ethylamino)-7-oxopteridin-6-yl]benzonitrile (CID 3232584)` | `HSD17B4` | `0.426` (`0.23 µM`) | `0.480` (`0.90 µM`) | `-0.054` | Yes | `-1.77` | Yes |
| `1-[2-Furanyl(oxo)methyl]-6-(1-pyrrolidinylsulfonyl)-2-benzo[cd]indolone (CID 2981828)` | `HSD17B4` | `0.799` (`0.04 µM`) | `0.724` (`0.08 µM`) | `+0.075` | No | `-1.55` | Yes |

---

## Mandatory Pre-Fold Diagnostic: Protein-Blind LOTO `ECFP4` Shortcut Audit

An independent adversarial audit of our v0.2.1 M5 designs discovered that mixing **ChEMBL med-chem positives** against **PubChem primary qHTS commercial-deck negatives** leaks library origin into 2D molecular structure—even after strict `MW`/`cLogP` matching (`~0.50`) and zero Bemis-Murcko scaffold overlap. In `v0.3.0`, `evaluate_protein_blind_shortcut()` is a mandatory pre-fold gate (`threshold <= 0.65`) and all 4 remaining mixed-source M5 designs (`CDC25B`, `EHMT2`, `APEX1`, `LDHA`) are explicitly **`ON_HOLD_PENDING_DECONFOUNDING`**.

- **Frozen v0.2.1 Mixed-Source M5 Designs (5 targets, ChEMBL pos vs PubChem qHTS neg):** Mean Protein-Blind LOTO `ECFP4` ROC-AUC = **`0.784`** (`5/5` trigger `shortcut_warning=True`!)

| Panel | Design Status | Source Composition | Protein-Blind LOTO `ECFP4` ROC-AUC [95% CI] | Shortcut Flag? |
| :--- | :---: | :--- | :---: | :---: |
| `P00338_ON_HOLD` | `FROZEN / ON_HOLD` | medchem_lit: 25+/0-, qhts_deck: 0+/50- | `0.750` [0.638, 0.856] | **YES** |
| `P27695_ON_HOLD` | `FROZEN / ON_HOLD` | medchem_lit: 25+/0-, qhts_deck: 0+/50- | `0.780` [0.655, 0.885] | **YES** |
| `P30305_ON_HOLD` | `FROZEN / ON_HOLD` | medchem_lit: 25+/0-, qhts_deck: 0+/50- | `0.846` [0.747, 0.925] | **YES** |
| `Q13526_v02_mixed` | `FROZEN / ON_HOLD` | medchem_lit: 25+/0-, qhts_deck: 0+/50- | `0.794` [0.670, 0.890] | **YES** |
| `Q96KQ7_ON_HOLD` | `FROZEN / ON_HOLD` | medchem_lit: 24+/0-, qhts_deck: 0+/48- | `0.751` [0.635, 0.847] | **YES** |
| `P15428` (Same-Deck LOTO) | `BENCHMARKED` | qhts_deck: 30+/60- | `0.455` [0.332, 0.586] | No |
| `P51659` (Same-Deck LOTO) | `BENCHMARKED` | qhts_deck: 25+/50- | `0.505` [0.365, 0.642] | No |
| **`Q13526` (`PIN1` v0.3 Deconfounded)** | `PILOT_COMPLETE` | qhts_deck: 4+/8-, medchem_lit: 11+/22- | `0.629` [0.458, 0.791] | No |

---

## Mismatched-Protein Control ("Pocket-Swap Decoy Receptor Test")

### Pocket-Swap Mismatched-Protein Control: PIN1 (`Q13526`) vs Holo 15-PGDH (`P15428`)

To separate genuine 3D pocket recognition from any ligand-only "Boltz prefers med-chem compounds" prior, we co-folded **30 novel-scaffold `PIN1` ligands** (`15` actives + `15` matched inactives) in BOTH their correct target (`PIN1`) and an unrelated pocket (`Holo 15-PGDH + NAD+`), and symmetrically co-folded **30 novel-scaffold `15-PGDH` ligands** (`15` actives + `15` matched inactives) in BOTH `Holo 15-PGDH + NAD+` and `PIN1`.

| Pocket-Swap Arm | N (Act:Inact) | Correct Pocket ROC-AUC [95% CI] | Wrong Pocket ROC-AUC [95% CI] | Paired `Delta AUC` (Correct - Wrong) | `Delta prob` ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`PIN1` Ligands** (Correct=`PIN1`, Wrong=`15-PGDH`) | `15:15` | `0.684` [0.471, 0.867] | `0.631` [0.418, 0.822] | `+0.053` [-0.200, +0.307] (p=0.6920) | `0.591` [0.378, 0.800] |
| **`15-PGDH` Ligands** (Correct=`15-PGDH`, Wrong=`PIN1`) | `15:15` | `0.956` [0.853, 1.000] | `0.467` [0.249, 0.680] | `+0.489` [+0.227, +0.733] (p < 0.0005) | `0.836` [0.662, 0.969] |

- **Retraction of v0.3.0 Active-Only Target Attribution (`0.920`):** In v0.3.0 we reported `Delta prob` ROC-AUC = `0.920` [0.804, 0.987] across the 30 pooled actives. Our v0.3.1a1 audit showed that `-prob(15-PGDH)` alone achieves **`0.942` ROC-AUC** while `+prob(PIN1)` alone is only `0.653`—meaning the `0.920` number was driven by 15-PGDH rejecting PIN1's chemical series rather than bidirectional pocket attribution. We therefore retract `0.920` as an attribution claim and evaluate true pocket specificity via paired Difference-in-Differences and cofactor-matched controls below.

---

## Honest Sub-Arm Protein-Blind Audit & Fixed `PIN1` qHTS Ledger (`v0.3.1a1`)

Evaluating the frozen 4-target Protein-Blind `ECFP4` classifier on **every reported subset and sub-arm** reveals where ligand-only shortcuts survive even inside stratified panels (`PIN1` `qhts_deck 4:8` and `4:4` score `1.000` for BOTH Boltz-2 and Protein-Blind!) versus where Boltz-2 clears Protein-Blind cleanly (`15-PGDH` full `30:59`: `0.857` vs `0.571`, `+0.285`, `p=0.001`). We also fixed the `PIN1` qHTS ledger (`AID 624308` for `CID 235598/263058/1263816`, `AID 504536` for `CID 107794`), quarantining `CID 1263816` (`TAMRA AID 624312` inactive / fluorescent) and flagging `CID 107794` (`AID 894` `15-PGDH` dual-active `4.47 µM`).

| Subset / Sub-Arm | N (`Act:Inact`) | Boltz-2 ROC-AUC [95% CI] | Frozen 4-Target Protein-Blind ROC-AUC [95% CI] | Paired `Delta AUC` (Boltz - PB) |
| :--- | :---: | :---: | :---: | :---: |
| `PIN1_RegimeA_pooled_all_45` | `15:30` | `0.676` [0.487, 0.847] | `0.629` [0.467, 0.791] | `+0.047` [-0.153, +0.242] (p=0.6107) |
| `PIN1_RegimeA_qhts_deck_4v8` | `4:8` | `1.000` [1.000, 1.000] | `1.000` [1.000, 1.000] | `+0.000` [+0.000, +0.000] (p=1.0000) |
| `PIN1_RegimeA_medchem_lit_11v22` | `11:22` | `0.550` [0.322, 0.760] | `0.475` [0.277, 0.674] | `+0.074` [-0.198, +0.318] (p=0.5507) |
| `PIN1_RegimeA_clean_excl_1263816_107794` | `13:30` | `0.631` [0.441, 0.815] | `0.613` [0.436, 0.774] | `+0.018` [-0.195, +0.231] (p=0.8746) |
| `PIN1_RegimeA_qhts_clean_2v8` | `2:8` | `1.000` [1.000, 1.000] | `1.000` [1.000, 1.000] | `+0.000` [+0.000, +0.000] (p=1.0000) |
| `PIN1_SwapArm_all_15v15_in_PIN1` | `15:15` | `0.684` [0.471, 0.867] | `0.649` [0.444, 0.844] | `+0.036` [-0.178, +0.249] (p=0.7646) |
| `PIN1_SwapArm_all_15v15_in_PGDH` | `15:15` | `0.631` [0.418, 0.822] | `0.649` [0.444, 0.844] | `-0.018` [-0.320, +0.289] (p=0.9025) |
| `PIN1_SwapArm_qhts_4v4_in_PIN1` | `4:4` | `1.000` [1.000, 1.000] | `1.000` [1.000, 1.000] | `+0.000` [+0.000, +0.000] (p=1.0000) |
| `PIN1_SwapArm_medchem_11v11_in_PIN1` | `11:11` | `0.537` [0.289, 0.769] | `0.479` [0.215, 0.727] | `+0.058` [-0.248, +0.347] (p=0.7056) |
| `PIN1_SwapArm_clean_13v15_in_PIN1` | `13:15` | `0.646` [0.426, 0.846] | `0.636` [0.415, 0.831] | `+0.010` [-0.231, +0.236] (p=0.9435) |
| `PGDH_RegimeA_full_30v59` | `30:59` | `0.857` [0.754, 0.944] | `0.571` [0.443, 0.695] | `+0.285` [+0.123, +0.449] (p=0.0010) |
| `PGDH_SwapArm_15v15_in_PGDH` | `15:15` | `0.956` [0.853, 1.000] | `0.720` [0.511, 0.893] | `+0.236` [+0.022, +0.458] (p=0.0330) |
| `PGDH_SwapArm_15v15_in_PIN1` | `15:15` | `0.467` [0.249, 0.680] | `0.720` [0.511, 0.893] | `-0.253` [-0.524, +0.031] (p=0.0920) |
| `PGDH_SwapActives_Complete_1to2_Trios_45_in_PGDH` | `15:30` | `0.933` [0.831, 0.996] | `0.673` [0.502, 0.827] | `+0.260` [+0.069, +0.456] (p=0.0090) |

---

## Adjudicated Regime-B Close-Similarity Pair Difference-in-Differences Swap (PIN1 <-> Holo 15-PGDH + NAD+)

Any ligand-only / protein-blind model produces the exact same active-minus-inactive delta in both pockets, so its paired Difference-in-Differences `DeltaDelta_prob = (prob_act - prob_inact)_intended - (prob_act - prob_inact)_control` is **identically `0.000`** on every pair. All 10 `Liu et al.` (`doi:10.1021/acs.jmedchem.4c01412`) `PIN1` similarity pairs were adjudicated on exact same-assay `CHEMBL5589507` FP `IC50` records (with unassigned stereocenters explicitly tracked), and evaluated with leave-one-study-out clustering.

| Similarity-Pair Cohort | N Pairs | Intended Acc | Control Acc | `DiD > 0` [95% CI] | Mean `DeltaDelta prob` [95% CI] | Exact Perm `p` | Frozen PB Pair Acc (DiD=0) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`15-PGDH` NIH qHTS (`AID 2429/894`)** (`PGDH` vs `PIN1`) | `12` | `12/12` | `7/12` | `11/12` (91.7%, [61.5%, 99.8%]) | `+0.3208` [+0.2341, +0.3961] | `0.00098` | `6/12` |
| **`PIN1` All Same-Assay Pairs** (`PIN1` vs `PGDH`) | `16` | `14/16` | `8/16` | `12/16` (75.0%, [47.6%, 92.7%]) | `+0.1669` [+0.0823, +0.2447] | `0.00183` | `12/16` |
|   - `PIN1` `Liu 2024` (`CHEMBL5589507`, unassigned stereo) | `10` | `10/10` | `6/10` | `9/10` (90.0%, [55.5%, 99.8%]) | `+0.2630` [+0.1763, +0.3487] | `0.00391` | `7/10` |
|   - `PIN1` Non-Liu / Assigned Stereo Only (LOSO) | `6` | `4/6` | `2/6` | `3/6` (50.0%, [11.8%, 88.2%]) | `+0.0067` [-0.0427, +0.0508] | `0.90625` | `5/6` |
| **POOLED Bidirectional Swap (`15-PGDH` + `PIN1`)** | `28` | `26/28` | `15/28` | `23/28` (82.1%, [63.1%, 93.9%]) | `+0.2329` [+0.1641, +0.2979] | `0.0001` | — |

---

## `Litmus-Swap-v1` Exp 4A: Cofactor-Matched 3-Pocket Control (`NAD+` Refutation Test)

To test whether Boltz-2's `0.956` ROC-AUC on `Holo 15-PGDH + NAD+` vs `0.467` on `Apo PIN1` was merely a generic `NAD+` / Rossmann-fold cofactor artifact, we co-folded the exact same 30 `15-PGDH` swap ligands inside a second `NAD+`-dependent Rossmann-fold dehydrogenase (**`Holo LDHA + NAD+`, `P00338`, `332 AA`**) and cross-checked every ligand against `PubChem AID 1347041` (`LDHA` qHTS: `28/30` experimentally confirmed `LDHA`-inactive, `0` dual-actives).

| Cohort | N (`Act:Inact`) | `Holo 15-PGDH + NAD+` (Correct) | `Holo LDHA + NAD+` (Cofactor-Matched Wrong) | `Apo PIN1` (Apo Wrong) | Paired `Delta AUC` (`15-PGDH - LDHA`) | Frozen PB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 30 `15-PGDH` Swap Ligands** | `15:15` | `0.956` [0.853, 1.000] | `0.458` [0.244, 0.676] | `0.467` [0.249, 0.680] | `+0.498` [+0.236, +0.742] (p=0.0010) | `0.720` [0.511, 0.893] |
| **Experimentally Confirmed `LDHA`-Inactive (`AID 1347041`)** | `13:15` | `0.949` [0.831, 1.000] | `0.451` [0.231, 0.677] | `0.415` [0.185, 0.651] | `+0.497` [+0.215, +0.759] (p=0.0030) | `0.708` [0.492, 0.892] |

---

## `Litmus-Swap-v1` Exp 4B: 100% Same-Assay, Cofactor-Controlled, Low-Shortcut Non-SDR Reciprocal Swaps

Every molecule (both actives and inactives) in Experiment 4B comes from the **exact same NIH/NCGC qHTS dose-response assay**, is **experimentally confirmed `Inactive` in `15-PGDH` (`AID 894`)**, has **`PDB_sim < 0.40`** against pre-cutoff co-crystals of BOTH targets, has `MW`/`cLogP` null AUC `~0.50`, and passed our hard pre-fold Frozen Protein-Blind gate (`<= 0.62`) BEFORE a single GPU fold executed. *(Note: During pre-flight screening, same-assay metal-chelating `KDM4E`/`AID 2147` scored `PB_AUC = 0.804` and was automatically locked `ON_HOLD`—demonstrating that even 100% same-assay campaigns require a mandatory protein-blind gate!)*

| Target (`UniProt`, AID) | Regime A: Intended Pocket AUC [95% CI] | Regime A: Control (`Holo 15-PGDH`) AUC [95% CI] | Paired `Delta AUC` (Int - Ctl) | Frozen PB AUC | `ECFP4` Scaffold-CV AUC | Regime B DiD (`DiD > 0`, Mean `DeltaDelta prob`, Perm `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KDM4A_TUDOR** (`O75164`, `AID 504339`) | `0.849` [0.684, 0.964] | `0.356` [0.160, 0.560] | `+0.493` [+0.262, +0.720] (p=0.0010) | `0.547` [0.338, 0.764] | `0.338` [0.142, 0.556] | `4/10`, `+0.032` [-0.084, +0.155], `p=0.62891` |
| **EHMT2** (`Q96KQ7`, `AID 504332`) | `0.884` [0.733, 1.000] | `0.573` [0.360, 0.787] | `+0.311` [+0.098, +0.529] (p=0.0040) | `0.484` [0.271, 0.707] | `0.707` [0.511, 0.884] | `4/10`, `-0.045` [-0.127, +0.050], `p=0.37695` |

