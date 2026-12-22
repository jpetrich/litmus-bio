# `litmus-bio`

[![CI](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open-source experimental provenance, contextual assay-interference, and 3-regime model-discrimination platform for AI-driven small-molecule drug discovery.

Instead of trusting curated bioactivity subsets or uncalibrated structure-prediction scores, `litmus-bio` audits raw PubChem BioAssay (including Curve-Class-4 `Inactive` and `Inconclusive` records), ChEMBL, and RCSB PDB provenance with strict chemical identity tiers, multi-API mixture quarantine, explicit `CoverageManifest` reporting, and property-matched / activity-cliff model benchmarks with mandatory 95% confidence intervals.

---

## Core Guarantees

1. **Explicit `CoverageManifest` (Never Claims Full Recall):** Every query lists exact sources searched, PubChem AIDs checked, ChEMBL targets checked, PDB entries checked, quarantined multi-API mixture CIDs, and any failed/timed-out API calls (`INCOMPLETE_COVERAGE` instead of false `UNTESTED`).
2. **Strict Chemical Identity & Nuclide Hygiene:** Distinguishes `EXACT_STEREO`, `SINGLE_API_SALT_OR_SOLVATE`, `STEREOISOMER_OR_RACEMATE`, and `TESTED_ANALOG_NEIGHBOR` (`Morgan r=2 Tanimoto >= 0.70`), strictly quarantines multi-API mixtures (e.g., `Acrisorcin CID 24144` = `4-hexylresorcinol` + `9-aminoacridine`), allows stable scientific isotopes (`[2H]`, `[13C]`, `[15N]`, `[17O]`, `[18O]`), and blocks radioactive nuclides (`[18F]`, `[131I]`, `[223Ra]`) and surfactants (`SLS`).
3. **Contextual Interference Profiling (Never Auto-Deletes Hits):** Profiles verified NIH/NCGC counter-screens (`AID 587–594` optical autofluorescence, AmpC/cruzain detergent-shift aggregation, firefly luciferase, redox H2O2) while explicitly separating `DIRECT_COUNTER_SCREEN` plates from `SUSPECTED_FUNCTIONAL_CROSS_HIT` enzyme assays (`AID 1030` `ALDH1A1`).
4. **3-Regime Discrimination Benchmarks With Mandatory 95% CIs:** Evaluates Boltz-2 against zero-leakage 5-fold Bemis-Murcko scaffold-split `ECFP4` baselines, pre-cutoff PDB ligand similarity stratification (`< 2023-06-01`), univariate `MW`/`cLogP` property null checks (`[0.47, 0.55]`), experimental activity-cliff MMPs (`Tanimoto >= 0.50`), and Holo vs Apo cofactor ablations.

---

## Quickstart (`litmus` CLI & `litmus-mcp` Server)

### Data privacy

Audits and batch triage use public web services. PubChem can receive a full parent InChIKey and ChEMBL
can receive its connectivity prefix, even for SMILES input. Names, compound identifiers and target
accessions may also be sent to the relevant providers. Only submit queries cleared for external lookup.

File labels and sample IDs stay local by default. To cross-check a column of public chemical names,
use `litmus triage --name-col COLUMN` (use `--name-col name` for .smi titles). These values can go to
PubChem and ChEMBL. In Python batch dictionaries, use `id` for local labels. The `name` and
`supplied_name` fields request external checks. Reports and exports can include original input fields.

The MIT license covers the code. See [third-party data terms](THIRD_PARTY_DATA.md) for the bundled data.

Supports **Python 3.11, 3.12, and 3.13** (`requires-python = ">=3.11,<3.14"`). No API keys or GPU required.

```bash
# Install directly from GitHub
uv pip install "git+https://github.com/jpetrich/litmus-bio.git"

# Or develop from a local clone
git clone https://github.com/jpetrich/litmus-bio.git && cd litmus-bio
uv sync --dev
uv run pytest -v
uv run ruff check src scripts tests

# 1. Single-compound audit across raw PubChem BioAssay + ChEMBL + RCSB PDB + NIH counter-screens
uv run litmus audit --uniprot P15428 --compound tacrine
uv run litmus audit --uniprot P15428 --compound pirfenidone --json

# 2. Batch-triage a Boltz-2 / docking hit list (.csv, .tsv, or .smi), prefetching target tables once
uv run litmus triage --uniprot P15428 --input hits.csv --output audited_hits.csv
uv run litmus triage --uniprot P15428 --input hits.smi --json

# 3. Lint any active/inactive benchmark CSV for property imbalances & protein-blind ECFP4 shortcuts (zero GPU)
uv run litmus check-shortcut --input my_benchmark.csv
uv run litmus check-shortcut --input multi_target.csv --target-col target --group-col sub_arm --json

# 4. Profile contextual assay interference without auto-deleting hits
uv run litmus interference --compound pirfenidone

# 5. Launch stdio MCP server (audit_compound_target, triage_compound_batch, profile_assay_interference, find_tested_analogs, get_target_benchmark)
uv run litmus-mcp
```

---

## Multi-Target Discrimination Scoreboard (3 Target(s) Benchmarked)

All metrics below are generated programmatically from `data/benchmarks/litmus_benchmarks/*.json` (full tables and per-target breakdowns in [`docs/discrimination_benchmark.md`](docs/discrimination_benchmark.md); interactive 3D complexes in [`viewer/litmus_explorer.html`](viewer/litmus_explorer.html)):

| Target (`UniProt`) | Family (`State`) | Regime A (`Act:Inact`) | `MW` / `cLogP` Null AUC | Boltz-2 `prob` ROC-AUC [95% CI] | `ECFP4-LR` Scaffold-CV AUC [95% CI] | Regime B MMP Acc [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **15-PGDH (HPGD)** (`P15428`) | Short-chain dehydrogenase/reductase (SDR) (Holo (+NAD+)) | `30:59` | `0.500` / `0.503` | `0.857` [0.754, 0.944] | `0.764` [0.642, 0.872] | `18/20` (90.0%, [68.3%, 98.8%]) |
| **HSD17B4 (17b-HSD4 SDR)** (`P51659`) | Short-chain dehydrogenase/reductase (SDR) (Holo (+NAD+)) | `25:50` | `0.497` / `0.506` | `0.818` [0.690, 0.922] | `0.726` [0.598, 0.843] | `8/15` (53.3%, [26.6%, 78.7%]) |
| **PIN1 (Source-Deconfounded v0.3)** (`Q13526`) | Peptidyl-prolyl isomerase (PPIase / WW + catalytic domain) (Apo (no nucleotide cofactor)) | `15:30` | `0.504` / `0.489` | `0.676` [0.487, 0.847] | `0.491` [0.313, 0.662] | `14/16` (87.5%, [61.7%, 98.5%]) |

### Within-Family Cross-Target Selectivity

- **Within-Family SDR Selectivity: 15-PGDH (`P15428`) vs HSD17B4 (`P51659`):** `Delta prob` ROC-AUC = `0.880` [0.680, 1.000], uncalibrated `sign(Delta prob)` direction accuracy = `10/20` (50.0%, [27.2%, 72.8%]); **inactive-calibrated `sign(Delta Z_prob)` direction accuracy = `15/20` (75.0%, [50.9%, 91.3%])** (`Delta Z_prob` ROC-AUC = `0.830` [0.610, 1.000])

### `Litmus-Swap-v1`: Pocket-Swap, Cofactor-Matched & Same-Assay Controls

- **Regime-B Paired Difference-in-Differences (`PIN1 <-> Holo 15-PGDH`, 28 same-assay similarity pairs; ligand-only `DiD == 0` identically):** `15-PGDH` `11/12` (`mean ΔΔprob = +0.321`, `perm p = 0.00098`), `PIN1` `12/16` (`mean ΔΔprob = +0.167`, `perm p = 0.00183`; driven by `Liu 2024` `9/10`, non-Liu `3/6`), **Pooled `23/28` (`mean ΔΔprob = +0.233`, `perm p = 0.0001`)**.
- **Exp 4A Cofactor-Matched 3-Pocket Control (`NAD+` Refutation):** On the 30 `15-PGDH` swap ligands, `Holo 15-PGDH + NAD+` = `0.956` [0.853, 1.000] vs **`Holo LDHA + NAD+`** = `0.458` [0.244, 0.676] vs `Apo PIN1` = `0.467` [0.249, 0.680] (`ΔAUC = +0.498`, `p = 0.001`; confirmed `AID 1347041` `LDHA`-inactive 28: `0.949` vs `0.451`).
- **Exp 4B 100% Same-Assay Non-SDR Swap (`KDM4A_TUDOR` `O75164` `AID 504339` vs `Holo 15-PGDH`):** Regime A Intended = `0.849` [0.684, 0.964] vs Control = `0.356` [0.160, 0.560] (Frozen PB = `0.547` [0.338, 0.764]); Regime B DiD = `4/10` (`mean ΔΔprob = +0.032`, `perm p = 0.62891`).
- **Exp 4B 100% Same-Assay Non-SDR Swap (`EHMT2` `Q96KQ7` `AID 504332` vs `Holo 15-PGDH`):** Regime A Intended = `0.884` [0.733, 1.000] vs Control = `0.573` [0.360, 0.787] (Frozen PB = `0.484` [0.271, 0.707]); Regime B DiD = `4/10` (`mean ΔΔprob = -0.045`, `perm p = 0.37695`).

---

## Key Deliverables & Documentation

- [`docs/litmus_gold_validation.md`](docs/litmus_gold_validation.md) — `Litmus-Gold` contract regression suite (`224` offline tests covering `102` curated contract cases, `154/154` real ChEMBL `HPGD` `"Not Active"` replay, and external `v0.2.1`–`v0.3.2a1` audit regressions, plus `16` unmocked `@pytest.mark.live` network canaries).
- [`docs/case_study_15pgdh.md`](docs/case_study_15pgdh.md) — Programmatic re-audit of archived `15-PGDH` (`P15428`) clinical repurposing candidates (`Tacrine`, `Bupropion`, `4-Hexylresorcinol` / `Acrisorcin CID 24144` mixture quarantine, `Pirfenidone` with tested-clean UV `AID 589/590`, `Toloxatone`, `(R)-(+)-SW033291`).
- [`docs/cro_rfq_pirfenidone_15pgdh.md`](docs/cro_rfq_pirfenidone_15pgdh.md) — 1-page orthogonal LC-MS/MS `15-keto-PGE2` wet-lab RFQ for resolving `Pirfenidone` (`CHEMBL1256391`) and `Toloxatone` (`CHEMBL18116`).
- [`docs/discrimination_benchmark.md`](docs/discrimination_benchmark.md) — Complete 3-regime discrimination report with 95% CIs, mandatory protein-blind LOTO shortcut audit, source-deconfounded `PIN1` pilot, Pocket-Swap mismatched-protein control, scaffold-split `ECFP4` baselines, and full PDB pre-cutoff overlap stratification.
- [`viewer/litmus_explorer.html`](viewer/litmus_explorer.html) — Standalone 3Dmol.js WebGL explorer embedding key true actives, hard Curve-Class-4 false positives, and experimental activity cliffs.

## Scope & v0.4 Roadmap

**Current `v0.3.2a2` Scope:**
- Public experimental provenance across **PubChem BioAssay** (raw Active, Curve-Class-4 Inactive, and Inconclusive records), **ChEMBL** (verified human `SINGLE PROTEIN` targets with full pagination and salt/stereo hierarchy), and **RCSB PDB** (residue-restricted `_struct_ref_seq` assembly-aware heavy-atom contacts).
- Contextual counter-screen profiling across 19 programmatically verified NIH/NCGC optical autofluorescence, detergent-shift aggregation (AmpC/cruzain), firefly luciferase, and redox H2O2 plates, plus batch CSV/TSV/SMI hit-list triage (`litmus triage`) and zero-GPU benchmark shortcut linting (`litmus check-shortcut`).

**Planned for `v0.4`:**
- **AlphaScreen TruHits / bead-interference counter-screens** (singlet-oxygen quenchers, biotin mimetics, and His-tag chelators directly flagging AlphaScreen-specific artifacts like the `KDM4A`/`BAZ2B` cross-hits identified in `Litmus-Swap-v1`).
- **BindingDB & SureChEMBL / patent bioactivity integration** to narrow the gap between public HTS/literature records and patent-stage medicinal chemistry prior art.

## Repository Layout

```text
├── src/litmus_bio/
│   ├── chem/          # Chemical identity graph, nuclide/surfactant hygiene, multi-API mixture quarantine
│   ├── audit/         # Raw PubChem BioAssay + ChEMBL + RCSB PDB provenance & verified NIH counter-screens
│   ├── benchmark/     # 3-regime dataset builder, 95% CI stats, angle-typed H-bonds, scaffold-CV ECFP4, MPS runner
│   ├── cli.py         # `litmus` Typer/Rich CLI
│   └── mcp_server.py  # `litmus-mcp` stdio MCP 2.x server
├── scripts/           # Reproducible M1-M5 benchmark runners, discovery, and red-team self-audit scripts
├── data/benchmarks/   # Locked benchmark designs and completed target JSON artifacts
├── docs/              # Case studies, discrimination benchmark report, and CRO RFQ
├── viewer/            # Standalone 3Dmol.js WebGL explorer (`litmus_explorer.html`)
└── tests/             # Unit, hygiene, provenance, CLI/MCP round-trip, and benchmark invariant tests
```
