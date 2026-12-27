# `litmus-bio`

[![CI](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An adversarial verification, experimental provenance, and benchmark-linting toolkit for small-molecule drug discovery.**

3D co-folding and docking models (`Boltz-2`, `Chai-1`, `GNINA`, `AutoDock Vina`, generative chemistry) make it cheap to generate hundreds of candidate binders on a single machine. Knowing **which predictions to trust before paying for wet-lab synthesis and assays**—and knowing whether a benchmark actually tests 3D protein recognition rather than 2D dataset shortcuts—is where pipelines break down.

`litmus-bio` sits between candidate generation and wet-lab spend through **two core practitioner workflows** (zero GPU or PyTorch required):

1. **`Litmus Triage`** *(for medicinal & computational chemists)* — Load virtual screening hit lists or 3D docked poses (`.sdf`, `.sdf.gz`, `.csv`, `.tsv`, `.smi`, `.parquet`), audit every candidate against raw PubChem BioAssay (recovering `Inactive` and `Inconclusive` rows omitted by curated subsets), ChEMBL, target-centric BindingDB, residue-level RCSB PDB contacts, 27 empirical NIH/NCGC/Broad/Scripps counter-screens (including AlphaScreen TruHits, biotin-mimetic, and `b-His6` tag capture), contextual covalent warhead profiling (`TARGETED_COVALENT_WARHEAD` / `INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE` / `NO_ALERT_MATCHED` / `NOT_EVALUATED`), and optional Pfizer Wager `CNS MPO`—delivering a fail-closed `CoverageManifest` and a **self-contained, zero-CDN interactive HTML report (`--html`)** with 2D SVG warhead highlights and expandable per-compound experimental evidence & vote-ledger drawers.
2. **`Litmus Benchmark`** *(for bio-ML & structure-based modeling teams)* — Lint any active/inactive dataset for physicochemical imbalances and 2D library-origin shortcuts (`litmus check-shortcut`), lock a SHA-256 integrity-hashed paired protein-swap manifest (`litmus swap-plan`), and score ANY 3D model (`--higher-is-better` probabilities or `--lower-is-better` Vina `kcal/mol` energies) with strict 1-to-1 joins, exploratory hold gating (`--allow-exploratory`), paired ΔAUC + permutation p-values, close-analog Difference-in-Differences, and fixed vs. inactive-calibrated Z-score tables (`litmus score-swap`).

---

## Installation

Supports **Python 3.11, 3.12, and 3.13** on macOS and Linux.

```bash
# With uv (recommended)
uv pip install "git+https://github.com/jpetrich/litmus-bio.git"

# Optional .parquet support
uv pip install "litmus-bio[parquet] @ git+https://github.com/jpetrich/litmus-bio.git"

# Or clone for local development
git clone https://github.com/jpetrich/litmus-bio.git
cd litmus-bio
uv sync --dev
```

---

## Workflow 1: `Litmus Triage` (Hit-List Review & Experimental Provenance)

### Batch-Triage a Virtual Screening Hit List into an Interactive HTML Evidence Report

Point `litmus triage` at docked poses or scored hits from Boltz-2, Chai-1, GNINA, Glide, or Vina before ordering compounds. Target-level PubChem, BindingDB, and PDB inventories are prefetched once and cached locally (`~/.cache/litmus-bio`).

```bash
litmus triage \
  --uniprot P15428 \
  --input top50_poses.sdf.gz \
  --output audited_hits.csv \
  --html triage_report.html \
  --cns-mpo
```

Each card in `triage_report.html` renders an embedded RDKit 2D SVG (highlighting targeted covalent warheads in amber and indiscriminate electrophiles in coral), preserves user numeric scores for client-side sorting, and includes an expandable **Experimental Evidence & Vote Ledger** drawer linking directly to source PubChem/ChEMBL/BindingDB/RCSB PDB records alongside endpoint, relation, readout technology, and exact vote role (e.g., `Counted functional`, `Biophysical binding only`, `Excluded: cell viability counter-screen`, `Excluded: mirror of CHEMBL...`, `Opposite-enantiomer context only`).

> **Data privacy for proprietary hit lists:** Audits and batch triage query public web services—PubChem can receive a full parent `InChIKey` and ChEMBL can receive its connectivity prefix (even for SMILES/SDF input), alongside target accessions. **BindingDB is queried strictly by UniProt target ID and matched 100% locally via RDKit** (zero candidate SMILES or labels ever sent). File labels, sample IDs, and SDF `_Name` tags (such as `PROJ-0042` or `000712`) stay strictly local by default and are preserved verbatim as strings: pass `--name-col COLUMN` (`--name-col name` for `.smi` titles) only when cross-checking public chemical names. In Python SDK `triage_compound_batch`, dicts with explicit `smiles` / `canonical_smiles` / `litmus_smiles` keys stay strictly structural and never trigger name/search lookups (even for alphabetic SMILES like `NCCCCCCN`). In `.sdf`/`.sdf.gz` inputs, the 3D molblock structure is always authoritative: colliding structure SD tags are preserved under `sdf_tag_*` (emitting `litmus_structure_warnings`) so downstream CSV round-trips stay lossless without overwriting the 3D structure.

### Single-Compound Audit & Counter-Screen Profiling

```bash
# Human-readable Rich terminal report
litmus audit --uniprot P15428 --compound tacrine

# Strict Pydantic JSON schema for pipelines
litmus audit --uniprot P15428 --compound pirfenidone --json

# Check empirical NIH/NCGC/Broad/Scripps counter-screens (optical, aggregation, luciferase, redox, AlphaScreen)
litmus interference --compound pirfenidone
```

---

## Workflow 2: `Litmus Benchmark` (Shortcut Linting & Paired Protein Swaps)

### 1. Lint Any Active/Inactive Dataset for 2D Shortcuts (`litmus check-shortcut`)

Test whether a benchmark can be solved by physicochemical imbalances (`MW`, `cLogP`, `TPSA`, `HBD`, `HBA`) or a **protein-blind 2D `ECFP4` classifier** that never sees the protein—across both the full dataset and individual sub-arms:

```bash
litmus check-shortcut --input my_benchmark.csv --smiles-col smiles --label-col label
litmus check-shortcut --input multi_target.csv --target-col target --group-col sub_arm --json
```

### 2. Plan & Score Model-Agnostic Paired Protein Swaps (`swap-plan` / `score-swap`)

Lock a SHA-256 integrity-checked swap manifest (checking hygiene, parent-vs-salt conflicts, pre-cutoff RCSB PDB leakage on both targets, reciprocal control-target provenance distinguishing confirmed inactives from untested compounds, and shortcut baselines), then score predictions from any 3D model:

```bash
# Lock a deconfounded paired protein-swap manifest
litmus swap-plan \
  --input candidates.csv \
  --intended-uniprot Q96KQ7 \
  --control-uniprot P15428 \
  -o swap_manifest.json

# Score paired intended-vs-control predictions (Boltz-2, Chai-1, GNINA, Vina, AF3)
litmus score-swap \
  --manifest swap_manifest.json \
  --predictions vina_scores.csv \
  --lower-is-better

# Scoring an ON_HOLD manifest or partial prediction subset requires explicit opt-in
litmus score-swap \
  --manifest held_manifest.json \
  --predictions partial_scores.csv \
  --allow-exploratory
```

`swap-plan` validates all supplied structural columns (`InChIKey`, secondary `SMILES`) and preserves all recognized per-candidate identifiers (`id`, `CID`/`pubchem_cid`, `compound_id`, `sample_id`, etc.) in the hashed manifest. `score-swap` (CLI and Python SDK) enforces strict 1-to-1 joins and reconciles every supplied identifier and structure column—rejecting case-insensitive duplicate headers, shifted sample IDs vs. `CID`/`pubchem_cid`, contradictory `InChIKey`/`litmus_inchikey` values, and duplicate predictions so results never depend on file order—and explicitly labels in-sample Z-score cutoffs as descriptive diagnostics unless calibrated on independent decoys.

---

## Python SDK & AI Agent MCP Server (`litmus-mcp`)

### Python SDK

```python
from litmus_bio import (
    audit_compound_target,
    triage_compound_batch,
    compute_cns_mpo,
    profile_assay_interference,
    profile_chemical_reactivity,
    check_benchmark_shortcuts,
    build_swap_manifest,
    evaluate_paired_swap,
    render_triage_html_report,
)

result = audit_compound_target("P15428", "Cc1ccc(=O)n(-c2ccccc2)c1")
print(result.verdict, result.coverage.complete, result.reactivity.tier)
print(compute_cns_mpo("Cc1ccc(=O)n(-c2ccccc2)c1"))
```

### Model Context Protocol (`litmus-mcp`, 6 Read-Only Tools)

Plug `litmus-bio` into Claude Code, Cursor, or AI scientist agents (`audit_compound_target`, `triage_compound_batch`, `profile_assay_interference`, `profile_chemical_reactivity`, `find_tested_analogs`, and `get_target_benchmark`):

```json
{
  "mcpServers": {
    "litmus-bio": {
      "command": "uv",
      "args": ["run", "litmus-mcp"]
    }
  }
}
```

---

## Why `litmus-bio` Exists (What Standard Wrappers Miss)

Naive database queries and standard benchmark splits fail in subtle ways that waste wet-lab budget:

* **Residue-Level 3D PDB Contact Attribution:** Entry-level and chain-level PDB lookups routinely misattribute binding in multi-protein complexes and engineered fusion proteins. `(S)`-thalidomide sits `3.08 Å` from Cereblon (`CRBN`) in cryo-EM complex `9UUQ`, yet `47.19 Å` away from `CUL4A`; in crystal structure `5JGD`, `TAK1` and `TAB1` are fused onto a single polypeptide chain where the inhibitor touches `TAK1` (`2.92 Å`) while sitting `16.71 Å` from `TAB1`. `litmus-bio` parses mmCIF `_struct_ref_seq` residue mappings across biological assemblies (`<= 5.0 Å` heavy-atom cutoff) and separates structural contact (`STRUCTURAL_DIRECT_CONTACT_ONLY`) from functional bioactivity.
* **Stereo-Strict, Salt-Aware Identity & Mixture Quarantine:** Links single-API pharmaceutical salts (`Bupropion` ↔ `Bupropion HCl`) via order-invariant ChEMBL `parent_molecule_chembl_id` + PubChem hierarchy resolution (recovering salt-deposited assays identically whether queried by free-base SMILES, parent ID, or salt ID) and flags same-assay parent-vs-salt discordance, while strictly separating opposite `(R)`/`(S)` enantiomers, V3000/CXSMILES enhanced-stereo racemic groups (`STERAC` / `STEREL`), and CXSMILES relative stereoconfiguration (`|r|`, including trailing `.smi` titles) so an active `(R)`-isomer or relative-stereo record never confirms an untested absolute stereoisomer. Multi-drug mixtures (`Acrisorcin` = `4-hexylresorcinol` + fluorescent `9-aminoacridine`) are quarantined automatically.
* **Assay-Role, Modality, Tissue & Target-Conflict Gating:** Separates affirmative functional modulation (enzyme catalysis, cAMP, `[35S]GTPγS`, `[3H]` transporter uptake, functional `[3H]thymidine` mitogenesis) from physical radioligand/displacement binding (`[3H]`/`[125I]` competition `Ki`, biophysical `Kd`), protocol-free BindingDB rows (never overclaiming protocol-free cellular `IC50` rows as purified biochemical inhibition, and flagging same-reference opposite `Active`/`Inactive` BindingDB calls as unresolved conflicts), native non-human tissue homogenates (e.g., bovine hippocampus, rat striatum—while retaining cloned/recombinant human proteins expressed in CHO, HEK, `LtK-`, *E. coli*, or Sf9 cells), and cell-viability counter-screens (catching targets like `ERβ` where 69% of naive screen "actives" came solely from cytotoxicity plates). Normalizes Greek-letter gene aliases (`GSK3beta`/`GSK-3β` → `GSK3B`) while catching deposited accession and paralog mismatches (`AID 893` `HSD17B4` vs `2O23_B` `HSD17B10`; `GSK3A` vs `GSK3B`).
* **Empirical NIH/NCGC/Broad/Scripps Counter-Screens & Contextual Reactivity:** Cross-references 27 library-wide public counter-screens (autofluorescence `AID 587–594`, detergent-shift aggregation, luciferase, redox, plus 8 live-verified AlphaScreen TruHits / biotin / `b-His6` screens with readout-aware advisories and exact deck coverage) alongside canonical-index RDKit warhead profiling (`beta_lactam`, `acrylamide`, `propiolamide`, `sulfonyl_fluoride`, etc.)—preserving all experimental records instead of auto-deleting hits.
* **Fail-Closed `CoverageManifest`s:** Every response records exact assays checked, construct/endpoint-compatible mirror deduplication, pagination totals, pooled primary-screen cap omissions (`omitted_by_cap`), and HTTP/GraphQL/malformed-payload errors. Upstream outages, truncated counter-screen tables, dropped rows, or unrecoverable missing ChEMBL hierarchy records retain retrieved rows while abstaining strictly with `INCOMPLETE_COVERAGE` and are never cached as clean absences.

---

## Reference Findings: Protein-Swap & Calibration Benchmarks on Boltz-2

Using `litmus-bio`, we evaluated Boltz-2 (`--use_potentials`) across paired protein-swap and cofactor-matched human target panels (`< 0.40` Tanimoto to pre-cutoff PDB ligands). On the two strictly same-assay epigenetic panels (`EHMT2` and `KDM4A Tudor`), every active and matched inactive came from the **exact same screening campaign** and gave near-random scores (`0.484` and `0.547` ROC-AUC) to a frozen protein-blind 2D classifier:

| Swap Panel (`15` Pos : `15` Neg) | Intended Protein `ROC-AUC` [95% CI] | Swapped Control Protein `ROC-AUC` | Paired `ΔAUC` [95% CI] | Screen Positives Passing `prob >= 0.65` |
| :--- | :---: | :---: | :---: | :---: |
| **`15-PGDH`** (`P15428`, `AID 2429/894`) | **`0.956`** [0.853, 1.000] | `Holo LDHA + NAD+`: **`0.458`** | **`+0.498`** [0.236, 0.742] | `13 / 15` |
| **`EHMT2 / G9a`** (`Q96KQ7`, `AID 504332`) | **`0.884`** [0.733, 1.000] | `Holo 15-PGDH + NAD+`: **`0.573`** | **`+0.311`** [0.098, 0.529] | **`0 / 15`** *(max `0.500`)* |
| **`KDM4A Tudor`** (`O75164`, `AID 504339`) | **`0.849`** [0.684, 0.964] | `Holo 15-PGDH + NAD+`: **`0.356`** | **`+0.493`** [0.262, 0.720] | **`0 / 15`** *(max `0.638`)* |

Three practical takeaways stand out (full data, study-clustered close-analog Difference-in-Differences pairs, and AlphaScreen readout cross-checks in [`docs/discrimination_benchmark.md`](docs/discrimination_benchmark.md)):

1. **Mixed-source benchmarks leak 2D library origin:** Pairing ChEMBL medicinal-chemistry actives against PubChem HTS inactives allowed a 2D `ECFP4` logistic regression model **with zero protein input** to score **`0.784` mean ROC-AUC** across five targets (`0.750–0.846`). Always run `litmus check-shortcut` on every subset before folding.
2. **Rankings respond strongly to the protein—raw probabilities are uncalibrated across targets:** Swapping the protein collapsed discrimination (even when `LDHA` carried the exact same `NAD+` cofactor as `15-PGDH`), yet a fixed `prob >= 0.65` cutoff would have **discarded 30 of 30 true positives** across `EHMT2` and `KDM4A Tudor`. Treat co-folding probabilities as relative within-target rankings, not universal cutoffs.
3. **Coarse scaffold triage beats 1-step SAR cliffs:** Close-similarity analog pairs (`Tanimoto >= 0.50`) showed strong protein-dependent separation on `15-PGDH` (`11/12` positive Difference-in-Differences, `+0.321`), study-specific signal on `PIN1` (`9/10` in Liu et al. 2024 vs. `3/6` outside), and inconclusive `4/10` splits on `EHMT2` and `KDM4A Tudor`.

---

## Documentation & Artifacts

* [`docs/discrimination_benchmark.md`](docs/discrimination_benchmark.md) — Full 3-regime benchmark ledger, protein-blind shortcut audits, paired protein-swap matrices, and 95% confidence intervals.
* [`docs/litmus_gold_validation.md`](docs/litmus_gold_validation.md) — Contract regression suite (`423` offline tests across Python 3.11–3.13 + `18` unmocked `@pytest.mark.live` API canaries).
* [`docs/case_study_15pgdh.md`](docs/case_study_15pgdh.md) & [`docs/cro_rfq_pirfenidone_15pgdh.md`](docs/cro_rfq_pirfenidone_15pgdh.md) — End-to-end provenance re-audit of `15-PGDH` candidates and 1-page orthogonal LC-MS/MS wet-lab protocol.
* [`viewer/litmus_explorer.html`](viewer/litmus_explorer.html) — Standalone `3Dmol.js` WebGL pose explorer.
* [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md) — Upstream attribution and licensing terms for PubChem, ChEMBL (CC BY-SA 3.0), BindingDB (CC BY 4.0 for BindingDB-curated records), UniProt, and RCSB PDB records.

## Scope & Roadmap

* **Current (`v0.4.0`):** `Litmus Triage` (PubChem BioAssay + ChEMBL + target-centric BindingDB + residue-level RCSB PDB + 27 counter-screens with AlphaScreen readout advisories + contextual warhead reactivity with `beta_lactam` & canonical indices + Pfizer Wager `CNS MPO` + `.sdf`/`.sdf.gz`/`.parquet` verbatim I/O + zero-CDN HTML reports with expandable evidence vote drawers + 6-tool `litmus-mcp`) and `Litmus Benchmark` (`check-shortcut`, `swap-plan`, `score-swap` with strict 1-to-1 joins and `--allow-exploratory`).
* **Planned (`v0.5`):** SureChEMBL full patent-corpus resolution, multi-conformer covalent docking geometry checks, and independent decoy calibration workflows.

## Contributing & License

Code is released under the [MIT License](LICENSE) (see [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md) for bundled public bioactivity data terms).

Forks, pull requests, and adversarial issue reports—especially subtle public bioactivity database edge cases, chimeric PDB structures, or benchmark shortcuts—are very welcome. Run `uv run pytest` and `uv run ruff check src scripts tests` before opening a PR.
