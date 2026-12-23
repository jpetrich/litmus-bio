# `litmus-bio`

[![CI](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An adversarial verification, experimental provenance, and benchmark-linting toolkit for small-molecule drug discovery.**

3D co-folding and docking models (`Boltz-2`, `Chai-1`, `Vina`, generative chemistry) make it cheap to generate hundreds of candidate binders on a single machine. Knowing **which predictions to trust before paying for wet-lab synthesis and assays**—and knowing whether a benchmark actually tests 3D protein recognition rather than 2D dataset shortcuts—is where pipelines break down.

`litmus-bio` sits between candidate generation and wet-lab spend. It provides:

1. **Zero-GPU Hit Triage & Experimental Provenance (`litmus triage`, `litmus audit`, `litmus-mcp`):** Audits candidate molecules against raw PubChem BioAssay (recovering hundreds of thousands of `Inactive` and `Inconclusive` screening rows omitted by curated subsets), ChEMBL, residue-level RCSB PDB contacts, and 19 library-wide NIH/NCGC artifact counter-screens—returning an explicit, fail-closed `CoverageManifest` on every query.
2. **Dataset Shortcut Linting & Deconfounded 3D Evals (`litmus check-shortcut`, `litmus benchmark`):** Catches 2D library-origin shortcuts (where a model with zero protein input scores `0.78+` ROC-AUC on property-matched benchmarks) and evaluates 3D models using paired protein-swap and cofactor-matched controls.

---

## Installation

Supports **Python 3.11, 3.12, and 3.13** on macOS and Linux. No GPU or PyTorch installation is required for provenance auditing, batch hit triage, shortcut linting, or the MCP server.

```bash
# With uv (recommended)
uv pip install "git+https://github.com/jpetrich/litmus-bio.git"

# Or clone for local development
git clone https://github.com/jpetrich/litmus-bio.git
cd litmus-bio
uv sync --dev
```

---

## 60-Second Quickstart

### 1. Batch-Triage a Virtual Screening Hit List (`.csv`, `.tsv`, or `.smi`)

Point `litmus triage` at a list of top hits from Boltz-2, DiffDock, or Vina before ordering compounds. Target-level assay tables and PDB co-crystals are prefetched once and cached locally (`~/.cache/litmus-bio`).

```bash
litmus triage --uniprot P15428 --input top50_hits.csv --output audited_hits.csv
```

> **Data privacy for proprietary hit lists:** Audits and batch triage query public web services—PubChem can receive a full parent `InChIKey` and ChEMBL can receive its connectivity prefix (even for SMILES input), alongside target accessions and any compound identifiers you submit. Only submit queries approved for external lookup. File labels and sample IDs (such as internal project codes like `PROJ-0042`) stay local by default: pass `--name-col COLUMN` (`--name-col name` for `.smi` titles) only when cross-checking public chemical names, and in Python batch dicts use `id` for local labels (`name` / `supplied_name` opt into external synonym checks).

### 2. Audit a Single `(Target, Compound)` Pair

```bash
# Human-readable Rich terminal report
litmus audit --uniprot P15428 --compound tacrine

# Strict Pydantic JSON schema for pipelines
litmus audit --uniprot P15428 --compound pirfenidone --json

# Check empirical NIH/NCGC counter-screens (autofluorescence, aggregation, luciferase, redox)
litmus interference --compound pirfenidone
```

### 3. Lint Any Active/Inactive Dataset for 2D Shortcuts (`litmus check-shortcut`)

Test whether your benchmark can be solved by physicochemical imbalances (`MW`, `cLogP`, `TPSA`, `HBD`, `HBA`) or a **protein-blind 2D `ECFP4` classifier** that never sees the protein—across both the full dataset and individual sub-arms:

```bash
litmus check-shortcut --input my_benchmark.csv --smiles-col smiles --label-col label
litmus check-shortcut --input multi_target.csv --target-col target --group-col sub_arm --json
```

### 4. Python SDK

```python
from litmus_bio import (
    audit_compound_target,
    triage_compound_batch,
    profile_assay_interference,
    check_benchmark_shortcuts,
)

result = audit_compound_target("P15428", "Cc1ccc(=O)n(-c2ccccc2)c1")
print(result.verdict, result.coverage.complete)
```

### 5. Plug Into Claude Code, Cursor, or AI Scientist Agents (`litmus-mcp`)

`litmus-bio` ships a read-only stdio Model Context Protocol (`MCP`) server exposing five tools (`audit_compound_target`, `triage_compound_batch`, `profile_assay_interference`, `find_tested_analogs`, and `get_target_benchmark`) so LLM agents verify experimental precedent with fail-closed coverage tracking instead of guessing novelty from summaries:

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

* **Residue-Level 3D PDB Contact Attribution:** Entry-level and chain-level PDB lookups routinely misattribute binding in multi-protein complexes and engineered fusion proteins. For example, `(S)`-thalidomide sits `3.08 Å` from Cereblon (`CRBN`) in cryo-EM complex `9UUQ`, yet `47.19 Å` away from `CUL4A`; in crystal structure `5JGD`, `TAK1` and `TAB1` are fused into a single polypeptide chain where the inhibitor touches `TAK1` (`2.92 Å`) while sitting `16.71 Å` from `TAB1`. `litmus-bio` parses mmCIF `_struct_ref_seq` residue mappings across biological assemblies (`<= 5.0 Å` heavy-atom cutoff) and separates structural contact (`STRUCTURAL_DIRECT_CONTACT_ONLY`) from functional bioactivity.
* **Stereo-Strict, Salt-Aware Identity & Mixture Quarantine:** Links single-API pharmaceutical salts (`Bupropion` ↔ `Bupropion HCl`) and flags same-assay parent-vs-salt discordance (`CONFLICTING_EXPERIMENTAL_EVIDENCE`), while strictly separating opposite `(R)`/`(S)` enantiomers and CXSMILES racemic groups so an active `(R)`-isomer never confirms an untested `(S)`-isomer. Multi-drug mixtures (such as `Acrisorcin`, a 2-API salt combining `4-hexylresorcinol` with fluorescent `9-aminoacridine`) are automatically quarantined.
* **Assay-Role & Target-Conflict Gating:** Separates functional enzyme/receptor modulation from biophysical `Kd` binding and cell-viability counter-screens (catching cases like `ERβ`, where 69% of naive screen "actives" came solely from cytotoxic cell-death plates), and detects deposited accession mismatches (such as `PubChem AID 893`, titled `HSD17B4` while its deposited structure `2O23_B` resolves to `HSD17B10`).
* **Empirical NIH Counter-Screens Over 2D PAINS Guesses:** Cross-references 19 library-wide NIH/NCGC reference campaigns (each testing hundreds of thousands of compounds) across UV/vis autofluorescence (`AID 587–594`), detergent-shift colloidal aggregation (`AmpC` and `Cruzain`), firefly luciferase quenching, and $\text{H}_2\text{O}_2$ redox cycling—reporting both flagged mechanisms and tested-clean channels without auto-deleting hits.
* **Fail-Closed `CoverageManifest`s:** Every response records exact assays checked, deduplicated ChEMBL/PubChem mirrors, pagination totals, and any HTTP/GraphQL errors. Upstream outages or truncated pages degrade strictly to `INCOMPLETE_COVERAGE` and are never cached as clean absences.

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
* [`docs/litmus_gold_validation.md`](docs/litmus_gold_validation.md) — Contract regression suite (`224` offline tests across Python 3.11–3.13 + `16` unmocked `@pytest.mark.live` API canaries).
* [`docs/case_study_15pgdh.md`](docs/case_study_15pgdh.md) & [`docs/cro_rfq_pirfenidone_15pgdh.md`](docs/cro_rfq_pirfenidone_15pgdh.md) — End-to-end provenance re-audit of `15-PGDH` candidates and 1-page orthogonal LC-MS/MS wet-lab protocol.
* [`viewer/litmus_explorer.html`](viewer/litmus_explorer.html) — Standalone `3Dmol.js` WebGL pose explorer.
* [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md) — Upstream attribution and licensing terms for PubChem, ChEMBL (CC BY-SA 3.0), UniProt, and RCSB PDB records.

## Scope & `v0.4` Roadmap

* **Current (`v0.3.2a2`):** PubChem BioAssay (Active, Inactive, Inconclusive), ChEMBL human `SINGLE PROTEIN` targets, residue-level RCSB PDB contacts, 19 NIH/NCGC optical/aggregation/luciferase/redox counter-screens, batch CSV/SMI triage, and zero-GPU shortcut linting.
* **Planned (`v0.4`):** AlphaScreen TruHits / bead-interference counter-screens (singlet-oxygen quenchers and biotin mimetics), BindingDB integration, and automated multi-target pocket-swap runner CLI.

## Contributing & License

Code is released under the [MIT License](LICENSE) (see [`THIRD_PARTY_DATA.md`](THIRD_PARTY_DATA.md) for bundled public bioactivity data terms).

Forks, pull requests, and adversarial issue reports—especially subtle public bioactivity database edge cases, chimeric PDB structures, or benchmark shortcuts—are very welcome. Run `uv run pytest` and `uv run ruff check src scripts tests` before opening a PR.
