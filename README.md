# Litmus Bio

[![CI](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/jpetrich/litmus-bio/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/litmus-bio.svg)](https://pypi.org/project/litmus-bio/)
[![MIT license](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Check small-molecule hits against public experiments and test the models that predict them.**

3D co-folding and docking models like Boltz-2, Chai-1, GNINA and AutoDock Vina make it cheap to generate hundreds of candidate binders on a single machine. Knowing **which predictions to trust before paying for synthesis and assays** is harder.

`litmus-bio` sits between candidate generation and wet-lab spend. Has anyone already tested the compound against your target? How well could your model score on a benchmark without ever seeing the protein?

| Workflow | Start with | What you get |
|---|---|---|
| **Litmus Triage** | [One compound](#audit-one-compound) or [a ranked hit list](#triage-two-example-hits) | An evidence report showing which records counted, which were excluded and why |
| **Litmus Benchmark** | [A labeled dataset or model scores](#test-a-benchmark) | Checks for chemical shortcuts and a comparison with a control protein |

**[Install Litmus Bio](#install)** to use the CLI or Python API. Both workflows run on CPU without PyTorch.

![Example HTML report for pirfenidone and tacrine against human 15-PGDH, with assay counts and coverage for both compounds](docs/triage-example.png)

## Install

Requires Python 3.11–3.13 on glibc-based Linux or an Apple Silicon Mac (RDKit has no Intel Mac wheel for the required version).

For the CLI, install with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv tool install --python 3.12 litmus-bio
litmus --help
```

For the CLI and Python API inside a virtual environment, install with `pip`:

```bash
pip install litmus-bio
litmus --help
```

- **Try without installing.** `uvx --python 3.12 --from litmus-bio litmus --help`
- **Add to a `uv` project.** `uv add litmus-bio` to use `import litmus_bio` in Python alongside the CLI.
- **Parquet input.** Install the optional extra: `uv tool install --python 3.12 'litmus-bio[parquet]'` or `pip install 'litmus-bio[parquet]'`.
- **Upgrade.** `uv tool upgrade litmus-bio` or `pip install --upgrade litmus-bio`.
- **From source.** To run the locked repository checkout or develop locally, see [Contributing](#contributing).

### Try a local calculation

This example uses the SMILES structure of pirfenidone. It works offline after installation with the default settings.

```bash
litmus medchem --compound 'Cc1ccc(=O)n(-c2ccccc2)c1' --json
```

Look for `185.23` in `cns_mpo.mw` and `NO_ALERT_MATCHED` in `reactivity.tier`. These fields report molecular weight and the result of a structural alert check. Neither establishes biological activity or safety.

### Before using private compounds

**Online checks send queries to public services.** Use the public examples below first. Confirm your data policy before submitting proprietary structures.

- Audits and triage can send target accessions, full InChIKeys to PubChem and connectivity prefixes to ChEMBL. BindingDB receives the target accession. Litmus matches its records locally.
- Use a `smiles` column for structures and a separate `id` column for local labels. A generic compound query can trigger a public name search. Use `--name-col` only for names you intend to check publicly. Input labels can appear in exported reports.
- Patent searches can send **full SMILES, including salts**, to SureChEMBL. PubChem patent and vendor lookups can send InChIKeys. Optional ADMET and catalog plugins require explicit selection via `LITMUS_ADMET_PROVIDER` or `LITMUS_CATALOG_PROVIDER`, or in Python.

## Triage two example hits

Point `litmus triage` at docked poses or scored hits from Boltz-2, Chai-1, GNINA, Glide, or Vina before ordering compounds. Litmus checks raw PubChem BioAssay records, including inactive and inconclusive results that curated subsets can miss, alongside ChEMBL, BindingDB and the RCSB Protein Data Bank.

Try it on pirfenidone and tacrine against human 15-PGDH (UniProt [P15428](https://www.uniprot.org/uniprotkb/P15428/entry)). Create a hit list and run the audit from the same directory.

```bash
cat > hits.csv <<'CSV'
id,smiles
pirfenidone,Cc1ccc(=O)n(-c2ccccc2)c1
tacrine,Nc1c2ccccc2nc2c1CCCC2
CSV

litmus triage --uniprot P15428 --input hits.csv \
  --output audited_hits.csv --html triage_report.html
```

The first run can take several minutes while Litmus caches public records. Open `triage_report.html` in a browser. Each card shows the compound’s structure, with targeted covalent warheads highlighted in amber and indiscriminate electrophiles in coral. Expand **Experimental Evidence & Vote Ledger** to inspect assay endpoints, readouts and links to the source records.

In `audited_hits.csv`, start with `litmus_verdict`, `litmus_coverage_complete` and `litmus_rationale`.

Results from 29 December 2026 are shown below. Public records and coverage can change.

| Compound | What came back | What to do with it |
|---|---|---|
| Pirfenidone | Two inconclusive assay records, `PRIOR_INCONCLUSIVE_UNRESOLVED` | Inspect the readout and counter-screens before treating the curves as evidence of inhibition. |
| Tacrine | Seven inactive records, `INCOMPLETE_COVERAGE` | Keep the negative evidence. A related [PubChem structure](https://pubchem.ncbi.nlm.nih.gov/compound/160500538) failed validation, so the overall search was incomplete. |

For your own list, use CSV, TSV, SMI, SDF, gzipped SDF or Parquet. Keep the original SDF for 3D coordinates. Litmus uses the mol block for identity and preserves conflicting structure tags under `sdf_tag_*`. Add `--cns-mpo` for an estimated CNS multiparameter score.

## Audit one compound

```bash
litmus audit --uniprot P15428 --compound tacrine
litmus audit --uniprot P15428 --compound pirfenidone --json > audit.json
litmus interference --compound pirfenidone
```

Pair a human UniProt accession with a compound name, PubChem CID, ChEMBL ID, InChIKey or SMILES. If a string could be either a chemical name or a structure, use `name:` or `smiles:` to specify which you mean.

### Read the verdict alongside coverage

Check `functional_activity_confirmed`, `biophysical_binding_confirmed` and `structural_direct_contact_confirmed` independently. A structural contact, a binding measurement and a change in enzyme activity answer different questions.

- `PRIMARY_SCREEN_ACTIVE_UNCONFIRMED` means the initial hit still needs confirmation.
- `CONFLICTING_EXPERIMENTAL_EVIDENCE` points to comparable positive and negative records. Check the protocols before choosing between them.
- `INCOMPLETE_COVERAGE` means direct evidence retrieval was incomplete. The `CoverageManifest` retains the available records and identifies gaps. Check `coverage.failed_queries` and any search caps. An optional check can fail and set `coverage.complete` to false while `coverage.direct_evidence_complete` stays true.

### What standard wrappers miss

Naive database queries and standard benchmark splits fail in subtle ways that waste wet-lab budget.

**Which protein does the ligand actually touch?** In the cryo-EM complex [9UUQ](https://www.rcsb.org/structure/9UUQ), (S)-thalidomide sits 3.08 Å from cereblon (CRBN), yet 47.19 Å away from CUL4A. Even a chain-level lookup can mislead. In [5JGD](https://www.rcsb.org/structure/5JGD), TAK1 and TAB1 are fused onto a single polypeptide chain. The inhibitor touches TAK1 (2.92 Å) while sitting 16.71 Å from TAB1. Litmus maps residues to the requested protein before measuring heavy-atom contacts in the biological assembly.

**Which compound was tested?** Searching only for bupropion can miss assays deposited under bupropion hydrochloride. Litmus links single-drug salts to their parent and flags disagreements within the same assay. It keeps opposite enantiomers separate and quarantines mixtures such as Acrisorcin, which combines 4-hexylresorcinol with fluorescent 9-aminoacridine.

**What did the assay measure?** A cell-viability counter-screen can produce an “active” row without establishing target inhibition. A target label can also disagree with the deposited structure. [PubChem AID 893](https://pubchem.ncbi.nlm.nih.gov/bioassay/893) names HSD17B4, while chain B of [2O23](https://www.rcsb.org/structure/2O23) maps to HSD17B10.

**Could the readout explain the hit?** Litmus checks 26 direct counter-screens covering autofluorescence, aggregation, luciferase, redox and AlphaScreen interference. It reports activity in a separate NADH-dependent enzyme assay as a possible cross-hit. A flag tells you which readout to investigate. An untested counter-screen leaves the question open.

## Test a benchmark

**A model can learn which library a compound came from.** In five early benchmarks, we paired ChEMBL medicinal-chemistry actives with PubChem high-throughput screening inactives. A logistic regression model using 2D molecular fingerprints (ECFP4) and **zero protein input** achieved a **mean AUROC of 0.784** across the five targets (0.750–0.846).

Run `litmus check-shortcut` before folding. Then score the **same molecules** against the intended protein and a control protein. Compare how well each ranking separates actives from inactives.

### Try a bundled panel offline

This extracts the 30 archived EHMT2 compounds, prints the stored difference in ranking performance and runs a fresh shortcut check. It writes `ehmt2.json` and `candidates.csv` in the current directory.

```bash
litmus benchmark --uniprot Q96KQ7 --json > ehmt2.json
python - <<'PY'
import csv, json
with open("ehmt2.json") as source:
    panel = json.load(source)["regime_a"]
with open("candidates.csv", "w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["id", "smiles", "label"])
    for row in panel["rows"]:
        writer.writerow([row["cid"], row["smiles"], row["label"]])
print(panel["paired_intended_minus_control"]["delta_a_minus_b"])
PY
litmus check-shortcut --input candidates.csv --smiles-col smiles --label-col label
```

The archived protein swap gives a difference of `0.3111` in AUROC. In the new shortcut check, look past the `PASS` headline. A fingerprint classifier trained on four other targets scores `0.4844` AUROC. Training and testing on different scaffolds within this panel gives `0.7067`. The frozen classifier can miss patterns specific to this panel.

### Plan a comparison with your own data

Use one row per compound with a stable `id`, `smiles` and an experimental `label` (`1` active, `0` inactive). Keep predictions in separate columns. Prefer negatives from the same assay as the positives. Use `--target-col` for a multi-target check and `--group-col` for source-specific checks. Select the label column explicitly if more than one looks like an outcome.

This example uses EHMT2 as the intended target and 15-PGDH as the control. Planning calls public services to check identities, PDB overlap and evidence of activity on the control.

```bash
litmus swap-plan --input candidates.csv --id-col id --label-col label \
  --intended-uniprot Q96KQ7 --control-uniprot P15428 \
  --output swap_manifest.json
```

Read the preflight decision before spending compute. A hold means a check needs review. Missing control data cannot establish inactivity. New records may change the decision for a historical panel.

### Score existing predictions

Choose one format. You supply model scores for each compound and both targets. The commands below are alternatives. The second writes a new `paired.csv`.

| File | Columns | Rows for 30 compounds |
|---|---|---|
| `paired.csv` for `score-swap` | `id,score_intended,score_control` | 30, one per compound |
| `scores.csv` for the external backend | `uniprot_id,inchikey,score` | 60, one per compound and protein |

Use this command for paired docking energies where smaller values rank better. For probabilities, use `--higher-is-better`.

```bash
litmus score-swap --manifest swap_manifest.json \
  --predictions paired.csv --lower-is-better --output comparison.json
```

Alternatively, import a table of higher-is-better scores. Replace `my-model-v1` with the version that generated the scores.

```bash
litmus benchmark run --backend external --model-version my-model-v1 \
  --manifest swap_manifest.json --scores-csv scores.csv \
  --score-direction higher --output paired.csv --score --json > run.json
```

Identifiers must agree with the manifest. Scoring a held manifest or a subset with `score-swap` requires `--allow-exploratory` and marks the analysis exploratory. Native paired exports store directions in `_litmus_direction_intended` and `_litmus_direction_control`. Preserve those columns. For older mixed-direction exports, re-export retained predictions or orient the scores consistently before replay.

### What we learned from swapping proteins in Boltz-2

We evaluated Boltz-2 (`--use_potentials`) on three panels of 15 screen positives and 15 negatives. For EHMT2 and KDM4A Tudor, every active and matched inactive within each panel came from the **same screening campaign**. For 15-PGDH, we chose LDHA as a control because both proteins use NAD+.

Paired ΔAUROC is the intended AUROC minus the control AUROC. A positive value means the model separated the labels better on the intended protein. It cannot establish a binding mechanism.

| Boltz-2 panel | Control | Intended AUROC | Control AUROC | Paired ΔAUROC [95% CI] | Positives scoring ≥ 0.65 |
|---|---|---:|---:|---:|---:|
| [15-PGDH](data/benchmarks/litmus_benchmarks/exp4a_cofactor_control_P15428_vs_P00338_vs_Q13526.json) | LDHA with NAD+ | 0.956 | 0.458 | +0.498 [0.236, 0.742] | 13/15 |
| [EHMT2](data/benchmarks/litmus_benchmarks/exp4b_swap_Q96KQ7_vs_P15428.json) | 15-PGDH with NAD+ | 0.884 | 0.573 | +0.311 [0.098, 0.529] | 0/15 |
| [KDM4A Tudor](data/benchmarks/litmus_benchmarks/exp4b_swap_O75164_vs_P15428.json) | 15-PGDH with NAD+ | 0.849 | 0.356 | +0.493 [0.262, 0.720] | 0/15 |

**A useful ranking can still make a poor cutoff.** Swapping the protein reduced discrimination on all three panels, even when LDHA carried the same NAD+ cofactor as 15-PGDH. Yet a fixed `prob >= 0.65` cutoff would have discarded **30 of 30 screen positives** across EHMT2 and KDM4A Tudor.

**Close analogs were a harder test.** We asked whether the score gap between an active and a similar inactive was larger on the intended protein. That held for 11 of 12 pairs on 15-PGDH and only 4 of 10 on each of EHMT2 and KDM4A Tudor. On PIN1, the result depended heavily on the study (9 of 10 pairs in Liu et al. 2024, 3 of 6 elsewhere).

See the [benchmark report](docs/discrimination_benchmark.md) for the controls, confidence intervals and study-level results.

## Python and MCP

The Python API exposes the underlying evidence and coverage. This example queries public services.

```python
from litmus_bio import audit_compound_target

result = audit_compound_target("P15428", "pirfenidone")
print(result.verdict, result.coverage.direct_evidence_complete)
for failure in result.coverage.failed_queries:
    print(failure.source, failure.error)
```

For a Model Context Protocol client, run `command -v litmus-mcp` (activating your virtual environment first if you installed with `pip`). Paste the absolute path it prints into your client configuration. The server exposes 11 tools. The same data-sharing considerations apply.

```json
{
  "mcpServers": {
    "litmus-bio": {
      "command": "/absolute/path/to/litmus-mcp"
    }
  }
}
```

## More commands

Use `litmus COMMAND --help` for options. Replace filenames and structures with your own matching inputs.

| Question | Example |
|---|---|
| Does a pose pass geometry checks? | `litmus check-pose --pose complex.cif --smiles 'CCCCCCCCCCCCCCCC(=O)O'` |
| Are these ligands similar to earlier PDB entries? | `litmus check-leakage --uniprot Q96KQ7 --input candidates.csv` |
| Are there literature notices or cell line issues? | `litmus audit-lit --uniprot P15428` |
| Which patent records mention the structure? | `litmus patents --compound 'Cc1ccc(=O)n(-c2ccccc2)c1' --json` |
| What other targets have activity records? | `litmus selectivity --uniprot P15428 --compound 'Nc1c2ccccc2nc2c1CCCC2'` |
| Which vendors have listings? | `litmus buyability --compound 'Nc1c2ccccc2nc2c1CCCC2'` |
| Which model adapters are registered? | `litmus benchmark backends` |

A patent match is a lead for review. It cannot establish freedom to operate. A vendor listing does not guarantee availability.

## Data and further reading

Litmus caches public responses under `~/.cache/litmus-bio` by default. Set `LITMUS_CACHE_DIR` to choose another writable directory. On upgrade, affected entries refresh as needed without deleting the database.

- [15-PGDH case study](docs/case_study_15pgdh.md) and [historical validation report](docs/litmus_gold_validation.md) describe earlier snapshots. Current records and test counts can differ.
- [Pose explorer](viewer/litmus_explorer.html) loads 3Dmol.js from the web. The triage HTML report works offline after generation.
- [MIT license](LICENSE) covers the code. [Third-party data terms](THIRD_PARTY_DATA.md) cover the bundled public records.

## Contributing

Forks, pull requests, and adversarial issue reports—especially subtle public bioactivity database edge cases, chimeric PDB structures, or benchmark shortcuts—are very welcome. Include a minimal reproducer with public or synthetic data.

To work from source, clone the repository (or unpack a [release archive](https://github.com/jpetrich/litmus-bio/releases) if your Git client cannot clone the SHA-256 repository), sync the locked development environment, and run the offline suite and linter before opening a pull request.

```bash
git clone https://github.com/jpetrich/litmus-bio.git
cd litmus-bio
uv sync --locked --dev --python 3.12
uv run pytest -q
uv run ruff check src scripts tests
```

Run `uv run pytest -m live -v` separately to exercise public services. Results can depend on upstream data, outages and rate limits.
