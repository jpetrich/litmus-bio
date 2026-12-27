# `Litmus-Gold` Contract Regression & Live Canary Validation (`v0.4.0`)

*Updated for release `v0.4.0` (`310` offline tests + `18` live network canaries).*

## Methodological Note (Offline Regression vs. Live Canaries)

We intentionally separate two distinct verification layers so self-authored test mocks are never misrepresented as an out-of-sample statistical accuracy benchmark:

1. **Part 1 — Deterministic Offline Contract & Regression Suites (`tests/test_litmus_gold_benchmark.py` + `tests/test_external_audit_v021.py`):** `102` curated contract cases across 10 failure classes **plus** `14` external adversarial regression tests from `Litmus-v0.2.1-audit.md` **plus** a live-archived replay of all **`154` real ChEMBL `HPGD` (`CHEMBL1293255`) `"Not Active"` records** (and live verification of `20/20` ChEMBL `text_value="Not Active"` rows across `HPGD` + M5). Because offline suites use recorded/mocked payloads for fast CI reproducibility, we report exact pass counts (`K/N`) rather than claiming an out-of-sample statistical accuracy CI.
2. **Part 2 — Unmocked End-to-End Live Network Canary Suite (`tests/test_live_canaries.py` + `tests/test_external_audit_v021.py`, `@pytest.mark.live`):** Completely unmocked live audits against real PubChem PUG-REST, ChEMBL REST, UniProt REST, and RCSB PDB GraphQL APIs spanning curated targets (`P15428`, `P51659`) and **uncurated human targets** (`P00338` `LDHA`, `Q13526` `PIN1`, `P27695` `APEX1`, `P30305` `CDC25B`, `P08311` `Cathepsin G`, `P19793` `RXRα`).

---

## Part 1: Deterministic Offline Contract & Regression Suite

- **Curated Regression Cases Passed:** **`102/102`** (runtime `2.6s`, offline CI default)
- **Real ChEMBL `HPGD` `"Not Active"` Replay:** **`154/154`** classified as `Inactive` (`0` false actives)
- **Interfaces Verified End-to-End:** Python SDK (`litmus_bio.*`), Typer CLI (`litmus audit --json`), SQLite WAL cache (`LitmusCache`), and stdio MCP 2.x server (`litmus-mcp`).

| Failure Class | Cases Passed | Representative Regression Contract Locked |
| :--- | :---: | :--- |
| `conflicting_evidence` | `8/8` | O6-Benzylguanine on PIN1 (ChEMBL Active 2 uM vs AID 504891 Inactive) |
| `contextual_interference` | `10/10` | AID 589 (4-MU UV) verified wavelength Ex 340 / Em 450 nm |
| `mirror_deduplication` | `6/6` | AID 894 Active + ChEMBL mirror CHEMBL1614038 -> flagged is_mirror_duplicate=True, active_records=1 |
| `mixture_and_hygiene` | `14/14` | 4-Hexylresorcinol vs Acrisorcin (CID 24144 = 4-HR + 9-aminoacridine) |
| `negated_chembl_parsing` | `24/24` | Exact 'Not Active' string (154 HPGD trap!) |
| `outages_and_cache_immunity` | `8/8` | PubChem component 503 failure on Run 1 is NOT cached -> Run 2 still reports incomplete |
| `rcsb_graphql_and_pdb` | `6/6` | RCSB GraphQL HTTP 200 with {'errors': [...]} triggers FailedQueryRecord and is NEVER cached |
| `salt_aware_resolution` | `10/10` | Bupropion free base vs Bupropion HCl |
| `stereochemistry_hierarchy` | `8/8` | (R)-(+)-SW033291 vs unspecified SW033291 |
| `target_conflicts_and_synonyms` | `8/8` | PubChem AID 893 (HSD17B4 title vs 2O23_B PDB chain resolving via RCSB to Q99714) |

### Key Audit Fixes Permanently Locked

1. **Negated ChEMBL Outcome & Single-Point Percentage Parsing (`LG-032`–`LG-046`, `LG-093`–`LG-101` + 154-row HPGD replay):** Negation-first regex + censored `>`/`>=` handling + polarity-aware single-point `% Inhibition` (`4.2%` -> `Inactive`) and `% Residual Activity` / `% Control` (`96%` -> `Inactive`).
2. **Target-Agnostic `TargetAnnotationConflict` Detection (`LG-025`–`LG-027`, `LG-102`):** Cross-checks any AID's deposited protein accession (`UniProt`, `RefSeq NP_*`, or `PDB_chain` like `2O23_B`) against the requested UniProt entry's RefSeq/PDB xrefs via live UniProt + RCSB GraphQL resolution (zero hardcoded target dictionaries; catches both `AID 893` `2O23_B -> Q99714` and cross-family kinase conflicts).
3. **Uncapped Role-Partitioned Dynamic PubChem AID Discovery:** Removed the `< 800000` AID cap (recovering post-2014 NCATS screens like `LDHA` `AID 1347041`) and partitioned discovered AIDs into primary qHTS (`>= 1000` CIDs, up to 3) plus confirmatory/biophysical dose-response screens (`>= 10` CIDs, up to 5).
4. **RCSB GraphQL Schema & HTTP-200 Error Handling (`LG-081`–`LG-086`):** Fixed `SMILESstereo` -> `SMILES_stereo`/`SMILES`, added strict `errors` payload detection (`complete=False`, never cached), and recovered pre-cutoff `15-PGDH` co-crystals `8CVN` (`2023-03-01`) and `8CWL` (`2023-03-08`).
5. **Cache-Poisoning Immunity & Truthful `CoverageManifest` (`LG-073`–`LG-080`):** Errored upstream calls are never persisted into positive caches; `sources_searched` omits any source with zero checked assays; pagination caps are logged in `pagination_caps_hit`.
6. **Verified Counter-Screen Protocols & Tested-Clean Channels (`LG-063`–`LG-072`):** Verified live PubChem protocol wavelengths (`589`: `340/450`, `593`: `480/540`, AmpC Nitrocefin `480–490 nm`, Redox Phenol Red `610 nm`, ALDH1A1 `360/450 nm`), uncapped CID querying, and explicit `tested_clean_inactive` reporting.
7. **Cross-Database Conflicts & Mirror Deduplication (`LG-055`–`LG-062`, `LG-087`–`LG-092`):** First-class `CONFLICTING_EXPERIMENTAL_EVIDENCE` verdict (`O6-Benzylguanine` on `PIN1`, `Hycanthone` on `APEX1`), strict dataset builder zero-conflict / verified-potency invariants (including `regime_c_potency`), and observation-matched PubChem/ChEMBL mirror deduplication.
8. **v0.3.0 External Adversarial Audit Overhaul (`tests/test_external_audit_v021.py` — 14/14 offline + live):** Viability counter-screen ineligibility (`Amoxapine × ERβ`), `HIGH` conflict quarantine to `AMBIGUOUS_TARGET_ATTRIBUTION` (`ALDH1A1`/`ALDH1A2`), `IC50 < 100 µM` -> `Inconclusive` (`Cathepsin G`), `117%` agonist polarity (`RXRα`), `Aspirin SMILES + atorvastatin` synonym check, full ChEMBL (`463/463` `Gefitinib × EGFR`) & RCSB PDB (`196` `PIN1` structures) pagination, `text_value='Not Active'` (`20/20` HPGD+M5), removal of wrong curated `ITPKA`/`Geminin` targets, multi-target (`AID 1919972`) & chain-level (`1IVO_B`) conflicts, Tromethamine salt (`LENZDBCJOHFCAS`), HTTP 200/403/503 cache-poisoning immunity, and wheel `_bundled_data` packaging.
9. **v0.3.1a1–v0.3.2a2 External Audit Hardening (`tests/test_external_audit_v030.py`, `test_external_audit_v031.py`, `test_external_audit_v032.py`, `test_external_audit_v032a1.py` — `224` total offline tests + `16/16` live canaries):** Residue-level `_struct_ref_seq` assembly-aware PDB heavy-atom contacts (chimeric fusions like `5JGD` `TAK1`/`TAB1`), independent functional vs. biophysical (`Kd`) vs. structural adjudication (`38/38` EGFR `Kd` rows binding-only even on `L858R`/`T790M` mutant constructs), CXSMILES enhanced-stereo preservation across `.smi`/`.csv`/MCP (`|&1:11|`, `|o1:11|`), declared `smiles:` column enforcement (`CCC` -> propane), explicit `NOT EVALUABLE` benchmark shortcut gating when overlap removal leaves no testable targets, structured `direct_evidence_complete` fail-closed precedence on overcount/wrong-target/null rows, independent target-hash verification in `load_target_spec`, and SQLite fold replacement `run_id` updates.
10. **Batch label privacy** (`tests/test_batch_privacy.py`). Nine offline cases inspect outgoing requests with a mock HTTP transport. They cover sample labels, explicit name checks and structure lookups.
11. **v0.4.0 Provenance, Reactivity, Swap, CNS MPO, HTML Evidence Drawers & External Review Hardening (`tests/test_v04_*.py` + `tests/test_external_audit_v040.py` — `86` new offline tests + `2` new live canaries; `310` total offline tests):** 8 live-verified AlphaScreen/TruHits/Biotin/`b-His6` counter-screens with readout-aware advisories (exact-stereo clean gating, unspecified-readout non-suppression, deck coverage `k/8`, confirmatory HTRF/radioligand/absorbance precedence), target-centric privacy-safe BindingDB integration (explicit US/WO/EP patent normalization without `10.7270/` false-patent inference, fail-closed dropped/malformed row rejection, same-reference opposite-call conflict detection, protocol-free IC50/EC50 modality honesty, construct/endpoint/relation-strict mirror deduplication, corrupted `<= 0` nM rejection, 90s cold-target timeout), Greek-letter gene alias normalization (`GSK3beta`/`GSK-3β` -> `GSK3B`) preserving genuine paralog conflicts (`GSK3A` vs `GSK3B`), canonical-index RDKit warhead profiling (`beta_lactam`, `NO_ALERT_MATCHED`, `NOT_EVALUATED`), Pfizer Wager `CNS MPO` (`compute_cns_mpo` + `litmus triage --cns-mpo`), strict 1-to-1 `swap-plan` / `score-swap` joins with `--allow-exploratory` hold/partial gating, `.sdf`/`.sdf.gz`/`.parquet` I/O separating 3D molblock structure from verbatim string SD tags + V3000 `STERAC`/`STEREL` preservation, zero-CDN XSS-safe HTML triage reports with expandable per-compound experimental evidence & vote-ledger drawers (`--html`), and 6-tool `litmus-mcp` server.
