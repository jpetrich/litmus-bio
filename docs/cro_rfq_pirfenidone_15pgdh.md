# Request for Quotation (RFQ): Recombinant Human 15-PGDH (`HPGD`) LC-MS/MS Confirmation Assay

**Objective:** Definitive, fluorescence-immune biochemical confirmation of **Pirfenidone** (`CHEMBL1256391`) against recombinant human 15-hydroxyprostaglandin dehydrogenase (`15-PGDH`, `UniProt P15428`), resolving two inconclusive UV-fluorescence curves (`22.4 µM`, `35.5 µM`) from the 2010 NIH qHTS screen (`PubChem AID 894`; Niesen et al., *PLoS ONE* 2010).

---

## 1. Test Articles & Mandatory Controls (Core 3-Compound Plate; Optional +2 Oral Leads)

| Role | Compound (`ChEMBL` / `CID`) | Required Form | Top Conc | Dilution Series | QC / Expected Benchmark |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Positive Control** | **(R)-(+)-SW033291** (`CHEMBL4091103` / stereospecific active enantiomer) | Commercial powder | `1 µM` | 10-pt, 3-fold (`1 µM -> 50 pM`), duplicate | `IC50 ~ 1–5 nM`, Hill `0.9–1.2` |
| **Negative Control** | **Tacrine HCl** (`CHEMBL95` / `CID 2723754`) | Commercial HCl salt | `300 µM` | 10-pt, 3-fold (`300 µM -> 15 nM`), duplicate | Inactive (`< 20%` inhibition at `57.5 µM`; 7/7 inactive in `AID 894`) |
| **Primary Test Article** | **Pirfenidone** (`CHEMBL1256391` / `CID 40632`) | Free base (solubility `> 20 mM`) | **`500 µM`** | 10-pt, 3-fold (`500 µM -> 25 nM`), duplicate | Resolves `22–35 µM` curve vs. UV autofluorescence |
| *Optional Test 2* | *(±)-Toloxatone* (`CHEMBL18116` / `CID 34521`) | Commercial racemate | `300 µM` | 10-pt, 3-fold (`300 µM -> 15 nM`), duplicate | Untested in `AID 894` / ChEMBL |
| *Optional Test 3* | *(±)-Tertatolol HCl* (`CHEMBL434200` / `CID 161777` HCl; `CID 36920` parent) | Commercial racemic HCl | `300 µM` | 10-pt, 3-fold (`300 µM -> 15 nM`), duplicate | Untested in `AID 894` / ChEMBL |

---

## 2. Assay Conditions & Kinetics (Anchored to Niesen et al., 2010)

- **Readout (Required):** **LC-MS/MS direct quantification** of `15-keto-PGE2` product formation (*m/z* `349 -> 331`) and `PGE2` depletion (*m/z* `351 -> 271`) normalized to `d4-PGE2` internal standard. *Rationale:* Pirfenidone's `AID 894` curves were flagged for potential optical autofluorescence near `NADH` `Ex 340 / Em 460 nm`; mass spectrometry eliminates optical quenching and inner-filter artifacts up to `500 µM`.
- **Enzyme:** Recombinant full-length human `15-PGDH` (`UniProt P15428`), `5 nM` final concentration (within linear initial-velocity window).
- **Buffer:** `50 mM` Tris-HCl (`pH 7.5`), **`0.01% (v/v) Triton X-100`** (mandatory non-ionic detergent control against colloidal aggregation), `1 mM` DTT, `<= 1.0% (v/v)` final `DMSO`.
- **Substrates:** `NAD+` at `1.0 mM` (saturating cofactor, matching Niesen et al. 2010 physiological holo-enzyme assay) and **`PGE2` at `5 µM`** (`~1x Km`; human `15-PGDH` reported `Km ~ 3–6 µM`, avoiding competitive-inhibitor masking).
- **Timing:** `15 min` pre-incubation (`enzyme + NAD+ + compound` at `25 °C`), initiate with `PGE2`, quench at `20 min` (`< 15%` substrate conversion) with 3x volume ice-cold acetonitrile + `100 nM` `d4-PGE2`.

---

## 3. Clinical Exposure Context & Go/No-Go Bar

- **Human Unbound PK of Pirfenidone (`801 mg TID` oral IPF regimen):** Published unbound plasma `C_u,max` is **`15–17 µM` (fed)** and **`~29 µM` (fasted)** (FDA NDA 208780 Clinical Pharmacology review; ~58% plasma protein binding, `f_u ~ 0.42`).
- **Plate QC:** `Z' >= 0.65`, `(R)-(+)-SW033291` `IC50 <= 10 nM`, `Tacrine HCl` `< 20%` inhibition at `57.5 µM`.
- **Go Bar:** Reproducible LC-MS `IC50 <= 50 µM` for Pirfenidone (within ~2x of fasted human `C_u,max`) with Hill slope `0.7–1.5` in `0.01% Triton X-100` -> advance to cellular `PGE2` stabilization in human lung fibroblasts / `hCMEC/D3` endothelial cells + `HSD17B4` counter-assay.
- **No-Go Bar:** `< 30%` inhibition at `500 µM` by LC-MS/MS -> conclusively closes the 2010 `AID 894` curve as an optical fluorescence artifact.
