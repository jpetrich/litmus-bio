"""Adversarial unit tests for litmus_bio.chem: nuclide hygiene, mixture quarantine, stereoisomers, and synonym collisions."""

from __future__ import annotations

import pytest

from litmus_bio.chem.hygiene import (
    classify_mixture_fragments,
    evaluate_chemical_hygiene,
    standardize_single_api_parent,
)
from litmus_bio.chem.identity import (
    check_synonym_mismatch,
    classify_relationship,
    compute_morgan_tanimoto,
)

# Live-verified structures from PubChem / ChEMBL
PIRFENIDONE_SMI = "Cc1ccc(=O)n(-c2ccccc2)c1"
BUPROPION_FREE_SMI = "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1"
BUPROPION_HCL_SMI = "CC(NC(C)(C)C)C(=O)c1cccc(Cl)c1.Cl"
HEXYLRESORCINOL_SMI = "CCCCCCc1ccc(O)cc1O"
ACRISORCIN_MIXTURE_SMI = "CCCCCCC1=C(C=C(C=C1)O)O.C1=CC=C2C(=C1)C(=C3C=CC=CC3=N2)N"
SW033291_R_SMI = "CCCC[S@@+]([O-])c1sc2nc(-c3cccs3)cc(-c3ccccc3)c2c1N"
SW033291_UNSPEC_SMI = "CCCC[S+]([O-])c1sc2nc(-c3cccs3)cc(-c3ccccc3)c2c1N"
DEUTETRABENAZINE_SMI = "CC(C)C[C@@H]1C(=O)C[C@H]2c3cc(OC([2H])([2H])[2H])c(OC([2H])([2H])[2H])cc3CCN2C1"


@pytest.mark.parametrize(
    ("label", "smiles", "expected_iso"),
    [
        ("deuterium_2H", DEUTETRABENAZINE_SMI, "2H"),
        ("carbon_13C", "[13C]c1ccc(=O)n(-c2ccccc2)c1", "13C"),
        ("nitrogen_15N", "Cc1ccc(=O)[15n](-c2ccccc2)c1", "15N"),
        ("oxygen_17O", "Cc1ccc(=[17O])n(-c2ccccc2)c1", "17O"),
        ("oxygen_18O", "Cc1ccc(=[18O])n(-c2ccccc2)c1", "18O"),
    ],
)
def test_hygiene_allows_stable_scientific_isotopes(label: str, smiles: str, expected_iso: str) -> None:
    rep = evaluate_chemical_hygiene(smiles)
    assert rep.passed, f"Stable isotope {label} was falsely rejected: {rep.reasons}"
    assert expected_iso in rep.stable_isotopes_present
    assert not rep.radioactive_isotopes_present


@pytest.mark.parametrize(
    ("label", "smiles"),
    [
        ("18F_FDG", "OC[C@H]1O[C@H](O)[C@H]([18F])[C@@H](O)[C@@H]1O"),
        ("11C_tracer", "[11CH3]Oc1ccc(CN)cc1"),
        ("123I_iofetamine", "CC(NC(C)C)Cc1ccc([123I])cc1"),
        ("131I_iobenguane", "[131I]c1cccc(CNC(=N)N)c1"),
        ("223Ra_dichloride", "[Cl][223Ra][Cl]"),
        ("3H_tritium", "[3H]c1ccc(=O)n(-c2ccccc2)c1"),
        ("14C_radiocarbon", "[14C]c1ccc(=O)n(-c2ccccc2)c1"),
    ],
)
def test_hygiene_rejects_radioactive_nuclides(label: str, smiles: str) -> None:
    rep = evaluate_chemical_hygiene(smiles)
    assert not rep.passed, f"Radioactive nuclide {label} was not blocked!"
    assert any("radioactive" in r for r in rep.reasons)


@pytest.mark.parametrize(
    ("label", "smiles", "expected_substr"),
    [
        ("elemental_iodine", "II", "elemental_halogen"),
        ("sodium_lauryl_sulfate", "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]", "surfactant"),
        ("linear_c10_sulfonate", "CCCCCCCCCCS(=O)(=O)O", "surfactant"),
        ("cisplatin_platinum", "N.N.[Cl-].[Cl-].[Pt+2]", "disallowed_elements"),
        ("too_few_carbons_urea", "NC(=O)N", "too_few_carbons"),
        ("invalid_smiles", "not_a_valid_smiles!!!", "invalid_smiles"),
    ],
)
def test_hygiene_rejects_inorganics_halogens_surfactants_and_small_fragments(
    label: str, smiles: str, expected_substr: str
) -> None:
    rep = evaluate_chemical_hygiene(smiles)
    assert not rep.passed, f"{label} should have failed hygiene"
    assert any(expected_substr in r for r in rep.reasons), f"{label} reasons={rep.reasons}"


def test_single_api_salt_passes_while_acrisorcin_multi_api_mixture_is_quarantined() -> None:
    # Single-API HCl salt is cleanly mapped to parent Bupropion
    fc_hcl = classify_mixture_fragments(BUPROPION_HCL_SMI)
    assert fc_hcl.kind == "SINGLE_API_SALT_OR_SOLVATE"
    assert fc_hcl.api_fragment_count == 1
    assert fc_hcl.counterion_fragment_count == 1

    # Single-API sodium salt + hydrate passes
    fc_na = classify_mixture_fragments("Cc1ccc(C(=O)[O-])cc1.[Na+].O")
    assert fc_na.kind == "SINGLE_API_SALT_OR_SOLVATE"
    assert fc_na.api_fragment_count == 1

    # Multi-API Acrisorcin (CID 24144 = 4-hexylresorcinol + 9-aminoacridine) is STRICTLY QUARANTINED
    fc_acr = classify_mixture_fragments(ACRISORCIN_MIXTURE_SMI)
    assert fc_acr.kind == "MULTI_API_MIXTURE"
    assert fc_acr.api_fragment_count == 2
    assert fc_acr.parent_inchikey is None

    rep_acr = evaluate_chemical_hygiene(ACRISORCIN_MIXTURE_SMI)
    assert not rep_acr.passed
    assert rep_acr.fragment_kind == "MULTI_API_MIXTURE"

    with pytest.raises(ValueError, match="Multi-API mixture quarantined"):
        standardize_single_api_parent(ACRISORCIN_MIXTURE_SMI)


def test_relationship_tiers_exact_salt_stereoisomer_mixture_and_analog() -> None:
    # 1. Exact stereo
    _, p_bup, ik_bup, _ = standardize_single_api_parent(BUPROPION_FREE_SMI)
    tier_ex, tan_ex, _ = classify_relationship(p_bup, ik_bup, BUPROPION_FREE_SMI)
    assert tier_ex == "EXACT_STEREO" and tan_ex == 1.0

    # 2. Single-API salt (Bupropion HCl -> Bupropion)
    tier_salt, tan_salt, _ = classify_relationship(p_bup, ik_bup, BUPROPION_HCL_SMI)
    assert tier_salt == "SINGLE_API_SALT_OR_SOLVATE" and tan_salt == 1.0

    # 3. Multi-API mixture quarantine (Acrisorcin queried against 4-hexylresorcinol)
    _, p_hex, ik_hex, _ = standardize_single_api_parent(HEXYLRESORCINOL_SMI)
    tier_mix, _, qreason = classify_relationship(p_hex, ik_hex, ACRISORCIN_MIXTURE_SMI)
    assert tier_mix == "QUARANTINED_MULTI_API_MIXTURE"
    assert qreason is not None and "2 distinct organic APIs" in qreason

    # 4. Stereoisomer vs unspecified racemate: (R)-(+)-SW033291 (CHEMBL4091103) vs unspecified (CHEMBL4061483)
    _, p_swr, ik_swr, _ = standardize_single_api_parent(SW033291_R_SMI)
    tier_st, _, _ = classify_relationship(p_swr, ik_swr, SW033291_UNSPEC_SMI)
    assert tier_st == "STEREOISOMER_OR_RACEMATE"

    # 5. Tested analog neighbor (Morgan r=2 Tanimoto >= 0.70): ethyl vs methyl analog of SW033291
    sw_pentyl_analog = "CCCCC[S@@+]([O-])c1sc2nc(-c3cccs3)cc(-c3ccccc3)c2c1N"
    sim = compute_morgan_tanimoto(p_swr, sw_pentyl_analog)
    assert sim >= 0.70
    tier_an, tan_an, _ = classify_relationship(p_swr, ik_swr, sw_pentyl_analog)
    assert tier_an == "TESTED_ANALOG_NEIGHBOR"
    assert tan_an == sim

    # 6. Unrelated scaffold
    tier_unrel, tan_unrel, _ = classify_relationship(p_swr, ik_swr, PIRFENIDONE_SMI)
    assert tier_unrel == "UNRELATED"
    assert tan_unrel is not None and tan_unrel < 0.30


def test_synonym_mismatch_flags_dnl788_oditrasertib_vs_dnl758_eclitasertib() -> None:
    # DNL788 (Oditrasertib, expected CID 135382587) accidentally mapped to DNL758 (Eclitasertib, CID 130298939)
    warns = check_synonym_mismatch(
        supplied_name="DNL788",
        resolved_cid=130298939,
        resolved_inchikey="XUZICJHIIJCKQQ-ZDUSSCGKSA-N",
        synonyms=["Eclitasertib", "DNL758"],
    )
    assert any(w.code == "KNOWN_SYNONYM_COLLISION" for w in warns)
    assert any("135382587" in w.message for w in warns)

    # Correct CID 135382587 produces zero collision warnings
    clean_warns = check_synonym_mismatch(
        supplied_name="DNL788",
        resolved_cid=135382587,
        resolved_inchikey="CSCLQCHKUAMZOY-UHFFFAOYSA-N",
        synonyms=["Oditrasertib", "SAR443820"],
    )
    assert len(clean_warns) == 0

    # Contaminated synonym cluster mixing both INNs is flagged
    contam = check_synonym_mismatch(
        supplied_name="DNL788",
        resolved_cid=135382587,
        resolved_inchikey="CSCLQCHKUAMZOY-UHFFFAOYSA-N",
        synonyms=["Oditrasertib", "Eclitasertib"],
    )
    assert any(w.code == "CONTAMINATED_SYNONYM_CLUSTER" for w in contam)
