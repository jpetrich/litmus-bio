"""Stage 3 tests for the contextual covalent warhead & electrophilic reactivity profiler."""

from __future__ import annotations

import pytest

import litmus_bio
from litmus_bio.chem.reactivity import COVALENT_MODELING_CAVEAT_MSG, profile_chemical_reactivity


@pytest.mark.parametrize(
    ("name", "smiles", "expected_warhead"),
    [
        # Ibrutinib (acrylamide BTK inhibitor)
        ("ibrutinib", "C=CC(=O)N1CCC[C@H](C1)n2nc(-c3ccc(Oc4ccccc4)cc3)c5c(N)ncnc25", "acrylamide"),
        # Acalabrutinib-like propiolamide
        ("propiolamide", "CC#CC(=O)N1CCC[C@H]1c2nc(c3ccc(cc3)C(=O)Nc4ccccn4)n5c2ccnc5", "propiolamide"),
        # Reversible alpha-cyanoacrylamide
        ("cyanoacrylamide", "CC(C)C=C(C#N)C(=O)N1CCN(CC1)c2ccccc2", "alpha_cyanoacrylamide"),
        # Chloroacetamide
        ("chloroacetamide", "ClCC(=O)Nc1ccc(C)cc1", "chloroacetamide"),
        # Vinyl sulfonamide
        ("vinyl_sulfonamide", "C=CS(=O)(=O)Nc1ccccc1", "vinyl_sulfonamide"),
        # Sulfonyl fluoride (SuFEx)
        ("sulfonyl_fluoride", "Cc1ccc(S(=O)(=O)F)cc1", "sulfonyl_fluoride"),
        # Aryl fluorosulfate (SuFEx)
        ("aryl_fluorosulfate", "Cc1ccc(OS(=O)(=O)F)cc1", "aryl_fluorosulfate"),
        # Epoxide
        ("epoxide", "c1ccc(CC2CO2)cc1", "epoxide_or_aziridine"),
        # Bortezomib-class boronic acid
        ("boronic_acid", "CC(C)C[C@H](NC(=O)c1ccccc1)B(O)O", "boronic_acid_or_ester"),
        # Peptidyl nitrile (nirmatrelvir-class)
        ("peptidyl_nitrile", "CC(=O)N[C@@H](CC1CCCC1)C#N", "covalent_nitrile_warhead"),
    ],
)
def test_targeted_covalent_warheads(name: str, smiles: str, expected_warhead: str) -> None:
    prof = profile_chemical_reactivity(smiles)
    assert prof.tier == "TARGETED_COVALENT_WARHEAD", (name, prof)
    assert prof.covalent_modeling_caveat is True
    assert prof.indiscriminate_reactivity_warning is False
    assert expected_warhead in prof.warhead_names
    assert len(prof.highlighted_atom_indices) >= 2
    assert any(COVALENT_MODELING_CAVEAT_MSG in a for a in prof.advisories)


@pytest.mark.parametrize(
    ("name", "smiles", "expected_alert"),
    [
        ("benzoyl_chloride", "O=C(Cl)c1ccccc1", "acyl_halide"),
        ("tosyl_chloride", "Cc1ccc(S(=O)(=O)Cl)cc1", "sulfonyl_chloride"),
        ("acetic_anhydride", "CC(=O)OC(=O)C", "anhydride"),
        ("benzyl_chloride", "ClCc1ccccc1", "benzylic_or_allylic_chloride"),
        ("phenyl_isocyanate", "O=C=Nc1ccccc1", "isocyanate_or_isothiocyanate"),
        ("benzoquinone", "O=C1C=CC(=O)C=C1", "quinone"),
        ("n_phenylmaleimide", "O=C1C=CC(=O)N1c2ccccc2", "maleimide"),
        ("rhodanine", "O=C1NC(=S)SC1=Cc2ccccc2", "rhodanine"),
        ("beta_lactone", "O=C1OCC1c2ccccc2", "beta_lactone"),
        ("peroxide", "c1ccc(COOCc2ccccc2)cc1", "peroxide"),
        ("disulfide", "c1ccc(SSc2ccccc2)cc1", "disulfide_exchange"),
        ("chalcone_enone", "O=C(/C=C/c1ccccc1)c2ccccc2", "acyclic_michael_enone"),
    ],
)
def test_indiscriminate_electrophiles(name: str, smiles: str, expected_alert: str) -> None:
    prof = profile_chemical_reactivity(smiles)
    assert prof.tier == "INDISCRIMINATE_ELECTROPHILE_OR_REACTIVE_NUISANCE", (name, prof)
    assert prof.indiscriminate_reactivity_warning is True
    assert expected_alert in prof.indiscriminate_alert_names
    assert len(prof.highlighted_atom_indices) >= 2


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("pirfenidone", "Cc1ccc(=O)n(-c2ccccc2)c1"),
        ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("gefitinib", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
        ("toloxatone", "Cc1cccc(N2CC(CO)OC2=O)c1"),
        ("benzonitrile", "N#Cc1ccccc1"),  # plain aryl nitrile is NOT a covalent warhead!
        ("donepezil", "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"),
    ],
)
def test_benign_non_covalent_drugs_are_clean(name: str, smiles: str) -> None:
    prof = profile_chemical_reactivity(smiles)
    assert prof.tier == "NON_COVALENT_CLEAN", (name, prof)
    assert prof.covalent_modeling_caveat is False
    assert prof.indiscriminate_reactivity_warning is False
    assert prof.alerts == []
    assert prof.highlighted_atom_indices == []


def test_top_level_export_and_invalid_smiles() -> None:
    assert "profile_chemical_reactivity" in litmus_bio.__all__
    with pytest.raises(ValueError, match="Invalid SMILES"):
        profile_chemical_reactivity("not_a_smiles!!!")
