"""Unit & red-team tests for litmus_bio.benchmark (stats CIs, zero-leakage scaffold CV, angle-typed H-bonds)."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from litmus_bio.benchmark.baselines import (
    assign_murcko_scaffold_folds,
    detect_covalent_electrophile,
    evaluate_property_null_checks,
    evaluate_protein_blind_shortcut,
    evaluate_scaffold_split_ecfp4_baselines,
    verify_zero_scaffold_leakage,
)
from litmus_bio.benchmark.geometry import (
    analyze_cif_binding_geometry,
    get_ligand_donor_acceptor_indices,
)
from litmus_bio.benchmark.stats import (
    bootstrap_ef_ci,
    bootstrap_pr_auc_ci,
    bootstrap_roc_auc_ci,
    bootstrap_spearman_ci,
    clopper_pearson_ci,
    evaluate_mmp_pairs,
    paired_bootstrap_delta_auc,
)


def test_clopper_pearson_and_bootstrap_cis() -> None:
    cp = clopper_pearson_ci(8, 10)
    assert cp.rate == 0.8
    assert 0.44 <= cp.ci_low <= 0.45
    assert 0.97 <= cp.ci_high <= 0.98

    cp0 = clopper_pearson_ci(0, 10)
    assert cp0.ci_low == 0.0 and 0.30 <= cp0.ci_high <= 0.32

    y_true = [1] * 15 + [0] * 30
    scores_good = [0.85 + 0.005 * i for i in range(15)] + [0.20 + 0.005 * i for i in range(30)]
    scores_rand = [0.5 + 0.001 * ((i * 7) % 11) for i in range(45)]

    roc = bootstrap_roc_auc_ci(y_true, scores_good, n_boot=400, seed=42)
    assert roc.estimate == 1.0 and roc.ci_low == 1.0 and roc.ci_high == 1.0

    pr = bootstrap_pr_auc_ci(y_true, scores_good, n_boot=400, seed=42)
    assert pr.estimate == 1.0

    ef = bootstrap_ef_ci(y_true, scores_good, frac=0.10, n_boot=400, seed=42)
    assert ef.estimate == 3.0  # 100% actives in top 10% vs 33.3% base rate -> 3.0x

    delta = paired_bootstrap_delta_auc(y_true, scores_good, scores_rand, n_boot=400, seed=42)
    assert delta.delta_a_minus_b is not None and delta.delta_a_minus_b > 0.3
    assert delta.p_value_two_sided is not None and delta.p_value_two_sided < 0.01

    sp = bootstrap_spearman_ci([1, 2, 3, 4, 5, 6, 7, 8], [1.1, 2.2, 2.9, 4.1, 5.2, 5.9, 7.1, 8.0], n_boot=400)
    assert sp.estimate is not None and sp.estimate > 0.95

    mmp = evaluate_mmp_pairs([0.8, 0.7, 0.9, 0.6, 0.85, 0.75], [0.2, 0.3, 0.4, 0.5, 0.25, 0.35])
    assert mmp["accuracy"]["k"] == 6 and mmp["accuracy"]["n"] == 6
    assert mmp["wilcoxon_p_two_sided"] is not None and mmp["wilcoxon_p_two_sided"] < 0.05


def test_murcko_scaffold_split_zero_leakage_and_baselines() -> None:
    # Two analogs per benzene/pyridine/quinoline/indole/naphthalene/pyrimidine scaffold
    smiles = [
        # Benzene derivatives (all must land in one fold)
        "c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC",
        # Pyridine derivatives
        "c1ccncc1C", "c1ccncc1CC", "c1ccncc1OC",
        # Quinoline derivatives
        "c1ccc2ncccc2c1", "Cc1ccc2ncccc2c1", "COc1ccc2ncccc2c1",
        # Indole derivatives
        "c1ccc2[nH]ccc2c1", "Cc1ccc2[nH]ccc2c1", "COc1ccc2[nH]ccc2c1",
        # Naphthalene derivatives
        "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "COc1ccc2ccccc2c1",
        # Pyrimidine derivatives
        "c1cncnc1C", "c1cncnc1CC", "c1cncnc1OC",
        # Furan / Thiophene / Benzimidazole / Imidazole
        "c1ccoc1C", "c1ccsc1C", "c1ccc2[nH]cnc2c1", "c1c[nH]cn1C",
        "c1ccc2occc2c1", "c1ccc2sccc2c1", "c1cc(C)cc(C)c1O", "c1ccc(cc1)c2ccccc2",
    ]
    y_true = [1 if i % 3 == 0 else 0 for i in range(len(smiles))]

    folds = assign_murcko_scaffold_folds(smiles, y_true, n_folds=5)
    assert verify_zero_scaffold_leakage(smiles, folds)

    res = evaluate_scaffold_split_ecfp4_baselines(smiles, y_true, n_folds=5, n_boot=200)
    assert res["zero_scaffold_leakage_verified"] is True
    assert res["ecfp4_logreg"]["roc_auc"]["estimate"] is not None

    nulls = evaluate_property_null_checks(smiles, y_true, n_boot=200)
    assert "mw" in nulls and "clogp" in nulls


def test_chemical_features_donor_acceptor_and_real_cif_geometry() -> None:
    # Pirfenidone has carbonyl oxygen acceptor (no NH/OH donor)
    pirf = Chem.MolFromSmiles("Cc1ccc(-n2ccc(=O)c(C)c2)cc1")
    assert pirf is not None
    donors, acceptors = get_ligand_donor_acceptor_indices(pirf)
    assert len(donors) == 0
    assert len(acceptors) >= 1

    # SW033291 has aniline NH2 + OH donors and sulfoxide/amide/heterocycle acceptors
    sw = Chem.MolFromSmiles("CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1")
    assert sw is not None
    sw_d, sw_a = get_ligand_donor_acceptor_indices(sw)
    assert len(sw_d) >= 1 and len(sw_a) >= 2

    # If cached 15-PGDH holo SW033291 CIF exists on disk, verify angle-typed H-bond geometry + strain
    cifs = sorted(
        Path("data/boltz_outputs").glob(
            "15-pgdh-holo_LCYAYKSMOVLVRL-HHHXNRCGSA-N_full/out/**/boltz_results_*/predictions/*/*_model_0.cif"
        )
    )
    if cifs:
        gs = analyze_cif_binding_geometry(
            cifs[0],
            "CCCC[S@@](=O)c1c(N)c2ccccc2nc1-c1cccs1",
            ligand_chain_id="C",
            cofactor_chain_ids=("B",),
            active_site_resnums={138, 148, 151, 155, 185, 206},
        )
        assert gs.min_cofactor_dist_angstrom is not None and gs.min_cofactor_dist_angstrom < 10.0
        assert gs.strain_global_kcal is not None and gs.strain_global_kcal >= 0.0
        assert gs.strain_local_kcal is not None and gs.strain_local_kcal >= 0.0


def test_protein_blind_shortcut_and_covalent_detection() -> None:
    is_cov_1, motifs_1 = detect_covalent_electrophile("O=C(CCl)Nc1ccccc1")
    assert is_cov_1 and "chloro_or_bromo_acetamide" in motifs_1
    is_cov_2, motifs_2 = detect_covalent_electrophile("C=CC(=O)Nc1ccccc1")
    assert is_cov_2 and "acrylamide_or_methacrylamide" in motifs_2
    is_cov_3, _ = detect_covalent_electrophile("CC(=O)Nc1ccccc1")
    assert not is_cov_3

    t1 = [
        {"smiles": f"O=S(=O)(N)c1ccc({'C'*i})cc1", "inchikey": f"POSONE000000{i:02d}-UHFFFAOYSA-N", "label": 1, "source": "chembl:1"}
        for i in range(1, 9)
    ] + [
        {"smiles": f"c1ccccc1{'C'*(i+1)}", "inchikey": f"NEGONE000000{i:02d}-UHFFFAOYSA-N", "label": 0, "source": "pubchem_aid894"}
        for i in range(1, 9)
    ]
    t2 = [
        {"smiles": f"O=S(=O)(N)c1ccncc1{'C'*i}", "inchikey": f"POSTWO000000{i:02d}-UHFFFAOYSA-N", "label": 1, "source": "chembl:2"}
        for i in range(1, 9)
    ] + [
        {"smiles": f"c1ccncc1{'C'*(i+1)}", "inchikey": f"NEGTWO000000{i:02d}-UHFFFAOYSA-N", "label": 0, "source": "pubchem_aid504891"}
        for i in range(1, 9)
    ]
    res = evaluate_protein_blind_shortcut({"T1": t1, "T2": t2}, n_boot=200)
    assert res["mean_protein_blind_roc_auc"] is not None and res["mean_protein_blind_roc_auc"] > 0.80
    assert res["any_shortcut_warning"] is True
