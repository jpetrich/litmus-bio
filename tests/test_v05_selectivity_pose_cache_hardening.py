"""Offline regression tests for selectivity relations/overrides, pose atom occupancy policy, and cache/display hardening."""

from __future__ import annotations

import gzip
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gemmi
import httpx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.audit import bindingdb as bdb
from litmus_bio.audit import interference as inf
from litmus_bio.audit import selectivity as sel
from litmus_bio.audit.html_report import _format_endpoint_value, render_triage_html_report
from litmus_bio.audit.models import (
    AssayEvidenceItem,
    BatchTriageResult,
    CoverageManifest,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem import catalog
from litmus_bio.chem import cif_pose as cp
from litmus_bio.chem import identity as ident_mod
from litmus_bio.chem import pose_checks as pc
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene, standardize_single_api_parent
from litmus_bio.chem.identity import ChemicalIdentity, resolve_chemical_identity
from litmus_bio.config import (
    CHEMBL_MOL_CACHE_NAMESPACE,
    PUBCHEM_PROP_CID_CACHE_NAMESPACE,
    PUBCHEM_PROP_IK_CACHE_NAMESPACE,
    PUBCHEM_PROP_NAME_CACHE_NAMESPACE,
)

TACRINE_SMILES = "Nc1c2ccccc2nc2c1CCCC2"
TACRINE_INCHIKEY = "YLJREFDVOIBQDA-UHFFFAOYSA-N"
PIRFENIDONE_SMILES = "Cc1ccc(=O)n(-c2ccccc2)c1"
PIRFENIDONE_INCHIKEY = "ISWRGOKTTBVCFA-UHFFFAOYSA-N"
TOLUENE_SMILES = "Cc1ccccc1"
ANILINE_SMILES = "Nc1ccccc1"
ACRYLAMIDE_LIG_SMILES = "C=CC(=O)Nc1ccccc1"


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _tacrine_identity(
    *,
    chembl_id: str = "CHEMBL95",
    parent_chembl_ids: list[str] | None = None,
    pubchem_cid: int | None = 1935,
) -> ChemicalIdentity:
    return ChemicalIdentity(
        query="tacrine",
        query_type="name",
        display_name="Tacrine",
        raw_smiles=TACRINE_SMILES,
        parent_canonical_smiles=TACRINE_SMILES,
        parent_inchikey=TACRINE_INCHIKEY,
        inchikey_connectivity=TACRINE_INCHIKEY[:14],
        inchikey_stereo_layer=TACRINE_INCHIKEY.split("-")[1],
        pubchem_cid=pubchem_cid,
        chembl_id=chembl_id,
        parent_chembl_ids=parent_chembl_ids if parent_chembl_ids is not None else [chembl_id],
        hygiene=evaluate_chemical_hygiene(TACRINE_SMILES),
    )


def _act_row(
    activity_id: int,
    target_chembl_id: str = "CHEMBL240",
    value: object = "25",
    **overrides: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "activity_id": activity_id,
        "molecule_chembl_id": "CHEMBL95",
        "canonical_smiles": TACRINE_SMILES,
        "target_chembl_id": target_chembl_id,
        "standard_type": "IC50",
        "standard_units": "nM",
        "standard_relation": "=",
        "standard_value": value,
        "assay_type": "B",
        "target_organism": "Homo sapiens",
        "assay_description": "Human receptor inhibition",
    }
    row.update(overrides)
    return row


def _run_sel(
    db_path: Path,
    rows: list[dict[str, object]],
    *,
    intended_uniprot: str = "P15428",
    target_potency_um: float | None = None,
    target_endpoint_type: str | None = None,
    target_assay_modality: str | None = None,
    anti_targets: list[str] | None = None,
    target_meta_override: dict[str, dict[str, object]] | None = None,
) -> sel.SelectivityProfile:
    default_tmap: dict[str, tuple[str, str, str]] = {
        "CHEMBL1293255": ("P15428", "IPR002347", "PGDH"),
        "CHEMBL240": ("Q12809", "IPR003968", "KCNH2"),
        "CHEMBL220": ("P22303", "IPR000997", "ACHE"),
        "CHEMBL4235": ("P51659", "IPR002347", "HSD17B4"),
        "CHEMBL90001": ("P22303", "IPR000997", "ACHE_ALT_Z"),
        "CHEMBL90002": ("P22303", "IPR000997", "ACHE_ALT_A"),
    }

    def _serve(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/activity.json"):
            return httpx.Response(
                200,
                json={"activities": rows, "page_meta": {"total_count": len(rows), "next": None}},
            )
        if req.url.path.endswith("/target.json"):
            records = []
            for tid in req.url.params["target_chembl_id__in"].split(","):
                if target_meta_override and tid in target_meta_override:
                    records.append(target_meta_override[tid])
                    continue
                uid, ipr, name = default_tmap[tid]
                records.append(
                    {
                        "target_chembl_id": tid,
                        "pref_name": name,
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                        "target_components": [
                            {
                                "accession": uid,
                                "target_component_xrefs": [
                                    {"xref_src_db": "InterPro", "xref_id": ipr}
                                ],
                            }
                        ],
                    }
                )
            return httpx.Response(
                200,
                json={"targets": records, "page_meta": {"total_count": len(records), "next": None}},
            )
        if req.url.path.endswith(f"/{intended_uniprot}.json"):
            return httpx.Response(
                200,
                json={
                    "primaryAccession": intended_uniprot,
                    "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                },
            )
        raise AssertionError(f"Unexpected request: {req.url}")

    with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
        return sel.profile_target_selectivity(
            intended_uniprot,
            _tacrine_identity(),
            anti_targets=anti_targets,
            target_potency_um=target_potency_um,
            target_endpoint_type=target_endpoint_type,
            target_assay_modality=target_assay_modality,
            client=client,
            cache=LitmusCache(db_path),
        )


def _embed_3d_heavy(smiles: str, seed: int = 42) -> Chem.Mol:
    mol_h = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    assert AllChem.EmbedMolecule(mol_h, params) == 0
    AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=200)
    return Chem.RemoveHs(mol_h)


def _build_complex_structure(
    lig_mol: Chem.Mol,
    *,
    lig_occ: float = 1.0,
    lig_b_iso: float = 82.0,
    lig_zero_atom_indices: set[int] | None = None,
    lig_altlocs: list[tuple[str, float, float, tuple[float, float, float]]] | None = None,
    extra_protein_atoms: list[tuple[str, str, int, str, str, tuple[float, float, float], float]] | None = None,
    extra_het_atoms: list[tuple[str, str, int, str, str, tuple[float, float, float], float]] | None = None,
    n_models: int = 1,
    model1_lig_occ: float = 1.0,
    model1_zero_atom_indices: set[int] | None = None,
) -> gemmi.Structure:
    """Build a valid minimal receptor+ligand Gemmi structure with configurable occupancy and altlocs."""
    st = gemmi.Structure()
    st.name = "Boltz-2_test"
    conf = lig_mol.GetConformer(0)

    for m_idx in range(n_models):
        model = gemmi.Model(str(m_idx + 1))

        # Chain A: distant well-formed ALA residue (12 A away, zero clashes) plus optional extra protein atoms
        ch_a = gemmi.Chain("A")
        ala = gemmi.Residue()
        ala.name = "ALA"
        ala.seqid = gemmi.SeqId("10")
        for aname, elem, xyz in (
            ("N", "N", (12.0, 0.0, 0.0)),
            ("CA", "C", (13.45, 0.0, 0.0)),
            ("C", "C", (14.0, 1.4, 0.0)),
            ("O", "O", (15.2, 1.6, 0.0)),
            ("CB", "C", (14.0, -0.7, 1.2)),
        ):
            ga = gemmi.Atom()
            ga.name = aname
            ga.element = gemmi.Element(elem)
            ga.pos = gemmi.Position(*xyz)
            ga.occ = 1.0
            ga.b_iso = 85.0
            ala.add_atom(ga)
        ch_a.add_residue(ala)

        if extra_protein_atoms:
            grouped: dict[tuple[str, int], gemmi.Residue] = {}
            for _ch, rname, rnum, aname, elem, xyz, occ in extra_protein_atoms:
                key = (rname, rnum)
                if key not in grouped:
                    r = gemmi.Residue()
                    r.name = rname
                    r.seqid = gemmi.SeqId(str(rnum))
                    grouped[key] = r
                ga = gemmi.Atom()
                ga.name = aname
                ga.element = gemmi.Element(elem)
                ga.pos = gemmi.Position(*xyz)
                ga.occ = occ
                ga.b_iso = 85.0
                grouped[key].add_atom(ga)
            for res_obj in grouped.values():
                ch_a.add_residue(res_obj)
        model.add_chain(ch_a)

        # Chain B: ligand residue
        ch_b = gemmi.Chain("B")
        lig_res = gemmi.Residue()
        lig_res.name = "LIG"
        lig_res.seqid = gemmi.SeqId("1")
        lig_res.het_flag = "H"

        use_occ = lig_occ if m_idx == 0 else model1_lig_occ
        zero_idxs = (lig_zero_atom_indices or set()) if m_idx == 0 else (model1_zero_atom_indices or set())
        if lig_altlocs and m_idx == 0:
            for alt_char, alt_occ, alt_b, shift in lig_altlocs:
                for idx in range(lig_mol.GetNumAtoms()):
                    sym = lig_mol.GetAtomWithIdx(idx).GetSymbol()
                    p = conf.GetAtomPosition(idx)
                    ga = gemmi.Atom()
                    ga.name = f"{sym}{idx + 1}"
                    ga.element = gemmi.Element(sym)
                    ga.pos = gemmi.Position(p.x + shift[0], p.y + shift[1], p.z + shift[2])
                    ga.occ = 0.0 if idx in zero_idxs else alt_occ
                    ga.b_iso = alt_b
                    ga.altloc = alt_char
                    lig_res.add_atom(ga)
        else:
            for idx in range(lig_mol.GetNumAtoms()):
                sym = lig_mol.GetAtomWithIdx(idx).GetSymbol()
                p = conf.GetAtomPosition(idx)
                ga = gemmi.Atom()
                ga.name = f"{sym}{idx + 1}"
                ga.element = gemmi.Element(sym)
                ga.pos = gemmi.Position(p.x, p.y, p.z)
                ga.occ = 0.0 if idx in zero_idxs else use_occ
                ga.b_iso = lig_b_iso
                lig_res.add_atom(ga)
        ch_b.add_residue(lig_res)
        model.add_chain(ch_b)

        # Optional hetero atoms (metals / cofactors / waters) on chain C
        if extra_het_atoms:
            ch_c = gemmi.Chain("C")
            het_grouped: dict[tuple[str, int], gemmi.Residue] = {}
            for _ch, rname, rnum, aname, elem, xyz, occ in extra_het_atoms:
                key = (rname, rnum)
                if key not in het_grouped:
                    r = gemmi.Residue()
                    r.name = rname
                    r.seqid = gemmi.SeqId(str(rnum))
                    r.het_flag = "H"
                    het_grouped[key] = r
                ga = gemmi.Atom()
                ga.name = aname
                ga.element = gemmi.Element(elem)
                ga.pos = gemmi.Position(*xyz)
                ga.occ = occ
                ga.b_iso = 80.0
                het_grouped[key].add_atom(ga)
            for res_obj in het_grouped.values():
                ch_c.add_residue(res_obj)
            model.add_chain(ch_c)

        st.add_model(model)
    return st


def _write_cif(st: gemmi.Structure, path: Path) -> Path:
    doc = st.make_mmcif_document()
    doc.write_file(str(path))
    return path


def _write_pdb(st: gemmi.Structure, path: Path) -> Path:
    text = "REMARK   1 Generated by Boltz-2\n" + st.make_pdb_string()
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Section A: Selectivity Relations, Overrides & Cache/Sort Hygiene
# ---------------------------------------------------------------------------


def test_selectivity_intended_potency_relation_preserved(tmp_path: Path) -> None:
    expected_relations = [
        ("<", "<", None),
        ("<=", "<=", None),
        ("=", "=", 25.0),
        ("~", "~", None),
        ("", None, None),
    ]
    dumps: dict[str, dict[str, object]] = {}
    for idx, (raw_rel, expected_rel, expected_fold) in enumerate(expected_relations):
        prof = _run_sel(
            tmp_path / f"rel_{idx}.db",
            [
                _act_row(1, "CHEMBL1293255", "1.0", standard_relation=raw_rel),
                _act_row(2, "CHEMBL240", "25.0", standard_relation="="),
            ],
        )
        assert prof.intended_potency_um == pytest.approx(0.001)
        assert prof.intended_potency_relation == expected_rel
        if expected_fold is None:
            assert prof.min_selectivity_fold is None
        else:
            assert prof.min_selectivity_fold == pytest.approx(expected_fold)
        dumps[raw_rel] = {k: v for k, v in prof.model_dump().items() if k.startswith("intended_")}

    assert dumps["<"] != dumps["="]
    assert dumps["<"]["intended_potency_relation"] == "<"
    assert dumps["="]["intended_potency_relation"] == "="

    # Manual override preserves relation '=' and default / explicit endpoint
    ov_default = _run_sel(
        tmp_path / "ov_def.db",
        [_act_row(2, "CHEMBL240", "25.0")],
        target_potency_um=0.01,
    )
    assert ov_default.intended_potency_um == pytest.approx(0.01)
    assert ov_default.intended_potency_relation == "="
    assert ov_default.intended_endpoint_type == "IC50"
    assert ov_default.intended_assay_modality == "unspecified"
    assert ov_default.min_selectivity_fold == pytest.approx(2.5)


def test_selectivity_manual_override_endpoint_and_modality_compatibility(tmp_path: Path) -> None:
    # Untyped override defaults to IC50 / unspecified
    ic50_unspec = _run_sel(
        tmp_path / "ic50_unspec.db",
        [_act_row(1, "CHEMBL240", "25", standard_type="IC50", assay_description="Human receptor inhibition")],
        target_potency_um=0.01,
    )
    assert ic50_unspec.min_selectivity_fold == pytest.approx(2.5)

    ki_biochem = _run_sel(
        tmp_path / "ki_bio.db",
        [_act_row(1, "CHEMBL240", "25", standard_type="Ki", assay_description="Inhibition of enzyme by HTRF")],
        target_potency_um=0.01,
    )
    assert ki_biochem.min_selectivity_fold == pytest.approx(2.5)

    for idx, (off_type, off_atype, off_desc) in enumerate(
        [
            ("EC50", "B", "Human receptor inhibition"),
            ("Kd", "B", "Direct binding affinity by ITC"),
            ("IC50", "F", "Inhibition of kinase in HEK293 cells"),
            ("IC50", "B", "Direct binding affinity by SPR"),
        ]
    ):
        res = _run_sel(
            tmp_path / f"incompat_{idx}.db",
            [_act_row(1, "CHEMBL240", "25", standard_type=off_type, assay_type=off_atype, assay_description=off_desc)],
            target_potency_um=0.01,
        )
        assert res.min_selectivity_fold is None, (off_type, off_desc)

    # Explicit Kd override (both with explicit binding modality and with modality=None)
    kd_row = _act_row(1, "CHEMBL240", "25", standard_type="Kd", assay_description="Direct binding affinity by ITC")
    ic50_spr = _act_row(1, "CHEMBL240", "25", standard_type="IC50", assay_description="Direct binding affinity by SPR")
    assert (
        _run_sel(
            tmp_path / "kd_exp.db",
            [kd_row],
            target_potency_um=0.01,
            target_endpoint_type=" kd ",
            target_assay_modality=" Direct_Biophysical_Binding ",
        ).min_selectivity_fold
        == pytest.approx(2.5)
    )
    assert (
        _run_sel(
            tmp_path / "kd_auto_mod.db",
            [kd_row],
            target_potency_um=0.01,
            target_endpoint_type="Kd",
        ).min_selectivity_fold
        == pytest.approx(2.5)
    )
    assert (
        _run_sel(
            tmp_path / "kd_vs_ic50.db",
            [ic50_spr],
            target_potency_um=0.01,
            target_endpoint_type="Kd",
        ).min_selectivity_fold
        is None
    )
    assert (
        _run_sel(
            tmp_path / "kd_unspec.db",
            [kd_row],
            target_potency_um=0.01,
            target_endpoint_type="Kd",
            target_assay_modality="unspecified",
        ).min_selectivity_fold
        is None
    )

    # Explicit functional EC50 override
    ec50_func = _act_row(
        1,
        "CHEMBL240",
        "25",
        standard_type="EC50",
        assay_type="F",
        assay_description="Functional agonist activation of receptor in CHO cells",
    )
    ec50_unspec = _act_row(1, "CHEMBL240", "25", standard_type="EC50", assay_description="Human receptor assay")
    assert (
        _run_sel(
            tmp_path / "ec50_func.db",
            [ec50_func],
            target_potency_um=0.01,
            target_endpoint_type="EC50",
            target_assay_modality="functional_agonist_antagonist",
        ).min_selectivity_fold
        == pytest.approx(2.5)
    )
    assert (
        _run_sel(
            tmp_path / "ec50_mismatch.db",
            [ec50_unspec],
            target_potency_um=0.01,
            target_endpoint_type="EC50",
            target_assay_modality="functional_agonist_antagonist",
        ).min_selectivity_fold
        is None
    )

    # Explicit biophysical binding IC50 override
    ic50_cell = _act_row(
        1,
        "CHEMBL240",
        "25",
        standard_type="IC50",
        assay_type="F",
        assay_description="Inhibition in HEK293 cells",
    )
    assert (
        _run_sel(
            tmp_path / "ic50_spr_ok.db",
            [ic50_spr],
            target_potency_um=0.01,
            target_endpoint_type=" ki ",
            target_assay_modality="direct_biophysical_binding",
        ).min_selectivity_fold
        == pytest.approx(2.5)
    )
    assert (
        _run_sel(
            tmp_path / "ic50_spr_vs_cell.db",
            [ic50_cell],
            target_potency_um=0.01,
            target_endpoint_type="IC50",
            target_assay_modality="direct_biophysical_binding",
        ).min_selectivity_fold
        is None
    )


def test_selectivity_override_fail_fast_validation(tmp_path: Path) -> None:
    def _boom(req: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Network must not be touched on invalid arguments: {req.url}")

    cache = LitmusCache(tmp_path / "fail_fast.db")
    with httpx.Client(transport=httpx.MockTransport(_boom)) as client:
        for bad_pot in (True, False, np.bool_(True), 0, 0.0, -0.01, float("nan"), float("inf"), float("-inf"), "bad"):
            with pytest.raises(ValueError):
                sel.profile_target_selectivity(
                    "P15428",
                    _tacrine_identity(),
                    target_potency_um=bad_pot,  # type: ignore[arg-type]
                    client=client,
                    cache=cache,
                )

        for pot_opt in (None, 0.01):
            for bad_ep in ("", "   ", "pIC50", "UNKNOWN", 123, True):
                with pytest.raises(ValueError):
                    sel.profile_target_selectivity(
                        "P15428",
                        _tacrine_identity(),
                        target_potency_um=pot_opt,
                        target_endpoint_type=bad_ep,  # type: ignore[arg-type]
                        client=client,
                        cache=cache,
                    )
            for bad_mod in (
                "",
                "binding",
                "counterscreen_viability_toxicity",
                "off_target_selectivity",
                123,
                True,
            ):
                with pytest.raises(ValueError):
                    sel.profile_target_selectivity(
                        "P15428",
                        _tacrine_identity(),
                        target_potency_um=pot_opt,
                        target_assay_modality=bad_mod,  # type: ignore[arg-type]
                        client=client,
                        cache=cache,
                    )

        for bad_uid in (None, 123, ""):
            with pytest.raises(ValueError):
                sel.profile_target_selectivity(
                    bad_uid,  # type: ignore[arg-type]
                    _tacrine_identity(),
                    client=client,
                    cache=cache,
                )
        for bad_anti in ("Q12809", b"Q12809", [123]):
            with pytest.raises(ValueError):
                sel.profile_target_selectivity(
                    "P15428",
                    _tacrine_identity(),
                    anti_targets=bad_anti,  # type: ignore[arg-type]
                    client=client,
                    cache=cache,
                )


def test_selectivity_molar_unit_conversion_and_sort_hygiene(tmp_path: Path) -> None:
    # Shared molar converter supports fM, pM, nM, uM, µM, μM (U+03BC), mM, M, and pChEMBL fallback
    assert sel._convert_to_um("1000", "fM", None) == pytest.approx(1e-6)
    assert sel._convert_to_um("10", "pM", None) == pytest.approx(1e-5)
    assert sel._convert_to_um("25", "nM", None) == pytest.approx(0.025)
    assert sel._convert_to_um("1.5", "uM", None) == pytest.approx(1.5)
    assert sel._convert_to_um("1.5", "\u00b5M", None) == pytest.approx(1.5)
    assert sel._convert_to_um("1.5", "\u03bcM", None) == pytest.approx(1.5)
    assert sel._convert_to_um("0.01", "mM", None) == pytest.approx(10.0)
    assert sel._convert_to_um("1e-6", "M", None) == pytest.approx(1.0)
    assert sel._convert_to_um(None, None, "7.0") == pytest.approx(0.1)
    assert sel._convert_to_um("-5", "nM", "7.0") is None
    assert sel._convert_to_um(True, "nM", "7.0") is None
    assert sel._convert_to_um(float("nan"), "nM", "7.0") is None

    # Equal potency tie between "" and "=": exact "=" must outrank "" in BOTH row orders
    row_blank = _act_row(1, "CHEMBL240", "25", standard_relation="")
    row_exact = _act_row(2, "CHEMBL240", "25", standard_relation="=")
    fwd = _run_sel(tmp_path / "tie_fwd.db", [row_blank, row_exact], target_potency_um=0.01)
    rev = _run_sel(tmp_path / "tie_rev.db", [row_exact, row_blank], target_potency_um=0.01)
    assert fwd.safety_panel_hits[0].potency_relation == "="
    assert rev.safety_panel_hits[0].potency_relation == "="
    assert fwd.safety_panel_hits == rev.safety_panel_hits

    # "<" outranks "<=" which outranks "="
    row_lt = _act_row(3, "CHEMBL240", "25", standard_relation="<")
    row_le = _act_row(4, "CHEMBL240", "25", standard_relation="<=")
    p_lt = _run_sel(tmp_path / "lt.db", [row_exact, row_le, row_lt], target_potency_um=0.01)
    p_le = _run_sel(tmp_path / "le.db", [row_exact, row_le], target_potency_um=0.01)
    assert p_lt.safety_panel_hits[0].potency_relation == "<"
    assert p_le.safety_panel_hits[0].potency_relation == "<="

    # Multi-ChEMBL-target merge onto the same (acc, construct_key) is order-invariant
    t1 = _act_row(
        10,
        "CHEMBL90001",
        "25",
        assay_variant_mutation="UNDEFINED MUTATION",
        assay_description="Inhibition of mutant enzyme",
    )
    t2 = _act_row(
        11,
        "CHEMBL90002",
        "25",
        assay_variant_mutation=None,
        assay_description="Inhibition of mutant enzyme",
    )
    m_fwd = _run_sel(tmp_path / "merge_fwd.db", [t1, t2])
    m_rev = _run_sel(tmp_path / "merge_rev.db", [t2, t1])
    assert m_fwd.other_active_targets == m_rev.other_active_targets
    assert m_fwd.other_active_targets[0].chembl_target_id == "CHEMBL90001"
    assert m_fwd.other_active_targets[0].target_name == "ACHE_ALT_Z"
    assert m_fwd.other_active_targets[0].variant_mutation == "UNDEFINED MUTATION"


def test_selectivity_approx_and_unquantified_active_off_targets(tmp_path: Path) -> None:
    # 1. ~ 1 nM compatible WT off-target (with and without activity_comment="Active") abstains from fold
    for idx, extra_kw in enumerate([{}, {"activity_comment": "Active"}]):
        prof = _run_sel(
            tmp_path / f"tilde_strong_{idx}.db",
            [
                _act_row(1, "CHEMBL240", "1", standard_relation="~", **extra_kw),
                _act_row(2, "CHEMBL220", "1000", standard_relation="="),
            ],
            target_potency_um=0.01,
        )
        assert prof.min_selectivity_fold is None
        assert prof.safety_panel_hits[0].best_potency_um == pytest.approx(0.001)
        assert prof.safety_panel_hits[0].potency_relation == "~"

    # 2. ~ 5000 nM weaker WT off-target + exact = 10 nM -> exact 10 nM dominates (fold = 1.0)
    prof_weaker = _run_sel(
        tmp_path / "tilde_weaker.db",
        [
            _act_row(1, "CHEMBL240", "5000", standard_relation="~"),
            _act_row(2, "CHEMBL220", "10", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_weaker.min_selectivity_fold == pytest.approx(1.0)

    # 3. ~ 1 nM incompatible endpoint (EC50) + = 1000 nM (IC50) -> abstains
    prof_incompat = _run_sel(
        tmp_path / "tilde_incompat.db",
        [
            _act_row(1, "CHEMBL240", "1", standard_type="EC50", standard_relation="~"),
            _act_row(2, "CHEMBL220", "1000", standard_type="IC50", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_incompat.min_selectivity_fold is None

    # 4. ~ 1 nM mutant off-target + = 1000 nM WT off-target -> mutant separate, WT fold preserved
    prof_mut = _run_sel(
        tmp_path / "tilde_mut.db",
        [
            _act_row(
                1,
                "CHEMBL240",
                "1",
                standard_relation="~",
                assay_variant_mutation="T790M",
                assay_description="Inhibition of target T790M",
            ),
            _act_row(2, "CHEMBL220", "1000", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_mut.min_selectivity_fold == pytest.approx(100.0)
    assert prof_mut.safety_panel_hits[0].best_potency_um == pytest.approx(0.001)
    assert prof_mut.safety_panel_hits[0].potency_relation == "~"

    # 5. ~ 1 nM with negation or data_validity_comment is NOT active
    prof_neg = _run_sel(
        tmp_path / "tilde_neg.db",
        [
            _act_row(1, "CHEMBL240", "1", standard_relation="~", activity_comment="Not Active"),
            _act_row(2, "CHEMBL4235", "1", standard_relation="~", data_validity_comment="Outside typical range"),
            _act_row(3, "CHEMBL220", "1000", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_neg.distinct_human_targets_active == 1
    assert prof_neg.min_selectivity_fold == pytest.approx(100.0)

    # 6. Qualitative active WT off-target without quantitative potency abstains; mutant qualitative does not
    prof_qual_wt = _run_sel(
        tmp_path / "qual_wt.db",
        [
            _act_row(1, "CHEMBL240", None, standard_units="", standard_relation="", activity_comment="Active"),
            _act_row(2, "CHEMBL220", "1000", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_qual_wt.min_selectivity_fold is None

    prof_qual_mut = _run_sel(
        tmp_path / "qual_mut.db",
        [
            _act_row(
                1,
                "CHEMBL240",
                None,
                standard_units="",
                standard_relation="",
                activity_comment="Active",
                assay_variant_mutation="T790M",
            ),
            _act_row(2, "CHEMBL220", "1000", standard_relation="="),
        ],
        target_potency_um=0.01,
    )
    assert prof_qual_mut.min_selectivity_fold == pytest.approx(100.0)


def test_selectivity_uniprot_family_cache_accession_validation_and_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "uniprot_fam.db"
    cache = LitmusCache(db_path)

    payloads: list[dict[str, object]] = [
        {"primaryAccession": "Q99999", "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}]},
        {"primaryAccession": "P15428", "comments": "not_a_list"},
        {"primaryAccession": "P15428", "comments": [{"commentType": "SIMILARITY", "texts": ["not_a_dict"]}]},
        {"primaryAccession": "P15428", "uniProtKBCrossReferences": "not_a_list"},
        {"primaryAccession": "P15428", "secondaryAccessions": "not_a_list"},
        {"primaryAccession": "P15428", "comments": [], "uniProtKBCrossReferences": []},
        {
            "primaryAccession": "P99999",
            "secondaryAccessions": ["P15428"],
            "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
        },
    ]
    call_idx = 0

    def _serve(req: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        if req.url.path.endswith("/P15428.json"):
            data = payloads[call_idx]
            call_idx += 1
            return httpx.Response(200, json=data)
        if req.url.path.endswith("/activity.json"):
            return httpx.Response(200, json={"activities": [], "page_meta": {"total_count": 0, "next": None}})
        raise AssertionError(f"Unexpected URL: {req.url}")

    with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
        # 0: mismatched accession -> incomplete, not cached
        p0 = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=cache)
        assert p0.coverage.complete is False
        assert any("uniprot_accession_mismatch" in f.error for f in p0.coverage.failed_queries)
        assert cache.get_json("uniprot_family_v1", "P15428") is None

        # 1..4: malformed payloads -> incomplete, not cached
        for _ in range(4):
            pm = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=cache)
            assert pm.coverage.complete is False
            assert any(f.error == "malformed_uniprot_payload" for f in pm.coverage.failed_queries)
            assert cache.get_json("uniprot_family_v1", "P15428") is None

        # 5: empty signature -> incomplete, NOT permanently cached
        pe = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=cache)
        assert pe.coverage.complete is False
        assert cache.get_json("uniprot_family_v1", "P15428") is None

        # 6: valid secondary accession merge -> recovers complete=True and caches
        p_ok = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=cache)
        assert p_ok.coverage.complete is True
        cached_row = cache.get_json("uniprot_family_v1", "P15428")
        assert isinstance(cached_row, dict)
        assert cached_row["uniprot_id"] == "P15428"
        assert cached_row["primary_accession"] == "P99999"

    # Poisoned/legacy cached uniprot_family_v1 rows are rejected on read and refreshed
    for bad_cached in (
        {"interpro_ids": ["IPR002347"]},  # legacy missing uniprot_id/primary_accession
        {
            "uniprot_id": "Q99999",
            "primary_accession": "Q99999",
            "similarity_families": [],
            "interpro_ids": ["IPR002347"],
            "pfam_ids": [],
            "panther_stems": [],
        },
        {
            "uniprot_id": "P15428",
            "primary_accession": "P15428",
            "similarity_families": [],
            "interpro_ids": "bad",
            "pfam_ids": [],
            "panther_stems": [],
        },
    ):
        poison_db = tmp_path / f"poison_{abs(hash(str(bad_cached)))}.db"
        p_cache = LitmusCache(poison_db)
        p_cache.set_json("uniprot_family_v1", "P15428", bad_cached)
        fetched = 0

        def _healthy(req: httpx.Request) -> httpx.Response:
            nonlocal fetched
            if req.url.path.endswith("/P15428.json"):
                fetched += 1
                return httpx.Response(
                    200,
                    json={
                        "primaryAccession": "P15428",
                        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                    },
                )
            raise AssertionError(req.url)

        with httpx.Client(transport=httpx.MockTransport(_healthy)) as client:
            sig, err = sel._fetch_uniprot_family_signature("P15428", client=client, cache=p_cache)
        assert err is None
        assert fetched == 1
        assert "IPR002347" in sig.interpro_ids


def test_selectivity_activity_cache_allowed_mols_isolation_and_read_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "acts_iso.db"
    cache = LitmusCache(db_path)
    smilesless_row = {
        "activity_id": 501,
        "molecule_chembl_id": "CHEMBL100",
        "parent_molecule_chembl_id": "CHEMBL200",
        "canonical_smiles": None,
        "target_chembl_id": "CHEMBL240",
    }
    calls = 0

    def _serve(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"activities": [smilesless_row], "page_meta": {"total_count": 1, "next": None}},
        )

    with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
        # Call 1 allows both CHEMBL100 and CHEMBL200 -> caches under fingerprinted key
        acts1, _, _, _, errs1 = sel._fetch_molecule_activities(
            "CHEMBL200",
            lookup_field="parent_molecule_chembl_id",
            verified_mol_ids=["CHEMBL100", "CHEMBL200"],
            page_size=500,
            max_pages=10,
            client=client,
            cache=cache,
        )
        assert len(acts1) == 1 and errs1 == [] and calls == 1

        # Call 2 allows ONLY CHEMBL200 -> must NOT hit Call 1's cache; must fail closed on CHEMBL100 SMILES-less row
        acts2, _, _, _, errs2 = sel._fetch_molecule_activities(
            "CHEMBL200",
            lookup_field="parent_molecule_chembl_id",
            verified_mol_ids=["CHEMBL200"],
            page_size=500,
            max_pages=10,
            client=client,
            cache=cache,
        )
        assert calls == 2
        assert acts2 == []
        assert any(e.error == "missing_activity_canonical_smiles" for e in errs2)

    # Read-time corruption rejection in _fetch_molecule_activities
    plain_key = "molecule_chembl_id:CHEMBL95:500:10"
    corrupt_bundles = [
        {"candidate_records": 2, "activities": [_act_row(1)]},  # truncated
        {"candidate_records": 1, "activities": ["not_a_dict"]},
        {"candidate_records": 1, "activities": [{"molecule_chembl_id": "CHEMBL95"}]},  # missing activity_id
        {"candidate_records": 2, "activities": [_act_row(1), _act_row(1)]},  # duplicate activity_id
        {
            "candidate_records": 1,
            "activities": [{"activity_id": 9, "molecule_chembl_id": "CHEMBL999", "canonical_smiles": ""}],
        },  # unverified SMILES-less row
    ]
    for idx, bad_bundle in enumerate(corrupt_bundles):
        cdb = LitmusCache(tmp_path / f"corrupt_act_{idx}.db")
        cdb.set_json("chembl_selectivity_acts_v3", plain_key, bad_bundle)
        refetched = 0

        def _good_act(_req: httpx.Request) -> httpx.Response:
            nonlocal refetched
            refetched += 1
            return httpx.Response(
                200,
                json={"activities": [_act_row(77)], "page_meta": {"total_count": 1, "next": None}},
            )

        with httpx.Client(transport=httpx.MockTransport(_good_act)) as client:
            acts, cand_cnt, _, _, errs = sel._fetch_molecule_activities(
                "CHEMBL95",
                page_size=500,
                max_pages=10,
                client=client,
                cache=cdb,
            )
        assert refetched == 1
        assert errs == []
        assert cand_cnt == 1 and len(acts) == 1

    # Unsolicited target IDs in batch /target.json response are ignored and never cached
    tcache = LitmusCache(tmp_path / "unsolicited_targets.db")

    def _serve_targets(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "targets": [
                    {
                        "target_chembl_id": "CHEMBL240",
                        "pref_name": "KCNH2",
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                        "target_components": [{"accession": "Q12809"}],
                    },
                    {
                        "target_chembl_id": "CHEMBL_UNSOLICITED",
                        "pref_name": "Rogue",
                        "target_type": "SINGLE PROTEIN",
                        "organism": "Homo sapiens",
                        "target_components": [{"accession": "P00001"}],
                    },
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_serve_targets)) as client:
        resolved, failed = sel._fetch_chembl_targets_metadata(["CHEMBL240"], client=client, cache=tcache)
    assert failed == []
    assert list(resolved.keys()) == ["CHEMBL240"]
    assert tcache.get_json("chembl_target_meta_v3", "CHEMBL_UNSOLICITED") is None


def test_selectivity_cli_override_options_and_rich_display() -> None:
    runner = CliRunner()
    base_cov = CoverageManifest(sources_searched=["chembl_activities"], complete=True, direct_evidence_complete=True)

    # 1. --json includes intended_potency_relation and forwards endpoint & modality
    captured: dict[str, object] = {}

    def _fake_profile(uniprot: str, compound: str, **kwargs: object) -> sel.SelectivityProfile:
        captured.update(kwargs)
        return sel.SelectivityProfile(
            intended_uniprot_id=uniprot,
            parent_inchikey=TACRINE_INCHIKEY,
            chembl_molecule_id="CHEMBL95",
            intended_potency_um=0.001,
            intended_potency_relation="<",
            intended_endpoint_type="IC50",
            intended_assay_modality="unspecified",
            coverage=base_cov,
        )

    with patch.object(sel, "profile_target_selectivity", side_effect=_fake_profile):
        res_json = runner.invoke(
            cli.app,
            [
                "selectivity",
                "-u",
                "P15428",
                "-c",
                TACRINE_SMILES,
                "--target-potency-um",
                "0.01",
                "--target-endpoint-type",
                "Kd",
                "--target-assay-modality",
                "direct_biophysical_binding",
                "--json",
            ],
        )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["intended_potency_relation"] == "<"
    assert captured["target_endpoint_type"] == "Kd"
    assert captured["target_assay_modality"] == "direct_biophysical_binding"

    # 2. Invalid endpoint or modality exits non-zero (BadParameter)
    res_bad = runner.invoke(
        cli.app,
        [
            "selectivity",
            "-u",
            "P15428",
            "-c",
            TACRINE_SMILES,
            "--target-potency-um",
            "0.01",
            "--target-endpoint-type",
            "BAD_TYPE",
        ],
    )
    assert res_bad.exit_code != 0

    # 3. Rich display distinguishes "<", "=", and None (no fabricated "=")
    for rel_val, expected_snippet in (
        ("<", "< 0.001 uM (IC50)"),
        ("=", "= 0.001 uM (IC50)"),
        (None, "0.001 uM (IC50)"),
    ):
        prof_disp = sel.SelectivityProfile(
            intended_uniprot_id="P15428",
            parent_inchikey=TACRINE_INCHIKEY,
            chembl_molecule_id="CHEMBL95",
            intended_potency_um=0.001,
            intended_potency_relation=rel_val,
            intended_endpoint_type="IC50",
            coverage=base_cov,
        )
        with patch.object(sel, "profile_target_selectivity", return_value=prof_disp):
            res_rich = runner.invoke(cli.app, ["selectivity", "-u", "P15428", "-c", TACRINE_SMILES])
        assert res_rich.exit_code == 0, res_rich.output
        assert expected_snippet in res_rich.stdout
        if rel_val is None:
            assert "= 0.001 uM" not in res_rich.stdout


# ---------------------------------------------------------------------------
# Section B: Pose Checks Uniform Occupancy & Finite-Coordinate Atom Policy
# ---------------------------------------------------------------------------


def test_pose_all_zero_occupancy_ligand_fails_closed_cif_and_pdb(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)
    st = _build_complex_structure(lig, lig_occ=0.0, lig_b_iso=77.0)
    cif_path = _write_cif(st, tmp_path / "zero_lig.cif")
    pdb_path = _write_pdb(st, tmp_path / "zero_lig.pdb")

    for path in (cif_path, pdb_path):
        with pytest.raises(ValueError, match="no usable heavy atoms"):
            cp.extract_ligand_from_cif(path, TOLUENE_SMILES, chain_id="B", b_factor_is_plddt=True)
        with pytest.raises(ValueError, match="no usable heavy atoms"):
            cp.load_pose_complex(path, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
        with pytest.raises(ValueError, match="no usable heavy atoms"):
            cp.evaluate_cif_pose_strain(path, TOLUENE_SMILES, chain_id="B", b_factor_is_plddt=True)

        for bf_flag in (True, False):
            rep = pc.check_pose_plausibility(
                path, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=bf_flag
            )
            assert rep.overall_passed is False
            assert rep.checks_passed == 0
            assert rep.checks_failed == 1
            assert rep.checks_skipped == 9
            assert rep.checks[0].name == "smiles_connectivity_preserved"
            assert rep.checks[0].status == "FAIL"
            assert rep.mean_ligand_plddt is None
            assert rep.geometry is None
            assert rep.buried_unsatisfied_polar_count is None

    # CLI JSON output reports overall_passed=False and mean_ligand_plddt=None
    cli_res = CliRunner().invoke(
        cli.app,
        ["check-pose", "--pose", str(cif_path), "--smiles", TOLUENE_SMILES, "--chain", "B", "--json"],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_json = json.loads(cli_res.stdout)
    assert cli_json["overall_passed"] is False
    assert cli_json["mean_ligand_plddt"] is None


def test_pose_negative_nonfinite_occupancy_and_partial_unusable_ligand(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)
    base_cif = _write_cif(_build_complex_structure(lig, lig_occ=1.0, lig_b_iso=84.0), tmp_path / "base.cif")
    base_txt = base_cif.read_text(encoding="utf-8")

    # Negative occupancy (-0.2) on all ligand atoms
    st_neg = _build_complex_structure(lig, lig_occ=-0.2, lig_b_iso=84.0)
    cif_neg = _write_cif(st_neg, tmp_path / "neg_lig.cif")
    rep_neg = pc.check_pose_plausibility(cif_neg, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_neg.overall_passed is False
    assert rep_neg.mean_ligand_plddt is None

    # Non-finite occupancy (nan / inf) and non-finite coords (?) on ligand atoms via mmCIF text edit
    for label, repl_fn in (
        ("occ_nan", lambda line: line.replace(" 1 84", " nan 84") if "HETATM" in line else line),
        ("occ_inf", lambda line: line.replace(" 1 84", " inf 84") if "HETATM" in line else line),
    ):
        patched_lines = [repl_fn(ln) for ln in base_txt.splitlines()]
        p = tmp_path / f"{label}.cif"
        p.write_text("\n".join(patched_lines) + "\n", encoding="utf-8")
        rep = pc.check_pose_plausibility(p, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
        assert rep.overall_passed is False
        assert rep.mean_ligand_plddt is None

    # Single atom (1 of 7) with occ=0.0 -> heavy atom count mismatch and pLDDT averages only the 6 usable atoms
    st_partial = _build_complex_structure(lig, lig_occ=1.0, lig_b_iso=80.0, lig_zero_atom_indices={0})
    # Give atom 0 a wildly different B-factor (10.0) to prove it is excluded from mean_ligand_plddt
    st_partial[0]["B"][0][0].b_iso = 10.0
    cif_partial = _write_cif(st_partial, tmp_path / "partial_lig.cif")
    with pytest.raises(ValueError, match="heavy atom count mismatch"):
        cp.extract_ligand_from_cif(cif_partial, TOLUENE_SMILES, chain_id="B", b_factor_is_plddt=True)
    rep_part = pc.check_pose_plausibility(cif_partial, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_part.overall_passed is False
    assert rep_part.checks[0].status == "FAIL"
    assert rep_part.mean_ligand_plddt == pytest.approx(80.0)


def test_pose_ligand_altloc_and_partial_occupancy_resolution(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)

    # 1. Altloc A (occ=0.0, b=10) + Altloc B (occ=1.0, b=88) -> picks B
    cif_ab = _write_cif(
        _build_complex_structure(
            lig,
            lig_altlocs=[("A", 0.0, 10.0, (0.0, 0.0, 0.0)), ("B", 1.0, 88.0, (0.0, 0.0, 0.0))],
        ),
        tmp_path / "alt_zero_a.cif",
    )
    rep_ab = pc.check_pose_plausibility(cif_ab, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_ab.overall_passed is True
    assert rep_ab.checks_passed == 10
    assert rep_ab.mean_ligand_plddt == pytest.approx(88.0)

    # 2. Disordered A (occ=0.4, b=60) + B (occ=0.6, b=85) -> picks B
    cif_46 = _write_cif(
        _build_complex_structure(
            lig,
            lig_altlocs=[("A", 0.4, 60.0, (0.0, 0.0, 0.0)), ("B", 0.6, 85.0, (0.0, 0.0, 0.0))],
        ),
        tmp_path / "alt_46.cif",
    )
    rep_46 = pc.check_pose_plausibility(cif_46, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_46.overall_passed is True
    assert rep_46.mean_ligand_plddt == pytest.approx(85.0)

    # 3. Equal partial altlocs A (0.5, b=81) + B (0.5, b=92) -> deterministically picks A
    cif_55 = _write_cif(
        _build_complex_structure(
            lig,
            lig_altlocs=[("A", 0.5, 81.0, (0.0, 0.0, 0.0)), ("B", 0.5, 92.0, (0.0, 0.0, 0.0))],
        ),
        tmp_path / "alt_55.cif",
    )
    rep_55 = pc.check_pose_plausibility(cif_55, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_55.overall_passed is True
    assert rep_55.mean_ligand_plddt == pytest.approx(81.0)

    # 4. Single-conformer partial occupancy (occ=0.5) -> accepted
    cif_half = _write_cif(
        _build_complex_structure(lig, lig_occ=0.5, lig_b_iso=79.0),
        tmp_path / "half_occ.cif",
    )
    rep_half = pc.check_pose_plausibility(cif_half, TOLUENE_SMILES, ligand_chain_id="B", b_factor_is_plddt=True)
    assert rep_half.overall_passed is True
    assert rep_half.checks_passed == 10


def test_pose_multimodel_unusable_model1_rejected(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)

    cif_m1_zero = _write_cif(
        _build_complex_structure(lig, n_models=2, lig_occ=1.0, model1_lig_occ=0.0),
        tmp_path / "m1_zero.cif",
    )
    with pytest.raises(ValueError, match="Model index 1"):
        pc.check_pose_plausibility(cif_m1_zero, TOLUENE_SMILES, ligand_chain_id="B")

    cif_m1_part = _write_cif(
        _build_complex_structure(lig, n_models=2, lig_occ=1.0, model1_lig_occ=1.0, model1_zero_atom_indices={0}),
        tmp_path / "m1_part.cif",
    )
    with pytest.raises(ValueError, match="Model index 1"):
        pc.check_pose_plausibility(cif_m1_part, TOLUENE_SMILES, ligand_chain_id="B")


def test_pose_zero_and_nonfinite_metals_cofactors_waters_ignored(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)
    p0 = lig.GetConformer(0).GetAtomPosition(0)
    overlap_xyz = (p0.x, p0.y, p0.z)

    # Occupied ZN (1.0 and 0.5) overlapping ligand -> FAIL
    for occ_val in (1.0, 0.5):
        cif_zn = _write_cif(
            _build_complex_structure(
                lig,
                extra_het_atoms=[("C", "ZN", 101, "ZN", "Zn", overlap_xyz, occ_val)],
            ),
            tmp_path / f"zn_occ_{occ_val}.cif",
        )
        rep = pc.check_pose_plausibility(cif_zn, TOLUENE_SMILES, ligand_chain_id="B")
        chk_cmw = next(c for c in rep.checks if c.name == "cofactor_metal_water_clashes")
        assert chk_cmw.status == "FAIL"
        assert rep.overall_passed is False

    # Unoccupied / negative / NaN ZN overlapping ligand -> PASS with observed_value=None
    for label, occ_val in (("zero", 0.0), ("neg", -0.2)):
        cif_zn0 = _write_cif(
            _build_complex_structure(
                lig,
                extra_het_atoms=[("C", "ZN", 101, "ZN", "Zn", overlap_xyz, occ_val)],
            ),
            tmp_path / f"zn_{label}.cif",
        )
        rep = pc.check_pose_plausibility(cif_zn0, TOLUENE_SMILES, ligand_chain_id="B")
        chk_cmw = next(c for c in rep.checks if c.name == "cofactor_metal_water_clashes")
        assert chk_cmw.status == "PASS"
        assert chk_cmw.observed_value is None
        assert rep.overall_passed is True

    # NaN-coord ZN in mmCIF -> ignored, never poisons observed_value to NaN
    cif_zn_base = _write_cif(
        _build_complex_structure(
            lig,
            extra_het_atoms=[("C", "ZN", 101, "ZN", "Zn", (0.5, 0.5, 0.5), 1.0)],
        ),
        tmp_path / "zn_nan_base.cif",
    )
    zn_nan_lines = [
        ln.replace(" 0.5 ", " ? ", 1) if " ZN " in ln else ln
        for ln in cif_zn_base.read_text(encoding="utf-8").splitlines()
    ]
    cif_zn_nan = tmp_path / "zn_nan.cif"
    cif_zn_nan.write_text("\n".join(zn_nan_lines) + "\n", encoding="utf-8")
    rep_zn_nan = pc.check_pose_plausibility(cif_zn_nan, TOLUENE_SMILES, ligand_chain_id="B")
    chk_zn_nan = next(c for c in rep_zn_nan.checks if c.name == "cofactor_metal_water_clashes")
    assert chk_zn_nan.status == "PASS"
    assert chk_zn_nan.observed_value is None

    # Zero-occupancy NAD at 0.5 A -> PASS and min_cofactor_dist_angstrom is None
    cif_nad0 = _write_cif(
        _build_complex_structure(
            lig,
            extra_het_atoms=[("C", "NAD", 201, "C1", "C", (p0.x + 0.5, p0.y, p0.z), 0.0)],
        ),
        tmp_path / "nad_zero.cif",
    )
    rep_nad0 = pc.check_pose_plausibility(cif_nad0, TOLUENE_SMILES, ligand_chain_id="B")
    assert rep_nad0.overall_passed is True
    assert rep_nad0.geometry is not None
    assert rep_nad0.geometry.min_cofactor_dist_angstrom is None

    # Zero-occupancy HOH at 1.0 A (even with fail_on_water_clash=True) -> PASS
    cif_hoh0 = _write_cif(
        _build_complex_structure(
            lig,
            extra_het_atoms=[("C", "HOH", 301, "O", "O", (p0.x + 1.0, p0.y, p0.z), 0.0)],
        ),
        tmp_path / "hoh_zero.cif",
    )
    rep_hoh0 = pc.check_pose_plausibility(
        cif_hoh0, TOLUENE_SMILES, ligand_chain_id="B", fail_on_water_clash=True
    )
    assert rep_hoh0.overall_passed is True
    chk_hoh0 = next(c for c in rep_hoh0.checks if c.name == "cofactor_metal_water_clashes")
    assert chk_hoh0.status == "PASS"


def test_pose_geometry_buried_polar_and_covalent_nucleophile_occupancy(tmp_path: Path) -> None:
    # 1. Covalent warhead nucleophile: zero-occupancy CYS113.SG ignored, occupied CYS113.SG detected
    cov_lig = _embed_3d_heavy(ACRYLAMIDE_LIG_SMILES)
    p_wh = cov_lig.GetConformer(0).GetAtomPosition(0)
    sg_xyz = (p_wh.x, p_wh.y, p_wh.z + 3.2)

    cif_cov0 = _write_cif(
        _build_complex_structure(
            cov_lig,
            extra_protein_atoms=[("A", "CYS", 113, "SG", "S", sg_xyz, 0.0)],
        ),
        tmp_path / "cov_zero.cif",
    )
    rep_cov0 = pc.check_pose_plausibility(
        cif_cov0, ACRYLAMIDE_LIG_SMILES, ligand_chain_id="B", covalent_residue="CYS113"
    )
    assert rep_cov0.diagnostics["covalent_warhead_geometry"]["residue_found"] is False

    cif_cov1 = _write_cif(
        _build_complex_structure(
            cov_lig,
            extra_protein_atoms=[("A", "CYS", 113, "SG", "S", sg_xyz, 1.0)],
        ),
        tmp_path / "cov_occ.cif",
    )
    rep_cov1 = pc.check_pose_plausibility(
        cif_cov1, ACRYLAMIDE_LIG_SMILES, ligand_chain_id="B", covalent_residue="CYS113"
    )
    assert rep_cov1.diagnostics["covalent_warhead_geometry"]["target_residue"] == "A:CYS113"

    # 2. Buried polar N on aniline: buried by an occupied hydrophobic ALA.CB at 3.5 A;
    #    zero-occupancy ZN (2.1 A), HOH (2.8 A), and SER.OG (2.8 A) must NOT satisfy it!
    ani = _embed_3d_heavy(ANILINE_SMILES)
    n_idx = next(a.GetIdx() for a in ani.GetAtoms() if a.GetAtomicNum() == 7)
    pn = ani.GetConformer(0).GetAtomPosition(n_idx)

    cif_bp = _write_cif(
        _build_complex_structure(
            ani,
            extra_protein_atoms=[
                ("A", "ALA", 50, "CB", "C", (pn.x, pn.y, pn.z + 3.5), 1.0),
                ("A", "SER", 51, "OG", "O", (pn.x, pn.y + 2.8, pn.z), 0.0),
                ("A", "SER", 51, "CB", "C", (pn.x, pn.y + 4.2, pn.z), 0.0),
            ],
            extra_het_atoms=[
                ("C", "ZN", 101, "ZN", "Zn", (pn.x + 2.1, pn.y, pn.z), 0.0),
                ("C", "HOH", 102, "O", "O", (pn.x - 2.8, pn.y, pn.z), 0.0),
            ],
        ),
        tmp_path / "buried_polar_zero_helpers.cif",
    )
    rep_bp = pc.check_pose_plausibility(cif_bp, ANILINE_SMILES, ligand_chain_id="B")
    assert rep_bp.geometry is not None
    assert rep_bp.geometry.total_hbonds == 0
    assert rep_bp.buried_unsatisfied_polar_count == 1

    # NaN-coord protein atom alongside occupied ALA.CB at 3.5 A must NOT corrupt buried_unsatisfied_polar_count to 0
    cif_nan_prot = _write_cif(
        _build_complex_structure(
            ani,
            extra_protein_atoms=[
                ("A", "ALA", 50, "CB", "C", (pn.x, pn.y, pn.z + 3.5), 1.0),
                ("A", "VAL", 52, "CG1", "C", (9.123, 9.456, 9.789), 1.0),
            ],
        ),
        tmp_path / "nan_prot_base.cif",
    )
    nan_prot_lines = [
        ln.replace("9.123", "?", 1) if "VAL" in ln else ln
        for ln in cif_nan_prot.read_text(encoding="utf-8").splitlines()
    ]
    cif_nan_prot_p = tmp_path / "nan_prot.cif"
    cif_nan_prot_p.write_text("\n".join(nan_prot_lines) + "\n", encoding="utf-8")
    rep_nan_prot = pc.check_pose_plausibility(cif_nan_prot_p, ANILINE_SMILES, ligand_chain_id="B")
    assert rep_nan_prot.buried_unsatisfied_polar_count == 1


def test_pose_sdk_numeric_boundary_validation(tmp_path: Path) -> None:
    lig = _embed_3d_heavy(TOLUENE_SMILES)
    cif_ok = _write_cif(_build_complex_structure(lig), tmp_path / "ok.cif")

    for bad_thr in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(ValueError):
            pc.check_pose_plausibility(cif_ok, TOLUENE_SMILES, local_strain_threshold_kcal=bad_thr)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pc.check_pose_plausibility(cif_ok, TOLUENE_SMILES, global_strain_threshold_kcal=bad_thr)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        pc.check_pose_plausibility(cif_ok, TOLUENE_SMILES, pose_index=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        cp.evaluate_cif_pose_strain(cif_ok, TOLUENE_SMILES, n_conformers=0)
    with pytest.raises(ValueError):
        cp.evaluate_cif_pose_strain(cif_ok, TOLUENE_SMILES, n_conformers=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cp.evaluate_cif_pose_strain(cif_ok, TOLUENE_SMILES, random_seed=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Section C: BindingDB, Interference, HTML Report, Identity & Catalog
# ---------------------------------------------------------------------------


def test_bindingdb_stereoisomer_mixture_precision_tilde_comments_and_cache_ttl(tmp_path: Path) -> None:
    r_ibu = "C[C@H](C(=O)O)c1ccc(CC(C)C)cc1"
    s_ibu = "C[C@@H](C(=O)O)c1ccc(CC(C)C)cc1"
    rac_rs = f"{r_ibu}.{s_ibu}"
    rac_sr = f"{s_ibu}.{r_ibu}"
    multi_api = f"{r_ibu}.{TACRINE_SMILES}"

    # 1. STEREOISOMER_MIXTURE indexing never crashes and matches strictly as STEREOISOMER_OR_RACEMATE
    _, _, r_ik, _ = standardize_single_api_parent(r_ibu)
    r_ident = ChemicalIdentity(
        query=f"smiles:{r_ibu}",
        query_type="smiles",
        display_name="(R)-Ibuprofen",
        raw_smiles=r_ibu,
        parent_canonical_smiles=r_ibu,
        parent_inchikey=r_ik,
        inchikey_connectivity=r_ik[:14],
        inchikey_stereo_layer=r_ik.split("-")[1],
        hygiene=evaluate_chemical_hygiene(r_ibu),
    )
    rows_rs = [{"monomer_id": "101", "smiles": rac_rs, "affinity_type": "IC50", "affinity_raw": "50", "target_name": "COX1"}]
    rows_sr = [{"monomer_id": "101", "smiles": rac_sr, "affinity_type": "IC50", "affinity_raw": "50", "target_name": "COX1"}]
    rows_multi = [{"monomer_id": "102", "smiles": multi_api, "affinity_type": "IC50", "affinity_raw": "50", "target_name": "COX1"}]

    idx_rs = bdb.index_bindingdb_rows_by_connectivity(rows_rs)
    idx_sr = bdb.index_bindingdb_rows_by_connectivity(rows_sr)
    idx_multi = bdb.index_bindingdb_rows_by_connectivity(rows_multi)
    assert r_ik[:14] in idx_rs and r_ik[:14] in idx_sr
    assert idx_multi == {}

    m_rs = bdb.match_bindingdb_records_for_identity("P23219", r_ident, idx_rs)
    m_sr = bdb.match_bindingdb_records_for_identity("P23219", r_ident, idx_sr)
    assert len(m_rs) == 1 and len(m_sr) == 1
    assert m_rs[0].relationship == "STEREOISOMER_OR_RACEMATE"
    assert m_sr[0].relationship == "STEREOISOMER_OR_RACEMATE"

    # 2. Sub-pM precision, ~ qualifier, and bool rejection in parse_bindingdb_affinity
    assert bdb.parse_bindingdb_affinity("0.0001") == ("=", pytest.approx(1e-7), "Active")
    assert bdb.parse_bindingdb_affinity(">0.0001") == (">", pytest.approx(1e-7), "Inconclusive")
    assert bdb.parse_bindingdb_affinity("~ 50") == ("~", pytest.approx(0.05), "Inconclusive")
    assert bdb.parse_bindingdb_affinity("~0") == ("~", None, "Unspecified")
    assert bdb.parse_bindingdb_affinity(True) == (None, None, "Unspecified")

    # 3. Comment formatting: zero operator doubling and zero fabricated "="
    comment_rows = [
        {"monomer_id": "1", "smiles": r_ibu, "affinity_type": "IC50", "affinity_raw": ">10000", "target_name": "COX1"},
        {"monomer_id": "2", "smiles": r_ibu, "affinity_type": "Ki", "affinity_raw": "<1.5", "target_name": "COX1"},
        {"monomer_id": "3", "smiles": r_ibu, "affinity_type": "Ki", "affinity_raw": ">= 50000", "target_name": "COX1"},
        {"monomer_id": "4", "smiles": r_ibu, "affinity_type": "IC50", "affinity_raw": "~ 50", "target_name": "COX1"},
        {"monomer_id": "5", "smiles": r_ibu, "affinity_type": "IC50", "affinity_raw": "42.0", "target_name": "COX1"},
        {"monomer_id": "6", "smiles": r_ibu, "affinity_type": "IC50", "affinity_raw": "ND", "target_name": "COX1"},
    ]
    matched_comments = {
        rec.substance_or_activity_id: rec.comment
        for rec in bdb.match_bindingdb_records_for_identity(
            "P23219", r_ident, bdb.index_bindingdb_rows_by_connectivity(comment_rows)
        )
    }
    assert matched_comments["BDBM1"] == "IC50>10000 nM"
    assert matched_comments["BDBM2"] == "Ki<1.5 nM"
    assert matched_comments["BDBM3"] == "Ki>=50000 nM"
    assert matched_comments["BDBM4"] == "IC50~50 nM"
    assert matched_comments["BDBM5"] == "IC50=42.0 nM"
    assert matched_comments["BDBM6"] == "IC50 ND nM"

    # 4. _normalize_bindingdb_payload rejects bool/float/negative bdb.hit and non-string smile
    for bad_hit in (True, False, 1.5, -1, "bad"):
        assert (
            bdb._normalize_bindingdb_payload(
                {"getLigandsByUniprotsResponse": {"bdb.hit": bad_hit, "affinities": []}}
            )
            is None
        )
    assert (
        bdb._normalize_bindingdb_payload(
            {"getLigandsByUniprotsResponse": {"bdb.hit": 1, "affinities": [{"smile": 12345}]}}
        )
        is None
    )

    # 5. bindingdb_uniprot_v3 empty-200 bounded TTL (with cached_at_utc) & corrupt row eviction
    cache = LitmusCache(tmp_path / "bdb_ttl.db")
    # Legacy bindingdb_uniprot_v2 entry is ignored
    cache.set_json("bindingdb_uniprot_v2", "bdb:P15428:10000000", {"rows": []})
    phase = {"step": 0}

    def _serve_bdb(_req: httpx.Request) -> httpx.Response:
        phase["step"] += 1
        if phase["step"] == 1:
            return httpx.Response(200, text="")
        return httpx.Response(
            200,
            json={
                "getLigandsByUniprotsResponse": {
                    "bdb.hit": 1,
                    "affinities": [
                        {"monomerid": "77", "smile": TACRINE_SMILES, "affinity_type": "IC50", "affinity": "50"}
                    ],
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_serve_bdb)) as client:
        rows1, err1 = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache)
        assert err1 is None and rows1 == [] and phase["step"] == 1
        cached_empty = cache.get_json("bindingdb_uniprot_v3", "bdb:P15428:10000000")
        assert isinstance(cached_empty, dict) and cached_empty.get("rows") == []
        assert isinstance(cached_empty.get("cached_at_utc"), str)
        datetime.fromisoformat(cached_empty["cached_at_utc"])

        # Fresh cache hit does not hit network
        rows2, err2 = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache)
        assert err2 is None and rows2 == [] and phase["step"] == 1

        # Un-timestamped empty payload in bindingdb_uniprot_v3 is treated as expired and re-fetched
        cache.set_json("bindingdb_uniprot_v3", "bdb:P15428:10000000", {"rows": []})
        rows3, err3 = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache)
        assert err3 is None and len(rows3) == 1 and phase["step"] == 2

        # Expired cached_at_utc beyond 7-day TTL triggers re-fetch and recovers
        old_iso = (datetime.now(UTC) - timedelta(days=8)).isoformat()
        cache.set_json(
            "bindingdb_uniprot_v3",
            "bdb:P15428:10000000",
            {"rows": [], "cached_at_utc": old_iso},
        )
        rows3b, err3b = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache)
        assert err3b is None and len(rows3b) == 1 and phase["step"] == 3

        # Corrupt cached rows trigger clean re-fetch
        cache.set_json("bindingdb_uniprot_v3", "bdb:P15428:10000000", {"rows": [{"smiles": "NOT_SMILES%%%"}]})
        rows4, err4 = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", client=client, cache=cache)
        assert err4 is None and len(rows4) == 1 and phase["step"] == 4

        # refresh=True bypasses fresh cache
        rows5, err5 = bdb.fetch_bindingdb_ligands_for_uniprot("P15428", refresh=True, client=client, cache=cache)
        assert err5 is None and len(rows5) == 1 and phase["step"] == 5


def test_interference_dynamic_cache_dir_404_fault_atomic_gzip_and_aid_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litmus_bio.audit.interference.time.sleep", lambda _s: None)
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)

    # 1. Dynamic LITMUS_CACHE_DIR override routes _load_or_fetch_aid_concise after import
    dyn_root = tmp_path / "dyn_cache_root"
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(dyn_root))
    concise_payload = {
        "Table": {
            "Columns": {"Column": ["SID", "CID", "Activity Outcome", "Activity Value [uM]"]},
            "Row": [{"Cell": ["10", "1935", "Inactive", ""]}],
        }
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_payload))) as client:
        tbl, err = inf._load_or_fetch_aid_concise(587, client=client)
    assert err is None and tbl is not None and 1935 in tbl
    expected_gz = dyn_root / "pubchem_aids" / "aid_587_by_cid.json.gz"
    assert expected_gz.is_file()

    # Corrupt gzip file is unlinked and re-fetched cleanly
    expected_gz.write_bytes(b"not_valid_gzip_bytes")
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_payload))) as client:
        tbl_rec, err_rec = inf._load_or_fetch_aid_concise(587, client=client)
    assert err_rec is None and tbl_rec is not None and 1935 in tbl_rec

    # Corrupt schema inside valid gzip is unlinked and re-fetched cleanly
    expected_gz.write_bytes(gzip.compress(json.dumps({"not_a_cid": "bad"}).encode("utf-8")))
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_payload))) as client:
        tbl_rec2, err_rec2 = inf._load_or_fetch_aid_concise(587, client=client)
    assert err_rec2 is None and tbl_rec2 is not None and 1935 in tbl_rec2

    # patch.object(inf, "PUBCHEM_AID_CACHE_DIR", ...) is still honored
    patched_dir = tmp_path / "patched_aids"
    with (
        patch.object(inf, "PUBCHEM_AID_CACHE_DIR", patched_dir),
        httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_payload))) as client,
    ):
        tbl_p, err_p = inf._load_or_fetch_aid_concise(588, client=client)
    assert err_p is None and tbl_p is not None
    assert (patched_dir / "aid_588_by_cid.json.gz").is_file()

    # rows with 0 valid CIDs -> fail closed without writing cache
    zero_cid_payload = {
        "Table": {
            "Columns": {"Column": ["SID", "CID", "Activity Outcome"]},
            "Row": [{"Cell": ["10", "", "Active"]}],
        }
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=zero_cid_payload))) as client:
        tbl_z, err_z = inf._load_or_fetch_aid_concise(589, client=client, cache_dir=tmp_path / "zero_cid")
    assert tbl_z is None and err_z is not None and "0_valid_cids" in err_z.error
    assert not (tmp_path / "zero_cid" / "aid_589_by_cid.json.gz").exists()

    # 2. verify_counter_screen_metadata rejects malformed container, mismatched AID, missing AID, and corrupt cache
    mcache = LitmusCache(tmp_path / "meta.db")
    bad_payloads = [
        ({}, "unexpected_pubchem_description_schema"),
        ({"PC_AssayContainer": []}, "unexpected_pubchem_description_schema"),
        (
            {"PC_AssayContainer": [{"assay": {"descr": {"aid": {"id": 999}, "name": "Texas Red"}}}]},
            "pubchem_aid_mismatch",
        ),
        (
            {"PC_AssayContainer": [{"assay": {"descr": {"name": "Texas Red assay", "protocol": ["texas red"]}}}]},
            "pubchem_aid_missing_id",
        ),
    ]
    for payload, expected_err in bad_payloads:
        with httpx.Client(transport=httpx.MockTransport(lambda _r, p=payload: httpx.Response(200, json=p))) as client:
            meta, err = inf.verify_counter_screen_metadata(587, client=client, cache=mcache)
        assert meta is None and err is not None and expected_err in err.error
        assert mcache.get_json("aid_metadata_v2", "cs_meta_v2:587") is None

    # Corrupt cached aid_metadata_v2 row (bool aid / wrong aid) is ignored on read
    mcache.set_json("aid_metadata_v2", "cs_meta_v2:587", {"aid": True, "name": "x", "classification": "y", "mechanism": "z"})
    good_descr = {
        "PC_AssayContainer": [
            {"assay": {"descr": {"aid": {"id": 587}, "name": "Texas Red Autofluorescence", "protocol": ["texas red 547 nm"]}}}
        ]
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=good_descr))) as client:
        meta_ok, err_ok = inf.verify_counter_screen_metadata(587, client=client, cache=mcache)
    assert err_ok is None and meta_ok is not None and meta_ok["aid"] == 587

    # 3. pubchem_assaysummary_v3: HTML 404 & empty-JSON 404 fail closed without caching; PUGREST.NotFound caches {}
    acache = LitmusCache(tmp_path / "asum.db")
    acache.set_json("aid_metadata_v2", "cs_meta_v2:587", meta_ok)
    mode = {"val": "html404"}

    def _serve_asum(req: httpx.Request) -> httpx.Response:
        if "/assaysummary/JSON" in str(req.url):
            if mode["val"] == "html404":
                return httpx.Response(404, text="<html>Not Found</html>", headers={"content-type": "text/html"})
            if mode["val"] == "empty404":
                return httpx.Response(404, json={})
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound", "Message": "No assay summary"}})
        raise AssertionError(req.url)

    with httpx.Client(transport=httpx.MockTransport(_serve_asum)) as client:
        for bad_mode in ("html404", "empty404"):
            mode["val"] = bad_mode
            prof_bad = inf.profile_assay_interference(
                _tacrine_identity(), aids=[587], client=client, cache=acache, aid_cache_dir=tmp_path / "empty_aids"
            )
            assert prof_bad.coverage.complete is False
            assert acache.get_json("pubchem_assaysummary_v3", "assaysummary:1935") is None

        mode["val"] = "fault404"
        prof_ok = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=acache, aid_cache_dir=tmp_path / "empty_aids"
        )
        assert prof_ok.coverage.complete is True
        assert acache.get_json("pubchem_assaysummary_v3", "assaysummary:1935") == {}

        # Corrupt cached assaysummary does not crash and triggers re-fetch
        acache.set_json("pubchem_assaysummary_v3", "assaysummary:1935", {"Table": "corrupt"})
        prof_rec = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=acache, aid_cache_dir=tmp_path / "empty_aids"
        )
        assert prof_rec.coverage.complete is True


def test_html_report_format_endpoint_value_no_fabricated_equals() -> None:
    def _item(
        *,
        ep: str | None = "IC50",
        rel: str | None = "=",
        ac50: float | None = 0.05,
        outcome: str = "Active",
    ) -> AssayEvidenceItem:
        return AssayEvidenceItem(
            source="chembl",
            assay_id="CHEMBL1",
            assay_name="Test",
            assay_role="literature",
            assay_modality="direct_biochemical_inhibition",
            relationship="EXACT_STEREO",
            outcome=outcome,
            endpoint_type=ep,
            standard_relation=rel,
            ac50_um=ac50,
            url="https://example.org",
        )

    assert _format_endpoint_value(_item(rel="=", ac50=0.05)) == "IC50 = 50.0 nM"
    assert _format_endpoint_value(_item(rel="<", ac50=0.05)) == "IC50 < 50.0 nM"
    assert _format_endpoint_value(_item(rel="<=", ac50=0.05)) == "IC50 <= 50.0 nM"
    assert _format_endpoint_value(_item(rel=">", ac50=10.0)) == "IC50 > 10 µM"
    assert _format_endpoint_value(_item(rel=">=", ac50=10.0)) == "IC50 >= 10 µM"
    assert _format_endpoint_value(_item(rel="~", ac50=0.05)) == "IC50 ~ 50.0 nM"
    assert _format_endpoint_value(_item(rel=None, ac50=0.05)) == "IC50 50.0 nM"
    assert _format_endpoint_value(_item(rel="", ac50=2.5, ep=None)) == "2.5 µM"
    # Sub-nM precision preserved without 0.0 nM truncation
    assert _format_endpoint_value(_item(rel="=", ac50=5e-5)) == "IC50 = 0.05 nM"

    # Full HTML report renders escaped relations cleanly without fabricating '='
    audit = ProvenanceAuditResult(
        uniprot_id="P15428",
        identity=_tacrine_identity(),
        verdict="CONFIRMED_ACTIVE",
        verdict_rationale="Confirmed.",
        evidence_records=[_item(rel="<", ac50=0.05), _item(rel=None, ac50=0.05)],
        coverage=CoverageManifest(complete=True, direct_evidence_complete=True),
    )
    batch = BatchTriageResult(
        uniprot_id="P15428",
        total=1,
        rollup={"total": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{TACRINE_SMILES}",
                verdict="CONFIRMED_ACTIVE",
                audit=audit,
                coverage_complete=True,
                direct_evidence_complete=True,
            )
        ],
    )
    html_out = render_triage_html_report(batch)
    assert "IC50 &lt; 50.0 nM" in html_out
    assert "IC50 50.0 nM" in html_out
    assert "IC50 = 50.0 nM" not in html_out


def test_identity_v2_caches_validation_404_fault_rpar_and_fail_closed_hier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litmus_bio.chem.identity.time.sleep", lambda _s: None)
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)

    # 1. All 4 v2 identity namespaces used; legacy v1 unversioned entries ignored
    cache = LitmusCache(tmp_path / "id_v2.db")
    cache.set_json("chembl_mol", "CHEMBL95", {"molecule_chembl_id": "CHEMBL95", "molecule_structures": {"canonical_smiles": "CCC"}})
    cache.set_json("pubchem_prop_cid", "1935", {"CID": 1935, "SMILES": "CCC"})
    cache.set_json("pubchem_prop_ik", TACRINE_INCHIKEY, {"CID": 1935, "SMILES": "CCC", "InChIKey": TACRINE_INCHIKEY})
    cache.set_json("pubchem_prop_name", "tacrine", {"CID": 1935, "SMILES": "CCC"})

    def _serve_valid(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/molecule/CHEMBL95.json"):
            return httpx.Response(
                200,
                json={
                    "molecule_chembl_id": "CHEMBL95",
                    "pref_name": "TACRINE",
                    "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                    "molecule_hierarchy": {"molecule_chembl_id": "CHEMBL95", "parent_chembl_id": "CHEMBL95"},
                },
            )
        if "/property/SMILES,InChIKey,Title/JSON" in url:
            return httpx.Response(
                200,
                json={
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 1935,
                                "SMILES": TACRINE_SMILES,
                                "InChIKey": TACRINE_INCHIKEY,
                                "Title": "Tacrine",
                            }
                        ]
                    }
                },
            )
        if "/cids/JSON" in url:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1935]}})
        if "/molecule.json" in url:
            return httpx.Response(200, json={"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_serve_valid)) as client:
        r_ch = resolve_chemical_identity("CHEMBL95", expand_related_cids=False, client=client, cache=cache)
        r_cid = resolve_chemical_identity("cid:1935", expand_related_cids=False, client=client, cache=cache)
        r_ik = resolve_chemical_identity(TACRINE_INCHIKEY, expand_related_cids=False, client=client, cache=cache)
        r_nm = resolve_chemical_identity("name:tacrine", expand_related_cids=False, client=client, cache=cache)

    assert r_ch.parent_inchikey == TACRINE_INCHIKEY
    assert r_cid.parent_inchikey == TACRINE_INCHIKEY
    assert r_ik.parent_inchikey == TACRINE_INCHIKEY
    assert r_nm.parent_inchikey == TACRINE_INCHIKEY
    assert cache.get_json(CHEMBL_MOL_CACHE_NAMESPACE, "CHEMBL95") is not None
    assert cache.get_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, "1935") is not None
    assert cache.get_json(PUBCHEM_PROP_IK_CACHE_NAMESPACE, TACRINE_INCHIKEY) is not None
    assert cache.get_json(PUBCHEM_PROP_NAME_CACHE_NAMESPACE, "tacrine") is not None

    # 2. Mismatched molecule_chembl_id / CID / InChIKey / missing PropertyTable fail closed without caching
    bad_cache = LitmusCache(tmp_path / "id_bad.db")
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "molecule_chembl_id": "CHEMBL_WRONG",
                        "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                    },
                )
            )
        ) as client,
        pytest.raises(ident_mod.UnresolvedIdentityError),
    ):
        resolve_chemical_identity("CHEMBL95", expand_related_cids=False, client=client, cache=bad_cache)
    assert bad_cache.get_json(CHEMBL_MOL_CACHE_NAMESPACE, "CHEMBL95") is None

    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={"PropertyTable": {"Properties": [{"CID": True, "SMILES": TACRINE_SMILES}]}},
                )
            )
        ) as client,
        pytest.raises(ident_mod.UnresolvedIdentityError),
    ):
        resolve_chemical_identity("cid:1935", expand_related_cids=False, client=client, cache=bad_cache)
    assert bad_cache.get_json(PUBCHEM_PROP_CID_CACHE_NAMESPACE, "1935") is None

    # 3. r_ik HTML 404 records failure while PUGREST.NotFound 404 is clean; r_par 503/HTML 404 is recorded!
    def _serve_html404_r_ik(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/cids/JSON" in url:
            return httpx.Response(404, text="<html>Bad Gateway</html>")
        if "/molecule.json" in url:
            return httpx.Response(200, json={"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_serve_html404_r_ik)) as client:
        id_html404 = resolve_chemical_identity(
            f"smiles:{TACRINE_SMILES}",
            expand_related_cids=False,
            client=client,
            cache=LitmusCache(tmp_path / "r_ik_html404.db"),
        )
    assert any("PubChem:parent_ik:" in f for f in id_html404.failed_lookups)

    def _serve_rpar_503(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/property/SMILES,InChIKey,Title/JSON" in url:
            return httpx.Response(
                200,
                json={"PropertyTable": {"Properties": [{"CID": 1935, "SMILES": TACRINE_SMILES, "InChIKey": TACRINE_INCHIKEY}]}},
            )
        if "cids_type=parent" in url:
            return httpx.Response(503, text="Service Unavailable")
        if "/molecule.json" in url:
            return httpx.Response(200, json={"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_serve_rpar_503)) as client:
        id_rpar = resolve_chemical_identity(
            "cid:1935",
            expand_related_cids=False,
            client=client,
            cache=LitmusCache(tmp_path / "rpar_503.db"),
        )
    assert any("PubChem:parent_cid:1935" in f for f in id_rpar.failed_lookups)

    # 4. chembl_hier_v5: unparseable canonical_smiles fails closed and does NOT cache
    hcache = LitmusCache(tmp_path / "hier_bad.db")

    def _serve_bad_hier(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/cids/JSON" in url:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        if "/molecule.json" in url:
            return httpx.Response(
                200,
                json={
                    "molecules": [
                        {
                            "molecule_chembl_id": "CHEMBL95",
                            "molecule_structures": {"canonical_smiles": "NOT_VALID_SMILES%%%"},
                            "molecule_hierarchy": None,
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_serve_bad_hier)) as client:
        id_bh = resolve_chemical_identity(
            f"smiles:{TACRINE_SMILES}", expand_related_cids=False, client=client, cache=hcache
        )
    assert any("unparseable_canonical_smiles" in f for f in id_bh.failed_lookups)
    assert hcache.get_json("chembl_hier_v5", f"{TACRINE_INCHIKEY[:14]}:{TACRINE_INCHIKEY}") is None

    # 5. pubchem_related_v4: HTML 404 or missing/invalid related SMILES fails closed without caching,
    #    and corrupt cached bundle is rejected on read
    rcache = LitmusCache(tmp_path / "rel_bad.db")

    def _serve_bad_rel(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "cids_type=component" in url:
            return httpx.Response(404, text="<html>Proxy 404</html>")
        if "cids_type=same_connectivity" in url:
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        if "/cids/JSON" in url:
            return httpx.Response(200, json={"IdentifierList": {"CID": [1935]}})
        if "/property/SMILES,InChIKey,Title/JSON" in url:
            return httpx.Response(
                200,
                json={"PropertyTable": {"Properties": [{"CID": 1935, "SMILES": "INVALID%%%"}]}},
            )
        if "/molecule.json" in url:
            return httpx.Response(200, json={"molecules": [], "page_meta": {"total_count": 0, "next": None}})
        raise AssertionError(url)

    with httpx.Client(transport=httpx.MockTransport(_serve_bad_rel)) as client:
        id_rel = resolve_chemical_identity(
            f"smiles:{TACRINE_SMILES}", expand_related_cids=True, client=client, cache=rcache
        )
    assert any("PubChem:component:1935" in f for f in id_rel.failed_lookups)
    assert any("invalid_or_missing_smiles:1935" in f for f in id_rel.failed_lookups)
    assert rcache.get_json("pubchem_related_v4", f"1935:{TACRINE_INCHIKEY}:250:") is None

    # Corrupt cached pubchem_related_v4 (bool CID / invalid SMILES) is rejected on read
    assert ident_mod._parse_cached_pubchem_related({"related": [{"cid": True, "smiles": "CCO"}], "quarantined": [], "candidate_related_cids": 1, "omitted_related_cids": 0}) is None
    assert ident_mod._parse_cached_pubchem_related({"related": [{"cid": 1, "smiles": "BAD%%%"}], "quarantined": [], "candidate_related_cids": 1, "omitted_related_cids": 0}) is None


def test_catalog_404_fault_cid_validation_and_ttl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)
    cache = LitmusCache(tmp_path / "cat_hardening.db")

    # 1. HTML 404 & empty-JSON 404 fail closed without caching; confirmed PUGREST.NotFound succeeds
    mode = {"val": "html404"}
    calls = {"n": 0}

    def _serve_cat(_req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if mode["val"] == "html404":
            return httpx.Response(404, text="<html>Gateway 404</html>")
        if mode["val"] == "empty404":
            return httpx.Response(404, json={})
        if mode["val"] == "bad_source_type":
            return httpx.Response(
                200,
                json={"InformationList": {"Information": [{"CID": 40632, "SourceName": [12345]}]}},
            )
        if mode["val"] == "fault404":
            return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
        return httpx.Response(
            200,
            json={"InformationList": {"Information": [{"CID": 40632, "SourceName": ["Sigma-Aldrich"]}]}},
        )

    with httpx.Client(transport=httpx.MockTransport(_serve_cat)) as client:
        for bad_mode in ("html404", "empty404", "bad_source_type"):
            mode["val"] = bad_mode
            rep_bad = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
            assert rep_bad.coverage.complete is False
            assert rep_bad.classification == "UNKNOWN_AVAILABILITY"
            assert cache.get_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY) is None

        mode["val"] = "fault404"
        rep_404 = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert rep_404.coverage.complete is True
        assert rep_404.total_vendor_sources == 0

        # Valid 200 writes cached_at_utc and hits cache while fresh
        mode["val"] = "ok"
        rep_ok = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert rep_ok.classification == "IN_STOCK_COMMERCIAL"
        cached_val = cache.get_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY)
        assert isinstance(cached_val, dict) and "cached_at_utc" in cached_val
        before_calls = calls["n"]
        rep_hit = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert rep_hit.classification == "IN_STOCK_COMMERCIAL"
        assert calls["n"] == before_calls

        # Corrupt cached cid (bool/0/str) or non-string sources rejected on read and re-fetched
        for bad_cached in (
            {"cid": True, "sources": ["Sigma-Aldrich"], "cached_at_utc": datetime.now(UTC).isoformat()},
            {"cid": 0, "sources": ["Sigma-Aldrich"], "cached_at_utc": datetime.now(UTC).isoformat()},
            {"cid": "bad", "sources": ["Sigma-Aldrich"], "cached_at_utc": datetime.now(UTC).isoformat()},
            {"cid": 40632, "sources": [123], "cached_at_utc": datetime.now(UTC).isoformat()},
        ):
            cache.set_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY, bad_cached)
            c_before = calls["n"]
            rep_rec = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
            assert rep_rec.classification == "IN_STOCK_COMMERCIAL"
            assert calls["n"] == c_before + 1

        # Expired cached_at_utc triggers re-fetch
        cache.set_json(
            "pubchem_vendor_xrefs_v2",
            PIRFENIDONE_INCHIKEY,
            {
                "cid": 40632,
                "sources": ["Sigma-Aldrich"],
                "cached_at_utc": (datetime.now(UTC) - timedelta(days=8)).isoformat(),
            },
        )
        c_before = calls["n"]
        catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert calls["n"] == c_before + 1

        # Legacy pre-seed without cached_at_utc uses kv_cache.updated_at for TTL
        cache.set_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY, {"cid": 40632, "sources": ["Sigma-Aldrich"]})
        c_before = calls["n"]
        catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert calls["n"] == c_before  # fresh updated_at hits cache

        old_iso = (datetime.now(UTC) - timedelta(days=8)).isoformat()
        with sqlite3.connect(cache.db_path) as con:
            con.execute(
                "UPDATE kv_cache SET updated_at = ? WHERE namespace = ? AND cache_key = ?",
                (old_iso, "pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY),
            )
        catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cache)
        assert calls["n"] == c_before + 1


# ---------------------------------------------------------------------------
# Section D: Deep Cache Recovery, Endpoint Monotonicity & Multi-Model Pose Hardening
# ---------------------------------------------------------------------------


def test_selectivity_activity_cache_validation_and_upstream_recovery(tmp_path: Path) -> None:
    """Malformed live activity rows fail closed without poisoning cache and recover once upstream heals."""
    bad_cases = [
        ("bad_smiles_str", _act_row(1, canonical_smiles="NOT_A_VALID_SMILES((("), "unparseable_activity_canonical_smiles"),
        ("bad_smiles_int", _act_row(2, canonical_smiles=12345), "unparseable_activity_canonical_smiles"),
        ("missing_target_none", _act_row(3, target_chembl_id=None), "missing_target_chembl_id"),
        ("missing_target_empty", _act_row(4, target_chembl_id="   "), "missing_target_chembl_id"),
        ("bad_target_list", _act_row(5, target_chembl_id=["CHEMBL240"]), "missing_target_chembl_id"),
        ("bool_act_id", _act_row(True), "missing_activity_id_row_0"),  # type: ignore[arg-type]
        ("dict_act_id", _act_row({"id": 7}), "missing_activity_id_row_0"),  # type: ignore[arg-type]
    ]
    for label, bad_row, expected_err in bad_cases:
        cache = LitmusCache(tmp_path / f"sel_recover_{label}.db")
        state = {"healed": False}

        def _serve(req: httpx.Request, br: dict[str, object] = bad_row, st: dict[str, bool] = state) -> httpx.Response:
            if req.url.path.endswith("/activity.json"):
                rows = [_act_row(100, value="25")] if st["healed"] else [br]
                return httpx.Response(
                    200,
                    json={"activities": rows, "page_meta": {"total_count": len(rows), "next": None}},
                )
            if req.url.path.endswith("/target.json"):
                return httpx.Response(
                    200,
                    json={
                        "targets": [
                            {
                                "target_chembl_id": "CHEMBL240",
                                "pref_name": "KCNH2",
                                "target_type": "SINGLE PROTEIN",
                                "organism": "Homo sapiens",
                                "target_components": [
                                    {
                                        "accession": "Q12809",
                                        "target_component_xrefs": [
                                            {"xref_src_db": "InterPro", "xref_id": "IPR003968"}
                                        ],
                                    }
                                ],
                            }
                        ],
                        "page_meta": {"total_count": 1, "next": None},
                    },
                )
            if req.url.path.endswith("/P15428.json"):
                return httpx.Response(
                    200,
                    json={
                        "primaryAccession": "P15428",
                        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                    },
                )
            raise AssertionError(req.url)

        with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
            prof_bad = sel.profile_target_selectivity(
                "P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=cache
            )
            assert prof_bad.coverage.complete is False, label
            assert any(expected_err in f.error for f in prof_bad.coverage.failed_queries), (
                label,
                prof_bad.coverage.failed_queries,
            )
            assert cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10") is None

            state["healed"] = True
            prof_ok = sel.profile_target_selectivity(
                "P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=cache
            )
            assert prof_ok.coverage.complete is True, label
            assert prof_ok.distinct_human_targets_active == 1
            assert prof_ok.min_selectivity_fold == pytest.approx(2.5)

    # Pre-poisoned chembl_selectivity_acts_v3 bundles are rejected on read
    for bad_row in (
        _act_row(1, canonical_smiles="BAD_SMILES%%%"),
        _act_row(1, canonical_smiles=999),
        _act_row(1, target_chembl_id=None),
        _act_row(1, target_chembl_id=""),
        _act_row(1, target_chembl_id=["CHEMBL240"]),
        _act_row(True),  # type: ignore[arg-type]
        _act_row({"nested": 1}),  # type: ignore[arg-type]
    ):
        assert (
            sel._is_valid_cached_activity_bundle(
                {"candidate_records": 1, "allowed_mols": ["CHEMBL95"], "activities": [bad_row]},
                {"CHEMBL95"},
            )
            is None
        )


def test_selectivity_gi50_xc50_ic90_monotonic_cross_unit_tie_and_antitargets(tmp_path: Path) -> None:
    """GI50/XC50/IC90 promote =, <, <=, ~ monotonically; cross-unit 1-ULP ties abstain; bad anti_targets raise ValueError."""
    for ep in ("GI50", "XC50", "IC90"):
        prof_eq = _run_sel(
            tmp_path / f"{ep}_eq.db",
            [_act_row(1, "CHEMBL240", value="10", standard_type=ep, standard_relation="=", pchembl_value=None)],
            target_potency_um=0.001,
            target_endpoint_type=ep,
            target_assay_modality="direct_biochemical_inhibition",
        )
        assert prof_eq.distinct_human_targets_active == 1, ep
        assert prof_eq.min_selectivity_fold == pytest.approx(10.0), ep

        prof_lt = _run_sel(
            tmp_path / f"{ep}_lt.db",
            [_act_row(2, "CHEMBL240", value="10", standard_type=ep, standard_relation="<", pchembl_value=None)],
            target_potency_um=0.001,
            target_endpoint_type=ep,
            target_assay_modality="direct_biochemical_inhibition",
        )
        assert prof_lt.distinct_human_targets_active == 1, ep
        assert prof_lt.min_selectivity_fold is None, ep

        prof_tilde = _run_sel(
            tmp_path / f"{ep}_tilde.db",
            [_act_row(3, "CHEMBL240", value="10", standard_type=ep, standard_relation="~", pchembl_value=None)],
            target_potency_um=0.001,
            target_endpoint_type=ep,
            target_assay_modality="direct_biochemical_inhibition",
        )
        assert prof_tilde.distinct_human_targets_active == 1, ep
        assert prof_tilde.min_selectivity_fold is None, ep

        # Intended target exact = 10 nM populates intended_potency_um cleanly
        prof_int = _run_sel(
            tmp_path / f"{ep}_int.db",
            [_act_row(4, "CHEMBL1293255", value="10", standard_type=ep, standard_relation="=", pchembl_value=None)],
        )
        assert prof_int.intended_potency_um == pytest.approx(0.01), ep
        assert prof_int.intended_potency_relation == "=", ep

        # Wide < 100 uM, > 10 nM, and explicit negation stay unpromoted
        prof_guard = _run_sel(
            tmp_path / f"{ep}_guard.db",
            [
                _act_row(5, "CHEMBL240", value="100", standard_units="uM", standard_type=ep, standard_relation="<", pchembl_value=None),
                _act_row(6, "CHEMBL220", value="10", standard_units="nM", standard_type=ep, standard_relation=">", pchembl_value=None),
                _act_row(7, "CHEMBL4235", value="10", standard_units="nM", standard_type=ep, standard_relation="=", activity_comment="Not Active", pchembl_value=None),
            ],
        )
        assert prof_guard.distinct_human_targets_active == 0, ep

    # 1-ULP cross-unit tie (1e-7 M '=' == 0.09999999999999999 uM vs 100 nM '~' == 0.1 uM) abstains
    prof_ulp_off = _run_sel(
        tmp_path / "ulp_off.db",
        [
            _act_row(10, "CHEMBL240", value="1e-7", standard_units="M", standard_relation="="),
            _act_row(11, "CHEMBL220", value="100", standard_units="nM", standard_relation="~"),
        ],
        target_potency_um=0.01,
    )
    assert prof_ulp_off.min_selectivity_fold is None

    prof_ulp_int = _run_sel(
        tmp_path / "ulp_int.db",
        [
            _act_row(12, "CHEMBL1293255", value="1e-7", standard_units="M", standard_relation="="),
            _act_row(13, "CHEMBL1293255", value="100", standard_units="nM", standard_relation="~"),
            _act_row(14, "CHEMBL240", value="1000", standard_units="nM", standard_relation="="),
        ],
    )
    assert prof_ulp_int.min_selectivity_fold is None

    # Non-iterable and Mapping anti_targets fail fast with ValueError
    for bad_anti in (123, True, {"Q12809": 1}, "Q12809", b"Q12809"):
        with pytest.raises(ValueError, match="anti_targets"):
            sel.profile_target_selectivity("P15428", _tacrine_identity(), anti_targets=bad_anti)  # type: ignore[arg-type]


def test_selectivity_panther_empty_stem_and_malformed_xrefs(tmp_path: Path) -> None:
    """PANTHER ':SF...' empty stems never match as paralogs; malformed ChEMBL/UniProt xrefs fail closed."""
    cache = LitmusCache(tmp_path / "panther_empty.db")

    def _serve_empty_panther(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/P15428.json"):
            return httpx.Response(
                200,
                json={
                    "primaryAccession": "P15428",
                    "uniProtKBCrossReferences": [{"database": "PANTHER", "id": ":SF12"}],
                },
            )
        if req.url.path.endswith("/activity.json"):
            return httpx.Response(
                200,
                json={"activities": [_act_row(1, "CHEMBL240", value="10")], "page_meta": {"total_count": 1, "next": None}},
            )
        if req.url.path.endswith("/target.json"):
            return httpx.Response(
                200,
                json={
                    "targets": [
                        {
                            "target_chembl_id": "CHEMBL240",
                            "pref_name": "KCNH2",
                            "target_type": "SINGLE PROTEIN",
                            "organism": "Homo sapiens",
                            "target_components": [
                                {
                                    "accession": "Q12809",
                                    "target_component_xrefs": [
                                        {"xref_src_db": "PANTHER", "xref_id": ":SF99"}
                                    ],
                                }
                            ],
                        }
                    ],
                    "page_meta": {"total_count": 1, "next": None},
                },
            )
        raise AssertionError(req.url)

    with httpx.Client(transport=httpx.MockTransport(_serve_empty_panther)) as client:
        prof = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=cache)
    assert prof.paralog_hits == []
    assert prof.coverage.complete is False
    assert cache.get_json("uniprot_family_v1", "P15428") is None

    # Non-string UniProt xref fields fail closed without caching
    for bad_xref in (
        {"database": "InterPro", "id": ["IPR002347"]},
        {"database": "InterPro", "id": 12345},
        {"database": 999, "id": "IPR002347"},
    ):
        ucache = LitmusCache(tmp_path / f"uni_bad_{type(bad_xref['id']).__name__}_{bad_xref['database']}.db")
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r, xr=bad_xref: httpx.Response(
                    200, json={"primaryAccession": "P15428", "uniProtKBCrossReferences": [xr]}
                )
            )
        ) as client:
            sig, err = sel._fetch_uniprot_family_signature("P15428", client=client, cache=ucache)
        assert sig.is_empty() and err is not None and err.error == "malformed_uniprot_payload"
        assert ucache.get_json("uniprot_family_v1", "P15428") is None

    # Malformed ChEMBL target_component_xrefs return None from _parse_chembl_target_record (no TypeError)
    for bad_xrefs in (123, ["not_a_dict"], [{"xref_src_db": "InterPro", "xref_id": 12345}]):
        parsed = sel._parse_chembl_target_record(
            {
                "target_chembl_id": "CHEMBL240",
                "pref_name": "KCNH2",
                "target_type": "SINGLE PROTEIN",
                "organism": "Homo sapiens",
                "target_components": [{"accession": "Q12809", "target_component_xrefs": bad_xrefs}],
            }
        )
        assert parsed is None


def test_pose_multimodel_pose_index_and_fail_fast_negative(tmp_path: Path) -> None:
    """Explicit multi-model pose_index isolates the chosen model cleanly; negative pose_index fails fast before I/O."""
    # Fail-fast negative pose_index before touching filesystem
    with pytest.raises(ValueError, match="pose_index"):
        pc.check_pose_plausibility(tmp_path / "does_not_exist.cif", TOLUENE_SMILES, pose_index=-1)

    lig = _embed_3d_heavy(TOLUENE_SMILES)

    def _write_two_model(
        occ0: float,
        b0: float,
        occ1: float,
        b1: float,
        stem: str,
    ) -> tuple[Path, Path]:
        st = _build_complex_structure(
            lig,
            lig_occ=occ0,
            lig_b_iso=b0,
            n_models=2,
            model1_lig_occ=occ1,
        )
        for atom in st[1]["B"][0]:
            atom.b_iso = b1
        return _write_cif(st, tmp_path / f"{stem}.cif"), _write_pdb(st, tmp_path / f"{stem}.pdb")

    # 1 & 2 & 5: [valid_m0 (b=85), zero_occ_m1]
    for path in _write_two_model(1.0, 85.0, 0.0, 50.0, "valid0_zero1"):
        rep0 = pc.check_pose_plausibility(path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=0, b_factor_is_plddt=True)
        assert rep0.overall_passed is True, path.name
        assert rep0.mean_ligand_plddt == pytest.approx(85.0), path.name
        assert rep0.diagnostics["n_poses_in_file"] == 2
        assert rep0.diagnostics["pose_index_evaluated"] == 0

        rep1 = pc.check_pose_plausibility(path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=1, b_factor_is_plddt=True)
        assert rep1.overall_passed is False, path.name
        assert rep1.checks_passed == 0 and rep1.checks_failed == 1 and rep1.checks_skipped == 9
        assert rep1.mean_ligand_plddt is None
        assert rep1.geometry is None and rep1.buried_unsatisfied_polar_count is None
        assert rep1.diagnostics["n_poses_in_file"] == 2
        assert rep1.diagnostics["pose_index_evaluated"] == 1

        # pose_index=None preserves strict multi-model validation
        with pytest.raises(ValueError, match="Model index 1"):
            pc.check_pose_plausibility(path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=None, b_factor_is_plddt=True)

        with pytest.raises(ValueError, match="out of range"):
            pc.check_pose_plausibility(path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=2, b_factor_is_plddt=True)

    # 3: [zero_occ_m0, valid_m1 (b=91)] + pose_index=1 -> passes with Model 1 pLDDT
    for path in _write_two_model(0.0, 40.0, 1.0, 91.0, "zero0_valid1"):
        rep1_ok = pc.check_pose_plausibility(path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=1, b_factor_is_plddt=True)
        assert rep1_ok.overall_passed is True, path.name
        assert rep1_ok.mean_ligand_plddt == pytest.approx(91.0), path.name
        assert rep1_ok.diagnostics["n_poses_in_file"] == 2
        assert rep1_ok.diagnostics["pose_index_evaluated"] == 1

    # 4: [zero_occ_m0, zero_occ_m1] -> both pose_index=0 and pose_index=1 return structured failing reports
    for path in _write_two_model(0.0, 40.0, 0.0, 50.0, "zero0_zero1"):
        for pidx in (0, 1):
            rep_z = pc.check_pose_plausibility(
                path, TOLUENE_SMILES, ligand_chain_id="B", pose_index=pidx, b_factor_is_plddt=True
            )
            assert rep_z.overall_passed is False, (path.name, pidx)
            assert rep_z.checks_passed == 0 and rep_z.checks_failed == 1 and rep_z.checks_skipped == 9
            assert rep_z.mean_ligand_plddt is None
            assert rep_z.diagnostics["n_poses_in_file"] == 2
            assert rep_z.diagnostics["pose_index_evaluated"] == pidx


def test_interference_cache_schema_assaysummary_concise_and_dir_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interference rejects invalid cached literals/fields, malformed assaysummary/concise rows, np.bool_, and stale dirs."""
    from litmus_bio import config as cfg

    monkeypatch.setattr("litmus_bio.audit.interference.time.sleep", lambda _s: None)
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)

    # 1. Invalid classification / mechanism literals in cached aid_metadata_v2 are rejected and refetched
    mcache = LitmusCache(tmp_path / "bad_meta_lit.db")
    mcache.set_json(
        "aid_metadata_v2",
        "cs_meta_v2:587",
        {"aid": 587, "name": "Texas Red", "classification": "BOGUS_CLASS", "mechanism": "BOGUS_MECH"},
    )
    assert not inf._is_valid_cached_counter_screen_meta(
        mcache.get_json("aid_metadata_v2", "cs_meta_v2:587"), 587
    )
    good_descr = {
        "PC_AssayContainer": [
            {"assay": {"descr": {"aid": {"id": 587}, "name": "Texas Red Autofluorescence", "protocol": ["texas red 547 nm"]}}}
        ]
    }
    good_asum = {
        "Table": {"Columns": {"Column": ["AID", "SID", "Activity Outcome"]}, "Row": [{"Cell": ["587", "1", "Active"]}]}
    }

    def _serve_meta_and_asum(req: httpx.Request) -> httpx.Response:
        if "/description/JSON" in str(req.url):
            return httpx.Response(200, json=good_descr)
        if "/assaysummary/JSON" in str(req.url):
            return httpx.Response(200, json=good_asum)
        raise AssertionError(req.url)

    with httpx.Client(transport=httpx.MockTransport(_serve_meta_and_asum)) as client:
        prof_m = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=mcache, aid_cache_dir=tmp_path / "empty_m"
        )
    assert prof_m.coverage.complete is True and len(prof_m.active_interference_hits) == 1

    # 2. Corrupt cached aid_{aid}_by_cid.json.gz row field types are unlinked and refetched cleanly
    for bad_row in (
        {"sid": "1", "outcome": "Active", "ac50_um": 1.0, "comment": 12345},
        {"sid": "1", "outcome": 123, "ac50_um": 1.0, "comment": None},
        {"sid": 999, "outcome": "Active", "ac50_um": 1.0, "comment": None},
        {"sid": "1", "outcome": "Active", "ac50_um": True, "comment": None},
        {"sid": "1", "outcome": "Active", "ac50_um": "not_num", "comment": None},
    ):
        assert inf._parse_cached_aid_by_cid({"1935": [bad_row]}) is None

    bad_gz_dir = tmp_path / "bad_gz"
    bad_gz_dir.mkdir()
    gz_file = bad_gz_dir / "aid_587_by_cid.json.gz"
    gz_file.write_bytes(
        gzip.compress(
            json.dumps({"1935": [{"sid": "1", "outcome": "Active", "ac50_um": 1.0, "comment": 12345}]}).encode("utf-8")
        )
    )
    concise_ok = {
        "Table": {
            "Columns": {"Column": ["SID", "CID", "Activity Outcome", "Activity Value [uM]"]},
            "Row": [{"Cell": ["1", "1935", "Active", "1.0"]}],
        }
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_ok))
    ) as client:
        prof_gz = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=mcache, aid_cache_dir=bad_gz_dir
        )
    assert prof_gz.coverage.complete is True and len(prof_gz.active_interference_hits) == 1

    # 3. _validate_assaysummary_payload rejects non-ASCII/non-int/bool/zero AIDs and non-string outcomes
    for bad_cell in (["٥٨٩", "Active"], ["BAD_AID", "Active"], [True, "Active"], [0, "Active"], ["587", 12345]):
        bad_payload = {"Table": {"Columns": {"Column": ["AID", "Activity Outcome"]}, "Row": [{"Cell": bad_cell}]}}
        ok_flag, _err_msg = inf._validate_assaysummary_payload(bad_payload)
        assert ok_flag is False, bad_cell
        acache = LitmusCache(tmp_path / f"asum_bad_{bad_cell[0]!s}_{bad_cell[1]!s}.db")
        acache.set_json("aid_metadata_v2", "cs_meta_v2:587", mcache.get_json("aid_metadata_v2", "cs_meta_v2:587"))
        with httpx.Client(
            transport=httpx.MockTransport(lambda _r, bp=bad_payload: httpx.Response(200, json=bp))
        ) as client:
            prof_ba = inf.profile_assay_interference(
                _tacrine_identity(), aids=[587], client=client, cache=acache, aid_cache_dir=tmp_path / "empty_ba"
            )
        assert prof_ba.coverage.complete is False, bad_cell
        assert acache.get_json("pubchem_assaysummary_v3", "assaysummary:1935") is None

    # 4. _load_or_fetch_aid_concise rejects missing required columns and truncated Cell rows without caching
    for idx, bad_concise in enumerate(
        (
            {"Table": {"Columns": {"Column": ["Error"]}, "Row": []}},
            {"Table": {"Columns": {"Column": ["SID", "CID"]}, "Row": [{"Cell": ["1", "1935"]}]}},
            {
                "Table": {
                    "Columns": {"Column": ["SID", "CID", "Activity Outcome", "Activity Value [uM]"]},
                    "Row": [{"Cell": ["1", "1935"]}],
                }
            },
        )
    ):
        cdir = tmp_path / f"bad_concise_{idx}"
        with httpx.Client(
            transport=httpx.MockTransport(lambda _r, bc=bad_concise: httpx.Response(200, json=bc))
        ) as client:
            tbl_b, err_b = inf._load_or_fetch_aid_concise(9010 + idx, client=client, cache_dir=cdir)
        assert tbl_b is None and err_b is not None
        assert not (cdir / f"aid_{9010 + idx}_by_cid.json.gz").exists()

    # 5. _parse_float rejects np.bool_, and aids=[True] never matches AID 1
    assert inf._parse_float(np.bool_(True)) is None
    assert inf._parse_float(np.bool_(False)) is None
    asum_aid1 = {
        "Table": {"Columns": {"Column": ["AID", "SID", "Activity Outcome"]}, "Row": [{"Cell": ["1", "1", "Active"]}]}
    }
    tcache = LitmusCache(tmp_path / "bool_aid.db")
    tcache.set_json("pubchem_assaysummary_v3", "assaysummary:1935", asum_aid1)
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))) as client:
        prof_bool = inf.profile_assay_interference(
            _tacrine_identity(), aids=[True], client=client, cache=tcache, aid_cache_dir=tmp_path / "empty_bool"  # type: ignore[list-item]
        )
    assert prof_bool.hits == []
    assert prof_bool.coverage.complete is False

    # 6. _resolve_aid_cache_dir does not return stale import-time dir when cfg.PUBCHEM_AID_CACHE_DIR changes,
    #    and explicit aid_cache_dir matching _IMPORT_TIME_PUBCHEM_AID_CACHE_DIR is honored
    sub_new = tmp_path / "sub_new_cache"
    monkeypatch.setenv("LITMUS_CACHE_DIR", str(sub_new))
    monkeypatch.setattr(inf, "PUBCHEM_AID_CACHE_DIR", inf._IMPORT_TIME_PUBCHEM_AID_CACHE_DIR)
    with patch.object(cfg, "PUBCHEM_AID_CACHE_DIR", tmp_path / "other_cfg"):
        assert inf._resolve_aid_cache_dir(None) == sub_new / "pubchem_aids"

    explicit_dir = tmp_path / "explicit_import_dir"
    explicit_dir.mkdir()
    (explicit_dir / "aid_587_by_cid.json.gz").write_bytes(
        gzip.compress(
            json.dumps({"1935": [{"sid": "1", "outcome": "Active", "ac50_um": 1.0, "comment": None}]}).encode("utf-8")
        )
    )
    monkeypatch.setattr(inf, "_IMPORT_TIME_PUBCHEM_AID_CACHE_DIR", explicit_dir)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(AssertionError("unexpected network call")))
    ) as client:
        prof_exp = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=mcache, aid_cache_dir=explicit_dir
        )
    assert prof_exp.coverage.complete is True and len(prof_exp.active_interference_hits) == 1


def test_catalog_live_malformed_cid_and_identity_chembl_hier_strict_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live malformed PubChem CID in catalog and malformed ChEMBL IDs in chembl_hier_v5 fail closed without caching."""
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)
    monkeypatch.setattr("litmus_bio.chem.identity.time.sleep", lambda _s: None)

    # 1. Catalog live malformed non-None CID fails closed without caching (while absent CID=None stays valid)
    cat_cache = LitmusCache(tmp_path / "cat_bad_cid.db")
    for bad_cid in (True, False, 0, -5, "bad"):
        payload = {"InformationList": {"Information": [{"CID": bad_cid, "SourceName": ["Sigma-Aldrich"]}]}}
        with httpx.Client(
            transport=httpx.MockTransport(lambda _r, p=payload: httpx.Response(200, json=p))
        ) as client:
            rep = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cat_cache)
        assert rep.coverage.complete is False, bad_cid
        assert rep.classification == "UNKNOWN_AVAILABILITY", bad_cid
        assert any("malformed_pubchem_cid" in f.error for f in rep.coverage.failed_queries), bad_cid
        assert cat_cache.get_json("pubchem_vendor_xrefs_v2", PIRFENIDONE_INCHIKEY) is None

    # Absent CID (None) remains accepted
    ok_no_cid = {"InformationList": {"Information": [{"SourceName": ["Sigma-Aldrich"]}]}}
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=ok_no_cid))
    ) as client:
        rep_none = catalog.evaluate_buyability(PIRFENIDONE_SMILES, retries=1, client=client, cache=cat_cache)
    assert rep_none.coverage.complete is True
    assert rep_none.classification == "IN_STOCK_COMMERCIAL"

    # 2. chembl_hier_v5 rejects non-CHEMBL[0-9]+ molecule_chembl_id and parent_chembl_id on live ingest and cache read
    for bad_cached in (
        {"primary_chembl_id": "NOT_A_CHEMBL_ID", "pref_name": None, "related_chembl_ids": [], "parent_chembl_ids": []},
        {"primary_chembl_id": "CHEMBL95", "pref_name": None, "related_chembl_ids": ["True"], "parent_chembl_ids": []},
        {"primary_chembl_id": "CHEMBL95", "pref_name": None, "related_chembl_ids": [], "parent_chembl_ids": ["BAD_ID"]},
    ):
        assert not ident_mod._is_valid_cached_chembl_hier(bad_cached)

    for label, mol_row in (
        (
            "bool_mid",
            {
                "molecule_chembl_id": True,
                "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                "molecule_hierarchy": None,
            },
        ),
        (
            "bad_mid",
            {
                "molecule_chembl_id": "NOT_A_CHEMBL_ID",
                "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                "molecule_hierarchy": None,
            },
        ),
        (
            "bool_parent",
            {
                "molecule_chembl_id": "CHEMBL95",
                "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                "molecule_hierarchy": {"parent_chembl_id": True},
            },
        ),
        (
            "bad_parent",
            {
                "molecule_chembl_id": "CHEMBL95",
                "molecule_structures": {"canonical_smiles": TACRINE_SMILES},
                "molecule_hierarchy": {"parent_chembl_id": "NOT_A_CHEMBL_ID"},
            },
        ),
    ):
        hcache = LitmusCache(tmp_path / f"hier_{label}.db")

        def _serve_h(req: httpx.Request, mr: dict[str, object] = mol_row) -> httpx.Response:
            if "/cids/JSON" in str(req.url):
                return httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
            if "/molecule.json" in str(req.url):
                return httpx.Response(
                    200, json={"molecules": [mr], "page_meta": {"total_count": 1, "next": None}}
                )
            raise AssertionError(req.url)

        with httpx.Client(transport=httpx.MockTransport(_serve_h)) as client:
            ident = resolve_chemical_identity(
                f"smiles:{TACRINE_SMILES}", expand_related_cids=False, client=client, cache=hcache
            )
        assert ident.failed_lookups, label
        assert hcache.get_json("chembl_hier_v5", f"{TACRINE_INCHIKEY[:14]}:{TACRINE_INCHIKEY}") is None


def test_selectivity_target_meta_non_string_fields_fail_closed_and_heal(tmp_path: Path) -> None:
    """Non-string fields in ChEMBL target metadata fail closed without caching and recover on healthy retry."""
    healthy_target = {
        "target_chembl_id": "CHEMBL240",
        "pref_name": "KCNH2",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "target_components": [
            {
                "accession": "Q12809",
                "target_component_xrefs": [{"xref_src_db": "InterPro", "xref_id": "IPR003968"}],
            }
        ],
    }
    bad_variants: list[tuple[str, dict[str, object]]] = [
        ("organism_list", {**healthy_target, "organism": ["Homo sapiens"]}),
        ("organism_int", {**healthy_target, "organism": 9606}),
        ("target_type_list", {**healthy_target, "target_type": ["SINGLE PROTEIN"]}),
        ("target_type_int", {**healthy_target, "target_type": 1}),
        ("pref_name_list", {**healthy_target, "pref_name": ["hERG"]}),
        ("accession_list", {**healthy_target, "target_components": [{"accession": ["Q12809"]}]}),
        (
            "accession_mixed_int",
            {**healthy_target, "target_components": [{"accession": "Q12809"}, {"accession": 12809}]},
        ),
        ("target_chembl_id_list", {**healthy_target, "target_chembl_id": ["CHEMBL240"]}),
    ]
    act_rows = [_act_row(1, "CHEMBL240", value="25")]

    for label, bad_target in bad_variants:
        cache = LitmusCache(tmp_path / f"bad_tmeta_{label}.db")

        def _serve(req: httpx.Request, target_rec: dict[str, object]) -> httpx.Response:
            if req.url.path.endswith("/activity.json"):
                return httpx.Response(
                    200,
                    json={"activities": act_rows, "page_meta": {"total_count": 1, "next": None}},
                )
            if req.url.path.endswith("/target.json"):
                return httpx.Response(
                    200,
                    json={"targets": [target_rec], "page_meta": {"total_count": 1, "next": None}},
                )
            if req.url.path.endswith("/target/CHEMBL240.json"):
                return httpx.Response(200, json=target_rec)
            if req.url.path.endswith("/P15428.json"):
                return httpx.Response(
                    200,
                    json={
                        "primaryAccession": "P15428",
                        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                    },
                )
            raise AssertionError(req.url)

        with httpx.Client(
            transport=httpx.MockTransport(lambda r, tr=bad_target: _serve(r, tr))
        ) as bad_client:
            prof_bad = sel.profile_target_selectivity(
                "P15428",
                _tacrine_identity(),
                target_potency_um=0.01,
                client=bad_client,
                cache=cache,
            )
        assert prof_bad.coverage.complete is False, label
        assert any(
            f.error == "malformed_chembl_target_record" for f in prof_bad.coverage.failed_queries
        ), label
        assert cache.get_json("chembl_target_meta_v3", "CHEMBL240") is None, label

        with httpx.Client(
            transport=httpx.MockTransport(lambda r: _serve(r, healthy_target))
        ) as ok_client:
            prof_ok = sel.profile_target_selectivity(
                "P15428",
                _tacrine_identity(),
                target_potency_um=0.01,
                client=ok_client,
                cache=cache,
            )
        assert prof_ok.coverage.complete is True, label
        assert prof_ok.distinct_human_targets_active == 1, label
        assert len(prof_ok.safety_panel_hits) == 1, label


def test_selectivity_1ulp_cross_unit_relation_tie_break(tmp_path: Path) -> None:
    """1-ULP cross-unit ties (= 1e-7 M vs < 100 nM) select '<' deterministically for both intended and off-targets."""
    int_exact = _act_row(101, "CHEMBL1293255", value="1e-7", standard_units="M", standard_relation="=")
    int_lt = _act_row(102, "CHEMBL1293255", value="100", standard_units="nM", standard_relation="<")
    off_exact = _act_row(201, "CHEMBL240", value="1e-7", standard_units="M", standard_relation="=")
    off_lt = _act_row(202, "CHEMBL240", value="100", standard_units="nM", standard_relation="<")

    for idx, rows in enumerate(
        (
            [int_exact, int_lt, off_exact, off_lt],
            [off_lt, off_exact, int_lt, int_exact],
        )
    ):
        prof = _run_sel(tmp_path / f"ulp_rel_{idx}.db", rows)
        assert prof.intended_potency_relation == "<"
        assert prof.intended_potency_um == pytest.approx(0.1)
        assert len(prof.safety_panel_hits) == 1
        assert prof.safety_panel_hits[0].potency_relation == "<"
        assert prof.safety_panel_hits[0].best_potency_um == pytest.approx(0.1)
        assert prof.min_selectivity_fold is None

    # Also verify <= wins over = across 1-ULP unit boundary
    int_le = _act_row(103, "CHEMBL1293255", value="100", standard_units="nM", standard_relation="<=")
    off_le = _act_row(203, "CHEMBL240", value="100", standard_units="nM", standard_relation="<=")
    prof_le = _run_sel(tmp_path / "ulp_rel_le.db", [int_exact, int_le, off_exact, off_le])
    assert prof_le.intended_potency_relation == "<="
    assert prof_le.safety_panel_hits[0].potency_relation == "<="
    assert prof_le.min_selectivity_fold is None


def test_load_pose_complex_sdf_model_index_selection_and_bounds(tmp_path: Path) -> None:
    """load_pose_complex honors model_index on .sdf/.sdf.gz and raises ValueError when out of range."""
    from rdkit.Geometry import Point3D

    base_mol = _embed_3d_heavy("O=C(O)c1ccccc1")
    pose0 = Chem.Mol(base_mol)
    pose0.SetProp("pLDDT", "71.5")

    pose1 = Chem.Mol(base_mol)
    conf1 = pose1.GetConformer(0)
    for i in range(pose1.GetNumAtoms()):
        pt = conf1.GetAtomPosition(i)
        conf1.SetAtomPosition(i, Point3D(pt.x + 5.0, pt.y, pt.z))
    pose1.SetProp("pLDDT", "93.2")

    p0_x = pose0.GetConformer(0).GetAtomPosition(0).x
    p1_x = pose1.GetConformer(0).GetAtomPosition(0).x

    sdf_path = tmp_path / "two_poses.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(pose0)
    writer.write(pose1)
    writer.close()

    sdf_gz_path = tmp_path / "two_poses.sdf.gz"
    sdf_gz_path.write_bytes(gzip.compress(sdf_path.read_bytes()))

    rec_st = _build_complex_structure(base_mol)
    del rec_st[0]["B"]
    rec_pdb = _write_pdb(rec_st, tmp_path / "receptor.pdb")

    for pose_file in (sdf_path, sdf_gz_path):
        _st1, mol1, plddt1 = cp.load_pose_complex(
            pose_file, "O=C(O)c1ccccc1", receptor_path=rec_pdb, model_index=1
        )
        assert mol1.GetNumConformers() == 1
        assert mol1.GetConformer(0).GetAtomPosition(0).x == pytest.approx(p1_x, abs=1e-3)
        assert plddt1 == pytest.approx(93.2)
        assert json.loads(mol1.GetProp("_litmus_model_plddts_json")) == [93.2]

        _st0, mol0, plddt0 = cp.load_pose_complex(
            pose_file, "O=C(O)c1ccccc1", receptor_path=rec_pdb, model_index=0
        )
        assert mol0.GetNumConformers() == 1
        assert mol0.GetConformer(0).GetAtomPosition(0).x == pytest.approx(p0_x, abs=1e-3)
        assert plddt0 == pytest.approx(71.5)
        assert json.loads(mol0.GetProp("_litmus_model_plddts_json")) == [71.5]

        _st_all, mol_all, plddt_all = cp.load_pose_complex(
            pose_file, "O=C(O)c1ccccc1", receptor_path=rec_pdb, model_index=None
        )
        assert mol_all.GetNumConformers() == 2
        assert plddt_all == pytest.approx(71.5)
        assert json.loads(mol_all.GetProp("_litmus_model_plddts_json")) == [71.5, 93.2]

        for oob_idx in (2, 999):
            with pytest.raises(ValueError, match="out of range"):
                cp.load_pose_complex(
                    pose_file, "O=C(O)c1ccccc1", receptor_path=rec_pdb, model_index=oob_idx
                )

    rep_pose1 = pc.check_pose_plausibility(
        sdf_path, "O=C(O)c1ccccc1", receptor_path=rec_pdb, pose_index=1
    )
    assert rep_pose1.overall_passed is True
    assert rep_pose1.mean_ligand_plddt == pytest.approx(93.2)
    assert rep_pose1.diagnostics["pose_index_evaluated"] == 1


def test_interference_cached_aid_by_cid_huge_int_overflow_evicts_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt cached aid_by_cid JSON containing >float-range integers evicts cleanly without OverflowError."""
    monkeypatch.setattr("litmus_bio.audit.interference.time.sleep", lambda _s: None)
    monkeypatch.setattr("litmus_bio.config.time.sleep", lambda _s: None)

    huge_int = 10**400
    assert (
        inf._parse_cached_aid_by_cid(
            {"1935": [{"sid": "1", "outcome": "Active", "ac50_um": huge_int, "comment": None}]}
        )
        is None
    )

    mcache = LitmusCache(tmp_path / "overflow_meta.db")
    mcache.set_json(
        "aid_metadata_v2",
        "cs_meta_v2:587",
        {
            "aid": 587,
            "name": "Texas Red Autofluorescence",
            "classification": "DIRECT_COUNTER_SCREEN",
            "mechanism": "optical_autofluorescence",
        },
    )
    gz_dir = tmp_path / "overflow_gz"
    gz_dir.mkdir()
    gz_file = gz_dir / "aid_587_by_cid.json.gz"
    gz_file.write_bytes(
        gzip.compress(
            json.dumps(
                {"1935": [{"sid": "1", "outcome": "Active", "ac50_um": huge_int, "comment": None}]}
            ).encode("utf-8")
        )
    )
    concise_ok = {
        "Table": {
            "Columns": {"Column": ["SID", "CID", "Activity Outcome", "Activity Value [uM]"]},
            "Row": [{"Cell": ["1", "1935", "Active", "1.0"]}],
        }
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=concise_ok))
    ) as client:
        prof = inf.profile_assay_interference(
            _tacrine_identity(), aids=[587], client=client, cache=mcache, aid_cache_dir=gz_dir
        )
    assert prof.coverage.complete is True
    assert len(prof.active_interference_hits) == 1
    reloaded = inf._parse_cached_aid_by_cid(json.loads(gzip.decompress(gz_file.read_bytes())))
    assert reloaded is not None and 1935 in reloaded


def _sel_canon_target_meta(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "target_chembl_id": "CHEMBL240",
        "pref_name": "KCNH2",
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "accessions": ["Q12809"],
        "interpro_ids": ["IPR003968"],
        "pfam_ids": [],
        "panther_stems": [],
    }
    return {**base, **overrides}


def _sel_canon_uniprot_meta(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "uniprot_id": "P15428",
        "primary_accession": "P15428",
        "secondary_accessions": [],
        "similarity_families": [],
        "interpro_ids": ["IPR002347"],
        "pfam_ids": [],
        "panther_stems": [],
    }
    return {**base, **overrides}


def _sel_target_rec(tid: str, name: str, acc: str, ipr: str) -> dict[str, object]:
    return {
        "target_chembl_id": tid,
        "pref_name": name,
        "target_type": "SINGLE PROTEIN",
        "organism": "Homo sapiens",
        "target_components": [
            {"accession": acc, "target_component_xrefs": [{"xref_src_db": "InterPro", "xref_id": ipr}]}
        ],
    }


def _sel_uniprot_resp() -> dict[str, object]:
    return {
        "primaryAccession": "P15428",
        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
    }


def test_selectivity_activity_scalar_fields_fail_closed_and_reject_poisoned_cache(
    tmp_path: Path,
) -> None:
    """Corrupted ChEMBL activity scalar fields fail closed without caching, heal on retry, and reject poisoned cache reads."""
    healthy_target_resp = {
        "targets": [
            _sel_target_rec("CHEMBL240", "KCNH2", "Q12809", "IPR003968"),
            _sel_target_rec("CHEMBL1293255", "PGDH", "P15428", "IPR002347"),
        ],
        "page_meta": {"total_count": 2, "next": None},
    }
    uniprot_resp = _sel_uniprot_resp()
    healthy_off_row = _act_row(100, "CHEMBL240", value="25")

    bad_off_variants: list[tuple[str, dict[str, object]]] = [
        ("standard_type_list", _act_row(1, "CHEMBL240", standard_type=["IC50"])),
        ("standard_units_list", _act_row(2, "CHEMBL240", standard_units=["nM"])),
        ("standard_relation_list", _act_row(3, "CHEMBL240", standard_relation=["="])),
        ("standard_value_list", _act_row(4, "CHEMBL240", value=["25"])),
        ("standard_value_bool", _act_row(5, "CHEMBL240", value=True)),
        ("standard_value_nan_str", _act_row(6, "CHEMBL240", value="NaN")),
        ("standard_value_inf_str", _act_row(7, "CHEMBL240", value="1e500")),
        ("standard_value_huge_int", _act_row(8, "CHEMBL240", value=10**400)),
        ("standard_value_alpha", _act_row(9, "CHEMBL240", value="ND")),
        ("pchembl_list", _act_row(10, "CHEMBL240", value=None, pchembl_value=["7.6"])),
        ("pchembl_bool", _act_row(11, "CHEMBL240", value=None, pchembl_value=True)),
        ("pchembl_inf_str", _act_row(12, "CHEMBL240", value=None, pchembl_value="Infinity")),
        ("assay_organism_list", _act_row(13, "CHEMBL240", assay_organism=["Homo sapiens"])),
        ("assay_variant_mutation_list", _act_row(14, "CHEMBL240", assay_variant_mutation=["WT"])),
        ("assay_variant_accession_int", _act_row(15, "CHEMBL240", assay_variant_accession=12809)),
        ("text_value_list", _act_row(16, "CHEMBL240", text_value=["Inactive"])),
        ("standard_text_value_list", _act_row(17, "CHEMBL240", standard_text_value=["Not Active"])),
        ("data_validity_comment_list", _act_row(18, "CHEMBL240", data_validity_comment=["Outside typical range"])),
        ("activity_comment_list", _act_row(19, "CHEMBL240", activity_comment=["Active"])),
        ("assay_type_list", _act_row(20, "CHEMBL240", assay_type=["B"])),
        ("assay_description_list", _act_row(21, "CHEMBL240", assay_description=["Human receptor inhibition"])),
        ("target_organism_list", _act_row(22, "CHEMBL240", target_organism=["Homo sapiens"])),
        ("molecule_chembl_id_list", _act_row(23, "CHEMBL240", molecule_chembl_id=["CHEMBL95"])),
        ("smilesless_molecule_chembl_id_list", _act_row(24, "CHEMBL240", canonical_smiles=None, molecule_chembl_id=["CHEMBL95"])),
        ("parent_molecule_chembl_id_list", _act_row(25, "CHEMBL240", parent_molecule_chembl_id=["CHEMBL95"])),
    ]

    def _make_handler(rows_fn: Any, on_act: Any = None) -> Any:
        def _serve(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/activity.json"):
                if on_act is not None:
                    on_act()
                rows = rows_fn()
                return httpx.Response(200, json={"activities": rows, "page_meta": {"total_count": len(rows), "next": None}})
            if req.url.path.endswith("/target.json"):
                return httpx.Response(200, json=healthy_target_resp)
            if req.url.path.endswith("/P15428.json"):
                return httpx.Response(200, json=uniprot_resp)
            raise AssertionError(req.url)

        return _serve

    def _assert_healthy(prof: Any, label: str) -> None:
        assert prof.coverage.complete is True, label
        assert prof.distinct_human_targets_active == 1, label
        assert len(prof.safety_panel_hits) == 1, label
        assert prof.min_selectivity_fold == pytest.approx(2.5), label

    for label, bad_row in bad_off_variants:
        cache = LitmusCache(tmp_path / f"act_scalar_{label}.db")
        state = {"healed": False}
        handler = _make_handler(lambda br=bad_row, st=state: [healthy_off_row] if st["healed"] else [br])
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            prof_bad = sel.profile_target_selectivity("P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=cache)
            assert prof_bad.coverage.complete is False, label
            assert any(f.error == "malformed_activity_fields" for f in prof_bad.coverage.failed_queries), (label, prof_bad.coverage.failed_queries)
            assert cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10") is None, label
            assert cache.get_json("chembl_selectivity_acts_v3", "parent_molecule_chembl_id:CHEMBL95:500:10") is None, label

            state["healed"] = True
            _assert_healthy(sel.profile_target_selectivity("P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=cache), label)

    # Corrupted assay_variant_mutation on intended target fails closed and heals on retry
    int_cache = LitmusCache(tmp_path / "act_scalar_intended_variant.db")
    int_state = {"healed": False}
    bad_int_rows = [_act_row(201, "CHEMBL1293255", value="10", assay_variant_mutation=["WT"]), healthy_off_row]
    good_int_rows = [_act_row(201, "CHEMBL1293255", value="10", assay_variant_mutation="WT"), healthy_off_row]
    with httpx.Client(transport=httpx.MockTransport(_make_handler(lambda: good_int_rows if int_state["healed"] else bad_int_rows))) as client:
        prof_int_bad = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=int_cache)
        assert prof_int_bad.coverage.complete is False
        assert any(f.error == "malformed_activity_fields" for f in prof_int_bad.coverage.failed_queries)
        assert int_cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10") is None

        int_state["healed"] = True
        prof_int_ok = sel.profile_target_selectivity("P15428", _tacrine_identity(), client=client, cache=int_cache)
        assert prof_int_ok.intended_potency_um == pytest.approx(0.01)
        _assert_healthy(prof_int_ok, "intended_variant")

    # Pre-seeded poisoned chembl_selectivity_acts_v3 bundles are rejected on read and refetched cleanly
    assert sel._has_valid_activity_scalar_fields(_act_row(99, value=np.bool_(True))) is False
    assert sel._has_valid_activity_scalar_fields(_act_row(99, value="")) is True
    assert sel._has_valid_activity_scalar_fields(_act_row(99, value=None, pchembl_value="7.6")) is True

    for label, bad_row in bad_off_variants:
        bundle = {"candidate_records": 1, "allowed_mols": ["CHEMBL95"], "activities": [bad_row]}
        assert sel._is_valid_cached_activity_bundle(bundle, {"CHEMBL95"}) is None, label

    poison_cache = LitmusCache(tmp_path / "poisoned_act_read.db")
    poison_bundle = {"candidate_records": 1, "allowed_mols": ["CHEMBL95"], "activities": [_act_row(1, "CHEMBL240", standard_type=["IC50"])]}
    poison_cache.set_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10", poison_bundle)
    poison_cache.set_json("chembl_selectivity_acts_v3", "parent_molecule_chembl_id:CHEMBL95:500:10", poison_bundle)
    act_fetches = 0

    def _bump() -> None:
        nonlocal act_fetches
        act_fetches += 1

    with httpx.Client(transport=httpx.MockTransport(_make_handler(lambda: [healthy_off_row], on_act=_bump))) as client:
        prof_refetched = sel.profile_target_selectivity("P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=poison_cache)
    assert act_fetches == 2
    _assert_healthy(prof_refetched, "poisoned_refetch")


def test_selectivity_cached_target_meta_and_uniprot_family_canonical_symmetry(
    tmp_path: Path,
) -> None:
    """Non-canonical cached target metadata and UniProt family entries are rejected on read and refetched cleanly."""
    non_canonical_target_entries: list[tuple[str, dict[str, object]]] = [
        ("lowercase_target_type", _sel_canon_target_meta(target_type="single protein")),
        ("padded_target_type", _sel_canon_target_meta(target_type=" SINGLE PROTEIN ")),
        ("lowercase_accession", _sel_canon_target_meta(accessions=["q12809"])),
        ("lowercase_interpro", _sel_canon_target_meta(interpro_ids=["ipr003968"])),
        ("unstripped_panther_subfamily", _sel_canon_target_meta(interpro_ids=[], panther_stems=["PTHR12345:SF12"])),
    ]
    target_payload = {"targets": [_sel_target_rec("CHEMBL240", "KCNH2", "Q12809", "IPR003968")], "page_meta": {"total_count": 1, "next": None}}
    uniprot_resp = _sel_uniprot_resp()

    for label, bad_meta in non_canonical_target_entries:
        assert sel._is_valid_cached_target_meta(bad_meta, "CHEMBL240") is False, label
        cache = LitmusCache(tmp_path / f"noncanon_tmeta_{label}.db")
        cache.set_json("chembl_target_meta_v3", "CHEMBL240", bad_meta)
        target_fetches = 0

        def _serve(req: httpx.Request) -> httpx.Response:
            nonlocal target_fetches
            if req.url.path.endswith("/activity.json"):
                return httpx.Response(200, json={"activities": [_act_row(1, "CHEMBL240", value="25")], "page_meta": {"total_count": 1, "next": None}})
            if req.url.path.endswith("/target.json"):
                target_fetches += 1
                return httpx.Response(200, json=target_payload)
            if req.url.path.endswith("/P15428.json"):
                return httpx.Response(200, json=uniprot_resp)
            raise AssertionError(req.url)

        with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
            prof = sel.profile_target_selectivity("P15428", _tacrine_identity(), target_potency_um=0.01, client=client, cache=cache)
        assert target_fetches == 1 and prof.coverage.complete is True, label
        assert prof.distinct_human_targets_active == 1 and len(prof.safety_panel_hits) == 1, label
        assert prof.min_selectivity_fold == pytest.approx(2.5), label

    non_canonical_uniprot_entries = [
        _sel_canon_uniprot_meta(uniprot_id="p15428"),
        _sel_canon_uniprot_meta(similarity_families=["Belongs to the SDR family"], interpro_ids=[]),
        _sel_canon_uniprot_meta(interpro_ids=["ipr002347"]),
        _sel_canon_uniprot_meta(interpro_ids=[], panther_stems=["PTHR12345:SF12"]),
    ]
    for bad_uni in non_canonical_uniprot_entries:
        assert sel._is_valid_cached_uniprot_family(bad_uni, "P15428") is False

    ucache = LitmusCache(tmp_path / "uni_bad_comment_type.db")
    bad_uni_resp = {
        "primaryAccession": "P15428",
        "comments": [{"commentType": ["SIMILARITY"], "texts": [{"value": "SDR family"}]}],
        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
    }
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=bad_uni_resp))) as client:
        sig, err = sel._fetch_uniprot_family_signature("P15428", client=client, cache=ucache)
    assert sig.is_empty() and err is not None and err.error == "malformed_uniprot_payload"
    assert ucache.get_json("uniprot_family_v1", "P15428") is None
