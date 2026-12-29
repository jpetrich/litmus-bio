"""Offline regression tests for leakage reconciliation, multi-model pairing, and pLDDT provenance."""

from __future__ import annotations

import json
from pathlib import Path

import gemmi
import httpx
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from litmus_bio import cli
from litmus_bio.benchmark.leakage import audit_training_leakage
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.cif_pose import extract_ligand_from_cif
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.chem.pose_checks import check_pose_plausibility

_SAMPLE_LIG = "CCOc1ccccc1"
_SAMPLE_FASTA = (
    ">sp|P15428|PGDH_HUMAN\n"
    "MHVNGKVALVTGAAQGIGRAFAEALLLKGAKVALVDWNLEAGVQCKAALDEQFEPQKTLF\n"
)


def _embed_no_h(smiles: str, *, seed: int = 419) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    return Chem.RemoveHs(mol)


def _write_multimodel_complex(
    path: Path,
    models: tuple[str, ...],
    *,
    smiles: str = _SAMPLE_LIG,
    b_iso: float = 14.0,
    prot_res: tuple[str, str, str] = ("ALA", "CA", "C"),
    prot_offset: tuple[float, float, float] = (12.0, 0.0, 0.0),
    cofactor_clash_in_model: int | None = None,
    extra_cif_lines: str = "",
    pdb_header_lines: list[str] | None = None,
) -> Path:
    lig = _embed_no_h(smiles)
    xyz = lig.GetConformer().GetPositions()
    st = gemmi.Structure()
    st.name = "Synthetic"
    for idx, kind in enumerate(models):
        model = gemmi.Model(str(idx + 1))
        for chain_name, res_name in [("A", prot_res[0]), ("B", "LIG")]:
            if kind == "missing" and chain_name == "B":
                continue
            if kind == "no_protein" and chain_name == "A":
                continue
            ch = gemmi.Chain(chain_name)
            res = gemmi.Residue()
            res.name = res_name
            res.het_flag = "A" if chain_name == "A" else "H"
            res.seqid = gemmi.SeqId("113" if prot_res[0] == "CYS" else "1")
            if chain_name == "A":
                if kind == "clash":
                    coords = [xyz[0]]
                elif kind == "close_cys":
                    coords = [xyz[0] + (3.2, 0.0, 0.0)]
                elif kind == "far_cys":
                    coords = [xyz[0] + (18.0, 0.0, 0.0)]
                else:
                    coords = [prot_offset]
            else:
                coords = xyz[:-1] if kind == "truncated" else xyz
            for i, v in enumerate(coords):
                atom = gemmi.Atom()
                sym = prot_res[2] if chain_name == "A" else lig.GetAtomWithIdx(i).GetSymbol()
                atom.name = prot_res[1] if chain_name == "A" else f"{sym}{i + 1}"
                atom.element = gemmi.Element(sym)
                atom.pos = gemmi.Position(float(v[0]), float(v[1]), float(v[2]))
                atom.occ = 1.0
                atom.b_iso = b_iso
                res.add_atom(atom)
            ch.add_residue(res)
            if chain_name == "A" and cofactor_clash_in_model == idx:
                cof = gemmi.Residue()
                cof.name = "NAD"
                cof.het_flag = "H"
                cof.seqid = gemmi.SeqId("501")
                catom = gemmi.Atom()
                catom.name = "C4N"
                catom.element = gemmi.Element("C")
                catom.pos = gemmi.Position(float(xyz[0][0]), float(xyz[0][1]), float(xyz[0][2]))
                catom.occ = 1.0
                catom.b_iso = 20.0
                cof.add_atom(catom)
                ch.add_residue(cof)
            model.add_chain(ch)
        st.add_model(model)

    if path.suffix == ".pdb":
        st.write_pdb(str(path))
        if pdb_header_lines:
            raw = path.read_text(encoding="utf-8")
            path.write_text("\n".join(pdb_header_lines) + "\n" + raw, encoding="utf-8")
    else:
        st.make_mmcif_document().write_file(str(path))
        if extra_cif_lines:
            raw = path.read_text(encoding="utf-8")
            path.write_text(raw + "\n" + extra_cif_lines + "\n", encoding="utf-8")
    return path


def _homolog_entry(pdb_id: str) -> dict:
    comp = {
        "chem_comp": {"id": "ABC", "type": "NON-POLYMER", "name": "example"},
        "rcsb_chem_comp_descriptor": {"SMILES_stereo": _SAMPLE_LIG, "SMILES": _SAMPLE_LIG},
    }
    return {
        "rcsb_id": pdb_id,
        "rcsb_accession_info": {"initial_release_date": "2019-01-01T00:00:00Z"},
        "polymer_entities": [
            {
                "rcsb_polymer_entity_container_identifiers": {
                    "entity_id": "1",
                    "reference_sequence_identifiers": [
                        {"database_name": "UniProt", "database_accession": "Q8VCC1"}
                    ],
                }
            }
        ],
        "nonpolymer_entities": [] if pdb_id == "1AAA" else [{"nonpolymer_comp": comp}],
    }


def test_exact_match_requires_full_inchikey_not_tanimoto_one(tmp_path: Path) -> None:
    palmitate = "C" * 16 + "(=O)O"
    palmitate_ik = standardize_single_api_parent(palmitate)[2]
    acids = ["C" * n + "(=O)O" for n in range(8, 23)]
    same_inv = {
        "uniprot_id": "P15090",
        "cutoff_date": "2023-06-01",
        "total_pdb_entries": 1,
        "pre_cutoff_ligands": [
            {
                "pdb_id": "2HNX",
                "comp_id": "PLM",
                "smiles": palmitate,
                "release_date": "2007-02-06",
            }
        ],
        "post_cutoff_ligands": [],
        "errors": [],
    }
    report = audit_training_leakage(
        "P15090",
        acids,
        model_preset="boltz2",
        include_homologs=False,
        cache=LitmusCache(tmp_path / "fatty.db"),
        same_target_fetcher=lambda *a, **kw: same_inv,
    )
    exact_lengths = {
        n
        for n, item in zip(range(8, 23), report.items, strict=True)
        if item.leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    }
    assert exact_lengths == {16}
    c16_item = report.items[16 - 8]
    assert c16_item.parent_inchikey == palmitate_ik
    # Neighboring fatty acids share Morgan Tanimoto == 1.0 but MUST NOT be labeled EXACT
    c15_item = report.items[15 - 8]
    c17_item = report.items[17 - 8]
    assert c15_item.max_tanimoto == 1.0
    assert c17_item.max_tanimoto == 1.0
    assert c15_item.leakage_class == "HIGH_SIMILARITY_LEAK"
    assert c17_item.leakage_class == "HIGH_SIMILARITY_LEAK"


def test_incomplete_coverage_marks_unresolved_and_nulls_novel_auc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scored = [
        {"smiles": _SAMPLE_LIG, "label": 1, "model_score": 0.91},
        {"smiles": "Clc1ccc(Cl)cc1", "label": 0, "model_score": 0.33},
        {"smiles": "N#Cc1ccccc1", "label": 1, "model_score": 0.89},
        {"smiles": "NCCNCCNC", "label": 0, "model_score": 0.17},
    ]
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(404))) as client:
        report = audit_training_leakage(
            "P15428",
            scored,
            model_preset="boltz2",
            cache=LitmusCache(tmp_path / "outage.db"),
            n_boot=50,
            client=client,
            include_homologs=False,
        )
    assert report.coverage.complete is False
    assert report.counts_by_class["NOVEL_SCAFFOLD"] == 0
    assert report.counts_by_class["UNRESOLVED_INCOMPLETE_COVERAGE"] == 4
    assert all(it.leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE" for it in report.items)
    assert report.stratified_roc_auc is not None
    assert report.stratified_roc_auc["novel_scaffold"] is None
    assert report.stratified_roc_auc["unresolved_incomplete_coverage"]["count"] == 4
    assert report.stratified_roc_auc["leaked_or_similar"]["count"] == 0

    # Confirmed exact match still reported while unmatched query becomes UNRESOLVED on partial outage
    partial_same = {
        "uniprot_id": "P15428",
        "cutoff_date": "2023-06-01",
        "total_pdb_entries": 1,
        "pre_cutoff_ligands": [
            {
                "pdb_id": "1PRE",
                "comp_id": "LIG",
                "smiles": _SAMPLE_LIG,
                "release_date": "2020-01-01",
            }
        ],
        "post_cutoff_ligands": [],
        "errors": [],
    }
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as client:
        rep_partial = audit_training_leakage(
            "P15428",
            [_SAMPLE_LIG, "O=C(Nc1nncs1)C1CCCCC1"],
            model_preset="boltz2",
            cache=LitmusCache(tmp_path / "partial.db"),
            client=client,
            include_homologs=True,
            same_target_fetcher=lambda *a, **kw: partial_same,
        )
    assert rep_partial.coverage.complete is False
    assert rep_partial.items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert rep_partial.items[1].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"

    # Rich CLI formatter must handle novel_scaffold=None without crashing
    csv_path = tmp_path / "scored.csv"
    csv_path.write_text(
        f"smiles,label,score\n{_SAMPLE_LIG},1,0.9\nNCCNCCNC,0,0.2\n",
        encoding="utf-8",
    )
    err_same = {
        "uniprot_id": "P15428",
        "cutoff_date": "2023-06-01",
        "total_pdb_entries": 0,
        "pre_cutoff_ligands": [],
        "post_cutoff_ligands": [],
        "errors": [{"source": "rcsb_pdb", "endpoint": "test", "error": "down"}],
    }
    monkeypatch.setattr(
        "litmus_bio.benchmark.leakage.fetch_pre_cutoff_pdb_ligands",
        lambda *a, **kw: err_same,
    )
    res = CliRunner().invoke(
        cli.app,
        [
            "check-leakage",
            "-u",
            "P15428",
            "-i",
            str(csv_path),
            "--score-col",
            "score",
            "--label-col",
            "label",
            "--no-homologs",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "UNRESOLVED_INCOMPLETE_COVERAGE" in res.stdout


@pytest.mark.parametrize(
    "fault",
    [
        "healthy",
        "repeated",
        "duplicate_within_page",
        "204_second_page",
        "malformed_hit",
        "non_mapping_hit",
        "missing_date",
        "invalid_date",
        "missing_descriptor",
        "unparseable_descriptor",
        "missing_entry",
        "non_dict_entry",
    ],
)
def test_homolog_pagination_and_graphql_faults_fail_closed_and_retry(
    tmp_path: Path,
    fault: str,
) -> None:
    cache = LitmusCache(tmp_path / "hom_fault.db")
    bad = fault

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path.endswith(".fasta"):
            return httpx.Response(200, text=_SAMPLE_FASTA)
        body = json.loads(req.content)
        if path.endswith("/query"):
            start = body["request_options"]["paginate"]["start"]
            if bad == "duplicate_within_page":
                hits = [
                    {"identifier": "1AAA_1", "sequence_identity": 0.88},
                    {"identifier": "1AAA_1", "sequence_identity": 0.88},
                ]
                return httpx.Response(200, json={"total_count": 2, "result_set": hits})
            if start > 0 and bad == "204_second_page":
                return httpx.Response(204)
            key = "1AAA_1" if start == 0 or bad == "repeated" else "2BBB_1"
            hit: object = {"identifier": key, "sequence_identity": 0.88}
            if start > 0 and bad == "malformed_hit":
                hit = {"sequence_identity": 0.88}
            elif start > 0 and bad == "non_mapping_hit":
                hit = "not-a-dict"
            return httpx.Response(200, json={"total_count": 2, "result_set": [hit]})
        if path.endswith("/graphql"):
            ids = body["variables"]["ids"]
            rows: list[object] = []
            for pid in ids:
                r = _homolog_entry(pid)
                if pid == "2BBB":
                    if bad == "missing_date":
                        del r["rcsb_accession_info"]["initial_release_date"]
                    elif bad == "invalid_date":
                        r["rcsb_accession_info"]["initial_release_date"] = "not-a-date"
                    elif bad == "missing_descriptor":
                        del r["nonpolymer_entities"][0]["nonpolymer_comp"]["rcsb_chem_comp_descriptor"]
                    elif bad == "unparseable_descriptor":
                        r["nonpolymer_entities"][0]["nonpolymer_comp"]["rcsb_chem_comp_descriptor"] = {
                            "SMILES_stereo": "not-a-smiles(((("
                        }
                    elif bad == "missing_entry":
                        continue
                    elif bad == "non_dict_entry":
                        rows.append("bad-entry")
                        continue
                rows.append(r)
            return httpx.Response(200, json={"data": {"entries": rows}})
        raise AssertionError(path)

    empty_same = {
        "pre_cutoff_ligands": [],
        "post_cutoff_ligands": [],
        "total_pdb_entries": 0,
        "errors": [],
    }
    reports = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        for cur_fault in (fault, "healthy"):
            bad = cur_fault
            reports.append(
                audit_training_leakage(
                    "P15428",
                    [_SAMPLE_LIG],
                    model_preset="boltz2",
                    cache=cache,
                    client=client,
                    same_target_fetcher=lambda *a, **kw: empty_same,
                )
            )
    assert reports[0].coverage.complete == (fault == "healthy")
    if fault != "healthy":
        assert reports[0].items[0].leakage_class == "UNRESOLVED_INCOMPLETE_COVERAGE"
    assert reports[1].coverage.complete is True
    assert reports[1].items[0].leakage_class == "EXACT_PRE_CUTOFF_PDB_MATCH"
    assert reports[1].items[0].nearest_pdb_id == "2BBB"
    assert cache.get_json("leakage_homolog_pdb_v4", "P15428:2023-06-01:0.7:100:none") is not None


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize(
    "models",
    [("ok",), ("clash",), ("ok", "clash"), ("clash", "ok"), ("no_protein",), ("ok", "no_protein")],
)
def test_multimodel_pairing_and_no_protein_skipped(
    tmp_path: Path,
    suffix: str,
    models: tuple[str, ...],
) -> None:
    path = _write_multimodel_complex(tmp_path / f"complex{suffix}", models)
    rep = check_pose_plausibility(path, _SAMPLE_LIG, ligand_chain_id="B")
    prot_chk = next(c for c in rep.checks if c.name == "protein_steric_clashes")
    assert rep.diagnostics["n_poses_in_file"] == len(models)
    if "no_protein" in models:
        assert prot_chk.status == "SKIPPED"
        assert rep.overall_passed is False
    elif "clash" in models:
        assert prot_chk.status == "FAIL"
        assert rep.overall_passed is False
    else:
        assert prot_chk.status == "PASS"
        assert rep.overall_passed is True


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize("models", [("ok", "truncated"), ("ok", "missing")])
def test_truncated_or_missing_model_ligand_raises(
    tmp_path: Path,
    suffix: str,
    models: tuple[str, ...],
) -> None:
    path = _write_multimodel_complex(tmp_path / f"bad{suffix}", models)
    with pytest.raises(ValueError, match="Model index 1"):
        check_pose_plausibility(path, _SAMPLE_LIG, ligand_chain_id="B")


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize("models", [("ok", "clash"), ("clash", "ok")])
def test_pose_index_matches_standalone_model(
    tmp_path: Path,
    suffix: str,
    models: tuple[str, ...],
) -> None:
    combined = _write_multimodel_complex(tmp_path / f"both{suffix}", models)
    isolated = _write_multimodel_complex(tmp_path / f"second{suffix}", models[1:])
    sel = check_pose_plausibility(combined, _SAMPLE_LIG, pose_index=1, ligand_chain_id="B")
    ctrl = check_pose_plausibility(isolated, _SAMPLE_LIG, pose_index=0, ligand_chain_id="B")
    assert sel.overall_passed == ctrl.overall_passed
    sel_chk = next(c for c in sel.checks if c.name == "protein_steric_clashes")
    ctrl_chk = next(c for c in ctrl.checks if c.name == "protein_steric_clashes")
    assert sel_chk.status == ctrl_chk.status


def test_multimodel_cofactor_and_covalent_pairing_and_fixed_receptor(tmp_path: Path) -> None:
    # Cofactor clash only in model 1
    cof_path = _write_multimodel_complex(
        tmp_path / "cof_models.pdb",
        ("ok", "ok"),
        cofactor_clash_in_model=1,
    )
    rep_all = check_pose_plausibility(cof_path, _SAMPLE_LIG, ligand_chain_id="B")
    cof_chk = next(c for c in rep_all.checks if c.name == "cofactor_metal_water_clashes")
    assert cof_chk.status == "FAIL"
    rep_m0 = check_pose_plausibility(cof_path, _SAMPLE_LIG, pose_index=0, ligand_chain_id="B")
    assert next(c for c in rep_m0.checks if c.name == "cofactor_metal_water_clashes").status == "PASS"

    # Separate fixed receptor uses receptor_structure[0] even when pose_index=1
    fixed_rec = _write_multimodel_complex(tmp_path / "fixed_rec.pdb", ("ok", "clash"))
    rep_fixed = check_pose_plausibility(
        cof_path,
        _SAMPLE_LIG,
        receptor_path=fixed_rec,
        pose_index=1,
        ligand_chain_id="B",
    )
    assert next(c for c in rep_fixed.checks if c.name == "protein_steric_clashes").status == "PASS"

    # Covalent warhead pairing checks each conformer against its own model's CYS113
    cov_smi = "C=CC(=O)Nc1ccccc1"
    cov_path = _write_multimodel_complex(
        tmp_path / "cov_models.pdb",
        ("far_cys", "close_cys"),
        smiles=cov_smi,
        prot_res=("CYS", "SG", "S"),
    )
    rep_cov = check_pose_plausibility(cov_path, cov_smi, ligand_chain_id="B")
    cov_diag = rep_cov.diagnostics.get("covalent_warhead_geometry")
    assert isinstance(cov_diag, dict)
    assert cov_diag["best_conformer_index"] == 1
    assert cov_diag["target_residue"] == "A:CYS113"


def test_plddt_provenance_gating_for_cif_and_pdb(tmp_path: Path) -> None:
    # 1. Untagged mmCIF: None by default, 14.0 with explicit b_factor_is_plddt=True
    untagged_cif = _write_multimodel_complex(tmp_path / "untagged.cif", ("ok",), b_iso=14.0)
    assert check_pose_plausibility(untagged_cif, _SAMPLE_LIG, ligand_chain_id="B").mean_ligand_plddt is None
    assert (
        check_pose_plausibility(
            untagged_cif, _SAMPLE_LIG, ligand_chain_id="B", b_factor_is_plddt=True
        ).mean_ligand_plddt
        == 14.0
    )

    # 2. Experimental mmCIF (_exptl.method / _refine.ls_d_res_high / _em_3d_reconstruction.resolution)
    for idx, exp_tag in enumerate(
        (
            "_exptl.method 'X-RAY DIFFRACTION'",
            "_refine.ls_d_res_high 1.95",
            "_em_3d_reconstruction.resolution 2.8",
        )
    ):
        exp_cif = _write_multimodel_complex(
            tmp_path / f"exp_{idx}.cif",
            ("ok",),
            b_iso=18.5,
            extra_cif_lines=f"{exp_tag}\n_software.name AlphaFold3",
        )
        assert (
            check_pose_plausibility(
                exp_cif, _SAMPLE_LIG, ligand_chain_id="B", b_factor_is_plddt=True
            ).mean_ligand_plddt
            is None
        )
        _, plddt = extract_ligand_from_cif(
            exp_cif, _SAMPLE_LIG, chain_id="B", b_factor_is_plddt=True
        )
        assert plddt is None

    # 3. Positive mmCIF provenance: _ma_qa_metric_local and predictor software tags
    ma_qa_cif = _write_multimodel_complex(
        tmp_path / "ma_qa.cif",
        ("ok",),
        b_iso=0.91,
        extra_cif_lines=(
            "_ma_qa_metric.id 1\n"
            "_ma_qa_metric.name pLDDT\n"
            "_ma_qa_metric_local.metric_id 1\n"
            "_ma_qa_metric_local.label_seq_id 1\n"
            "_ma_qa_metric_local.metric_value 91.0"
        ),
    )
    assert check_pose_plausibility(ma_qa_cif, _SAMPLE_LIG, ligand_chain_id="B").mean_ligand_plddt == 91.0

    for sw_name in ("Boltz-2", "AlphaFold3", "Chai-1", "Protenix"):
        sw_cif = _write_multimodel_complex(
            tmp_path / f"sw_{sw_name.lower()}.cif",
            ("ok",),
            b_iso=84.5,
            extra_cif_lines=f"_software.name '{sw_name}'",
        )
        assert check_pose_plausibility(sw_cif, _SAMPLE_LIG, ligand_chain_id="B").mean_ligand_plddt == 84.5

    # 4. PDB EXPDTA rejected even with opt-in or predictor remark; Boltz remark accepted; "CHAIN" not matched
    xray_pdb = _write_multimodel_complex(
        tmp_path / "xray.pdb",
        ("ok",),
        b_iso=22.0,
        pdb_header_lines=[
            "EXPDTA    X-RAY DIFFRACTION",
            "REMARK 999 TEMPLATE FROM ALPHAFOLD3",
        ],
    )
    assert (
        check_pose_plausibility(
            xray_pdb, _SAMPLE_LIG, ligand_chain_id="B", b_factor_is_plddt=True
        ).mean_ligand_plddt
        is None
    )

    boltz_pdb = _write_multimodel_complex(
        tmp_path / "boltz.pdb",
        ("ok",),
        b_iso=86.2,
        pdb_header_lines=["REMARK 999 PREDICTED BY BOLTZ-2"],
    )
    assert check_pose_plausibility(boltz_pdb, _SAMPLE_LIG, ligand_chain_id="B").mean_ligand_plddt == 86.2

    chain_word_pdb = _write_multimodel_complex(
        tmp_path / "chain_word.pdb",
        ("ok",),
        b_iso=31.0,
        pdb_header_lines=["HEADER    CHAIN TEST"],
    )
    assert (
        check_pose_plausibility(chain_word_pdb, _SAMPLE_LIG, ligand_chain_id="B").mean_ligand_plddt
        is None
    )

    # 5. Connectivity-mismatch fallback path also gates mean_ligand_plddt on provenance
    xray_mismatch = _write_multimodel_complex(
        tmp_path / "xray_mismatch.cif",
        ("ok",),
        b_iso=19.0,
        extra_cif_lines="_exptl.method 'X-RAY DIFFRACTION'",
    )
    rep_mm = check_pose_plausibility(
        xray_mismatch, "CCCCCCOc1ccccc1", ligand_chain_id="B", b_factor_is_plddt=True
    )
    assert rep_mm.overall_passed is False
    assert rep_mm.mean_ligand_plddt is None
