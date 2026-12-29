"""v0.4.0a2 dogfooding hardening tests: Greek-letter gene aliases & Pfizer Wager CNS MPO."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

import litmus_bio
from litmus_bio import compute_cns_mpo
from litmus_bio.audit import provenance as prov
from litmus_bio.audit.provenance import (
    _normalize_gene_text_and_greek_tokens,
    detect_target_annotation_conflicts,
)
from litmus_bio.cache import LitmusCache
from litmus_bio.chem.descriptors import _monotonic_desirability, _tpsa_desirability
from litmus_bio.cli import app

_CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
_PIRFENIDONE = "Cc1ccc(=O)n(-c2ccccc2)c1"
_DONEPEZIL = "COc1cc2c(cc1OC)C(=O)C(CC1CCN(Cc3ccccc3)CC1)C2"
_DONEPEZIL_HCL = f"{_DONEPEZIL}.Cl"
_METHOTREXATE = "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1"
_RITONAVIR = "CC(C)c1nc(CN(C)C(=O)N[C@@H](C(C)C)C(=O)N[C@@H](Cc2ccccc2)C[C@H](O)[C@H](Cc2ccccc2)NC(=O)OCc2cncs2)cs1"


def _run_conflict_check(
    tmp_path: Path,
    *,
    aid: int,
    title: str,
    requested_uniprot: str,
    expected_gene: str,
    gene_names: list[str],
    dep_targets: list[dict] | None = None,
) -> list:
    payload = {
        "PC_AssayContainer": [
            {
                "assay": {
                    "descr": {
                        "aid": {"id": aid},
                        "name": title,
                        "target": dep_targets or [],
                    }
                }
            }
        ]
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if f"/assay/aid/{aid}/description/JSON" in str(req.url):
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={})

    cache = LitmusCache(tmp_path / f"aid_{aid}.db")
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        patch.object(
            prov,
            "_get_uniprot_crossrefs",
            return_value={"gene_names": gene_names, "refseq_proteins": [], "pdb_ids": []},
        ),
    ):
        conflicts, err = detect_target_annotation_conflicts(
            aid,
            requested_uniprot=requested_uniprot,
            expected_gene=expected_gene,
            client=client,
            cache=cache,
        )
    assert err is None
    return conflicts


@pytest.mark.parametrize(
    ("aid", "title", "uniprot", "gene", "gene_names"),
    [
        (2097, "qHTS Assay for Inhibitors of GSK3beta", "P49841", "GSK3B", ["GSK3B"]),
        (2098, "Primary screen for GSK-3 beta kinase inhibitors", "P49841", "GSK3B", ["GSK3B"]),
        (2099, "Inhibitors of human GSK3β", "P49841", "GSK3B", ["GSK3B"]),
        (2100, "ER-beta (ERβ) nuclear receptor agonist assay", "Q92731", "ESR2", ["ESR2"]),
        (2101, "RXR-alpha (RXRα) transactivation screen", "P19793", "RXRA", ["RXRA"]),
        (2102, "IKK-beta (IKKβ) kinase inhibition screen", "O14920", "IKBKB", ["IKBKB"]),
    ],
)
def test_greek_letter_gene_aliases_do_not_trigger_false_conflicts(
    tmp_path: Path,
    aid: int,
    title: str,
    uniprot: str,
    gene: str,
    gene_names: list[str],
) -> None:
    conflicts = _run_conflict_check(
        tmp_path,
        aid=aid,
        title=title,
        requested_uniprot=uniprot,
        expected_gene=gene,
        gene_names=gene_names,
    )
    assert conflicts == [], f"Unexpected false conflict for {title!r}: {conflicts}"


@pytest.mark.parametrize(
    ("aid", "title", "uniprot", "gene", "gene_names", "expected_paralog"),
    [
        (3001, "qHTS Assay for Inhibitors of GSK3A", "P49841", "GSK3B", ["GSK3B"], "GSK3A"),
        (3002, "Inhibitors of GSK-3 alpha (GSK3α)", "P49841", "GSK3B", ["GSK3B"], "GSK3A"),
        (3003, "HSD17B10 biochemical dehydrogenase assay", "P51659", "HSD17B4", ["HSD17B4"], "HSD17B10"),
        (3004, "EPHX1 microsomal epoxide hydrolase screen", "P34913", "EPHX2", ["EPHX2"], "EPHX1"),
        (3005, "ALDH1A2 inhibition primary screen", "P00352", "ALDH1A1", ["ALDH1A1"], "ALDH1A2"),
        (3006, "ER-alpha (ERα) agonist counterscreen", "Q92731", "ESR2", ["ESR2"], "ERA"),
    ],
)
def test_genuine_paralog_mismatches_still_trigger_high_conflicts(
    tmp_path: Path,
    aid: int,
    title: str,
    uniprot: str,
    gene: str,
    gene_names: list[str],
    expected_paralog: str,
) -> None:
    conflicts = _run_conflict_check(
        tmp_path,
        aid=aid,
        title=title,
        requested_uniprot=uniprot,
        expected_gene=gene,
        gene_names=gene_names,
    )
    assert len(conflicts) == 1
    assert conflicts[0].severity == "HIGH"
    assert expected_paralog in conflicts[0].message


def test_greek_normalizer_does_not_mangle_english_or_beta_lactamase() -> None:
    _, toks1, _ = _normalize_gene_text_and_greek_tokens("AmpC beta-lactamase colloidal aggregation counter-screen")
    assert "AMPCB" not in toks1
    _, toks2, _ = _normalize_gene_text_and_greek_tokens("ASSAY FOR BETA-SECRETASE BACE1 INHIBITORS")
    assert "FORB" not in toks2
    assert "BACE1" in toks2


def test_wager_cns_mpo_desirability_curves_and_top_level_export() -> None:
    assert "compute_cns_mpo" in litmus_bio.__all__

    # Verify exact Wager et al. (2010) piecewise-linear breakpoints
    assert _monotonic_desirability(360.0, 360.0, 500.0) == 1.0
    assert _monotonic_desirability(430.0, 360.0, 500.0) == pytest.approx(0.5)
    assert _monotonic_desirability(500.0, 360.0, 500.0) == 0.0
    assert _tpsa_desirability(20.0) == 0.0
    assert _tpsa_desirability(30.0) == pytest.approx(0.5)
    assert _tpsa_desirability(40.0) == 1.0
    assert _tpsa_desirability(90.0) == 1.0
    assert _tpsa_desirability(105.0) == pytest.approx(0.5)
    assert _tpsa_desirability(120.0) == 0.0
    # HBD Table 1: 0->1.0, 1->0.8333, 2->0.5, 3->0.1667, >=4->0.0
    assert _monotonic_desirability(0.0, 0.5, 3.5) == 1.0
    assert _monotonic_desirability(1.0, 0.5, 3.5) == pytest.approx(5.0 / 6.0)
    assert _monotonic_desirability(2.0, 0.5, 3.5) == pytest.approx(0.5)
    assert _monotonic_desirability(3.0, 0.5, 3.5) == pytest.approx(1.0 / 6.0)
    assert _monotonic_desirability(4.0, 0.5, 3.5) == 0.0

    # Caffeine: classic CNS MPO 6.0 / 6.0
    caf = compute_cns_mpo(_CAFFEINE)
    assert caf.cns_mpo == 6.0
    assert caf.bbb_tier == "FAVORABLE"
    assert caf.charge_state_ph74 == "neutral"

    # Pirfenidone: favorable CNS drug
    pirf = compute_cns_mpo(_PIRFENIDONE)
    assert 4.0 <= pirf.cns_mpo <= 6.0
    assert pirf.bbb_tier == "FAVORABLE"

    # Donepezil & HCl salt standardize to identical parent score
    don = compute_cns_mpo(_DONEPEZIL)
    don_hcl = compute_cns_mpo(_DONEPEZIL_HCL)
    assert don.cns_mpo == don_hcl.cns_mpo
    assert don.bbb_tier == "FAVORABLE"
    assert don.most_basic_pka == pytest.approx(8.8)
    assert don.charge_state_ph74 == "cationic"

    # Methotrexate: high TPSA/HBD yet low cLogP/cLogD -> MODERATE (3.0-3.99)
    mtx = compute_cns_mpo(_METHOTREXATE)
    assert 3.0 <= mtx.cns_mpo < 4.0
    assert mtx.bbb_tier == "MODERATE"
    assert mtx.t0_tpsa == 0.0
    assert mtx.t0_hbd == 0.0

    # Ritonavir: large lipophilic polar peptidomimetic -> LIABILITY (< 3.0)
    rtv = compute_cns_mpo(_RITONAVIR)
    assert rtv.cns_mpo < 3.0
    assert rtv.bbb_tier == "LIABILITY"
    assert rtv.t0_mw == 0.0
    assert rtv.t0_clogp == 0.0
    assert rtv.t0_tpsa == 0.0
    assert rtv.t0_hbd == 0.0


def test_triage_cli_cns_mpo_flag_csv_html_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inp = tmp_path / "hits.csv"
    inp.write_text(
        f"smiles,id,boltz_prob\n{_CAFFEINE},CMPD-CAF,0.81\n{_METHOTREXATE},CMPD-MTX,0.62\n{_RITONAVIR},CMPD-RTV,0.55\n",
        encoding="utf-8",
    )
    out_with = tmp_path / "out_mpo.csv"
    html_with = tmp_path / "report_mpo.html"
    out_without = tmp_path / "out_nompo.csv"

    def _empty_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={})

    monkeypatch.setenv("LITMUS_CACHE_DIR", str(tmp_path / "cache"))
    runner = CliRunner()

    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("15-PGDH", "HPGD", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch("litmus_bio.audit.provenance.httpx.Client", return_value=httpx.Client(transport=httpx.MockTransport(_empty_handler))),
    ):
        res_on = runner.invoke(
            app,
            [
                "triage",
                "--uniprot",
                "P15428",
                "--input",
                str(inp),
                "--output",
                str(out_with),
                "--html",
                str(html_with),
                "--cns-mpo",
                "--no-interference",
                "--no-bindingdb",
                "--json",
            ],
        )
    assert res_on.exit_code == 0, res_on.output
    data_on = json.loads(res_on.stdout)
    assert data_on["rollup"]["cns_mpo_favorable"] == 1
    assert data_on["rollup"]["cns_mpo_moderate"] == 1
    assert data_on["rollup"]["cns_mpo_liability"] == 1
    assert data_on["items"][0]["cns_mpo"] == 6.0
    assert data_on["items"][0]["bbb_tier"] == "FAVORABLE"
    assert 3.0 <= data_on["items"][1]["cns_mpo"] < 4.0
    assert data_on["items"][1]["bbb_tier"] == "MODERATE"
    assert data_on["items"][2]["cns_mpo"] < 3.0
    assert data_on["items"][2]["bbb_tier"] == "LIABILITY"

    with out_with.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert "litmus_cns_mpo" in rows[0] and "litmus_bbb_tier" in rows[0]
    assert rows[0]["litmus_cns_mpo"] == "6.000"
    assert rows[0]["litmus_bbb_tier"] == "FAVORABLE"
    assert rows[1]["litmus_bbb_tier"] == "MODERATE"
    assert rows[2]["litmus_bbb_tier"] == "LIABILITY"

    html_txt = html_with.read_text(encoding="utf-8")
    assert "CNS MPO: 6.00 (FAVORABLE)" in html_txt
    assert "(MODERATE)" in html_txt
    assert "(LIABILITY)" in html_txt
    assert "litmus_cns_mpo" in html_txt

    with (
        patch.object(prov, "_resolve_target_metadata", return_value=("15-PGDH", "HPGD", [], [], 0, [], [])),
        patch.object(prov, "fetch_pdb_cocrystals_for_uniprot", return_value=([], 0, [])),
        patch("litmus_bio.audit.provenance.httpx.Client", return_value=httpx.Client(transport=httpx.MockTransport(_empty_handler))),
    ):
        res_off = runner.invoke(
            app,
            [
                "triage",
                "--uniprot",
                "P15428",
                "--input",
                str(inp),
                "--output",
                str(out_without),
                "--no-interference",
                "--no-bindingdb",
                "--json",
            ],
        )
    assert res_off.exit_code == 0, res_off.output
    with out_without.open("r", encoding="utf-8", newline="") as fh:
        rows_off = list(csv.DictReader(fh))
    assert "litmus_cns_mpo" not in rows_off[0]
    assert "litmus_bbb_tier" not in rows_off[0]
