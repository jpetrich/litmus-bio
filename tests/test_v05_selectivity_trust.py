"""Offline regression tests for selectivity eligibility, salt expansion, potency precision, explicit plugin opt-in, and triage coverage/invariance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

import litmus_bio
from litmus_bio import cli
from litmus_bio.audit import selectivity as sel
from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.models import (
    BatchTriageResult,
    CoverageManifest,
    ProvenanceAuditResult,
    TriageItemResult,
)
from litmus_bio.audit.patents import PatentPriorArtReport
from litmus_bio.cache import LitmusCache
from litmus_bio.chem import catalog, medchem
from litmus_bio.chem.hygiene import evaluate_chemical_hygiene, standardize_single_api_parent
from litmus_bio.chem.identity import ChemicalIdentity

TACRINE_SMILES = "Nc1c2ccccc2nc2c1CCCC2"
TACRINE_INCHIKEY = "YLJREFDVOIBQDA-UHFFFAOYSA-N"
MPD_SMILES = "COC(=O)C(c1ccccc1)C1CCCCN1"


def _make_tacrine_identity() -> ChemicalIdentity:
    return ChemicalIdentity(
        query="tacrine",
        query_type="name",
        display_name="Tacrine",
        raw_smiles=TACRINE_SMILES,
        parent_canonical_smiles=TACRINE_SMILES,
        parent_inchikey=TACRINE_INCHIKEY,
        inchikey_connectivity=TACRINE_INCHIKEY[:14],
        inchikey_stereo_layer=TACRINE_INCHIKEY.split("-")[1],
        chembl_id="CHEMBL95",
        parent_chembl_ids=["CHEMBL95"],
        hygiene=evaluate_chemical_hygiene(TACRINE_SMILES),
    )


def _make_activity_row(
    activity_id: int,
    target_chembl_id: str = "CHEMBL240",
    value: str = "25",
    **overrides: object,
) -> dict[str, object]:
    base: dict[str, object] = {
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
    base.update(overrides)
    return base


def _run_selectivity(
    db_path: Path,
    rows: list[dict[str, object]],
    *,
    omit_target_metadata: bool = False,
    anti_targets: list[str] | None = None,
    target_potency_um: float | None = 0.01,
    intended_uniprot: str = "P15428",
) -> sel.SelectivityProfile:
    uid_map = {
        "CHEMBL240": ("Q12809", "IPR003968"),
        "CHEMBL220": ("P22303", "IPR000997"),
        "CHEMBL1293255": ("P15428", "IPR002347"),
        "CHEMBL4235": ("P51659", "IPR002347"),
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
                item: dict[str, object] = {"target_chembl_id": tid}
                if not omit_target_metadata:
                    uid, ipr = uid_map[tid]
                    item.update(
                        {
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
                records.append(item)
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
            _make_tacrine_identity(),
            client=client,
            cache=LitmusCache(db_path),
            anti_targets=anti_targets,
            target_potency_um=target_potency_um,
        )


def test_selectivity_excludes_ineligible_animal_tissue_and_expands_salt_records(
    tmp_path: Path,
) -> None:
    _, _, ik, _ = standardize_single_api_parent(MPD_SMILES)
    ident = ChemicalIdentity(
        query=f"smiles:{MPD_SMILES}",
        query_type="smiles",
        display_name="Methylphenidate",
        raw_smiles=MPD_SMILES,
        parent_canonical_smiles=MPD_SMILES,
        parent_inchikey=ik,
        inchikey_connectivity=ik[:14],
        inchikey_stereo_layer=ik.split("-")[1],
        chembl_id="CHEMBL796",
        parent_chembl_ids=["CHEMBL796"],
        hygiene=evaluate_chemical_hygiene(MPD_SMILES),
    )
    mol_rows = [
        {
            "activity_id": 1146651,
            "molecule_chembl_id": "CHEMBL796",
            "canonical_smiles": MPD_SMILES,
            "target_chembl_id": "CHEMBL238",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_relation": "=",
            "standard_value": "17.0",
            "assay_type": "B",
            "target_organism": "Homo sapiens",
            "assay_description": (
                "Inhibition of [3H]WIN-35428 Binding to the Dopamine Transporter in "
                "Rhesus (Macaca mulatta) or Cynomolgus Monkey (Macaca fascicularis) Caudate-Putamen"
            ),
        },
        {
            "activity_id": 1801934,
            "molecule_chembl_id": "CHEMBL796",
            "canonical_smiles": MPD_SMILES,
            "target_chembl_id": "CHEMBL222",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_relation": "=",
            "standard_value": "61.0",
            "assay_type": "B",
            "target_organism": "Homo sapiens",
            "assay_description": "Inhibition of [3H]NE uptake into human NET expressing HEK293 cells",
        },
    ]
    parent_rows = [
        *mol_rows,
        {
            "activity_id": 1503259,
            "molecule_chembl_id": "CHEMBL1722",
            "canonical_smiles": f"Cl.{MPD_SMILES}",
            "target_chembl_id": "CHEMBL222",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_relation": "=",
            "standard_value": "51.0",
            "assay_type": "F",
            "target_organism": "Homo sapiens",
            "assay_description": (
                "Inhibition of [3H]norepinephrine uptake in HEK293 cells expressing "
                "human norepinephrine transporter"
            ),
        },
        {
            "activity_id": 1503257,
            "molecule_chembl_id": "CHEMBL1722",
            "canonical_smiles": f"Cl.{MPD_SMILES}",
            "target_chembl_id": "CHEMBL238",
            "standard_type": "IC50",
            "standard_units": "nM",
            "standard_relation": "=",
            "standard_value": "19.9",
            "assay_type": "F",
            "target_organism": "Homo sapiens",
            "assay_description": (
                "Inhibition of [3H]dopamine uptake in HEK293 cells expressing "
                "human dopamine transporter"
            ),
        },
    ]

    def _serve(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/activity.json"):
            if req.url.params.get("parent_molecule_chembl_id") == "CHEMBL796":
                rows = parent_rows
            elif req.url.params.get("molecule_chembl_id") == "CHEMBL796":
                rows = mol_rows
            else:
                raise AssertionError(f"Unexpected activity query: {req.url}")
            return httpx.Response(
                200,
                json={"activities": rows, "page_meta": {"total_count": len(rows), "next": None}},
            )
        if req.url.path.endswith("/target.json"):
            targets = [
                {
                    "target_chembl_id": tid,
                    "pref_name": name,
                    "organism": "Homo sapiens",
                    "target_type": "SINGLE PROTEIN",
                    "target_components": [
                        {
                            "accession": uid,
                            "target_component_xrefs": [
                                {"xref_src_db": "Pfam", "xref_id": "PF00209"}
                            ],
                        }
                    ],
                }
                for tid, uid, name in (
                    ("CHEMBL238", "Q01959", "DAT"),
                    ("CHEMBL222", "P23975", "NET"),
                )
            ]
            return httpx.Response(
                200,
                json={"targets": targets, "page_meta": {"total_count": 2, "next": None}},
            )
        if req.url.path.endswith("/P15428.json"):
            return httpx.Response(
                200,
                json={
                    "primaryAccession": "P15428",
                    "uniProtKBCrossReferences": [{"database": "Pfam", "id": "PF00106"}],
                },
            )
        raise AssertionError(f"Unexpected request: {req.url}")

    cache = LitmusCache(tmp_path / "mpd_cache.db")
    with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
        prof = sel.profile_target_selectivity("P15428", ident, cache=cache, client=client)

    assert prof.coverage.complete is True
    hits_by_uid = {h.uniprot_id: h for h in prof.other_active_targets}
    assert hits_by_uid["Q01959"].best_potency_um == pytest.approx(0.0199)
    assert hits_by_uid["Q01959"].activity_url is not None
    assert hits_by_uid["Q01959"].activity_url.endswith("/activity/1503257.json")
    assert hits_by_uid["P23975"].best_potency_um == pytest.approx(0.051)
    assert hits_by_uid["P23975"].activity_url is not None
    assert hits_by_uid["P23975"].activity_url.endswith("/activity/1503259.json")
    assert hits_by_uid["P23975"].potency_relation == "="
    assert hits_by_uid["P23975"].assay_modality == "cellular_phenotypic"
    assert cache.get_json("chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL796:500:10") is not None
    assert (
        cache.get_json("chembl_selectivity_acts_v3", "parent_molecule_chembl_id:CHEMBL796:500:10")
        is not None
    )


@pytest.mark.parametrize(
    "changes",
    [
        {
            "assay_organism": "Plasmodium falciparum",
            "assay_description": "Inhibition of Plasmodium falciparum growth",
        },
        {
            "assay_type": "F",
            "assay_description": "Cell viability counter-screen for cytotoxicity in HEK293 cells",
        },
    ],
)
def test_selectivity_filters_ineligible_organism_and_viability_rows(
    tmp_path: Path,
    changes: dict[str, object],
) -> None:
    prof = _run_selectivity(tmp_path / "db", [_make_activity_row(1, **changes)])
    assert prof.distinct_human_targets_tested == 0
    assert prof.distinct_human_targets_active == 0
    assert prof.safety_panel_hits == []


def test_selectivity_full_precision_censored_and_incompatible_endpoints(tmp_path: Path) -> None:
    # Sub-nanomolar precision retained (10 pM / 10 nM = 0.001x)
    prof_pm = _run_selectivity(
        tmp_path / "pm",
        [
            _make_activity_row(1, "CHEMBL240", "0.01"),
            _make_activity_row(2, "CHEMBL220", "1000"),
        ],
    )
    assert prof_pm.min_selectivity_fold == pytest.approx(0.001)
    assert prof_pm.safety_panel_hits[0].best_potency_um == pytest.approx(0.00001)
    assert prof_pm.safety_panel_hits[0].potency_relation == "="
    assert prof_pm.safety_panel_hits[0].activity_url is not None
    assert prof_pm.safety_panel_hits[0].activity_url.endswith("/activity/1.json")

    # Censored bound (<) declines point estimate min_selectivity_fold
    prof_censored = _run_selectivity(
        tmp_path / "censored",
        [_make_activity_row(1, standard_relation="<")],
    )
    assert prof_censored.min_selectivity_fold is None
    assert prof_censored.safety_panel_hits[0].potency_relation == "<"

    # Exact value tied numerically with censored '<' value prefers censored bound
    prof_tie = _run_selectivity(
        tmp_path / "tie",
        [
            _make_activity_row(1, "CHEMBL240", "25", standard_relation="="),
            _make_activity_row(2, "CHEMBL240", "25", standard_relation="<"),
        ],
    )
    assert prof_tie.min_selectivity_fold is None
    assert prof_tie.safety_panel_hits[0].potency_relation == "<"

    # An active upper bound ('< 250 nM') overlaps (0, 250 nM), so exact min_selectivity_fold is uncertified
    prof_exact_wins = _run_selectivity(
        tmp_path / "exact_wins",
        [
            _make_activity_row(1, "CHEMBL240", "25", standard_relation="="),
            _make_activity_row(2, "CHEMBL240", "250", standard_relation="<"),
        ],
    )
    assert prof_exact_wins.min_selectivity_fold is None
    assert prof_exact_wins.safety_panel_hits[0].best_potency_um == pytest.approx(0.025)
    assert prof_exact_wins.safety_panel_hits[0].potency_relation == "="

    # Incompatible endpoints between intended target (IC50) and off-target (EC50) decline fold ratio
    prof_incompat = _run_selectivity(
        tmp_path / "incompat",
        [
            _make_activity_row(1, "CHEMBL1293255", "10", standard_type="IC50"),
            _make_activity_row(2, "CHEMBL240", "100", standard_type="EC50"),
        ],
        target_potency_um=None,
    )
    assert prof_incompat.min_selectivity_fold is None


def test_selectivity_missing_target_metadata_not_cached_and_anti_targets_separate(
    tmp_path: Path,
) -> None:
    same_db = tmp_path / "same.db"
    broken = _run_selectivity(same_db, [_make_activity_row(1)], omit_target_metadata=True)
    restored = _run_selectivity(same_db, [_make_activity_row(1)], omit_target_metadata=False)
    control = _run_selectivity(tmp_path / "fresh.db", [_make_activity_row(1)])

    assert broken.coverage.complete is False
    assert any(f.error == "malformed_chembl_target_record" for f in broken.coverage.failed_queries)
    assert restored.distinct_human_targets_active == 1
    assert control.distinct_human_targets_active == 1

    # User-designated non-homologous anti-target is separated from paralog_hits
    prof_anti = _run_selectivity(
        tmp_path / "anti.db",
        [_make_activity_row(1, "CHEMBL240"), _make_activity_row(2, "CHEMBL4235", "100")],
        anti_targets=["Q12809"],
    )
    assert [h.uniprot_id for h in prof_anti.anti_target_hits] == ["Q12809"]
    assert prof_anti.anti_target_hits[0].is_user_anti_target is True
    assert prof_anti.anti_target_hits[0].is_paralog is False
    assert [h.uniprot_id for h in prof_anti.paralog_hits] == ["P51659"]
    assert prof_anti.paralog_hits[0].is_paralog is True
    assert prof_anti.paralog_hits[0].is_user_anti_target is False


def test_catalog_missing_source_name_fails_closed_without_caching(tmp_path: Path) -> None:
    def _call(db_path: Path, extra: dict[str, object]) -> catalog.BuyabilityReport:
        def _serve(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"InformationList": {"Information": [{"CID": 1935, **extra}]}},
            )

        with httpx.Client(transport=httpx.MockTransport(_serve)) as client:
            return catalog.evaluate_buyability(
                f"smiles:{TACRINE_SMILES}",
                client=client,
                cache=LitmusCache(db_path),
            )

    same_db = tmp_path / "cat.db"
    missing_key = _call(same_db, {})
    null_val = _call(same_db, {"SourceName": None})
    restored = _call(same_db, {"SourceName": ["Sigma-Aldrich"]})
    control = _call(tmp_path / "fresh.db", {"SourceName": ["Sigma-Aldrich"]})

    assert missing_key.classification == "UNKNOWN_AVAILABILITY"
    assert missing_key.coverage.complete is False
    assert any(f.error == "missing_pubchem_source_name" for f in missing_key.coverage.failed_queries)
    assert null_val.coverage.complete is False
    assert any(f.error == "missing_pubchem_source_name" for f in null_val.coverage.failed_queries)
    assert restored.classification == control.classification == "IN_STOCK_COMMERCIAL"
    assert "listing leads" in restored.caveat.lower()


def test_unselected_plugins_are_never_invoked(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[str] = []

    class _ObserverAdmet:
        name = "obs_admet"

        def is_available(self) -> bool:
            return True

        def predict(self, smiles: str) -> list[medchem.ADMETPrediction]:
            received.append(smiles)
            return []

    monkeypatch.delenv(medchem.ADMET_ENV_VAR, raising=False)
    monkeypatch.delenv(catalog.CATALOG_ENV_VAR, raising=False)
    with patch.object(medchem, "discover_admet_providers", return_value=[_ObserverAdmet()]):
        res = CliRunner().invoke(cli.app, ["medchem", "--compound", TACRINE_SMILES, "--json"])
    assert res.exit_code == 0, res.output
    assert received == []

    cat_calls: list[str] = []

    class _ObserverCatalog:
        name = "obs_cat"

        def is_available(self) -> bool:
            return True

        def lookup_inchikey(self, inchikey: str) -> catalog.CatalogLookupResult:
            cat_calls.append(inchikey)
            return catalog.CatalogLookupResult()

    with (
        patch.object(catalog, "discover_catalog_providers", return_value=[_ObserverCatalog()]),
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(404, json={"Fault": {"Code": "PUGREST.NotFound"}})
            )
        ) as client,
    ):
        catalog.evaluate_buyability(f"smiles:{TACRINE_SMILES}", client=client)
    assert cat_calls == []


def test_triage_json_invariance_nullable_patent_count_and_html_badges(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src"
    assert Path(litmus_bio.__file__).resolve().is_relative_to(repo_src)

    hits_csv = tmp_path / "hits.csv"
    hits_csv.write_text(f"smiles\n{TACRINE_SMILES}\n", encoding="utf-8")

    def _make_batch() -> BatchTriageResult:
        audit_res = ProvenanceAuditResult(
            uniprot_id="P15428",
            identity=_make_tacrine_identity(),
            verdict="CONFIRMED_ACTIVE",
            verdict_rationale="Direct assay confirmed.",
            coverage=CoverageManifest(complete=True, direct_evidence_complete=True),
        )
        item = TriageItemResult(
            row_index=0,
            input_query=f"smiles:{TACRINE_SMILES}",
            extra_fields={"smiles": TACRINE_SMILES},
            coverage_complete=True,
            direct_evidence_complete=True,
            verdict="CONFIRMED_ACTIVE",
            hygiene_passed=True,
            audit=audit_res,
            parent_inchikey=TACRINE_INCHIKEY,
        )
        return BatchTriageResult(
            uniprot_id="P15428",
            total=1,
            items=[item],
            rollup={"total": 1, "confirmed_active": 1, "incomplete_coverage": 0},
        )

    incomplete_patent = PatentPriorArtReport(
        status="INCOMPLETE_COVERAGE",
        coverage=CoverageManifest(complete=False, direct_evidence_complete=False),
    )
    out_csv = tmp_path / "out.csv"
    out_html = tmp_path / "report.html"
    payloads: list[dict[str, object]] = []
    with (
        patch.object(cli, "triage_compound_batch", side_effect=lambda *a, **k: _make_batch()),
        patch(
            "litmus_bio.audit.patents.check_patent_prior_art",
            return_value=incomplete_patent,
        ),
    ):
        for with_html in (False, True):
            args = [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(hits_csv),
                "--json",
                "--medchem",
                "--check-patents",
                "-o",
                str(out_csv),
            ]
            if with_html:
                args.extend(["--html", str(out_html)])
            res = CliRunner().invoke(cli.app, args)
            assert res.exit_code == 0, res.output
            payloads.append(json.loads(res.stdout))

    # --json output is strictly identical whether --html is passed or omitted
    assert payloads[0] == payloads[1]
    item_json = payloads[0]["items"][0]
    assert item_json["audit"] is None
    assert item_json["direct_evidence_complete"] is True
    assert item_json["coverage_complete"] is False
    assert item_json["patent_status"] == "INCOMPLETE_COVERAGE"
    assert item_json["patent_hits_count"] is None
    assert payloads[0]["rollup"]["incomplete_coverage"] == 1

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["litmus_patent_hits_count"] == ""
    assert rows[0]["litmus_coverage_complete"] == "False"

    html_text = out_html.read_text(encoding="utf-8")
    assert "INCOMPLETE_COVERAGE" in html_text
    assert str(item_json["sa_score"]) in html_text
    assert "Complete: NO" in html_text
    assert "Complete: yes" not in html_text

    # Patent exception also yields patent_hits_count=None and coverage_complete=False
    with (
        patch.object(cli, "triage_compound_batch", side_effect=lambda *a, **k: _make_batch()),
        patch(
            "litmus_bio.audit.patents.check_patent_prior_art",
            side_effect=ValueError("upstream failure"),
        ),
    ):
        err_res = CliRunner().invoke(
            cli.app,
            ["triage", "-u", "P15428", "-i", str(hits_csv), "--json", "--check-patents"],
        )
    assert err_res.exit_code == 0, err_res.output
    err_payload = json.loads(err_res.stdout)
    assert err_payload["items"][0]["direct_evidence_complete"] is True
    assert err_payload["items"][0]["coverage_complete"] is False
    assert err_payload["items"][0]["patent_hits_count"] is None
    assert err_payload["rollup"]["incomplete_coverage"] == 1

    # Card displays buyability_class and off_target_actives cleanly
    enriched_batch = BatchTriageResult(
        uniprot_id="P15428",
        total=1,
        rollup={"total": 1, "incomplete_coverage": 0},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{TACRINE_SMILES}",
                verdict="CONFIRMED_ACTIVE",
                sa_score=2.345,
                buyability_class="IN_STOCK_COMMERCIAL",
                patent_status="PRIOR_PATENT_EXEMPLIFIED",
                patent_hits_count=2,
                off_target_actives=3,
                coverage_complete=True,
                direct_evidence_complete=True,
            )
        ],
    )
    enriched_html = render_triage_html_report(enriched_batch)
    assert "SA: 2.345" in enriched_html
    assert "Buyability: IN_STOCK_COMMERCIAL" in enriched_html
    assert "Patents: PRIOR_PATENT_EXEMPLIFIED (2)" in enriched_html
    assert "Off-targets: 3" in enriched_html


def test_triage_rollup_does_not_double_count_hygiene_failed_items(tmp_path: Path) -> None:
    hits_csv = tmp_path / "hits.csv"
    hits_csv.write_text(f"smiles\n\n{TACRINE_SMILES}\n", encoding="utf-8")

    def _make_mixed_batch() -> BatchTriageResult:
        return BatchTriageResult(
            uniprot_id="P15428",
            total=2,
            rollup={"total": 2, "hygiene_failed": 1, "confirmed_active": 1, "incomplete_coverage": 0},
            items=[
                TriageItemResult(
                    row_index=0,
                    input_query="",
                    verdict="HYGIENE_FAILED",
                    hygiene_passed=False,
                    coverage_complete=False,
                    direct_evidence_complete=False,
                ),
                TriageItemResult(
                    row_index=1,
                    input_query=f"smiles:{TACRINE_SMILES}",
                    verdict="CONFIRMED_ACTIVE",
                    hygiene_passed=True,
                    coverage_complete=True,
                    direct_evidence_complete=True,
                    parent_inchikey=TACRINE_INCHIKEY,
                ),
            ],
        )

    with patch.object(cli, "triage_compound_batch", side_effect=lambda *a, **k: _make_mixed_batch()):
        ok_res = CliRunner().invoke(
            cli.app,
            ["triage", "-u", "P15428", "-i", str(hits_csv), "--json", "--medchem"],
        )
    assert ok_res.exit_code == 0, ok_res.output
    ok_payload = json.loads(ok_res.stdout)
    assert ok_payload["rollup"]["hygiene_failed"] == 1
    assert ok_payload["rollup"]["incomplete_coverage"] == 0

    with (
        patch.object(cli, "triage_compound_batch", side_effect=lambda *a, **k: _make_mixed_batch()),
        patch(
            "litmus_bio.audit.patents.check_patent_prior_art",
            side_effect=ValueError("upstream failure"),
        ),
    ):
        fail_res = CliRunner().invoke(
            cli.app,
            [
                "triage",
                "-u",
                "P15428",
                "-i",
                str(hits_csv),
                "--json",
                "--medchem",
                "--check-patents",
            ],
        )
    assert fail_res.exit_code == 0, fail_res.output
    fail_payload = json.loads(fail_res.stdout)
    assert fail_payload["rollup"]["hygiene_failed"] == 1
    assert fail_payload["rollup"]["incomplete_coverage"] == 1
    assert fail_payload["items"][1]["coverage_complete"] is False
    assert fail_payload["items"][1]["direct_evidence_complete"] is True


def test_catalog_empty_information_list_fails_closed_without_caching(tmp_path: Path) -> None:
    db_path = tmp_path / "empty_info.db"

    def _serve_empty(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"InformationList": {"Information": []}})

    with httpx.Client(transport=httpx.MockTransport(_serve_empty)) as client:
        rep = catalog.evaluate_buyability(
            f"smiles:{TACRINE_SMILES}",
            client=client,
            cache=LitmusCache(db_path),
        )
    assert rep.classification == "UNKNOWN_AVAILABILITY"
    assert rep.coverage.complete is False
    assert any(
        f.error == "empty_pubchem_xrefs_information_list" for f in rep.coverage.failed_queries
    )
    assert LitmusCache(db_path).get_json("pubchem_vendor_xrefs_v2", TACRINE_INCHIKEY) is None


def test_selectivity_separates_variants_and_records_intended_provenance(tmp_path: Path) -> None:
    wt_row = _make_activity_row(
        10,
        "CHEMBL1293255",
        "3.38",
        assay_description="Inhibition of wild type enzyme by HTRF assay",
        assay_variant_accession=None,
        assay_variant_mutation=None,
    )
    del19_row = _make_activity_row(
        11,
        "CHEMBL1293255",
        "0.51",
        assay_description="Inhibition of target Del19/T790M mutant by HTRF assay",
        assay_variant_accession=None,
        assay_variant_mutation="UNDEFINED MUTATION",
    )
    double_mut_row = _make_activity_row(
        12,
        "CHEMBL1293255",
        "0.16",
        assay_description="Inhibition of target L858R/T790M by HTRF assay",
        assay_variant_accession="P15428",
        assay_variant_mutation="L858R,T790M",
    )
    unspec_mut_row = _make_activity_row(
        13,
        "CHEMBL1293255",
        "0.25",
        assay_description="Inhibition of target mutant protein by HTRF assay",
        assay_variant_accession=None,
        assay_variant_mutation=None,
    )
    off_wt_row = _make_activity_row(
        20,
        "CHEMBL220",
        "10",
        assay_description="Human receptor inhibition, synthetic comparator",
    )

    # Off-target view: WT and mutant constructs stay separate while target counts stay per UniProt ID
    off_rows = [
        {**r, "target_chembl_id": "CHEMBL220", "assay_variant_accession": "P22303" if r.get("assay_variant_accession") else None}
        for r in (wt_row, del19_row, double_mut_row, unspec_mut_row)
    ]
    off_prof = _run_selectivity(
        tmp_path / "off_variants",
        off_rows,
        intended_uniprot="P15428",
        target_potency_um=None,
    )
    assert off_prof.coverage.complete is True
    assert off_prof.distinct_human_targets_tested == 1
    assert off_prof.distinct_human_targets_active == 1
    assert len(off_prof.other_active_targets) == 4
    by_construct = {h.construct_label: h for h in off_prof.other_active_targets}
    assert by_construct["wild_type"].best_potency_um == pytest.approx(0.00338)
    assert by_construct["wild_type"].variant_mutation is None
    assert by_construct["mutant:Del19,T790M"].best_potency_um == pytest.approx(0.00051)
    assert by_construct["mutant:Del19,T790M"].variant_mutation == "Del19,T790M"
    assert by_construct["mutant:L858R,T790M"].best_potency_um == pytest.approx(0.00016)
    assert by_construct["mutant:L858R,T790M"].variant_mutation == "L858R,T790M"
    assert by_construct["mutant:unspecified"].best_potency_um == pytest.approx(0.00025)
    assert off_prof.other_active_targets[0].construct_label == "mutant:L858R,T790M"

    # Intended-target view: mutant measurements never enter the unqualified WT denominator
    base = _run_selectivity(tmp_path / "wt_only", [wt_row, off_wt_row], target_potency_um=None)
    extended = _run_selectivity(
        tmp_path / "wt_plus_mut",
        [wt_row, del19_row, double_mut_row, unspec_mut_row, off_wt_row],
        target_potency_um=None,
    )
    assert base.min_selectivity_fold == pytest.approx(10 / 3.38)
    assert extended.min_selectivity_fold == pytest.approx(base.min_selectivity_fold)
    assert extended.intended_potency_um == pytest.approx(0.00338)
    assert extended.intended_endpoint_type == "IC50"
    assert extended.intended_assay_modality == "direct_biochemical_inhibition"
    assert extended.intended_construct == "wild_type"
    assert extended.intended_activity_url is not None
    assert extended.intended_activity_url.endswith("/activity/10.json")

    # Mutant-only intended measurements abstain from unqualified ratio
    mut_only = _run_selectivity(
        tmp_path / "mut_only",
        [double_mut_row, off_wt_row],
        target_potency_um=None,
    )
    assert mut_only.intended_potency_um is None
    assert mut_only.intended_construct is None
    assert mut_only.min_selectivity_fold is None

    # Mutant-only off-target does not enter unqualified WT-vs-WT ratio
    off_mut_only = _run_selectivity(
        tmp_path / "off_mut_only",
        [
            _make_activity_row(30, "CHEMBL1293255", "10"),
            _make_activity_row(
                31,
                "CHEMBL220",
                "5",
                assay_variant_mutation="T790M",
                assay_description="Inhibition of target T790M",
            ),
        ],
        target_potency_um=None,
    )
    assert off_mut_only.min_selectivity_fold is None

    # Cell line tokens and negated mutation phrases are not misclassified as mutants, while plural 'mutants' is
    cell_prof = _run_selectivity(
        tmp_path / "cell_lines",
        [
            _make_activity_row(
                40,
                "CHEMBL220",
                "25",
                assay_description="Inhibition of enzyme in T47D, C33A, T98G, M059K, A101D, and L5178Y cells (no mutation, mutation-free)",
            ),
            _make_activity_row(
                41,
                "CHEMBL240",
                "30",
                assay_description="Inhibition of target mutants in biochemical assay",
            ),
        ],
        target_potency_um=0.01,
    )
    assert cell_prof.other_active_targets[0].construct_label == "wild_type"
    assert cell_prof.safety_panel_hits[0].construct_label == "mutant:unspecified"


@pytest.mark.parametrize("bound_tid", ["CHEMBL1293255", "CHEMBL240", "CHEMBL220"])
@pytest.mark.parametrize("rel", ["<", "<="])
def test_selectivity_rejects_overlapping_upper_bounds_on_any_target(
    tmp_path: Path,
    bound_tid: str,
    rel: str,
) -> None:
    prof = _run_selectivity(
        tmp_path / f"bound_{bound_tid}_{len(rel)}",
        [
            _make_activity_row(1, "CHEMBL1293255", "10"),
            _make_activity_row(2, "CHEMBL240", "25"),
            _make_activity_row(3, bound_tid, "250", standard_relation=rel),
        ],
        target_potency_um=None,
    )
    assert prof.min_selectivity_fold is None


def test_selectivity_tie_order_invariance_and_modality_endpoint_separation(tmp_path: Path) -> None:
    base = _make_activity_row(1, "CHEMBL1293255", "10")
    ic50_off = _make_activity_row(2, "CHEMBL240", "25", standard_type="IC50")
    ec50_off = _make_activity_row(3, "CHEMBL240", "25", standard_type="EC50")
    fwd = _run_selectivity(tmp_path / "fwd", [base, ic50_off, ec50_off], target_potency_um=None)
    rev = _run_selectivity(tmp_path / "rev", [base, ec50_off, ic50_off], target_potency_um=None)
    assert fwd.min_selectivity_fold is None
    assert rev.min_selectivity_fold is None
    assert fwd.safety_panel_hits == rev.safety_panel_hits

    # Compatible IC50/Ki tie at identical potency and modality stays computable regardless of order
    ki_off = _make_activity_row(4, "CHEMBL240", "25", standard_type="Ki")
    fwd_ok = _run_selectivity(tmp_path / "fwd_ok", [base, ic50_off, ki_off], target_potency_um=None)
    rev_ok = _run_selectivity(tmp_path / "rev_ok", [base, ki_off, ic50_off], target_potency_um=None)
    assert fwd_ok.min_selectivity_fold == pytest.approx(2.5)
    assert rev_ok.min_selectivity_fold == pytest.approx(2.5)

    # Binding (Kd / direct_biophysical_binding) vs functional IC50 refuses unqualified ratio
    bind_vs_func = _run_selectivity(
        tmp_path / "bind_func",
        [
            _make_activity_row(
                10,
                "CHEMBL1293255",
                "10",
                standard_type="IC50",
                assay_type="F",
                assay_description="Inhibition of human enzyme activity",
            ),
            _make_activity_row(
                11,
                "CHEMBL240",
                "25",
                standard_type="Kd",
                assay_type="B",
                assay_description="Direct binding affinity by ITC",
            ),
        ],
        target_potency_um=None,
    )
    assert bind_vs_func.min_selectivity_fold is None

    # Same endpoint IC50 across incompatible modalities (binding vs biochemical) also abstains
    mod_mismatch = _run_selectivity(
        tmp_path / "mod_mismatch",
        [
            _make_activity_row(
                20,
                "CHEMBL1293255",
                "10",
                standard_type="IC50",
                assay_type="B",
                assay_description="Inhibition of human enzyme activity by HTRF",
            ),
            _make_activity_row(
                21,
                "CHEMBL240",
                "25",
                standard_type="IC50",
                assay_type="B",
                assay_description="Direct binding affinity by SPR",
            ),
        ],
        target_potency_um=None,
    )
    assert mod_mismatch.min_selectivity_fold is None

    # Matching Kd/Kd biophysical binding ratio computes cleanly
    kd_match = _run_selectivity(
        tmp_path / "kd_match",
        [
            _make_activity_row(
                30,
                "CHEMBL1293255",
                "10",
                standard_type="Kd",
                assay_type="B",
                assay_description="Direct binding affinity by SPR",
            ),
            _make_activity_row(
                31,
                "CHEMBL240",
                "25",
                standard_type="Kd",
                assay_type="B",
                assay_description="Direct binding affinity by ITC",
            ),
        ],
        target_potency_um=None,
    )
    assert kd_match.min_selectivity_fold == pytest.approx(2.5)


def test_selectivity_unlinked_activity_zero_cap_and_impossible_count(tmp_path: Path) -> None:
    def _serve_custom(
        rows: list[dict[str, object]],
        *,
        total: int | None = None,
    ) -> httpx.MockTransport:
        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/P15428.json"):
                return httpx.Response(
                    200,
                    json={
                        "primaryAccession": "P15428",
                        "uniProtKBCrossReferences": [{"database": "InterPro", "id": "IPR002347"}],
                    },
                )
            if req.url.path.endswith("/activity.json"):
                return httpx.Response(
                    200,
                    json={
                        "activities": rows,
                        "page_meta": {
                            "total_count": len(rows) if total is None else total,
                            "next": None,
                        },
                    },
                )
            if req.url.path.endswith("/target.json"):
                tmap = {"CHEMBL1293255": "P15428", "CHEMBL240": "Q12809"}
                targets = [
                    {
                        "target_chembl_id": tid,
                        "organism": "Homo sapiens",
                        "target_type": "SINGLE PROTEIN",
                        "target_components": [
                            {
                                "accession": tmap[tid],
                                "target_component_xrefs": [
                                    {"xref_src_db": "InterPro", "xref_id": "IPR003968"}
                                ],
                            }
                        ],
                    }
                    for tid in req.url.params["target_chembl_id__in"].split(",")
                ]
                return httpx.Response(
                    200,
                    json={"targets": targets, "page_meta": {"total_count": len(targets), "next": None}},
                )
            raise AssertionError(f"Unexpected URL: {req.url}")

        return httpx.MockTransport(_handler)

    # 1. Missing canonical_smiles with unverified molecule & parent IDs -> excluded, incomplete, uncached
    unlinked_db = tmp_path / "unlinked.db"
    unlinked_rows = [
        _make_activity_row(1, "CHEMBL1293255", "10"),
        _make_activity_row(
            2,
            "CHEMBL240",
            "25",
            canonical_smiles=None,
            molecule_chembl_id="CHEMBL99999",
            parent_molecule_chembl_id="CHEMBL99999",
        ),
    ]
    with httpx.Client(transport=_serve_custom(unlinked_rows)) as client:
        unlinked_prof = sel.profile_target_selectivity(
            "P15428",
            _make_tacrine_identity(),
            client=client,
            cache=LitmusCache(unlinked_db),
        )
    assert unlinked_prof.coverage.complete is False
    assert unlinked_prof.distinct_human_targets_active == 0
    assert any(
        f.error == "unlinked_activity_chemical_identity"
        for f in unlinked_prof.coverage.failed_queries
    )
    assert (
        LitmusCache(unlinked_db).get_json(
            "chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10"
        )
        is None
    )

    # 1b. Missing canonical_smiles with foreign molecule_chembl_id even if parent matches -> rejected, uncached
    foreign_child_db = tmp_path / "foreign_child.db"
    foreign_child_rows = [
        _make_activity_row(1, "CHEMBL1293255", "10"),
        _make_activity_row(
            2,
            "CHEMBL240",
            "25",
            canonical_smiles=None,
            molecule_chembl_id="CHEMBL99999",
            parent_molecule_chembl_id="CHEMBL95",
        ),
    ]
    with httpx.Client(transport=_serve_custom(foreign_child_rows)) as client:
        foreign_child_prof = sel.profile_target_selectivity(
            "P15428",
            _make_tacrine_identity(),
            client=client,
            cache=LitmusCache(foreign_child_db),
        )
    assert foreign_child_prof.coverage.complete is False
    assert foreign_child_prof.distinct_human_targets_active == 0
    assert any(
        f.error == "missing_activity_canonical_smiles"
        for f in foreign_child_prof.coverage.failed_queries
    )
    assert (
        LitmusCache(foreign_child_db).get_json(
            "chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10"
        )
        is None
    )

    # 2. Zero / negative / boolean pagination limits raise ValueError
    for bad_kw in ({"max_pages": 0}, {"max_pages": -1}, {"page_size": 0}, {"max_pages": False}):
        with pytest.raises(ValueError):
            sel.profile_target_selectivity(
                "P15428",
                _make_tacrine_identity(),
                cache=LitmusCache(tmp_path / "cap.db"),
                **bad_kw,  # type: ignore[arg-type]
            )

    # 3. Impossible total_count < len(activities) is incomplete and never cached
    count_db = tmp_path / "count.db"
    with httpx.Client(
        transport=_serve_custom(
            [_make_activity_row(1, "CHEMBL1293255", "10"), _make_activity_row(2, "CHEMBL240", "25")],
            total=0,
        )
    ) as client:
        bad_count = sel.profile_target_selectivity(
            "P15428",
            _make_tacrine_identity(),
            client=client,
            cache=LitmusCache(count_db),
        )
    assert bad_count.coverage.complete is False
    assert any(
        f.error == "inconsistent_chembl_total_count"
        for f in bad_count.coverage.failed_queries
    )
    assert (
        LitmusCache(count_db).get_json(
            "chembl_selectivity_acts_v3", "molecule_chembl_id:CHEMBL95:500:10"
        )
        is None
    )
    with httpx.Client(
        transport=_serve_custom(
            [_make_activity_row(1, "CHEMBL1293255", "10"), _make_activity_row(2, "CHEMBL240", "3")]
        )
    ) as client:
        retry = sel.profile_target_selectivity(
            "P15428",
            _make_tacrine_identity(),
            client=client,
            cache=LitmusCache(count_db),
        )
    assert retry.coverage.complete is True
    assert retry.min_selectivity_fold == pytest.approx(0.3)


