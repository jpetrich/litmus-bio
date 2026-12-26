"""Stage 5 tests for `.sdf`/`.sdf.gz`/`.parquet` multi-format I/O and zero-CDN XSS-safe HTML triage reports."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.models import BatchTriageResult, TriageItemResult
from litmus_bio.chem.io import read_sdf_records
from litmus_bio.cli import _read_triage_input_file


def _write_3d_sdf(path: Path, entries: list[tuple[str, str, dict[str, str]]], gz: bool = False) -> None:
    blocks: list[str] = []
    for smi, title, props in entries:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", title)
        for k, v in props.items():
            mol.SetProp(k, v)
        blocks.append(Chem.MolToMolBlock(mol))
        prop_lines = [f">  <{k}>\n{v}\n" for k, v in props.items()]
        blocks.append("\n".join(prop_lines) + "\n$$$$\n")
    content = "".join(blocks).encode("utf-8")
    if gz:
        path.write_bytes(gzip.compress(content))
    else:
        path.write_bytes(content)


def test_sdf_and_sdf_gz_preserve_3d_chirality_sd_tags_and_local_privacy(tmp_path: Path) -> None:
    r_smi = "C[C@H](O)c1ccccc1"
    s_smi = "C[C@@H](O)c1ccccc1"
    entries = [
        (r_smi, "PROJ-SECRET-01", {"minimizedAffinity": "-8.4", "CNNscore": "0.87"}),
        (s_smi, "PROJ-SECRET-02", {"minimizedAffinity": "-6.1", "CNNscore": "0.41"}),
    ]
    sdf = tmp_path / "docked.sdf"
    sdf_gz = tmp_path / "docked.sdf.gz"
    _write_3d_sdf(sdf, entries, gz=False)
    _write_3d_sdf(sdf_gz, entries, gz=True)

    for p in (sdf, sdf_gz):
        raw_rows, headers = read_sdf_records(p)
        assert len(raw_rows) == 2
        assert "minimizedAffinity" in headers and "CNNscore" in headers
        # Distinct 3D enantiomers preserved as distinct canonical isomeric SMILES!
        ik0 = Chem.MolToInchiKey(Chem.MolFromSmiles(raw_rows[0]["smiles"]))
        ik1 = Chem.MolToInchiKey(Chem.MolFromSmiles(raw_rows[1]["smiles"]))
        assert ik0[:14] == ik1[:14] and ik0 != ik1
        assert raw_rows[0]["_Name"] == "PROJ-SECRET-01"
        assert raw_rows[0]["minimizedAffinity"] == "-8.4"

        # Default triage reading keeps _Name strictly local (NEVER supplied_name!)
        triage_rows, _ = _read_triage_input_file(p)
        assert triage_rows[0]["_local_label"] == "PROJ-SECRET-01"
        assert "supplied_name" not in triage_rows[0]
        assert triage_rows[0]["compound"].startswith("smiles:")


def test_html_report_zero_cdn_svg_highlights_and_xss_escaping(tmp_path: Path) -> None:
    xss_payload = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    ibrutinib = "C=CC(=O)N1CCC[C@H](C1)n2nc(-c3ccc(Oc4ccccc4)cc3)c5c(N)ncnc25"
    pirfenidone = "Cc1ccc(=O)n(-c2ccccc2)c1"
    report = BatchTriageResult(
        uniprot_id="P15428",
        target_name="15-PGDH <script>evil()</script>",
        total=2,
        rollup={"total": 2, "untested_in_checked_sources": 1, "confirmed_active": 1, "covalent_warhead_flagged": 1},
        items=[
            TriageItemResult(
                row_index=0,
                input_query=f"smiles:{ibrutinib}",
                supplied_name=xss_payload,
                extra_fields={"smiles": ibrutinib, "boltz_prob": "0.82", "_Name": xss_payload},
                display_name=xss_payload,
                parent_inchikey="XYFPWWZEPKGCCK-LJQANCHMSA-N",
                hygiene_passed=True,
                verdict="GENUINELY_UNTESTED_IN_SEARCHED_SOURCES",
                reactivity_tier="TARGETED_COVALENT_WARHEAD",
                warheads=["acrylamide"],
                alphascreen_risk="ALPHASCREEN_UNVERIFIED_READOUT",
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale=f"No hits for {xss_payload}",
            ),
            TriageItemResult(
                row_index=1,
                input_query=f"smiles:{pirfenidone}",
                supplied_name="pirfenidone",
                extra_fields={"smiles": pirfenidone, "boltz_prob": "0.66"},
                display_name="pirfenidone",
                parent_inchikey="ISWRGOKTTBVCFA-UHFFFAOYSA-N",
                hygiene_passed=True,
                verdict="PRIOR_INCONCLUSIVE_UNRESOLVED",
                reactivity_tier="NON_COVALENT_CLEAN",
                warheads=[],
                coverage_complete=True,
                direct_evidence_complete=True,
                verdict_rationale="Unresolved AID 894 curves.",
            ),
        ],
    )
    out = tmp_path / "triage.html"
    html_text = render_triage_html_report(report, output_path=out)
    assert out.is_file()
    # Embedded RDKit SVGs present!
    assert "<svg" in html_text
    assert "boltz_prob" in html_text
    # Zero external http/https script/link/CSS CDN calls!
    assert not re.search(r"<(?:script|link|img)[^>]+(?:src|href)\s*=\s*['\"]?https?://", html_text, re.IGNORECASE)
    assert "@import" not in html_text
    # Raw unescaped XSS payload MUST NOT appear anywhere in HTML or embedded JS!
    assert '<script>alert("xss")</script>' not in html_text
    assert "<script>evil()</script>" not in html_text
    assert "<img src=x onerror=alert(1)>" not in html_text
    assert "&lt;script&gt;alert(" in html_text
