"""Stage 5 tests for `.sdf`/`.sdf.gz`/`.parquet` multi-format I/O and zero-CDN XSS-safe HTML triage reports."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.models import BatchTriageResult, TriageItemResult
from litmus_bio.chem.hygiene import classify_mixture_fragments
from litmus_bio.chem.identity import classify_relationship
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


def test_v3000_sdf_preserves_enhanced_stereo_and_or_groups(tmp_path: Path) -> None:
    """V3000 MDLV30/STERAC (AND) and MDLV30/STEREL (OR) groups MUST survive SDF I/O as CXSMILES.

    Prevents a racemic/relative V3000 `.sdf` entry from collapsing into a false `EXACT_STEREO` single enantiomer.
    """
    pure_r = "C[C@H](O)c1ccccc1"
    pure_r_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(pure_r))

    cases = [
        ("STERAC_AND_2D", "C[C@H](O)c1ccccc1 |&1:1|", False, "MDLV30/STERAC", "&1:", "STEREO_AND"),
        ("STERAC_AND_3D", "C[C@H](O)c1ccccc1 |&1:1|", True, "MDLV30/STERAC", "&1:", "STEREO_AND"),
        ("STEREL_OR_2D", "C[C@H](O)c1ccccc1 |o1:1|", False, "MDLV30/STEREL", "o1:", "STEREO_OR"),
        ("STEREL_OR_3D", "C[C@H](O)c1ccccc1 |o1:1|", True, "MDLV30/STEREL", "o1:", "STEREO_OR"),
    ]
    blocks: list[str] = []
    for title, cxsmi, is_3d, expected_v3k_tag, _, _ in cases:
        mol = Chem.MolFromSmiles(cxsmi)
        assert mol is not None
        if is_3d:
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", title)
        mb = Chem.MolToV3KMolBlock(mol)
        assert expected_v3k_tag in mb, f"Expected {expected_v3k_tag} in V3000 block for {title}"
        blocks.append(mb + "\n$$$$\n")

    raw_bytes = "".join(blocks).encode("utf-8")
    sdf = tmp_path / "v3000_enhanced_stereo.sdf"
    sdf_gz = tmp_path / "v3000_enhanced_stereo.sdf.gz"
    sdf.write_bytes(raw_bytes)
    sdf_gz.write_bytes(gzip.compress(raw_bytes))

    for p in (sdf, sdf_gz):
        rows, _ = read_sdf_records(p)
        assert len(rows) == len(cases)
        for row, (title, _, _, _, expected_cx_token, expected_group) in zip(rows, cases, strict=True):
            assert row["_Name"] == title
            smi_out = row["smiles"]
            assert expected_cx_token in smi_out, f"Lost enhanced stereo token {expected_cx_token} in {smi_out!r}"
            # Must NOT dump 2D/3D atomic coordinates into CXSMILES!
            assert "(" not in smi_out.split("|")[1]

            part = classify_mixture_fragments(smi_out)
            assert expected_group in part.enhanced_stereo_groups
            # Must NEVER match pure single enantiomer as EXACT_STEREO!
            rel_r_vs_sdf, _, _ = classify_relationship(pure_r, pure_r_ik, smi_out)
            assert rel_r_vs_sdf == "STEREOISOMER_OR_RACEMATE", (title, smi_out, rel_r_vs_sdf)
            rel_sdf_vs_r, _, _ = classify_relationship(part.parent_canonical_smiles or smi_out, part.parent_inchikey or "", pure_r)
            assert rel_sdf_vs_r == "STEREOISOMER_OR_RACEMATE", (title, smi_out, rel_sdf_vs_r)

    # Pure STEREO_ABSOLUTE V3000 record should stay clean canonical SMILES (no CXSMILES suffix)
    abs_mol = Chem.MolFromSmiles("C[C@H](O)c1ccccc1 |a:1|")
    assert abs_mol is not None
    abs_mol.SetProp("_Name", "ABS_ONLY")
    abs_sdf = tmp_path / "v3000_abs.sdf"
    abs_sdf.write_text(Chem.MolToV3KMolBlock(abs_mol) + "\n$$$$\n", encoding="utf-8")
    abs_rows, _ = read_sdf_records(abs_sdf)
    assert "|" not in abs_rows[0]["smiles"]
    rel_abs, _, _ = classify_relationship(pure_r, pure_r_ik, abs_rows[0]["smiles"])
    assert rel_abs == "EXACT_STEREO"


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
