"""Typer CLI for litmus-bio (`litmus audit`, `litmus triage`, `litmus check-shortcut`, `litmus interference`, `litmus analogs`, `litmus benchmark`)."""

from __future__ import annotations

import contextlib
import csv
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from litmus_bio.audit.html_report import render_triage_html_report
from litmus_bio.audit.interference import profile_assay_interference
from litmus_bio.audit.provenance import (
    audit_compound_target,
    find_tested_analogs,
    triage_compound_batch,
)
from litmus_bio.benchmark.baselines import check_benchmark_shortcuts
from litmus_bio.benchmark.swap_workflow import (
    build_swap_manifest,
    compute_manifest_sha256,
    evaluate_paired_swap,
)
from litmus_bio.chem.io import (
    SWAP_ID_ALIASES,
    SWAP_SMILES_ALIASES,
    is_parquet_path,
    is_sdf_path,
    read_tabular_records,
    validate_unique_case_insensitive_keys,
)
from litmus_bio.config import resolve_benchmarks_dir

app = typer.Typer(
    name="litmus",
    help="litmus-bio: experimental provenance, contextual interference, batch hit-list triage, and benchmark shortcut linting.",
    no_args_is_help=True,
)
console = Console()


_UNIPROT_STEM_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")

_QUERY_COL_ALIASES: tuple[str, ...] = (
    "smiles",
    "canonical_smiles",
    "isomeric_smiles",
    "compound",
    "query",
    "inchikey",
    "chembl_id",
    "cid",
    "pubchem_cid",
)
_NAME_COL_ALIASES: tuple[str, ...] = (
    "name",
    "compound_name",
    "mol_name",
    "id",
    "mol_id",
    "compound_id",
    "label_name",
    "title",
)
_LABEL_COL_ALIASES: tuple[str, ...] = ("label", "active", "y", "is_active", "activity", "class", "outcome")


@contextlib.contextmanager
def _interactive_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    """Render a lightweight stderr Rich status spinner ONLY on interactive TTY runs (keeps stdout/JSON pure)."""
    if as_json or not sys.stderr.isatty():
        yield
        return
    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def _validate_unique_headers(headers: list[str], source_label: str) -> None:
    """Reject case-insensitive duplicate headers (e.g., both `inchikey` and `InChIKey`) fail-closed."""
    try:
        validate_unique_case_insensitive_keys(headers, source_label)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _match_column(headers: list[str], explicit: str | None, aliases: tuple[str, ...]) -> str | None:
    if explicit is not None:
        if explicit in headers:
            return explicit
        low_map = {h.strip().lower(): h for h in headers}
        if explicit.strip().lower() in low_map:
            return low_map[explicit.strip().lower()]
        return None
    low_map: dict[str, str] = {}
    for h in headers:
        low_map.setdefault(h.strip().lower(), h)
    for alias in aliases:
        if alias.lower() in low_map:
            return low_map[alias.lower()]
    return None


def _parse_binary_label(raw: Any) -> int:
    s = str(raw if raw is not None else "").strip().lower()
    if s in ("1", "1.0", "true", "t", "yes", "y", "active", "pos", "positive"):
        return 1
    if s in ("0", "0.0", "false", "f", "no", "n", "inactive", "neg", "negative"):
        return 0
    raise ValueError(f"Unrecognized binary label value: {raw!r} (expected 0/1, active/inactive, or true/false).")


def _structure_query(value: str) -> str:
    # A structure like CCC is also a PubChem synonym for an unrelated compound.
    return value if not value or value.lower().startswith("smiles:") else f"smiles:{value}"


def _read_triage_input_file(
    input_path: Path,
    *,
    smiles_col: str | None = None,
    name_col: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse a `.csv`, `.tsv`, `.smi`, `.sdf`, `.sdf.gz`, or `.parquet` hit list into normalized dicts + headers."""
    if not input_path.is_file():
        raise typer.BadParameter(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in (".smi", ".smiles"):
        if name_col is not None and name_col.lower() != "name":
            raise typer.BadParameter("Use --name-col name to look up .smi titles as chemical names.")
        rows: list[dict[str, Any]] = []
        for line in input_path.read_text(encoding="utf-8-sig").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split(maxsplit=1)
            smi = parts[0]
            nm = parts[1] if len(parts) > 1 else ""
            if nm.startswith("|"):
                block, end, tail = nm[1:].partition("|")
                if not end:
                    raise typer.BadParameter(f"Unterminated CXSMILES block on row {len(rows) + 1}.")
                smi += f" |{block}|"
                nm = tail.strip()
            entry: dict[str, Any] = {
                "compound": _structure_query(smi),
                "_source_fields": {"smiles": smi, "name": nm},
            }
            if nm:
                entry["supplied_name" if name_col else "_local_label"] = nm
            rows.append(entry)
        return rows, ["smiles", "name"]

    if is_sdf_path(input_path) or is_parquet_path(input_path):
        try:
            raw_rows, headers = read_tabular_records(input_path)
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if is_sdf_path(input_path):
            n_col = _match_column(headers, name_col, ("_Name", *_NAME_COL_ALIASES))
            if name_col is not None and n_col is None:
                raise typer.BadParameter(f"Specified --name-col {name_col!r} not found in {headers}.")
            rows = []
            for raw_row in raw_rows:
                q_val = str(raw_row.get("smiles") or "").strip()
                nm_val = str(raw_row.get(n_col) or "").strip() if n_col else ""
                src_fields: dict[str, str] = {}
                for k, v in raw_row.items():
                    if k == "_structure_warnings":
                        continue
                    src_fields[k] = str(v or "")
                entry = {
                    "compound": _structure_query(q_val),
                    "_source_fields": src_fields,
                }
                if raw_row.get("_structure_warnings"):
                    entry["_structure_warnings"] = str(raw_row["_structure_warnings"])
                if nm_val:
                    # Privacy-by-default: SDF _Name stays strictly local unless --name-col explicitly opted in!
                    entry["supplied_name" if name_col else "_local_label"] = nm_val
                rows.append(entry)
            return rows, headers

        _validate_unique_headers(headers, str(input_path))
        q_col = _match_column(headers, smiles_col, _QUERY_COL_ALIASES)
        if q_col is None:
            raise typer.BadParameter(
                f"Could not locate compound/SMILES column in {input_path} (headers={headers}; pass --smiles-col)."
            )
        n_col = _match_column(headers, name_col, _NAME_COL_ALIASES)
        if name_col is not None and n_col is None:
            raise typer.BadParameter(f"Specified --name-col {name_col!r} not found in {headers}.")
        structural = smiles_col is not None or q_col.strip().lower() in {
            "smiles", "canonical_smiles", "isomeric_smiles"
        }
        rows = []
        for raw_row in raw_rows:
            q_val = str(raw_row.get(q_col) or "").strip()
            nm_val = str(raw_row.get(n_col) or "").strip() if n_col else ""
            entry = {
                "compound": _structure_query(q_val) if structural else q_val,
                "_source_fields": {k: str(v or "") for k, v in raw_row.items()},
            }
            if nm_val:
                entry["supplied_name" if name_col else "_local_label"] = nm_val
            rows.append(entry)
        return rows, headers

    delimiter = "\t" if suffix == ".tsv" else ","
    with input_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        headers = list(reader.fieldnames or [])
        if not headers:
            raise typer.BadParameter(f"Input file {input_path} has no header row.")
        _validate_unique_headers(headers, str(input_path))
        q_col = _match_column(headers, smiles_col, _QUERY_COL_ALIASES)
        if q_col is None:
            raise typer.BadParameter(
                f"Could not locate compound/SMILES column in {input_path} (headers={headers}; pass --smiles-col)."
            )
        n_col = _match_column(headers, name_col, _NAME_COL_ALIASES)
        if name_col is not None and n_col is None:
            raise typer.BadParameter(f"Specified --name-col {name_col!r} not found in {headers}.")
        structural = smiles_col is not None or q_col.strip().lower() in {
            "smiles", "canonical_smiles", "isomeric_smiles"
        }
        rows = []
        for raw_row in reader:
            q_val = str(raw_row.get(q_col) or "").strip()
            nm_val = str(raw_row.get(n_col) or "").strip() if n_col else ""
            entry = {
                "compound": _structure_query(q_val) if structural else q_val,
                "_source_fields": {k: v or "" for k, v in raw_row.items() if k is not None},
            }
            if nm_val:
                entry["supplied_name" if name_col else "_local_label"] = nm_val
            rows.append(entry)
    return rows, headers


def load_target_benchmark_json(uniprot_id: str) -> dict[str, object]:
    uid = uniprot_id.upper()
    bdir = resolve_benchmarks_dir()
    if bdir is None:
        return {
            "uniprot_id": uid,
            "status": "data_unavailable",
            "available_targets": [],
            "note": (
                "No local or wheel-bundled litmus_benchmarks directory is available in this environment. "
                "Cannot distinguish unbenchmarked targets from missing benchmark artifacts."
            ),
        }
    path = bdir / f"{uid}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    swap_matches = sorted(bdir.glob(f"exp4b_swap_{uid}_vs_*.json"))
    if swap_matches:
        swap_data = json.loads(swap_matches[0].read_text(encoding="utf-8"))
        swap_data.setdefault("uniprot_id", uid)
        swap_data["status"] = "swap_panel_benchmarked"
        swap_data["artifact_file"] = swap_matches[0].name
        return swap_data
    available = sorted(
        p.stem
        for p in bdir.glob("*.json")
        if _UNIPROT_STEM_RE.fullmatch(p.stem)
    )
    swap_targets = sorted(
        m.group(1)
        for p in bdir.glob("exp4b_swap_*_vs_*.json")
        if (m := re.match(r"^exp4b_swap_([A-Z0-9]+)_vs_", p.stem))
    )
    return {
        "uniprot_id": uid,
        "status": "not_yet_benchmarked",
        "available_targets": available,
        "available_swap_panel_targets": swap_targets,
        "note": "No 3-regime discrimination or reciprocal swap benchmark artifact found for this UniProt ID.",
    }


@app.command("audit")
def audit_cmd(
    uniprot: Annotated[str, typer.Option("--uniprot", "-u", help="Human UniProt accession (e.g., P15428).")],
    compound: Annotated[str, typer.Option("--compound", "-c", help="Compound name, SMILES, InChIKey, ChEMBL ID, or CID.")],
    supplied_name: Annotated[str | None, typer.Option("--name", help="Optional name to cross-check for synonym mismatch.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict Pydantic JSON schema to stdout.")] = False,
    no_interference: Annotated[bool, typer.Option("--no-interference", help="Skip NIH counter-screen profiling.")] = False,
    no_analogs: Annotated[bool, typer.Option("--no-analogs", help="Skip tested analog neighborhood search.")] = False,
    no_bindingdb: Annotated[bool, typer.Option("--no-bindingdb", help="Skip target-centric BindingDB / US Patent SAR lookup.")] = False,
) -> None:
    """Audit experimental provenance and contextual interference for (UniProt_ID, compound)."""
    with _interactive_spinner(
        f"Fetching & caching PubChem/ChEMBL/BindingDB/RCSB provenance for {uniprot.upper()}...",
        as_json=as_json,
    ):
        result = audit_compound_target(
            uniprot,
            compound,
            supplied_name=supplied_name,
            include_interference=not no_interference,
            include_analogs=not no_analogs,
            include_bindingdb=not no_bindingdb,
        )
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    verdict_color = {
        "CONFIRMED_ACTIVE": "green",
        "STRUCTURAL_DIRECT_CONTACT_ONLY": "bright_green",
        "PRIMARY_SCREEN_ACTIVE_UNCONFIRMED": "yellow",
        "UNTESTED_EXACT_STEREO_WITH_ACTIVE_STEREOISOMER": "cyan",
        "CONFLICTING_EXPERIMENTAL_EVIDENCE": "bold red",
        "AMBIGUOUS_TARGET_ATTRIBUTION": "bold yellow",
        "PRIOR_INCONCLUSIVE_UNRESOLVED": "yellow",
        "KNOWN_INACTIVE": "red",
        "GENUINELY_UNTESTED_IN_SEARCHED_SOURCES": "cyan",
        "INCOMPLETE_COVERAGE": "magenta",
    }.get(result.verdict, "white")

    console.print(
        Panel(
            f"[bold {verdict_color}]VERDICT: {result.verdict}[/bold {verdict_color}]\n"
            f"{result.verdict_rationale}\n\n"
            f"[bold]Target:[/bold] {result.uniprot_id} ({result.target_name or 'unlabeled'})\n"
            f"[bold]Compound:[/bold] {result.identity.display_name} "
            f"(parsed_as={result.identity.parsed_query_type}) | "
            f"CID={result.identity.pubchem_cid} | ChEMBL={result.identity.chembl_id}\n"
            f"[bold]Parent InChIKey:[/bold] {result.identity.parent_inchikey}\n"
            f"[bold]Hygiene:[/bold] {'PASS' if result.identity.hygiene.passed else 'FAIL (' + ', '.join(result.identity.hygiene.reasons) + ')'}\n"
            f"[bold]Confirmed Flags:[/bold] functional={result.functional_activity_confirmed} | "
            f"biophysical={result.biophysical_binding_confirmed} | "
            f"structural_contact={result.structural_direct_contact_confirmed}\n"
            f"[bold]Stereoisomer/Racemate Records (Non-Voting):[/bold] {len(result.stereoisomer_or_racemate_records)} | "
            f"[bold]Quarantined Multi-API Mixtures Excluded:[/bold] {result.counts.get('quarantined_mixtures', 0)}",
            title="litmus-bio Provenance Audit",
        )
    )

    if result.identity.synonym_warnings:
        for w in result.identity.synonym_warnings:
            console.print(f"[bold red]SYNONYM WARNING [{w.code}]:[/bold red] {w.message}")

    if result.target_annotation_conflicts:
        for tc in result.target_annotation_conflicts:
            console.print(f"[bold red]TARGET ANNOTATION CONFLICT [{tc.severity}] ({tc.assay_id}):[/bold red] {tc.message}")

    if result.evidence_records:
        tbl = Table(title=f"Target Evidence Records ({len(result.evidence_records)})")
        tbl.add_column("Source")
        tbl.add_column("Assay")
        tbl.add_column("Role")
        tbl.add_column("Relationship")
        tbl.add_column("Outcome")
        tbl.add_column("AC50 (uM)")
        tbl.add_column("URL")
        for r in result.evidence_records[:25]:
            tbl.add_row(
                r.source,
                r.assay_id,
                r.assay_role,
                r.relationship,
                r.outcome,
                f"{r.ac50_um:.3f}" if r.ac50_um is not None else "-",
                r.url,
            )
        console.print(tbl)

    if result.interference and result.interference.hits:
        itbl = Table(
            title=(
                f"Contextual Assay Interference (Direct={result.interference.direct_counter_screen_hits}, "
                f"Functional Cross-Hits={result.interference.suspected_functional_cross_hits}, "
                f"Detergent-Shift Aggregator={result.interference.detergent_shift_aggregator_detected})"
            )
        )
        itbl.add_column("AID")
        itbl.add_column("Classification")
        itbl.add_column("Mechanism")
        itbl.add_column("Wavelength / Detergent")
        itbl.add_column("Outcome")
        itbl.add_column("AC50 (uM)")
        for h in result.interference.hits[:20]:
            itbl.add_row(
                str(h.assay_aid),
                h.classification,
                h.mechanism,
                f"{h.wavelength_nm or '-'} | {h.detergent or '-'}",
                h.outcome,
                f"{h.ac50_um:.2f}" if h.ac50_um is not None else "-",
            )
        console.print(itbl)

    cov = result.coverage
    console.print(
        f"[dim]CoverageManifest: complete={cov.complete} | direct_complete={cov.direct_evidence_complete} | "
        f"sources={cov.sources_searched} | AIDs={cov.pubchem_aids_checked} | ChEMBL={cov.chembl_targets_checked} | "
        f"PDB={cov.pdb_entries_checked} | failed_queries={len(cov.failed_queries)}[/dim]"
    )


@app.command("triage")
def triage_cmd(
    uniprot: Annotated[str, typer.Option("--uniprot", "-u", help="Human UniProt accession (e.g., P15428).")],
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Input hit-list file (.csv, .tsv, .smi, .sdf, .sdf.gz, or .parquet).")],
    output_file: Annotated[Path | None, typer.Option("--output", "-o", help="Optional output CSV path for audited hit list.")] = None,
    html_file: Annotated[Path | None, typer.Option("--html", help="Optional path to write a standalone zero-CDN interactive HTML triage report.")] = None,
    smiles_col: Annotated[str | None, typer.Option("--smiles-col", help="SMILES column. Omit for automatic detection of CID, ChEMBL ID or query columns.")] = None,
    name_col: Annotated[str | None, typer.Option("--name-col", help="Send this column to public services for chemical name checks. For .smi titles use --name-col name.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON triage report to stdout.")] = False,
    no_interference: Annotated[bool, typer.Option("--no-interference", help="Skip NIH counter-screen profiling.")] = False,
    no_analogs: Annotated[bool, typer.Option("--no-analogs", help="Skip tested analog neighborhood search.")] = True,
    no_bindingdb: Annotated[bool, typer.Option("--no-bindingdb", help="Skip target-centric BindingDB / US Patent SAR lookup.")] = False,
    cns_mpo: Annotated[bool, typer.Option("--cns-mpo", help="Compute Pfizer Wager CNS MPO (0-6) and append litmus_cns_mpo / litmus_bbb_tier columns.")] = False,
) -> None:
    """Triage a CSV/TSV/SMI hit list using public services.

    Queries send compound identifiers, including structure-derived InChIKeys, to external databases.
    File labels stay local unless you select --name-col. Use only queries approved for external lookup.
    """
    parsed_rows, orig_headers = _read_triage_input_file(
        input_file, smiles_col=smiles_col, name_col=name_col
    )

    with _interactive_spinner(
        f"Prefetching {uniprot.upper()} target tables and triaging {len(parsed_rows)} compound(s)...",
        as_json=as_json,
    ):
        report = triage_compound_batch(
            uniprot,
            parsed_rows,
            include_interference=not no_interference,
            include_analogs=not no_analogs,
            include_bindingdb=not no_bindingdb,
            include_cns_mpo=cns_mpo,
            include_full_audit=(html_file is not None),
        )

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        audit_cols = [
            "litmus_verdict",
            "litmus_hygiene_passed",
            "litmus_inchikey",
            "litmus_display_name",
            "litmus_synonym_warnings",
            "litmus_structure_warnings",
            "litmus_functional_confirmed",
            "litmus_biophysical_confirmed",
            "litmus_structural_contact",
            "litmus_active_records",
            "litmus_inactive_records",
            "litmus_inconclusive_records",
            "litmus_direct_interference_hits",
            "litmus_alphascreen_risk",
            "litmus_reactivity_tier",
            "litmus_warheads",
            *(["litmus_cns_mpo", "litmus_bbb_tier"] if cns_mpo else []),
            "litmus_coverage_complete",
            "litmus_rationale",
        ]
        fieldnames = list(orig_headers) + [c for c in audit_cols if c not in orig_headers]
        with output_file.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for item in report.items:
                out_row = {h: item.extra_fields.get(h, "") for h in orig_headers}
                row_updates: dict[str, object] = {
                    "litmus_verdict": item.verdict,
                    "litmus_hygiene_passed": item.hygiene_passed,
                    "litmus_inchikey": item.parent_inchikey or "",
                    "litmus_display_name": item.display_name or "",
                    "litmus_synonym_warnings": " | ".join(w.message for w in item.synonym_warnings),
                    "litmus_structure_warnings": " | ".join(item.structure_warnings),
                    "litmus_functional_confirmed": item.functional_activity_confirmed,
                    "litmus_biophysical_confirmed": item.biophysical_binding_confirmed,
                    "litmus_structural_contact": item.structural_direct_contact_confirmed,
                    "litmus_active_records": item.active_records,
                    "litmus_inactive_records": item.inactive_records,
                    "litmus_inconclusive_records": item.inconclusive_records,
                    "litmus_direct_interference_hits": item.direct_counter_screen_hits,
                    "litmus_alphascreen_risk": item.alphascreen_risk,
                    "litmus_reactivity_tier": item.reactivity_tier,
                    "litmus_warheads": "; ".join(item.warheads),
                    "litmus_coverage_complete": item.coverage_complete,
                    "litmus_rationale": item.verdict_rationale,
                }
                if cns_mpo:
                    row_updates["litmus_cns_mpo"] = "" if item.cns_mpo is None else f"{item.cns_mpo:.3f}"
                    row_updates["litmus_bbb_tier"] = item.bbb_tier or ""
                out_row.update(row_updates)
                writer.writerow(out_row)

    if html_file is not None:
        render_triage_html_report(report, output_path=html_file)

    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    r = report.rollup
    console.print(
        Panel(
            f"[bold]Target:[/bold] {report.uniprot_id} ({report.target_name or 'unlabeled'}) | "
            f"[bold]Total:[/bold] {r.get('total', 0)}\n"
            f"[green]Confirmed Active:[/green] {r.get('confirmed_active', 0)} | "
            f"[bright_green]Structural Only:[/bright_green] {r.get('structural_contact_only', 0)} | "
            f"[red]Known Inactive:[/red] {r.get('known_inactive', 0)} | "
            f"[yellow]Prior Inconclusive:[/yellow] {r.get('prior_inconclusive', 0)}\n"
            f"[bold red]Conflicting/Ambiguous:[/bold red] {r.get('conflicting_or_ambiguous', 0)} | "
            f"[cyan]Untested in Checked Sources:[/cyan] {r.get('untested_in_checked_sources', 0)} | "
            f"[magenta]Incomplete Coverage:[/magenta] {r.get('incomplete_coverage', 0)}\n"
            f"[red]Hygiene Failed:[/red] {r.get('hygiene_failed', 0)} | "
            f"[yellow]Interference Flagged:[/yellow] {r.get('interference_flagged', 0)}"
            + (f"\n[dim]Wrote audited CSV: {output_file}[/dim]" if output_file is not None else ""),
            title="litmus-bio Batch Hit-List Triage",
        )
    )

    tbl = Table(title=f"Triaged Compounds ({len(report.items)})")
    tbl.add_column("#", justify="right")
    tbl.add_column("Compound")
    tbl.add_column("Hygiene")
    tbl.add_column("Verdict", no_wrap=True)
    tbl.add_column("Act/Inact/Inc", justify="right")
    tbl.add_column("Interf", justify="right")
    tbl.add_column("AlphaScreen")
    if cns_mpo:
        tbl.add_column("CNS MPO", justify="right")
    tbl.add_column("Complete")
    for item in report.items[:50]:
        for warning in item.synonym_warnings:
            console.print(f"Row {item.row_index + 1} {warning.code}: {warning.message}", markup=False)
        for swarn in item.structure_warnings:
            console.print(f"Row {item.row_index + 1} STRUCTURE_TAG_DISAGREEMENT: {swarn}", markup=False)
        row_cells = [
            str(item.row_index + 1),
            (item.display_name or item.supplied_name or item.input_query)[:32],
            "N/A" if item.hygiene_passed is None else ("PASS" if item.hygiene_passed else "FAIL"),
            item.verdict,
            f"{item.active_records}/{item.inactive_records}/{item.inconclusive_records}",
            str(item.direct_counter_screen_hits),
            item.alphascreen_risk,
        ]
        if cns_mpo:
            row_cells.append(
                f"{item.cns_mpo:.2f} ({item.bbb_tier})" if item.cns_mpo is not None and item.bbb_tier else "-"
            )
        row_cells.append("yes" if item.coverage_complete else "no")
        tbl.add_row(*row_cells)
    console.print(tbl)


@app.command("check-shortcut")
def check_shortcut_cmd(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Benchmark CSV/TSV with SMILES and binary labels.")],
    smiles_col: Annotated[str | None, typer.Option("--smiles-col", help="SMILES column name (auto-detected if omitted).")] = None,
    label_col: Annotated[str | None, typer.Option("--label-col", help="Binary label column name (auto-detected if omitted).")] = None,
    target_col: Annotated[str | None, typer.Option("--target-col", help="Optional target column for multi-target LOTO shortcut check.")] = None,
    group_col: Annotated[str | None, typer.Option("--group-col", help="Optional sub-arm/source column to catch Simpson's Paradox shortcuts.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON diagnostic report to stdout.")] = False,
) -> None:
    """Lint an active/inactive benchmark CSV for property imbalances and protein-blind ECFP4 shortcuts (zero GPU)."""
    if not input_file.is_file():
        raise typer.BadParameter(f"Input file not found: {input_file}")

    try:
        raw_rows, headers = read_tabular_records(input_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(input_file))
    if is_sdf_path(input_file) and smiles_col is None:
        s_col = "smiles"
    else:
        s_col = _match_column(headers, smiles_col, ("smiles", "canonical_smiles", "isomeric_smiles"))
    l_col = _match_column(headers, label_col, _LABEL_COL_ALIASES)
    if s_col is None:
        raise typer.BadParameter(f"Could not find SMILES column in {headers}; pass --smiles-col.")
    if l_col is None:
        raise typer.BadParameter(f"Could not find label column in {headers}; pass --label-col.")
    t_col = _match_column(headers, target_col, ()) if target_col else None
    g_col = _match_column(headers, group_col, ()) if group_col else None
    if target_col and t_col is None:
        raise typer.BadParameter(f"Specified --target-col {target_col!r} not found in {headers}.")
    if group_col and g_col is None:
        raise typer.BadParameter(f"Specified --group-col {group_col!r} not found in {headers}.")

    rows: list[dict[str, Any]] = []
    for raw_row in raw_rows:
        smi = str(raw_row.get(s_col) or "").strip()
        try:
            lbl = _parse_binary_label(raw_row.get(l_col))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        rec: dict[str, Any] = {"smiles": smi, "label": lbl}
        if t_col:
            rec["target"] = str(raw_row.get(t_col) or "").strip()
        if g_col:
            rec["group"] = str(raw_row.get(g_col) or "").strip()
        rows.append(rec)

    with _interactive_spinner(
        f"Evaluating property nulls, scaffold-CV ECFP4, and protein-blind shortcuts on {len(rows)} compounds...",
        as_json=as_json,
    ):
        try:
            report = check_benchmark_shortcuts(rows)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    warn_flag = bool(report["shortcut_warning"])
    status_str = "[bold red]SHORTCUT WARNING[/bold red]" if warn_flag else "[bold green]PASS (NO SHORTCUT DETECTED)[/bold green]"
    if not report["evaluable"]:
        status_str = "[bold yellow]NOT EVALUABLE[/bold yellow]"
    pb = report["protein_blind"]
    pb_auc_txt = (
        f"mean LOTO AUC={pb.get('mean_protein_blind_roc_auc')}"
        if report["mode"] == "multi_target_loto"
        else f"frozen 4-target ref AUC={(pb.get('roc_auc') or {}).get('estimate')}"
    )
    scaf_auc = ((report.get("scaffold_split_ecfp4") or {}).get("ecfp4_logreg_roc_auc") or {}).get("estimate")
    console.print(
        Panel(
            f"{status_str}\n"
            f"[bold]Mode:[/bold] {report['mode']} | "
            f"[bold]Compounds:[/bold] {report['n_compounds']} (pos={report['n_pos']}, neg={report['n_neg']})\n"
            f"[bold]Protein-Blind ECFP4:[/bold] {pb_auc_txt} (cap={report['shortcut_auc_threshold']})\n"
            f"[bold]Within-Dataset Scaffold-CV ECFP4:[/bold] {scaf_auc}",
            title="litmus-bio Benchmark Shortcut Linter",
        )
    )
    for w in report.get("warnings") or []:
        console.print(f"[bold red]WARNING:[/bold red] {w}")

    ptbl = Table(title="Univariate Physicochemical Property Null Checks (ROC-AUC [95% CI])")
    ptbl.add_column("Property")
    ptbl.add_column("ROC-AUC", justify="right")
    ptbl.add_column("95% CI")
    for prop, ci in (report.get("property_null_checks") or {}).items():
        est = ci.get("estimate")
        ptbl.add_row(
            prop.upper(),
            f"{est:.3f}" if est is not None else "-",
            f"[{ci.get('ci_low')}, {ci.get('ci_high')}]" if ci.get("ci_low") is not None else "-",
        )
    console.print(ptbl)

    if report.get("sub_arms"):
        stbl = Table(title="Sub-Arm / Group Breakdown (Simpson's Paradox Check)")
        stbl.add_column("Sub-Arm")
        stbl.add_column("Pos:Neg", justify="right")
        stbl.add_column("MW / cLogP AUC")
        stbl.add_column("Protein-Blind")
        stbl.add_column("Warning")
        for grp, ginfo in report["sub_arms"].items():
            gprops = ginfo.get("property_null_checks") or {}
            mw_v = (gprops.get("mw") or {}).get("estimate")
            lp_v = (gprops.get("clogp") or {}).get("estimate")
            gpb = ginfo.get("protein_blind") or {}
            gpb_v = gpb.get("mean_protein_blind_roc_auc") if "mean_protein_blind_roc_auc" in gpb else (gpb.get("roc_auc") or {}).get("estimate")
            stbl.add_row(
                grp,
                f"{ginfo.get('n_pos', 0)}:{ginfo.get('n_neg', 0)}",
                f"{mw_v} / {lp_v}" if mw_v is not None else "-",
                str(gpb_v) if gpb_v is not None else "-",
                "[red]YES[/red]" if ginfo.get("shortcut_warning") else "[green]no[/green]",
            )
        console.print(stbl)


@app.command("interference")
def interference_cmd(
    compound: Annotated[str, typer.Option("--compound", "-c", help="Compound name, SMILES, InChIKey, ChEMBL ID, or CID.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict Pydantic JSON.")] = False,
) -> None:
    """Profile a compound across programmatically verified NIH/NCGC counter-screens."""
    with _interactive_spinner(
        "Fetching & caching NIH/NCGC counter-screen profiles...",
        as_json=as_json,
    ):
        prof = profile_assay_interference(compound)
    if as_json:
        typer.echo(prof.model_dump_json(indent=2))
        return
    console.print(
        f"[bold]{prof.display_name}[/bold] ({prof.identity_inchikey}) | "
        f"Direct={prof.direct_counter_screen_hits} | Functional={prof.suspected_functional_cross_hits} | "
        f"TestedClean={prof.tested_clean_count} | "
        f"DetergentShift={prof.detergent_shift_aggregator_detected} | Complete={prof.coverage.complete}"
    )
    for h in prof.hits:
        console.print(
            f"  AID {h.assay_aid:6d} [{h.hit_status} | {h.classification}] {h.mechanism} | {h.outcome} "
            f"(AC50={h.ac50_um} uM) | {h.wavelength_nm} | {h.detergent} | {h.url}"
        )
    if prof.tested_clean_inactive:
        console.print(f"  [green]Tested Clean (Inactive) in {len(prof.tested_clean_inactive)} channel(s):[/green]")
        for c in prof.tested_clean_inactive:
            console.print(f"    AID {c.assay_aid:6d} [{c.mechanism}] {c.wavelength_nm} | {c.detergent} -> Inactive")


@app.command("analogs")
def analogs_cmd(
    uniprot: Annotated[str, typer.Option("--uniprot", "-u", help="Human UniProt accession.")],
    compound: Annotated[str, typer.Option("--compound", "-c", help="Compound query.")],
    min_tanimoto: Annotated[float, typer.Option("--min-tanimoto", help="Minimum Morgan r=2 Tanimoto.")] = 0.70,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Find closely related tested analogs (Morgan r=2 Tanimoto >= threshold) for a target."""
    with _interactive_spinner(
        f"Searching ChEMBL & RCSB PDB for tested analogs on {uniprot.upper()}...",
        as_json=as_json,
    ):
        hits, cov = find_tested_analogs(uniprot, compound, min_tanimoto=min_tanimoto)
    if as_json:
        typer.echo(
            json.dumps(
                {"analogs": [h.model_dump() for h in hits], "coverage": cov.model_dump()},
                indent=2,
            )
        )
        return
    console.print(f"Found {len(hits)} tested analog(s) for {uniprot} (Tanimoto >= {min_tanimoto}):")
    for h in hits:
        console.print(f"  {h.identifier:16s} | Tanimoto={h.tanimoto:.3f} | {h.outcome} | AC50={h.ac50_um} uM | {h.url}")


@app.command("benchmark")
def benchmark_cmd(
    uniprot: Annotated[str, typer.Option("--uniprot", "-u", help="Human UniProt accession.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Inspect a stored 3-regime model-discrimination benchmark for a target."""
    data = load_target_benchmark_json(uniprot)
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    console.print_json(data=data)


@app.command("swap-plan")
def swap_plan_cmd(
    input_file: Annotated[Path, typer.Option("--input", "-i", help="Candidate actives/inactives table (.csv, .tsv, .sdf, .parquet).")],
    intended_uniprot: Annotated[str, typer.Option("--intended-uniprot", help="Intended human target UniProt accession (e.g., Q96KQ7).")],
    control_uniprot: Annotated[str, typer.Option("--control-uniprot", help="Reciprocal control target UniProt accession (e.g., P15428).")],
    output_file: Annotated[Path | None, typer.Option("--output", "-o", help="Optional path to write signed swap_manifest.json.")] = None,
    intended_cofactor: Annotated[list[str] | None, typer.Option("--intended-cofactor", help="Optional cofactor CCD code(s) for intended target (repeatable).")] = None,
    control_cofactor: Annotated[list[str] | None, typer.Option("--control-cofactor", help="Optional cofactor CCD code(s) for control target (repeatable).")] = None,
    smiles_col: Annotated[str | None, typer.Option("--smiles-col", help="SMILES column name (auto-detected if omitted).")] = None,
    label_col: Annotated[str | None, typer.Option("--label-col", help="Binary label column name (auto-detected if omitted).")] = None,
    id_col: Annotated[str | None, typer.Option("--id-col", help="Optional compound ID column name.")] = None,
    group_col: Annotated[str | None, typer.Option("--group-col", help="Optional cluster/sub-arm column name.")] = None,
    no_bindingdb: Annotated[bool, typer.Option("--no-bindingdb", help="Skip BindingDB in reciprocal control-target inactivity check.")] = False,
    skip_pdb_check: Annotated[bool, typer.Option("--skip-pdb-check", help="Skip RCSB PDB pre-cutoff leakage check (not recommended for final evals).")] = False,
    skip_reciprocal_check: Annotated[bool, typer.Option("--skip-reciprocal-check", help="Skip control-target provenance inactivity check.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON swap manifest to stdout.")] = False,
) -> None:
    """Audit and lock a model-agnostic paired protein-swap manifest (`swap_manifest.json`)."""
    try:
        raw_rows, headers = read_tabular_records(input_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(input_file))
    if is_sdf_path(input_file) and smiles_col is None:
        # 3D/molblock SMILES is always authoritative for SDF/SDF.GZ inputs!
        s_col = "smiles"
    else:
        s_col = _match_column(headers, smiles_col, SWAP_SMILES_ALIASES)
    l_col = _match_column(headers, label_col, _LABEL_COL_ALIASES)
    if s_col is None:
        raise typer.BadParameter(f"Could not find SMILES column in {headers}; pass --smiles-col.")
    if l_col is None:
        raise typer.BadParameter(f"Could not find label column in {headers}; pass --label-col.")
    i_col = _match_column(headers, id_col, SWAP_ID_ALIASES)
    g_col = _match_column(headers, group_col, ("group", "sub_arm", "cluster", "source")) if group_col else None
    if group_col is not None and g_col is None:
        raise typer.BadParameter(f"Specified --group-col {group_col!r} not found in {headers}.")
    rows: list[dict[str, Any]] = []
    sdf_structure_warnings: list[str] = []
    for idx, raw_row in enumerate(raw_rows, 1):
        try:
            lbl = _parse_binary_label(raw_row.get(l_col))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if raw_row.get("_structure_warnings"):
            sdf_structure_warnings.append(f"row_{idx}: {raw_row['_structure_warnings']}")
        # Preserve ALL recognized identifier & structure columns so `build_swap_manifest`
        # validates secondary InChIKey/SMILES columns and persists every ID type in the manifest!
        rec: dict[str, Any] = {
            k: v
            for k, v in raw_row.items()
            if k != "_structure_warnings" and k.strip().lower() not in ("label", "group", "cluster")
        }
        rec["label"] = lbl
        if smiles_col is not None and s_col.strip().lower() not in {a.lower() for a in SWAP_SMILES_ALIASES}:
            rec["smiles"] = str(raw_row.get(s_col) or "").strip()
        if id_col is not None and i_col is not None:
            rec["_primary_id_col"] = i_col
            if i_col.strip().lower() not in {a.lower() for a in SWAP_ID_ALIASES}:
                rec["id"] = str(raw_row.get(i_col) or f"row_{idx}").strip()
        if g_col and str(raw_row.get(g_col) or "").strip():
            rec["group"] = str(raw_row.get(g_col)).strip()
        rows.append(rec)

    with _interactive_spinner(
        f"Running swap-plan preflight checks ({intended_uniprot.upper()} vs {control_uniprot.upper()})...",
        as_json=as_json,
    ):
        manifest = build_swap_manifest(
            rows,
            intended_uniprot=intended_uniprot,
            control_uniprot=control_uniprot,
            intended_cofactors=intended_cofactor,
            control_cofactors=control_cofactor,
            check_pdb_leakage=not skip_pdb_check,
            check_reciprocal_provenance=not skip_reciprocal_check,
            include_bindingdb=not no_bindingdb,
        )
    if sdf_structure_warnings:
        manifest.setdefault("warnings", []).append(
            f"{len(sdf_structure_warnings)} SDF row(s) had SD structure tags disagreeing with molblock; "
            "kept authoritative molblock structures."
        )
        manifest["manifest_sha256"] = compute_manifest_sha256(manifest)

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(json.dumps(manifest, indent=2))
        return

    status = manifest["status"]
    color = "green" if status == "APPROVED_FOR_FOLDING" else "bold red"
    c = manifest["counts"]
    console.print(
        Panel(
            f"[bold]Status:[/bold] [{color}]{status}[/{color}]\n"
            f"[bold]Intended:[/bold] {intended_uniprot.upper()} | [bold]Control:[/bold] {control_uniprot.upper()}\n"
            f"[bold]Candidates:[/bold] {c['n_clean']} clean ({c['n_pos']} pos / {c['n_neg']} neg) | "
            f"[bold]Close-Analog Pairs:[/bold] {c['n_close_analog_pairs']}\n"
            f"[bold]PDB Leakage Flagged:[/bold] {c['n_pdb_leakage_flagged']} | "
            f"[bold]Dual-Actives:[/bold] {c['n_dual_actives']} | "
            f"[bold]SHA-256:[/bold] {str(manifest.get('manifest_sha256') or '')[:16]}"
            + (f"\n[dim]Wrote manifest: {output_file}[/dim]" if output_file else ""),
            title="litmus-bio Swap Plan Preflight",
        )
    )
    for reason in manifest.get("hold_reasons") or []:
        console.print(f"[red]HOLD:[/red] {reason}", markup=True)


@app.command("score-swap")
def score_swap_cmd(
    manifest_file: Annotated[Path, typer.Option("--manifest", "-m", help="Signed swap_manifest.json from `litmus swap-plan`.")],
    predictions_file: Annotated[Path, typer.Option("--predictions", "-p", help="Predictions table (.csv, .tsv, .sdf, .parquet) with score_intended and score_control.")],
    score_intended_col: Annotated[str, typer.Option("--score-intended-col", help="Intended target score column name.")] = "score_intended",
    score_control_col: Annotated[str, typer.Option("--score-control-col", help="Control target score column name.")] = "score_control",
    higher_is_better: Annotated[bool, typer.Option("--higher-is-better/--lower-is-better", help="Score direction (use --lower-is-better for Vina kcal/mol energies).")] = True,
    allow_exploratory: Annotated[bool, typer.Option("--allow-exploratory", help="Allow scoring ON_HOLD manifests or partial prediction subsets (marks output EXPLORATORY).")] = False,
    output_file: Annotated[Path | None, typer.Option("--output", "-o", help="Optional JSON path to save swap evaluation report.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON evaluation report to stdout.")] = False,
) -> None:
    """Evaluate paired intended-vs-control 3D model predictions (Boltz-2, Chai-1, GNINA, Vina, AF3)."""
    try:
        raw_preds, headers = read_tabular_records(predictions_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(predictions_file))
    si_col = _match_column(headers, score_intended_col, (score_intended_col,))
    sc_col = _match_column(headers, score_control_col, (score_control_col,))
    if si_col is None or sc_col is None:
        raise typer.BadParameter(
            f"Predictions file must contain {score_intended_col!r} and {score_control_col!r} (found: {headers})."
        )
    preds: list[dict[str, Any]] = []
    for raw_row in raw_preds:
        # Preserve ALL recognized identifier & structure columns verbatim so CLI `score-swap`
        # enforces the exact same shared schema and contradiction checks as SDK `evaluate_paired_swap`!
        norm_row: dict[str, Any] = {
            k: v
            for k, v in raw_row.items()
            if k.strip().lower() not in ("score_intended", "score_control")
        }
        norm_row["score_intended"] = raw_row.get(si_col)
        norm_row["score_control"] = raw_row.get(sc_col)
        preds.append(norm_row)

    try:
        report = evaluate_paired_swap(
            manifest_file,
            preds,
            higher_is_better=higher_is_better,
            allow_exploratory=allow_exploratory,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    ia = report["intended_roc_auc"]
    ca = report["control_roc_auc"]
    da = report["paired_delta_auc"]
    cnts = report["counts"]
    n_matched = cnts["n_matched"]
    n_manifest = cnts.get("n_manifest", n_matched + cnts.get("n_missing", 0))
    expl_banner = ""
    if report.get("exploratory_only"):
        expl_banner = (
            f"[bold yellow][EXPLORATORY / {report['manifest_status']} — Matched {n_matched}/{n_manifest}][/bold yellow]\n"
        )
        for hr in report.get("hold_reasons") or []:
            expl_banner += f"[yellow]HOLD: {hr}[/yellow]\n"
    console.print(
        Panel(
            f"{expl_banner}"
            f"[bold]Intended ({report['intended_uniprot']}) ROC-AUC:[/bold] {ia['estimate']} [{ia['ci_low']}, {ia['ci_high']}]\n"
            f"[bold]Control ({report['control_uniprot']}) ROC-AUC:[/bold] {ca['estimate']} [{ca['ci_low']}, {ca['ci_high']}]\n"
            f"[bold]Paired ΔAUC:[/bold] {da['delta_a_minus_b']} [{da['ci_low']}, {da['ci_high']}] "
            f"(boot p={da['p_value_two_sided']}, perm p={report['paired_permutation_p_value']})\n"
            f"[bold]Direction:[/bold] {report['score_direction']} | [bold]Matched:[/bold] {n_matched}/{n_manifest}",
            title="litmus-bio Model-Agnostic Swap Score",
        )
    )
    cal_tbl = Table(title="Target Score Calibration Table (Fixed vs In-Sample Inactive-Calibrated Z)")
    cal_tbl.add_column("Type")
    cal_tbl.add_column("Rule")
    cal_tbl.add_column("Raw Cutoff", justify="right")
    cal_tbl.add_column("TP / Pos", justify="right")
    cal_tbl.add_column("TPR [95% CI]", justify="right")
    cal_tbl.add_column("FP / Neg", justify="right")
    cal = report["calibration_table"]
    for row in cal["fixed_thresholds"] + cal["z_calibrated_thresholds"]:
        cutoff = row.get("raw_cutoff") if row["threshold_type"] == "fixed" else row.get("implied_raw_cutoff")
        tpr = row["tpr"]
        cal_tbl.add_row(
            row["threshold_type"],
            row["rule"],
            str(cutoff),
            f"{row['tp_surviving']}/{row['n_pos']}",
            f"{tpr['rate']:.3f} [{tpr['ci_low']:.3f}, {tpr['ci_high']:.3f}]",
            f"{row['fp_passing']}/{row['n_neg']}",
        )
    console.print(cal_tbl)
    if cal.get("calibration_note"):
        console.print(f"[dim]{cal['calibration_note']}[/dim]")
    for mw in report.get("manifest_warnings") or []:
        console.print(f"[yellow]WARNING:[/yellow] {mw}", markup=True)


if __name__ == "__main__":
    app()
