"""Typer CLI for litmus-bio (`litmus audit`, `litmus triage`, `litmus check-shortcut`, `litmus interference`, `litmus analogs`, `litmus benchmark`)."""

from __future__ import annotations

import contextlib
import csv
import importlib
import json
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Any, ClassVar

import typer
from typer.core import TyperCommand, TyperGroup
from typer.main import get_command_from_info
from typer.models import CommandInfo

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "render_triage_html_report": ("litmus_bio.audit.html_report", "render_triage_html_report"),
    "profile_assay_interference": (
        "litmus_bio.audit.interference",
        "profile_assay_interference",
    ),
    "audit_literature": ("litmus_bio.audit.literature", "audit_literature"),
    "render_literature_report_rich": (
        "litmus_bio.audit.literature",
        "render_literature_report_rich",
    ),
    "audit_compound_target": ("litmus_bio.audit.provenance", "audit_compound_target"),
    "find_tested_analogs": ("litmus_bio.audit.provenance", "find_tested_analogs"),
    "triage_compound_batch": ("litmus_bio.audit.provenance", "triage_compound_batch"),
    "check_benchmark_shortcuts": ("litmus_bio.benchmark.baselines", "check_benchmark_shortcuts"),
    "build_swap_manifest": ("litmus_bio.benchmark.swap_workflow", "build_swap_manifest"),
    "compute_manifest_sha256": ("litmus_bio.benchmark.swap_workflow", "compute_manifest_sha256"),
    "evaluate_paired_swap": ("litmus_bio.benchmark.swap_workflow", "evaluate_paired_swap"),
    "SWAP_ID_ALIASES": ("litmus_bio.chem.io", "SWAP_ID_ALIASES"),
    "SWAP_INCHIKEY_ALIASES": ("litmus_bio.chem.io", "SWAP_INCHIKEY_ALIASES"),
    "SWAP_SMILES_ALIASES": ("litmus_bio.chem.io", "SWAP_SMILES_ALIASES"),
    "is_sdf_path": ("litmus_bio.chem.io", "is_sdf_path"),
    "read_tabular_records": ("litmus_bio.chem.io", "read_tabular_records"),
    "validate_unique_case_insensitive_keys": (
        "litmus_bio.chem.io",
        "validate_unique_case_insensitive_keys",
    ),
    "resolve_benchmarks_dir": ("litmus_bio.config", "resolve_benchmarks_dir"),
}

# Lazy extension registrations (keep alphabetically sorted; tuple = module, attr, short help line).
_LAZY_EXTENSIONS: dict[str, tuple[str, str, str]] = {
    "audit-lit": (
        "litmus_bio.audit.literature",
        "audit_lit_cmd",
        "Audit backing literature notices, PubPeer commentary (`LITMUS_PUBPEER_DEVKEY`), and cell lines.",
    ),
    "buyability": (
        "litmus_bio.chem.catalog",
        "buyability_cmd",
        "Evaluate commercial buy-vs-make availability from PubChem Vendor XRefs and SA Score complexity.",
    ),
    "check-leakage": (
        "litmus_bio.benchmark.leakage",
        "check_leakage_cmd",
        "Audit hit lists or scored benchmarks for pre-cutoff PDB and sequence-homolog leakage.",
    ),
    "check-pose": (
        "litmus_bio.chem.pose_checks",
        "check_pose_cmd",
        "Evaluate 10-check 3D physical and stereochemical pose plausibility (zero GPU).",
    ),
    "medchem": (
        "litmus_bio.chem.medchem",
        "medchem_cmd",
        "Profile local RDKit med-chem properties, CNS-MPO, reactivity, SA score, and heuristic alerts.",
    ),
    "patents": (
        "litmus_bio.audit.patents",
        "patents_cmd",
        "Check full-corpus patent prior art via SureChEMBL and PubChem Patent XRefs (non-FTO signal).",
    ),
    "selectivity": (
        "litmus_bio.audit.selectivity",
        "selectivity_cmd",
        "Profile ChEMBL cross-target selectivity, paralog cross-reactivity, and core safety panel hits.",
    ),
}

_LAZY_BENCHMARK_SUBCOMMANDS: dict[str, str] = {
    "backends": "List registered structure-prediction backends, availability, and capabilities.",
    "run": "Run a signed swap manifest across intended and control targets with any registered backend.",
    "compare": "Compare cached raw predictions side-by-side across multiple model_version entries.",
}


def __getattr__(name: str) -> Any:
    if name == "console":
        from rich.console import Console

        value = Console()
        return globals().setdefault(name, value)
    spec = _LAZY_ATTRS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    value = getattr(importlib.import_module(mod_name), attr_name)
    return globals().setdefault(name, value)


def _lazy(name: str) -> Any:
    return globals()[name] if name in globals() else __getattr__(name)


def _completion_item_cls() -> type[Any]:
    item_cls = getattr(typer.core, "CompletionItem", None)
    if item_cls is not None:
        return item_cls
    from click.shell_completion import CompletionItem

    return CompletionItem


class _BaseLazyGroup(TyperGroup):
    _lazy_help: ClassVar[dict[str, str]] = {}

    def list_commands(self, ctx: Any) -> list[str]:
        base = super().list_commands(ctx)
        ordered = [name for name in base if name not in self._lazy_help]
        for name in self._lazy_help:
            if name not in ordered:
                ordered.append(name)
        return ordered

    def resolve_command(self, ctx: Any, args: list[str]) -> Any:
        try:
            return super().resolve_command(ctx, args)
        except Exception as exc:
            if (
                type(exc).__name__ == "UsageError"
                and getattr(self, "suggest_commands", False)
                and args
                and isinstance(getattr(exc, "message", None), str)
                and exc.message.startswith("No such command ")
            ):
                import difflib

                matches = difflib.get_close_matches(args[0], self.list_commands(ctx))
                if matches:
                    base_msg = exc.message.rsplit(". Did you mean ", 1)[0].rstrip(".")
                    suggestions = ", ".join(f"{m!r}" for m in matches)
                    exc.message = f"{base_msg}. Did you mean {suggestions}?"
            raise

    def format_commands(self, ctx: Any, formatter: Any) -> None:
        names = self.list_commands(ctx)
        if not names:
            return
        limit = formatter.width - 6 - max(len(name) for name in names)
        rows: list[tuple[str, str]] = []
        for name in names:
            if name in self.commands:
                cmd = self.commands[name]
                if cmd.hidden:
                    continue
                rows.append((name, cmd.get_short_help_str(limit)))
            else:
                help_text = self._lazy_help[name]
                rows.append((name, TyperCommand("_", help=help_text).get_short_help_str(limit)))
        if rows:
            with formatter.section("Commands"):
                formatter.write_dl(rows)

    def shell_complete(self, ctx: Any, incomplete: str) -> list[Any]:
        command_cls = next(c for c in TyperGroup.__mro__ if c.__name__ == "Command")
        item_cls = _completion_item_cls()
        results: list[Any] = []
        for name in self.list_commands(ctx):
            if not name.startswith(incomplete):
                continue
            if name in self.commands:
                cmd = self.commands[name]
                if cmd.hidden:
                    continue
                help_text = cmd.get_short_help_str()
            else:
                help_text = TyperCommand("_", help=self._lazy_help[name]).get_short_help_str()
            results.append(item_cls(name, help=help_text))
        results.extend(command_cls.shell_complete(self, ctx, incomplete))
        return results


class _LazyRootGroup(_BaseLazyGroup):
    _lazy_help: ClassVar[dict[str, str]] = {name: meta[2] for name, meta in _LAZY_EXTENSIONS.items()}

    def get_command(self, ctx: Any, cmd_name: str) -> Any:
        cmd = self.commands.get(cmd_name)
        if cmd is not None:
            return cmd
        spec = _LAZY_EXTENSIONS.get(cmd_name)
        if spec is None:
            return None
        mod_name, attr_name, _ = spec
        callback = getattr(importlib.import_module(mod_name), attr_name)
        cmd = get_command_from_info(
            CommandInfo(name=cmd_name, callback=callback),
            pretty_exceptions_short=True,
            rich_markup_mode=self.rich_markup_mode,
        )
        return self.commands.setdefault(cmd_name, cmd)


class _LazyBenchmarkGroup(_BaseLazyGroup):
    _lazy_help = _LAZY_BENCHMARK_SUBCOMMANDS

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["invoke_without_command"] = True
        super().__init__(*args, **kwargs)
        self._loaded = False

    def get_command(self, ctx: Any, cmd_name: str) -> Any:
        cmd = self.commands.get(cmd_name)
        if cmd is not None:
            return cmd
        if cmd_name not in _LAZY_BENCHMARK_SUBCOMMANDS:
            return None
        if not self._loaded:
            from litmus_bio.benchmark.runner import make_benchmark_command_group

            real_group = make_benchmark_command_group()(name=self.name or "benchmark")
            for sub_name, sub_cmd in real_group.commands.items():
                self.commands.setdefault(sub_name, sub_cmd)
            self._loaded = True
        return self.commands.get(cmd_name)


app = typer.Typer(
    name="litmus",
    help="litmus-bio: experimental provenance, contextual interference, batch hit-list triage, and benchmark shortcut linting.",
    no_args_is_help=True,
    cls=_LazyRootGroup,
    rich_markup_mode=None,
)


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
_RESERVED_SWAP_SMILES_COLS: frozenset[str] = frozenset(
    {
        "label",
        "group",
        "cluster",
        "_structure_warnings",
        "_primary_id_col",
        "_primary_smiles_col",
    }
)


@contextlib.contextmanager
def _interactive_spinner(message: str, *, as_json: bool) -> Iterator[None]:
    """Render a lightweight stderr Rich status spinner ONLY on interactive TTY runs (keeps stdout/JSON pure)."""
    if as_json or not sys.stderr.isatty():
        yield
        return
    from rich.console import Console

    err_console = Console(stderr=True)
    with err_console.status(message, spinner="dots"):
        yield


def _validate_unique_headers(headers: list[str], source_label: str) -> None:
    """Reject case-insensitive duplicate headers (e.g., both `inchikey` and `InChIKey`) fail-closed."""
    try:
        _lazy("validate_unique_case_insensitive_keys")(headers, source_label)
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


def _match_label_column(headers: list[str], label_col: str | None, s_col: str | None) -> str | None:
    if label_col is not None:
        return _match_column(headers, label_col, _LABEL_COL_ALIASES)
    candidates = [h for h in headers if h != s_col and h.strip().lower() in _LABEL_COL_ALIASES]
    if len(candidates) > 1:
        raise typer.BadParameter(f"Multiple possible label columns {candidates}. Pass --label-col.")
    return candidates[0] if candidates else None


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


def _format_ac50_um(ac50_um: float | None, standard_relation: str | None = None) -> str:
    """Format potency in uM while preserving inequality qualifiers and sub-nM precision."""
    if ac50_um is None:
        return "-"
    if ac50_um != 0.0 and abs(ac50_um) < 0.001:
        val_str = f"{ac50_um:.4g}"
    else:
        val_str = f"{ac50_um:.3f}"
    rel = str(standard_relation or "").strip()
    return f"{rel}{val_str}" if rel else val_str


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

    try:
        raw_rows, headers = _lazy("read_tabular_records")(input_path)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if _lazy("is_sdf_path")(input_path):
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
        if smiles_col is not None:
            raise typer.BadParameter(f"Specified --smiles-col {smiles_col!r} not found in {headers}.")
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


def load_target_benchmark_json(uniprot_id: str) -> dict[str, object]:
    uid = uniprot_id.upper()
    bdir = _lazy("resolve_benchmarks_dir")()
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
    audit_lit: Annotated[
        bool,
        typer.Option(
            "--audit-lit",
            help="Audit backing paper retractions, PubPeer commentary, and ICLAC cell lines.",
        ),
    ] = False,
    check_patents: Annotated[bool, typer.Option("--check-patents", help="Query SureChEMBL (sends full SMILES incl. salt) and PubChem Patent XRefs (InChIKey) for patent prior art.")] = False,
) -> None:
    """Audit experimental provenance and contextual interference for (UniProt_ID, compound)."""
    with _interactive_spinner(
        f"Fetching & caching PubChem/ChEMBL/BindingDB/RCSB provenance for {uniprot.upper()}...",
        as_json=as_json,
    ):
        result = _lazy("audit_compound_target")(
            uniprot,
            compound,
            supplied_name=supplied_name,
            include_interference=not no_interference,
            include_analogs=not no_analogs,
            include_bindingdb=not no_bindingdb,
        )
        if audit_lit:
            lit_report = _lazy("audit_literature")(
                uniprot_id=result.uniprot_id,
                evidence_items=[
                    *result.evidence_records,
                    *result.stereoisomer_or_racemate_records,
                ],
                pdb_hits=[
                    *result.pdb_cocrystals,
                    *result.stereoisomer_or_racemate_pdb_cocrystals,
                ],
            )
            result = result.model_copy(update={"literature_audit": lit_report})
        if check_patents:
            from litmus_bio.audit.patents import check_patent_prior_art

            result.patent_prior_art = check_patent_prior_art(
                result.identity,
                include_analogs=not no_analogs,
                existing_evidence=[
                    *result.evidence_records,
                    *result.stereoisomer_or_racemate_records,
                ],
            )
    if as_json:
        typer.echo(result.model_dump_json(indent=2))
        return

    from rich.panel import Panel
    from rich.table import Table

    console = _lazy("console")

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
        tbl.add_column("AC50 (uM)", no_wrap=True)
        tbl.add_column("URL")
        for r in result.evidence_records[:25]:
            tbl.add_row(
                r.source,
                r.assay_id,
                r.assay_role,
                r.relationship,
                r.outcome,
                _format_ac50_um(r.ac50_um, r.standard_relation),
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

    if result.literature_audit is not None:
        _lazy("render_literature_report_rich")(result.literature_audit, console)
    if result.patent_prior_art is not None:
        from litmus_bio.audit.patents import count_unique_pharma_patents

        pa = result.patent_prior_art
        pa_cnt = count_unique_pharma_patents(pa)
        unk_str = (
            f" | [bold]Unknown Relevance:[/bold] {pa.unknown_relevance_patent_count}"
            if pa.unknown_relevance_patent_count
            else ""
        )
        console.print(
            Panel(
                f"[bold]Status:[/bold] {pa.status} | "
                f"[bold]Pharma Patents:[/bold] {pa_cnt} | "
                f"[bold]Non-Pharma Patents:[/bold] {pa.non_pharma_patent_count}{unk_str}\n"
                f"[bold]Earliest Priority Date:[/bold] {pa.earliest_pharma_priority_date or '-'} | "
                f"[bold]Earliest Publication Date:[/bold] {pa.earliest_publication_date or '-'}\n"
                f"[bold]Top Assignees:[/bold] {', '.join(pa.top_assignees) or '-'} | "
                f"[bold]Complete:[/bold] {pa.coverage.complete}\n"
                f"[dim]{pa.disclaimer}[/dim]",
                title="Patent Prior-Art Signal (SureChEMBL & PubChem XRef)",
            )
        )

    cov = result.coverage
    console.print(
        f"[dim]CoverageManifest: complete={cov.complete} | direct_complete={cov.direct_evidence_complete} | "
        f"sources={cov.sources_searched} | AIDs={cov.pubchem_aids_checked} | ChEMBL={cov.chembl_targets_checked} | "
        f"PDB={cov.pdb_entries_checked} | failed_queries={len(cov.failed_queries)}[/dim]"
    )
    for warn in cov.warnings:
        console.print(f"[yellow]Coverage warning:[/yellow] {warn}")


def _enrich_triage_report(
    report: Any,
    *,
    include_medchem: bool,
    include_buyability: bool,
    include_selectivity: bool,
    keep_full_audit: bool,
) -> None:
    if not (include_medchem or include_buyability or include_selectivity):
        return
    import httpx

    from litmus_bio.audit.selectivity import profile_target_selectivity
    from litmus_bio.cache import LitmusCache
    from litmus_bio.chem.catalog import evaluate_buyability
    from litmus_bio.chem.identity import _parse_typed_query, resolve_chemical_identity
    from litmus_bio.chem.medchem import profile_medchem
    from litmus_bio.config import USER_AGENT

    local_cache = LitmusCache()
    needs_http = include_buyability or include_selectivity
    sess = (
        httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        if needs_http
        else None
    )
    def _record_enrichment_error(target_item: Any, stage: str, exc: ValueError) -> None:
        target_item.coverage_complete = False
        note = f"[{stage}_error: {exc}]"
        target_item.verdict_rationale = (
            f"{target_item.verdict_rationale} {note}".strip()
            if target_item.verdict_rationale
            else note
        )

    try:
        for item in report.items:
            if item.error or not (item.audit is not None or item.parent_inchikey or item.input_query):
                if not keep_full_audit:
                    item.audit = None
                continue

            ident = item.audit.identity if item.audit is not None else None
            query_str = item.input_query or item.parent_inchikey or ""

            if include_medchem:
                smi_for_mc: str | None = None
                if ident is not None:
                    smi_for_mc = ident.parent_canonical_smiles or ident.raw_smiles
                elif query_str:
                    qtype, qval = _parse_typed_query(query_str)
                    if qtype == "smiles":
                        smi_for_mc = qval
                    else:
                        if sess is None:
                            sess = httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
                        try:
                            ident = resolve_chemical_identity(
                                query_str,
                                expand_related_cids=False,
                                client=sess,
                                cache=local_cache,
                            )
                            smi_for_mc = ident.parent_canonical_smiles
                        except ValueError as exc:
                            _record_enrichment_error(item, "medchem", exc)
                if smi_for_mc:
                    try:
                        mc = profile_medchem(smi_for_mc)
                        item.sa_score = mc.sa_score
                        if item.cns_mpo is None:
                            item.cns_mpo = mc.cns_mpo.cns_mpo
                            item.bbb_tier = mc.cns_mpo.bbb_tier
                        if item.audit is not None:
                            item.audit.medchem_profile = mc
                    except ValueError as exc:
                        _record_enrichment_error(item, "medchem", exc)

            if include_buyability and (ident is not None or query_str):
                assert sess is not None
                target_q: Any = ident if ident is not None else query_str
                try:
                    buy = evaluate_buyability(target_q, client=sess, cache=local_cache)
                    item.buyability_class = buy.classification
                    if item.sa_score is None and buy.sa_score is not None:
                        item.sa_score = buy.sa_score
                    if not buy.coverage.complete:
                        item.coverage_complete = False
                    if item.audit is not None:
                        item.audit.buyability = buy
                except ValueError as exc:
                    item.buyability_class = "UNKNOWN_AVAILABILITY"
                    _record_enrichment_error(item, "buyability", exc)

            if include_selectivity and (ident is not None or query_str):
                assert sess is not None
                target_s: Any = ident if ident is not None else query_str
                try:
                    sel = profile_target_selectivity(
                        report.uniprot_id,
                        target_s,
                        client=sess,
                        cache=local_cache,
                    )
                    if sel.coverage.complete:
                        item.off_target_actives = sel.distinct_human_targets_active
                    else:
                        item.off_target_actives = None
                        item.coverage_complete = False
                    if item.audit is not None:
                        item.audit.selectivity_profile = sel
                except ValueError as exc:
                    item.off_target_actives = None
                    _record_enrichment_error(item, "selectivity", exc)

            if not keep_full_audit:
                item.audit = None
    finally:
        if sess is not None:
            sess.close()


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
    check_patents: Annotated[bool, typer.Option("--check-patents", help="Query SureChEMBL (sends full SMILES incl. salt) and PubChem Patent XRefs (InChIKey) for per-compound patent prior art.")] = False,
    medchem: Annotated[bool, typer.Option("--medchem", help="Compute local RDKit med-chem complexity / SA Score and secondary alerts.")] = False,
    buyability: Annotated[bool, typer.Option("--buyability", help="Query PubChem Vendor XRefs and classify commercial buy-vs-make availability.")] = False,
    selectivity: Annotated[bool, typer.Option("--selectivity", help="Query ChEMBL cross-target human single-protein off-target selectivity.")] = False,
) -> None:
    """Triage a CSV/TSV/SMI hit list using public services.

    Queries send compound identifiers, including structure-derived InChIKeys, to external databases.
    File labels stay local unless you select --name-col. Use only queries approved for external lookup.
    """
    parsed_rows, orig_headers = _read_triage_input_file(
        input_file, smiles_col=smiles_col, name_col=name_col
    )
    wants_enrichment = medchem or buyability or selectivity

    with _interactive_spinner(
        f"Prefetching {uniprot.upper()} target tables and triaging {len(parsed_rows)} compound(s)...",
        as_json=as_json,
    ):
        report = _lazy("triage_compound_batch")(
            uniprot,
            parsed_rows,
            include_interference=not no_interference,
            include_analogs=not no_analogs,
            include_bindingdb=not no_bindingdb,
            include_cns_mpo=(cns_mpo or medchem),
            include_full_audit=(html_file is not None or wants_enrichment or check_patents),
        )
        initially_complete_ids = (
            {id(it) for it in report.items if it.coverage_complete}
            if (wants_enrichment or check_patents)
            else set()
        )
        if wants_enrichment:
            _enrich_triage_report(
                report,
                include_medchem=medchem,
                include_buyability=buyability,
                include_selectivity=selectivity,
                keep_full_audit=(html_file is not None or check_patents),
            )
        if check_patents:
            from litmus_bio.audit.patents import (
                check_patent_prior_art,
                count_unique_pharma_patents,
            )

            patent_flagged = 0
            for item in report.items:
                if not item.input_query:
                    item.patent_status = "INCOMPLETE_COVERAGE"
                    item.patent_hits_count = None
                    item.coverage_complete = False
                    if html_file is None:
                        item.audit = None
                    continue
                try:
                    if item.audit is not None:
                        pat_rep = check_patent_prior_art(
                            item.audit.identity,
                            include_analogs=not no_analogs,
                            existing_evidence=[
                                *item.audit.evidence_records,
                                *item.audit.stereoisomer_or_racemate_records,
                            ],
                        )
                        if html_file is not None:
                            item.audit.patent_prior_art = pat_rep
                    else:
                        pat_rep = check_patent_prior_art(
                            item.input_query,
                            include_analogs=not no_analogs,
                        )
                    item.patent_status = pat_rep.status
                    pat_cnt = count_unique_pharma_patents(pat_rep)
                    pat_incomplete = (not pat_rep.coverage.complete) or (
                        pat_rep.status == "INCOMPLETE_COVERAGE"
                    )
                    if pat_incomplete:
                        item.coverage_complete = False
                    if pat_incomplete and pat_cnt == 0:
                        item.patent_hits_count = None
                    else:
                        item.patent_hits_count = pat_cnt
                        if pat_cnt > 0:
                            patent_flagged += 1
                except ValueError:
                    item.patent_status = "INCOMPLETE_COVERAGE"
                    item.patent_hits_count = None
                    item.coverage_complete = False
                finally:
                    if html_file is None:
                        item.audit = None
            report.rollup["patent_prior_art_flagged"] = patent_flagged

        if wants_enrichment or check_patents:
            newly_incomplete = sum(
                1
                for it in report.items
                if id(it) in initially_complete_ids and not it.coverage_complete
            )
            if newly_incomplete:
                report.rollup["incomplete_coverage"] = (
                    int(report.rollup.get("incomplete_coverage", 0)) + newly_incomplete
                )

    show_cns_cols = cns_mpo or medchem
    show_sa_col = medchem or buyability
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
            *(["litmus_cns_mpo", "litmus_bbb_tier"] if show_cns_cols else []),
            *(["litmus_sa_score"] if show_sa_col else []),
            *(["litmus_buyability_class"] if buyability else []),
            *(["litmus_off_target_actives"] if selectivity else []),
            *(["litmus_patent_status", "litmus_patent_hits_count"] if check_patents else []),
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
                if show_cns_cols:
                    row_updates["litmus_cns_mpo"] = "" if item.cns_mpo is None else f"{item.cns_mpo:.3f}"
                    row_updates["litmus_bbb_tier"] = item.bbb_tier or ""
                if show_sa_col:
                    row_updates["litmus_sa_score"] = "" if item.sa_score is None else f"{item.sa_score:.3f}"
                if buyability:
                    row_updates["litmus_buyability_class"] = item.buyability_class or ""
                if selectivity:
                    row_updates["litmus_off_target_actives"] = (
                        "" if item.off_target_actives is None else item.off_target_actives
                    )
                if check_patents:
                    row_updates["litmus_patent_status"] = item.patent_status or ""
                    row_updates["litmus_patent_hits_count"] = (
                        "" if item.patent_hits_count is None else item.patent_hits_count
                    )
                out_row.update(row_updates)
                writer.writerow(out_row)

    if html_file is not None:
        _lazy("render_triage_html_report")(report, output_path=html_file)

    if as_json:
        for item in report.items:
            item.audit = None
        typer.echo(report.model_dump_json(indent=2))
        return

    from rich.panel import Panel
    from rich.table import Table

    console = _lazy("console")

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
            + (
                f" | [bold red]Patent Prior-Art Flagged:[/bold red] {r.get('patent_prior_art_flagged', 0)}"
                if check_patents
                else ""
            )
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
    if show_cns_cols:
        tbl.add_column("CNS MPO", justify="right")
    if show_sa_col:
        tbl.add_column("SA", justify="right")
    if buyability:
        tbl.add_column("Buyability")
    if selectivity:
        tbl.add_column("Off-Targets", justify="right")
    if check_patents:
        tbl.add_column("Patents", justify="right")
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
        if show_cns_cols:
            row_cells.append(
                f"{item.cns_mpo:.2f} ({item.bbb_tier})" if item.cns_mpo is not None and item.bbb_tier else "-"
            )
        if show_sa_col:
            row_cells.append(f"{item.sa_score:.2f}" if item.sa_score is not None else "-")
        if buyability:
            row_cells.append(item.buyability_class or "-")
        if selectivity:
            row_cells.append(str(item.off_target_actives) if item.off_target_actives is not None else "-")
        if check_patents:
            row_cells.append(
                f"{item.patent_hits_count} ({item.patent_status})"
                if item.patent_hits_count is not None and item.patent_status
                else (item.patent_status or "-")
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
    doi_col: Annotated[
        str | None,
        typer.Option("--doi-col", help="Optional DOI column name for --check-lit (auto-detected if omitted)."),
    ] = None,
    pmid_col: Annotated[
        str | None,
        typer.Option("--pmid-col", help="Optional PMID column name for --check-lit (auto-detected if omitted)."),
    ] = None,
    check_lit: Annotated[
        bool,
        typer.Option(
            "--check-lit",
            help="Audit backing DOIs/PMIDs in benchmark rows for retractions and PubPeer commentary.",
        ),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON diagnostic report to stdout.")] = False,
) -> None:
    """Lint an active/inactive benchmark CSV for property imbalances and protein-blind ECFP4 shortcuts (zero GPU)."""
    if not input_file.is_file():
        raise typer.BadParameter(f"Input file not found: {input_file}")

    try:
        raw_rows, headers = _lazy("read_tabular_records")(input_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(input_file))
    if _lazy("is_sdf_path")(input_file) and smiles_col is None:
        s_col = "smiles"
    else:
        s_col = _match_column(headers, smiles_col, ("smiles", "canonical_smiles", "isomeric_smiles"))
    l_col = _match_label_column(headers, label_col, s_col)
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

    d_col = (
        _match_column(headers, doi_col, ("doi", "dois", "reference_doi", "paper_doi"))
        if (check_lit or doi_col)
        else None
    )
    p_col = (
        _match_column(headers, pmid_col, ("pmid", "pmids", "pubmed_id"))
        if (check_lit or pmid_col)
        else None
    )
    if doi_col and d_col is None:
        raise typer.BadParameter(f"Specified --doi-col {doi_col!r} not found in {headers}.")
    if pmid_col and p_col is None:
        raise typer.BadParameter(f"Specified --pmid-col {pmid_col!r} not found in {headers}.")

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
        if d_col and str(raw_row.get(d_col) or "").strip():
            rec["doi"] = str(raw_row.get(d_col) or "").strip()
        if p_col and str(raw_row.get(p_col) or "").strip():
            rec["pmid"] = str(raw_row.get(p_col) or "").strip()
        rows.append(rec)

    with _interactive_spinner(
        f"Evaluating property nulls, scaffold-CV ECFP4, and protein-blind shortcuts on {len(rows)} compounds...",
        as_json=as_json,
    ):
        try:
            if check_lit:
                report = _lazy("check_benchmark_shortcuts")(rows, check_literature=True)
            else:
                report = _lazy("check_benchmark_shortcuts")(rows)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    from rich.panel import Panel
    from rich.table import Table

    console = _lazy("console")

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
        prof = _lazy("profile_assay_interference")(compound)
    if as_json:
        typer.echo(prof.model_dump_json(indent=2))
        return
    console = _lazy("console")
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
        hits, cov = _lazy("find_tested_analogs")(uniprot, compound, min_tanimoto=min_tanimoto)
    if as_json:
        typer.echo(
            json.dumps(
                {"analogs": [h.model_dump() for h in hits], "coverage": cov.model_dump()},
                indent=2,
            )
        )
        return
    console = _lazy("console")
    console.print(f"Found {len(hits)} tested analog(s) for {uniprot} (Tanimoto >= {min_tanimoto}):")
    for h in hits:
        console.print(f"  {h.identifier:16s} | Tanimoto={h.tanimoto:.3f} | {h.outcome} | AC50={h.ac50_um} uM | {h.url}")


@app.command("benchmark", cls=_LazyBenchmarkGroup)
def benchmark_cmd(
    ctx: typer.Context,
    uniprot: Annotated[str | None, typer.Option("--uniprot", "-u", help="Human UniProt accession.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Inspect a stored 3-regime benchmark, or run subcommands (`backends`, `run`, `compare`)."""
    if ctx.invoked_subcommand is not None:
        return
    if not uniprot:
        raise typer.BadParameter(
            "Provide '--uniprot' / '-u' to inspect a stored target benchmark, "
            "or invoke a subcommand (`backends`, `run`, `compare`)."
        )
    data = load_target_benchmark_json(uniprot)
    if as_json:
        typer.echo(json.dumps(data, indent=2))
        return
    _lazy("console").print_json(data=data)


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
        raw_rows, headers = _lazy("read_tabular_records")(input_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(input_file))
    swap_smiles_aliases = _lazy("SWAP_SMILES_ALIASES")
    swap_inchikey_aliases = _lazy("SWAP_INCHIKEY_ALIASES")
    swap_id_aliases = _lazy("SWAP_ID_ALIASES")
    reserved_swap_id_cols: frozenset[str] = frozenset(
        {
            *(a.lower() for a in swap_smiles_aliases),
            *(a.lower() for a in swap_inchikey_aliases),
            "label",
            "group",
            "cluster",
            "score_intended",
            "score_control",
            "pose_intended",
            "pose_control",
            "affinity_intended",
            "affinity_control",
            "source_row_intended",
            "source_row_control",
            "_structure_warnings",
            "_primary_id_col",
            "_primary_smiles_col",
        }
    )
    if _lazy("is_sdf_path")(input_file) and smiles_col is None:
        # 3D/molblock SMILES is always authoritative for SDF/SDF.GZ inputs!
        s_col = "smiles"
    else:
        s_col = _match_column(headers, smiles_col, swap_smiles_aliases)
    l_col = _match_label_column(headers, label_col, s_col)
    if s_col is None:
        if smiles_col is not None:
            raise typer.BadParameter(f"Specified --smiles-col {smiles_col!r} not found in {headers}.")
        raise typer.BadParameter(f"Could not find SMILES column in {headers}; pass --smiles-col.")
    if l_col is None:
        if label_col is not None:
            raise typer.BadParameter(f"Specified --label-col {label_col!r} not found in {headers}.")
        raise typer.BadParameter(f"Could not find label column in {headers}; pass --label-col.")
    if s_col.strip().lower() == l_col.strip().lower():
        raise typer.BadParameter(
            f"SMILES column {s_col!r} and label column {l_col!r} must refer to distinct columns."
        )
    if smiles_col is not None and s_col.strip().lower() in _RESERVED_SWAP_SMILES_COLS:
        raise typer.BadParameter(
            f"Specified --smiles-col {smiles_col!r} refers to a reserved non-SMILES column."
        )
    i_col = _match_column(headers, id_col, swap_id_aliases)
    if id_col is not None and i_col is None:
        raise typer.BadParameter(f"Specified --id-col {id_col!r} not found in {headers}.")
    if id_col is not None and i_col is not None and (
        i_col.strip().lower() in reserved_swap_id_cols
        or i_col.strip().lower() == s_col.strip().lower()
    ):
        raise typer.BadParameter(
            f"Specified --id-col {id_col!r} refers to a reserved non-identifier column."
        )
    g_col = _match_column(headers, group_col, ("group", "sub_arm", "cluster", "source")) if group_col else None
    if group_col is not None and g_col is None:
        raise typer.BadParameter(f"Specified --group-col {group_col!r} not found in {headers}.")
    if g_col is not None and not any(str(r.get(g_col) or "").strip() for r in raw_rows):
        raise typer.BadParameter(f"Selected --group-col {g_col!r} has no populated rows.")
    rows: list[dict[str, Any]] = []
    sdf_structure_warnings: list[str] = []
    for idx, raw_row in enumerate(raw_rows, 1):
        try:
            lbl = _parse_binary_label(raw_row.get(l_col))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if raw_row.get("_structure_warnings"):
            sdf_structure_warnings.append(f"row_{idx}: {raw_row['_structure_warnings']}")
        # Preserve ALL recognized identifier & structure columns verbatim so `build_swap_manifest`
        # validates secondary InChIKey/SMILES columns and persists every ID type without clobbering.
        rec: dict[str, Any] = {
            k: v
            for k, v in raw_row.items()
            if k.strip().lower() not in _RESERVED_SWAP_SMILES_COLS
        }
        rec["label"] = lbl
        if smiles_col is not None:
            rec["_primary_smiles_col"] = s_col
        if id_col is not None and i_col is not None:
            rec["_primary_id_col"] = i_col
        if g_col and str(raw_row.get(g_col) or "").strip():
            rec["group"] = str(raw_row.get(g_col)).strip()
        rows.append(rec)

    if not as_json and sys.stderr.isatty():
        from rich.markup import escape as escape_markup

        spinner_msg = (
            f"Running swap-plan preflight checks "
            f"({escape_markup(intended_uniprot.upper())} vs {escape_markup(control_uniprot.upper())})..."
        )
    else:
        spinner_msg = ""
    with _interactive_spinner(spinner_msg, as_json=as_json):
        try:
            manifest = _lazy("build_swap_manifest")(
                rows,
                intended_uniprot=intended_uniprot,
                control_uniprot=control_uniprot,
                intended_cofactors=intended_cofactor,
                control_cofactors=control_cofactor,
                check_pdb_leakage=not skip_pdb_check,
                check_reciprocal_provenance=not skip_reciprocal_check,
                include_bindingdb=not no_bindingdb,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    if sdf_structure_warnings:
        manifest.setdefault("warnings", []).append(
            f"{len(sdf_structure_warnings)} SDF row(s) had SD structure tags disagreeing with molblock; "
            "kept authoritative molblock structures."
        )
        manifest["manifest_sha256"] = _lazy("compute_manifest_sha256")(manifest)

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(json.dumps(manifest, indent=2))
        return

    from rich.markup import escape as escape_markup
    from rich.panel import Panel

    console = _lazy("console")

    status = manifest["status"]
    color = "green" if status == "APPROVED_FOR_FOLDING" else "bold red"
    c = manifest["counts"]
    sc_runs = ", ".join(manifest.get("shortcut_checks_run") or []) or "none"
    console.print(
        Panel(
            f"[bold]Status:[/bold] [{color}]{escape_markup(str(status))}[/{color}]\n"
            f"[bold]Intended:[/bold] {escape_markup(intended_uniprot.upper())} | "
            f"[bold]Control:[/bold] {escape_markup(control_uniprot.upper())}\n"
            f"[bold]Candidates:[/bold] {c['n_clean']} clean ({c['n_pos']} pos / {c['n_neg']} neg) | "
            f"[bold]Close-Analog Pairs:[/bold] {c['n_close_analog_pairs']}\n"
            f"[bold]PDB Leakage Flagged:[/bold] {c['n_pdb_leakage_flagged']} | "
            f"[bold]Dual-Actives:[/bold] {c['n_dual_actives']}\n"
            f"[bold]Control Verdicts:[/bold] {c.get('n_control_confirmed_inactive', 0)} inactive / "
            f"{c.get('n_control_untested', 0)} untested / "
            f"{c.get('n_control_unresolved', 0)} unresolved\n"
            f"[bold]Shortcut Checks Run:[/bold] {escape_markup(sc_runs)} | "
            f"[bold]Missing Group:[/bold] {c.get('n_missing_group', 0)}\n"
            f"[bold]SHA-256:[/bold] {escape_markup(str(manifest.get('manifest_sha256') or '')[:16])}"
            + (f"\n[dim]Wrote manifest: {escape_markup(str(output_file))}[/dim]" if output_file else ""),
            title="litmus-bio Swap Plan Preflight",
        )
    )
    for warn in manifest.get("warnings") or []:
        console.print(f"[yellow]WARN:[/yellow] {escape_markup(str(warn))}", markup=True)
    for reason in manifest.get("hold_reasons") or []:
        console.print(f"[red]HOLD:[/red] {escape_markup(str(reason))}", markup=True)


@app.command("score-swap")
def score_swap_cmd(
    manifest_file: Annotated[Path, typer.Option("--manifest", "-m", help="Signed swap_manifest.json from `litmus swap-plan`.")],
    predictions_file: Annotated[Path, typer.Option("--predictions", "-p", help="Predictions table (.csv, .tsv, .sdf, .parquet) with score_intended and score_control.")],
    score_intended_col: Annotated[str, typer.Option("--score-intended-col", help="Intended target score column name.")] = "score_intended",
    score_control_col: Annotated[str, typer.Option("--score-control-col", help="Control target score column name.")] = "score_control",
    higher_is_better: Annotated[bool, typer.Option("--higher-is-better/--lower-is-better", help="Score direction (use --lower-is-better for Vina kcal/mol energies).")] = True,
    calibration_decoys: Annotated[Path | None, typer.Option("--calibration-decoys", help="Independent out-of-sample decoy table (n >= 50 recommended) for Emp_p90/Emp_p95 and Z calibration.")] = None,
    noise_floor_cutoff: Annotated[float, typer.Option("--noise-floor-cutoff", help="Noise-floor probability cutoff triggering paralog scale-invariance warnings.")] = 0.25,
    affinity_intended_col: Annotated[str | None, typer.Option("--affinity-intended-col", help="Optional continuous affinity_pred_value column for intended target.")] = None,
    affinity_control_col: Annotated[str | None, typer.Option("--affinity-control-col", help="Optional continuous affinity_pred_value column for control target.")] = None,
    allow_exploratory: Annotated[bool, typer.Option("--allow-exploratory", help="Allow scoring ON_HOLD manifests or partial prediction subsets (marks output EXPLORATORY).")] = False,
    output_file: Annotated[Path | None, typer.Option("--output", "-o", help="Optional JSON path to save swap evaluation report.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit strict JSON evaluation report to stdout.")] = False,
) -> None:
    """Evaluate paired intended-vs-control 3D model predictions (Boltz-2, Chai-1, GNINA, Vina, AF3)."""
    if (affinity_intended_col is None) != (affinity_control_col is None):
        raise typer.BadParameter("Provide both --affinity-intended-col and --affinity-control-col together.")

    try:
        raw_preds, headers = _lazy("read_tabular_records")(predictions_file)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _validate_unique_headers(headers, str(predictions_file))
    si_col = _match_column(headers, score_intended_col, (score_intended_col,))
    sc_col = _match_column(headers, score_control_col, (score_control_col,))
    if si_col is None or sc_col is None:
        raise typer.BadParameter(
            f"Predictions file must contain {score_intended_col!r} and {score_control_col!r} (found: {headers})."
        )
    if si_col == sc_col:
        raise typer.BadParameter("--score-intended-col and --score-control-col must refer to distinct columns.")
    hib_int = hib_ctrl = higher_is_better
    if (si_col, sc_col) == ("score_intended", "score_control"):
        def read_direction(field: str) -> bool:
            values = {str(r.get(field) or "").strip() for r in raw_preds}
            if len(values) != 1 or not values <= {"higher_is_better", "lower_is_better"}:
                raise typer.BadParameter(f"Missing or inconsistent exported direction in {field}.")
            return values == {"higher_is_better"}

        if "_litmus_direction_intended" in headers or "_litmus_direction_control" in headers:
            hib_int = read_direction("_litmus_direction_intended")
            hib_ctrl = read_direction("_litmus_direction_control")
    ai_col: str | None = None
    ac_col: str | None = None
    if affinity_intended_col is not None and affinity_control_col is not None:
        ai_col = _match_column(headers, affinity_intended_col, (affinity_intended_col,))
        ac_col = _match_column(headers, affinity_control_col, (affinity_control_col,))
        if ai_col is None or ac_col is None:
            raise typer.BadParameter(
                f"Predictions file must contain {affinity_intended_col!r} and "
                f"{affinity_control_col!r} (found: {headers})."
            )
        if ai_col == ac_col:
            raise typer.BadParameter(
                "--affinity-intended-col and --affinity-control-col must refer to distinct columns."
            )

    eval_ai_col: str | None = ai_col
    eval_ac_col: str | None = ac_col
    remap_aff_cols: dict[str, str] = {}
    if ai_col is not None and ac_col is not None:
        used_lower = {h.strip().lower() for h in headers}

        def _make_temp_col(base: str) -> str:
            cand = base
            idx = 1
            while cand.lower() in used_lower:
                idx += 1
                cand = f"{base}_{idx}"
            used_lower.add(cand.lower())
            return cand

        if ai_col.strip().lower() in ("score_intended", "score_control"):
            eval_ai_col = _make_temp_col("__litmus_cli_affinity_intended__")
            remap_aff_cols[eval_ai_col] = ai_col
        if ac_col.strip().lower() in ("score_intended", "score_control"):
            eval_ac_col = _make_temp_col("__litmus_cli_affinity_control__")
            remap_aff_cols[eval_ac_col] = ac_col

    preds: list[dict[str, Any]] = []
    for raw_row in raw_preds:
        # Preserve ALL recognized identifier & structure columns verbatim so CLI `score-swap`
        # enforces the exact same shared schema and contradiction checks as SDK `evaluate_paired_swap`!
        ai_val = raw_row.get(ai_col) if ai_col is not None else None
        ac_val = raw_row.get(ac_col) if ac_col is not None else None
        norm_row: dict[str, Any] = {
            k: v
            for k, v in raw_row.items()
            if k.strip().lower() not in ("score_intended", "score_control")
        }
        norm_row["score_intended"] = raw_row.get(si_col)
        norm_row["score_control"] = raw_row.get(sc_col)
        if eval_ai_col is not None and eval_ai_col != ai_col:
            norm_row[eval_ai_col] = ai_val
        if eval_ac_col is not None and eval_ac_col != ac_col:
            norm_row[eval_ac_col] = ac_val
        preds.append(norm_row)

    decoy_rows: list[dict[str, Any]] | None = None
    if calibration_decoys is not None:
        try:
            raw_decoys, dec_headers = _lazy("read_tabular_records")(calibration_decoys)
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        _validate_unique_headers(dec_headers, str(calibration_decoys))
        dsi_col = _match_column(
            dec_headers, None, (score_intended_col.strip(), "score_intended", "score")
        )
        dsc_col = _match_column(dec_headers, None, (score_control_col.strip(), "score_control"))
        if dsc_col is not None and dsi_col is not None and dsc_col == dsi_col:
            dsc_col = _match_column(
                [h for h in dec_headers if h != dsi_col], None, ("score_control",)
            )
        decoy_rows = []
        for d_raw in raw_decoys:
            d_norm: dict[str, Any] = {
                k: v
                for k, v in d_raw.items()
                if k.strip().lower() not in ("score_intended", "score_control")
            }
            if dsi_col is not None:
                d_norm["score_intended"] = d_raw.get(dsi_col)
            if dsc_col is not None:
                d_norm["score_control"] = d_raw.get(dsc_col)
            decoy_rows.append(d_norm)

    try:
        report = _lazy("evaluate_paired_swap")(
            manifest_file,
            preds,
            higher_is_better=hib_int,
            higher_is_better_control=hib_ctrl,
            calibration_decoys=decoy_rows,
            noise_floor_cutoff=noise_floor_cutoff,
            affinity_intended_col=eval_ai_col,
            affinity_control_col=eval_ac_col,
            allow_exploratory=allow_exploratory,
        )
    except ValueError as exc:
        msg = str(exc)
        for tmp_key, orig_key in remap_aff_cols.items():
            msg = msg.replace(tmp_key, orig_key)
        raise typer.BadParameter(msg) from exc

    if remap_aff_cols and isinstance(report.get("continuous_affinity_comparison"), dict):
        report["continuous_affinity_comparison"]["affinity_intended_col"] = ai_col
        report["continuous_affinity_comparison"]["affinity_control_col"] = ac_col

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if as_json:
        typer.echo(json.dumps(report, indent=2))
        return

    from rich.markup import escape as escape_markup
    from rich.panel import Panel
    from rich.table import Table

    console = _lazy("console")

    ia = report["intended_roc_auc"]
    ca = report["control_roc_auc"]
    da = report["paired_delta_auc"]
    cnts = report["counts"]
    n_matched = cnts["n_matched"]
    n_manifest = cnts.get("n_manifest", n_matched + cnts.get("n_missing", 0))
    expl_banner = ""
    if report.get("exploratory_only"):
        expl_banner = (
            f"[bold yellow][EXPLORATORY / {escape_markup(str(report['manifest_status']))} — Matched {n_matched}/{n_manifest}][/bold yellow]\n"
        )
        for hr in report.get("hold_reasons") or []:
            expl_banner += f"[yellow]HOLD: {escape_markup(str(hr))}[/yellow]\n"
    console.print(
        Panel(
            f"{expl_banner}"
            f"[bold]Intended ({escape_markup(str(report['intended_uniprot']))}) ROC-AUC:[/bold] {ia['estimate']} [{ia['ci_low']}, {ia['ci_high']}]\n"
            f"[bold]Control ({escape_markup(str(report['control_uniprot']))}) ROC-AUC:[/bold] {ca['estimate']} [{ca['ci_low']}, {ca['ci_high']}]\n"
            f"[bold]Paired ΔAUC:[/bold] {da['delta_a_minus_b']} [{da['ci_low']}, {da['ci_high']}] "
            f"(boot p={da['p_value_two_sided']}, perm p={report['paired_permutation_p_value']})\n"
            f"[bold]Direction:[/bold] {escape_markup(str(report['score_direction']))} | [bold]Matched:[/bold] {n_matched}/{n_manifest} | "
            f"[bold]SAR Regime:[/bold] {escape_markup(str(report.get('sar_regime_advisory')))}",
            title="litmus-bio Model-Agnostic Swap Score",
        )
    )
    cal = report["calibration_table"]
    cal_mode = escape_markup(str(cal.get("calibration_mode", "in_sample_panel_diagnostic")))
    cal_tbl = Table(title=f"Target Score Calibration Table ({cal_mode})")
    cal_tbl.add_column("Type")
    cal_tbl.add_column("Rule")
    cal_tbl.add_column("Raw Cutoff", justify="right")
    cal_tbl.add_column("TP / Pos", justify="right")
    cal_tbl.add_column("TPR [95% CI]", justify="right")
    cal_tbl.add_column("FP / Ref", justify="right")
    all_cal_rows = (
        cal["fixed_thresholds"]
        + cal["z_calibrated_thresholds"]
        + list(cal.get("empirical_quantile_thresholds") or [])
    )
    for row in all_cal_rows:
        cutoff = row.get("raw_cutoff") if row["threshold_type"] == "fixed" else row.get("implied_raw_cutoff")
        tpr = row.get("tpr")
        tp_surv = row.get("tp_surviving")
        fp_pass = row.get("fp_passing")
        cutoff_str = "-" if cutoff is None else str(cutoff)
        tp_str = "-" if tp_surv is None else f"{tp_surv}/{row['n_pos']}"
        tpr_str = (
            "-"
            if not isinstance(tpr, dict) or tpr.get("rate") is None
            else f"{tpr['rate']:.3f} [{tpr['ci_low']:.3f}, {tpr['ci_high']:.3f}]"
        )
        fp_str = "-" if fp_pass is None else f"{fp_pass}/{row['n_neg']}"
        cal_tbl.add_row(
            escape_markup(str(row["threshold_type"])),
            escape_markup(str(row["rule"])),
            cutoff_str,
            tp_str,
            tpr_str,
            fp_str,
        )
    console.print(cal_tbl)
    if cal.get("calibration_note"):
        console.print(f"[dim]{escape_markup(str(cal['calibration_note']))}[/dim]")
    for ew in report.get("evaluation_warnings") or []:
        console.print(f"[yellow]ADVISORY:[/yellow] {escape_markup(str(ew))}", markup=True)
    for mw in report.get("manifest_warnings") or []:
        console.print(f"[yellow]WARNING:[/yellow] {escape_markup(str(mw))}", markup=True)


def register_extension(
    *,
    name: str,
    command: Callable[..., Any] | None = None,
    sub_app: typer.Typer | None = None,
    help: str | None = None,
    target_app: typer.Typer = app,
) -> None:
    """Register a single command or Typer sub-app on the root CLI without shadowing."""
    normalized = name.strip()
    if not normalized:
        raise ValueError("Extension command name must be non-empty.")
    if (command is None) == (sub_app is None):
        raise ValueError("Specify exactly one of `command` or `sub_app`.")

    existing_commands = {
        cmd.name or (cmd.callback.__name__.replace("_", "-") if cmd.callback else "")
        for cmd in target_app.registered_commands
    }
    existing_groups = {grp.name or "" for grp in target_app.registered_groups}
    if (
        normalized in existing_commands
        or normalized in existing_groups
        or (target_app is app and normalized in _LAZY_EXTENSIONS)
    ):
        raise ValueError(f"CLI command or group {normalized!r} is already registered.")

    if sub_app is not None:
        if help is not None:
            target_app.add_typer(sub_app, name=normalized, help=help)
        else:
            target_app.add_typer(sub_app, name=normalized)
        return
    if help is not None:
        target_app.command(name=normalized, help=help)(command)
    else:
        target_app.command(name=normalized)(command)


# Built-in extension commands (audit-lit, buyability, check-leakage, check-pose, medchem,
# patents, selectivity) are registered lazily via `_LAZY_EXTENSIONS` and `_LazyRootGroup`.


if __name__ == "__main__":
    app()
