"""Zero-GPU external score and 3D pose import backend reusing canonical ``chem.io`` parsers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem, rdBase

from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    PredictionRequest,
    PredictionResult,
    ScoreDirection,
    normalize_score_direction,
)
from litmus_bio.chem.hygiene import classify_mixture_fragments, standardize_single_api_parent
from litmus_bio.chem.io import (
    SWAP_ID_ALIASES,
    SWAP_INCHIKEY_ALIASES,
    SWAP_SMILES_ALIASES,
    extract_swap_identifiers,
    read_tabular_records,
    validate_unique_case_insensitive_keys,
)

_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_ALLOWED_POSE_SUFFIXES = (".cif", ".mmcif", ".pdb", ".sdf", ".sdf.gz")
_TARGET_COLUMNS: tuple[str, ...] = ("target_slug", "target", "uniprot_id", "target_hash")
_STRICT_TYPED_ID_COLS: frozenset[str] = frozenset(
    {"id", "cid", "compound_id", "mol_id", "molecule_id", "chembl_id", "sample_id"}
)
_PAIRED_ROW_RESERVED_COLS: frozenset[str] = frozenset(
    {
        "inchikey",
        "smiles",
        "score_intended",
        "score_control",
        "pose_intended",
        "pose_control",
        "affinity_intended",
        "affinity_control",
        "source_row_intended",
        "source_row_control",
    }
)
_NON_METRIC_COLS: frozenset[str] = frozenset(
    {
        *(a.lower() for a in SWAP_ID_ALIASES),
        *(a.lower() for a in SWAP_INCHIKEY_ALIASES),
        *(a.lower() for a in SWAP_SMILES_ALIASES),
        *_TARGET_COLUMNS,
        "pose_path",
        "label",
        "active",
        "group",
        "cluster",
        "_structure_warnings",
    }
)


_RESERVED_EXTERNAL_CUSTOM_ID_COLS: frozenset[str] = frozenset(
    {
        *(a.lower() for a in SWAP_INCHIKEY_ALIASES),
        *(a.lower() for a in SWAP_SMILES_ALIASES),
        *_TARGET_COLUMNS,
        *_PAIRED_ROW_RESERVED_COLS,
        "pose_path",
        "label",
        "active",
        "group",
        "cluster",
        "score",
        "_structure_warnings",
        "_primary_id_col",
        "_primary_smiles_col",
    }
)


def validate_single_compound_smiles(
    smiles: str, *, row_label: str, col_name: str
) -> tuple[str, str, tuple[str, ...]]:
    """Validate and standardize a single-compound SMILES column, rejecting invalid or mixture entries."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"{row_label} has invalid SMILES in {col_name!r}: {smiles!r}.")
    fc = classify_mixture_fragments(smiles)
    if (
        fc.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE")
        or not fc.parent_inchikey
        or not fc.parent_canonical_smiles
    ):
        raise ValueError(
            f"{row_label} has disallowed {fc.kind} or missing parent_inchikey in {col_name!r}: {smiles!r}."
        )
    return fc.parent_canonical_smiles, fc.parent_inchikey.upper(), tuple(fc.enhanced_stereo_groups)


def _normalize_typed_ids(fields: Sequence[tuple[str, str]], row_label: str) -> dict[str, str]:
    """Normalize recognized identifier columns, unifying ``pubchem_cid`` under ``cid``."""
    out: dict[str, str] = {}
    for col, raw in fields:
        key = str(col).strip().lower()
        if key == "pubchem_cid":
            key = "cid"
        val = "" if raw is None else str(raw).strip()
        if not key or not val:
            continue
        if key in out and out[key] != val:
            raise ValueError(f"{row_label} has contradictory identifiers for {key!r}: {out[key]!r} vs {val!r}.")
        out[key] = val
    return out


@dataclass(frozen=True)
class _ImportedRecord:
    inchikey: str
    canonical_smiles: str | None
    target_key: str
    primary_score: float
    scores: dict[str, float]
    pose_path: Path | None
    raw_row: dict[str, Any]
    enhanced_stereo_groups: tuple[str, ...] = ()
    row_number: int = 0
    target_fields: dict[str, str] = field(default_factory=dict)
    id_fields: dict[str, str] = field(default_factory=dict)


def _parse_finite_metric(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("true", "false", "nan", "inf", "-inf", "+inf", "none", "na", "n/a"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _tokenize_smi_whitespace_line(
    line: str,
    *,
    input_path: Path,
    row_num: int,
    cxsmiles_after_col: int | None = 0,
) -> list[str]:
    """Tokenize a whitespace-delimited ``.smi`` row while keeping CXSMILES ``|...|`` attached to its SMILES."""
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        if line[i] == "|":
            end = line.find("|", i + 1)
            if end == -1:
                raise ValueError(
                    f"Unterminated CXSMILES block in {input_path} on line {row_num}."
                )
            if not tokens:
                raise ValueError(
                    f"Malformed leading CXSMILES block without SMILES in {input_path} on line {row_num}."
                )
            if cxsmiles_after_col is not None and len(tokens) - 1 != cxsmiles_after_col:
                raise ValueError(
                    f"Misplaced CXSMILES block after column {len(tokens)} in {input_path} on line {row_num}."
                )
            if "|" in tokens[-1]:
                raise ValueError(
                    f"Duplicate CXSMILES block in {input_path} on line {row_num}."
                )
            tokens[-1] = f"{tokens[-1]} {line[i : end + 1]}"
            i = end + 1
            if i < n and not line[i].isspace():
                raise ValueError(
                    f"Malformed CXSMILES block delimiter in {input_path} on line {row_num}."
                )
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _split_smi_tab_line(
    line: str, *, input_path: Path, row_num: int
) -> list[str]:
    """Split a raw tab-delimited ``.smi`` row without collapsing empty cells, merging CXSMILES ``|...|`` cells."""
    parts: list[str] = []
    for raw_cell in line.split("\t"):
        cell = raw_cell.strip()
        if cell.startswith("|"):
            end = cell.find("|", 1)
            if end == -1:
                raise ValueError(
                    f"Unterminated CXSMILES block in {input_path} on line {row_num}."
                )
            if end != len(cell) - 1:
                raise ValueError(
                    f"Malformed CXSMILES block delimiter in {input_path} on line {row_num}."
                )
            if not parts or not parts[0]:
                raise ValueError(
                    f"Malformed leading CXSMILES block without SMILES in {input_path} on line {row_num}."
                )
            if len(parts) != 1:
                raise ValueError(
                    f"Misplaced CXSMILES block after column {len(parts)} in {input_path} on line {row_num}."
                )
            if "|" in parts[0]:
                raise ValueError(
                    f"Duplicate CXSMILES block in {input_path} on line {row_num}."
                )
            parts[0] = f"{parts[0]} {cell}"
        elif not parts:
            if not cell:
                parts.append("")
            else:
                parts.extend(
                    _tokenize_smi_whitespace_line(
                        cell, input_path=input_path, row_num=row_num, cxsmiles_after_col=0
                    )
                )
        else:
            parts.append(cell)
    return parts


def _read_smi_score_records(
    input_path: Path, *, primary_score_col: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse headered or whitespace-delimited ``.smi`` files while preserving CXSMILES ``|...|`` blocks."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_lines = [
        ln.rstrip("\r\n")
        for ln in input_path.read_text(encoding="utf-8-sig").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not raw_lines:
        raise ValueError(f"SMI file {input_path} contains no records.")

    structure_keywords = {
        *(a.lower() for a in SWAP_SMILES_ALIASES),
        *(a.lower() for a in SWAP_INCHIKEY_ALIASES),
    }
    known_header_aliases = {
        *structure_keywords,
        *(a.lower() for a in SWAP_ID_ALIASES),
        *(c.lower() for c in _TARGET_COLUMNS),
        primary_score_col.strip().lower(),
        "score",
        "pose_path",
    }

    def _is_valid_rdkit_smiles(token: str) -> bool:
        tok = token.strip()
        if not tok:
            return False
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(tok)
        return mol is not None and mol.GetNumAtoms() >= 1

    def _next_row_first_token(use_tab: bool) -> str | None:
        if len(raw_lines) < 2:
            return None
        row2 = raw_lines[1]
        if use_tab:
            if "\t" in row2:
                return row2.split("\t", 1)[0].strip()
            return None
        try:
            row2_tokens = _tokenize_smi_whitespace_line(
                row2.strip(), input_path=input_path, row_num=2, cxsmiles_after_col=None
            )
        except ValueError:
            return None
        return row2_tokens[0].strip() if row2_tokens else None

    def _is_header_tokens(tokens: Sequence[str], *, use_tab: bool) -> bool:
        if not tokens:
            return False
        if not any(tok.strip().lower() in structure_keywords for tok in tokens):
            return False
        if any(_parse_finite_metric(tok) is not None for tok in tokens):
            return False
        if any("|" in tok for tok in tokens):
            return False
        if len(tokens) <= 3:
            first_tok = tokens[0].strip()
            if (
                first_tok
                and first_tok.lower() not in known_header_aliases
                and _is_valid_rdkit_smiles(first_tok)
            ):
                if any(ch in "[]=#()@+." for ch in first_tok):
                    return False
                row2_c0 = _next_row_first_token(use_tab)
                if row2_c0 is None or _is_valid_rdkit_smiles(row2_c0):
                    return False
        return True

    first_line = raw_lines[0]
    if "\t" in first_line:
        tab_tokens = [tok.strip() for tok in first_line.split("\t")]
        if _is_header_tokens(tab_tokens, use_tab=True):
            if any(not h for h in tab_tokens):
                raise ValueError(
                    f"SMI file {input_path} contains blank or empty column header(s): {tab_tokens!r}."
                )
            validate_unique_case_insensitive_keys(tab_tokens, str(input_path))
            if len(raw_lines) < 2:
                raise ValueError(f"SMI file {input_path} contains no data records.")
            rows: list[dict[str, Any]] = []
            for row_num, ln in enumerate(raw_lines[1:], 1):
                parts = [p.strip() for p in ln.split("\t")]
                if len(parts) != len(tab_tokens):
                    raise ValueError(
                        f"Malformed SMI row {row_num} in {input_path}: found {len(parts)} "
                        f"column(s), expected {len(tab_tokens)} ({tab_tokens})."
                    )
                rows.append({tab_tokens[i]: parts[i] for i in range(len(tab_tokens))})
            return rows, tab_tokens
    else:
        try:
            first_tokens = _tokenize_smi_whitespace_line(
                first_line.strip(), input_path=input_path, row_num=1, cxsmiles_after_col=None
            )
        except ValueError:
            first_tokens = []
        if _is_header_tokens(first_tokens, use_tab=False):
            headers = first_tokens
            validate_unique_case_insensitive_keys(headers, str(input_path))
            if len(raw_lines) < 2:
                raise ValueError(f"SMI file {input_path} contains no data records.")
            smi_aliases_lower = {a.lower() for a in SWAP_SMILES_ALIASES}
            smi_col_idx = next(
                (i for i, h in enumerate(headers) if h.strip().lower() in smi_aliases_lower),
                -1,
            )
            rows = []
            for row_num, ln in enumerate(raw_lines[1:], 1):
                tokens = _tokenize_smi_whitespace_line(
                    ln.strip(),
                    input_path=input_path,
                    row_num=row_num,
                    cxsmiles_after_col=smi_col_idx,
                )
                if len(tokens) != len(headers):
                    raise ValueError(
                        f"Malformed SMI row {row_num} in {input_path}: found {len(tokens)} "
                        f"column(s), expected {len(headers)} ({headers})."
                    )
                rows.append({headers[i]: tokens[i] for i in range(len(headers))})
            return rows, headers

    rows = []
    for row_num, ln in enumerate(raw_lines, 1):
        if "\t" in ln:
            tokens = _split_smi_tab_line(ln, input_path=input_path, row_num=row_num)
        else:
            tokens = _tokenize_smi_whitespace_line(ln.strip(), input_path=input_path, row_num=row_num)
        if len(tokens) < 2:
            raise ValueError(
                f"SMI row {row_num} in {input_path} is missing required score value."
            )
        if len(tokens) > 3:
            raise ValueError(
                f"Malformed headerless SMI row {row_num} in {input_path}: found {len(tokens)} "
                "column(s) (expected 2 or 3; add a header row for additional columns)."
            )
        smi = tokens[0]
        if len(tokens) == 2:
            mol_id = f"smi_{row_num}"
            score_val = tokens[1]
        else:
            mol_id = tokens[1]
            score_val = tokens[2]
        rows.append({"smiles": smi, "id": mol_id, primary_score_col: score_val})
    return rows, ["smiles", "id", primary_score_col]


def _read_external_records(
    input_path: Path, *, primary_score_col: str
) -> tuple[list[dict[str, Any]], list[str]]:
    if input_path.suffix.lower() in (".smi", ".smiles"):
        return _read_smi_score_records(input_path, primary_score_col=primary_score_col)
    return read_tabular_records(input_path)


def _match_header_case_insensitive(headers: Sequence[str], target: str) -> str | None:
    low_target = target.strip().lower()
    for h in headers:
        if h.strip().lower() == low_target:
            return h
    return None


class ExternalImportBackend:
    """Pure-Python backend importing precomputed scores and optional 3D poses (.cif/.pdb/.sdf)."""

    name: str = "external"

    def __init__(
        self,
        *,
        scores_path: Path | str | None = None,
        scores_csv: Path | str | None = None,
        poses_dir: Path | str | None = None,
        model_version: str | None = None,
        primary_score_col: str = "score",
        score_col: str | None = None,
        score_direction: str = "higher_is_better",
        _allow_unconfigured: bool = False,
    ) -> None:
        effective_path = scores_path if scores_path is not None else scores_csv
        if scores_path is not None and scores_csv is not None and Path(scores_path) != Path(scores_csv):
            raise ValueError("Specify only one of `scores_path` or `scores_csv`.")

        effective_col = (score_col if score_col is not None else primary_score_col).strip()
        if not effective_col:
            raise ValueError("primary_score_col must be a non-empty column name.")

        norm_direction: ScoreDirection = normalize_score_direction(score_direction)

        if effective_path is not None:
            if not isinstance(model_version, str) or not model_version.strip():
                raise ValueError(
                    "ExternalImportBackend requires a non-empty `model_version` "
                    "(for example, 'glide-sp-2026' or 'fep-plus-v3')."
                )
            resolved_version = model_version.strip()
        else:
            if model_version is not None and (not isinstance(model_version, str) or not model_version.strip()):
                raise ValueError("model_version must be a non-empty string.")
            if not _allow_unconfigured and model_version is None:
                resolved_version = "external-unconfigured"
            else:
                resolved_version = (model_version or "external-import").strip()

        self.scores_path: Path | None = Path(effective_path) if effective_path is not None else None
        self.poses_dir: Path | None = Path(poses_dir) if poses_dir is not None else None
        self.primary_score_col: str = effective_col
        self.score_direction: ScoreDirection = norm_direction
        self.model_version: str = resolved_version
        self.capabilities = BackendCapabilities(
            supports_cofactors=True,
            supports_msa=False,
            requires_receptor_structure=False,
            outputs_affinity=True,
            supports_batching=True,
            supported_pose_formats=["cif", "pdb", "sdf"],
            default_primary_score=self.primary_score_col,
            score_direction=self.score_direction,
        )

        self._records: dict[tuple[str, str], _ImportedRecord] = {}
        self._records_by_ik: dict[str, list[_ImportedRecord]] = {}
        self.has_target_scoping: bool = False
        self.quarantined_mixtures: list[dict[str, Any]] = []
        self._quarantined_raw_smiles: set[str] = set()

        self.scores_file_sha256: str | None = None
        if self.scores_path is not None:
            self._load_table(self.scores_path)

    def is_available(self) -> bool:
        if self.scores_path is None:
            return True
        return self.scores_path.is_file()

    def _resolve_pose_path(self, raw_pose: str, row_num: int) -> Path | None:
        cleaned = raw_pose.strip()
        if not cleaned:
            return None
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            base = self.poses_dir if self.poses_dir is not None else (
                self.scores_path.parent if self.scores_path is not None else Path.cwd()
            )
            candidate = base / candidate
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"External row {row_num} references missing pose_path {raw_pose!r} (resolved to {resolved})."
            )
        low_name = resolved.name.lower()
        if not low_name.endswith(_ALLOWED_POSE_SUFFIXES):
            raise ValueError(
                f"External row {row_num} pose_path {resolved.name!r} has unsupported extension "
                f"(expected one of {_ALLOWED_POSE_SUFFIXES})."
            )
        return resolved

    def _load_table(self, path: Path) -> None:
        import hashlib

        self.scores_file_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        rows, headers = _read_external_records(path, primary_score_col=self.primary_score_col)
        validate_unique_case_insensitive_keys(headers, str(path))

        score_header = _match_header_case_insensitive(headers, self.primary_score_col)
        if score_header is None:
            raise ValueError(
                f"External scores file {path} is missing required score column "
                f"{self.primary_score_col!r} (found headers: {headers})."
            )

        target_headers = [
            (col_name, matched)
            for col_name in _TARGET_COLUMNS
            if (matched := _match_header_case_insensitive(headers, col_name)) is not None
        ]
        self.has_target_scoping = bool(target_headers)
        pose_header = _match_header_case_insensitive(headers, "pose_path")

        seen_target_sigs: dict[tuple[tuple[tuple[str, str], ...], str], int] = {}
        seen_specific_targets: dict[tuple[str, str, str], int] = {}
        seen_typed_ids: dict[str, dict[str, tuple[str, int]]] = {}

        for row_num, row in enumerate(rows, 1):
            label = f"External row {row_num}"
            extracted = extract_swap_identifiers(row, row_label=label)
            ik_fields = extracted["inchikeys"]
            smi_fields = extracted["smiles"]
            id_fields = _normalize_typed_ids(extracted["ids"], label)

            if not ik_fields and not smi_fields:
                raise ValueError(
                    f"{label} in {path} is missing required `inchikey` or `smiles` identifier."
                )

            distinct_iks = {v.upper() for _, v in ik_fields}
            if len(distinct_iks) > 1:
                raise ValueError(f"{label} has contradictory InChIKey columns: {dict(ik_fields)}.")

            parent_ik: str | None = None
            parent_smi: str | None = None
            enh_groups: tuple[str, ...] = ()

            if smi_fields:
                primary_smi_col, primary_smi = smi_fields[0]
                primary_mol = (
                    Chem.MolFromSmiles(primary_smi)
                    if isinstance(primary_smi, str) and primary_smi.strip()
                    else None
                )
                if primary_mol is None or primary_mol.GetNumAtoms() == 0:
                    raise ValueError(
                        f"{label} has invalid SMILES in {primary_smi_col!r}: {primary_smi!r}."
                    )
                fc = classify_mixture_fragments(primary_smi)
                if fc.kind in ("MULTI_API_MIXTURE", "STEREOISOMER_MIXTURE") or not fc.parent_inchikey:
                    row_id = extracted["ids"][0][1] if extracted["ids"] else f"row_{row_num}"
                    self.quarantined_mixtures.append(
                        {
                            "row_number": row_num,
                            "id": row_id,
                            "smiles": primary_smi,
                            "kind": fc.kind,
                            "api_fragment_count": fc.api_fragment_count,
                            "api_inchikeys": list(fc.api_inchikeys),
                        }
                    )
                    self._quarantined_raw_smiles.add(primary_smi.strip())
                    continue

                _, parent_smi, parent_ik, fc_std = standardize_single_api_parent(primary_smi)
                parent_ik = parent_ik.upper()
                enh_groups = tuple(fc_std.enhanced_stereo_groups)

                for sec_col, sec_smi in smi_fields[1:]:
                    _, sec_ik, _ = validate_single_compound_smiles(
                        sec_smi, row_label=label, col_name=sec_col
                    )
                    if sec_ik != parent_ik:
                        raise ValueError(
                            f"{label} has contradictory SMILES columns ({primary_smi_col}={parent_ik} "
                            f"vs {sec_col}={sec_ik})."
                        )

                if distinct_iks:
                    supplied_ik = next(iter(distinct_iks))
                    if supplied_ik != parent_ik:
                        raise ValueError(
                            f"{label} InChIKey {supplied_ik!r} disagrees with standardized SMILES "
                            f"parent InChIKey {parent_ik!r}."
                        )
            else:
                supplied_ik = next(iter(distinct_iks))
                if not _INCHIKEY_RE.fullmatch(supplied_ik):
                    raise ValueError(f"{label} has malformed InChIKey {supplied_ik!r}.")
                parent_ik = supplied_ik

            for id_col, id_val in id_fields.items():
                if id_col not in _STRICT_TYPED_ID_COLS:
                    continue
                bucket = seen_typed_ids.setdefault(id_col, {})
                prev = bucket.get(id_val)
                if prev is not None and prev[0] != parent_ik:
                    raise ValueError(
                        f"Ambiguous duplicate external identifier {id_col}={id_val!r} shared by "
                        f"distinct compounds {prev[0]} (row {prev[1]}) and {parent_ik} (row {row_num})."
                    )
                bucket.setdefault(id_val, (parent_ik, row_num))

            raw_primary = row.get(score_header)
            primary_val = _parse_finite_metric(raw_primary)
            if primary_val is None:
                raise ValueError(
                    f"{label} ({parent_ik}) has missing or non-numeric {score_header!r}: {raw_primary!r}."
                )

            target_fields: dict[str, str] = {}
            if target_headers:
                for col_name, t_hdr in target_headers:
                    t_val = str(row.get(t_hdr) or "").strip()
                    if not t_val:
                        raise ValueError(
                            f"{label} ({parent_ik}) has blank {t_hdr!r} in a target-scoped external scores table."
                        )
                    target_fields[col_name] = t_val
                primary_target_col = target_headers[0][0]
                target_key = target_fields[primary_target_col].lower()
                self.has_target_scoping = True
            else:
                target_key = ""

            target_sig = tuple(sorted((k, v.strip().lower()) for k, v in target_fields.items()))
            sig_key = (target_sig, parent_ik)
            if sig_key in seen_target_sigs:
                raise ValueError(
                    f"Ambiguous duplicate external score entry for target={target_key or '*'} "
                    f"inchikey={parent_ik} at row {row_num} (previously at row {seen_target_sigs[sig_key]})."
                )
            seen_target_sigs[sig_key] = row_num

            for spec_col in ("target_slug", "target_hash"):
                if spec_col in target_fields:
                    spec_key = (spec_col, target_fields[spec_col].strip().lower(), parent_ik)
                    if spec_key in seen_specific_targets:
                        raise ValueError(
                            f"Ambiguous duplicate external score entry for {spec_col}={target_fields[spec_col]!r} "
                            f"inchikey={parent_ik} at row {row_num} (previously at row {seen_specific_targets[spec_key]})."
                        )
                    seen_specific_targets[spec_key] = row_num

            existing_for_ik = self._records_by_ik.get(parent_ik, [])
            if existing_for_ik and any((r.target_key == "") != (target_key == "") for r in existing_for_ik):
                raise ValueError(
                    f"Ambiguous mixed target_slug scoping for inchikey={parent_ik} at row {row_num}."
                )

            pose_resolved = (
                self._resolve_pose_path(str(row.get(pose_header) or ""), row_num)
                if pose_header is not None
                else None
            )

            scores: dict[str, float] = {self.primary_score_col: primary_val}
            for col_k, col_v in row.items():
                col_low = col_k.strip().lower()
                if col_k == score_header or col_low in _NON_METRIC_COLS or col_low.startswith("sdf_tag_"):
                    continue
                num = _parse_finite_metric(col_v)
                if num is not None:
                    scores[col_k.strip()] = num

            rec = _ImportedRecord(
                inchikey=parent_ik,
                canonical_smiles=parent_smi,
                target_key=target_key,
                primary_score=primary_val,
                scores=scores,
                pose_path=pose_resolved,
                raw_row=dict(row),
                enhanced_stereo_groups=enh_groups,
                row_number=row_num,
                target_fields=target_fields,
                id_fields=id_fields,
            )
            self._records.setdefault((target_key, parent_ik), rec)
            self._records_by_ik.setdefault(parent_ik, []).append(rec)

    @staticmethod
    def _evaluate_record_target_match(
        rec: _ImportedRecord, request: PredictionRequest
    ) -> tuple[set[str], list[tuple[str, str]]]:
        """Evaluate every target column on ``rec`` against ``request`` target aliases."""
        tf = rec.target_fields
        if not tf:
            return set(), []

        req_slug = request.target_slug.strip().lower()
        req_uid = str(request.extra_params.get("uniprot_id") or "").strip().lower()
        req_hash = request.target_hash.strip().lower()
        name_aliases = {v for v in (req_slug, req_uid) if v}
        all_aliases = {v for v in (req_slug, req_uid, req_hash) if v}

        matched_cols: set[str] = set()
        mismatches: list[tuple[str, str]] = []

        has_slug = "target_slug" in tf
        has_uid = "uniprot_id" in tf
        has_hash = "target_hash" in tf

        if has_hash:
            h_val = tf["target_hash"].strip().lower()
            if req_hash:
                if h_val == req_hash:
                    matched_cols.add("target_hash")
                else:
                    mismatches.append(
                        (
                            "target_hash",
                            (
                                f"External row {rec.row_number} target_hash={tf['target_hash']!r} disagrees "
                                f"with requested target_hash={request.target_hash!r}."
                            ),
                        )
                    )

        if has_slug:
            s_val = tf["target_slug"].strip().lower()
            if has_uid:
                if req_slug:
                    if s_val == req_slug:
                        matched_cols.add("target_slug")
                    else:
                        mismatches.append(
                            (
                                "target_slug",
                                (
                                    f"External row {rec.row_number} target_slug={tf['target_slug']!r} disagrees "
                                    f"with requested target_slug={request.target_slug!r}."
                                ),
                            )
                        )
            elif name_aliases:
                if s_val in name_aliases:
                    matched_cols.add("target_slug")
                else:
                    mismatches.append(
                        (
                            "target_slug",
                            (
                                f"External row {rec.row_number} target_slug={tf['target_slug']!r} disagrees "
                                f"with requested target ({request.target_slug!r}, {req_uid!r})."
                            ),
                        )
                    )

        if has_uid:
            u_val = tf["uniprot_id"].strip().lower()
            if req_uid:
                if u_val == req_uid:
                    matched_cols.add("uniprot_id")
                else:
                    mismatches.append(
                        (
                            "uniprot_id",
                            (
                                f"External row {rec.row_number} uniprot_id={tf['uniprot_id']!r} disagrees "
                                f"with requested uniprot_id={request.extra_params.get('uniprot_id')!r}."
                            ),
                        )
                    )
            elif not has_slug and not has_hash and "target" not in tf and req_slug:
                if u_val == req_slug:
                    matched_cols.add("uniprot_id")
                else:
                    mismatches.append(
                        (
                            "uniprot_id",
                            (
                                f"External row {rec.row_number} uniprot_id={tf['uniprot_id']!r} disagrees "
                                f"with requested target_slug={request.target_slug!r}."
                            ),
                        )
                    )

        if "target" in tf:
            t_val = tf["target"].strip().lower()
            if all_aliases:
                if t_val in all_aliases:
                    matched_cols.add("target")
                else:
                    mismatches.append(
                        (
                            "target",
                            (
                                f"External row {rec.row_number} target={tf['target']!r} disagrees "
                                f"with requested target ({request.target_slug!r}, {req_uid!r})."
                            ),
                        )
                    )

        return matched_cols, mismatches

    @staticmethod
    def _reconcile_record_targets(rec: _ImportedRecord, request: PredictionRequest) -> None:
        if not rec.target_fields:
            return
        matched_cols, mismatches = ExternalImportBackend._evaluate_record_target_match(rec, request)
        if mismatches:
            raise ValueError(mismatches[0][1])
        if not matched_cols:
            raise ValueError(
                f"External row {rec.row_number} target fields {rec.target_fields} did not match "
                f"requested target ({request.target_slug!r}, {request.extra_params.get('uniprot_id')!r}, "
                f"{request.target_hash!r})."
            )

    @staticmethod
    def _extract_custom_raw_identifiers(
        rec: _ImportedRecord,
        cand_idents: Mapping[str, str],
        *,
        primary_score_col: str | None = None,
    ) -> dict[str, str]:
        """Extract non-empty custom identifier values from ``rec.raw_row`` for keys in ``cand_idents``."""
        if not cand_idents or not rec.raw_row:
            return {}
        score_col_low = primary_score_col.strip().lower() if primary_score_col else ""
        wanted_keys = {
            k
            for k in cand_idents
            if k
            and k not in rec.id_fields
            and k not in _RESERVED_EXTERNAL_CUSTOM_ID_COLS
            and k != score_col_low
        }
        if not wanted_keys:
            return {}
        raw_low: dict[str, str] = {}
        for rk, rv in rec.raw_row.items():
            rk_low = str(rk).strip().lower()
            if rk_low == "pubchem_cid":
                rk_low = "cid"
            if rk_low not in wanted_keys:
                continue
            val_str = "" if rv is None else str(rv).strip()
            if not val_str:
                continue
            if rk_low in raw_low and raw_low[rk_low] != val_str:
                raise ValueError(
                    f"External row {rec.row_number} ({rec.inchikey}) has contradictory values for "
                    f"{rk_low!r}: {raw_low[rk_low]!r} vs {val_str!r}."
                )
            raw_low[rk_low] = val_str
        return raw_low

    @staticmethod
    def _reconcile_record_identifiers(
        rec: _ImportedRecord,
        request: PredictionRequest,
        *,
        primary_score_col: str | None = None,
    ) -> None:
        cand_id = str(request.extra_params.get("candidate_id") or "").strip()
        raw_idents = request.extra_params.get("candidate_identifiers")
        cand_idents = (
            _normalize_typed_ids(list(raw_idents.items()), f"Candidate {cand_id or rec.inchikey}")
            if isinstance(raw_idents, Mapping)
            else {}
        )
        if not cand_id and not cand_idents:
            return

        custom_raw_ids = ExternalImportBackend._extract_custom_raw_identifiers(
            rec, cand_idents, primary_score_col=primary_score_col
        )
        if not rec.id_fields and not custom_raw_ids:
            return

        matched_any_id = False
        unmatched_strict: list[tuple[str, str]] = []
        known_values: set[str] = {v for v in cand_idents.values() if v}
        if cand_id and not cand_id.startswith("row_"):
            known_values.add(cand_id)

        for col_low, val in rec.id_fields.items():
            if col_low in cand_idents:
                expected = cand_idents[col_low]
                if val != expected:
                    raise ValueError(
                        f"External row {rec.row_number} ({rec.inchikey}) contradicts candidate "
                        f"identifier {col_low!r}: got {val!r}, expected {expected!r}."
                    )
                matched_any_id = True
            elif col_low == "id":
                if cand_id and not cand_id.startswith("row_"):
                    if val != cand_id:
                        raise ValueError(
                            f"External row {rec.row_number} ({rec.inchikey}) contradicts candidate "
                            f"identifier 'id': got {val!r}, expected {cand_id!r}."
                        )
                    matched_any_id = True
            elif col_low not in ("name", "_name"):
                if known_values and val not in known_values:
                    unmatched_strict.append((col_low, val))
                elif known_values and val in known_values:
                    matched_any_id = True

        for col_low, val in custom_raw_ids.items():
            expected = cand_idents[col_low]
            if val != expected:
                raise ValueError(
                    f"External row {rec.row_number} ({rec.inchikey}) contradicts candidate "
                    f"identifier {col_low!r}: got {val!r}, expected {expected!r}."
                )
            matched_any_id = True

        if unmatched_strict and not matched_any_id:
            bad_desc = ", ".join(f"{ck}={v!r}" for ck, v in unmatched_strict)
            raise ValueError(
                f"External row {rec.row_number} ({rec.inchikey}) contradicts candidate "
                f"{cand_id!r} supplied identifier column(s): {bad_desc}."
            )

    def _lookup_record(self, request: PredictionRequest) -> _ImportedRecord:
        if self.scores_path is None:
            raise ValueError(
                "ExternalImportBackend requires `scores_path` (`--scores-csv`) before calling predict()."
            )

        req_smi = request.ligand_smiles.strip()
        if req_smi in self._quarantined_raw_smiles:
            raise ValueError(f"Multi-API or stereoisomer mixture quarantined for {req_smi!r}.")

        req_ik = request.inchikey.strip().upper()
        if req_smi:
            _, _, std_ik, _ = standardize_single_api_parent(req_smi)
            std_ik = std_ik.upper()
            if req_ik and req_ik != std_ik:
                raise ValueError(
                    f"Request inchikey {req_ik!r} disagrees with standardized ligand_smiles InChIKey {std_ik!r}."
                )
            req_ik = std_ik

        if not req_ik:
            raise ValueError("PredictionRequest is missing both `inchikey` and `ligand_smiles`.")

        candidates = self._records_by_ik.get(req_ik, [])
        if not candidates:
            raise KeyError(
                f"No external prediction found for target_slug={request.target_slug!r}, inchikey={req_ik!r}."
            )

        if len(candidates) == 1 and not candidates[0].target_fields:
            matched = candidates[0]
        else:
            req_slug = request.target_slug.strip().lower()
            req_uid = str(request.extra_params.get("uniprot_id") or "").strip().lower()
            req_hash = request.target_hash.strip().lower()
            specific_aliases = {v for v in (req_slug, req_hash) if v}
            all_aliases = {v for v in (req_slug, req_uid, req_hash) if v}

            full_matches: list[_ImportedRecord] = []
            partial_conflicts: list[tuple[_ImportedRecord, set[str], list[tuple[str, str]]]] = []
            all_mismatches: list[tuple[str, str]] = []
            unrelated_alias_hits: list[_ImportedRecord] = []

            for rec in candidates:
                mcols, mismatches = self._evaluate_record_target_match(rec, request)
                all_mismatches.extend(mismatches)
                if mcols and not mismatches:
                    full_matches.append(rec)
                elif mcols and mismatches:
                    partial_conflicts.append((rec, mcols, mismatches))
                elif any(v.strip().lower() in all_aliases for v in rec.target_fields.values()):
                    unrelated_alias_hits.append(rec)

            if len(full_matches) > 1:
                desc = [
                    f"row {r.row_number} ({dict(r.target_fields)}, score={r.primary_score!r})"
                    for r in full_matches
                ]
                raise ValueError(
                    f"Ambiguous duplicate external score entries matching target aliases "
                    f"for target_slug={request.target_slug!r}, inchikey={req_ik!r}: {'; '.join(desc)}."
                )

            if not full_matches:
                if partial_conflicts:
                    raise ValueError(partial_conflicts[0][2][0][1])
                if len(candidates) == 1 and all_mismatches:
                    raise ValueError(all_mismatches[0][1])
                available_targets = sorted(r.target_key for r in candidates)
                raise ValueError(
                    f"Ambiguous or mismatched target_slug={request.target_slug!r} for inchikey={req_ik!r}; "
                    f"table contains target entries {available_targets}."
                )

            # Reject any competing row that matched a specific target identifier (slug/hash),
            # aliased another target column, or target column without matching uniprot_id, or contradicted uniprot_id.
            for rec, mcols, mismatches in partial_conflicts:
                matched_specific = (
                    "target_hash" in mcols
                    or "target_slug" in mcols
                    or any(mc == "uniprot_id" for mc, _ in mismatches)
                    or (
                        "target" in mcols
                        and (
                            rec.target_fields["target"].strip().lower() in specific_aliases
                            or "uniprot_id" not in mcols
                        )
                    )
                    or any(
                        k not in mcols and v.strip().lower() in all_aliases
                        for k, v in rec.target_fields.items()
                    )
                )
                if matched_specific:
                    raise ValueError(
                        f"Ambiguous conflicting external score entry at row {rec.row_number} for "
                        f"target_slug={request.target_slug!r}, inchikey={req_ik!r}: {mismatches[0][1]}"
                    )

            if unrelated_alias_hits:
                rec = unrelated_alias_hits[0]
                raise ValueError(
                    f"Ambiguous duplicate external score entry at row {rec.row_number} "
                    f"({dict(rec.target_fields)}) matching target aliases for "
                    f"target_slug={request.target_slug!r}, inchikey={req_ik!r}."
                )

            matched = full_matches[0]

        self._reconcile_record_targets(matched, request)
        self._reconcile_record_identifiers(
            matched, request, primary_score_col=self.primary_score_col
        )
        return matched

    def predict(self, request: PredictionRequest) -> PredictionResult:
        rec = self._lookup_record(request)
        low_scores = {k.lower(): v for k, v in rec.scores.items()}
        surfaced_id_fields = dict(rec.id_fields)
        raw_idents = request.extra_params.get("candidate_identifiers")
        if isinstance(raw_idents, Mapping):
            cand_id = str(request.extra_params.get("candidate_id") or "").strip()
            cand_idents = _normalize_typed_ids(
                list(raw_idents.items()), f"Candidate {cand_id or rec.inchikey}"
            )
            custom_raw_ids = self._extract_custom_raw_identifiers(
                rec, cand_idents, primary_score_col=self.primary_score_col
            )
            surfaced_id_fields.update(custom_raw_ids)
        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=rec.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=rec.pose_path,
            generated_msa_path=None,
            scores=dict(rec.scores),
            primary_score=rec.primary_score,
            primary_score_key=self.primary_score_col,
            score_direction=self.score_direction,
            affinity_pred_value=low_scores.get("affinity_pred_value"),
            affinity_probability=low_scores.get("affinity_probability"),
            iptm=low_scores.get("iptm"),
            plddt_ligand=low_scores.get("plddt_ligand"),
            raw_metrics={
                "source_file": str(self.scores_path) if self.scores_path else None,
                "source_row": rec.row_number,
                "target_key": rec.target_key or None,
                "target_fields": dict(rec.target_fields),
                "id_fields": surfaced_id_fields,
                "enhanced_stereo_groups": list(rec.enhanced_stereo_groups),
            },
            wall_clock_sec=0.0,
            peak_rss_mb=None,
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        return [self.predict(req) for req in requests]

    def build_paired_swap_predictions(
        self,
        manifest: Mapping[str, Any],
        *,
        intended_backend: ExternalImportBackend | None = None,
        control_backend: ExternalImportBackend | None = None,
    ) -> list[dict[str, Any]]:
        """Export paired ``(score_intended, score_control)`` rows ready for ``evaluate_paired_swap()``."""
        int_b = intended_backend or self
        ctrl_b = control_backend or self
        same_table = (int_b is ctrl_b) or (
            int_b.scores_path is not None
            and ctrl_b.scores_path is not None
            and int_b.scores_path.resolve() == ctrl_b.scores_path.resolve()
        )
        if same_table and not int_b.has_target_scoping:
            raise ValueError(
                "Refusing to score paired swap from a single unscoped external scores table lacking a "
                "`target_slug` (or `uniprot_id`) column: serving identical unscoped scores to both intended "
                "and control targets would collapse Delta-AUC to 0.0. Add a `target_slug`/`uniprot_id` column "
                "or pass separate intended and control tables."
            )
        int_meta = dict(manifest.get("intended_target") or {})
        ctrl_meta = dict(manifest.get("control_target") or {})
        int_slug = str(int_meta.get("target_slug") or int_meta.get("uniprot_id") or "intended")
        ctrl_slug = str(ctrl_meta.get("target_slug") or ctrl_meta.get("uniprot_id") or "control")
        int_hash = str(int_meta.get("target_hash") or int_slug)
        ctrl_hash = str(ctrl_meta.get("target_hash") or ctrl_slug)

        paired_rows: list[dict[str, Any]] = []
        for cand in manifest.get("candidates") or []:
            ik = str(cand["inchikey"])
            smi = str(cand["smiles"])
            cid = str(cand.get("id") or ik)
            raw_cand_idents = cand.get("identifiers")
            cand_idents = (
                _normalize_typed_ids(
                    list(raw_cand_idents.items()),
                    f"Candidate {cid or ik}",
                )
                if isinstance(raw_cand_idents, Mapping)
                else {}
            )
            res_i = int_b.predict(
                PredictionRequest(
                    target_slug=int_slug,
                    target_hash=int_hash,
                    protein_sequence="",
                    inchikey=ik,
                    ligand_smiles=smi,
                    output_dir=Path("."),
                    extra_params={
                        "uniprot_id": int_meta.get("uniprot_id"),
                        "candidate_id": cid,
                        "candidate_identifiers": cand_idents,
                    },
                )
            )
            res_c = ctrl_b.predict(
                PredictionRequest(
                    target_slug=ctrl_slug,
                    target_hash=ctrl_hash,
                    protein_sequence="",
                    inchikey=ik,
                    ligand_smiles=smi,
                    output_dir=Path("."),
                    extra_params={
                        "uniprot_id": ctrl_meta.get("uniprot_id"),
                        "candidate_id": cid,
                        "candidate_identifiers": cand_idents,
                    },
                )
            )
            row_out: dict[str, Any] = {}
            if cand_idents:
                for id_k in sorted(cand_idents):
                    if id_k not in _PAIRED_ROW_RESERVED_COLS:
                        row_out[id_k] = cand_idents[id_k]
            else:
                row_out["id"] = cid
            row_out.update(
                {
                    "inchikey": ik,
                    "smiles": smi,
                    "score_intended": res_i.primary_score,
                    "score_control": res_c.primary_score,
                }
            )
            ids_i = _normalize_typed_ids(
                list((res_i.raw_metrics.get("id_fields") or {}).items()),
                f"Intended prediction {cid!r} ({ik})",
            )
            ids_c = _normalize_typed_ids(
                list((res_c.raw_metrics.get("id_fields") or {}).items()),
                f"Control prediction {cid!r} ({ik})",
            )
            for id_k in sorted(set(ids_i) | set(ids_c)):
                vi = ids_i.get(id_k)
                vc = ids_c.get(id_k)
                if vi is not None and vc is not None and vi != vc:
                    raise ValueError(
                        f"Intended and control external rows disagree on identifier {id_k!r} "
                        f"for candidate {cid!r} ({ik}): {vi!r} vs {vc!r}."
                    )
                merged_v = vi if vi is not None else vc
                if merged_v:
                    expected_typed = cand_idents.get(id_k)
                    if expected_typed is not None:
                        if merged_v != expected_typed:
                            raise ValueError(
                                f"External row identifier {id_k!r}={merged_v!r} contradicts manifest "
                                f"candidate {cid!r} ({ik}) expected {id_k!r}={expected_typed!r}."
                            )
                    elif (
                        id_k == "id"
                        and cid
                        and not cid.startswith("row_")
                        and merged_v != cid
                    ):
                        raise ValueError(
                            f"External row identifier 'id'={merged_v!r} contradicts manifest "
                            f"candidate id={cid!r} ({ik})."
                        )
                    if id_k not in _PAIRED_ROW_RESERVED_COLS:
                        row_out[id_k] = merged_v
            if res_i.raw_metrics.get("source_row"):
                row_out["source_row_intended"] = res_i.raw_metrics["source_row"]
            if res_c.raw_metrics.get("source_row"):
                row_out["source_row_control"] = res_c.raw_metrics["source_row"]
            if res_i.affinity_pred_value is not None and res_c.affinity_pred_value is not None:
                row_out["affinity_intended"] = res_i.affinity_pred_value
                row_out["affinity_control"] = res_c.affinity_pred_value
            paired_rows.append(row_out)
        return paired_rows


__all__ = ["ExternalImportBackend", "validate_single_compound_smiles"]
