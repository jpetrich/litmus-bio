"""Shared benchmark validation rules for column roles, score pooling, and group metadata."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import typer


def _match_header_insensitive(
    headers: Sequence[str],
    explicit: str | None,
    aliases: Iterable[str],
) -> str | None:
    if explicit is not None:
        target = explicit.strip().lower()
        for header in headers:
            if header.strip().lower() == target:
                return header
        return None
    alias_set = {a.strip().lower() for a in aliases}
    for header in headers:
        if header.strip().lower() in alias_set:
            return header
    return None


def resolve_leakage_column_roles(
    headers: Sequence[str],
    *,
    smiles_col: str | None,
    score_col: str | None,
    label_col: str | None,
    smiles_aliases: Iterable[str],
    label_aliases: Iterable[str],
) -> tuple[str, str | None, str | None]:
    """Resolve distinct ``(smiles, score, label)`` columns without self-scoring a prediction.

    - Excludes the selected structure and score columns from label inference.
    - Rejects explicit column reuse across roles.
    - Requires an explicit ``--label-col`` when multiple candidate label aliases remain.
    """
    s_col = _match_header_insensitive(headers, smiles_col, smiles_aliases)
    if s_col is None:
        raise typer.BadParameter(
            f"Could not find SMILES column (requested={smiles_col!r}, found={list(headers)})."
        )

    sc_col: str | None = None
    if score_col is not None:
        sc_col = _match_header_insensitive(headers, score_col, (score_col,))
        if sc_col is None:
            raise typer.BadParameter(
                f"Specified --score-col {score_col!r} not found in {list(headers)}."
            )

    l_col: str | None = None
    if label_col is not None:
        l_col = _match_header_insensitive(headers, label_col, (label_col,))
        if l_col is None:
            raise typer.BadParameter(
                f"Specified --label-col {label_col!r} not found in {list(headers)}."
            )
    elif sc_col is not None:
        alias_set = {a.strip().lower() for a in label_aliases}
        candidates = [
            h for h in headers if h not in (s_col, sc_col) and h.strip().lower() in alias_set
        ]
        if len(candidates) > 1:
            raise typer.BadParameter(
                f"Multiple possible label columns {candidates}. Pass --label-col."
            )
        if candidates:
            l_col = candidates[0]

    selected = [col for col in (s_col, sc_col, l_col) if col is not None]
    if len(set(selected)) != len(selected):
        raise typer.BadParameter(
            "SMILES, model scores and ground truth must use distinct columns."
        )
    return s_col, sc_col, l_col


def validate_comparable_model_scores(
    model_version: str,
    meta: dict[str, Any],
    *,
    backend_name: str | None,
    primary_score_key: str | None,
    score_direction: str | None,
) -> None:
    """Reject pooling incompatible backend, score-key, or direction outputs under one model version."""
    for field, current in (
        ("backend_name", backend_name),
        ("primary_score_key", primary_score_key),
        ("score_direction", score_direction),
    ):
        previous = meta.get(field)
        if previous is not None and current is not None and previous != current:
            raise ValueError(
                f"Cannot compare cached model {model_version!r} with mixed {field} values "
                f"{previous!r} and {current!r}. Select a single output per model version."
            )
    meta["backend_name"] = meta.get("backend_name") or backend_name
    meta["primary_score_key"] = meta.get("primary_score_key") or primary_score_key
    meta["score_direction"] = meta.get("score_direction") or score_direction


def partition_swap_groups(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[bool, bool, list[Mapping[str, Any]], int]:
    """Partition candidate rows by presence of a non-empty ``group`` label.

    Returns ``(any_have_groups, all_have_groups, known_group_rows, missing_group_count)``.
    """
    known = [r for r in rows if str(r.get("group") or "").strip()]
    missing_count = len(rows) - len(known)
    any_have = bool(known)
    all_have = bool(rows) and missing_count == 0
    return any_have, all_have, known, missing_count
