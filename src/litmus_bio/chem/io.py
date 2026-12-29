"""Multi-format chemical input reader supporting `.csv`, `.tsv`, `.smi`, `.sdf`, `.sdf.gz`, and `.parquet`.

Preserves 3D stereochemistry from `.sdf`/`.sdf.gz` conformers (via RDKit `AssignStereochemistryFrom3D`),
keeps `_Name` and SD property tags intact (strictly local by default for privacy), and loads `.parquet`
when optional `pyarrow` is installed without bloating core dependencies.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rdkit import Chem

# Single canonical identifier & structure column schema shared across triage, swap-plan, score-swap, and SDK.
SWAP_ID_ALIASES: tuple[str, ...] = (
    "id",
    "cid",
    "pubchem_cid",
    "compound_id",
    "mol_id",
    "molecule_id",
    "chembl_id",
    "sample_id",
    "_name",
    "name",
)
SWAP_INCHIKEY_ALIASES: tuple[str, ...] = (
    "inchikey",
    "inchi_key",
    "litmus_inchikey",
    "parent_inchikey",
    "standard_inchi_key",
)
SWAP_SMILES_ALIASES: tuple[str, ...] = (
    "smiles",
    "litmus_smiles",
    "canonical_smiles",
    "isomeric_smiles",
)
_SWAP_ID_ALIAS_RANK: dict[str, int] = {a: i for i, a in enumerate(SWAP_ID_ALIASES)}
_SWAP_INCHIKEY_ALIAS_RANK: dict[str, int] = {a: i for i, a in enumerate(SWAP_INCHIKEY_ALIASES)}
_SWAP_SMILES_ALIAS_RANK: dict[str, int] = {a: i for i, a in enumerate(SWAP_SMILES_ALIASES)}


def validate_unique_case_insensitive_keys(keys: Iterable[str], source_label: str) -> None:
    """Reject case-insensitive duplicate column/dict keys (e.g., `inchikey` vs `InChIKey`) fail-closed."""
    seen: dict[str, str] = {}
    dups: list[str] = []
    for raw_k in keys:
        k = str(raw_k)
        low = k.strip().lower()
        if not low:
            continue
        if low in seen:
            dups.append(f"{seen[low]!r} vs {k!r}")
        else:
            seen[low] = k
    if dups:
        raise ValueError(f"Ambiguous duplicate column header(s) in {source_label}: {', '.join(dups)}.")


def select_first_alias_value(
    row: Mapping[str, Any],
    aliases: Sequence[str],
    *,
    explicit_key: str | None = None,
) -> tuple[str | None, str]:
    """Return `(matched_key, stripped_str_value)` using case-insensitive alias priority."""
    low_map: dict[str, str] = {}
    for raw_k in row:
        ks = str(raw_k)
        low_map.setdefault(ks.strip().lower(), ks)
    if explicit_key is not None:
        ek = explicit_key if explicit_key in row else low_map.get(explicit_key.strip().lower())
        if ek is None:
            return None, ""
        val = row.get(ek)
        return ek, "" if val is None else str(val).strip()
    for alias in aliases:
        k = low_map.get(alias.strip().lower())
        if k is not None:
            val = row.get(k)
            s = "" if val is None else str(val).strip()
            if s:
                return k, s
    return None, ""


def extract_swap_identifiers(
    row: Mapping[str, Any],
    *,
    row_label: str = "row",
) -> dict[str, list[tuple[str, str]]]:
    """Extract ALL recognized ID, InChIKey, and SMILES fields from a row/dict with strict uniqueness checks.

    Used identically by `build_swap_manifest`, `evaluate_paired_swap` (SDK & CLI), `swap-plan`,
    and `score-swap` so recognized identifier/structure columns can never be silently ignored.
    """
    validate_unique_case_insensitive_keys(row.keys(), row_label)
    ids: list[tuple[int, str, str]] = []
    inchikeys: list[tuple[int, str, str]] = []
    smiles: list[tuple[int, str, str]] = []

    for raw_k, raw_v in row.items():
        k = str(raw_k)
        low = k.strip().lower()
        val = "" if raw_v is None else str(raw_v).strip()
        if not val:
            continue
        if low in _SWAP_ID_ALIAS_RANK:
            ids.append((_SWAP_ID_ALIAS_RANK[low], k, val))
        elif low in _SWAP_INCHIKEY_ALIAS_RANK:
            inchikeys.append((_SWAP_INCHIKEY_ALIAS_RANK[low], k, val.upper()))
        elif low in _SWAP_SMILES_ALIAS_RANK:
            smiles.append((_SWAP_SMILES_ALIAS_RANK[low], k, val))

    ids.sort(key=lambda x: x[0])
    inchikeys.sort(key=lambda x: x[0])
    smiles.sort(key=lambda x: x[0])
    return {
        "ids": [(k, v) for _, k, v in ids],
        "inchikeys": [(k, v) for _, k, v in inchikeys],
        "smiles": [(k, v) for _, k, v in smiles],
    }


def is_sdf_path(path: Path) -> bool:
    low = path.name.lower()
    return low.endswith((".sdf", ".sdf.gz"))


def is_parquet_path(path: Path) -> bool:
    return path.suffix.lower() == ".parquet"


def _mol_to_isomeric_smiles_3d_aware(mol: Chem.Mol) -> str:
    work = Chem.Mol(mol)
    if work.GetNumConformers() > 0:
        conf = work.GetConformer()
        if conf.Is3D():
            Chem.AssignStereochemistryFrom3D(work)
    no_h = Chem.RemoveHs(work)
    has_enhanced_stereo = any(
        g.GetGroupType() in (Chem.StereoGroupType.STEREO_AND, Chem.StereoGroupType.STEREO_OR)
        for g in no_h.GetStereoGroups()
    )
    if has_enhanced_stereo:
        no_h.RemoveAllConformers()
        params = Chem.SmilesWriteParams()
        params.canonical = True
        params.doIsomericSmiles = True
        return Chem.MolToCXSmiles(no_h, params, int(Chem.CXSmilesFields.CX_ENHANCEDSTEREO))
    return Chem.MolToSmiles(no_h, canonical=True, isomericSmiles=True)


def _compare_smiles_inchikey(smi_a: str, smi_b: str) -> tuple[str | None, str | None, bool]:
    ma = Chem.MolFromSmiles(smi_a)
    mb = Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return None, None, False
    ika = Chem.MolToInchiKey(ma)
    ikb = Chem.MolToInchiKey(mb)
    return ika, ikb, ika != ikb


_COLLIDING_SDF_TAG_NAMES: frozenset[str] = frozenset(
    {"smiles", "canonical_smiles", "isomeric_smiles", "inchikey", "inchi_key"}
)


def read_sdf_records(input_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read `.sdf` or `.sdf.gz` via RDKit `ForwardSDMolSupplier`.

    Guarantees:
    - 3D/molblock-derived structure (`smiles`) is ALWAYS authoritative and is NEVER overwritten by
      an SD property named `smiles`/`SMILES`/`canonical_smiles`/`inchikey` (case-insensitively).
    - Colliding structure-named SD properties are preserved verbatim under a `sdf_tag_<name>`
      namespace (e.g., `sdf_tag_smiles`, `sdf_tag_SMILES`) so downstream CSV round-trips and
      `swap-plan`/`triage`/`check-shortcut` never silently flip structures or create duplicate headers.
    - Disagreements between any structure SD tag and the molblock emit `_structure_warnings`.
    - Reads SD properties strictly via `GetPropNames()` + `GetProp()` so leading zeros (`"000712"`)
      and trailing precision (`"0.700"`) are preserved verbatim as strings.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"SDF file not found: {input_path}")

    rows: list[dict[str, str]] = []
    prop_keys: list[str] = []
    seen_keys: set[str] = {"smiles", "_Name"}

    is_gz = input_path.name.lower().endswith(".gz")
    opener = gzip.open if is_gz else open
    with opener(input_path, "rb") as fh:
        supplier = Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True)
        for idx, mol in enumerate(supplier, 1):
            if mol is None:
                rows.append({"smiles": "", "_Name": f"invalid_sdf_record_{idx}"})
                continue
            smi = _mol_to_isomeric_smiles_3d_aware(mol)
            title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            rec: dict[str, str] = {"smiles": smi, "_Name": title}
            warnings: list[str] = []
            for raw_k in mol.GetPropNames(includePrivate=False, includeComputed=False):
                ks = str(raw_k)
                val = str(mol.GetProp(ks))
                if ks.lower() in ("smiles", "canonical_smiles", "isomeric_smiles") and val.strip():
                    ik_3d, ik_tag, differs = _compare_smiles_inchikey(smi, val.strip())
                    if differs:
                        warnings.append(
                            f"SDF SD tag '{ks}' disagrees with 3D molblock structure "
                            f"(3D={ik_3d} vs tag={ik_tag}); kept authoritative 3D molblock structure."
                        )
                out_key = f"sdf_tag_{ks}" if ks.lower() in _COLLIDING_SDF_TAG_NAMES else ks
                rec[out_key] = val
                if out_key not in seen_keys:
                    seen_keys.add(out_key)
                    prop_keys.append(out_key)
            if warnings:
                rec["_structure_warnings"] = " | ".join(warnings)
            rows.append(rec)

    headers = ["smiles", "_Name", *prop_keys]
    return rows, headers


def read_parquet_records(input_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read a `.parquet` table using optional `pyarrow` (`uv pip install 'litmus-bio[parquet]'`)."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {input_path}")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "Reading .parquet files requires optional dependency `pyarrow`. "
            "Install with: uv pip install 'litmus-bio[parquet]' (or pip install pyarrow)."
        ) from exc

    table = pq.read_table(input_path)
    headers = [str(n) for n in table.column_names]
    if not headers:
        raise ValueError(f"Input file {input_path} has no header row.")
    if any(not h.strip() for h in headers):
        raise ValueError(
            f"Input file {input_path} contains blank or empty column header(s): {headers!r}."
        )
    validate_unique_case_insensitive_keys(headers, str(input_path))
    raw_rows = table.to_pylist()
    rows: list[dict[str, Any]] = [
        {str(k): ("" if v is None else str(v)) for k, v in r.items()}
        for r in raw_rows
    ]
    return rows, headers


_MISSING_CELL = object()


def read_tabular_records(input_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read `.csv`, `.tsv`, `.sdf`, `.sdf.gz`, or `.parquet` into `(rows, headers)`."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if is_sdf_path(input_path):
        return read_sdf_records(input_path)
    if is_parquet_path(input_path):
        return read_parquet_records(input_path)
    delimiter = "\t" if input_path.suffix.lower() == ".tsv" else ","
    with input_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter, restval=_MISSING_CELL)
        headers = list(reader.fieldnames or [])
        if not headers:
            raise ValueError(f"Input file {input_path} has no header row.")
        if any(not str(h).strip() for h in headers):
            raise ValueError(
                f"Input file {input_path} contains blank or empty column header(s): {headers!r}."
            )
        validate_unique_case_insensitive_keys(headers, str(input_path))
        rows: list[dict[str, Any]] = []
        for row_num, r in enumerate(reader, 1):
            if None in r:
                extra = r[None]
                raise ValueError(
                    f"Malformed tabular row {row_num} (line {reader.line_num}) in {input_path}: "
                    f"found {len(headers) + len(extra)} column(s), expected {len(headers)} "
                    f"({headers}); extra unheadered value(s): {extra!r}."
                )
            missing_cols = [str(k) for k, v in r.items() if v is _MISSING_CELL]
            if missing_cols:
                raise ValueError(
                    f"Malformed tabular row {row_num} (line {reader.line_num}) in {input_path}: "
                    f"found {len(headers) - len(missing_cols)} column(s), expected {len(headers)} "
                    f"({headers}); missing column(s): {missing_cols!r}."
                )
            rows.append({str(k): ("" if v is None else str(v)) for k, v in r.items()})
    return rows, headers
