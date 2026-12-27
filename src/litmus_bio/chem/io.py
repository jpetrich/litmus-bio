"""Multi-format chemical input reader supporting `.csv`, `.tsv`, `.smi`, `.sdf`, `.sdf.gz`, and `.parquet`.

Preserves 3D stereochemistry from `.sdf`/`.sdf.gz` conformers (via RDKit `AssignStereochemistryFrom3D`),
keeps `_Name` and SD property tags intact (strictly local by default for privacy), and loads `.parquet`
when optional `pyarrow` is installed without bloating core dependencies.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Any

from rdkit import Chem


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
    raw_rows = table.to_pylist()
    rows: list[dict[str, Any]] = [
        {str(k): ("" if v is None else str(v)) for k, v in r.items()}
        for r in raw_rows
    ]
    return rows, headers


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
        reader = csv.DictReader(fh, delimiter=delimiter)
        headers = list(reader.fieldnames or [])
        if not headers:
            raise ValueError(f"Input file {input_path} has no header row.")
        rows = [
            {str(k): ("" if v is None else str(v)) for k, v in r.items() if k is not None}
            for r in reader
        ]
    return rows, headers
