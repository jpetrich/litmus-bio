"""Receptor + pocket-box docking baseline adapters (AutoDock Vina and GNINA)."""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdPartialCharges
from rdkit.Geometry import Point3D

from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    ComputeExecutor,
    LocalVenvExecutor,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.chem.hygiene import standardize_single_api_parent

_VINA_REMARK_RE = re.compile(r"REMARK\s+VINA\s+RESULT:\s*([+-]?\d+(?:\.\d+)?)")
_VINA_TABLE_RE = re.compile(r"^\s*1\s+([+-]?\d+(?:\.\d+)?)\s+\d", re.MULTILINE)
_INDEX_MAP_RE = re.compile(r"^REMARK\s+INDEX\s+MAP\s+(.+)$")


def _validate_docking_request(
    request: PredictionRequest, *, backend_label: str
) -> tuple[Path, tuple[float, float, float], tuple[float, float, float]]:
    if request.receptor_path is None:
        raise ValueError(f"{backend_label} requires `receptor_path` on PredictionRequest.")
    receptor = Path(request.receptor_path)
    if not receptor.is_file():
        raise FileNotFoundError(f"{backend_label} receptor_path does not exist: {receptor}")
    if request.pocket_center is None or len(request.pocket_center) != 3:
        raise ValueError(f"{backend_label} requires a 3D `pocket_center` tuple (x, y, z).")
    if request.pocket_box_size is None or len(request.pocket_box_size) != 3:
        raise ValueError(f"{backend_label} requires a 3D `pocket_box_size` tuple (sx, sy, sz).")
    center = (
        float(request.pocket_center[0]),
        float(request.pocket_center[1]),
        float(request.pocket_center[2]),
    )
    box = (
        float(request.pocket_box_size[0]),
        float(request.pocket_box_size[1]),
        float(request.pocket_box_size[2]),
    )
    if not all(math.isfinite(c) for c in center):
        raise ValueError(f"{backend_label} pocket_center contains non-finite coordinates: {center}.")
    if not all(math.isfinite(s) and s > 0.0 for s in box):
        raise ValueError(f"{backend_label} pocket_box_size must contain positive finite dimensions: {box}.")
    return receptor, center, box


def _embed_3d_ligand(smiles: str, *, seed: int = 42) -> tuple[Chem.Mol, str]:
    mol_parent, clean_smi, _, _ = standardize_single_api_parent(smiles)
    mol_h = Chem.AddHs(mol_parent)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        params.useRandomCoords = True
        status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        raise ValueError(f"RDKit ETKDGv3 failed to embed 3D conformer for ligand {clean_smi!r}.")
    with_mmff = AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=200)
    if with_mmff == -1:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
    return mol_h, clean_smi


def _autodock_atom_type(atom: Chem.Atom) -> str:
    sym = atom.GetSymbol()
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "N":
        has_h = any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
        return "NA" if (not has_h and atom.GetTotalValence() <= 3) else "N"
    if sym == "O":
        return "OA"
    if sym == "S":
        return "SA" if atom.GetTotalValence() <= 2 else "S"
    if sym == "H":
        nbrs = atom.GetNeighbors()
        if nbrs and nbrs[0].GetAtomicNum() in (7, 8, 16):
            return "HD"
        return "H"
    return sym


def _write_rigid_pdbqt_fallback(mol_h: Chem.Mol, out_pdbqt: Path) -> None:
    """Write a deterministic AutoDock PDBQT block using RDKit Gasteiger partial charges."""
    work = Chem.Mol(mol_h)
    rdPartialCharges.ComputeGasteigerCharges(work)
    conf = work.GetConformer(0)
    lines: list[str] = ["ROOT"]
    serial = 1
    for idx in range(work.GetNumAtoms()):
        atom = work.GetAtomWithIdx(idx)
        sym = atom.GetSymbol()
        # Keep non-polar hydrogens implicit per AutoDock convention
        if sym == "H":
            nbrs = atom.GetNeighbors()
            if not (nbrs and nbrs[0].GetAtomicNum() in (7, 8, 16)):
                continue
        pos = conf.GetAtomPosition(idx)
        raw_q = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
        q = raw_q if math.isfinite(raw_q) else 0.0
        ad_type = _autodock_atom_type(atom)
        atom_name = f"{sym}{serial}"[:4].ljust(4)
        lines.append(
            f"ATOM  {serial:5d} {atom_name} LIG A   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {q:+6.3f} {ad_type:<2s}"
        )
        serial += 1
    lines.extend(["ENDROOT", "TORSDOF 0", ""])
    out_pdbqt.write_text("\n".join(lines), encoding="utf-8")


_AD_TYPE_TO_ATOMIC_NUM: dict[str, int] = {
    "A": 6,
    "C": 6,
    "N": 7,
    "NA": 7,
    "NS": 7,
    "NX": 7,
    "O": 8,
    "OA": 8,
    "OS": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "SA": 16,
    "CL": 17,
    "BR": 35,
    "I": 53,
    "B": 5,
    "SI": 14,
}

_RIGID_FALLBACK_WARNING = (
    "Meeko is not installed; docked rigid single-conformer Gasteiger PDBQT (TORSDOF 0). "
    "Binding energies and poses are not directly comparable to flexible torsion-tree Vina runs."
)


def _infer_pdbqt_atomic_num(ad_type: str, atom_name: str) -> int | None:
    up_ad = ad_type.strip().upper()
    if up_ad in ("H", "HD", "HS"):
        return 1
    if up_ad in _AD_TYPE_TO_ATOMIC_NUM:
        return _AD_TYPE_TO_ATOMIC_NUM[up_ad]
    cleaned = "".join(ch for ch in atom_name.strip() if ch.isalpha())
    if not cleaned:
        return None
    pt = Chem.GetPeriodicTable()
    for width in (2, 1):
        if len(cleaned) >= width:
            sym = cleaned[:width].capitalize()
            try:
                z = int(pt.GetAtomicNumber(sym))
            except RuntimeError:
                z = 0
            if z > 0:
                return z
    return None


def _assign_connectivity_by_covalent_radii(mol: Chem.Mol, scale: float) -> Chem.Mol:
    pt = Chem.GetPeriodicTable()
    conf = mol.GetConformer(0)
    rw = Chem.RWMol(mol)
    n = rw.GetNumAtoms()
    for i in range(n):
        ri = pt.GetRcovalent(rw.GetAtomWithIdx(i).GetAtomicNum())
        pi = conf.GetAtomPosition(i)
        for j in range(i + 1, n):
            rj = pt.GetRcovalent(rw.GetAtomWithIdx(j).GetAtomicNum())
            pj = conf.GetAtomPosition(j)
            dist = pi.Distance(pj)
            if 0.4 < dist <= scale * (ri + rj) and rw.GetBondBetweenAtoms(i, j) is None:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    return rw.GetMol()


def _bonds_physically_connected(mol: Chem.Mol, *, min_dist: float = 0.75, max_dist: float = 2.50) -> bool:
    if mol.GetNumConformers() == 0:
        return False
    conf = mol.GetConformer(0)
    for bond in mol.GetBonds():
        d = conf.GetAtomPosition(bond.GetBeginAtomIdx()).Distance(
            conf.GetAtomPosition(bond.GetEndAtomIdx())
        )
        if not (min_dist <= d <= max_dist):
            return False
    return True


def _pdbqt_top_pose_to_sdf(
    pdbqt_text: str,
    template_smiles: str,
    out_sdf: Path,
    *,
    vina_affinity_kcal: float,
) -> Path:
    """Reconstruct top-mode 3D ligand pose from Vina PDBQT onto the standardized RDKit template.

    Handles torsion-tree-reordered flexible PDBQTs via Meeko (when installed), ``REMARK INDEX MAP``,
    or 3D covalent-graph isomorphism against ``template_smiles``. Fails closed with ``ValueError``
    if atom counts, element composition, or 3D covalent connectivity disagree with the template
    (never fabricates an undocked conformer).
    """
    raw_template, _, _, _ = standardize_single_api_parent(template_smiles)
    mol_parent = Chem.Mol(raw_template)
    for atom in mol_parent.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)

    out_mol: Chem.Mol | None = None

    # 1. Native Meeko torsion-tree reconstruction when meeko is available
    try:
        from meeko import PDBQTMolecule, RDKitMolCreate  # type: ignore[import-not-found]

        pdbqt_mol = PDBQTMolecule(pdbqt_text, skip_typing=True)
        rdkit_mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
        if rdkit_mols and rdkit_mols[0] is not None:
            cand_meeko = Chem.RemoveHs(rdkit_mols[0])
            if (
                cand_meeko.GetNumAtoms() == mol_parent.GetNumAtoms()
                and cand_meeko.GetNumConformers() > 0
                and _bonds_physically_connected(cand_meeko)
            ):
                out_mol = Chem.Mol(cand_meeko)
    except (ImportError, ValueError, RuntimeError, TypeError, KeyError, IndexError):
        out_mol = None

    if out_mol is None:
        heavy_atoms: list[tuple[int, int, float, float, float]] = []
        index_map_pairs: list[tuple[int, int]] = []
        in_first_model = True

        for line in pdbqt_text.splitlines():
            if line.startswith("ENDMDL"):
                in_first_model = False
                break
            if not in_first_model:
                continue
            m_idx = _INDEX_MAP_RE.match(line.strip())
            if m_idx:
                toks = [int(t) for t in m_idx.group(1).split() if t.isdigit()]
                for k in range(0, len(toks) - 1, 2):
                    index_map_pairs.append((toks[k], toks[k + 1]))
                continue
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
                ad_type = line[77:79].strip() if len(line) >= 78 else ""
                atom_name = line[12:16].strip()
                z_num = _infer_pdbqt_atomic_num(ad_type, atom_name)
                if z_num is None or z_num == 1:
                    continue
                try:
                    serial = int(line[6:11].strip())
                except ValueError:
                    serial = len(heavy_atoms) + 1
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError as exc:
                    raise ValueError(f"Malformed coordinates in Vina PDBQT line: {line!r}") from exc
                heavy_atoms.append((z_num, serial, x, y, z))

        expected_n = mol_parent.GetNumAtoms()
        if len(heavy_atoms) != expected_n:
            raise ValueError(
                f"Vina PDBQT heavy-atom count ({len(heavy_atoms)}) disagrees with template "
                f"({expected_n}); refusing to fabricate an undocked pose."
            )
        pdbqt_elements = Counter(item[0] for item in heavy_atoms)
        tmpl_elements = Counter(a.GetAtomicNum() for a in mol_parent.GetAtoms())
        if pdbqt_elements != tmpl_elements:
            raise ValueError(
                f"Vina PDBQT element composition ({dict(pdbqt_elements)}) disagrees with "
                f"template ({dict(tmpl_elements)})."
            )

        # 2. Try explicit Meeko REMARK INDEX MAP when present
        if index_map_pairs:
            serial_to_atom = {serial: (z_num, x, y, z) for z_num, serial, x, y, z in heavy_atoms}
            for mol_first in (True, False):
                pairs = index_map_pairs if mol_first else [(b, a) for a, b in index_map_pairs]
                heavy_mapped = [(m_i, serial_to_atom[p_s]) for m_i, p_s in pairs if p_s in serial_to_atom]
                if len(heavy_mapped) != expected_n:
                    continue
                heavy_mapped.sort(key=lambda item: item[0])
                trial = Chem.Mol(mol_parent)
                conf = Chem.Conformer(expected_n)
                elems_match = True
                for idx, (_orig_i, (z_num, x, y, z)) in enumerate(heavy_mapped):
                    if trial.GetAtomWithIdx(idx).GetAtomicNum() != z_num:
                        elems_match = False
                        break
                    conf.SetAtomPosition(idx, Point3D(x, y, z))
                if not elems_match:
                    continue
                trial.RemoveAllConformers()
                trial.AddConformer(conf, assignId=True)
                if _bonds_physically_connected(trial):
                    Chem.AssignStereochemistryFrom3D(trial)
                    out_mol = trial
                    break

        # 3. 3D covalent-graph isomorphism against template (handles arbitrary torsion-tree permutations)
        if out_mol is None:
            rw = Chem.RWMol()
            raw_conf = Chem.Conformer(expected_n)
            for idx, (z_num, _serial, x, y, z) in enumerate(heavy_atoms):
                rw.AddAtom(Chem.Atom(z_num))
                raw_conf.SetAtomPosition(idx, Point3D(x, y, z))
            raw_mol = rw.GetMol()
            raw_mol.AddConformer(raw_conf, assignId=True)

            for builder in ("rdkit", "cov_1.28", "cov_1.38", "cov_1.55"):
                candidate = Chem.Mol(raw_mol)
                try:
                    if builder == "rdkit":
                        rdDetermineBonds.DetermineConnectivity(candidate)
                    elif builder == "cov_1.28":
                        candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.28)
                    elif builder == "cov_1.38":
                        candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.38)
                    else:
                        candidate = _assign_connectivity_by_covalent_radii(candidate, scale=1.55)
                    for atom in candidate.GetAtoms():
                        atom.SetNoImplicit(False)
                        atom.SetNumRadicalElectrons(0)
                    assigned = AllChem.AssignBondOrdersFromTemplate(mol_parent, candidate)
                    Chem.SanitizeMol(assigned)
                    if not _bonds_physically_connected(assigned):
                        continue
                    match = assigned.GetSubstructMatch(mol_parent)
                    if len(match) == expected_n:
                        reordered = Chem.Mol(mol_parent)
                        reordered_conf = Chem.Conformer(expected_n)
                        assigned_conf = assigned.GetConformer(0)
                        for tmpl_idx, assigned_idx in enumerate(match):
                            pos = assigned_conf.GetAtomPosition(assigned_idx)
                            reordered_conf.SetAtomPosition(tmpl_idx, Point3D(pos.x, pos.y, pos.z))
                        reordered.RemoveAllConformers()
                        reordered.AddConformer(reordered_conf, assignId=True)
                        Chem.AssignStereochemistryFrom3D(reordered)
                        out_mol = reordered
                    else:
                        Chem.AssignStereochemistryFrom3D(assigned)
                        out_mol = assigned
                    break
                except ValueError:
                    continue

    if out_mol is None:
        raise ValueError(
            "Failed to reconstruct a valid 3D ligand pose matching template covalent connectivity from Vina PDBQT."
        )

    out_mol.SetProp("_Name", out_sdf.stem)
    out_mol.SetProp("vina_affinity_kcal", f"{vina_affinity_kcal:.4f}")
    writer = Chem.SDWriter(str(out_sdf))
    writer.write(out_mol)
    writer.close()
    return out_sdf


class VinaBackend:
    """AutoDock Vina pocket-box docking baseline backend (raw negative ``kcal/mol``, lower is better)."""

    name: str = "vina"

    def __init__(
        self,
        *,
        vina_bin: Path | str | None = None,
        timeout_sec: int = 600,
        allow_rigid_fallback: bool = True,
        model_version: str = "vina-1.2.5",
        executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("VinaBackend requires a non-empty model_version.")
        resolved_bin = str(vina_bin) if vina_bin is not None else (shutil.which("vina") or "vina")
        self.vina_bin = resolved_bin
        self.timeout_sec = int(timeout_sec)
        self.allow_rigid_fallback = bool(allow_rigid_fallback)
        self.model_version = model_version.strip()
        self.capabilities = BackendCapabilities(
            supports_cofactors=False,
            supports_msa=False,
            requires_receptor_structure=True,
            outputs_affinity=True,
            supports_batching=False,
            supported_pose_formats=["sdf"],
            default_primary_score="vina_affinity_kcal",
            score_direction="lower_is_better",
        )
        self.executor: ComputeExecutor = executor or LocalVenvExecutor()

    def is_available(self) -> bool:
        bin_path = Path(self.vina_bin)
        has_bin = bin_path.is_file() or shutil.which(self.vina_bin) is not None
        return has_bin and self.executor.is_available()

    def build_cli_cmd(
        self,
        *,
        receptor_path: Path,
        ligand_pdbqt: Path,
        out_pdbqt: Path,
        center: tuple[float, float, float],
        box: tuple[float, float, float],
        preset: str,
    ) -> list[str]:
        exhaustiveness = "4" if preset == "fast" else "8"
        return [
            str(self.vina_bin),
            "--receptor",
            str(receptor_path),
            "--ligand",
            str(ligand_pdbqt),
            "--center_x",
            f"{center[0]:.3f}",
            "--center_y",
            f"{center[1]:.3f}",
            "--center_z",
            f"{center[2]:.3f}",
            "--size_x",
            f"{box[0]:.3f}",
            "--size_y",
            f"{box[1]:.3f}",
            "--size_z",
            f"{box[2]:.3f}",
            "--exhaustiveness",
            exhaustiveness,
            "--seed",
            "42",
            "--out",
            str(out_pdbqt),
        ]

    def _prepare_ligand_pdbqt(self, mol_h: Chem.Mol, out_pdbqt: Path) -> str:
        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore[import-not-found]

            prep = MoleculePreparation()
            setups = prep.prepare(mol_h)
            pdbqt_str, is_ok, err = PDBQTWriterLegacy.write_string(setups[0])
            if is_ok and pdbqt_str.strip():
                out_pdbqt.write_text(pdbqt_str, encoding="utf-8")
                return "meeko_flexible"
            _ = err
        except ImportError as exc:
            if not self.allow_rigid_fallback:
                raise RuntimeError(
                    "VinaBackend requires optional `meeko` package for flexible torsion-tree ligand "
                    "preparation (or pass allow_rigid_fallback=True)."
                ) from exc
        if not self.allow_rigid_fallback:
            raise RuntimeError("Meeko failed to prepare flexible ligand PDBQT.")
        _write_rigid_pdbqt_fallback(mol_h, out_pdbqt)
        return "rigid_gasteiger_fallback"

    def predict(self, request: PredictionRequest) -> PredictionResult:
        receptor, center, box = _validate_docking_request(request, backend_label="VinaBackend")
        if not self.is_available():
            raise RuntimeError(f"AutoDock Vina binary not found ({self.vina_bin!r}).")

        mol_h, clean_smi = _embed_3d_ligand(request.ligand_smiles)
        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        lig_pdbqt = run_dir / "ligand.pdbqt"
        out_pdbqt = run_dir / "docked.pdbqt"
        out_sdf = run_dir / f"{request.target_slug}_{request.inchikey[:14]}_vina.sdf"

        prep_mode = self._prepare_ligand_pdbqt(mol_h, lig_pdbqt)
        cmd = self.build_cli_cmd(
            receptor_path=receptor,
            ligand_pdbqt=lig_pdbqt,
            out_pdbqt=out_pdbqt,
            center=center,
            box=box,
            preset=request.preset,
        )
        rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(cmd, timeout_sec=self.timeout_sec)
        if rc != 0:
            raise RuntimeError(
                f"AutoDock Vina exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
            )

        pdbqt_text = out_pdbqt.read_text(encoding="utf-8") if out_pdbqt.is_file() else ""
        m = _VINA_REMARK_RE.search(pdbqt_text) or _VINA_TABLE_RE.search(stdout)
        if m is None:
            raise RuntimeError(
                f"AutoDock Vina output contained no parseable binding energy for "
                f"{request.target_slug} + {request.inchikey}."
            )
        # Preserve raw un-negated Vina kcal/mol (e.g., -9.4 kcal/mol)
        raw_kcal = round(float(m.group(1)), 4)
        pose_sdf = _pdbqt_top_pose_to_sdf(
            pdbqt_text,
            clean_smi,
            out_sdf,
            vina_affinity_kcal=raw_kcal,
        )
        warnings_out = [_RIGID_FALLBACK_WARNING] if prep_mode == "rigid_gasteiger_fallback" else []
        scores = {"vina_affinity_kcal": raw_kcal}
        raw_metrics: dict[str, object] = {
            "vina_affinity_kcal": raw_kcal,
            "docked_pdbqt": str(out_pdbqt),
            "ligand_prep": prep_mode,
        }
        if warnings_out:
            raw_metrics["warnings"] = list(warnings_out)
        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=pose_sdf,
            scores=scores,
            primary_score=raw_kcal,
            primary_score_key="vina_affinity_kcal",
            score_direction="lower_is_better",
            raw_metrics=raw_metrics,
            warnings=warnings_out,
            wall_clock_sec=round(float(wall_sec), 3),
            peak_rss_mb=peak_rss,
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        return [self.predict(req) for req in requests]


class GninaBackend:
    """GNINA CNN-rescored pocket-box docking backend (``cnn_score`` higher is better)."""

    name: str = "gnina"

    def __init__(
        self,
        *,
        gnina_bin: Path | str | None = None,
        accelerator: str = "gpu",
        timeout_sec: int = 900,
        model_version: str = "gnina-1.1",
        executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("GninaBackend requires a non-empty model_version.")
        resolved_bin = str(gnina_bin) if gnina_bin is not None else (shutil.which("gnina") or "gnina")
        self.gnina_bin = resolved_bin
        self.accelerator = accelerator.strip().lower()
        self.timeout_sec = int(timeout_sec)
        self.model_version = model_version.strip()
        self.capabilities = BackendCapabilities(
            supports_cofactors=False,
            supports_msa=False,
            requires_receptor_structure=True,
            outputs_affinity=True,
            supports_batching=False,
            supported_pose_formats=["sdf"],
            default_primary_score="cnn_score",
            score_direction="higher_is_better",
        )
        self.executor: ComputeExecutor = executor or LocalVenvExecutor()

    def is_available(self) -> bool:
        bin_path = Path(self.gnina_bin)
        has_bin = bin_path.is_file() or shutil.which(self.gnina_bin) is not None
        return has_bin and self.executor.is_available()

    def build_cli_cmd(
        self,
        *,
        receptor_path: Path,
        ligand_sdf: Path,
        out_sdf: Path,
        center: tuple[float, float, float],
        box: tuple[float, float, float],
        preset: str,
    ) -> list[str]:
        exhaustiveness = "4" if preset == "fast" else "8"
        cmd = [
            str(self.gnina_bin),
            "-r",
            str(receptor_path),
            "-l",
            str(ligand_sdf),
            "--center_x",
            f"{center[0]:.3f}",
            "--center_y",
            f"{center[1]:.3f}",
            "--center_z",
            f"{center[2]:.3f}",
            "--size_x",
            f"{box[0]:.3f}",
            "--size_y",
            f"{box[1]:.3f}",
            "--size_z",
            f"{box[2]:.3f}",
            "--exhaustiveness",
            exhaustiveness,
            "--seed",
            "42",
            "-o",
            str(out_sdf),
        ]
        if self.accelerator == "cpu":
            cmd.append("--no_gpu")
        return cmd

    def predict(self, request: PredictionRequest) -> PredictionResult:
        receptor, center, box = _validate_docking_request(request, backend_label="GninaBackend")
        if not self.is_available():
            raise RuntimeError(f"GNINA binary not found ({self.gnina_bin!r}).")

        mol_h, _ = _embed_3d_ligand(request.ligand_smiles)
        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        in_sdf = run_dir / "ligand_in.sdf"
        out_sdf = run_dir / f"{request.target_slug}_{request.inchikey[:14]}_gnina.sdf"

        writer = Chem.SDWriter(str(in_sdf))
        writer.write(mol_h)
        writer.close()

        cmd = self.build_cli_cmd(
            receptor_path=receptor,
            ligand_sdf=in_sdf,
            out_sdf=out_sdf,
            center=center,
            box=box,
            preset=request.preset,
        )
        rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(cmd, timeout_sec=self.timeout_sec)
        if rc != 0:
            raise RuntimeError(
                f"GNINA exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
            )
        if not out_sdf.is_file():
            raise RuntimeError(
                f"GNINA exited 0 but produced no output .sdf at {out_sdf}."
            )

        top_mol: Chem.Mol | None = None
        with out_sdf.open("rb") as fh:
            for mol in Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=False):
                if mol is not None:
                    top_mol = mol
                    break
        if top_mol is None:
            raise RuntimeError(f"GNINA output SDF {out_sdf} contained no valid docked pose.")

        scores: dict[str, float] = {}
        tag_map = {
            "CNNscore": "cnn_score",
            "cnn_score": "cnn_score",
            "CNNaffinity": "cnn_affinity",
            "cnn_affinity": "cnn_affinity",
            "minimizedAffinity": "vina_affinity_kcal",
            "vina_affinity_kcal": "vina_affinity_kcal",
        }
        for raw_tag, out_key in tag_map.items():
            if top_mol.HasProp(raw_tag) and out_key not in scores:
                try:
                    val = float(top_mol.GetProp(raw_tag).strip())
                except ValueError:
                    continue
                if math.isfinite(val):
                    scores[out_key] = round(val, 4)

        if "cnn_score" not in scores:
            raise RuntimeError(
                f"GNINA output SDF {out_sdf} is missing required CNNscore property."
            )

        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=out_sdf,
            scores=scores,
            primary_score=scores["cnn_score"],
            primary_score_key="cnn_score",
            score_direction="higher_is_better",
            raw_metrics=dict(scores),
            wall_clock_sec=round(float(wall_sec), 3),
            peak_rss_mb=peak_rss,
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        return [self.predict(req) for req in requests]


__all__ = ["GninaBackend", "VinaBackend"]
