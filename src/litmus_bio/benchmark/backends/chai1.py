"""Isolated-venv Chai-1 structure-prediction backend adapter."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    ComputeExecutor,
    LocalVenvExecutor,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.config import PROJECT_ROOT

CHAI_VENV_DIR = PROJECT_ROOT / ".venv-chai"


def _scalar_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        val = float(val.reshape(-1)[0])
    elif isinstance(val, (list, tuple)):
        if not val:
            return None
        return _scalar_float(val[0])
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(num, 4) if math.isfinite(num) else None


_COFACTOR_CCD_SMILES: dict[str, str] = {
    "ADP": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",
    "AKG": "O=C(O)CCC(=O)C(=O)O",
    "AMP": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O",
    "ATP": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O",
    "CA": "[Ca+2]",
    "FAD": "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)c2cc1C",
    "FE": "[Fe+3]",
    "FE2": "[Fe+2]",
    "FMN": "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)O)c2cc1C",
    "GDP": "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1",
    "GTP": "Nc1nc2c(ncn2[C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1",
    "MG": "[Mg+2]",
    "MN": "[Mn+2]",
    "NAD": "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1",
    "NAI": "NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1",
    "NAP": "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](OP(=O)(O)O)[C@@H]3O)[C@@H](O)[C@H]2O)c1",
    "NDP": "NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](OP(=O)(O)O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1",
    "SAH": "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O",
    "SAM": "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O",
    "ZN": "[Zn+2]",
}


def build_chai_fasta(request: PredictionRequest) -> str:
    """Render a Chai-1 multi-entity FASTA containing protein chain(s), cofactors, and ligand SMILES."""
    _, clean_smiles, _, _ = standardize_single_api_parent(request.ligand_smiles)
    lines: list[str] = []
    if request.protein_chains:
        for idx, ch in enumerate(request.protein_chains):
            cid = str(ch.get("id") or ch.get("chain_id") or chr(ord("A") + idx)).strip()
            seq = str(ch.get("sequence") or request.protein_sequence).strip()
            lines.append(f">protein|name=chain_{cid}")
            lines.append(seq)
    else:
        lines.append(">protein|name=chain_A")
        lines.append(request.protein_sequence.strip())

    for cof in request.cofactors:
        cof_id = str(cof.get("chain_id") or "cofactor").strip()
        raw_cof_smi = str(cof.get("smiles") or "").strip()
        if raw_cof_smi:
            lines.append(f">ligand|name=cofactor_{cof_id}")
            lines.append(raw_cof_smi)
        elif cof.get("ccd"):
            ccd = str(cof["ccd"]).strip().upper()
            mapped_smi = _COFACTOR_CCD_SMILES.get(ccd)
            if mapped_smi is None:
                raise ValueError(
                    f"Chai-1 FASTA `>ligand` entities require a SMILES string; cofactor CCD {ccd!r} "
                    "is not in the built-in CCD-to-SMILES table and no explicit `smiles` was supplied."
                )
            lines.append(f">ligand|name=cofactor_{cof_id}_{ccd}")
            lines.append(mapped_smi)

    lines.append(f">ligand|name=ligand_{request.ligand_chain_id}")
    lines.append(clean_smiles)
    return "\n".join(lines) + "\n"



class Chai1Backend:
    """Adapter executing ``chai-lab fold`` inside an isolated ``.venv-chai`` environment."""

    name: str = "chai1"

    def __init__(
        self,
        *,
        venv_dir: Path = CHAI_VENV_DIR,
        chai_bin: Path | None = None,
        timeout_sec: int = 1800,
        use_msa_server: bool = True,
        model_version: str = "chai-1-0.5",
        executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Chai1Backend requires a non-empty model_version.")
        self.venv_dir = Path(venv_dir)
        self.chai_bin = Path(chai_bin) if chai_bin is not None else (self.venv_dir / "bin" / "chai-lab")
        self.timeout_sec = int(timeout_sec)
        self.use_msa_server = bool(use_msa_server)
        self.model_version = model_version.strip()
        self.capabilities = BackendCapabilities(
            supports_cofactors=True,
            supports_msa=True,
            requires_receptor_structure=False,
            outputs_affinity=False,
            supports_batching=False,
            supported_pose_formats=["cif"],
            default_primary_score="aggregate_score",
            score_direction="higher_is_better",
        )
        self.executor: ComputeExecutor = executor or LocalVenvExecutor()

    def is_available(self) -> bool:
        return self.chai_bin.exists() and self.executor.is_available()

    def build_cli_cmd(self, fasta_path: Path, out_dir: Path, *, request: PredictionRequest) -> list[str]:
        recycles = "1" if request.preset == "fast" else "3"
        timesteps = "50" if request.preset == "fast" else "200"
        cmd: list[str] = [
            str(self.chai_bin),
            "fold",
            str(fasta_path),
            str(out_dir),
            "--num-trunk-recycles",
            recycles,
            "--num-diffn-timesteps",
            timesteps,
            "--seed",
            "42",
        ]
        if request.msa_path is not None and request.msa_path.exists():
            msa_dir = request.msa_path if request.msa_path.is_dir() else request.msa_path.parent
            cmd.extend(["--msa-directory", str(msa_dir)])
        elif self.use_msa_server:
            cmd.append("--use-msa-server")
        return cmd

    def _parse_scores(self, out_dir: Path) -> tuple[dict[str, float], dict[str, Any]]:
        raw: dict[str, Any] = {}
        scores: dict[str, float] = {}

        json_matches = sorted(out_dir.rglob("scores.model_idx_0.json"))
        if len(json_matches) > 1:
            raise RuntimeError(f"Ambiguous Chai-1 score files in {out_dir}: {json_matches}")
        if json_matches:
            raw = json.loads(json_matches[0].read_text(encoding="utf-8"))
        else:
            npz_matches = sorted(out_dir.rglob("scores.model_idx_0.npz"))
            if len(npz_matches) > 1:
                raise RuntimeError(f"Ambiguous Chai-1 score archives in {out_dir}: {npz_matches}")
            if npz_matches:
                with np.load(npz_matches[0], allow_pickle=False) as archive:
                    for key in archive.files:
                        arr = archive[key]
                        raw[key] = arr.tolist()

        for key in ("aggregate_score", "iptm", "ptm"):
            val = _scalar_float(raw.get(key))
            if val is not None:
                scores[key] = val
        return scores, raw

    def predict(self, request: PredictionRequest) -> PredictionResult:
        if not self.is_available():
            raise RuntimeError(f"Isolated Chai-1 binary not found at {self.chai_bin}.")

        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        fasta_path = run_dir / f"{request.target_slug}_{request.inchikey[:14]}.fasta"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        fasta_path.write_text(build_chai_fasta(request), encoding="utf-8")
        cmd = self.build_cli_cmd(fasta_path, out_dir, request=request)
        rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(cmd, timeout_sec=self.timeout_sec)
        if rc != 0:
            raise RuntimeError(
                f"Chai-1 exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
            )

        cif_matches = sorted(out_dir.rglob("pred.model_idx_0.cif"))
        if len(cif_matches) > 1:
            raise RuntimeError(
                f"Ambiguous Chai-1 pred.model_idx_0.cif outputs in {out_dir}: {cif_matches}"
            )
        cif_path = cif_matches[0] if cif_matches else None
        if cif_path is None:
            raise RuntimeError(
                f"Chai-1 exited 0 but produced no pred.model_idx_0.cif in {out_dir} "
                f"for {request.target_slug} + {request.inchikey}."
            )

        scores, raw = self._parse_scores(out_dir)
        primary_key = self.capabilities.default_primary_score
        primary_score = scores.get(primary_key)
        warnings_out: list[str] = []
        if primary_score is None:
            warnings_out.append(
                f"Chai-1 output is missing {primary_key!r} for {request.target_slug} + {request.inchikey}."
            )
        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=cif_path,
            scores=scores,
            primary_score=primary_score,
            primary_score_key=primary_key,
            score_direction="higher_is_better",
            iptm=scores.get("iptm"),
            raw_metrics=raw,
            warnings=warnings_out,
            wall_clock_sec=round(float(wall_sec), 3),
            peak_rss_mb=peak_rss,
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        return [self.predict(req) for req in requests]


__all__ = ["CHAI_VENV_DIR", "Chai1Backend", "build_chai_fasta"]
