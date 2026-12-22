"""Standalone isolated-venv Boltz-2 MPS co-folding backend for litmus-bio."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import psutil
import yaml
from pydantic import BaseModel, Field

from litmus_bio.config import BOLTZ_VENV_DIR, MSA_CACHE_DIR, mps_safe_env

BOLTZ_CACHE_DIR = Path(os.environ.get("BOLTZ_CACHE_DIR", "~/.boltz")).expanduser()


class CoFoldRequest(BaseModel):
    target_slug: str
    target_hash: str
    protein_sequence: str
    inchikey: str
    ligand_smiles: str
    preset: Literal["fast", "full", "mock"] = "full"
    msa_path: Path | None = None
    cofactors: list[dict[str, str]] = Field(default_factory=list)
    ligand_chain_id: str = "B"
    output_dir: Path


class CoFoldResult(BaseModel):
    target_hash: str
    inchikey: str
    model_version: str
    preset: Literal["fast", "full", "mock"]
    backend: str
    cif_path: Path | None = None
    generated_msa_path: Path | None = None
    confidence_json: dict[str, Any] = Field(default_factory=dict)
    affinity_json: dict[str, Any] = Field(default_factory=dict)
    affinity_pred_value: float | None = None
    affinity_probability: float | None = None
    iptm: float | None = None
    plddt_ligand: float | None = None
    wall_clock_sec: float = 0.0
    peak_rss_mb: float | None = None


def build_boltz_yaml_dict(request: CoFoldRequest) -> dict[str, Any]:
    protein_entry: dict[str, Any] = {"id": "A", "sequence": request.protein_sequence}
    if request.msa_path is not None and request.msa_path.exists():
        protein_entry["msa"] = str(request.msa_path.resolve())
    sequences: list[dict[str, Any]] = [{"protein": protein_entry}]
    for cof in request.cofactors:
        sequences.append({"ligand": {"id": cof["chain_id"], "ccd": cof["ccd"]}})
    sequences.append({"ligand": {"id": request.ligand_chain_id, "smiles": request.ligand_smiles}})
    return {
        "version": 1,
        "sequences": sequences,
        "properties": [{"affinity": {"binder": request.ligand_chain_id}}],
    }


def extract_confidence_metrics(
    conf_data: dict[str, Any], *, binder_chain_index: int = 1
) -> tuple[float | None, float | None]:
    iptm = None
    pair_iptm = conf_data.get("pair_chains_iptm")
    if isinstance(pair_iptm, dict) and binder_chain_index > 1:
        b_key = str(binder_chain_index)
        if isinstance(pair_iptm.get(b_key), dict) and "0" in pair_iptm[b_key]:
            iptm = pair_iptm[b_key]["0"]
        elif isinstance(pair_iptm.get("0"), dict) and b_key in pair_iptm["0"]:
            iptm = pair_iptm["0"][b_key]
    if iptm is None:
        iptm = conf_data.get("ligand_iptm") or conf_data.get("iptm") or conf_data.get("protein_iptm")
    plddt = conf_data.get("complex_iplddt") or conf_data.get("complex_plddt")
    iptm_f = round(float(iptm), 4) if iptm is not None else None
    plddt_f = (
        round(float(plddt) * 100.0, 2)
        if (plddt is not None and float(plddt) <= 1.0)
        else (round(float(plddt), 2) if plddt is not None else None)
    )
    return iptm_f, plddt_f


def extract_affinity_metrics(aff_data: dict[str, Any]) -> tuple[float | None, float | None]:
    val = aff_data.get("affinity_pred_value")
    prob = aff_data.get("affinity_probability_binary")
    return (
        round(float(val), 4) if val is not None else None,
        round(float(prob), 4) if prob is not None else None,
    )


def _find_first(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


class LocalBoltzMPSRunner:
    """Runs `boltz predict` locally inside isolated `.venv-boltz` on Apple Silicon MPS."""

    model_version = "boltz-2.2.1"
    backend_name = "local_mps"

    def __init__(
        self,
        venv_dir: Path = BOLTZ_VENV_DIR,
        cache_dir: Path = BOLTZ_CACHE_DIR,
        timeout_sec: int = 1800,
        accelerator: str = "gpu",
    ) -> None:
        self.venv_dir = venv_dir
        self.boltz_bin = venv_dir / "bin" / "boltz"
        self.cache_dir = cache_dir
        self.timeout_sec = timeout_sec
        self.accelerator = accelerator

    def is_available(self) -> bool:
        return self.boltz_bin.exists()

    def _run_with_rss_monitor(self, cmd: list[str], env: dict[str, str]) -> tuple[int, str, str, float, float]:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        peak_rss_mb = 0.0
        ps_proc = psutil.Process(proc.pid)
        deadline = t0 + self.timeout_sec
        while proc.poll() is None:
            if time.perf_counter() > deadline:
                proc.kill()
                raise TimeoutError(f"Boltz subprocess exceeded timeout ({self.timeout_sec}s).")
            try:
                rss = ps_proc.memory_info().rss
                for child in ps_proc.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak_rss_mb = max(peak_rss_mb, rss / (1024 * 1024))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            time.sleep(0.5)
        stdout, stderr = proc.communicate()
        return proc.returncode, stdout, stderr, time.perf_counter() - t0, round(peak_rss_mb, 1)

    def cofold(self, request: CoFoldRequest) -> CoFoldResult:
        if not self.is_available():
            raise RuntimeError(f"Isolated Boltz virtualenv not found at {self.boltz_bin}.")

        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        input_yaml = run_dir / f"{request.target_slug}_{request.inchikey[:14]}.yaml"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        with input_yaml.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(build_boltz_yaml_dict(request), fh, sort_keys=False)

        use_cached_msa = request.msa_path is not None and request.msa_path.exists()
        cmd = [
            str(self.boltz_bin), "predict", str(input_yaml),
            "--out_dir", str(out_dir), "--cache", str(self.cache_dir),
            "--model", "boltz2", "--accelerator", self.accelerator, "--devices", "1",
            "--output_format", "mmcif", "--num_workers", "0", "--no_kernels", "--seed", "42", "--override",
        ]
        if not use_cached_msa:
            cmd.append("--use_msa_server")
        if request.preset == "fast":
            cmd.extend(["--recycling_steps", "2", "--sampling_steps", "50", "--diffusion_samples", "1",
                        "--sampling_steps_affinity", "50", "--diffusion_samples_affinity", "1"])
        else:
            cmd.extend(["--use_potentials", "--recycling_steps", "3", "--sampling_steps", "200",
                        "--diffusion_samples", "1", "--sampling_steps_affinity", "200", "--diffusion_samples_affinity", "3"])

        rc, stdout, stderr, wall_sec, peak_rss = self._run_with_rss_monitor(cmd, mps_safe_env())
        if rc != 0:
            raise RuntimeError(f"Boltz-2 exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}")

        cif_path = _find_first(out_dir, "*_model_0.cif")
        if cif_path is None:
            raise RuntimeError(
                f"Boltz-2 exited 0 but produced no .cif for {request.target_slug} + {request.inchikey}.\n"
                f"STDOUT:\n{stdout[-1000:]}\nSTDERR:\n{stderr[-1000:]}"
            )
        conf_path = _find_first(out_dir, "confidence_*_model_0.json")
        aff_path = _find_first(out_dir, "affinity_*.json")
        gen_msa = _find_first(out_dir, "*uniref*.a3m") or _find_first(out_dir, "*.a3m")

        conf_data = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path else {}
        aff_data = json.loads(aff_path.read_text(encoding="utf-8")) if aff_path else {}
        val, prob = extract_affinity_metrics(aff_data)
        iptm, plddt = extract_confidence_metrics(conf_data, binder_chain_index=1 + len(request.cofactors))

        return CoFoldResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            model_version=self.model_version,
            preset=request.preset,
            backend=self.backend_name,
            cif_path=cif_path,
            generated_msa_path=gen_msa,
            confidence_json=conf_data,
            affinity_json=aff_data,
            affinity_pred_value=val,
            affinity_probability=prob,
            iptm=iptm,
            plddt_ligand=plddt,
            wall_clock_sec=wall_sec,
            peak_rss_mb=peak_rss,
        )


__all__ = [
    "BOLTZ_CACHE_DIR",
    "MSA_CACHE_DIR",
    "CoFoldRequest",
    "CoFoldResult",
    "LocalBoltzMPSRunner",
    "build_boltz_yaml_dict",
    "extract_affinity_metrics",
    "extract_confidence_metrics",
]
