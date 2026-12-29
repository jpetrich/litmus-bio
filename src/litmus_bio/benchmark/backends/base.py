"""Core structure-prediction protocols, schemas, and subprocess compute executors."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import psutil
from pydantic import BaseModel, Field

from litmus_bio.config import mps_safe_env

ScoreDirection = Literal["higher_is_better", "lower_is_better"]
PoseFormat = Literal["cif", "pdb", "sdf"]


def normalize_score_direction(direction: str) -> ScoreDirection:
    """Normalize shorthand or canonical direction strings to ``ScoreDirection``."""
    if not isinstance(direction, str):
        raise TypeError("score_direction must be a string.")
    norm = direction.strip().lower()
    if norm in ("higher", "higher_is_better"):
        return "higher_is_better"
    if norm in ("lower", "lower_is_better"):
        return "lower_is_better"
    raise ValueError(
        f"Invalid score_direction {direction!r}; expected 'higher_is_better' or 'lower_is_better'."
    )


class BackendCapabilities(BaseModel):
    """Static capability descriptor advertised by a ``StructureBackend``."""

    supports_cofactors: bool = False
    supports_msa: bool = False
    requires_receptor_structure: bool = False
    outputs_affinity: bool = False
    supports_batching: bool = False
    supported_pose_formats: list[PoseFormat] = Field(default_factory=lambda: ["cif"])
    default_primary_score: str
    score_direction: ScoreDirection = "higher_is_better"


class PredictionRequest(BaseModel):
    """Model-agnostic 3D complex prediction or docking request."""

    target_slug: str
    target_hash: str
    protein_sequence: str
    protein_chains: list[dict[str, Any]] | None = None
    inchikey: str
    ligand_smiles: str
    preset: Literal["fast", "full", "mock"] = "full"
    msa_path: Path | None = None
    cofactors: list[dict[str, str]] = Field(default_factory=list)
    ligand_chain_id: str = "B"
    receptor_path: Path | None = None
    pocket_center: tuple[float, float, float] | None = None
    pocket_box_size: tuple[float, float, float] | None = None
    output_dir: Path
    extra_params: dict[str, Any] = Field(default_factory=dict)


class PredictionResult(BaseModel):
    """Normalized structure-prediction or docking output preserving raw score units."""

    target_hash: str
    inchikey: str
    backend: str
    model_version: str
    preset: Literal["fast", "full", "mock"]
    pose_path: Path | None = None
    generated_msa_path: Path | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    primary_score: float | None = None
    primary_score_key: str
    score_direction: ScoreDirection = "higher_is_better"
    affinity_pred_value: float | None = None
    affinity_probability: float | None = None
    iptm: float | None = None
    plddt_ligand: float | None = None
    raw_metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    wall_clock_sec: float = 0.0
    peak_rss_mb: float | None = None


@runtime_checkable
class ComputeExecutor(Protocol):
    """Decoupled subprocess execution interface for local virtualenvs and container runtimes."""

    name: str

    def is_available(self) -> bool:
        """Return True when the underlying execution runtime is reachable."""
        ...

    def run(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout_sec: int = 1800,
    ) -> tuple[int, str, str, float, float]:
        """Execute ``cmd`` and return ``(returncode, stdout, stderr, wall_sec, peak_rss_mb)``."""
        ...


@runtime_checkable
class StructureBackend(Protocol):
    """Pluggable 3D co-folding, docking, or external pose-import backend."""

    name: str
    model_version: str
    capabilities: BackendCapabilities

    def is_available(self) -> bool:
        """Return True when required binaries, virtualenvs, or input files are available."""
        ...

    def predict(self, request: PredictionRequest) -> PredictionResult:
        """Predict or import a single target-ligand complex."""
        ...

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        """Predict or import a batch of target-ligand complexes in request order."""
        ...


def _sample_tree_rss_mb(ps_proc: psutil.Process) -> float:
    rss = ps_proc.memory_info().rss
    for child in ps_proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return rss / (1024.0 * 1024.0)


class LocalVenvExecutor:
    """Subprocess executor with recursive RSS monitoring and optional Apple MPS fallback env."""

    name: str = "local_venv"

    def __init__(
        self,
        *,
        use_mps_safe_env: bool = False,
        poll_interval_sec: float = 0.1,
    ) -> None:
        self.use_mps_safe_env = use_mps_safe_env
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))

    def is_available(self) -> bool:
        return True

    def run(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout_sec: int = 1800,
    ) -> tuple[int, str, str, float, float]:
        merged_env = mps_safe_env() if self.use_mps_safe_env else os.environ.copy()
        if env:
            merged_env.update(env)

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=merged_env,
            cwd=str(cwd) if cwd is not None else None,
        )
        peak_rss_mb = 0.0
        ps_proc: psutil.Process | None = None
        try:
            ps_proc = psutil.Process(proc.pid)
            peak_rss_mb = max(peak_rss_mb, _sample_tree_rss_mb(ps_proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            ps_proc = None

        deadline = t0 + timeout_sec
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                proc.kill()
                proc.communicate()
                raise TimeoutError(
                    f"Subprocess {cmd[0]!r} exceeded timeout ({timeout_sec}s)."
                )
            wait_slice = min(self.poll_interval_sec, remaining)
            try:
                stdout, stderr = proc.communicate(timeout=wait_slice)
                break
            except subprocess.TimeoutExpired:
                if ps_proc is not None:
                    try:
                        peak_rss_mb = max(peak_rss_mb, _sample_tree_rss_mb(ps_proc))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

        wall_sec = time.perf_counter() - t0
        return int(proc.returncode or 0), stdout, stderr, wall_sec, round(peak_rss_mb, 1)


class DockerExecutor:
    """Containerized subprocess executor mounting input/output directories into a pinned image."""

    name: str = "docker"

    def __init__(
        self,
        image: str,
        *,
        docker_bin: str = "docker",
        gpus: str | None = None,
        mounts: Sequence[tuple[Path, Path]] = (),
        inner_executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(image, str) or not image.strip():
            raise ValueError("DockerExecutor requires a non-empty container image reference.")
        self.image = image.strip()
        self.docker_bin = docker_bin
        self.gpus = gpus
        self.mounts = list(mounts)
        self._inner = inner_executor or LocalVenvExecutor()

    def is_available(self) -> bool:
        return shutil.which(self.docker_bin) is not None and self._inner.is_available()

    def build_docker_cmd(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> list[str]:
        docker_cmd: list[str] = [self.docker_bin, "run", "--rm"]
        if self.gpus:
            docker_cmd.extend(["--gpus", self.gpus])

        mounted_hosts: set[Path] = set()
        for host_dir, container_dir in self.mounts:
            resolved_host = Path(host_dir).resolve()
            mounted_hosts.add(resolved_host)
            docker_cmd.extend(["-v", f"{resolved_host}:{container_dir}:rw"])

        if cwd is not None:
            resolved_cwd = Path(cwd).resolve()
            if resolved_cwd not in mounted_hosts:
                docker_cmd.extend(["-v", f"{resolved_cwd}:{resolved_cwd}:rw"])
            docker_cmd.extend(["-w", str(resolved_cwd)])

        if env:
            for key in sorted(env):
                docker_cmd.extend(["-e", f"{key}={env[key]}"])

        docker_cmd.append(self.image)
        docker_cmd.extend(cmd)
        return docker_cmd

    def run(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout_sec: int = 1800,
    ) -> tuple[int, str, str, float, float]:
        docker_cmd = self.build_docker_cmd(cmd, env=env, cwd=cwd)
        return self._inner.run(docker_cmd, cwd=None, timeout_sec=timeout_sec)


__all__ = [
    "BackendCapabilities",
    "ComputeExecutor",
    "DockerExecutor",
    "LocalVenvExecutor",
    "PoseFormat",
    "PredictionRequest",
    "PredictionResult",
    "ScoreDirection",
    "StructureBackend",
    "normalize_score_direction",
]
