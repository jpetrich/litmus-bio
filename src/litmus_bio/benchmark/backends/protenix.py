"""Isolated-venv Protenix (AF3-style JSON) structure-prediction backend adapter."""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    ComputeExecutor,
    LocalVenvExecutor,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.chem.hygiene import standardize_single_api_parent
from litmus_bio.config import PROJECT_ROOT

PROTENIX_VENV_DIR = PROJECT_ROOT / ".venv-protenix"


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return round(num, 4) if math.isfinite(num) else None


def _extract_max_binder_chain_pair_iptm(
    raw_matrix: Any, *, n_protein_chains: int, binder_index: int
) -> float | None:
    """Extract max protein-binder ipTM from either a scalar, 2D matrix, or nested dict."""
    scalar = _finite_float(raw_matrix)
    if scalar is not None:
        return scalar

    candidates: list[float] = []
    if isinstance(raw_matrix, list) and binder_index < len(raw_matrix):
        row = raw_matrix[binder_index]
        if isinstance(row, list):
            for p_idx in range(min(n_protein_chains, len(row))):
                if p_idx != binder_index:
                    v = _finite_float(row[p_idx])
                    if v is not None:
                        candidates.append(v)
        for p_idx in range(min(n_protein_chains, len(raw_matrix))):
            if p_idx != binder_index and isinstance(raw_matrix[p_idx], list) and binder_index < len(raw_matrix[p_idx]):
                v = _finite_float(raw_matrix[p_idx][binder_index])
                if v is not None:
                    candidates.append(v)
    elif isinstance(raw_matrix, dict):
        b_sub = raw_matrix.get(str(binder_index)) or raw_matrix.get(binder_index)
        if isinstance(b_sub, dict):
            for p_idx in range(n_protein_chains):
                if p_idx != binder_index:
                    v = _finite_float(b_sub.get(str(p_idx), b_sub.get(p_idx)))
                    if v is not None:
                        candidates.append(v)
    return max(candidates) if candidates else None


def build_protenix_input_payload(requests: Sequence[PredictionRequest]) -> list[dict[str, Any]]:
    """Build AF3/Protenix-compatible JSON job list for one or more prediction requests."""
    jobs: list[dict[str, Any]] = []
    for idx, req in enumerate(requests):
        _, clean_smiles, _, _ = standardize_single_api_parent(req.ligand_smiles)
        job_name = f"job_{idx:04d}_{req.target_slug}_{req.inchikey}"
        sequences: list[dict[str, Any]] = []

        default_msa = (
            str(req.msa_path.resolve())
            if req.msa_path is not None and req.msa_path.exists()
            else None
        )
        if req.protein_chains:
            for ch in req.protein_chains:
                seq = str(ch.get("sequence") or req.protein_sequence).strip()
                p_obj: dict[str, Any] = {"sequence": seq, "count": 1}
                ch_msa = ch.get("msa") or ch.get("msa_path") or default_msa
                if ch_msa:
                    p_obj["msa"] = {"precomputed_msa_dir": str(ch_msa)}
                sequences.append({"proteinChain": p_obj})
        else:
            p_obj = {"sequence": req.protein_sequence.strip(), "count": 1}
            if default_msa:
                p_obj["msa"] = {"precomputed_msa_dir": default_msa}
            sequences.append({"proteinChain": p_obj})

        for cof in req.cofactors:
            ccd = str(cof.get("ccd") or "").strip().upper()
            if ccd:
                ccd_tag = ccd if ccd.startswith("CCD_") else f"CCD_{ccd}"
                sequences.append({"ligand": {"ligand": ccd_tag, "count": 1}})

        sequences.append({"ligand": {"ligand": clean_smiles, "count": 1}})
        jobs.append({"name": job_name, "sequences": sequences})
    return jobs


def _find_first(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


class ProtenixBackend:
    """Adapter executing ``protenix predict`` inside an isolated ``.venv-protenix`` environment."""

    name: str = "protenix"

    def __init__(
        self,
        *,
        venv_dir: Path = PROTENIX_VENV_DIR,
        protenix_bin: Path | None = None,
        timeout_sec: int = 1800,
        model_version: str = "protenix-0.5.0",
        executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("ProtenixBackend requires a non-empty model_version.")
        self.venv_dir = Path(venv_dir)
        self.protenix_bin = (
            Path(protenix_bin) if protenix_bin is not None else (self.venv_dir / "bin" / "protenix")
        )
        self.timeout_sec = int(timeout_sec)
        self.model_version = model_version.strip()
        self.capabilities = BackendCapabilities(
            supports_cofactors=True,
            supports_msa=True,
            requires_receptor_structure=False,
            outputs_affinity=False,
            supports_batching=True,
            supported_pose_formats=["cif"],
            default_primary_score="ranking_score",
            score_direction="higher_is_better",
        )
        self.executor: ComputeExecutor = executor or LocalVenvExecutor()

    def is_available(self) -> bool:
        return self.protenix_bin.exists() and self.executor.is_available()

    def build_cli_cmd(self, input_json: Path, out_dir: Path, *, preset: str) -> list[str]:
        n_cycle = "2" if preset == "fast" else "4"
        n_step = "50" if preset == "fast" else "200"
        return [
            str(self.protenix_bin),
            "predict",
            "--input",
            str(input_json),
            "--out_dir",
            str(out_dir),
            "--seeds",
            "42",
            "--N_cycle",
            n_cycle,
            "--N_step",
            n_step,
        ]

    def _parse_job_output(
        self,
        request: PredictionRequest,
        out_dir: Path,
        *,
        job_name: str,
        wall_sec: float,
        peak_rss: float | None,
        allow_missing_pose: bool = False,
    ) -> PredictionResult:
        primary_key = self.capabilities.default_primary_score
        job_dir = out_dir / job_name
        if job_dir.is_dir():
            cif_path = (
                _find_first(job_dir, f"{job_name}*sample_0.cif")
                or _find_first(job_dir, "*sample_0.cif")
                or _find_first(job_dir, "*.cif")
            )
            searched_label = str(job_dir)
        else:
            cif_path = (
                _find_first(out_dir, f"{job_name}_sample_0.cif")
                or _find_first(out_dir, f"{job_name}_*.cif")
            )
            searched_label = f"{out_dir} (prefix {job_name!r})"

        if cif_path is None:
            if allow_missing_pose:
                return PredictionResult(
                    target_hash=request.target_hash,
                    inchikey=request.inchikey,
                    backend=self.name,
                    model_version=self.model_version,
                    preset=request.preset,
                    pose_path=None,
                    scores={},
                    primary_score=None,
                    primary_score_key=primary_key,
                    score_direction="higher_is_better",
                    warnings=[
                        (
                            f"Protenix batch output missing .cif in {searched_label} "
                            f"for {request.target_slug} + {request.inchikey}."
                        )
                    ],
                    wall_clock_sec=round(float(wall_sec), 3),
                    peak_rss_mb=peak_rss,
                )
            raise RuntimeError(
                f"Protenix exited 0 but produced no .cif in {searched_label} "
                f"for {request.target_slug} + {request.inchikey}."
            )

        sample_match = re.search(r"sample_(\d+)$", cif_path.stem)
        sample_idx = sample_match.group(1) if sample_match is not None else None
        if job_dir.is_dir():
            if sample_idx is not None:
                conf_path = (
                    _find_first(job_dir, f"{job_name}*summary_confidence*sample_{sample_idx}.json")
                    or _find_first(job_dir, f"{job_name}*summary_confidence_{sample_idx}.json")
                    or _find_first(job_dir, f"*summary_confidence*sample_{sample_idx}.json")
                    or _find_first(job_dir, f"*summary_confidence_{sample_idx}.json")
                )
            else:
                conf_path = (
                    _find_first(job_dir, f"{job_name}*summary_confidence.json")
                    or _find_first(job_dir, "*summary_confidence.json")
                )
        else:
            if sample_idx is not None:
                conf_path = (
                    _find_first(out_dir, f"{job_name}*summary_confidence*sample_{sample_idx}.json")
                    or _find_first(out_dir, f"{job_name}*summary_confidence_{sample_idx}.json")
                )
            else:
                conf_path = _find_first(out_dir, f"{job_name}*summary_confidence.json")

        raw = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path else {}

        n_prot = len(request.protein_chains) if request.protein_chains else 1
        binder_idx = n_prot + len(request.cofactors)
        pair_iptm = _extract_max_binder_chain_pair_iptm(
            raw.get("chain_pair_iptm"),
            n_protein_chains=n_prot,
            binder_index=binder_idx,
        )
        ranking = _finite_float(raw.get("ranking_score"))
        ptm = _finite_float(raw.get("ptm"))
        iptm = pair_iptm if pair_iptm is not None else _finite_float(raw.get("iptm"))

        scores: dict[str, float] = {}
        if ranking is not None:
            scores["ranking_score"] = ranking
        if pair_iptm is not None:
            scores["chain_pair_iptm"] = pair_iptm
        if ptm is not None:
            scores["ptm"] = ptm
        if iptm is not None:
            scores["iptm"] = iptm

        primary_score = scores.get(primary_key)
        warnings_out: list[str] = []
        if primary_score is None:
            warnings_out.append(
                f"Protenix output is missing {primary_key!r} for {request.target_slug} + {request.inchikey}."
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
            iptm=iptm,
            raw_metrics=raw,
            warnings=warnings_out,
            wall_clock_sec=round(float(wall_sec), 3),
            peak_rss_mb=peak_rss,
        )

    def predict(self, request: PredictionRequest) -> PredictionResult:
        if not self.is_available():
            raise RuntimeError(f"Isolated Protenix binary not found at {self.protenix_bin}.")

        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = build_protenix_input_payload([request])
        job_name = str(payload[0]["name"])
        input_json = run_dir / f"{job_name}.json"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        input_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        cmd = self.build_cli_cmd(input_json, out_dir, preset=request.preset)
        rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(cmd, timeout_sec=self.timeout_sec)
        if rc != 0:
            raise RuntimeError(
                f"Protenix exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
            )
        return self._parse_job_output(
            request, out_dir, job_name=job_name, wall_sec=wall_sec, peak_rss=peak_rss
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        if not requests:
            return []
        if len(requests) == 1:
            return [self.predict(requests[0])]
        if not self.is_available():
            raise RuntimeError(f"Isolated Protenix binary not found at {self.protenix_bin}.")

        results_by_idx: dict[int, PredictionResult] = {}
        groups: dict[tuple[str, Path], list[tuple[int, PredictionRequest]]] = {}
        for idx, req in enumerate(requests):
            groups.setdefault((req.preset, req.output_dir.resolve()), []).append((idx, req))

        for (preset, base_out), items in groups.items():
            if len(items) == 1:
                idx0, req0 = items[0]
                results_by_idx[idx0] = self.predict(req0)
                continue

            batch_dir = base_out / f"_protenix_batch_{preset}_{len(items)}_{uuid.uuid4().hex[:12]}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            group_reqs = [req for _, req in items]
            payload = build_protenix_input_payload(group_reqs)
            input_json = batch_dir / "batch_jobs.json"
            out_dir = batch_dir / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            input_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

            cmd = self.build_cli_cmd(input_json, out_dir, preset=preset)
            rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(
                cmd, timeout_sec=self.timeout_sec * len(items)
            )
            if rc != 0:
                raise RuntimeError(
                    f"Protenix batch exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
                )

            per_wall = wall_sec / len(items)
            for (idx, req), job in zip(items, payload, strict=True):
                results_by_idx[idx] = self._parse_job_output(
                    req,
                    out_dir,
                    job_name=str(job["name"]),
                    wall_sec=per_wall,
                    peak_rss=peak_rss,
                    allow_missing_pose=True,
                )

        return [results_by_idx[i] for i in range(len(requests))]


__all__ = ["PROTENIX_VENV_DIR", "ProtenixBackend", "build_protenix_input_payload"]
