"""Boltz-2 co-folding backend supporting MPS/CUDA accelerators, multimer ipTM, and YAML batching."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from litmus_bio.benchmark.backends.base import (
    BackendCapabilities,
    ComputeExecutor,
    LocalVenvExecutor,
    PredictionRequest,
    PredictionResult,
)
from litmus_bio.config import BOLTZ_VENV_DIR, MSA_CACHE_DIR, mps_safe_env

BOLTZ_CACHE_DIR = Path(os.environ.get("BOLTZ_CACHE_DIR", "~/.boltz")).expanduser()


class CoFoldRequest(BaseModel):
    """Backwards-compatible Boltz-2 co-folding request schema."""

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
    output_dir: Path


class CoFoldResult(BaseModel):
    """Backwards-compatible Boltz-2 co-folding result schema."""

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
    max_protein_pair_iptm: float | None = None
    per_chain_pair_iptm: dict[str, float] = Field(default_factory=dict)
    ligand_iptm: float | None = None
    protein_iptm: float | None = None
    complex_iptm: float | None = None
    wall_clock_sec: float = 0.0
    peak_rss_mb: float | None = None


def _coerce_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _first_finite(conf_data: dict[str, Any], keys: Sequence[str]) -> float | None:
    for k in keys:
        val = _coerce_finite_float(conf_data.get(k))
        if val is not None:
            return val
    return None


def _candidate_dict_keys(key: int | str) -> list[Any]:
    """Generate equivalent lookup keys across int, numeric-str, and uppercase chain-ID forms."""
    s = str(key).strip()
    out: list[Any] = [key]
    if s not in out:
        out.append(s)
    if s.isdigit():
        idx = int(s)
        if idx not in out:
            out.append(idx)
        if 0 <= idx < 26:
            letter = chr(ord("A") + idx)
            if letter not in out:
                out.append(letter)
    elif len(s) == 1 and "A" <= s.upper() <= "Z":
        idx = ord(s.upper()) - ord("A")
        for alt in (s.upper(), str(idx), idx):
            if alt not in out:
                out.append(alt)
    return out


def _lookup_mapping(mapping: dict[Any, Any], key: int | str) -> tuple[bool, Any]:
    for cand in _candidate_dict_keys(key):
        if cand in mapping:
            return True, mapping[cand]
    return False, None


def _same_chain_key(a: int | str, b: int | str) -> bool:
    return bool(set(_candidate_dict_keys(a)) & set(_candidate_dict_keys(b)))


def _resolve_protein_entries(
    request: CoFoldRequest | PredictionRequest,
) -> list[dict[str, Any]]:
    default_msa = (
        str(request.msa_path.resolve())
        if request.msa_path is not None and request.msa_path.exists()
        else None
    )
    if request.protein_chains:
        entries: list[dict[str, Any]] = []
        for idx, raw_ch in enumerate(request.protein_chains):
            cid = str(raw_ch.get("id") or raw_ch.get("chain_id") or chr(ord("A") + idx)).strip()
            seq = str(raw_ch.get("sequence") or request.protein_sequence).strip()
            if not cid or not seq:
                raise ValueError(f"Invalid protein_chains entry at index {idx}: missing id/sequence.")
            entry: dict[str, Any] = {"id": cid, "sequence": seq}
            raw_msa = raw_ch.get("msa") or raw_ch.get("msa_path")
            if raw_msa:
                msa_p = Path(str(raw_msa))
                entry["msa"] = str(msa_p.resolve()) if msa_p.exists() else str(raw_msa)
            elif default_msa is not None:
                entry["msa"] = default_msa
            entries.append(entry)
        return entries

    protein_entry: dict[str, Any] = {"id": "A", "sequence": request.protein_sequence}
    if default_msa is not None:
        protein_entry["msa"] = default_msa
    return [protein_entry]


def _next_unused_chain_id(used_ids: set[str], preferred: str) -> str:
    if preferred and preferred not in used_ids:
        return preferred
    for offset in range(26):
        cand = chr(ord("A") + offset)
        if cand not in used_ids:
            return cand
    idx = 1
    while f"L{idx}" in used_ids:
        idx += 1
    return f"L{idx}"


def build_boltz_yaml_dict(request: CoFoldRequest | PredictionRequest) -> dict[str, Any]:
    """Build a Boltz-2 YAML v1 input mapping supporting monomer or multimer protein chains."""
    protein_entries = _resolve_protein_entries(request)
    used_ids: set[str] = {str(p["id"]) for p in protein_entries}
    sequences: list[dict[str, Any]] = [{"protein": p} for p in protein_entries]

    for cof in request.cofactors:
        cof_id = _next_unused_chain_id(used_ids, str(cof["chain_id"]))
        used_ids.add(cof_id)
        sequences.append({"ligand": {"id": cof_id, "ccd": cof["ccd"]}})

    lig_id = _next_unused_chain_id(used_ids, request.ligand_chain_id)
    used_ids.add(lig_id)
    sequences.append({"ligand": {"id": lig_id, "smiles": request.ligand_smiles}})
    return {
        "version": 1,
        "sequences": sequences,
        "properties": [{"affinity": {"binder": lig_id}}],
    }


def extract_confidence_details(
    conf_data: dict[str, Any],
    *,
    binder_chain_index: int | str = 1,
    protein_chain_indices: Sequence[int | str] | None = None,
) -> dict[str, Any]:
    """Extract multimer-aware protein-ligand ipTM and raw confidence fields from Boltz JSON.

    Iterates across all protein chains in ``pair_chains_iptm`` (handling both ``[binder][prot]``
    and transposed ``[prot][binder]`` orientations, string or integer keys, and multimer
    assemblies where the ligand binds Chain B or a trans-subunit interface).
    """
    per_chain_pair_iptm: dict[str, float] = {}
    pair_iptm = conf_data.get("pair_chains_iptm")

    if isinstance(pair_iptm, dict) and pair_iptm:
        found_b, binder_sub = _lookup_mapping(pair_iptm, binder_chain_index)
        if protein_chain_indices is not None:
            candidate_prots: list[int | str] = [
                p for p in protein_chain_indices if not _same_chain_key(p, binder_chain_index)
            ]
        else:
            discovered: list[int | str] = []
            if found_b and isinstance(binder_sub, dict):
                for k in binder_sub:
                    if not _same_chain_key(k, binder_chain_index):
                        discovered.append(k)
            for outer_k, outer_v in pair_iptm.items():
                if _same_chain_key(outer_k, binder_chain_index):
                    continue
                if isinstance(outer_v, dict):
                    has_b, _ = _lookup_mapping(outer_v, binder_chain_index)
                    if has_b and not any(_same_chain_key(outer_k, d) for d in discovered):
                        discovered.append(outer_k)
            candidate_prots = discovered

        for prot_key in candidate_prots:
            raw_score: float | None = None
            if found_b and isinstance(binder_sub, dict):
                ok_p, v_bp = _lookup_mapping(binder_sub, prot_key)
                if ok_p:
                    raw_score = _coerce_finite_float(v_bp)
            if raw_score is None:
                ok_outer, prot_sub = _lookup_mapping(pair_iptm, prot_key)
                if ok_outer and isinstance(prot_sub, dict):
                    ok_b2, v_pb = _lookup_mapping(prot_sub, binder_chain_index)
                    if ok_b2:
                        raw_score = _coerce_finite_float(v_pb)
            if raw_score is not None:
                per_chain_pair_iptm[str(prot_key)] = round(raw_score, 4)

    max_protein_pair_iptm = (
        max(per_chain_pair_iptm.values()) if per_chain_pair_iptm else None
    )
    raw_ligand_iptm = _coerce_finite_float(conf_data.get("ligand_iptm"))
    raw_protein_iptm = _coerce_finite_float(conf_data.get("protein_iptm"))
    raw_complex_iptm = _first_finite(conf_data, ("complex_iptm", "iptm"))

    use_legacy_monomer_order = (
        protein_chain_indices is None
        and isinstance(binder_chain_index, int)
        and binder_chain_index <= 1
    )
    if use_legacy_monomer_order:
        iptm_val = (
            raw_ligand_iptm
            if raw_ligand_iptm is not None
            else (
                max_protein_pair_iptm
                if max_protein_pair_iptm is not None
                else _first_finite(conf_data, ("iptm", "complex_iptm", "protein_iptm"))
            )
        )
    else:
        iptm_val = max_protein_pair_iptm
        if iptm_val is None:
            iptm_val = _first_finite(
                conf_data, ("ligand_iptm", "iptm", "complex_iptm", "protein_iptm")
            )

    plddt = _first_finite(conf_data, ("complex_iplddt", "complex_plddt"))
    plddt_f = (
        round(plddt * 100.0, 2)
        if (plddt is not None and plddt <= 1.0)
        else (round(plddt, 2) if plddt is not None else None)
    )
    return {
        "iptm": round(iptm_val, 4) if iptm_val is not None else None,
        "plddt_ligand": plddt_f,
        "max_protein_pair_iptm": max_protein_pair_iptm,
        "per_chain_pair_iptm": per_chain_pair_iptm,
        "ligand_iptm": round(raw_ligand_iptm, 4) if raw_ligand_iptm is not None else None,
        "protein_iptm": round(raw_protein_iptm, 4) if raw_protein_iptm is not None else None,
        "complex_iptm": round(raw_complex_iptm, 4) if raw_complex_iptm is not None else None,
    }


def extract_confidence_metrics(
    conf_data: dict[str, Any],
    *,
    binder_chain_index: int | str = 1,
    protein_chain_indices: Sequence[int | str] | None = None,
) -> tuple[float | None, float | None]:
    """Return ``(max_protein_pair_iptm, plddt_ligand)`` across all protein chains."""
    details = extract_confidence_details(
        conf_data,
        binder_chain_index=binder_chain_index,
        protein_chain_indices=protein_chain_indices,
    )
    return details["iptm"], details["plddt_ligand"]


def extract_affinity_metrics(aff_data: dict[str, Any]) -> tuple[float | None, float | None]:
    val = _coerce_finite_float(aff_data.get("affinity_pred_value"))
    prob = _coerce_finite_float(aff_data.get("affinity_probability_binary"))
    return (
        round(val, 4) if val is not None else None,
        round(prob, 4) if prob is not None else None,
    )


def _find_first(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern))
    return matches[0] if matches else None


class Boltz2Backend:
    """Pluggable Boltz-2 structure-prediction and affinity backend (MPS, CUDA, or CPU)."""

    name: str = "boltz2"

    def __init__(
        self,
        *,
        venv_dir: Path = BOLTZ_VENV_DIR,
        boltz_bin: Path | None = None,
        cache_dir: Path = BOLTZ_CACHE_DIR,
        timeout_sec: int = 1800,
        accelerator: str = "gpu",
        devices: int = 1,
        no_kernels: bool | None = None,
        model_version: str = "boltz-2.2.1",
        executor: ComputeExecutor | None = None,
    ) -> None:
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("Boltz2Backend requires a non-empty model_version.")
        self.venv_dir = Path(venv_dir)
        self.boltz_bin = Path(boltz_bin) if boltz_bin is not None else (self.venv_dir / "bin" / "boltz")
        self.cache_dir = Path(cache_dir)
        self.timeout_sec = int(timeout_sec)
        self.accelerator = accelerator.strip().lower()
        if self.accelerator not in ("gpu", "mps", "cuda", "cpu"):
            raise ValueError(
                f"Unsupported Boltz2Backend accelerator {accelerator!r}; expected 'gpu', 'mps', 'cuda', or 'cpu'."
            )
        self.devices = max(1, int(devices))
        self.no_kernels = no_kernels
        self.model_version = model_version.strip()
        self.capabilities = BackendCapabilities(
            supports_cofactors=True,
            supports_msa=True,
            requires_receptor_structure=False,
            outputs_affinity=True,
            supports_batching=True,
            supported_pose_formats=["cif"],
            default_primary_score="affinity_probability",
            score_direction="higher_is_better",
        )
        use_mps = self._uses_mps()
        self.executor: ComputeExecutor = executor or LocalVenvExecutor(use_mps_safe_env=use_mps)

    def _uses_mps(self) -> bool:
        return self.accelerator == "mps" or (self.accelerator == "gpu" and sys.platform == "darwin")

    def _cli_accelerator(self) -> str:
        return "cpu" if self.accelerator == "cpu" else "gpu"

    def _should_disable_kernels(self) -> bool:
        if self.no_kernels is not None:
            return self.no_kernels
        return self._uses_mps() or self.accelerator == "cpu"

    def _exec_env(self) -> dict[str, str]:
        return mps_safe_env() if self._uses_mps() else os.environ.copy()

    def is_available(self) -> bool:
        return self.boltz_bin.exists() and self.executor.is_available()

    def build_cli_cmd(
        self,
        input_path: Path,
        out_dir: Path,
        *,
        preset: str,
        use_cached_msa: bool,
    ) -> list[str]:
        cmd: list[str] = [
            str(self.boltz_bin),
            "predict",
            str(input_path),
            "--out_dir",
            str(out_dir),
            "--cache",
            str(self.cache_dir),
            "--model",
            "boltz2",
            "--accelerator",
            self._cli_accelerator(),
            "--devices",
            str(self.devices),
            "--output_format",
            "mmcif",
            "--num_workers",
            "0",
        ]
        if self._should_disable_kernels():
            cmd.append("--no_kernels")
        cmd.extend(["--seed", "42", "--override"])
        if not use_cached_msa:
            cmd.append("--use_msa_server")
        if preset == "fast":
            cmd.extend(
                [
                    "--recycling_steps",
                    "2",
                    "--sampling_steps",
                    "50",
                    "--diffusion_samples",
                    "1",
                    "--sampling_steps_affinity",
                    "50",
                    "--diffusion_samples_affinity",
                    "1",
                ]
            )
        else:
            cmd.extend(
                [
                    "--use_potentials",
                    "--recycling_steps",
                    "3",
                    "--sampling_steps",
                    "200",
                    "--diffusion_samples",
                    "1",
                    "--sampling_steps_affinity",
                    "200",
                    "--diffusion_samples_affinity",
                    "3",
                ]
            )
        return cmd

    def _parse_single_output(
        self,
        request: PredictionRequest,
        search_dir: Path,
        *,
        stem: str | None,
        wall_sec: float,
        peak_rss: float | None,
        stdout: str,
        stderr: str,
        allow_missing_pose: bool = False,
    ) -> PredictionResult:
        if stem:
            cif_path = _find_first(search_dir, f"{stem}_model_0.cif")
            conf_path = _find_first(search_dir, f"confidence_{stem}_model_0.json")
            aff_path = _find_first(search_dir, f"affinity_{stem}.json")
            stem_dir: Path | None = None
            if (search_dir / stem).is_dir():
                stem_dir = search_dir / stem
            elif (search_dir / "predictions" / stem).is_dir():
                stem_dir = search_dir / "predictions" / stem
            gen_msa = (
                (_find_first(stem_dir, "*uniref*.a3m") or _find_first(stem_dir, "*.a3m"))
                if stem_dir is not None
                else (
                    _find_first(search_dir, f"*{stem}*uniref*.a3m")
                    or _find_first(search_dir, f"*{stem}*.a3m")
                )
            )
        else:
            cif_path = _find_first(search_dir, "*_model_0.cif")
            conf_path = _find_first(search_dir, "confidence_*_model_0.json")
            aff_path = _find_first(search_dir, "affinity_*.json")
            gen_msa = _find_first(search_dir, "*uniref*.a3m") or _find_first(search_dir, "*.a3m")

        primary_key = self.capabilities.default_primary_score
        if cif_path is None:
            if allow_missing_pose:
                return PredictionResult(
                    target_hash=request.target_hash,
                    inchikey=request.inchikey,
                    backend=self.name,
                    model_version=self.model_version,
                    preset=request.preset,
                    pose_path=None,
                    generated_msa_path=gen_msa,
                    scores={},
                    primary_score=None,
                    primary_score_key=primary_key,
                    score_direction="higher_is_better",
                    warnings=[
                        (
                            f"Boltz-2 batch output missing .cif for job stem {stem!r} "
                            f"({request.target_slug} + {request.inchikey})."
                        )
                    ],
                    wall_clock_sec=round(float(wall_sec), 3),
                    peak_rss_mb=peak_rss,
                )
            raise RuntimeError(
                f"Boltz-2 exited 0 but produced no .cif for {request.target_slug} + {request.inchikey}.\n"
                f"STDOUT:\n{stdout[-1000:]}\nSTDERR:\n{stderr[-1000:]}"
            )

        conf_data = json.loads(conf_path.read_text(encoding="utf-8")) if conf_path else {}
        aff_data = json.loads(aff_path.read_text(encoding="utf-8")) if aff_path else {}
        val, prob = extract_affinity_metrics(aff_data)

        n_prot = len(request.protein_chains) if request.protein_chains else 1
        prot_indices = list(range(n_prot))
        binder_idx = n_prot + len(request.cofactors)
        conf_details = extract_confidence_details(
            conf_data,
            binder_chain_index=binder_idx,
            protein_chain_indices=prot_indices,
        )

        scores: dict[str, float] = {}
        if prob is not None:
            scores["affinity_probability"] = prob
        if val is not None:
            scores["affinity_pred_value"] = val
        for key in (
            "iptm",
            "plddt_ligand",
            "max_protein_pair_iptm",
            "ligand_iptm",
            "protein_iptm",
            "complex_iptm",
        ):
            v = conf_details.get(key)
            if v is not None:
                scores[key] = float(v)

        primary_score = scores.get(primary_key)
        warnings_out: list[str] = []
        if primary_score is None:
            warnings_out.append(
                f"Boltz-2 output is missing {primary_key!r} for {request.target_slug} + {request.inchikey}; "
                "refusing to substitute confidence metrics such as iptm."
            )

        return PredictionResult(
            target_hash=request.target_hash,
            inchikey=request.inchikey,
            backend=self.name,
            model_version=self.model_version,
            preset=request.preset,
            pose_path=cif_path,
            generated_msa_path=gen_msa,
            scores=scores,
            primary_score=primary_score,
            primary_score_key=primary_key,
            score_direction="higher_is_better",
            affinity_pred_value=val,
            affinity_probability=prob,
            iptm=conf_details["iptm"],
            plddt_ligand=conf_details["plddt_ligand"],
            raw_metrics={
                "confidence": conf_data,
                "affinity": aff_data,
                "max_protein_pair_iptm": conf_details["max_protein_pair_iptm"],
                "per_chain_pair_iptm": conf_details["per_chain_pair_iptm"],
                "ligand_iptm": conf_details["ligand_iptm"],
                "protein_iptm": conf_details["protein_iptm"],
                "complex_iptm": conf_details["complex_iptm"],
            },
            warnings=warnings_out,
            wall_clock_sec=round(float(wall_sec), 3),
            peak_rss_mb=peak_rss,
        )

    def predict(self, request: PredictionRequest) -> PredictionResult:
        if not self.is_available():
            raise RuntimeError(f"Isolated Boltz virtualenv not found at {self.boltz_bin}.")

        run_dir = request.output_dir / f"{request.target_slug}_{request.inchikey}_{request.preset}"
        run_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{request.target_slug}_{request.inchikey}"
        input_yaml = run_dir / f"{stem}.yaml"
        out_dir = run_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        yaml_dict = build_boltz_yaml_dict(request)
        with input_yaml.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(yaml_dict, fh, sort_keys=False)

        has_msa = any("msa" in entry.get("protein", {}) for entry in yaml_dict.get("sequences", []))
        cmd = self.build_cli_cmd(input_yaml, out_dir, preset=request.preset, use_cached_msa=has_msa)

        rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(
            cmd, env=self._exec_env(), timeout_sec=self.timeout_sec
        )
        if rc != 0:
            raise RuntimeError(
                f"Boltz-2 exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
            )

        return self._parse_single_output(
            request,
            out_dir,
            stem=stem,
            wall_sec=wall_sec,
            peak_rss=peak_rss,
            stdout=stdout,
            stderr=stderr,
        )

    def predict_batch(self, requests: Sequence[PredictionRequest]) -> list[PredictionResult]:
        """Execute a batch of requests in a single Boltz directory invocation per preset/MSA mode."""
        if not requests:
            return []
        if len(requests) == 1:
            return [self.predict(requests[0])]
        if not self.is_available():
            raise RuntimeError(f"Isolated Boltz virtualenv not found at {self.boltz_bin}.")

        results_by_idx: dict[int, PredictionResult] = {}
        groups: dict[tuple[str, bool, Path], list[tuple[int, PredictionRequest, dict[str, Any]]]] = {}
        for idx, req in enumerate(requests):
            yaml_dict = build_boltz_yaml_dict(req)
            has_msa = any("msa" in entry.get("protein", {}) for entry in yaml_dict.get("sequences", []))
            key = (req.preset, has_msa, req.output_dir.resolve())
            groups.setdefault(key, []).append((idx, req, yaml_dict))

        for (preset, has_msa, base_out), items in groups.items():
            if len(items) == 1:
                idx0, req0, _ = items[0]
                results_by_idx[idx0] = self.predict(req0)
                continue

            batch_root = base_out / f"_batch_{preset}_{len(items)}_{uuid.uuid4().hex[:12]}"
            in_dir = batch_root / "inputs"
            out_dir = batch_root / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            stems: list[str] = []
            for idx, req, yaml_dict in items:
                stem = f"b{idx:04d}_{req.target_slug}_{req.inchikey}"
                stems.append(stem)
                with (in_dir / f"{stem}.yaml").open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(yaml_dict, fh, sort_keys=False)

            cmd = self.build_cli_cmd(in_dir, out_dir, preset=preset, use_cached_msa=has_msa)
            rc, stdout, stderr, wall_sec, peak_rss = self.executor.run(
                cmd, env=self._exec_env(), timeout_sec=self.timeout_sec * max(1, len(items))
            )
            if rc != 0:
                raise RuntimeError(
                    f"Boltz-2 batch exited with code {rc}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
                )

            per_item_wall = wall_sec / len(items)
            for (idx, req, _), stem in zip(items, stems, strict=True):
                res = self._parse_single_output(
                    req,
                    out_dir,
                    stem=stem,
                    wall_sec=per_item_wall,
                    peak_rss=peak_rss,
                    stdout=stdout,
                    stderr=stderr,
                    allow_missing_pose=True,
                )
                dest_dir = req.output_dir / f"{req.target_slug}_{req.inchikey}_{req.preset}" / "out"
                if res.pose_path is not None and res.pose_path.exists():
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    copied_cif = dest_dir / res.pose_path.name
                    if res.pose_path.resolve() != copied_cif.resolve():
                        shutil.copy2(res.pose_path, copied_cif)
                    res = res.model_copy(update={"pose_path": copied_cif})
                results_by_idx[idx] = res

        return [results_by_idx[i] for i in range(len(requests))]


class LocalBoltzMPSRunner:
    """Backwards-compatible ``LocalBoltzMPSRunner`` wrapper around ``Boltz2Backend``."""

    model_version = "boltz-2.2.1"
    backend_name = "local_mps"

    def __init__(
        self,
        venv_dir: Path = BOLTZ_VENV_DIR,
        cache_dir: Path = BOLTZ_CACHE_DIR,
        timeout_sec: int = 1800,
        accelerator: str = "gpu",
        executor: ComputeExecutor | None = None,
    ) -> None:
        self.venv_dir = Path(venv_dir)
        self.boltz_bin = self.venv_dir / "bin" / "boltz"
        self.cache_dir = Path(cache_dir)
        self.timeout_sec = timeout_sec
        self.accelerator = accelerator
        self._backend = Boltz2Backend(
            venv_dir=self.venv_dir,
            cache_dir=self.cache_dir,
            timeout_sec=timeout_sec,
            accelerator="mps" if accelerator == "gpu" else accelerator,
            no_kernels=True,
            model_version=self.model_version,
            executor=executor,
        )

    def is_available(self) -> bool:
        return self.boltz_bin.exists()

    def cofold(self, request: CoFoldRequest) -> CoFoldResult:
        pred = self._backend.predict(
            PredictionRequest(
                target_slug=request.target_slug,
                target_hash=request.target_hash,
                protein_sequence=request.protein_sequence,
                protein_chains=request.protein_chains,
                inchikey=request.inchikey,
                ligand_smiles=request.ligand_smiles,
                preset=request.preset,
                msa_path=request.msa_path,
                cofactors=request.cofactors,
                ligand_chain_id=request.ligand_chain_id,
                output_dir=request.output_dir,
            )
        )
        raw = pred.raw_metrics
        return CoFoldResult(
            target_hash=pred.target_hash,
            inchikey=pred.inchikey,
            model_version=pred.model_version,
            preset=pred.preset,
            backend=self.backend_name,
            cif_path=pred.pose_path,
            generated_msa_path=pred.generated_msa_path,
            confidence_json=dict(raw.get("confidence") or {}),
            affinity_json=dict(raw.get("affinity") or {}),
            affinity_pred_value=pred.affinity_pred_value,
            affinity_probability=pred.affinity_probability,
            iptm=pred.iptm,
            plddt_ligand=pred.plddt_ligand,
            max_protein_pair_iptm=raw.get("max_protein_pair_iptm"),
            per_chain_pair_iptm=dict(raw.get("per_chain_pair_iptm") or {}),
            ligand_iptm=raw.get("ligand_iptm"),
            protein_iptm=raw.get("protein_iptm"),
            complex_iptm=raw.get("complex_iptm"),
            wall_clock_sec=pred.wall_clock_sec,
            peak_rss_mb=pred.peak_rss_mb,
        )


__all__ = [
    "BOLTZ_CACHE_DIR",
    "MSA_CACHE_DIR",
    "Boltz2Backend",
    "CoFoldRequest",
    "CoFoldResult",
    "LocalBoltzMPSRunner",
    "build_boltz_yaml_dict",
    "extract_affinity_metrics",
    "extract_confidence_details",
    "extract_confidence_metrics",
]
