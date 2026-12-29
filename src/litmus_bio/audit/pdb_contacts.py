"""Assembly-aware, residue-restricted PDB heavy-atom chain-contact verification for co-crystallized ligands."""

from __future__ import annotations

import gzip
import math
import time
from pathlib import Path
from typing import Any

import gemmi
import httpx
import numpy as np
from scipy.spatial import cKDTree

from litmus_bio.audit.models import FailedQueryRecord, PdbContactClass
from litmus_bio.cache import LitmusCache, atomic_write_bytes
from litmus_bio.config import (
    RCSB_FILES_URL,
    USER_AGENT,
    default_pdb_coord_cache_dir,
    validate_finite_float,
)

DIRECT_CONTACT_CUTOFF_ANGSTROM = 5.0


def _validate_cif_gz_bytes(raw_bytes: bytes) -> tuple[bool, str | None]:
    """Validate that compressed bytes decompress to a parseable gemmi mmCIF containing >=1 model."""
    try:
        cif_text = (
            gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
            if raw_bytes[:2] == b"\x1f\x8b"
            else raw_bytes.decode("utf-8", errors="replace")
        )
        doc = gemmi.cif.read_string(cif_text)
        block = doc.sole_block()
        st = gemmi.make_structure_from_block(block)
        if len(st) == 0:
            return False, "empty_structure_models"
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid_cif_payload:{exc}"


def _download_pdb_cif_gz(
    pdb_id: str,
    *,
    client: httpx.Client,
    coord_cache_dir: Path,
    retries: int = 3,
    timeout: float = 40.0,
) -> tuple[bytes | None, FailedQueryRecord | None]:
    """Download and cache validated deposited mmCIF `.cif.gz` bytes from RCSB PDB (never caches corrupt/non-CIF payloads)."""
    pid = pdb_id.strip().upper()
    coord_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = coord_cache_dir / f"{pid}.cif.gz"
    if cache_path.is_file():
        try:
            raw = cache_path.read_bytes()
        except OSError:
            raw = b""
        if raw:
            valid, _ = _validate_cif_gz_bytes(raw)
            if valid:
                return raw, None
        # Evict corrupt, empty, or non-CIF cached bytes so recovery succeeds on retry
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            pass

    url = f"{RCSB_FILES_URL}/{pid}.cif.gz"
    last_err = "request_failed"
    for attempt in range(retries):
        try:
            resp = client.get(url, timeout=timeout)
            if resp.status_code == 200 and resp.content:
                valid, verr = _validate_cif_gz_bytes(resp.content)
                if not valid:
                    return None, FailedQueryRecord(
                        source="rcsb_files",
                        endpoint=pid,
                        error=verr or "invalid_cif_payload",
                    )
                atomic_write_bytes(cache_path, resp.content)
                return resp.content, None
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}"
                time.sleep(1.0 * (2**attempt))
                continue
            return None, FailedQueryRecord(
                source="rcsb_files", endpoint=pid, error=f"HTTP {resp.status_code}"
            )
        except httpx.HTTPError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0 * (2**attempt))
    return None, FailedQueryRecord(source="rcsb_files", endpoint=pid, error=last_err)


def _measure_pdb_chain_distances(
    cif_bytes: bytes,
    *,
    pdb_id: str,
    ligand_comp_id: str,
    requested_uniprot: str,
    fallback_auth_chains: set[str] | None = None,
) -> tuple[float | None, dict[str, float], str | None, str | None]:
    """Compute assembly-aware minimum heavy-atom distance (and per-chain min distances) independently of cutoff.

    Returns `(min_dist_angstrom, chain_min_dists, inelig_reason_if_unresolved, error_msg)`.
    """
    uid = requested_uniprot.strip().upper()
    explicit_isoform = "-" in uid
    uid_base = uid.split("-")[0] if explicit_isoform else uid
    ccd = ligand_comp_id.strip().upper()

    try:
        if cif_bytes[:2] == b"\x1f\x8b":
            cif_text = gzip.decompress(cif_bytes).decode("utf-8", errors="replace")
        else:
            cif_text = cif_bytes.decode("utf-8", errors="replace")
        doc = gemmi.cif.read_string(cif_text)
        block = doc.sole_block()
        st = gemmi.make_structure_from_block(block)
    except Exception as exc:  # noqa: BLE001
        return None, {}, "unresolved_pdb_chain_contact", f"cif_parse_error:{pdb_id}:{exc}"

    if len(st) == 0:
        return None, {}, "unresolved_pdb_chain_contact", f"empty_structure_models:{pdb_id}"

    # 1. Map `_struct_ref`: entity_id -> UniProt accessions & ref_id -> (entity_id, db_name, acc_raw, acc_base)
    ent_unp_exact: dict[str, set[str]] = {}
    ent_unp_base: dict[str, set[str]] = {}
    ent_distinct_refs: dict[str, set[tuple[str, str]]] = {}
    ref_id_info: dict[str, tuple[str, str, str, str]] = {}

    sref = block.find(
        ["_struct_ref.id", "_struct_ref.entity_id", "_struct_ref.db_name", "_struct_ref.pdbx_db_accession"]
    )
    for row in sref:
        ref_id = gemmi.cif.as_string(row[0]).strip()
        eid = gemmi.cif.as_string(row[1]).strip()
        db = gemmi.cif.as_string(row[2]).strip().upper()
        acc_raw = gemmi.cif.as_string(row[3]).strip().upper()
        if not acc_raw or acc_raw in (".", "?"):
            continue
        acc_base = acc_raw.split("-")[0] if "-" in acc_raw else acc_raw
        ref_id_info[ref_id] = (eid, db, acc_raw, acc_base)
        if db != "PDB":
            ent_distinct_refs.setdefault(eid, set()).add((db, acc_base))
        if db == "UNP":
            ent_unp_exact.setdefault(eid, set()).add(acc_raw)
            ent_unp_base.setdefault(eid, set()).add(acc_base)

    def _acc_matches_uid(acc_raw: str, acc_base: str) -> bool:
        # Explicit isoform queries (e.g., P00533-2) MUST match exact isoform accession — NEVER canonical P00533!
        if explicit_isoform:
            return acc_raw == uid
        return acc_raw == uid or acc_base == uid_base

    target_entities = {
        eid
        for eid in ent_unp_exact
        if any(_acc_matches_uid(a, a.split("-")[0] if "-" in a else a) for a in ent_unp_exact[eid])
    }
    chimeric_entities = {
        eid for eid in target_entities if len(ent_distinct_refs.get(eid, set())) > 1
    }

    # 2. Parse residue-level `_struct_ref_seq` with STRICT join validation against `_struct_ref`!
    target_res_keys: set[tuple[str, int]] = set()
    other_res_keys: set[tuple[str, int]] = set()
    chain_accs: dict[str, set[str]] = {}
    entity_covered_refs: dict[str, set[tuple[str, str]]] = {}
    target_ref_seq_parse_err = False
    chimeric_entity_row_err: str | None = None

    sref_seq = block.find(
        [
            "_struct_ref_seq.ref_id",
            "_struct_ref_seq.pdbx_db_accession",
            "_struct_ref_seq.pdbx_strand_id",
            "_struct_ref_seq.seq_align_beg",
            "_struct_ref_seq.seq_align_end",
        ]
    )
    for row in sref_seq:
        ref_id = gemmi.cif.as_string(row[0]).strip()
        row_acc_raw = gemmi.cif.as_string(row[1]).strip().upper()
        strand_raw = gemmi.cif.as_string(row[2]).strip()
        beg_raw = gemmi.cif.as_string(row[3]).strip()
        end_raw = gemmi.cif.as_string(row[4]).strip()

        info = ref_id_info.get(ref_id)
        if info is None:
            # Dangling ref_id not present in _struct_ref
            if row_acc_raw and row_acc_raw not in (".", "?"):
                rbase = row_acc_raw.split("-")[0] if "-" in row_acc_raw else row_acc_raw
                if _acc_matches_uid(row_acc_raw, rbase):
                    return (
                        None,
                        {},
                        "contradictory_struct_ref_seq_join",
                        f"dangling_struct_ref_seq_ref_id:{pdb_id}:ref_id={ref_id}",
                    )
            continue

        ref_eid, db_name, ref_acc_raw, ref_acc_base = info

        # CRITICAL JOIN VALIDATION: If `_struct_ref_seq.pdbx_db_accession` is present, it MUST agree with `_struct_ref`!
        if row_acc_raw not in ("", ".", "?"):
            row_acc_base = row_acc_raw.split("-")[0] if "-" in row_acc_raw else row_acc_raw
            if (
                row_acc_base != ref_acc_base
                or (explicit_isoform and row_acc_raw != ref_acc_raw and ref_eid in target_entities)
            ) and (ref_eid in target_entities or _acc_matches_uid(row_acc_raw, row_acc_base)):
                return (
                    None,
                    {},
                    "contradictory_struct_ref_seq_join",
                    f"struct_ref_seq_accession_mismatch:{pdb_id}:ref_id={ref_id}:{row_acc_raw}!={ref_acc_raw}",
                )
            eff_acc_raw = row_acc_raw
            eff_acc_base = row_acc_base
        else:
            eff_acc_raw = ref_acc_raw
            eff_acc_base = ref_acc_base

        is_target_row = db_name == "UNP" and _acc_matches_uid(eff_acc_raw, eff_acc_base)
        strands = [c.strip() for c in strand_raw.split(",") if c.strip() and c.strip() not in (".", "?")]
        for ch_name in strands:
            if db_name != "PDB":
                chain_accs.setdefault(ch_name, set()).add(eff_acc_base)

        try:
            beg_i = int(beg_raw)
            end_i = int(end_raw)
            valid_range = beg_i <= end_i and bool(strands)
        except ValueError:
            valid_range = False
            beg_i = 0
            end_i = -1

        if not valid_range:
            if is_target_row:
                target_ref_seq_parse_err = True
            if ref_eid in chimeric_entities or ref_eid in target_entities:
                chimeric_entity_row_err = (
                    f"invalid_struct_ref_seq_range:{pdb_id}:entity={ref_eid}:ref_id={ref_id}:{beg_raw}..{end_raw}"
                )
            continue

        if db_name != "PDB":
            entity_covered_refs.setdefault(ref_eid, set()).add((db_name, eff_acc_base))

        dest = target_res_keys if is_target_row else (other_res_keys if db_name != "PDB" else None)
        if dest is not None:
            for ch_name in strands:
                for seq_i in range(beg_i, end_i + 1):
                    dest.add((ch_name, seq_i))

    target_subchains: set[str] = set()
    for ent in st.entities:
        if ent.name in target_entities:
            target_subchains.update(ent.subchains)

    chimeric_chains = {ch for ch, accs in chain_accs.items() if len(accs) > 1}
    model = st[0]
    target_subchain_auth_names: set[str] = set()
    if target_subchains:
        for ch in model:
            for res in ch:
                if res.subchain in target_subchains:
                    target_subchain_auth_names.add(ch.name)
                    break
    has_chimeric_target = bool(chimeric_entities) or bool(target_subchain_auth_names & chimeric_chains)

    # Strict fail-closed checks on chimeric fusion entities:
    # 1. Every row on the chimeric entity must have valid integer start..end ranges.
    # 2. EVERY declared non-PDB fusion partner in `_struct_ref` must be covered in `_struct_ref_seq`!
    # 3. No ambiguous residue overlap between target and partner ranges.
    if has_chimeric_target:
        if target_ref_seq_parse_err or not target_res_keys:
            return (
                None,
                {},
                "unresolved_chimeric_residue_mapping",
                f"chimeric_entity_missing_struct_ref_seq:{pdb_id}:{uid}",
            )
        if chimeric_entity_row_err is not None:
            return (
                None,
                {},
                "unresolved_chimeric_residue_mapping",
                chimeric_entity_row_err,
            )
        for ceid in chimeric_entities:
            expected_partners = ent_distinct_refs.get(ceid, set())
            covered_partners = entity_covered_refs.get(ceid, set())
            missing_partners = expected_partners - covered_partners
            if missing_partners:
                return (
                    None,
                    {},
                    "incomplete_chimeric_struct_ref_seq",
                    f"chimeric_entity_missing_partner_ranges:{pdb_id}:entity={ceid}:missing={sorted(missing_partners)}",
                )
        ambiguous_overlap = target_res_keys & other_res_keys
        if ambiguous_overlap:
            return (
                None,
                {},
                "ambiguous_chimeric_residue_mapping",
                f"chimeric_entity_overlapping_struct_ref_seq:{pdb_id}:{uid}:{len(ambiguous_overlap)}",
            )

    use_residue_ranges = bool(target_res_keys)
    target_auth_chains: set[str] = set()
    if not use_residue_ranges and not target_subchains and fallback_auth_chains and not explicit_isoform:
        target_auth_chains = {c.strip().upper() for c in fallback_auth_chains if c.strip()}

    if not use_residue_ranges and not target_subchains and not target_auth_chains:
        inelig = "isoform_not_mapped_in_structure" if explicit_isoform else "unresolved_pdb_chain_contact"
        return (
            None,
            {},
            inelig,
            f"no_polymer_chain_mapped_to_uniprot:{pdb_id}:{uid}",
        )

    def _is_target_polymer_residue(ch: gemmi.Chain, res: gemmi.Residue) -> bool:
        if res.entity_type != gemmi.EntityType.Polymer:
            return False
        if use_residue_ranges:
            return (ch.name, res.label_seq) in target_res_keys
        if target_subchains:
            return res.subchain in target_subchains
        return ch.name.upper() in target_auth_chains

    best_dist: float | None = None
    chain_min_dists: dict[str, float] = {}

    def _eval_assembly_points(
        p_pts: list[tuple[float, float, float]],
        p_chains: list[str],
        l_pts: list[tuple[float, float, float]],
    ) -> None:
        nonlocal best_dist
        if not p_pts or not l_pts:
            return
        tree = cKDTree(np.asarray(p_pts, dtype=np.float64))
        dists, _idxs = tree.query(np.asarray(l_pts, dtype=np.float64))
        min_d = float(np.min(dists))
        if best_dist is None or min_d < best_dist:
            best_dist = min_d
        # Also record per-chain minimum distance so any cutoff threshold can be evaluated without re-parsing!
        l_arr = np.asarray(l_pts, dtype=np.float64)
        by_ch: dict[str, list[tuple[float, float, float]]] = {}
        for pt, cname in zip(p_pts, p_chains, strict=True):
            by_ch.setdefault(cname, []).append(pt)
        for cname, cpts in by_ch.items():
            cd = round(float(np.min(cKDTree(np.asarray(cpts, dtype=np.float64)).query(l_arr)[0])), 4)
            prev = chain_min_dists.get(cname)
            if prev is None or cd < prev:
                chain_min_dists[cname] = cd

    def _is_valid_heavy_atom(atom: gemmi.Atom) -> bool:
        return (
            math.isfinite(atom.occ)
            and atom.occ > 0
            and not atom.is_hydrogen()
            and math.isfinite(atom.pos.x)
            and math.isfinite(atom.pos.y)
            and math.isfinite(atom.pos.z)
        )

    # Evaluate biological assemblies when defined. NEVER silently fall back to asymmetric unit
    # if biological assemblies exist and exclude the ligand from the target's assembly!
    if len(st.assemblies) > 0:
        for asmb in st.assemblies:
            p_pts: list[tuple[float, float, float]] = []
            p_chains: list[str] = []
            l_pts: list[tuple[float, float, float]] = []
            for gen in asmb.generators:
                g_subs = set(gen.subchains)
                g_chains = set(gen.chains)
                for op in gen.operators:
                    tr = op.transform
                    for ch in model:
                        for res in ch:
                            in_gen = (res.subchain in g_subs) if g_subs else (ch.name in g_chains)
                            if not in_gen:
                                continue
                            if _is_target_polymer_residue(ch, res):
                                for atom in res:
                                    if _is_valid_heavy_atom(atom):
                                        v = tr.apply(atom.pos)
                                        if math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z):
                                            p_pts.append((v.x, v.y, v.z))
                                            p_chains.append(ch.name)
                            elif res.name.strip().upper() == ccd:
                                for atom in res:
                                    if _is_valid_heavy_atom(atom):
                                        v = tr.apply(atom.pos)
                                        if math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z):
                                            l_pts.append((v.x, v.y, v.z))
            _eval_assembly_points(p_pts, p_chains, l_pts)

        if best_dist is None:
            return (
                None,
                {},
                "ligand_and_target_not_in_same_assembly",
                f"no_shared_biological_assembly:{pdb_id}:{ccd}:{uid}",
            )
    else:
        # Only use asymmetric unit when no biological assemblies are declared in the mmCIF
        p_pts = []
        p_chains = []
        l_pts = []
        for ch in model:
            for res in ch:
                if _is_target_polymer_residue(ch, res):
                    for atom in res:
                        if _is_valid_heavy_atom(atom):
                            p_pts.append((atom.pos.x, atom.pos.y, atom.pos.z))
                            p_chains.append(ch.name)
                elif res.name.strip().upper() == ccd:
                    for atom in res:
                        if _is_valid_heavy_atom(atom):
                            l_pts.append((atom.pos.x, atom.pos.y, atom.pos.z))
        _eval_assembly_points(p_pts, p_chains, l_pts)

    if best_dist is None or not chain_min_dists:
        return (
            None,
            {},
            "unresolved_pdb_chain_contact",
            f"ligand_or_target_atoms_missing:{pdb_id}:{ccd}:{uid}",
        )

    return min(chain_min_dists.values()), chain_min_dists, None, None


def _classify_from_measured_distance(
    min_dist: float,
    chain_min_dists: dict[str, float],
    cutoff_angstrom: float,
) -> tuple[PdbContactClass, float, list[str], bool, str | None]:
    eff_min = round(min(chain_min_dists.values()), 4) if chain_min_dists else round(min_dist, 4)
    contacting = sorted(ch for ch, d in chain_min_dists.items() if round(d, 4) <= cutoff_angstrom)
    if eff_min <= cutoff_angstrom and contacting:
        return "DIRECT_CHAIN_CONTACT", eff_min, contacting, True, None
    return (
        "COMPLEX_CO_OCCURRENCE_REMOTE_CHAIN",
        eff_min,
        [],
        False,
        "remote_chain_complex_cooccurrence",
    )


def compute_pdb_contact_from_cif_bytes(
    cif_bytes: bytes,
    *,
    pdb_id: str,
    ligand_comp_id: str,
    requested_uniprot: str,
    fallback_auth_chains: set[str] | None = None,
    cutoff_angstrom: float = DIRECT_CONTACT_CUTOFF_ANGSTROM,
) -> tuple[PdbContactClass, float | None, list[str], bool, str | None, str | None]:
    """Compute assembly-aware minimum heavy-atom distance between `ligand_comp_id` and `requested_uniprot` residues.

    Returns `(contact_class, min_dist_angstrom, contacting_auth_chains, eligible, inelig_reason, error_msg)`.
    """
    cutoff_angstrom = validate_finite_float(
        cutoff_angstrom,
        field_name="cutoff_angstrom",
        min_value=0.0,
        inclusive_min=False,
    )
    min_dist, chain_min_dists, inelig, err = _measure_pdb_chain_distances(
        cif_bytes,
        pdb_id=pdb_id,
        ligand_comp_id=ligand_comp_id,
        requested_uniprot=requested_uniprot,
        fallback_auth_chains=fallback_auth_chains,
    )
    if err is not None or min_dist is None:
        return (
            "UNRESOLVED_CHAIN_CONTACT",
            None,
            [],
            False,
            inelig or "unresolved_pdb_chain_contact",
            err or f"unresolved_contact:{pdb_id}:{ligand_comp_id}:{requested_uniprot}",
        )
    cls, dist, chains, eligible, inelig_reason = _classify_from_measured_distance(
        min_dist, chain_min_dists, cutoff_angstrom
    )
    return cls, dist, chains, eligible, inelig_reason, None


def _parse_cached_contact_record(cached: Any) -> tuple[float, dict[str, float]] | None:
    """Validate cached `pdb_chain_contact_v3` dict shape and finite non-bool distances."""
    if not isinstance(cached, dict):
        return None
    raw_min = cached.get("min_heavy_atom_dist_angstrom")
    if raw_min is None or isinstance(raw_min, bool) or not isinstance(raw_min, (int, float)):
        return None
    min_dist = float(raw_min)
    if not math.isfinite(min_dist) or min_dist < 0.0:
        return None
    raw_chains = cached.get("chain_min_dists")
    if not isinstance(raw_chains, dict) or not raw_chains:
        return None
    chain_min_dists: dict[str, float] = {}
    for k, v in raw_chains.items():
        if not isinstance(k, str) or not k.strip():
            return None
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return None
        chain_min_dists[k] = fv
    if abs(min(chain_min_dists.values()) - min_dist) > 0.01:
        return None
    return min_dist, chain_min_dists


def verify_pdb_chain_contact(
    pdb_id: str,
    ligand_comp_id: str,
    requested_uniprot: str,
    *,
    client: httpx.Client | None = None,
    cache: LitmusCache | None = None,
    coord_cache_dir: Path | None = None,
    cutoff_angstrom: float = DIRECT_CONTACT_CUTOFF_ANGSTROM,
) -> tuple[PdbContactClass, float | None, list[str], bool, str | None, FailedQueryRecord | None]:
    """Verify physical heavy-atom residue contact between a PDB ligand and `requested_uniprot` (fail-closed).

    Caches raw measured distances independently of `cutoff_angstrom` so arbitrary cutoff calls (e.g. 2.94 vs 2.90 A)
    never contaminate each other.
    """
    cutoff_angstrom = validate_finite_float(
        cutoff_angstrom,
        field_name="cutoff_angstrom",
        min_value=0.0,
        inclusive_min=False,
    )
    pid = pdb_id.strip().upper()
    ccd = ligand_comp_id.strip().upper()
    uid = requested_uniprot.strip().upper()

    local_cache = cache or LitmusCache()
    ck = f"{pid}:{ccd}:{uid}"
    cached = local_cache.get_json("pdb_chain_contact_v3", ck)
    parsed_cached = _parse_cached_contact_record(cached)
    if parsed_cached is not None:
        cached_min_dist, cached_chain_dists = parsed_cached
        cls, dist, chains, eligible, inelig_reason = _classify_from_measured_distance(
            cached_min_dist,
            cached_chain_dists,
            cutoff_angstrom,
        )
        return cls, dist, chains, eligible, inelig_reason, None

    own_client = client is None
    sess = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)
    cdir = coord_cache_dir or default_pdb_coord_cache_dir()
    try:
        cif_bytes, dl_err = _download_pdb_cif_gz(pid, client=sess, coord_cache_dir=cdir)
        if dl_err or cif_bytes is None:
            return (
                "UNRESOLVED_CHAIN_CONTACT",
                None,
                [],
                False,
                "unresolved_pdb_chain_contact",
                dl_err
                or FailedQueryRecord(
                    source="rcsb_files", endpoint=pid, error="cif_download_failed"
                ),
            )
        min_dist, chain_min_dists, inelig, parse_err = _measure_pdb_chain_distances(
            cif_bytes,
            pdb_id=pid,
            ligand_comp_id=ccd,
            requested_uniprot=uid,
        )
        if parse_err is not None or min_dist is None:
            return (
                "UNRESOLVED_CHAIN_CONTACT",
                None,
                [],
                False,
                inelig or "unresolved_pdb_chain_contact",
                FailedQueryRecord(
                    source="rcsb_contact",
                    endpoint=f"{pid}:{ccd}:{uid}",
                    error=parse_err or "unresolved_contact",
                ),
            )
        # Persist ONLY cutoff-independent finite successfully measured distances!
        if (
            math.isfinite(min_dist)
            and min_dist >= 0.0
            and bool(chain_min_dists)
            and all(math.isfinite(v) and v >= 0.0 for v in chain_min_dists.values())
            and abs(min(chain_min_dists.values()) - min_dist) <= 0.01
        ):
            local_cache.set_json(
                "pdb_chain_contact_v3",
                ck,
                {
                    "min_heavy_atom_dist_angstrom": min_dist,
                    "chain_min_dists": chain_min_dists,
                },
            )
        cls, dist, chains, eligible, inelig_reason = _classify_from_measured_distance(
            min_dist, chain_min_dists, cutoff_angstrom
        )
        return cls, dist, chains, eligible, inelig_reason, None
    finally:
        if own_client:
            sess.close()
