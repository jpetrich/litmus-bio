"""Local SQLite WAL cache and persistent work queue for litmus-bio."""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import sqlite3
import tempfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litmus_bio.config import REPO_LITMUS_DB_PATH, default_litmus_db_path


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write `data` to `path` via a sibling temporary file, fsync, and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def read_gzip_json_safe(path: Path, *, unlink_on_error: bool = True) -> Any | None:
    """Read gzip-compressed JSON from `path`; optionally unlink and return `None` on corruption."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        raw_bytes = target.read_bytes()
        text = gzip.decompress(raw_bytes).decode("utf-8")
        return json.loads(text)
    except (
        gzip.BadGzipFile,
        EOFError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        zlib.error,
    ):
        if unlink_on_error:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
        return None


class LitmusCache:
    """Lightweight SQLite WAL cache for API responses, AID metadata, folds, and job queue."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._explicit_db_path = db_path is not None
        self.db_path = Path(db_path) if db_path is not None else default_litmus_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.OperationalError:
            pass
        con.row_factory = sqlite3.Row
        return con

    def _connect_immutable_ro(
        self,
        exc: sqlite3.OperationalError | None = None,
    ) -> sqlite3.Connection | None:
        """Open an existing read-only DB with SQLite `immutable=1` ONLY when safe.

        Requires a read-only OperationalError (never lock/busy/decode failures) and verifies
        that neither `-wal` nor `-journal` exists with non-zero size for both the configured
        path and its resolved canonical target.
        """
        try:
            resolved = self.db_path.resolve()
        except OSError:
            return None
        if not resolved.is_file():
            return None

        ro_access = (
            not os.access(self.db_path, os.W_OK)
            or not os.access(self.db_path.parent, os.W_OK)
            or not os.access(resolved, os.W_OK)
            or not os.access(resolved.parent, os.W_OK)
        )
        if exc is not None:
            msg = str(exc).lower()
            is_ro_err = ("readonly" in msg) or ("unable to open" in msg and ro_access)
            if not is_ro_err:
                return None
        elif not ro_access:
            return None

        for base in (self.db_path, resolved):
            for suffix in ("-wal", "-journal"):
                sidecar = Path(f"{base}{suffix}")
                try:
                    st = sidecar.stat()
                except FileNotFoundError:
                    continue
                except OSError:
                    return None
                if st.st_size > 0:
                    return None

        uri = f"{resolved.as_uri()}?immutable=1"
        con = sqlite3.connect(uri, uri=True, timeout=30.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as con:
            try:
                with con:
                    con.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    namespace TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, cache_key)
                );

                CREATE TABLE IF NOT EXISTS aid_metadata (
                    aid INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    classification TEXT NOT NULL,
                    mechanism TEXT NOT NULL,
                    wavelength_nm TEXT,
                    detergent TEXT,
                    verified_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_folds (
                    target_slug TEXT NOT NULL,
                    target_hash TEXT NOT NULL,
                    inchikey TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    smiles TEXT NOT NULL,
                    cif_path TEXT,
                    affinity_probability REAL,
                    affinity_pred_value REAL,
                    iptm REAL,
                    plddt_ligand REAL,
                    strain_local_kcal REAL,
                    strain_global_kcal REAL,
                    geometry_json TEXT,
                    confidence_json TEXT,
                    wall_clock_sec REAL,
                    peak_rss_mb REAL,
                    source_db TEXT NOT NULL DEFAULT 'litmus_bio',
                    run_id TEXT,
                    first_folded_at_utc TEXT,
                    backend_name TEXT,
                    pose_path TEXT,
                    primary_score REAL,
                    primary_score_key TEXT,
                    score_direction TEXT,
                    scores_json TEXT,
                    request_hash TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (target_hash, inchikey, model_version, preset)
                );

                CREATE TABLE IF NOT EXISTS benchmark_fold_variants (
                    request_hash TEXT PRIMARY KEY,
                    target_slug TEXT NOT NULL,
                    target_hash TEXT NOT NULL,
                    inchikey TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    smiles TEXT NOT NULL,
                    cif_path TEXT,
                    affinity_probability REAL,
                    affinity_pred_value REAL,
                    iptm REAL,
                    plddt_ligand REAL,
                    strain_local_kcal REAL,
                    strain_global_kcal REAL,
                    geometry_json TEXT,
                    confidence_json TEXT,
                    wall_clock_sec REAL,
                    peak_rss_mb REAL,
                    source_db TEXT NOT NULL DEFAULT 'litmus_bio',
                    run_id TEXT,
                    first_folded_at_utc TEXT,
                    backend_name TEXT,
                    pose_path TEXT,
                    primary_score REAL,
                    primary_score_key TEXT,
                    score_direction TEXT,
                    scores_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_fold_variants_lookup
                    ON benchmark_fold_variants (target_hash, inchikey, model_version, preset, backend_name);

                CREATE TABLE IF NOT EXISTS work_queue (
                    job_id TEXT PRIMARY KEY,
                    milestone TEXT NOT NULL,
                    target_slug TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    error_msg TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
                    cols = {
                        row["name"]
                        for row in con.execute("PRAGMA table_info(benchmark_folds)").fetchall()
                    }
                    for col_name, col_type in (
                        ("run_id", "TEXT"),
                        ("first_folded_at_utc", "TEXT"),
                        ("backend_name", "TEXT"),
                        ("pose_path", "TEXT"),
                        ("primary_score", "REAL"),
                        ("primary_score_key", "TEXT"),
                        ("score_direction", "TEXT"),
                        ("scores_json", "TEXT"),
                        ("request_hash", "TEXT"),
                    ):
                        if col_name not in cols:
                            con.execute(f"ALTER TABLE benchmark_folds ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError:
                if not self.db_path.exists():
                    raise
                try:
                    existing_tables = {
                        row["name"]
                        for row in con.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                except sqlite3.OperationalError as ro_exc:
                    ro_con = self._connect_immutable_ro(ro_exc)
                    if ro_con is None:
                        raise
                    with contextlib.closing(ro_con):
                        existing_tables = {
                            row["name"]
                            for row in ro_con.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            ).fetchall()
                        }
                if not ({"kv_cache", "benchmark_folds"} & existing_tables):
                    raise

    def get_json(self, namespace: str, cache_key: str) -> Any | None:
        try:
            with contextlib.closing(self._connect()) as con:
                row = con.execute(
                    "SELECT CAST(payload_json AS BLOB) AS payload_json "
                    "FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                    (namespace, cache_key),
                ).fetchone()
                if not row:
                    return None
                try:
                    return json.loads(row["payload_json"])
                except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
                    try:
                        con.execute(
                            "DELETE FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                            (namespace, cache_key),
                        )
                        con.commit()
                    except sqlite3.OperationalError:
                        pass
                    return None
        except sqlite3.OperationalError as exc:
            ro_con = self._connect_immutable_ro(exc)
            if ro_con is None:
                raise
            with contextlib.closing(ro_con):
                row = ro_con.execute(
                    "SELECT CAST(payload_json AS BLOB) AS payload_json "
                    "FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                    (namespace, cache_key),
                ).fetchone()
            if not row:
                return None
            try:
                return json.loads(row["payload_json"])
            except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
                return None

    def set_json(self, namespace: str, cache_key: str, payload: Any) -> None:
        with contextlib.closing(self._connect()) as con, con:
            con.execute(
                """
                INSERT INTO kv_cache (namespace, cache_key, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(namespace, cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (namespace, cache_key, json.dumps(payload), _utcnow_iso()),
            )

    def upsert_aid_metadata(self, meta: dict[str, Any]) -> None:
        with contextlib.closing(self._connect()) as con, con:
            con.execute(
                """
                INSERT INTO aid_metadata (
                    aid, name, description, classification, mechanism, wavelength_nm, detergent, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(aid) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    classification = excluded.classification,
                    mechanism = excluded.mechanism,
                    wavelength_nm = excluded.wavelength_nm,
                    detergent = excluded.detergent,
                    verified_at = excluded.verified_at
                """,
                (
                    int(meta["aid"]),
                    str(meta["name"]),
                    meta.get("description"),
                    str(meta["classification"]),
                    str(meta["mechanism"]),
                    meta.get("wavelength_nm"),
                    meta.get("detergent"),
                    _utcnow_iso(),
                ),
            )

    def get_aid_metadata(self, aid: int) -> dict[str, Any] | None:
        try:
            with contextlib.closing(self._connect()) as con:
                row = con.execute("SELECT * FROM aid_metadata WHERE aid = ?", (int(aid),)).fetchone()
                return dict(row) if row else None
        except sqlite3.OperationalError as exc:
            ro_con = self._connect_immutable_ro(exc)
            if ro_con is None:
                raise
            with contextlib.closing(ro_con):
                row = ro_con.execute("SELECT * FROM aid_metadata WHERE aid = ?", (int(aid),)).fetchone()
                return dict(row) if row else None

    def get_cached_fold(
        self,
        *,
        target_hash: str,
        inchikey: str,
        model_version: str,
        preset: str,
        backend_name: str | None = None,
        request_hash: str | None = None,
        allow_legacy_fallback: bool | None = None,
        fallback_repo_db: Path | None = REPO_LITMUS_DB_PATH,
    ) -> dict[str, Any] | None:
        use_legacy_fallback = (
            allow_legacy_fallback
            if allow_legacy_fallback is not None
            else (request_hash is None or backend_name in (None, "boltz2"))
        )

        def _query_primary(con: sqlite3.Connection) -> dict[str, Any] | None:
            if request_hash is not None:
                if backend_name is not None:
                    vrow = con.execute(
                        """
                        SELECT * FROM benchmark_fold_variants
                        WHERE request_hash = ? AND backend_name = ?
                        """,
                        (request_hash, backend_name),
                    ).fetchone()
                else:
                    vrow = con.execute(
                        """
                        SELECT * FROM benchmark_fold_variants
                        WHERE request_hash = ?
                        """,
                        (request_hash,),
                    ).fetchone()
                if vrow:
                    return dict(vrow)

            row = con.execute(
                """
                SELECT * FROM benchmark_folds
                WHERE target_hash = ? AND inchikey = ? AND model_version = ? AND preset = ?
                """,
                (target_hash, inchikey, model_version, preset),
            ).fetchone()
            if row:
                d = dict(row)
                row_req = d.get("request_hash")
                row_backend = d.get("backend_name")
                if request_hash is not None:
                    if row_req:
                        if row_req == request_hash and (
                            backend_name is None or row_backend == backend_name
                        ):
                            return d
                    elif (
                        use_legacy_fallback
                        and backend_name in (None, "boltz2")
                        and row_backend in (None, "boltz2", "local_mps")
                    ):
                        return d
                elif backend_name is not None:
                    if row_backend == backend_name or (
                        use_legacy_fallback
                        and backend_name == "boltz2"
                        and row_backend in (None, "local_mps")
                    ):
                        return d
                else:
                    return d
            return None

        try:
            with contextlib.closing(self._connect()) as con:
                primary_hit = _query_primary(con)
        except sqlite3.OperationalError as exc:
            ro_con = self._connect_immutable_ro(exc)
            if ro_con is None:
                raise
            with contextlib.closing(ro_con):
                primary_hit = _query_primary(ro_con)
        if primary_hit is not None:
            return primary_hit

        # Optional read-only fallback to repo-local litmus_bio.db ONLY when using the default XDG cache
        # for legacy Boltz-2 entries without docking receptor/box overrides.
        if (
            not self._explicit_db_path
            and use_legacy_fallback
            and backend_name in (None, "boltz2")
            and fallback_repo_db
            and fallback_repo_db.exists()
            and fallback_repo_db.resolve() != self.db_path.resolve()
        ):
            rcon = sqlite3.connect(f"file:{fallback_repo_db}?mode=ro", uri=True)
            rcon.row_factory = sqlite3.Row
            try:
                rrow = rcon.execute(
                    """
                    SELECT * FROM benchmark_folds
                    WHERE target_hash = ? AND inchikey = ? AND model_version = ? AND preset = ?
                    LIMIT 1
                    """,
                    (target_hash, inchikey, model_version, preset),
                ).fetchone()
            except sqlite3.OperationalError:
                rrow = None
            finally:
                rcon.close()
            if rrow:
                rd = dict(rrow)
                rd_req = rd.get("request_hash")
                rd_backend = rd.get("backend_name")
                if request_hash is not None and rd_req and rd_req != request_hash:
                    return None
                if rd_backend in (None, "boltz2", "local_mps"):
                    return rd
        return None

    def save_fold(self, rec: dict[str, Any]) -> None:
        now = _utcnow_iso()
        first_ts = rec.get("first_folded_at_utc") or rec.get("created_at")
        raw_pose = rec.get("pose_path") if rec.get("pose_path") is not None else rec.get("cif_path")
        pose_path = str(raw_pose) if raw_pose is not None else None
        raw_cif = rec.get("cif_path")
        if raw_cif is None and isinstance(pose_path, str) and pose_path.lower().endswith((".cif", ".mmcif")):
            cif_path: str | None = pose_path
        else:
            cif_path = str(raw_cif) if raw_cif is not None else None

        raw_scores = rec.get("scores_json")
        if isinstance(raw_scores, str):
            scores_json: str | None = raw_scores
        elif rec.get("scores") is not None:
            scores_json = json.dumps(rec["scores"])
        else:
            scores_json = None

        req_hash = str(rec["request_hash"]) if rec.get("request_hash") else None
        geom_json = json.dumps(rec.get("geometry") or {})
        conf_json = (
            json.dumps(rec.get("confidence") or {})
            if not isinstance(rec.get("confidence"), str)
            else rec.get("confidence")
        )
        source_db = str(rec.get("source_db", "litmus_bio"))
        backend_name = rec.get("backend_name")
        new_failed = source_db.endswith("_failed")

        with contextlib.closing(self._connect()) as con, con:
            if req_hash is not None:
                existing_v = con.execute(
                    "SELECT source_db FROM benchmark_fold_variants WHERE request_hash = ?",
                    (req_hash,),
                ).fetchone()
                v_keep_first = existing_v is not None and not str(existing_v["source_db"] or "").endswith("_failed")
                con.execute(
                    """
                    INSERT INTO benchmark_fold_variants (
                        request_hash, target_slug, target_hash, inchikey, model_version, preset, smiles,
                        cif_path, affinity_probability, affinity_pred_value, iptm, plddt_ligand,
                        strain_local_kcal, strain_global_kcal, geometry_json, confidence_json,
                        wall_clock_sec, peak_rss_mb, source_db, run_id, first_folded_at_utc,
                        backend_name, pose_path, primary_score, primary_score_key,
                        score_direction, scores_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(request_hash) DO UPDATE SET
                        target_slug = excluded.target_slug,
                        smiles = excluded.smiles,
                        cif_path = excluded.cif_path,
                        affinity_probability = excluded.affinity_probability,
                        affinity_pred_value = excluded.affinity_pred_value,
                        iptm = excluded.iptm,
                        plddt_ligand = excluded.plddt_ligand,
                        strain_local_kcal = excluded.strain_local_kcal,
                        strain_global_kcal = excluded.strain_global_kcal,
                        geometry_json = excluded.geometry_json,
                        confidence_json = excluded.confidence_json,
                        wall_clock_sec = excluded.wall_clock_sec,
                        peak_rss_mb = excluded.peak_rss_mb,
                        source_db = excluded.source_db,
                        run_id = excluded.run_id,
                        first_folded_at_utc = CASE
                            WHEN ? THEN COALESCE(benchmark_fold_variants.first_folded_at_utc, excluded.first_folded_at_utc)
                            ELSE excluded.first_folded_at_utc
                        END,
                        backend_name = excluded.backend_name,
                        pose_path = excluded.pose_path,
                        primary_score = excluded.primary_score,
                        primary_score_key = excluded.primary_score_key,
                        score_direction = excluded.score_direction,
                        scores_json = excluded.scores_json,
                        created_at = excluded.created_at
                    """,
                    (
                        req_hash,
                        rec["target_slug"],
                        rec["target_hash"],
                        rec["inchikey"],
                        rec["model_version"],
                        rec["preset"],
                        rec["smiles"],
                        cif_path,
                        rec.get("affinity_probability"),
                        rec.get("affinity_pred_value"),
                        rec.get("iptm"),
                        rec.get("plddt_ligand"),
                        rec.get("strain_local_kcal"),
                        rec.get("strain_global_kcal"),
                        geom_json,
                        conf_json,
                        rec.get("wall_clock_sec"),
                        rec.get("peak_rss_mb"),
                        source_db,
                        rec.get("run_id"),
                        first_ts,
                        backend_name,
                        pose_path,
                        rec.get("primary_score"),
                        rec.get("primary_score_key"),
                        rec.get("score_direction"),
                        scores_json,
                        now,
                        1 if v_keep_first else 0,
                    ),
                )

            existing = con.execute(
                """
                SELECT request_hash, backend_name, source_db
                FROM benchmark_folds
                WHERE target_hash = ? AND inchikey = ? AND model_version = ? AND preset = ?
                """,
                (rec["target_hash"], rec["inchikey"], rec["model_version"], rec["preset"]),
            ).fetchone()

            should_write_primary = existing is None
            keep_first_ts = True
            if existing is not None:
                ex_req = existing["request_hash"]
                ex_backend = existing["backend_name"]
                ex_failed = str(existing["source_db"] or "").endswith("_failed")
                same_req = (req_hash is None and ex_req is None) or (
                    req_hash is not None and ex_req == req_hash
                )
                both_external = backend_name == "external" and ex_backend == "external"
                legacy_compatible = (
                    ex_req is None
                    and backend_name in (None, ex_backend)
                    or (ex_req is None and ex_backend is None and backend_name == "boltz2")
                )
                if same_req or both_external or (legacy_compatible and not new_failed):
                    should_write_primary = True
                    keep_first_ts = not (ex_failed and not new_failed)
                elif ex_failed and not new_failed and ex_backend == backend_name:
                    should_write_primary = True
                    keep_first_ts = False

            if should_write_primary:
                con.execute(
                    """
                    INSERT INTO benchmark_folds (
                        target_slug, target_hash, inchikey, model_version, preset, smiles,
                        cif_path, affinity_probability, affinity_pred_value, iptm, plddt_ligand,
                        strain_local_kcal, strain_global_kcal, geometry_json, confidence_json,
                        wall_clock_sec, peak_rss_mb, source_db, run_id, first_folded_at_utc,
                        backend_name, pose_path, primary_score, primary_score_key,
                        score_direction, scores_json, request_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(target_hash, inchikey, model_version, preset) DO UPDATE SET
                        cif_path = excluded.cif_path,
                        affinity_probability = excluded.affinity_probability,
                        affinity_pred_value = excluded.affinity_pred_value,
                        iptm = excluded.iptm,
                        plddt_ligand = excluded.plddt_ligand,
                        strain_local_kcal = excluded.strain_local_kcal,
                        strain_global_kcal = excluded.strain_global_kcal,
                        geometry_json = excluded.geometry_json,
                        confidence_json = excluded.confidence_json,
                        wall_clock_sec = excluded.wall_clock_sec,
                        peak_rss_mb = excluded.peak_rss_mb,
                        source_db = excluded.source_db,
                        run_id = excluded.run_id,
                        first_folded_at_utc = CASE
                            WHEN ? THEN COALESCE(benchmark_folds.first_folded_at_utc, excluded.first_folded_at_utc)
                            ELSE excluded.first_folded_at_utc
                        END,
                        backend_name = excluded.backend_name,
                        pose_path = excluded.pose_path,
                        primary_score = excluded.primary_score,
                        primary_score_key = excluded.primary_score_key,
                        score_direction = excluded.score_direction,
                        scores_json = excluded.scores_json,
                        request_hash = excluded.request_hash
                    """,
                    (
                        rec["target_slug"],
                        rec["target_hash"],
                        rec["inchikey"],
                        rec["model_version"],
                        rec["preset"],
                        rec["smiles"],
                        cif_path,
                        rec.get("affinity_probability"),
                        rec.get("affinity_pred_value"),
                        rec.get("iptm"),
                        rec.get("plddt_ligand"),
                        rec.get("strain_local_kcal"),
                        rec.get("strain_global_kcal"),
                        geom_json,
                        conf_json,
                        rec.get("wall_clock_sec"),
                        rec.get("peak_rss_mb"),
                        source_db,
                        rec.get("run_id"),
                        first_ts,
                        backend_name,
                        pose_path,
                        rec.get("primary_score"),
                        rec.get("primary_score_key"),
                        rec.get("score_direction"),
                        scores_json,
                        req_hash,
                        now,
                        1 if keep_first_ts else 0,
                    ),
                )

    def list_folds_for_target(
        self,
        *,
        target_hash: str | None = None,
        target_slug: str | None = None,
        model_versions: list[str] | tuple[str, ...] | None = None,
        preset: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query cached ``benchmark_folds`` rows across one or more ``model_version`` keys."""
        clauses: list[str] = []
        params: list[Any] = []
        if target_hash:
            clauses.append("target_hash = ?")
            params.append(target_hash)
        if target_slug:
            clauses.append("target_slug = ?")
            params.append(target_slug)
        if preset:
            clauses.append("preset = ?")
            params.append(preset)
        if model_versions:
            placeholders = ", ".join("?" for _ in model_versions)
            clauses.append(f"model_version IN ({placeholders})")
            params.extend(model_versions)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM benchmark_folds {where_sql} "
            "ORDER BY inchikey ASC, model_version ASC, preset ASC"
        )
        try:
            with contextlib.closing(self._connect()) as con:
                return [dict(r) for r in con.execute(sql, tuple(params)).fetchall()]
        except sqlite3.OperationalError as exc:
            ro_con = self._connect_immutable_ro(exc)
            if ro_con is None:
                raise
            with contextlib.closing(ro_con):
                return [dict(r) for r in ro_con.execute(sql, tuple(params)).fetchall()]

    def upsert_job(
        self,
        *,
        job_id: str,
        milestone: str,
        target_slug: str,
        regime: str,
        status: str,
        payload: dict[str, Any],
        error_msg: str | None = None,
    ) -> None:
        with contextlib.closing(self._connect()) as con, con:
            con.execute(
                """
                INSERT INTO work_queue (job_id, milestone, target_slug, regime, status, payload_json, error_msg, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    error_msg = excluded.error_msg,
                    updated_at = excluded.updated_at
                """,
                (job_id, milestone, target_slug, regime, status, json.dumps(payload), error_msg, _utcnow_iso()),
            )
