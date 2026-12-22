"""Local SQLite WAL cache and persistent work queue for litmus-bio."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from litmus_bio.config import REPO_LITMUS_DB_PATH, default_litmus_db_path


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


class LitmusCache:
    """Lightweight SQLite WAL cache for API responses, AID metadata, folds, and job queue."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._explicit_db_path = db_path is not None
        self.db_path = Path(db_path) if db_path is not None else default_litmus_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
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
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (target_hash, inchikey, model_version, preset)
                );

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
            cols = {row["name"] for row in con.execute("PRAGMA table_info(benchmark_folds)").fetchall()}
            if "run_id" not in cols:
                con.execute("ALTER TABLE benchmark_folds ADD COLUMN run_id TEXT")
            if "first_folded_at_utc" not in cols:
                con.execute("ALTER TABLE benchmark_folds ADD COLUMN first_folded_at_utc TEXT")

    def get_json(self, namespace: str, cache_key: str) -> Any | None:
        with self._connect() as con:
            row = con.execute(
                "SELECT payload_json FROM kv_cache WHERE namespace = ? AND cache_key = ?",
                (namespace, cache_key),
            ).fetchone()
            return json.loads(row["payload_json"]) if row else None

    def set_json(self, namespace: str, cache_key: str, payload: Any) -> None:
        with self._connect() as con:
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
        with self._connect() as con:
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
        with self._connect() as con:
            row = con.execute("SELECT * FROM aid_metadata WHERE aid = ?", (int(aid),)).fetchone()
            return dict(row) if row else None

    def get_cached_fold(
        self,
        *,
        target_hash: str,
        inchikey: str,
        model_version: str,
        preset: str,
        fallback_repo_db: Path | None = REPO_LITMUS_DB_PATH,
    ) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute(
                """
                SELECT * FROM benchmark_folds
                WHERE target_hash = ? AND inchikey = ? AND model_version = ? AND preset = ?
                """,
                (target_hash, inchikey, model_version, preset),
            ).fetchone()
            if row:
                return dict(row)

        # Optional read-only fallback to repo-local litmus_bio.db ONLY when using the default XDG cache
        # (NEVER leak repo-local folds into an explicitly isolated `LitmusCache(custom_path)`!)
        if (
            not self._explicit_db_path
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
                return dict(rrow)
        return None

    def save_fold(self, rec: dict[str, Any]) -> None:
        now = _utcnow_iso()
        first_ts = rec.get("first_folded_at_utc") or rec.get("created_at")
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO benchmark_folds (
                    target_slug, target_hash, inchikey, model_version, preset, smiles,
                    cif_path, affinity_probability, affinity_pred_value, iptm, plddt_ligand,
                    strain_local_kcal, strain_global_kcal, geometry_json, confidence_json,
                    wall_clock_sec, peak_rss_mb, source_db, run_id, first_folded_at_utc, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    first_folded_at_utc = COALESCE(benchmark_folds.first_folded_at_utc, excluded.first_folded_at_utc)
                """,
                (
                    rec["target_slug"],
                    rec["target_hash"],
                    rec["inchikey"],
                    rec["model_version"],
                    rec["preset"],
                    rec["smiles"],
                    rec.get("cif_path"),
                    rec.get("affinity_probability"),
                    rec.get("affinity_pred_value"),
                    rec.get("iptm"),
                    rec.get("plddt_ligand"),
                    rec.get("strain_local_kcal"),
                    rec.get("strain_global_kcal"),
                    json.dumps(rec.get("geometry") or {}),
                    json.dumps(rec.get("confidence") or {}) if not isinstance(rec.get("confidence"), str) else rec.get("confidence"),
                    rec.get("wall_clock_sec"),
                    rec.get("peak_rss_mb"),
                    rec.get("source_db", "litmus_bio"),
                    rec.get("run_id"),
                    first_ts,
                    now,
                ),
            )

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
        with self._connect() as con:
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
