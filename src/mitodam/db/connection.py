"""Thread-safe SQLite WAL connection manager for high-scale (500K+ file) workloads."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class DatabaseManager:
    """Manages thread-local SQLite WAL connections and serialized write transactions.

    WAL mode allows concurrent read-only queries from the PySide6 UI thread while
    background workers stream chunked write transactions without blocking renders.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._connections: set[sqlite3.Connection] = set()
        self._conn_registry_lock = threading.Lock()
        self._active_ops_cond = threading.Condition(self._conn_registry_lock)
        self._active_ops: int = 0
        self._closed: bool = False

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,  # Explicit BEGIN / COMMIT / ROLLBACK control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        self._apply_pragmas(conn)
        with self._conn_registry_lock:
            self._connections.add(conn)
        return conn

    @staticmethod
    def _apply_pragmas(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        # Phase B memory ceiling (<500 MB peak RSS at 500K-2M files):
        # cache_size/mmap_size are PER-CONNECTION ceilings and this
        # manager hands out one connection per thread (UI + workers),
        # so the old 64 MB cache + 256 MB mmap could claim most of the
        # budget several times over once the DB outgrows them. 32 MB
        # cache + 64 MB mmap keep the hot index pages resident while
        # bounding the worst case across a handful of connections.
        conn.execute("PRAGMA cache_size = -32768;")      # 32 MB page cache
        conn.execute("PRAGMA mmap_size = 67108864;")     # 64 MB mmap
        conn.execute("PRAGMA busy_timeout = 30000;")

    def get_connection(self) -> sqlite3.Connection:
        """Return the thread-local SQLite connection, creating it if needed."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._create_connection()
            self._local.conn = conn
        return conn

    def initialize(self) -> None:
        """Run additive migrations on existing tables first, then apply schema.sql idempotently."""
        schema_path = Path(__file__).with_name("schema.sql")
        schema_sql = schema_path.read_text(encoding="utf-8")
        with self._write_lock:
            conn = self.get_connection()
            # Migrate existing tables BEFORE executescript creates new indexes on added columns!
            self._run_additive_migrations(conn)
            conn.executescript(schema_sql)
            self._run_additive_migrations(conn)
            # executescript resets implicit transactions; re-assert pragmas cleanly
            self._apply_pragmas(conn)

    @staticmethod
    def _run_additive_migrations(conn: sqlite3.Connection) -> None:
        """Safely add v2/v3 columns to existing WAL databases without data loss."""
        file_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(files);").fetchall()}
        if file_cols:
            if "vision_embedding" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN vision_embedding BLOB;")
            if "embedding_model" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN embedding_model TEXT;")
            if "pixel_blake3" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN pixel_blake3 BLOB;")
            if "is_screenshot" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN is_screenshot INTEGER NOT NULL DEFAULT 0;")
            if "screenshot_reason" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN screenshot_reason TEXT;")
            if "smart_tags" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN smart_tags TEXT;")
            if "classifier_version" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN classifier_version INTEGER DEFAULT 0;")
            if "scene_tags" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN scene_tags TEXT;")
            if "is_sidecar" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN is_sidecar INTEGER NOT NULL DEFAULT 0;")
            if "paired_master_id" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN paired_master_id INTEGER;")
            if "video_bitrate_kbps" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN video_bitrate_kbps INTEGER;")
            if "is_keeper" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN is_keeper INTEGER NOT NULL DEFAULT 1;")
            if "quality_summary" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN quality_summary TEXT;")
            if "dhash_rot90" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN dhash_rot90 INTEGER;")
            if "dhash_rot270" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN dhash_rot270 INTEGER;")
            if "sharpness_score" not in file_cols:
                # Phase 2: Laplacian-variance sharpness at decode time
                # (Master Plan assets.sharpness_score / Best Photo).
                conn.execute("ALTER TABLE files ADD COLUMN sharpness_score REAL;")
            if "timestamp_confidence" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN timestamp_confidence REAL;")
            if "timestamp_audit_json" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN timestamp_audit_json TEXT;")
            if "subsec_ms" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN subsec_ms INTEGER;")
            if "location_source" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN location_source TEXT;")
            if "location_label" not in file_cols:
                conn.execute("ALTER TABLE files ADD COLUMN location_label TEXT;")

        # Phase 2: model_tag on the legacy People tables so embeddings
        # from different face models never cluster together.
        prof_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(people_profiles);").fetchall()}
        if prof_cols and "model_tag" not in prof_cols:
            conn.execute("ALTER TABLE people_profiles ADD COLUMN model_tag TEXT;")
        sight_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(face_sightings);").fetchall()}
        if sight_cols:
            if "model_tag" not in sight_cols:
                conn.execute("ALTER TABLE face_sightings ADD COLUMN model_tag TEXT;")
            if "landmarks_json" not in sight_cols:
                conn.execute("ALTER TABLE face_sightings ADD COLUMN landmarks_json TEXT;")
            if "eyes_open_score" not in sight_cols:
                conn.execute("ALTER TABLE face_sightings ADD COLUMN eyes_open_score REAL;")

        grp_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(duplicate_groups);").fetchall()}
        if grp_cols:
            if "match_reason" not in grp_cols:
                conn.execute("ALTER TABLE duplicate_groups ADD COLUMN match_reason TEXT;")

        run_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(scan_runs);").fetchall()}
        if run_cols:
            if "volume_total_bytes" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN volume_total_bytes INTEGER NOT NULL DEFAULT 0;")
            if "volume_used_bytes" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN volume_used_bytes INTEGER NOT NULL DEFAULT 0;")
            if "excluded_dirs_count" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN excluded_dirs_count INTEGER NOT NULL DEFAULT 0;")
            if "excluded_files_count" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN excluded_files_count INTEGER NOT NULL DEFAULT 0;")
            if "unreadable_count" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN unreadable_count INTEGER NOT NULL DEFAULT 0;")
            if "is_full_volume_scan" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN is_full_volume_scan INTEGER NOT NULL DEFAULT 1;")
            if "scan_engine" not in run_cols:
                conn.execute("ALTER TABLE scan_runs ADD COLUMN scan_engine TEXT NOT NULL DEFAULT 'SCANDIR_BFS';")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize a write transaction across threads with automatic rollback on error."""
        with self._conn_registry_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("DatabaseManager is closed.")
            self._active_ops += 1
        try:
            with self._write_lock:
                conn = self.get_connection()
                in_tx = conn.in_transaction
                if not in_tx:
                    conn.execute("BEGIN IMMEDIATE;")
                try:
                    yield conn
                    if not in_tx:
                        conn.execute("COMMIT;")
                except BaseException:
                    if not in_tx and conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
        finally:
            with self._conn_registry_lock:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._active_ops_cond.notify_all()

    @contextmanager
    def read_cursor(self) -> Iterator[sqlite3.Cursor]:
        """Return a read-only cursor without acquiring the global write lock."""
        with self._conn_registry_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("DatabaseManager is closed.")
            self._active_ops += 1
        try:
            conn = self.get_connection()
            cur = conn.cursor()
            try:
                yield cur
            finally:
                cur.close()
        finally:
            with self._conn_registry_lock:
                self._active_ops -= 1
                if self._active_ops == 0:
                    self._active_ops_cond.notify_all()

    def integrity_check(self, *, quick: bool = False) -> tuple[bool, list[str]]:
        """Verify DB integrity after an interrupted run (Phase B).

        Runs SQLite ``integrity_check`` (or ``quick_check``) plus
        ``foreign_key_check``. Returns ``(ok, problems)``; ``ok`` is
        True only when integrity reports exactly ``ok`` and no foreign
        key violations exist. Safe to call on a reopened WAL database:
        SQLite replays/rolls back the WAL before answering.
        """
        problems: list[str] = []
        pragma = "quick_check" if quick else "integrity_check"
        with self.read_cursor() as cur:
            rows = cur.execute(f"PRAGMA {pragma};").fetchall()
            results = [str(r[0]) for r in rows]
            if results != ["ok"]:
                problems.extend(results or [f"{pragma} returned no rows"])
            fk_rows = cur.execute("PRAGMA foreign_key_check;").fetchall()
            for r in fk_rows:
                problems.append(
                    f"foreign_key_check: table={r[0]} rowid={r[1]} "
                    f"parent={r[2]} fkid={r[3]}"
                )
        return (not problems, problems)

    def checkpoint_wal(self, mode: str = "PASSIVE") -> None:
        """Trigger a WAL checkpoint (PASSIVE, FULL, RESTART, or TRUNCATE)."""
        if mode not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            raise ValueError(f"Invalid WAL checkpoint mode: {mode}")
        with self._write_lock:
            self.get_connection().execute(f"PRAGMA wal_checkpoint({mode});")

    def close_all(self) -> None:
        """Wait for any in-flight cursors/transactions to complete, then close all SQLite connections safely."""
        with self._conn_registry_lock:
            self._closed = True
            self._active_ops_cond.wait_for(lambda: self._active_ops == 0, timeout=5.0)
            conns = list(self._connections)
            self._connections.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")
