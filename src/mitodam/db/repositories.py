"""Typed SQLite data-access repositories with keyset pagination & batch commits."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Sequence

from .connection import DatabaseManager


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class VolumeRecord:
    volume_id: int
    serial_number: str
    drive_letter: str
    label: str
    filesystem: str
    partition_style: str
    media_type: str
    total_bytes: int
    free_bytes: int
    last_seen_utc: str


@dataclass(slots=True)
class ScanRunRecord:
    run_id: int
    volume_id: int
    root_path: str
    target_root: str | None
    recovery_root: str | None
    status: str
    similarity_threshold: float
    total_files_found: int
    total_bytes_found: int
    reclaimable_bytes: int
    started_utc: str
    updated_utc: str
    completed_utc: str | None
    volume_total_bytes: int = 0
    volume_used_bytes: int = 0
    excluded_dirs_count: int = 0
    excluded_files_count: int = 0
    unreadable_count: int = 0
    is_full_volume_scan: int = 1
    scan_engine: str = "SCANDIR_BFS"


@dataclass(slots=True)
class FileInsertRow:
    run_id: int
    rel_path: str
    parent_rel_dir: str
    filename: str
    extension: str
    category: str
    size_bytes: int
    fs_ctime_utc: str | None
    fs_mtime_utc: str | None
    is_screenshot: int = 0
    screenshot_reason: str | None = None
    is_sidecar: int = 0


@dataclass(slots=True)
class CategoryStat:
    category: str
    file_count: int
    total_bytes: int


class VolumeRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def upsert_volume(
        self,
        *,
        serial_number: str,
        drive_letter: str,
        label: str,
        filesystem: str,
        partition_style: str,
        media_type: str,
        total_bytes: int,
        free_bytes: int,
    ) -> VolumeRecord:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO volumes (
                    serial_number, drive_letter, label, filesystem,
                    partition_style, media_type, total_bytes, free_bytes, last_seen_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(serial_number) DO UPDATE SET
                    drive_letter = excluded.drive_letter,
                    label = excluded.label,
                    filesystem = excluded.filesystem,
                    partition_style = excluded.partition_style,
                    media_type = excluded.media_type,
                    total_bytes = excluded.total_bytes,
                    free_bytes = excluded.free_bytes,
                    last_seen_utc = excluded.last_seen_utc
                """,
                (
                    serial_number,
                    drive_letter,
                    label,
                    filesystem,
                    partition_style,
                    media_type,
                    total_bytes,
                    free_bytes,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM volumes WHERE serial_number = ?",
                (serial_number,),
            ).fetchone()
        return VolumeRecord(**dict(row))

    def get_by_id(self, volume_id: int) -> VolumeRecord | None:
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT * FROM volumes WHERE volume_id = ?",
                (volume_id,),
            ).fetchone()
        return VolumeRecord(**dict(row)) if row else None

    def get_by_serial(self, serial_number: str) -> VolumeRecord | None:
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT * FROM volumes WHERE serial_number = ?",
                (serial_number,),
            ).fetchone()
        return VolumeRecord(**dict(row)) if row else None

    def list_volumes(self) -> list[VolumeRecord]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT * FROM volumes ORDER BY drive_letter ASC"
            ).fetchall()
        return [VolumeRecord(**dict(r)) for r in rows]


class ScanRunRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_run(
        self,
        *,
        volume_id: int,
        root_path: str,
        target_root: str | None = None,
        recovery_root: str | None = None,
        similarity_threshold: float = 90.0,
    ) -> ScanRunRecord:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO scan_runs (
                    volume_id, root_path, target_root, recovery_root,
                    status, similarity_threshold, started_utc, updated_utc
                ) VALUES (?, ?, ?, ?, 'SCANNING', ?, ?, ?)
                """,
                (
                    volume_id,
                    root_path,
                    target_root,
                    recovery_root,
                    similarity_threshold,
                    now,
                    now,
                ),
            )
            run_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM scan_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return ScanRunRecord(**dict(row))

    def get_run(self, run_id: int) -> ScanRunRecord | None:
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT * FROM scan_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return ScanRunRecord(**dict(row)) if row else None

    def update_status(
        self,
        run_id: int,
        status: str,
        *,
        mark_completed: bool = False,
    ) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            if mark_completed:
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET status = ?, updated_utc = ?, completed_utc = ?
                    WHERE run_id = ?
                    """,
                    (status, now, now, run_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET status = ?, updated_utc = ?
                    WHERE run_id = ?
                    """,
                    (status, now, run_id),
                )

    def update_totals(
        self,
        run_id: int,
        *,
        total_files_found: int,
        total_bytes_found: int,
        reclaimable_bytes: int | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            if reclaimable_bytes is not None:
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET total_files_found = ?,
                        total_bytes_found = ?,
                        reclaimable_bytes = ?,
                        updated_utc = ?
                    WHERE run_id = ?
                    """,
                    (total_files_found, total_bytes_found, reclaimable_bytes, now, run_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET total_files_found = ?,
                        total_bytes_found = ?,
                        updated_utc = ?
                    WHERE run_id = ?
                    """,
                    (total_files_found, total_bytes_found, now, run_id),
                )

    def update_scan_coverage(
        self,
        run_id: int,
        *,
        volume_total_bytes: int,
        volume_used_bytes: int,
        excluded_dirs_count: int,
        excluded_files_count: int,
        unreadable_count: int,
        is_full_volume_scan: bool,
        scan_engine: str = "SCANDIR_BFS",
    ) -> None:
        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE scan_runs
                SET volume_total_bytes = ?,
                    volume_used_bytes = ?,
                    excluded_dirs_count = ?,
                    excluded_files_count = ?,
                    unreadable_count = ?,
                    is_full_volume_scan = ?,
                    scan_engine = ?,
                    updated_utc = ?
                WHERE run_id = ?
                """,
                (
                    volume_total_bytes,
                    volume_used_bytes,
                    excluded_dirs_count,
                    excluded_files_count,
                    unreadable_count,
                    1 if is_full_volume_scan else 0,
                    scan_engine,
                    now,
                    run_id,
                ),
            )

    def get_latest_resumable_run(self, root_path: str | None = None) -> ScanRunRecord | None:
        with self._db.read_cursor() as cur:
            if root_path is not None:
                row = cur.execute(
                    """
                    SELECT * FROM scan_runs
                    WHERE root_path = ? AND status IN ('PAUSED', 'SCANNING')
                    ORDER BY run_id DESC LIMIT 1
                    """,
                    (root_path,),
                ).fetchone()
            else:
                row = cur.execute(
                    """
                    SELECT * FROM scan_runs
                    WHERE status IN ('PAUSED', 'SCANNING')
                    ORDER BY run_id DESC LIMIT 1
                    """
                ).fetchone()
        return ScanRunRecord(**dict(row)) if row else None

    def list_runs(self, limit: int = 50) -> list[ScanRunRecord]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT * FROM scan_runs ORDER BY run_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [ScanRunRecord(**dict(r)) for r in rows]


class ScanQueueRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def enqueue_dirs(self, run_id: int, dir_paths: Sequence[str]) -> None:
        if not dir_paths:
            return
        with self._db.transaction() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO scan_queue (run_id, dir_path, status)
                VALUES (?, ?, 'PENDING')
                """,
                [(run_id, d) for d in dir_paths],
            )

    def fetch_pending_batch(self, run_id: int, limit: int = 64) -> list[tuple[int, str]]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT queue_id, dir_path FROM scan_queue
                WHERE run_id = ? AND status = 'PENDING'
                ORDER BY queue_id ASC
                LIMIT ?
                """,
                (run_id, limit),
            ).fetchall()
        return [(int(r["queue_id"]), str(r["dir_path"])) for r in rows]

    def commit_directory_step(
        self,
        *,
        run_id: int,
        completed_queue_ids: Sequence[int],
        error_entries: Sequence[tuple[int, str]],
        new_subdirs: Sequence[str],
        file_rows: Sequence[FileInsertRow],
        total_files_found: int | None = None,
        total_bytes_found: int | None = None,
    ) -> int:
        """Atomically persist discovered files, child dirs, and finished queue items.

        When run totals are supplied they are written in the same
        transaction, so a scan flush costs one commit instead of two
        (files/queue, then a separate totals update).

        Returns the number of newly inserted file rows (excluding already-indexed paths).
        """
        with self._db.transaction() as conn:
            inserted = 0
            if file_rows:
                before = conn.total_changes
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO files (
                        run_id, rel_path, parent_rel_dir, filename,
                        extension, category, size_bytes, fs_ctime_utc, fs_mtime_utc,
                        is_screenshot, screenshot_reason, is_sidecar
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            f.run_id,
                            f.rel_path,
                            f.parent_rel_dir,
                            f.filename,
                            f.extension,
                            f.category,
                            f.size_bytes,
                            f.fs_ctime_utc,
                            f.fs_mtime_utc,
                            f.is_screenshot,
                            f.screenshot_reason,
                            f.is_sidecar,
                        )
                        for f in file_rows
                    ],
                )
                inserted = conn.total_changes - before

            if new_subdirs:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO scan_queue (run_id, dir_path, status)
                    VALUES (?, ?, 'PENDING')
                    """,
                    [(run_id, d) for d in new_subdirs],
                )

            if completed_queue_ids:
                # One UPDATE per chunk instead of one per directory:
                # a whole-drive scan completes tens of thousands of
                # queue rows, and per-row UPDATEs dominated flush cost
                # on trees of many small folders. Chunked to stay well
                # under SQLite's bound-parameter limit.
                for chunk_start in range(0, len(completed_queue_ids), 500):
                    chunk = completed_queue_ids[chunk_start : chunk_start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    conn.execute(
                        f"UPDATE scan_queue SET status = 'DONE' WHERE queue_id IN ({placeholders})",
                        tuple(chunk),
                    )

            if error_entries:
                conn.executemany(
                    "UPDATE scan_queue SET status = 'ERROR', error_message = ? WHERE queue_id = ?",
                    [(err, qid) for qid, err in error_entries],
                )

            if total_files_found is not None and total_bytes_found is not None:
                conn.execute(
                    """
                    UPDATE scan_runs
                    SET total_files_found = ?,
                        total_bytes_found = ?,
                        updated_utc = ?
                    WHERE run_id = ?
                    """,
                    (total_files_found, total_bytes_found, utc_now_iso(), run_id),
                )
            return inserted

    def pending_count(self, run_id: int) -> int:
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT COUNT(*) AS cnt FROM scan_queue WHERE run_id = ? AND status = 'PENDING'",
                (run_id,),
            ).fetchone()
        return int(row["cnt"])


class FileRepository:
    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def bulk_insert_files(self, rows: Iterable[FileInsertRow], chunk_size: int = 2500) -> int:
        batch: list[tuple[object, ...]] = []
        total_inserted = 0
        for f in rows:
            batch.append((
                f.run_id,
                f.rel_path,
                f.parent_rel_dir,
                f.filename,
                f.extension,
                f.category,
                f.size_bytes,
                f.fs_ctime_utc,
                f.fs_mtime_utc,
            ))
            if len(batch) >= chunk_size:
                total_inserted += self._flush_batch(batch)
                batch.clear()
        if batch:
            total_inserted += self._flush_batch(batch)
        return total_inserted

    def _flush_batch(self, batch: list[tuple[object, ...]]) -> int:
        with self._db.transaction() as conn:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO files (
                    run_id, rel_path, parent_rel_dir, filename,
                    extension, category, size_bytes, fs_ctime_utc, fs_mtime_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            return conn.total_changes - before

    def get_category_stats(self, run_id: int) -> list[CategoryStat]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT category, COUNT(*) AS file_count, COALESCE(SUM(size_bytes), 0) AS total_bytes
                FROM files
                WHERE run_id = ?
                GROUP BY category
                ORDER BY total_bytes DESC
                """,
                (run_id,),
            ).fetchall()
        return [
            CategoryStat(
                category=str(r["category"]),
                file_count=int(r["file_count"]),
                total_bytes=int(r["total_bytes"]),
            )
            for r in rows
        ]

    def get_totals(self, run_id: int) -> tuple[int, int]:
        with self._db.read_cursor() as cur:
            row = cur.execute(
                """
                SELECT COUNT(*) AS file_count, COALESCE(SUM(size_bytes), 0) AS total_bytes
                FROM files
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return int(row["file_count"]), int(row["total_bytes"])

    def get_files_page(
        self,
        run_id: int,
        *,
        after_file_id: int = 0,
        limit: int = 200,
        category: str | None = None,
    ) -> list[dict[str, object]]:
        """Keyset-paginated read query for virtualized UI tables (zero OFFSET lag)."""
        with self._db.read_cursor() as cur:
            if category:
                rows = cur.execute(
                    """
                    SELECT * FROM files
                    WHERE run_id = ? AND category = ? AND file_id > ?
                    ORDER BY file_id ASC
                    LIMIT ?
                    """,
                    (run_id, category, after_file_id, limit),
                ).fetchall()
            else:
                rows = cur.execute(
                    """
                    SELECT * FROM files
                    WHERE run_id = ? AND file_id > ?
                    ORDER BY file_id ASC
                    LIMIT ?
                    """,
                    (run_id, after_file_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]
