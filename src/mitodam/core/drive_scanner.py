"""Module 1: Drive Discovery & Full-Volume Scanner with Accurate Volume vs. Indexed Telemetry."""

from __future__ import annotations

import os
import stat as stat_module
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from mitodam.config import (
    QUARANTINE_DIR_NAME,
    RAW_PHOTO_EXTENSIONS,
    AppSettings,
    FileCategory,
    SIDECAR_EXTENSIONS,
)
from mitodam.core.file_recognition import extension_decision, recognize_category
from mitodam.core.handwriting_detector import fast_handwriting_check
from mitodam.core.screenshot_detector import fast_screenshot_check
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import (
    FileInsertRow,
    FileRepository,
    ScanQueueRepository,
    ScanRunRepository,
    VolumeRepository,
)
from mitodam.platform.win32_drives import (
    DriveInfo,
    discover_drives,
    enumerate_ntfs_mft_records,
    resolve_volume_for_path,
)
from mitodam.platform.win32_paths import (
    join_rel_path,
    FILE_ATTRIBUTE_REPARSE_POINT,
    is_reparse_point,
    strip_long_path,
    to_long_path,
)


@lru_cache(maxsize=16384)
def _epoch_second_to_utc_iso(second: int) -> str | None:
    try:
        return datetime.fromtimestamp(second, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return None


def _epoch_to_utc_iso(ts: float | None) -> str | None:
    if ts is None or ts <= 0:
        return None
    # Output has one-second precision and timestamps repeat heavily on
    # a real drive (every System32 file shares a build time; photo
    # bursts share seconds), so cache by whole second. For ts > 0,
    # int() truncation is the same second fromtimestamp would format.
    return _epoch_second_to_utc_iso(int(ts))


def _extension_lower(filename: str) -> str:
    """Lowercase extension of a bare filename, `os.path.splitext`-identical.

    splitext rules preserved: a leading-dot name (`.xmp`, `..jpg`) has
    no extension, `archive.tar.gz` -> `.gz`, `name.` -> `.`. This runs
    once per scanned file, where splitext's path handling is wasted
    work on a name that contains no separator.
    """
    dot = filename.rfind(".")
    if dot <= 0:
        return ""
    if not filename[:dot].strip("."):
        return ""
    return filename[dot:].lower()


@dataclass(slots=True)
class ScanProgress:
    """Live telemetry snapshot emitted to the UI dashboard."""

    run_id: int
    status: str
    current_dir: str
    files_indexed: int
    bytes_indexed: int
    dirs_completed: int
    dirs_pending: int
    files_per_sec: float
    category_counts: dict[str, int] = field(default_factory=dict)
    category_bytes: dict[str, int] = field(default_factory=dict)
    errors_count: int = 0
    volume_total_bytes: int = 0
    volume_used_bytes: int = 0
    volume_free_bytes: int = 0
    excluded_dirs_skipped: int = 0
    excluded_files_skipped: int = 0
    is_full_volume_scan: bool = True
    scanned_folders: tuple[str, ...] = ()
    scan_engine: str = "SCANDIR_BFS"
    scan_engine_reason: str = ""
    sidecar_pairs_linked: int = 0


@dataclass(slots=True)
class ScanResult:
    """Complete scan summary with transparent Volume Used vs. Indexed Files reconciliation."""

    run_id: int
    volume_id: int
    root_path: str
    status: str  # SCANNED, PAUSED, CANCELLED
    files_indexed: int
    bytes_indexed: int
    errors_count: int
    elapsed_seconds: float
    category_counts: dict[str, int]
    category_bytes: dict[str, int]
    volume_total_bytes: int = 0
    volume_used_bytes: int = 0
    volume_free_bytes: int = 0
    excluded_dirs_skipped: int = 0
    excluded_files_skipped: int = 0
    is_full_volume_scan: bool = True
    scanned_folders: tuple[str, ...] = ()
    scan_engine: str = "SCANDIR_BFS"
    scan_engine_reason: str = ""
    sidecar_pairs_linked: int = 0

    @property
    def unindexed_gap_bytes(self) -> int:
        """Difference between OS-reported Volume Used Space and sum of indexed file sizes."""
        return max(0, self.volume_used_bytes - self.bytes_indexed)

    @property
    def coverage_label(self) -> str:
        if self.status == "PAUSED":
            return "Partial Scan (Paused — Resume to Finish)"
        if self.status == "CANCELLED":
            return "Partial Scan (Stopped Early)"
        if not self.is_full_volume_scan:
            n = len(self.scanned_folders)
            if n > 1:
                return f"{n} Selected Folders Scanned (Scoped)"
            return "Folder Subtree Scanned (Scoped)"
        return "Full-Volume Scan Complete"


def normalize_scan_roots(paths: Sequence[str | Path]) -> list[str]:
    """Normalize, validate, deduplicate, and prune redundant nested folders."""
    cleaned: list[str] = []
    seen_norm: set[str] = set()
    for p in paths:
        raw = strip_long_path(os.path.abspath(os.fspath(p)))
        if len(raw) == 2 and raw[1] == ":":
            raw += "\\"
        if not os.path.isdir(to_long_path(raw)):
            raise FileNotFoundError(f"Scan root does not exist or is not a directory: {raw}")
        nc = os.path.normcase(raw.rstrip("\\/"))
        if nc not in seen_norm:
            seen_norm.add(nc)
            cleaned.append(raw)

    if not cleaned:
        raise ValueError("At least one valid drive or folder path must be provided.")

    # Drop folders that are already descendants of another selected folder so no file is indexed twice
    cleaned.sort(key=lambda s: len(s))
    pruned: list[str] = []
    for cand in cleaned:
        cand_nc = os.path.normcase(cand.rstrip("\\/"))
        is_nested = False
        for parent in pruned:
            p_nc = os.path.normcase(parent.rstrip("\\/"))
            if cand_nc == p_nc or cand_nc.startswith(p_nc + os.sep):
                is_nested = True
                break
        if not is_nested:
            pruned.append(cand)
    return pruned


ProgressCallback = Callable[[ScanProgress], None]


class DriveScanner:
    """Full-volume scanner backed by SQLite WAL with pause/resume BFS checkpointing."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or AppSettings()
        self._volumes = VolumeRepository(db)
        self._runs = ScanRunRepository(db)
        self._queue = ScanQueueRepository(db)
        self._files = FileRepository(db)

        # Scan-everything policy (2026-12-12): no folder/file exclusion sets.
        # System and code folders are inventoried and classified; correct
        # counts there come from the classifier, not from skipping them.
        # (settings.extra_excluded_dirs is deprecated and ignored.)

    @staticmethod
    def discover_drives(include_optical: bool = False) -> list[DriveInfo]:
        """Return all connected Windows drives with NTFS/exFAT/FAT32 and MBR/GPT metadata."""
        return discover_drives(include_optical=include_optical)

    # Trees that are not live inventory: MitoDAM's own quarantine archive
    # (duplicates already processed; re-scanning would resurrect them) and
    # the Recycle Bin (deleted files are Step-0 recovery input, not live
    # media). This is not system-file exclusion: Windows, Program Files,
    # AppData, site-packages, node_modules, .venv etc. are all scanned.
    # Reparse points (junctions/symlinks) are likewise not followed, to
    # avoid traversal loops; their targets are scanned via real paths.
    _NOT_LIVE_INVENTORY_DIRS = frozenset({QUARANTINE_DIR_NAME.lower(), "$recycle.bin"})

    @classmethod
    def _is_not_live_inventory_dir(cls, name_lower: str) -> bool:
        return name_lower in cls._NOT_LIVE_INVENTORY_DIRS

    def _compute_rel_path(self, full_clean_path: str, root_clean: str) -> str:
        # Fast path: queued dirs are built by descending from the scan
        # root, so the relative path is a plain prefix slice. Only an
        # exact prefix match on a separator boundary takes it, which
        # makes the result identical to os.path.relpath; anything else
        # (case differences on Windows, resume roots, siblings) falls
        # back to relpath.
        if full_clean_path == root_clean:
            return ""
        root = root_clean.rstrip("\\/")
        if root and full_clean_path.startswith(root):
            rest = full_clean_path[len(root):]
            if rest[:1] in ("\\", "/"):
                return rest[1:]
        rel = os.path.relpath(full_clean_path, root_clean)
        if rel == ".":
            return ""
        return rel

    def link_raw_and_sidecar_pairs(self, run_id: int) -> int:
        """Link `.xmp` / `.aae` / `.dop` / `.pp3` sidecars to their sibling RAW/Photo/Video master."""
        with self._db.read_cursor() as cur:
            sidecars = cur.execute(
                """
                SELECT file_id, parent_rel_dir, filename, extension
                FROM files
                WHERE run_id = ? AND is_sidecar = 1
                ORDER BY file_id ASC
                """,
                (run_id,),
            ).fetchall()
            if not sidecars:
                return 0
            sidecar_dirs = sorted({str(r["parent_rel_dir"]) for r in sidecars})
            masters_by_dir: dict[str, list[dict[str, object]]] = {}
            for chunk_start in range(0, len(sidecar_dirs), 200):
                dir_chunk = sidecar_dirs[chunk_start : chunk_start + 200]
                placeholders = ",".join("?" for _ in dir_chunk)
                mrows = cur.execute(
                    f"""
                    SELECT file_id, parent_rel_dir, filename, extension, category
                    FROM files
                    WHERE run_id = ?
                      AND is_sidecar = 0
                      AND category IN ('PHOTO', 'VIDEO', 'SCREENSHOT', 'HANDWRITING')
                      AND parent_rel_dir IN ({placeholders})
                    """,
                    (run_id, *dir_chunk),
                ).fetchall()
                for mr in mrows:
                    masters_by_dir.setdefault(str(mr["parent_rel_dir"]), []).append(dict(mr))

        def _master_priority(m: dict[str, object]) -> tuple[int, int]:
            ext = str(m["extension"]).lower()
            if ext in RAW_PHOTO_EXTENSIONS:
                return (3, -int(m["file_id"]))  # type: ignore[arg-type]
            if str(m["category"]) == FileCategory.PHOTO.value:
                return (2, -int(m["file_id"]))  # type: ignore[arg-type]
            return (1, -int(m["file_id"]))      # type: ignore[arg-type]

        # Index masters per directory by full filename and by stem, so
        # linking is O(sidecars + masters) instead of scanning every
        # master in the folder for every sidecar (quadratic in a big
        # RAW folder). The best master per key is chosen with the same
        # priority rule as before; priority ends in -file_id, so the
        # winner is unique and independent of row order.
        best_by_dir: dict[str, tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]] = {}
        for pdir, cands in masters_by_dir.items():
            by_filename: dict[str, dict[str, object]] = {}
            by_stem: dict[str, dict[str, object]] = {}
            for m in cands:
                fname_lower = str(m["filename"]).lower()
                for index, key in (
                    (by_filename, fname_lower),
                    (by_stem, os.path.splitext(fname_lower)[0]),
                ):
                    current = index.get(key)
                    if current is None or _master_priority(m) > _master_priority(current):
                        index[key] = m
            best_by_dir[pdir] = (by_filename, by_stem)

        links: list[tuple[int, int]] = []
        for sc in sidecars:
            sc_id = int(sc["file_id"])
            pdir = str(sc["parent_rel_dir"])
            sc_name = str(sc["filename"])
            sc_stem_no_ext = os.path.splitext(sc_name)[0].lower()
            indexes = best_by_dir.get(pdir)
            if indexes is None:
                continue
            by_filename, by_stem = indexes

            # Match exact filename stem (`IMG_0001.CR3.xmp` -> `IMG_0001.CR3`) or shared base stem (`IMG_0001.xmp` -> `IMG_0001.CR3`)
            best = by_filename.get(sc_stem_no_ext) or by_stem.get(sc_stem_no_ext)
            if best is not None:
                links.append((int(best["file_id"]), sc_id))  # type: ignore[arg-type]

        if links:
            with self._db.transaction() as conn:
                conn.executemany(
                    "UPDATE files SET paired_master_id = ? WHERE file_id = ?",
                    links,
                )
        return len(links)

    def _try_mft_fast_scan(
        self,
        *,
        run_id: int,
        drive_letter: str,
        root_clean: str,
        batch_limit: int,
        cancel_event: threading.Event | None,
        pause_event: threading.Event | None,
    ) -> tuple[bool, int, int, int]:
        """Attempt NTFS MFT/USN fast-path scan; returns `(used_mft, excl_dirs, excl_files, errs)`."""
        mft_records = enumerate_ntfs_mft_records(
            drive_letter,
            cancel_check=lambda: bool(
                (cancel_event and cancel_event.is_set()) or (pause_event and pause_event.is_set())
            ),
        )
        if not mft_records:
            return False, 0, 0, 0

        excl_dirs = 0
        excl_files = 0
        errs = 0
        batch: list[FileInsertRow] = []

        for rel_path, is_dir, is_rep in mft_records:
            if (cancel_event and cancel_event.is_set()) or (pause_event and pause_event.is_set()):
                return False, 0, 0, 0
            if is_rep:
                excl_dirs += 1
                continue
            # Scan everything; only non-live trees (quarantine archive,
            # Recycle Bin) are not re-inventoried. A path segment equals
            # a non-live dir name iff "\name\" appears in "\path\" —
            # checked with C-level substring search on one lowered copy
            # instead of splitting and lowering every segment per file.
            padded_lower = f"\\{rel_path.lower()}\\"
            if any(f"\\{d}\\" in padded_lower for d in self._NOT_LIVE_INVENTORY_DIRS):
                if is_dir:
                    excl_dirs += 1
                continue
            if is_dir:
                continue

            dir_rel, _sep, name = rel_path.rpartition("\\")

            full_p = join_rel_path(root_clean, rel_path)
            try:
                st = os.stat(to_long_path(full_p), follow_symlinks=False)
            except OSError:
                errs += 1
                continue

            ext_lower = _extension_lower(name)
            # Cheap recognition: extension, then 16-byte magic header for
            # plausible media only. System/code files cost no I/O.
            cat_enum = recognize_category(full_p, ext_lower, int(st.st_size))
            is_ss = 0
            ss_reason: str | None = None
            if cat_enum == FileCategory.PHOTO:
                ss_flag, ss_reason = fast_screenshot_check(name, dir_rel, ext_lower)
                if ss_flag:
                    cat_enum = FileCategory.SCREENSHOT
                    is_ss = 1
                else:
                    hw_flag, hw_reason = fast_handwriting_check(name, dir_rel, ext_lower)
                    if hw_flag:
                        cat_enum = FileCategory.HANDWRITING
                        ss_reason = hw_reason

            batch.append(
                FileInsertRow(
                    run_id=run_id,
                    rel_path=rel_path,
                    parent_rel_dir=dir_rel,
                    filename=name,
                    extension=ext_lower,
                    category=cat_enum.value,
                    size_bytes=int(st.st_size),
                    fs_ctime_utc=_epoch_to_utc_iso(st.st_ctime),
                    fs_mtime_utc=_epoch_to_utc_iso(st.st_mtime),
                    is_screenshot=is_ss,
                    screenshot_reason=ss_reason,
                    is_sidecar=1 if ext_lower in SIDECAR_EXTENSIONS else 0,
                )
            )
            if len(batch) >= batch_limit:
                self._queue.commit_directory_step(
                    run_id=run_id,
                    completed_queue_ids=[],
                    error_entries=[],
                    new_subdirs=[],
                    file_rows=batch,
                )
                batch.clear()

        if batch:
            self._queue.commit_directory_step(
                run_id=run_id,
                completed_queue_ids=[],
                error_entries=[],
                new_subdirs=[],
                file_rows=batch,
            )
        return True, excl_dirs, excl_files, errs

    def scan(
        self,
        root_path: str | Path,
        *,
        scan_roots: Sequence[str | Path] | None = None,
        run_id: int | None = None,
        target_root: str | Path | None = None,
        skip_os_folders: bool = True,  # Deprecated/no-op: scans cover everything (2026-12-12)
        pause_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> ScanResult:
        """Scan a full drive root (e.g. D:\\), one specific folder, or multiple selected folders on a volume."""
        t0 = time.perf_counter()
        raw_roots = list(scan_roots) if scan_roots else [root_path]
        selected_dirs = normalize_scan_roots(raw_roots)

        if len(selected_dirs) == 1:
            root_clean = selected_dirs[0]
        else:
            try:
                root_clean = os.path.commonpath(selected_dirs)
            except ValueError as exc:
                raise ValueError(
                    "Multi-folder scans must select folders on the same drive volume "
                    "(e.g., all on D:\\ or all on C:\\) so atomic moves and recovery stay on-volume."
                ) from exc
            if len(root_clean) == 2 and root_clean[1] == ":":
                root_clean += "\\"

        drive_info = resolve_volume_for_path(root_clean)
        is_full_vol = (
            len(selected_dirs) == 1
            and os.path.normcase(root_clean.rstrip("\\/"))
            == os.path.normcase(drive_info.drive_letter.rstrip("\\/"))
        )
        scanned_folders_tuple = tuple(selected_dirs)

        vol_rec = self._volumes.upsert_volume(
            serial_number=drive_info.serial_number,
            drive_letter=drive_info.drive_letter,
            label=drive_info.label,
            filesystem=drive_info.filesystem,
            partition_style=drive_info.partition_style,
            media_type=drive_info.media_type,
            total_bytes=drive_info.total_bytes,
            free_bytes=drive_info.free_bytes,
        )

        # Initialize or resume scan run
        active_scan_engine = "SCANDIR_BFS"
        active_engine_reason = drive_info.mft_status_reason or (
            f"{drive_info.filesystem} volume (os.scandir BFS)" if is_full_vol else "Scoped folder selection (os.scandir BFS)"
        )
        mft_completed = False

        if run_id is not None:
            run_rec = self._runs.get_run(run_id)
            if run_rec is None:
                raise ValueError(f"Scan run_id={run_id} not found.")
            root_clean = run_rec.root_path
            is_full_vol = bool(run_rec.is_full_volume_scan)
            excluded_dirs_skipped = int(run_rec.excluded_dirs_count)
            excluded_files_skipped = int(run_rec.excluded_files_count)
            errors_count = int(run_rec.unreadable_count)
            self._runs.update_status(run_id, "SCANNING")
        else:
            run_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            drive_root_prefix = drive_info.drive_letter if is_full_vol else root_clean
            recovery_root = os.path.join(drive_root_prefix, QUARANTINE_DIR_NAME, f"Run_{run_tag}")
            resolved_target = (
                strip_long_path(os.path.abspath(os.fspath(target_root)))
                if target_root
                else root_clean
            )
            run_rec = self._runs.create_run(
                volume_id=vol_rec.volume_id,
                root_path=root_clean,
                target_root=resolved_target,
                recovery_root=recovery_root,
                similarity_threshold=self._settings.similarity_threshold,
            )
            run_id = run_rec.run_id
            excluded_dirs_skipped = 0
            excluded_files_skipped = 0
            errors_count = 0

            # Pillar 1: Attempt NTFS MFT/USN Fast-Path on full-volume NTFS scans if privileges allow;
            # seamlessly fall back to os.scandir BFS on exFAT (e.g. D:\) or non-admin runs.
            if (
                is_full_vol
                and self._settings.enable_ntfs_mft_fastpath
                and drive_info.mft_fastpath_capable
            ):
                ok_mft, m_edirs, m_efiles, m_errs = self._try_mft_fast_scan(
                    run_id=run_id,
                    drive_letter=drive_info.drive_letter,
                    root_clean=root_clean,
                    batch_limit=max(100, self._settings.scan_batch_size),
                    cancel_event=cancel_event,
                    pause_event=pause_event,
                )
                if ok_mft:
                    mft_completed = True
                    active_scan_engine = "NTFS_MFT_FASTPATH"
                    active_engine_reason = "NTFS MFT/USN Fast-Path"
                    excluded_dirs_skipped = m_edirs
                    excluded_files_skipped = m_efiles
                    errors_count = m_errs

            if not mft_completed:
                # Strictly enqueue ONLY the selected drive or selected folder(s) — never unselected siblings!
                self._queue.enqueue_dirs(run_id, selected_dirs)

        # Hydrate live counters from DB (supports accurate resume telemetry)
        cat_counts: dict[str, int] = {c.value: 0 for c in FileCategory}
        cat_bytes: dict[str, int] = {c.value: 0 for c in FileCategory}
        for st in self._files.get_category_stats(run_id):
            cat_counts[st.category] = st.file_count
            cat_bytes[st.category] = st.total_bytes

        total_files = sum(cat_counts.values())
        total_bytes = sum(cat_bytes.values())
        session_files = 0
        dirs_completed = 0

        batch_limit = max(100, self._settings.scan_batch_size)
        emit_interval_s = max(0.0, self._settings.progress_emit_interval_ms / 1000.0)
        last_emit = t0
        current_dir = root_clean

        buffered_files: list[FileInsertRow] = []
        buffered_subdirs: list[str] = []
        completed_qids: list[int] = []
        error_qids: list[tuple[int, str]] = []

        def flush_buffers() -> None:
            if not (buffered_files or buffered_subdirs or completed_qids or error_qids):
                return
            # Totals ride in the same transaction as the file/queue
            # writes: one commit per flush, not two.
            self._queue.commit_directory_step(
                run_id=run_id,
                completed_queue_ids=completed_qids,
                error_entries=error_qids,
                new_subdirs=buffered_subdirs,
                file_rows=buffered_files,
                total_files_found=total_files,
                total_bytes_found=total_bytes,
            )
            buffered_files.clear()
            buffered_subdirs.clear()
            completed_qids.clear()
            error_qids.clear()

        def maybe_emit(force: bool = False, status_override: str = "SCANNING") -> None:
            nonlocal last_emit
            if progress_callback is None:
                return
            now = time.perf_counter()
            if not force and (now - last_emit) < emit_interval_s:
                return
            last_emit = now
            elapsed = max(0.001, now - t0)
            progress_callback(
                ScanProgress(
                    run_id=run_id,
                    status=status_override,
                    current_dir=current_dir,
                    files_indexed=total_files,
                    bytes_indexed=total_bytes,
                    dirs_completed=dirs_completed,
                    dirs_pending=self._queue.pending_count(run_id),
                    files_per_sec=round(session_files / elapsed, 1),
                    category_counts=dict(cat_counts),
                    category_bytes=dict(cat_bytes),
                    errors_count=errors_count,
                    volume_total_bytes=drive_info.total_bytes,
                    volume_used_bytes=drive_info.used_bytes,
                    volume_free_bytes=drive_info.free_bytes,
                    excluded_dirs_skipped=excluded_dirs_skipped,
                    excluded_files_skipped=excluded_files_skipped,
                    is_full_volume_scan=is_full_vol,
                    scanned_folders=scanned_folders_tuple,
                )
            )

        final_status = "SCANNED"
        maybe_emit(force=True, status_override="SCANNING")

        while True:
            if cancel_event is not None and cancel_event.is_set():
                flush_buffers()
                final_status = "CANCELLED"
                break
            if pause_event is not None and pause_event.is_set():
                flush_buffers()
                final_status = "PAUSED"
                break

            pending_batch = self._queue.fetch_pending_batch(run_id, limit=64)
            if not pending_batch:
                flush_buffers()
                final_status = "SCANNED"
                break

            interrupted = False
            for qid, dir_path in pending_batch:
                if cancel_event is not None and cancel_event.is_set():
                    final_status = "CANCELLED"
                    interrupted = True
                    break
                if pause_event is not None and pause_event.is_set():
                    final_status = "PAUSED"
                    interrupted = True
                    break

                current_dir = dir_path
                dir_rel = self._compute_rel_path(dir_path, root_clean)

                try:
                    with os.scandir(to_long_path(dir_path)) as it:
                        for entry in it:
                            name = entry.name
                            # One stat per entry drives the reparse, dir
                            # and file decisions (previously the reparse
                            # check, is_dir and the file branch each
                            # stat'ed again). Reparse points (junctions/
                            # symlinks) are not followed, to avoid
                            # traversal loops; targets are scanned via
                            # real paths.
                            try:
                                if entry.is_symlink():
                                    excluded_dirs_skipped += 1
                                    continue
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                if is_reparse_point(entry.path):
                                    excluded_dirs_skipped += 1
                                    continue
                                # Stat failed but the entry may still be
                                # recognisable as a directory from the
                                # directory listing itself; enqueue it
                                # and let its own scandir report the
                                # error, exactly as before.
                                try:
                                    stat_failed_is_dir = entry.is_dir(follow_symlinks=False)
                                except OSError:
                                    stat_failed_is_dir = False
                                if stat_failed_is_dir:
                                    if self._is_not_live_inventory_dir(name.lower()):
                                        excluded_dirs_skipped += 1
                                    else:
                                        buffered_subdirs.append(strip_long_path(entry.path))
                                else:
                                    errors_count += 1
                                continue

                            if getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
                                excluded_dirs_skipped += 1
                                continue

                            if stat_module.S_ISDIR(st.st_mode):
                                if self._is_not_live_inventory_dir(name.lower()):
                                    excluded_dirs_skipped += 1
                                    continue
                                buffered_subdirs.append(strip_long_path(entry.path))
                            else:
                                size_bytes = int(st.st_size)
                                ext_lower = _extension_lower(name)
                                # Cheap recognition: extension, then 16-byte
                                # magic header for plausible media only.
                                # The entry path is only built when a
                                # header check will actually open the file.
                                if size_bytes == 0:
                                    cat_enum = FileCategory.OTHER
                                else:
                                    cat_enum, needs_header = extension_decision(ext_lower)
                                    if needs_header:
                                        cat_enum = recognize_category(
                                            strip_long_path(entry.path), ext_lower, size_bytes
                                        )

                                # Dedicated Screenshot & Handwriting Segregation (fast filename/folder pass)
                                is_ss = 0
                                ss_reason: str | None = None
                                if cat_enum == FileCategory.PHOTO:
                                    ss_flag, ss_reason = fast_screenshot_check(name, dir_rel, ext_lower)
                                    if ss_flag:
                                        cat_enum = FileCategory.SCREENSHOT
                                        is_ss = 1
                                    else:
                                        hw_flag, hw_reason = fast_handwriting_check(name, dir_rel, ext_lower)
                                        if hw_flag:
                                            cat_enum = FileCategory.HANDWRITING
                                            ss_reason = hw_reason

                                cat = cat_enum.value
                                rel_path = f"{dir_rel}\\{name}" if dir_rel else name

                                buffered_files.append(
                                    FileInsertRow(
                                        run_id=run_id,
                                        rel_path=rel_path,
                                        parent_rel_dir=dir_rel,
                                        filename=name,
                                        extension=ext_lower,
                                        category=cat,
                                        size_bytes=size_bytes,
                                        fs_ctime_utc=_epoch_to_utc_iso(st.st_ctime),
                                        fs_mtime_utc=_epoch_to_utc_iso(st.st_mtime),
                                        is_screenshot=is_ss,
                                        screenshot_reason=ss_reason,
                                        is_sidecar=1 if ext_lower in SIDECAR_EXTENSIONS else 0,
                                    )
                                )
                                total_files += 1
                                total_bytes += size_bytes
                                session_files += 1
                                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                                cat_bytes[cat] = cat_bytes.get(cat, 0) + size_bytes

                                if len(buffered_files) >= batch_limit:
                                    self._queue.commit_directory_step(
                                        run_id=run_id,
                                        completed_queue_ids=[],
                                        error_entries=[],
                                        new_subdirs=buffered_subdirs,
                                        file_rows=buffered_files,
                                        total_files_found=total_files,
                                        total_bytes_found=total_bytes,
                                    )
                                    buffered_files.clear()
                                    buffered_subdirs.clear()
                                    maybe_emit()
                                    if cancel_event is not None and cancel_event.is_set():
                                        final_status = "CANCELLED"
                                        interrupted = True
                                        break
                                    if pause_event is not None and pause_event.is_set():
                                        final_status = "PAUSED"
                                        interrupted = True
                                        break

                    if interrupted:
                        break
                    completed_qids.append(qid)
                    dirs_completed += 1
                except PermissionError as exc:
                    errors_count += 1
                    error_qids.append((qid, f"PermissionError: {exc}"))
                except OSError as exc:
                    errors_count += 1
                    error_qids.append((qid, f"OSError: {exc}"))

                if len(buffered_files) >= batch_limit or len(completed_qids) >= 32:
                    flush_buffers()
                    maybe_emit()

            flush_buffers()
            maybe_emit()
            if interrupted:
                break

        # Pillar 1: Lock RAW/Photo/Video + Sidecar (.xmp, .aae, .dop, .pp3) pairs together
        linked_pairs = (
            self.link_raw_and_sidecar_pairs(run_id)
            if (final_status == "SCANNED" and self._settings.lock_raw_sidecars)
            else 0
        )

        # Re-sync exact DB totals & volume coverage telemetry
        exact_files, exact_bytes = self._files.get_totals(run_id)
        exact_counts: dict[str, int] = {c.value: 0 for c in FileCategory}
        exact_cat_bytes: dict[str, int] = {c.value: 0 for c in FileCategory}
        for st in self._files.get_category_stats(run_id):
            exact_counts[st.category] = st.file_count
            exact_cat_bytes[st.category] = st.total_bytes

        self._runs.update_totals(
            run_id,
            total_files_found=exact_files,
            total_bytes_found=exact_bytes,
        )
        self._runs.update_scan_coverage(
            run_id,
            volume_total_bytes=drive_info.total_bytes,
            volume_used_bytes=drive_info.used_bytes,
            excluded_dirs_count=excluded_dirs_skipped,
            excluded_files_count=excluded_files_skipped,
            unreadable_count=errors_count,
            is_full_volume_scan=is_full_vol,
            scan_engine=active_scan_engine,
        )
        self._runs.update_status(
            run_id,
            final_status,
            mark_completed=(final_status == "SCANNED"),
        )
        total_files = exact_files
        total_bytes = exact_bytes
        cat_counts = exact_counts
        cat_bytes = exact_cat_bytes
        maybe_emit(force=True, status_override=final_status)

        return ScanResult(
            run_id=run_id,
            volume_id=vol_rec.volume_id,
            root_path=root_clean,
            status=final_status,
            files_indexed=exact_files,
            bytes_indexed=exact_bytes,
            errors_count=errors_count,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            category_counts=exact_counts,
            category_bytes=exact_cat_bytes,
            volume_total_bytes=drive_info.total_bytes,
            volume_used_bytes=drive_info.used_bytes,
            volume_free_bytes=drive_info.free_bytes,
            excluded_dirs_skipped=excluded_dirs_skipped,
            excluded_files_skipped=excluded_files_skipped,
            is_full_volume_scan=is_full_vol,
            scanned_folders=scanned_folders_tuple,
            scan_engine=active_scan_engine,
            scan_engine_reason=active_engine_reason,
            sidecar_pairs_linked=linked_pairs,
        )
