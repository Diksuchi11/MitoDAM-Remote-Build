"""PySide6 QThread pipeline workers enforcing Consent-First phased execution."""

from __future__ import annotations

import threading
import traceback
from typing import Sequence

from PySide6.QtCore import QThread, Signal

from mitodam.config import AppSettings, NonMediaPolicy
from mitodam.core.deduplicator import CombinedStopEvent, DeduplicationEngine
from mitodam.core.deleted_recovery import DeletedFileRecoveryEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager


class ScanWorker(QThread):
    """Step 1 — Full-Drive Inventory Scan ONLY (zero deduplication or sorting)."""

    progress = Signal(object)   # ScanProgress
    completed = Signal(object)  # ScanResult
    failed = Signal(str)

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings,
        root_path: str,
        *,
        scan_roots: Sequence[str] | None = None,
        run_id: int | None = None,
        target_root: str | None = None,
    ) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._root_path = root_path
        self._scan_roots = tuple(scan_roots) if scan_roots else None
        self._run_id = run_id
        self._target_root = target_root
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()

    def request_pause(self) -> None:
        self.pause_event.set()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            scanner = DriveScanner(self._db, self._settings)
            result = scanner.scan(
                self._root_path,
                scan_roots=self._scan_roots,
                run_id=self._run_id,
                target_root=self._target_root,
                pause_event=self.pause_event,
                cancel_event=self.cancel_event,
                progress_callback=lambda p: self.progress.emit(p),
            )
            self.completed.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class DedupeOnlyWorker(QThread):
    """Step 2 — Consent-Gated Visual-Intelligence Deduplication ONLY (100% Byte/Pixel + 97%-98% Burst/Visual).

    Emits smooth 0% -> 100% 5-stage visual progression updates for the foreground progress banner.
    Does NOT sort or reorganize folders unless the user explicitly triggers Step 4 (Lock & Organize).
    """

    statusChanged = Signal(str, int, int)
    dedupProgress = Signal(object)  # DedupProgress
    completed = Signal(object)      # DedupSummary
    cancelled = Signal()
    paused = Signal()
    failed = Signal(str)

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings,
        run_id: int,
        *,
        categories: Sequence[str] | None = None,
        similarity_threshold: float | None = None,
    ) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._run_id = run_id
        self._categories = tuple(categories) if categories else None
        self._threshold = (
            float(similarity_threshold)
            if similarity_threshold is not None
            else settings.resolved_dedupe_threshold_pct
        )
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def request_pause(self) -> None:
        """Pause at the next checkpoint; resume by starting dedupe again
        (per-file hashes/fingerprints/embeddings are cached in SQLite)."""
        self.pause_event.set()

    def run(self) -> None:
        try:
            self.statusChanged.emit("Reading EXIF & media headers on selected scope…", 2, 100)
            last_pct = 2

            def _on_meta_progress(cur: int, tot: int) -> None:
                nonlocal last_pct
                pct = max(last_pct, min(10, 2 + int(8 * cur / max(1, tot))))
                last_pct = pct
                self.statusChanged.emit(
                    f"Reading EXIF & media headers ({cur:,} / {tot:,})…",
                    pct,
                    100,
                )

            MetadataEngine(self._db, self._settings).process_run_metadata(
                self._run_id,
                categories=self._categories,
                repair_missing=False,
                fast_header_only=True,
                cancel_event=CombinedStopEvent(self.cancel_event, self.pause_event),
                progress_callback=_on_meta_progress,
            )
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            if self.pause_event.is_set():
                self.paused.emit()
                return

            def _on_dedup_progress(p) -> None:
                nonlocal last_pct
                raw_pct = int(getattr(p, "percent", 0))
                mapped_pct = 100 if raw_pct >= 100 else max(last_pct, min(99, 10 + int(round(0.90 * raw_pct))))
                last_pct = mapped_pct
                p.percent = mapped_pct
                self.dedupProgress.emit(p)
                title = getattr(p, "stage_title", "") or "Analyzing duplicates…"
                self.statusChanged.emit(title, mapped_pct, 100)

            # The vision model (DINOv3 int8, 22-304 MB) loads lazily on first
            # use inside run_full_deduplication with no progress callback
            # of its own — without this status the bar sits at ~10% and the
            # scan looks dead on a first run under emulation.
            self.statusChanged.emit(
                "Loading the vision model (first run can take a minute)…",
                last_pct,
                100,
            )
            dedup_res = DeduplicationEngine(self._db, self._settings).run_full_deduplication(
                self._run_id,
                similarity_threshold=self._threshold,
                categories=self._categories,
                cancel_event=self.cancel_event,
                pause_event=self.pause_event,
                progress_callback=_on_dedup_progress,
            )
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            if getattr(dedup_res, "paused", False):
                self.paused.emit()
                return
            self.completed.emit(dedup_res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class OrganizeDryRunWorker(QThread):
    """Step 4 — Final Count Lock -> Majority-Cluster EXIF Repair -> YYYYMMDD_HHMMSS Rename -> Year & Events Dry-Run."""

    statusChanged = Signal(str, int, int)
    completed = Signal(dict)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings,
        run_id: int,
        *,
        categories: Sequence[str] | None = None,
        non_media_policy: NonMediaPolicy | None = None,
    ) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._run_id = run_id
        self._categories = tuple(categories) if categories else None
        self._policy = non_media_policy or settings.non_media_policy
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            self.statusChanged.emit("Stage 1/3 · Majority-Cluster EXIF Repair & Handwriting Refinement…", 8, 100)
            meta_res = MetadataEngine(self._db, self._settings).process_run_metadata(
                self._run_id,
                categories=self._categories,
                cancel_event=self.cancel_event,
                progress_callback=lambda cur, tot: self.statusChanged.emit(
                    f"Stage 1/3 · Extracting EXIF & Repairing Majority-Cluster Dates ({cur:,}/{tot:,})…",
                    8 + int(37 * cur / max(1, tot)),
                    100,
                ),
            )
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return

            self.statusChanged.emit("Stage 2/3 · Sorting Chronology by Year & Events (Segregating Screenshots & Handwriting)…", 58, 100)
            org_res = EventOrganizer(self._db, self._settings).organize_run(
                self._run_id,
                categories=self._categories,
            )

            self.statusChanged.emit("Stage 3/3 · Building Android YYYYMMDD_HHMMSS Dry-Run Preview…", 76, 100)
            dry_res = TransactionManager(self._db, self._settings).build_dry_run_plan(
                self._run_id,
                non_media_policy=self._policy,
                categories=self._categories,
                progress_callback=lambda cur, tot, msg: self.statusChanged.emit(
                    f"Stage 3/3 · {msg}",
                    76 + int(24 * cur / max(1, tot)),
                    100,
                ),
            )

            self.completed.emit({
                "metadata": meta_res,
                "organizer": org_res,
                "dry_run": dry_res,
            })
        except Exception:
            self.failed.emit(traceback.format_exc())


class AnalysisPipelineWorker(QThread):
    """Combined Dedupe -> Metadata -> Organize -> Dry-Run worker (explicitly triggered only)."""

    statusChanged = Signal(str, int, int)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings,
        run_id: int,
        *,
        categories: Sequence[str] | None = None,
        similarity_threshold: float | None = None,
        non_media_policy: NonMediaPolicy | None = None,
    ) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._run_id = run_id
        self._categories = tuple(categories) if categories else None
        self._threshold = (
            float(similarity_threshold)
            if similarity_threshold is not None
            else settings.resolved_dedupe_threshold_pct
        )
        self._policy = non_media_policy or settings.non_media_policy
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            self.statusChanged.emit("Stage 1/4: Extracting EXIF & Refining Screenshots…", 0, 100)
            meta_res = MetadataEngine(self._db, self._settings).process_run_metadata(
                self._run_id,
                categories=self._categories,
                cancel_event=self.cancel_event,
                progress_callback=lambda cur, tot: self.statusChanged.emit(
                    "Extracting metadata & screenshots…", cur, max(1, tot)
                ),
            )
            if self.cancel_event.is_set():
                return

            self.statusChanged.emit("Stage 2/4: Exact Byte/Pixel & 512-D Visual Deduplication…", 0, 100)
            dedup_res = DeduplicationEngine(self._db, self._settings).run_full_deduplication(
                self._run_id,
                similarity_threshold=self._threshold,
                categories=self._categories,
                cancel_event=self.cancel_event,
                progress_callback=lambda p: self.statusChanged.emit(
                    f"Deduplicating ({p.stage})…", p.processed, max(1, p.total)
                ),
            )
            if self.cancel_event.is_set():
                return

            self.statusChanged.emit("Stage 3/4: Clustering Events & Segregating Screenshots…", 50, 100)
            org_res = EventOrganizer(self._db, self._settings).organize_run(
                self._run_id,
                categories=self._categories,
            )

            self.statusChanged.emit("Stage 4/4: Building Dry-Run Preview Tree…", 0, 100)
            dry_res = TransactionManager(self._db, self._settings).build_dry_run_plan(
                self._run_id,
                non_media_policy=self._policy,
                categories=self._categories,
                progress_callback=lambda cur, tot, msg: self.statusChanged.emit(msg, cur, max(1, tot)),
            )

            self.completed.emit({
                "dedup": dedup_res,
                "metadata": meta_res,
                "organizer": org_res,
                "dry_run": dry_res,
            })
        except Exception:
            self.failed.emit(traceback.format_exc())


class ExecutePlanWorker(QThread):
    """Module 5B: Atomic Execution of Dry-Run Plan with Write-Ahead Transaction Logging."""

    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, db: DatabaseManager, settings: AppSettings, run_id: int) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._run_id = run_id
        self.pause_event = threading.Event()
        self.cancel_event = threading.Event()

    def request_pause(self) -> None:
        self.pause_event.set()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            res = TransactionManager(self._db, self._settings).execute_plan(
                self._run_id,
                pause_event=self.pause_event,
                cancel_event=self.cancel_event,
                progress_callback=lambda cur, tot, name: self.progress.emit(cur, tot, name),
            )
            self.completed.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class SmartCollectionWorker(QThread):
    """Runs local Smart Collection indexing (QR Codes, People, Documents, Places, Things, Screenshots)."""

    progress = Signal(int, int)
    completed = Signal(int, dict)  # run_id, tag_counts
    failed = Signal(str)

    def __init__(self, db: DatabaseManager, run_id: int) -> None:
        super().__init__()
        self._db = db
        self._run_id = run_id
        import threading
        self._cancel = threading.Event()

    def request_cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        try:
            counts = GalleryClassifier(self._db).classify_run_smart_collections(
                self._run_id,
                progress_callback=lambda cur, tot: self.progress.emit(cur, tot),
                cancel_event=self._cancel,
            )
            self.completed.emit(self._run_id, counts)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RollbackWorker(QThread):
    """Module 5C: One-Click Reverse-Sequence Rollback."""

    progress = Signal(int, int, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, db: DatabaseManager, settings: AppSettings, run_id: int) -> None:
        super().__init__()
        self._db = db
        self._settings = settings
        self._run_id = run_id

    def run(self) -> None:
        try:
            res = TransactionManager(self._db, self._settings).rollback_run(
                self._run_id,
                progress_callback=lambda cur, tot, name: self.progress.emit(cur, tot, name),
            )
            self.completed.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RecoverDeletedWorker(QThread):
    """Optional Pre-Scan Read-Only Deleted File Recovery Worker (never mutates source sectors)."""

    progress = Signal(int, int, str)  # pct, total, status_message
    completed = Signal(object)        # RecoverySummary
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        source_target: str,
        output_dir: str,
        *,
        enable_raw_carving: bool = False,
        raw_scan_limit_mb: int = 128,
        raw_image_path: str | None = None,
        # RU (Build 2): time-box in minutes, None = full drive.
        time_box_minutes: float | None = 60,
    ) -> None:
        super().__init__()
        self._source_target = source_target
        self._output_dir = output_dir
        self._enable_raw_carving = enable_raw_carving
        self._raw_scan_limit_mb = raw_scan_limit_mb
        self._raw_image_path = raw_image_path
        self._time_box_minutes = time_box_minutes
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            summary = DeletedFileRecoveryEngine().recover(
                self._source_target,
                self._output_dir,
                enable_raw_carving=self._enable_raw_carving,
                raw_scan_limit_mb=self._raw_scan_limit_mb,
                raw_image_path=self._raw_image_path,
                cancel_event=self.cancel_event,
                progress_callback=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                time_box_minutes=self._time_box_minutes,
            )
            if self.cancel_event.is_set() and summary.total_recovered_files == 0:
                self.cancelled.emit()
                return
            self.completed.emit(summary)
        except Exception:
            self.failed.emit(traceback.format_exc())
