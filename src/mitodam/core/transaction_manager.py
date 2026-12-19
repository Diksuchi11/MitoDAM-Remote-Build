"""Module 5: Dry-Run Preview Planner, Atomic File Executor & One-Click Rollback Engine."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mitodam.config import AppSettings, FileCategory, NonMediaPolicy, is_move_protected_path
from mitodam.core.metadata_engine import (
    format_standardized_filename,
    sync_os_file_timestamps,
    write_portable_xmp_sidecar,
)
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository, utc_now_iso
from mitodam.platform.win32_paths import (
    join_rel_path,
    assert_path_within_root,
    is_reparse_point,
    redact_secrets,
    sanitize_rel_path,
    strip_long_path,
    to_long_path,
)
from mitodam.workers.hash_pool import compute_full_blake3


@dataclass(slots=True)
class DryRunSummary:
    run_id: int
    total_files: int
    move_rename_count: int
    quarantine_count: int
    skip_count: int
    bytes_to_reorganize: int
    bytes_reclaimed_quarantine: int
    conflicts_count: int
    target_root: str
    recovery_root: str
    elapsed_seconds: float
    sidecars_locked_count: int = 0


@dataclass(slots=True)
class ExecutionSummary:
    run_id: int
    status: str  # COMPLETED, PAUSED, CANCELLED, FAILED
    committed_count: int
    failed_count: int
    bytes_moved: int
    bytes_quarantined: int
    elapsed_seconds: float
    xmp_sidecars_written: int = 0


@dataclass(slots=True)
class RollbackSummary:
    run_id: int
    restored_count: int
    failed_count: int
    dirs_pruned: int
    elapsed_seconds: float
    xmp_sidecars_removed: int = 0


ProgressCallback = Callable[[int, int, str], None]


def _same_volume(path_a: str, path_b: str) -> bool:
    da, _ = os.path.splitdrive(os.path.abspath(strip_long_path(path_a)))
    db, _ = os.path.splitdrive(os.path.abspath(strip_long_path(path_b)))
    return da.upper() == db.upper()


def _atomic_move(src_clean: str, dst_clean: str, expected_blake3_hex: str | None = None) -> None:
    """Move a file safely: instant MFT rename on same volume, hash-verified swap cross-volume.

    Never overwrites (Phase B, 2026-12-15): if the destination already
    exists and is not the source itself, raise FileExistsError and leave
    both files untouched. os.replace would otherwise silently destroy the
    destination — e.g. rollback overwriting a new file the user created at
    the original path after quarantine. Callers that may legitimately meet
    an existing destination disambiguate before calling (execute) or
    surface the failure for retry (rollback).
    """
    src_lp = to_long_path(src_clean)
    dst_lp = to_long_path(dst_clean)
    if os.path.normcase(os.path.abspath(strip_long_path(src_clean))) != os.path.normcase(
        os.path.abspath(strip_long_path(dst_clean))
    ) and os.path.lexists(dst_lp):
        raise FileExistsError(
            f"Destination already exists, refusing to overwrite: {dst_clean}"
        )
    dst_parent = os.path.dirname(dst_clean)
    os.makedirs(to_long_path(dst_parent), exist_ok=True)

    if _same_volume(src_clean, dst_clean):
        os.replace(src_lp, dst_lp)
        return

    # Cross-volume crash-safe copy -> verify Blake3 -> atomic swap -> unlink source
    tmp_dst = f"{dst_clean}.mitodam_tmp"
    tmp_lp = to_long_path(tmp_dst)
    src_digest = expected_blake3_hex or compute_full_blake3(src_clean).hex()
    try:
        shutil.copy2(src_lp, tmp_lp)
        dst_digest = compute_full_blake3(tmp_dst).hex()
        if dst_digest != src_digest:
            raise IOError(f"Cross-volume Blake3 verification failed for {src_clean}")
        os.replace(tmp_lp, dst_lp)
        os.unlink(src_lp)
    except BaseException:
        if os.path.exists(tmp_lp):
            try:
                os.unlink(tmp_lp)
            except OSError:
                pass
        raise


def _prune_empty_ancestors(start_dir: str, stop_roots: set[str]) -> int:
    """Remove empty directories upward without ever deleting stop_roots."""
    pruned = 0
    curr = os.path.abspath(strip_long_path(start_dir))
    stop_norm = {os.path.normcase(os.path.abspath(strip_long_path(r)).rstrip("\\/")) for r in stop_roots}

    while curr:
        curr_norm = os.path.normcase(curr.rstrip("\\/"))
        if curr_norm in stop_norm:
            break
        # Never prune drive roots like D:\
        drive, tail = os.path.splitdrive(curr)
        if not tail or tail in ("\\", "/"):
            break
        # Never prune a protected system/app folder, even if empty
        # (except MitoDAM's own empty quarantine folder after rollback).
        from mitodam.config import QUARANTINE_DIR_NAME
        is_own_quarantine = QUARANTINE_DIR_NAME.lower() in [
            seg.lower() for seg in curr.replace("\\", "/").split("/") if seg
        ]
        if not is_own_quarantine and is_move_protected_path(os.path.join(curr, "_"), None):
            break
        try:
            os.rmdir(to_long_path(curr))
            pruned += 1
        except OSError:
            break
        parent = os.path.dirname(curr)
        if parent == curr:
            break
        curr = parent
    return pruned


class TransactionManager:
    """Generates zero-mutation Dry-Run plans, executes atomic moves, and runs One-Click Rollback."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or AppSettings()
        self._runs = ScanRunRepository(db)

    def build_dry_run_plan(
        self,
        run_id: int,
        *,
        target_root: str | None = None,
        non_media_policy: NonMediaPolicy | None = None,
        categories: list[str] | tuple[str, ...] | None = None,
        rename_to_android_format: bool | None = None,
        include_milliseconds: bool | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> DryRunSummary:
        """Build complete Dry-Run plan in `plan_items` strictly within user-selected categories."""
        t0 = time.perf_counter()
        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")

        root_path = run.root_path
        resolved_target = (
            strip_long_path(os.path.abspath(target_root))
            if target_root
            else (run.target_root or root_path)
        )
        recovery_root = run.recovery_root or os.path.join(root_path, "_MitoDAM_Archive_Recovery", f"Run_{run_id}")
        policy = non_media_policy or self._settings.non_media_policy
        do_android_rename = (
            self._settings.rename_to_android_format
            if rename_to_android_format is None
            else bool(rename_to_android_format)
        )
        use_ms = (
            self._settings.android_rename_include_ms
            if include_milliseconds is None
            else bool(include_milliseconds)
        )
        allowed_cats = set(categories) if categories else None

        # Clear any previous plan for this run
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM plan_items WHERE run_id = ?", (run_id,))
            conn.execute(
                "UPDATE scan_runs SET target_root = ?, recovery_root = ? WHERE run_id = ?",
                (resolved_target, recovery_root, run_id),
            )

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT f.file_id, f.rel_path, f.filename, f.extension, f.category,
                       f.size_bytes, f.blake3_hash, f.resolved_datetime, f.subsec_ms, f.is_keeper,
                       f.is_sidecar, f.paired_master_id,
                       c.target_rel_dir
                FROM files f
                LEFT JOIN event_clusters c ON f.cluster_id = c.cluster_id
                WHERE f.run_id = ?
                ORDER BY f.is_sidecar ASC, f.file_id ASC
                """,
                (run_id,),
            ).fetchall()

        sidecars_by_master: dict[int, list[dict[str, object]]] = defaultdict(list)
        if self._settings.lock_raw_sidecars:
            for r in rows:
                if int(r["is_sidecar"] or 0) and r["paired_master_id"] is not None:
                    sidecars_by_master[int(r["paired_master_id"])].append(dict(r))

        total = len(rows)
        used_in_dir: dict[str, set[str]] = defaultdict(set)

        def _disambiguate_on_disk(dst_path: str, src_path: str) -> tuple[str, bool]:
            """Preview-exact destination (Phase B, 2026-12-15).

            If the planned destination already exists on disk (e.g. a
            previous run's recovery folder), execute_plan would move the
            file to a ``_dupNN`` sibling — so the dry-run preview must list
            that sibling, not the occupied path. Apply the same
            disambiguation here, at plan time. Execute keeps its own check
            purely as a race guard for files appearing after the preview.
            """
            if os.path.normcase(src_path) == os.path.normcase(dst_path):
                return dst_path, False
            if not os.path.lexists(to_long_path(dst_path)):
                return dst_path, False
            dst_dir = os.path.dirname(dst_path)
            stem, dot_ext = os.path.splitext(os.path.basename(dst_path))
            n = 1
            candidate = dst_path
            while os.path.lexists(to_long_path(candidate)) or (
                os.path.basename(candidate).lower() in used_in_dir[dst_dir.lower()]
            ):
                candidate = os.path.join(dst_dir, f"{stem}_dup{n:02d}{dot_ext}")
                n += 1
            return candidate, True

        plan_batch: list[tuple[object, ...]] = []
        hash_backfill: list[tuple[bytes, int]] = []

        move_cnt = 0
        quarantine_cnt = 0
        skip_cnt = 0
        sidecars_locked = 0
        bytes_reorg = 0
        bytes_reclaimed = 0
        conflicts = 0

        def _plan_locked_sidecars(
            master_id: int,
            master_filename: str,
            master_action: str,
            master_dst_path: str,
            allowed_root_for_dst: str,
        ) -> None:
            nonlocal move_cnt, quarantine_cnt, skip_cnt, sidecars_locked, bytes_reorg, bytes_reclaimed
            paired = sidecars_by_master.get(master_id, ())
            if not paired:
                return
            m_dst_dir = os.path.dirname(master_dst_path)
            m_dst_name = os.path.basename(master_dst_path)
            m_dst_stem, _ = os.path.splitext(m_dst_name)

            for sc in paired:
                sc_id = int(sc["file_id"])  # type: ignore[arg-type]
                sc_rel = str(sc["rel_path"])
                sc_src = join_rel_path(root_path, sc_rel)
                sc_fname = str(sc["filename"])
                sc_ext = str(sc["extension"]).lower()
                sc_size = int(sc["size_bytes"])  # type: ignore[arg-type]
                sidecars_locked += 1

                if master_action == "SKIP":
                    plan_batch.append((run_id, sc_id, "SKIP", sc_src, sc_src, 0, 0, 1, None))
                    skip_cnt += 1
                    continue

                # Preserve double-extension convention (`IMG_001.CR3.xmp` -> `20190514_...cr3.xmp`) vs stem (`IMG_001.xmp` -> `20190514_...xmp`)
                if sc_fname.lower().startswith(master_filename.lower() + "."):
                    cand_sc_name = f"{m_dst_name}{sc_ext}"
                else:
                    cand_sc_name = f"{m_dst_stem}{sc_ext}"

                dst_dir_key = m_dst_dir.lower()
                if cand_sc_name.lower() in used_in_dir[dst_dir_key]:
                    s_stem, s_dot_ext = os.path.splitext(cand_sc_name)
                    cand_sc_name = f"{s_stem}_{sc_id}{s_dot_ext}"
                used_in_dir[dst_dir_key].add(cand_sc_name.lower())

                sc_dst = assert_path_within_root(
                    os.path.join(m_dst_dir, cand_sc_name),
                    allowed_root_for_dst,
                    reject_reparse=False,
                )
                sc_dst, _sc_collided = _disambiguate_on_disk(sc_dst, sc_src)
                if _sc_collided:
                    used_in_dir[os.path.dirname(sc_dst).lower()].add(
                        os.path.basename(sc_dst).lower()
                    )
                if master_action == "QUARANTINE":
                    plan_batch.append((run_id, sc_id, "QUARANTINE", sc_src, sc_dst, sc_size, sc_size, 1, "Locked Sidecar"))
                    quarantine_cnt += 1
                    bytes_reclaimed += sc_size
                else:
                    if os.path.normcase(sc_src) == os.path.normcase(sc_dst):
                        plan_batch.append((run_id, sc_id, "SKIP", sc_src, sc_dst, 0, 0, 1, None))
                        skip_cnt += 1
                    else:
                        plan_batch.append((run_id, sc_id, "MOVE_RENAME", sc_src, sc_dst, sc_size, 0, 1, "Locked Sidecar"))
                        move_cnt += 1
                        bytes_reorg += sc_size

        for idx, r in enumerate(rows, start=1):
            if self._settings.lock_raw_sidecars and int(r["is_sidecar"] or 0) and r["paired_master_id"] is not None:
                continue

            file_id = int(r["file_id"])
            rel_path = str(r["rel_path"])
            src_path = join_rel_path(root_path, rel_path)
            filename = str(r["filename"])
            ext = str(r["extension"])
            category = str(r["category"])
            size_bytes = int(r["size_bytes"])
            is_keeper = int(r["is_keeper"])
            target_rel_dir = r["target_rel_dir"]

            if is_move_protected_path(src_path, root_path):
                # Move-safety (separate from scanning): system/app files are
                # scanned and classified, but Organize never moves or
                # quarantines them — that would break Windows/installed apps.
                plan_batch.append((run_id, file_id, "SKIP", src_path, src_path, 0, 0, 1,
                                   "Protected system/app location — scanned and classified, never moved"))
                skip_cnt += 1
                _plan_locked_sidecars(file_id, filename, "SKIP", src_path, root_path)
            elif allowed_cats is not None and category not in allowed_cats:
                plan_batch.append((run_id, file_id, "SKIP", src_path, src_path, 0, 0, 1, None))
                skip_cnt += 1
                _plan_locked_sidecars(file_id, filename, "SKIP", src_path, root_path)
            elif is_keeper == 0:
                # Safe Quarantine (NEVER delete) — boundary-validated against path traversal
                safe_rel = sanitize_rel_path(rel_path)
                dst_path = assert_path_within_root(
                    join_rel_path(recovery_root, safe_rel),
                    recovery_root,
                    reject_reparse=False,
                )
                dst_dir_key = os.path.dirname(dst_path).lower()
                dst_name = os.path.basename(dst_path)
                if dst_name.lower() in used_in_dir[dst_dir_key]:
                    stem, dot_ext = os.path.splitext(dst_name)
                    dst_name = f"{stem}_{file_id}{dot_ext}"
                    dst_path = assert_path_within_root(
                        os.path.join(os.path.dirname(dst_path), dst_name),
                        recovery_root,
                        reject_reparse=False,
                    )
                dst_path, dst_collided = _disambiguate_on_disk(dst_path, src_path)
                dst_name = os.path.basename(dst_path)
                used_in_dir[os.path.dirname(dst_path).lower()].add(dst_name.lower())
                q_note = (
                    "Destination already exists on disk; preview shows the "
                    "disambiguated destination execute will use."
                    if dst_collided else None
                )
                if dst_collided:
                    conflicts += 1

                plan_batch.append((run_id, file_id, "QUARANTINE", src_path, dst_path, size_bytes, size_bytes, 1, q_note))
                quarantine_cnt += 1
                bytes_reclaimed += size_bytes
                _plan_locked_sidecars(file_id, filename, "QUARANTINE", dst_path, recovery_root)
            elif category in (
                FileCategory.PHOTO.value,
                FileCategory.SCREENSHOT.value,
                FileCategory.HANDWRITING.value,
                FileCategory.VIDEO.value,
            ) and target_rel_dir:
                raw_hash = r["blake3_hash"]
                blake3_hex = bytes(raw_hash).hex() if isinstance(raw_hash, (bytes, bytearray, memoryview)) else ""

                safe_target_rel = sanitize_rel_path(str(target_rel_dir))
                dst_dir = assert_path_within_root(
                    join_rel_path(resolved_target, safe_target_rel),
                    resolved_target,
                    reject_reparse=False,
                )
                if do_android_rename:
                    dst_name = format_standardized_filename(
                        r["resolved_datetime"],
                        blake3_hex,
                        ext,
                        used_in_dir[dst_dir.lower()],
                        include_milliseconds=use_ms,
                        subsec_ms=r["subsec_ms"],
                        original_filename=filename,
                    )
                else:
                    stem, dot_ext = os.path.splitext(filename)
                    candidate_name = filename
                    n = 1
                    while candidate_name.lower() in used_in_dir[dst_dir.lower()]:
                        candidate_name = f"{stem}_{n:02d}{dot_ext}"
                        n += 1
                    used_in_dir[dst_dir.lower()].add(candidate_name.lower())
                    dst_name = candidate_name
                dst_path = assert_path_within_root(
                    os.path.join(dst_dir, dst_name),
                    resolved_target,
                    reject_reparse=False,
                )
                conflict_note: str | None = None
                if os.path.normcase(src_path) == os.path.normcase(dst_path):
                    plan_batch.append((run_id, file_id, "SKIP", src_path, dst_path, 0, 0, 1, None))
                    skip_cnt += 1
                    _plan_locked_sidecars(file_id, filename, "SKIP", dst_path, resolved_target)
                else:
                    dst_path, dst_collided = _disambiguate_on_disk(dst_path, src_path)
                    if dst_collided:
                        conflict_note = (
                            "Destination already exists on disk; preview shows the "
                            "disambiguated destination execute will use."
                        )
                        conflicts += 1
                        used_in_dir[os.path.dirname(dst_path).lower()].add(
                            os.path.basename(dst_path).lower()
                        )
                    plan_batch.append((run_id, file_id, "MOVE_RENAME", src_path, dst_path, size_bytes, 0, 1, conflict_note))
                    move_cnt += 1
                    bytes_reorg += size_bytes
                    _plan_locked_sidecars(file_id, filename, "MOVE_RENAME", dst_path, resolved_target)
            elif policy == NonMediaPolicy.SORT_BY_CATEGORY:
                year_str = str(r["resolved_datetime"])[:4] if r["resolved_datetime"] and str(r["resolved_datetime"])[:4].isdigit() else "Undated"
                cat_folder = category.title()
                dst_dir = os.path.join(resolved_target, "_Library", cat_folder, year_str)
                dst_dir_key = dst_dir.lower()
                candidate_name = filename
                stem, dot_ext = os.path.splitext(filename)
                n = 1
                while candidate_name.lower() in used_in_dir[dst_dir_key]:
                    candidate_name = f"{stem}_{n:02d}{dot_ext}"
                    n += 1
                used_in_dir[dst_dir_key].add(candidate_name.lower())
                dst_path = os.path.join(dst_dir, candidate_name)
                dst_path, _nm_collided = _disambiguate_on_disk(dst_path, src_path)
                if _nm_collided:
                    used_in_dir[dst_dir_key].add(os.path.basename(dst_path).lower())
                    conflicts += 1
                if os.path.normcase(src_path) == os.path.normcase(dst_path):
                    plan_batch.append((run_id, file_id, "SKIP", src_path, dst_path, 0, 0, 1, None))
                    skip_cnt += 1
                else:
                    plan_batch.append((run_id, file_id, "MOVE_RENAME", src_path, dst_path, size_bytes, 0, 1, None))
                    move_cnt += 1
                    bytes_reorg += size_bytes
            else:
                plan_batch.append((run_id, file_id, "SKIP", src_path, src_path, 0, 0, 1, None))
                skip_cnt += 1

            if len(plan_batch) >= 2500:
                self._flush_plan(plan_batch, hash_backfill)
                plan_batch.clear()
                hash_backfill.clear()
                if progress_callback:
                    progress_callback(idx, total, "Building Dry-Run Preview...")

        if plan_batch or hash_backfill:
            self._flush_plan(plan_batch, hash_backfill)

        self._runs.update_status(run_id, "PLANNED")
        if progress_callback:
            progress_callback(total, total, "Dry-Run Ready")

        return DryRunSummary(
            run_id=run_id,
            total_files=total,
            move_rename_count=move_cnt,
            quarantine_count=quarantine_cnt,
            skip_count=skip_cnt,
            bytes_to_reorganize=bytes_reorg,
            bytes_reclaimed_quarantine=bytes_reclaimed,
            conflicts_count=conflicts,
            target_root=resolved_target,
            recovery_root=recovery_root,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            sidecars_locked_count=sidecars_locked,
        )

    def execute_plan(
        self,
        run_id: int,
        *,
        pause_event: threading.Event | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> ExecutionSummary:
        """Execute all enabled plan_items atomically and log every move for One-Click Rollback."""
        t0 = time.perf_counter()
        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")

        self._runs.update_status(run_id, "EXECUTING")

        with self._db.read_cursor() as cur:
            items = cur.execute(
                """
                SELECT p.plan_id, p.file_id, p.action_type, p.src_path, p.dst_path,
                       p.bytes_affected, p.bytes_reclaimed, f.blake3_hash,
                       f.category, f.is_sidecar, f.paired_master_id, f.extension,
                       f.resolved_datetime, f.timestamp_source, f.gps_lat, f.gps_lon,
                       f.smart_tags, f.scene_tags, c.event_name
                FROM plan_items p
                JOIN files f ON p.file_id = f.file_id
                LEFT JOIN event_clusters c ON f.cluster_id = c.cluster_id
                WHERE p.run_id = ?
                  AND p.is_enabled = 1
                  AND p.action_type IN ('MOVE_RENAME', 'QUARANTINE')
                  AND NOT EXISTS (
                      SELECT 1 FROM transaction_log t
                      WHERE t.plan_id = p.plan_id AND t.status = 'COMMITTED'
                  )
                ORDER BY CASE p.action_type WHEN 'QUARANTINE' THEN 0 ELSE 1 END, p.plan_id ASC
                """,
                (run_id,),
            ).fetchall()
            seq_row = cur.execute(
                "SELECT COALESCE(MAX(seq_no), 0) AS max_seq FROM transaction_log WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            # Map file_id -> list of recognized People display names for XMP portability
            people_by_file: dict[int, list[str]] = defaultdict(list)
            try:
                prows = cur.execute(
                    """
                    SELECT DISTINCT fs.file_id, pp.display_name
                    FROM face_sightings fs
                    JOIN people_profiles pp ON pp.person_id = fs.person_id
                    WHERE fs.run_id = ?
                    """,
                    (run_id,),
                ).fetchall()
                for pr in prows:
                    people_by_file[int(pr["file_id"])].append(str(pr["display_name"]))
            except Exception:
                pass
        seq_no = int(seq_row["max_seq"])
        masters_with_paired_xmp = {
            int(it["paired_master_id"])
            for it in items
            if int(it["is_sidecar"] or 0)
            and it["paired_master_id"] is not None
            and str(it["extension"]).lower() == ".xmp"
        }

        total = len(items)
        committed = 0
        failed = 0
        bytes_moved = 0
        bytes_quarantined = 0
        xmp_written = 0
        final_status = "COMPLETED"
        touched_src_dirs: set[str] = set()

        for idx, item in enumerate(items, start=1):
            if cancel_event and cancel_event.is_set():
                final_status = "CANCELLED"
                break
            if pause_event and pause_event.is_set():
                final_status = "PAUSED"
                break

            plan_id = int(item["plan_id"])
            action = str(item["action_type"])
            src_path = str(item["src_path"])
            dst_path = str(item["dst_path"])
            size_bytes = int(item["bytes_affected"])
            b3_raw = item["blake3_hash"]
            b3_hex = bytes(b3_raw).hex() if isinstance(b3_raw, (bytes, bytearray, memoryview)) else None

            # Runtime collision safety if destination appeared on disk after dry-run
            if os.path.exists(to_long_path(dst_path)) and os.path.normcase(src_path) != os.path.normcase(dst_path):
                dst_dir = os.path.dirname(dst_path)
                stem, dot_ext = os.path.splitext(os.path.basename(dst_path))
                n = 1
                while os.path.exists(to_long_path(dst_path)):
                    dst_path = os.path.join(dst_dir, f"{stem}_dup{n:02d}{dot_ext}")
                    n += 1

            seq_no += 1
            now = utc_now_iso()
            with self._db.transaction() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO transaction_log (
                        run_id, plan_id, seq_no, action_type, src_path, dst_path,
                        file_size, blake3_hex, status, executed_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (run_id, plan_id, seq_no, action, src_path, dst_path, size_bytes, b3_hex, now),
                )
                tx_id = int(cur.lastrowid)

            try:
                # Move-safety, defence in depth: even a stale plan built
                # before this guard existed must never move a system/app file.
                if is_move_protected_path(src_path, run.root_path):
                    raise PermissionError(
                        "Protected system/app location — scanned and classified, never moved"
                    )
                # Strict execution-time boundary & reparse-point verification (blocks symlink/traversal attacks)
                allowed_dst_root = (
                    (run.recovery_root or run.root_path)
                    if action == "QUARANTINE"
                    else (run.target_root or run.root_path)
                )
                safe_src = assert_path_within_root(src_path, run.root_path, reject_reparse=True)
                safe_dst = assert_path_within_root(dst_path, allowed_dst_root, reject_reparse=True)
                _atomic_move(safe_src, safe_dst, expected_blake3_hex=b3_hex)
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE transaction_log SET status = 'COMMITTED' WHERE tx_id = ?",
                        (tx_id,),
                    )
                committed += 1
                touched_src_dirs.add(os.path.dirname(safe_src))
                if action == "QUARANTINE":
                    bytes_quarantined += size_bytes
                else:
                    bytes_moved += size_bytes
                    # Pillar 2: Zero-Lock-In OS Timestamp Sync + Open XMP Sidecar Portability
                    resolved_dt = item["resolved_datetime"]
                    if self._settings.sync_os_timestamps and resolved_dt:
                        sync_os_file_timestamps(safe_dst, str(resolved_dt))

                    fid = int(item["file_id"])
                    cat = str(item["category"])
                    is_sc = bool(int(item["is_sidecar"] or 0))
                    if (
                        self._settings.write_portable_xmp
                        and not is_sc
                        and cat in (
                            FileCategory.PHOTO.value,
                            FileCategory.VIDEO.value,
                            FileCategory.SCREENSHOT.value,
                            FileCategory.HANDWRITING.value,
                        )
                        and resolved_dt
                        and fid not in masters_with_paired_xmp
                    ):
                        cand_xmp = f"{os.path.splitext(safe_dst)[0]}.xmp"
                        safe_xmp = assert_path_within_root(cand_xmp, allowed_dst_root, reject_reparse=True)
                        if not os.path.exists(to_long_path(safe_xmp)):
                            tags_combined: list[str] = []
                            for col_name in ("smart_tags", "scene_tags"):
                                if item[col_name]:
                                    try:
                                        tags_combined.extend(json.loads(str(item[col_name])))
                                    except (ValueError, TypeError):
                                        pass
                            write_portable_xmp_sidecar(
                                safe_dst,
                                resolved_datetime_iso=str(resolved_dt),
                                event_name=(str(item["event_name"]) if item["event_name"] else None),
                                smart_tags=tags_combined,
                                people_names=people_by_file.get(fid, ()),
                                gps_lat=(float(item["gps_lat"]) if item["gps_lat"] is not None else None),
                                gps_lon=(float(item["gps_lon"]) if item["gps_lon"] is not None else None),
                                timestamp_source=(str(item["timestamp_source"]) if item["timestamp_source"] else None),
                                explicit_xmp_path=safe_xmp,
                            )
                            seq_no += 1
                            with self._db.transaction() as conn:
                                conn.execute(
                                    """
                                    INSERT INTO transaction_log (
                                        run_id, plan_id, seq_no, action_type, src_path, dst_path,
                                        file_size, blake3_hex, status, executed_utc
                                    ) VALUES (?, ?, ?, 'PORTABILITY_XMP', ?, ?, 0, NULL, 'COMMITTED', ?)
                                    """,
                                    (run_id, plan_id, seq_no, safe_src, safe_xmp, utc_now_iso()),
                                )
                            xmp_written += 1
            except Exception as exc:
                failed += 1
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE transaction_log SET status = 'FAILED', error_message = ? WHERE tx_id = ?",
                        (redact_secrets(str(exc)), tx_id),
                    )

            if progress_callback and (idx % 25 == 0 or idx == total):
                progress_callback(idx, total, os.path.basename(src_path))

        # Prune newly emptied old folders safely (never pruning root_path or recovery_root)
        stop_roots = {run.root_path}
        if run.target_root:
            stop_roots.add(run.target_root)
        if run.recovery_root:
            stop_roots.add(run.recovery_root)
        for src_dir in touched_src_dirs:
            _prune_empty_ancestors(src_dir, stop_roots)

        self._runs.update_status(run_id, final_status, mark_completed=(final_status == "COMPLETED"))

        return ExecutionSummary(
            run_id=run_id,
            status=final_status,
            committed_count=committed,
            failed_count=failed,
            bytes_moved=bytes_moved,
            bytes_quarantined=bytes_quarantined,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            xmp_sidecars_written=xmp_written,
        )

    def rollback_run(
        self,
        run_id: int,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> RollbackSummary:
        """One-Click Rollback: replay committed moves in reverse seq_no to restore original drive."""
        t0 = time.perf_counter()
        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")

        with self._db.read_cursor() as cur:
            entries = cur.execute(
                """
                SELECT t.tx_id, t.seq_no, t.action_type, t.src_path, t.dst_path, t.blake3_hex,
                       f.fs_mtime_utc
                FROM transaction_log t
                LEFT JOIN plan_items p ON p.plan_id = t.plan_id
                LEFT JOIN files f ON f.file_id = p.file_id
                WHERE t.run_id = ? AND t.status = 'COMMITTED'
                ORDER BY t.seq_no DESC
                """,
                (run_id,),
            ).fetchall()

        total = len(entries)
        restored = 0
        xmp_removed = 0
        failed = 0
        touched_dst_dirs: set[str] = set()

        for idx, row in enumerate(entries, start=1):
            tx_id = int(row["tx_id"])
            act_type = str(row["action_type"])
            orig_src = str(row["src_path"])
            moved_dst = str(row["dst_path"])
            b3_hex = row["blake3_hex"]

            try:
                if act_type == "PORTABILITY_XMP":
                    safe_xmp = assert_path_within_root(
                        moved_dst,
                        run.target_root or run.root_path,
                        reject_reparse=True,
                    )
                    lp_xmp = to_long_path(safe_xmp)
                    if os.path.isfile(lp_xmp):
                        os.unlink(lp_xmp)
                    with self._db.transaction() as conn:
                        conn.execute(
                            "UPDATE transaction_log SET status = 'ROLLED_BACK', rolled_back_utc = ? WHERE tx_id = ?",
                            (utc_now_iso(), tx_id),
                        )
                    xmp_removed += 1
                    touched_dst_dirs.add(os.path.dirname(safe_xmp))
                    continue

                # Rollback restores files to their original location, so the
                # move-protection guard does not block it: returning a file
                # home is the safe direction (and with the guard above, a
                # protected file should never have been moved at all).
                # Strict rollback boundary verification
                allowed_moved_root = (
                    (run.recovery_root or run.root_path)
                    if act_type == "QUARANTINE"
                    else (run.target_root or run.root_path)
                )
                safe_moved = assert_path_within_root(moved_dst, allowed_moved_root, reject_reparse=True)
                safe_orig = assert_path_within_root(orig_src, run.root_path, reject_reparse=True)
                _atomic_move(safe_moved, safe_orig, expected_blake3_hex=b3_hex)
                if row["fs_mtime_utc"] and self._settings.sync_os_timestamps:
                    sync_os_file_timestamps(safe_orig, str(row["fs_mtime_utc"]))
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE transaction_log SET status = 'ROLLED_BACK', rolled_back_utc = ? WHERE tx_id = ?",
                        (utc_now_iso(), tx_id),
                    )
                restored += 1
                touched_dst_dirs.add(os.path.dirname(safe_moved))
            except Exception as exc:
                failed += 1
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE transaction_log SET error_message = ? WHERE tx_id = ?",
                        (f"Rollback error: {redact_secrets(str(exc))}", tx_id),
                    )

            if progress_callback and (idx % 25 == 0 or idx == total):
                progress_callback(idx, total, os.path.basename(orig_src))

        # Clean up empty generated folders & empty recovery folder
        stop_roots = {run.root_path}
        if run.target_root:
            stop_roots.add(run.target_root)
        dirs_pruned = 0
        for d in touched_dst_dirs:
            dirs_pruned += _prune_empty_ancestors(d, stop_roots)
        if run.recovery_root and os.path.isdir(to_long_path(run.recovery_root)):
            dirs_pruned += _prune_empty_ancestors(run.recovery_root, stop_roots)

        if failed == 0:
            self._runs.update_status(run_id, "ROLLED_BACK")

        return RollbackSummary(
            run_id=run_id,
            restored_count=restored,
            failed_count=failed,
            dirs_pruned=dirs_pruned,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            xmp_sidecars_removed=xmp_removed,
        )

    def _flush_plan(
        self,
        plan_batch: list[tuple[object, ...]],
        hash_backfill: list[tuple[bytes, int]],
    ) -> None:
        with self._db.transaction() as conn:
            if hash_backfill:
                conn.executemany(
                    "UPDATE files SET blake3_hash = ? WHERE file_id = ?",
                    hash_backfill,
                )
            if plan_batch:
                conn.executemany(
                    """
                    INSERT INTO plan_items (
                        run_id, file_id, action_type, src_path, dst_path,
                        bytes_affected, bytes_reclaimed, is_enabled, conflict_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    plan_batch,
                )
