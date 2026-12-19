"""Phase 1 integration tests: DriveScanner exclusions, long paths, and Pause/Resume."""

from __future__ import annotations

import os
import threading
from pathlib import Path

from mitodam.config import QUARANTINE_DIR_NAME, AppSettings, FileCategory
from mitodam.core.drive_scanner import DriveScanner, ScanProgress
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import FileRepository, ScanQueueRepository
from mitodam.platform.win32_paths import to_long_path


def _populate_synthetic_drive(root: Path) -> int:
    """Create a realistic drive layout with OS folders, quarantine, deep paths, and mixed media."""
    # Protected OS & recovery directories (MUST be skipped)
    for skip_dir in ("$RECYCLE.BIN", "System Volume Information", "Windows", QUARANTINE_DIR_NAME):
        d = root / skip_dir / "nested"
        d.mkdir(parents=True, exist_ok=True)
        (d / "should_be_skipped.jpg").write_bytes(b"skip-me")
    (root / "pagefile.sys").write_bytes(b"system-swap")

    expected = 0
    # Regular multi-category folders
    specs = [
        ("Photos/Trip_2024", "IMG_001.jpg", b"\xff\xd8\xff\xe0" + b"a" * 512 + b"\xff\xd9"),
        ("Photos/Trip_2024", "RAW_002.dng", b"II*\x00" + b"b" * 1024),
        ("Videos/Drone", "CLIP_01.mp4", b"\x00\x00\x00\x18ftypmp42" + b"c" * 2048),
        ("Docs/Tax", "2024_return.pdf", b"%PDF-1.7\n" + b"d" * 256 + b"\n%%EOF"),
        ("Music", "track01.flac", b"fLaC" + b"e" * 768),
        ("Backups", "old_drive.vhdx", b"f" * 4096),
        ("Archives", "bundle.7z", b"7z\xbc\xaf\x27\x1c" + b"g" * 300),
        ("Misc", "notes.unknownext", b"h" * 64),
    ]
    for rel_dir, fname, payload in specs:
        d = root / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_bytes(payload)
        expected += 1

    # Deep >260 char Windows long path
    deep_parts = ["DeepBackup"] + ["segment_" + ("x" * 35) for _ in range(8)]
    deep_dir = os.path.join(str(root), *deep_parts)
    os.makedirs(to_long_path(deep_dir), exist_ok=True)
    deep_file = os.path.join(deep_dir, "long_path_photo.jpg")
    with open(to_long_path(deep_file), "wb") as fh:
        fh.write(b"\xff\xd8\xff\xe0longpathdata\xff\xd9")
    expected += 1

    return expected


def test_full_scan_skips_os_folders_and_handles_long_paths(tmp_path: Path) -> None:
    drive_root = tmp_path / "SyntheticDrive"
    drive_root.mkdir()
    expected_count = _populate_synthetic_drive(drive_root)

    db = DatabaseManager(tmp_path / "scanner.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "scanner.db"))
        snapshots: list[ScanProgress] = []
        res = scanner.scan(drive_root, progress_callback=snapshots.append)

        assert res.status == "SCANNED"
        assert res.files_indexed >= expected_count
        assert res.category_counts[FileCategory.PHOTO.value] == 3  # 2 regular + 1 long path
        assert res.category_counts[FileCategory.VIDEO.value] == 1
        assert res.category_counts[FileCategory.DOCUMENT.value] == 1
        assert res.category_counts[FileCategory.AUDIO.value] == 1
        assert res.category_counts[FileCategory.BACKUP.value] == 1
        assert res.category_counts[FileCategory.ARCHIVE.value] == 1
        assert res.category_counts[FileCategory.OTHER.value] >= 1
        assert len(snapshots) >= 1
        assert snapshots[-1].status == "SCANNED"

        # Confirm skipped files never entered DB
        files_repo = FileRepository(db)
        rows = files_repo.get_files_page(res.run_id, limit=500)
        rel_paths = {str(r["rel_path"]).lower() for r in rows}
        from mitodam.config import is_move_protected_path
        assert all(is_move_protected_path(p) for p in rel_paths if "should_be_skipped" in p)
        assert all(is_move_protected_path(p) for p in rel_paths if "pagefile.sys" in p)
    finally:
        db.close_all()


def test_scan_pause_and_resume_across_new_db_instance(tmp_path: Path) -> None:
    drive_root = tmp_path / "PauseDrive"
    drive_root.mkdir()

    # Create 40 folders x 10 files = 400 files
    total_expected = 0
    for d_idx in range(40):
        folder = drive_root / f"Folder_{d_idx:03d}"
        folder.mkdir()
        for f_idx in range(10):
            (folder / f"photo_{d_idx}_{f_idx}.jpg").write_bytes(b"imgdata")
            total_expected += 1

    db_path = tmp_path / "resume.db"
    settings = AppSettings(db_path=db_path, scan_batch_size=100, progress_emit_interval_ms=0)

    # First session: trigger pause as soon as some progress occurs
    db1 = DatabaseManager(db_path)
    db1.initialize()
    pause_event = threading.Event()

    def on_progress(p: ScanProgress) -> None:
        if p.files_indexed >= 50:
            pause_event.set()

    try:
        scanner1 = DriveScanner(db1, settings)
        paused_res = scanner1.scan(
            drive_root,
            pause_event=pause_event,
            progress_callback=on_progress,
        )
        assert paused_res.status == "PAUSED"
        assert 0 < paused_res.files_indexed < total_expected
        pending_before_restart = ScanQueueRepository(db1).pending_count(paused_res.run_id)
        assert pending_before_restart > 0
        run_id = paused_res.run_id
    finally:
        db1.close_all()

    # Second session (simulating full app restart): resume from checkpoint
    db2 = DatabaseManager(db_path)
    try:
        scanner2 = DriveScanner(db2, settings)
        final_res = scanner2.scan(drive_root, run_id=run_id)
        assert final_res.status == "SCANNED"
        assert final_res.files_indexed == total_expected
        assert ScanQueueRepository(db2).pending_count(run_id) == 0
    finally:
        db2.close_all()
