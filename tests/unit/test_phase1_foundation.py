"""Phase 1 unit tests: categorization, Win32 paths, drive discovery, and SQLite WAL."""

from __future__ import annotations

import sys
from pathlib import Path

from mitodam.config import FileCategory, categorize_extension
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import FileInsertRow, FileRepository, ScanRunRepository, VolumeRepository
from mitodam.platform.win32_drives import discover_drives, resolve_volume_for_path
from mitodam.platform.win32_paths import sanitize_windows_filename, strip_long_path, to_long_path


def test_file_categorization() -> None:
    assert categorize_extension(".JPG") == FileCategory.PHOTO
    assert categorize_extension(".cr3") == FileCategory.PHOTO
    assert categorize_extension(".MOV") == FileCategory.VIDEO
    assert categorize_extension(".pdf") == FileCategory.DOCUMENT
    assert categorize_extension(".flac") == FileCategory.AUDIO
    assert categorize_extension(".7z") == FileCategory.ARCHIVE
    assert categorize_extension(".vhdx") == FileCategory.BACKUP
    assert categorize_extension(".xyz_unknown") == FileCategory.OTHER
    assert categorize_extension("") == FileCategory.OTHER


def test_long_path_and_sanitization() -> None:
    if sys.platform == "win32":
        lp = to_long_path(r"C:\Temp\folder\file.jpg")
        assert lp.startswith("\\\\?\\")
        assert strip_long_path(lp) == r"C:\Temp\folder\file.jpg"
        # Idempotent
        assert to_long_path(lp) == lp

    assert sanitize_windows_filename('Trip: "Seattle" / 2025?*') == "Trip_Seattle_2025"
    assert sanitize_windows_filename("CON.txt").startswith("CON_file")
    assert sanitize_windows_filename("   ...   ") == "Untitled"


def test_drive_discovery_and_volume_resolution(tmp_path: Path) -> None:
    drives = discover_drives()
    assert len(drives) >= 1
    for d in drives:
        assert d.total_bytes >= d.free_bytes >= 0
        assert d.serial_number
        assert d.recommended_hash_workers >= 2

    vol = resolve_volume_for_path(tmp_path)
    assert vol.total_bytes > 0
    assert vol.serial_number


def test_sqlite_wal_and_keyset_pagination(tmp_path: Path) -> None:
    db_path = tmp_path / "test_mitodam.db"
    db = DatabaseManager(db_path)
    db.initialize()

    try:
        with db.read_cursor() as cur:
            mode = cur.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        vols = VolumeRepository(db)
        runs = ScanRunRepository(db)
        files = FileRepository(db)

        v = vols.upsert_volume(
            serial_number="1234-ABCD",
            drive_letter="D:\\",
            label="Archive",
            filesystem="NTFS",
            partition_style="GPT",
            media_type="SSD",
            total_bytes=8_000_000_000_000,
            free_bytes=2_000_000_000_000,
        )
        run = runs.create_run(volume_id=v.volume_id, root_path="D:\\")

        rows = [
            FileInsertRow(
                run_id=run.run_id,
                rel_path=f"Photos\\img_{i:04d}.jpg",
                parent_rel_dir="Photos",
                filename=f"img_{i:04d}.jpg",
                extension=".jpg",
                category=FileCategory.PHOTO.value,
                size_bytes=1000 + i,
                fs_ctime_utc="2025-07-14T10:00:00Z",
                fs_mtime_utc="2025-07-14T10:00:00Z",
            )
            for i in range(55)
        ]
        inserted = files.bulk_insert_files(rows, chunk_size=20)
        assert inserted == 55

        # Keyset pagination retrieves all 55 without duplicates
        seen: list[int] = []
        last_id = 0
        while True:
            page = files.get_files_page(run.run_id, after_file_id=last_id, limit=20)
            if not page:
                break
            seen.extend(int(r["file_id"]) for r in page)
            last_id = int(page[-1]["file_id"])
        assert len(seen) == 55
        assert len(set(seen)) == 55
    finally:
        db.close_all()
