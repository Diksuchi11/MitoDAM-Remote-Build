"""Tests for multi-folder selection and strict folder-only scan/dedupe/organize scoping."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner, normalize_scan_roots
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager


def _make_img(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 480), color)
    ImageDraw.Draw(img).rectangle([40, 40, 260, 220], fill=(240, 240, 240))
    img.save(path, format="JPEG", quality=92)


def test_multi_folder_strict_scoping_ignores_unselected_siblings(tmp_path: Path) -> None:
    """Scanning [FolderA, FolderB] must NEVER index, dedupe, or modify Unselected_BigFolder."""
    root = tmp_path / "MockDrive"
    folder_a = root / "FolderA"
    folder_b = root / "FolderB"
    unselected = root / "Unselected_BigFolder"

    _make_img(folder_a / "IMG_20250510_100000.jpg", (30, 120, 210))
    # Exact duplicate in FolderB
    folder_b.mkdir(parents=True, exist_ok=True)
    (folder_b / "IMG_20250510_100000_copy.jpg").write_bytes((folder_a / "IMG_20250510_100000.jpg").read_bytes())
    (folder_b / "trip_notes.pdf").write_bytes(b"%PDF-1.7 selected folder doc")

    # Unselected sibling folder with files that MUST stay completely ignored and untouched
    _make_img(unselected / "DO_NOT_SCAN_1.jpg", (210, 60, 40))
    (unselected / "secret_archive.zip").write_bytes(b"PK\x03\x04" + b"X" * 8192)

    settings = AppSettings(db_path=tmp_path / "multi.db", use_event_subfolders=False)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scanner = DriveScanner(db, settings)
        res = scanner.scan(folder_a, scan_roots=[folder_a, folder_b])

        assert res.status == "SCANNED"
        assert res.is_full_volume_scan is False
        assert len(res.scanned_folders) == 2
        assert "2 Selected Folders Scanned" in res.coverage_label
        # Strictly 3 files from FolderA + FolderB (0 files from Unselected_BigFolder!)
        assert res.files_indexed == 3
        expected_bytes = (
            (folder_a / "IMG_20250510_100000.jpg").stat().st_size
            + (folder_b / "IMG_20250510_100000_copy.jpg").stat().st_size
            + (folder_b / "trip_notes.pdf").stat().st_size
        )
        assert res.bytes_indexed == expected_bytes

        # Dedupe + Organize + Execute strictly within the scanned scope
        MetadataEngine(db, settings).process_run_metadata(res.run_id)
        dedup = DeduplicationEngine(db, settings).run_full_deduplication(res.run_id)
        assert dedup.exact_group_count == 1

        EventOrganizer(db, settings, gazetteer=OfflineGazetteer(tmp_path / "g.sqlite")).organize_run(res.run_id)
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(res.run_id)
        exec_res = tx.execute_plan(res.run_id)
        assert exec_res.status == "COMPLETED"
        assert exec_res.committed_count == 2  # 1 keeper photo moved + 1 duplicate quarantined

        # Verify Unselected_BigFolder is 100% untouched on disk!
        assert (unselected / "DO_NOT_SCAN_1.jpg").is_file()
        assert (unselected / "secret_archive.zip").is_file()
    finally:
        db.close_all()


def test_normalize_scan_roots_prunes_nested_duplicates(tmp_path: Path) -> None:
    parent = tmp_path / "Photos"
    child = parent / "2025"
    sibling = tmp_path / "Receipts"
    child.mkdir(parents=True)
    sibling.mkdir(parents=True)

    pruned = normalize_scan_roots([child, parent, sibling, parent])
    assert len(pruned) == 2
    assert str(parent) in pruned
    assert str(sibling) in pruned
