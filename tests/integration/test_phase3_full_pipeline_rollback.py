"""Phase 3 end-to-end test: Scan -> Dedupe -> Metadata Repair -> Organize -> Dry-Run -> Commit -> Rollback."""

from __future__ import annotations

import os
import struct
from datetime import datetime, timezone
from pathlib import Path

from mitodam.config import QUARANTINE_DIR_NAME, AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.metadata_engine import MetadataEngine, parse_filename_datetime, parse_video_creation_time
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.workers.hash_pool import compute_full_blake3


def _build_minimal_mp4_with_mvhd(dt_utc: datetime) -> bytes:
    """Create a valid minimal ISO-BMFF MP4 byte sequence containing an `mvhd` creation timestamp."""
    mac_epoch = int(dt_utc.timestamp()) + 2082844800
    # mvhd v0: version(1)+flags(3)+creation(4)+modification(4)+timescale(4)+duration(4)+rest(80)
    mvhd_payload = struct.pack(">4sIIII", b"\x00\x00\x00\x00", mac_epoch, mac_epoch, 1000, 5000) + (b"\x00" * 80)
    mvhd_box = struct.pack(">I4s", 8 + len(mvhd_payload), b"mvhd") + mvhd_payload
    moov_box = struct.pack(">I4s", 8 + len(mvhd_box), b"moov") + mvhd_box
    ftyp_payload = b"isom\x00\x00\x02\x00isomiso2mp41"
    ftyp_box = struct.pack(">I4s", 8 + len(ftyp_payload), b"ftyp") + ftyp_payload
    return ftyp_box + moov_box


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    """Capture exact relative path -> Blake3 digest map for byte-for-byte rollback verification."""
    snap: dict[str, bytes] = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for fn in filenames:
            full = Path(dirpath) / fn
            rel = str(full.relative_to(root))
            snap[rel] = compute_full_blake3(full)
    return snap


def test_video_atom_and_filename_parsers(tmp_path: Path) -> None:
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(_build_minimal_mp4_with_mvhd(datetime(2024, 7, 14, 16, 42, 9, tzinfo=timezone.utc)))
    assert parse_video_creation_time(mp4) == "2024-07-14T16:42:09Z"
    assert parse_filename_datetime("IMG_20230714_182205.jpg") == "2023-07-14T18:22:05Z"
    assert parse_filename_datetime("WhatsApp Image 2022-05-01 at 14.30.12.jpeg") == "2022-05-01T14:30:12Z"


def test_full_5_module_pipeline_and_byte_exact_rollback(tmp_path: Path) -> None:
    drive = tmp_path / "MessyDrive"
    drive.mkdir()

    # Event 1: Seattle trip folder (2 dated photos + 1 exact duplicate + 1 undated sibling photo)
    trip_dir = drive / "Seattle_Waterfront"
    trip_dir.mkdir()
    photo_a_bytes = b"\xff\xd8\xff\xe0" + b"PHOTO_A_UNIQUE_BYTES_1234567890" * 50 + b"\xff\xd9"
    photo_b_bytes = b"\xff\xd8\xff\xe0" + b"PHOTO_B_UNIQUE_BYTES_0987654321" * 50 + b"\xff\xd9"
    undated_bytes = b"\xff\xd8\xff\xe0" + b"UNDATED_SIBLING_BYTES_ABCDEFGH" * 50 + b"\xff\xd9"

    (trip_dir / "IMG_20240714_101500.jpg").write_bytes(photo_a_bytes)
    (trip_dir / "IMG_20240714_113000.jpg").write_bytes(photo_b_bytes)
    (trip_dir / "random_export.jpg").write_bytes(undated_bytes)

    # Exact duplicate of photo A in a messy Downloads folder
    dl_dir = drive / "Downloads"
    dl_dir.mkdir()
    (dl_dir / "IMG_20240714_101500 (1).jpg").write_bytes(photo_a_bytes)

    # Event 2: Video clip from another month with embedded MP4 mvhd atom
    vid_dir = drive / "Kyoto_Trip"
    vid_dir.mkdir()
    (vid_dir / "MVI_0001.mp4").write_bytes(
        _build_minimal_mp4_with_mvhd(datetime(2025, 3, 22, 9, 5, 30, tzinfo=timezone.utc))
    )

    # Non-media document (left in place by default policy)
    docs_dir = drive / "TaxDocs"
    docs_dir.mkdir()
    (docs_dir / "2025_taxes.pdf").write_bytes(b"%PDF-1.7 test content")

    # Record exact ground-truth snapshot BEFORE running MitoDAM
    before_snapshot = _snapshot_tree(drive)

    db = DatabaseManager(tmp_path / "pipeline.db")
    db.initialize()
    gaz = OfflineGazetteer(tmp_path / "gazetteer.sqlite")
    settings = AppSettings(db_path=tmp_path / "pipeline.db")

    try:
        # Module 1: Scan
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.files_indexed == 6

        # Module 2: Deduplicate (Exact + Visual)
        dedup_res = DeduplicationEngine(db, settings).run_full_deduplication(scan_res.run_id)
        assert dedup_res.exact_group_count == 1
        assert dedup_res.exact_duplicate_files == 1

        # Module 3: Metadata Extraction & Timestamp Repair
        meta_res = MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)
        assert meta_res.video_atoms_extracted == 1
        assert meta_res.filename_extracted >= 2
        # Undated sibling in Seattle_Waterfront should be repaired from its siblings!
        assert meta_res.repaired_folder == 1

        # Module 4: Temporal & Event Restructuring
        org_res = EventOrganizer(db, settings, gazetteer=gaz).organize_run(scan_res.run_id)
        assert org_res.clusters_created == 2
        assert org_res.media_assigned == 4  # 3 kept photos + 1 kept video

        # Module 5A: Dry-Run Preview (ZERO bytes moved on disk!)
        tx_mgr = TransactionManager(db, settings)
        dry_res = tx_mgr.build_dry_run_plan(scan_res.run_id)
        assert dry_res.quarantine_count == 1
        assert dry_res.move_rename_count == 4
        assert dry_res.skip_count == 1
        assert _snapshot_tree(drive) == before_snapshot  # Strict zero-mutation proof!

        # Module 5B: Commit Plan
        exec_res = tx_mgr.execute_plan(scan_res.run_id)
        assert exec_res.status == "COMPLETED"
        assert exec_res.committed_count == 5
        assert exec_res.failed_count == 0

        # Assert clean hierarchy created with Android YYYYMMDD_HHMMSS naming & duplicate safely quarantined (never deleted!)
        after_paths = [p.replace("/", "\\") for p in _snapshot_tree(drive).keys()]
        assert any(p.startswith("2024\\07_July\\2024-07-14_Seattle_Waterfront\\20240714_") and p.endswith(".jpg") for p in after_paths)
        assert "2025\\03_March\\2025-03-22_Kyoto_Trip\\20250322_090530.mp4" in after_paths
        assert any(QUARANTINE_DIR_NAME in p for p in after_paths)
        assert "TaxDocs\\2025_taxes.pdf" in after_paths

        # Module 5C: One-Click Rollback -> Byte-for-Byte Identical Original State!
        rb_res = tx_mgr.rollback_run(scan_res.run_id)
        assert rb_res.restored_count == 5
        assert rb_res.failed_count == 0
        assert _snapshot_tree(drive) == before_snapshot
        assert not (drive / QUARANTINE_DIR_NAME).exists()
        assert not (drive / "2024").exists()
        assert not (drive / "2025").exists()
    finally:
        db.close_all()
