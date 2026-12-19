"""Phase B scan-speed optimisation tests (2026-12-15).

Every optimisation in this pass must be behaviour-identical: same
inventory rows, same recognition verdicts, same sidecar links. These
tests pin the fast paths against the straightforward implementations
they replaced (os.path.splitext, os.path.relpath, direct timestamp
formatting, per-row queue updates, linear sidecar matching).
"""

from __future__ import annotations

import itertools
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mitodam.config import EXT_TO_CATEGORY, FileCategory, categorize_extension
from mitodam.core.drive_scanner import DriveScanner, _epoch_to_utc_iso, _extension_lower
from mitodam.core.file_recognition import extension_decision, recognize_category
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import FileInsertRow, ScanQueueRepository


# --- _extension_lower == os.path.splitext(name)[1].lower() -------------

@pytest.mark.parametrize(
    "name",
    [
        "IMG_0001.JPG", "archive.tar.gz", "noext", "name.", ".xmp",
        "..jpg", "...", ".a.b", "a..png", "a.b.c.d", ".hidden",
        "file.PDF", "x.123456789", "trailing space .jpg", "üñïcode.HEIC",
        "a", ".", "..", "a.b.", ".jpg",
    ],
)
def test_extension_lower_matches_splitext(name: str) -> None:
    assert _extension_lower(name) == os.path.splitext(name)[1].lower()


def test_extension_lower_matches_splitext_generated() -> None:
    pieces = ["a", "B", ".", "..", "jpg", "", "x y", "tar"]
    for parts in itertools.product(pieces, repeat=3):
        name = "".join(parts)
        if name in ("", ".", ".."):
            continue
        assert _extension_lower(name) == os.path.splitext(name)[1].lower(), name


# --- _epoch_to_utc_iso == direct formatting ----------------------------

@pytest.mark.parametrize(
    "ts",
    [1.0, 0.5, 1765000000.123, 1765000000.999, 946684800.0, 4102444800.7],
)
def test_epoch_to_utc_iso_matches_direct_format(ts: float) -> None:
    expected = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert _epoch_to_utc_iso(ts) == expected
    # Second call hits the cache and must agree.
    assert _epoch_to_utc_iso(ts) == expected


@pytest.mark.parametrize("ts", [None, 0.0, -5.0])
def test_epoch_to_utc_iso_rejects_empty(ts: float | None) -> None:
    assert _epoch_to_utc_iso(ts) is None


# --- extension_decision / recognize_category verdicts ------------------

def test_extension_decision_agrees_with_categorize() -> None:
    for ext in list(EXT_TO_CATEGORY) + [".dll", ".exe", ".py", ".junkext", ""]:
        category, needs_header = extension_decision(ext)
        assert category is categorize_extension(ext), ext
        if needs_header:
            assert category is not FileCategory.OTHER, ext


def test_recognize_category_verdicts_unchanged(tmp_path: Path) -> None:
    real_jpg = tmp_path / "real.jpg"
    real_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
    fake_jpg = tmp_path / "fake.jpg"
    fake_jpg.write_bytes(b"MZ" + b"\x90" * 100)
    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    dll = tmp_path / "lib.dll"
    dll.write_bytes(b"MZ" + b"\x90" * 100)
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"hello")
    raw = tmp_path / "IMG.cr3"
    raw.write_bytes(b"anything at all")

    assert recognize_category(str(real_jpg), ".jpg", real_jpg.stat().st_size) is FileCategory.PHOTO
    assert recognize_category(str(fake_jpg), ".jpg", fake_jpg.stat().st_size) is FileCategory.OTHER
    assert recognize_category(str(empty_png), ".png", 0) is FileCategory.OTHER
    assert recognize_category(str(dll), ".dll", dll.stat().st_size) is FileCategory.OTHER
    assert recognize_category(str(notes), ".txt", notes.stat().st_size) is FileCategory.DOCUMENT
    # RAW has no unambiguous signature: extension alone decides.
    assert recognize_category(str(raw), ".cr3", raw.stat().st_size) is FileCategory.PHOTO
    # Unreadable plausible media keeps its extension category.
    missing = tmp_path / "gone.jpg"
    assert recognize_category(str(missing), ".jpg", 1234) is FileCategory.PHOTO


# --- _compute_rel_path == os.path.relpath ------------------------------

def test_compute_rel_path_matches_relpath(tmp_path: Path) -> None:
    scanner = DriveScanner.__new__(DriveScanner)
    root = str(tmp_path / "tree")
    cases = [
        root,
        os.path.join(root, "Windows"),
        os.path.join(root, "Windows", "System32", "drivers"),
        os.path.join(str(tmp_path), "sibling"),
        str(tmp_path),
    ]
    for path in cases:
        expected = os.path.relpath(path, root)
        if expected == ".":
            expected = ""
        assert scanner._compute_rel_path(path, root) == expected, path


# --- commit_directory_step: totals + bulk queue completion -------------

def _make_db(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(tmp_path / "db.sqlite")
    db.initialize()
    return db


def test_commit_directory_step_writes_totals_and_completes_many_dirs(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO volumes (serial_number, drive_letter, label, filesystem,"
                " partition_style, media_type, total_bytes, free_bytes, last_seen_utc)"
                " VALUES ('S1', 'D:', '', 'NTFS', 'GPT', 'SSD', 1000, 500, '2026-01-01T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO scan_runs (volume_id, root_path, status, similarity_threshold,"
                " started_utc, updated_utc) VALUES (1, '/tree', 'SCANNING', 90,"
                " '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
        queue = ScanQueueRepository(db)
        # More dirs than the 500-id IN(...) chunk size.
        dirs = [f"/tree/dir_{i:04d}" for i in range(1200)]
        queue.enqueue_dirs(1, dirs)
        pending = queue.fetch_pending_batch(1, limit=2000)
        assert len(pending) == 1200

        rows = [
            FileInsertRow(
                run_id=1, rel_path=f"f_{i}.jpg", parent_rel_dir="",
                filename=f"f_{i}.jpg", extension=".jpg", category="PHOTO",
                size_bytes=100 + i, fs_ctime_utc=None, fs_mtime_utc=None,
            )
            for i in range(10)
        ]
        inserted = queue.commit_directory_step(
            run_id=1,
            completed_queue_ids=[qid for qid, _ in pending],
            error_entries=[],
            new_subdirs=[],
            file_rows=rows,
            total_files_found=10,
            total_bytes_found=sum(r.size_bytes for r in rows),
        )
        assert inserted == 10
        assert queue.pending_count(1) == 0
        with db.read_cursor() as cur:
            run = cur.execute(
                "SELECT total_files_found, total_bytes_found FROM scan_runs WHERE run_id = 1"
            ).fetchone()
        assert run["total_files_found"] == 10
        assert run["total_bytes_found"] == sum(r.size_bytes for r in rows)
    finally:
        db.close_all()


# --- End-to-end inventory identity on a mixed tree ---------------------

def test_scan_inventory_mixed_tree(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    files: dict[str, bytes] = {
        "Windows/System32/kernel32.dll": b"MZ" + b"\x00" * 200,
        "Windows/System32/drivers/etc/hosts": b"127.0.0.1 localhost",
        "Users/Dileep/Pictures/IMG_1.jpg": b"\xff\xd8\xff\xe0" + b"\x00" * 100,
        "Users/Dileep/Pictures/fake.jpg": b"MZ" + b"\x00" * 100,
        "Users/Dileep/Pictures/empty.png": b"",
        "Users/Dileep/Pictures/Screenshots/Screenshot_1.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 50,
        "Users/Dileep/Documents/report.pdf": b"%PDF-1.7\n" + b"x" * 50,
        "Users/Dileep/Documents/notes.txt": b"hello",
        "Users/Dileep/Pictures/raw/IMG_9.cr3": b"RAW" + b"\x00" * 100,
        "Users/Dileep/Pictures/raw/IMG_9.jpg": b"\xff\xd8\xff\xe0" + b"\x00" * 100,
        "Users/Dileep/Pictures/raw/IMG_9.xmp": b"<x:xmpmeta/>",
        "Users/Dileep/Pictures/raw/IMG_9.cr3.xmp": b"<x:xmpmeta/>",
        "$Recycle.Bin/deleted.jpg": b"\xff\xd8\xff\xe0" + b"\x00" * 100,
        "_MitoDAM_Archive_Recovery/old.jpg": b"\xff\xd8\xff\xe0" + b"\x00" * 100,
    }
    for rel, data in files.items():
        p = drive / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    # Symlink to a real photo: not followed, not inventoried.
    try:
        os.symlink(drive / "Users/Dileep/Pictures/IMG_1.jpg",
                   drive / "Users/Dileep/Pictures/link.jpg")
        has_link = True
    except (OSError, NotImplementedError):
        has_link = False

    db = _make_db(tmp_path)
    try:
        result = DriveScanner(db).scan(drive)
        assert result.status == "SCANNED"
        # Everything except the two non-live trees (and the symlink).
        assert result.files_indexed == len(files) - 2
        assert result.category_counts["PHOTO"] == 3          # IMG_1, IMG_9.cr3, IMG_9.jpg
        assert result.category_counts["SCREENSHOT"] == 1
        assert result.category_counts["DOCUMENT"] == 2       # pdf + txt
        assert result.category_counts["OTHER"] == len(files) - 2 - 3 - 1 - 2
        assert result.errors_count == 0
        # Both sidecars link to the RAW master (exact-name and stem rules).
        assert result.sidecar_pairs_linked == 2
        with db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT filename, paired_master_id FROM files WHERE run_id = ?",
                (result.run_id,),
            ).fetchall()
        by_name = {r["filename"]: r["paired_master_id"] for r in rows}
        assert "deleted.jpg" not in by_name
        assert "old.jpg" not in by_name
        if has_link:
            assert "link.jpg" not in by_name
        assert by_name["IMG_9.xmp"] is not None
        assert by_name["IMG_9.cr3.xmp"] is not None
        assert by_name["IMG_9.xmp"] == by_name["IMG_9.cr3.xmp"]
    finally:
        db.close_all()
