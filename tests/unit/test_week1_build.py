"""Week 1 build package tests (BUILD_2026-12-10) — sandbox only.

Covers, with synthetic files under ``tmp_path`` only:
  F5  per-stage timing / counts / cache-skips in ``DedupSummary``.
  F1  Stage A2 pixel-blake3 gated on dimension collision — a pixel twin
      must share dimensions, so skipping unique-dimension files cannot
      lose a true positive.
  R1/R2  per-file recovery quality rating + ``validate_recovered_file``.

No PySide6, no cv2, no real drive, no network.
"""

from __future__ import annotations

import struct
from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.deleted_recovery import (
    DeletedFileRecoveryEngine,
    derive_recovery_quality,
    validate_recovered_file,
)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.db.connection import DatabaseManager


def _solid_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([5, 5, size[0] - 6, size[1] - 6], outline=(255, 255, 255), width=2)
    img.save(path)


def _write_win10_recycle_i_file(path: Path, original_path: str, original_size: int) -> None:
    """Create a valid Windows 10/11 v2 ``$I*`` Recycle Bin metadata file."""
    utf16 = (original_path + "\x00").encode("utf-16-le")
    char_cnt = len(original_path) + 1
    filetime = 133969824000000000  # Win32 FILETIME for ~2025-07-14
    header = struct.pack("<QQQI", 2, original_size, filetime, char_cnt)
    path.write_bytes(header + utf16)


# ---------------------------------------------------------------------------
# F5 + F1: instrumentation and dimension-collision gate
# ---------------------------------------------------------------------------


def test_stage_timings_and_a2_dimension_gate(tmp_path: Path) -> None:
    drive = tmp_path / "MediaDrive"
    drive.mkdir()

    # 200x100, byte-identical pair -> Stage A exact group (1 keeper left).
    _solid_image(drive / "pair_a.png", (200, 100), (30, 80, 140))
    (drive / "pair_a_copy.png").write_bytes((drive / "pair_a.png").read_bytes())

    # 200x100, same pixels as each other, PNG vs BMP -> pixel twin, not
    # byte-identical, so only Stage A2 can group them.
    _solid_image(drive / "pixel_a.png", (200, 100), (200, 60, 40))
    _solid_image(drive / "pixel_a.bmp", (200, 100), (200, 60, 40))

    # 200x100, different pixels -> colliding dimensions, so A2 must hash
    # it, but it must not group with anything.
    _solid_image(drive / "other_200x100.png", (200, 100), (20, 160, 90))

    # 300x200, unique dimensions -> A2 must SKIP it entirely (F1).
    _solid_image(drive / "unique_300x200.png", (300, 200), (90, 90, 200))

    db = DatabaseManager(tmp_path / "dedupe.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "dedupe.db"))
        scan_res = scanner.scan(drive)
        assert scan_res.status == "SCANNED"

        engine = DeduplicationEngine(db)
        summary = engine.run_full_deduplication(
            scan_res.run_id,
            similarity_threshold=88.0,
            enable_visual=False,
            enable_pixel_exact=True,
        )

        # F5: per-stage timing / counts / cache-skips are populated.
        assert set(summary.stage_timings) >= {"exact_byte", "exact_pixel"}
        assert all(v >= 0 for v in summary.stage_timings.values())
        assert set(summary.stage_cache_skips) >= {"exact_byte", "exact_pixel"}
        assert summary.stage_counts["exact_byte_groups"] == 1
        assert summary.exact_group_count == 2  # byte pair + pixel pair

        # F1: the unique-dimension file was skipped, not hashed.
        assert summary.stage_counts["exact_pixel_skipped_no_dimension_collision"] == 1
        with db.read_cursor() as cur:
            row = cur.execute(
                "SELECT pixel_blake3 FROM files WHERE run_id = ? AND filename = 'unique_300x200.png'",
                (scan_res.run_id,),
            ).fetchone()
        assert row is not None
        assert row["pixel_blake3"] is None

        # Accuracy preserved: the PNG/BMP pixel twin was still grouped.
        assert summary.exact_pixel_group_count == 1
        with db.read_cursor() as cur:
            kept = cur.execute(
                "SELECT filename, is_keeper FROM files WHERE run_id = ? AND filename LIKE 'pixel_a.%' ORDER BY filename",
                (scan_res.run_id,),
            ).fetchall()
        assert sorted(int(r["is_keeper"]) for r in kept) == [0, 1]
    finally:
        db.close_all()


def test_second_run_uses_cache_skips(tmp_path: Path) -> None:
    """A second dedupe run on the same files must record cache skips."""
    drive = tmp_path / "MediaDrive"
    drive.mkdir()
    _solid_image(drive / "a.png", (100, 80), (10, 20, 30))
    _solid_image(drive / "b.png", (100, 80), (200, 10, 10))

    db = DatabaseManager(tmp_path / "dedupe2.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "dedupe2.db"))
        scan_res = scanner.scan(drive)
        engine = DeduplicationEngine(db)
        engine.run_full_deduplication(
            scan_res.run_id, enable_visual=False, enable_pixel_exact=True
        )
        second = engine.run_full_deduplication(
            scan_res.run_id, enable_visual=False, enable_pixel_exact=True
        )
        # Both images were pixel-hashed on run 1, so run 2 skips both.
        assert second.stage_cache_skips.get("exact_pixel", 0) == 2
        assert second.stage_counts.get("exact_pixel_skipped_no_dimension_collision", 0) == 0
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# R2: validate_recovered_file
# ---------------------------------------------------------------------------


def test_validate_recovered_file_valid_and_broken(tmp_path: Path) -> None:
    good_jpg = tmp_path / "good.jpg"
    Image.new("RGB", (64, 48), (10, 100, 200)).save(good_jpg, format="JPEG", quality=90)
    ok, reason = validate_recovered_file(good_jpg, "PHOTO")
    assert ok is True
    assert "verifies" in reason

    good_png = tmp_path / "good.png"
    Image.new("RGB", (64, 48), (200, 100, 10)).save(good_png, format="PNG")
    assert validate_recovered_file(good_png, "PHOTO")[0] is True

    good_pdf = tmp_path / "good.pdf"
    good_pdf.write_bytes(b"%PDF-1.7\n" + b"0123456789ABCDEF" * 40 + b"\n%%EOF")
    assert validate_recovered_file(good_pdf, "DOCUMENT")[0] is True

    good_mp4 = tmp_path / "good.mp4"
    good_mp4.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
    assert validate_recovered_file(good_mp4, "VIDEO")[0] is True

    garbage_jpg = tmp_path / "garbage.jpg"
    garbage_jpg.write_bytes(b"this is not a jpeg at all" * 10)
    ok, _reason = validate_recovered_file(garbage_jpg, "PHOTO")
    assert ok is False

    truncated_pdf = tmp_path / "truncated.pdf"
    truncated_pdf.write_bytes(b"%PDF-1.7\n" + b"0123456789" * 10)  # no %%EOF
    ok, reason = validate_recovered_file(truncated_pdf, "DOCUMENT")
    assert ok is False
    assert "%%EOF" in reason

    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    ok, reason = validate_recovered_file(empty, "PHOTO")
    assert ok is False
    assert "empty" in reason

    text_file = tmp_path / "notes.txt"
    text_file.write_text("plain text has no validator")
    ok, reason = validate_recovered_file(text_file, "DOCUMENT")
    assert ok is False
    assert "no validator" in reason


# ---------------------------------------------------------------------------
# R1: quality rating on Recycle Bin recovery
# ---------------------------------------------------------------------------


def test_recovery_quality_best_vs_poor(tmp_path: Path) -> None:
    src_drive = tmp_path / "SourceVolume"
    rb_sid = src_drive / "$Recycle.Bin" / "S-1-5-21-123456789"
    rb_sid.mkdir(parents=True)

    # Matching $I size -> BEST (valid JPEG, size matches).
    jpg_buf = tmp_path / "_sample.jpg"
    Image.new("RGB", (180, 120), (45, 130, 210)).save(jpg_buf, format="JPEG", quality=92)
    jpg_bytes = jpg_buf.read_bytes()
    (rb_sid / "$R111111.jpg").write_bytes(jpg_bytes)
    _write_win10_recycle_i_file(
        rb_sid / "$I111111.jpg",
        str(src_drive / "Vacation" / "lost_sunset.jpg"),
        len(jpg_bytes),
    )

    # Mismatched $I size -> POOR (same valid JPEG, $I claims a wrong size).
    (rb_sid / "$R222222.jpg").write_bytes(jpg_bytes)
    _write_win10_recycle_i_file(
        rb_sid / "$I222222.jpg",
        str(src_drive / "Vacation" / "wrong_size.jpg"),
        len(jpg_bytes) + 12345,
    )

    engine = DeletedFileRecoveryEngine()
    out_dir = tmp_path / "DedicatedRecoveryOutput"
    summary = engine.recover(src_drive, out_dir)
    assert summary.total_recovered_files == 2

    by_name = {Path(r.recovered_path).name: r for r in summary.records}
    best = by_name["lost_sunset.jpg"]
    assert best.quality == "BEST"
    assert best.size_match is True
    assert best.validated is True
    assert best.expected_size_bytes == len(jpg_bytes)

    poor = by_name["wrong_size.jpg"]
    assert poor.quality == "POOR"
    assert poor.size_match is False
    assert poor.validated is True  # file itself opens; the size is what fails

    # The source was never mutated.
    assert (rb_sid / "$R111111.jpg").read_bytes() == jpg_bytes
    assert (out_dir / "RecycleBin" / "lost_sunset.jpg").read_bytes() == jpg_bytes


def test_derive_recovery_quality_rules() -> None:
    from mitodam.core.deleted_recovery import RecoveredFileRecord

    def rec(**kw: object) -> RecoveredFileRecord:
        base = dict(
            source_layer="RECYCLE_BIN",
            original_hint="x.jpg",
            recovered_path="x.jpg",
            size_bytes=100,
            category="PHOTO",
        )
        base.update(kw)  # type: ignore[arg-type]
        return RecoveredFileRecord(**base)  # type: ignore[arg-type]

    # Carved file that validates is still POOR (carved, not proven whole).
    r = rec(source_layer="RAW_CARVED", validated=True, quality_reason="opens and verifies as an image")
    assert derive_recovery_quality(r) == "POOR"
    # No validator -> UNKNOWN, never POOR by default.
    r = rec(validated=False, quality_reason="no validator for this type (.txt)")
    assert derive_recovery_quality(r) == "UNKNOWN"
    # Recycle Bin, validates, but no expected size -> UNKNOWN.
    r = rec(validated=True, quality_reason="opens and verifies as an image")
    assert derive_recovery_quality(r) == "UNKNOWN"
