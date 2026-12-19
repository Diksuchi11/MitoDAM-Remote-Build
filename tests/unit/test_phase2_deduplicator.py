"""Phase 2 tests: Two-Tier Deduplication (Exact 100% Blake3 + Visual ~90% pHash/dHash)."""

from __future__ import annotations

from pathlib import Path

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine, compute_keeper_score
from mitodam.core.drive_scanner import DriveScanner
from mitodam.db.connection import DatabaseManager
from mitodam.workers.hash_pool import HAS_PILLOW, hamming_distance_64, signed64_to_uint64, uint64_to_signed64


def test_signed_uint64_roundtrip_and_hamming() -> None:
    val = 0xFEDCBA9876543210
    s64 = uint64_to_signed64(val)
    assert s64 < 0
    assert signed64_to_uint64(s64) == val
    assert hamming_distance_64(val, val ^ 0b10101) == 3


def test_keeper_rubric_prefers_higher_res_and_clean_path() -> None:
    hi = compute_keeper_score(
        width=4032, height=3024, size_bytes=5_000_000, extension=".jpg",
        exif_datetime="2024-07-14T10:00:00Z", gps_lat=47.6, fs_mtime_utc="2024-07-14T10:00:00Z",
        rel_path="Photos\\IMG_001.jpg", filename="IMG_001.jpg",
    )
    lo = compute_keeper_score(
        width=1280, height=960, size_bytes=250_000, extension=".jpg",
        exif_datetime=None, gps_lat=None, fs_mtime_utc="2025-01-01T10:00:00Z",
        rel_path="WhatsApp\\IMG_001 (1).jpg", filename="IMG_001 (1).jpg",
    )
    assert hi > lo


def test_exact_and_visual_deduplication_end_to_end(tmp_path: Path) -> None:
    drive = tmp_path / "MediaDrive"
    drive.mkdir()

    # Exact duplicates (byte-identical)
    payload_a = b"EXACT_DUPLICATE_PAYLOAD_" * 20_000  # ~480 KB (exercises 3-window partial hash)
    (drive / "orig.bin").write_bytes(payload_a)
    sub = drive / "CopyFolder"
    sub.mkdir()
    (sub / "orig (1).bin").write_bytes(payload_a)

    # Same size, different middle bytes (MUST NOT be flagged as exact duplicate)
    diff_mid = bytearray(payload_a)
    diff_mid[len(diff_mid) // 2] ^= 0xFF
    (drive / "same_size_diff.bin").write_bytes(bytes(diff_mid))

    # Visual near-duplicates (high-res original + resized/recompressed WhatsApp copy + distinct image)
    if HAS_PILLOW:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (640, 480), color=(30, 80, 140))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 60, 300, 380], fill=(240, 190, 60))
        draw.ellipse([320, 100, 580, 360], fill=(210, 60, 80))
        draw.line([0, 479, 639, 0], fill=(255, 255, 255), width=12)

        photos_dir = drive / "Photos"
        photos_dir.mkdir()
        wa_dir = drive / "WhatsApp"
        wa_dir.mkdir()
        img.save(photos_dir / "sunset_hi.png")
        # Simulate a slight burst/watermarked WhatsApp copy (~92-97% visual similarity)
        copy_img = img.resize((320, 240))
        cdraw = ImageDraw.Draw(copy_img)
        cdraw.rectangle([4, 212, 54, 236], fill=(255, 255, 255))
        copy_img.save(wa_dir / "sunset_wa.jpg", quality=68)

        # Distinct completely different image (should NOT match sunset)
        other = Image.new("RGB", (640, 480), color=(230, 230, 230))
        d2 = ImageDraw.Draw(other)
        for x in range(0, 640, 40):
            d2.rectangle([x, 0, x + 20, 480], fill=(15, 15, 15))
        other.save(photos_dir / "stripes_distinct.png")

    db = DatabaseManager(tmp_path / "dedupe.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "dedupe.db"))
        scan_res = scanner.scan(drive)
        assert scan_res.status == "SCANNED"

        engine = DeduplicationEngine(db)
        summary = engine.run_full_deduplication(scan_res.run_id, similarity_threshold=88.0)

        assert summary.exact_group_count == 1
        assert summary.exact_duplicate_files == 1
        assert summary.exact_reclaimable_bytes == len(payload_a)

        if HAS_PILLOW:
            assert summary.visual_group_count == 1
            assert summary.visual_duplicate_files == 1
            # Verify high-res PNG was kept and WhatsApp JPG was marked non-keeper
            with db.read_cursor() as cur:
                hi_row = cur.execute(
                    "SELECT is_keeper FROM files WHERE run_id = ? AND filename = 'sunset_hi.png'",
                    (scan_res.run_id,),
                ).fetchone()
                wa_row = cur.execute(
                    "SELECT is_keeper FROM files WHERE run_id = ? AND filename = 'sunset_wa.jpg'",
                    (scan_res.run_id,),
                ).fetchone()
            assert int(hi_row["is_keeper"]) == 1
            assert int(wa_row["is_keeper"]) == 0

            # Test dynamic slider re-clustering at 100% (near-dup drops out without disk reads)
            vg_strict, _, _ = engine.recluster_visual_at_threshold(scan_res.run_id, 100.0)
            assert vg_strict == 0
            vg_relaxed, _, _ = engine.recluster_visual_at_threshold(scan_res.run_id, 88.0)
            assert vg_relaxed == 1
    finally:
        db.close_all()
