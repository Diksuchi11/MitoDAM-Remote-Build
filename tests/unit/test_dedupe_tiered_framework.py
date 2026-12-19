"""Comprehensive tests for the Tiered Deduplication Framework (Tier 1 Byte, Tier 2 Pixel, Tier 3 Visual)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from mitodam.config import AppSettings
from mitodam.core.deduplicator import (
    DeduplicationEngine,
    compute_keeper_score,
    explain_keeper_choice,
)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.db.connection import DatabaseManager
from mitodam.workers.hash_pool import compute_pixel_blake3


def _make_detailed_scene(seed_offset: int = 0, size: tuple[int, int] = (640, 480)) -> Image.Image:
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(180 + seed_offset * 35 - 0.18 * yy + 30 * np.sin((xx + seed_offset * 50) / 40.0), 0, 255)
    g = np.clip(110 - seed_offset * 20 + 0.14 * xx + 25 * np.cos((yy + seed_offset * 30) / 35.0), 0, 255)
    b = np.clip(90 + seed_offset * 40 + 0.20 * yy, 0, 255)
    img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    if seed_offset == 0:
        draw.ellipse([180, 90, 440, 320], fill=(250, 200, 70))
        draw.polygon([(0, h), (220, 270), (420, h)], fill=(35, 45, 72))
    else:
        for y in range(20, h - 20, 48):
            draw.rectangle([30, y, w - 30, y + 20], fill=(25, 90, 65))
        draw.polygon([(w // 2, 40), (w - 60, h - 40), (60, h - 40)], outline=(240, 240, 240), width=8)
    return img


def test_tier2_exact_pixel_across_formats_alpha_and_toggle(tmp_path: Path) -> None:
    drive = tmp_path / "ExactPixelFormats"
    drive.mkdir()

    base = _make_detailed_scene(0, (320, 240))
    p_png = drive / "master_capture.png"
    p_bmp = drive / "export_copy.bmp"
    p_tif = drive / "archive_copy.tiff"
    p_webp = drive / "lossless_copy.webp"
    base.save(p_png, format="PNG")
    base.save(p_bmp, format="BMP")
    base.save(p_tif, format="TIFF")
    base.save(p_webp, format="WEBP", lossless=True)

    # Same RGB pixels but real alpha transparency cutout -> MUST NOT collide with opaque PNG!
    alpha_img = base.convert("RGBA")
    ImageDraw.Draw(alpha_img).rectangle([0, 0, 80, 80], fill=(0, 0, 0, 0))
    p_alpha = drive / "transparent_cutout.png"
    alpha_img.save(p_alpha, format="PNG")
    assert compute_pixel_blake3(p_png) == compute_pixel_blake3(p_bmp) == compute_pixel_blake3(p_tif) == compute_pixel_blake3(p_webp)
    assert compute_pixel_blake3(p_alpha) != compute_pixel_blake3(p_png)

    # 1. With dedupe_exact_pixel=True -> PNG, BMP, TIFF, WebP lossless merge into 1 Tier 2 exact pixel group
    db = DatabaseManager(tmp_path / "px.db")
    db.initialize()
    try:
        settings_on = AppSettings(db_path=tmp_path / "px.db", dedupe_exact_pixel=True, dedupe_tier_preset="EXACT_ONLY")
        scan_res = DriveScanner(db, settings_on).scan(drive)
        res_on = DeduplicationEngine(db, settings_on).run_full_deduplication(scan_res.run_id)
        assert res_on.exact_pixel_group_count == 1
        assert res_on.exact_duplicate_files == 3
        assert res_on.visual_group_count == 0  # EXACT_ONLY preset skips Tier 3

        # 2. With dedupe_exact_pixel=False -> Tier 2 disabled cleanly
        settings_off = AppSettings(db_path=tmp_path / "px.db", dedupe_exact_pixel=False, dedupe_tier_preset="EXACT_ONLY")
        res_off = DeduplicationEngine(db, settings_off).run_full_deduplication(scan_res.run_id)
        assert res_off.exact_pixel_group_count == 0
        assert res_off.exact_group_count == 0
    finally:
        db.close_all()


def test_tier3_burst_cropped_vs_distinct_and_same_day_guardrail(tmp_path: Path) -> None:
    drive = tmp_path / "Tier3Guardrails"
    drive.mkdir()

    scene_a = _make_detailed_scene(0, (640, 480))
    scene_b = _make_detailed_scene(1, (640, 480))

    # Original + Burst shot (2 sec later) + Slightly cropped copy
    scene_a.save(drive / "IMG_20250714_150000.png", format="PNG")
    burst = ImageEnhance.Brightness(scene_a.crop((10, 6, 634, 474)).resize((640, 480))).enhance(1.04)
    burst.save(drive / "IMG_20250714_150002.jpg", format="JPEG", quality=90)
    cropped = scene_a.crop((32, 24, 608, 456))
    cropped.save(drive / "IMG_20250714_150005_crop.jpg", format="JPEG", quality=88)

    # Distinct unrelated scene -> MUST NOT merge at default 0.92 High Precision!
    scene_b.save(drive / "IMG_20250714_150100.png", format="PNG")

    # Different-day shifted/edited photo (taken 20 days later) -> tests same_day_bias guardrail
    diff_day = ImageEnhance.Color(scene_a.crop((45, 35, 595, 445))).enhance(1.18)
    diff_day.save(drive / "IMG_20250805_110000.jpg", format="JPEG", quality=82)

    settings = AppSettings(
        db_path=tmp_path / "t3.db",
        dedupe_exact_pixel=True,
        dedupe_visual_threshold=0.92,
        dedupe_same_day_bias=True,
    )
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        MetadataEngine(db, settings).process_run_metadata(scan_res.run_id, repair_missing=False)
        engine = DeduplicationEngine(db, settings)
        summary = engine.run_full_deduplication(scan_res.run_id)

        assert summary.visual_group_count == 1
        with db.read_cursor() as cur:
            grp = cur.execute(
                "SELECT match_reason, similarity_score FROM duplicate_groups WHERE run_id = ? AND match_type = 'VISUAL'",
                (scan_res.run_id,),
            ).fetchone()
            distinct_row = cur.execute(
                "SELECT dup_group_id, is_keeper FROM files WHERE run_id = ? AND filename = 'IMG_20250714_150100.png'",
                (scan_res.run_id,),
            ).fetchone()
            diff_day_row = cur.execute(
                "SELECT dup_group_id FROM files WHERE run_id = ? AND filename = 'IMG_20250805_110000.jpg'",
                (scan_res.run_id,),
            ).fetchone()
            orig_row = cur.execute(
                "SELECT is_keeper FROM files WHERE run_id = ? AND filename = 'IMG_20250714_150000.png'",
                (scan_res.run_id,),
            ).fetchone()

        assert grp is not None
        assert "Vision" in str(grp["match_reason"]) or "pHash" in str(grp["match_reason"])
        assert distinct_row["dup_group_id"] is None
        assert int(distinct_row["is_keeper"]) == 1
        assert int(orig_row["is_keeper"]) == 1
        # Different-day edited copy is held out by the same-day guardrail at 92% High Precision
        assert diff_day_row["dup_group_id"] is None
    finally:
        db.close_all()


def test_transparent_keeper_priority_and_explanation() -> None:
    original_score = compute_keeper_score(
        width=4032, height=3024, size_bytes=6_500_000, extension=".png",
        exif_datetime="2025-07-14T15:00:00Z", gps_lat=47.6, fs_mtime_utc="2025-07-14T15:00:00Z",
        rel_path="Camera\\IMG_001.png", filename="IMG_001.png", category="PHOTO", is_screenshot=False,
    )
    screenshot_score = compute_keeper_score(
        width=4032, height=3024, size_bytes=6_500_000, extension=".png",
        exif_datetime="2025-07-14T15:00:00Z", gps_lat=47.6, fs_mtime_utc="2025-07-14T15:00:00Z",
        rel_path="Screenshots\\IMG_001.png", filename="IMG_001.png", category="SCREENSHOT", is_screenshot=True,
    )
    thumb_score = compute_keeper_score(
        width=240, height=180, size_bytes=22_000, extension=".jpg",
        exif_datetime=None, gps_lat=None, fs_mtime_utc="2025-07-14T15:00:00Z",
        rel_path="Thumbs\\IMG_001_thumb.jpg", filename="IMG_001_thumb.jpg", category="PHOTO", is_screenshot=False,
    )
    assert original_score > screenshot_score > thumb_score

    reason = explain_keeper_choice({
        "width": 4032, "height": 3024, "extension": ".png",
        "exif_datetime": "2025-07-14T15:00:00Z", "gps_lat": 47.6,
        "category": "PHOTO", "is_screenshot": 0, "rel_path": "Camera\\IMG_001.png",
    })
    assert "4032×3024" in reason and "Lossless PNG" in reason and "EXIF" in reason and "GPS" in reason
