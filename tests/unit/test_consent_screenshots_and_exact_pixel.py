"""Tests for Consent-First Scope, Accurate Volume Telemetry, Screenshot Segregation & Exact Pixel Match."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings, FileCategory
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.screenshot_detector import deep_screenshot_check, fast_screenshot_check
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager


def _create_ui_screenshot_image(path: Path, size: tuple[int, int] = (1920, 1080)) -> None:
    """Create a realistic flat-UI + high-contrast text-row desktop screenshot PNG (no camera EXIF)."""
    w, h = size
    img = Image.new("RGB", (w, h), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    # Top app title bar
    draw.rectangle([0, 0, w, 64], fill=(24, 32, 48))
    # Sidebar + content cards
    draw.rectangle([0, 64, 280, h], fill=(232, 237, 244))
    draw.rectangle([320, 110, w - 60, 420], fill=(255, 255, 255), outline=(210, 218, 228))
    # Simulated crisp dark text rows
    for row in range(140, 390, 26):
        for col in range(350, w - 160, 18):
            if (col // 18 + row) % 3 != 0:
                draw.rectangle([col, row, col + 11, row + 12], fill=(25, 30, 40))
    img.save(path, format="PNG")


def test_screenshot_detection_and_dedicated_segregation(tmp_path: Path) -> None:
    assert fast_screenshot_check("Screenshot 2025-07-14 142011.png", "", ".png") == (True, "FILENAME_CUE")
    assert fast_screenshot_check("IMG_9910.png", "Mobile\\Screenshots", ".png") == (True, "FOLDER_CUE")
    assert fast_screenshot_check("IMG_20250714_120000.jpg", "CameraRoll", ".jpg") == (False, None)

    drive = tmp_path / "ConsentDrive"
    drive.mkdir()

    # 1. Named screenshot
    _create_ui_screenshot_image(drive / "Screenshot_20250714_150000.png", (1920, 1080))
    # 2. Subtly named screenshot (caught during deep EXIF + resolution + UI check!)
    _create_ui_screenshot_image(drive / "IMG_20250714_150500.png", (1179, 2556))
    # 3. Genuine camera photo (non-screen resolution, warm organic content)
    cam = Image.new("RGB", (800, 600), (140, 110, 85))
    d = ImageDraw.Draw(cam)
    d.ellipse([120, 90, 680, 510], fill=(210, 160, 95))
    cam.save(drive / "IMG_20250714_160000.jpg", format="JPEG", quality=90)
    # 4. Document
    (drive / "budget_2025.pdf").write_bytes(b"%PDF-1.7 budget")

    db = DatabaseManager(tmp_path / "consent.db")
    db.initialize()
    gaz = OfflineGazetteer(tmp_path / "gaz.sqlite")
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "consent.db"))
        scan_res = scanner.scan(drive)

        # Verify accurate volume telemetry + honest coverage label (folder subtree != full volume)
        assert scan_res.volume_total_bytes > 0
        assert scan_res.volume_used_bytes >= scan_res.bytes_indexed
        assert scan_res.is_full_volume_scan is False
        assert "Folder Subtree" in scan_res.coverage_label
        assert scan_res.category_counts[FileCategory.SCREENSHOT.value] == 1
        assert scan_res.category_counts[FileCategory.PHOTO.value] == 2  # 1 subtle PNG + 1 JPG before deep refine

        # Deep metadata pass refines the subtly named 1179x2556 PNG into SCREENSHOT!
        MetadataEngine(db).process_run_metadata(scan_res.run_id)
        with db.read_cursor() as cur:
            ss_cnt = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND category = ?",
                (scan_res.run_id, FileCategory.SCREENSHOT.value),
            ).fetchone()[0]
            ph_cnt = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND category = ?",
                (scan_res.run_id, FileCategory.PHOTO.value),
            ).fetchone()[0]
        assert int(ss_cnt) == 2
        assert int(ph_cnt) == 1

        # Consent-First Scope Test: Organize ONLY Screenshots -> Photos & Docs must stay SKIPped!
        EventOrganizer(db, gazetteer=gaz).organize_run(
            scan_res.run_id,
            categories=[FileCategory.SCREENSHOT.value],
        )
        dry = TransactionManager(db).build_dry_run_plan(
            scan_res.run_id,
            categories=[FileCategory.SCREENSHOT.value],
        )
        assert dry.move_rename_count == 2
        assert dry.skip_count == 2  # Camera photo & PDF untouched because not in selected scope!

        with db.read_cursor() as cur:
            dsts = [
                str(r["dst_path"])
                for r in cur.execute(
                    "SELECT dst_path FROM plan_items WHERE run_id = ? AND action_type = 'MOVE_RENAME'",
                    (scan_res.run_id,),
                ).fetchall()
            ]
        assert all("\\Screenshots\\2025\\07_July\\" in p.replace("/", "\\") for p in dsts)
    finally:
        db.close_all()


def test_exact_pixel_match_and_learned_keep_both_decisions(tmp_path: Path) -> None:
    """Verify 100% Exact Pixel Match across PNG vs BMP/TIFF + persistent KEEP_BOTH memory."""
    drive = tmp_path / "PixelDrive"
    drive.mkdir()

    # Save identical pixels as PNG and uncompressed BMP (different bytes, 100% identical pixels!)
    img = Image.new("RGB", (320, 240), (40, 110, 190))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 180, 190], fill=(240, 180, 50))
    draw.ellipse([190, 60, 290, 200], fill=(220, 70, 90))
    img.save(drive / "original_capture.png", format="PNG")
    img.save(drive / "converted_copy.bmp", format="BMP")

    # Near-duplicate for 70%-100% visual test + learned KEEP_BOTH persistence
    shifted = img.crop((10, 8, 314, 236)).resize((320, 240))
    shifted.save(drive / "burst_variant.jpg", format="JPEG", quality=85)

    db = DatabaseManager(tmp_path / "pixel.db")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "pixel.db")).scan(drive)
        engine = DeduplicationEngine(db)
        summary = engine.run_full_deduplication(
            scan_res.run_id,
            similarity_threshold=72.0,
            categories=[FileCategory.PHOTO.value],
        )

        # PNG & BMP MUST match via Stage A2 100% Exact Pixel Match!
        assert summary.exact_pixel_group_count == 1
        with db.read_cursor() as cur:
            px_grp = cur.execute(
                "SELECT group_id, match_reason FROM duplicate_groups WHERE run_id = ? AND match_reason = '100% Exact Pixel Match'",
                (scan_res.run_id,),
            ).fetchone()
            vis_grp = cur.execute(
                "SELECT group_id FROM duplicate_groups WHERE run_id = ? AND match_type = 'VISUAL'",
                (scan_res.run_id,),
            ).fetchone()
        assert px_grp is not None
        assert vis_grp is not None

        # Mark visual group as KEEP_BOTH -> persisted in `dedup_decisions`
        engine.keep_all_in_group(scan_res.run_id, int(vis_grp["group_id"]))

        # Re-clustering at 72% must now honor persisted KEEP_BOTH and NOT flag that pair again!
        vg_after, _, _ = engine.recluster_visual_at_threshold(scan_res.run_id, 72.0)
        assert vg_after == 0
    finally:
        db.close_all()
