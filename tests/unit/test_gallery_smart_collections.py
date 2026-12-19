"""Tests for Hardware Priority (NPU->GPU->CPU), iPhone Collections/Utilities & Samsung Folder Segregation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings, FileCategory
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.workers.vision_embedder import _PROVIDER_PRIORITY, VisionEmbeddingEngine


def test_hardware_execution_priority_npu_gpu_cpu() -> None:
    tiers = [tier for _ep, tier, _lbl in _PROVIDER_PRIORITY]
    assert tiers[0] == "NPU"
    assert "GPU" in tiers[1:-1]
    assert tiers[-1] == "CPU"

    engine = VisionEmbeddingEngine()
    info = engine.accelerator_info
    assert info.tier in ("NPU", "GPU", "CPU")
    assert info.display_label
    if info.tier != "NPU":
        assert info.fallback_reason  # Must clearly explain why it fell back from NPU


def test_iphone_collections_utilities_and_samsung_folder_segregation(tmp_path: Path) -> None:
    drive = tmp_path / "GalleryDrive"
    (drive / "DCIM" / "100APPLE").mkdir(parents=True)
    (drive / "Screenshots").mkdir(parents=True)
    (drive / "Receipts").mkdir(parents=True)
    (drive / "Notes").mkdir(parents=True)
    (drive / "Art").mkdir(parents=True)

    # 1. Imported camera photo with GPS (Imports + Map)
    photo = Image.new("RGB", (640, 480), (40, 120, 190))
    ImageDraw.Draw(photo).ellipse([140, 90, 500, 390], fill=(240, 185, 65))
    photo.save(drive / "DCIM" / "100APPLE" / "IMG_20250714_120000.jpg", format="JPEG")

    # 2. Dedicated Screenshot
    ss = Image.new("RGB", (1920, 1080), (242, 246, 252))
    ImageDraw.Draw(ss).rectangle([0, 0, 1920, 64], fill=(25, 34, 48))
    ss.save(drive / "Screenshots" / "Screenshot_20250714.png", format="PNG")

    # 3. Receipt PDF (Receipts + Documents)
    (drive / "Receipts" / "coffee_receipt_2025.pdf").write_bytes(b"%PDF-1.7 total $8.50")

    # 4. Handwriting note image
    hw = Image.new("RGB", (600, 800), (250, 250, 246))
    ImageDraw.Draw(hw).line([(40, 120), (540, 260), (120, 420), (500, 580)], fill=(20, 35, 95), width=6)
    hw.save(drive / "Notes" / "handwriting_meeting_note.png", format="PNG")

    # 5. Digital Illustration artwork
    art = Image.new("RGB", (600, 600), (25, 190, 245))
    ImageDraw.Draw(art).polygon([(300, 60), (540, 520), (60, 520)], fill=(245, 70, 165))
    art.save(drive / "Art" / "poster_illustration.png", format="PNG")

    db = DatabaseManager(tmp_path / "gallery.db")
    db.initialize()
    gaz = OfflineGazetteer(tmp_path / "gaz.sqlite")
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "gallery.db")).scan(drive)

        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET gps_lat = 47.6062, gps_lon = -122.3321 WHERE run_id = ? AND filename = 'IMG_20250714_120000.jpg'",
                (scan_res.run_id,),
            )

        classifier = GalleryClassifier(db, gazetteer=gaz)
        counts = classifier.classify_run_smart_collections(scan_res.run_id)

        assert counts["SCREENSHOTS"] == 1
        assert counts["RECEIPTS"] >= 1
        assert counts["HANDWRITING"] >= 1
        assert counts["ILLUSTRATIONS"] >= 1
        assert counts["DOCUMENTS"] >= 1
        assert counts["IMPORTS"] >= 1
        assert counts["MAP"] == 1

        # Verify all 11 iPhone Collections & Utilities keys are present
        # in order — the original 9 unchanged, Duplicates + Passports/IDs
        # appended (Build 2, gallery plan G1-G7).
        summaries = classifier.get_smart_collections(scan_res.run_id)
        keys = [s.key for s in summaries]
        assert keys == [
            "PEOPLE",
            "RECEIPTS",
            "HANDWRITING",
            "ILLUSTRATIONS",
            "QR_CODES",
            "DOCUMENTS",
            "IMPORTS",
            "MAP",
            "SCREENSHOTS",
            "DUPLICATES",
            "PASSPORT_ID",
        ]

        # Verify Map resolves offline Seattle location
        map_items = classifier.get_collection_items(scan_res.run_id, "MAP")
        assert len(map_items) == 1
        assert "Seattle" in str(map_items[0].get("place_label", ""))

        # Verify Samsung Gallery-style Folder Grouping & Segregation
        all_folders = classifier.get_folder_groups(scan_res.run_id)
        folder_names = {g.display_name for g in all_folders}
        assert {"100APPLE", "Screenshots", "Receipts", "Notes", "Art"}.issubset(folder_names)

        ss_only = classifier.get_folder_groups(scan_res.run_id, category_filter=FileCategory.SCREENSHOT.value)
        assert len(ss_only) == 1 and ss_only[0].display_name == "Screenshots"
    finally:
        db.close_all()


def test_pure_year_month_and_screenshot_segregation(tmp_path: Path) -> None:
    drive = tmp_path / "YearMonthDrive"
    drive.mkdir()

    cam = Image.new("RGB", (800, 600), (140, 110, 85))
    cam.save(drive / "IMG_20230412_091500.jpg", format="JPEG")
    cam.save(drive / "IMG_20251105_183000.jpg", format="JPEG")

    ss = Image.new("RGB", (1920, 1080), (242, 245, 250))
    ImageDraw.Draw(ss).rectangle([0, 0, 1920, 60], fill=(20, 30, 44))
    ss.save(drive / "Screenshot_20240819_140000.png", format="PNG")

    settings = AppSettings(db_path=tmp_path / "ym.db", use_event_subfolders=False)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)
        EventOrganizer(db, settings, gazetteer=OfflineGazetteer(tmp_path / "g.sqlite")).organize_run(scan_res.run_id)
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(scan_res.run_id)
        exec_res = tx.execute_plan(scan_res.run_id)
        assert exec_res.status == "COMPLETED"
        assert exec_res.committed_count == 3

        rel_files = sorted(str(p.relative_to(drive)).replace("/", "\\") for p in drive.rglob("*") if p.is_file())
        assert "2023\\04_April\\20230412_091500.jpg" in rel_files
        assert "2025\\11_November\\20251105_183000.jpg" in rel_files
        assert "Screenshots\\2024\\08_August\\20240819_140000.png" in rel_files
    finally:
        db.close_all()
