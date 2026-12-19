"""Core Foundation Tests: Visual-Only 97%-98% Dedupe + Pose Separation, Majority EXIF Repair,
Handwriting Category, Android YYYYMMDD_HHMMSS Renaming, and 5-Stage Liquid Glass Progress Animations.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from mitodam.config import QUARANTINE_DIR_NAME, AppSettings, FileCategory
from mitodam.core.deduplicator import DedupProgress, DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.handwriting_detector import deep_handwriting_check, fast_handwriting_check
from mitodam.core.metadata_engine import MetadataEngine, format_standardized_filename
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager


def _make_same_background_portrait(pose: str, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Render an identical scenic background with distinct foreground poses (arms down vs arms raised & shifted)."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Identical outdoor sunset + mountain + lawn background (~75% of pixels)
    r = np.clip(195 - 0.16 * yy + 15 * np.sin(xx / 60.0), 0, 255)
    g = np.clip(145 - 0.08 * yy + 10 * np.cos(xx / 50.0), 0, 255)
    b = np.clip(135 + 0.12 * yy, 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Identical background mountains, horizon & tree on left
    draw.polygon([(0, h), (150, 210), (340, h)], fill=(70, 92, 110))
    draw.polygon([(380, h), (540, 190), (w, h)], fill=(60, 82, 102))
    draw.rectangle([0, 355, w, h], fill=(78, 128, 72))
    draw.ellipse([30, 60, 125, 165], fill=(42, 110, 58))
    draw.rectangle([70, 160, 86, 360], fill=(92, 62, 40))

    if pose == "stand_calm":
        # Subject centered at x=320, blue jacket, arms relaxed at sides
        draw.ellipse([288, 128, 352, 192], fill=(235, 192, 160), outline=(90, 55, 35), width=3)
        draw.rectangle([278, 194, 362, 345], fill=(32, 82, 175))
        draw.rectangle([258, 200, 278, 325], fill=(32, 82, 175))
        draw.rectangle([362, 200, 382, 325], fill=(32, 82, 175))
        draw.rectangle([285, 345, 316, 445], fill=(34, 42, 56))
        draw.rectangle([324, 345, 355, 445], fill=(34, 42, 56))
    elif pose == "arms_up_jump":
        # Same background, different pose: shifted right, arms raised high in V-pose, turned head, red scarf
        draw.ellipse([348, 92, 412, 156], fill=(235, 192, 160), outline=(90, 55, 35), width=3)
        draw.polygon([(330, 162), (430, 162), (416, 310), (344, 310)], fill=(32, 82, 175))
        draw.rectangle([336, 158, 424, 188], fill=(215, 48, 62))
        # Arms raised diagonally overhead
        draw.line([(340, 182), (240, 72)], fill=(32, 82, 175), width=24)
        draw.line([(420, 182), (525, 68)], fill=(32, 82, 175), width=24)
        # Wide stance legs
        draw.line([(364, 308), (318, 425)], fill=(34, 42, 56), width=26)
        draw.line([(396, 308), (446, 425)], fill=(34, 42, 56), width=26)
    else:
        # Completely unrelated architectural scene
        img = Image.new("RGB", size, (22, 28, 42))
        d2 = ImageDraw.Draw(img)
        for y in range(0, h, 40):
            d2.rectangle([20, y, w - 20, y + 18], fill=(235, 185, 52))
    return img


def test_visual_dedupe_97_burst_vs_same_background_different_pose_and_5_stages(tmp_path: Path) -> None:
    """Verify:
    1) Different filenames match when visually near-duplicate/burst at default 97%.
    2) Similar filenames with different visuals NEVER match.
    3) Same background with a DIFFERENT foreground pose does NOT falsely merge at 97%.
    4) 5-stage progress lifecycle (Infant -> Middle-Aged -> Old Age -> Increasingly Calm -> Complete) fires 0% -> 100%.
    """
    drive = tmp_path / "VisualPoseEval"
    drive.mkdir()

    pose_a = _make_same_background_portrait("stand_calm")
    pose_b = _make_same_background_portrait("arms_up_jump")
    distinct = _make_same_background_portrait("unrelated")

    # 1. Master shot + true burst/re-encoded copy with COMPLETELY DIFFERENT filename
    pose_a.save(drive / "vacation_harbor_master.png", format="PNG")
    burst_copy = ImageEnhance.Brightness(
        pose_a.crop((6, 4, 636, 476)).resize((640, 480), Image.Resampling.BILINEAR)
    ).enhance(1.03)
    burst_copy.save(drive / "zzz_99912_unrelated_name.jpg", format="JPEG", quality=88)

    # 2. Same background + DIFFERENT POSE (even with a very similar filename!) -> MUST stay separate at 97%!
    pose_b.save(drive / "vacation_harbor_master_2.png", format="PNG")

    # 3. Similar filename to master, completely different scene -> MUST NOT match!
    distinct.save(drive / "vacation_harbor_master_3.png", format="PNG")

    settings = AppSettings(db_path=tmp_path / "pose_dedupe.db")
    assert settings.similarity_threshold == 97.0
    assert settings.dedupe_visual_threshold == 0.97

    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.files_indexed == 4

        seen_stages: list[int] = []
        seen_percents: list[int] = []
        seen_titles: list[str] = []

        def _on_prog(p: DedupProgress) -> None:
            seen_stages.append(p.stage_index)
            seen_percents.append(p.percent)
            seen_titles.append(p.stage_title)

        engine = DeduplicationEngine(db, settings)
        summary = engine.run_full_deduplication(scan_res.run_id, progress_callback=_on_prog)

        # Verify all 5 visual stages (0..4) fired cleanly reaching 100% with ZERO literal age words
        for required_stage in (0, 1, 2, 3, 4):
            assert required_stage in seen_stages, f"Missing stage_index {required_stage} in {seen_stages}"
        assert seen_percents[-1] == 100
        for t in seen_titles:
            for banned in ("Infant", "Middle-Aged", "Old Age", "Increasingly Calm"):
                assert banned.lower() not in t.lower()

        # Exactly 1 visual near-duplicate cluster (pose_a + burst_copy despite different names!)
        assert summary.visual_group_count == 1
        assert summary.visual_duplicate_files == 1

        with db.read_cursor() as cur:
            rows = {
                str(r["filename"]): (r["dup_group_id"], int(r["is_keeper"]))
                for r in cur.execute(
                    "SELECT filename, dup_group_id, is_keeper FROM files WHERE run_id = ?",
                    (scan_res.run_id,),
                ).fetchall()
            }

        # Different-name burst matched master; high-res PNG picked as AI keeper!
        assert rows["vacation_harbor_master.png"][0] is not None
        assert rows["vacation_harbor_master.png"][0] == rows["zzz_99912_unrelated_name.jpg"][0]
        assert rows["vacation_harbor_master.png"][1] == 1
        assert rows["zzz_99912_unrelated_name.jpg"][1] == 0

        # Same-background different-pose photo stayed SEPARATE (no false merge at 97%)!
        assert rows["vacation_harbor_master_2.png"][0] is None
        assert rows["vacation_harbor_master_2.png"][1] == 1

        # Similar-name distinct scene stayed SEPARATE!
        assert rows["vacation_harbor_master_3.png"][0] is None
        assert rows["vacation_harbor_master_3.png"][1] == 1
    finally:
        db.close_all()


def test_majority_cluster_exif_repair_missing_and_outlier_preserves_manual_edit(tmp_path: Path) -> None:
    """7/10 photos in the same folder share consistent EXIF/timestamp + GPS; 2 lost EXIF and 1 has a wrong
    outlier clock date (2017-01-01). Verify all 3 are repaired from the majority cluster while MANUAL_EDIT stays locked.
    """
    drive = tmp_path / "MajorityExifBatch"
    trip = drive / "Goa_Beach_Day"
    trip.mkdir(parents=True)

    # 7 consistent dated photos on 2024-07-14 14:00..14:30
    for i in range(7):
        (trip / f"IMG_20240714_14{i * 4:02d}00.jpg").write_bytes(b"\xff\xd8\xff\xe0" + f"GOOD_PHOTO_{i}".encode() * 40 + b"\xff\xd9")

    # 2 photos with stripped EXIF & uninformative names
    (trip / "whatsapp_forwarded_a.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"NO_EXIF_A" * 40 + b"\xff\xd9")
    (trip / "whatsapp_forwarded_b.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"NO_EXIF_B" * 40 + b"\xff\xd9")

    # 1 photo with wrong camera clock outlier (2017-01-01)
    (trip / "IMG_20170101_080000.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"WRONG_CLOCK_OUTLIER" * 40 + b"\xff\xd9")

    # 1 extra photo with explicit MANUAL_EDIT override (must NEVER be touched!)
    (trip / "user_locked_date.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"USER_LOCKED" * 40 + b"\xff\xd9")

    settings = AppSettings(db_path=tmp_path / "maj_exif.db")
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.files_indexed == 11

        # Give the 7 consistent photos shared GPS spot & lock user_locked_date as MANUAL_EDIT
        meta = MetadataEngine(db, settings)
        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET gps_lat = 15.4909, gps_lon = 73.8278 WHERE run_id = ? AND filename LIKE 'IMG_20240714_%'",
                (scan_res.run_id,),
            )
            locked_id = int(
                conn.execute(
                    "SELECT file_id FROM files WHERE run_id = ? AND filename = 'user_locked_date.jpg'",
                    (scan_res.run_id,),
                ).fetchone()["file_id"]
            )
        meta.set_manual_timestamp(locked_id, "2020-05-05T12:00:00Z")

        summary = meta.process_run_metadata(scan_res.run_id)
        assert summary.repaired_majority == 3
        assert summary.repaired_outliers == 1

        with db.read_cursor() as cur:
            res_map = {
                str(r["filename"]): dict(r)
                for r in cur.execute(
                    "SELECT filename, resolved_datetime, timestamp_source, gps_lat, gps_lon FROM files WHERE run_id = ?",
                    (scan_res.run_id,),
                ).fetchall()
            }

        for fn in ("whatsapp_forwarded_a.jpg", "whatsapp_forwarded_b.jpg", "IMG_20170101_080000.jpg"):
            assert res_map[fn]["timestamp_source"] == "REPAIRED_MAJORITY"
            assert str(res_map[fn]["resolved_datetime"]).startswith("2024-07-14T14:")
            assert res_map[fn]["gps_lat"] is not None

        # User manual edit strictly preserved!
        assert res_map["user_locked_date.jpg"]["timestamp_source"] == "MANUAL_EDIT"
        assert res_map["user_locked_date.jpg"]["resolved_datetime"] == "2020-05-05T12:00:00Z"
    finally:
        db.close_all()


def test_handwriting_category_android_renaming_year_events_and_rollback(tmp_path: Path) -> None:
    """Verify Handwriting first-class category, Android YYYYMMDD_HHMMSS.<ext> renaming with _01 collision suffix,
    Year -> Events sorting, Handwriting/Screenshot segregation, and exact One-Click Rollback.
    """
    # Unit check on Android filename formatter (no hash suffix; _01 only on collision)
    used: set[str] = set()
    n1 = format_standardized_filename("2024-07-14T16:42:09Z", "deadbeef1234", ".jpeg", used)
    n2 = format_standardized_filename("2024-07-14T16:42:09Z", "cafebabe5678", ".jpg", used)
    n3 = format_standardized_filename("2024-07-14T16:42:10Z", "001122334455", ".mp4", used)
    assert n1 == "20240714_164209.jpg"
    assert n2 == "20240714_164209_01.jpg"
    assert n3 == "20240714_164210.mp4"

    # Handwriting fast + deep ink-stroke checks
    assert fast_handwriting_check("lecture_note_01.jpg", "Class Notes", ".jpg")[0] is True
    assert fast_handwriting_check("Screenshot_notes.png", "Screenshots", ".png")[0] is False

    drive = tmp_path / "AndroidYearEventsDrive"
    (drive / "Paris_Trip").mkdir(parents=True)
    (drive / "StudyNotes").mkdir(parents=True)

    # Two distinct camera photos taken in the EXACT same second -> tests _01 collision suffix!
    p1 = _make_same_background_portrait("stand_calm")
    p2 = _make_same_background_portrait("arms_up_jump")
    p1.save(drive / "Paris_Trip" / "IMG_20250610_180500.jpg", format="JPEG")
    p2.save(drive / "Paris_Trip" / "PXL_20250610_180500.jpg", format="JPEG")

    # Handwritten ink-on-white-paper page (generic filename -> tests deep_handwriting_check!)
    hw = Image.new("RGB", (600, 800), (248, 248, 244))
    hdraw = ImageDraw.Draw(hw)
    for y in range(80, 680, 55):
        pts = [(60 + x, y + int(16 * np.sin(x / 18.0))) for x in range(0, 460, 12)]
        hdraw.line(pts, fill=(24, 38, 108), width=4)
    hw_path = drive / "StudyNotes" / "20250612_091500_page.png"
    hw.save(hw_path, format="PNG")
    assert deep_handwriting_check(hw_path, filename=hw_path.name, parent_rel_dir="StudyNotes", extension=".png")[0] is True

    settings = AppSettings(db_path=tmp_path / "android_org.db", write_portable_xmp=False)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        meta_res = MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)
        assert meta_res.handwriting_detected >= 1

        EventOrganizer(db, settings, gazetteer=OfflineGazetteer(tmp_path / "gaz.sqlite")).organize_run(scan_res.run_id)
        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(scan_res.run_id)
        assert dry.move_rename_count == 3

        exec_res = tx.execute_plan(scan_res.run_id)
        assert exec_res.committed_count == 3

        rel_after = sorted(str(p.relative_to(drive)).replace("/", "\\") for p in drive.rglob("*") if p.is_file())
        assert "2025\\06_June\\2025-06-10_Paris_Trip\\20250610_180500.jpg" in rel_after
        assert "2025\\06_June\\2025-06-10_Paris_Trip\\20250610_180500_01.jpg" in rel_after
        assert "Handwriting\\2025\\06_June\\20250612_091500.png" in rel_after

        # One-Click Rollback restores everything cleanly
        rb = tx.rollback_run(scan_res.run_id)
        assert rb.restored_count == 3
        assert rb.failed_count == 0
        assert (drive / "Paris_Trip" / "IMG_20250610_180500.jpg").is_file()
        assert (drive / "StudyNotes" / "20250612_091500_page.png").is_file()
        assert not (drive / "Handwriting").exists()
        assert not (drive / "2025").exists()
    finally:
        db.close_all()


def test_stage_progress_banner_visual_only_unique_scope_pills_and_find_duplicates_flow(tmp_path: Path) -> None:
    """Offscreen Qt verification of:
    1) Unique category/scope buttons in DashboardView (zero duplicate Photos/Videos/Screenshots/Handwriting pills).
    2) Pure visual 0% -> 100% StageProgressBanner animation with zero literal lifecycle words.
    3) Clean 'Find Duplicates' button + confirmation flow + reliable end-to-end Scan & Duplicate execution.
    """
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    from mitodam.ui.main_window import MitoDAMMainWindow
    from mitodam.ui.theme.tokens import ThemeMode
    from mitodam.ui.views.dashboard_view import DashboardView
    from mitodam.ui.views.dedupe_view import DedupeStudioView
    from mitodam.ui.widgets.stage_progress import StageProgressBanner

    # 1. Verify pure visual 0% -> 100% StageProgressBanner (no age/lifecycle labels)
    banner = StageProgressBanner(mode=ThemeMode.LIQUID)
    banner.resize(1100, 124)
    banner.start_operation("Finding Duplicates", "Checking exact signatures…", dedupe_visual_track=True, initial_percent=0.0)
    assert banner.isVisible()
    assert banner.current_stage_index == 0

    for pct, expected_idx in ((15, 0), (35, 1), (62, 2), (88, 3)):
        banner.update_progress(pct, stage_index=expected_idx)
        assert banner.current_stage_index == expected_idx
        banner.grab()

    banner.finish_operation("Duplicate Scan Finished (100%)", "Ready for review")
    assert banner.target_percent == 100.0
    assert banner.current_stage_index == 4
    assert banner.btn_dismiss.isVisible()
    for mode in (ThemeMode.LIQUID, ThemeMode.LIGHT, ThemeMode.DARK):
        banner.set_theme_mode(mode)
        banner.grab()
    banner.hide_banner()
    assert not banner.isVisible()

    # 2. Verify DashboardView has ZERO duplicate scope/category buttons and clean 'Find Duplicates' label
    dash = DashboardView(mode=ThemeMode.LIQUID, preloaded_drives=[])
    all_scope_btns = [*dash._preset_btns.values(), *dash._cat_toggle_btns.values()]
    scope_labels = [b.text().strip() for b in all_scope_btns]
    assert len(scope_labels) == len(set(scope_labels)), f"Duplicate scope buttons found: {scope_labels}"
    assert set(scope_labels) == {
        "All", "Photos", "Videos", "Screenshots", "Handwriting",
        "Documents", "Audio", "Archives", "Backups", "Other",
    }
    assert FileCategory.HANDWRITING.value in dash.selected_categories()
    assert "Find Duplicates" in dash.btn_dedupe_scope.text()
    assert "Consent" not in dash.btn_dedupe_scope.text()

    # Single-click category focus & multi-select toggle check
    dash._cat_toggle_btns[FileCategory.PHOTO.value].click()
    assert dash.selected_categories() == [FileCategory.PHOTO.value]
    dash._cat_toggle_btns[FileCategory.VIDEO.value].click()
    assert dash.selected_categories() == [FileCategory.PHOTO.value, FileCategory.VIDEO.value]
    dash._preset_btns["ALL"].click()
    assert len(dash.selected_categories()) == 9

    # 3. End-to-end MainWindow flow: Select Folder -> Click Find Duplicates directly (confirm=Cancel, then confirm=Yes)
    sample_dir = tmp_path / "LiveUiFolder"
    sample_dir.mkdir()
    img = _make_same_background_portrait("stand_calm")
    img.save(sample_dir / "master_a.png", format="PNG")
    img.save(sample_dir / "clone_b.png", format="PNG")

    db_path = tmp_path / "ui_e2e.db"
    db = DatabaseManager(db_path)
    db.initialize()
    try:
        dedupe_ui = DedupeStudioView(db, mode=ThemeMode.LIQUID, settings=AppSettings(db_path=db_path))
        assert dedupe_ui.slider.value() == 97

        win = MitoDAMMainWindow(db, AppSettings(db_path=db_path), preloaded_drives=[])
        win.show()
        app.processEvents()

        # Add specific folder -> Find Duplicates button is immediately ready
        assert win.dashboard_view.add_folder_path(str(sample_dir), emit_signal=True) is True
        assert win.dashboard_view.btn_dedupe_scope.isEnabled() is True

        # First test Cancel in confirmation dialog -> must NOT start any worker!
        confirm_calls: list[tuple[str, list[str]]] = []

        def _fake_cancel(target: str, cats: list[str]) -> bool:
            confirm_calls.append((target, list(cats)))
            return False

        win._confirm_find_duplicates = _fake_cancel  # type: ignore[method-assign]
        win.dashboard_view.btn_dedupe_scope.click()
        app.processEvents()
        assert len(confirm_calls) == 1
        assert win._scan_worker is None and win._dedupe_worker is None

        # Next test Confirm ('Yes, Find Duplicates') -> auto-scans folder & runs dedupe -> preserves dashboard state!
        def _fake_confirm(target: str, cats: list[str]) -> bool:
            confirm_calls.append((target, list(cats)))
            return True

        win._confirm_find_duplicates = _fake_confirm  # type: ignore[method-assign]
        win.dashboard_view.btn_dedupe_scope.click()

        deadline = time.time() + 15.0
        while time.time() < deadline:
            app.processEvents()
            if (
                not win._scan_in_progress
                and not win._dedupe_in_progress
                and win.dedupe_view.group_model.rowCount() >= 1
            ):
                break
            time.sleep(0.02)
        app.processEvents()

        assert len(confirm_calls) == 2
        assert win.dedupe_view.group_model.rowCount() == 1
        assert win.stage_progress.target_percent == 100.0
        # Crucial regression check: active run & buttons MUST NOT be wiped after switching to Duplicate Review!
        assert win.dashboard_view._active_run_id is not None
        assert win.dashboard_view.btn_dedupe_scope.isEnabled() is True
        assert win.dashboard_view.btn_organize_scope.isEnabled() is True
        win.close()
    finally:
        db.close_all()
        app.processEvents()
