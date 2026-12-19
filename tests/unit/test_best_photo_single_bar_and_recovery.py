"""Comprehensive verification tests for:
  1. Clean Single Progress Bar (zero bottom checkpoints)
  2. 'Best Photo' visual quality keeper scoring (sharpness, exposure, eyes-open/blink penalty)
  3. Sharper Gallery classification (Screenshots vs Illustrations vs Handwriting vs Documents) & manual re-tagging
  4. Optional non-destructive 'Recover Deleted Files' pre-scan workflow + Scan & Dedupe handoff
"""

from __future__ import annotations

import math
import os
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from mitodam.config import AppSettings, FileCategory
from mitodam.core.deduplicator import DeduplicationEngine, compute_keeper_score, explain_keeper_choice
from mitodam.core.deleted_recovery import (
    HONEST_RECOVERY_LIMITATIONS,
    DeletedFileRecoveryEngine,
    carve_signatures_from_stream,
    identify_magic_extension,
    parse_windows_recycle_i_file,
)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.handwriting_detector import compute_handwriting_ink_score, deep_handwriting_check
from mitodam.core.photo_quality import (
    PhotoQualityMetrics,
    analyze_bgr_quality,
    analyze_photo_quality,
    evaluate_eye_openness,
)
from mitodam.core.screenshot_detector import deep_screenshot_check
from mitodam.db.connection import DatabaseManager
from mitodam.ui.main_window import MitoDAMMainWindow
from mitodam.ui.theme.tokens import ThemeMode
from mitodam.ui.views.dedupe_view import DedupeStudioView
from mitodam.ui.views.gallery_view import GalleryView
from mitodam.ui.views.recovery_dialog import RecoverDeletedSetupDialog, RecoverDeletedSummaryDialog
from mitodam.ui.widgets.async_loader import drain_async_pools
from mitodam.ui.widgets.stage_progress import StageProgressBanner


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _wait_until(predicate, timeout_sec: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.015)
    QCoreApplication.processEvents()
    return bool(predicate())


def _make_detailed_scene_bgr(width: int = 420, height: int = 320) -> np.ndarray:
    """Create a rich high-detail textured synthetic scene (well-exposed, crisp edges)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:height, 0:width]
    img[:, :, 0] = np.clip(75 + (xx * 90 // width), 0, 255).astype(np.uint8)
    img[:, :, 1] = np.clip(95 + (yy * 80 // height), 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(115 + ((width - xx) * 70 // width), 0, 255).astype(np.uint8)
    # Crisp architectural & botanical texture lines
    for x in range(30, width - 30, 18):
        cv2.line(img, (x, 40), (x + 12, height - 40), (32, 46, 72), 2)
    for y in range(45, height - 45, 22):
        cv2.rectangle(img, (40, y), (width - 40, y + 6), (228, 212, 160), 1)
    cv2.circle(img, (width // 2, height // 2), 68, (40, 165, 225), 3)
    cv2.putText(img, "MITODAM FOCUS", (72, height // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 248, 252), 2, cv2.LINE_AA)
    return img


def _draw_synthetic_eye(open_eye: bool) -> np.ndarray:
    """Create a realistic grayscale 60x36 eye ROI (bright sclera + round iris vs. closed lid crease)."""
    eye = np.full((36, 60), 162, dtype=np.uint8)  # warm skin-tone background
    if open_eye:
        # Almond bright sclera
        cv2.ellipse(eye, (30, 18), (22, 11), 0, 0, 360, 238, -1)
        # Crisp dark round iris + pupil centered between left & right white sclera
        cv2.circle(eye, (30, 18), 8, 34, -1)
        cv2.circle(eye, (30, 18), 4, 10, -1)
        cv2.circle(eye, (32, 16), 2, 245, -1)  # catchlight
        # Subtle upper lash arch
        cv2.ellipse(eye, (30, 18), (22, 11), 0, 195, 345, 48, 2)
    else:
        # Closed blinking eyelid: uniform skin + thin dark horizontal lid crease across entire width
        cv2.line(eye, (7, 19), (53, 19), 52, 2)
        cv2.line(eye, (9, 21), (51, 21), 130, 1)
    return eye


def _make_group_portrait_bgr(*, right_person_blinking: bool) -> tuple[np.ndarray, list]:
    """Build a 2-person group portrait with known eye landmarks to verify open-eye vs. blink scoring."""
    canvas = np.full((360, 560, 3), (120, 132, 142), dtype=np.uint8)
    face_specs = []
    centers = [(165, 175, False), (395, 175, right_person_blinking)]
    for cx, cy, is_blink in centers:
        # Skin oval
        cv2.ellipse(canvas, (cx, cy), (76, 98), 0, 0, 360, (148, 174, 214), -1)
        # Place left & right eyes cleanly
        re_pt = (cx - 28, cy - 22)
        le_pt = (cx + 28, cy - 22)
        eye_patch = _draw_synthetic_eye(open_eye=(not is_blink))
        eye_bgr = cv2.cvtColor(eye_patch, cv2.COLOR_GRAY2BGR)
        for ex, ey in (re_pt, le_pt):
            eh, ew = eye_bgr.shape[:2]
            x0, y0 = ex - ew // 2, ey - eh // 2
            canvas[y0 : y0 + eh, x0 : x0 + ew] = eye_bgr
        # Nose + smile lines
        cv2.line(canvas, (cx, cy - 4), (cx, cy + 20), (110, 130, 170), 2)
        cv2.ellipse(canvas, (cx, cy + 40), (24, 10), 0, 15, 165, (95, 105, 175), 2)
        face_specs.append(((float(cx - 76), float(cy - 98), 152.0, 196.0), (float(re_pt[0]), float(re_pt[1])), (float(le_pt[0]), float(le_pt[1]))))
    return canvas, face_specs


def _write_win10_recycle_i_file(path: Path, original_path: str, original_size: int) -> None:
    """Create a valid Windows 10/11 v2 `$I*` Recycle Bin metadata file."""
    utf16 = (original_path + "\x00").encode("utf-16-le")
    char_cnt = len(original_path) + 1
    # Win32 FILETIME for ~2025-07-14
    filetime = 133969824000000000
    header = struct.pack("<QQQI", 2, original_size, filetime, char_cnt)
    path.write_bytes(header + utf16)


# ---------------------------------------------------------------------------
# 1. Clean Single Progress Bar (Zero Bottom Checkpoints)
# ---------------------------------------------------------------------------
def test_stage_progress_single_clean_bar_no_bottom_checkpoints() -> None:
    _ensure_qapp()
    banner = StageProgressBanner(mode=ThemeMode.LIQUID)
    banner.resize(1080, 92)
    assert banner.has_bottom_checkpoints is False

    banner.start_operation(
        "Finding Duplicates",
        "Analyzing 512-D visual similarity…",
        dedupe_visual_track=True,
        initial_percent=12.0,
    )
    # Compact single-bar height (no 124px extra bottom checkpoint row!)
    assert banner.height() <= 96
    assert not banner.btn_cancel.isHidden()
    assert banner.btn_dismiss.isHidden()

    for pct in (25, 55, 85):
        banner.update_progress(pct, detail=f"Processing ({pct}%)…")
        pix = banner.grab()
        assert not pix.isNull() and pix.height() <= 96

    banner.finish_operation("Duplicate Scan Finished (100%)", "Ready for review")
    assert banner.btn_cancel.isHidden()
    assert not banner.btn_dismiss.isHidden()
    for mode in (ThemeMode.LIQUID, ThemeMode.LIGHT, ThemeMode.DARK):
        banner.set_theme_mode(mode)
        assert not banner.grab().isNull()
    banner.deleteLater()


# ---------------------------------------------------------------------------
# 2. Best Photo Visual Quality Scoring (Sharpness, Exposure, Eyes-Open & Burst Keeper)
# ---------------------------------------------------------------------------
def test_best_photo_quality_sharpness_exposure_eye_open_and_burst_keeper(tmp_path: Path) -> None:
    _ensure_qapp()

    # A. Sharp vs. Blurry vs. Overexposed quality scoring
    sharp_bgr = _make_detailed_scene_bgr()
    blurry_bgr = cv2.GaussianBlur(sharp_bgr, (25, 25), 9.0)
    overexp_bgr = np.clip(sharp_bgr.astype(np.int16) + 125, 0, 255).astype(np.uint8)

    q_sharp = analyze_bgr_quality(sharp_bgr, check_faces=False)
    q_blurry = analyze_bgr_quality(blurry_bgr, check_faces=False)
    q_overexp = analyze_bgr_quality(overexp_bgr, check_faces=False)

    assert q_sharp.sharpness_score > q_blurry.sharpness_score + 30.0
    assert q_sharp.overall_score > q_blurry.overall_score + 20.0
    assert any("Blurry" in b for b in q_blurry.quality_badges)
    assert q_sharp.exposure_score > q_overexp.exposure_score + 15.0
    assert any("Overexposed" in b for b in q_overexp.quality_badges)

    # B. Eye-Open vs. Closed/Blinking detection & group-photo Best Photo ranking
    open_ok, open_score = evaluate_eye_openness(_draw_synthetic_eye(open_eye=True))
    closed_ok, closed_score = evaluate_eye_openness(_draw_synthetic_eye(open_eye=False))
    assert open_ok is True and closed_ok is False
    assert open_score > closed_score + 0.25

    grp_open_bgr, specs_open = _make_group_portrait_bgr(right_person_blinking=False)
    grp_blink_bgr, specs_blink = _make_group_portrait_bgr(right_person_blinking=True)
    q_open_grp = analyze_bgr_quality(grp_open_bgr, face_boxes_with_eyes=specs_open)
    q_blink_grp = analyze_bgr_quality(grp_blink_bgr, face_boxes_with_eyes=specs_blink)

    assert q_open_grp.face_count == 2 and q_open_grp.eyes_open_count == 2 and q_open_grp.eyes_closed_count == 0
    assert q_blink_grp.face_count == 2 and q_blink_grp.eyes_open_count == 1 and q_blink_grp.eyes_closed_count == 1
    assert any("Eyes Open (2/2)" in b for b in q_open_grp.quality_badges)
    assert any("1 Blink" in b for b in q_blink_grp.quality_badges)

    sc_open = compute_keeper_score(
        width=1600, height=1200, size_bytes=800_000, extension=".jpg",
        exif_datetime="2025-07-14T12:00:00Z", gps_lat=None, fs_mtime_utc="2025-07-14T12:00:00Z",
        rel_path="burst_01.jpg", filename="burst_01.jpg", quality_metrics=q_open_grp,
    )
    sc_blink = compute_keeper_score(
        width=1600, height=1200, size_bytes=800_000, extension=".jpg",
        exif_datetime="2025-07-14T12:00:00Z", gps_lat=None, fs_mtime_utc="2025-07-14T12:00:00Z",
        rel_path="burst_02.jpg", filename="burst_02.jpg", quality_metrics=q_blink_grp,
    )
    assert sc_open > sc_blink + 25.0

    # C. End-to-end Burst Dedupe: Sharp JPEG vs. Blurry JPEG of identical resolution -> Sharp MUST win!
    drive = tmp_path / "BurstDrive"
    drive.mkdir()
    sharp_p = drive / "IMG_20250714_120001.jpg"
    blurry_p = drive / "IMG_20250714_120002.jpg"
    cv2.imwrite(str(sharp_p), sharp_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # Slightly blurred burst frame saved at Q=98 (so larger file size alone would pick wrong frame!)
    mild_blur = cv2.GaussianBlur(sharp_bgr, (15, 15), 4.5)
    cv2.imwrite(str(blurry_p), mild_blur, [cv2.IMWRITE_JPEG_QUALITY, 98])

    settings = AppSettings(db_path=tmp_path / "best_photo.db")
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        dedup = DeduplicationEngine(db, settings)
        summary = dedup.run_full_deduplication(scan_res.run_id, similarity_threshold=78.0)
        assert summary.visual_group_count == 1

        with db.read_cursor() as cur:
            rows = {
                str(r["filename"]): dict(r)
                for r in cur.execute(
                    "SELECT file_id, filename, is_keeper, keeper_score, quality_summary FROM files WHERE run_id = ?",
                    (scan_res.run_id,),
                ).fetchall()
            }
        assert int(rows["IMG_20250714_120001.jpg"]["is_keeper"]) == 1
        assert int(rows["IMG_20250714_120002.jpg"]["is_keeper"]) == 0
        assert rows["IMG_20250714_120001.jpg"]["quality_summary"]
        assert "Sharp" in str(rows["IMG_20250714_120001.jpg"]["quality_summary"])

        # Verify DedupeStudioView displays Best Photo quality card & still supports instant keeper override!
        view = DedupeStudioView(db, mode=ThemeMode.LIQUID, settings=settings)
        view.resize(1120, 720)
        view.load_run(scan_res.run_id)
        QCoreApplication.processEvents()
        assert len(view._member_cards) == 2
        assert not view.grab().isNull()

        # Instant user keeper override still works cleanly
        gid = view._current_group_id
        assert gid is not None
        dedup.set_group_keeper(scan_res.run_id, gid, int(rows["IMG_20250714_120002.jpg"]["file_id"]))
        with db.read_cursor() as cur:
            override_keeper = cur.execute(
                "SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?", (gid,)
            ).fetchone()[0]
        assert int(override_keeper) == int(rows["IMG_20250714_120002.jpg"]["file_id"])
        view.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()


# ---------------------------------------------------------------------------
# 3. Sharper Classification (Screenshots vs Illustrations vs Handwriting) & Manual Re-Tagging
# ---------------------------------------------------------------------------
def test_sharper_utility_classification_and_manual_retagging_persistence(tmp_path: Path) -> None:
    _ensure_qapp()

    # A. 1920x1080 vivid flat vector wallpaper (NO UI chrome/text) must NOT be misclassified as Screenshot!
    vec_1080 = tmp_path / "sunset_vector.png"
    v_img = Image.new("RGB", (1920, 1080), (18, 175, 240))
    vd = ImageDraw.Draw(v_img)
    vd.polygon([(960, 120), (1680, 960), (240, 960)], fill=(245, 72, 160))
    vd.ellipse([780, 360, 1140, 720], fill=(252, 212, 52))
    v_img.save(vec_1080, format="PNG")
    is_ss_vec, _ = deep_screenshot_check(
        vec_1080, filename=vec_1080.name, parent_rel_dir="", extension=".png",
        width=1920, height=1080, has_camera_exif=False,
    )
    assert is_ss_vec is False, "Vivid 1920x1080 vector illustration should NOT be classified as a Screenshot"

    # B. Handwritten notebook photographed on a dark wooden desk (outer margins dark, center paper + ink!)
    desk_nb = tmp_path / "IMG_desk_page.jpg"
    rng = np.random.default_rng(7)
    frame = np.zeros((760, 620, 3), dtype=np.uint8)
    # Dark brown wooden desk background across entire image
    frame[:, :, 0] = 58
    frame[:, :, 1] = 42
    frame[:, :, 2] = 30
    # Warm cream notebook sheet in center (covering ~52% of full frame, surrounded by dark desk!)
    frame[105:655, 85:535] = (232, 224, 204)
    pil_nb = Image.fromarray(frame, mode="RGB")
    dr_nb = ImageDraw.Draw(pil_nb)
    for row_idx, y0 in enumerate(range(145, 625, 48)):
        pts = [
            (x, int(y0 + 10.0 * math.sin((x + row_idx * 29) * 0.15) + 4.0 * math.cos(x * 0.29)))
            for x in range(115, 505, 8)
        ]
        dr_nb.line(pts, fill=(24, 38, 92), width=3)
    pil_nb.save(desk_nb, format="JPEG", quality=92)
    hw_score = compute_handwriting_ink_score(desk_nb)
    assert hw_score >= 0.62, f"Desk-framed notebook should be caught via center-ROI fallback (got {hw_score})"
    is_hw, _ = deep_handwriting_check(desk_nb, filename=desk_nb.name, parent_rel_dir="", extension=".jpg")
    assert is_hw is True

    # C. Manual Category Override & Re-Tagging in GalleryClassifier + GalleryView
    drive = tmp_path / "RetagDrive"
    drive.mkdir()
    # Filename has 'notebook' cue (would normally match HANDWRITING via SQL LIKE '%notebook%')
    pil_nb.save(drive / "notebook_handwriting_note.jpg", format="JPEG", quality=92)
    (drive / "scan_contract.pdf").write_bytes(b"%PDF-1.7 contract\n%%EOF")

    db = DatabaseManager(tmp_path / "retag.db")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "retag.db")).scan(drive)
        classifier = GalleryClassifier(db)
        classifier.classify_run_smart_collections(scan_res.run_id)

        # Initially classified as HANDWRITING due to 'notebook' filename cue
        hw_items = classifier.get_collection_items(scan_res.run_id, "HANDWRITING")
        assert len(hw_items) == 1
        fid = int(hw_items[0]["file_id"])

        # User manually re-tags it as ILLUSTRATIONS via GalleryView
        view = GalleryView(db, mode=ThemeMode.LIQUID)
        view.load_run(scan_res.run_id)
        assert _wait_until(lambda: view.loaded_item_count >= 1)

        view.reclassify_file(fid, "ILLUSTRATIONS")
        assert _wait_until(lambda: classifier.get_collection_count(scan_res.run_id, "ILLUSTRATIONS") == 1)
        assert classifier.get_collection_count(scan_res.run_id, "HANDWRITING") == 0

        # Re-running automatic Smart Collections scan MUST preserve the user's manual override!
        counts_after = classifier.classify_run_smart_collections(scan_res.run_id)
        assert counts_after["ILLUSTRATIONS"] == 1
        assert counts_after["HANDWRITING"] == 0
        assert classifier.get_collection_count(scan_res.run_id, "ILLUSTRATIONS") == 1
        assert classifier.get_collection_count(scan_res.run_id, "HANDWRITING") == 0

        # User can re-tag again to SCREENSHOT cleanly
        classifier.override_file_classification(fid, "SCREENSHOT")
        assert classifier.get_collection_count(scan_res.run_id, "SCREENSHOTS") == 1
        assert classifier.get_collection_count(scan_res.run_id, "ILLUSTRATIONS") == 0
        view.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()


# ---------------------------------------------------------------------------
# 4. Optional Non-Destructive 'Recover Deleted Files' Pre-Scan Workflow
# ---------------------------------------------------------------------------
def test_recover_deleted_files_non_destructive_and_workflow_ui(tmp_path: Path) -> None:
    _ensure_qapp()
    src_drive = tmp_path / "SourceVolume"
    rb_sid = src_drive / "$Recycle.Bin" / "S-1-5-21-123456789"
    found_dir = src_drive / "FOUND.000"
    rb_sid.mkdir(parents=True)
    found_dir.mkdir(parents=True)

    # 1. Realistic Windows Recycle Bin $I/$R pair (deleted photo)
    jpg_buf = tmp_path / "_sample.jpg"
    Image.new("RGB", (180, 120), (45, 130, 210)).save(jpg_buf, format="JPEG", quality=92)
    jpg_bytes = jpg_buf.read_bytes()
    (rb_sid / "$R99AABB.jpg").write_bytes(jpg_bytes)
    orig_fake_path = str(src_drive / "Vacation" / "lost_sunset.jpg")
    _write_win10_recycle_i_file(rb_sid / "$I99AABB.jpg", orig_fake_path, len(jpg_bytes))

    parsed_i = parse_windows_recycle_i_file(rb_sid / "$I99AABB.jpg")
    assert parsed_i is not None
    assert parsed_i.original_path == orig_fake_path
    assert parsed_i.original_size == len(jpg_bytes)

    # 2. Orphaned chkdsk .chk file containing a real PNG header
    png_buf = tmp_path / "_sample.png"
    Image.new("RGB", (120, 120), (240, 90, 120)).save(png_buf, format="PNG")
    png_bytes = png_buf.read_bytes()
    chk_path = found_dir / "FILE0001.chk"
    chk_path.write_bytes(png_bytes)
    assert identify_magic_extension(chk_path) == ".png"

    # 3. Synthetic raw disk image containing random garbage + contiguous JPEG + contiguous PDF
    pdf_bytes = b"%PDF-1.7\n" + (b"0123456789ABCDEF" * 40) + b"\n%%EOF"
    raw_img = tmp_path / "synthetic_unallocated.img"
    raw_img.write_bytes(b"\x00" * 2048 + jpg_bytes + b"\xAA" * 1024 + pdf_bytes + b"\x00" * 1024)

    engine = DeletedFileRecoveryEngine()

    # Safety guardrail: output folder MUST NOT be inside the scanned source folder!
    with pytest.raises(ValueError):
        engine.recover(src_drive, src_drive / "RecoveredInsideSource")

    # Run full safe recovery into a separate dedicated output directory
    out_dir = tmp_path / "DedicatedRecoveryOutput"
    progress_ticks: list[int] = []
    summary = engine.recover(
        src_drive,
        out_dir,
        enable_raw_carving=True,
        raw_image_path=raw_img,
        progress_callback=lambda cur, _tot, _msg: progress_ticks.append(cur),
    )

    assert summary.cancelled is False
    assert summary.total_recovered_files == 4  # 1 RecycleBin + 1 .chk PNG + 2 raw carved (JPG + PDF)
    assert summary.by_source["RECYCLE_BIN"] == 1
    assert summary.by_source["FRAGMENT_TRASH"] == 1
    assert summary.by_source["RAW_CARVED"] == 2
    assert summary.total_recovered_bytes >= len(jpg_bytes) + len(png_bytes) + len(pdf_bytes)
    assert any("TRIM" in note for note in summary.honest_limitations)
    assert any("overwritten" in note.lower() for note in summary.honest_limitations)

    # Verify recovered files exist in dedicated output & original source was NEVER mutated!
    assert (out_dir / "RecycleBin" / "lost_sunset.jpg").read_bytes() == jpg_bytes
    assert (out_dir / "Fragments_And_Trash" / "FILE0001.png").read_bytes() == png_bytes
    assert (rb_sid / "$R99AABB.jpg").exists() and (rb_sid / "$I99AABB.jpg").exists()
    assert chk_path.exists()

    # Verify Setup & Summary dialogs + MainWindow optional button & Scan/Dedupe handoff render cleanly
    setup_dlg = RecoverDeletedSetupDialog(str(src_drive), mode=ThemeMode.LIQUID)
    assert not setup_dlg.grab().isNull()
    setup_dlg.deleteLater()

    sum_dlg = RecoverDeletedSummaryDialog(summary, mode=ThemeMode.LIQUID)
    assert hasattr(sum_dlg, "btn_scan_dedupe")
    assert not sum_dlg.grab().isNull()
    sum_dlg.deleteLater()

    db = DatabaseManager(tmp_path / "recovery_ui.db")
    db.initialize()
    try:
        win = MitoDAMMainWindow(db, AppSettings(db_path=tmp_path / "recovery_ui.db"), preloaded_drives=[])
        assert hasattr(win.drives_home_view, "btn_recover_deleted")
        assert hasattr(win.dashboard_view, "btn_recover_deleted")

        # Verify handoff from recovered folder -> Scan -> Find Duplicates finds the exact dup JPG!
        win._handoff_recovered_folder_to_scan_and_dedupe(str(out_dir))
        assert _wait_until(
            lambda: not win._scan_in_progress and not win._dedupe_in_progress and win.dedupe_view.group_model.rowCount() >= 1,
            timeout_sec=15.0,
        )
        assert win.dedupe_view.group_model.rowCount() >= 1
        win.close()
        win.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()
