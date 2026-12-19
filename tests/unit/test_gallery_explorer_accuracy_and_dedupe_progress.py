"""Comprehensive verification tests for all 6 MitoDAM usability, accuracy, performance & layout fixes."""

from __future__ import annotations

import math
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from mitodam.config import AppSettings, FileCategory, categorize_extension
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.handwriting_detector import compute_handwriting_ink_score, deep_handwriting_check
from mitodam.db.connection import DatabaseManager
from mitodam.ui.main_window import MitoDAMMainWindow
from mitodam.ui.theme.tokens import ThemeMode
from mitodam.ui.views.folders_view import FoldersView
from mitodam.ui.views.gallery_view import GalleryView
from mitodam.ui.widgets.async_loader import (
    classify_file_health,
    decode_visual_thumbnail,
    drain_async_pools,
    format_extension_category_badge,
)
from mitodam.ui.widgets.stage_progress import StageProgressBanner
from mitodam.ui.widgets.storage_donut import StorageDonutChart
from mitodam.workers.pipeline_runner import DedupeOnlyWorker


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


def _create_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"
        for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))


def _create_minimal_mp4(path: Path) -> bool:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (160, 120))
    if not writer.isOpened():
        return False
    try:
        for i in range(15):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            frame[:, :] = (40 + i * 8, 90, 180 - i * 4)
            cv2.circle(frame, (30 + i * 6, 60), 22, (240, 220, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 1024


# ---------------------------------------------------------------------------
# 1. Zero Artificial 100-Item Cap in Gallery & Smart Collections
# ---------------------------------------------------------------------------
def test_gallery_shows_all_items_over_100_via_batched_loading(tmp_path: Path) -> None:
    _ensure_qapp()
    drive = tmp_path / "LargeScreenshotsDrive"
    ss_dir = drive / "Screenshots"
    ss_dir.mkdir(parents=True)

    # Create 260 real screenshot PNG files (well above the old 100-item cutoff!)
    base_img = Image.new("RGB", (64, 64), (242, 245, 250))
    ImageDraw.Draw(base_img).rectangle([0, 0, 64, 12], fill=(20, 30, 48))
    buf_path = tmp_path / "_template_ss.png"
    base_img.save(buf_path, format="PNG")
    png_bytes = buf_path.read_bytes()

    total_created = 260
    for i in range(total_created):
        (ss_dir / f"Screenshot_20250714_{i:04d}.png").write_bytes(png_bytes)

    db = DatabaseManager(tmp_path / "gallery_260.db")
    db.initialize()
    try:
        res = DriveScanner(db, AppSettings(db_path=tmp_path / "gallery_260.db")).scan(drive)
        assert res.files_indexed == total_created

        classifier = GalleryClassifier(db)
        assert classifier.get_collection_count(res.run_id, "SCREENSHOTS") == total_created
        page1 = classifier.get_collection_items(res.run_id, "SCREENSHOTS", limit=120, offset=0)
        page2 = classifier.get_collection_items(res.run_id, "SCREENSHOTS", limit=120, offset=120)
        page3 = classifier.get_collection_items(res.run_id, "SCREENSHOTS", limit=120, offset=240)
        assert len(page1) == 120
        assert len(page2) == 120
        assert len(page3) == 20
        assert len({r["file_id"] for r in (*page1, *page2, *page3)}) == total_created

        # Verify GalleryView UI loads first 120, then Load More -> 240, then Load All -> all 260!
        view = GalleryView(db, mode=ThemeMode.LIQUID)
        view.resize(1200, 800)
        view.load_run(res.run_id)
        assert _wait_until(lambda: view.total_matching_count == total_created and view.loaded_item_count == 120)

        view._select_collection("SCREENSHOTS")
        assert _wait_until(lambda: view.loaded_item_count == 120 and view.total_matching_count == total_created)
        assert not view._pager_row.isHidden()

        view.load_more_items()
        assert _wait_until(lambda: view.loaded_item_count == 240)

        view.load_all_items()
        assert _wait_until(lambda: view.loaded_item_count == total_created and view.visible_tile_count == total_created)
        assert view._pager_row.isHidden()
        assert "260" in view._lbl_grid_hdr.text()
        view.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()


# ---------------------------------------------------------------------------
# 2. Explorer-Style Folder Browsing + Unlimited Paged Folder Files + Hide 0 B
# ---------------------------------------------------------------------------
def test_explorer_folder_navigation_history_breadcrumbs_and_paging(tmp_path: Path) -> None:
    _ensure_qapp()
    root_dir = tmp_path / "ExplorerScope"
    sub_a = root_dir / "Trips"
    deep_b = sub_a / "Goa_2025"
    sub_c = root_dir / "WorkDocs"
    deep_b.mkdir(parents=True)
    sub_c.mkdir(parents=True)

    # Put 135 real text notes + 1 empty 0 B file inside Goa_2025 (exceeds old 140/120 caps!)
    for i in range(135):
        (deep_b / f"note_{i:03d}.txt").write_text(f"Trip diary entry #{i}", encoding="utf-8")
    (deep_b / "broken_zero.jpg").write_bytes(b"")
    (sub_c / "report.txt").write_text("Quarterly summary", encoding="utf-8")

    db = DatabaseManager(tmp_path / "explorer.db")
    db.initialize()
    try:
        view = FoldersView(db, mode=ThemeMode.LIQUID)
        view.resize(1200, 780)
        view.open_drive(str(root_dir), run_id=None)

        # Root shows both subfolders in left list and as Explorer tiles
        assert _wait_until(lambda: len(view._live_subfolders) == 2 and len(view._folder_cards) == 2)
        assert {f.name for f in view._live_subfolders} == {"Trips", "WorkDocs"}

        # Drill down: Root -> Trips -> Goa_2025
        view.navigate_to(str(sub_a), push_history=True)
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(sub_a)) and len(view._live_subfolders) == 1)
        assert view.btn_back.isEnabled()
        assert view.btn_up.isEnabled()

        view.navigate_to(str(deep_b), push_history=True)
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(deep_b)) and len(view._all_live_files) == 136)
        # Breadcrumbs reflect Root > Trips > Goa_2025
        assert [p.text() for p in view._breadcrumb_pills] == ["ExplorerScope", "Trips", "Goa_2025"]

        # Paging loads first 120 files, then Load All renders all 136 (zero 140 cap!)
        assert view._rendered_live_offset == 120
        assert not view._pager_row.isHidden()
        view.load_all_files()
        assert view._rendered_live_offset == 136
        assert view.visible_tile_count == 136

        # Hide 0 B / Broken toggle hides the 0-byte empty JPEG cleanly
        assert not view.btn_hide_broken.isHidden()
        view._toggle_hide_broken()
        assert view.visible_tile_count == 135

        # Test Back -> Forward -> Up -> Root
        view.go_back()
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(sub_a)))
        assert view.btn_forward.isEnabled()

        view.go_forward()
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(deep_b)))

        view.go_up_directory()
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(sub_a)))

        view.go_drive_root()
        assert _wait_until(lambda: os.path.normcase(view.current_directory) == os.path.normcase(str(root_dir)))
        view.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()


# ---------------------------------------------------------------------------
# 3. Real Visual Thumbnails (Images, Videos, PDF, DOCX, TXT) & 0 B / Broken Health
# ---------------------------------------------------------------------------
def test_real_thumbnails_and_zero_byte_corrupt_detection(tmp_path: Path) -> None:
    _ensure_qapp()

    # Valid assets
    jpg_p = tmp_path / "photo.jpg"
    img = Image.new("RGB", (320, 240), (65, 130, 210))
    ImageDraw.Draw(img).ellipse([80, 40, 240, 200], fill=(240, 190, 60))
    img.save(jpg_p, format="JPEG", quality=92)

    png_p = tmp_path / "shot.png"
    img.save(png_p, format="PNG")

    txt_p = tmp_path / "summary.txt"
    txt_p.write_text("Project Plan\nLine 1: Finish MitoDAM previews\nLine 2: Verify PDF & DOCX", encoding="utf-8")

    docx_p = tmp_path / "contract.docx"
    _create_minimal_docx(docx_p, ["Service Agreement 2025", "Section 1: Deliverables and timeline."])

    pdf_p = tmp_path / "statement.pdf"
    pdf_p.write_bytes(
        b"%PDF-1.7\n1 0 obj << /Title (Annual Statement 2025) /Count 4 >> endobj\n"
        b"BT (Account Balance Summary) Tj ET\n%%EOF\n"
    )

    mp4_p = tmp_path / "clip.mp4"
    created_mp4 = _create_minimal_mp4(mp4_p)

    # Broken / 0 B assets
    empty_jpg = tmp_path / "empty_0b.jpg"
    empty_jpg.write_bytes(b"")
    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"NOT_A_PDF_GARBAGE_BYTES_0123456789")
    tiny_jpg = tmp_path / "truncated.jpg"
    tiny_jpg.write_bytes(b"fake_jpg_header_12345")

    # Health classification assertions
    assert classify_file_health(str(jpg_p), jpg_p.stat().st_size, ".jpg") == (True, "OK")
    assert classify_file_health(str(txt_p), txt_p.stat().st_size, ".txt") == (True, "OK")
    assert classify_file_health(str(docx_p), docx_p.stat().st_size, ".docx") == (True, "OK")
    assert classify_file_health(str(pdf_p), pdf_p.stat().st_size, ".pdf") == (True, "OK")
    assert classify_file_health(str(empty_jpg), 0, ".jpg") == (False, "EMPTY_0B")
    assert classify_file_health(str(corrupt_pdf), corrupt_pdf.stat().st_size, ".pdf") == (False, "TINY_OR_BROKEN")
    assert classify_file_health(str(tiny_jpg), tiny_jpg.stat().st_size, ".jpg") == (False, "TINY_OR_BROKEN")

    # Real thumbnail decoding assertions
    for asset in (jpg_p, png_p, txt_p, docx_p, pdf_p):
        qimg = decode_visual_thumbnail(str(asset), 160, 100)
        assert not qimg.isNull(), f"Expected real visual preview for {asset.name}"
        assert qimg.width() > 0 and qimg.height() > 0

    if created_mp4:
        vq = decode_visual_thumbnail(str(mp4_p), 160, 100)
        assert not vq.isNull(), "Expected real video frame thumbnail for .mp4"

    # Empty & corrupt files produce null QImage so warning placeholder renders cleanly
    assert decode_visual_thumbnail(str(empty_jpg), 160, 100).isNull()
    assert decode_visual_thumbnail(str(corrupt_pdf), 160, 100).isNull()


# ---------------------------------------------------------------------------
# 4. Category Misclassification Fixes (JSON, Illustrations vs People, Handwriting)
# ---------------------------------------------------------------------------
def test_json_excluded_from_documents_and_illustrations_vs_people_and_handwriting(tmp_path: Path) -> None:
    # A. Extension categorization: JSON / XML / YAML / LOG must NEVER be DOCUMENT
    for ext in (".json", ".xml", ".yaml", ".yml", ".log", ".ini", ".cfg"):
        assert categorize_extension(ext) == FileCategory.OTHER
    for ext in (".pdf", ".docx", ".txt", ".xlsx", ".pptx", ".md"):
        assert categorize_extension(ext) == FileCategory.DOCUMENT

    assert format_extension_category_badge("config.json", FileCategory.OTHER.value) == "JSON · Data"
    assert format_extension_category_badge("invoice.pdf", FileCategory.DOCUMENT.value) == "PDF · Document"
    assert format_extension_category_badge("empty.jpg", FileCategory.PHOTO.value, "EMPTY_0B") == "⚠ 0 B Empty"

    drive = tmp_path / "AccuracyDrive"
    # Folder named "Party" previously triggered the SQL `%art%` bug into ILLUSTRATIONS!
    (drive / "Party").mkdir(parents=True)
    (drive / "DataFiles").mkdir(parents=True)
    (drive / "Docs").mkdir(parents=True)
    (drive / "Artwork").mkdir(parents=True)
    (drive / "Notebook").mkdir(parents=True)

    # 1. JSON & XML config files (must NEVER appear in Documents)
    (drive / "DataFiles" / "export_metadata.json").write_text('{"album": "2025"}', encoding="utf-8")
    (drive / "DataFiles" / "app_config.xml").write_text("<cfg><k>v</k></cfg>", encoding="utf-8")

    # 2. Real Documents
    (drive / "Docs" / "tax_return_2025.pdf").write_bytes(b"%PDF-1.7\n1 0 obj << /Title (Tax Return) >> endobj\n%%EOF")
    _create_minimal_docx(drive / "Docs" / "proposal.docx", ["Proposal", "Details"])

    # 3. Warm skin-tone photographic portrait inside `Party/` (must NOT be classified as Illustration!)
    rng = np.random.default_rng(42)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    portrait = np.zeros((h, w, 3), dtype=np.uint8)
    # Continuous photographic background gradient + noise
    portrait[:, :, 0] = np.clip(95 + 65 * (xx / w) + rng.normal(0, 6, (h, w)), 0, 255).astype(np.uint8)
    portrait[:, :, 1] = np.clip(115 + 50 * (yy / h) + rng.normal(0, 6, (h, w)), 0, 255).astype(np.uint8)
    portrait[:, :, 2] = np.clip(130 + 45 * ((w - xx) / w) + rng.normal(0, 6, (h, w)), 0, 255).astype(np.uint8)
    # Warm natural skin-tone face/torso region with realistic lighting shading
    mask_face = ((xx - 320) / 140) ** 2 + ((yy - 230) / 170) ** 2 <= 1.0
    shade = np.clip(1.0 - 0.25 * (((xx - 290) / 160) ** 2 + ((yy - 200) / 190) ** 2), 0.55, 1.05)
    portrait[mask_face, 0] = np.clip(218 * shade[mask_face] + rng.normal(0, 4, int(mask_face.sum())), 0, 255).astype(np.uint8)
    portrait[mask_face, 1] = np.clip(165 * shade[mask_face] + rng.normal(0, 4, int(mask_face.sum())), 0, 255).astype(np.uint8)
    portrait[mask_face, 2] = np.clip(138 * shade[mask_face] + rng.normal(0, 4, int(mask_face.sum())), 0, 255).astype(np.uint8)
    Image.fromarray(portrait, mode="RGB").save(drive / "Party" / "IMG_family_party_001.jpg", format="JPEG", quality=92)

    # 4. True flat digital vector illustration (SHOULD be classified as Illustrations!)
    vec = Image.new("RGB", (600, 600), (22, 192, 245))
    d_vec = ImageDraw.Draw(vec)
    d_vec.polygon([(300, 50), (540, 510), (60, 510)], fill=(246, 65, 165))
    d_vec.ellipse([210, 220, 390, 400], fill=(252, 214, 48))
    vec.save(drive / "Artwork" / "flat_graphic_illustration.png", format="PNG")

    # 5. Realistic warm-lit, shaded, ruled notebook handwritten page (NO "handwriting" token in filename!)
    nb_h, nb_w = 800, 600
    ny, nx = np.mgrid[0:nb_h, 0:nb_w].astype(np.float32)
    # Warm indoor cream paper with realistic lighting falloff across the page
    lighting = 1.0 - 0.22 * (nx / nb_w) - 0.12 * (ny / nb_h)
    paper = np.zeros((nb_h, nb_w, 3), dtype=np.uint8)
    paper[:, :, 0] = np.clip(236 * lighting + rng.normal(0, 2.5, (nb_h, nb_w)), 0, 255).astype(np.uint8)
    paper[:, :, 1] = np.clip(226 * lighting + rng.normal(0, 2.5, (nb_h, nb_w)), 0, 255).astype(np.uint8)
    paper[:, :, 2] = np.clip(202 * lighting + rng.normal(0, 2.5, (nb_h, nb_w)), 0, 255).astype(np.uint8)
    # Subtle faint blue horizontal ruled notebook lines
    for y_rule in range(80, nb_h - 40, 44):
        paper[y_rule : y_rule + 1, 24 : nb_w - 24] = np.clip(paper[y_rule : y_rule + 1, 24 : nb_w - 24].astype(np.int16) - 18, 0, 255).astype(np.uint8)
    # Draw natural wavy cursive/diagonal handwritten pen ink lines across the page
    nb_pil = Image.fromarray(paper, mode="RGB")
    nb_draw = ImageDraw.Draw(nb_pil)
    for row_idx, y0 in enumerate(range(100, nb_h - 80, 52)):
        pts = []
        for x_step in range(45, nb_w - 45, 9):
            wave = 11.0 * math.sin((x_step + row_idx * 37) * 0.14) + 5.0 * math.cos(x_step * 0.31)
            pts.append((x_step, int(y0 + wave)))
        nb_draw.line(pts, fill=(28, 42, 92), width=3)
    hw_path = drive / "Notebook" / "IMG_20250714_193000.jpg"
    nb_pil.save(hw_path, format="JPEG", quality=92)

    # Direct detector verification on the warm shaded lined notebook photo
    score = compute_handwriting_ink_score(hw_path)
    assert score >= 0.62, f"Expected warm shaded ruled handwriting score >= 0.62, got {score}"
    is_hw, hw_reason = deep_handwriting_check(hw_path, filename=hw_path.name, parent_rel_dir="Notebook", extension=".jpg")
    assert is_hw, f"Expected warm shaded notebook image to be detected as HANDWRITING (score={score})"

    db = DatabaseManager(tmp_path / "accuracy.db")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "accuracy.db")).scan(drive)
        classifier = GalleryClassifier(db)
        counts = classifier.classify_run_smart_collections(scan_res.run_id)

        # Gallery is media-only (v0.3.2): PDF/DOCX never Gallery tiles.
        doc_names = {r["filename"] for r in classifier.get_collection_items(scan_res.run_id, "DOCUMENTS")}
        assert "tax_return_2025.pdf" not in doc_names
        assert "proposal.docx" not in doc_names
        assert "export_metadata.json" not in doc_names
        assert "app_config.xml" not in doc_names

        # Illustrations must contain the flat vector artwork and NEVER the Party portrait photo!
        ill_names = {r["filename"] for r in classifier.get_collection_items(scan_res.run_id, "ILLUSTRATIONS")}
        assert "flat_graphic_illustration.png" in ill_names
        assert "IMG_family_party_001.jpg" not in ill_names

        # Handwriting must include our warm-lit shaded notebook page!
        hw_names = {r["filename"] for r in classifier.get_collection_items(scan_res.run_id, "HANDWRITING")}
        assert "IMG_20250714_193000.jpg" in hw_names
        assert counts["HANDWRITING"] >= 1
    finally:
        drain_async_pools(3000)
        db.close_all()


# ---------------------------------------------------------------------------
# 5. Dedupe 2% Stall Fix, Smooth Progress, Cancellation & Bounded Glass Layout
# ---------------------------------------------------------------------------
def test_dedupe_smooth_progress_cancellation_and_bounded_layout(tmp_path: Path) -> None:
    _ensure_qapp()
    drive = tmp_path / "DedupeSmoothDrive"
    drive.mkdir()

    # Create 40 diverse photos + 1 exact byte dup + 1 exact pixel dup (PNG vs BMP)
    rng = np.random.default_rng(123)
    for i in range(38):
        arr = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        # Distinct dominant band per image so they remain distinct
        arr[:40, :, i % 3] = (i * 19) % 255
        Image.fromarray(arr, mode="RGB").save(drive / f"unique_{i:03d}.jpg", format="JPEG", quality=88)

    # Exact byte duplicate pair
    raw_bytes = (drive / "unique_000.jpg").read_bytes()
    (drive / "exact_byte_copy.jpg").write_bytes(raw_bytes)

    # Exact pixel duplicate across PNG & BMP
    px_arr = rng.integers(20, 230, size=(128, 128, 3), dtype=np.uint8)
    Image.fromarray(px_arr, mode="RGB").save(drive / "pixel_orig.png", format="PNG")
    Image.fromarray(px_arr, mode="RGB").save(drive / "pixel_resave.bmp", format="BMP")

    settings = AppSettings(db_path=tmp_path / "smooth_dedupe.db")
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.files_indexed == 41

        # A. Run DedupeOnlyWorker and verify smooth progress >2% -> 100% with ZERO lifecycle words!
        progress_events: list[tuple[str, int]] = []
        completed_holder: list[object] = []
        failed_holder: list[str] = []

        worker = DedupeOnlyWorker(db, settings, scan_res.run_id)
        worker.statusChanged.connect(lambda msg, cur, _tot: progress_events.append((msg, cur)))
        worker.completed.connect(lambda res: completed_holder.append(res))
        worker.failed.connect(lambda err: failed_holder.append(err))
        worker.start()

        assert _wait_until(lambda: bool(completed_holder) or bool(failed_holder), timeout_sec=25.0)
        worker.wait(3000)
        assert not failed_holder, f"DedupeOnlyWorker failed: {failed_holder}"
        assert len(completed_holder) == 1

        pcts = [pct for _m, pct in progress_events]
        assert any(2 < p < 100 for p in pcts), f"Expected intermediate progress ticks between 2% and 100%, got: {pcts}"
        assert max(pcts) == 100

        # Ensure ZERO forbidden literal lifecycle words appear anywhere in progress messages
        forbidden = ("infant", "middle-aged", "old age", "increasingly calm")
        for msg, _p in progress_events:
            low = msg.lower()
            for word in forbidden:
                assert word not in low, f"Forbidden lifecycle word '{word}' found in '{msg}'"

        summary = completed_holder[0]
        assert summary.exact_byte_group_count >= 1  # type: ignore[attr-defined]
        assert summary.exact_pixel_group_count >= 1  # type: ignore[attr-defined]

        # B. Test responsive cancellation on a second run
        scan_res2 = DriveScanner(db, settings).scan(drive)
        cancelled_flag: list[bool] = []
        worker2 = DedupeOnlyWorker(db, settings, scan_res2.run_id)
        worker2.cancelled.connect(lambda: cancelled_flag.append(True))
        worker2.request_cancel()
        worker2.start()
        assert _wait_until(lambda: bool(cancelled_flag) or not worker2.isRunning(), timeout_sec=5.0)
        worker2.wait(3000)
        assert cancelled_flag == [True]

        # C. Bounded layout & zero-clipping smoke check at minimum window size (1080x720)
        win = MitoDAMMainWindow(db, settings, preloaded_drives=[])
        win.resize(1080, 720)
        win.stage_progress.start_operation(
            "Finding Duplicates — Very Long Folder Path C:\\Users\\Test\\Photos\\2025\\Summer\\Vacation\\Subfolder\\Extra",
            "Checking file sizes & exact byte signatures across 25,400 items inside a deeply nested folder path…",
            dedupe_visual_track=True,
            initial_percent=42.0,
        )
        assert not win.stage_progress.btn_cancel.isHidden()
        assert win.stage_progress.btn_dismiss.isHidden()
        pix_banner = win.stage_progress.grab()
        assert not pix_banner.isNull() and pix_banner.width() > 0

        win.stage_progress.finish_operation("Duplicate Scan Finished (100%)", "12 clusters found")
        assert win.stage_progress.btn_cancel.isHidden()
        assert not win.stage_progress.btn_dismiss.isHidden()

        # StorageDonutChart renders cleanly even at compact 270x270 minimum size with long numbers
        donut = StorageDonutChart(mode=ThemeMode.LIQUID)
        donut.resize(270, 270)
        donut.set_data({"PHOTO": 1_850_000_000_000, "VIDEO": 650_000_000_000}, {"PHOTO": 182400, "VIDEO": 14200})
        pix_donut = donut.grab()
        assert not pix_donut.isNull() and pix_donut.width() == 270

        # DashboardView renders cleanly at 1080x720 with 2-column legend and non-clipping actions
        win.dashboard_view.resize(1040, 620)
        pix_dash = win.dashboard_view.grab()
        assert not pix_dash.isNull()

        win.close()
        win.deleteLater()
        donut.deleteLater()
    finally:
        drain_async_pools(3000)
        db.close_all()
