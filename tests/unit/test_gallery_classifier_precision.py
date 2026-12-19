"""Precision regression tests — Build 2026-12-12 classifier fix.

The user's v0.2.0 test was a NEGATIVE CONTROL: he scanned C:\\ knowing it
has no photos, no passports, no handwriting — so the correct result is
zero images, a couple of documents, no handwriting, no passports. The app
failed it: 1,100 "passports" were LICENSE.md/.txt files from Python
packages, 145 "handwriting" were .py/.qml source files, and
Documents/Imports/Illustrations were all inflated. Every test here pins
one of those failures so it can never come back. Classification correctness
gates everything: Stage 1 failing means there is no point going to
Stage 2 (duplicates).

Sandbox note: cv2 is not installed in this Linux sandbox, so the ink
scorer (compute_handwriting_ink_score) always returns 0.0 here. The
handwriting tests below therefore cover the filename-cue path (an image
whose name says "handwriting"), which is what runs in the sandbox; the
ink-score path is exercised on Windows where OpenCV is bundled.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mitodam.config import AppSettings, FileCategory
from mitodam.core.file_recognition import recognize_category
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.organizer import OfflineGazetteer
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.workers.vision_embedder import (
    VisionEmbeddingEngine,
    get_cached_accelerator_info,
)

_FAKE_PDF = b"%PDF-1.7 total $8.50"
_FAKE_OFFICE = b"PK\x03\x04" + b"\x00" * 64


def _paper_with_strokes(path: Path) -> None:
    """White paper with dark diagonal pen strokes (a handwritten note)."""
    img = Image.new("RGB", (600, 800), (250, 250, 246))
    draw = ImageDraw.Draw(img)
    draw.line([(40, 120), (540, 260), (120, 420), (500, 580)], fill=(20, 35, 95), width=6)
    draw.line([(60, 180), (520, 320), (140, 480), (480, 640)], fill=(30, 30, 30), width=5)
    img.save(path, format="PNG")


def _bright_landscape(path: Path) -> None:
    """Bright landscape photo — card-shaped, but NOT a passport."""
    img = Image.new("RGB", (640, 400), (90, 160, 220))
    ImageDraw.Draw(img).rectangle([0, 300, 640, 400], fill=(240, 220, 120))
    img.save(path, format="JPEG")


def _scan_and_classify(tmp_path: Path, files: dict[str, bytes | None]) -> dict[str, object]:
    """Build a fake drive, scan it, classify it, return counts + DB facts.

    ``files`` maps a relative path to file bytes, or None to auto-build a
    real image from the extension (.jpg/.png) / a text stub otherwise.
    """
    drive = tmp_path / "Drive"
    for rel, content in files.items():
        target = drive / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if content is not None:
            target.write_bytes(content)
        elif target.suffix.lower() in (".jpg", ".jpeg"):
            _bright_landscape(target)
        elif target.suffix.lower() == ".png":
            _paper_with_strokes(target)
        else:
            target.write_text(f"# stub for {rel}\n", encoding="utf-8")

    db = DatabaseManager(tmp_path / "db.sqlite")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "db.sqlite")).scan(drive)
        classifier = GalleryClassifier(db, gazetteer=OfflineGazetteer(tmp_path / "gaz.sqlite"))
        counts = classifier.classify_run_smart_collections(scan_res.run_id)
        with db.read_cursor() as cur:
            photo_rows = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND category = 'PHOTO'",
                (scan_res.run_id,),
            ).fetchone()[0]
            total_rows = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ?", (scan_res.run_id,)
            ).fetchone()[0]
            filenames = {
                row[0]
                for row in cur.execute(
                    "SELECT filename FROM files WHERE run_id = ?", (scan_res.run_id,)
                ).fetchall()
            }
        return {
            "counts": counts,
            "photo_rows": photo_rows,
            "total_rows": total_rows,
            "filenames": filenames,
            "run_id": scan_res.run_id,
        }
    finally:
        db.close_all()


def test_license_files_are_not_passports(tmp_path: Path) -> None:
    """v0.2.0: 1,100 LICENSE.md/.txt files counted as Passports/IDs."""
    result = _scan_and_classify(
        tmp_path,
        {
            "LICENSE.md": b"# MIT License\n",
            "LICENSE.txt": b"MIT License\n",
            "LICENSE": b"MIT License\n",
            "docs/LICENSE.md": b"# License\n",
            "packages/requests/LICENSE.txt": b"Apache License\n",
        },
    )
    counts = result["counts"]
    assert counts["PASSPORT_ID"] == 0


def test_code_files_are_not_handwriting(tmp_path: Path) -> None:
    """v0.2.0: 145 .py/.qml files counted as Handwriting."""
    result = _scan_and_classify(
        tmp_path,
        {
            "src/notebooks_v2_client.py": b"class NotebooksClient: pass\n",
            "src/resources.py": b"RESOURCES = {}\n",
            "src/__init__.py": b"",
            "src/HandwritingModeKey.qml": b"import QtQuick\n",
            "src/notebook_utils.js": b"// utils\n",
            "src/syntax_notes.py": b"# tax notes\n",
        },
    )
    assert result["counts"]["HANDWRITING"] == 0


def test_real_passport_image_is_tagged(tmp_path: Path) -> None:
    """A real image whose name says 'passport' IS a passport."""
    result = _scan_and_classify(
        tmp_path,
        {
            "photos/passport.jpg": None,
            "photos/beach.jpg": None,
        },
    )
    assert result["counts"]["PASSPORT_ID"] == 1


def test_company_card_and_video_card_images_are_not_passports(tmp_path: Path) -> None:
    """'%pan%card%' / '%id%card%' SQL LIKEs matched company_card / video_card."""
    result = _scan_and_classify(
        tmp_path,
        {
            "photos/company_card.png": None,
            "photos/video_card.png": None,
        },
    )
    assert result["counts"]["PASSPORT_ID"] == 0


def test_real_handwritten_note_image_is_tagged(tmp_path: Path) -> None:
    """A real handwritten-note image IS tagged as handwriting."""
    result = _scan_and_classify(
        tmp_path,
        {"Notes/handwriting_note_scan.png": None},
    )
    assert result["counts"]["HANDWRITING"] >= 1


def test_real_documents_are_documents(tmp_path: Path) -> None:
    """The user's real documents: .pdf/.docx/.xlsx/.pptx only."""
    result = _scan_and_classify(
        tmp_path,
        {
            "docs/report.pdf": _FAKE_PDF,
            "docs/contract.docx": _FAKE_OFFICE,
            "docs/budget.xlsx": _FAKE_OFFICE,
            "docs/slides.pptx": _FAKE_OFFICE,
        },
    )
    assert result["counts"]["DOCUMENTS"] == 4


def test_code_files_are_not_documents(tmp_path: Path) -> None:
    """.py/.qml/.json/.lock files are code/config, never Documents."""
    result = _scan_and_classify(
        tmp_path,
        {
            "src/app.py": b"print('hi')\n",
            "src/ui.qml": b"import QtQuick\n",
            "config.json": b"{}\n",
            "package-lock.json": b"{}\n",
            "data.lock": b"locked\n",
        },
    )
    assert result["counts"]["DOCUMENTS"] == 0


def test_substring_receipt_traps_are_not_receipts(tmp_path: Path) -> None:
    """'tax' in syntax, 'pos' in posters, 'order' in borders/order_form."""
    result = _scan_and_classify(
        tmp_path,
        {
            "src/syntax_notes.py": b"# syntax and tax notes\n",
            "photos/posters.jpg": None,
            "photos/borders.png": None,
            "docs/order_form.pdf": _FAKE_PDF,
        },
    )
    assert result["counts"]["RECEIPTS"] == 0


def test_bright_landscape_without_passport_cue_is_not_passport(tmp_path: Path) -> None:
    """The image-shape passport path (2b) must require a filename cue."""
    result = _scan_and_classify(tmp_path, {"photos/beach_holiday.jpg": None})
    assert result["counts"]["PASSPORT_ID"] == 0


def test_imports_only_from_genuine_media_folders(tmp_path: Path) -> None:
    """'important' is not 'import'; a .py in an 'imports' folder is not media."""
    result = _scan_and_classify(
        tmp_path,
        {
            "imports/old_script.py": b"print(1)\n",
            "important_notes/photo.jpg": None,
            "Downloads/vacation.jpg": None,
        },
    )
    assert result["counts"]["IMPORTS"] == 1


def test_negative_control_code_only_folder(tmp_path: Path) -> None:
    """The user's C:\\ negative control, in miniature — scan EVERYTHING.

    User instruction 2026-12-12: do NOT exclude system/local files. The
    software must scan Windows/AppData/node_modules/site-packages trees
    and be intelligent enough to detect there are no photos, passports,
    handwriting or receipts in them by understanding the files. So every
    file below must BE in the inventory, and still classify as zero.
    """
    files = {
        "LICENSE.md": b"# MIT License\n",
        "LICENSE.txt": b"MIT License\n",
        "src/notebooks_v2_client.py": b"class NotebooksClient: pass\n",
        "src/resources.py": b"RESOURCES = {}\n",
        "src/__init__.py": b"",
        "src/HandwritingModeKey.qml": b"import QtQuick\n",
        "config.json": b"{}\n",
        "package-lock.json": b"{}\n",
        "node_modules/pkg/index.js": b"// pkg\n",
        "node_modules/pkg/LICENSE": b"MIT License\n",
        "AppData/Local/app/data.db": b"\x00\x00\x00\x00",
        "AppData/Local/Programs/app/resources.py": b"X = 1\n",
        "site-packages/requests/LICENSE.txt": b"Apache License\n",
        "site-packages/requests/notebooks_v2_client.py": b"class C: pass\n",
        ".venv/Lib/site-packages/pkg/__init__.py": b"",
        "Windows/System32/kernel32.dll": b"MZ" + b"\x00" * 64,
        "Windows/System32/drivers/etc/hosts": b"127.0.0.1 localhost\n",
        "Program Files/App/app.exe": b"MZ" + b"\x00" * 64,
        "Program Files/App/LICENSE.txt": b"MIT License\n",
    }
    result = _scan_and_classify(tmp_path, files)
    counts = result["counts"]
    assert counts["PASSPORT_ID"] == 0
    assert counts["HANDWRITING"] == 0
    assert counts["RECEIPTS"] == 0
    assert counts["ILLUSTRATIONS"] == 0
    assert result["photo_rows"] == 0
    # Nothing was skipped: every system/code file is in the inventory.
    assert result["total_rows"] == len(files)
    filenames = result["filenames"]
    for name in ("index.js", "data.db", "kernel32.dll", "app.exe", "hosts"):
        assert name in filenames


def test_real_media_inside_system_tree_is_detected(tmp_path: Path) -> None:
    """Scanning everything cuts both ways: a real photo/document that
    happens to live inside a system-like tree IS detected — proving
    nothing is skipped, and the zeros above come from understanding
    the files, not from avoiding the folders."""
    result = _scan_and_classify(
        tmp_path,
        {
            "Windows/Web/Wallpaper/beach.jpg": None,
            "AppData/Local/app/report.pdf": _FAKE_PDF,
            "node_modules/pkg/logo.png": None,
            "Windows/System32/kernel32.dll": b"MZ" + b"\x00" * 64,
        },
    )
    assert result["total_rows"] == 4
    assert result["photo_rows"] == 2  # beach.jpg + logo.png
    assert result["counts"]["DOCUMENTS"] == 1


def test_organize_never_moves_system_files(tmp_path: Path) -> None:
    """Move-safety is separate from scanning: system/app files are
    scanned and classified, but the Organize dry-run plan must SKIP
    them — never MOVE_RENAME, never QUARANTINE — even a real photo
    inside Windows or a duplicate-marked file in AppData."""
    drive = tmp_path / "Drive"
    (drive / "Windows" / "Web" / "Wallpaper").mkdir(parents=True)
    _bright_landscape(drive / "Windows" / "Web" / "Wallpaper" / "beach.jpg")
    (drive / "AppData" / "Local").mkdir(parents=True)
    (drive / "AppData" / "Local" / "dup.bin").write_bytes(b"x" * 128)
    (drive / "Pictures").mkdir()
    _bright_landscape(drive / "Pictures" / "holiday.jpg")

    db = DatabaseManager(tmp_path / "db.sqlite")
    db.initialize()
    try:
        settings = AppSettings(db_path=tmp_path / "db.sqlite")
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.files_indexed == 3  # everything scanned
        # Pretend dedupe marked the AppData file a non-keeper duplicate:
        # quarantine must still be blocked by move-safety.
        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET is_keeper = 0 WHERE run_id = ? AND filename = 'dup.bin'",
                (scan_res.run_id,),
            )
        TransactionManager(db, settings).build_dry_run_plan(scan_res.run_id)
        with db.read_cursor() as cur:
            actions = {
                str(r[0]): str(r[1])
                for r in cur.execute(
                    "SELECT f.filename, p.action_type FROM plan_items p "
                    "JOIN files f ON f.file_id = p.file_id WHERE p.run_id = ?",
                    (scan_res.run_id,),
                ).fetchall()
            }
        assert actions["beach.jpg"] == "SKIP"
        assert actions["dup.bin"] == "SKIP"
    finally:
        db.close_all()


def test_underscore_separated_cue_names_are_tagged(tmp_path: Path) -> None:
    """Underscore-separated names are how real files are named:
    coffee_receipt_2025.pdf IS a receipt, visa_2025.jpg IS an ID,
    my_handwriting.png IS handwriting. (A \\b-anchored regex missed all
    three because "_" is a regex word character.)"""
    result = _scan_and_classify(
        tmp_path,
        {
            "coffee_receipt_2025.pdf": _FAKE_PDF,
            "visa_2025.jpg": None,
            "my_handwriting.png": None,
        },
    )
    counts = result["counts"]
    assert counts["RECEIPTS"] >= 1
    assert counts["PASSPORT_ID"] >= 1
    assert counts["HANDWRITING"] >= 1


def test_vision_engine_construction_does_not_load_model() -> None:
    """Build 2026-12-12 lazy loading: constructing the vision engine (what
    the Dedupe view's accelerator badge does at app startup) must NOT
    create an ONNX session — the DINOv3 model loads only when
    Stage C actually embeds. Probing the label and embedding through the
    classical hybrid fallback must still work without the model."""
    engine = VisionEmbeddingEngine()
    assert engine._session is None
    info = engine.accelerator_info
    assert info.display_label
    assert info.model_name
    assert info.tier in ("NPU", "GPU", "CPU")

    probe = get_cached_accelerator_info()
    assert probe.display_label
    assert probe.model_name

    rgb = (np.random.default_rng(7).random((64, 64, 3)) * 255).astype(np.uint8)
    vectors = engine.embed_rgb_batch([rgb])
    assert len(vectors) == 1
    assert vectors[0].shape == (512,)
    if importlib.util.find_spec("onnxruntime") is None:
        # No wheel in this sandbox: embedding fell back to pure hybrid and
        # still no session exists. On a real Windows install the session
        # is created on this first embed, by design.
        assert engine._session is None


def test_whole_c_drive_scenario(tmp_path: Path) -> None:
    """The user's exact scenario in miniature (2026-12-12): scan Local
    Disk C: as a whole. Windows/System32 and Program Files files must be
    recognised as system files — not photos, videos or documents — while
    real user data under Users/<name>/Downloads + Pictures IS found.
    Nothing is excluded; recognition does the work."""
    files = {
        # System32 / Windows: binaries, drivers, config — none is media.
        "Windows/System32/kernel32.dll": b"MZ" + b"\x00" * 128,
        "Windows/System32/ntdll.dll": b"MZ" + b"\x00" * 128,
        "Windows/System32/drivers/tcpip.sys": b"MZ" + b"\x00" * 128,
        "Windows/explorer.exe": b"MZ" + b"\x00" * 128,
        "Windows/System32/config/SYSTEM": b"regf" + b"\x00" * 128,
        "Windows/WinSxS/amd64_component/manifest.json": b"{}\n",
        # Program Files: app binaries + licence text.
        "Program Files/App/app.exe": b"MZ" + b"\x00" * 128,
        "Program Files/App/core.dll": b"MZ" + b"\x00" * 128,
        "Program Files/App/LICENSE.txt": b"MIT License\n",
        "Program Files/App/notebooks_v2_client.py": b"class C: pass\n",
        # Real user data.
        "Users/Dileep/Downloads/holiday.jpg": None,
        "Users/Dileep/Downloads/clip.mp4": b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64,
        "Users/Dileep/Downloads/report.pdf": _FAKE_PDF,
        "Users/Dileep/Pictures/family.jpg": None,
        "Users/Dileep/Pictures/passport.jpg": None,
        "Users/Dileep/Documents/contract.docx": _FAKE_OFFICE,
    }
    result = _scan_and_classify(tmp_path, files)
    counts = result["counts"]
    assert result["total_rows"] == len(files)  # everything scanned
    assert result["photo_rows"] == 3  # only the 3 real user photos
    assert counts["PASSPORT_ID"] == 1  # the real passport.jpg, no LICENSE
    assert counts["HANDWRITING"] == 0
    assert counts["RECEIPTS"] == 0
    assert counts["DOCUMENTS"] == 2  # report.pdf + contract.docx


def test_magic_bytes_recognise_disguised_system_files(tmp_path: Path) -> None:
    """Cheap recognition: a binary carrying a media extension is
    recognised by its header as not-media; a real header passes.
    Non-media extensions are decided with no file read at all."""
    fake_jpg = tmp_path / "kernel32.jpg"
    fake_jpg.write_bytes(b"MZ" + b"\x00" * 128)
    assert recognize_category(str(fake_jpg), ".jpg", fake_jpg.stat().st_size) is FileCategory.OTHER

    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    assert recognize_category(str(empty_png), ".png", 0) is FileCategory.OTHER

    real_jpg = tmp_path / "photo.jpg"
    _bright_landscape(real_jpg)
    assert recognize_category(str(real_jpg), ".jpg", real_jpg.stat().st_size) is FileCategory.PHOTO

    dll = tmp_path / "kernel32.dll"
    dll.write_bytes(b"MZ" + b"\x00" * 128)
    assert recognize_category(str(dll), ".dll", dll.stat().st_size) is FileCategory.OTHER
