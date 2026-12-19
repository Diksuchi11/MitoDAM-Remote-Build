"""Regression tests for the 14 Dec 2026 UI/speed fix.

Covers:
1. Frozen-bundle asset/model discovery (the bug that meant bundled
   DINOv2/SigLIP2/InsightFace were never found on the user's laptop).
2. Hover-line repaint invalidation: leave/hide always clears the glint
   and schedules a repaint, including non-hoverable panels.
3. Gallery data path: synthetic scan -> smart collections -> rows.
4. Startup import budget: classifier/detectors import without cv2/numpy.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"


# ---------------------------------------------------------------- frozen path
def test_models_dir_frozen_layout(tmp_path, monkeypatch):
    """PyInstaller onedir: models at _internal/assets/models via _MEIPASS."""
    internal = tmp_path / "_internal"
    (internal / "assets" / "models").mkdir(parents=True)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    from mitodam import asset_paths

    assert asset_paths.models_dir() == internal / "assets" / "models"
    assert asset_paths.resolve_asset("geo", "gazetteer.sqlite") == (
        internal / "assets" / "geo" / "gazetteer.sqlite"
    )


def test_models_dir_dev_layout():
    from mitodam import asset_paths

    # Source checkout: <repo>/assets/models, and it exists in this repo.
    assert asset_paths.models_dir().name == "models"
    assert asset_paths.models_dir().parent.name == "assets"
    assert asset_paths.models_dir().is_dir()


def test_embedder_model_discovery_uses_frozen_dir(tmp_path, monkeypatch):
    internal = tmp_path / "_internal"
    models = internal / "assets" / "models"
    models.mkdir(parents=True)
    (models / "siglip2_base_patch16_224_vision_int8.onnx").write_bytes(b"x")
    (models / "siglip2_utility_anchors.json").write_text("{}")
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    from mitodam.workers.siglip_embedder import _models_dir

    assert _models_dir() == models


# ---------------------------------------------------------------- hover lines
def _qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_non_hoverable_panel_leave_clears_glint_and_repaints():
    pytest.importorskip("PySide6")
    try:
        _qt_app()
    except Exception as exc:  # libEGL missing in sandbox
        pytest.skip(f"Qt unavailable in sandbox: {exc}")
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QHideEvent, QMouseEvent
    from PySide6.QtCore import Qt
    from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel

    panel = LiquidGlassPanel(hoverable=False)
    panel.resize(400, 300)
    panel.show()
    # Simulate pointer near the right edge: glint arc appears.
    move = QMouseEvent(
        QEvent.Type.MouseMove, QPointF(390, 150), QPointF(390, 150),
        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    )
    panel.mouseMoveEvent(move)
    assert panel._light_angle is not None and panel._light_strength > 0
    repaints: list[int] = []
    orig_update = panel.update
    panel.update = lambda *a, **k: (repaints.append(1), orig_update(*a, **k))[1]  # type: ignore[method-assign]
    panel.leaveEvent(QEvent(QEvent.Type.Leave))
    # The bug: state cleared but no repaint -> frozen line forever.
    assert panel._light_angle is None
    assert panel._light_strength == 0.0
    assert repaints, "leaveEvent must schedule a repaint even when not hoverable"
    panel.hideEvent(QHideEvent())
    assert panel._hover_t == 0.0


def test_pill_leave_clears_glint_and_repaints():
    pytest.importorskip("PySide6")
    try:
        _qt_app()
    except Exception as exc:
        pytest.skip(f"Qt unavailable in sandbox: {exc}")
    from PySide6.QtCore import QEvent
    from mitodam.ui.widgets.liquid_glass import LiquidGlassPill

    pill = LiquidGlassPill("Photos")
    pill._light_angle = 0.5
    repaints: list[int] = []
    orig_update = pill.update
    pill.update = lambda *a, **k: (repaints.append(1), orig_update(*a, **k))[1]  # type: ignore[method-assign]
    pill.leaveEvent(QEvent(QEvent.Type.Leave))
    assert pill._light_angle is None
    assert repaints


# ---------------------------------------------------------------- gallery path
def test_gallery_data_path_synthetic_scan(tmp_path):
    """Scan a synthetic tree -> collections -> gallery rows non-empty."""
    from PIL import Image

    root = tmp_path / "photos"
    (root / "Screenshots").mkdir(parents=True)
    (root / "Documents").mkdir()
    for i in range(6):
        Image.new("RGB", (320, 240), (30 + i * 30, 80, 120)).save(root / f"IMG_{i}.jpg")
    Image.new("RGB", (1080, 2400), (10, 10, 10)).save(root / "Screenshots" / "Screenshot_1.png")
    (root / "Documents" / "report.pdf").write_bytes(b"%PDF-1.4 synthetic")
    (root / "Documents" / "notes.docx").write_bytes(b"PK\x03\x04 synthetic")

    from mitodam.config import AppSettings
    from mitodam.core.drive_scanner import DriveScanner
    from mitodam.core.gallery_classifier import GalleryClassifier
    from mitodam.db.connection import DatabaseManager

    db = DatabaseManager(tmp_path / "mitodam.db")
    db.initialize()
    scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "mitodam.db"))
    result = scanner.scan(root)
    run_id = result.run_id
    classifier = GalleryClassifier(db, enable_semantic=False)
    counts = classifier.classify_run_smart_collections(run_id)
    summaries = classifier.get_smart_collections(run_id)
    assert len(summaries) == 11  # Gallery front end: same 11 collections
    assert counts["SCREENSHOTS"] >= 1
    assert counts["DOCUMENTS"] >= 1
    rows = classifier.get_collection_items(run_id, "SCREENSHOTS", limit=10, offset=0)
    assert rows and classifier.get_collection_count(run_id, "SCREENSHOTS") >= 1
    rows_all = classifier.get_collection_items(run_id, "ALL", limit=50, offset=0)
    assert len(rows_all) >= 6


# ---------------------------------------------------------------- import budget
def test_startup_imports_do_not_load_heavy_stacks():
    """Importing the UI-adjacent classifier chain must not load cv2/numpy/PIL."""
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "import mitodam.core.gallery_classifier;"
        "import mitodam.core.handwriting_detector;"
        "import mitodam.core.screenshot_detector;"
        "import mitodam.workers.hash_pool;"
        "bad=[m for m in ('cv2','numpy','PIL','scipy','onnxruntime') if m in sys.modules];"
        "print('BAD:'+','.join(bad)); sys.exit(1 if bad else 0)"
    ) % SRC
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
