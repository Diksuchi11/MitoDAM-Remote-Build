"""Folders filter pills (3 only) + kinetic touch scrolling.

User-tested feedback, 2026-12-11: the installed app on his touchscreen laptop
showed too many File Manager filter pills, and the Gallery scrollbar ignored
finger drags (trackpad only). These tests pin both fixes:

  * Folders view shows exactly All Files / Photos / Videos — no Screenshots,
    Handwriting or Documents pills — while the underlying FileCategory
    classification and _apply_category_filter keep working.
  * Gallery keeps all 11 Smart Collections (Apple Photos-style Utilities),
    untouched by the Folders simplification.
  * Every QScrollArea in Gallery, Folders and the main window has kinetic
    touch scrolling enabled (QScroller grabbed on its viewport).

Real finger-drag / tap behaviour cannot be tested on a Linux sandbox with no
touchscreen; these tests verify the wiring that makes it possible, and the
report lists the on-device checks still needed.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QScrollArea, QScroller

from mitodam.config import FileCategory
from mitodam.db.connection import DatabaseManager
from mitodam.ui.theme.tokens import ThemeMode
from mitodam.ui.views.folders_view import FoldersView
from mitodam.ui.views.gallery_view import GalleryView
from mitodam.ui.widgets.touch_scroll import enable_touch_scrolling


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _pill_labels(view: FoldersView) -> list[str]:
    return [pill.text() for pill in view._filter_pills.values()]


def test_folders_filter_pills_only_all_photos_videos(tmp_path: Path) -> None:
    _ensure_qapp()
    db = DatabaseManager(tmp_path / "filters.db")
    db.initialize()
    try:
        view = FoldersView(db, mode=ThemeMode.LIQUID)
        try:
            assert _pill_labels(view) == ["All Files", "Photos", "Videos"]
            assert set(view._filter_pills.keys()) == {
                None,
                FileCategory.PHOTO.value,
                FileCategory.VIDEO.value,
            }
            # No removed pills anywhere in the row.
            joined = " ".join(_pill_labels(view))
            assert "Screenshots" not in joined
            assert "Handwriting" not in joined
            assert "Documents" not in joined

            # Filters still work exactly as before.
            view._apply_category_filter(FileCategory.PHOTO.value)
            assert view._cat_filter == FileCategory.PHOTO.value
            assert view._filter_pills[FileCategory.PHOTO.value]._selected
            assert not view._filter_pills[None]._selected
            view._apply_category_filter(FileCategory.VIDEO.value)
            assert view._cat_filter == FileCategory.VIDEO.value
            view._apply_category_filter(None)
            assert view._cat_filter is None
            assert view._filter_pills[None]._selected
        finally:
            view.deleteLater()
    finally:
        db.close_all()


def test_gallery_keeps_all_eleven_collections(tmp_path: Path) -> None:
    _ensure_qapp()
    db = DatabaseManager(tmp_path / "gallery.db")
    db.initialize()
    try:
        view = GalleryView(db, mode=ThemeMode.LIQUID)
        try:
            keys = [card.collection_key for card in view._collection_cards]
            assert len(keys) == 11
            assert set(keys) == {
                "PEOPLE", "RECEIPTS", "HANDWRITING", "ILLUSTRATIONS",
                "QR_CODES", "DOCUMENTS", "IMPORTS", "MAP", "SCREENSHOTS",
                "DUPLICATES", "PASSPORT_ID",
            }
        finally:
            view.deleteLater()
    finally:
        db.close_all()


def _assert_touch_enabled(view) -> None:
    areas = view.findChildren(QScrollArea)
    assert areas, "expected at least one QScrollArea"
    for area in areas:
        vp = area.viewport()
        assert vp.property("_mitodam_touch_scroll_enabled") is True
        # A QScroller must exist for the viewport after grabGesture.
        assert QScroller.scroller(vp) is not None


def test_touch_scrolling_enabled_on_gallery_and_folders(tmp_path: Path) -> None:
    _ensure_qapp()
    db = DatabaseManager(tmp_path / "touch.db")
    db.initialize()
    try:
        gallery = GalleryView(db, mode=ThemeMode.LIQUID)
        folders = FoldersView(db, mode=ThemeMode.LIQUID)
        try:
            _assert_touch_enabled(gallery)
            _assert_touch_enabled(folders)
            # The reported problem area: the Gallery media grid.
            assert gallery._grid_scroll.viewport().property(
                "_mitodam_touch_scroll_enabled"
            ) is True
            # Folders contents + breadcrumb areas.
            assert folders._contents_scroll.viewport().property(
                "_mitodam_touch_scroll_enabled"
            ) is True
            assert folders._crumb_scroll.viewport().property(
                "_mitodam_touch_scroll_enabled"
            ) is True
            # Idempotent: enabling twice does not error or duplicate.
            assert enable_touch_scrolling(gallery) == len(
                gallery.findChildren(QScrollArea)
            )
            _assert_touch_enabled(gallery)
        finally:
            gallery.deleteLater()
            folders.deleteLater()
    finally:
        db.close_all()


def test_touch_scrolling_helper_enables_any_tree() -> None:
    _ensure_qapp()
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    lay = QVBoxLayout(host)
    area = QScrollArea()
    lay.addWidget(area)
    try:
        assert enable_touch_scrolling(host) == 1
        assert area.viewport().property("_mitodam_touch_scroll_enabled") is True
        assert QScroller.scroller(area.viewport()) is not None
    finally:
        host.deleteLater()
