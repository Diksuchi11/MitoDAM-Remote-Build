"""iPhone-Style Collections & Utilities + Drive Media Gallery View (Unlimited Paged / Infinite-Scroll, 100% Async)."""

from __future__ import annotations

import logging
import os

from PySide6.QtCore import QPoint, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mitodam.platform.win32_paths import join_rel_path
from mitodam.core.gallery_classifier import GalleryClassifier, SmartCollectionSummary
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.ui.theme.tokens import CATEGORY_COLORS, ThemeMode, format_bytes, make_ui_font, parse_theme_mode
from mitodam.ui.widgets.async_loader import (
    THUMB_LOADER,
    classify_file_health,
    format_extension_category_badge,
    quick_sample_drive_media,
    run_async,
)
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill
from mitodam.ui.widgets.touch_scroll import enable_touch_scrolling

logger = logging.getLogger(__name__)

_COLLECTION_ICONS: dict[str, tuple[str, str]] = {
    "PEOPLE": ("☺", "#F472B6"),
    "RECEIPTS": ("🧾", "#F59E0B"),
    "HANDWRITING": ("✎", "#FB923C"),
    "ILLUSTRATIONS": ("❖", "#C084FC"),
    "QR_CODES": ("⊞", "#A855F7"),
    "DOCUMENTS": ("▤", "#38BDF8"),
    "IMPORTS": ("↓", "#6366F1"),
    "MAP": ("◎", "#34D399"),
    "SCREENSHOTS": ("▣", "#2DD4BF"),
    "DUPLICATES": ("⧉", "#FB7185"),
    "PASSPORT_ID": ("⬢", "#818CF8"),
}

_GALLERY_PAGE_SIZE = 120


class _SmartCollectionCard(LiquidGlassPanel):
    """Tactile iPhone Photos-style Collection / Utility glass card with luminous hover lighting."""

    clicked = Signal(str)  # collection_key

    def __init__(
        self,
        summary: SmartCollectionSummary,
        mode: ThemeMode,
        *,
        selected: bool = False,
    ) -> None:
        super().__init__(mode=mode, radius=20.0, elevation=1, hoverable=True)
        self.collection_key = summary.key
        self.set_active(selected)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(190, 124)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(15, 12, 15, 12)
        lay.setSpacing(5)

        glyph, accent = _COLLECTION_ICONS.get(summary.key, ("✦", "#38BDF8"))
        top = QHBoxLayout()
        icon_lbl = QLabel(glyph)
        icon_lbl.setStyleSheet(f"font-size: 19px; font-weight: 700; color: {accent};")
        self._cnt_lbl = QLabel(f"{summary.item_count:,}")
        self._cnt_lbl.setFont(make_ui_font(12.5, QFont.Weight.Bold, tabular=True))
        top.addWidget(icon_lbl)
        top.addStretch()
        top.addWidget(self._cnt_lbl)
        lay.addLayout(top)

        lbl_title = QLabel(summary.title)
        lbl_title.setObjectName("CardTitle")
        lay.addWidget(lbl_title)

        sub_txt = summary.status_note if (summary.item_count == 0 and summary.status_note) else (
            f"{format_bytes(summary.total_bytes)}  ·  {summary.subtitle}"
        )
        self._sub_lbl = QLabel(sub_txt)
        self._sub_lbl.setObjectName("MutedLabel")
        self._sub_lbl.setWordWrap(True)
        lay.addWidget(self._sub_lbl)
        lay.addStretch()

    def update_summary(self, summary: SmartCollectionSummary) -> None:
        self._cnt_lbl.setText(f"{summary.item_count:,}")
        sub_txt = summary.status_note if (summary.item_count == 0 and summary.status_note) else (
            f"{format_bytes(summary.total_bytes)}  ·  {summary.subtitle}"
        )
        self._sub_lbl.setText(sub_txt)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.collection_key)
        super().mousePressEvent(event)


class _MediaTileCard(LiquidGlassPanel):
    """Acrylic Liquid Glass media thumbnail tile with multi-format preview, broken-file warning & manual re-tagging."""

    reclassifyRequested = Signal(int, str)  # file_id, target_key

    def __init__(
        self,
        *,
        file_id: int | None,
        full_path: str,
        filename: str,
        category: str,
        size_bytes: int,
        subtitle: str,
        health_code: str,
        mode: ThemeMode,
    ) -> None:
        super().__init__(mode=mode, radius=18.0, elevation=1, hoverable=True)
        self._file_id = file_id
        self._full_path = full_path
        self.health_code = health_code
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(188, 178)
        if file_id is not None:
            self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.customContextMenuRequested.connect(self._show_retag_menu)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        is_broken = health_code != "OK"
        thumb = QLabel()
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setFixedHeight(104)
        ext = os.path.splitext(filename)[1].upper().lstrip(".") or category
        col = "#F59E0B" if is_broken else CATEGORY_COLORS.get(category, "#38BDF8")
        bg_style = "rgba(245, 158, 11, 0.16)" if is_broken else "rgba(0, 0, 0, 0.22)"
        border_style = "border: 1px solid rgba(245, 158, 11, 0.55);" if is_broken else ""
        thumb.setStyleSheet(
            f"border-radius: 12px; background: {bg_style}; {border_style} color: {col}; font-size: 13px; font-weight: 700;"
        )
        if health_code == "EMPTY_0B":
            thumb.setText("⚠ 0 B\nEmpty File")
        elif health_code == "TINY_OR_BROKEN":
            thumb.setText(f"⚠ {ext}\nUnreadable")
        else:
            THUMB_LOADER.request(
                thumb,
                full_path,
                166,
                100,
                fallback_text=ext,
                crop_fill=False,
                size_bytes=size_bytes,
            )
        lay.addWidget(thumb)

        lbl_name = QLabel(filename)
        lbl_name.setStyleSheet("font-size: 12px; font-weight: 600;")
        lbl_name.setMaximumHeight(18)
        tip_extra = "\nRight-click to re-tag category" if file_id is not None else ""
        lbl_name.setToolTip(
            f"{full_path}\n⚠ Warning: {'Empty 0-byte file' if health_code == 'EMPTY_0B' else 'Tiny/corrupt unreadable file'}{tip_extra}"
            if is_broken
            else f"{full_path}{tip_extra}"
        )
        lay.addWidget(lbl_name)

        lbl_meta = QLabel(f"{format_bytes(size_bytes)}  ·  {subtitle}")
        lbl_meta.setFont(make_ui_font(8.2, QFont.Weight.DemiBold if is_broken else QFont.Weight.Normal, tabular=True))
        if is_broken:
            lbl_meta.setStyleSheet("color: #F59E0B;")
        else:
            lbl_meta.setObjectName("MutedLabel")
        lay.addWidget(lbl_meta)

    def _show_retag_menu(self, pos: QPoint) -> None:
        if self._file_id is None:
            return
        menu = QMenu(self)
        retag_sub = menu.addMenu("✎  Change Category / Re-Tag")
        for key, label in GalleryClassifier.MANUAL_RETAG_TARGETS:
            act = retag_sub.addAction(label)
            act.triggered.connect(lambda _c=False, k=key: self.reclassifyRequested.emit(int(self._file_id), k))  # type: ignore[arg-type]
        open_act = menu.addAction("Open File")
        open_act.triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self._full_path))
            if os.path.exists(self._full_path)
            else None
        )
        menu.exec(self.mapToGlobal(pos))

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and os.path.exists(self._full_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._full_path))
        super().mouseDoubleClickEvent(event)


class GalleryView(QWidget):
    """iPhone-style Collections & Utilities + Drive Media Gallery with unlimited batched/infinite-scroll rendering."""

    smartScanRequested = Signal(int)     # run_id
    openOrganizeRequested = Signal()     # jump to Organize Things

    def __init__(self, db: DatabaseManager, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._mode = parse_theme_mode(mode)
        self._runs = ScanRunRepository(db)
        self._classifier = GalleryClassifier(db)
        self._run_id: int | None = None
        self._root_path: str = ""
        self._active_collection: str = "ALL"
        self._collection_cards: list[_SmartCollectionCard] = []
        self._tile_cards: list[_MediaTileCard] = []
        self._loaded_records: list[dict[str, object]] = []
        self._total_matching_count: int = 0
        self._loading_more: bool = False
        self._hide_broken: bool = False
        self._grid_cols: int = 5
        self._summary_gen = 0
        self._grid_gen = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 6, 26, 10)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Gallery · Photos, Media & Collections")
        title.setObjectName("DisplayTitle")
        self._lbl_sub = QLabel(
            "People · Receipts · Handwriting · Illustrations · QR Codes · Documents · Imports · Map · Screenshots"
        )
        self._lbl_sub.setObjectName("MutedLabel")
        self._lbl_sub.setWordWrap(True)
        hdr_col.addWidget(title)
        hdr_col.addWidget(self._lbl_sub)
        hdr.addLayout(hdr_col, 1)

        self.btn_all_media = LiquidGlassPill("All Media", variant="glass", mode=self._mode, min_height=34)
        self.btn_all_media.set_selected(True)
        self.btn_all_media.clicked.connect(lambda: self._select_collection("ALL"))

        self.btn_smart_scan = LiquidGlassPill("✦  Scan Smart Tags", variant="glass", mode=self._mode, min_height=34)
        self.btn_smart_scan.setEnabled(False)
        self.btn_smart_scan.clicked.connect(
            lambda: self.smartScanRequested.emit(self._run_id) if self._run_id is not None else None
        )

        hdr.addWidget(self.btn_all_media)
        hdr.addWidget(self.btn_smart_scan)
        root.addLayout(hdr)

        # Smart Collections & Utilities Horizontal Strip (9 iPhone-style cards)
        col_scroll = QScrollArea()
        col_scroll.setFrameShape(QFrame.Shape.NoFrame)
        col_scroll.setWidgetResizable(True)
        col_scroll.setFixedHeight(138)
        col_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._col_host = QWidget()
        self._col_lay = QHBoxLayout(self._col_host)
        self._col_lay.setContentsMargins(2, 4, 2, 6)
        self._col_lay.setSpacing(12)
        self._col_lay.addStretch()
        col_scroll.setWidget(self._col_host)
        root.addWidget(col_scroll)

        # Media Grid Stage
        self._grid_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=1)
        gp_lay = QVBoxLayout(self._grid_panel)
        gp_lay.setContentsMargins(18, 14, 18, 12)
        gp_lay.setSpacing(10)

        # Grid Header Bar + Hide Empty/Broken Toggle
        grid_hdr_row = QHBoxLayout()
        grid_hdr_row.setSpacing(10)
        self._lbl_grid_hdr = QLabel("All Media")
        self._lbl_grid_hdr.setObjectName("SectionTitle")
        self._lbl_grid_hdr.setWordWrap(True)
        grid_hdr_row.addWidget(self._lbl_grid_hdr, 1)

        self.btn_hide_broken = LiquidGlassPill("Hide 0 B / Broken", variant="subtle", mode=self._mode, min_height=30)
        self.btn_hide_broken.setVisible(False)
        self.btn_hide_broken.clicked.connect(self._toggle_hide_broken)
        grid_hdr_row.addWidget(self.btn_hide_broken)
        gp_lay.addLayout(grid_hdr_row)

        self._grid_scroll = QScrollArea()
        self._grid_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._grid_scroll.setWidgetResizable(True)
        self._grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._grid_scroll.verticalScrollBar().valueChanged.connect(self._on_grid_scrolled)

        self._grid_host = QWidget()
        self._grid_host_outer = QVBoxLayout(self._grid_host)
        self._grid_host_outer.setContentsMargins(2, 4, 2, 12)
        self._grid_host_outer.setSpacing(14)

        self._grid_layout = QGridLayout()
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(12)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._grid_host_outer.addLayout(self._grid_layout)

        self._empty_label = QLabel("Select a drive from Drives to browse its photos, videos & Smart Collections.")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setObjectName("MutedLabel")
        self._empty_label.setWordWrap(True)
        self._grid_host_outer.addWidget(self._empty_label)

        # Batched Pagination Footer (Infinite scroll + manual Load More / Load All pills — ZERO 100-item cap!)
        self._pager_row = QWidget()
        pager_lay = QHBoxLayout(self._pager_row)
        pager_lay.setContentsMargins(4, 6, 4, 6)
        pager_lay.setSpacing(10)
        pager_lay.addStretch()

        self._lbl_pager_info = QLabel("")
        self._lbl_pager_info.setObjectName("MutedLabel")
        pager_lay.addWidget(self._lbl_pager_info)

        self.btn_load_more = LiquidGlassPill(f"Load Next {_GALLERY_PAGE_SIZE}", variant="glass", mode=self._mode, min_height=34)
        self.btn_load_more.clicked.connect(self.load_more_items)
        pager_lay.addWidget(self.btn_load_more)

        self.btn_load_all = LiquidGlassPill("Load All Remaining", variant="subtle", mode=self._mode, min_height=34)
        self.btn_load_all.clicked.connect(self.load_all_items)
        pager_lay.addWidget(self.btn_load_all)

        pager_lay.addStretch()
        self._pager_row.setVisible(False)
        self._grid_host_outer.addWidget(self._pager_row)
        self._grid_host_outer.addStretch()

        self._grid_scroll.setWidget(self._grid_host)
        gp_lay.addWidget(self._grid_scroll, 1)
        root.addWidget(self._grid_panel, 1)

        self._build_initial_collection_cards()

        # Touchscreen: finger-drag kinetic scrolling on the collections
        # strip and the media grid.
        enable_touch_scrolling(self)

    @property
    def loaded_item_count(self) -> int:
        return len(self._loaded_records)

    @property
    def total_matching_count(self) -> int:
        return self._total_matching_count

    @property
    def visible_tile_count(self) -> int:
        return len(self._tile_cards)

    def _compute_grid_cols(self) -> int:
        avail = max(380, self._grid_scroll.viewport().width() - 16)
        return max(2, min(8, avail // 200))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        new_cols = self._compute_grid_cols()
        if new_cols != self._grid_cols and self._tile_cards:
            self._grid_cols = new_cols
            self._reflow_existing_tiles()

    def _reflow_existing_tiles(self) -> None:
        cols = self._grid_cols
        for idx, tile in enumerate(self._tile_cards):
            self._grid_layout.addWidget(tile, idx // cols, idx % cols)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        """Update existing glass surfaces in-place (<5ms, zero DB/disk queries)."""
        self._mode = parse_theme_mode(mode)
        self._grid_panel.set_theme_mode(self._mode)
        for pill in (self.btn_all_media, self.btn_smart_scan, self.btn_hide_broken, self.btn_load_more, self.btn_load_all):
            pill.set_theme_mode(self._mode)
        for c in self._collection_cards:
            c.set_theme_mode(self._mode)
        for t in self._tile_cards:
            t.set_theme_mode(self._mode)

    def _build_initial_collection_cards(self) -> None:
        for c in self._collection_cards:
            self._col_lay.removeWidget(c)
            c.deleteLater()
        self._collection_cards.clear()

        face_note = (
            "Ready (OpenCV local detector)"
            if self._classifier.face_detector_available
            else "Face model unavailable (hook ready)"
        )
        placeholders = [
            SmartCollectionSummary("PEOPLE", "People", "Faces & portraits", 0, 0, status_note=face_note),
            SmartCollectionSummary("RECEIPTS", "Receipts", "Bills, orders & invoices", 0, 0),
            SmartCollectionSummary("HANDWRITING", "Handwriting", "Notes & whiteboards", 0, 0),
            SmartCollectionSummary("ILLUSTRATIONS", "Illustrations", "Digital art & vectors", 0, 0),
            SmartCollectionSummary("QR_CODES", "QR Codes", "Detected QR codes", 0, 0),
            SmartCollectionSummary("DOCUMENTS", "Documents", "PDFs, Word & text docs", 0, 0),
            SmartCollectionSummary("IMPORTS", "Imports", "Camera & downloads", 0, 0),
            SmartCollectionSummary("MAP", "Map", "GPS locations & pins", 0, 0),
            SmartCollectionSummary("SCREENSHOTS", "Screenshots", "Segregated captures", 0, 0),
            SmartCollectionSummary("DUPLICATES", "Duplicates", "Extra copies & space", 0, 0),
            SmartCollectionSummary(
                "PASSPORT_ID", "Passports / IDs", "Passports, IDs & licences", 0, 0,
                status_note="Private — count only",
            ),
        ]
        for idx, sm in enumerate(placeholders):
            card = _SmartCollectionCard(sm, self._mode, selected=False)
            card.clicked.connect(self._select_collection)
            self._col_lay.insertWidget(idx, card)
            self._collection_cards.append(card)

    def open_drive(self, root_path: str, run_id: int | None = None) -> None:
        """Bind Gallery to a selected drive immediately; load SQLite index or live sample asynchronously."""
        self._root_path = root_path
        self._run_id = run_id
        self._active_collection = "ALL"
        self.btn_all_media.set_selected(True)
        for c in self._collection_cards:
            c.set_active(False)

        if run_id is not None:
            self.load_run(run_id)
            return

        self.btn_smart_scan.setEnabled(False)
        self._lbl_sub.setText(
            f"Live Preview ({root_path})  ·  Click '✦ Organize Things' to index full Smart Collections & Utilities"
        )
        self._lbl_grid_hdr.setText("Loading live media preview…")
        self._grid_gen += 1
        gen = self._grid_gen

        def _sample():
            return quick_sample_drive_media(root_path, max_items=120, max_dirs_visited=100)

        def _done(items: list[dict[str, object]]) -> None:
            if gen != self._grid_gen:
                return
            self._total_matching_count = len(items)
            self._loaded_records = list(items)
            self._rebuild_visible_grid(
                empty_text=(
                    f"No quick-preview media found at the top levels of {root_path}.\n"
                    "Use 'File Manager & Folders' to browse subfolders or '✦ Organize Things' to run a full scan."
                ),
                is_live_sample=True,
            )

        def _err(msg: str) -> None:
            if gen != self._grid_gen:
                return
            logger.error("Gallery live preview failed for %s: %s", root_path, msg)
            self._total_matching_count = 0
            self._loaded_records = []
            self._rebuild_visible_grid(
                empty_text=(
                    f"Gallery preview could not read {root_path}.\n{msg}\n"
                    "Details are in %LOCALAPPDATA%\\MitoDAM\\logs\\mitodam.log — "
                    "try '✦ Organize Things' to run a full scan."
                ),
                is_live_sample=True,
            )

        run_async(_sample, _done, _err)

    def load_run(self, run_id: int) -> None:
        """Load SQLite Smart Collection counts and media grid asynchronously (0ms UI block)."""
        self._run_id = run_id
        self.btn_smart_scan.setEnabled(True)
        self._summary_gen += 1
        gen = self._summary_gen

        def _worker():
            run = self._runs.get_run(run_id)
            if run is None:
                return None, []
            summaries = self._classifier.get_smart_collections(run_id)
            return run, summaries

        def _done(res: tuple[object, list[SmartCollectionSummary]]) -> None:
            if gen != self._summary_gen:
                return
            run, summaries = res
            if run is None:
                logger.error("Gallery load_run: scan run #%s not found in database", run_id)
                self._lbl_grid_hdr.setText(f"Gallery could not load scan run #{run_id}")
                self._loaded_records = []
                self._total_matching_count = 0
                self._rebuild_visible_grid(
                    empty_text=(
                        f"Scan run #{run_id} was not found in the MitoDAM database.\n"
                        "Select the drive again or run a fresh scan from '✦ Organize Things'."
                    ),
                )
                return
            self._root_path = run.root_path  # type: ignore[attr-defined]
            self._lbl_sub.setText(
                f"Indexed Scope: {run.root_path} (Run #{run.run_id})  ·  "  # type: ignore[attr-defined]
                "Right-click any tile to manually re-tag its category"
            )
            by_key = {s.key: s for s in summaries}
            for card in self._collection_cards:
                if card.collection_key in by_key:
                    card.update_summary(by_key[card.collection_key])
                    card.set_active(card.collection_key == self._active_collection)
            self._populate_grid_async(reset=True)

        def _err(msg: str) -> None:
            if gen != self._summary_gen:
                return
            logger.error("Gallery load_run #%s failed: %s", run_id, msg)
            self._lbl_grid_hdr.setText("Gallery failed to load — see log")
            self._loaded_records = []
            self._total_matching_count = 0
            self._rebuild_visible_grid(
                empty_text=(
                    f"Gallery could not load this scan.\n{msg}\n"
                    "Details are in %LOCALAPPDATA%\\MitoDAM\\logs\\mitodam.log"
                ),
            )

        run_async(_worker, _done, _err)

    def _select_collection(self, key: str) -> None:
        self._active_collection = key
        self.btn_all_media.set_selected(key == "ALL")
        for c in self._collection_cards:
            c.set_active(c.collection_key == key)
        if self._run_id is not None:
            self._populate_grid_async(reset=True)
        elif self._root_path:
            if key == "ALL":
                self.open_drive(self._root_path, run_id=None)
            else:
                label_name = key.replace("_", " ").title()
                self._loaded_records = []
                self._total_matching_count = 0
                self._rebuild_visible_grid(
                    empty_text=(
                        f"'{label_name}' requires a quick index on {self._root_path}.\n"
                        "Click  ✦ Organize Things  to scan this scope and populate all 11 Collections & Utilities."
                    ),
                )
                self._lbl_grid_hdr.setText(f"{label_name} (Index Required)")

    def _toggle_hide_broken(self) -> None:
        self._hide_broken = not self._hide_broken
        self.btn_hide_broken.set_selected(self._hide_broken)
        self._rebuild_visible_grid(
            empty_text="All loaded items are 0 B or unreadable files (uncheck 'Hide 0 B / Broken' to view them)."
        )

    def _on_grid_scrolled(self, value: int) -> None:
        sb = self._grid_scroll.verticalScrollBar()
        if sb.maximum() > 0 and value >= sb.maximum() - 260:
            self.load_more_items()

    def load_more_items(self) -> None:
        """Load the next batch of items asynchronously when scrolling or clicking Load More."""
        if self._run_id is None or self._loading_more:
            return
        if len(self._loaded_records) >= self._total_matching_count:
            return
        self._populate_grid_async(reset=False, page_limit=_GALLERY_PAGE_SIZE)

    def load_all_items(self) -> None:
        """Load all remaining items in the active collection cleanly off the UI thread."""
        if self._run_id is None or self._loading_more:
            return
        remaining = max(0, self._total_matching_count - len(self._loaded_records))
        if remaining <= 0:
            return
        self._populate_grid_async(reset=False, page_limit=remaining)

    def _enrich_records(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        """Attach full_path and file-health status (`OK` / `EMPTY_0B` / `TINY_OR_BROKEN`) off UI thread."""
        out: list[dict[str, object]] = []
        for rec in items:
            row = dict(rec)
            full = str(row.get("full_path") or join_rel_path(self._root_path, str(row.get("rel_path") or "")))
            row["full_path"] = full
            if "health_code" not in row:
                _ok, health = classify_file_health(
                    full,
                    int(row.get("size_bytes") or 0),
                    str(row.get("extension") or ""),
                )
                row["health_code"] = health
            out.append(row)
        return out

    def _populate_grid_async(self, *, reset: bool = True, page_limit: int = _GALLERY_PAGE_SIZE) -> None:
        if self._run_id is None:
            return
        if reset:
            self._grid_gen += 1
            self._loaded_records = []
            self._total_matching_count = 0
            self._loading_more = True
            self._grid_scroll.verticalScrollBar().setValue(0)
            label_name = self._active_collection_label()
            self._lbl_grid_hdr.setText(f"Loading {label_name}…")
        else:
            if self._loading_more:
                return
            self._loading_more = True
            self.btn_load_more.setEnabled(False)
            self.btn_load_all.setEnabled(False)
            self._lbl_pager_info.setText("Loading more items…")

        gen = self._grid_gen
        run_id = self._run_id
        col_key = self._active_collection
        offset = 0 if reset else len(self._loaded_records)

        def _worker():
            total_cnt = (
                self._classifier.get_collection_count(run_id, col_key)
                if reset
                else self._total_matching_count
            )
            batch = self._classifier.get_collection_items(run_id, col_key, limit=page_limit, offset=offset)
            enriched = self._enrich_records(batch)
            return total_cnt, enriched

        def _done(payload: tuple[int, list[dict[str, object]]]) -> None:
            if gen != self._grid_gen:
                return
            self._loading_more = False
            total_cnt, batch = payload
            if reset:
                self._total_matching_count = max(total_cnt, len(batch))
                self._loaded_records = batch
                self._rebuild_visible_grid(
                    empty_text=(
                        f"No items in '{self._active_collection_label()}' yet.\n"
                        "Click '✦ Scan Smart Tags' above to run local Face, Handwriting, Receipt & Document indexing."
                    ),
                )
            else:
                self._loaded_records.extend(batch)
                self._append_tiles(batch)
                self._refresh_header_and_pager()

        def _err(msg: str) -> None:
            if gen == self._grid_gen:
                self._loading_more = False
                self.btn_load_more.setEnabled(True)
                self.btn_load_all.setEnabled(True)
                logger.error(
                    "Gallery grid load failed (run #%s, collection %s): %s",
                    run_id, col_key, msg,
                )
                if reset:
                    # Do not leave the header stuck on "Loading…" with an
                    # empty grid and no explanation.
                    self._lbl_grid_hdr.setText(
                        f"{self._active_collection_label()} — failed to load"
                    )
                    self._empty_label.setText(
                        f"Gallery could not load these items.\n{msg}\n"
                        "Details are in %LOCALAPPDATA%\\MitoDAM\\logs\\mitodam.log"
                    )
                    self._empty_label.setVisible(True)
                else:
                    self._lbl_pager_info.setText(f"Could not load more items: {msg}")

        run_async(_worker, _done, _err)

    def _active_collection_label(self) -> str:
        return "All Indexed Media" if self._active_collection == "ALL" else self._active_collection.replace("_", " ").title()

    def _clear_tiles(self) -> None:
        for t in self._tile_cards:
            self._grid_layout.removeWidget(t)
            t.deleteLater()
        self._tile_cards.clear()

    def _make_tile(self, rec: dict[str, object]) -> _MediaTileCard:
        full = str(rec.get("full_path") or join_rel_path(self._root_path, str(rec["rel_path"])))
        filename = str(rec["filename"])
        cat = str(rec["category"])
        size_b = int(rec["size_bytes"])
        health = str(rec.get("health_code") or "OK")
        place = str(rec.get("place_label") or "").strip()
        sub = place if (place and health == "OK") else format_extension_category_badge(filename, cat, health)
        fid = int(rec["file_id"]) if rec.get("file_id") is not None else None
        tile = _MediaTileCard(
            file_id=fid,
            full_path=full,
            filename=filename,
            category=cat,
            size_bytes=size_b,
            subtitle=sub,
            health_code=health,
            mode=self._mode,
        )
        if fid is not None:
            tile.reclassifyRequested.connect(self.reclassify_file)
        return tile

    def reclassify_file(self, file_id: int, target_key: str) -> None:
        """Apply manual category/collection re-tag to SQLite and refresh Gallery counts & grid."""
        self._classifier.override_file_classification(file_id, target_key)
        if self._run_id is not None:
            self.load_run(self._run_id)

    def _append_tiles(self, records: list[dict[str, object]]) -> None:
        self._grid_cols = self._compute_grid_cols()
        cols = self._grid_cols
        for rec in records:
            health = str(rec.get("health_code") or "OK")
            if self._hide_broken and health != "OK":
                continue
            tile = self._make_tile(rec)
            idx = len(self._tile_cards)
            self._grid_layout.addWidget(tile, idx // cols, idx % cols)
            self._tile_cards.append(tile)
        self._empty_label.setVisible(len(self._tile_cards) == 0)

    def _rebuild_visible_grid(self, *, empty_text: str, is_live_sample: bool = False) -> None:
        self._clear_tiles()
        self._grid_cols = self._compute_grid_cols()
        self._append_tiles(self._loaded_records)
        if not self._tile_cards:
            self._empty_label.setText(empty_text)
            self._empty_label.setVisible(True)
        else:
            self._empty_label.setVisible(False)
        self._refresh_header_and_pager(is_live_sample=is_live_sample)

    def _refresh_header_and_pager(self, *, is_live_sample: bool = False) -> None:
        broken_cnt = sum(1 for r in self._loaded_records if str(r.get("health_code") or "OK") != "OK")
        if broken_cnt > 0 or self._hide_broken:
            self.btn_hide_broken.setVisible(True)
            self.btn_hide_broken.setText(
                f"Hidden 0 B / Broken ({broken_cnt:,})" if self._hide_broken else f"Hide 0 B / Broken ({broken_cnt:,})"
            )
            self.btn_hide_broken.set_selected(self._hide_broken)
        else:
            self.btn_hide_broken.setVisible(False)

        loaded = len(self._loaded_records)
        total = max(self._total_matching_count, loaded)
        if is_live_sample:
            self._lbl_grid_hdr.setText(f"Live Media Preview on {self._root_path}  ·  {loaded:,} items")
            self._pager_row.setVisible(False)
            return

        label_name = self._active_collection_label()
        if loaded < total:
            self._lbl_grid_hdr.setText(f"{label_name}  ·  {total:,} total ({loaded:,} loaded)")
            remaining = total - loaded
            next_sz = min(_GALLERY_PAGE_SIZE, remaining)
            self._lbl_pager_info.setText(f"Showing {loaded:,} of {total:,} items  ·  scroll down or load more")
            self.btn_load_more.setText(f"Load Next {next_sz:,}")
            self.btn_load_all.setText(f"Load All Remaining ({remaining:,})")
            self.btn_load_more.setEnabled(True)
            self.btn_load_all.setEnabled(True)
            self._pager_row.setVisible(True)
        else:
            suffix = f" ({len(self._tile_cards):,} visible)" if (self._hide_broken and broken_cnt > 0) else ""
            self._lbl_grid_hdr.setText(f"{label_name}  ·  {total:,} items{suffix}")
            self._pager_row.setVisible(False)
