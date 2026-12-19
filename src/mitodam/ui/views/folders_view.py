"""Explorer-Style Live File Manager + Segregated Indexed Folder Browser (Unlimited Paged, 100% Async)."""

from __future__ import annotations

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
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mitodam.platform.win32_paths import join_rel_path
from mitodam.config import FileCategory
from mitodam.core.gallery_classifier import FolderGroupSummary, GalleryClassifier
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.ui.theme.tokens import CATEGORY_COLORS, ThemeMode, format_bytes, make_ui_font, parse_theme_mode
from mitodam.ui.widgets.async_loader import (
    THUMB_LOADER,
    LiveFileEntry,
    LiveFolderEntry,
    classify_file_health,
    format_extension_category_badge,
    list_live_directory,
    run_async,
)
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill
from mitodam.ui.widgets.touch_scroll import enable_touch_scrolling

_FOLDERS_PAGE_SIZE = 120


class _FolderCard(LiquidGlassPanel):
    """Left-pane Acrylic Liquid Glass folder row card with hover lighting & async cover thumbnail."""

    clicked = Signal(str, bool)       # path_or_rel, is_live_abs_path
    doubleClicked = Signal(str, bool) # path_or_rel, is_live_abs_path

    def __init__(
        self,
        *,
        target_path: str,
        display_name: str,
        subtitle: str,
        stats_text: str,
        dominant_category: str,
        cover_full_path: str | None,
        is_live_path: bool,
        mode: ThemeMode,
        selected: bool = False,
    ) -> None:
        super().__init__(mode=mode, radius=18.0, elevation=1, hoverable=True)
        self.target_path = target_path
        self.is_live_path = is_live_path
        self.set_active(selected)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(74)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(10)

        thumb = QLabel()
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setFixedSize(48, 48)
        col = CATEGORY_COLORS.get(dominant_category, "#38BDF8")
        thumb.setStyleSheet(
            f"border-radius: 12px; background: rgba(255, 255, 255, 16); color: {col}; font-size: 20px;"
        )
        if cover_full_path:
            THUMB_LOADER.request(thumb, cover_full_path, 48, 48, fallback_text="📁", crop_fill=True)
        else:
            thumb.setText("📁")
        lay.addWidget(thumb)

        info = QVBoxLayout()
        info.setSpacing(1)
        info.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        lbl_name = QLabel(display_name)
        lbl_name.setObjectName("CardTitle")
        lbl_name.setToolTip(target_path)
        lbl_sub = QLabel(subtitle)
        lbl_sub.setObjectName("MutedLabel")
        lbl_stats = QLabel(stats_text)
        lbl_stats.setFont(make_ui_font(8.2, QFont.Weight.DemiBold, tabular=True))
        lbl_stats.setObjectName("MutedLabel")
        info.addWidget(lbl_name)
        info.addWidget(lbl_sub)
        info.addWidget(lbl_stats)
        lay.addLayout(info, 1)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.target_path, self.is_live_path)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.target_path, self.is_live_path)
        super().mouseDoubleClickEvent(event)


class _ExplorerFolderTile(LiquidGlassPanel):
    """Clickable Windows-Explorer-style folder tile displayed right inside the main contents grid."""

    openRequested = Signal(str)  # full_path

    def __init__(
        self,
        *,
        full_path: str,
        name: str,
        item_hint: str,
        mode: ThemeMode,
    ) -> None:
        super().__init__(mode=mode, radius=16.0, elevation=1, hoverable=True)
        self.full_path = full_path
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(168, 162)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        icon = QLabel("📁")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedHeight(92)
        icon.setStyleSheet(
            "border-radius: 10px; background: rgba(56, 189, 248, 0.14); color: #38BDF8; font-size: 38px;"
        )
        lay.addWidget(icon)

        nm = QLabel(name)
        nm.setStyleSheet("font-size: 11.5px; font-weight: 700;")
        nm.setMaximumHeight(18)
        nm.setToolTip(full_path)
        lay.addWidget(nm)

        sub = QLabel(item_hint or "Folder")
        sub.setFont(make_ui_font(8.0, QFont.Weight.Normal, tabular=True))
        sub.setObjectName("MutedLabel")
        lay.addWidget(sub)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.openRequested.emit(self.full_path)
        super().mousePressEvent(event)


class _FileTileCard(LiquidGlassPanel):
    """Acrylic Liquid Glass file/media tile with real multi-format preview, extension badge & manual re-tag menu."""

    reclassifyRequested = Signal(int, str)  # file_id, target_key

    def __init__(
        self,
        *,
        full_path: str,
        filename: str,
        category: str,
        size_bytes: int,
        health_code: str,
        mode: ThemeMode,
        file_id: int | None = None,
    ) -> None:
        super().__init__(mode=mode, radius=16.0, elevation=1, hoverable=True)
        self._file_id = file_id
        self._full_path = full_path
        self.health_code = health_code
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(168, 162)
        if file_id is not None:
            self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.customContextMenuRequested.connect(self._show_retag_menu)

        cl = QVBoxLayout(self)
        cl.setContentsMargins(9, 9, 9, 9)
        cl.setSpacing(5)

        is_broken = health_code != "OK"
        thumb = QLabel()
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setFixedHeight(92)
        ext = os.path.splitext(filename)[1].upper().lstrip(".") or category
        col = "#F59E0B" if is_broken else CATEGORY_COLORS.get(category, "#38BDF8")
        bg_style = "rgba(245, 158, 11, 0.16)" if is_broken else "rgba(0, 0, 0, 0.22)"
        border_style = "border: 1px solid rgba(245, 158, 11, 0.55);" if is_broken else ""
        thumb.setStyleSheet(
            f"border-radius: 10px; background: {bg_style}; {border_style} color: {col}; font-size: 13px; font-weight: 700;"
        )
        if health_code == "EMPTY_0B":
            thumb.setText("⚠ 0 B\nEmpty File")
        elif health_code == "TINY_OR_BROKEN":
            thumb.setText(f"⚠ {ext}\nUnreadable")
        else:
            THUMB_LOADER.request(
                thumb,
                full_path,
                148,
                88,
                fallback_text=ext,
                crop_fill=False,
                size_bytes=size_bytes,
            )
        cl.addWidget(thumb)

        nm = QLabel(filename)
        nm.setStyleSheet("font-size: 11px; font-weight: 600;")
        nm.setMaximumHeight(16)
        nm.setToolTip(
            f"{full_path}\n⚠ Warning: {'Empty 0-byte file' if health_code == 'EMPTY_0B' else 'Tiny/corrupt unreadable file'}"
            if is_broken
            else full_path
        )
        cl.addWidget(nm)

        badge = format_extension_category_badge(filename, category, health_code)
        meta = QLabel(f"{format_bytes(size_bytes)} · {badge}")
        meta.setFont(make_ui_font(8.0, QFont.Weight.DemiBold if is_broken else QFont.Weight.Normal, tabular=True))
        if is_broken:
            meta.setStyleSheet("color: #F59E0B;")
        else:
            meta.setObjectName("MutedLabel")
        cl.addWidget(meta)

    def _show_retag_menu(self, pos: QPoint) -> None:
        if self._file_id is None:
            return
        menu = QMenu(self)
        retag_sub = menu.addMenu("✎  Change Category / Re-Tag")
        for key, label in GalleryClassifier.MANUAL_RETAG_TARGETS:
            act = retag_sub.addAction(label)
            act.triggered.connect(lambda _c=False, k=key: self.reclassifyRequested.emit(int(self._file_id), k))  # type: ignore[arg-type]
        menu.exec(self.mapToGlobal(pos))

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and os.path.exists(self._full_path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._full_path))
        super().mouseDoubleClickEvent(event)


class FoldersView(QWidget):
    """Explorer-Style Live File Manager + Segregated Indexed Folder Browser (Unlimited Paged, 100% Async)."""

    openOrganizeRequested = Signal()

    def __init__(self, db: DatabaseManager, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._db = db
        self._mode = parse_theme_mode(mode)
        self._runs = ScanRunRepository(db)
        self._classifier = GalleryClassifier(db)

        self._root_path: str = ""
        self._current_live_dir: str = ""
        self._run_id: int | None = None
        self._cat_filter: str | None = None
        self._selected_folder: str | None = None
        self._browse_mode: str = "LIVE"  # "LIVE" (Explorer tree) | "INDEXED" (SQLite flat folders)
        self._hide_broken: bool = False
        self._grid_cols: int = 4

        # Explorer Back / Forward history stack
        self._history_back: list[str] = []
        self._history_forward: list[str] = []
        self._breadcrumb_pills: list[LiquidGlassPill] = []
        self._breadcrumb_seps: list[QLabel] = []

        # Batched grid state (zero artificial 120/140 cap!)
        self._live_subfolders: list[LiveFolderEntry] = []
        self._all_live_files: list[LiveFileEntry] = []
        self._rendered_live_offset: int = 0
        self._indexed_records: list[dict[str, object]] = []
        self._indexed_total_count: int = 0
        self._loading_more: bool = False

        self._load_gen = 0
        self._content_gen = 0
        self._folder_cards: list[_FolderCard] = []
        self._grid_tiles: list[QWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 6, 26, 10)
        root.setSpacing(8)

        # Row 1: Explorer Navigation Controls (← Back, → Forward, ↑ Up, ⌂ Root) + Clickable Breadcrumbs
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)

        self.btn_back = LiquidGlassPill("←", variant="glass", mode=self._mode, min_height=34)
        self.btn_back.setToolTip("Back")
        self.btn_back.setEnabled(False)
        self.btn_back.clicked.connect(self.go_back)

        self.btn_forward = LiquidGlassPill("→", variant="glass", mode=self._mode, min_height=34)
        self.btn_forward.setToolTip("Forward")
        self.btn_forward.setEnabled(False)
        self.btn_forward.clicked.connect(self.go_forward)

        self.btn_up = LiquidGlassPill("↑  Up", variant="glass", mode=self._mode, min_height=34)
        self.btn_up.setEnabled(False)
        self.btn_up.clicked.connect(self.go_up_directory)

        self.btn_root = LiquidGlassPill("⌂  Root", variant="glass", mode=self._mode, min_height=34)
        self.btn_root.setEnabled(False)
        self.btn_root.clicked.connect(self.go_drive_root)

        nav_row.addWidget(self.btn_back)
        nav_row.addWidget(self.btn_forward)
        nav_row.addWidget(self.btn_up)
        nav_row.addWidget(self.btn_root)

        # Scrollable Clickable Breadcrumb Bar
        self._crumb_scroll = QScrollArea()
        self._crumb_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._crumb_scroll.setWidgetResizable(True)
        self._crumb_scroll.setFixedHeight(38)
        self._crumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._crumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._crumb_host = QWidget()
        self._crumb_lay = QHBoxLayout(self._crumb_host)
        self._crumb_lay.setContentsMargins(4, 2, 4, 2)
        self._crumb_lay.setSpacing(4)
        self._lbl_path = QLabel("Select a drive or folder to browse")
        self._lbl_path.setStyleSheet("font-size: 12.5px; font-weight: 700;")
        self._crumb_lay.addWidget(self._lbl_path)
        self._crumb_lay.addStretch()
        self._crumb_scroll.setWidget(self._crumb_host)
        nav_row.addWidget(self._crumb_scroll, 1)
        root.addLayout(nav_row)

        # Row 2: Category Filter Pills + Hide 0 B / Broken Toggle (keeps Explorer mode intact!)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self._filter_pills: dict[str | None, LiquidGlassPill] = {}
        filters = (
            (None, "All Files"),
            (FileCategory.PHOTO.value, "Photos"),
            (FileCategory.VIDEO.value, "Videos"),
        )
        for key, label in filters:
            p = LiquidGlassPill(label, variant="glass", mode=self._mode, min_height=30)
            p.set_selected(key is None)
            p.clicked.connect(lambda _c=False, k=key: self._apply_category_filter(k))
            filter_row.addWidget(p)
            self._filter_pills[key] = p
        filter_row.addStretch()

        self.btn_hide_broken = LiquidGlassPill("Hide 0 B / Broken", variant="subtle", mode=self._mode, min_height=30)
        self.btn_hide_broken.setVisible(False)
        self.btn_hide_broken.clicked.connect(self._toggle_hide_broken)
        filter_row.addWidget(self.btn_hide_broken)
        root.addLayout(filter_row)

        # Split: Left Folders List | Right Explorer Folders & Files Grid
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(12)

        self._left_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=1)
        l_lay = QVBoxLayout(self._left_panel)
        l_lay.setContentsMargins(14, 14, 14, 14)
        l_lay.setSpacing(8)

        l_top = QHBoxLayout()
        self._lbl_folders_hdr = QLabel("Folders")
        self._lbl_folders_hdr.setObjectName("SectionTitle")
        l_top.addWidget(self._lbl_folders_hdr, 1)
        self.btn_toggle_indexed = LiquidGlassPill("Indexed Folders", variant="subtle", mode=self._mode, min_height=28)
        self.btn_toggle_indexed.setVisible(False)
        self.btn_toggle_indexed.clicked.connect(self._toggle_browse_mode)
        l_top.addWidget(self.btn_toggle_indexed)
        l_lay.addLayout(l_top)

        f_scroll = QScrollArea()
        f_scroll.setFrameShape(QFrame.Shape.NoFrame)
        f_scroll.setWidgetResizable(True)
        self._folders_host = QWidget()
        self._folders_lay = QVBoxLayout(self._folders_host)
        self._folders_lay.setContentsMargins(2, 4, 2, 10)
        self._folders_lay.setSpacing(8)
        self._folders_lay.addStretch()
        f_scroll.setWidget(self._folders_host)
        l_lay.addWidget(f_scroll, 1)
        splitter.addWidget(self._left_panel)

        self._right_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=1)
        r_lay = QVBoxLayout(self._right_panel)
        r_lay.setContentsMargins(16, 14, 16, 12)
        r_lay.setSpacing(8)
        self._lbl_contents_hdr = QLabel("Files & Folders")
        self._lbl_contents_hdr.setObjectName("SectionTitle")
        self._lbl_contents_hdr.setWordWrap(True)
        r_lay.addWidget(self._lbl_contents_hdr)

        self._contents_scroll = QScrollArea()
        self._contents_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._contents_scroll.setWidgetResizable(True)
        self._contents_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._contents_scroll.verticalScrollBar().valueChanged.connect(self._on_contents_scrolled)

        self._contents_host = QWidget()
        self._contents_outer = QVBoxLayout(self._contents_host)
        self._contents_outer.setContentsMargins(2, 4, 2, 12)
        self._contents_outer.setSpacing(12)

        self._contents_grid = QGridLayout()
        self._contents_grid.setContentsMargins(0, 0, 0, 0)
        self._contents_grid.setSpacing(12)
        self._contents_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._contents_outer.addLayout(self._contents_grid)

        self._empty_lbl = QLabel("Select a drive or folder from Drives to browse its subfolders, photos, videos, and documents.")
        self._empty_lbl.setObjectName("MutedLabel")
        self._empty_lbl.setWordWrap(True)
        self._empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._contents_outer.addWidget(self._empty_lbl)

        # Pager Footer for large folders (infinite-scroll + Load More / Load All — zero 140-item cap!)
        self._pager_row = QWidget()
        pager_lay = QHBoxLayout(self._pager_row)
        pager_lay.setContentsMargins(4, 6, 4, 6)
        pager_lay.setSpacing(10)
        pager_lay.addStretch()
        self._lbl_pager_info = QLabel("")
        self._lbl_pager_info.setObjectName("MutedLabel")
        pager_lay.addWidget(self._lbl_pager_info)
        self.btn_load_more = LiquidGlassPill(f"Load Next {_FOLDERS_PAGE_SIZE}", variant="glass", mode=self._mode, min_height=32)
        self.btn_load_more.clicked.connect(self.load_more_files)
        pager_lay.addWidget(self.btn_load_more)
        self.btn_load_all = LiquidGlassPill("Load All Remaining", variant="subtle", mode=self._mode, min_height=32)
        self.btn_load_all.clicked.connect(self.load_all_files)
        pager_lay.addWidget(self.btn_load_all)
        pager_lay.addStretch()
        self._pager_row.setVisible(False)
        self._contents_outer.addWidget(self._pager_row)
        self._contents_outer.addStretch()

        self._contents_scroll.setWidget(self._contents_host)
        r_lay.addWidget(self._contents_scroll, 1)
        splitter.addWidget(self._right_panel)
        splitter.setSizes([310, 760])
        root.addWidget(splitter, 1)

        # Touchscreen: finger-drag kinetic scrolling on every scroll area.
        enable_touch_scrolling(self)

    @property
    def current_directory(self) -> str:
        return self._current_live_dir

    @property
    def visible_tile_count(self) -> int:
        return len(self._grid_tiles)

    def _compute_grid_cols(self) -> int:
        avail = max(360, self._contents_scroll.viewport().width() - 16)
        return max(2, min(8, avail // 180))

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        new_cols = self._compute_grid_cols()
        if new_cols != self._grid_cols and self._grid_tiles:
            self._grid_cols = new_cols
            for idx, tile in enumerate(self._grid_tiles):
                self._contents_grid.addWidget(tile, idx // new_cols, idx % new_cols)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        """Update existing glass surfaces in-place (<5ms, zero DB or disk reloads)."""
        self._mode = parse_theme_mode(mode)
        self._left_panel.set_theme_mode(self._mode)
        self._right_panel.set_theme_mode(self._mode)
        for p in (
            self.btn_back,
            self.btn_forward,
            self.btn_up,
            self.btn_root,
            self.btn_toggle_indexed,
            self.btn_hide_broken,
            self.btn_load_more,
            self.btn_load_all,
            *self._filter_pills.values(),
            *self._breadcrumb_pills,
        ):
            p.set_theme_mode(self._mode)
        for c in self._folder_cards:
            c.set_theme_mode(self._mode)
        for t in self._grid_tiles:
            if hasattr(t, "set_theme_mode"):
                t.set_theme_mode(self._mode)  # type: ignore[attr-defined]

    def open_drive(self, root_path: str, run_id: int | None = None) -> None:
        """Open a drive or selected folder immediately in Explorer mode (non-blocking)."""
        norm_root = os.path.normpath(root_path)
        if len(norm_root) == 2 and norm_root[1] == ":":
            norm_root += "\\"
        self._root_path = norm_root
        self._history_back.clear()
        self._history_forward.clear()
        self._run_id = run_id
        self._browse_mode = "LIVE"
        self.btn_toggle_indexed.setVisible(run_id is not None)
        self.btn_toggle_indexed.set_selected(False)
        self.btn_toggle_indexed.setText("Indexed Folders")
        self.btn_root.setEnabled(bool(norm_root))
        self.navigate_to(norm_root, push_history=False)

    def load_run(self, run_id: int) -> None:
        """Link an indexed SQLite scan run asynchronously without blocking the UI thread."""
        self._run_id = run_id
        self._load_gen += 1
        gen = self._load_gen

        def _fetch():
            return self._runs.get_run(run_id)

        def _done(run) -> None:
            if gen != self._load_gen or run is None:
                return
            self._root_path = run.root_path
            self.btn_toggle_indexed.setVisible(True)
            if not self._current_live_dir or not os.path.isdir(self._current_live_dir):
                self._current_live_dir = run.root_path
            if self._browse_mode == "INDEXED":
                self._load_indexed_folders_async()
            elif os.path.isdir(self._current_live_dir):
                self._load_live_dir_async(self._current_live_dir)

        run_async(_fetch, _done)

    def navigate_to(self, dir_path: str, *, push_history: bool = True) -> None:
        """Navigate Explorer to `dir_path`, recording Back/Forward history cleanly."""
        if not dir_path or not os.path.isdir(dir_path):
            return
        norm_target = os.path.normpath(dir_path)
        if len(norm_target) == 2 and norm_target[1] == ":":
            norm_target += "\\"

        if push_history and self._current_live_dir and os.path.normcase(self._current_live_dir) != os.path.normcase(norm_target):
            self._history_back.append(self._current_live_dir)
            self._history_forward.clear()

        self._browse_mode = "LIVE"
        self.btn_toggle_indexed.set_selected(False)
        self.btn_toggle_indexed.setText("Indexed Folders")
        self._load_live_dir_async(norm_target)

    def go_back(self) -> None:
        if not self._history_back:
            return
        prev = self._history_back.pop()
        if self._current_live_dir:
            self._history_forward.append(self._current_live_dir)
        self._load_live_dir_async(prev)

    def go_forward(self) -> None:
        if not self._history_forward:
            return
        nxt = self._history_forward.pop()
        if self._current_live_dir:
            self._history_back.append(self._current_live_dir)
        self._load_live_dir_async(nxt)

    def go_drive_root(self) -> None:
        if self._root_path:
            self.navigate_to(self._root_path, push_history=True)

    def go_up_directory(self) -> None:
        if not self._current_live_dir or not self._root_path:
            return
        cur_norm = os.path.normpath(self._current_live_dir)
        root_norm = os.path.normpath(self._root_path)
        if os.path.normcase(cur_norm) == os.path.normcase(root_norm):
            return
        parent = os.path.dirname(cur_norm)
        if parent and len(parent) >= len(root_norm.rstrip("\\/")):
            self.navigate_to(parent, push_history=True)
        else:
            self.navigate_to(self._root_path, push_history=True)

    def _toggle_browse_mode(self) -> None:
        if self._run_id is None:
            return
        if self._browse_mode == "LIVE":
            self._browse_mode = "INDEXED"
            self.btn_toggle_indexed.set_selected(True)
            self.btn_toggle_indexed.setText("Indexed Folders ✓")
            self._load_indexed_folders_async()
        else:
            self._browse_mode = "LIVE"
            self.btn_toggle_indexed.set_selected(False)
            self.btn_toggle_indexed.setText("Indexed Folders")
            if self._current_live_dir:
                self._load_live_dir_async(self._current_live_dir)

    def _apply_category_filter(self, cat: str | None) -> None:
        """Apply category filter while keeping Explorer folder browsing intact (never hijacking navigation)."""
        self._cat_filter = cat
        for k, pill in self._filter_pills.items():
            pill.set_selected(k == cat)
        if self._browse_mode == "INDEXED" and self._run_id is not None:
            self._load_indexed_folders_async()
        elif self._current_live_dir:
            self._load_live_dir_async(self._current_live_dir)

    def _toggle_hide_broken(self) -> None:
        self._hide_broken = not self._hide_broken
        self.btn_hide_broken.set_selected(self._hide_broken)
        if self._browse_mode == "LIVE":
            self._render_live_grid_from_cache(reset_scroll=False)
        else:
            self._render_indexed_grid_from_cache(reset_scroll=False)

    def _rebuild_breadcrumbs(self, dir_path: str) -> None:
        for p in self._breadcrumb_pills:
            self._crumb_lay.removeWidget(p)
            p.deleteLater()
        self._breadcrumb_pills.clear()
        for sep in self._breadcrumb_seps:
            self._crumb_lay.removeWidget(sep)
            sep.deleteLater()
        self._breadcrumb_seps.clear()

        if not dir_path:
            self._lbl_path.setVisible(True)
            self._lbl_path.setText("Select a drive or folder to browse")
            return

        self._lbl_path.setVisible(False)
        root_norm = os.path.normpath(self._root_path or dir_path)
        cur_norm = os.path.normpath(dir_path)

        segments: list[tuple[str, str]] = []
        try:
            rel = os.path.relpath(cur_norm, root_norm)
        except ValueError:
            rel = "."

        root_label = os.path.basename(root_norm.rstrip("\\/")) or root_norm
        segments.append((root_label, root_norm))
        if rel not in (".", "") and not rel.startswith(".."):
            acc = root_norm
            for part in rel.replace("/", "\\").split("\\"):
                if not part:
                    continue
                acc = os.path.join(acc, part)
                segments.append((part, acc))

        insert_pos = 0
        for idx, (label, seg_path) in enumerate(segments):
            if idx > 0:
                sep = QLabel("›")
                sep.setObjectName("MutedLabel")
                sep.setStyleSheet("font-size: 13px; font-weight: 700; padding: 0 2px;")
                self._crumb_lay.insertWidget(insert_pos, sep)
                self._breadcrumb_seps.append(sep)
                insert_pos += 1
            pill = LiquidGlassPill(label, variant="subtle", mode=self._mode, min_height=26)
            pill.set_selected(idx == len(segments) - 1)
            pill.setToolTip(seg_path)
            pill.clicked.connect(lambda _c=False, target=seg_path: self.navigate_to(target, push_history=True))
            self._crumb_lay.insertWidget(insert_pos, pill)
            self._breadcrumb_pills.append(pill)
            insert_pos += 1

    def _clear_folder_cards(self) -> None:
        for c in self._folder_cards:
            self._folders_lay.removeWidget(c)
            c.deleteLater()
        self._folder_cards.clear()

    def _clear_grid_tiles(self) -> None:
        for w in self._grid_tiles:
            self._contents_grid.removeWidget(w)
            w.deleteLater()
        self._grid_tiles.clear()

    def _on_contents_scrolled(self, value: int) -> None:
        sb = self._contents_scroll.verticalScrollBar()
        if sb.maximum() > 0 and value >= sb.maximum() - 260:
            self.load_more_files()

    def load_more_files(self) -> None:
        """Append the next batch of 120 file tiles smoothly without blocking UI."""
        if self._browse_mode == "LIVE":
            if self._rendered_live_offset >= len(self._all_live_files):
                return
            end = min(len(self._all_live_files), self._rendered_live_offset + _FOLDERS_PAGE_SIZE)
            chunk = self._all_live_files[self._rendered_live_offset : end]
            self._rendered_live_offset = end
            self._append_live_file_tiles(chunk)
            self._refresh_live_header_and_pager()
        elif self._selected_folder is not None and not self._loading_more:
            if len(self._indexed_records) >= self._indexed_total_count:
                return
            self._load_indexed_folder_items_async(self._selected_folder, reset=False, page_limit=_FOLDERS_PAGE_SIZE)

    def load_all_files(self) -> None:
        """Load all remaining files in the active folder."""
        if self._browse_mode == "LIVE":
            if self._rendered_live_offset >= len(self._all_live_files):
                return
            chunk = self._all_live_files[self._rendered_live_offset :]
            self._rendered_live_offset = len(self._all_live_files)
            self._append_live_file_tiles(chunk)
            self._refresh_live_header_and_pager()
        elif self._selected_folder is not None and not self._loading_more:
            rem = max(0, self._indexed_total_count - len(self._indexed_records))
            if rem > 0:
                self._load_indexed_folder_items_async(self._selected_folder, reset=False, page_limit=rem)

    # ---- Async Explorer Live File Manager ----
    def _load_live_dir_async(self, dir_path: str) -> None:
        self._current_live_dir = dir_path
        self._load_gen += 1
        gen = self._load_gen

        self._rebuild_breadcrumbs(dir_path)
        cur_norm = os.path.normcase(os.path.normpath(dir_path))
        root_norm = os.path.normcase(os.path.normpath(self._root_path)) if self._root_path else cur_norm
        self.btn_up.setEnabled(cur_norm != root_norm)
        self.btn_back.setEnabled(bool(self._history_back))
        self.btn_forward.setEnabled(bool(self._history_forward))
        self.btn_root.setEnabled(bool(self._root_path))
        self._lbl_folders_hdr.setText("Loading subfolders…")
        self._lbl_contents_hdr.setText("Loading folder contents…")
        self._contents_scroll.verticalScrollBar().setValue(0)

        cat_filter = self._cat_filter
        root_path = self._root_path or dir_path

        def _worker():
            return list_live_directory(dir_path, root_path, category_filter=cat_filter, limit=None)

        def _done(result: tuple[list[LiveFolderEntry], list[LiveFileEntry], int]) -> None:
            if gen != self._load_gen:
                return
            folders, files, _total_files = result
            self._live_subfolders = folders
            self._all_live_files = files
            self._render_live_sidebar(folders)
            self._render_live_grid_from_cache(reset_scroll=True)

        run_async(_worker, _done)

    def _render_live_sidebar(self, folders: list[LiveFolderEntry]) -> None:
        self._clear_folder_cards()
        self._lbl_folders_hdr.setText(f"Subfolders ({len(folders):,})")
        for idx, fld in enumerate(folders):
            card = _FolderCard(
                target_path=fld.full_path,
                display_name=fld.name,
                subtitle=fld.item_hint or "Folder",
                stats_text="Click to open",
                dominant_category=FileCategory.OTHER.value,
                cover_full_path=None,
                is_live_path=True,
                mode=self._mode,
                selected=False,
            )
            card.clicked.connect(self._on_folder_clicked)
            card.doubleClicked.connect(self._on_folder_clicked)
            self._folders_lay.insertWidget(idx, card)
            self._folder_cards.append(card)

    def _render_live_grid_from_cache(self, *, reset_scroll: bool = True) -> None:
        keep_count = _FOLDERS_PAGE_SIZE if reset_scroll else max(_FOLDERS_PAGE_SIZE, self._rendered_live_offset)
        self._clear_grid_tiles()
        if reset_scroll:
            self._contents_scroll.verticalScrollBar().setValue(0)
        self._grid_cols = self._compute_grid_cols()
        cols = self._grid_cols

        # 1. Explorer Folder Tiles right at the top of the contents grid!
        for fld in self._live_subfolders:
            ftile = _ExplorerFolderTile(
                full_path=fld.full_path,
                name=fld.name,
                item_hint=fld.item_hint,
                mode=self._mode,
            )
            ftile.openRequested.connect(lambda target: self.navigate_to(target, push_history=True))
            idx = len(self._grid_tiles)
            self._contents_grid.addWidget(ftile, idx // cols, idx % cols)
            self._grid_tiles.append(ftile)

        # 2. Render first page (or preserve currently loaded count when toggling filters!)
        first_end = min(len(self._all_live_files), keep_count)
        self._rendered_live_offset = first_end
        self._append_live_file_tiles(self._all_live_files[:first_end])

        if not self._grid_tiles:
            self._empty_lbl.setText(
                "No subfolders or matching files inside this folder."
                if not self._cat_filter
                else f"No {self._cat_filter.title()} files directly inside this folder."
            )
            self._empty_lbl.setVisible(True)
        else:
            self._empty_lbl.setVisible(False)
        self._refresh_live_header_and_pager()

    def _append_live_file_tiles(self, entries: list[LiveFileEntry]) -> None:
        cols = self._grid_cols
        for f in entries:
            if self._hide_broken and f.health_code != "OK":
                continue
            tile = _FileTileCard(
                full_path=f.full_path,
                filename=f.name,
                category=f.category,
                size_bytes=f.size_bytes,
                health_code=f.health_code,
                mode=self._mode,
            )
            idx = len(self._grid_tiles)
            self._contents_grid.addWidget(tile, idx // cols, idx % cols)
            self._grid_tiles.append(tile)
        self._empty_lbl.setVisible(len(self._grid_tiles) == 0)

    def _refresh_live_header_and_pager(self) -> None:
        broken_cnt = sum(1 for f in self._all_live_files if f.health_code != "OK")
        if broken_cnt > 0 or self._hide_broken:
            self.btn_hide_broken.setVisible(True)
            self.btn_hide_broken.setText(
                f"Hidden 0 B / Broken ({broken_cnt:,})" if self._hide_broken else f"Hide 0 B / Broken ({broken_cnt:,})"
            )
            self.btn_hide_broken.set_selected(self._hide_broken)
        else:
            self.btn_hide_broken.setVisible(False)

        folder_name = os.path.basename(self._current_live_dir.rstrip("\\/")) or self._current_live_dir
        n_dirs = len(self._live_subfolders)
        total_files = len(self._all_live_files)
        loaded_files = self._rendered_live_offset
        if loaded_files < total_files:
            self._lbl_contents_hdr.setText(
                f"{folder_name}  ·  {n_dirs:,} folders · {total_files:,} files ({loaded_files:,} loaded)"
            )
            rem = total_files - loaded_files
            next_sz = min(_FOLDERS_PAGE_SIZE, rem)
            self._lbl_pager_info.setText(f"Showing {loaded_files:,} of {total_files:,} files")
            self.btn_load_more.setText(f"Load Next {next_sz:,}")
            self.btn_load_all.setText(f"Load All Remaining ({rem:,})")
            self.btn_load_more.setEnabled(True)
            self.btn_load_all.setEnabled(True)
            self._pager_row.setVisible(True)
        else:
            self._lbl_contents_hdr.setText(f"{folder_name}  ·  {n_dirs:,} folders · {total_files:,} files")
            self._pager_row.setVisible(False)

    # ---- Async Indexed Segregated Folders (SQLite GROUP BY, Unlimited Paged) ----
    def _load_indexed_folders_async(self) -> None:
        if self._run_id is None:
            return
        self._load_gen += 1
        gen = self._load_gen
        run_id = self._run_id
        cat = self._cat_filter
        self._lbl_path.setVisible(True)
        for p in self._breadcrumb_pills:
            p.setVisible(False)
        for sep in self._breadcrumb_seps:
            sep.setVisible(False)
        self._lbl_path.setText(f"Indexed Segregated View · {self._root_path}")
        self._lbl_folders_hdr.setText("Loading segregated folders…")

        def _worker():
            return self._classifier.get_folder_groups(run_id, category_filter=cat, limit=1000)

        def _done(groups: list[FolderGroupSummary]) -> None:
            if gen != self._load_gen:
                return
            self._clear_folder_cards()
            self._lbl_folders_hdr.setText(f"Indexed Folders ({len(groups):,})")
            if not groups:
                self._clear_grid_tiles()
                self._pager_row.setVisible(False)
                self._empty_lbl.setText("No indexed folders match this category filter.")
                self._empty_lbl.setVisible(True)
                return

            if self._selected_folder is None or all(g.folder_rel_dir != self._selected_folder for g in groups):
                self._selected_folder = groups[0].folder_rel_dir

            for idx, grp in enumerate(groups):
                cover_full = join_rel_path(self._root_path, grp.cover_rel_path) if grp.cover_rel_path else None
                card = _FolderCard(
                    target_path=grp.folder_rel_dir,
                    display_name=grp.display_name,
                    subtitle=grp.folder_rel_dir or "Root Folder",
                    stats_text=f"{grp.item_count:,} items  ·  {format_bytes(grp.total_bytes)}",
                    dominant_category=grp.dominant_category,
                    cover_full_path=cover_full,
                    is_live_path=False,
                    mode=self._mode,
                    selected=(grp.folder_rel_dir == self._selected_folder),
                )
                card.clicked.connect(self._on_folder_clicked)
                self._folders_lay.insertWidget(idx, card)
                self._folder_cards.append(card)

            if self._selected_folder is not None:
                self._load_indexed_folder_items_async(self._selected_folder, reset=True)

        run_async(_worker, _done)

    def _on_folder_clicked(self, target_path: str, is_live: bool) -> None:
        if is_live:
            self.navigate_to(target_path, push_history=True)
            return
        self._selected_folder = target_path
        for c in self._folder_cards:
            c.set_active(c.target_path == target_path)
        self._load_indexed_folder_items_async(target_path, reset=True)

    def _load_indexed_folder_items_async(
        self,
        folder_rel_dir: str,
        *,
        reset: bool = True,
        page_limit: int = _FOLDERS_PAGE_SIZE,
    ) -> None:
        if self._run_id is None:
            return
        if reset:
            self._content_gen += 1
            self._indexed_records = []
            self._indexed_total_count = 0
            self._loading_more = True
            self._lbl_contents_hdr.setText(f"Loading {folder_rel_dir or 'Root Folder'}…")
        else:
            if self._loading_more:
                return
            self._loading_more = True
            self.btn_load_more.setEnabled(False)
            self.btn_load_all.setEnabled(False)

        gen = self._content_gen
        run_id = self._run_id
        cat = self._cat_filter
        offset = 0 if reset else len(self._indexed_records)

        def _worker():
            tot = (
                self._classifier.get_folder_item_count(run_id, folder_rel_dir, category_filter=cat)
                if reset
                else self._indexed_total_count
            )
            batch = self._classifier.get_folder_items(
                run_id,
                folder_rel_dir,
                category_filter=cat,
                limit=page_limit,
                offset=offset,
            )
            enriched: list[dict[str, object]] = []
            for rec in batch:
                row = dict(rec)
                full = join_rel_path(self._root_path, str(row["rel_path"]))
                row["full_path"] = full
                _ok, health = classify_file_health(full, int(row["size_bytes"]), str(row.get("extension") or ""))
                row["health_code"] = health
                enriched.append(row)
            return tot, enriched

        def _done(payload: tuple[int, list[dict[str, object]]]) -> None:
            if gen != self._content_gen:
                return
            self._loading_more = False
            tot, batch = payload
            if reset:
                self._indexed_total_count = max(tot, len(batch))
                self._indexed_records = batch
                self._render_indexed_grid_from_cache(reset_scroll=True)
            else:
                self._indexed_records.extend(batch)
                self._append_indexed_tiles(batch)
                self._refresh_indexed_header_and_pager(folder_rel_dir)

        run_async(_worker, _done)

    def _render_indexed_grid_from_cache(self, *, reset_scroll: bool = True) -> None:
        self._clear_grid_tiles()
        if reset_scroll:
            self._contents_scroll.verticalScrollBar().setValue(0)
        self._grid_cols = self._compute_grid_cols()
        self._append_indexed_tiles(self._indexed_records)
        if not self._grid_tiles:
            self._empty_lbl.setText("No files in this folder match the active filter.")
            self._empty_lbl.setVisible(True)
        else:
            self._empty_lbl.setVisible(False)
        self._refresh_indexed_header_and_pager(self._selected_folder or "")

    def _append_indexed_tiles(self, records: list[dict[str, object]]) -> None:
        cols = self._grid_cols
        for rec in records:
            health = str(rec.get("health_code") or "OK")
            if self._hide_broken and health != "OK":
                continue
            fid = int(rec["file_id"]) if rec.get("file_id") is not None else None
            tile = _FileTileCard(
                full_path=str(rec["full_path"]),
                filename=str(rec["filename"]),
                category=str(rec["category"]),
                size_bytes=int(rec["size_bytes"]),
                health_code=health,
                mode=self._mode,
                file_id=fid,
            )
            if fid is not None:
                tile.reclassifyRequested.connect(self._on_manual_reclassify)
            idx = len(self._grid_tiles)
            self._contents_grid.addWidget(tile, idx // cols, idx % cols)
            self._grid_tiles.append(tile)
        self._empty_lbl.setVisible(len(self._grid_tiles) == 0)

    def _on_manual_reclassify(self, file_id: int, target_key: str) -> None:
        self._classifier.override_file_classification(file_id, target_key)
        if self._browse_mode == "INDEXED" and self._selected_folder is not None:
            self._load_indexed_folder_items_async(self._selected_folder, reset=True)

    def _refresh_indexed_header_and_pager(self, folder_rel_dir: str) -> None:
        broken_cnt = sum(1 for r in self._indexed_records if str(r.get("health_code") or "OK") != "OK")
        if broken_cnt > 0 or self._hide_broken:
            self.btn_hide_broken.setVisible(True)
            self.btn_hide_broken.setText(
                f"Hidden 0 B / Broken ({broken_cnt:,})" if self._hide_broken else f"Hide 0 B / Broken ({broken_cnt:,})"
            )
            self.btn_hide_broken.set_selected(self._hide_broken)
        else:
            self.btn_hide_broken.setVisible(False)

        disp = folder_rel_dir or "Root Folder"
        loaded = len(self._indexed_records)
        total = max(self._indexed_total_count, loaded)
        if loaded < total:
            self._lbl_contents_hdr.setText(f"{disp}  ·  {total:,} total ({loaded:,} loaded)")
            rem = total - loaded
            next_sz = min(_FOLDERS_PAGE_SIZE, rem)
            self._lbl_pager_info.setText(f"Showing {loaded:,} of {total:,} items")
            self.btn_load_more.setText(f"Load Next {next_sz:,}")
            self.btn_load_all.setText(f"Load All Remaining ({rem:,})")
            self.btn_load_more.setEnabled(True)
            self.btn_load_all.setEnabled(True)
            self._pager_row.setVisible(True)
        else:
            self._lbl_contents_hdr.setText(f"{disp}  ·  {total:,} items")
            self._pager_row.setVisible(False)
