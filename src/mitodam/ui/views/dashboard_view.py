"""Home / Scan & Scope View: Multi-Folder Strict Scoping, Responsive Scrollable Layout & Consent-First Flow."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mitodam.config import FileCategory
from mitodam.core.drive_scanner import ScanProgress, ScanResult
from mitodam.platform.win32_drives import DriveInfo, discover_drives, resolve_volume_for_path
from mitodam.ui.theme.tokens import (
    CATEGORY_COLORS,
    ThemeMode,
    format_bytes,
    make_ui_font,
    parse_theme_mode,
)
from mitodam.ui.widgets.async_loader import run_async
from mitodam.ui.widgets.frosted_card import ChooseFolderCard, DriveCard
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill
from mitodam.ui.widgets.storage_donut import StorageDonutChart

_ALL_CATS: tuple[tuple[str, str], ...] = (
    (FileCategory.PHOTO.value, "Photos"),
    (FileCategory.VIDEO.value, "Videos"),
    (FileCategory.SCREENSHOT.value, "Screenshots"),
    (FileCategory.HANDWRITING.value, "Handwriting"),
    (FileCategory.DOCUMENT.value, "Documents"),
    (FileCategory.AUDIO.value, "Audio"),
    (FileCategory.ARCHIVE.value, "Archives"),
    (FileCategory.BACKUP.value, "Backups"),
    (FileCategory.OTHER.value, "Other"),
)


class _FolderChip(LiquidGlassPill):
    """Removable acrylic pill chip representing one selected folder in multi-folder mode."""

    removeRequested = Signal(str)  # folder_path

    def __init__(self, folder_path: str, mode: ThemeMode, parent=None) -> None:
        base = os.path.basename(folder_path.rstrip("\\/")) or folder_path
        if len(base) > 24:
            base = base[:21] + "…"
        super().__init__(f"▤  {base}   ✕", variant="glass", mode=mode, min_height=30, parent=parent)
        self.folder_path = folder_path
        self.set_selected(True)
        self.setToolTip(f"{folder_path}\nClick to remove this folder from the scan list")
        self.clicked.connect(lambda: self.removeRequested.emit(self.folder_path))


class DashboardView(QWidget):
    """Consent-First Drive & Multi-Folder Command Center with responsive zero-overlap scrollable layout."""

    targetChanged = Signal(str)                # primary target path
    targetsChanged = Signal(list)              # list[str] of selected target paths
    startScanRequested = Signal(str)           # single-root compat signal
    startMultiScanRequested = Signal(list)     # list[str] strict folder/drive scan roots
    resumeScanRequested = Signal(int, str)     # run_id, root_path
    pauseScanRequested = Signal()
    dedupeScopeRequested = Signal(int, list)   # run_id, selected_categories
    organizeScopeRequested = Signal(int, list) # run_id, selected_categories
    recoverDeletedRequested = Signal(str)      # optional pre-scan deleted file recovery on selected target
    runAnalysisRequested = Signal(int)         # backwards-compat signal

    def __init__(
        self,
        mode: ThemeMode | bool = ThemeMode.LIQUID,
        *,
        preloaded_drives: list[DriveInfo] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._drives: list[DriveInfo] = []
        self._drive_cards: list[DriveCard] = []
        self._selected_root: str | None = None
        self._selected_drive: DriveInfo | None = None
        self._selected_folders: list[str] = []
        self._folder_chips: list[_FolderChip] = []
        self._active_run_id: int | None = None
        self._resumable_run: tuple[int, str] | None = None
        self._preloaded_drives = preloaded_drives
        self._all_categories_mode: bool = True
        self._selected_categories: set[str] = {c for c, _ in _ALL_CATS}

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(26, 4, 26, 8)
        root_layout.setSpacing(10)

        # Clean spatial header
        hdr = QHBoxLayout()
        hdr_text = QVBoxLayout()
        hdr_text.setSpacing(2)
        title = QLabel("Scan & Scope · Drives or Specific Folders")
        title.setObjectName("DisplayTitle")
        sub = QLabel(
            "Select a drive or add one or more specific folders below — scanning, deduplication & organization stay strictly inside your chosen scope."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        hdr_text.addWidget(title)
        hdr_text.addWidget(sub)
        hdr.addLayout(hdr_text, 1)

        self.btn_recover_deleted = LiquidGlassPill("↺  Recover Deleted Files", variant="subtle", mode=self._mode, min_height=34)
        self.btn_recover_deleted.setToolTip(
            "Optional pre-scan: safely recover deleted files into a separate output folder before scanning & deduplicating"
        )
        self.btn_recover_deleted.clicked.connect(self._on_recover_deleted)

        self.btn_refresh = LiquidGlassPill("↻  Refresh", variant="glass", mode=self._mode, min_height=34)
        self.btn_refresh.clicked.connect(self.refresh_drives)
        hdr.addWidget(self.btn_recover_deleted)
        hdr.addWidget(self.btn_refresh)
        root_layout.addLayout(hdr)

        # Horizontal Drive Glass Cards Strip
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(134)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._drives_container = QWidget()
        self._drives_layout = QHBoxLayout(self._drives_container)
        self._drives_layout.setContentsMargins(2, 2, 2, 4)
        self._drives_layout.setSpacing(12)

        self._choose_card = ChooseFolderCard(mode=self._mode)
        self._choose_card.clicked.connect(self._pick_and_add_folder)
        self._drives_layout.addWidget(self._choose_card)
        self._drives_layout.addStretch()
        scroll.setWidget(self._drives_container)
        root_layout.addWidget(scroll)

        # Multi-Folder Input + Add (+) / Clear Bar
        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        lbl_fp = QLabel("Folder Scope:")
        lbl_fp.setStyleSheet("font-size: 12px; font-weight: 700;")
        self.txt_folder_path = QLineEdit()
        self.txt_folder_path.setPlaceholderText(
            r"Type or paste a specific folder path (e.g. D:\Photos\2025) and press Enter or click + Add Folder…"
        )
        self.txt_folder_path.setMinimumHeight(34)
        self.txt_folder_path.returnPressed.connect(self._add_typed_folder_path)

        self.btn_browse_folder = LiquidGlassPill("+  Add Folder", variant="glass", mode=self._mode, min_height=34)
        self.btn_browse_folder.setToolTip("Open native folder picker and add one or more folders to scan exclusively")
        self.btn_browse_folder.clicked.connect(self._pick_and_add_folder)

        self.btn_set_path = LiquidGlassPill("+  Add Path", variant="glass", mode=self._mode, min_height=34)
        self.btn_set_path.clicked.connect(self._add_typed_folder_path)

        self.btn_clear_folders = LiquidGlassPill("Clear Folders", variant="subtle", mode=self._mode, min_height=34)
        self.btn_clear_folders.setVisible(False)
        self.btn_clear_folders.clicked.connect(self._clear_selected_folders)

        folder_row.addWidget(lbl_fp)
        folder_row.addWidget(self.txt_folder_path, 1)
        folder_row.addWidget(self.btn_browse_folder)
        folder_row.addWidget(self.btn_set_path)
        folder_row.addWidget(self.btn_clear_folders)
        root_layout.addLayout(folder_row)

        # Dynamic Removable Selected-Folders Chip Strip (takes 0px when in full-drive mode!)
        self._chips_scroll = QScrollArea()
        self._chips_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._chips_scroll.setWidgetResizable(True)
        self._chips_scroll.setFixedHeight(42)
        self._chips_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._chips_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._chips_host = QWidget()
        self._chips_lay = QHBoxLayout(self._chips_host)
        self._chips_lay.setContentsMargins(0, 2, 0, 2)
        self._chips_lay.setSpacing(8)
        self._chips_lay.addStretch()
        self._chips_scroll.setWidget(self._chips_host)
        self._chips_scroll.setVisible(False)
        root_layout.addWidget(self._chips_scroll)

        # Center Spatial Two-Column Stage: Storage Donut | Scrollable Target/Telemetry + Pinned Actions
        mid = QHBoxLayout()
        mid.setSpacing(14)

        self._donut_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=2)
        d_lay = QVBoxLayout(self._donut_panel)
        d_lay.setContentsMargins(18, 16, 18, 14)
        d_lay.setSpacing(6)
        d_hdr = QLabel("Scoped Inventory Composition")
        d_hdr.setObjectName("SectionTitle")
        d_lay.addWidget(d_hdr)
        self.donut_chart = StorageDonutChart(mode=self._mode)
        d_lay.addWidget(self.donut_chart, 1)
        d_hint = QLabel("Hover any arc to inspect GB / MB size & file count")
        d_hint.setObjectName("MutedLabel")
        d_hint.setWordWrap(True)
        d_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        d_lay.addWidget(d_hint)
        mid.addWidget(self._donut_panel, 4)

        self._summary_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=2)
        panel_outer = QVBoxLayout(self._summary_panel)
        panel_outer.setContentsMargins(20, 16, 20, 16)
        panel_outer.setSpacing(10)

        # Smooth Scrollable Details Container — guarantees zero overlapping/clipped text at any window size!
        self._details_scroll = QScrollArea()
        self._details_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._details_scroll.setWidgetResizable(True)
        self._details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._details_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        details_host = QWidget()
        s_lay = QVBoxLayout(details_host)
        s_lay.setContentsMargins(2, 2, 8, 6)
        s_lay.setSpacing(12)

        # Target Title + Explicit Coverage Status Pill (clean wrapping, never collides!)
        top_info = QHBoxLayout()
        top_info.setSpacing(10)
        self.lbl_target = QLabel("No Drive or Folder Selected")
        self.lbl_target.setStyleSheet("font-size: 16px; font-weight: 700; letter-spacing: -0.2px;")
        self.lbl_target.setWordWrap(True)
        self.lbl_target.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.lbl_coverage = QLabel("Not Scanned Yet")
        self.lbl_coverage.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #38BDF8; "
            "background: rgba(56, 189, 248, 28); border-radius: 10px; padding: 4px 10px;"
        )
        self.lbl_coverage.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_info.addWidget(self.lbl_target, 1)
        top_info.addWidget(self.lbl_coverage, 0, Qt.AlignmentFlag.AlignTop)
        s_lay.addLayout(top_info)

        # Accurate KPI Telemetry Row (shows Volume Used ONLY in Full-Drive mode; shows Scoped Folder metrics in Folder mode!)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.kpi_vol_used = self._make_kpi("Volume Used (Windows)", "—", "Exact bytes shown on select")
        self.kpi_scoped_folders = self._make_kpi("Selected Scope", "1 Folder", "Strictly folder-scoped")
        self.kpi_scoped_folders.setVisible(False)
        self.kpi_indexed = self._make_kpi("Indexed Files Total", "0 B", "0 files scanned")
        self.kpi_savings = self._make_kpi("Est. Reclaimable", "—", "After on-demand dedupe")
        kpi_row.addWidget(self.kpi_vol_used, 1)
        kpi_row.addWidget(self.kpi_scoped_folders, 1)
        kpi_row.addWidget(self.kpi_indexed, 1)
        kpi_row.addWidget(self.kpi_savings, 1)
        s_lay.addLayout(kpi_row)

        # Transparent Scope & Reconciliation Line
        self.lbl_gap_info = QLabel(
            "Click Scan to index your selected drive or folder(s) first — no files are moved or sorted without your consent."
        )
        self.lbl_gap_info.setObjectName("MutedLabel")
        self.lbl_gap_info.setWordWrap(True)
        s_lay.addWidget(self.lbl_gap_info)

        # 9-Category Inventory Breakdown (2-column spacious grid — zero horizontal clipping at 1080px!)
        self._legend_grid = QGridLayout()
        self._legend_grid.setHorizontalSpacing(16)
        self._legend_grid.setVerticalSpacing(6)
        self._legend_labels: dict[str, QLabel] = {}
        for idx, (cat_key, cat_name) in enumerate(_ALL_CATS):
            lbl = QLabel(f"●  {cat_name}: 0 B (0)")
            lbl.setFont(make_ui_font(9.0, QFont.Weight.DemiBold, tabular=True))
            lbl.setStyleSheet(f"color: {CATEGORY_COLORS[cat_key]};")
            lbl.setWordWrap(True)
            lbl.setMinimumWidth(0)
            self._legend_labels[cat_key] = lbl
            self._legend_grid.addWidget(lbl, idx // 2, idx % 2)
        s_lay.addLayout(self._legend_grid)

        # Single Unified Category / Scope Selector (zero duplicate buttons — every filter appears exactly once!)
        scope_hdr = QLabel("FILTER SCOPE · CHOOSE CATEGORIES TO DEDUPLICATE OR ORGANIZE")
        scope_hdr.setObjectName("SectionTitle")
        scope_hdr.setWordWrap(True)
        s_lay.addWidget(scope_hdr)

        scope_grid = QGridLayout()
        scope_grid.setHorizontalSpacing(6)
        scope_grid.setVerticalSpacing(6)
        self._preset_btns: dict[str, LiquidGlassPill] = {}
        self._cat_toggle_btns: dict[str, LiquidGlassPill] = {}

        btn_all = LiquidGlassPill("All", variant="glass", mode=self._mode, min_height=30)
        btn_all.set_selected(True)
        btn_all.clicked.connect(lambda _c=False: self._apply_scope_preset("ALL"))
        scope_grid.addWidget(btn_all, 0, 0)
        self._preset_btns["ALL"] = btn_all

        for idx, (cat_key, cat_name) in enumerate(_ALL_CATS, start=1):
            tb = LiquidGlassPill(cat_name, variant="subtle", mode=self._mode, min_height=30)
            tb.set_selected(False)
            tb.clicked.connect(lambda _c=False, ck=cat_key: self._toggle_category(ck))
            scope_grid.addWidget(tb, idx // 5, idx % 5)
            self._cat_toggle_btns[cat_key] = tb
        s_lay.addLayout(scope_grid)

        self.lbl_current_dir = QLabel("")
        self.lbl_current_dir.setObjectName("MutedLabel")
        self.lbl_current_dir.setWordWrap(True)
        self.lbl_current_dir.setVisible(False)
        s_lay.addWidget(self.lbl_current_dir)
        s_lay.addStretch()

        self._details_scroll.setWidget(details_host)
        panel_outer.addWidget(self._details_scroll, 1)

        # Pinned Consent-First Action Row (always reachable at bottom of panel!)
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.btn_start_scan = LiquidGlassPill(
            "✦  Scan Drive (Inventory Only)",
            variant="primary",
            mode=self._mode,
            min_height=42,
        )
        self.btn_start_scan.clicked.connect(self._on_start_scan)

        self.btn_pause = LiquidGlassPill("❚❚  Pause", variant="glass", mode=self._mode, min_height=42)
        self.btn_pause.setVisible(False)
        self.btn_pause.clicked.connect(self.pauseScanRequested.emit)

        self.btn_resume = LiquidGlassPill("▶  Resume", variant="glass", mode=self._mode, min_height=42)
        self.btn_resume.setVisible(False)
        self.btn_resume.clicked.connect(self._on_resume_scan)

        self.btn_dedupe_scope = LiquidGlassPill(
            "✦  Find Duplicates",
            variant="glass",
            mode=self._mode,
            min_height=42,
        )
        self.btn_dedupe_scope.setEnabled(False)
        self.btn_dedupe_scope.clicked.connect(self._on_dedupe_scope)

        self.btn_organize_scope = LiquidGlassPill(
            "❖  Repair EXIF & Preview",
            variant="glass",
            mode=self._mode,
            min_height=42,
        )
        self.btn_organize_scope.setEnabled(False)
        self.btn_organize_scope.clicked.connect(self._on_organize_scope)

        for btn in (
            self.btn_start_scan,
            self.btn_pause,
            self.btn_resume,
            self.btn_dedupe_scope,
            self.btn_organize_scope,
        ):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        action_row.addWidget(self.btn_start_scan, 2)
        action_row.addWidget(self.btn_pause, 1)
        action_row.addWidget(self.btn_resume, 1)
        action_row.addWidget(self.btn_dedupe_scope, 2)
        action_row.addWidget(self.btn_organize_scope, 2)
        panel_outer.addLayout(action_row)

        mid.addWidget(self._summary_panel, 7)
        root_layout.addLayout(mid, 1)

        if self._preloaded_drives is not None:
            self.set_drives(self._preloaded_drives)
        else:
            self.refresh_drives()

    def _make_kpi(self, label_text: str, value_text: str, sub_text: str) -> QWidget:
        box = QWidget()
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)
        lbl = QLabel(label_text)
        lbl.setObjectName("MutedLabel")
        lbl.setWordWrap(True)
        val = QLabel(value_text)
        val.setObjectName("MetricValue")
        val.setFont(make_ui_font(15.5, QFont.Weight.Bold, letter_spacing_px=-0.35, tabular=True))
        val.setWordWrap(True)
        sub = QLabel(sub_text)
        sub.setObjectName("MutedLabel")
        sub.setFont(make_ui_font(8.2, QFont.Weight.Normal, tabular=True))
        sub.setWordWrap(True)
        box._title_label = lbl  # type: ignore[attr-defined]
        box._value_label = val  # type: ignore[attr-defined]
        box._sub_label = sub    # type: ignore[attr-defined]
        lay.addWidget(lbl)
        lay.addWidget(val)
        lay.addWidget(sub)
        return box

    def selected_categories(self) -> list[str]:
        return [c for c, _ in _ALL_CATS if c in self._selected_categories]

    def selected_scan_roots(self) -> list[str]:
        """Return strictly the selected folder(s) if in folder mode, else the selected drive root."""
        if self._selected_folders:
            return list(self._selected_folders)
        if self._selected_root:
            return [self._selected_root]
        return []

    def _apply_scope_preset(self, preset: str) -> None:
        if preset == "ALL":
            self._all_categories_mode = True
            self._selected_categories = {c for c, _ in _ALL_CATS}
        else:
            self._all_categories_mode = False
            self._selected_categories = {preset}
        self._sync_scope_buttons()

    def _toggle_category(self, cat_key: str) -> None:
        all_keys = {c for c, _ in _ALL_CATS}
        if self._all_categories_mode:
            # First click out of All focuses strictly on the chosen category
            self._all_categories_mode = False
            self._selected_categories = {cat_key}
        elif cat_key in self._selected_categories:
            self._selected_categories.remove(cat_key)
            if not self._selected_categories:
                # Deselecting the last active filter cleanly returns to All
                self._all_categories_mode = True
                self._selected_categories = set(all_keys)
        else:
            self._selected_categories.add(cat_key)
            if self._selected_categories == all_keys:
                self._all_categories_mode = True
        self._sync_scope_buttons()

    def _sync_scope_buttons(self) -> None:
        self._preset_btns["ALL"].set_selected(self._all_categories_mode)
        for ck, btn in self._cat_toggle_btns.items():
            btn.set_selected((not self._all_categories_mode) and (ck in self._selected_categories))

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self.donut_chart.set_theme_mode(self._mode)
        self._donut_panel.set_theme_mode(self._mode)
        self._summary_panel.set_theme_mode(self._mode)
        self._choose_card.set_theme_mode(self._mode)
        for card in self._drive_cards:
            card.set_theme_mode(self._mode)
        for chip in self._folder_chips:
            chip.set_theme_mode(self._mode)
        for pill in (
            self.btn_recover_deleted,
            self.btn_refresh,
            self.btn_browse_folder,
            self.btn_set_path,
            self.btn_clear_folders,
            self.btn_start_scan,
            self.btn_pause,
            self.btn_resume,
            self.btn_dedupe_scope,
            self.btn_organize_scope,
            *self._preset_btns.values(),
            *self._cat_toggle_btns.values(),
        ):
            pill.set_theme_mode(self._mode)

    def set_theme(self, dark_mode: bool) -> None:
        self.set_theme_mode(ThemeMode.DARK if dark_mode else ThemeMode.LIGHT)

    def refresh_drives(self) -> None:
        self.btn_refresh.setEnabled(False)

        def _done(drives: list[DriveInfo]) -> None:
            self.btn_refresh.setEnabled(True)
            self.set_drives(drives)

        def _err(_msg: str) -> None:
            self.btn_refresh.setEnabled(True)

        run_async(discover_drives, _done, _err)

    @staticmethod
    def _normalize_dir(path: str) -> str:
        norm = os.path.normpath(os.path.abspath(path.strip().strip('"').strip("'")))
        if len(norm) == 2 and norm[1] == ":":
            norm += "\\"
        return norm

    def select_root_path(self, root_path: str) -> bool:
        """Pre-select a drive or single specific folder cleanly."""
        return self.select_target_paths([root_path])

    def select_target_paths(self, paths: list[str]) -> bool:
        """Set one full drive OR one or more specific folders as the strict scan target.

        Idempotent: if the requested target list already matches the active selection,
        preserves the active scan run, donut chart, and enabled action buttons untouched.
        """
        valid: list[str] = []
        for p in paths:
            if not p or not p.strip():
                continue
            norm = self._normalize_dir(p)
            if os.path.isdir(norm) and all(os.path.normcase(norm) != os.path.normcase(x) for x in valid):
                valid.append(norm)
        if not valid:
            return False

        # Preserve active scan run & metrics when re-selecting the exact same target(s)
        current_roots = self.selected_scan_roots()
        if (
            len(valid) == len(current_roots)
            and all(os.path.normcase(a) == os.path.normcase(b) for a, b in zip(valid, current_roots))
        ):
            return True

        # Single full drive match?
        if len(valid) == 1:
            norm_cmp = valid[0].rstrip("\\/").lower()
            for drv in self._drives:
                if drv.drive_letter.rstrip("\\/").lower() == norm_cmp:
                    self._selected_folders.clear()
                    self._rebuild_folder_chips()
                    self._select_drive(drv, emit_signal=False)
                    return True

        self._selected_folders = valid
        self._rebuild_folder_chips()
        self._apply_folder_mode_state(emit_signal=False)
        return True

    def add_folder_path(self, folder_path: str, *, emit_signal: bool = True) -> bool:
        """Append a specific folder to the strict multi-folder scan scope."""
        raw = folder_path.strip().strip('"').strip("'")
        if not raw:
            return False
        norm = self._normalize_dir(raw)
        if not os.path.isdir(norm):
            self.lbl_coverage.setText("Folder Not Found")
            self.lbl_gap_info.setText(f"Could not find folder: {raw}")
            return False

        # Prevent duplicate additions
        if any(os.path.normcase(norm) == os.path.normcase(p) for p in self._selected_folders):
            self.txt_folder_path.clear()
            return True

        # Keep multi-folder selections on the same drive volume so atomic MFT moves & recovery stay on-volume
        if self._selected_folders:
            existing_drive = os.path.splitdrive(self._selected_folders[0])[0].upper()
            new_drive = os.path.splitdrive(norm)[0].upper()
            if existing_drive and new_drive and existing_drive != new_drive:
                self.lbl_coverage.setText("Same Volume Required")
                self.lbl_gap_info.setText(
                    f"Cannot mix {existing_drive}\\ and {new_drive}\\ in one scan run — "
                    "click 'Clear Folders' first to switch drives, or add folders on the same drive."
                )
                return False

        self._selected_folders.append(norm)
        self.txt_folder_path.clear()
        self._rebuild_folder_chips()
        self._apply_folder_mode_state(emit_signal=emit_signal)
        return True

    def _remove_folder_path(self, folder_path: str) -> None:
        self._selected_folders = [
            p for p in self._selected_folders if os.path.normcase(p) != os.path.normcase(folder_path)
        ]
        self._rebuild_folder_chips()
        if self._selected_folders:
            self._apply_folder_mode_state(emit_signal=True)
        else:
            self._fallback_to_drive_selection()

    def _clear_selected_folders(self) -> None:
        self._selected_folders.clear()
        self._rebuild_folder_chips()
        self._fallback_to_drive_selection()

    def _fallback_to_drive_selection(self) -> None:
        self._choose_card.set_selected_folder_path(None)
        if self._drives:
            non_sys = [d for d in self._drives if not d.is_system_drive]
            self._select_drive(non_sys[0] if non_sys else self._drives[0], emit_signal=True)
        else:
            self._selected_root = None
            self._selected_drive = None
            self.lbl_target.setText("No Drive or Folder Selected")
            self.lbl_coverage.setText("Not Scanned Yet")

    def _rebuild_folder_chips(self) -> None:
        for ch in self._folder_chips:
            self._chips_lay.removeWidget(ch)
            ch.deleteLater()
        self._folder_chips.clear()

        for idx, fpath in enumerate(self._selected_folders):
            chip = _FolderChip(fpath, mode=self._mode)
            chip.removeRequested.connect(self._remove_folder_path)
            self._chips_lay.insertWidget(idx, chip)
            self._folder_chips.append(chip)

        has_folders = len(self._selected_folders) > 0
        self._chips_scroll.setVisible(has_folders)
        self.btn_clear_folders.setVisible(has_folders)

    def set_drives(self, drives: list[DriveInfo]) -> None:
        self._drives = list(drives)
        for card in self._drive_cards:
            self._drives_layout.removeWidget(card)
            card.deleteLater()
        self._drive_cards.clear()

        for idx, d in enumerate(self._drives):
            card = DriveCard(d, mode=self._mode)
            card.clicked.connect(self._on_drive_card_clicked)
            self._drives_layout.insertWidget(idx, card)
            self._drive_cards.append(card)

        if self._drives and self._selected_root is None and not self._selected_folders:
            non_sys = [d for d in self._drives if not d.is_system_drive]
            self._select_drive(non_sys[0] if non_sys else self._drives[0], emit_signal=False)

    def _on_drive_card_clicked(self, drive: DriveInfo) -> None:
        self._selected_folders.clear()
        self._rebuild_folder_chips()
        self._select_drive(drive, emit_signal=True)

    def _reset_target_metrics_for_new_selection(self) -> None:
        self._active_run_id = None
        has_target = bool(self.selected_scan_roots())
        self.btn_dedupe_scope.setEnabled(has_target)
        self.btn_organize_scope.setEnabled(False)
        self.kpi_indexed._value_label.setText("0 B")  # type: ignore[attr-defined]
        self.kpi_indexed._sub_label.setText("Not scanned yet")  # type: ignore[attr-defined]
        self.kpi_savings._value_label.setText("—")  # type: ignore[attr-defined]
        self.kpi_savings._sub_label.setText("After on-demand dedupe")  # type: ignore[attr-defined]
        self.donut_chart.set_data({}, {}, animate=False)
        for cat_key, cat_name in _ALL_CATS:
            self._legend_labels[cat_key].setText(f"●  {cat_name}: 0 B (0)")

    def _select_drive(self, drive: DriveInfo, *, emit_signal: bool = True) -> None:
        changed = self._selected_root != drive.drive_letter or self._selected_drive is None
        self._selected_drive = drive
        self._selected_root = drive.drive_letter
        for card in self._drive_cards:
            card.set_selected(card.drive.drive_letter == drive.drive_letter)
        self._choose_card.set_selected_folder_path(None)
        self.txt_folder_path.setText("")
        self.lbl_target.setText(f"{drive.drive_letter}  {drive.label}  ·  {drive.filesystem} ({drive.partition_style})")
        self.lbl_coverage.setText("Full Drive · Ready")
        self.btn_start_scan.setText("✦  Scan Drive (Inventory Only)")
        self.kpi_vol_used.setVisible(True)
        self.kpi_scoped_folders.setVisible(False)
        self.kpi_vol_used._title_label.setText("Volume Used (Windows)")  # type: ignore[attr-defined]
        self.kpi_vol_used._value_label.setText(format_bytes(drive.used_bytes))  # type: ignore[attr-defined]
        self.kpi_vol_used._sub_label.setText(  # type: ignore[attr-defined]
            f"{drive.used_bytes:,} bytes of {format_bytes(drive.total_bytes)}"
        )
        self.kpi_indexed._title_label.setText("Indexed Files Total")  # type: ignore[attr-defined]
        if changed:
            self._reset_target_metrics_for_new_selection()
            self.lbl_gap_info.setText(
                "Click Scan Drive (Inventory Only) to index all files first — no files are moved or sorted without your consent."
            )
        if emit_signal:
            self.targetChanged.emit(drive.drive_letter)
            self.targetsChanged.emit([drive.drive_letter])

    def _apply_folder_mode_state(self, *, emit_signal: bool = True) -> None:
        folders = list(self._selected_folders)
        primary = folders[0]
        self._selected_drive = None
        self._selected_root = primary
        for card in self._drive_cards:
            card.set_selected(False)

        n = len(folders)
        if n == 1:
            self._choose_card.set_selected_folder_path(primary)
            self.lbl_target.setText(f"Selected Folder  ·  {primary}")
            self.lbl_coverage.setText("1 Folder · Scoped")
            self.btn_start_scan.setText("✦  Scan Folder (Inventory Only)")
            self.kpi_indexed._title_label.setText("Selected Folder Scanned")  # type: ignore[attr-defined]
        else:
            names = ", ".join(os.path.basename(f.rstrip("\\/")) or f for f in folders[:3])
            if n > 3:
                names += f" +{n - 3} more"
            self._choose_card.set_selected_folder_path(f"{n} Folders Selected")
            self.lbl_target.setText(f"{n} Selected Folders  ·  {names}")
            self.lbl_coverage.setText(f"{n} Folders · Scoped")
            self.btn_start_scan.setText(f"✦  Scan {n} Folders (Inventory Only)")
            self.kpi_indexed._title_label.setText(f"Selected {n} Folders Scanned")  # type: ignore[attr-defined]

        # Hide irrelevant full-drive Volume Used card in Folder(s) mode; focus strictly on selected folder(s)!
        self.kpi_vol_used.setVisible(False)
        self.kpi_scoped_folders.setVisible(True)
        self.kpi_scoped_folders._title_label.setText("Selected Folder Scope")  # type: ignore[attr-defined]
        self.kpi_scoped_folders._value_label.setText(f"{n} Folder{'s' if n != 1 else ''}")  # type: ignore[attr-defined]
        self.kpi_scoped_folders._sub_label.setText("Strictly scoped · host drive excluded")  # type: ignore[attr-defined]

        self._reset_target_metrics_for_new_selection()
        self.lbl_gap_info.setText(
            f"Strictly scoped to {n} selected folder{'s' if n != 1 else ''}. "
            "Scanning, category totals, deduplication & organization will touch ONLY files inside your selected folder(s)."
        )
        if emit_signal:
            self.targetChanged.emit(primary)
            self.targetsChanged.emit(folders)

    def _pick_and_add_folder(self) -> None:
        start_dir = ""
        if self._selected_folders and os.path.isdir(self._selected_folders[-1]):
            start_dir = os.path.dirname(self._selected_folders[-1]) or self._selected_folders[-1]
        elif self._selected_root and os.path.isdir(self._selected_root):
            start_dir = self._selected_root

        folder = QFileDialog.getExistingDirectory(
            self.window() or self,
            "Select Folder to Add to Scan Scope",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if not folder:
            return
        self.add_folder_path(folder, emit_signal=True)

    def _add_typed_folder_path(self) -> None:
        raw = self.txt_folder_path.text().strip().strip('"').strip("'")
        if not raw:
            return
        norm = self._normalize_dir(raw)
        if not os.path.isdir(norm):
            self.lbl_coverage.setText("Folder Not Found")
            self.lbl_gap_info.setText(f"Could not find folder: {raw}")
            return
        norm_cmp = norm.rstrip("\\/").lower()
        for drv in self._drives:
            if drv.drive_letter.rstrip("\\/").lower() == norm_cmp and not self._selected_folders:
                self._select_drive(drv, emit_signal=True)
                return
        self.add_folder_path(norm, emit_signal=True)

    def set_resumable_run(self, run_id: int | None, root_path: str | None) -> None:
        if run_id is not None and root_path:
            self._resumable_run = (run_id, root_path)
            self.btn_resume.setVisible(True)
            self.btn_resume.setEnabled(True)
            self.btn_resume.setText(f"▶  Resume #{run_id}")
        else:
            self._resumable_run = None
            self.btn_resume.setVisible(False)
            self.btn_resume.setEnabled(False)

    def set_scanning_state(self, running: bool) -> None:
        self.btn_start_scan.setEnabled(not running)
        self.btn_pause.setVisible(running)
        self.btn_pause.setEnabled(running)
        self.btn_refresh.setEnabled(not running)
        self.btn_browse_folder.setEnabled(not running)
        self.btn_set_path.setEnabled(not running)
        self.btn_clear_folders.setEnabled(not running)
        if running:
            self.btn_dedupe_scope.setEnabled(False)
            self.btn_organize_scope.setEnabled(False)
            self.lbl_coverage.setText("Scanning Scoped Target…")
            self.lbl_current_dir.setVisible(True)
        else:
            self.btn_dedupe_scope.setEnabled(bool(self.selected_scan_roots()))

    def set_deduping_state(self, running: bool) -> None:
        # Phase B: dedupe is pausable/resumable like scan, so the same
        # Pause pill is shown while it runs.
        self.btn_pause.setVisible(running)
        self.btn_pause.setEnabled(running)
        self.btn_start_scan.setEnabled(not running)
        self.btn_dedupe_scope.setEnabled((not running) and bool(self.selected_scan_roots()))
        self.btn_organize_scope.setEnabled((not running) and self._active_run_id is not None)
        self.btn_browse_folder.setEnabled(not running)
        self.btn_set_path.setEnabled(not running)
        self.btn_clear_folders.setEnabled(not running)

    def update_scan_progress(self, p: ScanProgress) -> None:
        self._active_run_id = p.run_id
        self.lbl_coverage.setText(f"Scanning Live · {p.files_per_sec:,.0f} files/s")
        if p.is_full_volume_scan:
            self.kpi_vol_used.setVisible(True)
            self.kpi_scoped_folders.setVisible(False)
            self.kpi_vol_used._value_label.setText(format_bytes(p.volume_used_bytes))  # type: ignore[attr-defined]
            self.kpi_vol_used._sub_label.setText(f"{p.volume_used_bytes:,} bytes")  # type: ignore[attr-defined]
        else:
            n = max(1, len(p.scanned_folders))
            self.kpi_vol_used.setVisible(False)
            self.kpi_scoped_folders.setVisible(True)
            self.kpi_scoped_folders._value_label.setText(f"{p.files_indexed:,} files")  # type: ignore[attr-defined]
            self.kpi_scoped_folders._sub_label.setText(f"Across {n} selected folder{'s' if n != 1 else ''}")  # type: ignore[attr-defined]
        self.kpi_indexed._value_label.setText(format_bytes(p.bytes_indexed))  # type: ignore[attr-defined]
        self.kpi_indexed._sub_label.setText(f"{p.files_indexed:,} files · {p.dirs_pending:,} dirs queued")  # type: ignore[attr-defined]
        self.lbl_current_dir.setVisible(True)
        self.lbl_current_dir.setText(f"Indexing: {p.current_dir}")
        self.donut_chart.set_data(p.category_bytes, p.category_counts, animate=False)
        for cat_key, cat_name in _ALL_CATS:
            b = p.category_bytes.get(cat_key, 0)
            c = p.category_counts.get(cat_key, 0)
            self._legend_labels[cat_key].setText(f"●  {cat_name}: {format_bytes(b)} ({c:,})")

    def update_scan_result(self, res: ScanResult) -> None:
        self._active_run_id = res.run_id
        self.set_scanning_state(False)
        self.lbl_current_dir.setText("")
        self.lbl_current_dir.setVisible(False)
        self.lbl_coverage.setText(res.coverage_label)

        if not res.is_full_volume_scan:
            n = max(1, len(res.scanned_folders))
            self.kpi_vol_used.setVisible(False)
            self.kpi_scoped_folders.setVisible(True)
            self.kpi_scoped_folders._title_label.setText("Scoped Files Indexed")  # type: ignore[attr-defined]
            self.kpi_scoped_folders._value_label.setText(f"{res.files_indexed:,}")  # type: ignore[attr-defined]
            self.kpi_scoped_folders._sub_label.setText(  # type: ignore[attr-defined]
                f"Inside {n} selected folder{'s' if n != 1 else ''}"
            )
            self.kpi_indexed._title_label.setText(  # type: ignore[attr-defined]
                f"Selected {n} Folders Total" if n > 1 else "Selected Folder Total"
            )
        else:
            self.kpi_vol_used.setVisible(True)
            self.kpi_scoped_folders.setVisible(False)
            self.kpi_vol_used._title_label.setText("Volume Used (Windows)")  # type: ignore[attr-defined]
            self.kpi_vol_used._value_label.setText(format_bytes(res.volume_used_bytes))  # type: ignore[attr-defined]
            self.kpi_vol_used._sub_label.setText(  # type: ignore[attr-defined]
                f"{res.volume_used_bytes:,} bytes of {format_bytes(res.volume_total_bytes)}"
            )
            self.kpi_indexed._title_label.setText("Indexed Files Total")  # type: ignore[attr-defined]

        self.kpi_indexed._value_label.setText(format_bytes(res.bytes_indexed))  # type: ignore[attr-defined]
        self.kpi_indexed._sub_label.setText(  # type: ignore[attr-defined]
            f"{res.files_indexed:,} files ({res.bytes_indexed:,} bytes)"
        )

        # Transparent Scope & Volume Reconciliation
        gap = res.unindexed_gap_bytes
        if not res.is_full_volume_scan:
            n = max(1, len(res.scanned_folders))
            self.lbl_gap_info.setText(
                f"Scoped scan of {n} selected folder{'s' if n != 1 else ''} complete in {res.elapsed_seconds:.2f}s — "
                f"{res.files_indexed:,} files ({format_bytes(res.bytes_indexed)}) indexed strictly within your selected folder(s)."
            )
        elif res.status != "SCANNED":
            self.lbl_gap_info.setText(
                f"Scan {res.status.lower()} — figures above are partial. Click Resume to finish full-volume indexing."
            )
        else:
            self.lbl_gap_info.setText(
                f"Full-volume inventory complete in {res.elapsed_seconds:.2f}s. "
                f"Reconciliation: Volume Used ({format_bytes(res.volume_used_bytes)}) − "
                f"Indexed Files ({format_bytes(res.bytes_indexed)}) = {format_bytes(gap)} difference "
                f"(NTFS/exFAT cluster slack, {res.excluded_dirs_skipped:,} junction/archive folders not followed, "
                f"{res.errors_count:,} permission-restricted). Everything else — system folders "
                f"included — was scanned and classified."
            )

        self.donut_chart.set_data(res.category_bytes, res.category_counts, animate=True)
        for cat_key, cat_name in _ALL_CATS:
            b = res.category_bytes.get(cat_key, 0)
            c = res.category_counts.get(cat_key, 0)
            self._legend_labels[cat_key].setText(f"●  {cat_name}: {format_bytes(b)} ({c:,})")

        if res.status == "SCANNED" and res.files_indexed > 0:
            self.btn_dedupe_scope.setEnabled(True)
            self.btn_organize_scope.setEnabled(True)
            self.set_resumable_run(None, None)
        elif res.status == "PAUSED":
            self.set_resumable_run(res.run_id, res.root_path)

    def update_reclaimable_bytes(self, reclaimable_bytes: int) -> None:
        self.kpi_savings._value_label.setText(format_bytes(reclaimable_bytes))  # type: ignore[attr-defined]
        self.kpi_savings._sub_label.setText(f"{reclaimable_bytes:,} bytes reclaimable")  # type: ignore[attr-defined]

    def _on_start_scan(self) -> None:
        # If user typed a folder path directly without pressing Enter, add it cleanly first
        typed = self.txt_folder_path.text().strip().strip('"').strip("'")
        if typed:
            if not self.add_folder_path(typed, emit_signal=True):
                return

        roots = self.selected_scan_roots()
        if not roots:
            self.lbl_coverage.setText("Select a Target")
            self.lbl_gap_info.setText("Select a drive card or add a folder above before scanning.")
            return
        if len(roots) > 1 or self._selected_folders:
            self.startMultiScanRequested.emit(roots)
        else:
            self.startScanRequested.emit(roots[0])

    def _on_resume_scan(self) -> None:
        if self._resumable_run:
            self.resumeScanRequested.emit(self._resumable_run[0], self._resumable_run[1])

    def _on_dedupe_scope(self) -> None:
        typed = self.txt_folder_path.text().strip().strip('"').strip("'")
        if typed:
            if not self.add_folder_path(typed, emit_signal=True):
                return
        if not self.selected_scan_roots():
            self.lbl_coverage.setText("Select a Target")
            self.lbl_gap_info.setText("Select a drive or add a folder above before finding duplicates.")
            return
        # Emit active_run_id (or 0 if not yet scanned so MainWindow can confirm & auto-scan first)
        self.dedupeScopeRequested.emit(int(self._active_run_id or 0), self.selected_categories())

    def _on_organize_scope(self) -> None:
        if self._active_run_id is not None:
            self.organizeScopeRequested.emit(self._active_run_id, self.selected_categories())

    def _on_recover_deleted(self) -> None:
        roots = self.selected_scan_roots()
        if not roots:
            self.lbl_coverage.setText("Select a Target")
            self.lbl_gap_info.setText("Select a drive or add a folder above before running deleted file recovery.")
            return
        self.recoverDeletedRequested.emit(roots[0])
