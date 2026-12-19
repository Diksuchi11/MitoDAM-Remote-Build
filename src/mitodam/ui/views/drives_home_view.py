"""Drive-First Starting Point: Select any Drive (C:\\, D:\\) or Add Multiple Specific Folders."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mitodam.platform.win32_drives import DriveInfo, discover_drives
from mitodam.ui.theme.tokens import ThemeMode, format_bytes, parse_theme_mode
from mitodam.ui.widgets.async_loader import run_async
from mitodam.ui.widgets.frosted_card import ChooseFolderCard, DriveCard
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill


class _HomeFolderChip(LiquidGlassPill):
    """Removable selected-folder pill on the Drive-First landing view."""

    removeRequested = Signal(str)

    def __init__(self, folder_path: str, mode: ThemeMode, parent=None) -> None:
        base = os.path.basename(folder_path.rstrip("\\/")) or folder_path
        if len(base) > 24:
            base = base[:21] + "…"
        super().__init__(f"▤  {base}   ✕", variant="glass", mode=mode, min_height=30, parent=parent)
        self.folder_path = folder_path
        self.set_selected(True)
        self.setToolTip(f"{folder_path}\nClick to remove")
        self.clicked.connect(lambda: self.removeRequested.emit(self.folder_path))


class DrivesHomeView(QWidget):
    """Clean Drive-First landing hub: pick a drive OR add multiple specific folders cleanly."""

    driveOpened = Signal(str, object)           # root_path, DriveInfo | None -> opens Browse & Gallery
    driveSelected = Signal(str, object)         # root_path, DriveInfo | None
    foldersSelected = Signal(list)              # list[str] selected folders
    organizeDriveRequested = Signal(str)        # single root compat
    organizeTargetsRequested = Signal(list)     # list[str] targets for Organize Things
    recoverDeletedRequested = Signal(str)       # optional pre-scan deleted file recovery on selected target

    def __init__(
        self,
        mode: ThemeMode = ThemeMode.LIQUID,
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
        self._folder_chips: list[_HomeFolderChip] = []
        self._refresh_gen = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 6, 28, 10)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Select a Drive or Add Specific Folders")
        title.setObjectName("DisplayTitle")
        sub = QLabel(
            "Click a drive to browse immediately, or use + Add Folder to select one or more specific folders for scoped scanning & organization."
        )
        sub.setObjectName("MutedLabel")
        sub.setWordWrap(True)
        hdr_col.addWidget(title)
        hdr_col.addWidget(sub)
        hdr.addLayout(hdr_col, 1)

        self.btn_refresh = LiquidGlassPill("↻  Refresh Drives", variant="glass", mode=self._mode, min_height=36)
        self.btn_refresh.clicked.connect(self.refresh_drives_async)
        hdr.addWidget(self.btn_refresh)
        root.addLayout(hdr)

        # Main Acrylic Drive Grid + Multi-Folder Picker Bar
        self._grid_panel = LiquidGlassPanel(mode=self._mode, radius=24.0, elevation=2)
        gp_lay = QVBoxLayout(self._grid_panel)
        gp_lay.setContentsMargins(22, 16, 22, 16)
        gp_lay.setSpacing(10)

        sec = QLabel("CONNECTED DRIVES & STORAGE VOLUMES")
        sec.setObjectName("SectionTitle")
        gp_lay.addWidget(sec)

        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        self._cards_host = QWidget()
        self._cards_grid = QGridLayout(self._cards_host)
        self._cards_grid.setContentsMargins(4, 4, 4, 8)
        self._cards_grid.setHorizontalSpacing(14)
        self._cards_grid.setVerticalSpacing(14)
        self._cards_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll.setWidget(self._cards_host)
        gp_lay.addWidget(scroll, 1)

        self._choose_card = ChooseFolderCard(mode=self._mode)
        self._choose_card.clicked.connect(self._pick_custom_folder)

        # Direct Type / Paste + Add Multiple Folders Row
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        lbl_folder = QLabel("Specific Folders:")
        lbl_folder.setStyleSheet("font-size: 12px; font-weight: 700;")
        self.txt_folder_path = QLineEdit()
        self.txt_folder_path.setPlaceholderText(r"Type or paste a folder path (e.g. D:\Photos\2025) and press Enter…")
        self.txt_folder_path.setMinimumHeight(36)
        self.txt_folder_path.returnPressed.connect(self._apply_typed_folder_path)

        self.btn_browse_folder = LiquidGlassPill("+  Add Folder", variant="glass", mode=self._mode, min_height=36)
        self.btn_browse_folder.clicked.connect(self._pick_custom_folder)

        self.btn_use_path = LiquidGlassPill("+  Add Path", variant="glass", mode=self._mode, min_height=36)
        self.btn_use_path.clicked.connect(self._apply_typed_folder_path)

        self.btn_clear_folders = LiquidGlassPill("Clear", variant="subtle", mode=self._mode, min_height=36)
        self.btn_clear_folders.setVisible(False)
        self.btn_clear_folders.clicked.connect(self._clear_selected_folders)

        path_row.addWidget(lbl_folder)
        path_row.addWidget(self.txt_folder_path, 1)
        path_row.addWidget(self.btn_browse_folder)
        path_row.addWidget(self.btn_use_path)
        path_row.addWidget(self.btn_clear_folders)
        gp_lay.addLayout(path_row)

        # Removable Selected Folders Chip Strip
        self._chips_scroll = QScrollArea()
        self._chips_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._chips_scroll.setWidgetResizable(True)
        self._chips_scroll.setFixedHeight(42)
        self._chips_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._chips_host = QWidget()
        self._chips_lay = QHBoxLayout(self._chips_host)
        self._chips_lay.setContentsMargins(0, 2, 0, 2)
        self._chips_lay.setSpacing(8)
        self._chips_lay.addStretch()
        self._chips_scroll.setWidget(self._chips_host)
        self._chips_scroll.setVisible(False)
        gp_lay.addWidget(self._chips_scroll)

        self.lbl_path_status = QLabel("")
        self.lbl_path_status.setObjectName("MutedLabel")
        self.lbl_path_status.setWordWrap(True)
        self.lbl_path_status.setVisible(False)
        gp_lay.addWidget(self.lbl_path_status)

        root.addWidget(self._grid_panel, 1)

        # Quick Action Footer Bar for the Selected Drive or Folder(s)
        self._action_panel = LiquidGlassPanel(mode=self._mode, radius=22.0, elevation=1)
        ap_lay = QHBoxLayout(self._action_panel)
        ap_lay.setContentsMargins(20, 12, 20, 12)
        ap_lay.setSpacing(14)

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.lbl_selected = QLabel("Click a drive or add specific folder(s) above")
        self.lbl_selected.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.lbl_selected.setWordWrap(True)
        self.lbl_selected_meta = QLabel("Fast local-first browsing · NPU → GPU → CPU acceleration for heavy tasks")
        self.lbl_selected_meta.setObjectName("MutedLabel")
        self.lbl_selected_meta.setWordWrap(True)
        info_col.addWidget(self.lbl_selected)
        info_col.addWidget(self.lbl_selected_meta)
        ap_lay.addLayout(info_col, 1)

        self.btn_open_browser = LiquidGlassPill(
            "◉  Open File Manager & Gallery",
            variant="primary",
            mode=self._mode,
            min_height=42,
        )
        self.btn_open_browser.setEnabled(False)
        self.btn_open_browser.clicked.connect(self._emit_open_selected)

        self.btn_organize_drive = LiquidGlassPill(
            "✦  Organize Things",
            variant="glass",
            mode=self._mode,
            min_height=42,
        )
        self.btn_organize_drive.setEnabled(False)
        self.btn_organize_drive.clicked.connect(self._emit_organize_selected)

        self.btn_recover_deleted = LiquidGlassPill(
            "↺  Recover Deleted",
            variant="subtle",
            mode=self._mode,
            min_height=42,
        )
        self.btn_recover_deleted.setToolTip(
            "Optional pre-scan: safely recover deleted files into a separate folder before scanning & deduplicating"
        )
        self.btn_recover_deleted.setEnabled(False)
        self.btn_recover_deleted.clicked.connect(self._emit_recover_selected)

        ap_lay.addWidget(self.btn_open_browser)
        ap_lay.addWidget(self.btn_organize_drive)
        ap_lay.addWidget(self.btn_recover_deleted)
        root.addWidget(self._action_panel)

        if preloaded_drives is not None:
            self.set_drives(preloaded_drives)
        else:
            self._cards_grid.addWidget(self._choose_card, 0, 0)
            self.refresh_drives_async()

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self._grid_panel.set_theme_mode(self._mode)
        self._action_panel.set_theme_mode(self._mode)
        self._choose_card.set_theme_mode(self._mode)
        for ch in self._folder_chips:
            ch.set_theme_mode(self._mode)
        for p in (
            self.btn_refresh,
            self.btn_browse_folder,
            self.btn_use_path,
            self.btn_clear_folders,
            self.btn_open_browser,
            self.btn_organize_drive,
            self.btn_recover_deleted,
        ):
            p.set_theme_mode(self._mode)
        for c in self._drive_cards:
            c.set_theme_mode(self._mode)

    def refresh_drives_async(self) -> None:
        self._refresh_gen += 1
        gen = self._refresh_gen
        self.btn_refresh.setEnabled(False)
        self.btn_refresh.setText("Refreshing…")

        def _done(drives: list[DriveInfo]) -> None:
            if gen != self._refresh_gen:
                return
            self.btn_refresh.setEnabled(True)
            self.btn_refresh.setText("↻  Refresh Drives")
            self.set_drives(drives)

        def _err(_msg: str) -> None:
            if gen != self._refresh_gen:
                return
            self.btn_refresh.setEnabled(True)
            self.btn_refresh.setText("↻  Refresh Drives")

        run_async(discover_drives, _done, _err)

    def set_drives(self, drives: list[DriveInfo]) -> None:
        for card in self._drive_cards:
            self._cards_grid.removeWidget(card)
            card.deleteLater()
        self._drive_cards.clear()
        self._cards_grid.removeWidget(self._choose_card)

        self._drives = list(drives)
        cols = 4
        for idx, drv in enumerate(self._drives):
            card = DriveCard(drv, mode=self._mode)
            card.clicked.connect(self._on_drive_card_clicked)
            self._cards_grid.addWidget(card, idx // cols, idx % cols)
            self._drive_cards.append(card)

        choose_idx = len(self._drives)
        self._cards_grid.addWidget(self._choose_card, choose_idx // cols, choose_idx % cols)

        if self._drives and self._selected_root is None and not self._selected_folders:
            non_sys = [d for d in self._drives if not d.is_system_drive]
            default_drv = non_sys[0] if non_sys else self._drives[0]
            self._select_drive_visual(default_drv)

    def _select_drive_visual(self, drv: DriveInfo) -> None:
        self._selected_folders.clear()
        self._rebuild_folder_chips()
        self._selected_root = drv.drive_letter
        self._selected_drive = drv
        self._choose_card.set_selected_folder_path(None)
        for c in self._drive_cards:
            c.set_selected(c.drive.drive_letter == drv.drive_letter)
        self.txt_folder_path.setText("")
        self.lbl_path_status.setVisible(False)
        self.lbl_selected.setText(f"{drv.drive_letter}  {drv.label}  ({drv.filesystem} · {drv.media_type})")
        self.lbl_selected_meta.setText(
            f"{format_bytes(drv.used_bytes)} used of {format_bytes(drv.total_bytes)}  ·  "
            f"{format_bytes(drv.free_bytes)} free"
        )
        self.btn_open_browser.setEnabled(True)
        self.btn_organize_drive.setEnabled(True)
        self.btn_recover_deleted.setEnabled(True)
        self.driveSelected.emit(drv.drive_letter, drv)

    def _on_drive_card_clicked(self, drv: DriveInfo) -> None:
        self._select_drive_visual(drv)
        self.driveOpened.emit(drv.drive_letter, drv)

    def _rebuild_folder_chips(self) -> None:
        for ch in self._folder_chips:
            self._chips_lay.removeWidget(ch)
            ch.deleteLater()
        self._folder_chips.clear()

        for idx, fp in enumerate(self._selected_folders):
            chip = _HomeFolderChip(fp, mode=self._mode)
            chip.removeRequested.connect(self._remove_folder_path)
            self._chips_lay.insertWidget(idx, chip)
            self._folder_chips.append(chip)

        has = len(self._selected_folders) > 0
        self._chips_scroll.setVisible(has)
        self.btn_clear_folders.setVisible(has)

    def _remove_folder_path(self, folder_path: str) -> None:
        self._selected_folders = [
            p for p in self._selected_folders if os.path.normcase(p) != os.path.normcase(folder_path)
        ]
        self._rebuild_folder_chips()
        if self._selected_folders:
            self._sync_folder_selection_ui()
        elif self._drives:
            non_sys = [d for d in self._drives if not d.is_system_drive]
            self._select_drive_visual(non_sys[0] if non_sys else self._drives[0])
        else:
            self._selected_root = None
            self._choose_card.set_selected_folder_path(None)
            self.lbl_selected.setText("Click a drive or add specific folder(s) above")
            self.btn_open_browser.setEnabled(False)
            self.btn_organize_drive.setEnabled(False)
            self.btn_recover_deleted.setEnabled(False)

    def _clear_selected_folders(self) -> None:
        self._selected_folders.clear()
        self._rebuild_folder_chips()
        self.lbl_path_status.setVisible(False)
        if self._drives:
            non_sys = [d for d in self._drives if not d.is_system_drive]
            self._select_drive_visual(non_sys[0] if non_sys else self._drives[0])
        else:
            self._selected_root = None
            self._choose_card.set_selected_folder_path(None)

    def select_custom_folder_path(self, folder_path: str, *, auto_open: bool = False) -> bool:
        """Validate and add a specific folder path to the active multi-folder selection."""
        raw = folder_path.strip().strip('"').strip("'")
        if not raw:
            return False
        norm = os.path.normpath(os.path.abspath(raw))
        if len(norm) == 2 and norm[1] == ":":
            norm += "\\"
        if not os.path.isdir(norm):
            self.lbl_path_status.setText(f"Folder not found: {raw}")
            self.lbl_path_status.setStyleSheet("color: #FB7185; font-size: 12px; font-weight: 600;")
            self.lbl_path_status.setVisible(True)
            return False

        if self._selected_folders:
            d0 = os.path.splitdrive(self._selected_folders[0])[0].upper()
            d1 = os.path.splitdrive(norm)[0].upper()
            if d0 and d1 and d0 != d1:
                self.lbl_path_status.setText(
                    f"Multi-folder selection must stay on the same drive ({d0}\\). Click 'Clear' to switch to {d1}\\."
                )
                self.lbl_path_status.setStyleSheet("color: #F59E0B; font-size: 12px; font-weight: 600;")
                self.lbl_path_status.setVisible(True)
                return False

        self.lbl_path_status.setVisible(False)
        if not any(os.path.normcase(norm) == os.path.normcase(p) for p in self._selected_folders):
            self._selected_folders.append(norm)
        self.txt_folder_path.clear()
        self._rebuild_folder_chips()
        self._sync_folder_selection_ui()
        if auto_open:
            self.driveOpened.emit(norm, None)
        return True

    def _sync_folder_selection_ui(self) -> None:
        primary = self._selected_folders[0]
        self._selected_root = primary
        self._selected_drive = None
        for c in self._drive_cards:
            c.set_selected(False)
        n = len(self._selected_folders)
        if n == 1:
            self._choose_card.set_selected_folder_path(primary)
            self.lbl_selected.setText(f"Specific Folder  ·  {primary}")
            self.lbl_selected_meta.setText(
                "Ready — browse this folder or click '✦ Organize Things' to scan & organize strictly inside it"
            )
        else:
            self._choose_card.set_selected_folder_path(f"{n} Folders Selected")
            self.lbl_selected.setText(f"{n} Specific Folders Selected")
            self.lbl_selected_meta.setText(
                "Ready — click '✦ Organize Things' to scan, deduplicate & organize strictly inside these selected folders"
            )
        self.btn_open_browser.setEnabled(True)
        self.btn_organize_drive.setEnabled(True)
        self.btn_recover_deleted.setEnabled(True)
        self.driveSelected.emit(primary, None)
        self.foldersSelected.emit(list(self._selected_folders))

    def _pick_custom_folder(self) -> None:
        start_dir = ""
        if self._selected_folders and os.path.isdir(self._selected_folders[-1]):
            start_dir = os.path.dirname(self._selected_folders[-1]) or self._selected_folders[-1]
        elif self._selected_root and os.path.isdir(self._selected_root):
            start_dir = self._selected_root
        folder = QFileDialog.getExistingDirectory(
            self.window() or self,
            "Select Folder to Add",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if not folder:
            return
        self.select_custom_folder_path(folder, auto_open=False)

    def _apply_typed_folder_path(self) -> None:
        self.select_custom_folder_path(self.txt_folder_path.text(), auto_open=False)

    def _emit_open_selected(self) -> None:
        if self._selected_root:
            self.driveOpened.emit(self._selected_root, self._selected_drive)

    def _emit_organize_selected(self) -> None:
        if self._selected_folders:
            self.organizeTargetsRequested.emit(list(self._selected_folders))
        elif self._selected_root:
            self.organizeDriveRequested.emit(self._selected_root)

    def _emit_recover_selected(self) -> None:
        if self._selected_folders:
            self.recoverDeletedRequested.emit(self._selected_folders[0])
        elif self._selected_root:
            self.recoverDeletedRequested.emit(self._selected_root)
