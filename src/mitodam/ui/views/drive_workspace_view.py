"""Unified Browse & Gallery Workspace: Seamless File Manager (Folders) + Photos/Media & iPhone Collections."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QStackedWidget, QVBoxLayout, QWidget

from mitodam.ui.theme.tokens import ThemeMode, parse_theme_mode
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill


class DriveWorkspaceView(QWidget):
    """Hosts Folders (File Manager) and Gallery (Photos/Videos + 11 Collections) for the active drive."""

    backToDrivesRequested = Signal()
    organizeRequested = Signal()

    def __init__(
        self,
        folders_view: QWidget,
        gallery_view: QWidget,
        mode: ThemeMode = ThemeMode.LIQUID,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._active_root: str = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # Compact Acrylic Workspace Switcher Bar
        bar_wrap = QHBoxLayout()
        bar_wrap.setContentsMargins(30, 2, 30, 0)
        bar_wrap.setSpacing(10)

        self.btn_back_drives = LiquidGlassPill("←  Drives", variant="glass", mode=self._mode, min_height=36)
        self.btn_back_drives.clicked.connect(self.backToDrivesRequested.emit)
        bar_wrap.addWidget(self.btn_back_drives)

        self._mode_bar = LiquidGlassPanel(mode=self._mode, radius=20.0, elevation=1)
        mb_lay = QHBoxLayout(self._mode_bar)
        mb_lay.setContentsMargins(8, 5, 8, 6)
        mb_lay.setSpacing(6)

        self.btn_tab_folders = LiquidGlassPill("▤  File Manager & Folders", variant="subtle", mode=self._mode, min_height=32)
        self.btn_tab_gallery = LiquidGlassPill("◉  Gallery & Collections", variant="subtle", mode=self._mode, min_height=32)
        self.btn_tab_folders.set_selected(True)
        self.btn_tab_folders.clicked.connect(lambda: self.switch_mode(0))
        self.btn_tab_gallery.clicked.connect(lambda: self.switch_mode(1))
        mb_lay.addWidget(self.btn_tab_folders)
        mb_lay.addWidget(self.btn_tab_gallery)
        bar_wrap.addWidget(self._mode_bar)

        self.lbl_active_drive = QLabel("No drive selected")
        self.lbl_active_drive.setObjectName("MutedLabel")
        bar_wrap.addSpacing(6)
        bar_wrap.addWidget(self.lbl_active_drive, 1)

        self.btn_organize = LiquidGlassPill("✦  Organize Things", variant="primary", mode=self._mode, min_height=36)
        self.btn_organize.clicked.connect(self.organizeRequested.emit)
        bar_wrap.addWidget(self.btn_organize)

        lay.addLayout(bar_wrap)

        self.stack = QStackedWidget()
        self.stack.addWidget(folders_view)  # 0: Live File Manager + Segregated Folders
        self.stack.addWidget(gallery_view)  # 1: Photos/Videos + 9 iPhone Collections & Utilities
        lay.addWidget(self.stack, 1)

    def set_active_drive_label(self, text: str) -> None:
        self._active_root = text
        self.lbl_active_drive.setText(text)

    def switch_mode(self, index: int) -> None:
        idx = 0 if index == 0 else 1
        self.stack.setCurrentIndex(idx)
        self.btn_tab_folders.set_selected(idx == 0)
        self.btn_tab_gallery.set_selected(idx == 1)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self._mode_bar.set_theme_mode(self._mode)
        for pill in (self.btn_back_drives, self.btn_tab_folders, self.btn_tab_gallery, self.btn_organize):
            pill.set_theme_mode(self._mode)
