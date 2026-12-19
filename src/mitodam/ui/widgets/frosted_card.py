"""Spatial iPadOS-style Liquid Glass Drive Cards with circular capacity rings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout

from mitodam.platform.win32_drives import DriveInfo
from mitodam.ui.theme.tokens import ThemeMode, format_bytes
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, MiniCapacityRing


class FrostedCard(LiquidGlassPanel):
    """Backwards-compatible alias for LiquidGlassPanel with default 24px radius."""

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, radius: float = 24.0, parent=None) -> None:
        super().__init__(mode=mode, radius=radius, elevation=1, hoverable=False, parent=parent)


class DriveCard(LiquidGlassPanel):
    """Spacious tactile Liquid Glass drive card featuring a circular capacity ring."""

    clicked = Signal(object)  # Emits DriveInfo

    def __init__(self, drive: DriveInfo, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(mode=mode, radius=24.0, elevation=1, hoverable=True, parent=parent)
        self.drive = drive
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(276, 126)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 18)
        outer.setSpacing(14)

        self._ring = MiniCapacityRing(drive.used_percent, mode=mode)
        self._ring.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        outer.addWidget(self._ring, 0, Qt.AlignmentFlag.AlignVCenter)

        info = QVBoxLayout()
        info.setSpacing(4)
        info.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        title_text = f"{drive.drive_letter.rstrip(chr(92))}  {drive.label}"
        self._lbl_title = QLabel(title_text)
        self._lbl_title.setStyleSheet("font-size: 15px; font-weight: 700;")
        self._lbl_title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        info.addWidget(self._lbl_title)

        badge_parts = [drive.media_type, drive.filesystem]
        if drive.partition_style and drive.partition_style != "UNKNOWN":
            badge_parts.append(drive.partition_style)
        self._lbl_meta = QLabel(" · ".join(badge_parts))
        self._lbl_meta.setObjectName("MutedLabel")
        self._lbl_meta.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        info.addWidget(self._lbl_meta)

        self._lbl_space = QLabel(f"{format_bytes(drive.free_bytes)} free of {format_bytes(drive.total_bytes)}")
        self._lbl_space.setStyleSheet("font-size: 12px; font-weight: 600;")
        self._lbl_space.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        info.addWidget(self._lbl_space)

        if drive.is_system_drive:
            sys_tag = QLabel("OS Protected")
            sys_tag.setObjectName("MutedLabel")
            sys_tag.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            info.addWidget(sys_tag)

        outer.addLayout(info, 1)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        super().set_theme_mode(mode)
        self._ring.set_theme_mode(mode)

    def set_selected(self, selected: bool) -> None:
        self.set_active(selected)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.drive)
        super().mousePressEvent(event)


class ChooseFolderCard(LiquidGlassPanel):
    """Spacious tactile glass card for selecting any custom drive path or specific folder."""

    clicked = Signal()

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(mode=mode, radius=24.0, elevation=1, hoverable=True, parent=parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(206, 126)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(5)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._icon = QLabel("+")
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setStyleSheet("font-size: 26px; font-weight: 300;")
        self._icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self._icon)

        self._lbl = QLabel("Choose Folder")
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl.setStyleSheet("font-size: 13px; font-weight: 700;")
        self._lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self._lbl)

        self._sub = QLabel("Pick specific folder")
        self._sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sub.setObjectName("MutedLabel")
        self._sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self._sub)

    def set_selected_folder_path(self, folder_path: str | None) -> None:
        """Display the chosen folder name cleanly when a specific folder is active."""
        if folder_path:
            import os

            name = os.path.basename(folder_path.rstrip("\\/")) or folder_path
            if len(name) > 22:
                name = name[:19] + "…"
            self._icon.setText("▤")
            self._lbl.setText(name)
            self._sub.setText("Click to change folder")
            self.setToolTip(folder_path)
            self.set_active(True)
        else:
            self._icon.setText("+")
            self._lbl.setText("Choose Folder")
            self._sub.setText("Pick specific folder")
            self.setToolTip("Select any specific folder to browse, scan, deduplicate, or organize")
            self.set_active(False)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)
