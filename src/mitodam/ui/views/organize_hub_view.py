"""Organize Things Hub (3rd Dock Option): Unified Autonomous Digital Asset Manager Engine.

Combines Scan & Scope Selection, Smart Dedupe, Dry-Run Preview, and One-Click Rollback
seamlessly inside one smooth sub-navigation workspace directly inside the Gallery app.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from mitodam.ui.theme.tokens import ThemeMode, parse_theme_mode
from mitodam.ui.widgets.liquid_glass import LiquidGlassPanel, LiquidGlassPill, SmoothStackedWidget


class OrganizeHubView(QWidget):
    """Unified 'Organize Things' workspace hosting all 4 engine stages with fluid transitions."""

    subPageChanged = Signal(int)

    def __init__(
        self,
        dashboard_view: QWidget,
        dedupe_view: QWidget,
        dryrun_view: QWidget,
        rollback_view: QWidget,
        mode: ThemeMode = ThemeMode.LIQUID,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        # Compact Floating Sub-Pill Strip for seamless switching inside Organize Things
        bar_wrap = QHBoxLayout()
        bar_wrap.setContentsMargins(30, 2, 30, 0)
        self._sub_bar = LiquidGlassPanel(mode=mode, radius=20.0, elevation=1)
        sb_lay = QHBoxLayout(self._sub_bar)
        sb_lay.setContentsMargins(10, 6, 10, 7)
        sb_lay.setSpacing(6)

        self._sub_pills: list[LiquidGlassPill] = []
        sub_items = (
            ("1. Scan Inventory", 0),
            ("2. Duplicate Review", 1),
            ("3. EXIF Repair & Preview", 2),
            ("4. Rollback", 3),
        )
        for label, idx in sub_items:
            p = LiquidGlassPill(label, variant="subtle", mode=mode, min_height=32)
            p.set_selected(idx == 0)
            p.clicked.connect(lambda _c=False, i=idx: self.switch_sub_page(i))
            sb_lay.addWidget(p)
            self._sub_pills.append(p)

        bar_wrap.addWidget(self._sub_bar)
        bar_wrap.addStretch()
        lay.addLayout(bar_wrap)

        self.sub_stack = SmoothStackedWidget(duration_ms=85)
        self.sub_stack.addWidget(dashboard_view)
        self.sub_stack.addWidget(dedupe_view)
        self.sub_stack.addWidget(dryrun_view)
        self.sub_stack.addWidget(rollback_view)
        lay.addWidget(self.sub_stack, 1)

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self._sub_bar.set_theme_mode(self._mode)
        for p in self._sub_pills:
            p.set_theme_mode(self._mode)

    def switch_sub_page(self, index: int) -> None:
        self.sub_stack.setCurrentIndexSmooth(index)
        for i, p in enumerate(self._sub_pills):
            p.set_selected(i == index)
        self.subPageChanged.emit(index)
