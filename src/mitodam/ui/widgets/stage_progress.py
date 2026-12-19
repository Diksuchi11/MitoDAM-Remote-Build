"""Interactive Translucent Acrylic / Liquid Glass 0% -> 100% Foreground Stage Progress Banner.

Clean Single Progress Bar Design:
  - Smooth 60fps QVariantAnimation interpolating 0% -> 100% with zero main-thread blocking.
  - Single unified animated glass progress bar + circular tabular percentage + elided status line
    + Cancel / Done pill (no redundant bottom checkpoint dots).
  - Pure visual color & shimmer progression that smoothly calms into steady emerald at 100%
    without literal age/lifecycle labels.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from mitodam.ui.theme.tokens import ThemeMode, get_palette, make_ui_font, parse_theme_mode
from mitodam.ui.widgets.liquid_glass import LiquidGlassPill, paint_liquid_glass_surface

# Visual accent palette evolution along 0% -> 100% (kept for smooth bar color & stage_index compatibility)
# (stage_index, start_pct, base_radius_px, pulse_speed_mult, halo_amp_px, accent_hex)
VISUAL_STAGE_SPECS: tuple[tuple[int, int, float, float, float, str], ...] = (
    (0, 0, 5.2, 1.45, 4.5, "#38BDF8"),
    (1, 20, 6.8, 1.15, 4.0, "#818CF8"),
    (2, 45, 8.4, 0.85, 3.5, "#F59E0B"),
    (3, 75, 9.0, 0.45, 2.5, "#2DD4BF"),
    (4, 100, 9.6, 0.0, 0.0, "#34D399"),
)


def visual_stage_index_for_percent(pct: float, explicit_index: int | None = None) -> int:
    """Resolve 0..4 internal progression stage index from explicit index or 0..100 percentage."""
    if explicit_index is not None:
        return max(0, min(4, int(explicit_index)))
    if pct >= 100.0:
        return 4
    if pct >= 75.0:
        return 3
    if pct >= 45.0:
        return 2
    if pct >= 20.0:
        return 1
    return 0


class StageProgressBanner(QWidget):
    """Clean single-bar Liquid Glass 0% -> 100% foreground progress banner (zero bottom checkpoints)."""

    dismissed = Signal()
    cancelRequested = Signal()

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._palette = get_palette(self._mode)

        self._flow_mode: str = "STEP"  # "STEP" | "DEDUPE"
        self._headline: str = ""
        self._detail: str = ""
        self._target_pct: float = 0.0
        self._display_pct: float = 0.0
        self._stage_idx: int = 0
        self._is_running: bool = False
        self._pulse_phase: float = 0.0

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(92)
        self.setVisible(False)

        # Smooth 0% -> 100% percentage animation
        self._pct_anim = QVariantAnimation(self)
        self._pct_anim.setDuration(240)
        self._pct_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._pct_anim.valueChanged.connect(self._on_pct_step)

        # Smooth 30fps bar shimmer (automatically stops at 100% / idle -> 0% CPU!)
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(33)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        # Top-right compact Cancel (while running) / Done (once finished) pills
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 14, 38, 0)
        lay.setSpacing(6)
        lay.addStretch()

        self.btn_cancel = LiquidGlassPill("✕  Cancel", variant="subtle", mode=self._mode, min_height=30)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        lay.addWidget(self.btn_cancel, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        self.btn_dismiss = LiquidGlassPill("✓  Done", variant="glass", mode=self._mode, min_height=30)
        self.btn_dismiss.setVisible(False)
        self.btn_dismiss.clicked.connect(self.hide_banner)
        lay.addWidget(self.btn_dismiss, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

    def _on_cancel_clicked(self) -> None:
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("Cancelling…")
        self._detail = "Stopping safely at the next checkpoint…"
        self.update()
        self.cancelRequested.emit()

    @property
    def display_percent(self) -> float:
        return self._display_pct

    @property
    def target_percent(self) -> float:
        return self._target_pct

    @property
    def current_stage_index(self) -> int:
        return self._stage_idx

    @property
    def has_bottom_checkpoints(self) -> bool:
        """Clean single progress bar design — no redundant bottom checkpoint dots."""
        return False

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self._palette = get_palette(self._mode)
        self.btn_cancel.set_theme_mode(self._mode)
        self.btn_dismiss.set_theme_mode(self._mode)
        self.update()

    def start_operation(
        self,
        headline: str,
        detail: str = "",
        *,
        dedupe_visual_track: bool = False,
        initial_percent: float = 0.0,
        cancellable: bool = True,
    ) -> None:
        """Show clean single-bar foreground banner and begin animated 0% -> 100% progression."""
        self._flow_mode = "DEDUPE" if dedupe_visual_track else "STEP"
        self._headline = headline
        self._detail = detail
        self._is_running = True
        self._stage_idx = 0
        self._display_pct = 0.0
        self._target_pct = max(0.0, min(100.0, float(initial_percent)))
        self.setFixedHeight(92)
        self.btn_cancel.setText("✕  Cancel")
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setVisible(cancellable)
        self.btn_dismiss.setVisible(False)
        self.setVisible(True)
        self._animate_to(self._target_pct)
        if not self._pulse_timer.isActive():
            self._pulse_timer.start()
        self.update()

    def update_progress(
        self,
        percent: float,
        *,
        headline: str | None = None,
        detail: str | None = None,
        stage_index: int | None = None,
    ) -> None:
        """Advance progress smoothly toward `percent` in [0, 100]."""
        clamped = max(0.0, min(100.0, float(percent)))
        if headline is not None:
            self._headline = headline
        if detail is not None:
            self._detail = detail
        if self._flow_mode == "DEDUPE":
            self._stage_idx = visual_stage_index_for_percent(clamped, explicit_index=stage_index)
        self._target_pct = clamped
        if not self.isVisible():
            self.setVisible(True)
        self._animate_to(clamped)
        if clamped < 100.0 and not self._pulse_timer.isActive():
            self._pulse_timer.start()
        self.update()

    def finish_operation(self, headline: str, detail: str = "") -> None:
        """Settle smoothly into calm, steady 100% completion and reveal the Done pill."""
        self._headline = headline
        self._detail = detail
        self._is_running = False
        self._target_pct = 100.0
        if self._flow_mode == "DEDUPE":
            self._stage_idx = 4
        self._animate_to(100.0)
        self._pulse_timer.stop()
        self.btn_cancel.setVisible(False)
        self.btn_dismiss.setVisible(True)
        self.setVisible(True)
        self.update()

    def cancel_operation(
        self,
        headline: str = "Operation Cancelled",
        detail: str = "No files were moved or modified.",
    ) -> None:
        """Cleanly halt progress animation on user cancellation and show Dismiss pill."""
        self._headline = headline
        self._detail = detail
        self._is_running = False
        self._pulse_timer.stop()
        self._pct_anim.stop()
        self.btn_cancel.setVisible(False)
        self.btn_dismiss.setVisible(True)
        self.setVisible(True)
        self.update()

    def hide_banner(self) -> None:
        self._is_running = False
        self._pulse_timer.stop()
        self._pct_anim.stop()
        self.btn_cancel.setVisible(False)
        self.setVisible(False)
        self.dismissed.emit()

    def _animate_to(self, target: float) -> None:
        self._pct_anim.stop()
        self._pct_anim.setStartValue(self._display_pct)
        self._pct_anim.setEndValue(target)
        self._pct_anim.start()

    def _on_pct_step(self, val: float) -> None:
        self._display_pct = float(val)
        if self._flow_mode == "DEDUPE" and self._is_running:
            self._stage_idx = max(self._stage_idx, visual_stage_index_for_percent(self._display_pct))
        self.update()

    def _on_pulse_tick(self) -> None:
        speed = VISUAL_STAGE_SPECS[self._stage_idx][3] if self._flow_mode == "DEDUPE" else 0.9
        self._pulse_phase = (self._pulse_phase + 0.042 * max(0.25, speed)) % math.tau
        self.update()

    def _active_accent_color(self) -> QColor:
        if self._flow_mode == "DEDUPE":
            return QColor(VISUAL_STAGE_SPECS[self._stage_idx][5])
        if self._target_pct >= 100.0:
            return QColor(self._palette.success)
        return QColor(self._palette.accent)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        card = QRectF(self.rect()).adjusted(28.0, 4.0, -28.0, -8.0)
        if card.width() < 120 or card.height() < 40:
            p.end()
            return

        accent = self._active_accent_color()
        pct = max(0.0, min(100.0, self._display_pct))
        calm_factor = max(0.0, min(1.0, 1.0 - (pct / 100.0)))
        breath = (0.5 + 0.5 * math.sin(self._pulse_phase)) * (0.35 + 0.65 * calm_factor) if self._is_running else 0.25

        # 1. Translucent Liquid Glass outer container
        paint_liquid_glass_surface(
            p,
            card,
            self._palette,
            radius=20.0,
            hover_factor=0.28 if self._is_running else 0.14,
            active=True,
            elevation=2,
        )

        # Subtle stage-tinted refractive wash
        clip = QPainterPath()
        clip.addRoundedRect(card.adjusted(1, 1, -1, -1), 19.0, 19.0)
        p.save()
        p.setClipPath(clip)
        wash_alpha = int((22 if self._palette.use_dark_dwm else 14) + breath * 12)
        rg = QRadialGradient(QPointF(card.left() + 64.0, card.center().y()), card.width() * 0.42)
        rg.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), wash_alpha))
        rg.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
        p.fillRect(card, rg)
        p.restore()

        # 2. Compact Circular Percentage Readout (0% -> 100%)
        ring_d = 54.0
        ring_y = card.top() + (card.height() - ring_d) / 2.0
        ring_rect = QRectF(card.left() + 18.0, ring_y, ring_d, ring_d)

        p.setPen(QPen(QColor(*self._palette.track_rgba), 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(ring_rect)

        span_deg = (pct / 100.0) * 360.0
        if span_deg > 0.5:
            halo_col = QColor(accent.red(), accent.green(), accent.blue(), int(58 + breath * 40))
            p.setPen(QPen(halo_col, 8.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(ring_rect, 90 * 16, int(-span_deg * 16))

            p.setPen(QPen(accent, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(ring_rect, 90 * 16, int(-span_deg * 16))

        p.setPen(QColor(self._palette.text_primary))
        p.setFont(make_ui_font(10.2, QFont.Weight.Bold, tabular=True))
        p.drawText(ring_rect, Qt.AlignmentFlag.AlignCenter, f"{int(round(pct))}%")

        # 3. Single Clean Animated Progress Bar + Headline + Status Line (zero bottom checkpoints!)
        text_left = ring_rect.right() + 18.0
        has_action_btn = self.btn_dismiss.isVisible() or self.btn_cancel.isVisible()
        right_margin = 132.0 if has_action_btn else 24.0
        bar_w = max(120.0, card.right() - right_margin - text_left)

        p.setPen(QColor(self._palette.text_primary))
        f_head = make_ui_font(11.0, QFont.Weight.Bold, letter_spacing_px=-0.2)
        p.setFont(f_head)
        elided_head = p.fontMetrics().elidedText(self._headline, Qt.TextElideMode.ElideRight, int(bar_w))
        p.drawText(
            QRectF(text_left, card.top() + 11.0, bar_w, 20.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided_head,
        )

        p.setPen(QColor(self._palette.text_secondary))
        f_det = make_ui_font(9.2, QFont.Weight.Medium)
        p.setFont(f_det)
        elided_det = p.fontMetrics().elidedText(self._detail, Qt.TextElideMode.ElideRight, int(bar_w))
        p.drawText(
            QRectF(text_left, card.top() + 31.0, bar_w, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            elided_det,
        )

        # Single unified rounded glass progress bar (clean, smooth, luminous)
        bar_h = 10.0
        bar_rect = QRectF(text_left, card.top() + 56.0, bar_w, bar_h)
        bar_path = QPainterPath()
        bar_path.addRoundedRect(bar_rect, bar_h / 2.0, bar_h / 2.0)
        p.fillPath(bar_path, QColor(*self._palette.track_rgba))

        fill_w = max(0.0, bar_w * (pct / 100.0))
        if fill_w > 2.0:
            fill_rect = QRectF(bar_rect.left(), bar_rect.top(), fill_w, bar_h)
            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, bar_h / 2.0, bar_h / 2.0)
            bar_grad = QLinearGradient(fill_rect.topLeft(), fill_rect.topRight())
            if self._flow_mode == "DEDUPE" and pct < 100.0:
                bar_grad.setColorAt(0.0, QColor("#38BDF8"))
                bar_grad.setColorAt(0.55, accent)
                bar_grad.setColorAt(1.0, accent.lighter(118))
            else:
                bar_grad.setColorAt(0.0, accent.darker(110))
                bar_grad.setColorAt(1.0, accent.lighter(118))
            p.fillPath(fill_path, QBrush(bar_grad))

            if self._is_running and fill_w > 24.0:
                p.save()
                p.setClipPath(fill_path)
                sweep_t = self._pulse_phase / math.tau
                sx = fill_rect.left() - 48.0 + sweep_t * (fill_w + 96.0)
                shimmer = QLinearGradient(sx, 0.0, sx + 52.0, 0.0)
                shimmer.setColorAt(0.0, QColor(255, 255, 255, 0))
                shimmer.setColorAt(0.5, QColor(255, 255, 255, int(92 + 38 * calm_factor)))
                shimmer.setColorAt(1.0, QColor(255, 255, 255, 0))
                p.fillRect(fill_rect, shimmer)
                p.restore()

        p.end()
