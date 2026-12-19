"""Interactive anti-aliased Liquid Glass Storage Donut Chart (3-mode theme aware)."""

from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from mitodam.ui.theme.tokens import (
    CATEGORY_COLORS,
    ThemeMode,
    format_bytes,
    get_palette,
    make_ui_font,
    parse_theme_mode,
)


class StorageDonutChart(QWidget):
    """Animated interactive storage breakdown donut chart with refractive center lens."""

    categoryClicked = Signal(str)

    def __init__(self, mode: ThemeMode | bool = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._mode = parse_theme_mode(mode)
        self._palette = get_palette(self._mode)
        self._category_bytes: dict[str, int] = {}
        self._category_counts: dict[str, int] = {}
        self._slices: list[tuple[str, float, float, int, int]] = []
        self._hovered_category: str | None = None
        self._anim_progress: float = 1.0

        self.setMinimumSize(270, 270)
        self.setMouseTracking(True)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(460)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)

    def _on_anim_value(self, value: float) -> None:
        self._anim_progress = float(value)
        self.update()

    def set_theme_mode(self, mode: ThemeMode | bool) -> None:
        self._mode = parse_theme_mode(mode)
        self._palette = get_palette(self._mode)
        self.update()

    # Keep backwards-compatible alias
    def set_theme(self, dark_mode: bool) -> None:
        self.set_theme_mode(ThemeMode.DARK if dark_mode else ThemeMode.LIGHT)

    def set_data(
        self,
        category_bytes: dict[str, int],
        category_counts: dict[str, int],
        *,
        animate: bool = False,
    ) -> None:
        self._category_bytes = {k: int(v) for k, v in category_bytes.items() if int(v) > 0}
        self._category_counts = {k: int(v) for k, v in category_counts.items()}
        self._rebuild_slices()
        if animate:
            self._anim.stop()
            self._anim.setStartValue(0.15)
            self._anim.setEndValue(1.0)
            self._anim.start()
        else:
            self._anim_progress = 1.0
            self.update()

    def _rebuild_slices(self) -> None:
        total = sum(self._category_bytes.values())
        self._slices.clear()
        if total <= 0:
            return
        ordered = sorted(self._category_bytes.items(), key=lambda kv: kv[1], reverse=True)
        angle = 90.0
        for cat, b in ordered:
            span = (b / total) * 360.0
            self._slices.append((cat, angle, span, b, self._category_counts.get(cat, 0)))
            angle -= span

    def _hit_test(self, pos: QPointF) -> str | None:
        rect = self.rect()
        cx, cy = rect.center().x(), rect.center().y()
        dx = pos.x() - cx
        dy = cy - pos.y()
        dist = math.hypot(dx, dy)
        radius = min(rect.width(), rect.height()) * 0.42
        inner_r = radius * 0.58
        if not (inner_r <= dist <= radius * 1.12):
            return None

        deg = math.degrees(math.atan2(dy, dx))
        if deg < 0:
            deg += 360.0
        cw_from_top = (90.0 - deg) % 360.0
        acc = 0.0
        for cat, _start, span, _b, _c in self._slices:
            if acc <= cw_from_top <= acc + span:
                return cat
            acc += span
        return None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._hit_test(event.position())
        if hit != self._hovered_category:
            self._hovered_category = hit
            self.setCursor(Qt.CursorShape.PointingHandCursor if hit else Qt.CursorShape.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hovered_category is not None:
            self._hovered_category = None
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position())
            if hit:
                self.categoryClicked.emit(hit)
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette

        size = min(self.width(), self.height())
        ring_thickness = max(20.0, size * 0.13)
        pad = ring_thickness * 0.9 + 10.0
        cx, cy = self.width() / 2.0, self.height() / 2.0
        outer_d = size - (2.0 * pad)
        arc_rect = QRectF(cx - outer_d / 2.0, cy - outer_d / 2.0, outer_d, outer_d)

        # Frosted inner glass lens disc
        inner_d = outer_d - ring_thickness * 1.45
        lens_rect = QRectF(cx - inner_d / 2.0, cy - inner_d / 2.0, inner_d, inner_d)
        lens_grad = QLinearGradient(lens_rect.topLeft(), lens_rect.bottomRight())
        lens_grad.setColorAt(0.0, QColor(*p.panel_fill_tl))
        lens_grad.setColorAt(1.0, QColor(*p.panel_fill_br))
        painter.setBrush(lens_grad)
        painter.setPen(QPen(QColor(*p.rim_tl), 1.0))
        painter.drawEllipse(lens_rect)

        # Translucent track ring
        track_pen = QPen(QColor(*p.track_rgba), ring_thickness)
        track_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(track_pen)
        painter.drawEllipse(arc_rect)

        total_bytes = sum(self._category_bytes.values())
        total_files = sum(self._category_counts.values())

        # Luminous animated slices
        for cat, start_deg, span_deg, _b, _c in self._slices:
            is_hover = cat == self._hovered_category
            color = QColor(CATEGORY_COLORS.get(cat, "#94A3B8"))
            if is_hover:
                # Subtle soft outer halo for hovered slice
                glow_pen = QPen(QColor(color.red(), color.green(), color.blue(), 75), ring_thickness + 14.0)
                glow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(glow_pen)
                gap_g = 2.6 if len(self._slices) > 1 and span_deg > 4.0 else 0.0
                painter.drawArc(arc_rect, int(start_deg * 16), int(-max(0.8, (span_deg - gap_g) * self._anim_progress) * 16))
                color = color.lighter(116)

            pen_w = ring_thickness + (5.5 if is_hover else 0.0)
            pen = QPen(color, pen_w)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)

            gap = 2.2 if len(self._slices) > 1 and span_deg > 3.5 else 0.0
            draw_span = max(0.6, (span_deg - gap) * self._anim_progress)
            painter.drawArc(arc_rect, int(start_deg * 16), int(-draw_span * 16))

        # Center callout typography
        primary_color = QColor(p.text_primary)
        muted_color = QColor(p.text_muted)

        if self._hovered_category and total_bytes > 0:
            hb = self._category_bytes.get(self._hovered_category, 0)
            hc = self._category_counts.get(self._hovered_category, 0)
            pct = (hb / total_bytes) * 100.0
            line1 = self._hovered_category.title()
            line2 = format_bytes(hb)
            line3 = f"{pct:.1f}% · {hc:,} files"
        elif total_bytes > 0:
            line1 = "Indexed Storage"
            line2 = format_bytes(total_bytes)
            line3 = f"{total_files:,} files"
        else:
            line1 = "Ready to Scan"
            line2 = "0 B"
            line3 = "Select a drive above"

        # Center callout typography — strictly bounded inside the frosted inner lens (zero arc collision!)
        max_text_w = max(68.0, inner_d * 0.84)
        big_pt = 16.5 if inner_d >= 165.0 else (14.0 if inner_d >= 130.0 else 12.0)
        small_pt = 8.8 if inner_d >= 150.0 else 7.8

        f_small = make_ui_font(small_pt, QFont.Weight.Medium, tabular=True)
        f_big = make_ui_font(big_pt, QFont.Weight.Bold, letter_spacing_px=-0.35, tabular=True)

        painter.setPen(muted_color)
        painter.setFont(f_small)
        el1 = painter.fontMetrics().elidedText(line1, Qt.TextElideMode.ElideRight, int(max_text_w))
        painter.drawText(
            QRectF(cx - max_text_w / 2.0, cy - 34.0, max_text_w, 18.0),
            Qt.AlignmentFlag.AlignCenter,
            el1,
        )

        painter.setPen(primary_color)
        painter.setFont(f_big)
        el2 = painter.fontMetrics().elidedText(line2, Qt.TextElideMode.ElideRight, int(max_text_w))
        painter.drawText(
            QRectF(cx - max_text_w / 2.0, cy - 15.0, max_text_w, 30.0),
            Qt.AlignmentFlag.AlignCenter,
            el2,
        )

        painter.setPen(muted_color)
        painter.setFont(f_small)
        el3 = painter.fontMetrics().elidedText(line3, Qt.TextElideMode.ElideRight, int(max_text_w))
        painter.drawText(
            QRectF(cx - max_text_w / 2.0, cy + 16.0, max_text_w, 18.0),
            Qt.AlignmentFlag.AlignCenter,
            el3,
        )
        painter.end()
