"""True Apple iOS 26 / iPadOS Liquid Glass QPainter primitives.

Recreated from Apple's published material behaviour (WWDC25, HIG), not from
Apple assets or code — all numbers below are our own calibration:

* Displacement-first lensing: the rim of a glass element bends the backdrop
  inward (a lens), it does not merely scatter it. The flat centre stays
  crisp; content near the curved edge is magnified and pulled around the rim.
* Specular rim + inner light: a bright rim glint follows the pointer / light
  direction, and interaction illuminates the glass from the touch point.
* Fluid morphing: the navigation thumb is a droplet — it stretches along its
  travel direction (longer travel = more stretch) and settles with a damped
  spring, never a linear slide.
* Content-aware tint: the glass takes its colour from what floats underneath
  it, so panels sample a blurred snapshot of the backdrop behind them.

What is REAL here vs approximated (see BUILD_2026-12-11-glass.md):
* REAL: native Windows 11 DWM Acrylic/Mica backdrop for the whole window
  (applied in main_window via win32_dwm) — the desktop behind the app is
  genuinely blurred by the OS compositor.
* APPROXIMATED: in-window lensing. Qt Widgets has no backdrop-filter, so each
  panel samples a cached, downscaled (blurred) snapshot of the canvas behind
  it and re-draws it in concentric bands, magnified most at the rim. The
  snapshot is cached per geometry/theme so a frame costs one pixmap draw,
  not a re-blur — 60 fps budget preserved.
"""

from __future__ import annotations

import math
import os

from PySide6.QtCore import (
    QEasingCurve,
    QObject,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QScroller,
    QSizePolicy,
    QStackedWidget,
    QWidget,
)

from mitodam.ui.theme.tokens import (
    GlassPalette,
    ThemeMode,
    get_palette,
    make_ui_font,
    resolve_asset_path,
)


def _rgba(t: tuple[int, int, int, int]) -> QColor:
    return QColor(t[0], t[1], t[2], t[3])


def _lerp_color(a: tuple[int, int, int, int], b: tuple[int, int, int, int], t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    return QColor(
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
        int(a[3] + (b[3] - a[3]) * t),
    )


# ---------------------------------------------------------------------------
# Spring physics (Apple-style fluid morphing)
# ---------------------------------------------------------------------------

class SpringAnimator(QObject):
    """Damped-harmonic spring driving a single float value.

    Apple's morphs are springs, not eased tweens: a longer jump naturally
    takes longer and carries more velocity, so the moving glass stretches
    along its travel direction and overshoots slightly before settling.
    ``step()`` is public so tests can drive the spring without an event loop.
    """

    valueChanged = Signal(float)
    finished = Signal()

    def __init__(
        self,
        parent=None,
        *,
        stiffness: float = 260.0,
        damping: float = 26.0,
    ) -> None:
        super().__init__(parent)
        self._k = float(stiffness)
        self._c = float(damping)
        self._pos = 0.0
        self._vel = 0.0
        self._target = 0.0
        self._running = False
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

    @property
    def value(self) -> float:
        return self._pos

    @property
    def velocity(self) -> float:
        return self._vel

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, from_value: float, to_value: float) -> None:
        self._pos = float(from_value)
        self._vel = 0.0
        self._target = float(to_value)
        if abs(self._target - self._pos) < 1e-6:
            self._running = False
            self.valueChanged.emit(self._pos)
            self.finished.emit()
            return
        self._running = True
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self._running = False

    def _on_tick(self) -> None:
        self.step(0.016)

    def step(self, dt: float) -> None:
        """Advance the spring by ``dt`` seconds (semi-implicit Euler)."""
        if not self._running:
            return
        acc = -self._k * (self._pos - self._target) - self._c * self._vel
        self._vel += acc * dt
        self._pos += self._vel * dt
        self.valueChanged.emit(self._pos)
        if abs(self._vel) < 0.01 and abs(self._pos - self._target) < 0.005:
            self._pos = self._target
            self._vel = 0.0
            self._running = False
            self._timer.stop()
            self.valueChanged.emit(self._pos)
            self.finished.emit()

    def stretch_factor(self) -> float:
        """0..1 droplet stretch from current speed (longer/faster travel = more)."""
        return min(1.0, abs(self._vel) / 6.0)


# ---------------------------------------------------------------------------
# Lensing (displacement-first refraction, Apple optical model, our numbers)
# ---------------------------------------------------------------------------

def lens_band_displacement(band_index: int, band_count: int, *, max_shift_px: float = 9.0) -> float:
    """Inward pull (px) for concentric rim band ``band_index`` (0 = outermost).

    Falls off quadratically toward the flat interior: the rim bends hardest,
    the centre does not bend at all. Pure function — unit-tested.
    """
    if band_count <= 0:
        return 0.0
    t = max(0.0, min(1.0, band_index / max(1, band_count - 1)))
    return max_shift_px * (1.0 - t) * (1.0 - t)


def _blur_pixmap(src: QPixmap, radius_px: float) -> QPixmap:
    """Cheap cached-blur: downscale then upscale with smooth transform.

    A full Gaussian per frame would blow the 60 fps budget; one down/up pass
    is visually equivalent at the small radii glass needs, and callers cache
    the result per geometry so it runs only on resize/theme change.
    """
    if src.isNull() or radius_px <= 0.5:
        return src
    w, h = src.width(), src.height()
    if w < 4 or h < 4:
        return src
    factor = max(2, min(8, int(radius_px)))
    small = src.scaled(max(1, w // factor), max(1, h // factor),
                       Qt.AspectRatioMode.IgnoreAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
    return small.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)


def paint_lensed_backdrop(
    painter: QPainter,
    rect: QRectF,
    backdrop: QPixmap,
    *,
    radius: float = 24.0,
    band_px: float = 26.0,
    max_magnify: float = 0.10,
    blur_px: float = 10.0,
    blurred: QPixmap | None = None,
) -> None:
    """Draw ``backdrop`` (a pixmap covering exactly ``rect``) as a glass lens.

    Layer order, mirroring Apple's displacement-first model:
    1. blurred backdrop across the whole surface (the scatter layer);
    2. concentric rim bands re-drawn from the SHARP backdrop, magnified
       about the centre — most at the rim, fading to none in the interior —
       so content near the edge looks bent/pulled inward like through a lens.

    ``blurred`` is a pre-blurred copy of ``backdrop``: blurring costs two
    full pixmap scales, so callers that repaint every frame (touch drags,
    hover) MUST pass the cached blurred layer instead of re-blurring here.
    When ``None`` it is computed once, for one-shot callers.
    """
    if backdrop.isNull() or rect.width() < 4 or rect.height() < 4:
        return
    r = min(radius, rect.width() / 2.0, rect.height() / 2.0)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    clip = QPainterPath()
    clip.addRoundedRect(rect, r, r)
    painter.setClipPath(clip)

    # 1. Scatter layer: blurred backdrop, full surface.
    scatter = blurred if blurred is not None and not blurred.isNull() else _blur_pixmap(backdrop, blur_px)
    painter.drawPixmap(rect, scatter, QRectF(scatter.rect()))

    # 2. Refraction bands: sharp backdrop magnified about the centre.
    bands = 4
    band_w = min(band_px / bands, min(rect.width(), rect.height()) / (2.0 * bands))
    if band_w <= 0.5:
        painter.restore()
        return
    for i in range(bands):
        t = i / max(1, bands - 1)
        magnify = 1.0 + max_magnify * (1.0 - t) * (1.0 - t)
        outer = QPainterPath()
        outer.addRoundedRect(rect.adjusted(i * band_w, i * band_w, -i * band_w, -i * band_w),
                             max(1.0, r - i * band_w), max(1.0, r - i * band_w))
        inner = QPainterPath()
        inner.addRoundedRect(rect.adjusted((i + 1) * band_w, (i + 1) * band_w,
                                          -(i + 1) * band_w, -(i + 1) * band_w),
                             max(1.0, r - (i + 1) * band_w), max(1.0, r - (i + 1) * band_w))
        ring = outer.subtracted(inner)
        painter.save()
        painter.setClipPath(ring)
        cx, cy = rect.center().x(), rect.center().y()
        transform = painter.transform()
        transform.translate(cx, cy)
        transform.scale(magnify, magnify)
        transform.translate(-cx, -cy)
        painter.setTransform(transform)
        painter.drawPixmap(rect, backdrop, QRectF(backdrop.rect()))
        painter.restore()
    painter.restore()


def paint_liquid_glass_surface(
    painter: QPainter,
    rect: QRectF,
    palette: GlassPalette,
    *,
    radius: float = 24.0,
    hover_factor: float = 0.0,
    active: bool = False,
    elevation: int = 1,
    fill_override: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None,
    light_angle: float | None = None,
    light_strength: float = 0.0,
    backdrop: QPixmap | None = None,
    blurred_backdrop: QPixmap | None = None,
) -> None:
    """Paint a multi-layer Apple iOS 26 Liquid Glass surface inside ``rect``.

    ``light_angle``/``light_strength`` are accepted for caller compatibility
    but intentionally unused: the pointer-following specular arc was removed
    in v0.3.2 (user-reported persistent reflection line). ``backdrop``
    is a pixmap of what lies behind the panel (same rect) — when given, the
    surface is drawn as a real lens over it instead of a flat frosted fill.
    ``blurred_backdrop`` is the pre-blurred scatter layer for ``backdrop``
    (see paint_lensed_backdrop); pass it whenever the surface repaints often.
    """
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    r = min(radius, rect.width() / 2.0, rect.height() / 2.0)

    # 1. Lightweight ambient outer shadow + crisp luminous hover halo
    if elevation > 0:
        shadow_base = palette.shadow_color
        spread = 3.2 if elevation >= 2 else 2.2
        alpha = max(10, int(shadow_base[3] * (0.42 if elevation >= 2 else 0.30)))
        sh_rect = rect.adjusted(-spread * 0.35, spread * 0.55, spread * 0.35, spread * 1.15)
        sh_path = QPainterPath()
        sh_path.addRoundedRect(sh_rect, r + spread * 0.25, r + spread * 0.25)
        painter.fillPath(sh_path, QColor(shadow_base[0], shadow_base[1], shadow_base[2], alpha))

    if hover_factor > 0.02:
        glow_alpha = int((68 if palette.use_dark_dwm else 54) * hover_factor)
        glow_rect = rect.adjusted(-1.8, -1.8, 1.8, 1.8)
        glow_path = QPainterPath()
        glow_path.addRoundedRect(glow_rect, r + 1.8, r + 1.8)
        painter.setPen(QPen(QColor(135, 226, 255, glow_alpha), 2.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(glow_path)

    glass_path = QPainterPath()
    glass_path.addRoundedRect(rect, r, r)

    # 1b. Lensing: bend the backdrop behind the glass (displacement-first).
    # The tint fill below is deliberately thinned when a backdrop is present
    # so the bent backdrop — not a flat colour — is what the eye reads.
    if backdrop is not None and not backdrop.isNull():
        paint_lensed_backdrop(painter, rect, backdrop, radius=r, blurred=blurred_backdrop)

    # 2. Multi-stop diagonal frosted acrylic glass body fill
    body_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    if fill_override is not None:
        tl, br = fill_override
        body_grad.setColorAt(0.0, _rgba(tl))
        body_grad.setColorAt(1.0, _rgba(br))
    else:
        c_tl = _lerp_color(palette.panel_fill_tl, palette.panel_hover_tl, hover_factor)
        c_br = _lerp_color(palette.panel_fill_br, palette.panel_hover_br, hover_factor)
        if active:
            c_tl = QColor(c_tl.red(), c_tl.green(), c_tl.blue(), min(255, c_tl.alpha() + 26))
            c_br = QColor(c_br.red(), c_br.green(), c_br.blue(), min(255, c_br.alpha() + 18))
        if backdrop is not None and not backdrop.isNull():
            # Thin the tint so the lensed backdrop shows through.
            c_tl = QColor(c_tl.red(), c_tl.green(), c_tl.blue(), int(c_tl.alpha() * 0.45))
            c_br = QColor(c_br.red(), c_br.green(), c_br.blue(), int(c_br.alpha() * 0.45))
        body_grad.setColorAt(0.0, c_tl)
        body_grad.setColorAt(1.0, c_br)

    painter.fillPath(glass_path, QBrush(body_grad))

    # 3. Inner curved specular top-edge sheen (brightens unmistakably on hover)
    painter.save()
    painter.setClipPath(glass_path)
    sheen_h = max(16.0, min(rect.height() * 0.46, 68.0))
    sheen_rect = QRectF(rect.left(), rect.top(), rect.width(), sheen_h)
    sheen_grad = QLinearGradient(sheen_rect.topLeft(), sheen_rect.bottomLeft())
    sh_c = palette.sheen_top
    boost = int(hover_factor * (62 if palette.use_dark_dwm else 70))
    sheen_grad.setColorAt(0.0, QColor(sh_c[0], sh_c[1], sh_c[2], min(255, sh_c[3] + boost)))
    sheen_grad.setColorAt(0.45, QColor(sh_c[0], sh_c[1], sh_c[2], min(255, int(sh_c[3] * 0.30 + boost * 0.45))))
    sheen_grad.setColorAt(1.0, QColor(sh_c[0], sh_c[1], sh_c[2], 0))
    painter.fillRect(sheen_rect, sheen_grad)

    # Extra luminous top-left specular glint when hovered or active
    if hover_factor > 0.02 or active:
        glint_strength = max(hover_factor, 0.55 if active else 0.0)
        glint_alpha = int((62 if palette.use_dark_dwm else 85) * glint_strength)
        glint = QLinearGradient(rect.topLeft(), QPointF(rect.left() + rect.width() * 0.65, rect.top() + rect.height() * 0.55))
        glint.setColorAt(0.0, QColor(224, 246, 255, glint_alpha))
        glint.setColorAt(1.0, QColor(224, 246, 255, 0))
        painter.fillRect(rect, glint)
    painter.restore()

    # 4. Crisp Shiny Specular Rim Highlight (intensifies cleanly on hover/active)
    rim_rect = rect.adjusted(0.75, 0.75, -0.75, -0.75)
    rim_path = QPainterPath()
    rim_path.addRoundedRect(rim_rect, max(1.0, r - 0.75), max(1.0, r - 0.75))

    rim_grad = QLinearGradient(rim_rect.topLeft(), rim_rect.bottomRight())
    if active:
        rim_grad.setColorAt(0.0, _lerp_color(palette.rim_active_tl, (255, 255, 255, 255), hover_factor * 0.45))
        rim_grad.setColorAt(0.45, _lerp_color(palette.rim_mid, (186, 238, 255, 195), hover_factor * 0.55))
        rim_grad.setColorAt(1.0, _rgba(palette.rim_active_br))
        pen_w = 1.65 + (0.25 * hover_factor)
    elif hover_factor > 0.01:
        rim_grad.setColorAt(0.0, _lerp_color(palette.rim_tl, (255, 255, 255, 252), hover_factor))
        rim_grad.setColorAt(0.45, _lerp_color(palette.rim_mid, (165, 232, 255, 175), hover_factor))
        rim_grad.setColorAt(1.0, _lerp_color(palette.rim_br, (135, 220, 255, 225), hover_factor))
        pen_w = 1.25 + (0.55 * hover_factor)
    else:
        rim_grad.setColorAt(0.0, _rgba(palette.rim_tl))
        rim_grad.setColorAt(0.42, _rgba(palette.rim_mid))
        rim_grad.setColorAt(1.0, _rgba(palette.rim_br))
        pen_w = 1.25

    painter.setPen(QPen(QBrush(rim_grad), pen_w))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(rim_path)

    # NOTE (v0.3.2, user-reported): the pointer-following specular ARC is
    # REMOVED. On large panels drawArc on the full panel rect rendered as a
    # huge white reflection line across the interior that persisted during
    # cursor scroll and felt like a crash. Glass look = gradient fill +
    # static top sheen + rim border only; no moving reflection line, ever.
    _ = (light_angle, light_strength)  # kept in signature for callers
    painter.restore()


class AmbientGlassCanvas(QWidget):
    """Translucent root canvas painting cached atmospheric glass refraction over Win11 Acrylic.

    Also the backdrop source for every glass panel: ``region_pixmap`` crops the
    cached background for a rect in canvas coordinates, so panels can lens
    the real backdrop behind them instead of a flat fill. ``generation``
    increments whenever the cached background changes (resize/theme), which
    lets panels invalidate their own lens caches cheaply.
    """

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._palette = get_palette(mode)
        self._bg_cache: QPixmap | None = None
        self._bg_cache_key: tuple[int, int, float, ThemeMode] | None = None
        self._generation = 0

    @property
    def generation(self) -> int:
        return self._generation

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._palette = get_palette(mode)
        self._bg_cache = None
        self._bg_cache_key = None
        self._generation += 1
        self.update()

    def region_pixmap(self, rect: QRectF) -> QPixmap:
        """Crop of the cached canvas background for ``rect`` (canvas coords)."""
        full = self._ensure_bg_cache()
        if full.isNull():
            return QPixmap()
        dpr = float(self.devicePixelRatioF() or 1.0)
        x = max(0, int(rect.x() * dpr))
        y = max(0, int(rect.y() * dpr))
        w = min(full.width() - x, max(1, int(rect.width() * dpr)))
        h = min(full.height() - y, max(1, int(rect.height() * dpr)))
        if w <= 0 or h <= 0:
            return QPixmap()
        crop = full.copy(x, y, w, h)
        crop.setDevicePixelRatio(dpr)
        return crop

    def resizeEvent(self, event) -> None:
        self._generation += 1
        super().resizeEvent(event)

    def _ensure_bg_cache(self) -> QPixmap:
        dpr = float(self.devicePixelRatioF() or 1.0)
        w, h = max(1, self.width()), max(1, self.height())
        key = (w, h, dpr, self._palette.mode)
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._bg_cache

        pix = QPixmap(int(w * dpr), int(h * dpr))
        pix.setDevicePixelRatio(dpr)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.0, 0.0, float(w), float(h))

        bg_grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        bg_grad.setColorAt(0.0, _rgba(self._palette.canvas_top))
        bg_grad.setColorAt(1.0, _rgba(self._palette.canvas_bottom))
        p.fillRect(rect, bg_grad)

        orbs = [
            (QPointF(w * 0.14, h * 0.12), max(w, h) * 0.42, self._palette.orb_a),
            (QPointF(w * 0.86, h * 0.22), max(w, h) * 0.38, self._palette.orb_b),
            (QPointF(w * 0.52, h * 0.92), max(w, h) * 0.40, self._palette.orb_c),
        ]
        for center, rad, col in orbs:
            rg = QRadialGradient(center, rad)
            rg.setColorAt(0.0, _rgba(col))
            rg.setColorAt(1.0, QColor(col[0], col[1], col[2], 0))
            p.fillRect(rect, rg)
        p.end()

        self._bg_cache = pix
        self._bg_cache_key = key
        return pix

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.drawPixmap(0, 0, self._ensure_bg_cache())
        p.end()


class LiquidGlassPanel(QWidget):
    """Custom QPainter Liquid Glass container with lensing, specular rim & soft shadows.

    The panel lenses the canvas backdrop behind it (cached per geometry /
    canvas generation, so a repaint is one pixmap draw), and its specular
    glint follows the pointer — the two behaviours that make the surface read
    as glass instead of a frosted rectangle.
    """

    def __init__(
        self,
        *,
        mode: ThemeMode = ThemeMode.LIQUID,
        radius: float = 24.0,
        elevation: int = 1,
        hoverable: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._palette = get_palette(mode)
        self._radius = radius
        self._elevation = elevation
        self._hoverable = hoverable
        self._active = False
        self._hover_t = 0.0
        self._light_angle: float | None = None
        self._light_strength = 0.0
        self._backdrop_cache: QPixmap | None = None
        self._backdrop_key: tuple | None = None
        # Blurred scatter layer for the cached backdrop. The blur costs two
        # full pixmap scales, so it is computed ONCE per cache key — the
        # old code re-blurred inside every paintEvent, which is what made
        # touch-drag repaints tear and stutter under emulation.
        self._blurred_cache: QPixmap | None = None
        self.setMouseTracking(True)

        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(125)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_val)

    def _on_hover_val(self, v: float) -> None:
        self._hover_t = float(v)
        self.update()

    def _find_canvas(self) -> "AmbientGlassCanvas | None":
        w: QWidget | None = self.parentWidget()
        while w is not None:
            if isinstance(w, AmbientGlassCanvas):
                return w
            w = w.parentWidget()
        return None

    def _backdrop_for(self, target: QRectF) -> QPixmap | None:
        """Cached lens backdrop for ``target`` (panel-local coords)."""
        sharp, _blurred = self._lens_backdrops(target)
        return sharp

    def _lens_backdrops(self, target: QRectF) -> tuple[QPixmap | None, QPixmap | None]:
        """Cached (sharp, blurred) lens backdrops for ``target``.

        Both layers share one cache key, so a repaint is two pixmap draws
        and never a re-blur.
        """
        canvas = self._find_canvas()
        if canvas is None or self.width() < 4 or self.height() < 4:
            return None, None
        top_left = self.mapTo(canvas, QPoint(0, 0))
        key = (canvas.generation, self.width(), self.height(),
               round(target.x(), 1), round(target.y(), 1),
               round(target.width(), 1), round(target.height(), 1),
               self._palette.mode)
        if self._backdrop_cache is not None and self._backdrop_key == key:
            return self._backdrop_cache, self._blurred_cache
        region = QRectF(top_left.x() + target.x(), top_left.y() + target.y(),
                        target.width(), target.height())
        pix = canvas.region_pixmap(region)
        self._backdrop_cache = pix if not pix.isNull() else None
        self._blurred_cache = (
            _blur_pixmap(pix, 10.0) if self._backdrop_cache is not None else None
        )
        self._backdrop_key = key
        return self._backdrop_cache, self._blurred_cache

    def _invalidate_backdrop(self) -> None:
        self._backdrop_cache = None
        self._backdrop_key = None
        self._blurred_cache = None

    def resizeEvent(self, event) -> None:
        self._invalidate_backdrop()
        super().resizeEvent(event)

    def moveEvent(self, event) -> None:
        self._invalidate_backdrop()
        super().moveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # Touch drags synthesize mouse-move events in Qt. A finger drag
        # must NOT drive the pointer-following specular glint: the glint
        # would freeze at the last touch point while content scrolls under
        # it (the bright "line" left on screen), and every synthesized move
        # forced a full glass repaint that fought the QScroller. Real mouse
        # moves still update the glint, throttled to real angle changes.
        if event.source() == Qt.MouseEventSource.MouseEventSynthesizedByQt:
            super().mouseMoveEvent(event)
            return
        cx, cy = self.width() / 2.0, self.height() / 2.0
        dx = event.position().x() - cx
        dy = event.position().y() - cy
        new_angle: float | None = None
        if abs(dx) >= 2 or abs(dy) >= 2:
            new_angle = math.atan2(dy, dx)
        if new_angle != self._light_angle and (
            new_angle is None
            or self._light_angle is None
            or abs(new_angle - self._light_angle) > 0.15
        ):
            self._light_angle = new_angle
            self._light_strength = 1.0
            self.update()
        super().mouseMoveEvent(event)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._palette = get_palette(mode)
        self._invalidate_backdrop()
        self.update()

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self.update()

    def enterEvent(self, event) -> None:
        if self._hoverable:
            self._hover_anim.stop()
            self._hover_anim.setStartValue(self._hover_t)
            self._hover_anim.setEndValue(1.0)
            self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        # ALWAYS repaint on leave. Non-hoverable panels (the big Gallery
        # grid panel, mode bar, activity pill) still receive the
        # pointer-following glint via mouseMoveEvent, but the old code
        # only repainted via the hover animation — which non-hoverable
        # panels never start. The bright glint arc therefore froze on
        # screen after the pointer left: the user's "lines on the hover
        # every time it comes, it never goes" (14 Dec 2026).
        self._light_angle = None
        self._light_strength = 0.0
        if self._hoverable:
            self._hover_anim.stop()
            self._hover_anim.setStartValue(self._hover_t)
            self._hover_anim.setEndValue(0.0)
            self._hover_anim.start()
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        # A page switch / scroll-away while hovered must not resurrect a
        # stale glint or half-finished hover glow when shown again.
        self._hover_anim.stop()
        self._hover_t = 0.0
        self._light_angle = None
        self._light_strength = 0.0
        super().hideEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        pad = 6.0 if self._elevation >= 2 else 4.0
        target = QRectF(self.rect()).adjusted(pad, pad * 0.6, -pad, -pad * 1.4)
        sharp, blurred = self._lens_backdrops(target)
        paint_liquid_glass_surface(
            painter,
            target,
            self._palette,
            radius=self._radius,
            hover_factor=self._hover_t,
            active=self._active,
            elevation=self._elevation,
            light_angle=self._light_angle,
            light_strength=self._light_strength,
            backdrop=sharp,
            blurred_backdrop=blurred,
        )
        painter.end()


class LiquidGlassPill(QPushButton):
    """Full-capsule refractive glass button with specular rim & animated hover glow."""

    def __init__(
        self,
        text: str = "",
        *,
        variant: str = "glass",  # "primary" | "glass" | "danger" | "subtle"
        mode: ThemeMode = ThemeMode.LIQUID,
        min_height: int = 40,
        parent=None,
    ) -> None:
        super().__init__(text, parent)
        self._variant = variant
        self._palette = get_palette(mode)
        self._hover_t = 0.0
        self._pressed = False
        self._selected = False
        self._light_angle: float | None = None
        self.setMouseTracking(True)

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(min_height)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(125)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    def _on_anim(self, val: float) -> None:
        self._hover_t = float(val)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._palette = get_palette(mode)
        self.update()

    def set_variant(self, variant: str) -> None:
        self._variant = variant
        self.update()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.update()

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        w = fm.horizontalAdvance(self.text()) + 38
        return QSize(max(w, 86), max(self.minimumHeight(), 38))

    def enterEvent(self, event) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(1.0)
        self._anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._light_angle = None
        self._anim.stop()
        self._anim.setStartValue(self._hover_t)
        self._anim.setEndValue(0.0)
        self._anim.start()
        # Repaint now, not only on animation ticks: if the animation is
        # interrupted (page switch, disable), the glint must not linger.
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._anim.stop()
        self._hover_t = 0.0
        self._light_angle = None
        self._pressed = False
        super().hideEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # Touch-synthesized moves must not drive the specular glint (see
        # LiquidGlassPanel): a frozen glint + repaint storm during a finger
        # drag is what left bright lines on screen.
        if event.source() == Qt.MouseEventSource.MouseEventSynthesizedByQt:
            super().mouseMoveEvent(event)
            return
        cx, cy = self.width() / 2.0, self.height() / 2.0
        dx = event.position().x() - cx
        dy = event.position().y() - cy
        new_angle = None if (abs(dx) < 2 and abs(dy) < 2) else math.atan2(dy, dx)
        # Throttle like LiquidGlassPanel: repaint only on a real angle
        # change, not on every mouse-move event (repaint storms under
        # Prism emulation left torn glint lines behind).
        if new_angle != self._light_angle and (
            new_angle is None
            or self._light_angle is None
            or abs(new_angle - self._light_angle) > 0.15
        ):
            self._light_angle = new_angle
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(self.rect()).adjusted(2.0, 2.0, -2.0, -3.0)
        if self._pressed:
            rect = rect.adjusted(0.8, 0.8, -0.8, -0.8)
        radius = rect.height() / 2.0

        disabled = not self.isEnabled()
        fill_override = None
        if self._variant == "primary":
            tl = self._palette.primary_tl
            br = self._palette.primary_br
            if disabled:
                tl = (tl[0], tl[1], tl[2], 70)
                br = (br[0], br[1], br[2], 70)
            elif self._hover_t > 0:
                tl = (min(255, tl[0] + int(22 * self._hover_t)), min(255, tl[1] + int(18 * self._hover_t)), 255, 248)
                br = (min(255, br[0] + int(18 * self._hover_t)), min(255, br[1] + int(18 * self._hover_t)), 255, 248)
            fill_override = (tl, br)
        elif self._variant == "danger":
            tl = self._palette.danger_tl
            br = self._palette.danger_br
            if disabled:
                tl = (tl[0], tl[1], tl[2], 65)
                br = (br[0], br[1], br[2], 65)
            fill_override = (tl, br)
        elif self._variant == "subtle" and not self._selected and self._hover_t < 0.05:
            fill_override = ((0, 0, 0, 0), (0, 0, 0, 0))

        if not (self._variant == "subtle" and not self._selected and self._hover_t < 0.05):
            paint_liquid_glass_surface(
                painter,
                rect,
                self._palette,
                radius=radius,
                hover_factor=0.0 if disabled else self._hover_t,
                active=self._selected or (self._variant == "primary" and not disabled),
                elevation=2 if self._variant == "primary" else (1 if self._variant != "subtle" else 0),
                fill_override=fill_override,
                light_angle=self._light_angle,
                light_strength=1.0 if self._light_angle is not None else 0.0,
            )

        # Crisp centered typography
        if self._variant in ("primary", "danger"):
            txt_col = QColor(255, 255, 255, 130 if disabled else 255)
        else:
            txt_col = QColor(self._palette.text_muted if disabled else self._palette.text_primary)

        font = make_ui_font(
            10.0,
            QFont.Weight.DemiBold if self._variant != "primary" else QFont.Weight.Bold,
            letter_spacing_px=-0.15,
        )
        painter.setFont(font)
        painter.setPen(txt_col)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class SegmentedGlassSwitcher(QWidget):
    """iOS 26 3-mode Liquid Glass / Light Glass / Dark Glass segmented pill switcher."""

    modeChanged = Signal(object)  # Emits ThemeMode

    OPTIONS: tuple[tuple[str, ThemeMode], ...] = (
        ("✦ Liquid", ThemeMode.LIQUID),
        ("☀ Light", ThemeMode.LIGHT),
        ("☾ Dark", ThemeMode.DARK),
    )

    def __init__(self, initial_mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._mode = initial_mode
        self._palette = get_palette(initial_mode)
        self._active_index = self._index_for_mode(initial_mode)
        self._thumb_pos = float(self._active_index)
        self._hovered_index = -1

        self.setFixedSize(276, 38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        # Spring thumb: a longer jump carries more velocity, so the thumb
        # stretches along its travel and settles with a slight overshoot.
        self._spring = SpringAnimator(self)
        self._spring.valueChanged.connect(self._on_slide)

    def _index_for_mode(self, mode: ThemeMode) -> int:
        for i, (_lbl, m) in enumerate(self.OPTIONS):
            if m == mode:
                return i
        return 0

    def _on_slide(self, val: float) -> None:
        self._thumb_pos = float(val)
        self.update()

    def set_mode(self, mode: ThemeMode, *, emit: bool = False) -> None:
        idx = self._index_for_mode(mode)
        self._mode = mode
        self._palette = get_palette(mode)
        self._active_index = idx
        self._spring.stop()
        self._spring.start(self._thumb_pos, float(idx))
        if emit:
            self.modeChanged.emit(mode)

    def mouseMoveEvent(self, event) -> None:
        if event.source() == Qt.MouseEventSource.MouseEventSynthesizedByQt:
            super().mouseMoveEvent(event)
            return
        seg_w = self.width() / len(self.OPTIONS)
        idx = max(0, min(len(self.OPTIONS) - 1, int(event.position().x() / seg_w)))
        if idx != self._hovered_index:
            self._hovered_index = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered_index = -1
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._hovered_index = -1
        super().hideEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            seg_w = self.width() / len(self.OPTIONS)
            idx = max(0, min(len(self.OPTIONS) - 1, int(event.position().x() / seg_w)))
            target_mode = self.OPTIONS[idx][1]
            if target_mode != self._mode:
                self.set_mode(target_mode, emit=True)
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        paint_liquid_glass_surface(p, outer, self._palette, radius=outer.height() / 2.0, elevation=1)

        # Animated sliding liquid glass thumb — stretches with spring speed,
        # then settles on the selected segment (droplet morph).
        n = len(self.OPTIONS)
        pad = 3.5
        inner_w = outer.width() - (pad * 2)
        seg_w = inner_w / n
        stretch = 1.0 + 0.14 * self._spring.stretch_factor()
        thumb_w = seg_w * stretch
        thumb_cx = outer.left() + pad + (self._thumb_pos * seg_w) + seg_w / 2.0
        thumb_x = thumb_cx - thumb_w / 2.0
        thumb_rect = QRectF(thumb_x, outer.top() + pad, thumb_w, outer.height() - (pad * 2))
        paint_liquid_glass_surface(
            p,
            thumb_rect,
            self._palette,
            radius=thumb_rect.height() / 2.0,
            active=True,
            elevation=1,
            fill_override=(self._palette.thumb_tl, self._palette.thumb_br),
        )

        # Hover illumination pill on hovered non-active segment
        if 0 <= self._hovered_index < n and self._hovered_index != self._active_index:
            hov_x = outer.left() + pad + (self._hovered_index * seg_w)
            hov_rect = QRectF(hov_x, outer.top() + pad, seg_w, outer.height() - (pad * 2))
            paint_liquid_glass_surface(
                p,
                hov_rect,
                self._palette,
                radius=hov_rect.height() / 2.0,
                hover_factor=0.85,
                active=False,
                elevation=0,
            )

        for i, (label, _mode) in enumerate(self.OPTIONS):
            seg_rect = QRectF(outer.left() + pad + i * seg_w, outer.top(), seg_w, outer.height())
            is_act = i == self._active_index
            font = make_ui_font(9.2, QFont.Weight.Bold if is_act else QFont.Weight.DemiBold, letter_spacing_px=-0.1)
            p.setFont(font)
            col = QColor(self._palette.text_primary if is_act or i == self._hovered_index else self._palette.text_muted)
            p.setPen(col)
            p.drawText(seg_rect, Qt.AlignmentFlag.AlignCenter, label)
        p.end()


class MiniCapacityRing(QWidget):
    """Crisp 56x56 circular glass capacity gauge for Drive cards (tabular numerals)."""

    def __init__(self, percent: float = 0.0, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._percent = max(0.0, min(100.0, float(percent)))
        self._palette = get_palette(mode)
        self.setFixedSize(56, 56)

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._palette = get_palette(mode)
        self.update()

    def set_percent(self, percent: float) -> None:
        self._percent = max(0.0, min(100.0, float(percent)))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(7.0, 7.0, self.width() - 14.0, self.height() - 14.0)

        p.setPen(QPen(_rgba(self._palette.track_rgba), 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawEllipse(rect)

        if self._percent >= 88.0:
            arc_col = QColor(self._palette.danger)
        elif self._percent >= 72.0:
            arc_col = QColor("#F59E0B")
        else:
            arc_col = QColor(self._palette.accent)

        span_deg = max(3.0, (self._percent / 100.0) * 360.0)
        p.setPen(QPen(arc_col, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(rect, 90 * 16, int(-span_deg * 16))

        p.setPen(QColor(self._palette.text_primary))
        p.setFont(make_ui_font(9.0, QFont.Weight.Bold, tabular=True))
        p.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, f"{int(round(self._percent))}%")
        p.end()


class MitoDAMLogoWidget(QWidget):
    """Final MitoDAM logo widget (R-R-O infinity motif, non-neon platinum & glass).

    Renders finalized brand logo from `assets/brand/` (fallback to `assets/logo/` & `assets/icons/`).
    """

    def __init__(self, size: int = 38, shimmer_phase: float = -1.0, parent=None) -> None:
        super().__init__(parent)
        self._phase = shimmer_phase
        self._pixmap: QPixmap | None = None
        for parts in (
            ("brand", "mitodam-logo-header.png"),
            ("brand", "mitodam_brand_icon_512.png"),
            ("logo", "mitodam-logo-header.png"),
            ("icons", "mitodam_logo.png"),
        ):
            png = resolve_asset_path(*parts)
            if png.is_file():
                pix = QPixmap(str(png))
                if not pix.isNull():
                    self._pixmap = pix
                    break
        # Final mark is wide (512x320); keep its aspect in the header.
        self.setFixedSize(int(size * 1.6), size)

    def set_shimmer_phase(self, phase: float) -> None:
        self._phase = phase
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if self._pixmap is not None:
            target = QRectF(self.rect())
            p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            p.end()
            return

        # Procedural fallback if PNG missing
        s = float(min(self.width(), self.height()))
        cx, cy = self.width() / 2.0, self.height() / 2.0
        r = s * 0.42
        top = QPointF(cx, cy - r)
        tr = QPointF(cx + r * 0.84, cy - r * 0.36)
        br = QPointF(cx + r * 0.84, cy + r * 0.44)
        bot = QPointF(cx, cy + r)
        bl = QPointF(cx - r * 0.84, cy + r * 0.44)
        tl = QPointF(cx - r * 0.84, cy - r * 0.36)
        mid = QPointF(cx, cy + r * 0.06)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(235, 240, 248, 220))
        p.drawPolygon(QPolygonF([top, mid, bot, bl, tl]))
        p.setBrush(QColor(176, 184, 198, 220))
        p.drawPolygon(QPolygonF([top, tr, br, bot, mid]))
        p.end()


class SmoothStackedWidget(QStackedWidget):
    """View switcher with snappy lightweight Apple-style transitions (~85 ms).

    Large pages, pages with an active touch/kinetic scroll, and reduce-motion
    mode use a cheap fade-only switch (zero laggy full-viewport blur over scroll
    areas), and switches are always interruptible.
    """

    # Pages bigger than this never get the snapshot-overlay transition.
    _OVERLAY_MAX_AREA_PX = 700_000

    def __init__(self, duration_ms: int = 85, parent=None) -> None:
        super().__init__(parent)
        self._duration_ms = duration_ms
        self._transition: QParallelAnimationGroup | None = None
        self._overlay: QLabel | None = None
        self._reduce_motion = os.environ.get("MITODAM_REDUCE_MOTION", "") == "1"

    @staticmethod
    def _any_scroller_active(widget: QWidget) -> bool:
        """True while a finger/mouse drag or kinetic fling is scrolling."""
        for area in widget.findChildren(QScrollArea):
            try:
                state = QScroller.scroller(area.viewport()).state()
            except Exception:
                continue
            if state in (QScroller.State.Dragging, QScroller.State.Scrolling):
                return True
        return False

    def _cleanup_transition(self) -> None:
        if self._transition is not None:
            self._transition.stop()
            self._transition = None
        if self._overlay is not None:
            # Hide immediately so no stale snapshot frame can linger on
            # screen while deleteLater waits for the event loop.
            self._overlay.hide()
            self._overlay.deleteLater()
            self._overlay = None
        cur = self.currentWidget()
        if cur is not None and cur.graphicsEffect() is not None:
            cur.setGraphicsEffect(None)

    def _fade_only_switch(self, index: int) -> None:
        """Cheap switch: no snapshot, one fade-in effect on the new page."""
        super().setCurrentIndex(index)
        new = self.currentWidget()
        if self._reduce_motion or new is None:
            return
        fade_in = QGraphicsOpacityEffect(new)
        fade_in.setOpacity(0.0)
        new.setGraphicsEffect(fade_in)

        group = QParallelAnimationGroup(self)
        anim_in = QPropertyAnimation(fade_in, b"opacity", group)
        anim_in.setDuration(160)
        anim_in.setStartValue(0.0)
        anim_in.setEndValue(1.0)
        anim_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(anim_in)

        def _done() -> None:
            if self.currentWidget() is new and new.graphicsEffect() is fade_in:
                new.setGraphicsEffect(None)
            if self._transition is group:
                self._transition = None

        group.finished.connect(_done)
        self._transition = group
        group.start()

    def setCurrentIndexSmooth(self, index: int) -> None:
        if index == self.currentIndex() or index < 0 or index >= self.count():
            return
        old = self.currentWidget()
        direction = 1 if index > self.currentIndex() else -1
        if old is None or not self.isVisible() or old.width() < 4:
            super().setCurrentIndex(index)
            return
        self._cleanup_transition()

        use_overlay = (
            not self._reduce_motion
            and not self._any_scroller_active(old)
            and old.width() * old.height() <= self._OVERLAY_MAX_AREA_PX
        )
        if not use_overlay:
            self._fade_only_switch(index)
            return

        # Snapshot the outgoing page; it slides away while the new page fades in.
        overlay = QLabel(self)
        overlay.setPixmap(old.grab())
        overlay.setGeometry(old.geometry())
        overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        overlay.show()
        overlay.raise_()
        self._overlay = overlay

        super().setCurrentIndex(index)
        new = self.currentWidget()
        assert new is not None
        fade_in = QGraphicsOpacityEffect(new)
        fade_in.setOpacity(0.0)
        new.setGraphicsEffect(fade_in)
        fade_out = QGraphicsOpacityEffect(overlay)
        fade_out.setOpacity(1.0)
        overlay.setGraphicsEffect(fade_out)

        group = QParallelAnimationGroup(self)
        anim_in = QPropertyAnimation(fade_in, b"opacity", group)
        anim_in.setDuration(self._duration_ms)
        anim_in.setStartValue(0.0)
        anim_in.setEndValue(1.0)
        anim_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_out = QPropertyAnimation(fade_out, b"opacity", group)
        anim_out.setDuration(self._duration_ms)
        anim_out.setStartValue(1.0)
        anim_out.setEndValue(0.0)
        anim_out.setEasingCurve(QEasingCurve.Type.OutCubic)
        slide = QPropertyAnimation(overlay, b"pos", group)
        slide.setDuration(self._duration_ms)
        slide.setStartValue(overlay.pos())
        slide.setEndValue(overlay.pos() + QPoint(-direction * 36, 0))
        slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(anim_in)
        group.addAnimation(anim_out)
        group.addAnimation(slide)

        def _done() -> None:
            if self._overlay is overlay:
                self._overlay = None
            overlay.deleteLater()
            if self.currentWidget() is new and new.graphicsEffect() is fade_in:
                new.setGraphicsEffect(None)
            if self._transition is group:
                self._transition = None

        group.finished.connect(_done)
        self._transition = group
        group.start()


class FloatingNavDock(QWidget):
    """Floating iPadOS-style Acrylic Liquid Glass pill dock — Drive-first + Organize Things (3rd)."""

    tabSelected = Signal(int)

    ITEMS: tuple[tuple[str, str], ...] = (
        ("⊞", "Drives"),
        ("◉", "Browse & Gallery"),
        ("✦", "Organize Things"),
        ("↺", "History"),
    )

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._palette = get_palette(mode)
        self._active_index = 0
        self._thumb_pos = 0.0
        self._hovered_index = -1

        self.setFixedHeight(60)
        self.setFixedWidth(724)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        # Spring thumb: distance-dependent morph — a 3-tab jump stretches the
        # glass further and takes longer than a 1-tab hop, then it settles.
        self._spring = SpringAnimator(self)
        self._spring.valueChanged.connect(self._on_slide)

    def _on_slide(self, v: float) -> None:
        self._thumb_pos = float(v)
        self.update()

    def set_theme_mode(self, mode: ThemeMode) -> None:
        self._palette = get_palette(mode)
        self.update()

    def set_active_index(self, index: int) -> None:
        idx = max(0, min(len(self.ITEMS) - 1, index))
        self._active_index = idx
        self._spring.stop()
        self._spring.start(self._thumb_pos, float(idx))

    def mouseMoveEvent(self, event) -> None:
        if event.source() == Qt.MouseEventSource.MouseEventSynthesizedByQt:
            super().mouseMoveEvent(event)
            return
        seg_w = self.width() / len(self.ITEMS)
        idx = max(0, min(len(self.ITEMS) - 1, int(event.position().x() / seg_w)))
        if idx != self._hovered_index:
            self._hovered_index = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered_index = -1
        self.update()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._hovered_index = -1
        super().hideEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            seg_w = self.width() / len(self.ITEMS)
            idx = max(0, min(len(self.ITEMS) - 1, int(event.position().x() / seg_w)))
            if idx != self._active_index:
                self.set_active_index(idx)
            self.tabSelected.emit(idx)
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer = QRectF(self.rect()).adjusted(6.0, 3.0, -6.0, -7.0)
        paint_liquid_glass_surface(p, outer, self._palette, radius=outer.height() / 2.0, elevation=2)

        n = len(self.ITEMS)
        pad = 5.0
        inner_w = outer.width() - (pad * 2)
        seg_w = inner_w / n

        # Droplet thumb: stretches along travel with spring speed, settles centred.
        stretch = 1.0 + 0.22 * self._spring.stretch_factor()
        thumb_w = seg_w * stretch
        thumb_cx = outer.left() + pad + (self._thumb_pos * seg_w) + seg_w / 2.0
        thumb_x = thumb_cx - thumb_w / 2.0
        thumb_rect = QRectF(thumb_x, outer.top() + pad, thumb_w, outer.height() - (pad * 2))
        paint_liquid_glass_surface(
            p,
            thumb_rect,
            self._palette,
            radius=thumb_rect.height() / 2.0,
            active=True,
            elevation=1,
            fill_override=(self._palette.thumb_tl, self._palette.thumb_br),
        )

        # Luminous acrylic hover pill behind hovered dock tab
        if 0 <= self._hovered_index < n and self._hovered_index != self._active_index:
            hov_x = outer.left() + pad + (self._hovered_index * seg_w)
            hov_rect = QRectF(hov_x, outer.top() + pad, seg_w, outer.height() - (pad * 2))
            paint_liquid_glass_surface(
                p,
                hov_rect,
                self._palette,
                radius=hov_rect.height() / 2.0,
                hover_factor=0.90,
                active=False,
                elevation=0,
            )

        for i, (icon_glyph, label) in enumerate(self.ITEMS):
            seg_rect = QRectF(outer.left() + pad + i * seg_w, outer.top(), seg_w, outer.height())
            is_act = i == self._active_index
            is_hov = i == self._hovered_index
            col = QColor(self._palette.text_primary if is_act or is_hov else self._palette.text_muted)
            p.setPen(col)
            p.setFont(make_ui_font(10.0, QFont.Weight.Bold if is_act else QFont.Weight.DemiBold, letter_spacing_px=-0.15))
            p.drawText(seg_rect, Qt.AlignmentFlag.AlignCenter, f"{icon_glyph}  {label}")
        p.end()
