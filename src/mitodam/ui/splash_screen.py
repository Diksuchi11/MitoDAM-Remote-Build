"""MitoDAM startup intro: logo-loop loading + zoom through the central O.

User concept (15 Dec 2026): when the software opens, the loading progress
travels in the loop of the logo; once it touches 100%, the camera zooms
into the central O and the main interface opens through it.

Implementation notes:
- Progress is staged from real startup work (fonts/icon, DB open, drive
  discovery, UI build) — see ``mitodam.main``. The glowing trace follows a
  lemniscate (infinity loop) across the logo, proportional to progress.
- Timing ~4 s total (user, 15 Dec 2026: waiting creates curiosity):
  progress flows along the R ribbons for ~2.4 s and reaching the central
  O is 100%, zoom into O ~650 ms, name reveal ~350 ms + 450 ms hold,
  fade ~300 ms. Click / any key skips; MITODAM_REDUCE_MOTION=1 shortens.
  The intro never blocks startup work.
- No specular/reflection arc (removed in v0.3.2 at user request).
- Works over the main window: ``cover()`` stretches the splash over the
  window geometry so the zoom reveals the interface beneath.
"""

from __future__ import annotations

import math
import os
import time

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QKeyEvent,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from mitodam.asset_paths import resolve_asset
from mitodam.ui.theme.tokens import ThemeMode, get_palette, make_display_font, make_ui_font

SUBTEXT = "Repair • Restore • Organize"
# Central O position inside the derived splash logo (fraction of width/height).
_O_REL_X = 0.435
_O_REL_Y = 0.50
_PROGRESS_MS = 3200   # progress flows along the R ribbons to the O (=100%)
_MIN_INTRO_MS = _PROGRESS_MS
_ZOOM_MS = 750
_NAME_REVEAL_MS = 400
_NAME_HOLD_MS = 600   # MitoDAM wordmark held after zoom through the O
_NAME_FADE_MS = 350   # final fade into the main interface
# Progress path (v0.3.6, user correction): light starts at the central
# O, travels UP the upper outer curve, down the left outer curve, across
# the bottom, up the right outer curve, and returns to the O = 100%.
# Outer ribbon outline only — no straight line, no ellipse crossing.
_R_PATH = (
    (_O_REL_X, _O_REL_Y), (0.435, 0.30), (0.40, 0.14), (0.30, 0.055),
    (0.175, 0.10), (0.095, 0.27), (0.085, 0.52), (0.14, 0.76),
    (0.26, 0.925), (0.43, 0.985), (0.62, 0.96), (0.78, 0.86),
    (0.885, 0.66), (0.895, 0.42), (0.83, 0.20), (0.70, 0.075),
    (0.555, 0.09), (0.47, 0.24), (_O_REL_X, _O_REL_Y),
)


class LiquidGlassSplashScreen(QWidget):
    """Frameless intro overlay: loop-trace progress, then zoom through the O."""

    finished = Signal()

    def __init__(self, mode: ThemeMode = ThemeMode.LIQUID, parent=None) -> None:
        super().__init__(parent)
        self._palette = get_palette(mode)
        self._reduce_motion = os.environ.get("MITODAM_REDUCE_MOTION", "") == "1"
        self._progress = 0.0          # displayed progress 0..1
        self._target = 0.0            # staged target progress 0..1
        self._zoom = 0.0              # zoom phase 0..1
        self._ready = False           # main window built & shown beneath
        self._skipped = False
        self._zooming = False
        self._phase = "progress"  # progress -> zoom -> name -> fade
        self._name = 0.0          # wordmark reveal 0..1
        self._fade = 0.0          # final fade-out 0..1
        self._finished_emitted = False
        self._started_at: float | None = None
        self._status = "Starting MitoDAM…"

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.SplashScreen
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.resize(820, 560)

        self._logo = QPixmap()
        for parts in (("brand", "mitodam-logo-splash.png"),
                      ("brand", "mitodam-logo-header.png"),
                      ("brand", "mitodam_brand_icon_512.png"),
                      ("logo", "mitodam-logo-splash.png"),
                      ("logo", "mitodam-logo-header.png"),
                      ("icons", "mitodam_logo.png")):
            p = resolve_asset(*parts)
            if p.is_file():
                pix = QPixmap(str(p))
                if not pix.isNull():
                    self._logo = pix
                    break
        # Vector wordmark render (Outfit Bold glyphs).
        self._wordmark = QPixmap()
        for wp_parts in (("brand", "mitodam-wordmark-1024.png"),
                         ("brand", "mitodam_brand_wordmark_960.png"),
                         ("logo", "mitodam-wordmark-1024.png")):
            wp = resolve_asset(*wp_parts)
            if wp.is_file():
                pix = QPixmap(str(wp))
                if not pix.isNull():
                    self._wordmark = pix
                    break

        self._progress_anim = QVariantAnimation(self)
        self._progress_anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._progress_anim.valueChanged.connect(self._on_progress_tick)
        self._progress_anim.finished.connect(self._maybe_begin_zoom)

        self._zoom_anim = QVariantAnimation(self)
        self._zoom_anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._zoom_anim.valueChanged.connect(self._on_zoom_tick)
        self._zoom_anim.finished.connect(self._begin_name_reveal)
        self._name_anim = QVariantAnimation(self)
        self._name_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._name_anim.valueChanged.connect(self._on_name_tick)
        self._name_anim.finished.connect(self._schedule_fade)
        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fade_anim.valueChanged.connect(self._on_fade_tick)
        self._fade_anim.finished.connect(self._complete)

    # -- public API -----------------------------------------------------
    def start_intro(self) -> None:
        self._started_at = time.perf_counter()
        self.show()
        self.raise_()
        self.setFocus()
        self._play_startup_sound()

    def set_status_text(self, text: str) -> None:
        self._status = text
        self.update()

    def set_progress(self, value: float, status: str | None = None) -> None:
        """Advance staged progress (monotonic, clamped 0..1)."""
        if status:
            self._status = status
        target = max(self._target, min(1.0, max(0.0, float(value))))
        if target == self._target and self._progress >= target:
            self.update()
            return
        self._target = target
        if self._skipped and self._ready:
            self._progress = 1.0
            self._complete()
            return
        self._progress_anim.stop()
        self._progress_anim.setStartValue(self._progress)
        self._progress_anim.setEndValue(self._target)
        # Flow along the R at a steady pace: full 0->100% sweep is
        # _PROGRESS_MS, so each staged advance takes its proportional share.
        delta = max(0.0, self._target - self._progress)
        self._progress_anim.setDuration(
            120 if self._reduce_motion else max(240, int(_PROGRESS_MS * delta)))
        self._progress_anim.start()

    @property
    def progress(self) -> float:
        return self._progress

    def cover(self, geometry) -> None:
        """Stretch over the main window so zoom reveals the UI beneath."""
        self.setGeometry(geometry)
        self.raise_()

    def mark_ready(self) -> None:
        """Main window is built/shown beneath; run to 100% then zoom."""
        self._ready = True
        if self._skipped:
            self._progress = 1.0
            self._complete()
            return
        self.set_progress(1.0, "Ready")
        self._maybe_begin_zoom()

    def fade_out_and_finish(self) -> None:
        """Back-compat: old API meant 'startup done, dismiss splash'."""
        self.mark_ready()

    def skip(self) -> None:
        if self._finished_emitted:
            return
        self._skipped = True
        self._stop_startup_sound()
        if self._zooming or self._phase in ("name", "fade"):
            self._zoom_anim.stop(); self._name_anim.stop(); self._fade_anim.stop()
            self._complete()
        elif self._ready:
            self._progress_anim.stop()
            self._progress = 1.0
            self._complete()
        # else: honoured the moment mark_ready() arrives

    # -- animation internals --------------------------------------------
    def _on_progress_tick(self, v: float) -> None:
        self._progress = max(self._progress, min(1.0, float(v)))
        self.update()

    def _on_zoom_tick(self, v: float) -> None:
        self._zoom = min(1.0, max(0.0, float(v)))
        self.update()

    def _maybe_begin_zoom(self) -> None:
        if self._zooming or self._finished_emitted or not self._ready:
            return
        if self._progress < 0.999:
            return
        if self._started_at is not None and not self._skipped:
            elapsed_ms = (time.perf_counter() - self._started_at) * 1000
            remaining = int(_MIN_INTRO_MS - elapsed_ms)
            if remaining > 0:
                QTimer.singleShot(remaining, self._maybe_begin_zoom)
                return
        self._zooming = True
        self._phase = "zoom"
        self._zoom_anim.stop()
        self._zoom_anim.setStartValue(0.0)
        self._zoom_anim.setEndValue(1.0)
        self._zoom_anim.setDuration(140 if self._reduce_motion else _ZOOM_MS)
        self._zoom_anim.start()

    def _on_name_tick(self, v: float) -> None:
        self._name = min(1.0, max(0.0, float(v))); self.update()

    def _on_fade_tick(self, v: float) -> None:
        self._fade = min(1.0, max(0.0, float(v))); self.update()

    def _begin_name_reveal(self) -> None:
        """After zoom through the O: reveal the MitoDAM name, hold, then fade."""
        if self._finished_emitted or self._skipped:
            self._complete(); return
        self._phase = "name"
        self._name_anim.stop()
        self._name_anim.setStartValue(0.0); self._name_anim.setEndValue(1.0)
        self._name_anim.setDuration(140 if self._reduce_motion else _NAME_REVEAL_MS)
        self._name_anim.start()

    def _schedule_fade(self) -> None:
        if self._finished_emitted or self._skipped:
            self._complete(); return
        hold = 300 if self._reduce_motion else _NAME_HOLD_MS
        QTimer.singleShot(hold, self._begin_fade)

    def _begin_fade(self) -> None:
        if self._finished_emitted or self._skipped:
            self._complete(); return
        self._phase = "fade"
        self._fade_anim.stop()
        self._fade_anim.setStartValue(0.0); self._fade_anim.setEndValue(1.0)
        self._fade_anim.setDuration(140 if self._reduce_motion else _NAME_FADE_MS)
        self._fade_anim.start()

    # -- startup sound identity (never blocks, graceful fallback) -------
    def _sound_enabled(self) -> bool:
        if os.environ.get("MITODAM_MUTE", "") == "1":
            return False
        try:
            import json
            from mitodam.config import default_app_data_dir
            f = default_app_data_dir() / "settings.json"
            if f.is_file():
                return json.loads(f.read_text(encoding="utf-8")).get("startup_sound", True) is not False
        except Exception:
            pass
        return True

    def _play_startup_sound(self) -> None:
        if not self._sound_enabled():
            return
        wav = resolve_asset("sounds", "mitodam-startup.wav")
        if not wav.is_file():
            return
        try:
            import sys
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
        except Exception:
            pass
        try:  # QtMultimedia if present (not bundled in x64 spec; optional)
            from PySide6.QtCore import QUrl
            from PySide6.QtMultimedia import QSoundEffect
            self._sfx = QSoundEffect(self)
            self._sfx.setSource(QUrl.fromLocalFile(str(wav)))
            self._sfx.play()
        except Exception:
            pass

    def _stop_startup_sound(self) -> None:
        try:
            import sys
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        sfx = getattr(self, "_sfx", None)
        if sfx is not None:
            try: sfx.stop()
            except Exception: pass

    def _complete(self) -> None:
        if self._finished_emitted:
            return
        self._finished_emitted = True
        self._progress_anim.stop()
        self._zoom_anim.stop()
        self._name_anim.stop()
        self._fade_anim.stop()
        self.close()
        self.finished.emit()

    # -- input: click / key skips ---------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.skip()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        self.skip()
        event.accept()

    # -- painting ---------------------------------------------------------
    def _logo_rect(self) -> QRectF:
        w = min(560.0, self.width() * 0.64)
        h = w * 0.625  # derived splash asset is 1024x640
        cx = self.width() / 2.0
        cy = self.height() * 0.42
        return QRectF(cx - w / 2.0, cy - h / 2.0, w, h)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        zoom = self._zoom
        dark = self._palette.use_dark_dwm

        # Background fades away as the camera passes through the O.
        bg_alpha = int(255 * (1.0 - zoom))
        if bg_alpha > 0:
            grad = QLinearGradient(0, 0, self.width(), self.height())
            if dark:
                grad.setColorAt(0.0, QColor(13, 20, 42, bg_alpha))
                grad.setColorAt(1.0, QColor(8, 11, 26, bg_alpha))
            else:
                grad.setColorAt(0.0, QColor(240, 247, 255, bg_alpha))
                grad.setColorAt(1.0, QColor(226, 238, 252, bg_alpha))
            p.fillRect(self.rect(), grad)

        rect = self._logo_rect()
        o_x = rect.left() + rect.width() * _O_REL_X
        o_y = rect.top() + rect.height() * _O_REL_Y

        # Zoom: scale about the O while the O drifts to screen centre.
        scale = 1.0 + (zoom ** 2) * 16.0
        cx = o_x + (self.width() / 2.0 - o_x) * zoom
        cy = o_y + (self.height() / 2.0 - o_y) * zoom
        p.save()
        p.translate(cx, cy)
        p.scale(scale, scale)
        p.translate(-o_x, -o_y)
        p.setOpacity(max(0.0, 1.0 - zoom * 0.92))
        if not self._logo.isNull():
            p.drawPixmap(rect, self._logo, QRectF(self._logo.rect()))
        if zoom < 0.35:
            self._paint_loop_trace(p, rect)
        p.restore()

        # Title block fades early in the zoom.
        text_alpha = max(0.0, 1.0 - zoom * 2.4)
        if text_alpha > 0:
            p.setOpacity(text_alpha)
            title_y = rect.bottom() + 34
            p.setFont(make_display_font(26.0, QFont.Weight.Bold, letter_spacing_px=-0.6))
            p.setPen(QColor(self._palette.text_primary))
            p.drawText(QRectF(0, title_y, self.width(), 40),
                       Qt.AlignmentFlag.AlignCenter, "MitoDAM")
            p.setFont(make_ui_font(11.0, QFont.Weight.Medium, letter_spacing_px=1.2))
            p.setPen(QColor(self._palette.text_secondary))
            p.drawText(QRectF(0, title_y + 42, self.width(), 24),
                       Qt.AlignmentFlag.AlignCenter, SUBTEXT)
            pct = int(round(self._progress * 100))
            p.setFont(make_ui_font(10.0, QFont.Weight.DemiBold))
            p.setPen(QColor(self._palette.text_muted))
            p.drawText(QRectF(0, title_y + 74, self.width(), 22),
                       Qt.AlignmentFlag.AlignCenter, f"{pct}%  ·  {self._status}")
        # Name reveal: Outfit wordmark (font-4 recreation) held on navy, then fade.
        if self._phase in ("name", "fade") and self._name > 0:
            a = self._name * (1.0 - self._fade)
            grad = QLinearGradient(0, 0, self.width(), self.height())
            if dark:
                grad.setColorAt(0.0, QColor(13, 20, 42, int(242 * a)))
                grad.setColorAt(1.0, QColor(8, 11, 26, int(242 * a)))
            else:
                grad.setColorAt(0.0, QColor(240, 247, 255, int(242 * a)))
                grad.setColorAt(1.0, QColor(226, 238, 252, int(242 * a)))
            p.setOpacity(1.0)
            p.fillRect(self.rect(), grad)
            p.setOpacity(a)
            cy = self.height() / 2.0
            if not self._wordmark.isNull():
                ww = min(self.width() * 0.52, 560.0) * (0.94 + 0.06 * self._name)
                wh = ww * self._wordmark.height() / max(1, self._wordmark.width())
                p.drawPixmap(QRectF((self.width() - ww) / 2.0, cy - wh - 6, ww, wh),
                             self._wordmark, QRectF(self._wordmark.rect()))
            else:
                size = 44.0 + 10.0 * self._name
                p.setFont(make_display_font(size, QFont.Weight.Bold, letter_spacing_px=-0.5))
                p.setPen(QColor(self._palette.text_primary))
                p.drawText(QRectF(0, cy - 46, self.width(), 72),
                           Qt.AlignmentFlag.AlignCenter, "MitoDAM")
            p.setFont(make_ui_font(12.0, QFont.Weight.Medium, letter_spacing_px=2.4))
            p.setPen(QColor(self._palette.text_secondary))
            p.drawText(QRectF(0, cy + 34, self.width(), 26),
                       Qt.AlignmentFlag.AlignCenter, SUBTEXT.upper())
        p.end()

    def _r_path_points(self, rect: QRectF):
        """Arc-length points along the outer curve, O -> around -> O."""
        ctrl = [(rect.left() + x * rect.width(), rect.top() + y * rect.height())
                for x, y in _R_PATH]
        # Catmull-Rom spline through the control points.
        pts = []
        ext = [ctrl[0]] + ctrl + [ctrl[-1]]
        for i in range(len(ext) - 3):
            p0, p1, p2, p3 = ext[i:i + 4]
            for j in range(24):
                t = j / 24.0
                x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t
                           + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t * t
                           + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t ** 3)
                y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t
                           + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t * t
                           + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t ** 3)
                pts.append((x, y))
        pts.append(ctrl[-1])
        return pts

    def _paint_loop_trace(self, p: QPainter, rect: QRectF) -> None:
        """Light around the OUTER curve from O back to O (=100%)."""
        if self._progress <= 0.0:
            return
        pts = self._r_path_points(rect)
        # Arc-length cut so percentage maps evenly onto the path.
        lengths = [0.0]
        for i in range(1, len(pts)):
            lengths.append(lengths[-1] + math.hypot(
                pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
        total_len = lengths[-1] or 1.0
        cut = self._progress * total_len
        shown = [pts[0]]
        for i in range(1, len(pts)):
            if lengths[i] <= cut:
                shown.append(pts[i])
            else:
                frac = (cut - lengths[i - 1]) / max(1e-9, lengths[i] - lengths[i - 1])
                shown.append((pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * frac,
                              pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * frac))
                break
        if len(shown) < 2:
            shown.append(shown[0])
        for width, alpha in ((15.0, 52), (6.0, 240)):
            for i in range(len(shown) - 1):
                frac = i / max(1, len(shown) - 2)
                col = QColor(int(95 + (185 - 95) * frac),
                             int(212 + (165 - 212) * frac),
                             int(220 + (235 - 220) * frac), alpha)
                p.setPen(QPen(col, width, Qt.PenStyle.SolidLine,
                              Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.drawLine(int(shown[i][0]), int(shown[i][1]),
                           int(shown[i + 1][0]), int(shown[i + 1][1]))
        hx, hy = shown[-1]
        glow = QRadialGradient(hx, hy, 30.0)
        glow.setColorAt(0.0, QColor(235, 252, 255, 255))
        glow.setColorAt(0.35, QColor(125, 211, 252, 165))
        glow.setColorAt(1.0, QColor(125, 211, 252, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QRectF(hx - 30, hy - 30, 60, 60))
        # O ring brightens as progress arrives (100% = at the O).
        if self._progress > 0.85:
            ox = rect.left() + _O_REL_X * rect.width()
            oy = rect.top() + _O_REL_Y * rect.height()
            r = rect.width() * 0.085
            a = int(220 * (self._progress - 0.85) / 0.15)
            p.setPen(QPen(QColor(165, 230, 255, a), 3.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(ox - r, oy - r, 2 * r, 2 * r))
