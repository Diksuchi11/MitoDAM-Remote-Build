"""Liquid Glass rework tests (BUILD_2026-12-11-glass.md) — sandbox only.

Covers:
  G1  Honest build label: native / emulated / dev-build cases, and the
      0.2.0 version bump.
  G2  Spring physics: a long jump overshoots slightly and settles on target;
      a short jump settles faster; stretch grows with speed.
  G3  Lensing: rim bands bend hardest, interior does not bend.
  G4  SmoothStackedWidget actually switches pages (offscreen) and cleans up
      its transition overlay.
  G5  FloatingNavDock thumb springs toward the selected tab and stretches
      while travelling; SegmentedGlassSwitcher thumb does the same.
  G6  LiquidGlassPanel paints over a canvas backdrop without crashing and
      the lensed-backdrop painter runs on a real pixmap.
  G7  Build wiring: both .ps1 scripts and mitodam.spec stamp _build_info.py.

No real drive, no network, no Windows DWM — offscreen Qt only.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QWidget

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from mitodam import _build_info
from mitodam.config import APP_VERSION
from mitodam.ui.widgets.liquid_glass import (
    AmbientGlassCanvas,
    FloatingNavDock,
    LiquidGlassPanel,
    SegmentedGlassSwitcher,
    SmoothStackedWidget,
    SpringAnimator,
    lens_band_displacement,
    paint_lensed_backdrop,
)
from mitodam.ui.theme.tokens import ThemeMode, get_palette

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _label_with(built: str, host: str) -> str:
    monkey_built = built
    orig_arch = _build_info.BUILD_ARCH
    orig_machine = _build_info.platform.machine
    _build_info.BUILD_ARCH = monkey_built
    _build_info.platform.machine = lambda: host  # type: ignore[method-assign]
    try:
        return _build_info.build_label()
    finally:
        _build_info.BUILD_ARCH = orig_arch
        _build_info.platform.machine = orig_machine  # type: ignore[method-assign]


def test_version_is_0_2_0():
    assert APP_VERSION == "0.3.6"


def test_label_native_arm64():
    assert _label_with("ARM64", "ARM64") == "v0.3.6 · Local-First · Native ARM64"


def test_label_native_x64():
    assert _label_with("AMD64", "AMD64") == "v0.3.6 · Local-First · Native x64"


def test_label_x64_build_on_arm64_host_is_not_native():
    label = _label_with("AMD64", "ARM64")
    assert "Native" not in label
    assert label == "v0.3.6 · x64 build · Running on ARM64 via emulation"


def test_label_dev_build_is_honest():
    label = _label_with("unknown", "ARM64")
    assert "Dev build" in label and "Native" not in label


def test_spring_settles_on_target_with_overshoot(qapp):
    spring = SpringAnimator()
    seen: list[float] = []
    spring.valueChanged.connect(seen.append)
    spring.start(0.0, 3.0)
    for _ in range(600):  # ~10 s of simulated time
        spring.step(0.016)
        if not spring.is_running:
            break
    assert not spring.is_running
    assert spring.value == pytest.approx(3.0, abs=1e-6)
    assert max(seen) > 3.0  # underdamped: slight overshoot, like Apple's settle
    assert len(seen) > 5


def test_spring_long_jump_takes_longer_than_short_jump(qapp):
    def _settle_time(distance: float) -> int:
        spring = SpringAnimator()
        spring.start(0.0, distance)
        steps = 0
        while spring.is_running and steps < 2000:
            spring.step(0.016)
            steps += 1
        return steps

    assert _settle_time(3.0) > _settle_time(1.0)


def test_spring_stretch_grows_with_speed(qapp):
    spring = SpringAnimator()
    spring.start(0.0, 3.0)
    peak_stretch = 0.0
    for _ in range(200):
        spring.step(0.016)
        peak_stretch = max(peak_stretch, spring.stretch_factor())
        if not spring.is_running:
            break
    assert peak_stretch > 0.5  # fast travel stretches the droplet
    assert spring.stretch_factor() == pytest.approx(0.0, abs=1e-6)  # settled = no stretch


def test_lens_band_displacement_falls_off_to_centre():
    bands = 4
    vals = [lens_band_displacement(i, bands) for i in range(bands)]
    assert vals[0] == pytest.approx(9.0)  # rim bends hardest
    assert vals[-1] == pytest.approx(0.0)  # flat interior does not bend
    assert all(vals[i] > vals[i + 1] for i in range(bands - 1))
    assert lens_band_displacement(0, 0) == 0.0


def test_smooth_stack_switches_and_cleans_up(qapp):
    stack = SmoothStackedWidget(duration_ms=60)
    stack.addWidget(QLabel("page 0"))
    stack.addWidget(QLabel("page 1"))
    stack.resize(400, 300)
    stack.show()
    QTest.qWait(50)
    stack.setCurrentIndexSmooth(1)
    assert stack.currentIndex() == 1  # switch itself is immediate; transition animates
    QTest.qWait(300)
    assert stack._overlay is None  # overlay cleaned up after the fade
    assert stack.currentWidget().graphicsEffect() is None


def test_smooth_stack_ignores_same_index(qapp):
    stack = SmoothStackedWidget(duration_ms=60)
    stack.addWidget(QLabel("page 0"))
    stack.addWidget(QLabel("page 1"))
    stack.setCurrentIndexSmooth(0)
    assert stack.currentIndex() == 0
    assert stack._overlay is None


def test_nav_dock_thumb_springs_and_stretches(qapp):
    dock = FloatingNavDock(mode=ThemeMode.LIQUID)
    dock.set_active_index(3)
    assert dock._spring.is_running
    peak = 0.0
    for _ in range(300):
        dock._spring.step(0.016)
        peak = max(peak, dock._spring.stretch_factor())
        if not dock._spring.is_running:
            break
    assert dock._thumb_pos == pytest.approx(3.0, abs=1e-6)
    assert peak > 0.3  # a 3-tab jump stretches the droplet


def test_segmented_switcher_thumb_springs(qapp):
    sw = SegmentedGlassSwitcher(initial_mode=ThemeMode.LIQUID)
    sw.set_mode(ThemeMode.DARK)
    assert sw._spring.is_running
    for _ in range(300):
        sw._spring.step(0.016)
        if not sw._spring.is_running:
            break
    assert sw._thumb_pos == pytest.approx(2.0, abs=1e-6)


def test_lensed_backdrop_paints_without_crashing(qapp):
    pix = QPixmap(200, 120)
    pix.fill(Qt.GlobalColor.blue)
    out = QPixmap(200, 120)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    paint_lensed_backdrop(painter, QRectF(0, 0, 200, 120), pix, radius=24.0)
    painter.end()
    assert not out.isNull()
    # The rim bands re-draw sharp backdrop: corners stay blue-ish, not blank.
    assert out.toImage().pixelColor(100, 60).blue() > 100


def test_panel_paints_over_canvas_backdrop(qapp):
    canvas = AmbientGlassCanvas(mode=ThemeMode.LIQUID)
    canvas.resize(600, 400)
    panel = LiquidGlassPanel(mode=ThemeMode.LIQUID, radius=24.0, elevation=1,
                             hoverable=True, parent=canvas)
    panel.setGeometry(50, 50, 300, 160)
    canvas.show()
    QTest.qWait(50)
    grabbed = panel.grab()
    assert not grabbed.isNull()
    assert grabbed.width() == 300 and grabbed.height() == 160
    # Backdrop was actually sampled (cache populated) rather than skipped.
    assert panel._backdrop_cache is not None


def test_build_scripts_stamp_build_info():
    for name in ("build_arm64.ps1", "build_x64.ps1"):
        text = (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "generate_build_info.py" in text, name
    spec = (REPO_ROOT / "scripts" / "mitodam.spec").read_text(encoding="utf-8")
    assert "_build_info" in spec
    assert "BUILD_ARCH" in spec
