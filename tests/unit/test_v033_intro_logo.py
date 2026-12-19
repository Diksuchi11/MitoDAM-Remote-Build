"""v0.3.3: final logo + startup intro (loop progress -> zoom through O)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pump(ms=50):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_logo_assets_exist():
    from PIL import Image
    splash = ROOT / "assets/logo/mitodam-logo-splash.png"
    header = ROOT / "assets/logo/mitodam-logo-header.png"
    icon_png = ROOT / "assets/icons/mitodam_logo.png"
    ico = ROOT / "assets/icons/mitodam.ico"
    for p in (splash, header, icon_png, ico, ROOT / "installer/mitodam.ico"):
        assert p.is_file() and p.stat().st_size > 1000, p
    assert Image.open(splash).size == (1024, 640)
    assert Image.open(header).size == (512, 320)
    assert Image.open(icon_png).size == (512, 512)
    with Image.open(ico) as im:
        sizes = im.info.get("sizes") or {(im.width, im.height)}
    assert (256, 256) in sizes and (16, 16) in sizes
    # original concept untouched & present
    assert (ROOT / "assets/logo/mitodam-logo-final-concept.webp").is_file()


def test_subtext_and_version():
    from mitodam.config import APP_VERSION
    assert APP_VERSION == "0.3.6"
    main_window = (ROOT / "src/mitodam/ui/main_window.py").read_text()
    splash = (ROOT / "src/mitodam/ui/splash_screen.py").read_text()
    assert "Repair • Restore • Organize" in main_window
    assert "Repair • Restore • Organize" in splash
    assert "drawArc" not in splash  # no reflection arc reintroduced


def test_progress_monotonic_clamped(app):
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    s = LiquidGlassSplashScreen()
    s.start_intro()
    s.set_progress(0.5, "half")
    _pump(1800)  # R-flow pace: 0->50% is half of the 3.2 s sweep
    assert s.progress == pytest.approx(0.5, abs=0.02)
    s.set_progress(0.2)  # backwards ignored
    _pump(100)
    assert s.progress >= 0.48
    s.set_progress(5.0)  # clamped, but not ready -> no finish yet
    _pump(1800)
    assert s.progress == pytest.approx(1.0, abs=0.01)
    s.close()


def test_zoom_completion_emits_finished_once(app):
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    s = LiquidGlassSplashScreen()
    s._started_at = None  # bypass min-intro wait in test
    done = []
    s.finished.connect(lambda: done.append(1))
    s.start_intro()
    s._started_at = None
    s.mark_ready()
    # progress flow 2.4s + zoom 650ms + name 350+450ms + fade 300ms (~4.15s)
    for _ in range(80):
        _pump(100)
        if done:
            break
    assert done == [1]
    s.skip()  # idempotent
    assert done == [1]


def test_skip_before_ready_finishes_on_ready(app):
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    s = LiquidGlassSplashScreen()
    done = []
    s.finished.connect(lambda: done.append(1))
    s.start_intro()
    s.skip()
    _pump(100)
    assert not done  # waits for real readiness, never hangs after it
    s.mark_ready()
    _pump(100)
    assert done == [1]


def test_skip_during_zoom_finishes_immediately(app):
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    s = LiquidGlassSplashScreen()
    done = []
    s.finished.connect(lambda: done.append(1))
    s.start_intro()
    s._started_at = None
    s.mark_ready()
    _pump(3600)  # R flow done, into zoom
    s.skip()
    _pump(50)
    assert done == [1]


def test_themes_render(app):
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    from mitodam.ui.theme.tokens import ThemeMode
    for mode in (ThemeMode.LIQUID, ThemeMode.LIGHT, ThemeMode.DARK):
        s = LiquidGlassSplashScreen(mode=mode)
        s.resize(900, 620)
        s._progress = 0.62
        pix = s.grab()
        assert not pix.isNull() and pix.width() == 900
        s.close()


def test_brand_palette_matches_logo():
    from mitodam.ui.theme.tokens import (
        BRAND_CYAN, BRAND_VIOLET, get_palette, ThemeMode)
    assert BRAND_CYAN == "#5FD4DC" and BRAND_VIOLET == "#A598DE"
    assert get_palette(ThemeMode.LIQUID).accent == BRAND_CYAN
    assert get_palette(ThemeMode.DARK).text_primary == "#FFFFFF" and get_palette(ThemeMode.DARK).canvas_top == (0, 0, 0, 255)
    assert get_palette(ThemeMode.LIGHT).accent == "#2E7E96"  # darker logo cyan, contrast


def test_bundled_fonts_register(app):
    from mitodam.ui.theme.tokens import (
        display_font_family, primary_font_family, register_app_fonts, build_qss)
    register_app_fonts(app)
    assert primary_font_family() == "Inter"
    assert display_font_family() == "Outfit"
    qss = build_qss()
    assert '"Outfit"' in qss and '"Inter"' in qss
    for name in ("Outfit-Variable.ttf", "Inter-Variable.ttf",
                 "Outfit-OFL.txt", "Inter-OFL.txt"):
        assert (ROOT / "assets/fonts" / name).is_file()


def test_startup_sound_asset():
    import wave
    wav = ROOT / "assets/sounds/mitodam-startup.wav"
    assert wav.is_file() and wav.stat().st_size > 10000
    with wave.open(str(wav)) as w:
        assert w.getnchannels() == 2 and w.getframerate() == 44100
        assert 4.0 <= w.getnframes() / w.getframerate() <= 5.5


def test_name_reveal_phase_before_finish(app, monkeypatch):
    monkeypatch.setenv("MITODAM_MUTE", "1")
    from mitodam.ui.splash_screen import LiquidGlassSplashScreen
    s = LiquidGlassSplashScreen()
    phases = []
    done = []
    s.finished.connect(lambda: done.append(s._phase))
    s.start_intro(); s._started_at = None
    s.mark_ready()
    for _ in range(80):
        _pump(100)
        if s._phase not in phases:
            phases.append(s._phase)
        if done:
            break
    assert phases[:3] == ["progress", "zoom", "name"] or "name" in phases
    assert done == ["fade"]
