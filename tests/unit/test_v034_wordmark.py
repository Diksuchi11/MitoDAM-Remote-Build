"""v0.3.4: font-4 recreation (Outfit identity + Inter body, SVG wordmark)."""
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGO = ROOT / "assets" / "logo"
FONTS = ROOT / "assets" / "fonts"


def test_wordmark_svg_valid_vector_paths():
    for name in ("mitodam-wordmark.svg", "mitodam-lockup-under.svg",
                 "mitodam-lockup-beside.svg"):
        tree = ET.parse(LOGO / name)
        paths = [e for e in tree.iter() if e.tag.endswith("path")]
        assert len(paths) >= 7, name  # at least the 7 MitoDAM letters


def test_wordmark_png_renders_exist():
    for name in ("mitodam-wordmark-512.png", "mitodam-wordmark-1024.png",
                 "mitodam-wordmark-navy.png", "mitodam-lockup-under.png",
                 "mitodam-lockup-beside.png", "font4-recreation-specimen.png"):
        assert (LOGO / name).stat().st_size > 1000, name


def test_fonts_bundled_no_competing_identity():
    names = {p.name for p in FONTS.iterdir()}
    assert {"Outfit-Variable.ttf", "Outfit-OFL.txt",
            "Inter-Variable.ttf", "Inter-OFL.txt"} <= names
    assert not any("Syne" in n or "Jakarta" in n for n in names)


def test_display_font_is_outfit():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from mitodam.ui.theme.tokens import display_font_family, register_app_fonts
    register_app_fonts(app)
    assert display_font_family() == "Outfit"


def test_intro_timing_and_r_path():
    from mitodam.ui import splash_screen as sp
    total = (sp._PROGRESS_MS + sp._ZOOM_MS + sp._NAME_REVEAL_MS
             + sp._NAME_HOLD_MS + sp._NAME_FADE_MS)
    assert 4800 <= total <= 6000  # ~5.3 s total (4-6 s, user-requested)
    assert sp._R_PATH[-1] == (sp._O_REL_X, sp._O_REL_Y)  # ends at O = 100%
    assert len(sp._R_PATH) >= 12


def test_sound_options_exist():
    import wave
    opts = ROOT / "assets/sounds/options"
    for name in ("option-a-scifi-synth-rise.wav", "option-b-hologram-crystals.wav",
                 "option-c-space-pad-pulse.wav"):
        with wave.open(str(opts / name)) as w:
            assert w.getnchannels() == 2 and w.getframerate() == 44100
            assert 4.0 <= w.getnframes() / w.getframerate() <= 5.5
