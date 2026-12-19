"""Apple iOS 26 / iPadOS Liquid Glass design tokens, 3-mode optical palettes & Inter typography."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from PySide6.QtGui import QFont, QFontDatabase, QIcon


class ThemeMode(StrEnum):
    LIQUID = "liquid"
    LIGHT = "light"
    DARK = "dark"


# Brand palette sampled from the final logo (15 Dec 2026, user instruction:
# maintain logo colours throughout the UI for uniformity). Gradient runs
# cyan-teal (left R) -> mid blue -> indigo -> violet-lavender (right R).
BRAND_CYAN = "#5FD4DC"       # bright cyan edge of left ribbon
BRAND_TEAL = "#69BCC1"       # sampled left-band median
BRAND_BLUE = "#4C67A3"       # sampled centre-band median
BRAND_INDIGO = "#525099"     # sampled right-centre median
BRAND_VIOLET = "#A598DE"     # sampled right-band median (lavender)
BRAND_NAVY = "#0D142A"       # logo background navy

CATEGORY_COLORS: dict[str, str] = {
    "PHOTO": "#5FD4DC",       # Logo cyan (Camera Photos)
    "SCREENSHOT": "#2DD4BF",  # Crisp Prism Teal (Dedicated Screenshots)
    "HANDWRITING": "#FB923C", # Warm Ink Coral (Handwritten Notes & Whiteboards)
    "VIDEO": "#A598DE",       # Logo violet-lavender
    "DOCUMENT": "#F59E0B",    # Warm Amber
    "AUDIO": "#F472B6",       # Luminous Rose
    "ARCHIVE": "#34D399",     # Emerald Mint
    "BACKUP": "#525099",      # Logo indigo
    "OTHER": "#94A3B8",       # Cool Slate
}

_PRIMARY_FONT_FAMILY = "Inter"
_DISPLAY_FONT_FAMILY = "Outfit"  # identity font (font-4 recreation: wordmark/headings/numbers)


def resolve_asset_path(*parts: str) -> Path:
    """Resolve an asset path cleanly in both source checkout and PyInstaller bundles."""
    from mitodam.asset_paths import resolve_asset

    return resolve_asset(*parts)


def load_brand_icon() -> QIcon:
    """Load the unified multi-size MitoDAM icon (brand assets first, fallback to icons/)."""
    for parts in (
        ("brand", "mitodam_brand.ico"),
        ("brand", "mitodam_brand_icon_512.png"),
        ("icons", "mitodam.ico"),
        ("icons", "mitodam_logo.png"),
    ):
        cand = resolve_asset_path(*parts)
        if cand.is_file():
            return QIcon(str(cand))
    return QIcon()


def register_app_fonts(app=None) -> str:
    """Register bundled Outfit + Inter (both SIL OFL 1.1, assets/fonts).

    Outfit Bold = identity (font-4 recreation: wordmark, splash, headings,
    Gallery titles, big numbers); Inter = UI body (file lists, labels,
    buttons). Same fonts on every platform; graceful fallback.
    """
    global _PRIMARY_FONT_FAMILY, _DISPLAY_FONT_FAMILY
    fonts_dir = resolve_asset_path("fonts")
    loaded_families: list[str] = []
    if fonts_dir.is_dir():
        for ttf in sorted(fonts_dir.glob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(ttf))
            if fid >= 0:
                loaded_families.extend(QFontDatabase.applicationFontFamilies(fid))

    if "Inter" in loaded_families:
        _PRIMARY_FONT_FAMILY = "Inter"
    elif loaded_families:
        _PRIMARY_FONT_FAMILY = loaded_families[0]
    else:
        _PRIMARY_FONT_FAMILY = "Segoe UI Variable"
    _DISPLAY_FONT_FAMILY = "Outfit" if "Outfit" in loaded_families else _PRIMARY_FONT_FAMILY

    if app is not None:
        base_font = make_ui_font(10.0, QFont.Weight.Normal)
        app.setFont(base_font)
    return _PRIMARY_FONT_FAMILY


def primary_font_family() -> str:
    return _PRIMARY_FONT_FAMILY


def display_font_family() -> str:
    return _DISPLAY_FONT_FAMILY


def make_display_font(point_size: float = 16.0, weight: QFont.Weight = QFont.Weight.Bold,
                      *, letter_spacing_px: float = 0.0) -> QFont:
    """Outfit identity font (font-4 recreation) for wordmark/headings/big numbers."""
    font = QFont(_DISPLAY_FONT_FAMILY)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality)
    if letter_spacing_px != 0.0:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing_px)
    return font


def make_ui_font(
    point_size: float = 10.0,
    weight: QFont.Weight = QFont.Weight.Normal,
    *,
    letter_spacing_px: float = 0.0,
    tabular: bool = False,
) -> QFont:
    """Construct an Apple HIG-tuned Inter QFont with crisp antialiasing & optional tabular digits."""
    font = QFont(_PRIMARY_FONT_FAMILY)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality
    )
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    if letter_spacing_px != 0.0:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing_px)
    if tabular and hasattr(font, "setFeature") and hasattr(QFont, "Tag"):
        try:
            font.setFeature(QFont.Tag(b"tnum"), 1)
            font.setFeature(QFont.Tag(b"lnum"), 1)
        except Exception:
            pass
    return font


def format_bytes(num_bytes: int | float, *, include_exact: bool = False) -> str:
    """Consistent Windows-aligned storage formatting using KB, MB, GB, TB labels only.

    Uses exact 1024-based binary math internally (matching Windows Drive Properties)
    while displaying clean GB / TB units consistently across the entire UI.
    """
    raw_int = int(max(0, round(num_bytes)))
    val = float(raw_int)
    formatted = "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if val < 1024.0 or unit == "PB":
            formatted = f"{val:.2f} {unit}" if unit not in ("B", "KB") else f"{val:.0f} {unit}"
            break
        val /= 1024.0
    if include_exact:
        return f"{formatted} ({raw_int:,} bytes)"
    return formatted


@dataclass(frozen=True, slots=True)
class GlassPalette:
    """Optical painting parameters for custom QPainter LiquidGlassPanel & LiquidGlassPill."""

    mode: ThemeMode
    use_dark_dwm: bool

    canvas_top: tuple[int, int, int, int]
    canvas_bottom: tuple[int, int, int, int]
    orb_a: tuple[int, int, int, int]
    orb_b: tuple[int, int, int, int]
    orb_c: tuple[int, int, int, int]

    panel_fill_tl: tuple[int, int, int, int]
    panel_fill_br: tuple[int, int, int, int]
    panel_hover_tl: tuple[int, int, int, int]
    panel_hover_br: tuple[int, int, int, int]

    rim_tl: tuple[int, int, int, int]
    rim_mid: tuple[int, int, int, int]
    rim_br: tuple[int, int, int, int]
    rim_active_tl: tuple[int, int, int, int]
    rim_active_br: tuple[int, int, int, int]

    sheen_top: tuple[int, int, int, int]
    shadow_color: tuple[int, int, int, int]

    thumb_tl: tuple[int, int, int, int]
    thumb_br: tuple[int, int, int, int]

    primary_tl: tuple[int, int, int, int]
    primary_br: tuple[int, int, int, int]
    danger_tl: tuple[int, int, int, int]
    danger_br: tuple[int, int, int, int]

    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    success: str
    danger: str
    track_rgba: tuple[int, int, int, int]
    input_bg: str
    selection_bg: str
    scrollbar_handle: str


LIQUID_PALETTE = GlassPalette(
    mode=ThemeMode.LIQUID,
    use_dark_dwm=True,
    canvas_top=(14, 22, 42, 168),
    canvas_bottom=(10, 15, 30, 192),
    orb_a=(95, 212, 220, 46),
    orb_b=(165, 152, 222, 40),
    orb_c=(82, 80, 153, 30),
    panel_fill_tl=(255, 255, 255, 42),
    panel_fill_br=(210, 232, 255, 22),
    panel_hover_tl=(255, 255, 255, 86),
    panel_hover_br=(198, 236, 255, 48),
    rim_tl=(255, 255, 255, 195),
    rim_mid=(195, 228, 255, 72),
    rim_br=(165, 218, 255, 125),
    rim_active_tl=(95, 212, 220, 252),
    rim_active_br=(165, 152, 222, 224),
    sheen_top=(255, 255, 255, 52),
    shadow_color=(4, 9, 22, 92),
    thumb_tl=(255, 255, 255, 66),
    thumb_br=(186, 230, 253, 38),
    primary_tl=(79, 184, 201, 235),
    primary_br=(110, 100, 190, 235),
    danger_tl=(251, 113, 133, 228),
    danger_br=(225, 29, 72, 228),
    text_primary="#F8FAFC",
    text_secondary="#DCE7F5",
    text_muted="#9DB2CC",
    accent="#5FD4DC",
    success="#34D399",
    danger="#FB7185",
    track_rgba=(255, 255, 255, 30),
    input_bg="rgba(255, 255, 255, 20)",
    selection_bg="rgba(95, 212, 220, 58)",
    scrollbar_handle="rgba(255, 255, 255, 58)",
)

LIGHT_PALETTE = GlassPalette(
    mode=ThemeMode.LIGHT,
    use_dark_dwm=False,
    canvas_top=(238, 244, 252, 188),
    canvas_bottom=(226, 235, 248, 204),
    orb_a=(95, 212, 220, 36),
    orb_b=(165, 152, 222, 34),
    orb_c=(255, 255, 255, 95),
    panel_fill_tl=(255, 255, 255, 188),
    panel_fill_br=(244, 249, 255, 138),
    panel_hover_tl=(255, 255, 255, 244),
    panel_hover_br=(232, 245, 255, 206),
    rim_tl=(255, 255, 255, 250),
    rim_mid=(255, 255, 255, 138),
    rim_br=(148, 178, 214, 112),
    rim_active_tl=(46, 126, 150, 240),
    rim_active_br=(91, 84, 166, 210),
    sheen_top=(255, 255, 255, 145),
    shadow_color=(30, 52, 84, 32),
    thumb_tl=(255, 255, 255, 235),
    thumb_br=(238, 246, 255, 205),
    primary_tl=(46, 126, 150, 240),
    primary_br=(91, 84, 166, 240),
    danger_tl=(244, 63, 94, 235),
    danger_br=(225, 29, 72, 235),
    text_primary="#0F172A",
    text_secondary="#334155",
    text_muted="#64748B",
    accent="#2E7E96",
    success="#059669",
    danger="#E11D48",
    track_rgba=(15, 23, 42, 24),
    input_bg="rgba(255, 255, 255, 175)",
    selection_bg="rgba(95, 212, 220, 46)",
    scrollbar_handle="rgba(15, 23, 42, 52)",
)

DARK_PALETTE = GlassPalette(
    mode=ThemeMode.DARK,
    use_dark_dwm=True,
    canvas_top=(0, 0, 0, 255),
    canvas_bottom=(0, 0, 0, 255),
    orb_a=(255, 255, 255, 8),
    orb_b=(210, 218, 228, 7),
    orb_c=(180, 190, 205, 5),
    panel_fill_tl=(255, 255, 255, 20),
    panel_fill_br=(255, 255, 255, 8),
    panel_hover_tl=(255, 255, 255, 44),
    panel_hover_br=(230, 236, 244, 22),
    rim_tl=(255, 255, 255, 165),
    rim_mid=(255, 255, 255, 38),
    rim_br=(220, 226, 234, 62),
    rim_active_tl=(255, 255, 255, 235),
    rim_active_br=(205, 213, 224, 185),
    sheen_top=(255, 255, 255, 42),
    shadow_color=(0, 0, 0, 180),
    thumb_tl=(255, 255, 255, 46),
    thumb_br=(255, 255, 255, 22),
    primary_tl=(242, 245, 250, 235),
    primary_br=(198, 206, 218, 230),
    danger_tl=(228, 72, 92, 225),
    danger_br=(185, 32, 58, 225),
    text_primary="#FFFFFF",
    text_secondary="#E2E8F0",
    text_muted="#94A3B8",
    accent="#E5E9F0",
    success="#34D399",
    danger="#F87171",
    track_rgba=(255, 255, 255, 24),
    input_bg="rgba(255, 255, 255, 12)",
    selection_bg="rgba(255, 255, 255, 34)",
    scrollbar_handle="rgba(255, 255, 255, 44)",
)


def parse_theme_mode(value: str | ThemeMode | bool) -> ThemeMode:
    if isinstance(value, ThemeMode):
        return value
    if isinstance(value, bool):
        return ThemeMode.DARK if value else ThemeMode.LIGHT
    low = str(value).strip().lower()
    if low == "light":
        return ThemeMode.LIGHT
    if low == "dark":
        return ThemeMode.DARK
    return ThemeMode.LIQUID


def get_palette(mode: ThemeMode | str | bool = ThemeMode.LIQUID) -> GlassPalette:
    m = parse_theme_mode(mode)
    if m == ThemeMode.LIGHT:
        return LIGHT_PALETTE
    if m == ThemeMode.DARK:
        return DARK_PALETTE
    return LIQUID_PALETTE


def build_qss(mode: ThemeMode | str | bool = ThemeMode.LIQUID) -> str:
    """Apple HIG Inter typography & transparent child-control stylesheet."""
    p = get_palette(mode)
    fam = _PRIMARY_FONT_FAMILY
    disp = _DISPLAY_FONT_FAMILY
    border_subtle = "rgba(255, 255, 255, 28)" if p.use_dark_dwm else "rgba(15, 23, 42, 22)"
    return f"""
    QMainWindow {{
        background: transparent;
        color: {p.text_primary};
        font-family: "{fam}", "Inter", "SF Pro Display", "Segoe UI Variable", sans-serif;
        font-size: 13px;
    }}
    QWidget {{
        color: {p.text_primary};
        background: transparent;
        font-family: "{fam}", "Inter", "SF Pro Text", "Segoe UI Variable", sans-serif;
    }}
    QLabel#DisplayTitle {{
        font-family: "{disp}", "Outfit", "{fam}", sans-serif;
        font-size: 27px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: {p.text_primary};
    }}
    QLabel#PageTitle {{
        font-family: "{disp}", "Outfit", "{fam}", sans-serif;
        font-size: 21px;
        font-weight: 700;
        letter-spacing: -0.35px;
        color: {p.text_primary};
    }}
    QLabel#CardTitle {{
        font-family: "{disp}", "Outfit", "{fam}", sans-serif;
        font-size: 15px;
        font-weight: 600;
        letter-spacing: -0.2px;
        color: {p.text_primary};
    }}
    QLabel#SectionTitle {{
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.3px;
        color: {p.text_secondary};
    }}
    QLabel#MutedLabel {{
        font-size: 12px;
        font-weight: 400;
        color: {p.text_muted};
    }}
    QLabel#MetricValue {{
        font-family: "{disp}", "Outfit", "{fam}", sans-serif;
        font-size: 24px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: {p.text_primary};
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    /* Finger-friendly scrollbars (touchscreens): wide enough to grab with
       a fingertip, with a tall/wide handle that is easy to drag. */
    QScrollBar:vertical {{
        width: 16px;
        background: transparent;
        margin: 0px;
    }}
    QScrollBar::handle:vertical {{
        min-height: 48px;
        border-radius: 8px;
        background: {border_subtle};
    }}
    QScrollBar:horizontal {{
        height: 16px;
        background: transparent;
        margin: 0px;
    }}
    QScrollBar::handle:horizontal {{
        min-width: 48px;
        border-radius: 8px;
        background: {border_subtle};
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        height: 0px;
        width: 0px;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        border-radius: 3px;
        background: {border_subtle};
    }}
    QSlider::sub-page:horizontal {{
        background: {p.accent};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        width: 20px;
        height: 20px;
        margin: -7px 0;
        border-radius: 10px;
        background: #FFFFFF;
        border: 2px solid {p.accent};
    }}
    QTableView, QTreeWidget, QListWidget {{
        background: transparent;
        border: none;
        outline: none;
        selection-background-color: {p.selection_bg};
        selection-color: {p.text_primary};
    }}
    QTreeWidget::item, QListWidget::item {{
        padding: 6px 8px;
        border-radius: 10px;
    }}
    QTreeWidget::item:selected, QListWidget::item:selected {{
        background-color: {p.selection_bg};
        color: {p.text_primary};
    }}
    QHeaderView::section {{
        background: transparent;
        color: {p.text_muted};
        border: none;
        border-bottom: 1px solid {border_subtle};
        padding: 8px 10px;
        font-weight: 600;
        font-size: 11px;
    }}
    QLineEdit, QComboBox, QDoubleSpinBox {{
        background-color: {p.input_bg};
        border: 1px solid {border_subtle};
        border-radius: 12px;
        padding: 8px 12px;
        color: {p.text_primary};
    }}
    QComboBox QAbstractItemView {{
        background-color: {"#161E2E" if p.use_dark_dwm else "#F8FAFC"};
        color: {p.text_primary};
        border: 1px solid {border_subtle};
        selection-background-color: {p.selection_bg};
        border-radius: 10px;
    }}
    QCheckBox {{
        spacing: 8px;
        color: {p.text_primary};
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 7px;
        margin: 6px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: {p.scrollbar_handle};
        border-radius: 3px;
        min-height: 30px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 7px;
        margin: 1px 6px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p.scrollbar_handle};
        border-radius: 3px;
        min-width: 30px;
    }}
    """
