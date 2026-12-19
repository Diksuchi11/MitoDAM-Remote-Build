"""Dedicated Screenshot Detection Engine (Filename, Folder, EXIF, Screen Resolution & UI/Text Density)."""

from __future__ import annotations

import re
from pathlib import Path

from mitodam.lazy_imports import LazyModule, module_available

np = LazyModule("numpy")  # deferred: filename-only fast checks stay import-cheap

from mitodam.config import PHOTO_EXTENSIONS
from mitodam.platform.win32_paths import to_long_path

HAS_OPENCV = module_available("cv2")
cv2 = LazyModule("cv2") if HAS_OPENCV else None  # type: ignore[assignment]

HAS_PILLOW = module_available("PIL")
Image = LazyModule("PIL.Image") if HAS_PILLOW else None  # type: ignore[assignment]

_SCREENSHOT_FOLDER_TOKENS = frozenset({
    "screenshots",
    "screenshot",
    "screen shots",
    "screen_shots",
    "screen captures",
    "screen_captures",
    "snips",
    "snipping tool",
    "screengrabs",
    "cleanshot",
    "sharex",
})

_SCREENSHOT_FILENAME_RE = re.compile(
    r"(screenshot|screen[\s_-]?shot|screencap|screengrab|snipping|snip[\s_-]?\d|"
    r"bildschirmfoto|captura[\s_-]de[\s_-]pantalla|cleanshot|sharex|lightshot|greenshot|"
    r"^capture[\s_-]\d{4}|^ss[\s_-]\d{4})",
    re.IGNORECASE,
)

_SCREENSHOT_SOFTWARE_RE = re.compile(
    r"(screenshot|snipping|sharex|greenshot|cleanshot|snagit|skitch|lightshot|gyazo|flameshot)",
    re.IGNORECASE,
)

# Common desktop, laptop, iPad, iPhone, and Android screen dimensions (checked in portrait & landscape)
_KNOWN_SCREEN_RESOLUTIONS: frozenset[tuple[int, int]] = frozenset({
    # Desktop / Laptop / Monitor
    (1280, 720), (1280, 800), (1366, 768), (1440, 900), (1536, 864), (1600, 900),
    (1680, 1050), (1920, 1080), (1920, 1200), (2048, 1152), (2256, 1504),
    (2560, 1440), (2560, 1600), (2880, 1800), (3024, 1964), (3440, 1440),
    (3456, 2234), (3840, 2160), (3840, 2400), (5120, 2880), (6016, 3384),
    (1512, 982), (1728, 1117),
    # iPhone / iPad
    (750, 1334), (828, 1792), (1125, 2436), (1170, 2532), (1179, 2556),
    (1242, 2208), (1242, 2688), (1284, 2778), (1290, 2796), (1206, 2622), (1320, 2868),
    (1640, 2360), (1668, 2388), (2048, 2732), (1536, 2048),
    # Android phones (Pixel / Galaxy / OnePlus)
    (1080, 2160), (1080, 2280), (1080, 2340), (1080, 2400), (1080, 2460),
    (1280, 2856), (1344, 2992), (1440, 2960), (1440, 3088), (1440, 3120), (1440, 3200),
})

_SCREENSHOT_LOSSY_OR_UI_EXTS = frozenset({".png", ".webp", ".bmp", ".jpg", ".jpeg"})


def fast_screenshot_check(
    filename: str,
    parent_rel_dir: str,
    extension: str,
) -> tuple[bool, str | None]:
    """Zero-disk-I/O fast screenshot classification during full-volume scanning."""
    ext = extension.lower()
    if ext not in PHOTO_EXTENSIONS:
        return False, None

    if parent_rel_dir:
        segments = [s.strip().lower() for s in parent_rel_dir.replace("/", "\\").split("\\") if s.strip()]
        if any(seg in _SCREENSHOT_FOLDER_TOKENS for seg in segments):
            return True, "FOLDER_CUE"

    if _SCREENSHOT_FILENAME_RE.search(filename):
        return True, "FILENAME_CUE"

    return False, None


def _is_known_screen_resolution(width: int | None, height: int | None) -> bool:
    if not width or not height:
        return False
    w, h = int(width), int(height)
    if (w, h) in _KNOWN_SCREEN_RESOLUTIONS or (h, w) in _KNOWN_SCREEN_RESOLUTIONS:
        return True
    # Ultra-tall mobile screenshot aspect ratio (e.g. 19.5:9 .. 22:9)
    ratio = max(w, h) / max(1, min(w, h))
    return 1.94 <= ratio <= 2.35 and min(w, h) in range(640, 1600)


def compute_ui_text_density_score(path: str | Path) -> float:
    """Estimate UI/text screenshot likelihood in [0.0, 1.0] via flat-band + axis-aligned UI chrome & text density.

    Screenshots differ sharply from camera photos, flat vector artwork, and handwritten notes:
      - Large fraction of exact zero-gradient flat uniform pixels (app backgrounds/bars)
      - Crisp horizontal/vertical axis-aligned edges (status bars, app headers, rectangular text rows)
      - Distinct from vivid sparse geometric vector illustrations (which lack horizontal UI chrome/text density)
    """
    if not (HAS_OPENCV and cv2 is not None):
        return 0.0
    lp = to_long_path(path)
    try:
        data = np.fromfile(lp, dtype=np.uint8)
        if data.size == 0:
            return 0.0
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return 0.0
        h, w = bgr.shape[:2]
        scale = min(1.0, 512.0 / max(w, h))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        dx = np.abs(np.diff(gray.astype(np.int16), axis=1))
        dy = np.abs(np.diff(gray.astype(np.int16), axis=0))
        flat_x = float((dx <= 1).mean())
        flat_y = float((dy <= 1).mean())
        flat_ratio = 0.5 * (flat_x + flat_y)

        # Sharp text/UI micro-edges (gradient jump >= 28)
        sharp_x = float((dx >= 28).mean())
        sharp_y = float((dy >= 28).mean())
        sharp_ratio = 0.5 * (sharp_x + sharp_y)

        # Horizontal row uniformity (window headers, nav bars, status bars, text margins)
        row_std = gray.std(axis=1)
        uniform_rows = float((row_std < 4.0).mean())

        # Check top/bottom 10% for OS status bar / taskbar / window title bar chrome
        sh = gray.shape[0]
        band_h = max(4, int(sh * 0.10))
        top_band_flat = float((np.abs(np.diff(gray[:band_h, :].astype(np.int16), axis=1)) <= 2).mean())
        bot_band_flat = float((np.abs(np.diff(gray[sh - band_h :, :].astype(np.int16), axis=1)) <= 2).mean())
        has_chrome_band = (top_band_flat >= 0.72) or (bot_band_flat >= 0.72)

        # Vivid sparse vector art guard: vivid saturated fill (> 45%) with minimal text/UI sharp edges
        vivid_ratio = float((hsv[:, :, 1] > 140).mean())
        if vivid_ratio >= 0.45 and sharp_ratio < 0.014:
            return 0.15

        # Axis-aligned edge dominance (UI boxes & text glyphs favor 0°/90° edges over curved diagonal ink)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        strong = mag > 36.0
        axis_bonus = 0.0
        if int(strong.sum()) >= 60:
            ang = np.abs(np.arctan2(gy[strong], gx[strong]))
            axis_mask = (ang <= 0.18) | (ang >= 2.96) | ((ang >= 1.39) & (ang <= 1.75))
            axis_ratio = float(axis_mask.mean())
            if axis_ratio >= 0.55:
                axis_bonus = 0.12
            elif axis_ratio < 0.30 and sharp_ratio < 0.025:
                # Predominantly curved/diagonal shapes -> more likely artwork or handwriting
                axis_bonus = -0.18

        # Combine into [0, 1] UI likelihood score
        score = 0.0
        if flat_ratio >= 0.45:
            score += min(0.46, (flat_ratio - 0.35) * 1.05)
        if sharp_ratio >= 0.012 and flat_ratio >= 0.40:
            score += min(0.30, sharp_ratio * 8.0)
        if uniform_rows >= 0.12:
            score += min(0.22, uniform_rows * 0.75)
        if has_chrome_band and sharp_ratio >= 0.010:
            score += 0.08
        score += axis_bonus
        return round(max(0.0, min(1.0, score)), 3)
    except Exception:
        return 0.0


def deep_screenshot_check(
    path: str | Path,
    *,
    filename: str,
    parent_rel_dir: str,
    extension: str,
    width: int | None,
    height: int | None,
    has_camera_exif: bool,
    software_tag: str | None = None,
) -> tuple[bool, str | None]:
    """Multi-signal screenshot detector combining filename, folder, EXIF, resolution & UI density.

    Camera EXIF (make/model/lens/GPS) VETOES Screenshot absolutely
    (v0.3.2 user rule): a phone photo is never a screenshot, even with a
    screenshot-like filename, folder, or screen dimensions. Filename/
    folder cues alone never override visual+metadata evidence.
    """
    if has_camera_exif:
        return False, None
    ext = extension.lower()
    if ext not in _SCREENSHOT_LOSSY_OR_UI_EXTS:
        return False, None
    if software_tag and _SCREENSHOT_SOFTWARE_RE.search(software_tag):
        return True, "EXIF_SOFTWARE"
    is_fast, fast_reason = fast_screenshot_check(filename, parent_rel_dir, extension)
    if is_fast:
        # Filename/folder cue needs visual UI evidence to confirm.
        if compute_ui_text_density_score(path) >= 0.36:
            return True, fast_reason
        return False, None

    # Read image dimensions lazily if not yet known
    if (width is None or height is None) and HAS_PILLOW and Image is not None:
        try:
            with Image.open(to_long_path(path)) as img:
                width, height = img.size
        except Exception:
            pass

    known_screen = _is_known_screen_resolution(width, height)
    if known_screen and ext in (".png", ".webp", ".bmp"):
        # Guard against 1920x1080 flat vector wallpapers/artworks with zero UI chrome or text density
        ui_score = compute_ui_text_density_score(path)
        if ui_score >= 0.36:
            return True, "SCREEN_RESOLUTION_NO_EXIF"
        return False, None

    if known_screen or ext == ".png":
        ui_score = compute_ui_text_density_score(path)
        if ui_score >= 0.62:
            return True, "UI_TEXT_DENSITY"

    return False, None
