"""Dedicated Local-First Handwriting Detection Engine (Adaptive Paper/Ink Geometry + Folder/Name Cues).

Designed for real-world photos and scans of handwritten notebooks, lined pads, whiteboards,
study sheets, and handwritten PDFs/images:
  - Uses local adaptive background subtraction (`bg - gray`) so warm indoor lighting, cream/yellow
    paper, or uneven desk shadows do NOT defeat ink detection.
  - Tolerates horizontal notebook ruling lines while measuring curved/diagonal pen & pencil strokes.
  - Rejects colorful natural scenes, human portraits, UI screenshots, and receipts cleanly.
"""

from __future__ import annotations

import re
from pathlib import Path

from mitodam.lazy_imports import LazyModule, module_available

np = LazyModule("numpy")  # deferred: filename-only fast checks stay import-cheap

from mitodam.config import PHOTO_EXTENSIONS
from mitodam.platform.win32_paths import to_long_path

HAS_OPENCV = module_available("cv2")
cv2 = LazyModule("cv2") if HAS_OPENCV else None  # type: ignore[assignment]

_HANDWRITING_FOLDER_TOKENS: frozenset[str] = frozenset({
    "handwriting",
    "handwritten",
    "handwritten notes",
    "handwritten_notes",
    "whiteboard",
    "whiteboards",
    "goodnotes",
    "notability",
    "sketches",
    "hand notes",
    "hand_notes",
    "study notes",
    "study_notes",
    "class notes",
    "class_notes",
    "lecture notes",
    "lecture_notes",
    "homework",
    "journal",
    "diary",
})

# High-confidence explicit handwriting / note filenames. No "notebook": the
# substring matched every Jupyter/code folder ("notebooks_v2_client.py").
# A notebook photo is recognised by the ink scorer, not by the word.
_HANDWRITING_FILENAME_RE = re.compile(
    r"(handwrit|whiteboard|goodnotes|notability|"
    r"hand[\s_-]?note|class[\s_-]?note|lecture[\s_-]?note|meeting[\s_-]?note|"
    r"study[\s_-]?note|sketch[\s_-]?note|chalkboard|scribble|homework|notepad)",
    re.IGNORECASE,
)

# Softer note cues (require visual paper/ink confirmation so portraits aren't misclassified)
_SOFT_NOTE_RE = re.compile(
    r"(?<![a-z])(notes?|memo|diary|journal|formula|math|exam|assignment|sketch)(?![a-z])",
    re.IGNORECASE,
)

_RECEIPT_OR_UI_EXCLUSION_RE = re.compile(
    r"(receipt|invoice|bill|screenshot|screen[\s_-]?shot|snip|ticket|order)",
    re.IGNORECASE,
)

_HANDWRITING_IMAGE_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif",
})


def fast_handwriting_check(
    filename: str,
    parent_rel_dir: str,
    extension: str,
) -> tuple[bool, str | None]:
    """Zero-disk-I/O handwriting classification during volume/folder scanning."""
    ext = extension.lower()
    if ext not in PHOTO_EXTENSIONS:
        return False, None

    combined = f"{parent_rel_dir} {filename}"
    if _RECEIPT_OR_UI_EXCLUSION_RE.search(combined):
        return False, None

    if parent_rel_dir:
        segments = [s.strip().lower() for s in parent_rel_dir.replace("/", "\\").split("\\") if s.strip()]
        if any(seg in _HANDWRITING_FOLDER_TOKENS for seg in segments):
            return True, "HANDWRITING_FOLDER_CUE"

    if _HANDWRITING_FILENAME_RE.search(filename):
        return True, "HANDWRITING_FILENAME_CUE"

    return False, None


def _score_handwriting_roi(bgr: np.ndarray) -> float:
    """Core adaptive paper-background + curved-ink stroke scorer on a BGR region."""
    assert HAS_OPENCV and cv2 is not None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Paper / whiteboard / warm cream notepad background: low-to-mild saturation & moderate-to-high luminance
    paper_mask = (sat < 72) & (val > 125)
    paper_ratio = float(paper_mask.mean())
    # Reject colorful natural photos (landscapes, vivid garments, promo posters)
    vivid_scene = float(((sat > 115) & (val > 50)).mean())
    dark_scene = float((val < 75).mean())
    if paper_ratio < 0.50 or vivid_scene > 0.16 or dark_scene > 0.25:
        return 0.0

    # Illumination-invariant adaptive ink extraction: catches dark/blue/pencil strokes even under shadows!
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    ink_diff = bg.astype(np.int16) - gray.astype(np.int16)
    ink_mask = ink_diff > 18
    ink_ratio = float(ink_mask.mean())
    if not (0.004 <= ink_ratio <= 0.28):
        return 0.0

    # Measure edge density & curved/diagonal stroke ratio specifically around ink strokes
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    ink_zone = cv2.dilate(ink_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    strong = (mag > 32.0) & ink_zone
    strong_cnt = int(strong.sum())
    if strong_cnt < 50:
        return 0.0

    ang = np.abs(np.arctan2(gy[strong], gx[strong]))
    # Diagonal / curved stroke angles (neither strictly 0°/180° horizontal nor 90° vertical)
    diag_mask = ((ang > 0.20) & (ang < 1.37)) | ((ang > 1.77) & (ang < 2.94))
    diag_ratio = float(diag_mask.mean())

    # Reject rigid axis-aligned UI screenshots & blocky typed printed documents
    if diag_ratio < 0.38:
        return 0.0

    # Organic angle diversity check: genuine handwriting spreads across many curve directions;
    # rigid box-drawn tables/printed grids spike sharply into 1-2 angles.
    ang_hist, _ = np.histogram(ang[diag_mask], bins=8, range=(0.0, np.pi))
    active_diag_bins = int((ang_hist > max(4, int(diag_mask.sum() * 0.03))).sum())

    # Background uniformity check: paper background pixels have low local color std
    b_std = float(bgr[:, :, 0][paper_mask].std()) if paper_ratio > 0.1 else 99.0
    g_std = float(bgr[:, :, 1][paper_mask].std()) if paper_ratio > 0.1 else 99.0
    r_std = float(bgr[:, :, 2][paper_mask].std()) if paper_ratio > 0.1 else 99.0
    paper_color_std = (b_std + g_std + r_std) / 3.0
    if paper_color_std > 46.0:
        return 0.0

    score = 0.0
    if paper_ratio >= 0.56:
        score += min(0.34, (paper_ratio - 0.45) * 0.74)
    if diag_ratio >= 0.42:
        score += min(0.40, (diag_ratio - 0.28) * 1.10)
    if 0.006 <= ink_ratio <= 0.20:
        score += 0.18
    if paper_color_std <= 30.0:
        score += 0.08
    if active_diag_bins >= 4:
        score += 0.06
    return round(min(1.0, score), 3)


def compute_handwriting_ink_score(path: str | Path) -> float:
    """Estimate local ink-on-paper / whiteboard handwriting likelihood in [0.0, 1.0].

    Uses adaptive local background estimation (`GaussianBlur(gray) - gray`) + center-page
    desk-border crop fallback so warm yellow/cream indoor notebook photos sitting on a dark
    desk are detected accurately, while rejecting colorful scenes, portraits, and rigid UI/typed text.
    """
    if not (HAS_OPENCV and cv2 is not None):
        return 0.0

    lp = to_long_path(path)
    try:
        data = np.fromfile(lp, dtype=np.uint8)
        if data.size < 128:
            return 0.0
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return 0.0

        h, w = bgr.shape[:2]
        if w < 64 or h < 64:
            return 0.0
        scale = min(1.0, 560.0 / max(1, w, h))
        if scale < 1.0:
            bgr = cv2.resize(
                bgr,
                (max(64, int(w * scale)), max(64, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        full_score = _score_handwriting_roi(bgr)
        if full_score >= 0.62:
            return full_score

        # Center-page fallback for photos of a notebook/sheet resting on a darker desk (desk occupies outer border)
        bh, bw = bgr.shape[:2]
        cy0, cy1 = int(bh * 0.16), int(bh * 0.84)
        cx0, cx1 = int(bw * 0.16), int(bw * 0.84)
        if cy1 - cy0 >= 80 and cx1 - cx0 >= 80:
            inner_score = _score_handwriting_roi(bgr[cy0:cy1, cx0:cx1])
            # Slightly discount center-only match to avoid tiny white signs in outdoor photos
            if inner_score >= 0.68:
                return round(max(full_score, inner_score * 0.94), 3)
        return full_score
    except Exception:
        return 0.0


def deep_handwriting_check(
    path: str | Path,
    *,
    filename: str,
    parent_rel_dir: str,
    extension: str,
) -> tuple[bool, str | None]:
    """Multi-signal local Handwriting detector combining folder/filename cues + adaptive ink geometry."""
    ext = extension.lower()
    if ext not in _HANDWRITING_IMAGE_EXTS:
        return False, None
    # v0.3.6: printed-document geometry vetoes handwriting at 0.35, not
    # 0.55. Real certificate/passport PHOTOS (perspective, shadow, desk
    # border, coloured stamps) score far below flat clean scans; at 0.55
    # the ink scorer filed 197 certificates/IDs as Handwriting because a
    # signature + printed glyphs look like curved ink. A signature on a
    # printed document is never handwriting.
    if compute_printed_document_score(path) >= 0.35:
        return False, None
    is_fast, fast_reason = fast_handwriting_check(filename, parent_rel_dir, extension)
    if is_fast:
        return True, fast_reason

    combined = f"{parent_rel_dir} {filename}"
    if _RECEIPT_OR_UI_EXCLUSION_RE.search(combined):
        return False, None

    ink_score = compute_handwriting_ink_score(path)
    # Soft note/study filename cue lowers threshold slightly when visual paper+ink confirms it
    if _SOFT_NOTE_RE.search(combined) and ink_score >= 0.50:
        return True, "HANDWRITING_NOTE_AND_INK"
    if ink_score >= 0.62:
        return True, "HANDWRITING_INK_STROKES"

    return False, None


def printed_document_score_bgr(bgr) -> float:
    """Printed-document geometry from an already-decoded BGR image.

    v0.3.6 root-cause fix: the old hard gate ``bright_low_sat < 0.42 ->
    0.0`` zeroed real passport/ID/certificate PHOTOS (page on a desk,
    shadow gradient, coloured paper/stamps: measured bright fraction
    0.35 on a warped passport photo with 152 glyph components). Bright
    paper is now a scored bonus, never a gate. Glyph components in
    regular horizontal rows are the primary signal.
    """
    if not (HAS_OPENCV and cv2 is not None) or bgr is None or bgr.size == 0:
        return 0.0
    try:
        h, w = bgr.shape[:2]
        scale = min(1.0, 720.0 / max(1, w, h))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(64, int(w*scale)), max(64, int(h*scale))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bright_low_sat = float(((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 150)).mean())
        light_paper = float((gray > 165).mean())
        bg = cv2.GaussianBlur(gray, (31, 31), 0)
        ink = ((bg.astype(np.int16) - gray.astype(np.int16)) > 24).astype(np.uint8)
        ink_ratio = float(ink.mean())
        if not (0.003 <= ink_ratio <= 0.38):
            return 0.0
        n, _labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
        glyph_rows: list[float] = []
        glyphs = 0
        H, W = gray.shape
        for i in range(1, n):
            x, y, cw, ch, area = (int(v) for v in stats[i])
            if 3 <= ch <= max(12, H // 24) and 2 <= cw <= max(16, W // 16) and area >= 4:
                glyphs += 1
                glyph_rows.append(float(centroids[i][1]))
        if glyphs < 40:
            return 0.0
        glyph_rows.sort()
        lines = 1
        last = glyph_rows[0]
        tol = max(4.0, H / 90.0)
        for yv in glyph_rows[1:]:
            if yv - last > tol:
                lines += 1
                last = yv
        glyphs_per_line = glyphs / max(1, lines)
        score = 0.0
        if glyphs >= 220:
            score += 0.40
        elif glyphs >= 110:
            score += 0.32
        elif glyphs >= 60:
            score += 0.24
        else:
            score += 0.16
        if lines >= 7 and glyphs_per_line >= 7:
            score += 0.32
        elif lines >= 4 and glyphs_per_line >= 5:
            score += 0.24
        elif lines >= 3:
            score += 0.12
        # Paper bonus scaled, never a gate (desk/shadow photos included).
        score += 0.16 * min(1.0, max(bright_low_sat, light_paper * 0.8) / 0.55)
        horiz = cv2.morphologyEx(ink, cv2.MORPH_RECT, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, W//18), 1)))
        if float(horiz.mean()) >= 0.003:
            score += 0.10
        return round(min(1.0, score), 3)
    except Exception:
        return 0.0


def document_card_signals_bgr(bgr) -> dict:
    """Passport/ID card geometry from a decoded image (no text read).

    Signals: landscape card ratio, a saturated/dark header band across
    the top (passport/ID/membership cards), and a skin-tone portrait
    block. Deterministic; used only together with printed-document
    geometry, never alone.
    """
    out = {"header_band": False, "portrait_block": False, "aspect": 0.0}
    if not (HAS_OPENCV and cv2 is not None) or bgr is None or bgr.size == 0:
        return out
    try:
        h, w = bgr.shape[:2]
        out["aspect"] = w / max(1, h)
        scale = min(1.0, 560.0 / max(1, w, h))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(64, int(w*scale)), max(64, int(h*scale))), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Saturated header strip: rows mostly saturated in upper half.
        # Measured: passport/ID photos 59-63 such rows, certificates 0
        # (thin border only), even warped on a desk with shadow.
        sat_rows = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)).mean(axis=1)
        band_rows = int((sat_rows[: h // 2] > 0.45).sum())
        out["header_band"] = 0.02 * h <= band_rows <= 0.25 * h
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        skin = ((ycrcb[:, :, 0] > 70) & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
                & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127))
        # Portrait block: skin concentrated in one quadrant-ish region.
        for y0, y1, x0, x1 in ((0.1, 0.85, 0.0, 0.4), (0.1, 0.85, 0.6, 1.0)):
            region = skin[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
            if region.size and float(region.mean()) >= 0.015:
                out["portrait_block"] = True
                break
    except Exception:
        pass
    return out


def compute_printed_document_score(path: str | Path) -> float:
    """Visual printed-document/certificate likelihood in [0,1].

    Printed pages/certs: MANY small glyph components organised in
    regular horizontal text rows (+ table/border lines, stamps).
    Handwriting: fewer, larger, diagonal/curved strokes.
    Deterministic geometry only — no OCR text is read or stored.
    """
    if not (HAS_OPENCV and cv2 is not None):
        return 0.0
    try:
        data = np.fromfile(to_long_path(path), dtype=np.uint8)
        if data.size < 128:
            return 0.0
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return 0.0
        return printed_document_score_bgr(bgr)
    except Exception:
        return 0.0


def handwriting_ink_score_bgr(bgr) -> float:
    """Ink score from an already-decoded image (single-decode classify)."""
    if not (HAS_OPENCV and cv2 is not None) or bgr is None or bgr.size == 0:
        return 0.0
    try:
        h, w = bgr.shape[:2]
        if w < 64 or h < 64:
            return 0.0
        scale = min(1.0, 560.0 / max(1, w, h))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(64, int(w * scale)), max(64, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        full = _score_handwriting_roi(bgr)
        if full >= 0.62:
            return full
        bh, bw = bgr.shape[:2]
        inner = bgr[int(bh*0.16):int(bh*0.84), int(bw*0.16):int(bw*0.84)]
        if inner.shape[0] >= 80 and inner.shape[1] >= 80:
            s = _score_handwriting_roi(inner)
            if s >= 0.68:
                return round(max(full, s * 0.94), 3)
        return full
    except Exception:
        return 0.0
