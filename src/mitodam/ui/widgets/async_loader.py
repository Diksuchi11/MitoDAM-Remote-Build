"""Non-blocking Qt ThreadPool task runner, multi-format visual thumbnail engine, file-health validator & Explorer lister.

Ensures zero synchronous disk I/O, SQLite queries, or full-resolution media decoding
ever blocks the PySide6 UI main thread while generating real visual previews for:
  - Images & Screenshots & Handwriting (QImageReader -> Pillow -> OpenCV fallbacks)
  - Videos (representative frame via OpenCV + translucent play badge)
  - Documents (PDF page-1 via PyMuPDF/pypdfium2 or real metadata/text paper preview,
    DOCX XML paragraph preview, TXT/MD/CSV/JSON/XML miniature text page preview)
  - 0 B empty files & tiny corrupt/unreadable binary assets flagged distinctly
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QLabel

from mitodam.config import FileCategory, categorize_extension

logger = logging.getLogger(__name__)
from mitodam.core.handwriting_detector import fast_handwriting_check
from mitodam.core.screenshot_detector import fast_screenshot_check
from mitodam.platform.win32_paths import to_long_path

try:
    from shiboken6 import isValid as _qt_is_valid
except ImportError:  # pragma: no cover
    def _qt_is_valid(obj: object) -> bool:
        return obj is not None

# Heavy decoders are LAZY: importing cv2/numpy/PIL at module import put
# them on the app-startup path (main_window -> gallery -> this module),
# which under x64-on-ARM Prism emulation is seconds before first frame.
# They now load on first thumbnail decode, on a background thread.
from mitodam.lazy_imports import LazyModule, module_available

HAS_PILLOW = module_available("PIL")
Image = LazyModule("PIL.Image") if HAS_PILLOW else None  # type: ignore[assignment]
ImageOps = LazyModule("PIL.ImageOps") if HAS_PILLOW else None  # type: ignore[assignment]

HAS_OPENCV = module_available("cv2")
cv2 = LazyModule("cv2") if HAS_OPENCV else None  # type: ignore[assignment]
np = LazyModule("numpy") if HAS_OPENCV else None  # type: ignore[assignment]

HAS_PYMUPDF = module_available("fitz")
_fitz = LazyModule("fitz") if HAS_PYMUPDF else None  # type: ignore[assignment]

HAS_PDFIUM = module_available("pypdfium2")
_pdfium = LazyModule("pypdfium2") if HAS_PDFIUM else None  # type: ignore[assignment]


_IMAGE_EXTS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif",
})
_VIDEO_EXTS = frozenset({
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts", ".wmv", ".3gp",
})
_TEXT_PREVIEW_EXTS = frozenset({
    ".txt", ".md", ".csv", ".tsv", ".rtf", ".json", ".xml", ".yaml", ".yml", ".log", ".ini", ".cfg",
})
_DOC_PREVIEW_EXTS = frozenset({".pdf", ".docx"}) | _TEXT_PREVIEW_EXTS
_PREVIEWABLE_EXTS = _IMAGE_EXTS | _VIDEO_EXTS | _DOC_PREVIEW_EXTS

# Minimum byte size & magic header validation for detecting tiny broken binary assets (< 1 KB)
_BINARY_HEALTH_EXTS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff",
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm",
    ".pdf", ".docx", ".xlsx", ".pptx",
})

_PDF_TITLE_RE = re.compile(rb"/Title\s*\(([^()]{1,96})\)")
_PDF_COUNT_RE = re.compile(rb"/Count\s+(\d{1,5})\b")
_PDF_TEXT_RE = re.compile(rb"\(([A-Za-z0-9 ,.:;_\-/\$@#%&+?!'\"=]{4,80})\)\s*Tj")


def classify_file_health(
    full_path: str,
    size_bytes: int,
    extension: str = "",
) -> tuple[bool, str]:
    """Classify asset file health without blocking on large reads.

    Returns `(is_healthy, health_code)` where `health_code` is one of:
      - `"OK"`: normal readable file
      - `"EMPTY_0B"`: exact 0-byte empty file
      - `"TINY_OR_BROKEN"`: binary media/doc < 1 KB with invalid or truncated magic header
    """
    if int(size_bytes) <= 0:
        return False, "EMPTY_0B"

    ext = (extension or os.path.splitext(full_path)[1]).lower()
    if ext not in _BINARY_HEALTH_EXTS:
        return True, "OK"

    if int(size_bytes) >= 1024:
        return True, "OK"

    # Inspect first 16 bytes for tiny binary media/documents (< 1 KB)
    try:
        with open(to_long_path(full_path), "rb") as fh:
            head = fh.read(16)
    except OSError:
        return False, "TINY_OR_BROKEN"

    if len(head) < 4:
        return False, "TINY_OR_BROKEN"

    if ext in (".jpg", ".jpeg"):
        return (len(head) >= 12 and head.startswith(b"\xff\xd8\xff") and size_bytes >= 120), (
            "OK" if (len(head) >= 12 and head.startswith(b"\xff\xd8\xff") and size_bytes >= 120) else "TINY_OR_BROKEN"
        )
    if ext == ".png":
        ok = head.startswith(b"\x89PNG\r\n\x1a\n") and size_bytes >= 67
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext == ".gif":
        ok = (head.startswith(b"GIF87a") or head.startswith(b"GIF89a")) and size_bytes >= 35
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext == ".bmp":
        ok = head.startswith(b"BM") and size_bytes >= 54
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext == ".webp":
        ok = head[:4] == b"RIFF" and head[8:12] == b"WEBP" and size_bytes >= 30
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext in (".tif", ".tiff"):
        ok = head[:4] in (b"II*\x00", b"MM\x00*") and size_bytes >= 64
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext == ".pdf":
        ok = head.startswith(b"%PDF-") and size_bytes >= 16
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext in (".docx", ".xlsx", ".pptx"):
        ok = head.startswith(b"PK\x03\x04") and size_bytes >= 100
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext in (".mp4", ".mov", ".m4v"):
        ok = len(head) >= 8 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free") and size_bytes >= 64
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext in (".mkv", ".webm"):
        ok = head.startswith(b"\x1a\x45\xdf\xa3") and size_bytes >= 64
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    if ext == ".avi":
        ok = head[:4] == b"RIFF" and head[8:12] == b"AVI " and size_bytes >= 64
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
    return True, "OK"


def format_extension_category_badge(filename: str, category: str, health_code: str = "OK") -> str:
    """Return an honest, extension-accurate tile subtitle (e.g. `PDF · Document`, `JSON · Data`, `⚠ 0 B Empty`)."""
    if health_code == "EMPTY_0B":
        return "⚠ 0 B Empty"
    if health_code == "TINY_OR_BROKEN":
        return "⚠ Unreadable"

    ext = os.path.splitext(filename)[1].lower()
    ext_upper = ext.lstrip(".").upper()
    cat_u = (category or "").upper()
    cat_labels = {
        FileCategory.PHOTO.value: "Photo",
        FileCategory.VIDEO.value: "Video",
        FileCategory.SCREENSHOT.value: "Screenshot",
        FileCategory.HANDWRITING.value: "Handwriting",
        FileCategory.DOCUMENT.value: "Document",
        FileCategory.AUDIO.value: "Audio",
        FileCategory.ARCHIVE.value: "Archive",
        FileCategory.BACKUP.value: "Backup",
        FileCategory.OTHER.value: "Data" if ext in {".json", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".log", ".toml", ".plist"} else "File",
    }
    label = cat_labels.get(cat_u, cat_u.title() or "File")
    return f"{ext_upper} · {label}" if ext_upper else label


def _scale_qimage(img: QImage, width: int, height: int, crop_fill: bool) -> QImage:
    if img.isNull():
        return img
    mode = (
        Qt.AspectRatioMode.KeepAspectRatioByExpanding
        if crop_fill
        else Qt.AspectRatioMode.KeepAspectRatio
    )
    scaled = img.scaled(width, height, mode, Qt.TransformationMode.SmoothTransformation)
    if crop_fill and (scaled.width() > width or scaled.height() > height):
        x = max(0, (scaled.width() - width) // 2)
        y = max(0, (scaled.height() - height) // 2)
        return scaled.copy(x, y, min(width, scaled.width()), min(height, scaled.height()))
    return scaled


def _decode_image_preview(path: str, width: int, height: int, crop_fill: bool) -> QImage:
    """Multi-backend image preview decoder: QImageReader -> Pillow -> OpenCV."""
    # 1. Fast native Qt QImageReader with scaled decode & EXIF orientation
    try:
        reader = QImageReader(path)
        reader.setAutoTransform(True)
        orig = reader.size()
        if orig.isValid() and orig.width() > 0 and orig.height() > 0:
            mode = (
                Qt.AspectRatioMode.KeepAspectRatioByExpanding
                if crop_fill
                else Qt.AspectRatioMode.KeepAspectRatio
            )
            scaled = orig.scaled(QSize(width, height), mode)
            if scaled.width() > 0 and scaled.height() > 0:
                reader.setScaledSize(scaled)
        img = reader.read()
        if not img.isNull():
            return _scale_qimage(img, width, height, crop_fill)
    except Exception:
        pass

    # 2. Pillow fallback (handles exotic PNG/TIFF/WebP/EXIF formats & long paths cleanly)
    if HAS_PILLOW and Image is not None and ImageOps is not None:
        try:
            with Image.open(to_long_path(path)) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGBA")
                pil_img.thumbnail((max(width, height) * 2, max(width, height) * 2), Image.Resampling.BILINEAR)
                raw_bytes = pil_img.tobytes("raw", "RGBA")
                qimg = QImage(raw_bytes, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format.Format_RGBA8888).copy()
                if not qimg.isNull():
                    return _scale_qimage(qimg, width, height, crop_fill)
        except Exception:
            pass

    # 3. OpenCV fallback
    if HAS_OPENCV and cv2 is not None and np is not None:
        try:
            arr = np.fromfile(to_long_path(path), dtype=np.uint8)
            if arr.size > 0:
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.size > 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h0, w0, _ = rgb.shape
                    qimg = QImage(rgb.data, w0, h0, w0 * 3, QImage.Format.Format_RGB888).copy()
                    return _scale_qimage(qimg, width, height, crop_fill)
        except Exception:
            pass

    return QImage()


def _decode_video_preview(path: str, width: int, height: int, crop_fill: bool) -> QImage:
    """Extract a real visual video frame via OpenCV and stamp a subtle translucent play badge."""
    if not (HAS_OPENCV and cv2 is not None):
        return QImage()
    cap = cv2.VideoCapture(to_long_path(path))
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return QImage()

    try:
        frame_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_cnt > 12:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_cnt - 1, max(1, int(frame_cnt * 0.12))))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            return QImage()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h0, w0, _ = rgb.shape
        qimg = QImage(rgb.data, w0, h0, w0 * 3, QImage.Format.Format_RGB888).copy()
        scaled = _scale_qimage(qimg, width, height, crop_fill).convertToFormat(QImage.Format.Format_ARGB32)

        # Paint a clean translucent circular Play glyph badge in bottom-right
        p = QPainter(scaled)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        badge_r = max(10.0, min(14.0, min(scaled.width(), scaled.height()) * 0.16))
        cx = scaled.width() - badge_r - 6.0
        cy = scaled.height() - badge_r - 6.0
        p.setPen(QPen(QColor(255, 255, 255, 195), 1.2))
        p.setBrush(QColor(10, 18, 32, 175))
        p.drawEllipse(QPointF(cx, cy), badge_r, badge_r)
        tri = QPolygonF([
            QPointF(cx - badge_r * 0.30, cy - badge_r * 0.42),
            QPointF(cx + badge_r * 0.48, cy),
            QPointF(cx - badge_r * 0.30, cy + badge_r * 0.42),
        ])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 240))
        p.drawPolygon(tri)
        p.end()
        return scaled
    except Exception:
        return QImage()
    finally:
        cap.release()


def _render_paper_preview(
    *,
    width: int,
    height: int,
    ribbon_text: str,
    ribbon_color_hex: str,
    title_line: str,
    body_lines: list[str],
    footer_note: str = "",
) -> QImage:
    """Render a crisp, high-legibility miniature document/text page preview onto a QImage."""
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    pad_x = max(8.0, width * 0.10)
    pad_y = 4.0
    sheet = QRectF(pad_x, pad_y, max(40.0, width - 2 * pad_x), max(40.0, height - 2 * pad_y))

    # Crisp paper sheet with soft shadow & subtle corner border
    path = QPainterPath()
    path.addRoundedRect(sheet, 7.0, 7.0)
    p.fillPath(path, QColor(248, 250, 252, 246))
    p.setPen(QPen(QColor(203, 213, 225, 230), 1.0))
    p.drawPath(path)

    # Top accent ribbon
    rib_col = QColor(ribbon_color_hex)
    rib_rect = QRectF(sheet.left() + 7.0, sheet.top() + 7.0, min(46.0, sheet.width() * 0.42), 16.0)
    rib_path = QPainterPath()
    rib_path.addRoundedRect(rib_rect, 4.0, 4.0)
    p.fillPath(rib_path, rib_col)
    p.setPen(QColor("#FFFFFF"))
    f_rib = QFont("Segoe UI", 7)
    f_rib.setBold(True)
    p.setFont(f_rib)
    p.drawText(rib_rect, Qt.AlignmentFlag.AlignCenter, ribbon_text[:6])

    if footer_note:
        p.setPen(QColor(100, 116, 139))
        f_ft = QFont("Segoe UI", 6)
        p.setFont(f_ft)
        p.drawText(
            QRectF(rib_rect.right() + 4.0, sheet.top() + 7.0, max(10.0, sheet.right() - rib_rect.right() - 10.0), 16.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            footer_note[:18],
        )

    # Document title line
    y = rib_rect.bottom() + 5.0
    content_w = max(20.0, sheet.width() - 14.0)
    if title_line:
        f_title = QFont("Segoe UI", 7)
        f_title.setBold(True)
        p.setFont(f_title)
        p.setPen(QColor(15, 23, 42))
        elided_title = p.fontMetrics().elidedText(title_line.strip(), Qt.TextElideMode.ElideRight, int(content_w))
        p.drawText(QRectF(sheet.left() + 7.0, y, content_w, 13.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_title)
        y += 13.0

    # Real extracted text lines (or crisp typographic skeleton lines if binary PDF has compressed streams)
    f_body = QFont("Consolas" if ribbon_text in ("JSON", "XML", "YAML", "LOG", "CSV") else "Segoe UI", 6)
    p.setFont(f_body)
    p.setPen(QColor(51, 65, 85))
    drawn_lines = 0
    for ln in body_lines:
        if y + 10.0 > sheet.bottom() - 5.0:
            break
        clean = " ".join(ln.split())
        if not clean:
            continue
        el = p.fontMetrics().elidedText(clean, Qt.TextElideMode.ElideRight, int(content_w))
        p.drawText(QRectF(sheet.left() + 7.0, y, content_w, 10.5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, el)
        y += 10.0
        drawn_lines += 1

    if drawn_lines == 0:
        # Subtle gray typographic wireframe lines inside paper sheet
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(203, 213, 225, 210)))
        for frac in (0.92, 0.78, 0.86, 0.60):
            if y + 6.0 > sheet.bottom() - 6.0:
                break
            p.drawRoundedRect(QRectF(sheet.left() + 7.0, y + 1.0, content_w * frac, 4.0), 2.0, 2.0)
            y += 9.0

    p.end()
    return img


def _decode_pdf_preview(path: str, width: int, height: int, crop_fill: bool) -> QImage:
    """Render first PDF page via PyMuPDF/pypdfium2 if available, else validate header & render real paper card."""
    lp = to_long_path(path)
    try:
        with open(lp, "rb") as fh:
            head = fh.read(64 * 1024)
    except OSError:
        return QImage()

    if not head.startswith(b"%PDF-"):
        return QImage()

    if HAS_PYMUPDF and _fitz is not None:
        try:
            with _fitz.open(lp) as doc:
                if doc.page_count > 0:
                    page = doc.load_page(0)
                    pix = page.get_pixmap(matrix=_fitz.Matrix(0.5, 0.5), alpha=False)
                    qimg = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888).copy()
                    if not qimg.isNull():
                        return _scale_qimage(qimg, width, height, crop_fill)
        except Exception:
            pass

    if HAS_PDFIUM and _pdfium is not None:
        try:
            doc = _pdfium.PdfDocument(path)
            if len(doc) > 0:
                pil_img = doc[0].render(scale=0.5).to_pil().convert("RGBA")
                raw = pil_img.tobytes("raw", "RGBA")
                qimg = QImage(raw, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format.Format_RGBA8888).copy()
                if not qimg.isNull():
                    return _scale_qimage(qimg, width, height, crop_fill)
        except Exception:
            pass

    # Pure-Python PDF inspection: extract title, page count, and any uncompressed text runs
    title = os.path.splitext(os.path.basename(path))[0]
    m_title = _PDF_TITLE_RE.search(head)
    if m_title:
        decoded_t = m_title.group(1).decode("latin-1", errors="ignore").strip()
        if decoded_t:
            title = decoded_t
    m_cnt = _PDF_COUNT_RE.search(head)
    pages_note = f"{m_cnt.group(1).decode('ascii')}p" if m_cnt else "PDF"
    snippets: list[str] = []
    for m_txt in _PDF_TEXT_RE.finditer(head):
        s = m_txt.group(1).decode("latin-1", errors="ignore").strip()
        if s:
            snippets.append(s)
        if len(snippets) >= 6:
            break
    if not snippets:
        # Also detect plain text inside minimal/generated PDFs
        plain = re.findall(rb"[A-Za-z][A-Za-z0-9 $.,:/-]{6,60}", head[8:4096])
        for tok in plain:
            s = tok.decode("latin-1", errors="ignore").strip()
            if s and not s.startswith(("PDF", "obj", "endobj", "stream", "Type", "Pages", "Catalog", "Font")):
                snippets.append(s)
            if len(snippets) >= 4:
                break

    return _render_paper_preview(
        width=width,
        height=height,
        ribbon_text="PDF",
        ribbon_color_hex="#EF4444",
        title_line=title,
        body_lines=snippets,
        footer_note=pages_note,
    )


def _decode_docx_preview(path: str, width: int, height: int) -> QImage:
    """Pure-Python `.docx` miniature page renderer extracting opening paragraphs from `word/document.xml`."""
    try:
        with zipfile.ZipFile(to_long_path(path), "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return QImage()
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        lines: list[str] = []
        for elem in root.iter():
            if elem.tag.endswith("}p"):
                txt = "".join(t.text for t in elem.iter() if t.tag.endswith("}t") and t.text)
                if txt.strip():
                    lines.append(txt.strip())
                if len(lines) >= 7:
                    break
        title = lines[0] if lines else os.path.splitext(os.path.basename(path))[0]
        body = lines[1:] if len(lines) > 1 else []
        return _render_paper_preview(
            width=width,
            height=height,
            ribbon_text="DOCX",
            ribbon_color_hex="#2563EB",
            title_line=title,
            body_lines=body,
            footer_note="Word",
        )
    except Exception:
        return QImage()


def _decode_text_preview(path: str, width: int, height: int, ext: str) -> QImage:
    """Render real opening lines of `.txt`/`.md`/`.csv`/`.json`/`.xml`/`.yaml` onto a miniature card."""
    try:
        with open(to_long_path(path), "rb") as fh:
            raw = fh.read(2048)
        if not raw:
            return QImage()
        text = raw.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:7]
    except OSError:
        return QImage()

    ribbon_colors = {
        ".txt": "#0284C7",
        ".md": "#7C3AED",
        ".csv": "#059669",
        ".tsv": "#059669",
        ".rtf": "#2563EB",
        ".json": "#D97706",
        ".xml": "#EA580C",
        ".yaml": "#D97706",
        ".yml": "#D97706",
        ".log": "#64748B",
    }
    ribbon = ext.lstrip(".").upper() or "TXT"
    title = os.path.splitext(os.path.basename(path))[0]
    return _render_paper_preview(
        width=width,
        height=height,
        ribbon_text=ribbon,
        ribbon_color_hex=ribbon_colors.get(ext, "#475569"),
        title_line=title,
        body_lines=lines,
    )


def decode_visual_thumbnail(path: str, width: int, height: int, *, crop_fill: bool = False) -> QImage:
    """Synchronously decode a scaled visual QImage preview for images, videos, and documents.

    Intended to run on background thumbnail worker threads (never on the UI thread).
    """
    try:
        size_bytes = os.path.getsize(to_long_path(path))
    except OSError:
        return QImage()
    if size_bytes <= 0:
        return QImage()

    ext = os.path.splitext(path)[1].lower()
    if ext in _IMAGE_EXTS:
        return _decode_image_preview(path, width, height, crop_fill)
    if ext in _VIDEO_EXTS:
        return _decode_video_preview(path, width, height, crop_fill)
    if ext == ".pdf":
        return _decode_pdf_preview(path, width, height, crop_fill)
    if ext == ".docx":
        return _decode_docx_preview(path, width, height)
    if ext in _TEXT_PREVIEW_EXTS:
        return _decode_text_preview(path, width, height, ext)
    return QImage()


class _TaskSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _FuncRunnable(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._fn = fn
        self.signals = _TaskSignals()

    def run(self) -> None:
        try:
            res = self._fn()
            self.signals.finished.emit(res)
        except Exception as exc:
            # Never swallow: a silent async failure is how the Gallery
            # "just fails" with nothing in mitodam.log to diagnose
            # (user report 14 Dec 2026). Full traceback to the log,
            # short message to the UI error handler.
            logger.exception("Background task failed: %s", exc)
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


# Keep references to active signal objects until delivery so PySide6 never GCs them mid-flight
_ACTIVE_SIGNALS: set[_TaskSignals] = set()
_UI_POOL: QThreadPool | None = None
_THUMB_POOL: QThreadPool | None = None


def _get_ui_pool() -> QThreadPool:
    global _UI_POOL
    if _UI_POOL is None:
        _UI_POOL = QThreadPool()
        _UI_POOL.setMaxThreadCount(4)
    return _UI_POOL


def _get_thumb_pool() -> QThreadPool:
    global _THUMB_POOL
    if _THUMB_POOL is None:
        _THUMB_POOL = QThreadPool()
        _THUMB_POOL.setMaxThreadCount(min(4, max(2, (os.cpu_count() or 4) // 2)))
    return _THUMB_POOL


def drain_async_pools(timeout_ms: int = 3000) -> None:
    """Wait for queued UI/thumbnail thread-pool tasks to finish cleanly before DB shutdown."""
    if _UI_POOL is not None:
        _UI_POOL.waitForDone(timeout_ms)
    if _THUMB_POOL is not None:
        _THUMB_POOL.waitForDone(timeout_ms)


def run_async(
    fn: Callable[[], Any],
    on_result: Callable[[Any], None],
    on_error: Callable[[str], None] | None = None,
) -> None:
    """Execute `fn` on a background thread and deliver the result on the Qt main thread."""
    runnable = _FuncRunnable(fn)
    sig = runnable.signals
    _ACTIVE_SIGNALS.add(sig)

    def _done(val: Any) -> None:
        _ACTIVE_SIGNALS.discard(sig)
        on_result(val)

    def _err(msg: str) -> None:
        _ACTIVE_SIGNALS.discard(sig)
        if on_error is not None:
            on_error(msg)
        else:
            logger.error("run_async task failed with no UI error handler: %s", msg)

    sig.finished.connect(_done)
    sig.failed.connect(_err)
    _get_ui_pool().start(runnable)


class _ThumbSignals(QObject):
    ready = Signal(str, int, int, QImage)


class _ThumbDecodeTask(QRunnable):
    def __init__(self, path: str, width: int, height: int, crop_fill: bool) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._path = path
        self._w = width
        self._h = height
        self._crop_fill = crop_fill
        self.signals = _ThumbSignals()

    def run(self) -> None:
        try:
            img = decode_visual_thumbnail(self._path, self._w, self._h, crop_fill=self._crop_fill)
            self.signals.ready.emit(self._path, self._w, self._h, img)
            return
        except Exception:
            pass
        self.signals.ready.emit(self._path, self._w, self._h, QImage())


class AsyncThumbnailLoader:
    """Fast scaled async multi-format thumbnail decoder with in-memory LRU QPixmap cache."""

    def __init__(self, max_cache: int = 800) -> None:
        self._max_cache = max_cache
        self._cache: OrderedDict[tuple[str, int, int], QPixmap] = OrderedDict()
        self._pending: dict[tuple[str, int, int], list[tuple[QLabel, str]]] = {}
        self._signals: set[_ThumbSignals] = set()

    def request(
        self,
        label: QLabel,
        full_path: str,
        width: int,
        height: int,
        *,
        fallback_text: str = "FILE",
        crop_fill: bool = False,
        size_bytes: int | None = None,
    ) -> None:
        """Populate `label` immediately from cache or asynchronously decode off the UI thread."""
        if size_bytes is not None and int(size_bytes) <= 0:
            label.setText("⚠ 0 B")
            return

        ext = os.path.splitext(full_path)[1].lower()
        if ext not in _PREVIEWABLE_EXTS:
            label.setText(fallback_text)
            return

        key = (full_path, width, height)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            if not cached.isNull():
                label.setPixmap(cached)
            else:
                label.setText(fallback_text)
            return

        label.setText("…")
        if key in self._pending:
            self._pending[key].append((label, fallback_text))
            return

        self._pending[key] = [(label, fallback_text)]
        task = _ThumbDecodeTask(full_path, width, height, crop_fill)
        sig = task.signals
        self._signals.add(sig)

        def _on_ready(p: str, w: int, h: int, img: QImage) -> None:
            self._signals.discard(sig)
            k = (p, w, h)
            pix = QPixmap.fromImage(img) if not img.isNull() else QPixmap()
            self._cache[k] = pix
            self._cache.move_to_end(k)
            while len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)

            waiters = self._pending.pop(k, [])
            for lbl, fb in waiters:
                if _qt_is_valid(lbl):
                    if not pix.isNull():
                        lbl.setPixmap(pix)
                    else:
                        lbl.setText(fb)

        sig.ready.connect(_on_ready)
        _get_thumb_pool().start(task)


THUMB_LOADER = AsyncThumbnailLoader(max_cache=800)


@dataclass(slots=True)
class LiveFolderEntry:
    name: str
    full_path: str
    item_hint: str = "Folder"


@dataclass(slots=True)
class LiveFileEntry:
    name: str
    full_path: str
    rel_path: str
    category: str
    size_bytes: int
    mtime: float
    extension: str = ""
    health_code: str = "OK"


_SKIP_LIVE_DIRS = frozenset({
    "$recycle.bin",
    "system volume information",
    "recovery",
    "$winreagent",
    "config.msi",
})


def _peek_folder_hint(folder_path: str, max_count: int = 100) -> str:
    """Cheaply peek immediate child count (capped at 100) for Explorer-style folder subtitles."""
    cnt = 0
    try:
        with os.scandir(folder_path) as it:
            for entry in it:
                if entry.name.lower() in _SKIP_LIVE_DIRS:
                    continue
                cnt += 1
                if cnt > max_count:
                    return f"{max_count}+ items"
    except OSError:
        return "Folder"
    if cnt == 0:
        return "Empty folder"
    return f"{cnt} item" if cnt == 1 else f"{cnt} items"


def list_live_directory(
    dir_path: str,
    root_path: str,
    *,
    category_filter: str | None = None,
    limit: int | None = None,
) -> tuple[list[LiveFolderEntry], list[LiveFileEntry], int]:
    """Fast non-recursive os.scandir Explorer listing returning ALL subfolders and matching files."""
    folders: list[LiveFolderEntry] = []
    files: list[LiveFileEntry] = []
    total_files = 0
    try:
        parent_rel = os.path.relpath(dir_path, root_path) if root_path else ""
        if parent_rel == ".":
            parent_rel = ""
    except ValueError:
        parent_rel = ""

    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                low = entry.name.lower()
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if low in _SKIP_LIVE_DIRS:
                            continue
                        folders.append(LiveFolderEntry(name=entry.name, full_path=entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        ext = os.path.splitext(entry.name)[1].lower()
                        cat = categorize_extension(ext).value
                        if cat == FileCategory.PHOTO.value:
                            is_ss, _ = fast_screenshot_check(entry.name, parent_rel, ext)
                            if is_ss:
                                cat = FileCategory.SCREENSHOT.value
                            else:
                                is_hw, _ = fast_handwriting_check(entry.name, parent_rel, ext)
                                if is_hw:
                                    cat = FileCategory.HANDWRITING.value
                        if category_filter and cat != category_filter:
                            continue
                        total_files += 1
                        if limit is None or len(files) < limit:
                            st = entry.stat(follow_symlinks=False)
                            fsize = int(st.st_size)
                            _ok, health = classify_file_health(entry.path, fsize, ext)
                            try:
                                rel = os.path.relpath(entry.path, root_path)
                            except ValueError:
                                rel = entry.name
                            files.append(
                                LiveFileEntry(
                                    name=entry.name,
                                    full_path=entry.path,
                                    rel_path=rel,
                                    category=cat,
                                    size_bytes=fsize,
                                    mtime=float(st.st_mtime),
                                    extension=ext,
                                    health_code=health,
                                )
                            )
                except OSError:
                    continue
    except OSError:
        pass

    folders.sort(key=lambda d: d.name.lower())
    # Populate instant child count hints when subfolder count is modest so Explorer stays snappy (<30ms)
    if len(folders) <= 80:
        for fld in folders:
            fld.item_hint = _peek_folder_hint(fld.full_path, max_count=100)

    files.sort(key=lambda f: f.mtime, reverse=True)
    return folders, files, total_files


def quick_sample_drive_media(
    root_path: str,
    *,
    max_items: int = 120,
    max_dirs_visited: int = 100,
) -> list[dict[str, object]]:
    """Bounded fast BFS sample of photos/videos/docs on an unscanned drive for immediate Gallery preview."""
    found: list[dict[str, object]] = []
    queue: list[tuple[str, int]] = [(root_path, 0)]
    visited = 0
    wanted = {
        FileCategory.PHOTO.value,
        FileCategory.SCREENSHOT.value,
        FileCategory.HANDWRITING.value,
        FileCategory.VIDEO.value,
        FileCategory.DOCUMENT.value,
    }
    while queue and len(found) < max_items and visited < max_dirs_visited:
        cur_dir, depth = queue.pop(0)
        visited += 1
        try:
            parent_rel = os.path.relpath(cur_dir, root_path)
            if parent_rel == ".":
                parent_rel = ""
        except ValueError:
            parent_rel = ""

        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    low = entry.name.lower()
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth < 3 and low not in _SKIP_LIVE_DIRS and not low.startswith((".", "$", "windows", "program files", "programdata", "appdata")):
                                queue.append((entry.path, depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(entry.name)[1].lower()
                            cat = categorize_extension(ext).value
                            if cat == FileCategory.PHOTO.value:
                                is_ss, _ = fast_screenshot_check(entry.name, parent_rel, ext)
                                if is_ss:
                                    cat = FileCategory.SCREENSHOT.value
                                else:
                                    is_hw, _ = fast_handwriting_check(entry.name, parent_rel, ext)
                                    if is_hw:
                                        cat = FileCategory.HANDWRITING.value
                            if cat in wanted:
                                st = entry.stat(follow_symlinks=False)
                                fsize = int(st.st_size)
                                _ok, health = classify_file_health(entry.path, fsize, ext)
                                try:
                                    rel = os.path.relpath(entry.path, root_path)
                                except ValueError:
                                    rel = entry.name
                                found.append({
                                    "rel_path": rel,
                                    "full_path": entry.path,
                                    "filename": entry.name,
                                    "extension": ext,
                                    "category": cat,
                                    "size_bytes": fsize,
                                    "health_code": health,
                                    "place_label": "",
                                })
                                if len(found) >= max_items:
                                    break
                    except OSError:
                        continue
        except OSError:
            continue
    return found
