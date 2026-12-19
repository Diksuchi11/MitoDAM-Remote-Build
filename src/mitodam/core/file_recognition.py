"""Cheap deterministic file recognition — intelligence, not avoidance.

User instruction (2026-12-12): MitoDAM scans EVERYTHING, including a
whole Local Disk C:. Speed and correct counts come from recognising what
each file is, cheaply, not from skipping system folders:

1. Extension first (microseconds, no I/O): .dll/.exe/.sys/.py/.qml/.json
   and friends are recognised as non-media immediately — the file is
   never opened, decoded or sent to any model.
2. Only when the extension claims plausible media/document (.jpg, .mp4,
   .pdf, .docx, ...) is the file opened — and then only its first 16
   bytes are read to check the magic-byte header. A DLL renamed .jpg, or
   a zero-byte .png, is recognised as not-a-photo for the cost of one
   tiny read. A real photo inside Windows\\Web\\Wallpaper is recognised
   as a real photo, because it is one.
3. Expensive steps (image decode, ink scoring, face/QR detection, neural
   embeddings) only ever run on files that passed 1+2 as plausible
   media — see GalleryClassifier.classify_run_smart_collections, which
   gates all visual work on PHOTO/SCREENSHOT/HANDWRITING/VIDEO category.

Formats without an unambiguous signature (camera RAW variants, .txt/.md
documents, .ts/.mpg video) pass through on extension alone rather than
risk demoting a valid file; an unreadable file (locked/permission) also
keeps its extension category — recognition failure is never treated as
proof a file is not media.
"""

from __future__ import annotations

import os

from mitodam.config import FileCategory, categorize_extension

_HEADER_BYTES = 16

# extension -> acceptable magic-byte prefixes (any match passes).
# Only formats with an unambiguous signature are listed.
_MAGIC_PREFIXES: dict[str, tuple[bytes, ...]] = {
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".bmp": (b"BM",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".ico": (b"\x00\x00\x01\x00", b"\x00\x00\x02\x00"),
    ".psd": (b"8BPS",),
    ".jp2": (b"\x00\x00\x00\x0cjP  \r\n\x87\n", b"\xff\x4f\xff\x51"),
    ".jxl": (b"\xff\x0a", b"\x00\x00\x00\x0cJXL "),
    ".flv": (b"FLV",),
    ".mkv": (b"\x1a\x45\xdf\xa3",),
    ".webm": (b"\x1a\x45\xdf\xa3",),
    ".pdf": (b"%PDF-",),
    # OOXML / ODF / EPUB are ZIP containers.
    ".docx": (b"PK\x03\x04",),
    ".xlsx": (b"PK\x03\x04",),
    ".pptx": (b"PK\x03\x04",),
    ".odt": (b"PK\x03\x04",),
    ".ods": (b"PK\x03\x04",),
    ".odp": (b"PK\x03\x04",),
    ".epub": (b"PK\x03\x04",),
    # Legacy Office is an OLE compound file.
    ".doc": (b"\xd0\xcf\x11\xe0",),
    ".xls": (b"\xd0\xcf\x11\xe0",),
    ".ppt": (b"\xd0\xcf\x11\xe0",),
}

# ISO-BMFF family (.mp4/.mov/.heic/...): bytes 4:8 == b"ftyp".
_FTYP_EXTS = frozenset({".mp4", ".mov", ".m4v", ".3gp", ".heic", ".heif", ".avif"})
# RIFF family: b"RIFF" + 4-byte size + form type.
_RIFF_FORMS: dict[str, bytes] = {".webp": b"WEBP", ".avi": b"AVI ", ".wav": b"WAVE"}


# Extension decisions repeat millions of times on a whole-drive scan
# (a handful of extensions cover almost every file), so cache the
# extension -> (category, needs-header-check) verdict. The cache is
# capped: a drive full of junk one-off extensions must not grow it
# without bound; uncached extensions simply recompute the same verdict.
_EXT_DECISION_CACHE: dict[str, tuple[FileCategory, bool]] = {}
_EXT_DECISION_CACHE_MAX = 4096


def extension_decision(ext_lower: str) -> tuple[FileCategory, bool]:
    """Cached `(category, needs_header_check)` for a lowercase extension.

    `needs_header_check` is True only for plausible media/document
    extensions with an unambiguous magic-byte signature. Callers that
    already know the file is non-empty may use this to avoid building a
    filesystem path for files that will never be opened; the verdict is
    identical to `recognize_category`'s extension stage.
    """
    decision = _EXT_DECISION_CACHE.get(ext_lower)
    if decision is None:
        category = categorize_extension(ext_lower)
        needs_header = category is not FileCategory.OTHER and (
            ext_lower in _MAGIC_PREFIXES
            or ext_lower in _FTYP_EXTS
            or ext_lower in _RIFF_FORMS
        )
        decision = (category, needs_header)
        if len(_EXT_DECISION_CACHE) < _EXT_DECISION_CACHE_MAX:
            _EXT_DECISION_CACHE[ext_lower] = decision
    return decision


def _header_matches(ext_lower: str, header: bytes) -> bool | None:
    """True/False when the format has a known signature, None if unknown."""
    prefixes = _MAGIC_PREFIXES.get(ext_lower)
    if prefixes is not None:
        return any(header.startswith(p) for p in prefixes)
    if ext_lower in _FTYP_EXTS:
        return len(header) >= 8 and header[4:8] == b"ftyp"
    form = _RIFF_FORMS.get(ext_lower)
    if form is not None:
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == form
    return None


def recognize_category(path: str, ext_lower: str, size_bytes: int) -> FileCategory:
    """Recognise a file's category cheaply: extension, then magic bytes.

    Non-media extensions are decided with no I/O at all. Plausible
    media/document extensions get one 16-byte header read; a signature
    mismatch (or a zero-byte file) is recognised as OTHER — e.g. a
    system binary that happens to carry a media extension. Unreadable
    files keep their extension category.
    """
    category, needs_header = extension_decision(ext_lower)
    if category is FileCategory.OTHER:
        return category
    if size_bytes == 0:
        return FileCategory.OTHER
    if not needs_header:
        # No unambiguous signature for this format (RAW, text docs, ...):
        # extension alone decides, file is not opened.
        return category
    try:
        # Raw fd read: only 16 bytes are wanted, so skip buffered-IO
        # setup. O_BINARY matters on Windows (no CRLF translation).
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            header = os.read(fd, _HEADER_BYTES)
        finally:
            os.close(fd)
    except OSError:
        return category
    if _header_matches(ext_lower, header) is False:
        return FileCategory.OTHER
    return category
