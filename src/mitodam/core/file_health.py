"""Pure-Python non-blocking asset file health checks (UI & headless safe).

Detects 0-byte empty files and tiny unreadable/corrupt binary media or office
documents (< 1 KB with invalid magic headers) without importing Qt/PySide6.
"""

from __future__ import annotations

import os

from mitodam.platform.win32_paths import to_long_path

_BINARY_HEALTH_EXTS = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff",
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm",
    ".pdf", ".docx", ".xlsx", ".pptx",
})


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
        ok = len(head) >= 12 and head.startswith(b"\xff\xd8\xff") and size_bytes >= 120
        return ok, ("OK" if ok else "TINY_OR_BROKEN")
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
