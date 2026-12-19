"""Windows extended-length (\\\\?\\) path helpers, reparse-point checks, and filename sanitization."""

from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF

_ILLEGAL_WIN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})

if sys.platform == "win32":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _GetFileAttributesW = _kernel32.GetFileAttributesW
    _GetFileAttributesW.argtypes = [ctypes.c_wchar_p]
    _GetFileAttributesW.restype = ctypes.c_uint32
else:
    _GetFileAttributesW = None


def to_long_path(path: str | Path) -> str:
    """Convert a Windows path to extended-length \\\\?\\ syntax to bypass MAX_PATH (260)."""
    raw = os.fspath(path)
    if sys.platform != "win32":
        return raw
    if not raw:
        return raw
    if raw.startswith("\\\\?\\") or raw.startswith("\\\\.\\"):
        return raw
    abs_path = os.path.abspath(raw)
    if abs_path.startswith("\\\\?\\"):
        return abs_path
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def strip_long_path(path: str | Path) -> str:
    """Strip \\\\?\\ or \\\\?\\UNC\\ prefix for clean display and relative path math."""
    raw = os.fspath(path)
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def is_reparse_point(path: str | Path) -> bool:
    """Return True if path is an NTFS junction, symlink, or mount point reparse point."""
    if sys.platform == "win32" and _GetFileAttributesW is not None:
        attrs = _GetFileAttributesW(to_long_path(path))
        if attrs != INVALID_FILE_ATTRIBUTES:
            return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    try:
        return os.path.islink(path)
    except OSError:
        return False


def is_reparse_point_entry(entry: os.DirEntry[str]) -> bool:
    """Fast reparse-point check using DirEntry's cached WIN32_FIND_DATA stat attributes."""
    try:
        if entry.is_symlink():
            return True
        st = entry.stat(follow_symlinks=False)
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs:
            return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    except OSError:
        return is_reparse_point(entry.path)
    return False


def sanitize_windows_filename(name: str, replacement: str = "_", max_len: int = 120) -> str:
    """Sanitize a filename or folder component for NTFS/exFAT/FAT32 compatibility."""
    cleaned = _ILLEGAL_WIN_CHARS.sub(replacement, name)
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip(" ._")
    if not cleaned:
        cleaned = "Untitled"

    stem, dot, ext = cleaned.partition(".")
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        stem = f"{stem}_file"
        cleaned = f"{stem}{dot}{ext}" if dot else stem

    if len(cleaned) > max_len:
        if dot and len(ext) < 16:
            keep = max(1, max_len - len(ext) - 1)
            cleaned = f"{stem[:keep].rstrip(' ._')}.{ext}"
        else:
            cleaned = cleaned[:max_len].rstrip(" ._")
    return cleaned or "Untitled"


_SECRET_QUERY_RE = re.compile(r"([?&](?:key|api_key|token)=)([^&\s]+)", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """Scrub API keys or tokens from URLs/error strings before logging or persisting."""
    return _SECRET_QUERY_RE.sub(r"\1[REDACTED]", str(text))


def sanitize_rel_path(rel_path: str) -> str:
    """Sanitize a relative path segment-by-segment, blocking drive letters, UNC, NUL, and '..'."""
    if "\x00" in rel_path:
        raise ValueError("Null byte detected in relative path.")
    cleaned = rel_path.replace("/", "\\").strip()
    if cleaned.startswith("\\\\") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(f"Absolute or drive-prefixed path rejected where relative path required: {rel_path!r}")
    parts = [p for p in cleaned.split("\\") if p not in ("", ".")]
    safe_parts: list[str] = []
    for part in parts:
        if part == "..":
            raise ValueError(f"Path traversal component '..' rejected in relative path: {rel_path!r}")
        safe_parts.append(sanitize_windows_filename(part, max_len=120))
    return "\\".join(safe_parts)


def join_rel_path(root: str | Path, rel_path: str | Path) -> str:
    """Join a canonical DB relative path (using '/' or '\\\\') onto ``root`` natively on any OS."""
    root_s = os.fspath(root)
    rel_s = os.fspath(rel_path)
    if not rel_s or rel_s in (".", "/", "\\"):
        return root_s
    parts = [p for p in rel_s.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts:
        return root_s
    return os.path.join(root_s, *parts)


def assert_path_within_root(
    candidate: str | Path,
    allowed_root: str | Path,
    *,
    reject_reparse: bool = True,
) -> str:
    """Verify `candidate` resolves strictly inside `allowed_root` with no traversal or reparse escape.

    Returns the normalized clean path (without \\\\?\\ prefix) if valid; raises ValueError otherwise.
    """
    raw_cand = os.fspath(candidate)
    raw_root = os.fspath(allowed_root)
    if "\x00" in raw_cand or "\x00" in raw_root:
        raise ValueError("Null byte detected in filesystem path.")

    cand_clean = os.path.abspath(strip_long_path(raw_cand))
    root_clean = os.path.abspath(strip_long_path(raw_root))

    cand_norm = os.path.normcase(cand_clean)
    root_norm = os.path.normcase(root_clean)
    try:
        common = os.path.commonpath([cand_norm, root_norm])
    except ValueError as exc:
        raise ValueError(f"Path {cand_clean!r} is on a different drive than allowed root {root_clean!r}.") from exc

    if common != root_norm:
        raise ValueError(f"Path boundary violation: {cand_clean!r} escapes root {root_clean!r}.")

    if reject_reparse:
        # Check candidate (if it exists) and existing ancestors up to allowed_root for symlinks/junctions
        curr = cand_clean
        while True:
            if os.path.lexists(to_long_path(curr)) and is_reparse_point(curr):
                raise ValueError(f"Unsafe NTFS junction/symlink reparse point blocked: {curr!r}")
            if os.path.normcase(curr.rstrip("\\/")) == root_norm.rstrip("\\/"):
                break
            parent = os.path.dirname(curr)
            if not parent or parent == curr:
                break
            curr = parent

    return cand_clean
