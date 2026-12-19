"""Explicit, opt-in overwrite and read-back verification routines (disabled by default).

Safety invariants:
  - Never executed automatically during scans or extractions.
  - Requires an explicit `WipeConfirmation` containing both the exact canonical target path
    and the mandatory confirmation phrase.
  - Unconditionally refuses live block devices (`\\\\.\\X:`, `\\\\.\\PhysicalDriveN`),
    bare drive roots, and paths inside Windows system directories.
  - Never unlinks/deletes files (`os.remove` is never called); only overwrites an explicit
    byte range in place and performs read-back verification.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from mitodam.platform.win32_paths import to_long_path

from .models import SafetyWarning, WarningSeverity, WipeVerificationResult
from .storage import UnsafeTargetError

logger = logging.getLogger("mitodam.recovery.wipe")

REQUIRED_WIPE_CONFIRMATION_PHRASE = "I UNDERSTAND THIS PERMANENTLY OVERWRITES DATA"

_LIVE_DEVICE_RE = re.compile(r"^\\\\\.\\", re.IGNORECASE)
_PROTECTED_SYSTEM_PREFIXES = (
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
)

SUPPORTED_WIPE_PRESETS: dict[str, tuple[str, ...]] = {
    "zero": ("zero",),
    "ones": ("ones",),
    "random": ("random",),
    "dod_3pass": ("zero", "ones", "random"),
}


@dataclass(frozen=True, slots=True)
class WipeConfirmation:
    """Explicit opt-in authorization token required before any overwrite pass can run."""

    confirm_target_path: str
    confirm_phrase: str


def _validate_wipe_target(target_path: str | Path, confirmation: WipeConfirmation | None) -> Path:
    raw = os.fspath(target_path).strip()
    if _LIVE_DEVICE_RE.match(raw):
        raise UnsafeTargetError(
            "Overwrite verification is unconditionally blocked on live raw volume/device handles. "
            "Use synthetic image files or explicitly targeted regular files only."
        )

    canon = os.path.normpath(os.path.abspath(raw))
    drive, tail = os.path.splitdrive(canon)
    if drive and tail in ("", "\\", "/"):
        raise UnsafeTargetError("Overwrite verification cannot target a bare drive root.")

    p_obj = Path(canon)
    anchor_lower = p_obj.anchor.lower()
    parts_lower = [
        p.lower()
        for p in p_obj.parts
        if p and p.lower() != anchor_lower and p not in ("\\", "/", drive)
    ]
    if parts_lower and parts_lower[0] in _PROTECTED_SYSTEM_PREFIXES:
        raise UnsafeTargetError(f"Overwrite verification refused on protected OS path: {canon}")

    if not os.path.isfile(to_long_path(canon)):
        raise FileNotFoundError(f"Overwrite target file does not exist: {canon}")

    if confirmation is None:
        raise UnsafeTargetError(
            "Overwrite verification is opt-in only and requires an explicit WipeConfirmation token."
        )
    if confirmation.confirm_phrase != REQUIRED_WIPE_CONFIRMATION_PHRASE:
        raise UnsafeTargetError("Invalid WipeConfirmation.confirm_phrase; overwrite aborted.")

    confirm_canon = os.path.normpath(os.path.abspath(confirmation.confirm_target_path))
    if os.path.normcase(confirm_canon) != os.path.normcase(canon):
        raise UnsafeTargetError(
            f"WipeConfirmation.confirm_target_path ({confirm_canon}) does not match target ({canon}); overwrite aborted."
        )

    return Path(canon)


def _hash_range(fh, offset: int, length: int) -> str:
    h = hashlib.sha256()
    fh.seek(offset)
    remaining = length
    while remaining > 0:
        chunk = fh.read(min(65536, remaining))
        if not chunk:
            break
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def verify_opt_in_overwrite(
    target_path: str | Path,
    *,
    confirmation: WipeConfirmation | None,
    preset: str = "zero",
    offset_bytes: int = 0,
    length_bytes: int | None = None,
) -> WipeVerificationResult:
    """Perform an explicitly confirmed overwrite pass sequence on a file range and verify read-back.

    Args:
        target_path: Regular file or synthetic disk image path (never a live volume device).
        confirmation: Mandatory `WipeConfirmation` matching canonical `target_path` and phrase.
        preset: One of `"zero"`, `"ones"`, `"random"`, `"dod_3pass"`.
        offset_bytes: Starting byte offset within the file.
        length_bytes: Number of bytes to overwrite (defaults to remaining file length).
    """
    canon_path = _validate_wipe_target(target_path, confirmation)
    patterns = SUPPORTED_WIPE_PRESETS.get(preset.lower())
    if patterns is None:
        raise ValueError(f"Unsupported wipe preset {preset!r}; choose from {tuple(SUPPORTED_WIPE_PRESETS)}.")

    file_size = os.path.getsize(to_long_path(canon_path))
    if offset_bytes < 0 or offset_bytes > file_size:
        raise ValueError(f"offset_bytes ({offset_bytes}) out of bounds for file size {file_size}")
    actual_len = (file_size - offset_bytes) if length_bytes is None else int(length_bytes)
    if actual_len <= 0 or offset_bytes + actual_len > file_size:
        raise ValueError(
            f"length_bytes ({actual_len}) out of bounds for offset {offset_bytes} and file size {file_size}"
        )

    warnings = (
        SafetyWarning(
            code="SSD_WEAR_LEVELING_WIPE_LIMIT",
            severity=WarningSeverity.WARNING,
            message=(
                "Logical file/range overwrite does not guarantee physical erasure of previous flash pages "
                "on SSD/NVMe drives due to controller wear-leveling, over-provisioning, and copy-on-write."
            ),
            evidence_basis="POLICY",
        ),
    )

    chunk_size = 65536
    with open(to_long_path(canon_path), "r+b") as fh:
        pre_sha = _hash_range(fh, offset_bytes, actual_len)
        expected_final_sha = hashlib.sha256()

        for pass_idx, pat in enumerate(patterns):
            is_final = pass_idx == len(patterns) - 1
            if is_final:
                expected_final_sha = hashlib.sha256()
            fh.seek(offset_bytes)
            remaining = actual_len
            while remaining > 0:
                n = min(chunk_size, remaining)
                if pat == "zero":
                    buf = b"\x00" * n
                elif pat == "ones":
                    buf = b"\xff" * n
                else:
                    buf = os.urandom(n)
                fh.write(buf)
                if is_final:
                    expected_final_sha.update(buf)
                remaining -= n
            fh.flush()
            os.fsync(fh.fileno())

        # Read-back verification from disk
        post_sha = _hash_range(fh, offset_bytes, actual_len)
        final_pat = patterns[-1]
        if final_pat in ("zero", "ones"):
            expected_byte = 0x00 if final_pat == "zero" else 0xFF
            fh.seek(offset_bytes)
            remaining = actual_len
            byte_match = True
            while remaining > 0:
                buf = fh.read(min(chunk_size, remaining))
                if not buf or any(b != expected_byte for b in buf):
                    byte_match = False
                    break
                remaining -= len(buf)
            readback_ok = byte_match and (post_sha == expected_final_sha.hexdigest())
        else:
            readback_ok = (post_sha == expected_final_sha.hexdigest()) and (post_sha != pre_sha)

    result = WipeVerificationResult(
        target_path=str(canon_path),
        offset_bytes=offset_bytes,
        length_bytes=actual_len,
        passes_completed=len(patterns),
        patterns_applied=patterns,
        readback_verified=readback_ok,
        pre_sha256=pre_sha,
        post_sha256=post_sha,
        warnings=warnings,
    )
    logger.info(
        "recovery.wipe target=%s offset=%d length=%d passes=%d verified=%s",
        canon_path,
        offset_bytes,
        actual_len,
        len(patterns),
        readback_ok,
    )
    return result
