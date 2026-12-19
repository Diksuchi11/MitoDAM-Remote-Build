"""Optional Read-Only Deleted File Recovery Engine (Pre-Scan Safety Workflow).

Strictly non-destructive:
  - NEVER writes into the scanned source folder or mutates source sectors in-place.
  - Writes recovered copies strictly into a user-confirmed dedicated output folder.
  - Multi-layer local recovery:
      1. Windows `$Recycle.Bin` forensic `$I*` / `$R*` metadata & payload extraction (Win7 v1 + Win10/11 v2)
      2. Orphaned `.Trash` / `.Trashes` and `chkdsk` `FOUND.xxx` (`*.chk`) magic-signature recovery
      3. Opt-in read-only raw signature carving (JPEG / PNG / PDF) when elevated on a drive or given a raw image
  - Explicitly surfaces honest physical limits (SSD TRIM, overwritten sectors, fragmentation, admin requirement).
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import io
import json
import os
import shutil
import struct
import sys
import threading
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable

from mitodam.config import categorize_extension
from mitodam.platform.win32_paths import sanitize_windows_filename, to_long_path

_WIN32_EPOCH_OFFSET_SEC = 11644473600

HONEST_RECOVERY_LIMITATIONS: tuple[str, ...] = (
    "SSD TRIM / NVMe garbage collection permanently erases freed blocks once TRIM runs — no software can recover TRIMmed sectors.",
    "Files whose disk sectors were already overwritten by newer data cannot be recovered.",
    "Deep raw signature carving recovers contiguous files (JPEG/PNG/PDF); heavily fragmented files may be partial or unreadable.",
    "Always write recovered files to a separate drive or folder so you do not overwrite unallocated space on the source drive.",
)

# Magic header identification for orphaned `*.chk` fragments
_MAGIC_SIGNATURES: tuple[tuple[bytes, int, str], ...] = (
    (b"\xff\xd8\xff", 0, ".jpg"),
    (b"\x89PNG\r\n\x1a\n", 0, ".png"),
    (b"%PDF-", 0, ".pdf"),
    (b"GIF89a", 0, ".gif"),
    (b"GIF87a", 0, ".gif"),
    (b"BM", 0, ".bmp"),
    (b"II*\x00", 0, ".tif"),
    (b"MM\x00*", 0, ".tif"),
    (b"ftyp", 4, ".mp4"),
    (b"\x1a\x45\xdf\xa3", 0, ".mkv"),
)


@dataclass(slots=True)
class RecycleBinMeta:
    """Parsed Windows `$I*` Recycle Bin metadata header."""

    version: int
    original_size: int
    deleted_utc: str | None
    original_path: str


@dataclass(slots=True)
class RecoveredFileRecord:
    source_layer: str      # "RECYCLE_BIN" | "FRAGMENT_TRASH" | "RAW_CARVED"
    original_hint: str
    recovered_path: str
    size_bytes: int
    category: str
    deleted_utc: str | None = None
    # R1 quality rating (week1-plan §3.3): BEST | POOR | UNKNOWN.
    # BEST = Recycle Bin file whose copied size equals the $I
    # original_size AND which opens/validates as its type.
    # POOR = fragment or carved file, or size mismatch, or fails to open.
    # UNKNOWN = could not be validated (no validator for the type).
    # "Cannot be retrieved" is NOT a per-file label — it stays as the
    # up-front honest limitation (TRIM / overwritten sectors).
    quality: str = "UNKNOWN"
    quality_reason: str = ""
    expected_size_bytes: int | None = None
    size_match: bool | None = None
    validated: bool = False
    # Phase C: calibrated quality evidence.
    footer_intact: bool = False
    width: int | None = None
    height: int | None = None
    sha256: str = ""
    duplicate_of_known: bool = False


@dataclass(slots=True)
class RecoverySummary:
    source_target: str
    output_dir: str
    total_recovered_files: int
    total_recovered_bytes: int
    by_source: dict[str, int] = field(default_factory=dict)
    by_category: dict[str, int] = field(default_factory=dict)
    records: list[RecoveredFileRecord] = field(default_factory=list)
    raw_scan_attempted: bool = False
    raw_scan_note: str = ""
    honest_limitations: tuple[str, ...] = HONEST_RECOVERY_LIMITATIONS
    cancelled: bool = False
    elapsed_seconds: float = 0.0
    errors_count: int = 0
    # RU (Build 2, week1-plan R4-R6): time-box / resume state.
    # truncated=True means the scan stopped before the whole drive was
    # read (time-box expired, cancelled, or MB cap hit) — partial
    # results are kept and resume continues from checkpoint_path.
    truncated: bool = False
    scanned_bytes: int = 0
    total_bytes: int | None = None
    checkpoint_path: str | None = None
    skipped_counts: dict[str, int] = field(default_factory=dict)
    safety_warnings: tuple[str, ...] = ()
    health_breakdown: dict[str, int] = field(default_factory=dict)


@dataclass
class CarveConfig:
    """Raw-carve limits (week1-plan R3-R4, Build 2 RU).

    ``max_scan_bytes=None`` = whole stream/volume (the old 128 MB cap
    is gone — the time-box replaces it). ``deadline_seconds=None`` =
    no time limit. ``resume_offset`` restarts reading at a checkpoint
    offset instead of byte 0. ``total_bytes`` is the volume / raw-image
    size, used only for honest progress (``bytes_scanned /
    total_bytes``); when unknown, progress reports bytes scanned and
    never a fake percentage.
    """

    max_scan_bytes: int | None = None
    max_file_bytes: int = 100 * 1024 * 1024
    max_carved_files: int | None = None
    deadline_seconds: float | None = None
    resume_offset: int = 0
    total_bytes: int | None = None
    checkpoint_path: str | Path | None = None


class CarveResult(list):  # type: ignore[type-arg]
    """The carved records (a list) plus scan-completeness state."""

    truncated: bool = False
    bytes_scanned: int = 0
    skipped_counts: dict[str, int] = {}


def write_carve_checkpoint(path: str | Path, *, last_offset: int, bytes_scanned: int, carved_count: int) -> None:
    """Write a resume checkpoint (JSON) — R4. Never raises: a failed
    checkpoint write must not lose the partial results already carved."""
    try:
        payload = {
            "last_offset": int(last_offset),
            "bytes_scanned": int(bytes_scanned),
            "carved_count": int(carved_count),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def read_carve_checkpoint(path: str | Path) -> dict[str, int] | None:
    """Read a resume checkpoint, or None if missing / corrupt."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("last_offset"), int):
            return {"last_offset": int(data["last_offset"])}
    except (OSError, ValueError, TypeError):
        pass
    return None


RecoveryProgressCallback = Callable[[int, int, str], None]


def _filetime_to_iso(ticks_100ns: int) -> str | None:
    if ticks_100ns <= 0:
        return None
    unix_sec = (ticks_100ns / 10_000_000.0) - _WIN32_EPOCH_OFFSET_SEC
    if unix_sec < 631152000 or unix_sec > 4102444800:  # 1990 .. 2100 sanity guard
        return None
    try:
        return datetime.fromtimestamp(unix_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return None


def parse_windows_recycle_i_file(path: str | Path) -> RecycleBinMeta | None:
    """Parse a Windows `$I*` Recycle Bin metadata file (Vista/7 v1 & Win10/11 v2)."""
    try:
        with open(to_long_path(path), "rb") as fh:
            raw = fh.read(4096)
    except OSError:
        return None
    if len(raw) < 28:
        return None

    version, orig_size, del_ft = struct.unpack_from("<QQQ", raw, 0)
    del_iso = _filetime_to_iso(del_ft)
    orig_path = ""
    if version == 2 and len(raw) >= 30:
        char_len = struct.unpack_from("<I", raw, 24)[0]
        byte_len = min(len(raw) - 28, int(char_len) * 2)
        orig_path = raw[28 : 28 + byte_len].decode("utf-16-le", errors="ignore").rstrip("\x00")
    elif version == 1:
        orig_path = raw[24:544].decode("utf-16-le", errors="ignore").split("\x00", 1)[0]
    else:
        return None

    return RecycleBinMeta(
        version=int(version),
        original_size=int(orig_size),
        deleted_utc=del_iso,
        original_path=orig_path.strip(),
    )


def identify_magic_extension(path: str | Path) -> str | None:
    """Identify common media/document file type from leading magic header bytes (for `*.chk` recovery)."""
    try:
        with open(to_long_path(path), "rb") as fh:
            head = fh.read(64)
    except OSError:
        return None
    if len(head) < 8:
        return None

    if head[:4] == b"RIFF" and len(head) >= 12:
        if head[8:12] == b"WEBP":
            return ".webp"
        if head[8:12] == b"AVI ":
            return ".avi"
        if head[8:12] == b"WAVE":
            return ".wav"

    if head.startswith(b"PK\x03\x04"):
        # Distinguish Office OOXML (.docx/.xlsx/.pptx) vs generic .zip
        try:
            with zipfile.ZipFile(to_long_path(path), "r") as zf:
                names = set(zf.namelist())
                if "word/document.xml" in names:
                    return ".docx"
                if "xl/workbook.xml" in names:
                    return ".xlsx"
                if "ppt/presentation.xml" in names:
                    return ".pptx"
        except Exception:
            pass
        return ".zip"

    for sig, offset, ext in _MAGIC_SIGNATURES:
        if len(head) >= offset + len(sig) and head[offset : offset + len(sig)] == sig:
            return ext
    return None



def inspect_image_payload(data: bytes) -> tuple[str, int | None, int | None, str]:
    """Classify image bytes: complete | partial | invalid (Phase C).

    Full decode (not verify()) — a truncated/fragmented JPEG passes
    verify() but fails load(), which is exactly the BEST vs POOR line.
    Header parses + dimensions known but decode incomplete = partial
    (kept, rated POOR). Header invalid = invalid (false signature).
    """
    try:
        from PIL import Image
    except ImportError:
        return "invalid", None, None, "Pillow not installed"
    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            img.load()
        return "complete", int(w), int(h), "full decode ok"
    except Exception as exc:  # noqa: BLE001
        try:
            with Image.open(io.BytesIO(data)) as img:
                w, h = img.size
            if w > 0 and h > 0:
                return "partial", int(w), int(h), f"header ok, decode incomplete: {exc}"
        except Exception:
            pass
        return "invalid", None, None, f"invalid image header: {exc}"


def parse_ftyp_container(buf: bytes | bytearray, start: int) -> tuple[str, int, str] | None:
    """Parse an ISO-BMFF (MP4/MOV/HEIC) container at ``start`` (Phase C).

    Returns (extension, end_offset, brand) when a complete box walk
    ends cleanly, ("incomplete", -1, brand) when more data could
    complete it, or None when this is not a plausible container.
    Box sizes are bounds-checked against the buffer — never reads
    beyond available data.
    """
    n = len(buf)
    if start < 0 or start + 16 > n or bytes(buf[start + 4:start + 8]) != b"ftyp":
        return None
    brand = bytes(buf[start + 8:start + 12])
    heic_brands = {b"heic", b"heix", b"heim", b"heis", b"mif1", b"mif2", b"msf1", b"avif"}
    if brand in heic_brands:
        ext = ".heic" if brand != b"avif" else ".avif"
    elif brand == b"qt  ":
        ext = ".mov"
    elif brand[:3] in (b"iso", b"mp4", b"avc", b"dash") or brand in (b"M4V ", b"M4A ", b"3gp4", b"3gp5"):
        ext = ".mp4"
    else:
        return None
    pos = start
    boxes = 0
    saw_payload_box = False
    while pos + 8 <= n:
        size = struct.unpack_from(">I", buf, pos)[0]
        btype = bytes(buf[pos + 4:pos + 8])
        header = 8
        if size == 1:  # 64-bit largesize
            if pos + 16 > n:
                return ("incomplete", -1, brand.decode("latin1"))
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            header = 16
        elif size == 0:  # extends to EOF: end unknowable while streaming
            return ("incomplete", -1, brand.decode("latin1"))
        if size < header or size > 4 * 1024 * 1024 * 1024:
            return None if boxes == 0 else (ext, pos, brand.decode("latin1")) if saw_payload_box else None
        if pos + size > n:
            return ("incomplete", -1, brand.decode("latin1"))
        if btype in (b"mdat", b"moov", b"meta", b"free", b"wide"):
            saw_payload_box = saw_payload_box or btype in (b"mdat", b"moov", b"meta")
        boxes += 1
        pos += size
        if boxes >= 2 and saw_payload_box:
            # Peek: next box header plausible? If not, container ended.
            if pos + 8 > n:
                return ("incomplete", -1, brand.decode("latin1"))
            nsize = struct.unpack_from(">I", buf, pos)[0]
            ntype = bytes(buf[pos + 4:pos + 8])
            known = {b"ftyp", b"mdat", b"moov", b"meta", b"free", b"skip", b"wide",
                     b"pdin", b"mvhd", b"trak", b"udta", b"uuid", b"styp", b"sidx", b"moof", b"mfra"}
            if nsize < 8 or ntype not in known:
                return (ext, pos, brand.decode("latin1"))
    if boxes >= 2 and saw_payload_box:
        return (ext, pos, brand.decode("latin1"))
    return ("incomplete", -1, brand.decode("latin1"))


def validate_recovered_file(path: str | Path, category: str) -> tuple[bool, str]:
    """Validate a recovered file opens as its claimed type (R2, week1-plan).

    Returns ``(validated, reason)``. Pillow ``verify()`` does not fully
    decode, so this is cheap. Failures are recorded, never silently
    dropped. A type with no validator returns ``(False, "no validator …")``
    so the caller can mark it UNKNOWN instead of POOR.
    """
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        return False, f"cannot stat recovered file: {exc}"
    if size <= 0:
        return False, "recovered file is empty (0 bytes)"
    ext = p.suffix.lower()
    cat = (category or "").upper()
    if ext in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp") or cat == "PHOTO":
        try:
            from PIL import Image
        except ImportError:
            return False, "no validator available: Pillow not installed"
        try:
            with Image.open(to_long_path(p)) as img:
                img.load()
            return True, "opens, verifies and fully decodes as an image"
        except Exception as exc:  # noqa: BLE001 - any decode failure is a Poor signal
            return False, f"image does not open/verify: {exc}"
    if ext == ".pdf":
        try:
            with open(to_long_path(p), "rb") as fh:
                head = fh.read(8)
                fh.seek(0, os.SEEK_END)
                tail_start = max(0, fh.tell() - 2048)
                fh.seek(tail_start)
                tail = fh.read()
            if not head.startswith(b"%PDF-"):
                return False, "missing %PDF- header"
            if b"%%EOF" not in tail:
                return False, "missing %%EOF marker (file may be truncated)"
            return True, "PDF header and %%EOF marker present"
        except OSError as exc:
            return False, f"cannot read recovered file: {exc}"
    if ext in (".mp4", ".mov", ".mkv") or cat == "VIDEO":
        try:
            with open(to_long_path(p), "rb") as fh:
                head = fh.read(64)
            if len(head) >= 8 and head[4:8] == b"ftyp":
                return True, "MP4/MOV ftyp box present"
            if head.startswith(b"\x1a\x45\xdf\xa3"):
                return True, "Matroska EBML header present"
            return False, "no ftyp/EBML header (file may be truncated)"
        except OSError as exc:
            return False, f"cannot read recovered file: {exc}"
    return False, f"no validator for this type ({ext or cat or 'unknown'})"


def derive_recovery_quality(record: RecoveredFileRecord) -> str:
    """Derive the R1 quality rating for a recovered record (deterministic).

    BEST: Recycle Bin file, size matches the $I original_size, and it
    opens/validates. POOR: fragment or carved file, size mismatch, or
    fails to open. UNKNOWN: could not be validated (no validator), or a
    Recycle Bin file that validates but has no expected size to check.
    """
    if not record.validated and record.quality_reason.startswith("no validator"):
        return "UNKNOWN"
    if (
        record.source_layer == "RECYCLE_BIN"
        and record.size_match is True
        and record.validated
    ):
        return "BEST"
    if record.source_layer == "RECYCLE_BIN" and record.size_match is None and record.validated:
        return "UNKNOWN"
    # Phase C calibration: a carved file that fully decodes with an
    # intact footer is byte-complete evidence, not a guess — BEST.
    if record.validated and record.footer_intact:
        return "BEST"
    return "POOR"


def _unique_dest_path(target_dir: Path, desired_name: str) -> Path:
    """Create a collision-safe destination path inside `target_dir`."""
    clean = sanitize_windows_filename(desired_name) or "recovered_file"
    stem, ext = os.path.splitext(clean)
    cand = target_dir / clean
    counter = 1
    while os.path.exists(to_long_path(cand)):
        cand = target_dir / f"{stem}_{counter:03d}{ext}"
        counter += 1
    return cand


def _copy_file_readonly_safe(src: Path, dst: Path) -> int:
    """Stream-copy `src` -> `dst` without touching or altering `src`."""
    os.makedirs(to_long_path(dst.parent), exist_ok=True)
    total = 0
    with open(to_long_path(src), "rb") as fin, open(to_long_path(dst), "wb") as fout:
        while True:
            buf = fin.read(1024 * 1024)
            if not buf:
                break
            fout.write(buf)
            total += len(buf)
    try:
        shutil.copystat(to_long_path(src), to_long_path(dst), follow_symlinks=False)
    except OSError:
        pass
    return total


# (start signature, end marker, extension, bytes to include after the
# end marker, JPEG-only 4th-byte validity set or None)
_CARVE_FORMATS: tuple[tuple[bytes, bytes, str, int, frozenset[int] | None], ...] = (
    (b"\xff\xd8\xff", b"\xff\xd9", ".jpg", 2, frozenset({0xE0, 0xE1, 0xE2, 0xDB, 0xFE, 0xED})),
    (b"\x89PNG\r\n\x1a\n", b"IEND", ".png", 8, None),
    (b"%PDF-", b"%%EOF", ".pdf", 5, None),
)
# Longest start signature — the carry-over tail keeps at least this many
# bytes so a signature straddling a chunk boundary is never missed.
_CARVE_TAIL_KEEP = 16


def carve_signatures_from_stream(
    stream: BinaryIO,
    output_dir: str | Path,
    *,
    max_scan_bytes: int | None = None,
    max_file_bytes: int = 100 * 1024 * 1024,
    max_carved_files: int | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: RecoveryProgressCallback | None = None,
    config: CarveConfig | None = None,
) -> CarveResult:
    """Read-only streaming signature carver for contiguous JPEG, PNG & PDF payloads.

    R3 (Build 2 RU): the old loop searched for end markers inside one
    2 MB chunk only, so a file straddling a chunk boundary — or larger
    than 2 MB — was silently lost. This loop keeps a carry-over tail
    buffer across chunk reads: a file is only saved once its end marker
    is found, however many chunks it spans, up to ``max_file_bytes``
    (default 100 MB). R4: a ``deadline_seconds`` time-box or a cancel
    stops cleanly, writes a resume checkpoint, and returns with
    ``truncated=True``; a later call with ``resume_offset`` from the
    checkpoint continues without re-carving. R6: progress is
    ``bytes_scanned / total_bytes`` when the total is known, never a
    percentage of an MB cap. The old keyword arguments still work and
    override the matching ``CarveConfig`` field.
    """
    cfg = CarveConfig(
        max_scan_bytes=max_scan_bytes if max_scan_bytes is not None else (config.max_scan_bytes if config else None),
        max_file_bytes=max_file_bytes if config is None else config.max_file_bytes,
        max_carved_files=max_carved_files if max_carved_files is not None else (config.max_carved_files if config else None),
        deadline_seconds=config.deadline_seconds if config else None,
        resume_offset=config.resume_offset if config else 0,
        total_bytes=config.total_bytes if config else None,
        checkpoint_path=config.checkpoint_path if config else None,
    )
    # Explicit legacy kwargs win over the config for the two caps.
    if max_scan_bytes is not None:
        cfg.max_scan_bytes = max_scan_bytes
    if max_file_bytes != 100 * 1024 * 1024:
        cfg.max_file_bytes = max_file_bytes
    if max_carved_files is not None:
        cfg.max_carved_files = max_carved_files

    out_root = Path(output_dir)
    result = CarveResult()
    result.skipped_counts = {"oversize": 0, "incomplete_at_eof": 0, "invalid_payload": 0, "partial_kept": 0}
    chunk_size = 2 * 1024 * 1024
    bytes_scanned = 0
    last_emit = 0.0
    file_seq = 0
    deadline = time.monotonic() + cfg.deadline_seconds if cfg.deadline_seconds is not None else None

    def _save_carved(payload: bytes, ext: str, offset_hint: int) -> None:
        nonlocal file_seq
        if len(payload) < 64:
            result.skipped_counts["invalid_payload"] += 1
            return
        footer = True
        width = height = None
        if ext in (".jpg", ".png"):
            status, width, height, _reason = inspect_image_payload(payload)
            if status == "invalid":
                # False signature inside junk/other files — not a photo.
                result.skipped_counts["invalid_payload"] += 1
                return
            if status == "partial":
                footer = False
                result.skipped_counts["partial_kept"] += 1
        file_seq += 1
        os.makedirs(to_long_path(out_root), exist_ok=True)
        fname = f"carved_{file_seq:05d}_off{offset_hint:x}{ext}"
        dst = _unique_dest_path(out_root, fname)
        with open(to_long_path(dst), "wb") as fout:
            fout.write(payload)
        result.append(
            RecoveredFileRecord(
                source_layer="RAW_CARVED",
                original_hint=f"raw_offset:0x{offset_hint:x}",
                recovered_path=str(dst),
                size_bytes=len(payload),
                category=categorize_extension(ext).value,
                footer_intact=footer,
                width=width,
                height=height,
            )
        )

    def _emit_progress() -> None:
        nonlocal last_emit
        if not progress_callback:
            return
        now = time.monotonic()
        if now - last_emit < 0.15:
            return
        last_emit = now
        denom = cfg.total_bytes if cfg.total_bytes else cfg.max_scan_bytes
        if denom:
            pct = min(98, 65 + int(32 * (bytes_scanned / max(1, denom))))
        else:
            pct = 65  # total unknown: never a fake percentage
        progress_callback(
            pct,
            100,
            f"Deep raw signature carving ({bytes_scanned // (1024 * 1024):,} MB scanned · {len(result):,} carved)…",
        )

    # Resume: skip to the checkpoint offset (the start of the
    # unprocessed tail — files whose end marker had not been found yet
    # were never saved, so resuming here cannot double-carve them).
    if cfg.resume_offset > 0:
        try:
            stream.seek(cfg.resume_offset)
            bytes_scanned = cfg.resume_offset
        except (OSError, ValueError):
            bytes_scanned = 0

    buf = bytearray()
    buf_base = bytes_scanned  # absolute offset of buf[0]
    stream_ended = False
    truncated = False

    while True:
        if cancel_event and cancel_event.is_set():
            truncated = True
            break
        if deadline is not None and time.monotonic() >= deadline:
            truncated = True
            break
        if cfg.max_carved_files is not None and len(result) >= cfg.max_carved_files:
            truncated = True
            break
        limit_reached = cfg.max_scan_bytes is not None and bytes_scanned >= cfg.max_scan_bytes
        if not stream_ended and not limit_reached:
            to_read = chunk_size
            if cfg.max_scan_bytes is not None:
                to_read = min(to_read, cfg.max_scan_bytes - bytes_scanned)
            data = stream.read(to_read)
            if not data:
                stream_ended = True
            else:
                buf += data
                bytes_scanned += len(data)
                _emit_progress()

        # Drain complete files out of the buffer.
        pos = 0
        need_more_data = False
        while True:
            if cfg.max_carved_files is not None and len(result) >= cfg.max_carved_files:
                truncated = True
                break
            # Earliest start signature at or after pos, any format.
            best: tuple[int, tuple[bytes, bytes, str, int, frozenset[int] | None]] | None = None
            for fmt in _CARVE_FORMATS:
                idx = bytes(buf).find(fmt[0], pos)
                if idx >= 0 and (best is None or idx < best[0]):
                    best = (idx, fmt)
            # Phase C: ISO-BMFF (MP4/MOV/HEIC) candidates compete by offset.
            ftyp_idx = bytes(buf).find(b"ftyp", pos + 4)
            if ftyp_idx >= 4 and (best is None or ftyp_idx - 4 < best[0]):
                cstart = ftyp_idx - 4
                parsed = parse_ftyp_container(buf, cstart)
                if parsed is None:
                    pos = ftyp_idx + 4
                    continue
                fext, fend, _brand = parsed
                if fext == "incomplete":
                    if stream_ended:
                        # Box walk ran past EOF: truncated container, count it.
                        result.skipped_counts["incomplete_at_eof"] += 1
                        pos = ftyp_idx + 4
                        continue
                    if len(buf) - cstart > cfg.max_file_bytes:
                        result.skipped_counts["oversize"] += 1
                        pos = ftyp_idx + 4
                        continue
                    del buf[:cstart]
                    buf_base += cstart
                    need_more_data = True
                    break
                if fend - cstart > cfg.max_file_bytes:
                    result.skipped_counts["oversize"] += 1
                    pos = ftyp_idx + 4
                    continue
                _save_carved(bytes(buf[cstart:fend]), fext, buf_base + cstart)
                pos = fend
                continue
            if best is None:
                # No start in the buffer: keep a tail so a signature
                # straddling the next chunk boundary is not missed.
                keep_from = max(pos, len(buf) - _CARVE_TAIL_KEEP)
                del buf[:keep_from]
                buf_base += keep_from
                break
            start, (_sig, end_marker, ext, end_extra, valid_4th) = best
            if valid_4th is not None:
                if start + 4 > len(buf) or buf[start + 3] not in valid_4th:
                    pos = start + 3
                    continue
            end = bytes(buf).find(end_marker, start + len(_sig))
            if end < 0:
                if stream_ended:
                    result.skipped_counts["incomplete_at_eof"] += 1
                    buf_base += len(buf)
                    del buf[:]
                    break
                if len(buf) - start > cfg.max_file_bytes:
                    result.skipped_counts["oversize"] += 1
                    pos = start + len(_sig)
                    continue
                # End marker not in the buffer yet — keep from the start
                # and read more data.
                del buf[:start]
                buf_base += start
                need_more_data = True
                break
            # end_extra counts from the start of the end marker:
            # JPEG \xff\xd9 = 2, PNG IEND + 4-byte CRC = 8, PDF %%EOF = 5.
            payload_end = end + end_extra
            if payload_end - start > cfg.max_file_bytes:
                result.skipped_counts["oversize"] += 1
                pos = start + len(_sig)
                continue
            _save_carved(bytes(buf[start:payload_end]), ext, buf_base + start)
            pos = payload_end

        if truncated:
            break
        if stream_ended and not buf:
            break
        if stream_ended and not need_more_data:
            break
        if limit_reached and not need_more_data:
            truncated = True
            break
        if stream_ended and need_more_data:
            # One more drain pass with no more data coming: incomplete
            # files at EOF are counted, not silently lost.
            continue
        if limit_reached and need_more_data:
            truncated = True
            break

    result.bytes_scanned = bytes_scanned
    result.truncated = truncated
    if cfg.checkpoint_path is not None and truncated:
        write_carve_checkpoint(
            cfg.checkpoint_path,
            last_offset=int(buf_base),
            bytes_scanned=int(bytes_scanned),
            carved_count=len(result),
        )
    return result


def probe_raw_volume_read_access(source_path: str | Path) -> tuple[bool, str]:
    """Check cleanly whether read-only raw volume carving (`\\\\.\\X:`) is permitted."""
    if sys.platform != "win32":
        return False, "Raw Windows volume access is only available on Windows."
    drive, _ = os.path.splitdrive(os.path.abspath(os.fspath(source_path)))
    if not drive:
        return False, "No drive letter associated with this path."
    vol_dev = f"\\\\.\\{drive}"
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    create_file.restype = wt.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wt.HANDLE]
    close_handle.restype = wt.BOOL

    handle = create_file(vol_dev, 0x80000000, 0x01 | 0x02 | 0x04, None, 3, 0, None)
    invalid = ctypes.c_void_p(-1).value
    if not handle or handle == invalid:
        return False, (
            f"Deep raw sector carving on {drive}\\ requires Administrator privileges. "
            "Recycle Bin ($Recycle.Bin) and orphaned .chk/Trash recovery work normally without elevation."
        )
    close_handle(handle)
    return True, f"Read-only raw volume access ready on {drive}\\"


def _open_raw_volume_readonly(drive: str) -> BinaryIO | None:
    """Open `\\\\.\\X:` strictly READ-ONLY using Win32 CreateFileW -> Python file stream."""
    if sys.platform != "win32" or len(drive) != 2 or drive[1] != ":":
        return None
    try:
        return open(f"\\\\.\\{drive}", "rb", buffering=0)
    except OSError:
        return None


class DeletedFileRecoveryEngine:
    """Non-destructive pre-scan recovery engine writing strictly into a dedicated output folder."""

    def recover(
        self,
        source_target: str | Path,
        output_dir: str | Path,
        *,
        enable_raw_carving: bool = False,
        raw_scan_limit_mb: int = 128,
        raw_image_path: str | Path | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: RecoveryProgressCallback | None = None,
        # RU (Build 2): time-box replaces the MB cap. None = full drive
        # with no time limit (the legacy MB cap then applies instead).
        time_box_minutes: float | None = 60,
        checkpoint_path: str | Path | None = None,
        resume_offset: int = 0,
    ) -> RecoverySummary:
        """Scan `source_target` read-only and copy recoverable deleted items into `output_dir`.

        A time-box expiry or a cancel stops the raw carve cleanly: the
        summary carries ``truncated=True``, partial results are kept,
        and a checkpoint (``<output>/carve_checkpoint.json`` by default)
        records where to resume from.
        """
        t0 = time.perf_counter()
        src_abs = os.path.normpath(os.path.abspath(os.fspath(source_target)))
        out_abs = os.path.normpath(os.path.abspath(os.fspath(output_dir)))

        if not os.path.exists(to_long_path(src_abs)):
            raise ValueError(f"Source target does not exist: {src_abs}")

        # Strict non-destructive guard: NEVER allow writing recovered output inside the scanned source folder!
        src_norm = os.path.normcase(src_abs)
        out_norm = os.path.normcase(out_abs)
        is_drive_root = (len(src_abs.rstrip("\\/")) == 2 and src_abs[1] == ":") or src_abs in ("/", "\\")
        try:
            inside_source = os.path.commonpath([src_norm, out_norm]) == src_norm
        except ValueError:
            inside_source = False
        if (not is_drive_root) and inside_source:
            raise ValueError(
                "Recovery output folder cannot be inside the scanned source folder — choose a separate output location."
            )

        os.makedirs(to_long_path(out_abs), exist_ok=True)

        records: list[RecoveredFileRecord] = []
        errors_count = 0
        raw_attempted = False
        raw_note = "Deep raw signature carving not enabled (Recycle Bin & orphaned fragment recovery only)."
        carve_truncated = False
        carve_scanned = 0
        carve_total: int | None = None
        carve_skipped: dict[str, int] = {}
        carve_checkpoint = str(checkpoint_path) if checkpoint_path is not None else str(Path(out_abs) / "carve_checkpoint.json")

        def _emit(pct: int, msg: str) -> None:
            if progress_callback is not None:
                progress_callback(max(0, min(100, int(pct))), 100, msg)

        _emit(4, f"Inspecting Recycle Bin & recoverable staging areas for {src_abs}…")

        # Layer 1: Windows `$Recycle.Bin` forensic `$I*` / `$R*` recovery
        rb_recs, rb_errs = self._recover_recycle_bin(
            src_abs=src_abs,
            is_drive_root=is_drive_root,
            out_dir=Path(out_abs) / "RecycleBin",
            cancel_event=cancel_event,
            progress_callback=_emit,
        )
        records.extend(rb_recs)
        errors_count += rb_errs

        if cancel_event and cancel_event.is_set():
            return self._build_summary(
                src_abs, out_abs, records, raw_attempted, raw_note, errors_count, t0, cancelled=True
            )

        # Layer 2: Orphaned `.Trash` / `.Trashes` and `chkdsk` `FOUND.xxx` (`*.chk`) signature recovery
        _emit(38, "Scanning for orphaned .chk fragments & .Trash staging folders…")
        frag_recs, frag_errs = self._recover_orphans_and_trash(
            src_abs=src_abs,
            out_dir=Path(out_abs) / "Fragments_And_Trash",
            cancel_event=cancel_event,
            progress_callback=_emit,
        )
        records.extend(frag_recs)
        errors_count += frag_errs

        if cancel_event and cancel_event.is_set():
            return self._build_summary(
                src_abs, out_abs, records, raw_attempted, raw_note, errors_count, t0, cancelled=True
            )

        # Layer 3: Opt-in read-only raw signature carving (raw image or elevated drive handle)
        if enable_raw_carving or raw_image_path is not None:
            raw_attempted = True
            # RU: the time-box replaces the MB cap (default 60 min).
            # time_box_minutes=None falls back to the legacy MB cap.
            deadline_s = None if time_box_minutes is None else max(0.0, float(time_box_minutes) * 60.0)
            legacy_cap = None if time_box_minutes is not None else max(1, int(raw_scan_limit_mb)) * 1024 * 1024
            # Resume from an existing checkpoint unless the caller gave
            # an explicit offset.
            if resume_offset <= 0:
                ckpt = read_carve_checkpoint(carve_checkpoint)
                if ckpt is not None:
                    resume_offset = int(ckpt["last_offset"])
            carve_cfg = CarveConfig(
                max_scan_bytes=legacy_cap,
                deadline_seconds=deadline_s,
                resume_offset=resume_offset,
                checkpoint_path=carve_checkpoint,
            )
            if raw_image_path is not None:
                _emit(65, "Running read-only raw signature carving (JPEG / PNG / PDF)…")
                try:
                    carve_total = os.path.getsize(to_long_path(raw_image_path))
                    carve_cfg.total_bytes = carve_total
                    with open(to_long_path(raw_image_path), "rb") as raw_fh:
                        carved = carve_signatures_from_stream(
                            raw_fh,
                            Path(out_abs) / "Raw_Carved",
                            cancel_event=cancel_event,
                            progress_callback=progress_callback,
                            config=carve_cfg,
                        )
                    records.extend(carved)
                    carve_truncated = bool(carved.truncated)
                    carve_scanned = int(carved.bytes_scanned)
                    carve_skipped = dict(carved.skipped_counts)
                    raw_note = (
                        f"Raw signature carving {'stopped early (time-box / cancel — resume from checkpoint)' if carve_truncated else 'completed'} "
                        f"({len(carved):,} contiguous files carved, {carve_scanned // (1024 * 1024):,} MB scanned)."
                    )
                except OSError as exc:
                    errors_count += 1
                    raw_note = f"Raw image could not be read: {exc}"
            else:
                drive, _ = os.path.splitdrive(src_abs)
                ok_raw, probe_msg = probe_raw_volume_read_access(src_abs)
                if ok_raw and drive:
                    _emit(65, f"Running read-only raw sector carving on {drive}\\ (time-boxed)…")
                    fh = _open_raw_volume_readonly(drive)
                    if fh is not None:
                        try:
                            carved = carve_signatures_from_stream(
                                fh,
                                Path(out_abs) / "Raw_Carved",
                                cancel_event=cancel_event,
                                progress_callback=progress_callback,
                                config=carve_cfg,
                            )
                            records.extend(carved)
                            carve_truncated = bool(carved.truncated)
                            carve_scanned = int(carved.bytes_scanned)
                            carve_skipped = dict(carved.skipped_counts)
                            raw_note = (
                                f"Read-only raw carving {'stopped early (time-box / cancel — resume from checkpoint)' if carve_truncated else 'completed'} "
                                f"on {drive}\\ ({len(carved):,} files carved, {carve_scanned // (1024 * 1024):,} MB scanned)."
                            )
                        except OSError as exc:
                            errors_count += 1
                            raw_note = f"Raw volume read stopped early: {exc}"
                        finally:
                            fh.close()
                    else:
                        raw_note = probe_msg
                else:
                    raw_note = probe_msg

        if not (cancel_event and cancel_event.is_set()):
            _emit(100, f"Recovery finished — {len(records):,} files recovered safely.")

        return self._build_summary(
            src_abs,
            out_abs,
            records,
            raw_attempted,
            raw_note,
            errors_count,
            t0,
            cancelled=bool(cancel_event and cancel_event.is_set()),
            truncated=bool(carve_truncated or (cancel_event and cancel_event.is_set())),
            scanned_bytes=carve_scanned,
            total_bytes=carve_total,
            checkpoint_path=carve_checkpoint if raw_attempted else None,
            skipped_counts=carve_skipped,
        )

    def _recover_recycle_bin(
        self,
        *,
        src_abs: str,
        is_drive_root: bool,
        out_dir: Path,
        cancel_event: threading.Event | None,
        progress_callback: Callable[[int, str], None],
    ) -> tuple[list[RecoveredFileRecord], int]:
        records: list[RecoveredFileRecord] = []
        errors = 0

        # Candidate `$Recycle.Bin` roots: local inside `src_abs` (for drive root or synthetic tests) + host drive's `$Recycle.Bin`
        rb_roots: list[str] = []
        local_rb = os.path.join(src_abs, "$Recycle.Bin")
        if os.path.isdir(to_long_path(local_rb)):
            rb_roots.append(local_rb)

        drive, _ = os.path.splitdrive(src_abs)
        if drive:
            host_rb = os.path.join(drive + "\\", "$Recycle.Bin")
            if os.path.isdir(to_long_path(host_rb)) and all(
                os.path.normcase(host_rb) != os.path.normcase(x) for x in rb_roots
            ):
                rb_roots.append(host_rb)

        scope_prefix = os.path.normcase(src_abs.rstrip("\\/") + "\\")
        pairs: list[tuple[Path, Path, RecycleBinMeta | None]] = []

        for rb_root in rb_roots:
            # Walk SID subdirectories inside `$Recycle.Bin` (and direct root if synthetic test layout)
            scan_dirs = [rb_root]
            try:
                with os.scandir(to_long_path(rb_root)) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False):
                            scan_dirs.append(e.path)
            except OSError:
                continue

            for sdir in scan_dirs:
                if cancel_event and cancel_event.is_set():
                    return records, errors
                try:
                    entries = list(os.scandir(to_long_path(sdir)))
                except OSError:
                    continue
                by_lower = {e.name.lower(): e for e in entries}
                for e in entries:
                    if not e.name.upper().startswith("$I") or not e.is_file(follow_symlinks=False):
                        continue
                    r_name = "$r" + e.name[2:].lower()
                    r_entry = by_lower.get(r_name)
                    if r_entry is None:
                        continue
                    meta = parse_windows_recycle_i_file(e.path)
                    # When scoped to a specific folder (not full drive root), match items originally from that folder
                    # (or items inside a local test `$Recycle.Bin` placed directly under `src_abs`)
                    is_local_rb = os.path.normcase(rb_root) == os.path.normcase(local_rb)
                    if not is_drive_root and not is_local_rb:
                        if meta is None or not meta.original_path:
                            continue
                        orig_norm = os.path.normcase(os.path.normpath(meta.original_path))
                        if not orig_norm.startswith(scope_prefix):
                            continue
                    pairs.append((Path(e.path), Path(r_entry.path), meta))

        total_pairs = len(pairs)
        for idx, (_i_path, r_path, meta) in enumerate(pairs, start=1):
            if cancel_event and cancel_event.is_set():
                break
            progress_callback(
                6 + int(30 * (idx / max(1, total_pairs))),
                f"Recovering from Recycle Bin ({idx:,} / {total_pairs:,})…",
            )
            orig_hint = meta.original_path if (meta and meta.original_path) else r_path.name
            del_utc = meta.deleted_utc if meta else None

            if os.path.isfile(to_long_path(r_path)):
                base_name = os.path.basename(orig_hint) if orig_hint else r_path.name
                if not os.path.splitext(base_name)[1] and os.path.splitext(r_path.name)[1]:
                    base_name += os.path.splitext(r_path.name)[1]
                try:
                    dst = _unique_dest_path(out_dir, base_name)
                    copied = _copy_file_readonly_safe(r_path, dst)
                    ext = os.path.splitext(dst.name)[1].lower()
                    records.append(
                        RecoveredFileRecord(
                            source_layer="RECYCLE_BIN",
                            original_hint=orig_hint,
                            recovered_path=str(dst),
                            size_bytes=copied,
                            category=categorize_extension(ext).value,
                            deleted_utc=del_utc,
                            expected_size_bytes=(
                                int(meta.original_size) if meta is not None else None
                            ),
                        )
                    )
                except OSError:
                    errors += 1
            elif os.path.isdir(to_long_path(r_path)):
                # Deleted directory inside Recycle Bin — copy children recursively without mutating source
                folder_label = sanitize_windows_filename(os.path.basename(orig_hint.rstrip("\\/")) or r_path.name)
                sub_target = out_dir / folder_label
                for cur_root, _dirs, files in os.walk(to_long_path(r_path)):
                    if cancel_event and cancel_event.is_set():
                        break
                    for fn in files:
                        src_f = Path(cur_root) / fn
                        try:
                            rel_sub = os.path.relpath(str(src_f), to_long_path(r_path))
                            dst_dir = sub_target / os.path.dirname(rel_sub)
                            dst = _unique_dest_path(dst_dir, fn)
                            copied = _copy_file_readonly_safe(src_f, dst)
                            ext = os.path.splitext(dst.name)[1].lower()
                            records.append(
                                RecoveredFileRecord(
                                    source_layer="RECYCLE_BIN",
                                    original_hint=os.path.join(orig_hint, rel_sub),
                                    recovered_path=str(dst),
                                    size_bytes=copied,
                                    category=categorize_extension(ext).value,
                                    deleted_utc=del_utc,
                                )
                            )
                        except OSError:
                            errors += 1

        return records, errors

    def _recover_orphans_and_trash(
        self,
        *,
        src_abs: str,
        out_dir: Path,
        cancel_event: threading.Event | None,
        progress_callback: Callable[[int, str], None],
    ) -> tuple[list[RecoveredFileRecord], int]:
        records: list[RecoveredFileRecord] = []
        errors = 0

        # Check top-level orphaned folders: FOUND.000..FOUND.009, .Trash, .Trashes, .Trash-1000
        candidate_dirs: list[tuple[str, str]] = []
        try:
            with os.scandir(to_long_path(src_abs)) as it:
                for e in it:
                    if not e.is_dir(follow_symlinks=False):
                        continue
                    low = e.name.lower()
                    if low.startswith("found."):
                        candidate_dirs.append((e.path, "CHK"))
                    elif low in (".trash", ".trashes", ".trash-1000", "_trash"):
                        candidate_dirs.append((e.path, "TRASH"))
        except OSError:
            return records, errors

        total_dirs = len(candidate_dirs)
        for d_idx, (cdir, mode) in enumerate(candidate_dirs, start=1):
            if cancel_event and cancel_event.is_set():
                break
            progress_callback(
                40 + int(22 * (d_idx / max(1, total_dirs))),
                f"Inspecting {os.path.basename(cdir)}…",
            )
            for cur_root, _dirs, files in os.walk(to_long_path(cdir)):
                if cancel_event and cancel_event.is_set():
                    break
                for fn in files:
                    src_f = Path(cur_root) / fn
                    try:
                        if os.path.getsize(to_long_path(src_f)) <= 0:
                            continue
                    except OSError:
                        continue

                    if mode == "CHK":
                        ext = identify_magic_extension(src_f)
                        if not ext:
                            continue
                        stem = os.path.splitext(fn)[0]
                        desired = f"{stem}{ext}"
                    else:
                        ext = os.path.splitext(fn)[1].lower()
                        desired = fn

                    try:
                        dst = _unique_dest_path(out_dir, desired)
                        copied = _copy_file_readonly_safe(src_f, dst)
                        records.append(
                            RecoveredFileRecord(
                                source_layer="FRAGMENT_TRASH",
                                original_hint=str(src_f),
                                recovered_path=str(dst),
                                size_bytes=copied,
                                category=categorize_extension(ext).value,
                            )
                        )
                    except OSError:
                        errors += 1

        return records, errors

    @staticmethod
    def _build_summary(
        src_abs: str,
        out_abs: str,
        records: list[RecoveredFileRecord],
        raw_attempted: bool,
        raw_note: str,
        errors_count: int,
        t0: float,
        *,
        cancelled: bool,
        truncated: bool = False,
        scanned_bytes: int = 0,
        total_bytes: int | None = None,
        checkpoint_path: str | None = None,
        skipped_counts: dict[str, int] | None = None,
    ) -> RecoverySummary:
        by_src: dict[str, int] = defaultdict(int)
        by_cat: dict[str, int] = defaultdict(int)
        health_counts: dict[str, int] = defaultdict(int)
        recovered_bytes = 0
        for rec in records:
            # R1/R2: rate every recovered file before the summary is built,
            # so cancelled/partial runs are rated too. Validation reads the
            # recovered copy only, never the source.
            if rec.expected_size_bytes is not None:
                rec.size_match = int(rec.size_bytes) == int(rec.expected_size_bytes)
            rec.validated, rec.quality_reason = validate_recovered_file(
                rec.recovered_path, rec.category
            )
            rec.quality = derive_recovery_quality(rec)
            by_src[rec.source_layer] += 1
            by_cat[rec.category] += 1
            health_counts[rec.quality] += 1
            recovered_bytes += int(rec.size_bytes)

        safety_warnings: tuple[str, ...] = ()
        try:
            from mitodam.recovery.storage import assess_target_safety

            profile = assess_target_safety(src_abs)
            safety_warnings = tuple(getattr(profile, "warnings", ()) or ())
        except Exception:
            safety_warnings = ()

        return RecoverySummary(
            source_target=src_abs,
            output_dir=out_abs,
            total_recovered_files=len(records),
            total_recovered_bytes=recovered_bytes,
            by_source=dict(by_src),
            by_category=dict(by_cat),
            records=records,
            raw_scan_attempted=raw_attempted,
            raw_scan_note=raw_note,
            honest_limitations=HONEST_RECOVERY_LIMITATIONS,
            cancelled=cancelled,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            errors_count=errors_count,
            # A cancelled scan is incomplete by definition.
            truncated=bool(truncated or cancelled),
            scanned_bytes=int(scanned_bytes),
            total_bytes=total_bytes,
            checkpoint_path=checkpoint_path,
            skipped_counts=dict(skipped_counts or {}),
            safety_warnings=safety_warnings,
            health_breakdown=dict(health_counts),
        )


def merge_recovered_with_scan_roots(
    source_roots: list[str] | tuple[str, ...],
    recovered_dir: str | Path | None,
) -> list[str]:
    """Merge a staged recovery output folder with the user's normal scan roots (deduplicated, order-preserving)."""
    merged: list[str] = []
    seen: set[str] = set()
    for p in list(source_roots) + ([os.fspath(recovered_dir)] if recovered_dir else []):
        if not p:
            continue
        norm = os.path.normpath(os.path.abspath(p))
        key = os.path.normcase(norm)
        if key not in seen:
            seen.add(key)
            merged.append(norm)
    return merged


def hash_file_sha256(path: str | Path) -> str:
    """Streaming SHA-256 of a recovered copy (never the source)."""
    import hashlib

    h = hashlib.sha256()
    with open(to_long_path(path), "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_restore_preview(
    records: list[RecoveredFileRecord],
    destination_dir: str | Path,
    *,
    known_hashes: set[str] | frozenset[str] = frozenset(),
) -> dict:
    """Dry-run restore manifest — ZERO mutation (Phase C).

    Hashes each recovered copy, flags duplicates already in the
    catalog (``known_hashes``) so recovery never re-imports what the
    library already has, plans collision-safe destination names
    without creating anything, and returns a JSON-serialisable
    manifest for preview-before-restore. Nothing is written, moved
    or overwritten; executing the restore is a separate confirmed
    step that must re-check collisions at write time.
    """
    dest = Path(destination_dir)
    planned: set[str] = set()
    entries: list[dict] = []
    counts = {"restore": 0, "skip_duplicate_known": 0, "skip_missing": 0}
    for rec in records:
        src = Path(rec.recovered_path)
        if not src.is_file():
            counts["skip_missing"] += 1
            entries.append({"source": str(src), "action": "skip_missing"})
            continue
        digest = rec.sha256 or hash_file_sha256(src)
        rec.sha256 = digest
        if digest in known_hashes:
            rec.duplicate_of_known = True
            counts["skip_duplicate_known"] += 1
            entries.append({
                "source": str(src), "sha256": digest,
                "action": "skip_duplicate_known", "quality": rec.quality,
            })
            continue
        name = sanitize_windows_filename(src.name) or "recovered_file"
        stem, ext = os.path.splitext(name)
        candidate = name
        counter = 1
        while candidate.lower() in planned or (dest / candidate).exists():
            candidate = f"{stem}_{counter:03d}{ext}"
            counter += 1
        planned.add(candidate.lower())
        counts["restore"] += 1
        entries.append({
            "source": str(src), "sha256": digest, "action": "restore",
            "destination": str(dest / candidate), "size_bytes": rec.size_bytes,
            "quality": rec.quality, "width": rec.width, "height": rec.height,
        })
    return {
        "destination_dir": str(dest),
        "dry_run": True,
        "counts": counts,
        "entries": entries,
        "honest_limitations": list(HONEST_RECOVERY_LIMITATIONS),
    }
