"""Module 3: Metadata Extraction, Timestamp Repair & Standardized Renaming Engine."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import re
import struct
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence
from xml.sax.saxutils import escape as _xml_escape

import numpy as np

from mitodam.config import AppSettings, FileCategory
from mitodam.core.handwriting_detector import deep_handwriting_check
from mitodam.core.screenshot_detector import deep_screenshot_check
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.platform.win32_paths import join_rel_path, sanitize_windows_filename, to_long_path
from mitodam.workers.vision_embedder import blob_to_embedding

try:
    import logging as _logging
    import exifread  # type: ignore[import-untyped]
    _logging.getLogger("exifread").setLevel(_logging.CRITICAL)
    HAS_EXIFREAD = True
except ImportError:  # pragma: no cover
    exifread = None
    HAS_EXIFREAD = False

try:
    from PIL import Image
    HAS_PILLOW = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    HAS_PILLOW = False


# Mac HFS+ / QuickTime epoch: 1904-01-01 00:00:00 UTC -> Unix epoch offset
_MAC_EPOCH_OFFSET = 2082844800
_MIN_VALID_YEAR = 1990
_EXT_NORMALIZE: dict[str, str] = {
    ".jpeg": ".jpg",
    ".jpe": ".jpg",
    ".tiff": ".tif",
}

# Compiled filename datetime regexes (ordered from most specific to general)
_FILENAME_DT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # IMG_20230714_182205 / PXL_20230714_182205123 / VID_20230714_182205 / Screenshot_2019-05-14-09-15-00
    re.compile(r"(?<!\d)(20\d{2}|199\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])[_T\-\s.]+([01]\d|2[0-3])[:.\-_]?([0-5]\d)[:.\-_]?([0-5]\d)(?!\d)"),
    # WhatsApp Image 2022-05-01 at 14.30.12
    re.compile(r"(20\d{2}|199\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\s+at\s+([01]?\d|2[0-3])[.:]([0-5]\d)[.:]([0-5]\d)", re.IGNORECASE),
    # Date-only: IMG-20190514-WA0004 / VID-20190514-WA0002 / 2019-05-14
    re.compile(r"(?<!\d)(20\d{2}|199\d)[-_]?(0[1-9]|1[0-2])[-_]?(0[1-9]|[12]\d|3[01])(?!\d)"),
)
_EPOCH_MS_RE = re.compile(r"^(?:received_|fb_|msg_)?(1[0-9]{12})(?!\d)", re.IGNORECASE)
_EPOCH_S_RE = re.compile(r"^(?:received_|fb_|msg_)?(1[0-9]{9})(?!\d)", re.IGNORECASE)

_MONTH_NAME_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_FOLDER_YMD_RE = re.compile(r"(?<!\d)(199\d|20\d{2})[-_.\s]?(0[1-9]|1[0-2])[-_.\s]?(0[1-9]|[12]\d|3[01])(?!\d)")
_FOLDER_YM_RE = re.compile(r"(?<!\d)(199\d|20\d{2})[-_/](0[1-9]|1[0-2])(?:\b|[_-])")
_FOLDER_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[\s_-]+(199\d|20\d{2})\b",
    re.IGNORECASE,
)
_FOLDER_YEAR_MONTH_WORD_RE = re.compile(
    r"\b(199\d|20\d{2})[\s_-]+(?:(0[1-9]|1[0-2])[\s_-]+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_FOLDER_ONLY_YEAR_RE = re.compile(r"^(199\d|20\d{2})$")
_FOLDER_ONLY_MM_RE = re.compile(r"^(0[1-9]|1[0-2])(?:[_\s-]+[A-Za-z]+)?$")


@dataclass(slots=True)
class ExtractedMetadata:
    exif_datetime: str | None = None
    resolved_datetime: str | None = None
    timestamp_source: str = "FILESYSTEM"
    gps_lat: float | None = None
    gps_lon: float | None = None
    camera_model: str | None = None


@dataclass(slots=True)
class MajorityRepairSuggestion:
    file_id: int
    filename: str
    parent_rel_dir: str
    old_datetime: str | None
    old_source: str
    suggested_datetime: str
    reason: str  # "MISSING_EXIF_MAJORITY" | "OUTLIER_DATE_MISMATCH"
    cluster_majority_count: int
    cluster_total_count: int
    suggested_gps_lat: float | None = None
    suggested_gps_lon: float | None = None


@dataclass(slots=True)
class MetadataSummary:
    run_id: int
    processed_files: int
    exif_extracted: int
    video_atoms_extracted: int
    filename_extracted: int
    repaired_visual: int
    repaired_folder: int
    elapsed_seconds: float
    xmp_extracted: int = 0
    folder_date_extracted: int = 0
    repaired_majority: int = 0
    repaired_outliers: int = 0
    handwriting_detected: int = 0


def _is_sane_dt(dt: datetime) -> bool:
    now_upper = datetime.now(timezone.utc) + timedelta(days=2)
    dt_utc = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return _MIN_VALID_YEAR <= dt_utc.year and dt_utc <= now_upper


def _format_utc_iso(dt: datetime) -> str:
    dt_utc = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _parse_exif_dt_string(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = str(raw).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt).replace(tzinfo=timezone.utc)
            if _is_sane_dt(dt):
                return dt
        except ValueError:
            continue
    return None


def _rational_to_float(val: object) -> float:
    if hasattr(val, "num") and hasattr(val, "den"):
        den = getattr(val, "den")
        return float(getattr(val, "num")) / float(den) if den else 0.0
    if isinstance(val, tuple) and len(val) == 2:
        return float(val[0]) / float(val[1]) if val[1] else 0.0
    return float(val)  # type: ignore[arg-type]


def _dms_to_decimal(values: object, ref: str) -> float | None:
    try:
        seq = list(values)  # type: ignore[arg-type]
        if len(seq) != 3:
            return None
        deg = _rational_to_float(seq[0])
        minutes = _rational_to_float(seq[1])
        seconds = _rational_to_float(seq[2])
        dec = deg + (minutes / 60.0) + (seconds / 3600.0)
        if str(ref).strip().upper() in ("S", "W"):
            dec = -abs(dec)
        if -180.0 <= dec <= 180.0:
            return round(dec, 6)
    except Exception:
        return None
    return None


def extract_image_exif_rich(
    path: str | Path,
) -> tuple[str | None, float | None, float | None, str | None, bool, str | None]:
    """Extract (exif_dt, gps_lat, gps_lon, camera_model, has_camera_exif, software_tag)."""
    lp = to_long_path(path)
    exif_dt: datetime | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    camera_model: str | None = None
    has_camera_exif = False
    software_tag: str | None = None

    if HAS_EXIFREAD and exifread is not None:
        try:
            with open(lp, "rb") as fh:
                tags = exifread.process_file(fh, details=False)
            for key in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
                if key in tags:
                    parsed = _parse_exif_dt_string(str(tags[key]))
                    if parsed:
                        exif_dt = parsed
                        break
            if "Image Model" in tags:
                camera_model = str(tags["Image Model"]).strip()[:64] or None
            if "Image Software" in tags:
                software_tag = str(tags["Image Software"]).strip()[:64] or None
            if any(k in tags for k in ("Image Make", "Image Model", "EXIF ExposureTime", "EXIF FNumber", "EXIF LensModel")):
                has_camera_exif = True
            if (
                "GPS GPSLatitude" in tags
                and "GPS GPSLatitudeRef" in tags
                and "GPS GPSLongitude" in tags
                and "GPS GPSLongitudeRef" in tags
            ):
                gps_lat = _dms_to_decimal(tags["GPS GPSLatitude"].values, str(tags["GPS GPSLatitudeRef"]))
                gps_lon = _dms_to_decimal(tags["GPS GPSLongitude"].values, str(tags["GPS GPSLongitudeRef"]))
        except Exception:
            pass

    if (exif_dt is None or not has_camera_exif) and HAS_PILLOW and Image is not None:
        try:
            with Image.open(lp) as img:
                exif = img.getexif()
                if exif:
                    if exif_dt is None:
                        for tag_id in (36867, 36868, 306):
                            raw = exif.get(tag_id)
                            parsed = _parse_exif_dt_string(str(raw) if raw else None)
                            if parsed:
                                exif_dt = parsed
                                break
                    if not camera_model and exif.get(272):
                        camera_model = str(exif.get(272)).strip()[:64] or None
                    if not software_tag and exif.get(305):
                        software_tag = str(exif.get(305)).strip()[:64] or None
                    if exif.get(271) or exif.get(272) or exif.get(33434) or exif.get(33437):
                        has_camera_exif = True
        except Exception:
            pass

    return (
        (_format_utc_iso(exif_dt) if exif_dt else None),
        gps_lat,
        gps_lon,
        camera_model,
        has_camera_exif,
        software_tag,
    )


def extract_image_exif(path: str | Path) -> tuple[str | None, float | None, float | None, str | None]:
    """Extract (exif_datetime_iso, gps_lat, gps_lon, camera_model) via exifread + Pillow fallback."""
    dt, lat, lon, cam, _has_cam, _sw = extract_image_exif_rich(path)
    return dt, lat, lon, cam


def parse_video_creation_time(path: str | Path) -> str | None:
    """Pure-Python ISO-BMFF / QuickTime MP4/MOV binary atom reader for creation timestamps.

    Skips large `mdat` video payloads via seek(), reading multi-GB 4K videos in <1ms
    with zero external ffmpeg/exiftool binaries.
    """
    lp = to_long_path(path)
    try:
        file_size = os.path.getsize(lp)
        if file_size < 16:
            return None
        with open(lp, "rb") as fh:
            return _scan_bmff_boxes(fh, 0, file_size, depth=0)
    except OSError:
        return None


def _scan_bmff_boxes(fh, start: int, end: int, depth: int) -> str | None:
    if depth > 5:
        return None
    pos = start
    mvhd_fallback: str | None = None

    while pos + 8 <= end:
        fh.seek(pos)
        header = fh.read(8)
        if len(header) < 8:
            break
        size, box_type = struct.unpack(">I4s", header)
        hdr_len = 8
        if size == 1:
            ext = fh.read(8)
            if len(ext) < 8:
                break
            size = struct.unpack(">Q", ext)[0]
            hdr_len = 16
        elif size == 0:
            size = end - pos
        if size < hdr_len or pos + size > end:
            break

        payload_start = pos + hdr_len
        payload_end = pos + size

        if box_type == b"mvhd":
            fh.seek(payload_start)
            ver_flags = fh.read(4)
            if len(ver_flags) == 4:
                version = ver_flags[0]
                if version == 0:
                    raw = fh.read(4)
                    if len(raw) == 4:
                        mac_secs = struct.unpack(">I", raw)[0]
                        dt = _mac_secs_to_dt(mac_secs)
                        if dt:
                            mvhd_fallback = _format_utc_iso(dt)
                elif version == 1:
                    raw = fh.read(8)
                    if len(raw) == 8:
                        mac_secs = struct.unpack(">Q", raw)[0]
                        dt = _mac_secs_to_dt(mac_secs)
                        if dt:
                            mvhd_fallback = _format_utc_iso(dt)
        elif box_type in (b"moov", b"udta"):
            found = _scan_bmff_boxes(fh, payload_start, payload_end, depth + 1)
            if found:
                return found
        elif box_type == b"meta":
            # QuickTime/ISO meta box often has a 4-byte fullbox version/flags prefix
            # Look for ISO date strings like '2024-07-14T16:42:09' inside small meta boxes
            if (payload_end - payload_start) <= 256 * 1024:
                fh.seek(payload_start)
                raw_meta = fh.read(payload_end - payload_start)
                m = re.search(
                    rb"(20\d{2}|199\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]([01]\d|2[0-3]):([0-5]\d):([0-5]\d)",
                    raw_meta,
                )
                if m:
                    dt_str = m.group(0).decode("ascii").replace(" ", "T")
                    parsed = _parse_exif_dt_string(dt_str)
                    if parsed:
                        return _format_utc_iso(parsed)

        pos += size

    return mvhd_fallback


def _mac_secs_to_dt(mac_secs: int) -> datetime | None:
    if mac_secs <= _MAC_EPOCH_OFFSET:
        return None
    unix_ts = mac_secs - _MAC_EPOCH_OFFSET
    try:
        dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)
        return dt if _is_sane_dt(dt) else None
    except (OSError, OverflowError, ValueError):
        return None


def parse_filename_datetime(filename: str) -> str | None:
    """Step 3: Extract a sane capture datetime from camera/WhatsApp/screenshot/epoch filenames."""
    for idx, pat in enumerate(_FILENAME_DT_PATTERNS):
        m = pat.search(filename)
        if not m:
            continue
        groups = m.groups()
        try:
            year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
            if idx < 2:
                hour, minute, second = int(groups[3]), int(groups[4]), int(groups[5])
            else:
                hour, minute, second = 12, 0, 0
            dt = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
            if _is_sane_dt(dt):
                return _format_utc_iso(dt)
        except ValueError:
            continue

    stem = os.path.splitext(os.path.basename(filename))[0]
    m_ms = _EPOCH_MS_RE.match(stem)
    if m_ms:
        try:
            dt = datetime.fromtimestamp(int(m_ms.group(1)) / 1000.0, tz=timezone.utc)
            if dt.year >= 2005 and _is_sane_dt(dt):
                return _format_utc_iso(dt)
        except (OSError, OverflowError, ValueError):
            pass

    m_s = _EPOCH_S_RE.match(stem)
    if m_s:
        try:
            dt = datetime.fromtimestamp(int(m_s.group(1)), tz=timezone.utc)
            if dt.year >= 2005 and _is_sane_dt(dt):
                return _format_utc_iso(dt)
        except (OSError, OverflowError, ValueError):
            pass

    return None


def parse_folder_datetime(parent_rel_dir: str) -> str | None:
    """Step 4: Reconstruct date from parent folder names (e.g. `2019-05-14_Haldi`, `2019\\05_May`, `May 2019`)."""
    if not parent_rel_dir:
        return None
    norm = parent_rel_dir.replace("/", "\\").strip("\\")
    if not norm:
        return None
    parts = [p.strip() for p in norm.split("\\") if p.strip()]

    # 1. Check innermost-to-outermost segment for explicit YYYY-MM-DD / YYYYMMDD
    for seg in reversed(parts):
        m = _FOLDER_YMD_RE.search(seg)
        if m:
            try:
                dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 12, 0, 0, tzinfo=timezone.utc)
                if _is_sane_dt(dt):
                    return _format_utc_iso(dt)
            except ValueError:
                pass

    # 2. Check consecutive parent/child pair like `2019\05_May` or `2019\05`
    for i in range(len(parts) - 1, 0, -1):
        m_yr = _FOLDER_ONLY_YEAR_RE.match(parts[i - 1])
        m_mo = _FOLDER_ONLY_MM_RE.match(parts[i])
        if m_yr and m_mo:
            try:
                dt = datetime(int(m_yr.group(1)), int(m_mo.group(1)), 1, 12, 0, 0, tzinfo=timezone.utc)
                if _is_sane_dt(dt):
                    return _format_utc_iso(dt)
            except ValueError:
                pass

    # 3. Check `May 2019` / `2019 May` / `2019-05` inside segments
    for seg in reversed(parts):
        m_my = _FOLDER_MONTH_YEAR_RE.search(seg)
        if m_my:
            mo = _MONTH_NAME_MAP.get(m_my.group(1).lower()[:3], 0)
            if mo:
                dt = datetime(int(m_my.group(2)), mo, 1, 12, 0, 0, tzinfo=timezone.utc)
                if _is_sane_dt(dt):
                    return _format_utc_iso(dt)
        m_ymw = _FOLDER_YEAR_MONTH_WORD_RE.search(seg)
        if m_ymw:
            mo = _MONTH_NAME_MAP.get(m_ymw.group(3).lower()[:3], 0)
            if mo:
                dt = datetime(int(m_ymw.group(1)), mo, 1, 12, 0, 0, tzinfo=timezone.utc)
                if _is_sane_dt(dt):
                    return _format_utc_iso(dt)
        m_ym = _FOLDER_YM_RE.search(seg)
        if m_ym:
            dt = datetime(int(m_ym.group(1)), int(m_ym.group(2)), 1, 12, 0, 0, tzinfo=timezone.utc)
            if _is_sane_dt(dt):
                return _format_utc_iso(dt)

    return None


def _parse_flexible_xmp_dt(raw: str | None) -> str | None:
    """Parse ISO-8601 / XMP date strings (`2019-05-14T18:22:05+05:30`, `2019:05:14 18:22:05Z`)."""
    if not raw:
        return None
    s = raw.strip()
    if len(s) < 10:
        return None
    s = re.sub(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", s)
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        if _is_sane_dt(dt):
            return _format_utc_iso(dt)
    except ValueError:
        parsed = _parse_exif_dt_string(s)
        if parsed:
            return _format_utc_iso(parsed)
    return None


def _parse_xmp_xml_packet(xml_text: str) -> dict[str, object]:
    """Extract DateCreated/CreateDate/DateTimeOriginal, Event, and dc:subject tags from XMP RDF XML."""
    result: dict[str, object] = {"datetime_utc": None, "event_name": None, "tags": []}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return result

    dt_candidates: list[str] = []
    tags: list[str] = []
    event_val: str | None = None

    date_local_names = {"DateCreated", "CreateDate", "DateTimeOriginal"}
    for elem in root.iter():
        local = elem.tag.rsplit("}", 1)[-1]
        for attr_k, attr_v in elem.attrib.items():
            attr_local = attr_k.rsplit("}", 1)[-1]
            if attr_local in date_local_names:
                parsed = _parse_flexible_xmp_dt(attr_v)
                if parsed:
                    dt_candidates.append(parsed)
            elif attr_local == "Event" and attr_v.strip():
                event_val = attr_v.strip()

        if local in date_local_names and elem.text:
            parsed = _parse_flexible_xmp_dt(elem.text)
            if parsed:
                dt_candidates.append(parsed)
        elif local == "Event" and elem.text and elem.text.strip():
            event_val = elem.text.strip()
        elif local == "subject":
            for li in elem.iter():
                if li.tag.rsplit("}", 1)[-1] == "li" and li.text and li.text.strip():
                    tags.append(li.text.strip())

    if dt_candidates:
        result["datetime_utc"] = dt_candidates[0]
    if event_val:
        result["event_name"] = event_val
    result["tags"] = tags
    return result


def extract_xmp_datetime(path: str | Path) -> str | None:
    """Step 2B: Read XMP `DateCreated` / `CreateDate` from sibling `.xmp` sidecar or embedded XMP packet."""
    p = Path(path)
    stem_xmp = p.with_suffix(".xmp")
    full_xmp = Path(f"{os.fspath(p)}.xmp")
    for cand in (full_xmp, stem_xmp) if p.suffix.lower() != ".xmp" else (p,):
        try:
            lp_cand = to_long_path(cand)
            if os.path.isfile(lp_cand):
                with open(lp_cand, "rb") as fh:
                    raw = fh.read(256 * 1024).decode("utf-8", errors="ignore")
                start_i = raw.find("<x:xmpmeta")
                end_i = raw.find("</x:xmpmeta>")
                xml_slice = raw[start_i : end_i + 12] if (start_i >= 0 and end_i > start_i) else raw
                info = _parse_xmp_xml_packet(xml_slice)
                if info["datetime_utc"]:
                    return str(info["datetime_utc"])
        except OSError:
            continue

    # Scan embedded XMP packet inside first 256 KB of JPEG / PNG / DNG / TIFF / PDF / MP4
    try:
        with open(to_long_path(p), "rb") as fh:
            head = fh.read(256 * 1024)
        s_idx = head.find(b"<x:xmpmeta")
        if s_idx >= 0:
            e_idx = head.find(b"</x:xmpmeta>", s_idx)
            if e_idx > s_idx:
                xml_str = head[s_idx : e_idx + 12].decode("utf-8", errors="ignore")
                info = _parse_xmp_xml_packet(xml_str)
                if info["datetime_utc"]:
                    return str(info["datetime_utc"])
    except OSError:
        pass
    return None


def write_portable_xmp_sidecar(
    media_path: str | Path,
    *,
    resolved_datetime_iso: str,
    event_name: str | None = None,
    smart_tags: Sequence[str] = (),
    people_names: Sequence[str] = (),
    gps_lat: float | None = None,
    gps_lon: float | None = None,
    timestamp_source: str | None = None,
    explicit_xmp_path: str | Path | None = None,
) -> str:
    """Write standard open-format Adobe/W3C XMP sidecar for zero-lock-in metadata portability."""
    p = Path(media_path)
    xmp_target = Path(explicit_xmp_path) if explicit_xmp_path else p.with_suffix(".xmp")
    lp = to_long_path(xmp_target)
    os.makedirs(to_long_path(xmp_target.parent), exist_ok=True)

    all_subjects: list[str] = []
    seen_subj: set[str] = set()
    for item in [*smart_tags, *(f"Person:{nm}" for nm in people_names if nm)]:
        clean = str(item).strip()
        if clean and clean.lower() not in seen_subj:
            seen_subj.add(clean.lower())
            all_subjects.append(clean)

    dt_esc = _xml_escape(resolved_datetime_iso)
    attrs = [
        f'xmp:CreateDate="{dt_esc}"',
        f'photoshop:DateCreated="{dt_esc}"',
        f'exif:DateTimeOriginal="{dt_esc}"',
    ]
    if event_name:
        attrs.append(f'Iptc4xmpExt:Event="{_xml_escape(event_name)}"')
    if timestamp_source:
        attrs.append(f'mitodam:TimestampSource="{_xml_escape(timestamp_source)}"')
    if gps_lat is not None and gps_lon is not None:
        attrs.append(f'exif:GPSLatitude="{gps_lat:.6f}"')
        attrs.append(f'exif:GPSLongitude="{gps_lon:.6f}"')

    bag_items = "\n".join(f"          <rdf:li>{_xml_escape(tag)}</rdf:li>" for tag in all_subjects)
    subject_block = (
        "      <dc:subject>\n        <rdf:Bag>\n"
        f"{bag_items}\n"
        "        </rdf:Bag>\n      </dc:subject>\n"
        if bag_items
        else ""
    )

    attr_joined = "\n        ".join(attrs)
    xmp_doc = (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="MitoDAM Open XMP 1.0">\n'
        '  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '    <rdf:Description rdf:about=""\n'
        '        xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n'
        '        xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"\n'
        '        xmlns:exif="http://ns.adobe.com/exif/1.0/"\n'
        '        xmlns:dc="http://purl.org/dc/elements/1.1/"\n'
        '        xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"\n'
        '        xmlns:mitodam="https://mitodam.local/ns/1.0/"\n'
        f'        {attr_joined}>\n'
        f'{subject_block}'
        '    </rdf:Description>\n'
        '  </rdf:RDF>\n'
        '</x:xmpmeta>\n'
        '<?xpacket end="w"?>\n'
    )
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(xmp_doc)
    return str(xmp_target)


def read_portable_xmp_sidecar(xmp_path: str | Path) -> dict[str, object]:
    """Read back `datetime_utc`, `event_name`, and `tags` from a standard `.xmp` sidecar."""
    with open(to_long_path(xmp_path), "rb") as fh:
        raw = fh.read(256 * 1024).decode("utf-8", errors="ignore")
    start_i = raw.find("<x:xmpmeta")
    end_i = raw.find("</x:xmpmeta>")
    xml_slice = raw[start_i : end_i + 12] if (start_i >= 0 and end_i > start_i) else raw
    return _parse_xmp_xml_packet(xml_slice)


if sys.platform == "win32":
    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]

    _k32_ft = ctypes.WinDLL("kernel32", use_last_error=True)
    _CreateFileW_FT = _k32_ft.CreateFileW
    _CreateFileW_FT.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    _CreateFileW_FT.restype = wt.HANDLE
    _SetFileTime = _k32_ft.SetFileTime
    _SetFileTime.argtypes = [wt.HANDLE, ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME)]
    _SetFileTime.restype = wt.BOOL
    _CloseHandle_FT = _k32_ft.CloseHandle
    _CloseHandle_FT.argtypes = [wt.HANDLE]
    _CloseHandle_FT.restype = wt.BOOL


def sync_os_file_timestamps(path: str | Path, resolved_datetime_iso: str | None) -> bool:
    """Sync OS file CreationTime + LastWriteTime so Windows Explorer shows the repaired capture date."""
    dt = _parse_iso_dt(resolved_datetime_iso)
    if dt is None or not _is_sane_dt(dt):
        return False
    lp = to_long_path(path)
    ts_sec = dt.timestamp()
    try:
        os.utime(lp, (ts_sec, ts_sec))
    except OSError:
        return False

    if sys.platform == "win32":
        # Win32 FILETIME is 100-ns intervals since 1601-01-01T00:00:00Z (offset = 11644473600s)
        ft_ticks = int((ts_sec + 11644473600.0) * 10_000_000)
        if ft_ticks > 0:
            ft = _FILETIME(ft_ticks & 0xFFFFFFFF, (ft_ticks >> 32) & 0xFFFFFFFF)
            # FILE_WRITE_ATTRIBUTES = 0x0100
            handle = _CreateFileW_FT(lp, 0x0100, 0x07, None, 3, 0x02000000, None)
            invalid = ctypes.c_void_p(-1).value
            if handle and handle != invalid:
                try:
                    _SetFileTime(handle, ctypes.byref(ft), ctypes.byref(ft), ctypes.byref(ft))
                finally:
                    _CloseHandle_FT(handle)
    return True


def format_standardized_filename(
    resolved_datetime_iso: str | None,
    blake3_hex: str = "",
    extension: str = "",
    used_names_lower: set[str] | None = None,
    *,
    include_milliseconds: bool = False,
    subsec_ms: int | None = None,
    original_filename: str = "",
) -> str:
    """Format photo/video filename to Android-style `YYYYMMDD_HHMMSS.<ext>` or `YYYYMMDD_HHMMSS_mmm.<ext>`."""
    _ = blake3_hex  # Kept optional for backwards signature compatibility; no forced hash suffix
    if include_milliseconds:
        from mitodam.core.date_repair import format_android_filename

        return format_android_filename(
            resolved_datetime_iso,
            extension,
            subsec_ms=subsec_ms,
            original_filename=original_filename,
            used_names_lower=used_names_lower,
        )

    dt = _parse_iso_dt(resolved_datetime_iso)
    stamp = dt.strftime("%Y%m%d_%H%M%S") if dt else "00000000_000000"

    ext_norm = extension.lower()
    if ext_norm and not ext_norm.startswith("."):
        ext_norm = f".{ext_norm}"
    ext_norm = _EXT_NORMALIZE.get(ext_norm, ext_norm)

    base = sanitize_windows_filename(stamp)
    candidate = f"{base}{ext_norm}"
    used = used_names_lower if used_names_lower is not None else set()
    counter = 1
    while candidate.lower() in used:
        candidate = f"{base}_{counter:02d}{ext_norm}"
        counter += 1
    used.add(candidate.lower())
    return candidate


class MetadataEngine:
    """Extracts media metadata, repairs missing timestamps, and prepares standard names."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or AppSettings()
        self._runs = ScanRunRepository(db)

    def process_run_metadata(
        self,
        run_id: int,
        *,
        categories: list[str] | tuple[str, ...] | None = None,
        repair_missing: bool | None = None,
        fast_header_only: bool = False,
        cancel_event: threading.Event | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> MetadataSummary:
        """Extract EXIF/video atoms/filename timestamps, refine screenshots & repair dates.

        When `fast_header_only=True` (used as the lightweight pre-pass before deduplication),
        skips full-image OpenCV screenshot/handwriting pixel decodes and skips rows that already
        hold authentic capture timestamps, emitting time-throttled progress every ~120 ms.
        """
        t0 = time.perf_counter()
        do_repair = self._settings.repair_missing_timestamps if repair_missing is None else repair_missing

        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")
        root_path = run.root_path

        # Phase B memory ceiling: stream rows in keyset pages instead
        # of fetchall()-ing the whole run (~631 B/row measured at 50K
        # rows -> ~301 MB at 500K, ~1.2 GB at 2M). Order, per-row
        # logic and the 250-row flush cadence are unchanged; category
        # upgrades flush only for already-processed file_ids, so the
        # keyset predicate cannot skip or repeat a row.
        _cat_sql = ""
        _cat_params: tuple[object, ...] = ()
        if categories:
            _cat_sql = " AND category IN (%s)" % ",".join("?" for _ in categories)
            _cat_params = tuple(categories)
        with self._db.read_cursor() as cur:
            total = int(cur.execute(
                f"SELECT COUNT(*) FROM files WHERE run_id = ?{_cat_sql}",
                (run_id, *_cat_params),
            ).fetchone()[0])
        exif_cnt = 0
        video_cnt = 0
        xmp_cnt = 0
        fname_cnt = 0
        folder_dt_cnt = 0
        handwriting_cnt = 0
        updates: list[tuple[object, ...]] = []
        screenshot_upgrades: list[tuple[str, str, int]] = []
        handwriting_upgrades: list[tuple[str, str, int]] = []
        last_progress_ts = 0.0

        def _maybe_report(cur_idx: int, *, force: bool = False) -> None:
            nonlocal last_progress_ts
            if progress_callback is None:
                return
            now = time.monotonic()
            if force or (now - last_progress_ts) >= 0.12:
                last_progress_ts = now
                progress_callback(cur_idx, max(1, total))

        if total > 0:
            _maybe_report(0, force=True)

        idx = 0
        _last_file_id = 0
        _PAGE = 2000
        while True:
            if cancel_event and cancel_event.is_set():
                break
            with self._db.read_cursor() as cur:
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, parent_rel_dir, filename, extension, category,
                           width, height, is_screenshot, screenshot_reason, fs_ctime_utc, fs_mtime_utc,
                           exif_datetime, resolved_datetime, timestamp_source
                    FROM files
                    WHERE run_id = ? AND file_id > ?{_cat_sql}
                    ORDER BY file_id ASC
                    LIMIT ?
                    """,
                    (run_id, _last_file_id, *_cat_params, _PAGE),
                ).fetchall()
            if not rows:
                break
            _last_file_id = int(rows[-1]["file_id"])
            for r in rows:
                idx += 1
                if cancel_event and cancel_event.is_set():
                    break
                file_id = int(r["file_id"])
                full_path = join_rel_path(root_path, str(r["rel_path"]))
                filename = str(r["filename"])
                parent_rel = str(r["parent_rel_dir"])
                ext = str(r["extension"]).lower()
                category = str(r["category"])
                existing_src = str(r["timestamp_source"] or "")

                # Strictly protect MANUAL_EDIT timestamps from automatic waterfall overwrite
                if existing_src == "MANUAL_EDIT" and r["resolved_datetime"]:
                    _maybe_report(idx)
                    continue

                # Fast pre-pass optimization: skip files whose authentic header date was already extracted
                if fast_header_only and r["resolved_datetime"] and (
                    r["exif_datetime"] or existing_src in ("EXIF", "VIDEO_ATOM", "XMP", "FILENAME", "FOLDER_DATE")
                ):
                    _maybe_report(idx)
                    continue

                exif_dt: str | None = None
                gps_lat: float | None = None
                gps_lon: float | None = None
                camera_model: str | None = None
                resolved_dt: str | None = None
                source = "FILESYSTEM"

                # Step 1: EXIF:DateTimeOriginal
                if category in (FileCategory.PHOTO.value, FileCategory.SCREENSHOT.value, FileCategory.HANDWRITING.value):
                    exif_dt, gps_lat, gps_lon, camera_model, has_cam_exif, sw_tag = extract_image_exif_rich(full_path)
                    if exif_dt:
                        resolved_dt = exif_dt
                        source = "EXIF"
                        exif_cnt += 1
                    if not fast_header_only:
                        # Camera EXIF veto: downgrade scan-time screenshot
                        # (filename cue) back to PHOTO (v0.3.2).
                        if has_cam_exif and (category == FileCategory.SCREENSHOT.value or int(r["is_screenshot"] or 0)):
                            screenshot_upgrades.append((FileCategory.PHOTO.value, None, file_id))
                            category = FileCategory.PHOTO.value
                        # Deep EXIF + Screen Resolution + UI/Text-Density screenshot refinement vs. Handwriting ink check
                        upgraded_ss = False
                        if category == FileCategory.PHOTO.value and not int(r["is_screenshot"] or 0):
                            is_ss, ss_reason = deep_screenshot_check(
                                full_path,
                                filename=filename,
                                parent_rel_dir=parent_rel,
                                extension=ext,
                                width=r["width"],
                                height=r["height"],
                                has_camera_exif=has_cam_exif,
                                software_tag=sw_tag,
                            )
                            # A generic white-paper PNG with curved diagonal pen strokes can trigger UI_TEXT_DENSITY;
                            # verify whether it is genuinely Handwriting before labeling it a Screenshot!
                            if is_ss and ss_reason == "UI_TEXT_DENSITY":
                                is_hw_override, hw_reason = deep_handwriting_check(
                                    full_path,
                                    filename=filename,
                                    parent_rel_dir=parent_rel,
                                    extension=ext,
                                )
                                if is_hw_override and hw_reason:
                                    handwriting_upgrades.append((FileCategory.HANDWRITING.value, hw_reason, file_id))
                                    handwriting_cnt += 1
                                    is_ss = False
                                    upgraded_ss = True  # Already upgraded to HANDWRITING

                            if is_ss and ss_reason:
                                screenshot_upgrades.append((FileCategory.SCREENSHOT.value, ss_reason, file_id))
                                upgraded_ss = True

                        # Deep local Handwriting detection (paper/whiteboard + curved ink strokes)
                        if category == FileCategory.PHOTO.value and not upgraded_ss and not int(r["is_screenshot"] or 0):
                            is_hw, hw_reason = deep_handwriting_check(
                                full_path,
                                filename=filename,
                                parent_rel_dir=parent_rel,
                                extension=ext,
                            )
                            if is_hw and hw_reason:
                                handwriting_upgrades.append((FileCategory.HANDWRITING.value, hw_reason, file_id))
                                handwriting_cnt += 1
                        elif category == FileCategory.HANDWRITING.value:
                            handwriting_cnt += 1

                # Step 2: QuickTime / MP4 binary atoms (`mvhd`/`creationdate`) & XMP `DateCreated`
                if resolved_dt is None and category == FileCategory.VIDEO.value and ext in {".mp4", ".mov", ".m4v", ".3gp", ".3g2"}:
                    atom_dt = parse_video_creation_time(full_path)
                    if atom_dt:
                        exif_dt = atom_dt
                        resolved_dt = atom_dt
                        source = "VIDEO_ATOM"
                        video_cnt += 1

                if (
                    not fast_header_only
                    and resolved_dt is None
                    and category in (
                        FileCategory.PHOTO.value,
                        FileCategory.SCREENSHOT.value,
                        FileCategory.HANDWRITING.value,
                        FileCategory.VIDEO.value,
                        FileCategory.DOCUMENT.value,
                    )
                ):
                    xmp_dt = extract_xmp_datetime(full_path)
                    if xmp_dt:
                        exif_dt = xmp_dt
                        resolved_dt = xmp_dt
                        source = "XMP"
                        xmp_cnt += 1

                # Step 3: Filename date regex patterns
                if resolved_dt is None:
                    fn_dt = parse_filename_datetime(filename)
                    if fn_dt:
                        resolved_dt = fn_dt
                        source = "FILENAME"
                        fname_cnt += 1

                # Step 4: Parent folder name date patterns
                if resolved_dt is None:
                    fld_dt = parse_folder_datetime(parent_rel)
                    if fld_dt:
                        resolved_dt = fld_dt
                        source = "FOLDER_DATE"
                        folder_dt_cnt += 1

                # Initial fallback before Step 5 (Majority-Cluster & Visual-Neighbor Repair)
                if resolved_dt is None:
                    fs_candidates = [
                        dt for dt in (
                            _parse_iso_dt(r["fs_mtime_utc"]),
                            _parse_iso_dt(r["fs_ctime_utc"]),
                        )
                        if dt is not None and _is_sane_dt(dt)
                    ]
                    if fs_candidates:
                        resolved_dt = _format_utc_iso(min(fs_candidates))
                    else:
                        resolved_dt = r["fs_mtime_utc"] or r["fs_ctime_utc"]
                    source = "FILESYSTEM"

                updates.append((
                    exif_dt,
                    resolved_dt,
                    source,
                    gps_lat,
                    gps_lon,
                    camera_model,
                    file_id,
                ))

                if len(updates) >= 250:
                    self._flush_metadata(updates, screenshot_upgrades, handwriting_upgrades)
                    updates.clear()
                    screenshot_upgrades.clear()
                    handwriting_upgrades.clear()
                _maybe_report(idx)

        if updates or screenshot_upgrades or handwriting_upgrades:
            self._flush_metadata(updates, screenshot_upgrades, handwriting_upgrades)

        repaired_visual = 0
        repaired_folder = 0
        repaired_majority = 0
        repaired_outliers = 0
        if do_repair and not (cancel_event and cancel_event.is_set()):
            maj_suggestions = self.repair_majority_cluster_metadata(run_id, apply_repairs=True)
            repaired_majority = len(maj_suggestions)
            repaired_outliers = sum(1 for s in maj_suggestions if s.reason == "OUTLIER_DATE_MISMATCH")
            repaired_visual, repaired_folder = self.repair_missing_timestamps(run_id)

        if not (cancel_event and cancel_event.is_set()):
            _maybe_report(total, force=True)

        return MetadataSummary(
            run_id=run_id,
            processed_files=total,
            exif_extracted=exif_cnt,
            video_atoms_extracted=video_cnt,
            filename_extracted=fname_cnt,
            repaired_visual=repaired_visual,
            repaired_folder=repaired_folder,
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            xmp_extracted=xmp_cnt,
            folder_date_extracted=folder_dt_cnt,
            repaired_majority=repaired_majority,
            repaired_outliers=repaired_outliers,
            handwriting_detected=handwriting_cnt,
        )

    @staticmethod
    def _hamming_similarity_64(h1: int | None, h2: int | None) -> float:
        if h1 is None or h2 is None:
            return 0.0
        dist = ((int(h1) ^ int(h2)) & ((1 << 64) - 1)).bit_count()
        return max(0.0, 1.0 - (dist / 64.0))

    @staticmethod
    def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r_m = 6_371_008.8
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
        return 2.0 * r_m * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))

    @staticmethod
    def _predict_tight_timestamp(
        ref_dt: datetime,
        target_mtime: datetime | None,
        ref_mtime: datetime | None,
        max_window_minutes: float,
    ) -> str:
        """Anchor predicted timestamp tightly to the nearest reference photo without far drift."""
        if target_mtime is not None and ref_mtime is not None:
            delta_sec = (target_mtime - ref_mtime).total_seconds()
            limit_sec = max(60.0, float(max_window_minutes) * 60.0)
            if abs(delta_sec) <= limit_sec:
                return _format_utc_iso(ref_dt + timedelta(seconds=int(round(delta_sec))))
        return _format_utc_iso(ref_dt)

    def set_manual_timestamp(self, file_id: int, new_datetime_iso: str) -> str:
        """Persist a manual user EXIF/timestamp override (protected from automatic overwrites)."""
        parsed = _parse_iso_dt(new_datetime_iso) or _parse_exif_dt_string(new_datetime_iso)
        if parsed is None:
            raise ValueError(f"Invalid timestamp format: {new_datetime_iso}")
        clean_iso = _format_utc_iso(parsed)
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE files
                SET resolved_datetime = ?, timestamp_source = 'MANUAL_EDIT'
                WHERE file_id = ?
                """,
                (clean_iso, file_id),
            )
        return clean_iso

    def repair_majority_cluster_metadata(
        self,
        run_id: int,
        *,
        apply_repairs: bool = True,
        cluster_window_hours: float = 24.0,
        outlier_divergence_hours: float = 48.0,
        min_majority_count: int = 3,
        min_majority_ratio: float = 0.55,
    ) -> list[MajorityRepairSuggestion]:
        """Detect & repair missing-EXIF or mismatched-date outlier files using majority-cluster consensus.

        Example: If 7 of 10 photos in the same batch/folder/spot share a consistent EXIF/capture window
        (e.g. 2024-07-14 14:00..15:30) while 2 lost EXIF (FILESYSTEM) and 1 carries a wrong clock date
        (e.g. 2016-01-01), suggests and repairs all 3 from the 7-photo majority cluster (plus missing GPS
        centroid when majority shares the same location) while NEVER touching `MANUAL_EDIT` overrides.
        """
        max_win_min = max(1.0, float(self._settings.visual_neighbor_window_minutes))
        gps_limit_m = self._settings.resolved_gps_split_meters
        window_sec = max(3600.0, float(cluster_window_hours) * 3600.0)
        outlier_sec = max(window_sec, float(outlier_divergence_hours) * 3600.0)

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT file_id, parent_rel_dir, filename, resolved_datetime, timestamp_source,
                       fs_mtime_utc, gps_lat, gps_lon
                FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND (is_sidecar = 0 OR paired_master_id IS NULL)
                  AND category IN (?, ?, ?)
                ORDER BY parent_rel_dir ASC, filename ASC, file_id ASC
                """,
                (
                    run_id,
                    FileCategory.PHOTO.value,
                    FileCategory.VIDEO.value,
                    FileCategory.HANDWRITING.value,
                ),
            ).fetchall()

        by_dir: dict[str, list[dict[str, object]]] = defaultdict(list)
        for r in rows:
            by_dir[str(r["parent_rel_dir"] or "")].append(dict(r))

        suggestions: list[MajorityRepairSuggestion] = []
        db_updates: list[tuple[str, float | None, float | None, int]] = []

        authentic_sources = ("MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP", "FILENAME")

        for parent_dir, members in by_dir.items():
            total_in_group = len(members)
            if total_in_group < (min_majority_count + 1):
                continue

            # Collect authentic dated members inside this folder/session
            dated: list[tuple[datetime, dict[str, object]]] = []
            for m in members:
                if str(m.get("timestamp_source") or "") in authentic_sources:
                    dt = _parse_iso_dt(str(m.get("resolved_datetime") or ""))
                    if dt is not None:
                        dated.append((dt, m))

            if len(dated) < min_majority_count:
                continue

            dated.sort(key=lambda pair: pair[0])

            # Sliding-window search for the densest majority consensus cluster within `window_sec`
            best_start = 0
            best_end = 0
            right = 0
            for left in range(len(dated)):
                while right < len(dated) and (dated[right][0] - dated[left][0]).total_seconds() <= window_sec:
                    right += 1
                if (right - left) > (best_end - best_start):
                    best_start, best_end = left, right

            majority_cluster = dated[best_start:best_end]
            maj_cnt = len(majority_cluster)
            if maj_cnt < min_majority_count:
                continue

            # Require genuine majority consensus across the batch (e.g., 7/10 = 70%, 4/6 = 67%, 3/5 = 60%)
            ratio_all = maj_cnt / float(total_in_group)
            ratio_dated = maj_cnt / float(len(dated))
            if ratio_all < min_majority_ratio and not (maj_cnt >= 3 and ratio_dated >= 0.75 and ratio_all >= 0.45):
                continue

            min_maj_dt = majority_cluster[0][0]
            max_maj_dt = majority_cluster[-1][0]
            median_maj_dt = majority_cluster[maj_cnt // 2][0]
            maj_ids = {int(m["file_id"]) for _, m in majority_cluster}  # type: ignore[arg-type]

            # Check if majority cluster also shares a tight GPS spot (for optional GPS backfill)
            maj_gps = [
                (float(m["gps_lat"]), float(m["gps_lon"]))
                for _, m in majority_cluster
                if m.get("gps_lat") is not None and m.get("gps_lon") is not None
            ]
            centroid_lat: float | None = None
            centroid_lon: float | None = None
            if len(maj_gps) >= max(2, int(maj_cnt * 0.6)):
                c_lat = sum(g[0] for g in maj_gps) / len(maj_gps)
                c_lon = sum(g[1] for g in maj_gps) / len(maj_gps)
                if all(self._haversine_meters(c_lat, c_lon, g[0], g[1]) <= max(500.0, gps_limit_m * 5.0) for g in maj_gps):
                    centroid_lat = round(c_lat, 6)
                    centroid_lon = round(c_lon, 6)

            maj_by_name = sorted(majority_cluster, key=lambda pair: str(pair[1].get("filename") or "").lower())

            for m in members:
                fid = int(m["file_id"])  # type: ignore[arg-type]
                if fid in maj_ids:
                    continue
                src = str(m.get("timestamp_source") or "FILESYSTEM")
                # Strictly protect user manual overrides!
                if src == "MANUAL_EDIT":
                    continue

                cur_dt = _parse_iso_dt(str(m.get("resolved_datetime") or ""))
                reason: str | None = None
                if src == "FILESYSTEM" or cur_dt is None:
                    reason = "MISSING_EXIF_MAJORITY"
                else:
                    # Check if this photo's timestamp is a gross outlier (> outlier_divergence_hours from majority window)
                    dist_to_window = 0.0
                    if cur_dt < min_maj_dt:
                        dist_to_window = (min_maj_dt - cur_dt).total_seconds()
                    elif cur_dt > max_maj_dt:
                        dist_to_window = (cur_dt - max_maj_dt).total_seconds()
                    if dist_to_window > outlier_sec:
                        # Respect a photo that explicitly has GPS coordinates from a totally different city/spot
                        if (
                            centroid_lat is not None
                            and centroid_lon is not None
                            and m.get("gps_lat") is not None
                            and m.get("gps_lon") is not None
                        ):
                            gps_gap = self._haversine_meters(
                                centroid_lat,
                                centroid_lon,
                                float(m["gps_lat"]),  # type: ignore[arg-type]
                                float(m["gps_lon"]),  # type: ignore[arg-type]
                            )
                            if gps_gap > max(2000.0, gps_limit_m * 10.0):
                                continue
                        reason = "OUTLIER_DATE_MISMATCH"

                if reason is None:
                    continue

                # Anchor tightly to nearest majority neighbor by filename/mtime, defaulting to cluster median
                t_mtime = _parse_iso_dt(str(m.get("fs_mtime_utc") or ""))
                t_name = str(m.get("filename") or "").lower()
                anchor_dt = median_maj_dt
                anchor_mtime: datetime | None = None
                for adt, am in maj_by_name:
                    if str(am.get("filename") or "").lower() <= t_name:
                        anchor_dt = adt
                        anchor_mtime = _parse_iso_dt(str(am.get("fs_mtime_utc") or ""))

                suggested_iso = self._predict_tight_timestamp(
                    anchor_dt,
                    t_mtime,
                    anchor_mtime,
                    max_win_min,
                )
                sug_lat = centroid_lat if m.get("gps_lat") is None else None
                sug_lon = centroid_lon if m.get("gps_lon") is None else None

                suggestions.append(
                    MajorityRepairSuggestion(
                        file_id=fid,
                        filename=str(m.get("filename") or ""),
                        parent_rel_dir=parent_dir,
                        old_datetime=(str(m["resolved_datetime"]) if m.get("resolved_datetime") else None),
                        old_source=src,
                        suggested_datetime=suggested_iso,
                        reason=reason,
                        cluster_majority_count=maj_cnt,
                        cluster_total_count=total_in_group,
                        suggested_gps_lat=sug_lat,
                        suggested_gps_lon=sug_lon,
                    )
                )
                db_updates.append((suggested_iso, sug_lat, sug_lon, fid))

        if apply_repairs and db_updates:
            with self._db.transaction() as conn:
                conn.executemany(
                    """
                    UPDATE files
                    SET resolved_datetime = ?,
                        timestamp_source = 'REPAIRED_MAJORITY',
                        gps_lat = COALESCE(gps_lat, ?),
                        gps_lon = COALESCE(gps_lon, ?)
                    WHERE file_id = ? AND timestamp_source != 'MANUAL_EDIT'
                    """,
                    db_updates,
                )

        return suggestions

    def repair_missing_timestamps(self, run_id: int) -> tuple[int, int]:
        """Repair FILESYSTEM-only timestamps tightly biased toward nearest visually matched reference."""
        repaired_visual = 0
        repaired_folder = 0
        max_win_min = max(1.0, float(self._settings.visual_neighbor_window_minutes))
        max_folder_span_h = max(0.5, float(self._settings.sibling_repair_max_span_hours))
        gps_radius_m = self._settings.resolved_gps_split_meters

        # Pass A: Exact/Visual duplicate cluster repair (borrow authentic capture date from sibling)
        with self._db.read_cursor() as cur:
            group_rows = cur.execute(
                """
                SELECT file_id, dup_group_id, resolved_datetime, timestamp_source
                FROM files
                WHERE run_id = ? AND dup_group_id IS NOT NULL
                """,
                (run_id,),
            ).fetchall()

        by_group: dict[int, list[dict[str, object]]] = defaultdict(list)
        for r in group_rows:
            by_group[int(r["dup_group_id"])].append(dict(r))

        visual_repairs: list[tuple[str, int]] = []
        repaired_ids: set[int] = set()
        for members in by_group.values():
            authentic = sorted(
                str(m["resolved_datetime"])
                for m in members
                if m["timestamp_source"] in ("MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP", "FILENAME", "FOLDER_DATE")
                and m["resolved_datetime"]
            )
            if not authentic:
                continue
            donor_dt = authentic[0]
            for m in members:
                if m["timestamp_source"] == "FILESYSTEM":
                    fid = int(m["file_id"])  # type: ignore[arg-type]
                    visual_repairs.append((donor_dt, fid))
                    repaired_ids.add(fid)

        # Pass B: Tight visual-neighbor prediction (512-D vision embedding / pHash + GPS proximity)
        with self._db.read_cursor() as cur:
            media_rows = cur.execute(
                """
                SELECT file_id, parent_rel_dir, filename, resolved_datetime, timestamp_source,
                       fs_mtime_utc, gps_lat, gps_lon, phash, vision_embedding
                FROM files
                WHERE run_id = ? AND category IN (?, ?)
                """,
                (run_id, FileCategory.PHOTO.value, FileCategory.VIDEO.value),
            ).fetchall()

        all_media = [dict(r) for r in media_rows]
        del media_rows
        authentic_refs: list[dict[str, object]] = []
        missing_media: list[dict[str, object]] = []
        for m in all_media:
            fid = int(m["file_id"])  # type: ignore[arg-type]
            if fid in repaired_ids:
                # Pass C never reads the embedding; don't retain the
                # 2 KB blob for files no pass will vector-compare.
                m.pop("vision_embedding", None)
                continue
            src = str(m.get("timestamp_source") or "")
            if src in ("MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP", "FILENAME", "FOLDER_DATE", "REPAIRED_VISUAL"):
                dt = _parse_iso_dt(str(m.get("resolved_datetime") or ""))
                if dt is not None:
                    m["_dt"] = dt
                    m["_mtime"] = _parse_iso_dt(str(m.get("fs_mtime_utc") or ""))
                    emb_blob = m.pop("vision_embedding", None)
                    m["_vec"] = blob_to_embedding(emb_blob) if emb_blob else None  # type: ignore[arg-type]
                    authentic_refs.append(m)
            elif src == "FILESYSTEM":
                m["_mtime"] = _parse_iso_dt(str(m.get("fs_mtime_utc") or ""))
                emb_blob = m.pop("vision_embedding", None)
                m["_vec"] = blob_to_embedding(emb_blob) if emb_blob else None  # type: ignore[arg-type]
                missing_media.append(m)

        if missing_media and authentic_refs:
            for target in missing_media:
                t_vec = target["_vec"]
                t_phash = target.get("phash")
                if t_vec is None and t_phash is None:
                    continue
                t_dir = str(target["parent_rel_dir"])
                t_lat = target.get("gps_lat")
                t_lon = target.get("gps_lon")
                t_mtime = target["_mtime"]

                best_score = 0.0
                best_ref: dict[str, object] | None = None
                for ref in authentic_refs:
                    sim = 0.0
                    r_vec = ref["_vec"]
                    if t_vec is not None and r_vec is not None and len(t_vec) == len(r_vec):
                        sim = float(np.dot(t_vec, r_vec))
                    elif t_phash is not None and ref.get("phash") is not None:
                        sim = self._hamming_similarity_64(int(t_phash), int(ref["phash"]))  # type: ignore[arg-type]

                    if sim < 0.72:
                        continue

                    # Bias strongly toward visually matched photos at the same spot / same folder
                    bonus = 0.0
                    if str(ref["parent_rel_dir"]) == t_dir:
                        bonus += 0.06
                    if (
                        t_lat is not None
                        and t_lon is not None
                        and ref.get("gps_lat") is not None
                        and ref.get("gps_lon") is not None
                    ):
                        dist_m = self._haversine_meters(
                            float(t_lat),  # type: ignore[arg-type]
                            float(t_lon),  # type: ignore[arg-type]
                            float(ref["gps_lat"]),  # type: ignore[arg-type]
                            float(ref["gps_lon"]),  # type: ignore[arg-type]
                        )
                        if dist_m <= gps_radius_m:
                            bonus += 0.08
                        elif dist_m > gps_radius_m * 10.0:
                            bonus -= 0.08

                    if t_mtime is not None and ref["_mtime"] is not None:
                        dt_min = abs((t_mtime - ref["_mtime"]).total_seconds()) / 60.0  # type: ignore[operator]
                        if dt_min <= max_win_min:
                            bonus += 0.05

                    score = sim + bonus
                    if score > best_score:
                        best_score = score
                        best_ref = ref

                if best_ref is not None:
                    fid = int(target["file_id"])  # type: ignore[arg-type]
                    pred_iso = self._predict_tight_timestamp(
                        best_ref["_dt"],  # type: ignore[arg-type]
                        t_mtime,          # type: ignore[arg-type]
                        best_ref["_mtime"],  # type: ignore[arg-type]
                        max_win_min,
                    )
                    visual_repairs.append((pred_iso, fid))
                    repaired_ids.add(fid)

        if visual_repairs:
            with self._db.transaction() as conn:
                conn.executemany(
                    """
                    UPDATE files
                    SET resolved_datetime = ?, timestamp_source = 'REPAIRED_VISUAL'
                    WHERE file_id = ? AND timestamp_source != 'MANUAL_EDIT'
                    """,
                    visual_repairs,
                )
            repaired_visual = len(visual_repairs)

        # Pass C: Tight sibling-folder fallback (<= sibling_repair_max_span_hours; biased to nearest sibling!)
        for m in all_media:
            m.pop("vision_embedding", None)
            m.pop("_vec", None)
        by_dir: dict[str, list[dict[str, object]]] = defaultdict(list)
        for m in all_media:
            by_dir[str(m["parent_rel_dir"])].append(m)

        folder_repairs: list[tuple[str, int]] = []
        for members in by_dir.values():
            auth_members: list[tuple[datetime, dict[str, object]]] = []
            for m in members:
                if m.get("timestamp_source") in ("MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP", "FILENAME", "FOLDER_DATE", "REPAIRED_VISUAL"):
                    dt = m.get("_dt") or _parse_iso_dt(str(m.get("resolved_datetime") or ""))
                    if isinstance(dt, datetime):
                        auth_members.append((dt, m))
            if not auth_members:
                continue
            auth_members.sort(key=lambda pair: pair[0])
            span = auth_members[-1][0] - auth_members[0][0]
            if span <= timedelta(hours=max_folder_span_h):
                # Sort members by filename so each undated photo anchors to its closest adjacent neighbor
                ordered_auth_by_name = sorted(auth_members, key=lambda pair: str(pair[1].get("filename") or "").lower())
                for m in members:
                    fid = int(m["file_id"])  # type: ignore[arg-type]
                    if fid in repaired_ids or m.get("timestamp_source") != "FILESYSTEM":
                        continue
                    t_mtime = m.get("_mtime") if "_mtime" in m else _parse_iso_dt(str(m.get("fs_mtime_utc") or ""))
                    t_name = str(m.get("filename") or "").lower()

                    # Prefer closest mtime sibling within tight window; else closest lexicographical filename sibling
                    nearest_dt: datetime | None = None
                    nearest_mtime: datetime | None = None
                    best_mtime_gap = float("inf")
                    if isinstance(t_mtime, datetime):
                        for adt, am in auth_members:
                            amtime = am.get("_mtime") if "_mtime" in am else _parse_iso_dt(str(am.get("fs_mtime_utc") or ""))
                            if isinstance(amtime, datetime):
                                gap_s = abs((t_mtime - amtime).total_seconds())
                                if gap_s <= max_win_min * 60.0 and gap_s < best_mtime_gap:
                                    best_mtime_gap = gap_s
                                    nearest_dt = adt
                                    nearest_mtime = amtime

                    if nearest_dt is None:
                        # Filename adjacency fallback (closest reference by name order)
                        nearest_pair = min(
                            ordered_auth_by_name,
                            key=lambda pair: (
                                0 if str(pair[1].get("filename") or "").lower() <= t_name else 1,
                                abs(len(str(pair[1].get("filename") or "")) - len(t_name)),
                            ),
                        )
                        nearest_dt = nearest_pair[0]
                        nearest_mtime = nearest_pair[1].get("_mtime") if isinstance(nearest_pair[1].get("_mtime"), datetime) else None

                    pred_iso = self._predict_tight_timestamp(
                        nearest_dt,
                        t_mtime if isinstance(t_mtime, datetime) else None,
                        nearest_mtime if isinstance(nearest_mtime, datetime) else None,
                        max_win_min,
                    )
                    folder_repairs.append((pred_iso, fid))

        if folder_repairs:
            with self._db.transaction() as conn:
                conn.executemany(
                    """
                    UPDATE files
                    SET resolved_datetime = ?, timestamp_source = 'REPAIRED_FOLDER'
                    WHERE file_id = ? AND timestamp_source != 'MANUAL_EDIT'
                    """,
                    folder_repairs,
                )
            repaired_folder = len(folder_repairs)

        return repaired_visual, repaired_folder

    def _flush_metadata(
        self,
        updates: list[tuple[object, ...]],
        screenshot_upgrades: list[tuple[str, str, int]] | None = None,
        handwriting_upgrades: list[tuple[str, str, int]] | None = None,
    ) -> None:
        with self._db.transaction() as conn:
            if updates:
                conn.executemany(
                    """
                    UPDATE files
                    SET exif_datetime = COALESCE(?, exif_datetime),
                        resolved_datetime = CASE WHEN timestamp_source = 'MANUAL_EDIT' THEN resolved_datetime ELSE ? END,
                        timestamp_source = CASE WHEN timestamp_source = 'MANUAL_EDIT' THEN timestamp_source ELSE ? END,
                        gps_lat = COALESCE(?, gps_lat),
                        gps_lon = COALESCE(?, gps_lon),
                        camera_model = COALESCE(?, camera_model)
                    WHERE file_id = ?
                    """,
                    updates,
                )
            if screenshot_upgrades:
                conn.executemany(
                    """
                    UPDATE files
                    SET category = ?,
                        is_screenshot = CASE WHEN ? = 'SCREENSHOT' THEN 1 ELSE 0 END,
                        screenshot_reason = ?
                    WHERE file_id = ?
                    """,
                    [(c, c, r, i) for c, r, i in screenshot_upgrades],
                )
            if handwriting_upgrades:
                conn.executemany(
                    """
                    UPDATE files
                    SET category = ?, screenshot_reason = ?
                    WHERE file_id = ?
                    """,
                    handwriting_upgrades,
                )

    def mark_standalone_unknown_metadata(self, run_id: int) -> dict[str, int]:
        """Enforce the strict Honest Unknown guardrail on standalone unconnected media.

        Any PHOTO/VIDEO file that still has only an untrusted ``FILESYSTEM`` mtime
        after EXIF/Video/XMP/Filename/Folder extraction and majority/visual/sibling
        repair has no reliable correlation to anything else — mark it explicitly as
        ``timestamp_source = 'UNKNOWN'`` / ``resolved_datetime = NULL`` instead of
        guessing or inventing a capture date. Likewise populate ``location_source``
        and ``location_label`` (``'Unknown / Not Possible'`` when unlocated).
        """
        from mitodam.core.date_repair import UNKNOWN_STATUS_LABEL
        from mitodam.core.organizer import OfflineGazetteer

        gazetteer = OfflineGazetteer()
        unknown_dates = 0
        unknown_locations = 0
        located_count = 0

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT file_id, timestamp_source, resolved_datetime, gps_lat, gps_lon, location_source
                FROM files
                WHERE run_id = ? AND category IN (?, ?)
                """,
                (run_id, FileCategory.PHOTO.value, FileCategory.VIDEO.value),
            ).fetchall()

        updates: list[tuple[object, ...]] = []
        for r in rows:
            fid = int(r["file_id"])
            ts_src = str(r["timestamp_source"] or "FILESYSTEM")
            res_dt = r["resolved_datetime"]
            lat = r["gps_lat"]
            lon = r["gps_lon"]
            loc_src = str(r["location_source"] or "")

            new_ts_src = ts_src
            new_dt = res_dt
            new_conf = 0.95 if ts_src in ("MANUAL_EDIT", "EXIF") else (
                0.85 if ts_src in ("VIDEO_ATOM", "XMP", "FILENAME") else (
                    0.70 if ts_src in ("REPAIRED_MAJORITY", "REPAIRED_VISUAL", "REPAIRED_FOLDER", "FOLDER_DATE") else 0.0
                )
            )
            if ts_src == "FILESYSTEM" or not res_dt:
                new_ts_src = "UNKNOWN"
                new_dt = None
                new_conf = 0.0
                unknown_dates += 1

            if lat is not None and lon is not None:
                lbl = gazetteer.reverse_geocode(float(lat), float(lon)) or f"{float(lat):.4f}, {float(lon):.4f}"
                new_loc_src = loc_src or ("PREDICTED_CLUSTER" if ts_src.startswith("REPAIRED_") else "EXIF_GPS")
                new_loc_lbl = lbl
                located_count += 1
            else:
                new_loc_src = "UNKNOWN"
                new_loc_lbl = UNKNOWN_STATUS_LABEL
                unknown_locations += 1

            updates.append((new_dt, new_ts_src, new_conf, new_loc_src, new_loc_lbl, fid))

        if updates:
            with self._db.transaction() as conn:
                conn.executemany(
                    """
                    UPDATE files
                    SET resolved_datetime = CASE WHEN timestamp_source = 'MANUAL_EDIT' THEN resolved_datetime ELSE ? END,
                        timestamp_source = CASE WHEN timestamp_source = 'MANUAL_EDIT' THEN timestamp_source ELSE ? END,
                        timestamp_confidence = ?,
                        location_source = ?,
                        location_label = ?
                    WHERE file_id = ?
                    """,
                    updates,
                )

        return {
            "unknown_dates": unknown_dates,
            "unknown_locations": unknown_locations,
            "located": located_count,
        }

