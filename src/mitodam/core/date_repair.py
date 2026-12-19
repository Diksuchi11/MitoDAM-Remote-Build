"""Phase D: deterministic date-repair confidence, audit, rename planning.

Models perceive, deterministic logic decides. This module never writes
to user files: it resolves a capture datetime from competing evidence
(EXIF / video atom / XMP / filename / folder / neighbour / filesystem),
attaches an explicit confidence and a JSON-serialisable audit record,
and plans collision-safe standardised renames against both the planned
set and names already present on disk.

Precedence (highest first): MANUAL_EDIT > EXIF > VIDEO_ATOM > XMP >
FILENAME > NEIGHBOUR > FOLDER_DATE > FILESYSTEM.

Wrong-clock rule: an EXIF date that disagrees with BOTH a filename date
and a folder date which agree with each other (same calendar day) by
more than 366 days is treated as a camera-clock error; the filename
date wins and the conflict is recorded in the audit record. A lone
disagreement never overrides EXIF.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

SOURCE_PRECEDENCE: tuple[str, ...] = (
    "MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP",
    "FILENAME", "NEIGHBOUR", "FOLDER_DATE", "FILESYSTEM",
)
SOURCE_CONFIDENCE: dict[str, float] = {
    "MANUAL_EDIT": 1.00, "EXIF": 0.95, "VIDEO_ATOM": 0.90, "XMP": 0.85,
    "FILENAME": 0.80, "NEIGHBOUR": 0.60, "FOLDER_DATE": 0.55,
    "FILESYSTEM": 0.30,
}
_MIN_SANE = datetime(1990, 1, 1, tzinfo=timezone.utc)
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)
}


@dataclass(slots=True)
class DateCandidate:
    source: str
    dt: datetime  # timezone-aware UTC


@dataclass(slots=True)
class DateResolution:
    dt: datetime | None
    source: str | None
    confidence: float
    audit: dict = field(default_factory=dict)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def resolve_capture_date(
    candidates: list[DateCandidate],
    *,
    now: datetime | None = None,
) -> DateResolution:
    """Resolve one capture datetime deterministically, with audit."""
    now = _aware(now or datetime.now(timezone.utc))
    sane: list[DateCandidate] = []
    rejected: list[dict] = []
    for c in candidates:
        dt = _aware(c.dt)
        if c.source not in SOURCE_CONFIDENCE:
            rejected.append({"source": c.source, "reason": "unknown_source"})
        elif dt < _MIN_SANE or dt > now + timedelta(days=2):
            rejected.append({"source": c.source, "iso": dt.isoformat(),
                             "reason": "insane_date"})
        else:
            sane.append(DateCandidate(c.source, dt))
    if not sane:
        return DateResolution(None, None, 0.0,
                              {"rejected": rejected, "rule": "no_sane_candidate"})
    by_source: dict[str, DateCandidate] = {}
    for c in sane:  # first candidate per source wins (caller order)
        by_source.setdefault(c.source, c)

    rule = "precedence"
    chosen: DateCandidate | None = None
    exif, fname, folder = (by_source.get(s) for s in
                           ("EXIF", "FILENAME", "FOLDER_DATE"))
    if (exif and fname and folder
            and fname.dt.date() == folder.dt.date()
            and abs((exif.dt - fname.dt).days) > 366
            and "MANUAL_EDIT" not in by_source):
        chosen, rule = fname, "wrong_camera_clock_filename_folder_agree"
    else:
        for src in SOURCE_PRECEDENCE:
            if src in by_source:
                chosen = by_source[src]
                break
    assert chosen is not None
    confidence = SOURCE_CONFIDENCE[chosen.source]
    corroborators = [
        c.source for c in sane
        if c is not chosen and c.source != chosen.source
        and abs((c.dt - chosen.dt).total_seconds()) <= 2.0
    ]
    if corroborators:
        confidence = min(1.0, confidence + 0.04)
    elif any(c.source != chosen.source and c.dt.date() == chosen.dt.date()
             for c in sane):
        confidence = min(1.0, confidence + 0.02)
    if rule != "precedence":
        confidence = min(confidence, 0.82)
    audit = {
        "rule": rule,
        "chosen_source": chosen.source,
        "confidence": round(confidence, 3),
        "corroborators": corroborators,
        "candidates": [{"source": c.source, "iso": c.dt.isoformat()}
                       for c in sane],
        "rejected": rejected,
    }
    return DateResolution(chosen.dt, chosen.source, round(confidence, 3), audit)


def plan_collision_safe_renames(
    items: list[tuple[str, str]],
    existing_names: set[str] | None = None,
) -> dict[str, str]:
    """Plan renames: items = [(file_key, desired_filename)].

    Collision-safe against names already on disk AND the planned set,
    case-insensitively (Windows semantics), deterministic input order,
    ``_01``/``_02`` suffixes, Windows reserved device names escaped.
    Pure planning: touches no files.
    """
    used = {n.lower() for n in (existing_names or set())}
    plan: dict[str, str] = {}
    for key, desired in items:
        stem, dot, ext = desired.rpartition(".")
        if not dot:
            stem, ext = desired, ""
        else:
            ext = "." + ext.lower()
        if stem.upper() in _WINDOWS_RESERVED:
            stem += "_file"
        candidate = f"{stem}{ext}"
        counter = 1
        while candidate.lower() in used:
            candidate = f"{stem}_{counter:02d}{ext}"
            counter += 1
        used.add(candidate.lower())
        plan[key] = candidate
    return plan


UNKNOWN_STATUS_LABEL = "Unknown / Not Possible"

_AUTHENTIC_DATE_SOURCES: frozenset[str] = frozenset({
    "MANUAL_EDIT", "EXIF", "VIDEO_ATOM", "XMP", "FILENAME", "FOLDER_DATE",
})
_CORRELATED_DATE_SOURCES: frozenset[str] = frozenset({
    "NEIGHBOUR", "REPAIRED_MAJORITY", "REPAIRED_VISUAL", "REPAIRED_FOLDER",
})


@dataclass(slots=True)
class LocationEvidence:
    source: str  # EXIF_GPS | CLUSTER_MAJORITY | VISUAL_NEIGHBOR | FOLDER_CONTEXT
    lat: float | None = None
    lon: float | None = None
    label: str | None = None
    confidence: float = 0.0


@dataclass(slots=True)
class MediaPredictionResult:
    """Combined honest capture date/time + location prediction with strict standalone guardrail."""

    dt: datetime | None
    date_source: str  # MANUAL_EDIT | EXIF | ... | UNKNOWN
    date_confidence: float
    date_status_label: str  # ISO or "Unknown / Not Possible"
    gps_lat: float | None
    gps_lon: float | None
    location_source: str  # EXIF_GPS | PREDICTED_* | UNKNOWN
    location_label: str  # Resolved city/place or "Unknown / Not Possible"
    location_confidence: float
    audit: dict = field(default_factory=dict)


def predict_datetime_and_location(
    date_candidates: list[DateCandidate],
    location_evidences: list[LocationEvidence] | None = None,
    *,
    has_correlated_context: bool = False,
    now: datetime | None = None,
) -> MediaPredictionResult:
    """Predict closest likely date/time and location — strictly returning Unknown for standalone media.

    Guardrail:
      - Authentic sources (MANUAL_EDIT, EXIF, VIDEO_ATOM, XMP, FILENAME, FOLDER_DATE)
        are always preserved and trusted.
      - Correlated sources (NEIGHBOUR, REPAIRED_MAJORITY, REPAIRED_VISUAL, REPAIRED_FOLDER)
        are accepted ONLY when corroborated by nearby/related media.
      - Pure FILESYSTEM timestamps on a completely standalone photo/video with no reliable
        connection to any cluster, visual neighbor, or folder context are NEVER guessed or
        invented: the file is explicitly marked ``UNKNOWN`` / ``Unknown / Not Possible``.
    """
    filtered_dates: list[DateCandidate] = []
    rejected_standalone: list[dict] = []
    for c in date_candidates:
        if c.source in _AUTHENTIC_DATE_SOURCES:
            filtered_dates.append(c)
        elif c.source in _CORRELATED_DATE_SOURCES:
            filtered_dates.append(DateCandidate("NEIGHBOUR", c.dt))
        elif c.source == "FILESYSTEM":
            if has_correlated_context:
                filtered_dates.append(c)
            else:
                rejected_standalone.append({
                    "source": "FILESYSTEM",
                    "reason": "standalone_unreliable_filesystem_mtime_guardrail",
                })

    date_res = resolve_capture_date(filtered_dates, now=now) if filtered_dates else DateResolution(
        None, None, 0.0, {"rule": "standalone_unknown_guardrail", "rejected": rejected_standalone}
    )

    if date_res.dt is None or date_res.source is None:
        date_source = "UNKNOWN"
        date_status = UNKNOWN_STATUS_LABEL
        date_conf = 0.0
    else:
        date_source = date_res.source
        date_status = date_res.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        date_conf = date_res.confidence

    # Location resolution: EXIF_GPS > CLUSTER_MAJORITY > VISUAL_NEIGHBOR > FOLDER_CONTEXT > UNKNOWN
    loc_rank = {
        "EXIF_GPS": 4,
        "CLUSTER_MAJORITY": 3,
        "VISUAL_NEIGHBOR": 2,
        "FOLDER_CONTEXT": 1,
    }
    valid_locs = [
        le for le in (location_evidences or [])
        if le.source in loc_rank and (le.label or (le.lat is not None and le.lon is not None))
    ]
    if valid_locs:
        best_loc = max(valid_locs, key=lambda le: (loc_rank[le.source], le.confidence))
        loc_src = best_loc.source if best_loc.source == "EXIF_GPS" else f"PREDICTED_{best_loc.source}"
        loc_lbl = best_loc.label or f"{best_loc.lat:.4f}, {best_loc.lon:.4f}"
        loc_lat = best_loc.lat
        loc_lon = best_loc.lon
        loc_conf = round(max(0.0, min(1.0, best_loc.confidence or (0.98 if best_loc.source == "EXIF_GPS" else 0.72))), 3)
    else:
        loc_src = "UNKNOWN"
        loc_lbl = UNKNOWN_STATUS_LABEL
        loc_lat = None
        loc_lon = None
        loc_conf = 0.0

    audit = {
        "date_audit": date_res.audit,
        "standalone_rejected": rejected_standalone,
        "location_source": loc_src,
        "location_label": loc_lbl,
    }
    return MediaPredictionResult(
        dt=date_res.dt,
        date_source=date_source,
        date_confidence=date_conf,
        date_status_label=date_status,
        gps_lat=loc_lat,
        gps_lon=loc_lon,
        location_source=loc_src,
        location_label=loc_lbl,
        location_confidence=loc_conf,
        audit=audit,
    )


def format_android_filename(
    dt: datetime | str | None,
    extension: str,
    *,
    subsec_ms: int | None = None,
    original_filename: str = "",
    used_names_lower: set[str] | None = None,
) -> str:
    """Format photo/video into unified Android-style ``YYYYMMDD_HHMMSS_mmm.<ext>``.

    - Uses ``subsec_ms`` (0..999) or fractional microseconds from ``dt`` when available;
      defaults cleanly to ``000`` when only second-level timestamps exist.
    - When ``dt`` is ``None`` / unknown, NEVER invents a fake timestamp — preserves a
      clean ``UNKNOWN_DATE_<sanitized_stem>.<ext>`` fallback with collision suffixes.
    - Enforces collision-free ``_01``/``_02`` suffixes and Windows reserved-name safety.
    """
    ext_norm = (extension or "").strip().lower()
    if ext_norm and not ext_norm.startswith("."):
        ext_norm = f".{ext_norm}"
    if ext_norm == ".jpeg":
        ext_norm = ".jpg"

    parsed: datetime | None = None
    if isinstance(dt, datetime):
        parsed = dt
    elif isinstance(dt, str) and dt.strip():
        raw = dt.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            parsed = None

    if parsed is not None:
        ms = int(subsec_ms) if subsec_ms is not None else int(parsed.microsecond // 1000)
        ms = max(0, min(999, ms))
        base = f"{parsed.strftime('%Y%m%d_%H%M%S')}_{ms:03d}"
    else:
        orig_stem = original_filename.rsplit(".", 1)[0] if "." in original_filename else original_filename
        safe_stem = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in (orig_stem or "media")).strip("_")
        base = f"UNKNOWN_DATE_{safe_stem or 'media'}"

    if base.upper() in _WINDOWS_RESERVED:
        base += "_file"

    used = used_names_lower if used_names_lower is not None else set()
    candidate = f"{base}{ext_norm}"
    counter = 1
    while candidate.lower() in used:
        candidate = f"{base}_{counter:02d}{ext_norm}"
        counter += 1
    used.add(candidate.lower())
    return candidate
