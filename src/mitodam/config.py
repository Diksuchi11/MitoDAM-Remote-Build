"""Application configuration, file categorization maps, and move-safety policies.

Scan policy (user instruction 2026-12-12): MitoDAM scans EVERYTHING,
including Windows, Program Files, AppData, site-packages, node_modules
and .venv. Correct Gallery counts in those trees come from the
classifier understanding the files, never from skipping the folders.
The protected-location sets below are MOVE-SAFETY only: Organize must
never move/quarantine system or app files. They must not be used to
exclude anything from scanning/inventory/classification.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


APP_NAME = "MitoDAM"
APP_VERSION = "0.3.6"
QUARANTINE_DIR_NAME = "_MitoDAM_Archive_Recovery"


class FileCategory(StrEnum):
    PHOTO = "PHOTO"
    SCREENSHOT = "SCREENSHOT"
    HANDWRITING = "HANDWRITING"
    VIDEO = "VIDEO"
    DOCUMENT = "DOCUMENT"
    AUDIO = "AUDIO"
    ARCHIVE = "ARCHIVE"
    BACKUP = "BACKUP"
    OTHER = "OTHER"


class NonMediaPolicy(StrEnum):
    IN_PLACE = "IN_PLACE"
    SORT_BY_CATEGORY = "SORT_BY_CATEGORY"


# Camera RAW extensions & locked Sidecar extensions (Pillar 1)
RAW_PHOTO_EXTENSIONS: frozenset[str] = frozenset({
    ".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2",
    ".raf", ".orf", ".rw2", ".pef", ".srw", ".3fr", ".x3f",
})

SIDECAR_EXTENSIONS: frozenset[str] = frozenset({
    ".xmp", ".aae", ".dop", ".pp3", ".acr", ".thm", ".on1", ".cos",
})

# Extension -> Category lookup (all lowercase with leading dot)
PHOTO_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp",
    ".heic", ".heif", ".avif", ".jp2", ".jxl", ".ico", ".psd",
    *RAW_PHOTO_EXTENSIONS,
})

VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".wmv", ".mts", ".m2ts",
    ".3gp", ".3g2", ".webm", ".flv", ".mpg", ".mpeg", ".vob", ".ts",
    ".asf", ".ogv", ".rmvb",
})

DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".txt", ".md", ".rtf", ".csv", ".tsv", ".odt", ".ods", ".odp",
    ".epub", ".mobi", ".pages", ".numbers", ".key", ".one", ".xps",
})

# Non-document structured data/config/metadata extensions (kept in OTHER, never in Documents)
DATA_CONFIG_EXTENSIONS: frozenset[str] = frozenset({
    ".json", ".xml", ".yaml", ".yml", ".log", ".ini", ".cfg", ".toml", ".plist",
})

AUDIO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp3", ".flac", ".wav", ".aac", ".m4a", ".ogg", ".oga", ".wma",
    ".opus", ".aif", ".aiff", ".alac", ".amr", ".mid", ".midi",
})

ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({
    ".zip", ".rar", ".7z", ".tar", ".gz", ".tgz", ".bz2", ".xz",
    ".zst", ".iso", ".cab", ".lz4", ".dmg", ".jar",
})

BACKUP_EXTENSIONS: frozenset[str] = frozenset({
    ".bak", ".bkf", ".tib", ".tibx", ".vhd", ".vhdx", ".vmdk",
    ".img", ".gho", ".mrimg", ".ab", ".ipsw", ".sql", ".sqlite",
    ".sqlite3", ".db", ".dump",
})

EXT_TO_CATEGORY: dict[str, FileCategory] = {
    **{ext: FileCategory.PHOTO for ext in PHOTO_EXTENSIONS},
    **{ext: FileCategory.VIDEO for ext in VIDEO_EXTENSIONS},
    **{ext: FileCategory.DOCUMENT for ext in DOCUMENT_EXTENSIONS},
    **{ext: FileCategory.AUDIO for ext in AUDIO_EXTENSIONS},
    **{ext: FileCategory.ARCHIVE for ext in ARCHIVE_EXTENSIONS},
    **{ext: FileCategory.BACKUP for ext in BACKUP_EXTENSIONS},
}


def categorize_extension(ext: str) -> FileCategory:
    """Return the FileCategory for a file extension (case-insensitive)."""
    if not ext:
        return FileCategory.OTHER
    normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    return EXT_TO_CATEGORY.get(normalized, FileCategory.OTHER)


def is_raw_extension(ext: str) -> bool:
    """Return True if extension is a camera RAW photo format."""
    if not ext:
        return False
    normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    return normalized in RAW_PHOTO_EXTENSIONS


def is_sidecar_extension(ext: str) -> bool:
    """Return True if extension is an edit/metadata sidecar (.xmp, .aae, .dop, .pp3, etc.)."""
    if not ext:
        return False
    normalized = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
    return normalized in SIDECAR_EXTENSIONS


# --- Move-safety protected locations (NEVER scan exclusions) -------------
# Files under these locations are scanned, inventoried and classified like
# everything else. They are only protected from being MOVED or QUARANTINED
# by Organize, because moving them would break Windows or installed apps.

# Protected at the top level of a scanned tree (e.g. C:\\Windows).
MOVE_PROTECTED_ROOT_DIRS_LOWER: frozenset[str] = frozenset({
    "$recycle.bin",
    "system volume information",
    "windows",
    "windows.old",
    "program files",
    "program files (x86)",
    "programdata",
    "recovery",
    "config.msi",
    "msocache",
    "$winreagent",
    "$getcurrent",
    "$sysreset",
    "perflogs",
    "boot",
    "efi",
    "documents and settings",
    "onedrivetemp",
})

# Protected anywhere in the tree: app data, package installs and VCS/dev
# state. Scanned and classified; never moved (moving them breaks apps).
MOVE_PROTECTED_ANYWHERE_DIRS_LOWER: frozenset[str] = frozenset({
    QUARANTINE_DIR_NAME.lower(),
    "$recycle.bin",
    "system volume information",
    ".spotlight-v100",
    ".trashes",
    ".fseventsd",
    "__pycache__",
    "appdata",
    "site-packages",
    ".venv",
    "venv",
    "node_modules",
    ".git",
    ".svn",
    ".hg",
    ".idea",
    ".vscode",
    ".mypy_cache",
    ".pytest_cache",
})

# Protected system files anywhere (scanned/inventoried, never moved).
MOVE_PROTECTED_FILES_LOWER: frozenset[str] = frozenset({
    "pagefile.sys",
    "hiberfil.sys",
    "swapfile.sys",
    "dumpstack.log.tmp",
    "bootmgr",
    "bootnxt",
    "ntuser.dat",
    "ntuser.dat.log1",
    "ntuser.dat.log2",
    "thumbs.db",
    "desktop.ini",
    ".ds_store",
})

# Deprecated aliases (pre-2026-12-12 names). These sets were once (wrongly)
# used to exclude folders from scanning; they are move-safety only now.
EXCLUDED_ROOT_DIRS_LOWER = MOVE_PROTECTED_ROOT_DIRS_LOWER
EXCLUDED_ANYWHERE_DIRS_LOWER = MOVE_PROTECTED_ANYWHERE_DIRS_LOWER
EXCLUDED_FILES_LOWER = MOVE_PROTECTED_FILES_LOWER


def _path_segments(path: str | Path) -> list[str]:
    return [seg.lower() for seg in str(path).replace("\\", "/").split("/") if seg and seg != "."]


def is_move_protected_path(path: str | Path, root_path: str | Path | None = None) -> bool:
    """True if Organize must never move/quarantine this file.

    This is move-safety, NOT scan exclusion: protected files are still
    scanned, inventoried and classified. A file is protected when, relative
    to the scan root, its top folder is a protected root dir (Windows,
    Program Files, ...), any folder in its path is a protected anywhere
    dir (AppData, site-packages, node_modules, .venv, ...), its filename
    is a protected system file, or the scan root itself sits inside a
    protected location (e.g. the user scanned C:\\Windows directly).
    """
    if root_path is not None:
        root_segs = _path_segments(root_path)
        # Drop a leading drive letter segment such as "c:".
        if root_segs and len(root_segs[0]) == 2 and root_segs[0][1] == ":":
            root_segs = root_segs[1:]
        if root_segs and root_segs[0] in MOVE_PROTECTED_ROOT_DIRS_LOWER:
            return True
        if any(seg in MOVE_PROTECTED_ANYWHERE_DIRS_LOWER for seg in root_segs):
            return True
        try:
            rel = os.path.relpath(os.fspath(path), os.fspath(root_path))
        except ValueError:
            rel = os.fspath(path)
        segs = _path_segments(rel)
    else:
        segs = _path_segments(path)
        if segs and len(segs[0]) == 2 and segs[0][1] == ":":
            segs = segs[1:]
    if not segs:
        return False
    if segs[-1] in MOVE_PROTECTED_FILES_LOWER:
        return True
    dir_segs = segs[:-1]
    if dir_segs and dir_segs[0] in MOVE_PROTECTED_ROOT_DIRS_LOWER:
        return True
    return any(seg in MOVE_PROTECTED_ANYWHERE_DIRS_LOWER for seg in dir_segs)


def default_app_data_dir() -> Path:
    """Return the local per-user MitoDAM application data directory (no side effects)."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / APP_NAME
    return Path.home() / f".{APP_NAME.lower()}"


def suggested_media_roots() -> list[Path]:
    """User media folders that actually exist — the suggested scan scope.

    A whole-drive scan covers everything, system folders included, so it
    takes longer; scanning Pictures, Documents, Downloads and Desktop is
    simply faster. Accuracy does not depend on the scope — the classifier
    understands system/code files wherever they are scanned. Only folders
    that exist on this machine are returned.
    """
    home = Path.home()
    out: list[Path] = []
    for name in ("Pictures", "Documents", "Downloads", "Desktop"):
        p = home / name
        if p.is_dir():
            out.append(p)
    return out


def is_whole_drive_root(path: str | Path) -> bool:
    """True for a bare drive root such as ``C:\\`` or ``D:/``."""
    s = os.fspath(path).strip().rstrip("\\/")
    return len(s) == 2 and s[1] == ":" and s[0].isalpha()


def default_db_path() -> Path:
    """Return the default SQLite WAL database path."""
    return default_app_data_dir() / "mitodam.db"


# Vision-model tier choice (Settings: Small / Base / Large / Auto).
# Canonical internal names match workers.vision_embedder._VISION_TIERS;
# "auto" means pick the highest tier the installed RAM can run smoothly.
VISION_MODEL_TIER_ALIASES: dict[str, str] = {
    "auto": "auto",
    "small": "light",
    "light": "light",
    "base": "standard",
    "standard": "standard",
    "large": "max",
    "max": "max",
}


def normalize_vision_model_tier(value: object) -> str:
    """Normalise a tier choice to "auto" | "light" | "standard" | "max".

    Unknown/empty values fall back to "auto" (RAM-based selection) so a
    hand-edited settings file can never break model loading.
    """
    return VISION_MODEL_TIER_ALIASES.get(str(value or "").strip().lower(), "auto")


def persisted_settings_path() -> Path:
    """Per-user JSON file holding non-sensitive persisted preferences."""
    return default_app_data_dir() / "settings.json"


def load_persisted_vision_model_tier() -> str:
    """Return the persisted vision tier choice, or "auto" if none/unreadable.

    Only the (non-sensitive) tier choice is persisted. Secrets such as the
    Gemini API key are deliberately never written to disk here.
    """
    try:
        data = json.loads(persisted_settings_path().read_text(encoding="utf-8"))
    except Exception:
        return "auto"
    if isinstance(data, dict):
        return normalize_vision_model_tier(data.get("vision_model_tier"))
    return "auto"


def save_persisted_vision_model_tier(tier: object) -> bool:
    """Persist the vision tier choice; True on success, never raises."""
    path = persisted_settings_path()
    try:
        data: dict[str, object] = {}
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                data = existing
        except Exception:
            pass
        data["vision_model_tier"] = normalize_vision_model_tier(tier)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return True
    except Exception:
        return False


@dataclass(slots=True)
class AppSettings:
    """Runtime settings for MitoDAM pipeline and UI."""

    db_path: Path = field(default_factory=default_db_path)
    scan_batch_size: int = 2500
    progress_emit_interval_ms: int = 100
    similarity_threshold: float = 97.0  # Default 97%-98% High-Precision Near-Duplicate/Burst scale (70.0..100.0)
    dedupe_exact_pixel: bool = True     # Tier 2: EXIF-oriented decoded RGB/RGBA pixel-level matching
    dedupe_visual_threshold: float = 0.97  # Tier 3: 0.70..1.00 normalized visual similarity threshold (default 0.97)
    dedupe_same_day_bias: bool = True   # Guardrail against grouping distinct photos from different days/events
    dedupe_tier_preset: str = "HIGH_PRECISION"  # "EXACT_ONLY" | "HIGH_PRECISION" | "BROAD_VISUAL"
    temporal_gap_hours: float = 2.0
    midnight_gap_hours: float = 1.5
    gps_split_meters: float = 100.0  # Meter-based geolocation precision (e.g., 10m..5000m)
    gps_split_km: float | None = None  # Legacy backward-compatible alias (auto-converted to meters if set)
    visual_neighbor_window_minutes: float = 15.0  # Tight visual/adjacent neighbor prediction bias window
    sibling_repair_max_span_hours: float = 4.0    # Tight max folder span for sibling fallback repair
    non_media_policy: NonMediaPolicy = NonMediaPolicy.IN_PLACE
    use_event_subfolders: bool = True  # True: YYYY\MM_Month\YYYY-MM-DD_Event; False: pure YYYY\MM_Month
    repair_missing_timestamps: bool = True
    strict_unknown_standalone: bool = False  # True: mark completely standalone undated files as Unknown / Not Possible
    rename_to_android_format: bool = True    # Optional unified Android-style photo/video renaming
    android_rename_include_ms: bool = False  # True: YYYYMMDD_HHMMSS_mmm.<ext>; False: legacy YYYYMMDD_HHMMSS.<ext>
    ask_prescan_recovery_gate: bool = True   # Prompt user before scanning if they want read-only deleted-file recovery
    enable_ntfs_mft_fastpath: bool = True   # Pillar 1: Use NTFS MFT/USN fast-path when privileges allow; fallback to scandir
    lock_raw_sidecars: bool = True          # Pillar 1: Keep RAW/media + .xmp/.aae/.dop sidecar pairs locked together
    write_portable_xmp: bool = True         # Pillar 2: Write standard XMP sidecars for recovered dates, events & smart tags
    sync_os_timestamps: bool = True         # Pillar 2: Sync OS file creation/modification timestamps to recovered date
    theme_mode: str = "dark"  # "dark" (Pitch-Black Liquid Glass default) | "liquid" | "light"
    gemini_api_key: str = ""  # Opt-in only; disabled when empty
    gemini_model: str = "gemini-2.5-flash"
    enable_cloud_vision_escalation: bool = False  # Opt-in cloud vision verification for borderline pairs
    extra_excluded_dirs: tuple[str, ...] = ()  # Deprecated/no-op since 2026-12-12: scans cover everything; kept for config compatibility
    vision_model_tier: str = "auto"  # Silent internal tier ("auto" | "light" | "standard" | "max"); never exposed as jargon in UI

    def __post_init__(self) -> None:
        self.vision_model_tier = normalize_vision_model_tier(self.vision_model_tier)
        # Backward compatibility: if older caller/config explicitly supplied gps_split_km
        # while leaving gps_split_meters at its default, convert km -> meters cleanly.
        if self.gps_split_km is not None:
            if self.gps_split_meters == 100.0:
                self.gps_split_meters = max(1.0, float(self.gps_split_km) * 1000.0)
        self.gps_split_meters = max(1.0, float(self.gps_split_meters))

        # Keep dedupe_visual_threshold (0.70..1.00) and similarity_threshold (70.0..100.0) in sync
        if self.dedupe_visual_threshold != 0.97 and self.similarity_threshold == 97.0:
            self.dedupe_visual_threshold = max(0.70, min(1.00, float(self.dedupe_visual_threshold)))
            self.similarity_threshold = round(self.dedupe_visual_threshold * 100.0, 2)
        else:
            self.similarity_threshold = max(70.0, min(100.0, float(self.similarity_threshold)))
            self.dedupe_visual_threshold = round(self.similarity_threshold / 100.0, 4)

    @property
    def resolved_dedupe_threshold_pct(self) -> float:
        """Return active Tier 3 visual match threshold in [70.0, 100.0]."""
        return max(70.0, min(100.0, round(float(self.dedupe_visual_threshold) * 100.0, 2)))

    @property
    def resolved_vision_tier_override(self) -> str | None:
        """Tier name to force, or None for Auto (RAM-based selection)."""
        tier = normalize_vision_model_tier(self.vision_model_tier)
        return None if tier == "auto" else tier

    @property
    def resolved_gps_split_meters(self) -> float:
        """Return active event GPS split radius in meters (supports legacy gps_split_km overrides)."""
        if self.gps_split_km is not None and self.gps_split_meters == 100.0:
            return max(1.0, float(self.gps_split_km) * 1000.0)
        return max(1.0, float(self.gps_split_meters))
