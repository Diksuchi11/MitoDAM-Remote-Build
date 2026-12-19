"""Clean-room data models for the MitoDAM open-standards file-recovery engine.

All structures are pure-Python, architecture-neutral (Windows ARM64 & x86_64 safe),
and explicitly separate observed metadata/bytes from heuristic inferences and health flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ScanMode(StrEnum):
    """Supported recovery scan strategies."""

    QUICK_METADATA = "QUICK_METADATA"
    DEEP_CARVE = "DEEP_CARVE"
    COMBINED = "COMBINED"


class FilesystemType(StrEnum):
    """Filesystems detected from on-disk boot sectors / volume boot records."""

    NTFS = "NTFS"
    FAT32 = "FAT32"
    EXFAT = "EXFAT"
    RAW_UNKNOWN = "RAW_UNKNOWN"


class RecoverySource(StrEnum):
    """Provenance of a recoverable file candidate."""

    METADATA_NTFS = "METADATA_NTFS"
    METADATA_FAT32 = "METADATA_FAT32"
    METADATA_EXFAT = "METADATA_EXFAT"
    RAW_CARVED = "RAW_CARVED"
    RECONCILED = "RECONCILED"


class HealthFlag(StrEnum):
    """Honest recoverability and structural health indicators."""

    INTACT = "INTACT"
    RESIDENT_DATA = "RESIDENT_DATA"
    LIKELY_FRAGMENTED = "LIKELY_FRAGMENTED"
    TRIMMED_OR_ZERO_FILLED = "TRIMMED_OR_ZERO_FILLED"
    TRUNCATED_AT_EOF = "TRUNCATED_AT_EOF"
    SIZE_MISMATCH = "SIZE_MISMATCH"
    HEADER_MISMATCH = "HEADER_MISMATCH"
    OVERWRITTEN_OR_CORRUPT = "OVERWRITTEN_OR_CORRUPT"


class WarningSeverity(StrEnum):
    """Severity level for operational and physical-media safety warnings."""

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class SafetyWarning:
    """Explicit safety or physical-limit warning surfaced prior to or during scanning."""

    code: str
    severity: WarningSeverity
    message: str
    evidence_basis: str = "OBSERVED"  # "OBSERVED" | "DERIVED" | "POLICY"


@dataclass(frozen=True, slots=True)
class ClusterRun:
    """Contiguous byte extent on the underlying image or volume."""

    offset_bytes: int
    length_bytes: int
    sparse: bool = False


@dataclass(frozen=True, slots=True)
class TargetProfile:
    """Read-only hardware, geometry, and safety assessment of a scan target."""

    path: str
    is_image_file: bool
    is_live_volume: bool
    is_system_volume: bool
    media_type: str  # "IMAGE" | "SSD" | "HDD" | "REMOVABLE" | "UNKNOWN"
    trim_enabled: bool | None
    filesystem: FilesystemType
    sector_size: int
    cluster_size: int | None
    total_bytes: int
    warnings: tuple[SafetyWarning, ...] = ()


@dataclass(frozen=True, slots=True)
class FileSignature:
    """Declarative open-standard file header/footer/container definition."""

    name: str
    extension: str
    mime_type: str
    category: str
    header: bytes
    header_offset: int = 0
    secondary_magic: tuple[tuple[int, bytes], ...] = ()
    footer: bytes | None = None
    footer_extra_bytes: int = 0
    min_size: int = 64
    max_size: int = 32 * 1024 * 1024
    length_parser: str | None = None  # "bmp" | "riff" | "png" | "sqlite" | "isobmff" | "zip" | "jpeg"
    container_refiner: str | None = None  # "zip" | "isobmff"


@dataclass(frozen=True, slots=True)
class SignatureMatch:
    """Result of identifying or carving a payload using the signature registry."""

    signature_name: str
    extension: str
    mime_type: str
    category: str
    offset_bytes: int
    estimated_size: int
    confidence: float
    footer_found: bool = False
    length_source: str = "HEURISTIC"  # "STRUCTURAL" | "FOOTER" | "MAX_BOUND" | "HEURISTIC"
    health_flags: tuple[HealthFlag, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RecoveredCandidate:
    """Unified file candidate produced by metadata parsing, raw carving, or reconciliation."""

    candidate_id: str
    source: RecoverySource
    filename: str
    extension: str
    mime_type: str
    category: str
    size_bytes: int
    data_runs: tuple[ClusterRun, ...] = ()
    resident_data: bytes | None = None
    is_deleted: bool = True
    created_utc: str | None = None
    modified_utc: str | None = None
    record_id: int | None = None
    parent_record_id: int | None = None
    directory_path: str = ""
    confidence: float = 0.0
    health_flags: tuple[HealthFlag, ...] = ()
    raw_match: SignatureMatch | None = None
    notes: tuple[str, ...] = ()

    @property
    def primary_offset(self) -> int | None:
        if self.data_runs:
            return self.data_runs[0].offset_bytes
        if self.raw_match is not None:
            return self.raw_match.offset_bytes
        return None


@dataclass(frozen=True, slots=True)
class ExtractedFileAudit:
    """Audit record for a file safely extracted to a dedicated recovery output directory."""

    candidate_id: str
    output_path: str
    bytes_written: int
    sha256: str
    source: RecoverySource
    health_flags: tuple[HealthFlag, ...] = ()


@dataclass(slots=True)
class ScanStats:
    """Telemetry counts observed during a recovery scan."""

    bytes_scanned: int = 0
    sectors_scanned: int = 0
    zero_sectors_skipped: int = 0
    metadata_records_inspected: int = 0
    metadata_candidates_found: int = 0
    raw_candidates_found: int = 0
    reconciled_matches: int = 0
    trimmed_or_zero_candidates: int = 0
    fragmented_candidates: int = 0
    errors_count: int = 0


@dataclass(slots=True)
class ScanReport:
    """Top-level report returned by `FileRecoveryEngine.scan`."""

    mode: ScanMode
    target_profile: TargetProfile
    candidates: list[RecoveredCandidate] = field(default_factory=list)
    warnings: list[SafetyWarning] = field(default_factory=list)
    stats: ScanStats = field(default_factory=ScanStats)
    honest_limitations: tuple[str, ...] = ()
    elapsed_seconds: float = 0.0
    cancelled: bool = False


@dataclass(frozen=True, slots=True)
class CandidatePreview:
    """In-memory preview of a recovery candidate (zero writes to source or disk)."""

    candidate_id: str
    preview_kind: str  # "IMAGE" | "TEXT" | "HEX" | "TRIMMED_ZERO" | "EMPTY"
    bytes_sampled: int
    hex_head: str
    text_snippet: str | None = None
    image_dimensions: tuple[int, int] | None = None
    thumbnail_png_bytes: bytes | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ImageCaptureAudit:
    """Audit record for a strictly read-only disk/volume image capture."""

    source_target: str
    dest_image_path: str
    bytes_captured: int
    sector_size: int
    zero_sectors: int
    read_error_offsets: tuple[int, ...]
    sha256: str
    elapsed_seconds: float
    cancelled: bool = False
    warnings: tuple[SafetyWarning, ...] = ()


@dataclass(frozen=True, slots=True)
class WipeVerificationResult:
    """Audit result of an explicit opt-in overwrite & read-back verification."""

    target_path: str
    offset_bytes: int
    length_bytes: int
    passes_completed: int
    patterns_applied: tuple[str, ...]
    readback_verified: bool
    pre_sha256: str
    post_sha256: str
    warnings: tuple[SafetyWarning, ...] = ()
