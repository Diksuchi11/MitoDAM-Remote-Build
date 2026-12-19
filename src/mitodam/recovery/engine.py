"""High-level MitoDAM open-standards file recovery coordinator, reconciler, and extractor."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable

from mitodam.platform.win32_paths import assert_path_within_root, sanitize_windows_filename, to_long_path

from .metadata_parsers import scan_filesystem_metadata
from .models import (
    CandidatePreview,
    ExtractedFileAudit,
    HealthFlag,
    RecoveredCandidate,
    RecoverySource,
    ScanMode,
    ScanReport,
    ScanStats,
    SignatureMatch,
)

logger = logging.getLogger("mitodam.recovery.engine")
from .raw_carver import RawSignatureCarver
from .signatures import SignatureRegistry
from .storage import (
    HONEST_ENGINE_LIMITATIONS,
    ReadOnlyBlockReader,
    assert_safe_output_dir,
    assess_target_safety,
    open_readonly_reader,
)

ProgressCallback = Callable[[int, int, str], None]

_EXTENSION_EQUIVALENCE: tuple[frozenset[str], ...] = (
    frozenset({".jpg", ".jpeg", ".jpe"}),
    frozenset({".tif", ".tiff"}),
    frozenset({".zip", ".docx", ".xlsx", ".pptx", ".odt", ".epub", ".jar", ".apk"}),
    frozenset({".mp4", ".m4v", ".mov", ".m4a", ".heic", ".heif", ".avif"}),
    frozenset({".mkv", ".webm"}),
    frozenset({".sqlite", ".sqlite3", ".db"}),
    frozenset({".doc", ".xls", ".ppt", ".msi", ".msg"}),
)


def _extensions_compatible(meta_ext: str, raw_ext: str) -> bool:
    a = meta_ext.lower()
    b = raw_ext.lower()
    if not a or not b:
        return True
    if a == b:
        return True
    for group in _EXTENSION_EQUIVALENCE:
        if a in group and b in group:
            return True
    return False


def _unique_output_path(dest_dir: Path, filename: str) -> Path:
    clean = sanitize_windows_filename(filename) or "recovered_file"
    stem, ext = os.path.splitext(clean)
    cand = dest_dir / clean
    counter = 1
    while os.path.exists(to_long_path(cand)):
        cand = dest_dir / f"{stem}_{counter:03d}{ext}"
        counter += 1
    return cand


def reconcile_candidates(
    metadata_candidates: list[RecoveredCandidate],
    raw_candidates: list[RecoveredCandidate],
    *,
    reader: ReadOnlyBlockReader | None = None,
    registry: SignatureRegistry | None = None,
    stats: ScanStats | None = None,
) -> list[RecoveredCandidate]:
    """Reconcile filesystem metadata hits against raw header carves by physical byte offset.

    - Matching offset + compatible format -> upgrades to `RecoverySource.RECONCILED` with
      combined metadata (original name, directory, timestamps, multi-run extents) and verified
      header/footer evidence.
    - Matching offset + incompatible header -> flags `HealthFlag.HEADER_MISMATCH` and lowers
      confidence honestly (indicative of cluster reuse/overwrite).
    - Unmatched raw carves (orphaned data whose metadata was wiped) are preserved verbatim.
    """
    raw_by_offset: dict[int, RecoveredCandidate] = {}
    for rc in raw_candidates:
        off = rc.primary_offset
        if off is not None and off not in raw_by_offset:
            raw_by_offset[off] = rc

    consumed_raw_offsets: set[int] = set()
    reconciled: list[RecoveredCandidate] = []

    for mc in metadata_candidates:
        off = mc.primary_offset
        raw_match: SignatureMatch | None = None
        if off is not None and off in raw_by_offset:
            raw_cand = raw_by_offset[off]
            raw_match = raw_cand.raw_match
            consumed_raw_offsets.add(off)
        elif (
            off is not None
            and reader is not None
            and registry is not None
            and HealthFlag.TRIMMED_OR_ZERO_FILLED not in mc.health_flags
            and mc.resident_data is None
            and off < reader.size_bytes
        ):
            # Targeted header verification at the metadata's first cluster offset
            raw_match = registry.classify_at_offset(
                reader,
                off,
                max_inspect_bytes=max(mc.size_bytes, 65536) if mc.size_bytes > 0 else 65536,
            )

        if raw_match is None:
            reconciled.append(mc)
            continue

        flags = list(mc.health_flags)
        notes = list(mc.notes)
        conf = mc.confidence
        src = mc.source

        if _extensions_compatible(mc.extension, raw_match.extension):
            src = RecoverySource.RECONCILED
            if stats:
                stats.reconciled_matches += 1
            # Combine confidence while respecting fragmentation or zero-fill flags
            if HealthFlag.TRIMMED_OR_ZERO_FILLED in flags or HealthFlag.TRIMMED_OR_ZERO_FILLED in raw_match.health_flags:
                conf = min(conf, 0.35)
            elif HealthFlag.LIKELY_FRAGMENTED in flags:
                conf = min(0.92, max(conf, 0.80))
            else:
                conf = min(0.99, max(conf, raw_match.confidence) + 0.04)
            notes.append(
                f"Reconciled metadata ({mc.filename}) with raw {raw_match.signature_name} signature at 0x{off:x}."
            )
            # Check structural/footer size consistency when single-run and deterministic
            if (
                raw_match.length_source in ("STRUCTURAL", "FOOTER")
                and mc.size_bytes > 0
                and len(mc.data_runs) <= 1
                and abs(mc.size_bytes - raw_match.estimated_size) > max(512, int(mc.size_bytes * 0.05))
            ):
                if HealthFlag.SIZE_MISMATCH not in flags:
                    flags.append(HealthFlag.SIZE_MISMATCH)
                notes.append(
                    f"Metadata size ({mc.size_bytes} B) differs from carved {raw_match.length_source.lower()} "
                    f"size ({raw_match.estimated_size} B)."
                )
        else:
            if HealthFlag.HEADER_MISMATCH not in flags:
                flags.append(HealthFlag.HEADER_MISMATCH)
            if HealthFlag.INTACT in flags:
                flags.remove(HealthFlag.INTACT)
            conf = min(conf, 0.25)
            notes.append(
                f"Header mismatch at 0x{off:x}: metadata expects '{mc.extension}' but sector starts with "
                f"{raw_match.signature_name} ('{raw_match.extension}') — cluster likely reused."
            )

        for rf in raw_match.health_flags:
            if rf not in flags and rf != HealthFlag.INTACT:
                flags.append(rf)

        reconciled.append(
            RecoveredCandidate(
                candidate_id=mc.candidate_id,
                source=src,
                filename=mc.filename,
                extension=mc.extension or raw_match.extension,
                mime_type=raw_match.mime_type if src == RecoverySource.RECONCILED else mc.mime_type,
                category=raw_match.category if src == RecoverySource.RECONCILED else mc.category,
                size_bytes=mc.size_bytes,
                data_runs=mc.data_runs,
                resident_data=mc.resident_data,
                is_deleted=mc.is_deleted,
                created_utc=mc.created_utc,
                modified_utc=mc.modified_utc,
                record_id=mc.record_id,
                parent_record_id=mc.parent_record_id,
                directory_path=mc.directory_path,
                confidence=round(max(0.05, min(0.99, conf)), 3),
                health_flags=tuple(flags),
                raw_match=raw_match,
                notes=tuple(notes),
            )
        )

    # Append orphan raw carved hits not already accounted for by metadata candidates
    for rc in raw_candidates:
        off = rc.primary_offset
        if off is not None and off in consumed_raw_offsets:
            continue
        reconciled.append(rc)

    return reconciled


class FileRecoveryEngine:
    """Clean-room, strictly read-only file-recovery coordinator for MitoDAM."""

    def __init__(self, registry: SignatureRegistry | None = None) -> None:
        self._registry = registry if registry is not None else SignatureRegistry()
        self._carver = RawSignatureCarver(self._registry)

    @property
    def registry(self) -> SignatureRegistry:
        return self._registry

    def scan(
        self,
        target: str | Path,
        *,
        mode: ScanMode = ScanMode.COMBINED,
        include_active: bool = False,
        verify_metadata_headers: bool = True,
        raw_step_bytes: int | None = None,
        scan_unaligned: bool = False,
        max_raw_scan_bytes: int | None = None,
        max_raw_candidates: int = 5_000,
        sector_size: int = 512,
        assume_media_type: str | None = None,
        assume_trim_enabled: bool | None = None,
        assume_system_volume: bool | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> ScanReport:
        """Run a read-only metadata, deep raw carving, or combined recovery scan."""
        t0 = time.perf_counter()
        stats = ScanStats()
        with open_readonly_reader(target, sector_size=sector_size) as reader:
            profile = assess_target_safety(
                target,
                reader=reader,
                assume_media_type=assume_media_type,
                assume_trim_enabled=assume_trim_enabled,
                assume_system_volume=assume_system_volume,
            )
            warnings = list(profile.warnings)
            meta_candidates: list[RecoveredCandidate] = []
            raw_candidates: list[RecoveredCandidate] = []

            if mode in (ScanMode.QUICK_METADATA, ScanMode.COMBINED):
                meta_candidates = scan_filesystem_metadata(
                    reader,
                    profile,
                    include_active=include_active,
                    stats=stats,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                )
                stats.metadata_candidates_found = len(meta_candidates)

            cancelled = bool(cancel_event and cancel_event.is_set())
            if not cancelled and mode in (ScanMode.DEEP_CARVE, ScanMode.COMBINED):
                step = raw_step_bytes or profile.sector_size
                raw_candidates = self._carver.carve(
                    reader,
                    step_bytes=step,
                    scan_unaligned=scan_unaligned,
                    max_scan_bytes=max_raw_scan_bytes,
                    max_candidates=max_raw_candidates,
                    stats=stats,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                )
                stats.raw_candidates_found = len(raw_candidates)
                cancelled = bool(cancel_event and cancel_event.is_set())

            if mode == ScanMode.DEEP_CARVE:
                final_candidates = raw_candidates
            else:
                final_candidates = reconcile_candidates(
                    meta_candidates,
                    raw_candidates,
                    reader=reader if verify_metadata_headers else None,
                    registry=self._registry if verify_metadata_headers else None,
                    stats=stats,
                )

        for cand in final_candidates:
            if HealthFlag.TRIMMED_OR_ZERO_FILLED in cand.health_flags:
                stats.trimmed_or_zero_candidates += 1
            if HealthFlag.LIKELY_FRAGMENTED in cand.health_flags:
                stats.fragmented_candidates += 1

        if progress_callback and not cancelled:
            progress_callback(100, 100, f"Scan complete — {len(final_candidates):,} candidate(s) found.")

        elapsed = round(time.perf_counter() - t0, 4)
        logger.info(
            "recovery.scan target=%s mode=%s fs=%s candidates=%d meta=%d raw=%d reconciled=%d "
            "trimmed=%d fragmented=%d zero_sectors_skipped=%d errors=%d cancelled=%s elapsed=%.3fs",
            profile.path,
            mode.value,
            profile.filesystem.value,
            len(final_candidates),
            stats.metadata_candidates_found,
            stats.raw_candidates_found,
            stats.reconciled_matches,
            stats.trimmed_or_zero_candidates,
            stats.fragmented_candidates,
            stats.zero_sectors_skipped,
            stats.errors_count,
            cancelled,
            elapsed,
        )

        return ScanReport(
            mode=mode,
            target_profile=profile,
            candidates=final_candidates,
            warnings=warnings,
            stats=stats,
            honest_limitations=HONEST_ENGINE_LIMITATIONS,
            elapsed_seconds=elapsed,
            cancelled=cancelled,
        )

    def preview_candidate(
        self,
        target: str | Path,
        candidate: RecoveredCandidate,
        *,
        max_bytes: int = 262_144,
        thumbnail_max_px: int = 192,
        sector_size: int = 512,
    ) -> CandidatePreview:
        """Generate a strictly read-only, in-memory preview (thumbnail / text / hex) without disk writes."""
        if candidate.resident_data is not None:
            sample = candidate.resident_data[: max(0, min(candidate.size_bytes, max_bytes))]
        else:
            chunks = bytearray()
            remaining = max(0, min(int(candidate.size_bytes), max_bytes))
            with open_readonly_reader(target, sector_size=sector_size) as reader:
                for run in candidate.data_runs:
                    if remaining <= 0:
                        break
                    take = min(remaining, run.length_bytes)
                    if run.sparse:
                        chunks.extend(b"\x00" * take)
                    else:
                        data = reader.read_at(run.offset_bytes, take)
                        chunks.extend(data)
                    remaining -= take
            sample = bytes(chunks)

        if not sample:
            return CandidatePreview(
                candidate_id=candidate.candidate_id,
                preview_kind="EMPTY",
                bytes_sampled=0,
                hex_head="",
                notes=("Candidate contains 0 readable bytes.",),
            )

        hex_head = sample[:32].hex(" ")
        if not any(sample):
            return CandidatePreview(
                candidate_id=candidate.candidate_id,
                preview_kind="TRIMMED_ZERO",
                bytes_sampled=len(sample),
                hex_head=hex_head,
                notes=("Sampled bytes are all 0x00 (likely TRIMmed or unallocated).",),
            )

        # Try safe in-memory image thumbnail decode for image candidates
        if candidate.extension.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"):
            try:
                from PIL import Image

                with Image.open(io.BytesIO(sample)) as im:
                    dims = (int(im.width), int(im.height))
                    im.thumbnail((thumbnail_max_px, thumbnail_max_px))
                    out_buf = io.BytesIO()
                    im.convert("RGB").save(out_buf, format="PNG")
                    return CandidatePreview(
                        candidate_id=candidate.candidate_id,
                        preview_kind="IMAGE",
                        bytes_sampled=len(sample),
                        hex_head=hex_head,
                        image_dimensions=dims,
                        thumbnail_png_bytes=out_buf.getvalue(),
                        notes=(f"Decoded {dims[0]}x{dims[1]} image preview in memory.",),
                    )
            except Exception as exc:
                return CandidatePreview(
                    candidate_id=candidate.candidate_id,
                    preview_kind="HEX",
                    bytes_sampled=len(sample),
                    hex_head=hex_head,
                    notes=(f"Image decode failed ({type(exc).__name__}); falling back to hex preview.",),
                )

        # Try UTF-8 text preview for text/markup/document headers
        printable_ratio = sum(1 for b in sample[:512] if 9 <= b <= 13 or 32 <= b <= 126) / max(1, min(len(sample), 512))
        if printable_ratio >= 0.85:
            snippet = sample[:512].decode("utf-8", errors="replace").strip()
            return CandidatePreview(
                candidate_id=candidate.candidate_id,
                preview_kind="TEXT",
                bytes_sampled=len(sample),
                hex_head=hex_head,
                text_snippet=snippet,
                notes=("Printable text preview decoded in memory.",),
            )

        return CandidatePreview(
            candidate_id=candidate.candidate_id,
            preview_kind="HEX",
            bytes_sampled=len(sample),
            hex_head=hex_head,
            notes=("Binary payload preview (first 32 bytes in hex).",),
        )

    def extract_candidate(
        self,
        target: str | Path,
        candidate: RecoveredCandidate,
        output_dir: str | Path,
        *,
        preserve_subdirs: bool = True,
        sector_size: int = 512,
    ) -> ExtractedFileAudit:
        """Safely extract a single candidate into `output_dir` without modifying `target`."""
        out_root = assert_safe_output_dir(target, output_dir)
        os.makedirs(to_long_path(out_root), exist_ok=True)

        dest_dir = out_root
        if preserve_subdirs and candidate.directory_path and candidate.directory_path != "/":
            safe_parts = [
                sanitize_windows_filename(p)
                for p in candidate.directory_path.strip("/").split("/")
                if p and p not in (".", "..")
            ]
            if safe_parts:
                dest_dir = out_root.joinpath(*safe_parts)
                os.makedirs(to_long_path(dest_dir), exist_ok=True)

        dest_path = _unique_output_path(dest_dir, candidate.filename)
        assert_path_within_root(str(dest_path), str(out_root), reject_reparse=False)

        hasher = hashlib.sha256()
        written = 0

        if candidate.resident_data is not None:
            payload = candidate.resident_data[: candidate.size_bytes] if candidate.size_bytes >= 0 else candidate.resident_data
            with open(to_long_path(dest_path), "wb") as fout:
                fout.write(payload)
            hasher.update(payload)
            written = len(payload)
        else:
            remaining = max(0, int(candidate.size_bytes))
            with open_readonly_reader(target, sector_size=sector_size) as reader, open(to_long_path(dest_path), "wb") as fout:
                for run in candidate.data_runs:
                    if remaining <= 0:
                        break
                    take = min(remaining, run.length_bytes)
                    if run.sparse:
                        zero_chunk = b"\x00" * min(65536, take)
                        left = take
                        while left > 0:
                            n = min(len(zero_chunk), left)
                            buf = zero_chunk[:n]
                            fout.write(buf)
                            hasher.update(buf)
                            written += n
                            left -= n
                    else:
                        pos = run.offset_bytes
                        left = take
                        while left > 0:
                            buf = reader.read_at(pos, min(65536, left))
                            if not buf:
                                break
                            fout.write(buf)
                            hasher.update(buf)
                            written += len(buf)
                            pos += len(buf)
                            left -= len(buf)
                    remaining -= take

        return ExtractedFileAudit(
            candidate_id=candidate.candidate_id,
            output_path=str(dest_path),
            bytes_written=written,
            sha256=hasher.hexdigest(),
            source=candidate.source,
            health_flags=candidate.health_flags,
        )

    def extract_all(
        self,
        target: str | Path,
        candidates: list[RecoveredCandidate],
        output_dir: str | Path,
        *,
        include_trimmed: bool = False,
        preserve_subdirs: bool = True,
        sector_size: int = 512,
    ) -> list[ExtractedFileAudit]:
        """Extract all non-trimmed candidates (or all if `include_trimmed=True`) safely into `output_dir`."""
        assert_safe_output_dir(target, output_dir)
        audits: list[ExtractedFileAudit] = []
        for cand in candidates:
            if not include_trimmed and HealthFlag.TRIMMED_OR_ZERO_FILLED in cand.health_flags:
                continue
            audits.append(
                self.extract_candidate(
                    target,
                    cand,
                    output_dir,
                    preserve_subdirs=preserve_subdirs,
                    sector_size=sector_size,
                )
            )
        return audits
