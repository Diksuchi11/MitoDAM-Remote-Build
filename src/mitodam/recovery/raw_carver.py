"""Sector/cluster-aligned read-only raw file header carving engine.

Walks a `ReadOnlyBlockReader` in aligned steps, fast-skipping zero-filled (TRIMmed/unallocated)
sectors while tracking telemetry, and delegates header detection, structural length parsing,
and container refinement to `SignatureRegistry`.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from .models import ClusterRun, HealthFlag, RecoveredCandidate, RecoverySource, ScanStats
from .signatures import SignatureRegistry
from .storage import ReadOnlyBlockReader, StorageReadError

ProgressCallback = Callable[[int, int, str], None]


class RawSignatureCarver:
    """Read-only sector/cluster-aligned signature carver."""

    def __init__(self, registry: SignatureRegistry | None = None) -> None:
        self._registry = registry if registry is not None else SignatureRegistry()

    @property
    def registry(self) -> SignatureRegistry:
        return self._registry

    def carve(
        self,
        reader: ReadOnlyBlockReader,
        *,
        step_bytes: int | None = None,
        scan_unaligned: bool = False,
        start_offset: int = 0,
        max_scan_bytes: int | None = None,
        max_candidates: int = 5_000,
        stats: ScanStats | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> list[RecoveredCandidate]:
        """Scan `reader` from `start_offset` in aligned steps (or unaligned within non-zero sectors)."""
        step = int(step_bytes or reader.sector_size)
        if step <= 0:
            raise ValueError("step_bytes must be positive")

        total_size = reader.size_bytes
        if start_offset >= total_size:
            return []
        end_offset = total_size if max_scan_bytes is None else min(total_size, start_offset + max_scan_bytes)

        # Read in 1 MiB aligned windows for throughput while keeping memory bounded
        window_size = max(step * 64, 1024 * 1024)
        window_size = (window_size // step) * step

        candidates: list[RecoveredCandidate] = []
        seen_offsets: set[int] = set()
        seq = 0
        offset = (start_offset // step) * step
        last_emit = 0.0
        zero_sector = b"\x00" * step

        def _try_carve_at(abs_off: int) -> int | None:
            nonlocal seq
            if abs_off in seen_offsets or abs_off >= end_offset:
                return None
            match = self._registry.classify_at_offset(
                reader,
                abs_off,
                max_inspect_bytes=end_offset - abs_off,
            )
            if match is None:
                return None
            sig_obj = next((s for s in self._registry.signatures if s.name == match.signature_name), None)
            min_sz = sig_obj.min_size if sig_obj is not None else 32
            if match.estimated_size < min_sz:
                return None
            seen_offsets.add(abs_off)
            seq += 1
            fname = f"carved_{seq:05d}_0x{abs_off:08x}{match.extension}"
            candidates.append(
                RecoveredCandidate(
                    candidate_id=f"raw_0x{abs_off:x}_{seq}",
                    source=RecoverySource.RAW_CARVED,
                    filename=fname,
                    extension=match.extension,
                    mime_type=match.mime_type,
                    category=match.category,
                    size_bytes=match.estimated_size,
                    data_runs=(ClusterRun(offset_bytes=abs_off, length_bytes=match.estimated_size),),
                    is_deleted=True,
                    confidence=round(match.confidence, 3),
                    health_flags=match.health_flags,
                    raw_match=match,
                    notes=match.notes,
                )
            )
            if match.length_source in ("STRUCTURAL", "FOOTER") and match.confidence >= 0.70:
                return match.estimated_size
            return 0

        while offset < end_offset and len(candidates) < max_candidates:
            if cancel_event and cancel_event.is_set():
                break

            to_read = min(window_size, end_offset - offset)
            try:
                window = reader.read_at(offset, to_read)
            except StorageReadError:
                if stats:
                    stats.errors_count += 1
                offset += step
                continue

            if not window:
                break

            w_len = len(window)
            pos = 0
            while pos < w_len and len(candidates) < max_candidates:
                if cancel_event and cancel_event.is_set():
                    break
                abs_off = offset + pos
                if abs_off >= end_offset:
                    break

                if stats:
                    stats.sectors_scanned += 1
                    stats.bytes_scanned += min(step, w_len - pos)

                # Fast-skip all-zero sectors (TRIMmed / unallocated space)
                slice_end = min(pos + step, w_len)
                sector_slice = window[pos:slice_end]
                if len(sector_slice) == step and sector_slice == zero_sector:
                    if stats:
                        stats.zero_sectors_skipped += 1
                    pos += step
                    continue
                if len(sector_slice) < step and not any(sector_slice):
                    if stats:
                        stats.zero_sectors_skipped += 1
                    pos += step
                    continue

                probe = window[pos : min(pos + 64, w_len)]
                sig = self._registry.match_header_at_buffer(probe)
                if sig is not None:
                    carved_span = _try_carve_at(abs_off)
                    if carved_span and carved_span > 0:
                        advance = ((carved_span + step - 1) // step) * step
                        pos += max(step, advance)
                        continue

                if scan_unaligned:
                    # Search within this non-zero sector for unaligned header hits (e.g. concatenated raw dumps)
                    found_unaligned: list[int] = []
                    for candidate_sig in self._registry.signatures:
                        hdr = candidate_sig.header
                        h_off = candidate_sig.header_offset
                        search_start = pos + 1
                        while search_start < slice_end:
                            idx = window.find(hdr, search_start, min(w_len, slice_end + len(hdr)))
                            if idx < 0:
                                break
                            cand_pos = idx - h_off
                            if pos < cand_pos < slice_end:
                                found_unaligned.append(cand_pos)
                            search_start = idx + 1
                    jumped = False
                    for cand_pos in sorted(set(found_unaligned)):
                        if len(candidates) >= max_candidates:
                            break
                        if self._registry.match_header_at_buffer(window[cand_pos : min(cand_pos + 64, w_len)]) is None:
                            continue
                        carved_span = _try_carve_at(offset + cand_pos)
                        if carved_span and carved_span > 0:
                            next_aligned = (((cand_pos + carved_span) + step - 1) // step) * step
                            pos = max(pos + step, next_aligned)
                            jumped = True
                            break
                    if jumped:
                        continue

                pos += step

            offset += max(w_len, step)
            now = time.monotonic()
            if progress_callback and (now - last_emit) >= 0.15:
                last_emit = now
                pct = min(95, 35 + int(55 * ((offset - start_offset) / max(1, end_offset - start_offset))))
                progress_callback(
                    pct,
                    100,
                    f"Raw signature scan ({(offset - start_offset) // 1024:,} KB scanned · {len(candidates):,} found)…",
                )

        return candidates
