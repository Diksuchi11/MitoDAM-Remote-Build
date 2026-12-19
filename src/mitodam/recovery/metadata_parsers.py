"""Clean-room open-standards filesystem metadata parsers (NTFS $MFT, FAT32, exFAT).

All parsers operate strictly read-only over `ReadOnlyBlockReader` and follow
publicly documented on-disk specifications:
  - NTFS Boot Sector (BPB), $MFT FILE records, USA fixups, $STANDARD_INFORMATION (0x10),
    $FILE_NAME (0x30), and resident / non-resident runlist $DATA (0x80) attributes.
  - FAT32 BPB, FAT table chains, 8.3 directory entries, deleted 0xE5 markers, and LFN entries.
  - exFAT VBR, File/Stream Extension/File Name entry sets (0x85/0x05, 0xC0/0x40, 0xC1/0x41),
    including `NoFatChain` contiguous allocation flags.
"""

from __future__ import annotations

import mimetypes
import os
import struct
import threading
from datetime import datetime, timezone
from typing import Callable

from mitodam.config import categorize_extension

from .models import (
    ClusterRun,
    FilesystemType,
    HealthFlag,
    RecoveredCandidate,
    RecoverySource,
    ScanStats,
    TargetProfile,
)
from .storage import ReadOnlyBlockReader, StorageReadError

_WIN32_EPOCH_OFFSET_SEC = 11644473600

ProgressCallback = Callable[[int, int, str], None]


def _filetime_to_iso(ticks_100ns: int) -> str | None:
    if ticks_100ns <= 0:
        return None
    unix_sec = (ticks_100ns / 10_000_000.0) - _WIN32_EPOCH_OFFSET_SEC
    if unix_sec < 315532800 or unix_sec > 4102444800:  # 1980..2100 sanity guard
        return None
    try:
        return datetime.fromtimestamp(unix_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return None


def _dos_datetime_to_iso(dos_date: int, dos_time: int) -> str | None:
    if dos_date == 0:
        return None
    year = ((dos_date >> 9) & 0x7F) + 1980
    month = (dos_date >> 5) & 0x0F
    day = dos_date & 0x1F
    hour = (dos_time >> 11) & 0x1F
    minute = (dos_time >> 5) & 0x3F
    second = (dos_time & 0x1F) * 2
    try:
        return datetime(year, month, day, hour, minute, min(second, 59), tzinfo=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except ValueError:
        return None


def _guess_mime(ext: str) -> str:
    if not ext:
        return "application/octet-stream"
    mime, _ = mimetypes.guess_type("file" + ext)
    return mime or "application/octet-stream"


def _apply_ntfs_usa_fixup(raw: bytes, sector_size: int = 512) -> tuple[bytes, bool]:
    """Verify and restore NTFS Update Sequence Array (USA) sector-end fixups."""
    if len(raw) < 48 or raw[:4] != b"FILE":
        return raw, False
    usa_off, usa_count = struct.unpack_from("<HH", raw, 4)
    if usa_count < 2 or usa_off + usa_count * 2 > len(raw):
        return raw, False
    usn = raw[usa_off : usa_off + 2]
    buf = bytearray(raw)
    sectors = usa_count - 1
    for i in range(sectors):
        sec_end = (i + 1) * sector_size - 2
        if sec_end + 2 > len(buf):
            return raw, False
        if bytes(buf[sec_end : sec_end + 2]) != usn:
            return raw, False
        orig_off = usa_off + 2 + i * 2
        buf[sec_end : sec_end + 2] = raw[orig_off : orig_off + 2]
    return bytes(buf), True


def decode_ntfs_runlist(runlist: bytes, cluster_size: int) -> list[ClusterRun]:
    """Decode NTFS non-resident data-run list into byte-offset `ClusterRun` entries."""
    runs: list[ClusterRun] = []
    pos = 0
    current_lcn = 0
    total = len(runlist)
    while pos < total:
        header = runlist[pos]
        pos += 1
        if header == 0:
            break
        len_bytes = header & 0x0F
        off_bytes = (header >> 4) & 0x0F
        if len_bytes == 0 or pos + len_bytes + off_bytes > total:
            break
        cluster_count = int.from_bytes(runlist[pos : pos + len_bytes], "little", signed=False)
        pos += len_bytes
        if off_bytes == 0:
            # Sparse run (no physical clusters allocated)
            runs.append(ClusterRun(offset_bytes=0, length_bytes=cluster_count * cluster_size, sparse=True))
            continue
        delta_lcn = int.from_bytes(runlist[pos : pos + off_bytes], "little", signed=True)
        pos += off_bytes
        current_lcn += delta_lcn
        if current_lcn < 0 or cluster_count == 0:
            break
        runs.append(
            ClusterRun(
                offset_bytes=current_lcn * cluster_size,
                length_bytes=cluster_count * cluster_size,
                sparse=False,
            )
        )
    return runs


class NtfsMetadataParser:
    """Clean-room NTFS `$MFT` parser reading directly from a `ReadOnlyBlockReader`."""

    def parse(
        self,
        reader: ReadOnlyBlockReader,
        *,
        include_active: bool = False,
        max_records: int = 250_000,
        stats: ScanStats | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> list[RecoveredCandidate]:
        boot = reader.read_at(0, 512)
        if len(boot) < 84 or boot[3:11] != b"NTFS    ":
            return []

        bps = struct.unpack_from("<H", boot, 11)[0]
        spc = boot[13]
        if bps not in (512, 1024, 2048, 4096) or spc == 0:
            return []
        cluster_size = bps * spc
        mft_lcn = struct.unpack_from("<Q", boot, 48)[0]
        raw_mft_rec_spec = struct.unpack_from("<b", boot, 64)[0]
        mft_rec_size = (1 << abs(raw_mft_rec_spec)) if raw_mft_rec_spec < 0 else (raw_mft_rec_spec * cluster_size)
        if mft_rec_size < 512 or mft_rec_size > 65536:
            mft_rec_size = 1024

        mft_start_offset = mft_lcn * cluster_size
        if mft_start_offset >= reader.size_bytes:
            return []

        # Read MFT Record 0 ($MFT itself) to discover all $MFT data runs
        rec0_raw = reader.read_at(mft_start_offset, mft_rec_size)
        rec0, _ = _apply_ntfs_usa_fixup(rec0_raw, min(bps, 512))
        mft_runs = self._extract_mft0_runs(rec0, cluster_size)
        if not mft_runs:
            # Fallback: walk contiguous region from mft_start_offset up to image end
            mft_runs = [ClusterRun(offset_bytes=mft_start_offset, length_bytes=reader.size_bytes - mft_start_offset)]

        # Collect parsed records so we can resolve parent directory names cleanly
        parsed_nodes: dict[int, tuple[int, str, bool]] = {}
        raw_items: list[dict] = []
        rec_idx = 0

        for run in mft_runs:
            if run.sparse:
                rec_idx += run.length_bytes // mft_rec_size
                continue
            run_recs = run.length_bytes // mft_rec_size
            for local_i in range(run_recs):
                if rec_idx >= max_records:
                    break
                if cancel_event and cancel_event.is_set():
                    break
                off = run.offset_bytes + local_i * mft_rec_size
                if off + mft_rec_size > reader.size_bytes:
                    break
                try:
                    raw_rec = reader.read_at(off, mft_rec_size)
                except StorageReadError:
                    if stats:
                        stats.errors_count += 1
                    rec_idx += 1
                    continue
                if stats:
                    stats.metadata_records_inspected += 1

                if len(raw_rec) < 48 or raw_rec[:4] != b"FILE":
                    rec_idx += 1
                    continue

                fixed_rec, usa_ok = _apply_ntfs_usa_fixup(raw_rec, min(bps, 512))
                rec_data = fixed_rec if usa_ok else raw_rec
                flags = struct.unpack_from("<H", rec_data, 22)[0]
                in_use = bool(flags & 0x0001)
                is_dir = bool(flags & 0x0002)

                info = self._parse_mft_record_attrs(rec_data, cluster_size)
                fname = info["filename"]
                parent_ref = info["parent_ref"]
                if fname:
                    parsed_nodes[rec_idx] = (parent_ref, fname, is_dir)

                # Skip system metadata files (0..15) unless user requested active too and it's user data
                if rec_idx >= 16 and not is_dir and fname:
                    is_deleted = not in_use
                    if is_deleted or include_active:
                        info["record_id"] = rec_idx
                        info["is_deleted"] = is_deleted
                        info["usa_ok"] = usa_ok
                        raw_items.append(info)

                rec_idx += 1
                if progress_callback and rec_idx % 256 == 0:
                    progress_callback(10, 100, f"Scanning NTFS $MFT ({rec_idx:,} records inspected)…")
            if rec_idx >= max_records or (cancel_event and cancel_event.is_set()):
                break

        def _resolve_dir_path(parent_id: int) -> str:
            parts: list[str] = []
            cur = parent_id
            seen: set[int] = set()
            for _ in range(64):
                if cur == 5 or cur in seen or cur not in parsed_nodes:
                    break
                seen.add(cur)
                p_id, name, _ = parsed_nodes[cur]
                if name and name != ".":
                    parts.append(name)
                if p_id == cur:
                    break
                cur = p_id
            parts.reverse()
            return "/" + "/".join(parts) if parts else "/"

        candidates: list[RecoveredCandidate] = []
        for item in raw_items:
            fname = item["filename"]
            ext = os.path.splitext(fname)[1].lower()
            size_bytes = item["data_size"]
            resident = item["resident_data"]
            runs: tuple[ClusterRun, ...] = tuple(item["runs"])
            health: list[HealthFlag] = []
            notes: list[str] = []
            conf = 0.85

            if not item["usa_ok"]:
                notes.append("NTFS USA fixup mismatch; record parsed conservatively.")
                conf -= 0.15

            if resident is not None:
                health.append(HealthFlag.RESIDENT_DATA)
                health.append(HealthFlag.INTACT)
                notes.append("Payload stored resident inside the $MFT record.")
                conf = min(0.95, conf + 0.08)
            elif runs:
                non_sparse_runs = [r for r in runs if not r.sparse]
                if len(non_sparse_runs) > 1:
                    health.append(HealthFlag.LIKELY_FRAGMENTED)
                    notes.append(f"Non-resident $DATA spans {len(non_sparse_runs)} cluster runs.")
                first_run = non_sparse_runs[0] if non_sparse_runs else None
                if first_run is not None:
                    if first_run.offset_bytes >= reader.size_bytes:
                        health.append(HealthFlag.TRUNCATED_AT_EOF)
                        conf = 0.25
                        notes.append("First cluster run starts beyond readable image size.")
                    else:
                        sample_len = min(size_bytes if size_bytes > 0 else first_run.length_bytes, cluster_size)
                        if sample_len > 0 and reader.is_all_zero(first_run.offset_bytes, sample_len):
                            health.append(HealthFlag.TRIMMED_OR_ZERO_FILLED)
                            conf = 0.15
                            notes.append("First allocated data cluster reads as all 0x00 (possible SSD TRIM or zero-fill).")
                        elif HealthFlag.LIKELY_FRAGMENTED not in health:
                            health.append(HealthFlag.INTACT)
            else:
                if size_bytes == 0:
                    health.append(HealthFlag.INTACT)
                else:
                    health.append(HealthFlag.OVERWRITTEN_OR_CORRUPT)
                    conf = 0.20
                    notes.append("No resident payload or valid $DATA runlist present in $MFT record.")

            candidates.append(
                RecoveredCandidate(
                    candidate_id=f"ntfs_mft_{item['record_id']}",
                    source=RecoverySource.METADATA_NTFS,
                    filename=fname,
                    extension=ext,
                    mime_type=_guess_mime(ext),
                    category=categorize_extension(ext).value,
                    size_bytes=size_bytes,
                    data_runs=runs,
                    resident_data=resident,
                    is_deleted=item["is_deleted"],
                    created_utc=item["created_utc"],
                    modified_utc=item["modified_utc"],
                    record_id=item["record_id"],
                    parent_record_id=item["parent_ref"],
                    directory_path=_resolve_dir_path(item["parent_ref"]),
                    confidence=round(max(0.05, min(0.99, conf)), 3),
                    health_flags=tuple(health),
                    notes=tuple(notes),
                )
            )
        return candidates

    def _extract_mft0_runs(self, rec0: bytes, cluster_size: int) -> list[ClusterRun]:
        if len(rec0) < 48 or rec0[:4] != b"FILE":
            return []
        attr_off = struct.unpack_from("<H", rec0, 20)[0]
        pos = attr_off
        while pos + 16 <= len(rec0):
            attr_type = struct.unpack_from("<I", rec0, pos)[0]
            if attr_type == 0xFFFFFFFF:
                break
            attr_len = struct.unpack_from("<I", rec0, pos + 4)[0]
            if attr_len < 16 or pos + attr_len > len(rec0):
                break
            non_resident = rec0[pos + 8]
            name_len = rec0[pos + 9]
            if attr_type == 0x80 and name_len == 0 and non_resident == 1 and pos + 64 <= len(rec0):
                runs_off = struct.unpack_from("<H", rec0, pos + 32)[0]
                if pos + runs_off < pos + attr_len:
                    return decode_ntfs_runlist(rec0[pos + runs_off : pos + attr_len], cluster_size)
            pos += attr_len
        return []

    def _parse_mft_record_attrs(self, rec: bytes, cluster_size: int) -> dict:
        attr_off = struct.unpack_from("<H", rec, 20)[0]
        pos = attr_off
        created_utc: str | None = None
        modified_utc: str | None = None
        best_fname = ""
        best_ns = -1
        parent_ref = 5
        fn_real_size = 0
        data_size: int | None = None
        resident_data: bytes | None = None
        runs: list[ClusterRun] = []

        # Namespace preference: Win32 (1) & Win32+DOS (3) > POSIX (0) > DOS-only (2)
        ns_rank = {2: 1, 0: 2, 1: 3, 3: 4}

        while pos + 16 <= len(rec):
            attr_type = struct.unpack_from("<I", rec, pos)[0]
            if attr_type == 0xFFFFFFFF:
                break
            attr_len = struct.unpack_from("<I", rec, pos + 4)[0]
            if attr_len < 16 or pos + attr_len > len(rec):
                break
            non_resident = rec[pos + 8]
            name_len = rec[pos + 9]

            if attr_type == 0x10 and non_resident == 0:
                val_len, val_off = struct.unpack_from("<IH", rec, pos + 16)
                vstart = pos + val_off
                if val_len >= 16 and vstart + 16 <= pos + attr_len:
                    c_ft, m_ft = struct.unpack_from("<QQ", rec, vstart)
                    created_utc = _filetime_to_iso(c_ft)
                    modified_utc = _filetime_to_iso(m_ft)

            elif attr_type == 0x30 and non_resident == 0:
                val_len, val_off = struct.unpack_from("<IH", rec, pos + 16)
                vstart = pos + val_off
                if val_len >= 66 and vstart + 66 <= pos + attr_len:
                    p_raw = struct.unpack_from("<Q", rec, vstart)[0]
                    p_idx = p_raw & 0x0000FFFFFFFFFFFF
                    c_ft, m_ft = struct.unpack_from("<QQ", rec, vstart + 8)
                    real_sz = struct.unpack_from("<Q", rec, vstart + 48)[0]
                    fn_chars = rec[vstart + 64]
                    ns = rec[vstart + 65]
                    if vstart + 66 + fn_chars * 2 <= pos + attr_len:
                        name = rec[vstart + 66 : vstart + 66 + fn_chars * 2].decode("utf-16-le", errors="replace")
                        rank = ns_rank.get(ns, 0)
                        if rank > best_ns:
                            best_ns = rank
                            best_fname = name
                            parent_ref = p_idx
                            fn_real_size = int(real_sz)
                            if created_utc is None:
                                created_utc = _filetime_to_iso(c_ft)
                            if modified_utc is None:
                                modified_utc = _filetime_to_iso(m_ft)

            elif attr_type == 0x80 and name_len == 0:
                if non_resident == 0:
                    val_len, val_off = struct.unpack_from("<IH", rec, pos + 16)
                    vstart = pos + val_off
                    if vstart + val_len <= pos + attr_len:
                        resident_data = rec[vstart : vstart + val_len]
                        data_size = int(val_len)
                elif pos + 64 <= pos + attr_len:
                    runs_off = struct.unpack_from("<H", rec, pos + 32)[0]
                    real_sz = struct.unpack_from("<Q", rec, pos + 48)[0]
                    data_size = int(real_sz)
                    if pos + runs_off < pos + attr_len:
                        runs = decode_ntfs_runlist(rec[pos + runs_off : pos + attr_len], cluster_size)

            pos += attr_len

        return {
            "filename": best_fname,
            "parent_ref": parent_ref,
            "created_utc": created_utc,
            "modified_utc": modified_utc,
            "data_size": fn_real_size if data_size is None else data_size,
            "resident_data": resident_data,
            "runs": runs,
        }


class Fat32MetadataParser:
    """Clean-room FAT32 BPB, FAT chain, 8.3 and LFN metadata parser."""

    def parse(
        self,
        reader: ReadOnlyBlockReader,
        *,
        include_active: bool = False,
        max_dirs: int = 10_000,
        stats: ScanStats | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> list[RecoveredCandidate]:
        boot = reader.read_at(0, 512)
        if len(boot) < 90:
            return []
        bps = struct.unpack_from("<H", boot, 11)[0]
        spc = boot[13]
        reserved = struct.unpack_from("<H", boot, 14)[0]
        num_fats = boot[16]
        fat32_sz = struct.unpack_from("<I", boot, 36)[0]
        root_cluster = struct.unpack_from("<I", boot, 44)[0]
        if bps not in (512, 1024, 2048, 4096) or spc == 0 or fat32_sz == 0 or root_cluster < 2:
            return []

        cluster_size = bps * spc
        fat_offset = reserved * bps
        fat_bytes_len = fat32_sz * bps
        data_offset = (reserved + num_fats * fat32_sz) * bps
        if data_offset >= reader.size_bytes:
            return []

        def _cluster_to_offset(cluster: int) -> int:
            return data_offset + (cluster - 2) * cluster_size

        def _read_fat_entry(cluster: int) -> int:
            entry_off = fat_offset + cluster * 4
            if entry_off + 4 > fat_offset + fat_bytes_len or entry_off + 4 > reader.size_bytes:
                return 0x0FFFFFFF
            val = struct.unpack_from("<I", reader.read_at(entry_off, 4), 0)[0]
            return val & 0x0FFFFFFF

        def _follow_chain(start_cluster: int, max_clusters: int = 131_072) -> list[int]:
            chain: list[int] = []
            cur = start_cluster
            seen: set[int] = set()
            while 2 <= cur < 0x0FFFFFF8 and len(chain) < max_clusters:
                if cur in seen:
                    break
                seen.add(cur)
                chain.append(cur)
                nxt = _read_fat_entry(cur)
                if nxt == 0 or nxt >= 0x0FFFFFF8:
                    break
                cur = nxt
            return chain

        def _clusters_to_runs(clusters: list[int]) -> tuple[ClusterRun, ...]:
            if not clusters:
                return ()
            runs: list[ClusterRun] = []
            run_start = clusters[0]
            run_len = 1
            for cl in clusters[1:]:
                if cl == run_start + run_len:
                    run_len += 1
                else:
                    runs.append(ClusterRun(_cluster_to_offset(run_start), run_len * cluster_size))
                    run_start = cl
                    run_len = 1
            runs.append(ClusterRun(_cluster_to_offset(run_start), run_len * cluster_size))
            return tuple(runs)

        candidates: list[RecoveredCandidate] = []
        queue: list[tuple[int, str]] = [(root_cluster, "/")]
        visited_dirs: set[int] = set()
        seq = 0

        while queue and len(visited_dirs) < max_dirs:
            if cancel_event and cancel_event.is_set():
                break
            dir_cluster, dir_path = queue.pop(0)
            if dir_cluster in visited_dirs or dir_cluster < 2:
                continue
            visited_dirs.add(dir_cluster)

            chain = _follow_chain(dir_cluster, max_clusters=2048)
            if not chain:
                chain = [dir_cluster]
            dir_blob = b"".join(reader.read_at(_cluster_to_offset(c), cluster_size) for c in chain)

            lfn_parts: list[str] = []
            for pos in range(0, len(dir_blob) - 31, 32):
                entry = dir_blob[pos : pos + 32]
                first_byte = entry[0]
                if first_byte == 0x00:
                    break
                if stats:
                    stats.metadata_records_inspected += 1
                attr = entry[11]
                # Long File Name entry (active or deleted 0xE5)
                if attr == 0x0F:
                    chunk = entry[1:11] + entry[14:26] + entry[28:32]
                    text = chunk.decode("utf-16-le", errors="ignore").split("\x00", 1)[0].rstrip("\uffff")
                    lfn_parts.insert(0, text)
                    continue

                # Skip volume labels
                if attr & 0x08:
                    lfn_parts.clear()
                    continue

                is_deleted = first_byte == 0xE5
                is_dir = bool(attr & 0x10)
                if lfn_parts:
                    fname = "".join(lfn_parts).strip()
                    lfn_parts.clear()
                else:
                    raw_name = bytearray(entry[0:8])
                    if is_deleted:
                        raw_name[0] = ord("_")
                    base = raw_name.decode("ascii", errors="replace").rstrip(" ")
                    ext_part = entry[8:11].decode("ascii", errors="replace").rstrip(" ")
                    fname = f"{base}.{ext_part}" if ext_part else base

                if fname in (".", "..") or not fname:
                    continue

                cl_hi = struct.unpack_from("<H", entry, 20)[0]
                cl_lo = struct.unpack_from("<H", entry, 26)[0]
                start_cl = (cl_hi << 16) | cl_lo
                file_size = struct.unpack_from("<I", entry, 28)[0]
                c_time, c_date = struct.unpack_from("<HH", entry, 14)
                m_time, m_date = struct.unpack_from("<HH", entry, 22)

                if is_dir:
                    if not is_deleted and start_cl >= 2:
                        child_path = f"{dir_path.rstrip('/')}/{fname}"
                        queue.append((start_cl, child_path))
                    continue

                if not is_deleted and not include_active:
                    continue

                seq += 1
                health: list[HealthFlag] = []
                notes: list[str] = []
                conf = 0.80
                runs: tuple[ClusterRun, ...] = ()

                if start_cl >= 2 and file_size > 0:
                    fat_next = _read_fat_entry(start_cl)
                    if is_deleted or fat_next == 0:
                        # FAT32 zeroes FAT chain on deletion: assume contiguous clusters from start_cl
                        clusters_needed = max(1, (file_size + cluster_size - 1) // cluster_size)
                        off0 = _cluster_to_offset(start_cl)
                        runs = (ClusterRun(off0, clusters_needed * cluster_size),)
                        if clusters_needed > 1:
                            health.append(HealthFlag.LIKELY_FRAGMENTED)
                            conf = 0.65
                            notes.append(
                                f"FAT32 chain cleared on delete; contiguous run of {clusters_needed} clusters assumed."
                            )
                    else:
                        fchain = _follow_chain(start_cl, max_clusters=max(1, (file_size // cluster_size) + 4))
                        runs = _clusters_to_runs(fchain)
                        if len(runs) > 1:
                            health.append(HealthFlag.LIKELY_FRAGMENTED)
                            notes.append(f"FAT32 chain spans {len(runs)} non-contiguous runs.")

                    if runs and runs[0].offset_bytes < reader.size_bytes:
                        if reader.is_all_zero(runs[0].offset_bytes, min(file_size, cluster_size)):
                            health.append(HealthFlag.TRIMMED_OR_ZERO_FILLED)
                            conf = 0.15
                            notes.append("Starting cluster reads as all 0x00 (trimmed/zeroed).")
                        elif not health:
                            health.append(HealthFlag.INTACT)
                    else:
                        health.append(HealthFlag.TRUNCATED_AT_EOF)
                        conf = 0.25
                elif file_size == 0:
                    health.append(HealthFlag.INTACT)

                ext = os.path.splitext(fname)[1].lower()
                candidates.append(
                    RecoveredCandidate(
                        candidate_id=f"fat32_{start_cl}_{seq}",
                        source=RecoverySource.METADATA_FAT32,
                        filename=fname,
                        extension=ext,
                        mime_type=_guess_mime(ext),
                        category=categorize_extension(ext).value,
                        size_bytes=int(file_size),
                        data_runs=runs,
                        is_deleted=is_deleted,
                        created_utc=_dos_datetime_to_iso(c_date, c_time),
                        modified_utc=_dos_datetime_to_iso(m_date, m_time),
                        record_id=start_cl,
                        directory_path=dir_path,
                        confidence=round(conf, 3),
                        health_flags=tuple(health),
                        notes=tuple(notes),
                    )
                )

            if progress_callback and len(visited_dirs) % 16 == 0:
                progress_callback(15, 100, f"Scanning FAT32 directories ({len(visited_dirs):,} visited)…")

        return candidates


class ExFatMetadataParser:
    """Clean-room exFAT VBR and Directory Entry Set parser (0x85/0x05, 0xC0/0x40, 0xC1/0x41)."""

    def parse(
        self,
        reader: ReadOnlyBlockReader,
        *,
        include_active: bool = False,
        max_dirs: int = 10_000,
        stats: ScanStats | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> list[RecoveredCandidate]:
        vbr = reader.read_at(0, 512)
        if len(vbr) < 120 or vbr[3:11] != b"EXFAT   ":
            return []

        fat_offset_sec = struct.unpack_from("<I", vbr, 80)[0]
        fat_len_sec = struct.unpack_from("<I", vbr, 84)[0]
        cluster_heap_sec = struct.unpack_from("<I", vbr, 88)[0]
        root_cluster = struct.unpack_from("<I", vbr, 96)[0]
        bps_shift = vbr[108]
        spc_shift = vbr[109]
        if not (9 <= bps_shift <= 12) or spc_shift > 25 or root_cluster < 2:
            return []

        bps = 1 << bps_shift
        spc = 1 << spc_shift
        cluster_size = bps * spc
        fat_offset = fat_offset_sec * bps
        fat_bytes_len = fat_len_sec * bps
        heap_offset = cluster_heap_sec * bps
        if heap_offset >= reader.size_bytes:
            return []

        def _cluster_to_offset(cluster: int) -> int:
            return heap_offset + (cluster - 2) * cluster_size

        def _read_fat(cluster: int) -> int:
            off = fat_offset + cluster * 4
            if off + 4 > fat_offset + fat_bytes_len or off + 4 > reader.size_bytes:
                return 0xFFFFFFFF
            return struct.unpack_from("<I", reader.read_at(off, 4), 0)[0]

        def _follow_chain(start_cl: int, max_clusters: int = 131_072) -> list[int]:
            chain: list[int] = []
            cur = start_cl
            seen: set[int] = set()
            while 2 <= cur < 0xFFFFFFF8 and len(chain) < max_clusters:
                if cur in seen:
                    break
                seen.add(cur)
                chain.append(cur)
                nxt = _read_fat(cur)
                if nxt == 0 or nxt >= 0xFFFFFFF8:
                    break
                cur = nxt
            return chain

        candidates: list[RecoveredCandidate] = []
        queue: list[tuple[int, str]] = [(root_cluster, "/")]
        visited: set[int] = set()
        seq = 0

        while queue and len(visited) < max_dirs:
            if cancel_event and cancel_event.is_set():
                break
            dir_cl, dir_path = queue.pop(0)
            if dir_cl in visited or dir_cl < 2:
                continue
            visited.add(dir_cl)

            chain = _follow_chain(dir_cl, max_clusters=2048) or [dir_cl]
            blob = b"".join(reader.read_at(_cluster_to_offset(c), cluster_size) for c in chain)

            pos = 0
            total_entries = len(blob) // 32
            while pos < total_entries:
                entry = blob[pos * 32 : (pos + 1) * 32]
                etype = entry[0]
                if etype == 0x00:
                    break
                if stats:
                    stats.metadata_records_inspected += 1

                if etype in (0x85, 0x05):
                    is_deleted = etype == 0x05
                    sec_count = entry[1]
                    file_attrs = struct.unpack_from("<H", entry, 4)[0]
                    c_time, c_date = struct.unpack_from("<HH", entry, 8)
                    m_time, m_date = struct.unpack_from("<HH", entry, 12)
                    is_dir = bool(file_attrs & 0x0010)

                    stream_flags = 0
                    name_len_chars = 0
                    first_cl = 0
                    data_len = 0
                    name_chunks: list[str] = []

                    end_idx = min(total_entries, pos + 1 + sec_count)
                    for sub_i in range(pos + 1, end_idx):
                        sub = blob[sub_i * 32 : (sub_i + 1) * 32]
                        stype = sub[0]
                        if stype in (0xC0, 0x40):
                            stream_flags = sub[1]
                            name_len_chars = sub[3]
                            first_cl = struct.unpack_from("<I", sub, 20)[0]
                            data_len = struct.unpack_from("<Q", sub, 24)[0]
                        elif stype in (0xC1, 0x41):
                            name_chunks.append(sub[2:32].decode("utf-16-le", errors="ignore"))

                    fname = "".join(name_chunks)[:name_len_chars] if name_len_chars > 0 else "".join(name_chunks).rstrip("\x00")
                    pos = end_idx

                    if is_dir:
                        if not is_deleted and first_cl >= 2 and fname:
                            queue.append((first_cl, f"{dir_path.rstrip('/')}/{fname}"))
                        continue

                    if (not is_deleted and not include_active) or not fname:
                        continue

                    seq += 1
                    no_fat_chain = bool(stream_flags & 0x02)
                    health: list[HealthFlag] = []
                    notes: list[str] = []
                    conf = 0.86
                    runs: tuple[ClusterRun, ...] = ()

                    if first_cl >= 2 and data_len > 0:
                        clusters_needed = max(1, (data_len + cluster_size - 1) // cluster_size)
                        if no_fat_chain:
                            runs = (ClusterRun(_cluster_to_offset(first_cl), clusters_needed * cluster_size),)
                            notes.append("exFAT NoFatChain flag set: payload is declared contiguous.")
                        else:
                            fchain = _follow_chain(first_cl, max_clusters=clusters_needed + 2)
                            if len(fchain) >= clusters_needed:
                                # Collapse contiguous clusters into runs
                                tmp_runs: list[ClusterRun] = []
                                rs, rl = fchain[0], 1
                                for cl in fchain[1:]:
                                    if cl == rs + rl:
                                        rl += 1
                                    else:
                                        tmp_runs.append(ClusterRun(_cluster_to_offset(rs), rl * cluster_size))
                                        rs, rl = cl, 1
                                tmp_runs.append(ClusterRun(_cluster_to_offset(rs), rl * cluster_size))
                                runs = tuple(tmp_runs)
                                if len(runs) > 1:
                                    health.append(HealthFlag.LIKELY_FRAGMENTED)
                                    notes.append(f"exFAT chain spans {len(runs)} runs.")
                            else:
                                runs = (ClusterRun(_cluster_to_offset(first_cl), clusters_needed * cluster_size),)
                                if clusters_needed > 1:
                                    health.append(HealthFlag.LIKELY_FRAGMENTED)
                                    conf = 0.65
                                    notes.append("exFAT FAT chain cleared on delete; contiguous run assumed.")

                        if runs and runs[0].offset_bytes < reader.size_bytes:
                            if reader.is_all_zero(runs[0].offset_bytes, min(data_len, cluster_size)):
                                health.append(HealthFlag.TRIMMED_OR_ZERO_FILLED)
                                conf = 0.15
                                notes.append("Starting exFAT cluster reads as all 0x00 (trimmed/zeroed).")
                            elif not health:
                                health.append(HealthFlag.INTACT)
                        else:
                            health.append(HealthFlag.TRUNCATED_AT_EOF)
                            conf = 0.25
                    elif data_len == 0:
                        health.append(HealthFlag.INTACT)

                    ext = os.path.splitext(fname)[1].lower()
                    candidates.append(
                        RecoveredCandidate(
                            candidate_id=f"exfat_{first_cl}_{seq}",
                            source=RecoverySource.METADATA_EXFAT,
                            filename=fname,
                            extension=ext,
                            mime_type=_guess_mime(ext),
                            category=categorize_extension(ext).value,
                            size_bytes=int(data_len),
                            data_runs=runs,
                            is_deleted=is_deleted,
                            created_utc=_dos_datetime_to_iso(c_date, c_time),
                            modified_utc=_dos_datetime_to_iso(m_date, m_time),
                            record_id=first_cl,
                            directory_path=dir_path,
                            confidence=round(conf, 3),
                            health_flags=tuple(health),
                            notes=tuple(notes),
                        )
                    )
                else:
                    pos += 1

            if progress_callback and len(visited) % 16 == 0:
                progress_callback(15, 100, f"Scanning exFAT directories ({len(visited):,} visited)…")

        return candidates


def scan_filesystem_metadata(
    reader: ReadOnlyBlockReader,
    profile: TargetProfile,
    *,
    include_active: bool = False,
    stats: ScanStats | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[RecoveredCandidate]:
    """Dispatch read-only metadata walk to the detected NTFS, FAT32, or exFAT parser."""
    if profile.filesystem == FilesystemType.NTFS:
        return NtfsMetadataParser().parse(
            reader,
            include_active=include_active,
            stats=stats,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
    if profile.filesystem == FilesystemType.FAT32:
        return Fat32MetadataParser().parse(
            reader,
            include_active=include_active,
            stats=stats,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
    if profile.filesystem == FilesystemType.EXFAT:
        return ExFatMetadataParser().parse(
            reader,
            include_active=include_active,
            stats=stats,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
    return []
