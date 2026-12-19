"""Read-only storage abstraction and target safety assessment for MitoDAM recovery.

Provides:
  - `ReadOnlyBlockReader`: abstract sector-aligned read-only I/O interface
  - `ImageFileReader`: cross-platform read-only reader for raw disk images (`.img`/`.dd`)
  - `Win32RawVolumeReader`: Windows `CreateFileW` / `DeviceIoControl` / `SetFilePointerEx` / `ReadFile`
    strictly read-only raw volume reader with automatic sector alignment (ARM64 & x86_64 safe)
  - `assess_target_safety`: detects SSD/NVMe TRIM risk, active OS volumes, and boot-sector FS type
  - `assert_safe_output_dir`: blocks writing recovered files back onto the scanned source image/volume
"""

from __future__ import annotations

import abc
import ctypes
import ctypes.wintypes as wt
import hashlib
import logging
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from mitodam.platform.win32_drives import (
    FILE_SHARE_DELETE,
    FILE_SHARE_READ,
    FILE_SHARE_WRITE,
    GENERIC_NONE,
    GENERIC_READ,
    INVALID_HANDLE_VALUE,
    IOCTL_STORAGE_QUERY_PROPERTY,
    OPEN_EXISTING,
    PROPERTY_STANDARD_QUERY,
    STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
    inspect_drive,
)
from mitodam.platform.win32_paths import to_long_path

from .models import FilesystemType, ImageCaptureAudit, SafetyWarning, TargetProfile, WarningSeverity

logger = logging.getLogger("mitodam.recovery.storage")

IOCTL_DISK_GET_DRIVE_GEOMETRY_EX = 0x000700A0
STORAGE_DEVICE_TRIM_PROPERTY = 8
FILE_FLAG_RANDOM_ACCESS = 0x10000000
FILE_BEGIN = 0

_WIN_DEVICE_RE = re.compile(r"^\\\\\.\\[A-Za-z]:$|^\\\\\.\\PhysicalDrive\d+$", re.IGNORECASE)

HONEST_ENGINE_LIMITATIONS: tuple[str, ...] = (
    "SSD/NVMe TRIM and flash controller garbage collection / wear-leveling can permanently zero out deleted blocks; zero-filled clusters cannot be recovered by any software.",
    "Fragmented files whose filesystem metadata (NTFS $MFT / FAT / exFAT directory entries) was overwritten cannot be reassembled reliably by signature carving alone; contiguous carves are marked when fragmentation is suspected.",
    "Encrypted volumes or encrypted files (BitLocker, EFS, VeraCrypt, encrypted archives) appear as high-entropy data without plaintext file headers unless decrypted at the volume/key layer.",
    "Active OS volumes continuously allocate and overwrite unallocated clusters; for best results on a live system drive, capture a read-only disk image to separate media first.",
    "Recovered files must always be written to a separate drive or directory outside the source target to avoid overwriting unallocated space.",
)


class StorageReadError(OSError):
    """Raised when a low-level sector or image read fails."""


class UnsafeTargetError(ValueError):
    """Raised when an operation violates read-only or output-isolation safety rules."""


class ReadOnlyBlockReader(abc.ABC):
    """Abstract read-only random-access block reader with explicit sector alignment."""

    @property
    @abc.abstractmethod
    def path(self) -> str:
        """Canonical path or device identifier being read."""

    @property
    @abc.abstractmethod
    def size_bytes(self) -> int:
        """Total readable size in bytes."""

    @property
    @abc.abstractmethod
    def sector_size(self) -> int:
        """Underlying logical sector size in bytes (typically 512 or 4096)."""

    @property
    @abc.abstractmethod
    def is_live_device(self) -> bool:
        """True if backed by a live OS block device or volume handle."""

    @abc.abstractmethod
    def read_at(self, offset: int, length: int) -> bytes:
        """Read up to `length` bytes starting at byte `offset` (handles sector alignment)."""

    def read_sectors(self, start_sector: int, sector_count: int) -> bytes:
        """Read `sector_count` aligned sectors starting at `start_sector`."""
        if start_sector < 0 or sector_count < 0:
            raise ValueError("start_sector and sector_count must be non-negative")
        return self.read_at(start_sector * self.sector_size, sector_count * self.sector_size)

    def is_all_zero(self, offset: int, length: int, *, sample_limit: int = 1024 * 1024) -> bool:
        """Return True if the requested byte range (capped at `sample_limit`) is all 0x00."""
        if length <= 0:
            return True
        remaining = min(length, sample_limit)
        pos = offset
        chunk_sz = 65536
        while remaining > 0:
            buf = self.read_at(pos, min(chunk_sz, remaining))
            if not buf:
                break
            if any(buf):
                return False
            pos += len(buf)
            remaining -= len(buf)
        return True

    @abc.abstractmethod
    def close(self) -> None:
        """Release the underlying file or device handle."""

    def __enter__(self) -> ReadOnlyBlockReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ImageFileReader(ReadOnlyBlockReader):
    """Cross-platform strictly read-only reader for `.img`, `.dd`, and synthetic disk images.

    Internally aligns reads to `sector_size` boundaries to mirror raw block device semantics
    and surface alignment behavior consistently in unit and integration tests.
    """

    def __init__(self, image_path: str | Path, *, sector_size: int = 512) -> None:
        if sector_size <= 0 or (sector_size & (sector_size - 1)) != 0:
            raise ValueError(f"sector_size must be a positive power of two, got {sector_size}")
        self._path = os.path.normpath(os.path.abspath(os.fspath(image_path)))
        if not os.path.isfile(to_long_path(self._path)):
            raise FileNotFoundError(f"Disk image file not found: {self._path}")
        self._sector_size = int(sector_size)
        self._fh = open(to_long_path(self._path), "rb")
        self._fh.seek(0, os.SEEK_END)
        self._size = int(self._fh.tell())
        self._fh.seek(0)
        self._closed = False

    @property
    def path(self) -> str:
        return self._path

    @property
    def size_bytes(self) -> int:
        return self._size

    @property
    def sector_size(self) -> int:
        return self._sector_size

    @property
    def is_live_device(self) -> bool:
        return False

    def read_at(self, offset: int, length: int) -> bytes:
        if self._closed:
            raise StorageReadError("Cannot read from a closed ImageFileReader.")
        if offset < 0 or length < 0:
            raise ValueError("offset and length must be non-negative")
        if length == 0 or offset >= self._size:
            return b""

        actual_len = min(length, self._size - offset)
        aligned_start = (offset // self._sector_size) * self._sector_size
        lead = offset - aligned_start
        aligned_end = ((offset + actual_len + self._sector_size - 1) // self._sector_size) * self._sector_size
        read_len = min(aligned_end - aligned_start, self._size - aligned_start)

        try:
            self._fh.seek(aligned_start)
            raw = self._fh.read(read_len)
        except OSError as exc:
            raise StorageReadError(
                f"Failed to read {read_len} bytes at aligned offset 0x{aligned_start:x} from {self._path}: {exc}"
            ) from exc
        return raw[lead : lead + actual_len]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._fh.close()


if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CreateFileW = _k32.CreateFileW
    _CreateFileW.argtypes = [
        wt.LPCWSTR,
        wt.DWORD,
        wt.DWORD,
        ctypes.c_void_p,
        wt.DWORD,
        wt.DWORD,
        wt.HANDLE,
    ]
    _CreateFileW.restype = wt.HANDLE

    _ReadFile = _k32.ReadFile
    _ReadFile.argtypes = [
        wt.HANDLE,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(wt.DWORD),
        ctypes.c_void_p,
    ]
    _ReadFile.restype = wt.BOOL

    _SetFilePointerEx = _k32.SetFilePointerEx
    _SetFilePointerEx.argtypes = [
        wt.HANDLE,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        wt.DWORD,
    ]
    _SetFilePointerEx.restype = wt.BOOL

    _DeviceIoControl = _k32.DeviceIoControl
    _DeviceIoControl.argtypes = [
        wt.HANDLE,
        wt.DWORD,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.c_void_p,
        wt.DWORD,
        ctypes.POINTER(wt.DWORD),
        ctypes.c_void_p,
    ]
    _DeviceIoControl.restype = wt.BOOL

    _CloseHandle = _k32.CloseHandle
    _CloseHandle.argtypes = [wt.HANDLE]
    _CloseHandle.restype = wt.BOOL


def _normalize_win32_device_path(target: str) -> str:
    clean = target.strip()
    if _WIN_DEVICE_RE.match(clean):
        return clean
    drive, tail = os.path.splitdrive(clean)
    if drive and tail in ("", "\\", "/"):
        return f"\\\\.\\{drive}"
    raise ValueError(f"Not a Windows volume/device path: {target!r}")


class Win32RawVolumeReader(ReadOnlyBlockReader):
    """Strictly read-only Win32 raw volume/disk reader (`CreateFileW` + `DeviceIoControl` + `ReadFile`).

    - Never requests `GENERIC_WRITE`.
    - Queries exact logical sector size and disk size via `IOCTL_DISK_GET_DRIVE_GEOMETRY_EX`.
    - Automatically rounds every `read_at(offset, length)` request to sector-aligned
      `SetFilePointerEx` + `ReadFile` calls, trimming leading/trailing padding bytes.
    """

    def __init__(self, target: str) -> None:
        if sys.platform != "win32":
            raise StorageReadError("Win32RawVolumeReader is only available on Windows.")
        self._path = _normalize_win32_device_path(target)
        handle = _CreateFileW(
            self._path,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            None,
            OPEN_EXISTING,
            FILE_FLAG_RANDOM_ACCESS,
            None,
        )
        if not handle or handle == INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise StorageReadError(
                f"CreateFileW(GENERIC_READ) failed for {self._path} (Win32 error {err}). "
                "Reading raw Windows volumes typically requires Administrator privileges."
            )
        self._handle = handle
        self._closed = False
        self._sector_size, self._size = self._query_geometry()

    def _query_geometry(self) -> tuple[int, int]:
        # DISK_GEOMETRY_EX: DISK_GEOMETRY (24 bytes: Cylinders q, MediaType I, TracksPerCyl I,
        # SectorsPerTrack I, BytesPerSector I) + DiskSize (q at offset 24)
        out_buf = ctypes.create_string_buffer(256)
        bytes_ret = wt.DWORD(0)
        ok = _DeviceIoControl(
            self._handle,
            IOCTL_DISK_GET_DRIVE_GEOMETRY_EX,
            None,
            0,
            out_buf,
            len(out_buf),
            ctypes.byref(bytes_ret),
            None,
        )
        if ok and bytes_ret.value >= 32:
            bytes_per_sector = struct.unpack_from("<I", out_buf.raw, 20)[0]
            disk_size = struct.unpack_from("<q", out_buf.raw, 24)[0]
            sec_sz = bytes_per_sector if bytes_per_sector in (512, 1024, 2048, 4096) else 512
            return sec_sz, max(0, int(disk_size))
        return 512, 0

    @property
    def path(self) -> str:
        return self._path

    @property
    def size_bytes(self) -> int:
        return self._size

    @property
    def sector_size(self) -> int:
        return self._sector_size

    @property
    def is_live_device(self) -> bool:
        return True

    def read_at(self, offset: int, length: int) -> bytes:
        if self._closed:
            raise StorageReadError("Cannot read from a closed Win32RawVolumeReader.")
        if offset < 0 or length < 0:
            raise ValueError("offset and length must be non-negative")
        if length == 0:
            return b""
        if self._size > 0 and offset >= self._size:
            return b""

        actual_len = min(length, self._size - offset) if self._size > 0 else length
        aligned_start = (offset // self._sector_size) * self._sector_size
        lead = offset - aligned_start
        aligned_len = ((lead + actual_len + self._sector_size - 1) // self._sector_size) * self._sector_size

        new_pos = ctypes.c_int64(0)
        if not _SetFilePointerEx(self._handle, ctypes.c_int64(aligned_start), ctypes.byref(new_pos), FILE_BEGIN):
            err = ctypes.get_last_error()
            raise StorageReadError(f"SetFilePointerEx(0x{aligned_start:x}) failed on {self._path} (Win32 error {err})")

        buf = ctypes.create_string_buffer(aligned_len)
        bytes_read = wt.DWORD(0)
        ok = _ReadFile(self._handle, buf, aligned_len, ctypes.byref(bytes_read), None)
        if not ok:
            err = ctypes.get_last_error()
            raise StorageReadError(
                f"ReadFile({aligned_len} bytes at 0x{aligned_start:x}) failed on {self._path} (Win32 error {err})"
            )
        raw = buf.raw[: bytes_read.value]
        return raw[lead : lead + actual_len]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            _CloseHandle(self._handle)


def open_readonly_reader(target: str | Path, *, sector_size: int = 512) -> ReadOnlyBlockReader:
    """Open either a disk image file or a Windows volume/device path strictly read-only."""
    raw_str = os.fspath(target).strip()
    if _WIN_DEVICE_RE.match(raw_str):
        return Win32RawVolumeReader(raw_str)
    drive, tail = os.path.splitdrive(raw_str)
    if sys.platform == "win32" and drive and tail in ("", "\\", "/") and not os.path.isfile(raw_str):
        return Win32RawVolumeReader(raw_str)
    return ImageFileReader(raw_str, sector_size=sector_size)


def query_win32_trim_property(drive_or_device: str) -> tuple[bool | None, bool | None]:
    """Query `(incurs_seek_penalty, trim_enabled)` via metadata-only `DeviceIoControl`.

    Opens the device with `dwDesiredAccess = 0` (`GENERIC_NONE`) so it works read-only
    without mutating or locking the volume. Returns `(None, None)` if unavailable.
    """
    if sys.platform != "win32":
        return None, None
    try:
        dev = _normalize_win32_device_path(drive_or_device)
    except ValueError:
        return None, None

    handle = _CreateFileW(
        dev,
        GENERIC_NONE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if not handle or handle == INVALID_HANDLE_VALUE:
        return None, None

    incurs_seek: bool | None = None
    trim_enabled: bool | None = None
    try:
        for prop_id in (STORAGE_DEVICE_SEEK_PENALTY_PROPERTY, STORAGE_DEVICE_TRIM_PROPERTY):
            query_buf = struct.pack("<IIB3x", prop_id, PROPERTY_STANDARD_QUERY, 0)
            in_buf = ctypes.create_string_buffer(query_buf, len(query_buf))
            out_buf = ctypes.create_string_buffer(32)
            bytes_ret = wt.DWORD(0)
            ok = _DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                in_buf,
                len(in_buf),
                out_buf,
                len(out_buf),
                ctypes.byref(bytes_ret),
                None,
            )
            if ok and bytes_ret.value >= 9:
                _ver, _sz, flag = struct.unpack_from("<IIB", out_buf.raw, 0)
                if prop_id == STORAGE_DEVICE_SEEK_PENALTY_PROPERTY:
                    incurs_seek = bool(flag)
                else:
                    trim_enabled = bool(flag)
    finally:
        _CloseHandle(handle)
    return incurs_seek, trim_enabled


def detect_filesystem_from_boot_sector(boot_sector: bytes) -> tuple[FilesystemType, int, int | None]:
    """Identify `(FilesystemType, sector_size, cluster_size)` from Sector 0 bytes (open specs).

    Does not execute or mount anything; inspects OEM IDs and BPB fields directly.
    """
    if len(boot_sector) < 512:
        return FilesystemType.RAW_UNKNOWN, 512, None

    oem_id = boot_sector[3:11]
    if oem_id == b"NTFS    ":
        bps = struct.unpack_from("<H", boot_sector, 11)[0]
        spc = boot_sector[13]
        if bps in (512, 1024, 2048, 4096) and spc > 0 and (spc & (spc - 1)) == 0:
            return FilesystemType.NTFS, bps, bps * spc

    if oem_id == b"EXFAT   ":
        bps_shift = boot_sector[108]
        spc_shift = boot_sector[109]
        if 9 <= bps_shift <= 12 and 0 <= spc_shift <= 25:
            bps = 1 << bps_shift
            spc = 1 << spc_shift
            return FilesystemType.EXFAT, bps, bps * spc

    # FAT32 BPB verification: valid bytes/sector, sectors/cluster, non-zero FAT32 size, signature 0x55AA
    bps = struct.unpack_from("<H", boot_sector, 11)[0]
    spc = boot_sector[13]
    reserved = struct.unpack_from("<H", boot_sector, 14)[0]
    num_fats = boot_sector[16]
    fat16_sz = struct.unpack_from("<H", boot_sector, 22)[0]
    fat32_sz = struct.unpack_from("<I", boot_sector, 36)[0]
    fs_label = boot_sector[82:90]
    boot_sig = struct.unpack_from("<H", boot_sector, 510)[0]
    if (
        boot_sig == 0xAA55
        and bps in (512, 1024, 2048, 4096)
        and spc > 0
        and (spc & (spc - 1)) == 0
        and reserved > 0
        and num_fats in (1, 2)
        and fat16_sz == 0
        and fat32_sz > 0
        and (fs_label == b"FAT32   " or boot_sector[66] in (0x28, 0x29))
    ):
        return FilesystemType.FAT32, bps, bps * spc

    return FilesystemType.RAW_UNKNOWN, 512, None


def assess_target_safety(
    target: str | Path,
    *,
    reader: ReadOnlyBlockReader | None = None,
    assume_media_type: str | None = None,
    assume_trim_enabled: bool | None = None,
    assume_system_volume: bool | None = None,
) -> TargetProfile:
    """Assess physical media risks (SSD/TRIM, active OS volume) and boot-sector geometry."""
    raw_str = os.fspath(target).strip()
    is_live_dev = bool(_WIN_DEVICE_RE.match(raw_str))
    drive, tail = os.path.splitdrive(raw_str)
    if not is_live_dev and sys.platform == "win32" and drive and tail in ("", "\\", "/") and not os.path.isfile(raw_str):
        is_live_dev = True
    is_image = not is_live_dev

    warnings: list[SafetyWarning] = []
    media_type = assume_media_type or ("IMAGE" if is_image else "UNKNOWN")
    trim_enabled: bool | None = assume_trim_enabled
    is_sys_vol = bool(assume_system_volume) if assume_system_volume is not None else False

    fs_type = FilesystemType.RAW_UNKNOWN
    sec_sz = 512
    cluster_sz: int | None = None
    total_bytes = 0

    if is_live_dev and sys.platform == "win32":
        drv_match = re.match(r"^(?:\\\\\.\\)?([A-Za-z]:)", raw_str)
        if drv_match:
            drv_root = drv_match.group(1).upper() + "\\"
            sys_drive = (os.environ.get("SystemDrive", "C:").rstrip("\\") + "\\").upper()
            if assume_system_volume is None:
                is_sys_vol = drv_root == sys_drive
            info = inspect_drive(drv_root)
            if info is not None:
                if assume_media_type is None:
                    media_type = info.media_type
                total_bytes = info.total_bytes
                fs_upper = info.filesystem.strip().upper()
                if fs_upper == "NTFS":
                    fs_type = FilesystemType.NTFS
                elif fs_upper == "FAT32":
                    fs_type = FilesystemType.FAT32
                elif fs_upper == "EXFAT":
                    fs_type = FilesystemType.EXFAT
            incurs_seek, trim_prop = query_win32_trim_property(drv_root)
            if assume_media_type is None and incurs_seek is not None:
                media_type = "HDD" if incurs_seek else "SSD"
            if assume_trim_enabled is None and trim_prop is not None:
                trim_enabled = trim_prop

    if is_sys_vol:
        warnings.append(
            SafetyWarning(
                code="ACTIVE_OS_VOLUME",
                severity=WarningSeverity.CRITICAL,
                message=(
                    "Target is the active operating system volume. Ongoing OS/pagefile/log writes "
                    "continuously overwrite deleted clusters; prefer imaging to separate storage first "
                    "and never write recovered output back to this volume."
                ),
                evidence_basis="OBSERVED",
            )
        )

    if media_type.upper() == "SSD" or trim_enabled is True:
        warnings.append(
            SafetyWarning(
                code="SSD_TRIM_RISK",
                severity=WarningSeverity.WARNING,
                message=(
                    "Target is an SSD/NVMe or TRIM-capable volume. TRIM commands and controller "
                    "garbage collection/wear-leveling can permanently zero out deleted blocks; "
                    "deleted files may read back as 0x00 bytes even if metadata entries remain."
                ),
                evidence_basis="OBSERVED" if (trim_enabled is True or media_type.upper() == "SSD") else "DERIVED",
            )
        )

    if is_live_dev and not is_sys_vol:
        warnings.append(
            SafetyWarning(
                code="LIVE_VOLUME_READONLY",
                severity=WarningSeverity.INFO,
                message=(
                    "Target is a live volume. MitoDAM opens live volumes strictly READ-ONLY; "
                    "unmounted or static disk images (.img/.dd) still provide the highest consistency."
                ),
                evidence_basis="POLICY",
            )
        )

    if reader is not None:
        sec_sz = reader.sector_size
        total_bytes = reader.size_bytes
        try:
            boot = reader.read_at(0, max(512, sec_sz))
            fs_type, bpb_sec, cluster_sz = detect_filesystem_from_boot_sector(boot)
            if fs_type != FilesystemType.RAW_UNKNOWN:
                sec_sz = bpb_sec
        except StorageReadError as exc:
            warnings.append(
                SafetyWarning(
                    code="BOOT_SECTOR_UNREADABLE",
                    severity=WarningSeverity.WARNING,
                    message=f"Could not read boot sector (offset 0): {exc}",
                    evidence_basis="OBSERVED",
                )
            )
    elif is_image and os.path.isfile(to_long_path(raw_str)):
        with ImageFileReader(raw_str) as tmp_reader:
            total_bytes = tmp_reader.size_bytes
            boot = tmp_reader.read_at(0, 512)
            fs_type, sec_sz, cluster_sz = detect_filesystem_from_boot_sector(boot)

    return TargetProfile(
        path=raw_str,
        is_image_file=is_image,
        is_live_volume=is_live_dev,
        is_system_volume=is_sys_vol,
        media_type=media_type,
        trim_enabled=trim_enabled,
        filesystem=fs_type,
        sector_size=sec_sz,
        cluster_size=cluster_sz,
        total_bytes=total_bytes,
        warnings=tuple(warnings),
    )


def assert_safe_output_dir(target_path: str | Path, output_dir: str | Path) -> Path:
    """Ensure recovered files are never written onto the source live volume or overwriting the source image."""
    target_str = os.fspath(target_path).strip()
    out_abs = os.path.normpath(os.path.abspath(os.fspath(output_dir)))
    out_drive, out_tail = os.path.splitdrive(out_abs)
    if out_drive and out_tail in ("", "\\", "/"):
        raise UnsafeTargetError("Recovery output directory cannot be a bare drive root; choose a dedicated folder.")

    # Block writing recovered files onto the same drive letter as a live scanned volume
    vol_match = re.match(r"^(?:\\\\\.\\)?([A-Za-z]:)(?:[\\/]?)$", target_str)
    if vol_match and out_drive and vol_match.group(1).lower() == out_drive.lower():
        raise UnsafeTargetError(
            f"Recovery output directory ({out_abs}) is on the same live volume ({vol_match.group(1)}) being scanned. "
            "Writing recovered files to the scanned volume can overwrite deleted clusters; choose another drive."
        )

    # Block writing directly over or into the source image path
    if not _WIN_DEVICE_RE.match(target_str):
        src_abs = os.path.normpath(os.path.abspath(target_str))
        src_norm = os.path.normcase(src_abs)
        out_norm = os.path.normcase(out_abs)
        if src_norm == out_norm or src_norm.startswith(out_norm.rstrip("\\/") + os.sep):
            raise UnsafeTargetError(
                f"Recovery output directory ({out_abs}) cannot overlap or contain source target ({src_abs})."
            )
    return Path(out_abs)


def capture_readonly_image(
    source_target: str | Path,
    dest_image_path: str | Path,
    *,
    max_bytes: int | None = None,
    chunk_size: int = 1024 * 1024,
    sector_size: int = 512,
    ignore_read_errors: bool = True,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ImageCaptureAudit:
    """Capture a strictly read-only sector image of `source_target` to `dest_image_path`.

    Enforces disk-image-first isolation: refuses to write onto the same live volume
    being imaged or overwrite the source image file.
    """
    t0 = time.perf_counter()
    dest_abs = Path(os.path.normpath(os.path.abspath(os.fspath(dest_image_path))))
    assert_safe_output_dir(source_target, dest_abs.parent)
    if not _WIN_DEVICE_RE.match(os.fspath(source_target).strip()):
        if os.path.normcase(os.path.abspath(os.fspath(source_target))) == os.path.normcase(str(dest_abs)):
            raise UnsafeTargetError("Destination image path cannot equal source target path.")

    os.makedirs(to_long_path(dest_abs.parent), exist_ok=True)
    hasher = hashlib.sha256()
    read_errors: list[int] = []
    zero_sectors = 0
    captured = 0
    cancelled = False

    with open_readonly_reader(source_target, sector_size=sector_size) as reader:
        profile = assess_target_safety(source_target, reader=reader)
        sec_sz = reader.sector_size
        aligned_chunk = max(sec_sz, (chunk_size // sec_sz) * sec_sz)
        total_target = reader.size_bytes if max_bytes is None else min(reader.size_bytes, int(max_bytes))
        zero_sec_bytes = b"\x00" * sec_sz
        logger.info(
            "capture_readonly_image start source=%s dest=%s bytes=%d sector_size=%d",
            reader.path,
            dest_abs,
            total_target,
            sec_sz,
        )

        with open(to_long_path(dest_abs), "wb") as fout:
            offset = 0
            while offset < total_target:
                if cancel_event and cancel_event.is_set():
                    cancelled = True
                    break
                to_read = min(aligned_chunk, total_target - offset)
                try:
                    buf = reader.read_at(offset, to_read)
                except StorageReadError:
                    if not ignore_read_errors:
                        raise
                    # Fall back sector-by-sector to isolate unreadable sectors cleanly
                    buf_parts = bytearray()
                    for sub_off in range(offset, offset + to_read, sec_sz):
                        sub_len = min(sec_sz, offset + to_read - sub_off)
                        try:
                            buf_parts.extend(reader.read_at(sub_off, sub_len))
                        except StorageReadError:
                            read_errors.append(sub_off)
                            buf_parts.extend(b"\x00" * sub_len)
                    buf = bytes(buf_parts)

                if not buf:
                    break

                fout.write(buf)
                hasher.update(buf)
                captured += len(buf)
                for p in range(0, len(buf), sec_sz):
                    seg = buf[p : p + sec_sz]
                    if len(seg) == sec_sz and seg == zero_sec_bytes:
                        zero_sectors += 1
                    elif len(seg) < sec_sz and not any(seg):
                        zero_sectors += 1

                offset += len(buf)
                if progress_callback and total_target > 0:
                    pct = min(99, int(100 * offset / total_target))
                    progress_callback(pct, 100, f"Imaging read-only ({offset // 1024:,} KB / {total_target // 1024:,} KB)…")

            fout.flush()
            os.fsync(fout.fileno())

    audit = ImageCaptureAudit(
        source_target=os.fspath(source_target),
        dest_image_path=str(dest_abs),
        bytes_captured=captured,
        sector_size=sec_sz,
        zero_sectors=zero_sectors,
        read_error_offsets=tuple(read_errors),
        sha256=hasher.hexdigest(),
        elapsed_seconds=round(time.perf_counter() - t0, 4),
        cancelled=cancelled,
        warnings=profile.warnings,
    )
    logger.info(
        "capture_readonly_image complete dest=%s bytes=%d zero_sectors=%d errors=%d sha256=%s",
        dest_abs,
        captured,
        zero_sectors,
        len(read_errors),
        audit.sha256[:16],
    )
    return audit
