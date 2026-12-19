"""Native Windows Win32 ctypes drive & volume discovery (ARM64 + x86_64 safe).

Detects logical/physical drives, NTFS/exFAT/FAT32/ReFS filesystems, MBR/GPT
partition styles, SSD vs. HDD media types, hardware volume serial numbers,
and capacity/used/free space without any external binaries or x64-only libraries.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import os
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

from .win32_paths import strip_long_path

# Win32 Drive Type constants
DRIVE_UNKNOWN = 0
DRIVE_NO_ROOT_DIR = 1
DRIVE_REMOVABLE = 2
DRIVE_FIXED = 3
DRIVE_REMOTE = 4
DRIVE_CDROM = 5
DRIVE_RAMDISK = 6

# DeviceIoControl constants
GENERIC_NONE = 0
GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
FILE_SHARE_DELETE = 0x00000004
OPEN_EXISTING = 3
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

IOCTL_DISK_GET_PARTITION_INFO_EX = 0x00070048
IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400
FSCTL_ENUM_USN_DATA = 0x000900B3
FSCTL_QUERY_USN_JOURNAL = 0x000900F4
STORAGE_DEVICE_SEEK_PENALTY_PROPERTY = 7
PROPERTY_STANDARD_QUERY = 0
FILE_ATTRIBUTE_DIRECTORY = 0x0010
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


@dataclass(slots=True)
class DriveInfo:
    """Hardware and filesystem descriptor for a mounted drive volume."""

    drive_letter: str        # e.g. 'D:\\'
    label: str               # e.g. 'Archive_8TB'
    serial_number: str       # Hex volume serial, e.g. 'A1B2-C3D4'
    filesystem: str          # NTFS, exFAT, FAT32, ReFS, UNKNOWN
    drive_type: str          # FIXED, REMOVABLE, NETWORK, CDROM, RAMDISK, UNKNOWN
    partition_style: str     # GPT, MBR, RAW, UNKNOWN
    media_type: str          # SSD, HDD, REMOVABLE, UNKNOWN
    total_bytes: int
    free_bytes: int
    is_system_drive: bool = False
    mft_fastpath_capable: bool = False
    mft_status_reason: str = ""

    @property
    def used_bytes(self) -> int:
        return max(0, self.total_bytes - self.free_bytes)

    @property
    def used_percent(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return round((self.used_bytes / self.total_bytes) * 100.0, 2)

    @property
    def recommended_hash_workers(self) -> int:
        """Adaptive worker concurrency: high for SSD/NVMe, low for HDD/USB to prevent thrashing."""
        cpu = os.cpu_count() or 4
        if self.media_type == "SSD":
            return max(2, min(cpu, 8))
        if self.media_type == "HDD":
            return 2
        if self.media_type == "REMOVABLE":
            return 2
        return max(2, min(cpu // 2, 4))


if sys.platform == "win32":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _GetLogicalDriveStringsW = _kernel32.GetLogicalDriveStringsW
    _GetLogicalDriveStringsW.argtypes = [wt.DWORD, wt.LPWSTR]
    _GetLogicalDriveStringsW.restype = wt.DWORD

    _GetDriveTypeW = _kernel32.GetDriveTypeW
    _GetDriveTypeW.argtypes = [wt.LPCWSTR]
    _GetDriveTypeW.restype = wt.UINT

    _GetVolumeInformationW = _kernel32.GetVolumeInformationW
    _GetVolumeInformationW.argtypes = [
        wt.LPCWSTR,
        wt.LPWSTR,
        wt.DWORD,
        ctypes.POINTER(wt.DWORD),
        ctypes.POINTER(wt.DWORD),
        ctypes.POINTER(wt.DWORD),
        wt.LPWSTR,
        wt.DWORD,
    ]
    _GetVolumeInformationW.restype = wt.BOOL

    _GetDiskFreeSpaceExW = _kernel32.GetDiskFreeSpaceExW
    _GetDiskFreeSpaceExW.argtypes = [
        wt.LPCWSTR,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _GetDiskFreeSpaceExW.restype = wt.BOOL

    _CreateFileW = _kernel32.CreateFileW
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

    _DeviceIoControl = _kernel32.DeviceIoControl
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

    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wt.HANDLE]
    _CloseHandle.restype = wt.BOOL


def _drive_type_label(code: int) -> str:
    return {
        DRIVE_REMOVABLE: "REMOVABLE",
        DRIVE_FIXED: "FIXED",
        DRIVE_REMOTE: "NETWORK",
        DRIVE_CDROM: "CDROM",
        DRIVE_RAMDISK: "RAMDISK",
    }.get(code, "UNKNOWN")


def _query_volume_ioctls(drive_letter: str, drive_type: str) -> tuple[str, str]:
    """Query MBR/GPT partition style and SSD/HDD seek penalty via DeviceIoControl.

    Works cleanly without UAC elevation by opening the volume handle with
    dwDesiredAccess = 0 (metadata-only query). Falls back gracefully if denied.
    """
    if sys.platform != "win32":
        return "UNKNOWN", "UNKNOWN"

    vol_device = f"\\\\.\\{drive_letter.rstrip('\\')}"
    handle = _CreateFileW(
        vol_device,
        GENERIC_NONE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if not handle or handle == INVALID_HANDLE_VALUE:
        media = "REMOVABLE" if drive_type == "REMOVABLE" else "UNKNOWN"
        return "UNKNOWN", media

    partition_style = "UNKNOWN"
    media_type = "REMOVABLE" if drive_type == "REMOVABLE" else "UNKNOWN"
    try:
        # 1. Partition style (MBR=0, GPT=1, RAW=2)
        out_part = ctypes.create_string_buffer(256)
        bytes_ret = wt.DWORD(0)
        ok = _DeviceIoControl(
            handle,
            IOCTL_DISK_GET_PARTITION_INFO_EX,
            None,
            0,
            out_part,
            len(out_part),
            ctypes.byref(bytes_ret),
            None,
        )
        if ok and bytes_ret.value >= 4:
            style_code = struct.unpack_from("<I", out_part.raw, 0)[0]
            partition_style = {0: "MBR", 1: "GPT", 2: "RAW"}.get(style_code, "UNKNOWN")

        # 2. Seek penalty descriptor (SSD vs. spinning HDD)
        if drive_type == "FIXED":
            query_buf = struct.pack("<IIB3x", STORAGE_DEVICE_SEEK_PENALTY_PROPERTY, PROPERTY_STANDARD_QUERY, 0)
            in_buf = ctypes.create_string_buffer(query_buf, len(query_buf))
            out_seek = ctypes.create_string_buffer(32)
            bytes_ret = wt.DWORD(0)
            ok_seek = _DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                in_buf,
                len(in_buf),
                out_seek,
                len(out_seek),
                ctypes.byref(bytes_ret),
                None,
            )
            if ok_seek and bytes_ret.value >= 9:
                _ver, _sz, incurs_seek = struct.unpack_from("<IIB", out_seek.raw, 0)
                media_type = "HDD" if incurs_seek else "SSD"
    finally:
        _CloseHandle(handle)

    return partition_style, media_type


def inspect_drive(root: str) -> DriveInfo | None:
    """Inspect a single Windows drive root (e.g., 'D:\\')."""
    if sys.platform != "win32":
        usage = shutil.disk_usage(root)
        serial = hashlib.blake2b(root.encode("utf-8"), digest_size=4).hexdigest().upper()
        return DriveInfo(
            drive_letter=root,
            label="LocalVolume",
            serial_number=f"{serial[:4]}-{serial[4:]}",
            filesystem="POSIX",
            drive_type="FIXED",
            partition_style="GPT",
            media_type="SSD",
            total_bytes=usage.total,
            free_bytes=usage.free,
            is_system_drive=(root == "/"),
        )

    normalized = root.rstrip("\\/") + "\\"
    dt_code = _GetDriveTypeW(normalized)
    if dt_code in (DRIVE_UNKNOWN, DRIVE_NO_ROOT_DIR):
        return None
    drive_type = _drive_type_label(dt_code)

    label_buf = ctypes.create_unicode_buffer(261)
    fs_buf = ctypes.create_unicode_buffer(261)
    serial_num = wt.DWORD(0)
    max_comp = wt.DWORD(0)
    fs_flags = wt.DWORD(0)

    vol_ok = _GetVolumeInformationW(
        normalized,
        label_buf,
        len(label_buf),
        ctypes.byref(serial_num),
        ctypes.byref(max_comp),
        ctypes.byref(fs_flags),
        fs_buf,
        len(fs_buf),
    )
    if not vol_ok:
        # Unmounted card reader or inaccessible media
        return None

    avail_bytes = ctypes.c_uint64(0)
    total_bytes = ctypes.c_uint64(0)
    free_bytes = ctypes.c_uint64(0)
    space_ok = _GetDiskFreeSpaceExW(
        normalized,
        ctypes.byref(avail_bytes),
        ctypes.byref(total_bytes),
        ctypes.byref(free_bytes),
    )
    if not space_ok:
        return None

    serial_hex = f"{serial_num.value:08X}"
    formatted_serial = f"{serial_hex[:4]}-{serial_hex[4:]}"
    part_style, media_type = _query_volume_ioctls(normalized, drive_type)
    fs_name = fs_buf.value or "UNKNOWN"
    mft_ok, mft_reason = probe_ntfs_mft_fast_path(normalized, fs_name)
    sys_drive = (os.environ.get("SystemDrive", "C:").rstrip("\\") + "\\").upper()

    return DriveInfo(
        drive_letter=normalized.upper(),
        label=label_buf.value or "Local Disk",
        serial_number=formatted_serial,
        filesystem=fs_name,
        drive_type=drive_type,
        partition_style=part_style,
        media_type=media_type,
        total_bytes=int(total_bytes.value),
        free_bytes=int(free_bytes.value),
        is_system_drive=(normalized.upper() == sys_drive),
        mft_fastpath_capable=mft_ok,
        mft_status_reason=mft_reason,
    )


def discover_drives(include_optical: bool = False) -> list[DriveInfo]:
    """Discover all mounted Windows drives (NTFS, exFAT, FAT32, ReFS, etc.)."""
    if sys.platform != "win32":
        info = inspect_drive("/")
        return [info] if info else []

    buf_len = _GetLogicalDriveStringsW(0, None)
    if buf_len <= 0:
        return []
    buf = ctypes.create_unicode_buffer(buf_len + 1)
    _GetLogicalDriveStringsW(buf_len, buf)

    raw_drives = [d for d in buf.value.split("\x00") if d]
    # create_unicode_buffer.value stops at first NUL; read full slice from raw buffer
    raw_all = "".join(buf[i] for i in range(buf_len))
    raw_drives = [d for d in raw_all.split("\x00") if d]

    drives: list[DriveInfo] = []
    for root in raw_drives:
        info = inspect_drive(root)
        if info is None:
            continue
        if not include_optical and info.drive_type == "CDROM":
            continue
        drives.append(info)
    return drives


def resolve_volume_for_path(path: str | Path) -> DriveInfo:
    """Resolve the enclosing DriveInfo for any directory or drive root path."""
    clean = strip_long_path(os.path.abspath(os.fspath(path)))
    drive, _ = os.path.splitdrive(clean)
    if drive:
        info = inspect_drive(drive + "\\")
        if info is not None:
            return info

    # Fallback (e.g. UNC share, POSIX mount, or synthetic test mount)
    usage = shutil.disk_usage(clean)
    fallback_root = (drive + "\\").upper() if drive else (os.path.sep if sys.platform != "win32" else clean)
    digest = hashlib.blake2b(fallback_root.encode("utf-8"), digest_size=4).hexdigest().upper()
    return DriveInfo(
        drive_letter=fallback_root,
        label="Volume",
        serial_number=f"{digest[:4]}-{digest[4:]}",
        filesystem="UNKNOWN",
        drive_type="FIXED",
        partition_style="UNKNOWN",
        media_type="UNKNOWN",
        total_bytes=usage.total,
        free_bytes=usage.free,
    )


def probe_ntfs_mft_fast_path(drive_letter: str, filesystem: str = "") -> tuple[bool, str]:
    """Detect whether NTFS MFT/USN Journal fast-path enumeration is available on this volume.

    Returns `(True, reason)` when filesystem is NTFS and the current process holds read access
    to the raw volume USN journal; returns `(False, reason)` cleanly on exFAT/FAT32 or non-admin
    runs so callers seamlessly fall back to `os.scandir`.
    """
    fs_upper = (filesystem or "").strip().upper()
    if fs_upper and fs_upper != "NTFS":
        return False, f"{filesystem} volume (os.scandir fallback)"
    if sys.platform != "win32":
        return False, "Non-Windows platform (os.scandir fallback)"

    clean_drv = drive_letter.rstrip("\\/")
    if len(clean_drv) != 2 or clean_drv[1] != ":":
        return False, "Non-drive root path (os.scandir fallback)"

    vol_device = f"\\\\.\\{clean_drv}"
    handle = _CreateFileW(
        vol_device,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if not handle or handle == INVALID_HANDLE_VALUE:
        return False, "Non-elevated privileges (os.scandir fallback)"

    try:
        # USN_JOURNAL_DATA_V0 is 56 bytes (7 x 8-byte integers)
        out_journal = ctypes.create_string_buffer(64)
        bytes_ret = wt.DWORD(0)
        ok = _DeviceIoControl(
            handle,
            FSCTL_QUERY_USN_JOURNAL,
            None,
            0,
            out_journal,
            len(out_journal),
            ctypes.byref(bytes_ret),
            None,
        )
        if ok and bytes_ret.value >= 56:
            return True, "NTFS MFT/USN Fast-Path Ready"
        return False, "NTFS USN Journal inactive (os.scandir fallback)"
    finally:
        _CloseHandle(handle)


def enumerate_ntfs_mft_records(
    drive_letter: str,
    *,
    cancel_check=None,
) -> list[tuple[str, bool, bool]] | None:
    """Enumerate `(rel_path, is_dir, is_reparse)` across an NTFS volume via `FSCTL_ENUM_USN_DATA`.

    Returns `None` immediately if privileges are insufficient or the MFT table cannot be read,
    allowing `DriveScanner` to fall back seamlessly to `os.scandir`.
    """
    if sys.platform != "win32":
        return None
    clean_drv = drive_letter.rstrip("\\/")
    if len(clean_drv) != 2 or clean_drv[1] != ":":
        return None

    vol_device = f"\\\\.\\{clean_drv}"
    handle = _CreateFileW(
        vol_device,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        None,
        OPEN_EXISTING,
        0,
        None,
    )
    if not handle or handle == INVALID_HANDLE_VALUE:
        return None

    try:
        out_journal = ctypes.create_string_buffer(64)
        bytes_ret = wt.DWORD(0)
        if not _DeviceIoControl(
            handle, FSCTL_QUERY_USN_JOURNAL, None, 0, out_journal, len(out_journal), ctypes.byref(bytes_ret), None
        ) or bytes_ret.value < 56:
            return None
        _usn_id, _first_usn, next_usn = struct.unpack_from("<Qqq", out_journal.raw, 0)

        # MFT_ENUM_DATA_V0: StartFileReferenceNumber (Q=0), LowUsn (q=0), HighUsn (q=next_usn)
        next_frn = 0
        buf_size = 65536
        out_buf = ctypes.create_string_buffer(buf_size)
        # Map 48-bit MFT record index (FRN & 0x0000FFFFFFFFFFFF) -> (parent_idx, name, is_dir, is_reparse)
        nodes: dict[int, tuple[int, str, bool, bool]] = {}
        root_mft_idx = 5  # NTFS root directory '.' is always MFT record 5

        while True:
            if cancel_check is not None and cancel_check():
                return None
            enum_in = struct.pack("<Qqq", next_frn, 0, next_usn)
            in_buf = ctypes.create_string_buffer(enum_in, len(enum_in))
            bytes_ret = wt.DWORD(0)
            ok = _DeviceIoControl(
                handle,
                FSCTL_ENUM_USN_DATA,
                in_buf,
                len(in_buf),
                out_buf,
                buf_size,
                ctypes.byref(bytes_ret),
                None,
            )
            if not ok or bytes_ret.value <= 8:
                break

            raw = out_buf.raw
            total_b = bytes_ret.value
            next_frn = struct.unpack_from("<Q", raw, 0)[0]
            offset = 8
            while offset + 60 <= total_b:
                rec_len, major_ver, _minor_ver = struct.unpack_from("<IHH", raw, offset)
                if rec_len == 0 or offset + rec_len > total_b:
                    break
                if major_ver == 2:
                    frn, parent_frn = struct.unpack_from("<QQ", raw, offset + 8)
                    file_attrs, name_len, name_off = struct.unpack_from("<IHH", raw, offset + 52)
                    if name_len > 0 and offset + name_off + name_len <= offset + rec_len:
                        fname = raw[offset + name_off : offset + name_off + name_len].decode("utf-16-le", errors="replace")
                        idx = frn & 0x0000FFFFFFFFFFFF
                        p_idx = parent_frn & 0x0000FFFFFFFFFFFF
                        is_d = bool(file_attrs & FILE_ATTRIBUTE_DIRECTORY)
                        is_rep = bool(file_attrs & FILE_ATTRIBUTE_REPARSE_POINT)
                        nodes[idx] = (p_idx, fname, is_d, is_rep)
                offset += rec_len

        if not nodes:
            return None

        dir_cache: dict[int, str | None] = {root_mft_idx: ""}

        def _resolve_dir(idx: int, depth: int = 0) -> str | None:
            if idx in dir_cache:
                return dir_cache[idx]
            if depth > 64 or idx not in nodes:
                dir_cache[idx] = None
                return None
            p_idx, name, _is_d, is_rep = nodes[idx]
            if is_rep or p_idx == idx:
                dir_cache[idx] = None
                return None
            parent_rel = _resolve_dir(p_idx, depth + 1)
            if parent_rel is None:
                dir_cache[idx] = None
                return None
            rel = f"{parent_rel}\\{name}" if parent_rel else name
            dir_cache[idx] = rel
            return rel

        resolved: list[tuple[str, bool, bool]] = []
        for idx, (p_idx, fname, is_d, is_rep) in nodes.items():
            if idx == root_mft_idx:
                continue
            parent_rel = _resolve_dir(p_idx)
            if parent_rel is None:
                continue
            rel = f"{parent_rel}\\{fname}" if parent_rel else fname
            resolved.append((rel, is_d, is_rep))
        return resolved
    except Exception:
        return None
    finally:
        _CloseHandle(handle)
