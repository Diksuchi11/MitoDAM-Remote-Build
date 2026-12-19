"""Platform runtime registry: selects Windows ARM64, Windows x86_64, macOS Apple Silicon, or Linux bindings."""

from __future__ import annotations

import os
import platform as py_platform
import shutil
import sys
from functools import lru_cache
from pathlib import Path

from .interfaces import (
    AcceleratorPlan,
    PlatformDriveProvider,
    PlatformFilesystem,
    PlatformOCRProvider,
    PlatformRuntime,
    PlatformTarget,
    PlatformWindowBackdrop,
)
from .win32_drives import DriveInfo, discover_drives as _win32_discover_drives, resolve_volume_for_path as _win32_resolve_volume
from .win32_dwm import BackdropMode, apply_window_backdrop as _win32_apply_backdrop
from .win32_paths import join_rel_path, strip_long_path, to_long_path


def detect_platform_target(
    *,
    sys_platform: str | None = None,
    machine: str | None = None,
) -> PlatformTarget:
    """Classify host OS + CPU architecture into a canonical PlatformTarget."""
    plat = (sys_platform or sys.platform).lower()
    arch = (machine or py_platform.machine() or "").lower()
    is_arm = arch in ("arm64", "aarch64")

    if plat.startswith("win"):
        return PlatformTarget.WINDOWS_ARM64 if is_arm else PlatformTarget.WINDOWS_X86_64
    if plat == "darwin":
        return PlatformTarget.MACOS_APPLE_SILICON if is_arm else PlatformTarget.MACOS_X86_64
    return PlatformTarget.LINUX_ARM64 if is_arm else PlatformTarget.LINUX_X86_64


def accelerator_plan_for_target(target: PlatformTarget) -> AcceleratorPlan:
    """Return ordered ONNX Runtime execution providers for each rollout target."""
    if target == PlatformTarget.WINDOWS_ARM64:
        return AcceleratorPlan(
            target=target,
            preferred_providers=("QNNExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"),
            npu_label="Qualcomm Hexagon NPU (QNN)",
            supports_qnn=True,
            supports_directml=True,
            supports_coreml=False,
        )
    if target == PlatformTarget.WINDOWS_X86_64:
        return AcceleratorPlan(
            target=target,
            preferred_providers=("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
            npu_label="Windows DirectML / CPU",
            supports_qnn=False,
            supports_directml=True,
            supports_coreml=False,
        )
    if target == PlatformTarget.MACOS_APPLE_SILICON:
        return AcceleratorPlan(
            target=target,
            preferred_providers=("CoreMLExecutionProvider", "CPUExecutionProvider"),
            npu_label="Apple Neural Engine (CoreML)",
            supports_qnn=False,
            supports_directml=False,
            supports_coreml=True,
        )
    return AcceleratorPlan(
        target=target,
        preferred_providers=("CPUExecutionProvider",),
        npu_label="CPU Execution",
    )


class _DefaultFilesystem:
    def to_long_path(self, path: str | Path) -> str:
        return to_long_path(path)

    def strip_long_path(self, path: str | Path) -> str:
        return strip_long_path(path)

    def join_rel_path(self, root: str | Path, rel_path: str | Path) -> str:
        return join_rel_path(root, rel_path)


class _WindowsDriveProvider:
    def discover_drives(self) -> list[DriveInfo]:
        return _win32_discover_drives()

    def resolve_volume_for_path(self, path: str | Path) -> DriveInfo:
        return _win32_resolve_volume(path)


class _PosixDriveProvider:
    """macOS /Volumes + Linux /media /mnt /run/media USB & external storage discovery."""

    def discover_drives(self) -> list[DriveInfo]:
        if sys.platform == "win32":
            return _win32_discover_drives()
        mounts: list[Path] = [Path("/")]
        if sys.platform == "darwin":
            vol_root = Path("/Volumes")
            if vol_root.is_dir():
                for child in sorted(vol_root.iterdir()):
                    if child.is_dir() and not child.is_symlink():
                        mounts.append(child)
        else:
            for base in (Path("/media"), Path("/mnt"), Path("/run/media")):
                if not base.is_dir():
                    continue
                try:
                    for child in sorted(base.iterdir()):
                        if child.is_dir():
                            mounts.append(child)
                except OSError:
                    pass
        seen: set[str] = set()
        drives: list[DriveInfo] = []
        for mp in mounts:
            key = os.path.abspath(str(mp))
            if key in seen:
                continue
            seen.add(key)
            try:
                usage = shutil.disk_usage(key)
                total, free = usage.total, usage.free
            except OSError:
                total, free = 0, 0
            is_root = key == "/"
            drives.append(
                DriveInfo(
                    drive_letter=key,
                    label="Macintosh HD" if (sys.platform == "darwin" and is_root) else (mp.name or "Root"),
                    serial_number=f"POSIX-{abs(hash(key)) & 0xFFFFFFFF:08X}",
                    filesystem="APFS" if sys.platform == "darwin" else "POSIX",
                    drive_type="FIXED" if is_root else "REMOVABLE",
                    partition_style="GPT",
                    media_type="SSD" if is_root else "REMOVABLE",
                    total_bytes=total,
                    free_bytes=free,
                    is_system_drive=is_root,
                    mft_fastpath_capable=False,
                    mft_status_reason="POSIX scandir fast traversal",
                )
            )
        return drives

    def resolve_volume_for_path(self, path: str | Path) -> DriveInfo:
        return _win32_resolve_volume(path)


class _WindowsOCRProvider:
    @property
    def backend_name(self) -> str:
        return "WinRT OCR (Windows.Media.Ocr)"

    def is_available(self) -> bool:
        try:
            from mitodam.core.winrt_ocr import WinRTOCREngine

            return WinRTOCREngine().available
        except Exception:
            return False

    def recognize_text(self, image_path: str | Path) -> str:
        try:
            from mitodam.core.winrt_ocr import WinRTOCREngine

            res = WinRTOCREngine().recognize(str(image_path))
            return str(getattr(res, "text", "") or "")
        except Exception:
            return ""


class _MacOSVisionOCRStub:
    """macOS Apple Vision framework OCR adapter boundary (future native rollout)."""

    @property
    def backend_name(self) -> str:
        return "Apple Vision OCR (VNRecognizeTextRequest — planned)"

    def is_available(self) -> bool:
        return False

    def recognize_text(self, image_path: str | Path) -> str:
        _ = image_path
        return ""


class _FallbackOCRProvider:
    @property
    def backend_name(self) -> str:
        return "No OS OCR backend (graceful absent-signal fallback)"

    def is_available(self) -> bool:
        return False

    def recognize_text(self, image_path: str | Path) -> str:
        _ = image_path
        return ""


class _WindowsBackdrop:
    def apply_backdrop(self, hwnd: int, *, dark_mode: bool = True) -> bool:
        return _win32_apply_backdrop(hwnd, dark_mode=dark_mode, backdrop=BackdropMode.ACRYLIC)


class _NoOpBackdrop:
    def apply_backdrop(self, hwnd: int, *, dark_mode: bool = True) -> bool:
        _ = (hwnd, dark_mode)
        return False


def build_platform_runtime(
    *,
    sys_platform: str | None = None,
    machine: str | None = None,
) -> PlatformRuntime:
    """Construct a PlatformRuntime for the specified (or current) OS + architecture."""
    target = detect_platform_target(sys_platform=sys_platform, machine=machine)
    accel = accelerator_plan_for_target(target)
    fs: PlatformFilesystem = _DefaultFilesystem()

    if target in (PlatformTarget.WINDOWS_ARM64, PlatformTarget.WINDOWS_X86_64):
        drives: PlatformDriveProvider = _WindowsDriveProvider()
        ocr: PlatformOCRProvider = _WindowsOCRProvider()
        backdrop: PlatformWindowBackdrop = _WindowsBackdrop()
    elif target in (PlatformTarget.MACOS_APPLE_SILICON, PlatformTarget.MACOS_X86_64):
        drives = _PosixDriveProvider()
        ocr = _MacOSVisionOCRStub()
        backdrop = _NoOpBackdrop()
    else:
        drives = _PosixDriveProvider()
        ocr = _FallbackOCRProvider()
        backdrop = _NoOpBackdrop()

    return PlatformRuntime(
        target=target,
        accelerator=accel,
        drives=drives,
        ocr=ocr,
        backdrop=backdrop,
        filesystem=fs,
    )


@lru_cache(maxsize=1)
def get_platform_runtime() -> PlatformRuntime:
    """Return the cached PlatformRuntime for the current machine."""
    return build_platform_runtime()
