"""Cross-platform abstraction interfaces for MitoDAM v2.

Primary target: Windows 11 ARM64 (Qualcomm Hexagon NPU ``QNNExecutionProvider``,
``WinRT OCR``, ``PySide6``, Win32 DWM & IOCTL storage enumeration).

Rollout roadmap targets kept cleanly behind these protocols:
- Windows x86_64 (DirectML / CPU, WinRT OCR, Win32 DWM)
- macOS Apple Silicon (CoreML / Apple Neural Engine, Vision OCR, NSVisualEffectView, DiskArbitration)
- Linux (CPU / OpenCV headless CI & dev)

Core pipeline logic (scanner, deduplicator, metadata engine, organizer,
recovery engine, transaction manager) depends ONLY on these interfaces and
never hardcodes OS-specific calls directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from .win32_drives import DriveInfo


class PlatformTarget(StrEnum):
    WINDOWS_ARM64 = "windows-arm64"
    WINDOWS_X86_64 = "windows-x86_64"
    MACOS_APPLE_SILICON = "macos-arm64"
    MACOS_X86_64 = "macos-x86_64"
    LINUX_ARM64 = "linux-arm64"
    LINUX_X86_64 = "linux-x86_64"


@dataclass(frozen=True, slots=True)
class AcceleratorPlan:
    """Ordered hardware execution-provider plan for local vision/face inference."""

    target: PlatformTarget
    preferred_providers: tuple[str, ...]
    npu_label: str
    supports_qnn: bool = False
    supports_directml: bool = False
    supports_coreml: bool = False


@runtime_checkable
class PlatformDriveProvider(Protocol):
    """OS-abstracted drive, USB, and external/phone storage discovery."""

    def discover_drives(self) -> list[DriveInfo]: ...

    def resolve_volume_for_path(self, path: str | Path) -> DriveInfo: ...


@runtime_checkable
class PlatformOCRProvider(Protocol):
    """OS-abstracted local on-device OCR provider (WinRT OCR / Apple Vision / fallback)."""

    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def recognize_text(self, image_path: str | Path) -> str: ...


@runtime_checkable
class PlatformWindowBackdrop(Protocol):
    """OS-abstracted native translucent backdrop / dark titlebar controller."""

    def apply_backdrop(self, hwnd: int, *, dark_mode: bool = True) -> bool: ...


@runtime_checkable
class PlatformFilesystem(Protocol):
    """OS-abstracted path normalization, long-path handling, and timestamp sync."""

    def to_long_path(self, path: str | Path) -> str: ...

    def strip_long_path(self, path: str | Path) -> str: ...

    def join_rel_path(self, root: str | Path, rel_path: str | Path) -> str: ...


@dataclass(frozen=True, slots=True)
class PlatformRuntime:
    """Bundled platform services resolved once at runtime."""

    target: PlatformTarget
    accelerator: AcceleratorPlan
    drives: PlatformDriveProvider
    ocr: PlatformOCRProvider
    backdrop: PlatformWindowBackdrop
    filesystem: PlatformFilesystem
