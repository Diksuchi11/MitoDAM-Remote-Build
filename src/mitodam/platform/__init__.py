"""Cross-platform OS integration layer (Primary: Windows 11 ARM64; Rollout: Windows x86_64 & macOS Apple Silicon)."""

from .interfaces import (
    AcceleratorPlan,
    PlatformDriveProvider,
    PlatformFilesystem,
    PlatformOCRProvider,
    PlatformRuntime,
    PlatformTarget,
    PlatformWindowBackdrop,
)
from .registry import accelerator_plan_for_target, build_platform_runtime, detect_platform_target, get_platform_runtime
from .win32_drives import DriveInfo, discover_drives, resolve_volume_for_path
from .win32_dwm import BackdropMode, apply_window_backdrop
from .win32_paths import (
    assert_path_within_root,
    is_reparse_point,
    is_reparse_point_entry,
    join_rel_path,
    redact_secrets,
    sanitize_rel_path,
    sanitize_windows_filename,
    strip_long_path,
    to_long_path,
)

__all__ = [
    "PlatformTarget",
    "AcceleratorPlan",
    "PlatformDriveProvider",
    "PlatformOCRProvider",
    "PlatformWindowBackdrop",
    "PlatformFilesystem",
    "PlatformRuntime",
    "detect_platform_target",
    "accelerator_plan_for_target",
    "build_platform_runtime",
    "get_platform_runtime",
    "DriveInfo",
    "discover_drives",
    "resolve_volume_for_path",
    "BackdropMode",
    "apply_window_backdrop",
    "to_long_path",
    "strip_long_path",
    "join_rel_path",
    "is_reparse_point",
    "is_reparse_point_entry",
    "sanitize_windows_filename",
    "sanitize_rel_path",
    "assert_path_within_root",
    "redact_secrets",
]
