"""Windows 11 DWM Mica / Acrylic Liquid Glass backdrop helper (ARM64 + x86_64)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
from enum import IntEnum


class BackdropMode(IntEnum):
    """Windows 11 DWM_SYSTEMBACKDROP_TYPE values (build 22621+)."""

    AUTO = 0
    NONE = 1
    MICA = 2        # DWMSBT_MAINWINDOW (subtle desktop tint)
    ACRYLIC = 3     # DWMSBT_TRANSIENTWINDOW (frosted translucent glass)
    MICA_ALT = 4    # DWMSBT_TABBEDWINDOW (richer Liquid Glass tint)


# DWM Window Attributes
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_SYSTEMBACKDROP_TYPE = 38

DWMWCP_ROUND = 2


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


def is_win11_backdrop_supported() -> bool:
    """Return True on Windows 11 22H2+ (build 22621+) where DWMWA_SYSTEMBACKDROP_TYPE works."""
    if sys.platform != "win32":
        return False
    try:
        return sys.getwindowsversion().build >= 22621
    except Exception:
        return False


def apply_window_backdrop(
    hwnd: int,
    *,
    dark_mode: bool = True,
    backdrop: BackdropMode = BackdropMode.MICA_ALT,
    extend_frame: bool = True,
) -> bool:
    """Apply native Windows 11 Mica/Acrylic glassmorphism attributes to a Qt QWidget HWND.

    Safe no-op on Windows 10 older builds or non-Windows platforms.
    """
    if sys.platform != "win32" or not hwnd:
        return False

    try:
        dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)
        set_attr = dwmapi.DwmSetWindowAttribute
        set_attr.argtypes = [wt.HWND, wt.DWORD, ctypes.c_void_p, wt.DWORD]
        set_attr.restype = ctypes.c_long

        hwnd_val = wt.HWND(int(hwnd))

        # 1. Immersive Dark / Light Titlebar & Backdrop Tone
        dark_val = ctypes.c_int(1 if dark_mode else 0)
        set_attr(hwnd_val, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(dark_val), ctypes.sizeof(dark_val))

        # 2. Rounded Windows 11 Window Corners
        corner_val = ctypes.c_int(DWMWCP_ROUND)
        set_attr(hwnd_val, DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(corner_val), ctypes.sizeof(corner_val))

        # 3. Extend glass frame into client area for full-window translucency
        if extend_frame:
            extend_fn = dwmapi.DwmExtendFrameIntoClientArea
            extend_fn.argtypes = [wt.HWND, ctypes.POINTER(_MARGINS)]
            extend_fn.restype = ctypes.c_long
            margins = _MARGINS(-1, -1, -1, -1)
            extend_fn(hwnd_val, ctypes.byref(margins))

        # 4. System Backdrop (Mica / Acrylic / Mica Alt) on Windows 11 22H2+
        if is_win11_backdrop_supported():
            backdrop_val = ctypes.c_int(int(backdrop))
            hr = set_attr(
                hwnd_val,
                DWMWA_SYSTEMBACKDROP_TYPE,
                ctypes.byref(backdrop_val),
                ctypes.sizeof(backdrop_val),
            )
            return hr == 0
        return True
    except Exception:
        return False
