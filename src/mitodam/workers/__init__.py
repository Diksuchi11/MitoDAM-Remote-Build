"""Background worker pools and Qt pipeline orchestration for MitoDAM.

Lazy exports (PEP 562) — see mitodam/core/__init__.py for why: eager
package inits put numpy/cv2/PIL on the app-startup path.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY: dict[str, str] = {
    "AdaptiveHashPool": ".hash_pool",
    "ImageFingerprint": ".hash_pool",
    "VideoFingerprint": ".hash_pool",
    "compute_full_blake3": ".hash_pool",
    "compute_image_fingerprint": ".hash_pool",
    "compute_partial_blake3": ".hash_pool",
    "compute_video_fingerprint": ".hash_pool",
    "hamming_distance_64": ".hash_pool",
    "signed64_to_uint64": ".hash_pool",
    "uint64_to_signed64": ".hash_pool",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    mod_name = _LAZY.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
