"""Lazy heavy-module proxies for startup speed.

Importing cv2 / numpy / PIL at module import time costs hundreds of ms
natively and far more under x64-on-ARM Prism emulation — and the UI
import chain (main_window -> gallery_view -> async_loader /
gallery_classifier) pulled all of them in before the first frame.
These proxies defer the real import until first attribute use, which
for thumbnails/classification happens on background threads after the
window is visible.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any


def module_available(name: str) -> bool:
    """True if ``name`` is importable, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class LazyModule:
    """Proxy that imports ``name`` on first attribute access."""

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_lazy_name", name)
        object.__setattr__(self, "_lazy_mod", None)

    def _load(self) -> Any:
        mod = object.__getattribute__(self, "_lazy_mod")
        if mod is None:
            mod = importlib.import_module(object.__getattribute__(self, "_lazy_name"))
            object.__setattr__(self, "_lazy_mod", mod)
        return mod

    @property
    def is_loaded(self) -> bool:
        return object.__getattribute__(self, "_lazy_mod") is not None

    def __getattr__(self, item: str) -> Any:
        return getattr(self._load(), item)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "loaded" if self.is_loaded else "not loaded"
        return f"<LazyModule {object.__getattribute__(self, '_lazy_name')!r} ({state})>"
