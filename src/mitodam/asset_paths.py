"""Single source of truth for bundled-asset locations.

Why this module exists (14 Dec 2026 user test): every model-discovery
site used ``Path(__file__).resolve().parents[3] / "assets" / "models"``.
That is correct in a source checkout (``src/mitodam/workers/x.py`` ->
repo root -> ``assets/``) but WRONG in the PyInstaller onedir bundle,
where modules live at ``<bundle>/_internal/mitodam/workers/x.py`` and
assets at ``<bundle>/_internal/assets/`` — parents[3] is the bundle
root, so the code looked in ``<bundle>/assets/models``, which does not
exist. Result on the user's laptop: DINOv3, SigLIP 2 and InsightFace
were bundled (1.9 GB of models in the installer) but never found, so
dedupe silently fell back to the classical embedder and People /
semantic Utilities never ran. The UI icon/font resolver
(``ui/theme/tokens.resolve_asset_path``) already handled this via
``sys._MEIPASS``; the model code did not.

Resolution order:
1. Frozen (PyInstaller): ``sys._MEIPASS / assets`` (== ``_internal/assets``).
2. Source checkout: repo root ``assets`` (parents[2] of this file:
   ``src/mitodam/asset_paths.py`` -> ``src`` -> repo root).
3. Fallback candidates next to the executable / cwd, for portable
   layouts where assets sit beside the .exe.
"""

from __future__ import annotations

import sys
from pathlib import Path


def _candidate_assets_dirs() -> list[Path]:
    cands: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / "assets")
    # Source checkout: src/mitodam/asset_paths.py -> parents[2] = repo root.
    cands.append(Path(__file__).resolve().parents[2] / "assets")
    # Frozen onedir without _MEIPASS (defensive): _internal/assets next
    # to the executable, then assets beside the executable.
    exe_dir = Path(sys.executable).resolve().parent
    cands.append(exe_dir / "_internal" / "assets")
    cands.append(exe_dir / "assets")
    # De-duplicate, keep order.
    seen: set[str] = set()
    out: list[Path] = []
    for c in cands:
        k = str(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def assets_dir() -> Path:
    """First existing bundled ``assets`` directory (or the primary candidate)."""
    cands = _candidate_assets_dirs()
    for c in cands:
        if c.is_dir():
            return c
    return cands[0]


def models_dir() -> Path:
    """Directory holding the bundled ONNX models (``assets/models``)."""
    return assets_dir() / "models"


def resolve_asset(*parts: str) -> Path:
    """Resolve ``assets/<parts...>`` in dev and frozen layouts."""
    return assets_dir().joinpath(*parts)
