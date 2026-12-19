"""Security hardening, GB/TB formatting consistency, and alpha-aware exact pixel tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PIL import Image

from mitodam.config import AppSettings
from mitodam.platform.win32_paths import (
    assert_path_within_root,
    redact_secrets,
    sanitize_rel_path,
)
from mitodam.ui.theme.tokens import format_bytes
from mitodam.workers.hash_pool import compute_pixel_blake3


def test_gb_tb_display_formatting_never_uses_gib_or_tib() -> None:
    for size in (0, 512, 1024, 1024**2 * 25, 1024**3 * 4, 1024**4 * 2):
        text = format_bytes(size, include_exact=True)
        assert "GiB" not in text
        assert "TiB" not in text
        assert "MiB" not in text
        assert "KiB" not in text

    assert format_bytes(1024**3) == "1.00 GB"
    assert format_bytes(1024**4) == "1.00 TB"
    assert format_bytes(1024**3, include_exact=True) == "1.00 GB (1,073,741,824 bytes)"


def test_static_ast_local_first_security_hardening() -> None:
    """Enforce zero eval/exec/pickle/subprocess/socket/http.server anywhere in src/mitodam."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "mitodam"
    banned_calls = {"eval", "exec", "compile", "__import__"}
    banned_modules = {"pickle", "marshal", "shelve", "subprocess", "socket", "http.server", "xmlrpc"}

    violations: list[str] = []
    for py_file in src_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                violations.append(f"{py_file}: banned call {node.func.id}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in banned_modules:
                        violations.append(f"{py_file}: banned import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module in banned_modules:
                violations.append(f"{py_file}: banned from-import {node.module}")

    assert violations == []

    # Cloud/network features must be strictly opt-in and disabled by default
    defaults = AppSettings()
    assert defaults.gemini_api_key == ""
    assert defaults.enable_cloud_vision_escalation is False


def test_path_traversal_and_boundary_guards(tmp_path: Path) -> None:
    allowed = tmp_path / "TargetDrive"
    allowed.mkdir()
    outside = tmp_path / "OutsideSecret"
    outside.mkdir()

    # Valid contained path passes
    ok = assert_path_within_root(allowed / "2025" / "07_July" / "photo.jpg", allowed, reject_reparse=True)
    assert str(allowed) in ok

    # Traversal attempts raise ValueError
    with pytest.raises(ValueError):
        assert_path_within_root(allowed / ".." / "OutsideSecret" / "stolen.jpg", allowed)
    with pytest.raises(ValueError):
        assert_path_within_root(outside / "stolen.jpg", allowed)
    with pytest.raises(ValueError):
        assert_path_within_root(str(allowed) + "\x00bad.jpg", allowed)

    with pytest.raises(ValueError):
        sanitize_rel_path("..\\..\\Windows\\System32\\cmd.exe")
    with pytest.raises(ValueError):
        sanitize_rel_path("C:\\Windows\\win.ini")
    assert sanitize_rel_path("2025/07_July/Event") == "2025\\07_July\\Event"

    # Secret redaction scrubs API keys from error messages
    redacted = redact_secrets("HTTP 403 for https://generativelanguage.googleapis.com/v1?key=AIzaSySecret123&alt=json")
    assert "AIzaSySecret123" not in redacted
    assert "key=[REDACTED]" in redacted


def test_alpha_aware_exact_pixel_precision(tmp_path: Path) -> None:
    """Opaque PNG vs BMP matches 100% exact pixel; transparent PNGs with different alpha do NOT."""
    opaque_rgb = Image.new("RGB", (64, 64), (20, 120, 220))
    opaque_rgba = opaque_rgb.convert("RGBA")  # All alpha == 255

    p_png = tmp_path / "opaque.png"
    p_bmp = tmp_path / "opaque.bmp"
    opaque_rgba.save(p_png, format="PNG")
    opaque_rgb.save(p_bmp, format="BMP")

    h_png = compute_pixel_blake3(p_png)
    h_bmp = compute_pixel_blake3(p_bmp)
    assert h_png is not None and h_png == h_bmp

    # Same RGB pixels, but one has real transparency hole (alpha=0) -> MUST NOT match opaque or different alpha!
    trans_a = opaque_rgb.convert("RGBA")
    trans_a.putpixel((10, 10), (20, 120, 220, 0))
    p_trans_a = tmp_path / "trans_a.png"
    trans_a.save(p_trans_a, format="PNG")

    trans_b = opaque_rgb.convert("RGBA")
    trans_b.putpixel((20, 20), (20, 120, 220, 0))
    p_trans_b = tmp_path / "trans_b.png"
    trans_b.save(p_trans_b, format="PNG")

    h_ta = compute_pixel_blake3(p_trans_a)
    h_tb = compute_pixel_blake3(p_trans_b)
    assert h_ta is not None and h_tb is not None
    assert h_ta != h_png
    assert h_ta != h_tb
