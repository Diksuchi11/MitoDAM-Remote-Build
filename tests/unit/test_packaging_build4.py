"""Build 4 packaging tests (BUILD_2026-12-10d.md) — sandbox only.

Covers:
  S1  Gemini API key is sent as the ``x-goog-api-key`` header, never as
      a URL query parameter, in BOTH call sites (organizer event naming
      and deduplicator cloud-vision escalation). The key must not appear
      anywhere in the request URL.
  S2  The Gemini fallback still works when the network call fails.
  S3  The PyInstaller spec bundles the shipped data file
      (``events_taxonomy.json``) and the cloud package, and no longer
      lists the dead ``scipy`` / ``pywt`` hidden imports.
  S4  ``pyproject.toml`` is present at the repo root (the build scripts
      run ``pip install -e .``) and its package-data ships
      ``data/*.json``.
  S5  No ``?key=`` remains in any Gemini call site in ``src/``.

No PySide6, no cv2, no real drive, no network — ``urlopen`` is stubbed
and the captured ``Request`` is inspected instead.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.organizer import ClusterSummary, GeminiEventNamer
from mitodam.db.connection import DatabaseManager

REPO_ROOT = Path(__file__).resolve().parents[2]

_FAKE_GEMINI_OK = {
    "candidates": [
        {"content": {"parts": [{"text": "SAME_SUBJECT: test pair"}]}}
    ]
}


class _FakeResponse:
    """Minimal urlopen stub: a context manager returning canned JSON."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class _FallbackNamer:
    def name_event(self, summary: ClusterSummary) -> tuple[str, str]:
        return "Fallback_Event", "OFFLINE"


def _cluster_summary() -> ClusterSummary:
    now = datetime.now(timezone.utc)
    return ClusterSummary(
        start_dt=now,
        end_dt=now,
        file_count=4,
        photo_count=4,
        video_count=0,
        centroid_lat=None,
        centroid_lon=None,
        location_label="Rome",
        folder_hints=("Wedding",),
        camera_models=(),
    )


def _capture_request(monkeypatch, payload: dict) -> list:
    captured: list = []

    def fake_urlopen(req, timeout=None):  # noqa: ANN001, ANN202
        captured.append(req)
        return _FakeResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return captured


# ---------------------------------------------------------------------------
# S1 + S2: organizer GeminiEventNamer
# ---------------------------------------------------------------------------


def test_gemini_event_namer_sends_key_as_header_not_url(monkeypatch) -> None:
    namer = GeminiEventNamer(
        api_key="TESTKEY-ORGANIZER-123", fallback=_FallbackNamer()
    )
    captured = _capture_request(monkeypatch, _FAKE_GEMINI_OK)

    title, source = namer.name_event(_cluster_summary())

    assert source == "GEMINI"
    assert title and ":" not in title  # sanitized to a filesystem-safe title
    assert len(captured) == 1
    req = captured[0]
    # The key must travel as a header, never in the URL (Build 3 open
    # finding 1: keys in URLs can land in server/proxy logs).
    assert "TESTKEY-ORGANIZER-123" not in req.full_url
    assert "key=" not in req.full_url
    assert req.full_url.startswith(
        "https://generativelanguage.googleapis.com/v1beta/models/"
    )
    assert req.full_url.endswith(":generateContent")
    assert "TESTKEY-ORGANIZER-123" in req.headers.values()
    assert req.get_header("X-goog-api-key") == "TESTKEY-ORGANIZER-123"


def test_gemini_event_namer_falls_back_on_network_error(monkeypatch) -> None:
    import urllib.error

    def failing_urlopen(req, timeout=None):  # noqa: ANN001, ANN202
        raise urllib.error.URLError("offline in sandbox")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    namer = GeminiEventNamer(api_key="TESTKEY", fallback=_FallbackNamer())

    assert namer.name_event(_cluster_summary()) == ("Fallback_Event", "OFFLINE")


# ---------------------------------------------------------------------------
# S1: deduplicator cloud-vision escalation
# ---------------------------------------------------------------------------


def _solid_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([5, 5, size[0] - 6, size[1] - 6], outline=(255, 255, 255), width=2)
    img.save(path)


def test_cloud_vision_sends_key_as_header_not_url(tmp_path: Path, monkeypatch) -> None:
    drive = tmp_path / "MediaDrive"
    drive.mkdir()
    _solid_image(drive / "a.png", (200, 100), (30, 80, 140))
    (drive / "a_copy.png").write_bytes((drive / "a.png").read_bytes())

    db = DatabaseManager(tmp_path / "dedupe.db")
    db.initialize()
    try:
        settings = AppSettings(
            db_path=tmp_path / "dedupe.db",
            enable_cloud_vision_escalation=True,
            gemini_api_key="TESTKEY-DEDUP-456",
        )
        scanner = DriveScanner(db, settings)
        scan_res = scanner.scan(drive)
        assert scan_res.status == "SCANNED"
        engine = DeduplicationEngine(db, settings)
        summary = engine.run_full_deduplication(scan_res.run_id)
        assert summary.exact_duplicate_files >= 1

        with db.read_cursor() as cur:
            row = cur.execute(
                "SELECT group_id FROM duplicate_groups WHERE run_id = ? LIMIT 1",
                (scan_res.run_id,),
            ).fetchone()
        assert row is not None

        captured = _capture_request(monkeypatch, _FAKE_GEMINI_OK)
        ok, badge = engine.verify_group_with_cloud_vision(
            scan_res.run_id, int(row["group_id"])
        )
        assert ok is True
        assert badge.startswith("☁ SAME_SUBJECT:")
        assert len(captured) == 1
        req = captured[0]
        assert "TESTKEY-DEDUP-456" not in req.full_url
        assert "key=" not in req.full_url
        assert req.full_url.endswith(":generateContent")
        assert req.get_header("X-goog-api-key") == "TESTKEY-DEDUP-456"
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# S3–S5: spec, pyproject.toml, and no ?key= left in src/
# ---------------------------------------------------------------------------


def test_spec_bundles_taxonomy_and_cloud_and_drops_dead_imports() -> None:
    spec = (REPO_ROOT / "scripts" / "mitodam.spec").read_text(encoding="utf-8")
    assert "events_taxonomy.json" in spec
    assert '"mitodam/data"' in spec or "'mitodam/data'" in spec
    for module in (
        '"mitodam.cloud"',
        '"mitodam.cloud.models"',
        '"mitodam.cloud.providers"',
        '"mitodam.cloud.manager"',
    ):
        assert module in spec, f"cloud module missing from spec hiddenimports: {module}"
    # 2026-12-14 speed fix: scipy/pywt/imagehash are now explicitly
    # EXCLUDED (imagehash dragged 78 MB of scipy into the bundle;
    # hash_pool's pure-Pillow fallback covers pHash/dHash). They must
    # appear in excludes, never in hiddenimports.
    excludes_block = spec.split("excludes = [", 1)[1].split("]", 1)[0]
    hidden_block = spec.split("hiddenimports=[", 1)[1].split("]", 1)[0]
    for dead in ('"scipy"', '"pywt"', '"imagehash"'):
        assert dead in excludes_block, f"{dead} must stay excluded from bundle"
        assert dead not in hidden_block, f"{dead} must not be a hiddenimport"


def test_pyproject_present_and_ships_data_json() -> None:
    pyproject = REPO_ROOT / "pyproject.toml"
    assert pyproject.is_file(), (
        "pyproject.toml missing from repo root — the build scripts run "
        "`pip install --no-deps -e .` and would fail without it"
    )
    text = pyproject.read_text(encoding="utf-8")
    assert "data/*.json" in text
    assert 'package-dir = {"" = "src"}' in text


def test_no_key_query_param_left_in_gemini_call_sites() -> None:
    for name in ("organizer.py", "deduplicator.py"):
        text = (REPO_ROOT / "src" / "mitodam" / "core" / name).read_text(
            encoding="utf-8"
        )
        assert "?key=" not in text, f"?key= still present in {name}"
        assert "x-goog-api-key" in text, f"header missing in {name}"
