"""Vision-model tier choice: Settings Small/Base/Large/Auto (v0.2.1).

Covers the tier-selection logic only (no Qt, no model load):
- AppSettings normalises aliases and exposes the override (None = Auto).
- select_vision_tier honours the Settings override, with the
  MITODAM_VISION_TIER env var winning as the developer/QC override.
- Auto picks Small (light) on every machine — the measured
  accuracy+efficiency winner of the 2026-12-14 DINOv3 evaluation.
- The choice persists to settings.json (tier only, never secrets) and
  reloads; a corrupt file falls back to Auto instead of crashing.
"""

from __future__ import annotations

import json

import pytest

from mitodam import config
from mitodam.config import AppSettings, normalize_vision_model_tier
from mitodam.workers import vision_embedder
from mitodam.workers.vision_embedder import VisionEmbeddingEngine, select_vision_tier


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch):
    monkeypatch.delenv("MITODAM_VISION_TIER", raising=False)


def test_normalize_aliases_and_unknown():
    assert normalize_vision_model_tier("auto") == "auto"
    assert normalize_vision_model_tier("Small") == "light"
    assert normalize_vision_model_tier(" base ") == "standard"
    assert normalize_vision_model_tier("LARGE") == "max"
    assert normalize_vision_model_tier("max") == "max"
    assert normalize_vision_model_tier("") == "auto"
    assert normalize_vision_model_tier(None) == "auto"
    assert normalize_vision_model_tier("ultra") == "auto"


def test_app_settings_default_auto_and_override_property():
    assert AppSettings().vision_model_tier == "auto"
    assert AppSettings().resolved_vision_tier_override is None
    assert AppSettings(vision_model_tier="small").resolved_vision_tier_override == "light"
    assert AppSettings(vision_model_tier="Base").resolved_vision_tier_override == "standard"
    assert AppSettings(vision_model_tier="large").resolved_vision_tier_override == "max"
    assert AppSettings(vision_model_tier="bogus").vision_model_tier == "auto"


def test_settings_override_wins_over_ram(monkeypatch):
    monkeypatch.setattr(vision_embedder, "total_ram_gb", lambda: 8.0)
    assert select_vision_tier(override="max")["name"] == "max"
    assert select_vision_tier(override="large")["name"] == "max"
    assert select_vision_tier(override="small")["name"] == "light"
    monkeypatch.setattr(vision_embedder, "total_ram_gb", lambda: 64.0)
    assert select_vision_tier(override="light")["name"] == "light"


def test_env_var_overrides_settings(monkeypatch):
    monkeypatch.setenv("MITODAM_VISION_TIER", "standard")
    assert select_vision_tier(override="max")["name"] == "standard"
    # Env "auto" forces Auto (Small) even if Settings forces a tier.
    monkeypatch.setenv("MITODAM_VISION_TIER", "auto")
    assert select_vision_tier(override="max")["name"] == "light"
    # Unrecognised env value is ignored; Settings choice applies.
    monkeypatch.setenv("MITODAM_VISION_TIER", "nonsense")
    assert select_vision_tier(override="max")["name"] == "max"


def test_auto_picks_small_on_every_machine(monkeypatch):
    # DINOv3 ViT-Small int8 won the 2026-12-14 unbiased evaluation on
    # accuracy + efficiency, so Auto is Small regardless of RAM.
    for ram in (8.0, 16.0, 32.0, 64.0):
        monkeypatch.setattr(vision_embedder, "total_ram_gb", lambda ram=ram: ram)
        assert select_vision_tier()["name"] == "light"
        assert select_vision_tier(override="auto")["name"] == "light"
    monkeypatch.setattr(vision_embedder, "total_ram_gb", lambda: None)
    assert select_vision_tier()["name"] == "light"


def test_engine_uses_requested_tier_without_loading_model():
    engine = VisionEmbeddingEngine(vision_tier="small")
    assert engine.vision_tier["name"] == "light"
    assert engine._session is None  # construction must stay lazy


def test_persistence_round_trip_and_corrupt_file(tmp_path, monkeypatch):
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(config, "persisted_settings_path", lambda: settings_file)

    assert config.load_persisted_vision_model_tier() == "auto"  # missing file
    assert config.save_persisted_vision_model_tier("large") is True
    assert config.load_persisted_vision_model_tier() == "max"
    data = json.loads(settings_file.read_text(encoding="utf-8"))
    assert data == {"vision_model_tier": "max"}  # tier only, no secrets

    # Existing unrelated keys are preserved on save.
    data["theme"] = "liquid"
    settings_file.write_text(json.dumps(data), encoding="utf-8")
    assert config.save_persisted_vision_model_tier("auto") is True
    data = json.loads(settings_file.read_text(encoding="utf-8"))
    assert data["theme"] == "liquid"
    assert data["vision_model_tier"] == "auto"

    settings_file.write_text("{not json", encoding="utf-8")
    assert config.load_persisted_vision_model_tier() == "auto"
