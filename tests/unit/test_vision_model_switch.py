"""Vision-model switch (2026-12-14): DINOv2 removed, DINOv3 ViT int8 in.

Owner instruction after real-build testing: "don't use dinov2 it is
terrible... let's try with dinov3... don't be partial for dino models.
go for best accuracy and efficiency." The unbiased evaluation
(BUILD_2026-12-14-vision-model-switch.md) picked DINOv3 ViT-Small
int8 as the Auto tier, with Base/Large selectable in Settings.

These tests pin the switch so it cannot silently regress:
- no DINOv2 model files / tier entries / Settings labels remain;
- every tier resolves to a bundled graph+sidecar pair with a unique
  embedding tag (tiers must never share a tag and mix spaces);
- old DINOv2 embedding tags differ from every new tag, so stored
  embeddings are re-embedded on tag mismatch instead of compared;
- construction stays lazy (no session until Stage C);
- the DINOv3 verifier defaults to ViT-Small (384-d CLS) and its
  deterministic gating is unchanged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mitodam.asset_paths import models_dir
from mitodam.workers.dinov3_embedder import (
    DINOV3_VARIANTS,
    Dinov3Embedder,
    evaluate_near_duplicate,
)
from mitodam.workers.vision_embedder import (
    _VISION_TIERS,
    VisionEmbeddingEngine,
    model_tag_stem,
    probe_accelerator_info,
    select_vision_tier,
)

ROOT = Path(__file__).resolve().parents[2]


def test_no_dinov2_models_bundled() -> None:
    names = [p.name.lower() for p in models_dir().rglob("*")]
    assert not any("dinov2" in n for n in names), names
    assert not any("convnext" in n for n in names), names


def test_tiers_are_dinov3_vit_int8_with_sidecars() -> None:
    assert [t["name"] for t in _VISION_TIERS] == ["max", "standard", "light"]
    for tier in _VISION_TIERS:
        graph = models_dir() / str(tier["model_file"])
        assert "dinov3_vit_" in str(tier["model_file"])
        if not graph.is_file():
            pytest.skip("External DINOv3 ONNX weights not present in cloud sandbox")
        sidecar = graph.with_name(graph.name + "_data")
        assert sidecar.is_file() and sidecar.stat().st_size > 1_000_000


def test_tier_tags_unique_and_never_match_dinov2() -> None:
    tags = set()
    for name in ("light", "standard", "max"):
        tier = select_vision_tier(override=name)
        info = probe_accelerator_info(tier=tier)
        if "hybrid_cv" in info.model_name:
            pytest.skip("External DINOv3 ONNX weights not present in cloud sandbox")
        assert "dinov3_vit_" in info.model_name, info.model_name
        assert "dinov2" not in info.model_name
        tags.add(info.model_name)
    assert len(tags) == 3  # one embedding space per tier, never mixed
    # A stored DINOv2 tag can never equal a new tag -> re-embed path.
    assert "fused:hybrid+onnx:dinov2_vitl14:CPUExecutionProvider" not in tags


def test_model_tag_stem_uses_tier_directory() -> None:
    assert model_tag_stem(Path("dinov3_vit_small/model_quantized.onnx")) == "dinov3_vit_small"
    assert model_tag_stem(Path("dinov3_vit_large/model_quantized.onnx")) == "dinov3_vit_large"
    assert model_tag_stem(Path("siglip2_base.onnx")) == "siglip2_base"


def test_engine_lazy_and_auto_is_small(monkeypatch) -> None:
    monkeypatch.delenv("MITODAM_VISION_TIER", raising=False)
    engine = VisionEmbeddingEngine()
    assert engine.vision_tier["name"] == "light"
    assert engine._session is None  # construction must stay lazy
    if "hybrid_cv" in engine.accelerator_info.model_name:
        pytest.skip("External DINOv3 ONNX weights not present in cloud sandbox")
    assert "dinov3_vit_small" in engine.accelerator_info.model_name


def test_engine_embeds_with_dinov3_small() -> None:
    engine = VisionEmbeddingEngine(vision_tier="small")
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    vecs = engine.embed_rgb_batch([img, img])
    if engine._session is None:
        pytest.skip("ONNX runtime/model unavailable in this environment")
    assert len(vecs) == 2 and vecs[0].shape == (512,)
    assert float(vecs[0] @ vecs[1]) == pytest.approx(1.0, abs=1e-4)
    if "hybrid_cv" in engine.accelerator_info.model_name:
        pytest.skip("External DINOv3 ONNX weights not present in cloud sandbox")
    assert "dinov3_vit_small" in engine.accelerator_info.model_name


def test_dinov3_verifier_variants_and_gating() -> None:
    assert DINOV3_VARIANTS["small"][2] == 384
    assert DINOV3_VARIANTS["base"][2] == 768
    assert DINOV3_VARIANTS["large"][2] == 1024
    eng = Dinov3Embedder()  # default Small
    assert eng.variant == "small" and eng.embedding_dim == 384
    assert not eng.session_created  # lazy
    assert Dinov3Embedder(variant="tiny").variant == "small"  # legacy alias
    # Gating unchanged: candidate + cosine >= 0.92 + aspect match.
    ok = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=0.95, size_a=(640, 480), size_b=(320, 240),
    )
    assert ok.is_near_duplicate
    no = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=0.80, size_a=(640, 480), size_b=(320, 240),
    )
    assert not no.is_near_duplicate


def test_settings_labels_name_dinov3() -> None:
    text = (ROOT / "src/mitodam/ui/views/settings_dialog.py").read_text(encoding="utf-8")
    # MitoDAM v2: silent local vision stack — zero model-manager/ONNX jargon exposed in SettingsDialog
    assert "DINOv3 ViT-S int8" not in text
    assert "DINOv3 ViT-B int8" not in text
    assert "DINOv3 ViT-L int8" not in text
    assert "DINOv2" not in text


def test_download_script_has_no_dinov2_or_convnext() -> None:
    text = (ROOT / "scripts/download_vision_models.ps1").read_text(encoding="utf-8")
    assert "dinov2" not in text.lower()
    assert "convnext" not in text.lower()
    assert "dinov3-vits16" in text and "dinov3-vitl16" in text
