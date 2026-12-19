"""DINOv3 ViT near-duplicate verifier (vision-model switch, 2026-12-14).

Master Plan Stage 2: DINOv3 runs ONLY on candidate pairs (SigLIP 2
similarity > 0.88 OR timestamp delta < 10 s) and a pair is a
near-duplicate when DINOv3 cosine >= 0.92 AND aspect ratios match.
Models perceive, deterministic logic decides — the gating rules live
in ``evaluate_near_duplicate`` below, not in the model.

Which verifier ships was settled by the unbiased candidate
evaluation in BUILD_2026-12-14-vision-model-switch.md: DINOv3 ViT
int8 (Small default — best pure F1 on S100 and the harder set, and
the fastest neural candidate) replaced both DINOv2 and the Phase 2
ConvNeXt candidate. ``MITODAM_DINOV3=off`` disables it.

Licence: DINOv3 License (custom, gated) — bundled for the owner's
personal, non-commercial use (see ``assets/models/DINOV3_LICENSE.txt``).
The ViT int8 graphs load in ONNX Runtime as published (the ConvNeXt
exports needed ``scripts/patch_dinov3_onnx.py``; they are no longer
bundled).

Lazy loading mirrors the other engines: probe-only construction,
session on first embedding, provider priority QNN -> DirectML ->
CUDA -> CPU. Preprocessing: 224x224 shortest-edge resize + centre
crop, ImageNet mean/std. Embedding = CLS token (384-d Small,
768-d Base, 1024-d Large), L2-normalized.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mitodam.workers.vision_embedder import (
    _PROVIDER_PRIORITY,
    _detect_ort_provider,
    _get_onnxruntime,
    total_ram_gb,
)

try:
    from PIL import Image

    HAS_PILLOW = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    HAS_PILLOW = False

try:
    import cv2  # type: ignore[import-untyped]

    HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

DINOV3_EMBEDDING_DIM = 384  # Small (default) CLS dim; see DINOV3_VARIANTS
DINOV3_INPUT_SIZE = 224
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Master Plan / Vision Pipeline §3B starting thresholds (uncalibrated).
CANDIDATE_SIGLIP_SIM_THRESHOLD = 0.88
CANDIDATE_TIME_DELTA_SECONDS = 10.0
NEAR_DUPLICATE_COSINE_THRESHOLD = 0.92
# Aspect-ratio match tolerance: relative difference <= 2% (deterministic
# guard so a crop that changes framing is not auto-merged as a burst
# frame; cropped copies remain review-queue material).
ASPECT_RATIO_TOLERANCE = 0.02

DINOV3_VARIANTS: dict[str, tuple[str, str, int]] = {
    # variant -> (model subdir under assets/models, model tag, CLS dim)
    "small": ("dinov3_vit_small", "dinov3-vit-small-int8", 384),
    "base": ("dinov3_vit_base", "dinov3-vit-base-int8", 768),
    "large": ("dinov3_vit_large", "dinov3-vit-large-int8", 1024),
}
_VARIANT_ALIASES = {"tiny": "small", "light": "small", "standard": "base", "max": "large"}
_MODEL_FILE = "model_quantized.onnx"


def _models_dir() -> Path:
    from mitodam.asset_paths import models_dir

    return models_dir()


def is_candidate_pair(
    *,
    siglip_similarity: float | None,
    time_delta_seconds: float | None,
) -> bool:
    """Stage 2 trigger: SigLIP sim > 0.88 OR |dt| < 10 s (plan §3B)."""
    if siglip_similarity is not None and siglip_similarity > CANDIDATE_SIGLIP_SIM_THRESHOLD:
        return True
    if time_delta_seconds is not None and abs(time_delta_seconds) < CANDIDATE_TIME_DELTA_SECONDS:
        return True
    return False


def aspect_ratios_match(
    size_a: tuple[int, int] | None,
    size_b: tuple[int, int] | None,
    *,
    tolerance: float = ASPECT_RATIO_TOLERANCE,
) -> bool:
    """True when both (w, h) aspect ratios agree within tolerance.

    Unknown dimensions do not match — the deterministic guard fails
    closed so an unverifiable pair is never auto-merged.
    """
    if not size_a or not size_b:
        return False
    wa, ha = size_a
    wb, hb = size_b
    if wa <= 0 or ha <= 0 or wb <= 0 or hb <= 0:
        return False
    ra = wa / ha
    rb = wb / hb
    return abs(ra - rb) / max(ra, rb) <= tolerance


@dataclass(frozen=True, slots=True)
class NearDuplicateVerdict:
    is_candidate: bool
    is_near_duplicate: bool
    cosine: float | None
    reason: str


def evaluate_near_duplicate(
    *,
    siglip_similarity: float | None,
    time_delta_seconds: float | None,
    verifier_cosine: float | None,
    size_a: tuple[int, int] | None,
    size_b: tuple[int, int] | None,
) -> NearDuplicateVerdict:
    """Deterministic Stage 2 decision for one candidate pair.

    Near-duplicate iff the pair is a candidate (SigLIP/time trigger)
    AND verifier cosine >= 0.92 AND aspect ratios match. A missing
    verifier cosine (model unavailable) never confirms.
    """
    candidate = is_candidate_pair(
        siglip_similarity=siglip_similarity,
        time_delta_seconds=time_delta_seconds,
    )
    if not candidate:
        return NearDuplicateVerdict(False, False, verifier_cosine, "not_a_candidate")
    if verifier_cosine is None:
        return NearDuplicateVerdict(True, False, None, "verifier_unavailable")
    if verifier_cosine < NEAR_DUPLICATE_COSINE_THRESHOLD:
        return NearDuplicateVerdict(True, False, verifier_cosine, "cosine_below_threshold")
    if not aspect_ratios_match(size_a, size_b):
        return NearDuplicateVerdict(True, False, verifier_cosine, "aspect_ratio_mismatch")
    return NearDuplicateVerdict(True, True, verifier_cosine, "cosine_and_aspect_match")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8 or va.shape != vb.shape:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _default_batch_size() -> int:
    ram = total_ram_gb()
    if ram is None:
        return 8
    if ram >= 16.0:
        return 16
    if ram >= 8.0:
        return 8
    return 4


class Dinov3Embedder:
    """Lazy DINOv3 ViT (Small default; Base/Large selectable) embedder."""

    def __init__(
        self,
        variant: str = "small",
        model_path: str | Path | None = None,
        batch_size: int | None = None,
    ) -> None:
        v = _VARIANT_ALIASES.get(variant, variant)
        self.variant = v if v in DINOV3_VARIANTS else "small"
        subdir, self._tag, self.embedding_dim = DINOV3_VARIANTS[self.variant]
        if model_path:
            p = Path(model_path)
            self._model_file: Path | None = p if p.is_file() else None
        else:
            cand = _models_dir() / subdir / _MODEL_FILE
            self._model_file = cand if cand.is_file() else None
        self.batch_size = max(1, int(batch_size)) if batch_size else _default_batch_size()
        self._session = None
        self._input_name: str | None = None
        self._provider_id = ""
        self._session_attempted = False

    @property
    def model_tag(self) -> str:
        if self._provider_id:
            return f"{self._tag}:{self._provider_id}"
        return self._tag

    @property
    def is_available(self) -> bool:
        return self._model_file is not None and _detect_ort_provider() is not None

    @property
    def session_created(self) -> bool:
        return self._session is not None

    def ensure_session(self) -> bool:
        if self._session is not None:
            return True
        if self._session_attempted:
            return False
        self._session_attempted = True
        if os.environ.get("MITODAM_DINOV3", "").strip().lower() in ("off", "0", "disabled"):
            return False
        ort = _get_onnxruntime()
        if ort is None or self._model_file is None:
            return False
        available = set(ort.get_available_providers())
        for ep_id, _tier, _label in _PROVIDER_PRIORITY:
            if ep_id not in available:
                continue
            try:
                providers = [ep_id]
                if ep_id != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
                    providers.append("CPUExecutionProvider")
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(self._model_file), sess_options=sess_opts, providers=providers
                )
                self._input_name = self._session.get_inputs()[0].name
                self._provider_id = ep_id
                return True
            except Exception:
                self._session = None
                continue
        return False

    @staticmethod
    def _preprocess(rgb: np.ndarray) -> np.ndarray:
        """Shortest-edge resize + centre crop 224."""
        s = DINOV3_INPUT_SIZE
        h, w = rgb.shape[:2]
        scale = s / max(1, min(h, w))
        nw, nh = max(s, int(round(w * scale))), max(s, int(round(h * scale)))
        if HAS_OPENCV and cv2 is not None:
            resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            y0, x0 = (nh - s) // 2, (nw - s) // 2
            arr = resized[y0 : y0 + s, x0 : x0 + s].astype(np.float32) / 255.0
        elif HAS_PILLOW and Image is not None:
            pil = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
            y0, x0 = (nh - s) // 2, (nw - s) // 2
            arr = np.asarray(pil.crop((x0, y0, x0 + s, y0 + s)), dtype=np.float32) / 255.0
        else:  # pragma: no cover
            arr = np.asarray(rgb[:s, :s], dtype=np.float32) / 255.0
            if arr.shape[0] < s or arr.shape[1] < s:
                arr = np.pad(arr, ((0, s - arr.shape[0]), (0, s - arr.shape[1]), (0, 0)), mode="edge")
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)

    def embed_rgb_batch(self, rgb_list: Sequence[np.ndarray]) -> list[np.ndarray]:
        """L2-normalized CLS embeddings (dim per variant). [] when unavailable."""
        if not rgb_list:
            return []
        if not self.ensure_session():
            return []
        assert self._session is not None and self._input_name is not None
        out: list[np.ndarray] = []
        try:
            for start in range(0, len(rgb_list), self.batch_size):
                chunk = list(rgb_list[start : start + self.batch_size])
                batch = np.stack([self._preprocess(rgb) for rgb in chunk], axis=0)
                batch = (batch - _MEAN) / _STD
                outputs = self._session.run(None, {self._input_name: batch})
                # CLS token: last_hidden_state is [N, tokens, dim],
                # token 0 is the global representation. A 2-D pooler
                # output of the same dim is accepted as a fallback.
                emb = None
                for candidate in outputs:
                    arr = np.asarray(candidate, dtype=np.float32)
                    if arr.ndim == 3 and arr.shape[2] == self.embedding_dim:
                        emb = arr[:, 0, :]
                        break
                    if arr.ndim == 2 and arr.shape[1] == self.embedding_dim:
                        emb = arr
                        break
                if emb is None:
                    return []
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = emb / np.maximum(norms, 1e-8)
                out.extend(emb[i] for i in range(emb.shape[0]))
        except Exception:
            return []
        return out
