"""Phase 1 (Master Plan): SigLIP 2 semantic layer — Signal 1 of two-signal Utilities.

SigLIP 2 base-patch16-224 vision tower (int8 ONNX, onnx-community export of
google/siglip2-base-patch16-224, Apache-2.0) produces a 768-d semantic
embedding per image. It is the *semantic* layer only: zero-shot Utility
anchors (receipt / passport / handwriting / illustration / screenshot /
photo) and semantic-search vectors. It must NEVER be the dedupe engine —
image-text contrastive models measure semantics, not instance identity
(measured 2026-12-11: CLIP-class S1000 F1 0.445 vs hybrid 0.98). DINOv3
in ``vision_embedder.py`` stays the identity/dedupe engine.

The text tower does NOT ship. The ~6 Utility anchor text embeddings are
precomputed offline (``scripts/generate_siglip_anchors.py``) from the
prompt ensembles below and shipped as a small JSON matrix
(``assets/models/siglip2_utility_anchors.json``). Free-text search would
need the text tower; that is a later on-demand download, not Phase 1.

Scoring uses the SigLIP formula ``p = sigmoid(scale * cos(image, text)
+ bias)`` per label independently. ``scale``/``bias`` below were derived
exactly from the combined onnx-community model (fit of
``logits_per_image`` against separate-tower cosines: max error 9e-6 over
24 image/prompt pairs, 2026-12-14) because the int8 graph folds them
into unnamed constants. Thresholds in the plan (0.24/0.25) are sigmoid
probabilities, not cosines — p >= 0.25 corresponds to cos >= ~0.139.

Lazy loading mirrors the DINOv3 engine (Build 2026-12-12): construction probes
only (model-file stat + package presence); onnxruntime is imported and
the InferenceSession created on first embedding, never at app startup.
Provider priority is the same NPU -> GPU -> CPU order. QNN/DirectML
acceptance of this graph is unverified until run on the user's laptop;
any provider failure falls through to the next, and total failure
leaves the classifier on its existing filename/ink rules (no crash).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mitodam.platform.win32_paths import to_long_path
from mitodam.workers.vision_embedder import (
    _PROVIDER_PRIORITY,
    _detect_ort_provider,
    _get_onnxruntime,
    total_ram_gb,
)

try:
    from PIL import Image, ImageOps

    HAS_PILLOW = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PILLOW = False

SIGLIP_MODEL_FILE = "siglip2_base_patch16_224_vision_int8.onnx"
SIGLIP_ANCHORS_FILE = "siglip2_utility_anchors.json"
SIGLIP_EMBEDDING_DIM = 768
SIGLIP_INPUT_SIZE = 224
# Exact SigLIP logit scale/bias for google/siglip2-base-patch16-224,
# derived from the combined int8 ONNX model (see module docstring).
SIGLIP_LOGIT_SCALE = 112.669
SIGLIP_LOGIT_BIAS = -16.772
SIGLIP_MODEL_TAG = "siglip2-base-patch16-224-int8"

# Utility anchor prompt ensembles (Vision Pipeline Architecture §3A).
# Each ensemble is averaged into one L2-normalized text embedding offline.
ANCHOR_PROMPTS: dict[str, tuple[str, ...]] = {
    "photo_camera": (
        "a candid photograph taken with a camera",
        "outdoor lifestyle photography",
        "indoor family photo",
    ),
    "receipt_invoice": (
        "a printed paper shopping receipt with prices and total",
        "thermal store receipt",
        "restaurant bill invoice",
    ),
    "passport_id": (
        "an open passport identification page with photo and machine readable zone",
        "government national identity card",
        "driver license card",
    ),
    "handwriting": (
        "handwritten notes in pen on lined paper, cursive script",
        "cursive handwriting in a notebook, ink pen strokes",
        "handwritten whiteboard notes in marker pen",
        "a page of handwritten text written by hand, not printed",
    ),
    "printed_document": (
        "a printed certificate document page with typed text, stamps and a photo",
        "a scanned printed document page with typed paragraphs and a table",
        "an official printed certificate with printed text and seal",
        "a printed paper document form with typed fields, not handwritten",
    ),
    "illustration": (
        "digital illustration artwork",
        "vector graphic drawing or cartoon",
        "painted comic art without camera noise",
    ),
    "screenshot": (
        "mobile phone user interface screenshot",
        "computer desktop application screenshot",
    ),
}
ANCHOR_LABELS: tuple[str, ...] = tuple(ANCHOR_PROMPTS.keys())


def _models_dir() -> Path:
    # Frozen-aware (sys._MEIPASS/assets/models); parents[3] arithmetic
    # missed _internal/ in the bundle and models were never found.
    from mitodam.asset_paths import models_dir

    return models_dir()


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def anchor_probability(cosine: float) -> float:
    """SigLIP per-label probability from image/anchor cosine similarity."""
    return sigmoid(SIGLIP_LOGIT_SCALE * float(cosine) + SIGLIP_LOGIT_BIAS)


@dataclass(frozen=True, slots=True)
class AnchorScores:
    """Signal 1 result for one image: cosine + sigmoid probability per anchor."""

    cosines: dict[str, float]
    probabilities: dict[str, float]

    def prob(self, label: str) -> float:
        return self.probabilities.get(label, 0.0)

    def cos(self, label: str) -> float:
        return self.cosines.get(label, 0.0)

    def to_json(self) -> str:
        return json.dumps(
            {
                "cos": {k: round(v, 6) for k, v in self.cosines.items()},
                "prob": {k: round(v, 6) for k, v in self.probabilities.items()},
            },
            sort_keys=True,
        )


def load_anchor_matrix(path: str | Path | None = None) -> tuple[tuple[str, ...], np.ndarray] | None:
    """Load the precomputed anchor matrix (labels, [K, 768] L2-normalized).

    Returns None when the anchor file is missing/malformed — the semantic
    layer then simply does not run; classification falls back to the
    existing filename/ink rules.
    """
    anchor_path = Path(path) if path else _models_dir() / SIGLIP_ANCHORS_FILE
    try:
        data = json.loads(anchor_path.read_text(encoding="utf-8"))
        labels = tuple(str(x) for x in data["labels"])
        mat = np.asarray(data["embeddings"], dtype=np.float32)
        if mat.shape != (len(labels), SIGLIP_EMBEDDING_DIM):
            return None
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        if np.any(norms <= 1e-8):
            return None
        return labels, (mat / norms).astype(np.float32)
    except Exception:
        return None


def score_embedding(
    embedding: np.ndarray,
    labels: Sequence[str],
    anchor_matrix: np.ndarray,
) -> AnchorScores:
    """Dot-product one L2-normalized image embedding against all anchors."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8 or vec.shape[0] != anchor_matrix.shape[1]:
        cosines = {label: 0.0 for label in labels}
    else:
        sims = anchor_matrix @ (vec / norm)
        cosines = {label: float(sims[i]) for i, label in enumerate(labels)}
    return AnchorScores(
        cosines=cosines,
        probabilities={label: anchor_probability(c) for label, c in cosines.items()},
    )


def embedding_to_fp16_blob(vec: np.ndarray) -> bytes:
    """Serialize a 768-d embedding as float16 (1,536 bytes, per Master Plan)."""
    return np.asarray(vec, dtype=np.float16).reshape(-1).tobytes()


def fp16_blob_to_embedding(blob: bytes | memoryview) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32).copy()


def _default_batch_size() -> int:
    """RAM-aware micro-batch (Vision Pipeline §3: batches of 8-16).

    The int8 vision tower is ~90 MB; batch activations are the variable
    cost, so small-RAM machines get smaller batches, never a smaller
    model — accuracy does not depend on machine size.
    """
    ram = total_ram_gb()
    if ram is None:
        return 8
    if ram >= 16.0:
        return 16
    if ram >= 8.0:
        return 8
    return 4


class SiglipSemanticEngine:
    """Lazy SigLIP 2 vision encoder for semantic embeddings + anchor scores.

    Construction is probe-only (no onnxruntime import, no .onnx read, no
    session) so it is safe anywhere, including view constructors. The
    session is created by ``ensure_session()`` / first embedding.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        anchors_path: str | Path | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size)) if batch_size else _default_batch_size()
        self._session = None
        self._input_name: str | None = None
        self._provider_id: str = ""
        self._session_attempted = False
        if model_path:
            p = Path(model_path)
            self._model_file: Path | None = p if p.is_file() else None
        else:
            cand = _models_dir() / SIGLIP_MODEL_FILE
            self._model_file = cand if cand.is_file() else None
        self._anchors_path = anchors_path
        self._anchors: tuple[tuple[str, ...], np.ndarray] | None = None
        self._anchors_loaded = False

    @property
    def model_tag(self) -> str:
        """Stored with every embedding so model versions never mix."""
        if self._provider_id:
            return f"{SIGLIP_MODEL_TAG}:{self._provider_id}"
        return SIGLIP_MODEL_TAG

    @property
    def is_available(self) -> bool:
        """Probe only: model file present + onnxruntime package present."""
        return self._model_file is not None and _detect_ort_provider() is not None

    @property
    def session_created(self) -> bool:
        return self._session is not None

    def anchors(self) -> tuple[tuple[str, ...], np.ndarray] | None:
        if not self._anchors_loaded:
            self._anchors = load_anchor_matrix(self._anchors_path)
            self._anchors_loaded = True
        return self._anchors

    def ensure_session(self) -> bool:
        """Create the ONNX session on first use. False = semantic layer off."""
        if self._session is not None:
            return True
        if self._session_attempted:
            return False
        self._session_attempted = True
        if os.environ.get("MITODAM_SIGLIP", "").strip().lower() in ("off", "0", "disabled"):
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
                    str(self._model_file),
                    sess_options=sess_opts,
                    providers=providers,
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
        """SigLIP preprocessing: resize 224x224, rescale, normalize mean/std 0.5.

        Direct resize (no centre crop) matches SiglipImageProcessor and
        keeps the whole page/card in frame — the right choice for
        receipt/passport/handwriting recognition, where cropping could
        remove the MRZ band or totals line Signal 2 later verifies.
        """
        s = SIGLIP_INPUT_SIZE
        if HAS_PILLOW and Image is not None:
            pil = Image.fromarray(rgb).resize((s, s), Image.Resampling.BILINEAR)
            arr = np.asarray(pil, dtype=np.float32)
        else:  # pragma: no cover - Pillow is a hard dependency in practice
            arr = np.asarray(rgb, dtype=np.float32)
            arr = arr[:: max(1, arr.shape[0] // s), :: max(1, arr.shape[1] // s)][:s, :s]
            if arr.shape[0] < s or arr.shape[1] < s:
                arr = np.pad(arr, ((0, s - arr.shape[0]), (0, s - arr.shape[1]), (0, 0)), mode="edge")
        arr = arr / 127.5 - 1.0  # [-1, 1], mean/std 0.5
        return np.transpose(arr, (2, 0, 1)).astype(np.float32)

    def embed_rgb_batch(self, rgb_list: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Embed RGB uint8 images -> 768-d L2-normalized float32 vectors.

        Returns [] when the semantic layer is unavailable (no model /
        no onnxruntime / provider failure) — callers must treat that as
        "no Signal 1", never as a classification result.
        """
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
                outputs = self._session.run(None, {self._input_name: batch})
                # pooler_output is the projected image embedding (verified
                # identical to the combined model's image_embeds, 2026-12-14).
                emb = np.asarray(outputs[1], dtype=np.float32)
                if emb.ndim != 2 or emb.shape[1] != SIGLIP_EMBEDDING_DIM:
                    return []
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = emb / np.maximum(norms, 1e-8)
                out.extend(emb[i] for i in range(emb.shape[0]))
        except Exception:
            return []
        return out

    def embed_image_file(self, path: str | Path) -> np.ndarray | None:
        """Embed one image file (EXIF orientation applied). None on failure."""
        rgb = load_rgb_for_semantic(path)
        if rgb is None:
            return None
        vecs = self.embed_rgb_batch([rgb])
        return vecs[0] if vecs else None

    def score_rgb_batch(self, rgb_list: Sequence[np.ndarray]) -> list[tuple[np.ndarray, AnchorScores]]:
        """Embed + anchor-score a batch. [] when unavailable / no anchors."""
        anchors = self.anchors()
        if anchors is None:
            return []
        labels, matrix = anchors
        vecs = self.embed_rgb_batch(rgb_list)
        return [(vec, score_embedding(vec, labels, matrix)) for vec in vecs]


def load_rgb_for_semantic(path: str | Path, *, max_dim: int = 1024) -> np.ndarray | None:
    """Decode an image to RGB uint8 with EXIF orientation normalized.

    Vision Pipeline Step 1: always ``ImageOps.exif_transpose`` before
    tensor creation, otherwise rotated portrait photos skew document
    layout checks. Thumbnail prescale bounds decode RAM on huge photos;
    the model input is 224x224 regardless.
    """
    if not (HAS_PILLOW and Image is not None and ImageOps is not None):
        return None
    try:
        with Image.open(to_long_path(path)) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
            img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None
