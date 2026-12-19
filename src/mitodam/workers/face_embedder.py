"""Phase 2 (Master Plan): InsightFace buffalo_l People engine.

SCRFD det_10g detection (640x640 letterbox, Vision Pipeline Branch B)
+ ArcFace w600k_r50 recognition (512-d embeddings, 112x112 aligned
crops). Models perceive; deterministic clustering logic in
``core/people_index.py`` decides identities (cosine >= 0.45 starting
threshold, Master Plan Stage 1).

Licence: InsightFace pretrained weights are non-commercial research
only; bundled for the owner's personal, non-commercial use (see
``assets/models/INSIGHTFACE_LICENSE.txt``). No InsightFace code is
used — SCRFD decode, NMS and ArcFace alignment are reimplemented
here from the published model semantics (strides 8/16/32, 2 anchors
per location, distance decoding, standard 112x112 landmark template).

Lazy loading mirrors SigLIP 2 / DINOv3: construction probes only
(model-file stat + package presence); onnxruntime import and session
creation happen on first detection, never at app startup. Provider
priority QNN -> DirectML -> CUDA -> CPU. Any failure leaves People
clustering on the previous fallback path — never a crash, and the
passport face gate treats "engine unavailable" as ambiguous, never
as confirmation. ``MITODAM_FACE=off`` is the QC kill switch.
"""

from __future__ import annotations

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

try:
    import cv2  # type: ignore[import-untyped]

    HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

FACE_MODEL_DIR = "insightface_buffalo_l"
DET_MODEL_FILE = "det_10g.onnx"
REC_MODEL_FILE = "w600k_r50.onnx"
FACE_EMBEDDING_DIM = 512
FACE_MODEL_TAG = "insightface-buffalo_l-scrfd10g+w600k_r50"
DET_INPUT_SIZE = 640
REC_INPUT_SIZE = 112
DET_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
# Master Plan Stage 1 starting point: assign to an existing person
# cluster at cosine >= 0.45, else queue a new cluster. Uncalibrated —
# tune on the user's real photos.
PERSON_MATCH_COSINE_THRESHOLD = 0.45

_STRIDES = (8, 16, 32)
_NUM_ANCHORS = 2
# Standard ArcFace 112x112 reference landmarks (left eye, right eye,
# nose, left mouth, right mouth) — the alignment template w600k_r50
# was trained with.
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def _models_dir() -> Path:
    from mitodam.asset_paths import models_dir

    return models_dir()


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """One detected face: geometry + identity embedding + quality signals."""

    bbox_xywh: tuple[float, float, float, float]  # original-image pixels
    det_score: float
    landmarks: tuple[tuple[float, float], ...]  # 5 keypoints, original pixels
    embedding: np.ndarray  # 512-d L2-normalized float32
    eyes_open_score: float | None = None  # 0..1 estimate, None = unknown


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).astype(np.float32) if norm > 1e-8 else arr


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS on xyxy boxes, highest score first (deterministic)."""
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def decode_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    *,
    input_size: int = DET_INPUT_SIZE,
    threshold: float = DET_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw SCRFD det_10g outputs -> (boxes xyxy, scores, kps[5,2]).

    Output layout (verified against the bundled graph): scores for
    strides 8/16/32, then bbox distances, then keypoint distances;
    2 anchors per location. Distances are in stride units.
    """
    fmc = len(_STRIDES)
    if len(outputs) < fmc * 3:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
        )
    boxes_list, scores_list, kps_list = [], [], []
    for idx, stride in enumerate(_STRIDES):
        scores = np.asarray(outputs[idx], dtype=np.float32).reshape(-1)
        bbox_preds = np.asarray(outputs[idx + fmc], dtype=np.float32) * stride
        kps_preds = np.asarray(outputs[idx + fmc * 2], dtype=np.float32) * stride
        height = input_size // stride
        width = input_size // stride
        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape(-1, 2)
        centers = np.stack([centers] * _NUM_ANCHORS, axis=1).reshape(-1, 2)
        if scores.shape[0] != centers.shape[0]:
            continue
        pos = np.where(scores >= threshold)[0]
        if len(pos) == 0:
            continue
        c = centers[pos]
        d = bbox_preds[pos]
        boxes = np.stack(
            [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]],
            axis=1,
        )
        kps = kps_preds[pos].reshape(-1, 5, 2) + c[:, None, :]
        boxes_list.append(boxes)
        scores_list.append(scores[pos])
        kps_list.append(kps)
    if not boxes_list:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
        )
    return (
        np.vstack(boxes_list).astype(np.float32),
        np.concatenate(scores_list).astype(np.float32),
        np.vstack(kps_list).astype(np.float32),
    )


def estimate_similarity_transform(
    src: np.ndarray, dst: np.ndarray
) -> np.ndarray:
    """Least-squares similarity transform (Umeyama) src -> dst, 2x3 matrix."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    cov = (dst_c.T @ src_c) / n
    u, singular, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rotation = u @ np.diag(d) @ vt
    var_src = float((src_c**2).sum() / n)
    scale = float((singular * d).sum() / var_src) if var_src > 1e-12 else 1.0
    translation = dst_mean - scale * (rotation @ src_mean)
    matrix = np.empty((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix


def align_face_crop(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Warp a face to the canonical 112x112 ArcFace crop (RGB uint8)."""
    matrix = estimate_similarity_transform(landmarks, _ARCFACE_DST)
    if HAS_OPENCV and cv2 is not None:
        warped = cv2.warpAffine(
            rgb, matrix.astype(np.float64), (REC_INPUT_SIZE, REC_INPUT_SIZE), borderValue=0.0
        )
        return np.asarray(warped, dtype=np.uint8)
    if HAS_PILLOW and Image is not None:
        # PIL AFFINE takes the inverse mapping (output -> input).
        full = np.vstack([matrix, [0.0, 0.0, 1.0]])
        try:
            inv = np.linalg.inv(full)
        except np.linalg.LinAlgError:
            return None
        img = Image.fromarray(rgb).transform(
            (REC_INPUT_SIZE, REC_INPUT_SIZE),
            Image.Transform.AFFINE,
            (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2]),
            resample=Image.Resampling.BILINEAR,
        )
        return np.asarray(img, dtype=np.uint8)
    return None


def estimate_eyes_open_score(
    rgb: np.ndarray, landmarks: Sequence[Sequence[float]]
) -> float | None:
    """Deterministic eyes-open estimate from the 5 SCRFD keypoints.

    Crops an eye ROI around each eye keypoint (sized by inter-eye
    distance) and reuses the Best Photo eye-openness estimator.
    Returns the mean openness 0..1, or None when the ROI is too
    small to judge. A signal for Best Photo logic, never a gate.
    """
    try:
        from mitodam.core.photo_quality import evaluate_eye_openness
    except Exception:
        return None
    if rgb is None or len(landmarks) < 2:
        return None
    gray = rgb.mean(axis=2).astype(np.uint8) if rgb.ndim == 3 else rgb
    left = np.asarray(landmarks[0], dtype=np.float64)
    right = np.asarray(landmarks[1], dtype=np.float64)
    inter_eye = float(np.linalg.norm(right - left))
    if inter_eye < 12.0:
        return None
    half_w = max(6, int(inter_eye * 0.32))
    half_h = max(4, int(inter_eye * 0.20))
    scores: list[float] = []
    h, w = gray.shape[:2]
    for eye in (left, right):
        cx, cy = int(round(eye[0])), int(round(eye[1]))
        x0, x1 = max(0, cx - half_w), min(w, cx + half_w)
        y0, y1 = max(0, cy - half_h), min(h, cy + half_h)
        if x1 - x0 < 10 or y1 - y0 < 6:
            continue
        _open, openness = evaluate_eye_openness(gray[y0:y1, x0:x1])
        scores.append(float(openness))
    if not scores:
        return None
    return round(float(np.mean(scores)), 3)


def _default_rec_batch_size() -> int:
    """RAM-aware recognition micro-batch (112x112 crops are small)."""
    ram = total_ram_gb()
    if ram is None:
        return 16
    if ram >= 16.0:
        return 32
    if ram >= 8.0:
        return 16
    return 8


class InsightFaceEngine:
    """Lazy InsightFace buffalo_l detector + recognizer.

    Construction is probe-only. ``detect_rgb`` returns None when the
    engine is unavailable (callers must distinguish "no faces" [] from
    "cannot tell" None — the passport gate depends on it).
    """

    def __init__(
        self,
        models_dir: str | Path | None = None,
        det_threshold: float = DET_THRESHOLD,
    ) -> None:
        base = Path(models_dir) if models_dir else _models_dir() / FACE_MODEL_DIR
        self._det_file = base / DET_MODEL_FILE
        self._rec_file = base / REC_MODEL_FILE
        self.det_threshold = float(det_threshold)
        self.rec_batch_size = _default_rec_batch_size()
        self._det_session = None
        self._rec_session = None
        self._det_input: str | None = None
        self._rec_input: str | None = None
        self._provider_id = ""
        self._session_attempted = False

    @property
    def model_tag(self) -> str:
        if self._provider_id:
            return f"{FACE_MODEL_TAG}:{self._provider_id}"
        return FACE_MODEL_TAG

    @property
    def is_available(self) -> bool:
        """Probe only: both model files present + onnxruntime present."""
        if os.environ.get("MITODAM_FACE", "").strip().lower() in ("off", "0", "disabled"):
            return False
        return (
            self._det_file.is_file()
            and self._rec_file.is_file()
            and _detect_ort_provider() is not None
        )

    @property
    def session_created(self) -> bool:
        return self._det_session is not None

    def ensure_session(self) -> bool:
        if self._det_session is not None and self._rec_session is not None:
            return True
        if self._session_attempted:
            return False
        self._session_attempted = True
        if os.environ.get("MITODAM_FACE", "").strip().lower() in ("off", "0", "disabled"):
            return False
        ort = _get_onnxruntime()
        if ort is None or not self.is_available:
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
                det = ort.InferenceSession(
                    str(self._det_file), sess_options=sess_opts, providers=providers
                )
                rec = ort.InferenceSession(
                    str(self._rec_file), sess_options=sess_opts, providers=providers
                )
                self._det_session = det
                self._rec_session = rec
                self._det_input = det.get_inputs()[0].name
                self._rec_input = rec.get_inputs()[0].name
                self._provider_id = ep_id
                return True
            except Exception:
                self._det_session = None
                self._rec_session = None
                continue
        return False

    @staticmethod
    def _letterbox(rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Resize into 640x640 top-left letterbox. Returns (canvas, scale)."""
        h, w = rgb.shape[:2]
        scale = min(DET_INPUT_SIZE / max(1, w), DET_INPUT_SIZE / max(1, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        if HAS_OPENCV and cv2 is not None:
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        elif HAS_PILLOW and Image is not None:
            resized = np.asarray(
                Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
            )
        else:  # pragma: no cover
            resized = rgb[:new_h, :new_w]
        canvas = np.zeros((DET_INPUT_SIZE, DET_INPUT_SIZE, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        return canvas, scale

    def _embed_crops(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        assert self._rec_session is not None and self._rec_input is not None
        out: list[np.ndarray] = []
        for start in range(0, len(crops), self.rec_batch_size):
            chunk = crops[start : start + self.rec_batch_size]
            batch = np.stack(
                [np.transpose(c.astype(np.float32), (2, 0, 1)) for c in chunk], axis=0
            )
            batch = (batch - 127.5) / 127.5
            outputs = self._rec_session.run(None, {self._rec_input: batch})
            emb = np.asarray(outputs[0], dtype=np.float32)
            if emb.ndim != 2 or emb.shape[1] != FACE_EMBEDDING_DIM:
                return []
            out.extend(_l2_normalize(emb[i]) for i in range(emb.shape[0]))
        return out

    def detect_rgb(self, rgb: np.ndarray) -> list[FaceDetection] | None:
        """Detect + embed faces in an RGB uint8 image.

        [] = ran, no faces. None = engine unavailable / failed.
        """
        if rgb is None or rgb.size == 0 or rgb.ndim != 3:
            return None
        if not self.ensure_session():
            return None
        assert self._det_session is not None and self._det_input is not None
        try:
            canvas, scale = self._letterbox(rgb)
            blob = np.transpose(canvas.astype(np.float32), (2, 0, 1))[None, ...]
            blob = (blob - 127.5) / 128.0
            outputs = self._det_session.run(None, {self._det_input: blob})
            boxes, scores, kps = decode_scrfd_outputs(
                outputs, threshold=self.det_threshold
            )
            if len(boxes) == 0:
                return []
            keep = _nms(boxes, scores, NMS_THRESHOLD)
            boxes, scores, kps = boxes[keep], scores[keep], kps[keep]
            # Back to original-image coordinates.
            boxes = boxes / scale
            kps = kps / scale
            h, w = rgb.shape[:2]
            crops: list[np.ndarray] = []
            kept: list[int] = []
            for i in range(len(boxes)):
                bw = float(boxes[i, 2] - boxes[i, 0])
                bh = float(boxes[i, 3] - boxes[i, 1])
                if bw < 16.0 or bh < 16.0:
                    continue
                crop = align_face_crop(rgb, kps[i])
                if crop is None:
                    continue
                crops.append(crop)
                kept.append(i)
            if not crops:
                return []
            embeddings = self._embed_crops(crops)
            if len(embeddings) != len(crops):
                return None
            detections: list[FaceDetection] = []
            for pos, i in enumerate(kept):
                x1, y1, x2, y2 = (float(v) for v in boxes[i])
                landmarks = tuple(
                    (round(float(px), 1), round(float(py), 1)) for px, py in kps[i]
                )
                detections.append(
                    FaceDetection(
                        bbox_xywh=(
                            round(max(0.0, x1), 1),
                            round(max(0.0, y1), 1),
                            round(min(float(w), x2) - max(0.0, x1), 1),
                            round(min(float(h), y2) - max(0.0, y1), 1),
                        ),
                        det_score=round(float(scores[i]), 4),
                        landmarks=landmarks,
                        embedding=embeddings[pos],
                        eyes_open_score=estimate_eyes_open_score(rgb, landmarks),
                    )
                )
            return detections
        except Exception:
            return None

    def detect_image_file(self, path: str | Path) -> list[FaceDetection] | None:
        """Detect faces in an image file (EXIF orientation applied)."""
        rgb = load_rgb_for_faces(path)
        if rgb is None:
            return None
        return self.detect_rgb(rgb)

    def count_faces_rgb(self, rgb: np.ndarray) -> int | None:
        """Face count for the passport gate. None = cannot tell."""
        detections = self.detect_rgb(rgb)
        return None if detections is None else len(detections)


def load_rgb_for_faces(path: str | Path, *, max_dim: int = 1600) -> np.ndarray | None:
    """Decode an image to RGB uint8 with EXIF orientation normalized."""
    if not (HAS_PILLOW and Image is not None and ImageOps is not None):
        return None
    try:
        with Image.open(to_long_path(path)) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
            img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None
