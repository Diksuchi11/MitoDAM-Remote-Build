"""Stage C: Hardware-Adaptive Neural Vision Identity Embedding Engine (NPU / GPU / CPU).

Supports ONNX Runtime Execution Providers in strict priority order:
  1. Qualcomm Hexagon NPU (QNNExecutionProvider)
  2. Windows DirectML GPU/NPU (DmlExecutionProvider)
  3. ONNX Runtime CPU (CPUExecutionProvider)

When an ONNX Runtime wheel or .onnx model is unavailable (e.g., on
bleeding-edge Python 3.15 ARM64 out of the box), transparently runs a fast, zero-crash
512-D L2-normalized rotation-, crop-, and edit-invariant NumPy/OpenCV Visual Identity
embedder (radial multi-ring HSV/LAB + radial-polar HoG + 2D FFT power spectrum + ORB).

Bundled models (Build 2026-12-14, vision-model switch): tiered DINOv3
ViT-S/16 + ViT-B/16 + ViT-L/16 int8 (``assets/models/dinov3_vit_*/``,
onnx-community exports of Meta's DINOv3 pretrain checkpoints, DINOv3
License — personal use; CLS token, zero-padded / random-projected to
512-D). DINOv2 was removed at the owner's instruction after real-build
testing. In the unbiased candidate evaluation the Small tier was the
accuracy+efficiency winner, so Auto selects Small on every machine;
Base/Large remain selectable in Settings. See
BUILD_2026-12-14-vision-model-switch.md.
MobileCLIP-S0 was evaluated for this role and REJECTED for near-duplicate
identity: on the seeded e2e suite it scored F1 0.56 (S100) / 0.44 (S1000)
vs 0.96 / 0.98 for the classical hybrid embedder — CLIP measures
semantics, not instance identity. See BUILD_2026-12-11-vision-model.md.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mitodam.platform.win32_paths import to_long_path

# onnxruntime is imported LAZILY via _get_onnxruntime() (Build 2026-12-12,
# classifier fix): importing it at module load pulls its native DLLs into
# every app start, and constructing an InferenceSession reads + graph-
# optimizes the whole .onnx file — on the user's 32 GB laptop that is the
# vision model, loaded at startup by the Dedupe view's accelerator
# badge even when the user never runs Find Duplicates. Nothing here may
# touch onnxruntime until Stage C actually starts embedding.
_ort = None
_ORT_IMPORT_DONE = False


def _get_onnxruntime():
    """Import onnxruntime on first use (Stage C only); None if not installed."""
    global _ort, _ORT_IMPORT_DONE
    if not _ORT_IMPORT_DONE:
        _ORT_IMPORT_DONE = True
        try:
            import onnxruntime as _ort_mod  # type: ignore[import-untyped]

            _ort = _ort_mod
        except ImportError:
            _ort = None
    return _ort

try:
    import cv2  # type: ignore[import-untyped]
    HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

try:
    from PIL import Image, ImageOps
    HAS_PILLOW = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PILLOW = False

EMBEDDING_DIM = 512
DEFAULT_BATCH_SIZE = 32

# Per-model ONNX profiles: preprocessing and output handling differ per
# architecture, so the embedder must not assume CLIP conventions for every
# .onnx file. Keys are model-file stems (see _discover_onnx_model).
#   input_size: shortest-edge resize + centre crop target (px)
#   mean/std:   per-channel normalisation the model was trained with
#   output:     "flat"      -> outputs[0] is already [N, dim]
#               "cls_token" -> outputs[0] is [N, tokens, dim]; token 0 is the
#                              global image representation (DINOv3)
_ONNX_MODEL_PROFILES: dict[str, dict[str, object]] = {
    "mobileclip_s0_image": {
        "input_size": 256,
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "output": "flat",
    },
    "dinov3_vit_small": {
        "input_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "output": "cls_token",
    },
    "dinov3_vit_base": {
        "input_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "output": "cls_token",
    },
    "dinov3_vit_large": {
        "input_size": 224,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "output": "cls_token",
    },
}
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

_PROVIDER_PRIORITY: tuple[tuple[str, str, str], ...] = (
    ("QNNExecutionProvider", "NPU", "Qualcomm Hexagon NPU (QNN)"),
    ("DmlExecutionProvider", "GPU", "Windows DirectML GPU"),
    ("CUDAExecutionProvider", "GPU", "NVIDIA CUDA GPU"),
    ("CPUExecutionProvider", "CPU", "ONNX Runtime CPU"),
)

# Deterministic orthogonal-like projection matrix mapping 256-bit ORB descriptors -> 160-D
_RNG = np.random.default_rng(20260512)
_ORB_PROJ = _RNG.standard_normal((256, 160)).astype(np.float32)
_ORB_PROJ /= np.linalg.norm(_ORB_PROJ, axis=0, keepdims=True) + 1e-8

# Precomputed polar geometry cache for 192x192 hybrid visual identity extraction
_WORK_SIZE = 192
_YY, _XX = np.mgrid[0:_WORK_SIZE, 0:_WORK_SIZE].astype(np.float32)
_CY = (_WORK_SIZE - 1) / 2.0
_CX = (_WORK_SIZE - 1) / 2.0
_DY = (_YY - _CY) / _CY
_DX = (_XX - _CX) / _CX
_RAD = np.sqrt(_DX * _DX + _DY * _DY)
_RAD_ANGLE = np.arctan2(_DY, _DX)  # [-pi, pi]
_RING_MASKS = (
    _RAD <= 0.48,                        # Inner subject core (most crop-tolerant)
    (_RAD > 0.48) & (_RAD <= 0.82),      # Mid framing ring
    (_RAD > 0.82) & (_RAD <= 1.15),      # Outer context ring
)
_RING_WEIGHTS = (1.35, 1.0, 0.55)

# FFT radial bin indices (64 radial frequency bands on 128x128 shifted spectrum)
_FFT_SIZE = 128
_FY, _FX = np.mgrid[0:_FFT_SIZE, 0:_FFT_SIZE].astype(np.float32)
_FRAD = np.sqrt((_FX - _FFT_SIZE / 2.0) ** 2 + (_FY - _FFT_SIZE / 2.0) ** 2)
_FFT_BINS = np.clip((_FRAD / (_FFT_SIZE / 2.0) * 63.0).astype(np.int32), 0, 63)

# Radial-polar HoG: 8 radial bands inside radius <= 0.95
_HOG_RING_BINS = np.clip((_RAD / 0.95 * 8.0).astype(np.int32), 0, 7)
_HOG_VALID_MASK = _RAD <= 0.95


def embedding_to_blob(vec: np.ndarray) -> bytes:
    """Serialize a 512-D float32 embedding to a compact 2,048-byte SQLite BLOB."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def blob_to_embedding(blob: bytes | memoryview) -> np.ndarray:
    """Deserialize a SQLite BLOB back into a 512-D float32 NumPy array."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


# Deterministic random-projection cache: embeddings wider than 512-D
# (DINOv3-base: 768-D) are projected to 512-D with a fixed seeded matrix
# instead of being truncated, so pairwise cosine is approximately preserved
# (Johnson–Lindenstrauss) and the 512-D storage invariant holds for every
# backend. Seed is a stable CRC32 of the model stem, never Python's
# randomized hash().
_PROJECTION_CACHE: dict[tuple[str, int], np.ndarray] = {}


def _project_to_512(emb: np.ndarray, model_stem: str) -> np.ndarray:
    import zlib

    dim = emb.shape[1]
    if dim == EMBEDDING_DIM:
        return emb
    if dim < EMBEDDING_DIM:
        pad = np.zeros((emb.shape[0], EMBEDDING_DIM - dim), dtype=np.float32)
        return np.concatenate([emb, pad], axis=1)
    key = (model_stem, dim)
    proj = _PROJECTION_CACHE.get(key)
    if proj is None:
        rng = np.random.default_rng(zlib.crc32(model_stem.encode("utf-8")))
        proj = rng.standard_normal((dim, EMBEDDING_DIM)).astype(np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-8
        _PROJECTION_CACHE[key] = proj
    return (emb @ proj).astype(np.float32)


def _signed_rootsift(hist: np.ndarray) -> np.ndarray:
    """Apply Hellinger/RootSIFT power transform + zero-mean centering for crisp cosine range."""
    total = float(hist.sum())
    if total > 0.0:
        h = np.sqrt(hist / total)
    else:
        h = np.zeros_like(hist, dtype=np.float32)
    h = h - float(h.mean())
    norm = float(np.linalg.norm(h))
    return (h / norm).astype(np.float32) if norm > 1e-8 else h.astype(np.float32)


def _circular_smooth_1d(arr: np.ndarray) -> np.ndarray:
    return (0.25 * np.roll(arr, -1) + 0.50 * arr + 0.25 * np.roll(arr, 1)).astype(np.float32)


def _linear_smooth_1d(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 3:
        return arr.astype(np.float32)
    out = arr.astype(np.float32).copy()
    out[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
    return out


def compute_hybrid_visual_embedding(rgb_img: np.ndarray) -> np.ndarray:
    """Compute a 512-D L2-normalized rotation-, crop-, & color-edit-tolerant embedding.

    Feature decomposition (exact 512 float32 dimensions):
      - [0:192]   Multi-ring radial HSV + CIELAB chromaticity (rotation & crop invariant)
      - [192:352] CLAHE Radial-Polar HoG (96-D) + 2D FFT Radial Spectrum (64-D)
      - [352:512] Rotation-invariant ORB local keypoint descriptor projection (160-D)
    """
    if HAS_OPENCV and cv2 is not None:
        resized = cv2.resize(rgb_img, (_WORK_SIZE, _WORK_SIZE), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    else:
        # Pure Pillow/NumPy fallback if OpenCV is absent
        pil = Image.fromarray(rgb_img).resize((_WORK_SIZE, _WORK_SIZE), Image.Resampling.BILINEAR)
        resized = np.asarray(pil, dtype=np.uint8)
        hsv = np.asarray(pil.convert("HSV"), dtype=np.uint8)
        lab = resized
        gray = np.asarray(pil.convert("L"), dtype=np.uint8)

    # ---- Block 1: Multi-Ring Radial Chromaticity (192 dims) ----
    # Hue (24 bins x 3 rings = 72), Sat (16 bins x 3 rings = 48), LAB a*/b* (12 bins x 2 x 3 rings = 72)
    h_chan = hsv[:, :, 0].astype(np.float32)
    s_chan = hsv[:, :, 1].astype(np.float32)
    a_chan = lab[:, :, 1].astype(np.float32)
    b_chan = lab[:, :, 2].astype(np.float32)

    color_parts: list[np.ndarray] = []
    for mask, weight in zip(_RING_MASKS, _RING_WEIGHTS):
        sat_w = np.clip(s_chan[mask] / 255.0, 0.15, 1.0)
        h_hist, _ = np.histogram(h_chan[mask], bins=24, range=(0.0, 180.0 if HAS_OPENCV else 256.0), weights=sat_w)
        s_hist, _ = np.histogram(s_chan[mask], bins=16, range=(0.0, 256.0))
        a_hist, _ = np.histogram(a_chan[mask], bins=12, range=(0.0, 256.0))
        b_hist, _ = np.histogram(b_chan[mask], bins=12, range=(0.0, 256.0))

        color_parts.append(_signed_rootsift(_circular_smooth_1d(h_hist.astype(np.float32))) * weight)
        color_parts.append(_signed_rootsift(_linear_smooth_1d(s_hist.astype(np.float32))) * (weight * 0.7))
        color_parts.append(_signed_rootsift(_linear_smooth_1d(a_hist.astype(np.float32))) * weight)
        color_parts.append(_signed_rootsift(_linear_smooth_1d(b_hist.astype(np.float32))) * weight)

    color_vec = np.concatenate(color_parts).astype(np.float32)
    c_norm = float(np.linalg.norm(color_vec))
    if c_norm > 1e-8:
        color_vec /= c_norm

    # ---- Block 2: Radial-Polar HoG (96-D) + 2D FFT Radial Power Spectrum (64-D) = 160 dims ----
    if HAS_OPENCV and cv2 is not None:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
        gray_eq = clahe.apply(gray).astype(np.float32)
        gx = cv2.Sobel(gray_eq, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_eq, cv2.CV_32F, 0, 1, ksize=3)
    else:
        gray_eq = gray.astype(np.float32)
        gy, gx = np.gradient(gray_eq)

    mag = np.sqrt(gx * gx + gy * gy)
    grad_ang = np.arctan2(gy, gx)
    # Relative angle wrt radial vector makes gradient orientation 100% rotation-invariant!
    rel_ang = (grad_ang - _RAD_ANGLE) % np.pi  # Unsigned orientation [0, pi)
    ang_bins = np.clip((rel_ang / np.pi * 12.0).astype(np.int32), 0, 11)

    flat_idx = _HOG_RING_BINS[_HOG_VALID_MASK] * 12 + ang_bins[_HOG_VALID_MASK]
    hog_hist = np.bincount(flat_idx, weights=mag[_HOG_VALID_MASK], minlength=96).astype(np.float32)
    hog_vec = _signed_rootsift(_linear_smooth_1d(hog_hist))

    # 2D FFT Radial Log-Power Spectrum (64 dims — invariant to rotation & translation!)
    if HAS_OPENCV and cv2 is not None:
        g_fft = cv2.resize(gray_eq, (_FFT_SIZE, _FFT_SIZE), interpolation=cv2.INTER_AREA)
    else:
        g_fft = np.asarray(
            Image.fromarray(gray).resize((_FFT_SIZE, _FFT_SIZE), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    # Hann window removes artificial rectangular border artifacts (boosts crop & rotation stability)
    win_1d = np.hanning(_FFT_SIZE).astype(np.float32)
    g_win = (g_fft - float(g_fft.mean())) * np.outer(win_1d, win_1d)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g_win)))).astype(np.float32)
    fft_sum = np.bincount(_FFT_BINS.ravel(), weights=spec.ravel(), minlength=64).astype(np.float32)
    fft_cnt = np.bincount(_FFT_BINS.ravel(), minlength=64).astype(np.float32)
    fft_radial = fft_sum / np.maximum(fft_cnt, 1.0)
    fft_vec = _signed_rootsift(_linear_smooth_1d(fft_radial))

    struct_vec = np.concatenate([hog_vec * 1.15, fft_vec * 0.95]).astype(np.float32)
    s_norm = float(np.linalg.norm(struct_vec))
    if s_norm > 1e-8:
        struct_vec /= s_norm

    # ---- Block 3: Rotation-Invariant ORB Keypoint Descriptor Pool (160 dims) ----
    orb_vec = np.zeros(160, dtype=np.float32)
    if HAS_OPENCV and cv2 is not None:
        try:
            orb = cv2.ORB_create(nfeatures=256, scaleFactor=1.2, nlevels=6, edgeThreshold=15)
            _kps, des = orb.detectAndCompute(gray_eq.astype(np.uint8), None)
            if des is not None and len(des) > 0:
                # Unpack 32-byte binary descriptors -> signed {-1, +1} 256-bit vectors
                bits = np.unpackbits(des, axis=1).astype(np.float32) * 2.0 - 1.0
                proj = bits @ _ORB_PROJ  # (K, 160)
                pooled = proj.mean(axis=0)
                o_norm = float(np.linalg.norm(pooled))
                if o_norm > 1e-8:
                    orb_vec = (pooled / o_norm).astype(np.float32)
        except Exception:
            pass

    # Weighted block fusion -> final unit-norm 512-D Visual Identity vector
    combined = np.concatenate([
        color_vec * 0.48,
        struct_vec * 0.38,
        orb_vec * 0.14 if float(np.linalg.norm(orb_vec)) > 0 else orb_vec,
    ]).astype(np.float32)

    final_norm = float(np.linalg.norm(combined))
    if final_norm > 1e-8:
        combined /= final_norm
    return combined


@dataclass(frozen=True, slots=True)
class AcceleratorInfo:
    tier: str             # "NPU" | "GPU" | "CPU"
    backend: str          # "ONNX" | "HYBRID_CV"
    provider_id: str      # e.g. "QNNExecutionProvider" | "DmlExecutionProvider" | "OpenCV-NumPy-CPU"
    display_label: str    # User-facing badge string
    model_name: str       # Stored in files.embedding_model
    fallback_reason: str = ""  # Clear explanation whenever not running on NPU


# ---------------------------------------------------------------------------
# Tiered DINOv3 model selection (Build 2026-12-14, vision-model switch).
#
# One family, three sizes, all int8 ONNX with external-data sidecars.
#   light    DINOv3 ViT-S/16  21M params,  384-D, ~22 MB  — Auto winner
#   standard DINOv3 ViT-B/16  86M params,  768-D, ~86 MB  — Settings
#   max      DINOv3 ViT-L/16 303M params, 1024-D, ~304 MB — Settings
# Measured 2026-12-14 (seeded S100 + harder synthetic set): Small beat
# Base/Large on pure-verifier F1 on both sets and on fused average F1,
# at a fraction of the size and latency, so Auto picks Small regardless
# of RAM (accuracy first, efficiency second — see
# BUILD_2026-12-14-vision-model-switch.md). Base/Large stay available
# in Settings for real-library A/B; a tier change re-embeds via the
# model tag. Total bundled for all tiers: ~412 MB int8, vs ~1.65 GB
# for the removed DINOv2 fp32 tiers.
# ---------------------------------------------------------------------------
_VISION_TIERS: tuple[dict[str, object], ...] = (
    {"name": "max", "model_file": "dinov3_vit_large/model_quantized.onnx", "params_m": 303, "file_mb": 304, "min_ram_gb": 24.0},
    {"name": "standard", "model_file": "dinov3_vit_base/model_quantized.onnx", "params_m": 86, "file_mb": 86, "min_ram_gb": 12.0},
    {"name": "light", "model_file": "dinov3_vit_small/model_quantized.onnx", "params_m": 21, "file_mb": 22, "min_ram_gb": 0.0},
)
_TIER_NAMES = tuple(str(t["name"]) for t in _VISION_TIERS)


def total_ram_gb() -> float | None:
    """Installed RAM in GiB, or None when it cannot be determined.

    Windows: GlobalMemoryStatusEx. Linux: /proc/meminfo. Anything else:
    None (caller falls back to the Light tier — the safe choice).
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullTotalPhys) / (1024.0 ** 3)
            return None
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / 1024.0 / 1024.0
    except Exception:
        return None
    return None


_TIER_ALIASES: dict[str, str] = {
    "small": "light",
    "light": "light",
    "base": "standard",
    "standard": "standard",
    "large": "max",
    "max": "max",
}


def _normalize_tier_name(value: str | None) -> str:
    """Canonical tier name, "auto", or "" when unset/unrecognised."""
    v = (value or "").strip().lower()
    if v == "auto":
        return "auto"
    return _TIER_ALIASES.get(v, "")


def select_vision_tier(*, override: str | None = None) -> dict[str, object]:
    """Pick the DINOv3 tier to run.

    Priority: MITODAM_VISION_TIER env var (developer/QC override, incl.
    "auto") > Settings choice (``override``: Small/Base/Large or
    light/standard/max) > Auto. Auto is the measured winner — Small
    (light) on every machine; see the tier table comment above.
    """
    env_choice = _normalize_tier_name(os.environ.get("MITODAM_VISION_TIER", ""))
    wanted = env_choice or _normalize_tier_name(override)
    if wanted in _TIER_NAMES:
        return next(t for t in _VISION_TIERS if t["name"] == wanted)
    return _VISION_TIERS[-1]  # Auto = Small, the measured winner


def _detect_ort_provider() -> tuple[str, str, str] | None:
    """Best-effort execution-provider probe WITHOUT importing onnxruntime.

    Importing the wheel pulls its native DLLs in; at startup we only need
    the label for the Dedupe view's accelerator badge, so detect from
    installed packages instead (``find_spec`` imports nothing):
    - ``onnxruntime-qnn`` installed -> QNN (NPU)
    - ``onnxruntime-directml`` installed, or Windows + ``onnxruntime``
      installed (DirectML ships in the main wheel on Windows) -> DirectML
    - ``onnxruntime`` installed -> CPU
    - nothing installed -> None (pure hybrid fallback)
    The real provider is confirmed when the session is created
    (``_ensure_session``) and ``accelerator_info`` is updated then; the
    probe label is a statement of intent, never a session.
    """
    import importlib.util

    if importlib.util.find_spec("onnxruntime_qnn") is not None:
        return ("QNNExecutionProvider", "NPU", "Qualcomm AI Engine Direct (QNN)")
    if importlib.util.find_spec("onnxruntime_directml") is not None:
        return ("DmlExecutionProvider", "GPU", "DirectML")
    if importlib.util.find_spec("onnxruntime") is not None:
        if sys.platform == "win32":
            return ("DmlExecutionProvider", "GPU", "DirectML")
        return ("CPUExecutionProvider", "CPU", "CPU")
    return None


def _hybrid_accelerator_info(reason: str) -> AcceleratorInfo:
    """Classical hybrid embedder info (no neural model / no onnxruntime)."""
    if HAS_OPENCV and cv2 is not None:
        try:
            if hasattr(cv2, "ocl") and cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
                if cv2.ocl.useOpenCL():
                    return AcceleratorInfo(
                        tier="GPU",
                        backend="HYBRID_CV",
                        provider_id="OpenCV-OpenCL-GPU",
                        display_label="GPU · OpenCV OpenCL (512-D Hybrid Vision)",
                        model_name="hybrid_cv_v2_512d_ocl",
                        fallback_reason=f"NPU unavailable ({reason}); accelerated via OpenCL GPU",
                    )
        except Exception:
            pass
    return AcceleratorInfo(
        tier="CPU",
        backend="HYBRID_CV",
        provider_id="OpenCV-NumPy-CPU",
        display_label="CPU · OpenCV/NumPy Hybrid Vision (512-D)",
        model_name="hybrid_cv_v2_512d",
        fallback_reason=f"Fell back to CPU ({reason})" if reason else "Running local Hybrid Vision",
    )


def model_tag_stem(model_file: Path) -> str:
    """Unique stem for tags/profiles.

    DINOv3 int8 exports all share the graph name ``model_quantized.onnx``
    inside a per-tier directory, so the directory name is the identity.
    Using the bare stem would make every tier share one embedding tag
    and silently mix embedding spaces.
    """
    if model_file.stem in ("model_quantized", "model"):
        return model_file.parent.name
    return model_file.stem


def probe_accelerator_info(
    explicit_model: str | Path | None = None,
    tier: dict[str, object] | None = None,
) -> AcceleratorInfo:
    """Accelerator label WITHOUT loading anything (startup-safe).

    No onnxruntime import, no .onnx file read, no InferenceSession — only
    a tier pick, a model-file stat, and a package-presence probe. Safe to
    call from any view constructor at app startup. The provider/model tag
    it returns is confirmed (and corrected if needed) the first time
    ``VisionEmbeddingEngine._ensure_session`` actually creates the session.
    """
    # QC escape hatch: MITODAM_VISION_MODE=hybrid forces the classical
    # embedder even when a neural model is bundled.
    if os.environ.get("MITODAM_VISION_MODE", "").strip().lower() == "hybrid":
        return _hybrid_accelerator_info("Vision mode forced to hybrid by MITODAM_VISION_MODE")
    if tier is None and explicit_model is None:
        tier = select_vision_tier()
    model_file = VisionEmbeddingEngine._discover_onnx_model(explicit_model, tier=tier)
    if model_file is None:
        return _hybrid_accelerator_info("No .onnx vision model placed in assets/models/")
    detected = _detect_ort_provider()
    if detected is None:
        return _hybrid_accelerator_info("ONNX Runtime wheel not installed in this Python runtime")
    ep_id, tier_name, ep_label = detected
    return AcceleratorInfo(
        tier=tier_name,
        backend="ONNX",
        provider_id=ep_id,
        # Fused tag: the stored 512-D vector is the mean of the classical
        # hybrid embedding and this neural embedding (see embed_rgb_batch).
        display_label=f"{tier_name} · {ep_label} ({model_tag_stem(model_file)})",
        model_name=f"fused:hybrid+onnx:{model_tag_stem(model_file)}:{ep_id}",
        fallback_reason="" if tier_name == "NPU" else "Provider confirmed when the model first loads",
    )


_CACHED_ACCEL_INFO: dict[str, AcceleratorInfo] = {}


def get_cached_accelerator_info(vision_tier: str | None = None) -> AcceleratorInfo:
    """Return cached accelerator metadata WITHOUT loading the vision model.

    Build 2026-12-12: this used to construct a VisionEmbeddingEngine,
    which created the ONNX InferenceSession — i.e. the Dedupe view's badge
    loaded the vision model at every app start. It now only probes
    (tier + model-file stat + package presence); the session is created
    lazily by _ensure_session on the first Stage C embedding.
    """
    key = _normalize_tier_name(vision_tier) or "auto"
    # The env override can change the effective tier; include it in the key
    # so the badge never shows a stale tier after either choice changes.
    key += "|" + (_normalize_tier_name(os.environ.get("MITODAM_VISION_TIER", "")) or "-")
    if key not in _CACHED_ACCEL_INFO:
        tier = select_vision_tier(override=vision_tier)
        _CACHED_ACCEL_INFO[key] = probe_accelerator_info(tier=tier)
    return _CACHED_ACCEL_INFO[key]


class VisionEmbeddingEngine:
    """Hardware-adaptive 512-D Visual Identity engine enforcing NPU -> GPU -> CPU priority."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        vision_tier: str | None = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self._session = None
        self._input_name: str | None = None
        self._input_size: int = 224
        self._model_stem: str | None = None
        # Tier requested ("light" | "standard" | "max" | None = auto).
        # An explicit model_path always wins over the tier choice.
        self._requested_tier = vision_tier
        self.vision_tier: dict[str, object] = select_vision_tier(override=vision_tier)
        self._explicit_model = model_path
        # LAZY (Build 2026-12-12): construction only PROBES (tier + model
        # file stat + provider package presence). The .onnx file is never
        # read and no InferenceSession is created here — that happens in
        # _ensure_session() on the first actual embedding (Stage C), so
        # opening the app never loads a 1.2 GB model the user may not use.
        self._model_file = self._discover_onnx_model(model_path, tier=self.vision_tier)
        self._info = probe_accelerator_info(explicit_model=model_path, tier=self.vision_tier)

    @property
    def accelerator_info(self) -> AcceleratorInfo:
        return self._info

    def ensure_session(self) -> bool:
        """Create the ONNX session now (Stage C entry point). See _ensure_session."""
        return self._ensure_session()

    def _ensure_session(self) -> bool:
        """Create the ONNX InferenceSession on first use — Stage C only.

        Probes hardware execution providers in strict order NPU -> GPU ->
        CPU and loads the tier's .onnx model (22-304 MB int8).
        Called automatically by embed_rgb_batch and by
        DeduplicationEngine._extract_stage_c_embeddings before it reads
        the model tag, so the tag always matches the provider that actually
        loaded. On any failure the engine stays usable: session stays None
        and embeddings fall back to the pure classical hybrid (the same
        fallback the app used before any neural model was bundled).
        """
        if self._session is not None:
            return True
        # Respect the Settings tier choice at session-creation time: the
        # engine may have been constructed (probe only) before the user
        # changed Settings, so re-resolve the tier now, just before the
        # (expensive) session is created. An explicit model_path still wins.
        if self._explicit_model is None:
            self.vision_tier = select_vision_tier(override=self._requested_tier)
            self._model_file = self._discover_onnx_model(None, tier=self.vision_tier)
        ort = _get_onnxruntime()
        if (
            ort is None
            or self._model_file is None
            or os.environ.get("MITODAM_VISION_MODE", "").strip().lower() == "hybrid"
        ):
            reason = (
                "ONNX Runtime wheel not installed in this Python runtime"
                if ort is None
                else "No .onnx vision model placed in assets/models/"
                if self._model_file is None
                else "Vision mode forced to hybrid by MITODAM_VISION_MODE"
            )
            self._info = _hybrid_accelerator_info(reason)
            return False
        model_file = self._model_file
        fallback_notes: list[str] = []
        available = set(ort.get_available_providers())
        for ep_id, tier, ep_label in _PROVIDER_PRIORITY:
            if ep_id not in available:
                fallback_notes.append(f"{tier} ({ep_id}) unavailable")
                continue
            try:
                providers = [ep_id]
                if ep_id != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
                    providers.append("CPUExecutionProvider")
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(model_file),
                    sess_options=sess_opts,
                    providers=providers,
                )
                inp = self._session.get_inputs()[0]
                self._input_name = inp.name
                self._model_stem = model_tag_stem(model_file)
                profile = _ONNX_MODEL_PROFILES.get(self._model_stem, {})
                shape = inp.shape
                if isinstance(profile.get("input_size"), int):
                    self._input_size = int(profile["input_size"])  # type: ignore[arg-type]
                elif len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 32:
                    self._input_size = int(shape[2])
                reason = "" if tier == "NPU" else ("; ".join(fallback_notes) or f"Fell back to {tier}")
                self._info = AcceleratorInfo(
                    tier=tier,
                    backend="ONNX",
                    provider_id=ep_id,
                    display_label=f"{tier} · {ep_label} ({self._model_stem})",
                    # Fused tag: the stored 512-D vector is the mean of
                    # the classical hybrid embedding and this neural
                    # embedding (see embed_rgb_batch). A different tag
                    # forces re-embedding after a tier/model change.
                    model_name=f"fused:hybrid+onnx:{self._model_stem}:{ep_id}",
                    fallback_reason=reason,
                )
                return True
            except Exception as exc:
                self._session = None
                fallback_notes.append(f"{tier} ({ep_id}) init failed: {type(exc).__name__}")
        self._info = _hybrid_accelerator_info("; ".join(fallback_notes))
        return False

    @staticmethod
    def _discover_onnx_model(
        explicit_path: str | Path | None,
        tier: dict[str, object] | None = None,
    ) -> Path | None:
        """Find the bundled .onnx vision model.

        Explicit path wins. Otherwise prefer the selected tier's file; if
        that tier is not bundled on this install, fall back to the largest
        tier file present (best accuracy available), so a partial install
        still runs a real neural model instead of silently dropping to the
        classical fallback. Returns None only when no .onnx is bundled.
        """
        if explicit_path:
            p = Path(explicit_path)
            return p if p.is_file() else None
        from mitodam.asset_paths import models_dir as _bundled_models_dir

        models_dir = _bundled_models_dir()
        ordered = [str(t["model_file"]) for t in _VISION_TIERS]
        if tier is not None:
            wanted = str(tier["model_file"])
            ordered = [wanted] + [n for n in ordered if n != wanted]
        for name in ordered:
            cand = models_dir / name
            if cand.is_file():
                return cand
        # Legacy/alternative names (e.g. a manually placed encoder).
        for name in ("mobileclip_s0_image.onnx", "vision_encoder.onnx"):
            cand = models_dir / name
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def _load_rgb_for_file(path: str | Path, is_video: bool = False) -> np.ndarray | None:
        lp = to_long_path(path)
        if is_video:
            if not (HAS_OPENCV and cv2 is not None):
                return None
            cap = cv2.VideoCapture(lp)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(os.fspath(path))
                if not cap.isOpened():
                    return None
            try:
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if frame_count > 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()

        if not (HAS_PILLOW and Image is not None and ImageOps is not None):
            return None
        try:
            with Image.open(lp) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                # Fast thumbnail prescale avoids wasting RAM decoding 50MP RAW/JPEG into full arrays
                img.thumbnail((512, 512), Image.Resampling.BILINEAR)
                return np.asarray(img, dtype=np.uint8)
        except Exception:
            return None

    def _run_onnx_batch(self, rgb_list: list[np.ndarray]) -> list[np.ndarray]:
        assert self._session is not None and self._input_name is not None
        profile = _ONNX_MODEL_PROFILES.get(self._model_stem or "", {})
        mean_t = tuple(profile.get("mean", _CLIP_MEAN))  # type: ignore[arg-type]
        std_t = tuple(profile.get("std", _CLIP_STD))  # type: ignore[arg-type]
        mean = np.array(mean_t, dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array(std_t, dtype=np.float32).reshape(1, 3, 1, 1)
        output_mode = str(profile.get("output", "flat"))

        tensors = []
        s = self._input_size
        for rgb in rgb_list:
            # Faithful CLIP/DINOv3 preprocessing: resize so the SHORTEST
            # edge is `s`, then take the central s×s crop (never squash the
            # aspect ratio — squashing destroys the geometry the model was
            # trained on).
            h, w = rgb.shape[:2]
            scale = s / max(1, min(h, w))
            nw, nh = max(s, int(round(w * scale))), max(s, int(round(h * scale)))
            if HAS_OPENCV and cv2 is not None:
                resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                y0, x0 = (nh - s) // 2, (nw - s) // 2
                arr = resized[y0 : y0 + s, x0 : x0 + s].astype(np.float32) / 255.0
            else:
                pil = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
                y0, x0 = (nh - s) // 2, (nw - s) // 2
                arr = np.asarray(pil.crop((x0, y0, x0 + s, y0 + s)), dtype=np.float32) / 255.0
            tensors.append(np.transpose(arr, (2, 0, 1)))

        batch_tensor = (np.stack(tensors, axis=0) - mean) / std
        outputs = self._session.run(None, {self._input_name: batch_tensor})
        emb = np.asarray(outputs[0], dtype=np.float32)
        if output_mode == "cls_token" and emb.ndim == 3:
            # DINOv3 last_hidden_state [N, tokens, dim]: token 0 is the
            # global CLS representation; patch tokens are not identity.
            emb = emb[:, 0, :]
        elif emb.ndim > 2:
            emb = emb.reshape(emb.shape[0], -1)
        # Ensure exact 512-D L2-normalized vectors. Shorter embeddings
        # (DINOv3-small: 384-D) are zero-padded — cosine on padded vectors
        # equals cosine on the original dimensions. Wider embeddings
        # (DINOv3-base: 768-D) are random-projected, never truncated.
        emb = _project_to_512(emb, self._model_stem or "unknown")
        emb = _l2_normalize_rows(emb)
        return [emb[i] for i in range(emb.shape[0])]

    def embed_rgb_batch(self, rgb_list: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Embed a batch of RGB uint8 images into 512-D L2-normalized float32 vectors.

        Fused design (Build 2026-12-11, vision-model work): when a neural
        ONNX model is loaded, the stored vector is the L2-normalized mean
        of the classical 512-D hybrid embedding and the neural embedding
        (zero-padded / random-projected to 512-D). Measured reason: neither
        signal alone is best — on the seeded e2e suite the hybrid embedder
        beats most pure neural backends (DINOv2-S pure was S1000 F1 0.14 vs
        hybrid 0.98, because CLS tokens merge distinct synthetic scenes),
        while the neural embedding adds semantic robustness on real photos
        where hand-built features can miss (heavy re-grades, object moves).
        The 50/50 mean keeps the hybrid's precision (distinct-scene fused
        cosine drops below the rotation-path 88% bar) while the neural half
        lifts true edited copies. With no model file, the pure hybrid
        embedding is stored unchanged.
        """
        if not rgb_list:
            return []
        # LAZY LOAD (Build 2026-12-12): the ONNX session is created here,
        # on the first real embedding (Stage C) — never at app startup.
        # If it fails to load, _session stays None and the pure hybrid
        # embedding below is returned unchanged.
        self._ensure_session()
        hybrid = [compute_hybrid_visual_embedding(rgb) for rgb in rgb_list]
        if self._session is not None:
            neural: list[np.ndarray] = []
            for start in range(0, len(rgb_list), self.batch_size):
                chunk = list(rgb_list[start : start + self.batch_size])
                neural.extend(self._run_onnx_batch(chunk))
            fused = [
                _l2_normalize_rows(
                    np.stack([0.5 * h + 0.5 * n]).astype(np.float32)
                )[0]
                for h, n in zip(hybrid, neural)
            ]
            return fused
        return hybrid

    def embed_files_batch(
        self,
        items: Sequence[tuple[int, str, bool]],
    ) -> list[tuple[int, bytes]]:
        """Embed (file_id, full_path, is_video) tuples in bounded batches of `batch_size`."""
        valid_ids: list[int] = []
        valid_rgbs: list[np.ndarray] = []
        out: list[tuple[int, bytes]] = []

        for fid, full_path, is_video in items:
            rgb = self._load_rgb_for_file(full_path, is_video=is_video)
            if rgb is None:
                continue
            valid_ids.append(fid)
            valid_rgbs.append(rgb)
            if len(valid_rgbs) >= self.batch_size:
                vecs = self.embed_rgb_batch(valid_rgbs)
                for vid, vec in zip(valid_ids, vecs):
                    out.append((vid, embedding_to_blob(vec)))
                valid_ids.clear()
                valid_rgbs.clear()

        if valid_rgbs:
            vecs = self.embed_rgb_batch(valid_rgbs)
            for vid, vec in zip(valid_ids, vecs):
                out.append((vid, embedding_to_blob(vec)))
        return out


def _load_aligned_spatial_patch_map(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load an EXIF-oriented 96x96 normalized luminance + LAB chroma + Sobel gradient map for pose verification."""
    lp = to_long_path(path)
    rgb: np.ndarray | None = None
    if HAS_PILLOW and Image is not None and ImageOps is not None:
        try:
            with Image.open(lp) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                img = img.resize((96, 96), Image.Resampling.BILINEAR)
                rgb = np.asarray(img, dtype=np.uint8)
        except Exception:
            rgb = None
    if rgb is None and HAS_OPENCV and cv2 is not None:
        try:
            data = np.fromfile(lp, dtype=np.uint8)
            if data.size > 0:
                bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.size > 0:
                    bgr = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            rgb = None
    if rgb is None:
        return None

    if HAS_OPENCV and cv2 is not None:
        # Mild Gaussian smoothing absorbs sub-pixel burst pan & JPEG ringing while preserving pose/subject structure
        rgb_smooth = cv2.GaussianBlur(rgb, (3, 3), 0.85)
        lab = cv2.cvtColor(rgb_smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = lab[:, :, 0]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        ab = lab[:, :, 1:3]
    else:
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        gy, gx = np.gradient(gray)
        grad = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        ab = rgb[:, :, :2].astype(np.float32)

    # Exposure-invariant zero-mean unit-std luminance normalization
    g_std = float(gray.std())
    gray_n = (gray - float(gray.mean())) / (g_std if g_std > 1e-4 else 1.0)
    gr_std = float(grad.std())
    grad_n = (grad - float(grad.mean())) / (gr_std if gr_std > 1e-4 else 1.0)
    return gray_n.astype(np.float32), grad_n.astype(np.float32), ab.astype(np.float32)


def _patch_structural_agreement(
    ga: np.ndarray,
    gra: np.ndarray,
    aba: np.ndarray,
    gb: np.ndarray,
    grb: np.ndarray,
    abb: np.ndarray,
) -> float:
    """Compute local 4x4 grid + foreground-sensitive structural agreement in [0.0, 100.0].

    True burst shots / JPEG re-encodes / slight exposure shifts agree closely across ALL 16 grid cells.
    Same-background photos with a DIFFERENT foreground pose, expression, or moved subject produce sharp
    local structural divergence in the foreground cells, cleanly dropping the worst-cell score below 95%.
    """
    h, w = ga.shape
    gh, gw = h // 4, w // 4
    cell_scores: list[float] = []
    center_scores: list[float] = []

    for r in range(4):
        y0, y1 = r * gh, (r + 1) * gh
        for c in range(4):
            x0, x1 = c * gw, (c + 1) * gw
            pa = ga[y0:y1, x0:x1]
            pb = gb[y0:y1, x0:x1]
            ea = gra[y0:y1, x0:x1]
            eb = grb[y0:y1, x0:x1]
            ca = aba[y0:y1, x0:x1]
            cb = abb[y0:y1, x0:x1]

            # Local luminance & edge agreement (normalized mean abs diff -> [0, 1])
            lum_diff = float(np.mean(np.abs(pa - pb)))
            lum_sim = max(0.0, 1.0 - lum_diff * 0.36)

            edge_diff = float(np.mean(np.abs(ea - eb)))
            edge_sim = max(0.0, 1.0 - edge_diff * 0.28)

            chroma_diff = float(np.mean(np.abs(ca - cb))) / 48.0
            chroma_sim = max(0.0, 1.0 - chroma_diff)

            cell_sim = 0.48 * lum_sim + 0.30 * edge_sim + 0.22 * chroma_sim
            cell_scores.append(cell_sim)
            if r in (1, 2) and c in (1, 2):
                center_scores.append(cell_sim)

    cell_scores.sort()
    mean_all = sum(cell_scores) / len(cell_scores)
    # Worst 3 cells (18.75% of frame) catch localized pose/expression/object changes against static backgrounds!
    worst_three = sum(cell_scores[:3]) / 3.0
    center_min = min(center_scores) if center_scores else worst_three

    # Blend global consistency with localized foreground consistency
    fused = 0.48 * mean_all + 0.34 * worst_three + 0.18 * center_min
    return round(max(0.0, min(100.0, fused * 100.0)), 2)


def compute_spatial_pose_similarity(
    path_a: str | Path,
    path_b: str | Path,
    *,
    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None = None,
) -> float | None:
    """Verify fine-grained spatial & foreground pose agreement in [0.0, 100.0] with ±3px burst jitter tolerance.

    Designed specifically for high-precision (97%-98%) near-duplicate & burst separation:
      - Allows slight handheld burst camera pan/shake (1px step over ±3px on 96x96) and exposure tweaks.
      - Separates photos sharing an identical background/location where the subject changed pose, gesture, or expression.
    """
    ka = str(path_a)
    kb = str(path_b)
    if cache is not None:
        if ka not in cache:
            cache[ka] = _load_aligned_spatial_patch_map(path_a)
        if kb not in cache:
            cache[kb] = _load_aligned_spatial_patch_map(path_b)
        map_a = cache[ka]
        map_b = cache[kb]
    else:
        map_a = _load_aligned_spatial_patch_map(path_a)
        map_b = _load_aligned_spatial_patch_map(path_b)

    if map_a is None or map_b is None:
        return None

    ga, gra, aba = map_a
    gb, grb, abb = map_b

    # Crop central 90x90 window of A and slide B by dy, dx in {-3..+3} (1px precision) to absorb burst shake
    m = 3
    ga_c = ga[m:-m, m:-m]
    gra_c = gra[m:-m, m:-m]
    aba_c = aba[m:-m, m:-m]

    best_score = 0.0
    for dy in (-3, -2, -1, 0, 1, 2, 3):
        sy0 = m + dy
        sy1 = 96 - m + dy
        for dx in (-3, -2, -1, 0, 1, 2, 3):
            sx0 = m + dx
            sx1 = 96 - m + dx
            score = _patch_structural_agreement(
                ga_c,
                gra_c,
                aba_c,
                gb[sy0:sy1, sx0:sx1],
                grb[sy0:sy1, sx0:sx1],
                abb[sy0:sy1, sx0:sx1],
            )
            if score > best_score:
                best_score = score
                if best_score >= 99.4:
                    return best_score
    return best_score


def find_cosine_similar_pairs(
    file_ids: Sequence[int],
    embeddings: np.ndarray,
    min_similarity_pct: float,
    *,
    block_size: int = 2048,
) -> dict[tuple[int, int], float]:
    """Blocked vectorized cosine similarity search over N x 512 L2-normalized embeddings.

    Memory-bounded (16 MB per block) so 100K+ photos never exhaust RAM while running
    at native SIMD/BLAS speed.
    """
    n = len(file_ids)
    if n < 2:
        return {}
    # Phase B memory ceiling: normalize a float32 input in place
    # instead of materializing a second N x 512 matrix (1 GB at
    # 500K embedded files). Callers pass a freshly built matrix.
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat is embeddings:
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        mat /= np.maximum(norms, 1e-8)
    else:
        mat = _l2_normalize_rows(mat)
    min_cos = max(0.0, min(1.0, float(min_similarity_pct) / 100.0))
    matches: dict[tuple[int, int], float] = {}

    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        blk_a = mat[i0:i1]
        for j0 in range(i0, n, block_size):
            j1 = min(n, j0 + block_size)
            blk_b = mat[j0:j1]
            sims = blk_a @ blk_b.T  # Vectorized BLAS/NEON matmul
            if i0 == j0:
                # Upper triangle strictly above diagonal
                rows, cols = np.where(np.triu(sims >= min_cos, k=1))
            else:
                rows, cols = np.where(sims >= min_cos)
            for r_idx, c_idx in zip(rows.tolist(), cols.tolist()):
                fid_a = int(file_ids[i0 + r_idx])
                fid_b = int(file_ids[j0 + c_idx])
                key = (fid_a, fid_b) if fid_a < fid_b else (fid_b, fid_a)
                pct = round(min(100.0, max(0.0, float(sims[r_idx, c_idx]) * 100.0)), 2)
                if pct > matches.get(key, -1.0):
                    matches[key] = pct
    return matches
