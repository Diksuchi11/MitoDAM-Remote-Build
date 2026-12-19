"""Local "Best Photo" Visual Quality Engine for Burst & Group Duplicate Keeper Selection.

Evaluates photographic quality 100% locally (ARM64 + x86_64 safe, zero cloud):
  - Focus & Sharpness (Laplacian variance + Tenengrad gradient, center- & face-weighted)
  - Exposure & Dynamic-Range Contrast Balance (penalizes blown highlights, crushed shadows & flat haze)
  - Face & Eye-Open Quality via bundled OpenCV YuNet 5-point facial landmarks (detects closed/blinking
    eyes and out-of-focus faces in portrait/group bursts so the sharpest open-eye frame wins).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mitodam.platform.win32_paths import to_long_path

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


@dataclass(slots=True)
class PhotoQualityMetrics:
    """Comprehensive visual quality breakdown for Best Photo keeper selection."""

    overall_score: float               # 0.0 .. 100.0
    sharpness_score: float             # 0.0 .. 100.0
    exposure_score: float              # 0.0 .. 100.0
    face_count: int = 0
    eyes_open_count: int = 0
    eyes_closed_count: int = 0
    eye_open_ratio: float | None = None
    face_sharpness_score: float | None = None
    quality_badges: tuple[str, ...] = ()

    @property
    def summary_text(self) -> str:
        return " · ".join(self.quality_badges) if self.quality_badges else f"Quality {int(round(self.overall_score))}"


# Thread-safe shared YuNet detector for fast face + 5-point eye landmark localization
_YUNET_LOCK = threading.Lock()
_YUNET_DETECTOR = None
_YUNET_INITIALIZED = False


def _get_shared_yunet():
    global _YUNET_DETECTOR, _YUNET_INITIALIZED
    if _YUNET_INITIALIZED:
        return _YUNET_DETECTOR
    with _YUNET_LOCK:
        if _YUNET_INITIALIZED:
            return _YUNET_DETECTOR
        _YUNET_INITIALIZED = True
        if not (HAS_OPENCV and cv2 is not None and hasattr(cv2, "FaceDetectorYN")):
            return None
        from mitodam.asset_paths import models_dir

        model_path = models_dir() / "face_detection_yunet_2023mar.onnx"
        if model_path.is_file():
            try:
                _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
                    str(model_path),
                    "",
                    (320, 320),
                    score_threshold=0.62,
                    nms_threshold=0.35,
                    top_k=30,
                )
            except Exception:
                _YUNET_DETECTOR = None
    return _YUNET_DETECTOR


def laplacian_variance(gray: np.ndarray) -> float:
    """Raw grayscale Laplacian variance Var(∇²I) — Master Plan sharpness.

    Stored per file in ``files.sharpness_score`` at decode time so
    duplicate/Best Photo logic ranks masters without re-decoding.
    Pure NumPy (3x3 Laplacian kernel) so it works without OpenCV and
    is bit-deterministic across platforms.
    """
    if gray is None or gray.size < 9:
        return 0.0
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    lap = (
        -4.0 * arr[1:-1, 1:-1]
        + arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
    )
    return round(max(0.0, float(lap.var())), 4)


def sharpness_score_rgb(rgb: np.ndarray) -> float:
    """Laplacian-variance sharpness of an RGB uint8 image (decode-time)."""
    if rgb is None or rgb.size == 0:
        return 0.0
    gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
    return laplacian_variance(gray)


def _compute_sharpness_0_100(gray: np.ndarray) -> float:
    """Compute resolution-normalized focus sharpness score in [0.0, 100.0].

    Blends Laplacian variance (2nd-derivative crispness, drops sharply under optical blur)
    and Tenengrad Sobel energy using Michaelis-Menten saturation curves so:
      - Blurry / out-of-focus frames score ~2-25 (`⚠ Blurry`)
      - Moderate everyday focus scores ~35-60
      - Crisp in-focus detail scores ~65-96 (`Sharp Focus`)
    """
    if cv2 is None or gray is None or gray.size < 64:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    lap_var = max(0.0, float(lap.var()))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = max(0.0, float(np.mean(gx * gx + gy * gy)))

    # Smooth physical saturation curves (half-max at lap_var=180, tenengrad=2200)
    lap_norm = (100.0 * lap_var) / (lap_var + 180.0)
    ten_norm = (100.0 * tenengrad) / (tenengrad + 2200.0)
    return round(min(100.0, 0.72 * lap_norm + 0.28 * ten_norm), 2)


def _compute_exposure_0_100(gray: np.ndarray) -> tuple[float, str | None]:
    """Evaluate exposure & contrast balance in [0.0, 100.0] plus an optional diagnostic tag."""
    if gray is None or gray.size < 64:
        return 50.0, None
    arr = gray.astype(np.float32)
    mean_luma = float(arr.mean())
    std_luma = float(arr.std())
    p05 = float(np.percentile(arr, 5))
    p95 = float(np.percentile(arr, 95))
    dyn_range = max(0.0, p95 - p05)

    clip_hi = float((arr >= 250.0).mean())
    clip_lo = float((arr <= 8.0).mean())

    # Target well-exposed luminance centered near 122 with gentle tolerance [75..180]
    if 75.0 <= mean_luma <= 180.0:
        luma_score = 100.0 - abs(mean_luma - 125.0) * 0.25
    elif mean_luma < 75.0:
        luma_score = max(0.0, 88.0 - (75.0 - mean_luma) * 1.45)
    else:
        luma_score = max(0.0, 88.0 - (mean_luma - 180.0) * 1.45)

    # Contrast / dynamic range health
    contrast_score = min(100.0, (std_luma / 52.0) * 60.0 + (dyn_range / 195.0) * 40.0)

    # Clipping penalties (blown highlights / crushed shadows)
    clip_penalty = 0.0
    if clip_hi > 0.14:
        clip_penalty += min(45.0, (clip_hi - 0.14) * 120.0)
    if clip_lo > 0.22:
        clip_penalty += min(40.0, (clip_lo - 0.22) * 105.0)

    score = round(max(0.0, min(100.0, 0.55 * luma_score + 0.45 * contrast_score - clip_penalty)), 2)

    diag: str | None = None
    if mean_luma > 205.0 or clip_hi > 0.24:
        diag = "Overexposed"
    elif mean_luma < 48.0 or clip_lo > 0.34:
        diag = "Underexposed"
    elif std_luma < 20.0 or dyn_range < 55.0:
        diag = "Low Contrast"
    elif score >= 74.0:
        diag = "Balanced Exposure"
    return score, diag


def evaluate_eye_openness(eye_gray: np.ndarray) -> tuple[bool, float]:
    """Estimate whether a single localized eye ROI is open vs. closed/blinking.

    Open eye signatures:
      - Bright sclera flanking a noticeably darker central iris/pupil (`sclera_contrast`)
      - Significant vertical height of the dark iris core inside the central column band
      - Balanced horizontal Sobel gradient (left/right iris walls) relative to vertical lid line

    Closed / blinking eye signatures:
      - Thin dark horizontal crease across the lid with strong vertical gradient (`|gy| >> |gx|`)
      - Weak bright-dark-bright sclera contrast along the horizontal midline
      - Minimal vertical iris aperture span
    """
    if cv2 is None or eye_gray is None or eye_gray.ndim != 2:
        return True, 0.5
    eh, ew = eye_gray.shape[:2]
    if eh < 6 or ew < 10:
        return True, 0.5

    # Normalize eye patch to canonical 40x24 resolution for scale-invariant comparisons
    patch = cv2.resize(eye_gray, (40, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    ph, pw = patch.shape

    # Contrast-normalize locally so dim indoor faces still separate sclera vs. pupil cleanly
    p_min = float(np.percentile(patch, 5))
    p_max = float(np.percentile(patch, 95))
    span = max(12.0, p_max - p_min)
    norm = np.clip((patch - p_min) / span, 0.0, 1.0)

    # 1. Bright-dark-bright horizontal sclera-to-pupil profile in central band (rows 6..18)
    mid_band = norm[6:18, :]
    left_flank = mid_band[:, 3:13]
    center_iris = mid_band[:, 14:26]
    right_flank = mid_band[:, 27:37]

    flank_bright = 0.5 * (float(np.percentile(left_flank, 82)) + float(np.percentile(right_flank, 82)))
    iris_dark = float(np.percentile(center_iris, 18))
    sclera_contrast = max(0.0, flank_bright - iris_dark)

    # Also check how much brighter the bright flanks are than the *mean* center (distinguishes uniform lid line)
    flank_mean = 0.5 * (float(left_flank.mean()) + float(right_flank.mean()))
    center_mean = float(center_iris.mean())
    horiz_dip = max(0.0, flank_mean - center_mean)

    # 2. Vertical iris aperture height inside central iris zone (closed blink collapses to 1-3 thin rows)
    dark_thresh = min(0.38, iris_dark + 0.16)
    center_dark_mask = center_iris < dark_thresh
    row_has_dark = center_dark_mask.mean(axis=1) >= 0.22
    aperture_rows = int(row_has_dark.sum())
    aperture_ratio = aperture_rows / float(mid_band.shape[0])

    # Check if the dark crease spans uniformly across the entire width (classic closed eyelid line!)
    flank_dark_mask = (np.hstack([left_flank, right_flank]) < dark_thresh)
    flank_dark_frac = float(flank_dark_mask.mean())
    center_dark_frac = float(center_dark_mask.mean())
    crease_penalty = 0.0
    if flank_dark_frac >= center_dark_frac * 0.78 and horiz_dip < 0.08:
        crease_penalty = 0.28

    # 3. Horizontal vs. vertical edge energy inside eye center
    gx = np.abs(cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3))
    egx = float(gx[5:19, 8:32].mean())
    egy = float(gy[5:19, 8:32].mean())
    gx_balance = egx / max(1e-5, egx + egy)

    # Fuse signals into [0.0, 1.0] openness probability
    openness = (
        0.34 * min(1.0, sclera_contrast / 0.55)
        + 0.26 * min(1.0, horiz_dip / 0.22)
        + 0.22 * min(1.0, aperture_ratio / 0.50)
        + 0.18 * min(1.0, max(0.0, (gx_balance - 0.22) / 0.30))
        - crease_penalty
    )
    openness = round(max(0.0, min(1.0, openness)), 3)
    return (openness >= 0.44), openness


def _load_bgr_oriented(path: str | Path) -> np.ndarray | None:
    if not (HAS_OPENCV and cv2 is not None):
        return None
    lp = to_long_path(path)
    # Try Pillow first for reliable EXIF orientation (portrait bursts taken vertically!)
    if HAS_PILLOW and Image is not None and ImageOps is not None:
        try:
            with Image.open(lp) as raw:
                oriented = ImageOps.exif_transpose(raw).convert("RGB")
                oriented.thumbnail((960, 960), Image.Resampling.BILINEAR)
                rgb = np.asarray(oriented, dtype=np.uint8)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    try:
        data = np.fromfile(lp, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def analyze_bgr_quality(
    bgr: np.ndarray,
    *,
    face_boxes_with_eyes: Sequence[tuple[tuple[float, float, float, float], tuple[float, float], tuple[float, float]]] | None = None,
    check_faces: bool = True,
) -> PhotoQualityMetrics:
    """Compute sharpness, exposure, and face/eye-open quality metrics on a BGR frame."""
    assert cv2 is not None
    h, w = bgr.shape[:2]
    scale = min(1.0, 720.0 / max(1, w, h))
    work = (
        cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else bgr
    )
    wh, ww = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # 1. Sharpness (blend full frame + center subject region)
    full_sharp = _compute_sharpness_0_100(gray)
    cy0, cy1 = int(wh * 0.18), int(wh * 0.82)
    cx0, cx1 = int(ww * 0.18), int(ww * 0.82)
    center_sharp = _compute_sharpness_0_100(gray[cy0:cy1, cx0:cx1]) if (cy1 - cy0 >= 32 and cx1 - cx0 >= 32) else full_sharp
    sharpness = round(0.45 * full_sharp + 0.55 * center_sharp, 2)

    # 2. Exposure & contrast balance
    exposure, exp_diag = _compute_exposure_0_100(gray)

    # 3. Face & Eye-Open Quality (using YuNet 5-point landmarks or caller-provided eye landmarks)
    face_list: list[tuple[tuple[float, float, float, float], tuple[float, float], tuple[float, float]]] = []
    if face_boxes_with_eyes is not None:
        for (fx, fy, fw, fh), (rex, rey), (lex, ley) in face_boxes_with_eyes:
            face_list.append(((fx * scale, fy * scale, fw * scale, fh * scale), (rex * scale, rey * scale), (lex * scale, ley * scale)))
    elif check_faces and wh >= 48 and ww >= 48:
        yunet = _get_shared_yunet()
        if yunet is not None:
            try:
                with _YUNET_LOCK:
                    yunet.setInputSize((ww, wh))
                    _ok, dets = yunet.detect(work)
                if dets is not None and len(dets) > 0:
                    for row in dets:
                        conf = float(row[14])
                        fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        if conf < 0.62 or fw < 28.0 or fh < 28.0:
                            continue
                        re_pt = (float(row[4]), float(row[5]))
                        le_pt = (float(row[6]), float(row[7]))
                        face_list.append(((fx, fy, fw, fh), re_pt, le_pt))
            except Exception:
                pass

    face_count = len(face_list)
    eyes_open_count = 0
    eyes_closed_count = 0
    face_sharps: list[float] = []

    for (fx, fy, fw, fh), (rex, rey), (lex, ley) in face_list:
        x0, y0 = max(0, int(fx)), max(0, int(fy))
        x1, y1 = min(ww, int(fx + fw)), min(wh, int(fy + fh))
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            face_sharps.append(_compute_sharpness_0_100(gray[y0:y1, x0:x1]))

        iod = math.hypot(lex - rex, ley - rey)
        eye_w = max(12.0, iod * 0.44 if iod >= 12.0 else fw * 0.26)
        eye_h = max(8.0, eye_w * 0.62)

        eye_scores: list[tuple[bool, float]] = []
        for ex, ey in ((rex, rey), (lex, ley)):
            ex0 = max(0, int(round(ex - eye_w / 2.0)))
            ey0 = max(0, int(round(ey - eye_h / 2.0)))
            ex1 = min(ww, int(round(ex + eye_w / 2.0)))
            ey1 = min(wh, int(round(ey + eye_h / 2.0)))
            if ex1 - ex0 >= 8 and ey1 - ey0 >= 6:
                eye_scores.append(evaluate_eye_openness(gray[ey0:ey1, ex0:ex1]))

        if len(eye_scores) == 2:
            avg_open = 0.5 * (eye_scores[0][1] + eye_scores[1][1])
            min_open = min(eye_scores[0][1], eye_scores[1][1])
            is_face_open = (eye_scores[0][0] and eye_scores[1][0]) or (avg_open >= 0.46 and min_open >= 0.34)
        elif len(eye_scores) == 1:
            is_face_open = eye_scores[0][0]
        else:
            is_face_open = True

        if is_face_open:
            eyes_open_count += 1
        else:
            eyes_closed_count += 1

    face_sharp_avg = round(sum(face_sharps) / len(face_sharps), 2) if face_sharps else None
    eye_open_ratio = round(eyes_open_count / float(face_count), 3) if face_count > 0 else None

    # Blend subject sharpness with face sharpness when faces are present
    effective_sharpness = (
        round(0.45 * sharpness + 0.55 * face_sharp_avg, 2)
        if face_sharp_avg is not None
        else sharpness
    )

    # Overall visual quality in [0, 100]
    if face_count > 0 and eye_open_ratio is not None:
        overall = (
            0.46 * effective_sharpness
            + 0.22 * exposure
            + 0.32 * (eye_open_ratio * 100.0)
        )
        if eyes_closed_count > 0:
            overall = max(0.0, overall - 14.0 * (eyes_closed_count / float(face_count)))
    else:
        overall = 0.68 * effective_sharpness + 0.32 * exposure
    overall = round(max(0.0, min(100.0, overall)), 2)

    badges: list[str] = []
    if effective_sharpness >= 60.0:
        badges.append(f"Sharp Focus ({int(round(effective_sharpness))})")
    elif effective_sharpness < 28.0:
        badges.append(f"⚠ Blurry ({int(round(effective_sharpness))})")
    else:
        badges.append(f"Focus {int(round(effective_sharpness))}")

    if exp_diag:
        badges.append(exp_diag)

    if face_count > 0:
        if eyes_closed_count == 0:
            badges.append(f"Eyes Open ({eyes_open_count}/{face_count})")
        else:
            lbl = "1 Blink" if eyes_closed_count == 1 else f"{eyes_closed_count} Blinks"
            badges.append(f"⚠ {lbl} ({eyes_open_count}/{face_count} open)")

    return PhotoQualityMetrics(
        overall_score=overall,
        sharpness_score=effective_sharpness,
        exposure_score=exposure,
        face_count=face_count,
        eyes_open_count=eyes_open_count,
        eyes_closed_count=eyes_closed_count,
        eye_open_ratio=eye_open_ratio,
        face_sharpness_score=face_sharp_avg,
        quality_badges=tuple(badges),
    )


def analyze_photo_quality(
    path: str | Path,
    *,
    check_faces: bool = True,
) -> PhotoQualityMetrics | None:
    """Load an image file and compute local Best Photo visual quality metrics."""
    bgr = _load_bgr_oriented(path)
    if bgr is None or bgr.size == 0:
        return None
    try:
        return analyze_bgr_quality(bgr, check_faces=check_faces)
    except Exception:
        return None
