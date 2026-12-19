"""Structured Diagnostic & Decision-Signal Inspector for MitoDAM (Verification & Debugging).

Provides deterministic, JSON-serializable decision traces for:
  1. Active Runtime Capability Probe (`probe_runtime_capabilities`): reports exact loadability
     of ONNX Runtime, WinRT OCR, OpenCV DNN models, Pillow, Blake3, and local cached weights.
  2. Single-Asset Decision Trace (`inspect_asset`): records file health, dimensions, EXIF/timestamp,
     exact/pixel/perceptual hashes, Best Photo quality breakdown, utility candidate scores,
     corroborating signals, redacted OCR verification, final category/tags, and dedupe group/keeper reason.
  3. Pairwise Comparison Trace (`inspect_pair`): exposes Tier 1 exact byte, Tier 2 exact pixel,
     Stage B pHash/dHash, Stage C visual cosine, 4x4 foreground/pose spatial alignment, aspect-ratio
     compatibility, DINOv3 gate verdict, fused score, and exact merge/reject guardrail reason.
  4. Full Run Diagnostic Export (`inspect_run`): inspects every asset & duplicate group in a scan run.

100% local-first, read-only (never mutates files on disk), zero UI clutter, MRZ/PII strictly redacted.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mitodam.config import AppSettings, FileCategory, categorize_extension
from mitodam.core.deduplicator import (
    DeduplicationEngine,
    compute_keeper_score,
    compute_visual_similarity,
    explain_keeper_choice,
)
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.handwriting_detector import compute_handwriting_ink_score, deep_handwriting_check
from mitodam.core.metadata_engine import (
    extract_image_exif_rich,
    extract_xmp_datetime,
    parse_filename_datetime,
    parse_folder_datetime,
    parse_video_creation_time,
)
from mitodam.core.photo_quality import PhotoQualityMetrics, analyze_photo_quality
from mitodam.core.screenshot_detector import compute_ui_text_density_score, deep_screenshot_check
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.core.file_health import classify_file_health
from mitodam.platform.win32_paths import to_long_path
from mitodam.workers.dinov3_verifier import (
    DINOV3_MERGE_COSINE_THRESHOLD,
    DINOv3GeometryVerifier,
    check_strict_aspect_ratio_match,
    should_run_dinov3_gate,
)
from mitodam.workers.hash_pool import (
    compute_full_blake3,
    compute_image_fingerprint,
    compute_pixel_blake3,
    signed64_to_uint64,
)
from mitodam.workers.model_registry import (
    HAS_ONNXRUNTIME,
    HAS_ONNXRUNTIME_QNN,
    MODEL_SPECS,
    ModelRegistry,
    discover_arm64_ort_devices,
    is_ort_genai_available,
    is_winrt_ocr_available,
)
from mitodam.workers.vision_embedder import (
    VisionEmbeddingEngine,
    blob_to_embedding,
    compute_spatial_pose_similarity,
)
from mitodam.workers.winrt_ocr import (
    WinRTOcrVerifier,
    analyze_document_or_certificate_ocr_text,
    analyze_handwriting_ocr_text,
    analyze_passport_id_ocr_text,
    analyze_receipt_ocr_text,
    redact_sensitive_mrz_and_id_text,
)


def _safe_find_spec(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@dataclass(slots=True)
class RuntimeCapabilityReport:
    """Honest snapshot of loadable ML/OCR/CV libraries and locally cached model artifacts."""

    python_version: str
    platform_arch: str
    onnxruntime_available: bool
    onnxruntime_qnn_available: bool
    onnxruntime_providers: tuple[str, ...]
    onnxruntime_ep_devices: tuple[str, ...]
    onnxruntime_genai_available: bool
    winrt_ocr_available: bool
    opencv_available: bool
    opencv_version: str
    opencv_yunet_ready: bool
    opencv_sface_ready: bool
    pillow_available: bool
    blake3_available: bool
    imagehash_available: bool
    exifread_available: bool
    pdf_renderer_available: bool
    active_vision_backend: str
    active_face_backend: str
    cached_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    environment_blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AssetDecisionTrace:
    """Complete verifiable decision trace for a single file."""

    file_path: str
    filename: str
    extension: str
    size_bytes: int
    width: int | None
    height: int | None
    file_health: str
    initial_category: str
    final_category: str
    has_camera_exif: bool
    camera_model: str | None
    exif_datetime: str | None
    resolved_datetime: str | None
    timestamp_source: str | None
    blake3_hex: str | None
    pixel_blake3_hex: str | None
    phash_hex: str | None
    dhash_hex: str | None
    screenshot_check: tuple[bool, str | None]
    screenshot_ui_score: float
    handwriting_check: tuple[bool, str | None]
    handwriting_ink_score: float
    photo_quality: dict[str, Any] | None
    utility_scores: dict[str, float]
    corroborating_signals: dict[str, list[str]]
    ocr_backend: str
    ocr_verdicts: dict[str, Any]
    assigned_tags: list[str]
    is_borderline: bool
    manual_override: bool
    dedup_group_id: int | None = None
    dedup_tier: str | None = None
    match_reason: str | None = None
    is_keeper: bool = True
    keeper_score: float | None = None
    keeper_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PairComparisonTrace:
    """Complete verifiable pairwise deduplication trace exposing every tier, score & guardrail."""

    path_a: str
    path_b: str
    dims_a: tuple[int | None, int | None]
    dims_b: tuple[int | None, int | None]
    threshold: float
    same_day_bias: bool
    exact_byte_match: bool
    exact_pixel_match: bool
    aspect_ratio_compatible: bool
    phash_similarity: float | None
    dhash_similarity: float | None
    stage_b_similarity: float | None
    stage_c_cosine_similarity: float | None
    spatial_pose_similarity: float | None
    dinov3_gated_in: bool
    dinov3_backend: str
    dinov3_similarity: float | None
    dinov3_should_merge: bool | None
    fused_similarity: float
    would_merge: bool
    match_tier: str            # "EXACT_BYTE" | "EXACT_PIXEL" | "VISUAL" | "NO_MATCH"
    decision_reason: str
    recommended_keeper: str | None = None
    keeper_score_a: float | None = None
    keeper_score_b: float | None = None
    keeper_reason_a: str = ""
    keeper_reason_b: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_runtime_capabilities(settings: AppSettings | None = None) -> RuntimeCapabilityReport:
    """Probe actual loadable ML/OCR/CV backends and local cached model files in the active Python env."""
    cfg = settings or AppSettings()
    registry = ModelRegistry(models_dir=cfg.models_dir, resource_mode=cfg.resource_mode)

    ort_providers: tuple[str, ...] = ()
    ort_ep_devices: tuple[str, ...] = ()
    if HAS_ONNXRUNTIME:
        dev_info = discover_arm64_ort_devices()
        ort_providers = tuple(str(p) for p in dev_info["available_providers"])
        ort_ep_devices = tuple(
            f"{d['ep_name']}:{d['device_type']}" for d in dev_info["ep_devices"]
        )

    cv_ok = False
    cv_ver = ""
    yunet_ok = False
    sface_ok = False
    try:
        import cv2  # type: ignore[import-untyped]
        cv_ok = True
        cv_ver = str(getattr(cv2, "__version__", ""))
        pkg_models = Path(__file__).resolve().parents[3] / "assets" / "models"
        yunet_ok = (pkg_models / "face_detection_yunet_2023mar.onnx").is_file() and hasattr(cv2, "FaceDetectorYN")
        sface_ok = (pkg_models / "face_recognition_sface_2021dec.onnx").is_file() and hasattr(cv2, "FaceRecognizerSF")
    except Exception:
        pass

    cached: dict[str, dict[str, Any]] = {}
    for mid in MODEL_SPECS:
        st = registry.get_model_status(mid)
        cached[mid] = {
            "installed": st.installed,
            "verified": st.verified,
            "primary_path": str(st.primary_path) if st.primary_path else None,
            "total_bytes": st.total_bytes,
            "active_provider": st.active_provider,
            "license": st.spec.license_name,
        }

    vision = VisionEmbeddingEngine(
        resource_mode=cfg.resource_mode,
        registry=registry,
        siglip2_variant=cfg.siglip2_variant,
    )
    active_vision = vision.accelerator_info.display_label

    det_p, rec_p, pack_name = registry.locate_insightface_pack()
    if HAS_ONNXRUNTIME and pack_name in ("buffalo_l", "antelopev2") and rec_p is not None:
        active_face = f"InsightFace {pack_name} (ONNX Runtime)"
    elif yunet_ok and sface_ok:
        active_face = "OpenCV DNN YuNet + SFace ONNX"
    elif cv_ok:
        active_face = "OpenCV Haar Cascade Fallback"
    else:
        active_face = "Unavailable"

    blockers: list[str] = []
    if not HAS_ONNXRUNTIME:
        blockers.append(
            f"onnxruntime wheel not installed on Python {sys.version_info.major}.{sys.version_info.minor} "
            f"{platform.machine()} (SigLIP 2 / DINOv3 / InsightFace ORT sessions fall back to OpenCV/NumPy engines)"
        )
    if not is_ort_genai_available():
        blockers.append("onnxruntime-genai not installed (Stage 3 local VLM Qwen3.5-0.8B inactive; rule/geo naming active)")
    if not is_winrt_ocr_available():
        blockers.append("winrt-Windows.Media.Ocr wheel not installed (OCR verification falls back to structural layout/ink heuristics)")
    if not (_safe_find_spec("fitz") or _safe_find_spec("pypdfium2")):
        blockers.append("PyMuPDF/pypdfium2 not installed (PDF thumbnails use lightweight metadata/text paper renderer)")

    return RuntimeCapabilityReport(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform_arch=platform.machine() or platform.platform(),
        onnxruntime_available=HAS_ONNXRUNTIME,
        onnxruntime_qnn_available=HAS_ONNXRUNTIME_QNN,
        onnxruntime_providers=ort_providers,
        onnxruntime_ep_devices=ort_ep_devices,
        onnxruntime_genai_available=is_ort_genai_available(),
        winrt_ocr_available=is_winrt_ocr_available(),
        opencv_available=cv_ok,
        opencv_version=cv_ver,
        opencv_yunet_ready=yunet_ok,
        opencv_sface_ready=sface_ok,
        pillow_available=_safe_find_spec("PIL"),
        blake3_available=_safe_find_spec("blake3"),
        imagehash_available=_safe_find_spec("imagehash"),
        exifread_available=_safe_find_spec("exifread"),
        pdf_renderer_available=_safe_find_spec("fitz") or _safe_find_spec("pypdfium2"),
        active_vision_backend=active_vision,
        active_face_backend=active_face,
        cached_models=cached,
        environment_blockers=tuple(blockers),
    )


@dataclass(slots=True)
class _SingleFileMeta:
    exif_datetime: str | None = None
    resolved_datetime: str | None = None
    timestamp_source: str = "FILESYSTEM"
    gps_lat: float | None = None
    gps_lon: float | None = None
    camera_model: str | None = None
    has_camera_exif: bool = False
    software_tag: str | None = None
    width: int | None = None
    height: int | None = None


def _extract_single_file_meta(
    full_path: str,
    ext: str,
    *,
    filename: str,
    parent_rel_dir: str,
) -> _SingleFileMeta:
    cat = categorize_extension(ext)
    exif_dt: str | None = None
    gps_lat: float | None = None
    gps_lon: float | None = None
    cam_model: str | None = None
    has_cam = False
    sw_tag: str | None = None
    resolved_dt: str | None = None
    ts_source = "FILESYSTEM"

    if cat in (FileCategory.PHOTO, FileCategory.SCREENSHOT, FileCategory.HANDWRITING):
        exif_dt, gps_lat, gps_lon, cam_model, has_cam, sw_tag = extract_image_exif_rich(full_path)
        if exif_dt:
            resolved_dt, ts_source = exif_dt, "EXIF"
    elif cat == FileCategory.VIDEO:
        v_dt = parse_video_creation_time(full_path)
        if v_dt:
            resolved_dt, ts_source = v_dt, "VIDEO_ATOM"

    if resolved_dt is None:
        xmp_dt = extract_xmp_datetime(full_path)
        if xmp_dt:
            resolved_dt, ts_source = xmp_dt, "XMP"
    if resolved_dt is None:
        fn_dt = parse_filename_datetime(filename)
        if fn_dt:
            resolved_dt, ts_source = fn_dt, "FILENAME"
    if resolved_dt is None:
        fd_dt = parse_folder_datetime(parent_rel_dir)
        if fd_dt:
            resolved_dt, ts_source = fd_dt, "FOLDER_NAME"
    if resolved_dt is None:
        try:
            mt = os.stat(to_long_path(full_path)).st_mtime
            resolved_dt = datetime.fromtimestamp(mt, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except OSError:
            resolved_dt = None

    return _SingleFileMeta(
        exif_datetime=exif_dt,
        resolved_datetime=resolved_dt,
        timestamp_source=ts_source,
        gps_lat=gps_lat,
        gps_lon=gps_lon,
        camera_model=cam_model,
        has_camera_exif=has_cam,
        software_tag=sw_tag,
    )


def _quality_to_dict(q: PhotoQualityMetrics | None) -> dict[str, Any] | None:
    if q is None:
        return None
    d = asdict(q)
    d["summary_text"] = q.summary_text
    return d


def inspect_asset(
    path: str | Path,
    *,
    root_dir: str | Path | None = None,
    settings: AppSettings | None = None,
    ocr_verifier: WinRTOcrVerifier | None = None,
    vision_engine: VisionEmbeddingEngine | None = None,
    has_faces_override: bool | None = None,
    face_boxes_override: list[tuple[float, float, float, float]] | None = None,
    siglip_scores_override: dict[str, float] | None = None,
) -> AssetDecisionTrace:
    """Inspect a single file on disk and return its complete structured decision trace."""
    cfg = settings or AppSettings()
    p = Path(path)
    full_path = str(p)
    filename = p.name
    ext = p.suffix.lower()
    if root_dir is not None:
        try:
            rel = os.path.relpath(full_path, str(root_dir))
            parent_rel = "" if os.path.dirname(rel) in ("", ".") else os.path.dirname(rel)
        except ValueError:
            parent_rel = p.parent.name
    else:
        parent_rel = p.parent.name

    try:
        st = os.stat(to_long_path(full_path))
        size_bytes = int(st.st_size)
    except OSError:
        size_bytes = 0

    _healthy, health_code = classify_file_health(full_path, size_bytes, ext)
    init_cat = categorize_extension(ext)

    # Metadata extraction
    meta = _extract_single_file_meta(full_path, ext, filename=filename, parent_rel_dir=parent_rel)
    has_cam = bool(meta.has_camera_exif or meta.camera_model)
    width = meta.width
    height = meta.height

    # Hashes & visual fingerprints (images only for pixel/phash)
    b3_bytes = compute_full_blake3(full_path) if size_bytes > 0 else None
    b3_hex = b3_bytes.hex() if b3_bytes else None
    px_hex: str | None = None
    ph_hex: str | None = None
    dh_hex: str | None = None
    is_image = init_cat in (FileCategory.PHOTO, FileCategory.SCREENSHOT, FileCategory.HANDWRITING)

    if is_image and size_bytes > 0:
        px_b = compute_pixel_blake3(full_path)
        px_hex = px_b.hex() if px_b else None
        fp = compute_image_fingerprint(full_path)
        if fp is not None:
            ph_hex = f"{signed64_to_uint64(fp.phash_s64):016x}"
            dh_hex = f"{signed64_to_uint64(fp.dhash_s64):016x}"
            if width is None:
                width = fp.width
            if height is None:
                height = fp.height

    # Screenshot & Handwriting deep checks
    ss_hit, ss_reason = deep_screenshot_check(
        full_path,
        filename=filename,
        parent_rel_dir=parent_rel,
        extension=ext,
        width=width,
        height=height,
        has_camera_exif=has_cam,
        software_tag=meta.software_tag,
    )
    ss_ui_score = compute_ui_text_density_score(full_path) if is_image and size_bytes > 0 else 0.0

    hw_hit, hw_reason = deep_handwriting_check(
        full_path,
        filename=filename,
        parent_rel_dir=parent_rel,
        extension=ext,
    )
    hw_ink_score = compute_handwriting_ink_score(full_path) if is_image and size_bytes > 0 else 0.0

    final_cat = init_cat
    if ss_hit and init_cat == FileCategory.PHOTO:
        final_cat = FileCategory.SCREENSHOT
    elif hw_hit and init_cat == FileCategory.PHOTO:
        final_cat = FileCategory.HANDWRITING

    # Best Photo quality metrics
    q_metrics: PhotoQualityMetrics | None = None
    if is_image and size_bytes > 0 and _healthy:
        q_metrics = analyze_photo_quality(full_path, check_faces=True)

    has_faces = (
        bool(has_faces_override)
        if has_faces_override is not None
        else (bool(q_metrics and q_metrics.face_count > 0))
    )

    # OCR verification snapshot (strictly redacted)
    ocr = ocr_verifier if ocr_verifier is not None else WinRTOcrVerifier(enabled=cfg.enable_winrt_ocr)
    ocr_backend = "unavailable"
    ocr_verdicts: dict[str, Any] = {}
    if ocr.is_available and is_image and size_bytes > 0:
        ocr_res = ocr.recognize_file(full_path)
        ocr_backend = ocr_res.backend
        if ocr_res.available and ocr_res.text:
            rcpt_v = analyze_receipt_ocr_text(ocr_res.text)
            id_v = analyze_passport_id_ocr_text(ocr_res.text)
            doc_v = analyze_document_or_certificate_ocr_text(ocr_res.text)
            hw_v_ok, hw_v_delta = analyze_handwriting_ocr_text(ocr_res.text)
            ocr_verdicts = {
                "redacted_preview": redact_sensitive_mrz_and_id_text(ocr_res.text)[:160],
                "receipt": {"matched": rcpt_v.matched, "confidence": rcpt_v.confidence, "signals": list(rcpt_v.signals)},
                "passport_id": {"matched": id_v.matched, "confidence": id_v.confidence, "has_mrz": id_v.has_mrz, "signals": list(id_v.redacted_signals)},
                "document_certificate": {"is_document": doc_v.is_document, "is_certificate": doc_v.is_certificate, "confidence": doc_v.confidence, "signals": list(doc_v.signals)},
                "handwriting": {"supports": hw_v_ok, "delta": hw_v_delta},
            }

    # Optional SigLIP 2 anchor scoring
    sig_scores = siglip_scores_override
    if sig_scores is None and vision_engine is not None and is_image and size_bytes > 0:
        try:
            emb_res = vision_engine.embed_files_batch([(1, full_path, False)])
            if emb_res:
                sig_scores = vision_engine.score_utility_anchors(blob_to_embedding(emb_res[0][1]))
        except Exception:
            sig_scores = None

    util_eval = GalleryClassifier.evaluate_two_signal_utilities(
        full_path,
        filename=filename,
        parent_rel_dir=parent_rel,
        extension=ext,
        has_camera_exif=has_cam,
        has_faces=has_faces,
        face_boxes=face_boxes_override,
        is_screenshot=(final_cat == FileCategory.SCREENSHOT),
        siglip_scores=sig_scores,
        ocr_verifier=ocr,
    )
    # Keep final_category consistent when Two-Signal verification proves Passport/ID, Receipt, or Printed Doc/Certificate over Handwriting
    if final_cat == FileCategory.HANDWRITING and (
        "PASSPORTS_IDS" in util_eval.assigned_tags
        or "RECEIPTS" in util_eval.assigned_tags
        or ("DOCUMENTS" in util_eval.assigned_tags and "HANDWRITING" not in util_eval.assigned_tags)
    ):
        final_cat = FileCategory.PHOTO

    keeper_rec: dict[str, object] = {
        "width": width,
        "height": height,
        "size_bytes": size_bytes,
        "extension": ext,
        "exif_datetime": meta.exif_datetime,
        "camera_model": meta.camera_model,
        "gps_lat": meta.gps_lat,
        "is_screenshot": 1 if final_cat == FileCategory.SCREENSHOT else 0,
        "category": final_cat.value,
        "rel_path": os.path.join(parent_rel, filename) if parent_rel else filename,
    }
    k_score = compute_keeper_score(
        width=width,
        height=height,
        size_bytes=size_bytes,
        extension=ext,
        exif_datetime=meta.exif_datetime,
        gps_lat=meta.gps_lat,
        fs_mtime_utc=meta.resolved_datetime,
        rel_path=str(keeper_rec["rel_path"]),
        filename=filename,
        category=final_cat.value,
        is_screenshot=(final_cat == FileCategory.SCREENSHOT),
        camera_model=meta.camera_model,
        quality_metrics=q_metrics,
    )
    k_reason = explain_keeper_choice(keeper_rec, quality=q_metrics)

    return AssetDecisionTrace(
        file_path=full_path,
        filename=filename,
        extension=ext,
        size_bytes=size_bytes,
        width=width,
        height=height,
        file_health=health_code,
        initial_category=init_cat.value,
        final_category=final_cat.value,
        has_camera_exif=has_cam,
        camera_model=meta.camera_model,
        exif_datetime=meta.exif_datetime,
        resolved_datetime=meta.resolved_datetime,
        timestamp_source=meta.timestamp_source,
        blake3_hex=b3_hex,
        pixel_blake3_hex=px_hex,
        phash_hex=ph_hex,
        dhash_hex=dh_hex,
        screenshot_check=(ss_hit, ss_reason),
        screenshot_ui_score=ss_ui_score,
        handwriting_check=(hw_hit, hw_reason),
        handwriting_ink_score=hw_ink_score,
        photo_quality=_quality_to_dict(q_metrics),
        utility_scores=dict(util_eval.confidence_scores),
        corroborating_signals={k: list(v) for k, v in util_eval.corroborating_signals.items()},
        ocr_backend=ocr_backend,
        ocr_verdicts=ocr_verdicts,
        assigned_tags=sorted(util_eval.assigned_tags),
        is_borderline=util_eval.is_borderline,
        manual_override=False,
        keeper_score=k_score,
        keeper_reason=k_reason,
    )


def inspect_pair(
    path_a: str | Path,
    path_b: str | Path,
    *,
    threshold: float = 97.0,
    same_day_bias: bool = True,
    settings: AppSettings | None = None,
    vision_engine: VisionEmbeddingEngine | None = None,
    dinov3_verifier: DINOv3GeometryVerifier | None = None,
) -> PairComparisonTrace:
    """Compare two files directly and expose every tier, similarity score, guardrail, and keeper choice."""
    cfg = settings or AppSettings()
    pa, pb = str(Path(path_a)), str(Path(path_b))
    ext_a, ext_b = Path(pa).suffix.lower(), Path(pb).suffix.lower()

    st_a = os.stat(to_long_path(pa))
    st_b = os.stat(to_long_path(pb))
    meta_a = _extract_single_file_meta(pa, ext_a, filename=Path(pa).name, parent_rel_dir=Path(pa).parent.name)
    meta_b = _extract_single_file_meta(pb, ext_b, filename=Path(pb).name, parent_rel_dir=Path(pb).parent.name)

    b3_a = compute_full_blake3(pa) if st_a.st_size > 0 else None
    b3_b = compute_full_blake3(pb) if st_b.st_size > 0 else None
    exact_byte = bool(b3_a is not None and b3_b is not None and b3_a == b3_b)

    px_a = compute_pixel_blake3(pa) if st_a.st_size > 0 else None
    px_b = compute_pixel_blake3(pb) if st_b.st_size > 0 else None
    exact_pixel = bool(px_a is not None and px_b is not None and px_a == px_b)

    fp_a = compute_image_fingerprint(pa)
    fp_b = compute_image_fingerprint(pb)
    dims_a = (fp_a.width if fp_a else meta_a.width, fp_a.height if fp_a else meta_a.height)
    dims_b = (fp_b.width if fp_b else meta_b.width, fp_b.height if fp_b else meta_b.height)

    ph_sim: float | None = None
    dh_sim: float | None = None
    sb: float | None = None
    if fp_a is not None and fp_b is not None:
        from mitodam.workers.hash_pool import hamming_distance_64

        u_pa, u_da = signed64_to_uint64(fp_a.phash_s64), signed64_to_uint64(fp_a.dhash_s64)
        u_pb, u_db = signed64_to_uint64(fp_b.phash_s64), signed64_to_uint64(fp_b.dhash_s64)
        ph_sim = round(max(0.0, 100.0 * (1.0 - hamming_distance_64(u_pa, u_pb) / 64.0)), 2)
        dh_sim = round(max(0.0, 100.0 * (1.0 - hamming_distance_64(u_da, u_db) / 64.0)), 2)
        sb = compute_visual_similarity(u_pa, u_da, u_pb, u_db)

    vision = vision_engine or VisionEmbeddingEngine(resource_mode=cfg.resource_mode)
    embs = dict(vision.embed_files_batch([(1, pa, False), (2, pb, False)]))
    sc: float | None = None
    if 1 in embs and 2 in embs:
        va = blob_to_embedding(embs[1])
        vb = blob_to_embedding(embs[2])
        if va.size == vb.size:
            sc = round(max(0.0, float((va * vb).sum()) * 100.0), 2)

    spatial = compute_spatial_pose_similarity(pa, pb, max_shift=3)

    rec_a: dict[str, object] = {
        "width": dims_a[0],
        "height": dims_a[1],
        "size_bytes": int(st_a.st_size),
        "extension": ext_a,
        "exif_datetime": meta_a.exif_datetime,
        "resolved_datetime": meta_a.resolved_datetime,
        "timestamp_source": meta_a.timestamp_source,
        "camera_model": meta_a.camera_model,
        "gps_lat": meta_a.gps_lat,
        "rel_path": Path(pa).name,
        "is_screenshot": 0,
        "category": categorize_extension(ext_a).value,
    }
    rec_b: dict[str, object] = {
        "width": dims_b[0],
        "height": dims_b[1],
        "size_bytes": int(st_b.st_size),
        "extension": ext_b,
        "exif_datetime": meta_b.exif_datetime,
        "resolved_datetime": meta_b.resolved_datetime,
        "timestamp_source": meta_b.timestamp_source,
        "camera_model": meta_b.camera_model,
        "gps_lat": meta_b.gps_lat,
        "rel_path": Path(pb).name,
        "is_screenshot": 0,
        "category": categorize_extension(ext_b).value,
    }

    aspect_ok = DeduplicationEngine._aspect_compatible(rec_a, rec_b)
    dt_gap = DeduplicationEngine._pair_delta_t_seconds(rec_a, rec_b)
    sig_cos = (sc / 100.0) if sc is not None else None
    dinov3_gate = should_run_dinov3_gate(sig_cos, dt_gap)
    verifier = dinov3_verifier or DINOv3GeometryVerifier(enabled=cfg.enable_dinov3_verifier, resource_mode=cfg.resource_mode)
    d3_backend = "disabled"
    d3_sim: float | None = None
    d3_merge: bool | None = None
    if dinov3_gate and verifier.is_neural_active:
        verdict = verifier.verify_candidate_pair(
            pa,
            pb,
            siglip_cosine=sig_cos,
            delta_t_seconds=dt_gap,
            dims_a=dims_a,
            dims_b=dims_b,
            merge_threshold=DINOV3_MERGE_COSINE_THRESHOLD,
        )
        d3_backend = verdict.backend_used
        d3_sim = round(verdict.similarity * 100.0, 2) if verdict.similarity is not None else None
        d3_merge = verdict.should_merge

    fused = DeduplicationEngine._score_visual_pair(
        rec_a,
        rec_b,
        sb=sb,
        sc=sc,
        spatial_sim=spatial,
        threshold=threshold,
        same_day_bias=same_day_bias,
    )

    if exact_byte:
        tier, merge, reason = "EXACT_BYTE", True, "100% Exact Byte Match (identical BLAKE3 digest)"
    elif exact_pixel:
        tier, merge, reason = "EXACT_PIXEL", True, "100% Exact Pixel Match (identical EXIF-oriented RGBA pixel buffer)"
    elif d3_merge is False:
        tier, merge, reason = "NO_MATCH", False, f"Rejected by DINOv3 geometry verifier ({d3_sim}%)"
    elif fused >= threshold:
        tier, merge, reason = "VISUAL", True, f"Merged as visual duplicate ({fused}% >= {threshold}%)"
    else:
        reasons: list[str] = []
        if not aspect_ok:
            reasons.append("aspect_ratio_mismatch")
        if spatial is not None and spatial < threshold - 2.0:
            reasons.append(f"spatial_pose_divergence({spatial}%)")
        if same_day_bias and DeduplicationEngine._different_authentic_days(rec_a, rec_b):
            reasons.append("different_capture_days")
        if not reasons:
            reasons.append(f"below_threshold({fused}%<{threshold}%)")
        tier, merge, reason = "NO_MATCH", False, "Rejected: " + ", ".join(reasons)

    # Keeper ranking inspection
    qa = analyze_photo_quality(pa, check_faces=True)
    qb = analyze_photo_quality(pb, check_faces=True)
    ks_a = compute_keeper_score(
        width=dims_a[0], height=dims_a[1], size_bytes=int(st_a.st_size), extension=ext_a,
        exif_datetime=meta_a.exif_datetime, gps_lat=meta_a.gps_lat, fs_mtime_utc=meta_a.resolved_datetime,
        rel_path=Path(pa).name, filename=Path(pa).name, category=str(rec_a["category"]),
        camera_model=meta_a.camera_model, quality_metrics=qa,
    )
    ks_b = compute_keeper_score(
        width=dims_b[0], height=dims_b[1], size_bytes=int(st_b.st_size), extension=ext_b,
        exif_datetime=meta_b.exif_datetime, gps_lat=meta_b.gps_lat, fs_mtime_utc=meta_b.resolved_datetime,
        rel_path=Path(pb).name, filename=Path(pb).name, category=str(rec_b["category"]),
        camera_model=meta_b.camera_model, quality_metrics=qb,
    )
    kr_a = explain_keeper_choice(rec_a, quality=qa)
    kr_b = explain_keeper_choice(rec_b, quality=qb)
    recommended = Path(pa).name if ks_a >= ks_b else Path(pb).name

    return PairComparisonTrace(
        path_a=pa,
        path_b=pb,
        dims_a=dims_a,
        dims_b=dims_b,
        threshold=threshold,
        same_day_bias=same_day_bias,
        exact_byte_match=exact_byte,
        exact_pixel_match=exact_pixel,
        aspect_ratio_compatible=check_strict_aspect_ratio_match(dims_a, dims_b) if threshold >= 94.0 else aspect_ok,
        phash_similarity=ph_sim,
        dhash_similarity=dh_sim,
        stage_b_similarity=sb,
        stage_c_cosine_similarity=sc,
        spatial_pose_similarity=spatial,
        dinov3_gated_in=dinov3_gate,
        dinov3_backend=d3_backend,
        dinov3_similarity=d3_sim,
        dinov3_should_merge=d3_merge,
        fused_similarity=fused,
        would_merge=merge,
        match_tier=tier,
        decision_reason=reason,
        recommended_keeper=recommended,
        keeper_score_a=ks_a,
        keeper_score_b=ks_b,
        keeper_reason_a=kr_a,
        keeper_reason_b=kr_b,
    )


def inspect_run_database(db: DatabaseManager, run_id: int) -> dict[str, Any]:
    """Export verifiable per-file and per-group decision telemetry directly from SQLite for a completed run."""
    run = ScanRunRepository(db).get_run(run_id)
    if run is None:
        raise ValueError(f"Scan run_id={run_id} not found.")

    with db.read_cursor() as cur:
        groups = [
            dict(r)
            for r in cur.execute(
                """
                SELECT group_id, match_type, similarity_score, match_reason,
                       keeper_file_id, file_count, reclaimable_bytes
                FROM duplicate_groups
                WHERE run_id = ?
                ORDER BY group_id ASC
                """,
                (run_id,),
            ).fetchall()
        ]
        files = []
        for r in cur.execute(
            """
            SELECT file_id, rel_path, filename, extension, size_bytes, width, height,
                   category, is_screenshot, screenshot_reason, timestamp_source,
                   resolved_datetime, smart_tags, utility_scores_json,
                   dup_group_id, is_keeper, keeper_score, quality_summary
            FROM files
            WHERE run_id = ?
            ORDER BY file_id ASC
            """,
            (run_id,),
        ).fetchall():
            rec = dict(r)
            rec["smart_tags"] = json.loads(str(rec["smart_tags"])) if rec.get("smart_tags") else []
            rec["utility_scores"] = (
                json.loads(str(rec["utility_scores_json"])) if rec.get("utility_scores_json") else {}
            )
            rec.pop("utility_scores_json", None)
            files.append(rec)

    return {
        "run_id": run.run_id,
        "root_path": run.root_path,
        "status": run.status,
        "file_count": len(files),
        "duplicate_group_count": len(groups),
        "groups": groups,
        "files": files,
    }
