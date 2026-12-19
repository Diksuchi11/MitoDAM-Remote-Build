"""Module 2: Scope-Aware High-Precision Deduplication Engine (100% Exact Byte/Pixel + 70%-100% Visual).

  Stage A1 — Exact Byte Funnel (blake3): Size -> 3x64KB partial -> full Blake3 (100% Exact Byte Match)
  Stage A2 — Exact Pixel Funnel (pixel_blake3): EXIF-oriented RGB pixel Blake3 (100% Exact Pixel Match)
  Stage B  — Fast Geometric Pre-Filter (pHash + dHash): Microsecond resized/compressed match
  Stage C  — Neural Vision Identity Embeddings (NPU / DirectML / CPU / Hybrid 512-D):
             Detects cropped, rotated, burst-sequence, and color-edited matches across 70%-100%.
  Learned Decisions — Persists KEEP_BOTH & PREFER_KEEPER decisions in SQLite `dedup_decisions`.
  Optional Cloud Vision — Opt-in Gemini multimodal verification for borderline clusters.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterator, Sequence

import numpy as np

from mitodam.config import QUARANTINE_DIR_NAME, AppSettings, FileCategory
from mitodam.core.photo_quality import PhotoQualityMetrics, analyze_photo_quality
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository, VolumeRepository, utc_now_iso
from mitodam.platform.win32_paths import join_rel_path, redact_secrets, sanitize_rel_path, to_long_path
from mitodam.workers.hash_pool import (
    AdaptiveHashPool,
    compute_full_blake3,
    compute_image_fingerprint,
    compute_partial_blake3,
    compute_video_fingerprint,
    decode_image_once,
    hamming_distance_64,
    signed64_to_uint64,
    unpack_video_keyframes,
)
from mitodam.workers.vision_embedder import (
    AcceleratorInfo,
    VisionEmbeddingEngine,
    blob_to_embedding,
    compute_spatial_pose_similarity,
    find_cosine_similar_pairs,
)

try:
    from PIL import Image, ImageOps
    HAS_PILLOW = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PILLOW = False

_FORMAT_QUALITY_SCORE: dict[str, float] = {
    ".dng": 50.0, ".cr3": 50.0, ".cr2": 49.0, ".nef": 49.0, ".arw": 49.0,
    ".raf": 49.0, ".orf": 49.0, ".rw2": 49.0,
    ".tiff": 42.0, ".tif": 42.0, ".png": 40.0, ".psd": 40.0, ".jxl": 38.0,
    ".heic": 34.0, ".heif": 34.0, ".avif": 34.0, ".webp": 30.0,
    ".jpg": 25.0, ".jpeg": 25.0, ".bmp": 22.0, ".gif": 18.0,
    ".mov": 38.0, ".mkv": 36.0, ".mp4": 35.0, ".m4v": 34.0, ".mts": 32.0,
    ".avi": 26.0, ".wmv": 22.0, ".3gp": 15.0,
    ".flac": 45.0, ".wav": 44.0, ".alac": 44.0, ".aiff": 43.0,
    ".m4a": 28.0, ".aac": 27.0, ".mp3": 25.0,
}

_COPY_NAME_PENALTY_RE = re.compile(
    r"(\(\d+\)|[\s_-]copy\b|^copy of\b|whatsapp|thumb|preview|edited|compressed|crop|rot)",
    re.IGNORECASE,
)

_IMAGE_CATEGORIES = (FileCategory.PHOTO.value, FileCategory.SCREENSHOT.value, FileCategory.HANDWRITING.value)
_VISUAL_CATEGORIES = (
    FileCategory.PHOTO.value,
    FileCategory.SCREENSHOT.value,
    FileCategory.HANDWRITING.value,
    FileCategory.VIDEO.value,
)

# 5-Stage Duplicate Identification Visual Progression (0% -> 100%, pure technical descriptions)
DEDUPE_PROGRESS_STAGES: tuple[tuple[int, str, int, int], ...] = (
    (0, "Checking file sizes & exact byte signatures…", 0, 20),
    (1, "Verifying exact pixel buffers & perceptual hashes…", 20, 45),
    (2, "Analyzing 512-D visual similarity & pose separation…", 45, 75),
    (3, "Ranking suggested originals & refining duplicate clusters…", 75, 98),
    (4, "Duplicate identification finished — ready for review", 100, 100),
)


@dataclass(slots=True)
class DedupProgress:
    run_id: int
    stage: str  # EXACT_PARTIAL, EXACT_FULL, EXACT_PIXEL, VISUAL_PHASH, VISUAL_EMBED, VISUAL_CLUSTER, DONE
    processed: int
    total: int
    exact_groups: int
    visual_groups: int
    reclaimable_bytes: int
    percent: int = 0
    stage_index: int = 0
    stage_title: str = "Checking file sizes & exact byte signatures…"


@dataclass(slots=True)
class DedupSummary:
    run_id: int
    similarity_threshold: float
    exact_group_count: int
    exact_duplicate_files: int
    exact_reclaimable_bytes: int
    visual_group_count: int
    visual_duplicate_files: int
    visual_reclaimable_bytes: int
    total_reclaimable_bytes: int
    elapsed_seconds: float
    exact_byte_group_count: int = 0
    exact_pixel_group_count: int = 0
    accelerator_label: str = ""
    scope_categories: tuple[str, ...] = ()
    # F5 instrumentation (week1-plan): per-stage seconds, counts and
    # cache-skips (files already hashed in SQLite, skipped via IS NULL
    # guards). Measurement only — no threshold or accuracy change.
    stage_timings: dict[str, float] = field(default_factory=dict)
    stage_counts: dict[str, int] = field(default_factory=dict)
    stage_cache_skips: dict[str, int] = field(default_factory=dict)
    # Phase B pause/resume: True when the run stopped at a checkpoint
    # because pause_event (resp. cancel_event) was set. A paused run
    # resumes by calling run_full_deduplication again — every stage's
    # per-file work is cached in SQLite behind IS NULL guards, and
    # group persistence is one transaction per stage, so the resumed
    # result is identical to an uninterrupted run.
    paused: bool = False
    cancelled: bool = False


DedupProgressCallback = Callable[[DedupProgress], None]


def compute_visual_similarity(phash_a: int, dhash_a: int, phash_b: int, dhash_b: int) -> float:
    """Weighted Stage B perceptual similarity in [0.0, 100.0] combining pHash (60%) + dHash (40%)."""
    hd_p = hamming_distance_64(phash_a, phash_b)
    hd_d = hamming_distance_64(dhash_a, dhash_b)
    weighted_dist = (0.6 * hd_p) + (0.4 * hd_d)
    return round(max(0.0, 100.0 * (1.0 - (weighted_dist / 64.0))), 2)


# Bit-transpose table for the second LSH partitioning (Phase B, 2026-12-15).
# The Stage B multi-index buckets 8 bands of 8 bits; a pair whose hash
# differences touch every byte (e.g. hamming 8 spread 1-per-byte, similarity
# 87.5) shares no band and was never generated as a candidate — so it was
# never Stage C embedded either. Bucketing the 8x8 bit-transposed hash as a
# second, independent partitioning concentrates same-position differences
# into one band and recovers those pairs at 2x bucket cost, same complexity.
_TRANSPOSE_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        sum(1 << (8 * j + i) for j in range(8) if (byte >> j) & 1)
        for byte in range(256)
    )
    for i in range(8)
)


def _transpose64(value: int) -> int:
    """Transpose the 8x8 bit matrix of a 64-bit hash (band repartitioning)."""
    v = value & 0xFFFFFFFFFFFFFFFF
    return (
        _TRANSPOSE_TABLE[0][v & 0xFF]
        | _TRANSPOSE_TABLE[1][(v >> 8) & 0xFF]
        | _TRANSPOSE_TABLE[2][(v >> 16) & 0xFF]
        | _TRANSPOSE_TABLE[3][(v >> 24) & 0xFF]
        | _TRANSPOSE_TABLE[4][(v >> 32) & 0xFF]
        | _TRANSPOSE_TABLE[5][(v >> 40) & 0xFF]
        | _TRANSPOSE_TABLE[6][(v >> 48) & 0xFF]
        | _TRANSPOSE_TABLE[7][(v >> 56) & 0xFF]
    )


def compute_video_similarity(blob_a: bytes, blob_b: bytes) -> float:
    """Compare two multi-keyframe video signatures by averaging anchor similarities."""
    kf_a = unpack_video_keyframes(blob_a)
    kf_b = unpack_video_keyframes(blob_b)
    if not kf_a or not kf_b:
        return 0.0
    n = min(len(kf_a), len(kf_b))
    scores = [
        compute_visual_similarity(kf_a[i][0], kf_a[i][1], kf_b[i][0], kf_b[i][1])
        for i in range(n)
    ]
    return round(sum(scores) / len(scores), 2)


def compute_keeper_score(
    *,
    width: int | None,
    height: int | None,
    size_bytes: int,
    extension: str,
    exif_datetime: str | None,
    gps_lat: float | None,
    fs_mtime_utc: str | None,
    rel_path: str,
    filename: str,
    category: str = "",
    is_screenshot: bool = False,
    camera_model: str | None = None,
    duration_ms: int | None = None,
    video_bitrate_kbps: int | None = None,
    learned_ext_boost: dict[str, float] | None = None,
    learned_folder_boost: dict[str, float] | None = None,
    quality_metrics: PhotoQualityMetrics | None = None,
) -> float:
    """Deterministic Best Photo master-file rubric (higher = better master).

    Documented priority order (Phase B, 2026-12-15). The score is a weighted
    sum, so the order below is the order of maximum influence; exact ties are
    broken by lowest file_id at selection time (see auto_select_best_originals
    and the cluster/exact persist paths), never by dict or query order:

    1. Visual quality — sharpness/focus (up to +70, blur penalty to -45),
       exposure balance (up to +18), face/eye-open quality (up to +38,
       blink penalty to -32). A blurry upscale must never beat the sharp
       original it was made from.
    2. Resolution — log-scaled, 55 * log2(1 + pixels/250k): ~204 at 3MP,
       ~309 at 12MP, ~418 at 48MP. Diminishing returns by design; the old
       linear pixels/10000 term (1200 at 12MP, 4800 at 48MP) drowned every
       other signal, so a blurry 48MP no-EXIF upscale beat a sharp 12MP
       original by ~3500 points.
    3. Format quality — RAW/lossless > HEIC/WebP > JPEG (15..50).
    4. EXIF completeness — capture datetime +15, camera model +6, GPS +5.
    5. Video bitrate/duration, file size (capped), age, learned keeper
       preferences, minus copy-name/screenshot/thumbnail/path penalties.
    """
    w = int(width or 0)
    h = int(height or 0)
    pixels = w * h
    res_score = 55.0 * math.log2(1.0 + pixels / 250_000.0) if pixels > 0 else 0.0
    fmt_score = _FORMAT_QUALITY_SCORE.get(extension.lower(), 10.0)
    meta_score = (
        (15.0 if exif_datetime else 0.0)
        + (6.0 if camera_model else 0.0)
        + (5.0 if gps_lat is not None else 0.0)
    )
    size_score = min(30.0, (size_bytes / (1024.0 * 1024.0)) * 0.5)

    # Video bitrate & duration scoring (protects high-bitrate full-duration camera videos over WhatsApp/trimmed copies)
    dur_ms = int(duration_ms or 0)
    br_kbps = int(video_bitrate_kbps or 0)
    if br_kbps <= 0 and dur_ms > 0 and size_bytes > 0 and category == FileCategory.VIDEO.value:
        br_kbps = int((size_bytes * 8) / max(1, dur_ms))
    video_quality_score = (
        min(28.0, br_kbps / 1200.0) + min(18.0, (dur_ms / 1000.0) * 0.12)
        if (dur_ms > 0 or br_kbps > 0)
        else 0.0
    )

    # Best Photo visual quality scoring (focus sharpness + exposure balance + face/eye-open quality)
    visual_quality_bonus = 0.0
    if quality_metrics is not None:
        sharp = max(0.0, min(100.0, float(quality_metrics.sharpness_score)))
        exp = max(0.0, min(100.0, float(quality_metrics.exposure_score)))
        visual_quality_bonus += (sharp / 100.0) * 70.0
        if sharp < 28.0:
            visual_quality_bonus -= 45.0 * (1.0 - (sharp / 28.0))
        visual_quality_bonus += (exp / 100.0) * 18.0
        if exp < 35.0:
            visual_quality_bonus -= 10.0 * (1.0 - (exp / 35.0))

        if quality_metrics.face_count > 0 and quality_metrics.eye_open_ratio is not None:
            visual_quality_bonus += quality_metrics.eye_open_ratio * 26.0
            if quality_metrics.eyes_closed_count > 0:
                blink_frac = quality_metrics.eyes_closed_count / float(quality_metrics.face_count)
                visual_quality_bonus -= 32.0 * blink_frac
            if quality_metrics.face_sharpness_score is not None:
                visual_quality_bonus += (max(0.0, min(100.0, quality_metrics.face_sharpness_score)) / 100.0) * 12.0

    age_score = 0.0
    ref_dt = exif_datetime or fs_mtime_utc or ""
    if len(ref_dt) >= 10 and ref_dt[:4].isdigit():
        year = int(ref_dt[:4])
        age_score = max(0.0, min(10.0, (2035 - year) * 0.25))

    depth = rel_path.count("\\") + rel_path.count("/")
    path_penalty = (depth * 0.5) + (12.0 if _COPY_NAME_PENALTY_RE.search(rel_path) else 0.0)
    if _COPY_NAME_PENALTY_RE.search(filename):
        path_penalty += 8.0
    if is_screenshot or category == FileCategory.SCREENSHOT.value:
        path_penalty += 18.0
    if 0 < max(w, h) <= 320:
        path_penalty += 16.0  # Penalize tiny thumbnails vs full-size originals

    # Apply learned user preferences from past manual keeper overrides
    learned_bonus = 0.0
    if learned_ext_boost:
        learned_bonus += learned_ext_boost.get(extension.lower(), 0.0)
    if learned_folder_boost:
        parent_low = os.path.dirname(rel_path).lower()
        for hint, boost in learned_folder_boost.items():
            if hint and hint in parent_low:
                learned_bonus += boost

    return round(
        res_score
        + fmt_score
        + meta_score
        + size_score
        + video_quality_score
        + visual_quality_bonus
        + age_score
        + learned_bonus
        - path_penalty,
        4,
    )


def explain_keeper_choice(rec: dict[str, object], quality: PhotoQualityMetrics | None = None) -> str:
    """Return a concise, transparent explanation of why a file ranks high/low as Master Keeper."""
    parts: list[str] = []
    q_text = quality.summary_text if quality is not None else str(rec.get("quality_summary") or "").strip()
    if q_text:
        parts.append(q_text)
    w = int(rec.get("width") or 0)
    h = int(rec.get("height") or 0)
    if w > 0 and h > 0:
        mp = (w * h) / 1_000_000.0
        parts.append(f"{w}×{h}" + (f" ({mp:.1f}MP)" if mp >= 1.0 else ""))
    ext = str(rec.get("extension") or "").lower()
    if ext in {".dng", ".cr3", ".cr2", ".nef", ".arw", ".raf", ".orf", ".rw2"}:
        parts.append(f"RAW {ext.upper().lstrip('.')}")
    elif ext in {".png", ".tif", ".tiff", ".psd", ".flac", ".wav"}:
        parts.append(f"Lossless {ext.upper().lstrip('.')}")
    elif ext:
        parts.append(ext.upper().lstrip("."))
    br = int(rec.get("video_bitrate_kbps") or 0)
    dur_ms = int(rec.get("duration_ms") or 0)
    if br > 0:
        mbps = br / 1000.0
        parts.append(f"{mbps:.1f} Mbps" if mbps >= 1.0 else f"{br} kbps")
    if dur_ms >= 1000:
        parts.append(f"{dur_ms / 1000.0:.1f}s")
    if rec.get("exif_datetime"):
        parts.append("EXIF")
    if rec.get("camera_model"):
        parts.append(str(rec["camera_model"])[:20])
    if rec.get("gps_lat") is not None:
        parts.append("GPS")
    if int(rec.get("is_screenshot") or 0) or str(rec.get("category") or "") == FileCategory.SCREENSHOT.value:
        parts.append("Screenshot")
    elif _COPY_NAME_PENALTY_RE.search(str(rec.get("rel_path") or "")):
        parts.append("Copy/Compressed Path")
    return " · ".join(parts) if parts else "Binary File"


def _parse_iso(ts: object) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _file_fingerprint_key(rec: dict[str, object]) -> str:
    """Stable identity fingerprint for persisting learned dedup decisions across runs."""
    b3 = rec.get("blake3_hash")
    if isinstance(b3, (bytes, bytearray, memoryview)) and len(b3) > 0:
        return "b3:" + bytes(b3).hex()[:24]
    pb3 = rec.get("pixel_blake3")
    if isinstance(pb3, (bytes, bytearray, memoryview)) and len(pb3) > 0:
        return "px:" + bytes(pb3).hex()[:24]
    ph = rec.get("phash")
    if ph is not None:
        return f"ph:{signed64_to_uint64(int(ph)):016x}:{int(rec.get('size_bytes') or 0)}"
    return f"path:{str(rec.get('rel_path') or '').lower()}"


def _canonical_pair_key(fp_a: str, fp_b: str) -> str:
    return f"{fp_a}|{fp_b}" if fp_a <= fp_b else f"{fp_b}|{fp_a}"


def classify_match_reason(
    members: list[dict[str, object]],
    *,
    best_sim: float,
    stage_b_sim: float,
    stage_c_sim: float,
    spatial_sim: float = 0.0,
) -> str:
    """Produce a clear, human-readable Match Reason Badge with exact visual signal breakdown."""
    pct = int(round(best_sim))
    sig_parts: list[str] = []
    if stage_b_sim > 0.0:
        sig_parts.append(f"pHash {int(round(stage_b_sim))}%")
    if stage_c_sim > 0.0:
        sig_parts.append(f"Vision {int(round(stage_c_sim))}%")
    if spatial_sim > 0.0:
        sig_parts.append(f"Pose/Spatial {int(round(spatial_sim))}%")
    sig_str = f" ({' · '.join(sig_parts)})" if sig_parts else ""

    dts = sorted(
        dt
        for m in members
        if (dt := _parse_iso(m.get("exif_datetime") or m.get("resolved_datetime"))) is not None
    )
    if len(dts) >= 2:
        span_sec = abs((dts[-1] - dts[0]).total_seconds())
        if 0.0 < span_sec <= 15.0:
            return f"{pct}% Burst Sequence{sig_str}"

    if stage_c_sim >= 78.0 and (stage_c_sim - stage_b_sim) >= 10.0:
        return f"{pct}% Visual Match · Cropped/Rotated{sig_str}"

    dims = {(m.get("width"), m.get("height")) for m in members if m.get("width") and m.get("height")}
    if stage_b_sim >= 88.0 and len(dims) > 1:
        return f"{pct}% Visual Match · Resized/Re-Encoded{sig_str}"

    if best_sim >= 96.5:
        return f"{pct}% High-Precision Near-Duplicate{sig_str}"

    if best_sim >= 92.0:
        return f"{pct}% Visual Match · Near-Identical{sig_str}"

    return f"{pct}% Visual Match · Similar Scene{sig_str}"


class CombinedStopEvent:
    """Duck-typed threading.Event that is set when ANY source is set.

    Lets pause share every existing cancel checkpoint in the dedupe
    stages (hash pool, fingerprint/embedding loops, clustering)
    without changing stage signatures or gating logic. Stages and
    AdaptiveHashPool only call ``is_set()`` on the event they get.
    """

    def __init__(self, *events: threading.Event | None) -> None:
        self._events = tuple(e for e in events if e is not None)

    def is_set(self) -> bool:
        return any(e.is_set() for e in self._events)


class _UnionFind:
    def __init__(self, items: list[int]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class DeduplicationEngine:
    """Scope-aware Exact Byte + Exact Pixel + 70%-100% Visual Identity deduplication engine."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: AppSettings | None = None,
        vision_engine: VisionEmbeddingEngine | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or AppSettings()
        self._runs = ScanRunRepository(db)
        self._volumes = VolumeRepository(db)
        self._vision = vision_engine or VisionEmbeddingEngine(
            vision_tier=self._settings.resolved_vision_tier_override
        )

    @property
    def accelerator_info(self) -> AcceleratorInfo:
        return self._vision.accelerator_info

    def _recommended_workers(self, run_id: int) -> int:
        run = self._runs.get_run(run_id)
        if run is None:
            return 4
        vol = self._volumes.get_by_id(run.volume_id)
        if vol is None:
            return 4
        cpu = os.cpu_count() or 4
        if vol.media_type == "SSD":
            return max(2, min(cpu, 8))
        if vol.media_type in ("HDD", "REMOVABLE"):
            return 2
        return max(2, min(cpu // 2, 4))

    def _load_learned_decisions(self) -> tuple[set[str], dict[str, float], dict[str, float]]:
        """Load persisted KEEP_BOTH pair keys and keeper preference boosts from SQLite."""
        keep_both_pairs: set[str] = set()
        ext_boost: dict[str, float] = defaultdict(float)
        folder_boost: dict[str, float] = defaultdict(float)
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT pair_key, decision_type, preferred_ext, preferred_folder_hint FROM dedup_decisions"
            ).fetchall()
        for r in rows:
            dtype = str(r["decision_type"])
            if dtype == "KEEP_BOTH":
                keep_both_pairs.add(str(r["pair_key"]))
            elif dtype == "PREFER_KEEPER":
                if r["preferred_ext"]:
                    ext_boost[str(r["preferred_ext"]).lower()] = min(25.0, ext_boost[str(r["preferred_ext"]).lower()] + 6.0)
                if r["preferred_folder_hint"]:
                    folder_boost[str(r["preferred_folder_hint"]).lower()] = min(
                        25.0, folder_boost[str(r["preferred_folder_hint"]).lower()] + 8.0
                    )
        return keep_both_pairs, dict(ext_boost), dict(folder_boost)

    @staticmethod
    def _cat_clause(categories: Sequence[str] | None, alias: str = "") -> tuple[str, tuple[str, ...]]:
        if not categories:
            return "", ()
        prefix = f"{alias}." if alias else ""
        placeholders = ",".join("?" for _ in categories)
        return f" AND {prefix}category IN ({placeholders})", tuple(categories)

    def _paged_candidate_items(
        self,
        *,
        count_sql: str,
        page_sql: str,
        params: tuple[object, ...],
        item_fn: Callable[[object], object],
        keep_fn: Callable[[object], bool] | None = None,
        page_size: int = 4000,
    ) -> tuple[int, Iterator[object]]:
        """(total, item iterator) streaming candidate rows in keyset pages.

        Phase B memory ceiling: stages used to fetchall() every
        candidate row plus a parallel items list (~260-630 B/row ->
        hundreds of MB at 500K-2M files). ``page_sql`` must select
        file_id, end with ``AND <alias>.file_id > ? ORDER BY
        <alias>.file_id ASC LIMIT ?``, and take ``params`` followed by
        (last_file_id, page_size). The pool consumes the iterator
        chunk by chunk; hash flushes only touch already-fetched
        file_ids, so the IS NULL predicates cannot skip/repeat rows.
        """
        with self._db.read_cursor() as cur:
            total = int(cur.execute(count_sql, params).fetchone()[0])

        def _gen() -> Iterator[object]:
            last_file_id = 0
            while True:
                with self._db.read_cursor() as cur:
                    rows = cur.execute(
                        page_sql, (*params, last_file_id, page_size)
                    ).fetchall()
                if not rows:
                    return
                last_file_id = int(rows[-1]["file_id"])
                for r in rows:
                    if keep_fn is None or keep_fn(r):
                        yield item_fn(r)

        return total, _gen()

    def _persist_grouped_stream(
        self,
        *,
        run_id: int,
        page_sql: str,
        params: tuple[object, ...],
        key_column: str,
        match_reason: str,
        ext_boost: dict[str, float],
        folder_boost: dict[str, float],
        page_size: int = 4000,
        chunk_groups: int = 500,
    ) -> tuple[int, int, int]:
        """Persist exact groups streaming rows ordered by (key, file_id).

        ``page_sql`` selects the member columns plus ``key_column``
        (e.g. ``blake3_hash``) and must end with the keyset predicate
        ``AND (f.<key> > ? OR (f.<key> = ? AND f.file_id > ?))
        ORDER BY f.<key>, f.file_id LIMIT ?`` taking ``params`` then
        (last_key, last_key, last_file_id, page_size); the first page
        passes last_key=b"" (every real hash sorts after it).
        Groups are persisted in bounded chunks instead of holding
        every duplicate member dict in RAM; a kill between chunks
        leaves earlier chunks persisted, and the next dedupe run
        deletes and recomputes all groups, so resume is identical.
        """
        totals = [0, 0, 0]
        pending: list[list[dict[str, object]]] = []
        cur_key: bytes | None = None
        cur_members: list[dict[str, object]] = []

        def _flush_pending() -> None:
            if not pending:
                return
            g, d, b = self._persist_exact_groups(
                run_id=run_id,
                grouped_members=pending,
                match_reason=match_reason,
                ext_boost=ext_boost,
                folder_boost=folder_boost,
            )
            totals[0] += g
            totals[1] += d
            totals[2] += b
            pending.clear()

        last_key: bytes = b""
        last_file_id = 0
        while True:
            with self._db.read_cursor() as cur:
                rows = cur.execute(
                    page_sql, (*params, last_key, last_key, last_file_id, page_size)
                ).fetchall()
            if not rows:
                break
            last_key = bytes(rows[-1][key_column])
            last_file_id = int(rows[-1]["file_id"])
            for r in rows:
                key = bytes(r[key_column])
                if cur_key is not None and key != cur_key:
                    if len(cur_members) >= 2:
                        pending.append(cur_members)
                        if len(pending) >= chunk_groups:
                            _flush_pending()
                    cur_members = []
                cur_key = key
                cur_members.append(dict(r))
        if len(cur_members) >= 2:
            pending.append(cur_members)
        _flush_pending()
        return totals[0], totals[1], totals[2]

    def run_full_deduplication(
        self,
        run_id: int,
        *,
        similarity_threshold: float | None = None,
        categories: Sequence[str] | None = None,
        enable_visual: bool | None = None,
        enable_pixel_exact: bool | None = None,
        same_day_bias: bool | None = None,
        cancel_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        progress_callback: DedupProgressCallback | None = None,
    ) -> DedupSummary:
        """Execute explicit tiered pipeline: Tier 1 Exact Byte -> Tier 2 Exact Pixel -> Tier 3 Visual.

        Pause/resume (Phase B): setting ``pause_event`` stops the run
        at the next stage checkpoint (the same points cancel uses),
        leaves the run in status ``DEDUPING_PAUSED`` with
        ``summary.paused=True``, and keeps every hash/fingerprint/
        embedding computed so far cached in SQLite. Calling this
        method again resumes from those caches and produces groups
        identical to an uninterrupted run. Cancel keeps its existing
        semantics (status back to ``SCANNED``) and wins if both fire.
        """
        t0 = time.perf_counter()
        threshold = (
            float(similarity_threshold)
            if similarity_threshold is not None
            else self._settings.resolved_dedupe_threshold_pct
        )
        threshold = max(70.0, min(100.0, threshold))
        do_pixel = (
            bool(enable_pixel_exact)
            if enable_pixel_exact is not None
            else bool(self._settings.dedupe_exact_pixel)
        )
        do_visual = (
            bool(enable_visual)
            if enable_visual is not None
            else (self._settings.dedupe_tier_preset != "EXACT_ONLY")
        )
        use_same_day_bias = (
            bool(same_day_bias)
            if same_day_bias is not None
            else bool(self._settings.dedupe_same_day_bias)
        )
        scope = tuple(categories) if categories else ()
        # Pause shares cancel's checkpoints via a combined stop event;
        # the two are distinguished again only for status/summary.
        stop_event = (
            CombinedStopEvent(cancel_event, pause_event)
            if pause_event is not None
            else cancel_event
        )

        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")
        root_path = run.root_path
        workers = self._recommended_workers(run_id)
        pool = AdaptiveHashPool(max_workers=workers)

        self._runs.update_status(run_id, "DEDUPING")

        # --- F5 instrumentation (week1-plan): per-stage timing / counts /
        # cache-skips. Measurement only; no threshold or accuracy change.
        stage_timings: dict[str, float] = {}
        stage_counts: dict[str, int] = {}
        stage_cache_skips: dict[str, int] = {}

        def _cached_count(column: str) -> int:
            # `column` is always one of the literal column names below.
            with self._db.read_cursor() as cur:
                row = cur.execute(
                    f"SELECT COUNT(*) FROM files WHERE run_id = ? AND {column} IS NOT NULL",
                    (run_id,),
                ).fetchone()
            return int(row[0]) if row else 0

        def _make_summary() -> DedupSummary:
            return DedupSummary(
                run_id=run_id,
                similarity_threshold=threshold,
                exact_group_count=exact_groups,
                exact_duplicate_files=exact_dups,
                exact_reclaimable_bytes=exact_bytes,
                visual_group_count=visual_groups,
                visual_duplicate_files=visual_dups,
                visual_reclaimable_bytes=visual_bytes,
                total_reclaimable_bytes=exact_bytes + visual_bytes,
                elapsed_seconds=round(time.perf_counter() - t0, 3),
                exact_byte_group_count=exact_byte_groups,
                exact_pixel_group_count=pixel_groups,
                accelerator_label=self._vision.accelerator_info.display_label,
                scope_categories=scope,
                stage_timings=dict(stage_timings),
                stage_counts=dict(stage_counts),
                stage_cache_skips=dict(stage_cache_skips),
                paused=bool(
                    pause_event is not None
                    and pause_event.is_set()
                    and not (cancel_event is not None and cancel_event.is_set())
                ),
                cancelled=bool(cancel_event is not None and cancel_event.is_set()),
            )

        def _emit_stage(
            stage_code: str,
            stage_idx: int,
            title: str,
            pct: int,
            proc: int = 0,
            tot: int = 100,
            ex_g: int = 0,
            vis_g: int = 0,
            recl: int = 0,
        ) -> None:
            if progress_callback:
                progress_callback(
                    DedupProgress(
                        run_id=run_id,
                        stage=stage_code,
                        processed=proc,
                        total=max(1, tot),
                        exact_groups=ex_g,
                        visual_groups=vis_g,
                        reclaimable_bytes=recl,
                        percent=max(0, min(100, int(pct))),
                        stage_index=max(0, min(4, int(stage_idx))),
                        stage_title=title,
                    )
                )

        # Pause/cancel already requested before any work: stop without
        # touching existing groups (Stage A deletes them on entry).
        exact_byte_groups = exact_dups = exact_bytes = exact_groups = 0
        pixel_groups = 0
        visual_groups = visual_dups = visual_bytes = 0
        if stop_event and stop_event.is_set():
            _paused = bool(
                pause_event is not None
                and pause_event.is_set()
                and not (cancel_event is not None and cancel_event.is_set())
            )
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE scan_runs SET status = ? WHERE run_id = ? AND status = 'DEDUPING'",
                    ("DEDUPING_PAUSED" if _paused else "SCANNED", run_id),
                )
            return _make_summary()

        # Stage 1 (0% -> 20%): Size & Exact Byte Discovery (Blake3)
        _emit_stage("EXACT_PARTIAL", 0, "Checking file sizes & exact byte signatures…", 4)
        stage_cache_skips["exact_byte"] = _cached_count("blake3_hash")
        _t_stage_a = time.perf_counter()
        exact_byte_groups, exact_dups, exact_bytes = self._run_stage_a_exact(
            run_id=run_id,
            root_path=root_path,
            pool=pool,
            categories=scope or None,
            cancel_event=stop_event,
            progress_callback=progress_callback,
        )
        stage_timings["exact_byte"] = round(time.perf_counter() - _t_stage_a, 3)
        stage_counts["exact_byte_groups"] = exact_byte_groups
        stage_counts["exact_byte_duplicate_files"] = exact_dups
        stage_counts["exact_byte_reclaimable_bytes"] = exact_bytes
        exact_groups = exact_byte_groups
        _emit_stage(
            "EXACT_FULL",
            0,
            "Exact byte comparison finished",
            20,
            proc=20,
            tot=100,
            ex_g=exact_groups,
            recl=exact_bytes,
        )

        # Stage 2 (20% -> 45%): Exact Pixel & Perceptual Hash Verification
        pixel_groups = 0
        if do_pixel and not (stop_event and stop_event.is_set()):
            _emit_stage(
                "EXACT_PIXEL",
                1,
                "Verifying exact pixel buffers across image formats…",
                26,
                proc=26,
                tot=100,
                ex_g=exact_groups,
                recl=exact_bytes,
            )
            stage_cache_skips["exact_pixel"] = _cached_count("pixel_blake3")
            _t_stage_a2 = time.perf_counter()
            px_g, px_d, px_b, px_skipped, px_fps = self._run_stage_a2_exact_pixel(
                run_id=run_id,
                root_path=root_path,
                pool=pool,
                categories=scope or None,
                cancel_event=stop_event,
                progress_callback=progress_callback,
            )
            stage_timings["exact_pixel"] = round(time.perf_counter() - _t_stage_a2, 3)
            stage_counts["exact_pixel_groups"] = px_g
            stage_counts["exact_pixel_duplicate_files"] = px_d
            stage_counts["exact_pixel_reclaimable_bytes"] = px_b
            stage_counts["exact_pixel_skipped_no_dimension_collision"] = px_skipped
            # F2: fingerprints computed in the same single decode as the
            # pixel hash, so Stage B must not decode those files again.
            stage_counts["exact_pixel_fingerprints_computed"] = px_fps
            pixel_groups = px_g
            exact_groups += px_g
            exact_dups += px_d
            exact_bytes += px_b

        # Stage 3 (45% -> 75%): 512-D Visual Identity & Foreground Pose Verification
        # Stage 4 (75% -> 98%): AI Keeper Selection & Cluster Refinement
        visual_groups = 0
        visual_dups = 0
        visual_bytes = 0
        if do_visual and not (stop_event and stop_event.is_set()):
            _emit_stage(
                "VISUAL_PHASH",
                1,
                "Mapping perceptual hashes & image dimensions…",
                36,
                proc=36,
                tot=100,
                ex_g=exact_groups,
                recl=exact_bytes,
            )
            stage_cache_skips["visual_fingerprint"] = _cached_count("phash")
            _t_stage_b = time.perf_counter()
            self._extract_stage_b_fingerprints(
                run_id=run_id,
                root_path=root_path,
                pool=pool,
                categories=scope or None,
                exact_groups=exact_groups,
                exact_bytes=exact_bytes,
                cancel_event=stop_event,
                progress_callback=progress_callback,
            )
            stage_timings["visual_fingerprint"] = round(time.perf_counter() - _t_stage_b, 3)
            stage_counts["visual_fingerprint_newly_hashed"] = (
                _cached_count("phash") - stage_cache_skips["visual_fingerprint"]
            )
            if not (stop_event and stop_event.is_set()):
                _emit_stage(
                    "VISUAL_EMBED",
                    2,
                    "Computing 512-D visual identity embeddings…",
                    52,
                    proc=52,
                    tot=100,
                    ex_g=exact_groups,
                    recl=exact_bytes,
                )
                stage_cache_skips["visual_embedding"] = _cached_count("vision_embedding")
                _t_stage_c = time.perf_counter()
                # F3: Stage C runs only on Stage B LSH candidates (+ 1%
                # sampled safety net). Candidates are computed from the
                # fingerprints Stage B just flushed.
                candidate_ids = self._lsh_candidate_file_ids(
                    run_id=run_id,
                    threshold=threshold,
                    categories=scope or None,
                )
                emb_total, emb_cand, emb_sample, emb_skipped = self._extract_stage_c_embeddings(
                    run_id=run_id,
                    root_path=root_path,
                    categories=scope or None,
                    exact_groups=exact_groups,
                    exact_bytes=exact_bytes,
                    cancel_event=stop_event,
                    progress_callback=progress_callback,
                    candidate_file_ids=candidate_ids,
                )
                stage_timings["visual_embedding"] = round(time.perf_counter() - _t_stage_c, 3)
                stage_counts["visual_embedding_newly_computed"] = (
                    _cached_count("vision_embedding")
                    - stage_cache_skips["visual_embedding"]
                )
                stage_counts["visual_embedding_embedded"] = emb_total
                stage_counts["visual_embedding_candidates"] = emb_cand
                stage_counts["visual_embedding_safety_sample"] = emb_sample
                stage_counts["visual_embedding_skipped_no_candidate"] = emb_skipped
            if not (stop_event and stop_event.is_set()):
                _emit_stage(
                    "VISUAL_CLUSTER",
                    3,
                    "Verifying foreground pose separation & ranking originals…",
                    80,
                    proc=80,
                    tot=100,
                    ex_g=exact_groups,
                    recl=exact_bytes,
                )
                _t_stage_cluster = time.perf_counter()
                visual_groups, visual_dups, visual_bytes = self.recluster_visual_at_threshold(
                    run_id=run_id,
                    similarity_threshold=threshold,
                    categories=scope or None,
                    same_day_bias=use_same_day_bias,
                    cancel_event=stop_event,
                    progress_callback=progress_callback,
                    exact_groups=exact_groups,
                    exact_bytes=exact_bytes,
                )
                stage_timings["visual_cluster"] = round(
                    time.perf_counter() - _t_stage_cluster, 3
                )
                stage_counts["visual_cluster_groups"] = visual_groups
                stage_counts["visual_cluster_duplicate_files"] = visual_dups
                stage_counts["visual_cluster_reclaimable_bytes"] = visual_bytes
                if not (stop_event and stop_event.is_set()):
                    _emit_stage(
                        "VISUAL_CLUSTER",
                        3,
                        "Finalizing duplicate groups…",
                        96,
                        proc=96,
                        tot=100,
                        ex_g=exact_groups,
                        vis_g=visual_groups,
                        recl=exact_bytes + visual_bytes,
                    )

        total_reclaimable = exact_bytes + visual_bytes
        if stop_event and stop_event.is_set():
            _paused = bool(
                pause_event is not None
                and pause_event.is_set()
                and not (cancel_event is not None and cancel_event.is_set())
            )
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE scan_runs SET status = ? WHERE run_id = ? AND status = 'DEDUPING'",
                    ("DEDUPING_PAUSED" if _paused else "SCANNED", run_id),
                )
            return _make_summary()

        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE scan_runs
                SET similarity_threshold = ?, reclaimable_bytes = ?, status = 'DEDUPED'
                WHERE run_id = ?
                """,
                (threshold, total_reclaimable, run_id),
            )

        # Stage 5 (100%): Steady completion
        _emit_stage(
            "DONE",
            4,
            "Duplicate identification finished — ready for review",
            100,
            proc=100,
            tot=100,
            ex_g=exact_groups,
            vis_g=visual_groups,
            recl=total_reclaimable,
        )

        return _make_summary()

    def _run_stage_a_exact(
        self,
        *,
        run_id: int,
        root_path: str,
        pool: AdaptiveHashPool,
        categories: Sequence[str] | None,
        cancel_event: threading.Event | None,
        progress_callback: DedupProgressCallback | None,
    ) -> tuple[int, int, int]:
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE files SET dup_group_id = NULL, is_keeper = 1, keeper_score = NULL
                WHERE run_id = ?
                """,
                (run_id,),
            )
            conn.execute("DELETE FROM duplicate_groups WHERE run_id = ?", (run_id,))

        cat_sql_f, cat_params = self._cat_clause(categories, alias="f")
        cat_sql_plain, _ = self._cat_clause(categories, alias="")

        _partial_from = f"""
                FROM files f
                JOIN (
                    SELECT size_bytes FROM files
                    WHERE run_id = ? AND size_bytes > 0 AND (is_sidecar = 0 OR paired_master_id IS NULL) {cat_sql_plain}
                    GROUP BY size_bytes HAVING COUNT(*) > 1
                ) dup_sizes ON f.size_bytes = dup_sizes.size_bytes
                WHERE f.run_id = ? AND f.partial_blake3 IS NULL
                  AND (f.is_sidecar = 0 OR f.paired_master_id IS NULL) {cat_sql_f}
                """
        total_partial, items = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_partial_from}",
            page_sql=(
                f"SELECT f.file_id, f.rel_path, f.size_bytes {_partial_from} "
                "AND f.file_id > ? ORDER BY f.file_id ASC LIMIT ?"
            ),
            params=(run_id, *cat_params, run_id, *cat_params),
            item_fn=lambda r: (
                int(r["file_id"]),
                join_rel_path(root_path, str(r["rel_path"])),
                int(r["size_bytes"]),
            ),
        )
        if total_partial > 0:
            updates: list[tuple[bytes, int]] = []
            processed = 0
            last_emit = 0.0

            def _partial_task(rec: tuple[int, str, int]) -> bytes:
                return compute_partial_blake3(rec[1], rec[2])

            for rec, digest, _err in pool.map_chunked(items, _partial_task, chunk_size=64, cancel_event=cancel_event):
                if cancel_event and cancel_event.is_set():
                    break
                processed += 1
                if digest is not None:
                    updates.append((digest, rec[0]))
                if len(updates) >= 250:
                    self._flush_partial_hashes(updates)
                    updates.clear()
                now = time.monotonic()
                if progress_callback and (processed == 1 or processed == total_partial or (now - last_emit) >= 0.12):
                    last_emit = now
                    pct = 4 + int(8 * (processed / max(1, total_partial)))
                    progress_callback(
                        DedupProgress(
                            run_id,
                            "EXACT_PARTIAL",
                            processed,
                            total_partial,
                            0,
                            0,
                            0,
                            percent=pct,
                            stage_index=0,
                            stage_title=f"Sampling partial byte signatures ({processed:,} / {total_partial:,})…",
                        )
                    )
            if updates:
                self._flush_partial_hashes(updates)

        if cancel_event and cancel_event.is_set():
            return 0, 0, 0

        _full_from = f"""
                FROM files f
                JOIN (
                    SELECT size_bytes, partial_blake3 FROM files
                    WHERE run_id = ? AND size_bytes > 0 AND partial_blake3 IS NOT NULL {cat_sql_plain}
                    GROUP BY size_bytes, partial_blake3 HAVING COUNT(*) > 1
                ) dup_p ON f.size_bytes = dup_p.size_bytes AND f.partial_blake3 = dup_p.partial_blake3
                WHERE f.run_id = ? AND f.blake3_hash IS NULL {cat_sql_f}
                """
        total_full, items_full = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_full_from}",
            page_sql=(
                f"SELECT f.file_id, f.rel_path, f.size_bytes {_full_from} "
                "AND f.file_id > ? ORDER BY f.file_id ASC LIMIT ?"
            ),
            params=(run_id, *cat_params, run_id, *cat_params),
            item_fn=lambda r: (
                int(r["file_id"]),
                join_rel_path(root_path, str(r["rel_path"])),
            ),
        )
        if total_full > 0:
            full_updates: list[tuple[bytes, int]] = []
            processed = 0
            last_emit = 0.0

            def _full_task(rec: tuple[int, str]) -> bytes:
                return compute_full_blake3(rec[1])

            for rec, digest, _err in pool.map_chunked(items_full, _full_task, chunk_size=64, cancel_event=cancel_event):
                if cancel_event and cancel_event.is_set():
                    break
                processed += 1
                if digest is not None:
                    full_updates.append((digest, rec[0]))
                if len(full_updates) >= 200:
                    self._flush_full_hashes(full_updates)
                    full_updates.clear()
                now = time.monotonic()
                if progress_callback and (processed == 1 or processed == total_full or (now - last_emit) >= 0.12):
                    last_emit = now
                    pct = 12 + int(8 * (processed / max(1, total_full)))
                    progress_callback(
                        DedupProgress(
                            run_id,
                            "EXACT_FULL",
                            processed,
                            total_full,
                            0,
                            0,
                            0,
                            percent=pct,
                            stage_index=0,
                            stage_title=f"Verifying 100% exact Blake3 hashes ({processed:,} / {total_full:,})…",
                        )
                    )
            if full_updates:
                self._flush_full_hashes(full_updates)

        if cancel_event and cancel_event.is_set():
            return 0, 0, 0

        _keep_both, ext_boost, folder_boost = self._load_learned_decisions()
        return self._persist_grouped_stream(
            run_id=run_id,
            page_sql=f"""
                SELECT f.file_id, f.rel_path, f.filename, f.extension, f.category, f.is_screenshot, f.size_bytes,
                       f.blake3_hash, f.pixel_blake3, f.width, f.height, f.exif_datetime, f.gps_lat, f.fs_mtime_utc,
                       f.camera_model, f.duration_ms, f.video_bitrate_kbps
                FROM files f
                JOIN (
                    SELECT size_bytes, blake3_hash FROM files
                    WHERE run_id = ? AND size_bytes > 0 AND blake3_hash IS NOT NULL
                      AND (is_sidecar = 0 OR paired_master_id IS NULL) {cat_sql_plain}
                    GROUP BY size_bytes, blake3_hash HAVING COUNT(*) > 1
                ) g ON f.size_bytes = g.size_bytes AND f.blake3_hash = g.blake3_hash
                WHERE f.run_id = ? AND (f.is_sidecar = 0 OR f.paired_master_id IS NULL) {cat_sql_f}
                  AND (f.blake3_hash > ? OR (f.blake3_hash = ? AND f.file_id > ?))
                ORDER BY f.blake3_hash, f.file_id
                LIMIT ?
                """,
            params=(run_id, *cat_params, run_id, *cat_params),
            key_column="blake3_hash",
            match_reason="100% Exact Byte Match",
            ext_boost=ext_boost,
            folder_boost=folder_boost,
        )

    def _run_stage_a2_exact_pixel(
        self,
        *,
        run_id: int,
        root_path: str,
        pool: AdaptiveHashPool,
        categories: Sequence[str] | None,
        cancel_event: threading.Event | None,
        progress_callback: DedupProgressCallback | None,
    ) -> tuple[int, int, int, int, int]:
        """Stage A2: 100% Exact Pixel Match on kept images (catches PNG vs TIFF/BMP or EXIF diffs).

        Returns (groups, duplicate_files, reclaimable_bytes,
        skipped_no_dimension_collision, fingerprints_computed).

        F2: each file is decoded ONCE here — :func:`decode_image_once`
        computes the pixel-blake3 AND the pHash/dHash from the same
        decode, and both are flushed to SQLite, so Stage B does not
        decode those files again (its ``phash IS NULL`` filter skips
        them). Stage C's 512-px thumbnail load is unchanged (see
        ``DecodedImage``).
        """
        img_cats = (
            tuple(c for c in categories if c in _IMAGE_CATEGORIES)
            if categories
            else _IMAGE_CATEGORIES
        )
        if not img_cats:
            return 0, 0, 0, 0, 0

        placeholders = ",".join("?" for _ in img_cats)

        # Phase B memory ceiling: two streaming passes over the
        # candidate set (dims first, gated items second) instead of
        # fetchall()-ing every keeper image row. Only a packed-int
        # dims dict is retained between passes.
        _need_px_from = f"""
                FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND pixel_blake3 IS NULL
                  AND category IN ({placeholders})
                """
        _need_px_params = (run_id, *img_cats)
        _total_need_px, _need_px_rows = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_need_px_from}",
            page_sql=(
                f"SELECT file_id, rel_path, width, height {_need_px_from} "
                "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
            ),
            params=_need_px_params,
            item_fn=lambda r: r,
        )
        need_px = _need_px_rows

        # F1 (week1-plan, corrected in this build): a pixel twin must
        # share dimensions — the pixel hash is prefixed "RGB:{w}x{h}:" /
        # "RGBA:{w}x{h}:" (hash_pool.py). QC finding: width/height in the
        # catalog are NULL at A2 time on a first run — they are only
        # populated later by Stage B — so a pure-SQL dimension gate never
        # fires on run 1. The gate therefore takes dimensions from the
        # catalog where known, and otherwise from a cheap Pillow header
        # read (Image.open().size parses the header only, no pixel
        # decode). Files whose dimensions cannot be determined are kept,
        # conservatively. Skipping a file with known, unique dimensions
        # cannot lose a true positive.
        # Packed dims: (width << 32) | height, 0 = unknown. One int
        # per candidate instead of a tuple/None per candidate.
        dims: dict[int, int] = {}
        for r in need_px:
            if cancel_event and cancel_event.is_set():
                # Pause/cancel checkpoint: header reads over a huge
                # library must not delay stopping. Nothing persisted
                # yet in this stage; resume recomputes dims.
                return 0, 0, 0, 0, 0
            fid = int(r["file_id"])
            if r["width"] is not None and r["height"] is not None:
                dims[fid] = (int(r["width"]) << 32) | int(r["height"])
            elif HAS_PILLOW and Image is not None:
                try:
                    with Image.open(
                        to_long_path(join_rel_path(root_path, str(r["rel_path"])))
                    ) as img:
                        dims[fid] = (int(img.size[0]) << 32) | int(img.size[1])
                except Exception:
                    dims[fid] = 0  # unknowable -> keep, conservatively
            else:
                dims[fid] = 0
        dim_counts: dict[int, int] = defaultdict(int)
        for d in dims.values():
            if d:
                dim_counts[d] += 1
        total_px = sum(
            1 for d in dims.values() if not d or dim_counts[d] > 1
        )
        skipped_no_collision = _total_need_px - total_px

        fingerprints_computed = 0
        if total_px > 0:
            _t, items = self._paged_candidate_items(
                count_sql=f"SELECT COUNT(*) {_need_px_from}",
                page_sql=(
                    f"SELECT file_id, rel_path, width, height {_need_px_from} "
                    "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
                ),
                params=_need_px_params,
                item_fn=lambda r: (
                    int(r["file_id"]),
                    join_rel_path(root_path, str(r["rel_path"])),
                ),
                keep_fn=lambda r: (
                    not dims.get(int(r["file_id"]), 0)
                    or dim_counts[dims[int(r["file_id"])]] > 1
                ),
            )
            px_updates: list[tuple[bytes, int]] = []
            img_updates: list[tuple[int, int, int, int, int, int, int]] = []
            processed = 0
            last_emit = 0.0

            def _px_task(rec: tuple[int, str]):
                # F2: one decode yields pixel hash AND pHash/dHash.
                return decode_image_once(rec[1])

            for rec, decoded, _err in pool.map_chunked(items, _px_task, chunk_size=32, cancel_event=cancel_event):
                if cancel_event and cancel_event.is_set():
                    break
                processed += 1
                if decoded is not None:
                    px_updates.append((decoded.pixel_blake3, rec[0]))
                    img_updates.append(
                        (
                            decoded.phash_s64,
                            decoded.dhash_s64,
                            decoded.width,
                            decoded.height,
                            decoded.dhash_rot90_s64,
                            decoded.dhash_rot270_s64,
                            rec[0],
                        )
                    )
                    fingerprints_computed += 1
                if len(px_updates) >= 150:
                    self._flush_pixel_hashes(px_updates)
                    px_updates.clear()
                    self._flush_visual_fingerprints(img_updates, [])
                    img_updates.clear()
                now = time.monotonic()
                if progress_callback and (processed == 1 or processed == total_px or (now - last_emit) >= 0.12):
                    last_emit = now
                    pct = 24 + int(10 * (processed / max(1, total_px)))
                    progress_callback(
                        DedupProgress(
                            run_id,
                            "EXACT_PIXEL",
                            processed,
                            total_px,
                            0,
                            0,
                            0,
                            percent=pct,
                            stage_index=1,
                            stage_title=f"Checking exact decoded pixel hashes ({processed:,} / {total_px:,})…",
                        )
                    )
            if px_updates:
                self._flush_pixel_hashes(px_updates)
            if img_updates:
                self._flush_visual_fingerprints(img_updates, [])

        if cancel_event and cancel_event.is_set():
            return 0, 0, 0, skipped_no_collision, fingerprints_computed

        _keep_both, ext_boost, folder_boost = self._load_learned_decisions()
        _g, _d, _b = self._persist_grouped_stream(
            run_id=run_id,
            page_sql=f"""
                SELECT f.file_id, f.rel_path, f.filename, f.extension, f.category, f.is_screenshot, f.size_bytes,
                       f.blake3_hash, f.pixel_blake3, f.width, f.height, f.exif_datetime, f.gps_lat, f.fs_mtime_utc,
                       f.camera_model, f.duration_ms, f.video_bitrate_kbps
                FROM files f
                JOIN (
                    SELECT pixel_blake3 FROM files
                    WHERE run_id = ? AND is_keeper = 1
                      AND pixel_blake3 IS NOT NULL AND category IN ({placeholders})
                    GROUP BY pixel_blake3 HAVING COUNT(*) > 1
                ) g ON f.pixel_blake3 = g.pixel_blake3
                WHERE f.run_id = ? AND f.is_keeper = 1
                  AND f.category IN ({placeholders})
                  AND (f.pixel_blake3 > ? OR (f.pixel_blake3 = ? AND f.file_id > ?))
                ORDER BY f.pixel_blake3, f.file_id
                LIMIT ?
                """,
            params=(run_id, *img_cats, run_id, *img_cats),
            key_column="pixel_blake3",
            match_reason="100% Exact Pixel Match",
            ext_boost=ext_boost,
            folder_boost=folder_boost,
        )
        return _g, _d, _b, skipped_no_collision, fingerprints_computed

    def _persist_exact_groups(
        self,
        *,
        run_id: int,
        grouped_members: list[list[dict[str, object]]],
        match_reason: str,
        ext_boost: dict[str, float],
        folder_boost: dict[str, float],
    ) -> tuple[int, int, int]:
        group_count = 0
        dup_file_count = 0
        reclaimable_total = 0

        with self._db.transaction() as conn:
            for members in grouped_members:
                if len(members) < 2:
                    continue
                scored = []
                for m in members:
                    sc = compute_keeper_score(
                        width=m["width"],  # type: ignore[arg-type]
                        height=m["height"],  # type: ignore[arg-type]
                        size_bytes=int(m["size_bytes"]),  # type: ignore[arg-type]
                        extension=str(m["extension"]),
                        exif_datetime=m["exif_datetime"],  # type: ignore[arg-type]
                        gps_lat=m["gps_lat"],  # type: ignore[arg-type]
                        fs_mtime_utc=m["fs_mtime_utc"],  # type: ignore[arg-type]
                        rel_path=str(m["rel_path"]),
                        filename=str(m["filename"]),
                        category=str(m.get("category") or ""),
                        is_screenshot=bool(int(m.get("is_screenshot") or 0)),
                        camera_model=m.get("camera_model"),  # type: ignore[arg-type]
                        duration_ms=m.get("duration_ms"),  # type: ignore[arg-type]
                        video_bitrate_kbps=m.get("video_bitrate_kbps"),  # type: ignore[arg-type]
                        learned_ext_boost=ext_boost,
                        learned_folder_boost=folder_boost,
                    )
                    scored.append((sc, -int(m["file_id"]), m))  # type: ignore[arg-type]
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                keeper_id = int(scored[0][2]["file_id"])  # type: ignore[arg-type]
                reclaimable = sum(int(x[2]["size_bytes"]) for x in scored[1:])  # type: ignore[arg-type]

                cur = conn.execute(
                    """
                    INSERT INTO duplicate_groups (
                        run_id, match_type, match_reason, similarity_score,
                        keeper_file_id, file_count, reclaimable_bytes
                    ) VALUES (?, 'EXACT', ?, 100.0, ?, ?, ?)
                    """,
                    (run_id, match_reason, keeper_id, len(scored), reclaimable),
                )
                gid = int(cur.lastrowid)

                conn.executemany(
                    """
                    UPDATE files
                    SET dup_group_id = CASE WHEN ? = 1 AND dup_group_id IS NOT NULL THEN dup_group_id ELSE ? END,
                        is_keeper = ?,
                        keeper_score = ?
                    WHERE file_id = ?
                    """,
                    [
                        (
                            1 if int(m["file_id"]) == keeper_id else 0,  # type: ignore[arg-type]
                            gid,
                            1 if int(m["file_id"]) == keeper_id else 0,  # type: ignore[arg-type]
                            sc,
                            int(m["file_id"]),  # type: ignore[arg-type]
                        )
                        for sc, _neg_id, m in scored
                    ],
                )
                group_count += 1
                dup_file_count += len(scored) - 1
                reclaimable_total += reclaimable

        return group_count, dup_file_count, reclaimable_total

    def _extract_stage_b_fingerprints(
        self,
        *,
        run_id: int,
        root_path: str,
        pool: AdaptiveHashPool,
        categories: Sequence[str] | None,
        exact_groups: int,
        exact_bytes: int,
        cancel_event: threading.Event | None,
        progress_callback: DedupProgressCallback | None,
    ) -> None:
        vis_cats = (
            tuple(c for c in categories if c in _VISUAL_CATEGORIES)
            if categories
            else _VISUAL_CATEGORIES
        )
        if not vis_cats:
            return
        placeholders = ",".join("?" for _ in vis_cats)
        _from = f"""
                FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND category IN ({placeholders})
                  AND phash IS NULL
                """
        total, items = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_from}",
            page_sql=(
                f"SELECT file_id, rel_path, category {_from} "
                "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
            ),
            params=(run_id, *vis_cats),
            item_fn=lambda r: (
                int(r["file_id"]),
                join_rel_path(root_path, str(r["rel_path"])),
                str(r["category"]),
            ),
        )
        if total == 0:
            return

        def _fp_task(rec: tuple[int, str, str]):
            _fid, full_path, cat = rec
            if cat in _IMAGE_CATEGORIES:
                return ("PHOTO", compute_image_fingerprint(full_path))
            return ("VIDEO", compute_video_fingerprint(full_path))

        img_updates: list[tuple[int, int, int, int, int, int, int]] = []
        vid_updates: list[tuple[int, int, int, int, int, int, bytes, int]] = []
        processed = 0
        last_emit = 0.0

        for rec, result, _err in pool.map_chunked(items, _fp_task, chunk_size=32, cancel_event=cancel_event):
            if cancel_event and cancel_event.is_set():
                break
            processed += 1
            if result is not None:
                kind, fp = result
                if kind == "PHOTO" and fp is not None:
                    img_updates.append(
                        (
                            fp.phash_s64,
                            fp.dhash_s64,
                            fp.width,
                            fp.height,
                            fp.dhash_rot90_s64,
                            fp.dhash_rot270_s64,
                            rec[0],
                        )
                    )
                elif kind == "VIDEO" and fp is not None:
                    vid_updates.append((
                        fp.primary_phash_s64,
                        fp.primary_dhash_s64,
                        fp.width,
                        fp.height,
                        fp.duration_ms,
                        fp.bitrate_kbps,
                        fp.keyframes_blob,
                        rec[0],
                    ))
            if (len(img_updates) + len(vid_updates)) >= 150:
                self._flush_visual_fingerprints(img_updates, vid_updates)
                img_updates.clear()
                vid_updates.clear()
            now = time.monotonic()
            if progress_callback and (processed == 1 or processed == total or (now - last_emit) >= 0.12):
                last_emit = now
                pct = 35 + int(11 * (processed / max(1, total)))
                progress_callback(
                    DedupProgress(
                        run_id,
                        "VISUAL_PHASH",
                        processed,
                        total,
                        exact_groups,
                        0,
                        exact_bytes,
                        percent=pct,
                        stage_index=1,
                        stage_title=f"Extracting perceptual hashes & dimensions ({processed:,} / {total:,})…",
                    )
                )

        if img_updates or vid_updates:
            self._flush_visual_fingerprints(img_updates, vid_updates)

    def _lsh_candidate_file_ids(
        self,
        *,
        run_id: int,
        threshold: float,
        categories: Sequence[str] | None,
    ) -> set[int]:
        """Stage B LSH candidate set for the F3 Stage C gate (week1-plan).

        Same 8-band multi-index on pHash/dHash as the cluster step (plus
        the bit-transposed second partitioning), but a deliberately wider
        acceptance floor than cluster acceptance — Phase B measurement
        (2026-12-15, S1000 + HARDER synthetic) showed the old
        ``max(65, threshold - 10)`` floor made the gate, not the verifier,
        the binding recall constraint: at the shipped 97 threshold it
        covered only 74.6% of S1000 visual truth pairs and 35.7% of
        HARDER pairs, dropping cropped/rotated/screen copies before Stage
        C ever saw them. The gate only decides what gets embedded;
        precision is still decided by the cluster threshold and guardrails,
        so widening it costs embedding time, not false duplicates. Floor is
        ``clamp(threshold - 22, 65, 75)``: 75 at the 97 default (S1000
        candidate coverage 100%, 492/760 files embedded vs 313 before),
        66 at broad 88. A file is a candidate iff it appears in at least
        one passing pair. Files with no fingerprint cannot be judged by
        Stage B and are NOT in this set — the caller embeds them anyway
        (see ``_extract_stage_c_embeddings``).

        F3b rotation awareness: plain pHash/dHash are blind to 90°
        rotation. Each file also stores the dHash it WOULD have if rotated
        90°/270° (``dhash_rot90`` / ``dhash_rot270``). Phase B found the
        old cross-score (companion dHash blended with plain pHash) could
        never pass: the rotated pHash differs in ~half its bits and drags
        the weighted similarity to ~70, below any floor — rotated copies
        were still gated out. The companion test is now hamming distance
        on dHash alone: a true rotated copy matches its companion within
        hamming <= 8 on the synthetic sets (<= 2 pure rotate, <= 8
        resize+brighten+rotate), unrelated files sit at ~23+, so
        ``hamming <= 12`` separates cleanly with negligible false
        candidates. The cluster step needs no change: its all-pairs Stage
        C cosine finds the pair once both are embedded, and its rotation
        guardrail fuses them.
        """
        vis_cats = (
            tuple(c for c in categories if c in _VISUAL_CATEGORIES)
            if categories
            else _VISUAL_CATEGORIES
        )
        if not vis_cats:
            return set()
        placeholders = ",".join("?" for _ in vis_cats)
        # Phase B memory ceiling: stream rows into compact arrays and
        # build ONE (family, band) bucket index at a time. The old
        # form fetchall()-ed every fingerprinted keeper, kept three
        # per-file dicts, and materialized all 32 bucket lists at
        # once (~32 list slots + dict entries per file). Candidate
        # set, bucket membership, 2000 cap and pair scoring are
        # unchanged; rows are read in file_id order.
        from array import array as _array

        _from = f"""
                FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND phash IS NOT NULL
                  AND category IN ({placeholders})
                """
        _total, _rows = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_from}",
            page_sql=(
                "SELECT file_id, phash, dhash, dhash_rot90, dhash_rot270, "
                f"video_kf_hashes, category {_from} "
                "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
            ),
            params=(run_id, *vis_cats),
            item_fn=lambda r: r,
        )
        if _total < 2:
            return set()

        floor = max(65.0, min(75.0, threshold - 22.0))
        # (phash, dhash, dhash_rot90, dhash_rot270) per file; companions
        # are 0 / NULL on rows fingerprinted before Build 2. Stored as
        # parallel uint64 arrays indexed by position, plus the
        # bit-transposed second partitioning (see _transpose64).
        fids: list[int] = []
        ph_a = _array("Q"); dh_a = _array("Q")
        dh90_a = _array("Q"); dh270_a = _array("Q")
        ph_t_a = _array("Q"); dh_t_a = _array("Q")
        dh90_t_a = _array("Q"); dh270_t_a = _array("Q")
        is_video = bytearray()
        kf: dict[int, bytes] = {}
        for r in _rows:
            pos = len(fids)
            fids.append(int(r["file_id"]))
            ph = signed64_to_uint64(int(r["phash"]))
            dh = signed64_to_uint64(int(r["dhash"]))
            dh90 = signed64_to_uint64(int(r["dhash_rot90"] or 0))
            dh270 = signed64_to_uint64(int(r["dhash_rot270"] or 0))
            ph_a.append(ph); dh_a.append(dh)
            dh90_a.append(dh90); dh270_a.append(dh270)
            ph_t_a.append(_transpose64(ph)); dh_t_a.append(_transpose64(dh))
            dh90_t_a.append(_transpose64(dh90) if dh90 else 0)
            dh270_t_a.append(_transpose64(dh270) if dh270 else 0)
            vid = str(r["category"]) == FileCategory.VIDEO.value
            is_video.append(1 if vid else 0)
            if r["video_kf_hashes"]:
                kf[pos] = bytes(r["video_kf_hashes"])

        # Bucket families in the original order: p, d (+companions),
        # transposed p, transposed d (+companions).
        families = (
            (ph_a, None, None),
            (dh_a, dh90_a, dh270_a),
            (ph_t_a, None, None),
            (dh_t_a, dh90_t_a, dh270_t_a),
        )
        candidates: set[int] = set()
        checked: set[tuple[int, int]] = set()
        n = len(fids)
        for main_a, comp90_a, comp270_a in families:
            for band in range(8):
                shift = band * 8
                buckets: dict[int, list[int]] = defaultdict(list)
                for pos in range(n):
                    buckets[(main_a[pos] >> shift) & 0xFF].append(pos)
                    if comp90_a is not None and comp90_a[pos]:
                        buckets[(comp90_a[pos] >> shift) & 0xFF].append(pos)
                    if comp270_a is not None and comp270_a[pos]:
                        buckets[(comp270_a[pos] >> shift) & 0xFF].append(pos)
                for ids in buckets.values():
                    if len(ids) < 2 or len(ids) > 2000:
                        continue
                    for i, a in enumerate(ids):
                        for b in ids[i + 1 :]:
                            # F3b: a file's plain dHash and its rotation
                            # companions are bucketed together, so the same
                            # file can appear twice in one band — a self
                            # pair would score 100 and falsely candidiate it.
                            if a == b:
                                continue
                            key = (a, b) if a < b else (b, a)
                            if key in checked:
                                continue
                            checked.add(key)
                            if is_video[a] and is_video[b] and a in kf and b in kf:
                                sim = compute_video_similarity(kf[a], kf[b])
                                passes = sim >= floor
                            else:
                                sim = compute_visual_similarity(
                                    ph_a[a], dh_a[a], ph_a[b], dh_a[b]
                                )
                                passes = sim >= floor
                                if not passes:
                                    # Rotation cross-checks: either file's
                                    # companion against the other's plain
                                    # dHash, hamming-only (see docstring —
                                    # blending in the rotated pHash made
                                    # this test unpassable).
                                    for comp_a, comp_b in (
                                        (dh90_a[a], dh_a[b]),
                                        (dh_a[a], dh90_a[b]),
                                        (dh270_a[a], dh_a[b]),
                                        (dh_a[a], dh270_a[b]),
                                    ):
                                        if comp_a and comp_b and (
                                            hamming_distance_64(comp_a, comp_b) <= 12
                                        ):
                                            passes = True
                                            break
                            if passes:
                                candidates.add(fids[a])
                                candidates.add(fids[b])
        return candidates

    def _extract_stage_c_embeddings(
        self,
        *,
        run_id: int,
        root_path: str,
        categories: Sequence[str] | None,
        exact_groups: int,
        exact_bytes: int,
        cancel_event: threading.Event | None,
        progress_callback: DedupProgressCallback | None,
        candidate_file_ids: set[int] | None = None,
    ) -> tuple[int, int, int, int]:
        """Embed keepers, gated on Stage B candidates when given (F3).

        Returns ``(embedded, candidates, safety_sample, skipped)``.
        With a candidate set, only candidate members are embedded, plus
        a deterministic 1% sample of non-candidates (every 100th by
        file_id — the accuracy control: if the sample ever finds a
        match the gate must be revisited) and any file with no
        fingerprint at all (it has no Stage B signal to judge it by,
        so the old embedding-only path is preserved for it). Files
        skipped by the gate keep ``vision_embedding IS NULL``; the
        cluster step still fuses their Stage B pairs on ``sb`` alone
        (``_score_visual_pair`` returns ``sb`` when ``sc`` is None).
        """
        vis_cats = (
            tuple(c for c in categories if c in _VISUAL_CATEGORIES)
            if categories
            else _VISUAL_CATEGORIES
        )
        if not vis_cats:
            return 0, 0, 0, 0
        placeholders = ",".join("?" for _ in vis_cats)
        # Tier-change invalidation (Build 2026-12-11, vision-model work):
        # embeddings are tagged with their model in files.embedding_model
        # and must never be compared across tiers/models — a 512-D vector
        # from different tiers/models live in different spaces.
        # So a file is (re-)embedded when it has no embedding OR its stored
        # model tag differs from the current engine's model tag.
        # LAZY MODEL LOAD (Build 2026-12-12): create the ONNX session NOW,
        # before reading the model tag — the probe tag from engine
        # construction is only a best-effort label (provider confirmed at
        # first load), and the tag stored with every embedding below must
        # match the provider that actually loaded, or tier-change
        # invalidation would misfire on the next run.
        self._vision.ensure_session()
        model_tag = self._vision.accelerator_info.model_name
        # Phase B memory ceiling + parameter-order fix: stream the
        # candidate set in keyset pages (was fetchall() of every
        # keeper needing an embedding). The old query also bound its
        # parameters as (run_id, model_tag, *vis_cats) against SQL
        # ordered run_id / categories / model_tag, so the last
        # category (VIDEO) never matched the IN list and the
        # tier-invalidation comparison ran against 'VIDEO' — every
        # cached embedding looked stale and was recomputed each run.
        _from = f"""
                FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND category IN ({placeholders})
                  AND (vision_embedding IS NULL
                       OR embedding_model IS NULL
                       OR embedding_model != ?)
                """
        _params = (run_id, *vis_cats, model_tag)

        # Counting pass (file_id + phash only) for progress totals and
        # the deterministic 1% safety-sample accounting.
        n_candidates = 0
        n_sample = 0
        n_skipped = 0
        total = 0
        _non_cand_idx = 0
        _count_total, _count_rows = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_from}",
            page_sql=(
                f"SELECT file_id, phash {_from} "
                "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
            ),
            params=_params,
            item_fn=lambda r: r,
        )
        if _count_total == 0:
            return 0, 0, 0, 0
        for r in _count_rows:
            if candidate_file_ids is None:
                total += 1
            elif r["phash"] is None:
                total += 1
            elif int(r["file_id"]) in candidate_file_ids:
                n_candidates += 1
                total += 1
            elif _non_cand_idx % 100 == 0:
                _non_cand_idx += 1
                n_sample += 1
                total += 1
            else:
                _non_cand_idx += 1
                n_skipped += 1
        if total == 0:
            return 0, n_candidates, n_sample, n_skipped

        # model_tag was computed above the rows query (tier invalidation).
        # Keep batch chunks compact (8-16 files) so progress ticks continuously & Cancel responds within ~1s
        chunk_sz = max(8, min(16, int(self._vision.batch_size)))
        processed = 0
        embedded_total = 0
        _non_cand_idx = 0

        def _selected(r: object) -> bool:
            nonlocal _non_cand_idx
            if candidate_file_ids is None or r["phash"] is None:  # type: ignore[index]
                return True
            if int(r["file_id"]) in candidate_file_ids:  # type: ignore[index]
                return True
            take = _non_cand_idx % 100 == 0
            _non_cand_idx += 1
            return take

        _t, _embed_items = self._paged_candidate_items(
            count_sql=f"SELECT COUNT(*) {_from}",
            page_sql=(
                f"SELECT file_id, rel_path, category, phash {_from} "
                "AND file_id > ? ORDER BY file_id ASC LIMIT ?"
            ),
            params=_params,
            item_fn=lambda r: (
                int(r["file_id"]),
                join_rel_path(root_path, str(r["rel_path"])),
                str(r["category"]) == FileCategory.VIDEO.value,
            ),
            keep_fn=_selected,
        )
        chunk: list[tuple[int, str, bool]] = []

        def _embed_chunk() -> None:
            nonlocal processed, embedded_total
            if not chunk:
                return
            embedded = self._vision.embed_files_batch(chunk)
            if embedded:
                embedded_total += len(embedded)
                with self._db.transaction() as conn:
                    conn.executemany(
                        "UPDATE files SET vision_embedding = ?, embedding_model = ? WHERE file_id = ?",
                        [(blob, model_tag, fid) for fid, blob in embedded],
                    )
            processed += len(chunk)
            chunk.clear()
            if progress_callback:
                pct = 48 + int(30 * (processed / max(1, total)))
                progress_callback(
                    DedupProgress(
                        run_id,
                        "VISUAL_EMBED",
                        processed,
                        total,
                        exact_groups,
                        0,
                        exact_bytes,
                        percent=pct,
                        stage_index=2,
                        stage_title=f"Computing 512-D visual identity embeddings ({processed:,} / {total:,})…",
                    )
                )

        for item in _embed_items:
            if cancel_event and cancel_event.is_set():
                break
            chunk.append(item)  # type: ignore[arg-type]
            if len(chunk) >= chunk_sz:
                _embed_chunk()
        else:
            _embed_chunk()

        return embedded_total, n_candidates, n_sample, n_skipped

    def recluster_visual_at_threshold(
        self,
        run_id: int,
        similarity_threshold: float,
        *,
        categories: Sequence[str] | None = None,
        same_day_bias: bool | None = None,
        cancel_event: threading.Event | None = None,
        progress_callback: DedupProgressCallback | None = None,
        exact_groups: int = 0,
        exact_bytes: int = 0,
    ) -> tuple[int, int, int]:
        """Re-cluster Tier 3 visual groups live (70%-100%) with dual-signal & same-day guardrails.

        Honors persisted KEEP_BOTH and PREFER_KEEPER decisions from `dedup_decisions`.
        """
        threshold = max(70.0, min(100.0, float(similarity_threshold)))
        use_same_day_bias = (
            bool(same_day_bias)
            if same_day_bias is not None
            else bool(self._settings.dedupe_same_day_bias)
        )
        vis_cats = (
            tuple(c for c in categories if c in _VISUAL_CATEGORIES)
            if categories
            else _VISUAL_CATEGORIES
        )

        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE files
                SET dup_group_id = NULL, is_keeper = 1
                WHERE run_id = ?
                  AND dup_group_id IN (
                      SELECT group_id FROM duplicate_groups
                      WHERE run_id = ? AND match_type = 'VISUAL'
                  )
                """,
                (run_id, run_id),
            )
            conn.execute(
                "DELETE FROM duplicate_groups WHERE run_id = ? AND match_type = 'VISUAL'",
                (run_id,),
            )

        if not vis_cats:
            self._sync_run_reclaimable(run_id, threshold)
            return 0, 0, 0

        # Phase B memory ceiling: load one category bucket at a time
        # (in file_id order) instead of fetchall()-ing every keeper
        # row — including 2 KB vision_embedding blobs — plus four
        # per-category dict copies. Unclustered records of a bucket
        # are freed before the next bucket loads; only clustered
        # members are retained for keeper scoring. Bucket order and
        # clustering inputs are unchanged.
        _bucket_specs = (
            (FileCategory.PHOTO.value, False, "photos", 80, 88),
            (FileCategory.SCREENSHOT.value, False, "screenshots", 88, 91),
            (FileCategory.HANDWRITING.value, False, "handwriting", 91, 93),
            (FileCategory.VIDEO.value, True, "videos", 93, 96),
        )
        _active_specs = [s for s in _bucket_specs if s[0] in vis_cats]
        with self._db.read_cursor() as cur:
            _total_rows = int(cur.execute(
                f"""
                SELECT COUNT(*) FROM files
                WHERE run_id = ?
                  AND is_keeper = 1
                  AND (is_sidecar = 0 OR paired_master_id IS NULL)
                  AND (phash IS NOT NULL OR vision_embedding IS NOT NULL)
                  AND category IN ({",".join("?" for _ in vis_cats)})
                """,
                (run_id, *vis_cats),
            ).fetchone()[0])
        if _total_rows < 2:
            self._sync_run_reclaimable(run_id, threshold)
            return 0, 0, 0

        keep_both_pairs, ext_boost, folder_boost = self._load_learned_decisions()
        run_info = self._runs.get_run(run_id)
        root_path = run_info.root_path if run_info else None

        clusters: list[tuple[list[dict[str, object]], float, str]] = []
        for _cat, is_vid, grp_label, p_start, p_end in _active_specs:
            if cancel_event and cancel_event.is_set():
                return 0, 0, 0
            with self._db.read_cursor() as cur:
                grp_records = [dict(r) for r in cur.execute(
                    """
                    SELECT file_id, rel_path, filename, extension, category, is_screenshot, size_bytes,
                           blake3_hash, pixel_blake3, phash, dhash, video_kf_hashes, vision_embedding,
                           width, height, exif_datetime, resolved_datetime, timestamp_source, gps_lat, fs_mtime_utc,
                           camera_model, duration_ms, video_bitrate_kbps
                    FROM files
                    WHERE run_id = ?
                      AND is_keeper = 1
                      AND (is_sidecar = 0 OR paired_master_id IS NULL)
                      AND (phash IS NOT NULL OR vision_embedding IS NOT NULL)
                      AND category = ?
                    ORDER BY file_id ASC
                    """,
                    (run_id, _cat),
                ).fetchall()]
            if cancel_event and cancel_event.is_set():
                return 0, 0, 0
            if len(grp_records) < 2:
                continue

            def _cluster_tick(done_cnt: int, tot_cnt: int, _lbl=grp_label, _ps=p_start, _pe=p_end) -> None:
                if progress_callback is None:
                    return
                pct = _ps + int((_pe - _ps) * (done_cnt / max(1, tot_cnt)))
                progress_callback(
                    DedupProgress(
                        run_id,
                        "VISUAL_CLUSTER",
                        done_cnt,
                        max(1, tot_cnt),
                        exact_groups,
                        len(clusters),
                        exact_bytes,
                        percent=pct,
                        stage_index=3,
                        stage_title=f"Verifying visual & pose pairs in {_lbl} ({done_cnt:,} / {tot_cnt:,})…",
                    )
                )

            clusters.extend(
                self._cluster_visual_identity(
                    grp_records,
                    threshold,
                    is_video=is_vid,
                    keep_both_pairs=keep_both_pairs,
                    same_day_bias=use_same_day_bias,
                    root_path=root_path,
                    cancel_event=cancel_event,
                    progress_tick=_cluster_tick if progress_callback else None,
                )
            )
        if cancel_event and cancel_event.is_set():
            return 0, 0, 0

        v_groups = 0
        v_dups = 0
        v_reclaimable = 0
        quality_cache: dict[int, PhotoQualityMetrics | None] = {}

        with self._db.transaction() as conn:
            for members, cluster_sim, reason_badge in clusters:
                scored = []
                for m in members:
                    fid = int(m["file_id"])  # type: ignore[arg-type]
                    q_metrics: PhotoQualityMetrics | None = None
                    if root_path and str(m.get("category") or "") in _IMAGE_CATEGORIES:
                        if fid not in quality_cache:
                            full_p = join_rel_path(root_path, str(m["rel_path"]))
                            quality_cache[fid] = analyze_photo_quality(full_p, check_faces=True)
                        q_metrics = quality_cache[fid]

                    sc = compute_keeper_score(
                        width=m["width"],  # type: ignore[arg-type]
                        height=m["height"],  # type: ignore[arg-type]
                        size_bytes=int(m["size_bytes"]),  # type: ignore[arg-type]
                        extension=str(m["extension"]),
                        exif_datetime=m["exif_datetime"],  # type: ignore[arg-type]
                        gps_lat=m["gps_lat"],  # type: ignore[arg-type]
                        fs_mtime_utc=m["fs_mtime_utc"],  # type: ignore[arg-type]
                        rel_path=str(m["rel_path"]),
                        filename=str(m["filename"]),
                        category=str(m.get("category") or ""),
                        is_screenshot=bool(int(m.get("is_screenshot") or 0)),
                        camera_model=m.get("camera_model"),  # type: ignore[arg-type]
                        duration_ms=m.get("duration_ms"),  # type: ignore[arg-type]
                        video_bitrate_kbps=m.get("video_bitrate_kbps"),  # type: ignore[arg-type]
                        learned_ext_boost=ext_boost,
                        learned_folder_boost=folder_boost,
                        quality_metrics=q_metrics,
                    )
                    q_summary = q_metrics.summary_text if q_metrics is not None else None
                    scored.append((sc, -fid, m, q_summary))
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                keeper_id = int(scored[0][2]["file_id"])  # type: ignore[arg-type]
                reclaimable = sum(int(x[2]["size_bytes"]) for x in scored[1:])  # type: ignore[arg-type]

                cur = conn.execute(
                    """
                    INSERT INTO duplicate_groups (
                        run_id, match_type, match_reason, similarity_score,
                        keeper_file_id, file_count, reclaimable_bytes
                    ) VALUES (?, 'VISUAL', ?, ?, ?, ?, ?)
                    """,
                    (run_id, reason_badge, cluster_sim, keeper_id, len(scored), reclaimable),
                )
                gid = int(cur.lastrowid)

                conn.executemany(
                    """
                    UPDATE files
                    SET dup_group_id = CASE WHEN ? = 1 AND dup_group_id IS NOT NULL THEN dup_group_id ELSE ? END,
                        is_keeper = ?,
                        keeper_score = ?,
                        quality_summary = COALESCE(?, quality_summary)
                    WHERE file_id = ?
                    """,
                    [
                        (
                            1 if int(m["file_id"]) == keeper_id else 0,  # type: ignore[arg-type]
                            gid,
                            1 if int(m["file_id"]) == keeper_id else 0,  # type: ignore[arg-type]
                            sc,
                            q_summary,
                            int(m["file_id"]),  # type: ignore[arg-type]
                        )
                        for sc, _neg_id, m, q_summary in scored
                    ],
                )
                v_groups += 1
                v_dups += len(scored) - 1
                v_reclaimable += reclaimable

        self._sync_run_reclaimable(run_id, threshold)
        return v_groups, v_dups, v_reclaimable

    @staticmethod
    def _aspect_compatible(rec_a: dict[str, object], rec_b: dict[str, object]) -> bool:
        """Check whether two images have compatible aspect ratios (allowing 90-degree rotation & ~35% crop)."""
        wa, ha = int(rec_a.get("width") or 0), int(rec_a.get("height") or 0)
        wb, hb = int(rec_b.get("width") or 0), int(rec_b.get("height") or 0)
        if wa <= 0 or ha <= 0 or wb <= 0 or hb <= 0:
            return True
        ra = wa / ha
        rb = wb / hb
        direct = max(ra / rb, rb / ra)
        rotated = max(ra * rb, 1.0 / (ra * rb))
        return min(direct, rotated) <= 1.50

    @staticmethod
    def _different_authentic_days(rec_a: dict[str, object], rec_b: dict[str, object]) -> bool:
        """Return True if both photos carry authentic capture dates separated by > 24 hours."""
        src_a = str(rec_a.get("timestamp_source") or "")
        src_b = str(rec_b.get("timestamp_source") or "")
        dt_a = _parse_iso(rec_a.get("exif_datetime")) or (
            _parse_iso(rec_a.get("resolved_datetime")) if src_a in ("EXIF", "VIDEO_ATOM", "FILENAME", "MANUAL_EDIT") else None
        )
        dt_b = _parse_iso(rec_b.get("exif_datetime")) or (
            _parse_iso(rec_b.get("resolved_datetime")) if src_b in ("EXIF", "VIDEO_ATOM", "FILENAME", "MANUAL_EDIT") else None
        )
        if dt_a is None or dt_b is None:
            return False
        return abs((dt_a - dt_b).total_seconds()) > 86_400.0

    @classmethod
    def _score_visual_pair(
        cls,
        rec_a: dict[str, object],
        rec_b: dict[str, object],
        *,
        sb: float | None,
        sc: float | None,
        spatial_sim: float | None = None,
        threshold: float,
        same_day_bias: bool,
    ) -> float:
        """Guardrailed visual-only similarity scoring (never uses filename similarity).

        At high-precision near-duplicate/burst thresholds (>= 94%), combines pHash/dHash,
        512-D visual identity, and localized 4x4 foreground/pose spatial verification so:
          - Different-filename duplicates & burst shots match reliably at 97%-98%+.
          - Same-background photos with a different pose, gesture, or expression stay cleanly separated.
        """
        if sb is not None and sc is not None:
            # Guardrail 1: Reject low-entropy pHash collisions when 512-D visual identity disagrees strongly
            if sc < 55.0:
                return 0.0
            # Guardrail 2: Both signals agree -> weighted high-confidence fusion
            if sb >= 65.0:
                raw = max(0.45 * sb + 0.55 * sc, min(sb, sc) + 0.85 * abs(sb - sc))
            else:
                # Guardrail 3: Rotation / crop edit path (pHash drops under 90° rotation or border crop)
                # Require aspect compatibility AND strong Stage C embedding confidence!
                if not cls._aspect_compatible(rec_a, rec_b):
                    return 0.0
                min_rot_crop = max(threshold, 88.0) if threshold >= 85.0 else threshold
                if sc < min_rot_crop:
                    return 0.0
                raw = sc
        elif sc is not None:
            raw = sc
        elif sb is not None:
            raw = sb
        else:
            return 0.0

        # Guardrail 3B: Foreground / Pose-vs-Background spatial verification for high-precision thresholds (>= 94%)
        if spatial_sim is not None:
            if threshold >= 94.0:
                # Strict foreground patch agreement: prevents merging same-background different-pose shots!
                if spatial_sim < (threshold - 2.0):
                    raw = min(raw, spatial_sim)
                elif spatial_sim >= 95.0 and (sc is None or sc >= 92.0) and (sb is None or sb >= 88.0):
                    # Authentic burst / JPEG re-encode verified across all 16 local spatial patches
                    base_vis = sc if sc is not None else (sb if sb is not None else spatial_sim)
                    raw = max(raw, 0.45 * base_vis + 0.55 * spatial_sim)
            elif sb is not None and sb >= 82.0 and spatial_sim < 68.0:
                # Even at moderate thresholds, block extreme foreground swaps on static backgrounds
                raw = min(raw, 0.55 * raw + 0.45 * spatial_sim)

        # Guardrail 4: Same-Day / Different-Event bias prevents lumping distinct photos across days/trips
        # unless they are ultra-high near-identical re-saves (>= 97% with strong pHash & spatial agreement).
        if same_day_bias and cls._different_authentic_days(rec_a, rec_b):
            is_near_identical_resave = (
                raw >= 97.0
                and (sb is None or sb >= 92.0)
                and (spatial_sim is None or spatial_sim >= 96.0)
            )
            if not is_near_identical_resave:
                raw = max(0.0, raw - 8.0)

        return round(min(100.0, raw), 2)

    @classmethod
    def _cluster_visual_identity(
        cls,
        records: list[dict[str, object]],
        threshold: float,
        *,
        is_video: bool,
        keep_both_pairs: set[str],
        same_day_bias: bool = True,
        root_path: str | None = None,
        cancel_event: threading.Event | None = None,
        progress_tick: Callable[[int, int], None] | None = None,
    ) -> list[tuple[list[dict[str, object]], float, str]]:
        """Fuse Stage B (pHash/dHash LSH) + Stage C (512-D Cosine) + Spatial Pose Guardrail."""
        if len(records) < 2:
            return []

        by_id: dict[int, dict[str, object]] = {int(r["file_id"]): r for r in records}  # type: ignore[arg-type]
        fp_by_id: dict[int, str] = {fid: _file_fingerprint_key(r) for fid, r in by_id.items()}
        uf = _UnionFind(list(by_id.keys()))

        stage_b_pairs: dict[tuple[int, int], float] = {}
        stage_c_pairs: dict[tuple[int, int], float] = {}
        spatial_pairs: dict[tuple[int, int], float] = {}
        spatial_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
        max_spatial_cache = 1500

        # Stage B: Multi-Index LSH on 64-bit pHash & dHash, plus the
        # bit-transposed second partitioning (see _transpose64) so pairs
        # whose differences touch every 8-bit band are still generated.
        # Phase B memory ceiling: build ONE (family, band) bucket
        # index at a time instead of all 32 at once; membership, cap
        # and pair order are unchanged.
        u_hashes: dict[int, tuple[int, int, int, int]] = {}

        for fid, r in by_id.items():
            if r["phash"] is None or r["dhash"] is None:
                continue
            ph = signed64_to_uint64(int(r["phash"]))  # type: ignore[arg-type]
            dh = signed64_to_uint64(int(r["dhash"]))  # type: ignore[arg-type]
            u_hashes[fid] = (ph, dh, _transpose64(ph), _transpose64(dh))

        checked_b: set[tuple[int, int]] = set()
        for family_idx in range(4):
            if cancel_event and cancel_event.is_set():
                return []
            for band_idx in range(8):
                shift = band_idx * 8
                band: dict[int, list[int]] = defaultdict(list)
                for fid, hashes in u_hashes.items():
                    band[(hashes[family_idx] >> shift) & 0xFF].append(fid)
                for ids in band.values():
                    if cancel_event and cancel_event.is_set():
                        return []
                    if len(ids) < 2 or len(ids) > 2000:
                        continue
                    n_ids = len(ids)
                    for i in range(n_ids):
                        a = ids[i]
                        pha, dha = u_hashes[a][0], u_hashes[a][1]
                        for j in range(i + 1, n_ids):
                            b = ids[j]
                            key = (a, b) if a < b else (b, a)
                            if key in checked_b:
                                continue
                            checked_b.add(key)
                            if is_video and by_id[a]["video_kf_hashes"] and by_id[b]["video_kf_hashes"]:
                                sim_b = compute_video_similarity(
                                    bytes(by_id[a]["video_kf_hashes"]),  # type: ignore[arg-type]
                                    bytes(by_id[b]["video_kf_hashes"]),  # type: ignore[arg-type]
                                )
                            else:
                                phb, dhb = u_hashes[b][0], u_hashes[b][1]
                                sim_b = compute_visual_similarity(pha, dha, phb, dhb)
                            if sim_b >= max(65.0, threshold - 10.0):
                                stage_b_pairs[key] = sim_b

        if cancel_event and cancel_event.is_set():
            return []

        # Stage C: Vectorized 512-D Cosine Similarity (slightly wider candidate recall for spatial verification)
        # Phase B memory ceiling: fill one preallocated float32 matrix
        # directly from the blobs and drop each blob from its record,
        # instead of holding blobs + per-file arrays + a stacked copy.
        emb_ids: list[int] = []
        _emb_blobs: list[bytes] = []
        for fid, r in by_id.items():
            blob = r.get("vision_embedding")
            if blob and len(blob) == 512 * 4:  # type: ignore[arg-type]
                emb_ids.append(fid)
                _emb_blobs.append(bytes(blob))  # type: ignore[arg-type]
            if blob:
                r["vision_embedding"] = None
        emb_row: dict[int, int] = {fid: i for i, fid in enumerate(emb_ids)}
        mat = np.zeros((len(emb_ids), 512), dtype=np.float32)
        for i, blob in enumerate(_emb_blobs):
            mat[i] = np.frombuffer(blob, dtype=np.float32)
        del _emb_blobs

        if len(emb_ids) >= 2:
            cand_floor = max(68.0, threshold - (7.0 if threshold >= 94.0 else 4.0))
            stage_c_pairs = find_cosine_similar_pairs(emb_ids, mat, cand_floor)

        all_keys = set(stage_b_pairs.keys()) | set(stage_c_pairs.keys())
        total_keys = len(all_keys)
        fused_scores: dict[tuple[int, int], float] = {}
        adj: dict[int, dict[int, float]] = defaultdict(dict)
        last_tick = 0.0

        for idx_k, key in enumerate(all_keys, start=1):
            if cancel_event and cancel_event.is_set():
                return []
            if progress_tick is not None:
                now = time.monotonic()
                if idx_k == 1 or idx_k == total_keys or (now - last_tick) >= 0.12:
                    last_tick = now
                    progress_tick(idx_k, total_keys)

            a, b = key
            if _canonical_pair_key(fp_by_id[a], fp_by_id[b]) in keep_both_pairs:
                continue

            sb = stage_b_pairs.get(key)
            if sb is None and a in u_hashes and b in u_hashes:
                if is_video and by_id[a]["video_kf_hashes"] and by_id[b]["video_kf_hashes"]:
                    sb = compute_video_similarity(
                        bytes(by_id[a]["video_kf_hashes"]),  # type: ignore[arg-type]
                        bytes(by_id[b]["video_kf_hashes"]),  # type: ignore[arg-type]
                    )
                else:
                    sb = compute_visual_similarity(u_hashes[a][0], u_hashes[a][1], u_hashes[b][0], u_hashes[b][1])

            sc = stage_c_pairs.get(key)
            if sc is None and a in emb_row and b in emb_row:
                # mat rows are L2-normalized by find_cosine_similar_pairs
                # when it ran; when fewer than 2 files are embedded this
                # branch cannot fire (both ids would be embedded).
                sc = round(
                    max(0.0, float(np.dot(mat[emb_row[a]], mat[emb_row[b]])) * 100.0),
                    2,
                )

            # Fast pre-check before touching disk for spatial foreground/pose verification
            pre_score = cls._score_visual_pair(
                by_id[a],
                by_id[b],
                sb=sb,
                sc=sc,
                spatial_sim=None,
                threshold=threshold,
                same_day_bias=same_day_bias,
            )

            spatial_val: float | None = None
            if (
                not is_video
                and root_path
                and (pre_score >= max(78.0, threshold - 6.0))
                and (threshold >= 94.0 or (sb is not None and sb >= 82.0))
            ):
                if len(spatial_cache) >= max_spatial_cache:
                    # Evict oldest 25% entries to keep RAM strictly bounded on large drives
                    for old_k in list(spatial_cache.keys())[: max_spatial_cache // 4]:
                        spatial_cache.pop(old_k, None)
                pa = join_rel_path(root_path, str(by_id[a]["rel_path"]))
                pb = join_rel_path(root_path, str(by_id[b]["rel_path"]))
                spatial_val = compute_spatial_pose_similarity(pa, pb, cache=spatial_cache)
                if spatial_val is not None:
                    spatial_pairs[key] = spatial_val

            score = cls._score_visual_pair(
                by_id[a],
                by_id[b],
                sb=sb,
                sc=sc,
                spatial_sim=spatial_val,
                threshold=threshold,
                same_day_bias=same_day_bias,
            )
            if score >= threshold:
                uf.union(a, b)
                fused_scores[key] = score
                adj[a][b] = score
                adj[b][a] = score
                if sb is not None:
                    stage_b_pairs[key] = sb
                if sc is not None:
                    stage_c_pairs[key] = sc

        comp_members: dict[int, list[int]] = defaultdict(list)
        for fid in by_id:
            comp_members[uf.find(fid)].append(fid)

        result: list[tuple[list[dict[str, object]], float, str]] = []
        for raw_member_ids in comp_members.values():
            if len(raw_member_ids) < 2:
                continue

            # Anti-Chaining Guardrail: keep only members directly linked to the component's medoid/anchor
            if len(raw_member_ids) >= 3:
                anchor = max(
                    raw_member_ids,
                    key=lambda x: (len(adj[x]), sum(adj[x].values())),
                )
                member_ids = [
                    x for x in raw_member_ids
                    if x == anchor or adj[anchor].get(x, 0.0) >= (threshold - 4.0)
                ]
            else:
                member_ids = raw_member_ids

            if len(member_ids) < 2:
                continue

            members = [by_id[fid] for fid in member_ids]
            pair_keys = [
                (min(a, b), max(a, b))
                for i, a in enumerate(member_ids)
                for b in member_ids[i + 1 :]
                if (min(a, b), max(a, b)) in fused_scores
            ]
            best_sim = round(min(fused_scores[k] for k in pair_keys), 2) if pair_keys else threshold
            rep_b = max((stage_b_pairs.get(k, 0.0) for k in pair_keys), default=0.0)
            rep_c = max((stage_c_pairs.get(k, 0.0) for k in pair_keys), default=0.0)
            rep_sp = max((spatial_pairs.get(k, 0.0) for k in pair_keys), default=0.0)
            reason = classify_match_reason(
                members,
                best_sim=best_sim,
                stage_b_sim=rep_b,
                stage_c_sim=rep_c,
                spatial_sim=rep_sp,
            )
            result.append((members, best_sim, reason))
        return result

    def set_group_keeper(self, run_id: int, group_id: int, new_keeper_file_id: int) -> None:
        """Manual user override of keeper + persist learned PREFER_KEEPER pattern in SQLite."""
        with self._db.transaction() as conn:
            members = conn.execute(
                """
                SELECT file_id, rel_path, extension, size_bytes, blake3_hash, pixel_blake3, phash
                FROM files
                WHERE run_id = ?
                  AND (
                      dup_group_id = ?
                      OR file_id = (SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?)
                  )
                """,
                (run_id, group_id, group_id),
            ).fetchall()
            member_dicts = [dict(r) for r in members]
            by_id = {int(r["file_id"]): r for r in member_dicts}
            if new_keeper_file_id not in by_id:
                raise ValueError(f"file_id={new_keeper_file_id} is not in group_id={group_id}")

            reclaimable = sum(
                int(r["size_bytes"]) for r in member_dicts if int(r["file_id"]) != new_keeper_file_id
            )
            conn.execute(
                """
                UPDATE files
                SET is_keeper = CASE WHEN file_id = ? THEN 1 ELSE 0 END
                WHERE run_id = ?
                  AND (
                      dup_group_id = ?
                      OR file_id = (SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?)
                  )
                """,
                (new_keeper_file_id, run_id, group_id, group_id),
            )
            conn.execute(
                "UPDATE duplicate_groups SET keeper_file_id = ?, reclaimable_bytes = ? WHERE group_id = ?",
                (new_keeper_file_id, reclaimable, group_id),
            )

            # Persist learned keeper preference
            keeper = by_id[new_keeper_file_id]
            keeper_fp = _file_fingerprint_key(keeper)
            pref_ext = str(keeper["extension"]).lower()
            pref_folder = os.path.basename(os.path.dirname(str(keeper["rel_path"]))).lower() or None
            now = utc_now_iso()
            for other in member_dicts:
                if int(other["file_id"]) == new_keeper_file_id:
                    continue
                pk = _canonical_pair_key(keeper_fp, _file_fingerprint_key(other))
                conn.execute(
                    """
                    INSERT INTO dedup_decisions (
                        pair_key, decision_type, keeper_fingerprint, preferred_ext, preferred_folder_hint, created_utc
                    ) VALUES (?, 'PREFER_KEEPER', ?, ?, ?, ?)
                    ON CONFLICT(pair_key) DO UPDATE SET
                        decision_type = 'PREFER_KEEPER',
                        keeper_fingerprint = excluded.keeper_fingerprint,
                        preferred_ext = excluded.preferred_ext,
                        preferred_folder_hint = excluded.preferred_folder_hint,
                        created_utc = excluded.created_utc
                    """,
                    (pk, keeper_fp, pref_ext, pref_folder, now),
                )
        self._sync_run_reclaimable(run_id, None)

    def keep_all_in_group(self, run_id: int, group_id: int) -> None:
        """Mark all members as Keepers ('Keep Both / All') and persist KEEP_BOTH in SQLite."""
        with self._db.transaction() as conn:
            members = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT file_id, rel_path, size_bytes, blake3_hash, pixel_blake3, phash
                    FROM files
                    WHERE run_id = ?
                      AND (
                          dup_group_id = ?
                          OR file_id = (SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?)
                      )
                    """,
                    (run_id, group_id, group_id),
                ).fetchall()
            ]
            conn.execute(
                """
                UPDATE files SET is_keeper = 1
                WHERE run_id = ?
                  AND (
                      dup_group_id = ?
                      OR file_id = (SELECT keeper_file_id FROM duplicate_groups WHERE group_id = ?)
                  )
                """,
                (run_id, group_id, group_id),
            )
            conn.execute(
                "UPDATE duplicate_groups SET reclaimable_bytes = 0 WHERE run_id = ? AND group_id = ?",
                (run_id, group_id),
            )
            fps = [_file_fingerprint_key(m) for m in members]
            now = utc_now_iso()
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    pk = _canonical_pair_key(fps[i], fps[j])
                    conn.execute(
                        """
                        INSERT INTO dedup_decisions (pair_key, decision_type, created_utc)
                        VALUES (?, 'KEEP_BOTH', ?)
                        ON CONFLICT(pair_key) DO UPDATE SET
                            decision_type = 'KEEP_BOTH',
                            created_utc = excluded.created_utc
                        """,
                        (pk, now),
                    )
        self._sync_run_reclaimable(run_id, None)

    def auto_select_best_originals(self, run_id: int, group_id: int | None = None) -> int:
        """Re-apply deterministic Best Photo + visual quality + learned preference scoring.

        Overlapping groups are coordinated per connected component (Phase B,
        2026-12-15): an exact group {A, B} and a visual group {A, C} share
        member A, so choosing each group's keeper independently and writing
        is_keeper group-by-group was order-dependent and could leave two
        survivors (B and C) or resurrect a quarantined copy. Here each
        component gets exactly one master — highest keeper score, ties to
        the lowest file_id — every other component member is a non-keeper,
        and each group's keeper_file_id is its best-scoring member.
        Reclaimable accounting assigns each quarantined file's bytes to the
        highest group_id containing it, so group reclaimable sums to the
        actual quarantined bytes with no double count.
        """
        _keep_both, ext_boost, folder_boost = self._load_learned_decisions()
        run_info = self._runs.get_run(run_id)
        root_path = run_info.root_path if run_info else None
        with self._db.read_cursor() as cur:
            g_rows = cur.execute(
                "SELECT group_id, match_type, keeper_file_id FROM duplicate_groups "
                "WHERE run_id = ? ORDER BY group_id",
                (run_id,),
            ).fetchall()
            f_rows = cur.execute(
                """
                SELECT file_id, rel_path, filename, extension, category, is_screenshot,
                       size_bytes, width, height, exif_datetime, gps_lat, fs_mtime_utc,
                       camera_model, duration_ms, video_bitrate_kbps, dup_group_id
                FROM files
                WHERE run_id = ?
                  AND (dup_group_id IS NOT NULL
                       OR file_id IN (SELECT keeper_file_id FROM duplicate_groups
                                      WHERE run_id = ?))
                """,
                (run_id, run_id),
            ).fetchall()
        groups: dict[int, dict[str, object]] = {
            int(g["group_id"]): dict(g) for g in g_rows
        }
        if group_id is not None and group_id not in groups:
            return 0
        files: dict[int, dict[str, object]] = {int(f["file_id"]): dict(f) for f in f_rows}
        members: dict[int, list[int]] = {gid: [] for gid in groups}
        for fid, f in files.items():
            gid = f.get("dup_group_id")
            if gid is not None and int(gid) in members:  # type: ignore[arg-type]
                members[int(gid)].append(fid)  # type: ignore[arg-type]
        for gid, g in groups.items():
            keeper = g.get("keeper_file_id")
            if keeper is not None and int(keeper) in files and int(keeper) not in members[gid]:  # type: ignore[arg-type]
                members[gid].append(int(keeper))  # type: ignore[arg-type]
        members = {gid: sorted(set(m)) for gid, m in members.items() if len(set(m)) >= 2}
        if not members:
            return 0

        # Connected components over groups sharing a member.
        uf = _UnionFind(sorted(members))
        first_group_of: dict[int, int] = {}
        for gid in sorted(members):
            for fid in members[gid]:
                if fid in first_group_of:
                    uf.union(first_group_of[fid], gid)
                else:
                    first_group_of[fid] = gid
        components: dict[int, list[int]] = defaultdict(list)
        for gid in sorted(members):
            components[uf.find(gid)].append(gid)
        if group_id is not None:
            components = {
                root: gids for root, gids in components.items() if group_id in gids
            }

        quality_cache: dict[int, PhotoQualityMetrics | None] = {}
        updated_groups = 0
        with self._db.transaction() as conn:
            for gids in components.values():
                comp_members = sorted({fid for gid in gids for fid in members[gid]})
                has_visual = any(
                    str(groups[gid].get("match_type") or "") == "VISUAL" for gid in gids
                )
                scored: dict[int, tuple[float, str | None]] = {}
                for fid in comp_members:
                    m = files[fid]
                    q_metrics: PhotoQualityMetrics | None = None
                    if has_visual and root_path and str(m.get("category") or "") in _IMAGE_CATEGORIES:
                        if fid not in quality_cache:
                            quality_cache[fid] = analyze_photo_quality(
                                join_rel_path(root_path, str(m["rel_path"])),
                                check_faces=True,
                            )
                        q_metrics = quality_cache[fid]
                    sc = compute_keeper_score(
                        width=m["width"],  # type: ignore[arg-type]
                        height=m["height"],  # type: ignore[arg-type]
                        size_bytes=int(m["size_bytes"]),  # type: ignore[arg-type]
                        extension=str(m["extension"]),
                        exif_datetime=m["exif_datetime"],  # type: ignore[arg-type]
                        gps_lat=m["gps_lat"],  # type: ignore[arg-type]
                        fs_mtime_utc=m["fs_mtime_utc"],  # type: ignore[arg-type]
                        rel_path=str(m["rel_path"]),
                        filename=str(m["filename"]),
                        category=str(m.get("category") or ""),
                        is_screenshot=bool(int(m.get("is_screenshot") or 0)),  # type: ignore[arg-type]
                        camera_model=m.get("camera_model"),  # type: ignore[arg-type]
                        duration_ms=m.get("duration_ms"),  # type: ignore[arg-type]
                        video_bitrate_kbps=m.get("video_bitrate_kbps"),  # type: ignore[arg-type]
                        learned_ext_boost=ext_boost,
                        learned_folder_boost=folder_boost,
                        quality_metrics=q_metrics,
                    )
                    q_summary = q_metrics.summary_text if q_metrics is not None else None
                    scored[fid] = (sc, q_summary)
                # One master per component; deterministic tie-break: lowest file_id.
                master_id = max(comp_members, key=lambda fid: (scored[fid][0], -fid))
                conn.executemany(
                    "UPDATE files SET is_keeper = ?, keeper_score = ?, "
                    "quality_summary = COALESCE(?, quality_summary) WHERE file_id = ?",
                    [
                        (1 if fid == master_id else 0, scored[fid][0], scored[fid][1], fid)
                        for fid in comp_members
                    ],
                )
                # Accounting: each quarantined file counted once, under the
                # highest group_id in the component that contains it.
                accounting: dict[int, int] = {gid: 0 for gid in gids}
                for fid in comp_members:
                    if fid == master_id:
                        continue
                    owner = max(gid for gid in gids if fid in members[gid])
                    accounting[owner] += int(files[fid]["size_bytes"])  # type: ignore[arg-type]
                for gid in gids:
                    group_keeper = max(
                        members[gid], key=lambda fid: (scored[fid][0], -fid)
                    )
                    conn.execute(
                        "UPDATE duplicate_groups SET keeper_file_id = ?, "
                        "reclaimable_bytes = ?, file_count = ? WHERE group_id = ?",
                        (group_keeper, accounting[gid], len(members[gid]), gid),
                    )
                    updated_groups += 1

        self._sync_run_reclaimable(run_id, None)
        return updated_groups

    def get_duplicate_inspector_groups(self, run_id: int) -> list[dict[str, object]]:
        """Complete duplicate-inspector preview data for the UI (back-end only).

        One dict per duplicate group, ordered by group_id, with members
        ordered master-first, then keeper_score descending, then file_id —
        fully deterministic. Each member carries everything a preview card
        needs: paths, size, dimensions, similarity, master flags, keeper
        score/reason, sharpness, EXIF fields, whether it will be quarantined
        (is_keeper = 0) and its quarantine destination (the dry-run plan's
        destination when a plan exists, otherwise the destination the
        TransactionManager will compute). ``component_master_file_id`` is
        the single surviving keeper across overlapping exact+visual groups
        when there is exactly one; a group master that is not the component
        master will still be quarantined in favour of that survivor, and
        ``will_quarantine`` says so honestly.
        """
        run = self._runs.get_run(run_id)
        if run is None:
            return []
        root_path = run.root_path
        recovery_root = run.recovery_root or os.path.join(
            root_path, QUARANTINE_DIR_NAME, f"Run_{run_id}"
        )
        with self._db.read_cursor() as cur:
            g_rows = cur.execute(
                "SELECT group_id, match_type, match_reason, similarity_score, "
                "keeper_file_id, file_count, reclaimable_bytes "
                "FROM duplicate_groups WHERE run_id = ? ORDER BY group_id",
                (run_id,),
            ).fetchall()
            f_rows = cur.execute(
                """
                SELECT file_id, rel_path, filename, extension, category, is_screenshot,
                       size_bytes, width, height, duration_ms, video_bitrate_kbps,
                       exif_datetime, resolved_datetime, gps_lat, camera_model,
                       is_keeper, keeper_score, quality_summary, sharpness_score,
                       dup_group_id
                FROM files
                WHERE run_id = ?
                  AND (dup_group_id IS NOT NULL
                       OR file_id IN (SELECT keeper_file_id FROM duplicate_groups
                                      WHERE run_id = ?))
                """,
                (run_id, run_id),
            ).fetchall()
            plan_rows = cur.execute(
                "SELECT file_id, dst_path FROM plan_items "
                "WHERE run_id = ? AND action_type = 'QUARANTINE'",
                (run_id,),
            ).fetchall()
        planned_dst = {int(r["file_id"]): str(r["dst_path"]) for r in plan_rows}
        files: dict[int, dict[str, object]] = {int(f["file_id"]): dict(f) for f in f_rows}
        members: dict[int, list[int]] = {}
        for g in g_rows:
            gid = int(g["group_id"])
            mids = {
                fid for fid, f in files.items()
                if f.get("dup_group_id") is not None and int(f["dup_group_id"]) == gid  # type: ignore[arg-type]
            }
            keeper = g["keeper_file_id"]
            if keeper is not None and int(keeper) in files:
                mids.add(int(keeper))
            members[gid] = sorted(mids)

        # Component survivor across overlapping groups.
        uf = _UnionFind(sorted(members)) if members else None
        component_master: dict[int, int | None] = {}
        if uf is not None:
            first_group_of: dict[int, int] = {}
            for gid in sorted(members):
                for fid in members[gid]:
                    if fid in first_group_of:
                        uf.union(first_group_of[fid], gid)
                    else:
                        first_group_of[fid] = gid
            comp_groups: dict[int, list[int]] = defaultdict(list)
            for gid in sorted(members):
                comp_groups[uf.find(gid)].append(gid)
            for gids in comp_groups.values():
                comp_members = {fid for gid in gids for fid in members[gid]}
                survivors = [
                    fid for fid in comp_members
                    if int(files[fid].get("is_keeper") or 0) == 1  # type: ignore[arg-type]
                ]
                master = survivors[0] if len(survivors) == 1 else None
                for gid in gids:
                    component_master[gid] = master

        result: list[dict[str, object]] = []
        for g in g_rows:
            gid = int(g["group_id"])
            keeper_id = int(g["keeper_file_id"]) if g["keeper_file_id"] is not None else None
            comp_master = component_master.get(gid) or keeper_id
            member_dicts: list[dict[str, object]] = []
            for fid in members[gid]:
                f = files[fid]
                rel_path = str(f["rel_path"])
                will_quarantine = int(f.get("is_keeper") or 0) == 0  # type: ignore[arg-type]
                quarantine_destination: str | None = None
                if will_quarantine:
                    quarantine_destination = planned_dst.get(fid) or os.path.join(
                        recovery_root, sanitize_rel_path(rel_path)
                    )
                member_dicts.append({
                    "file_id": fid,
                    "filename": str(f["filename"]),
                    "rel_path": rel_path,
                    "full_path": join_rel_path(root_path, rel_path),
                    "extension": str(f["extension"]),
                    "category": str(f["category"]),
                    "is_screenshot": bool(int(f.get("is_screenshot") or 0)),  # type: ignore[arg-type]
                    "size_bytes": int(f["size_bytes"]),  # type: ignore[arg-type]
                    "width": f.get("width"),
                    "height": f.get("height"),
                    "duration_ms": f.get("duration_ms"),
                    "video_bitrate_kbps": f.get("video_bitrate_kbps"),
                    "exif_datetime": f.get("exif_datetime"),
                    "resolved_datetime": f.get("resolved_datetime"),
                    "gps_lat": f.get("gps_lat"),
                    "camera_model": f.get("camera_model"),
                    "keeper_score": f.get("keeper_score"),
                    "sharpness_score": f.get("sharpness_score"),
                    "quality_summary": f.get("quality_summary"),
                    "keeper_reason": explain_keeper_choice(f),
                    "similarity_score": float(g["similarity_score"]),
                    "is_master": fid == keeper_id,
                    "is_component_master": fid == comp_master,
                    "will_quarantine": will_quarantine,
                    "quarantine_destination": quarantine_destination,
                })
            member_dicts.sort(
                key=lambda m: (
                    0 if m["is_master"] else 1,
                    -(float(m["keeper_score"]) if m["keeper_score"] is not None else float("-inf")),
                    int(m["file_id"]),  # type: ignore[arg-type]
                )
            )
            result.append({
                "group_id": gid,
                "match_type": str(g["match_type"]),
                "match_reason": g["match_reason"],
                "similarity_score": float(g["similarity_score"]),
                "keeper_file_id": keeper_id,
                "component_master_file_id": comp_master,
                "file_count": len(member_dicts),
                "reclaimable_bytes": int(g["reclaimable_bytes"]),
                "quarantine_bytes": sum(
                    int(m["size_bytes"]) for m in member_dicts if m["will_quarantine"]  # type: ignore[arg-type]
                ),
                "members": member_dicts,
            })
        return result

    def verify_group_with_cloud_vision(
        self,
        run_id: int,
        group_id: int,
        *,
        timeout_seconds: float = 15.0,
    ) -> tuple[bool, str]:
        """Optional opt-in Cloud Vision Escalation (Gemini multimodal) for borderline clusters.

        Never runs automatically; only invoked when explicitly enabled by the user.
        """
        if not self._settings.enable_cloud_vision_escalation or not self._settings.gemini_api_key.strip():
            return False, "Cloud Vision Escalation is disabled (enable it in Settings with a Gemini API key)."
        if not (HAS_PILLOW and Image is not None and ImageOps is not None):
            return False, "Pillow is required for thumbnail encoding."

        run = self._runs.get_run(run_id)
        if run is None:
            return False, "Run not found."

        with self._db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT rel_path, filename FROM files WHERE run_id = ? AND dup_group_id = ? LIMIT 4",
                (run_id, group_id),
            ).fetchall()

        parts: list[dict[str, object]] = [
            {
                "text": (
                    "Compare these images. Reply in one short line starting with either "
                    "'SAME_SUBJECT:' or 'DISTINCT:' followed by a concise 3-6 word reason "
                    "(e.g., 'SAME_SUBJECT: Cropped burst of same harbor' or 'DISTINCT: Different people and places')."
                )
            }
        ]
        encoded_cnt = 0
        for r in rows:
            full = join_rel_path(run.root_path, str(r["rel_path"]))
            try:
                with Image.open(to_long_path(full)) as raw:
                    thumb = ImageOps.exif_transpose(raw).convert("RGB")
                    thumb.thumbnail((384, 384), Image.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    thumb.save(buf, format="JPEG", quality=78)
                    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
                    encoded_cnt += 1
            except Exception:
                continue

        if encoded_cnt < 2:
            return False, "Need at least 2 decodable images in this cluster for Cloud Vision verification."

        model_clean = re.sub(r"[^a-zA-Z0-9._-]", "", self._settings.gemini_model) or "gemini-2.5-flash"
        # Build 4 security fix: the API key is sent as the x-goog-api-key
        # header, never as a URL query parameter — keys in URLs can land
        # in server/proxy logs. (Previously the key was appended to the
        # request URL as a query parameter.)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_clean}:generateContent"
        )
        if not url.startswith("https://generativelanguage.googleapis.com/"):
            return False, "Blocked non-HTTPS or unauthorized Cloud Vision endpoint."
        payload = json.dumps({"contents": [{"parts": parts}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._settings.gemini_api_key.strip(),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            verdict = data["candidates"][0]["content"]["parts"][0]["text"].strip().splitlines()[0][:72]
            badge = f"☁ {verdict}"
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE duplicate_groups SET match_reason = ? WHERE run_id = ? AND group_id = ?",
                    (badge, run_id, group_id),
                )
            return True, badge
        except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
            return False, f"Cloud Vision unavailable (fell back to local): {redact_secrets(str(exc))}"

    def _sync_run_reclaimable(self, run_id: int, threshold: float | None) -> None:
        # File-based total (Phase B, 2026-12-15): the bytes that will
        # actually be quarantined. Summing per-group reclaimable_bytes
        # double-counts a file that is a non-master in two overlapping
        # groups and misses a group master quarantined in favour of an
        # overlapping group's survivor.
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM files "
                "WHERE run_id = ? AND is_keeper = 0 AND dup_group_id IS NOT NULL",
                (run_id,),
            ).fetchone()
            total = int(row["total"])
            if threshold is not None:
                conn.execute(
                    "UPDATE scan_runs SET reclaimable_bytes = ?, similarity_threshold = ? WHERE run_id = ?",
                    (total, threshold, run_id),
                )
            else:
                conn.execute(
                    "UPDATE scan_runs SET reclaimable_bytes = ? WHERE run_id = ?",
                    (total, run_id),
                )

    def _flush_partial_hashes(self, updates: list[tuple[bytes, int]]) -> None:
        with self._db.transaction() as conn:
            conn.executemany("UPDATE files SET partial_blake3 = ? WHERE file_id = ?", updates)

    def _flush_full_hashes(self, updates: list[tuple[bytes, int]]) -> None:
        with self._db.transaction() as conn:
            conn.executemany("UPDATE files SET blake3_hash = ? WHERE file_id = ?", updates)

    def _flush_pixel_hashes(self, updates: list[tuple[bytes, int]]) -> None:
        with self._db.transaction() as conn:
            conn.executemany("UPDATE files SET pixel_blake3 = ? WHERE file_id = ?", updates)

    def _flush_visual_fingerprints(
        self,
        img_updates: list[tuple[int, int, int, int, int, int, int]],
        vid_updates: list[tuple[int, int, int, int, int, int, bytes, int]],
    ) -> None:
        with self._db.transaction() as conn:
            if img_updates:
                conn.executemany(
                    "UPDATE files SET phash = ?, dhash = ?, width = ?, height = ?, "
                    "dhash_rot90 = ?, dhash_rot270 = ? WHERE file_id = ?",
                    img_updates,
                )
            if vid_updates:
                conn.executemany(
                    """
                    UPDATE files
                    SET phash = ?, dhash = ?, width = ?, height = ?,
                        duration_ms = ?, video_bitrate_kbps = ?, video_kf_hashes = ?
                    WHERE file_id = ?
                    """,
                    vid_updates,
                )
