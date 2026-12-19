"""Pillar 4: Persistent Local Face / People Index & Video Keyframe Sampler.

- Phase 2 (Master Plan): InsightFace buffalo_l (SCRFD det_10g +
  ArcFace w600k_r50, 512-d) is the primary face engine
  (``workers/face_embedder.py``, lazy, on-device only). The previous
  YuNet + 128-D SFace path (with Haar/local-descriptor fallback)
  remains as a fallback when InsightFace models/runtime are absent.
- Samples representative keyframes from `.mp4`/`.mov` videos so videos participate in People
  detection, QR detection, and cultural scene classification alongside photos.
- Persists Master Plan `persons`/`faces` plus the legacy
  `people_profiles`/`face_sightings` (kept in sync, same person_id)
  in SQLite WAL so named family members persist across runs.
- Clustering is deterministic logic: assign to the best existing
  prototype at cosine >= threshold (InsightFace 0.45 per Master Plan
  Stage 1; SFace 0.38; fallback descriptor 0.82), ties broken by
  lowest person_id, prototypes updated as a capped running mean.
  Embeddings only ever match within the same model_tag.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from mitodam.config import FileCategory
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository, utc_now_iso
from mitodam.platform.win32_paths import to_long_path
from mitodam.workers.face_embedder import (
    PERSON_MATCH_COSINE_THRESHOLD,
    InsightFaceEngine,
    load_rgb_for_faces,
)

try:
    import cv2  # type: ignore[import-untyped]
    HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    HAS_OPENCV = False

SFACE_MATCH_COSINE_THRESHOLD = 0.38
FALLBACK_MATCH_COSINE_THRESHOLD = 0.82
VIDEO_SAMPLE_ANCHORS = (0.18, 0.50, 0.82)


@dataclass(slots=True)
class PersonProfile:
    person_id: int
    display_name: str
    is_user_named: bool
    sightings_count: int
    first_seen_utc: str | None
    last_seen_utc: str | None
    cover_rel_path: str | None


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if n > 1e-8 else arr


def sample_video_keyframes_bgr(
    path: str | Path,
    *,
    anchors: Sequence[float] = VIDEO_SAMPLE_ANCHORS,
    max_dim: int = 720,
) -> list[np.ndarray]:
    """Extract representative BGR keyframes from `.mp4`/`.mov`/video files in milliseconds."""
    if not (HAS_OPENCV and cv2 is not None):
        return []
    raw_path = os.fspath(path)
    first_path = raw_path if len(raw_path) < 248 else to_long_path(raw_path)
    cap = cv2.VideoCapture(first_path)
    if not cap.isOpened():
        cap.release()
        alt = to_long_path(raw_path) if first_path == raw_path else raw_path
        cap = cv2.VideoCapture(alt)
        if not cap.isOpened():
            return []

    frames: list[np.ndarray] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        indices = (
            sorted({max(0, min(total_frames - 1, int(total_frames * a))) for a in anchors})
            if total_frames > 1
            else [0]
        )
        for idx in indices:
            if total_frames > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None or bgr.size == 0:
                continue
            h, w = bgr.shape[:2]
            scale = min(1.0, float(max_dim) / max(1, w, h))
            if scale < 1.0:
                bgr = cv2.resize(
                    bgr,
                    (max(32, int(w * scale)), max(32, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(bgr)
    except Exception:
        pass
    finally:
        cap.release()
    return frames


def _compute_crop_fallback_128d(bgr_crop: np.ndarray) -> np.ndarray:
    """Compute a deterministic 128-D L2-normalized facial crop descriptor if SFace ONNX is absent."""
    assert cv2 is not None
    patch = cv2.resize(bgr_crop, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = ((np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi) * 8.0).astype(np.int32) % 8

    # 3x3 spatial grid x 8 orientation bins = 72 dims + LAB histograms (56 dims) = 128 dims
    hog_parts: list[float] = []
    for ry in range(3):
        y0, y1 = (ry * 64) // 3, ((ry + 1) * 64) // 3
        for rx in range(3):
            x0, x1 = (rx * 64) // 3, ((rx + 1) * 64) // 3
            cell_h = np.bincount(ang[y0:y1, x0:x1].ravel(), weights=mag[y0:y1, x0:x1].ravel(), minlength=8)
            hog_parts.extend(cell_h.tolist())

    l_h, _ = np.histogram(lab[:, :, 0], bins=16, range=(0, 256))
    a_h, _ = np.histogram(lab[:, :, 1], bins=20, range=(0, 256))
    b_h, _ = np.histogram(lab[:, :, 2], bins=20, range=(0, 256))
    vec = np.concatenate([
        _l2_norm(np.asarray(hog_parts, dtype=np.float32)) * 0.65,
        _l2_norm(np.concatenate([l_h, a_h, b_h]).astype(np.float32)) * 0.35,
    ])
    return _l2_norm(vec)


class PeopleIndexEngine:
    """Local neural face detector & persistent cross-run SQLite People identity index."""

    def __init__(
        self,
        db: DatabaseManager,
        models_dir: str | Path | None = None,
        face_engine: InsightFaceEngine | None = None,
    ) -> None:
        self._db = db
        self._runs = ScanRunRepository(db)
        if models_dir:
            self._models_dir = Path(models_dir)
        else:
            from mitodam.asset_paths import models_dir as _bundled_models_dir

            self._models_dir = _bundled_models_dir()
        # Phase 2 primary engine; probe-only construction, injectable.
        self._face_engine = (
            face_engine
            if face_engine is not None
            else InsightFaceEngine(models_dir=self._models_dir / "insightface_buffalo_l")
        )
        self._yunet = None
        self._sface = None
        self._haar = None
        self._initialized = False

    @property
    def face_engine(self) -> InsightFaceEngine:
        return self._face_engine

    def _ensure_models(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if not (HAS_OPENCV and cv2 is not None):
            return

        yunet_path = self._models_dir / "face_detection_yunet_2023mar.onnx"
        sface_path = self._models_dir / "face_recognition_sface_2021dec.onnx"
        if yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (320, 320), score_threshold=0.68, nms_threshold=0.35, top_k=50
                )
            except Exception:
                self._yunet = None

        if sface_path.is_file() and hasattr(cv2, "FaceRecognizerSF"):
            try:
                self._sface = cv2.FaceRecognizerSF.create(str(sface_path), "")
            except Exception:
                self._sface = None

        if self._yunet is None:
            try:
                haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
                if haar_dir:
                    xml = Path(haar_dir) / "haarcascade_frontalface_default.xml"
                    if xml.is_file():
                        clf = cv2.CascadeClassifier(str(xml))
                        if not clf.empty():
                            self._haar = clf
            except Exception:
                self._haar = None

    @property
    def is_available(self) -> bool:
        if self._face_engine.is_available:
            return True
        self._ensure_models()
        return self._yunet is not None or self._haar is not None

    def detect_and_embed_bgr(self, bgr: np.ndarray) -> list[tuple[list[float], float, np.ndarray]]:
        """Return `[(bbox_xywh, confidence, unit_128d_embedding), ...]` for faces in a BGR frame."""
        self._ensure_models()
        if cv2 is None or bgr is None or bgr.size == 0:
            return []

        h, w = bgr.shape[:2]
        if h < 36 or w < 36:
            return []

        scale = min(1.0, 640.0 / max(w, h))
        work = (
            cv2.resize(bgr, (max(36, int(w * scale)), max(36, int(h * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else bgr
        )
        wh, ww = work.shape[:2]
        results: list[tuple[list[float], float, np.ndarray]] = []

        if self._yunet is not None:
            self._yunet.setInputSize((ww, wh))
            _ok, faces = self._yunet.detect(work)
            if faces is None or len(faces) == 0:
                return []
            for row in faces:
                fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                score = float(row[-1])
                orig_fw, orig_fh = fw / scale, fh / scale
                if score < 0.68 or orig_fw < 32.0 or orig_fh < 32.0:
                    continue
                if self._sface is not None:
                    aligned = self._sface.alignCrop(work, row)
                    feat = self._sface.feature(aligned)
                    vec = _l2_norm(feat)
                else:
                    x0, y0 = max(0, int(fx)), max(0, int(fy))
                    x1, y1 = min(ww, int(fx + fw)), min(wh, int(fy + fh))
                    if x1 - x0 < 16 or y1 - y0 < 16:
                        continue
                    vec = _compute_crop_fallback_128d(work[y0:y1, x0:x1])
                results.append(([round(fx / scale, 1), round(fy / scale, 1), round(orig_fw, 1), round(orig_fh, 1)], round(score, 4), vec))
            return results

        if self._haar is not None:
            gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
            boxes = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(32, 32))
            if boxes is None:
                return []
            for x, y, bw, bh in boxes:
                crop = work[int(y) : int(y + bh), int(x) : int(x + bw)]
                if crop.size == 0:
                    continue
                vec = _compute_crop_fallback_128d(crop)
                results.append(([round(x / scale, 1), round(y / scale, 1), round(bw / scale, 1), round(bh / scale, 1)], 0.80, vec))
        return results

    def _insightface_detections_rgb(self, rgb: np.ndarray, *, is_video: bool) -> list[dict] | None:
        """InsightFace detections as record dicts; None = engine unavailable."""
        dets = self._face_engine.detect_rgb(rgb)
        if dets is None:
            return None
        return [
            {
                "bbox": [float(v) for v in d.bbox_xywh],
                "confidence": float(d.det_score),
                "embedding": d.embedding,
                "is_video_frame": is_video,
                "landmarks": [[float(x), float(y)] for x, y in d.landmarks],
                "eyes_open_score": d.eyes_open_score,
                "model_tag": self._face_engine.model_tag,
            }
            for d in dets
        ]

    def detect_and_embed_file(
        self,
        path: str | Path,
        *,
        is_video: bool = False,
    ) -> list[dict]:
        """Detect faces in an image or across sampled video keyframes.

        Phase 2: InsightFace buffalo_l first (512-d ArcFace). Falls
        back to the legacy YuNet/SFace/Haar path only when InsightFace
        is unavailable. Returns detection dicts for
        ``record_file_detections``.
        """
        if is_video:
            seen_vecs: list[np.ndarray] = []
            vid_hits: list[dict] = []
            for frame_bgr in sample_video_keyframes_bgr(path):
                rgb = frame_bgr[:, :, ::-1].copy() if frame_bgr.ndim == 3 else frame_bgr
                hits = self._insightface_detections_rgb(rgb, is_video=True)
                if hits is None:
                    hits = [
                        {
                            "bbox": bbox,
                            "confidence": conf,
                            "embedding": vec,
                            "is_video_frame": True,
                            "landmarks": None,
                            "eyes_open_score": None,
                            "model_tag": "sface-128d" if self._sface is not None else "fallback-128d",
                        }
                        for bbox, conf, vec in self.detect_and_embed_bgr(frame_bgr)
                    ]
                for hit in hits:
                    vec = _l2_norm(hit["embedding"])
                    # Deduplicate identical face across adjacent keyframes.
                    if any(float(np.dot(vec, prev)) >= 0.65 for prev in seen_vecs):
                        continue
                    seen_vecs.append(vec)
                    vid_hits.append(hit)
            return vid_hits

        rgb = load_rgb_for_faces(path)
        if rgb is not None:
            hits = self._insightface_detections_rgb(rgb, is_video=False)
            if hits is not None:
                return hits
        if not (HAS_OPENCV and cv2 is not None):
            return []
        try:
            data = np.fromfile(to_long_path(path), dtype=np.uint8)
            if data.size == 0:
                return []
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return []
            return [
                {
                    "bbox": bbox,
                    "confidence": conf,
                    "embedding": vec,
                    "is_video_frame": False,
                    "landmarks": None,
                    "eyes_open_score": None,
                    "model_tag": "sface-128d" if self._sface is not None else "fallback-128d",
                }
                for bbox, conf, vec in self.detect_and_embed_bgr(bgr)
            ]
        except Exception:
            return []

    @staticmethod
    def _normalize_detection(det) -> dict:
        """Accept Phase 2 dicts and legacy (bbox, conf, vec, is_video) tuples."""
        if isinstance(det, dict):
            return det
        bbox, conf, vec, is_vid = det
        return {
            "bbox": bbox,
            "confidence": conf,
            "embedding": vec,
            "is_video_frame": bool(is_vid),
            "landmarks": None,
            "eyes_open_score": None,
            "model_tag": None,
        }

    @staticmethod
    def _match_threshold(model_tag: str | None) -> float:
        if model_tag and model_tag.startswith("insightface"):
            return PERSON_MATCH_COSINE_THRESHOLD  # 0.45, Master Plan Stage 1
        if model_tag and model_tag.startswith("sface"):
            return SFACE_MATCH_COSINE_THRESHOLD
        return FALLBACK_MATCH_COSINE_THRESHOLD

    def record_file_detections(
        self,
        *,
        run_id: int,
        file_id: int,
        rel_path: str,
        resolved_datetime: str | None,
        detections: Sequence,
    ) -> list[int]:
        """Cluster face embeddings into persistent persons & store faces.

        Deterministic: best prototype cosine wins (ties -> lowest
        person_id), threshold per model, embeddings only match within
        the same model_tag (legacy untagged profiles match only
        untagged/legacy detections of the same dimension). Writes
        Master Plan persons/faces and legacy people_profiles/
        face_sightings in sync with identical person_ids.
        """
        if not detections:
            return []
        normalized = [self._normalize_detection(d) for d in detections]
        now = utc_now_iso()
        matched_person_ids: list[int] = []

        with self._db.transaction() as conn:
            conn.execute("DELETE FROM face_sightings WHERE run_id = ? AND file_id = ?", (run_id, file_id))
            conn.execute("DELETE FROM faces WHERE run_id = ? AND file_id = ?", (run_id, file_id))
            prof_rows = conn.execute(
                "SELECT person_id, display_name, is_user_named, prototype_embedding, model_tag, "
                "sightings_count, first_seen_utc, last_seen_utc FROM people_profiles ORDER BY person_id ASC"
            ).fetchall()
            profiles = [
                {
                    "person_id": int(pr["person_id"]),
                    "is_user_named": bool(int(pr["is_user_named"] or 0)),
                    "vec": _l2_norm(np.frombuffer(pr["prototype_embedding"], dtype=np.float32).copy()),
                    "model_tag": pr["model_tag"],
                    "count": int(pr["sightings_count"] or 0),
                    "first_utc": pr["first_seen_utc"],
                    "last_utc": pr["last_seen_utc"],
                }
                for pr in prof_rows
            ]

            for det in normalized:
                u_vec = _l2_norm(det["embedding"])
                model_tag = det.get("model_tag")
                match_thresh = self._match_threshold(model_tag)
                best_pid: int | None = None
                best_sim = -1.0
                best_prof: dict | None = None

                for prof in profiles:
                    # Never cluster across face models.
                    if (prof["model_tag"] or None) != (model_tag or None):
                        continue
                    pvec = prof["vec"]
                    if pvec.size != u_vec.size:
                        continue
                    sim = float(np.dot(u_vec, pvec))
                    if sim > best_sim:  # strict: lowest person_id wins ties
                        best_sim = sim
                        best_pid = int(prof["person_id"])
                        best_prof = prof

                if best_pid is not None and best_prof is not None and best_sim >= match_thresh:
                    old_cnt = int(best_prof["count"])
                    new_cnt = old_cnt + 1
                    updated_proto = _l2_norm((best_prof["vec"] * min(old_cnt, 20)) + u_vec)
                    best_prof["vec"] = updated_proto
                    best_prof["count"] = new_cnt
                    f_utc = str(best_prof["first_utc"] or resolved_datetime or "")
                    l_utc = str(best_prof["last_utc"] or resolved_datetime or "")
                    if resolved_datetime:
                        if not f_utc or resolved_datetime < f_utc:
                            f_utc = resolved_datetime
                        if not l_utc or resolved_datetime > l_utc:
                            l_utc = resolved_datetime
                    best_prof["first_utc"] = f_utc or None
                    best_prof["last_utc"] = l_utc or None
                    conn.execute(
                        """
                        UPDATE people_profiles
                        SET prototype_embedding = ?, sightings_count = ?, first_seen_utc = ?, last_seen_utc = ?
                        WHERE person_id = ?
                        """,
                        (updated_proto.tobytes(), new_cnt, best_prof["first_utc"], best_prof["last_utc"], best_pid),
                    )
                    conn.execute(
                        """
                        INSERT INTO persons (
                            person_id, display_name, is_user_named, prototype_embedding, model_tag,
                            sightings_count, first_seen_utc, last_seen_utc, cover_rel_path, created_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(person_id) DO UPDATE SET
                            prototype_embedding = excluded.prototype_embedding,
                            sightings_count = excluded.sightings_count,
                            first_seen_utc = excluded.first_seen_utc,
                            last_seen_utc = excluded.last_seen_utc
                        """,
                        (
                            best_pid,
                            conn.execute(
                                "SELECT display_name FROM people_profiles WHERE person_id = ?", (best_pid,)
                            ).fetchone()[0],
                            1 if best_prof["is_user_named"] else 0,
                            updated_proto.tobytes(),
                            model_tag or "legacy-128d",
                            new_cnt,
                            best_prof["first_utc"],
                            best_prof["last_utc"],
                            rel_path,
                            now,
                        ),
                    )
                    person_id = best_pid
                else:
                    next_num = len(profiles) + 1
                    cur = conn.execute(
                        """
                        INSERT INTO people_profiles (
                            display_name, is_user_named, prototype_embedding, model_tag, sightings_count,
                            first_seen_utc, last_seen_utc, cover_rel_path, created_utc
                        ) VALUES (?, 0, ?, ?, 1, ?, ?, ?, ?)
                        """,
                        (f"Person #{next_num}", u_vec.tobytes(), model_tag, resolved_datetime, resolved_datetime, rel_path, now),
                    )
                    person_id = int(cur.lastrowid)
                    conn.execute(
                        """
                        INSERT INTO persons (
                            person_id, display_name, is_user_named, prototype_embedding, model_tag,
                            sightings_count, first_seen_utc, last_seen_utc, cover_rel_path, created_utc
                        ) VALUES (?, ?, 0, ?, ?, 1, ?, ?, ?, ?)
                        """,
                        (
                            person_id,
                            f"Person #{next_num}",
                            u_vec.tobytes(),
                            model_tag or "legacy-128d",
                            resolved_datetime,
                            resolved_datetime,
                            rel_path,
                            now,
                        ),
                    )
                    profiles.append({
                        "person_id": person_id,
                        "is_user_named": False,
                        "vec": u_vec,
                        "model_tag": model_tag,
                        "count": 1,
                        "first_utc": resolved_datetime,
                        "last_utc": resolved_datetime,
                    })

                bbox_json = json.dumps(det["bbox"])
                landmarks_json = json.dumps(det["landmarks"]) if det.get("landmarks") else None
                conn.execute(
                    """
                    INSERT INTO face_sightings (
                        run_id, file_id, person_id, bbox_json, confidence, face_embedding,
                        model_tag, landmarks_json, eyes_open_score, is_video_frame
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id, file_id, person_id, bbox_json, float(det["confidence"]),
                        u_vec.tobytes(), model_tag, landmarks_json,
                        det.get("eyes_open_score"), 1 if det.get("is_video_frame") else 0,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO faces (
                        run_id, file_id, person_id, bbox_json, landmarks_json, det_score,
                        arcface_vec, model_tag, eyes_open_score, is_video_frame, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id, file_id, person_id, bbox_json, landmarks_json,
                        float(det["confidence"]), u_vec.tobytes(),
                        model_tag or "legacy-128d", det.get("eyes_open_score"),
                        1 if det.get("is_video_frame") else 0, now,
                    ),
                )
                matched_person_ids.append(person_id)

        return matched_person_ids

    def label_person(self, person_id: int, display_name: str) -> None:
        """Assign a persistent human name (e.g. 'Grandma', 'Rohan') remembered across all future runs."""
        clean = display_name.strip()[:64]
        if not clean:
            raise ValueError("Person display_name cannot be empty.")
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE people_profiles SET display_name = ?, is_user_named = 1 WHERE person_id = ?",
                (clean, person_id),
            )
            conn.execute(
                "UPDATE persons SET display_name = ?, is_user_named = 1 WHERE person_id = ?",
                (clean, person_id),
            )

    def list_people_profiles(self) -> list[PersonProfile]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT person_id, display_name, is_user_named, sightings_count,
                       first_seen_utc, last_seen_utc, cover_rel_path
                FROM people_profiles
                ORDER BY is_user_named DESC, sightings_count DESC, person_id ASC
                """
            ).fetchall()
        return [
            PersonProfile(
                person_id=int(r["person_id"]),
                display_name=str(r["display_name"]),
                is_user_named=bool(int(r["is_user_named"] or 0)),
                sightings_count=int(r["sightings_count"] or 0),
                first_seen_utc=r["first_seen_utc"],
                last_seen_utc=r["last_seen_utc"],
                cover_rel_path=r["cover_rel_path"],
            )
            for r in rows
        ]
