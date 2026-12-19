"""Phase 2 (Master Plan): InsightFace People + passport face gate +
sharpness + DINOv3 gating.

Sandbox has no real faces, so clustering/storage logic is tested with
synthetic embeddings; the real InsightFace/DINOv3 models are exercised
for lazy loading + shape/determinism only. Clustering quality on real
photos needs the user's library (uncalibrated thresholds).
"""

from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pytest

from mitodam.core.people_index import PeopleIndexEngine
from mitodam.core.photo_quality import laplacian_variance, sharpness_score_rgb
from mitodam.core.two_signal import VerdictStatus, evaluate_two_signal
from mitodam.core.winrt_ocr import OcrResult
from mitodam.db.connection import DatabaseManager
from mitodam.workers.dinov3_embedder import (
    Dinov3Embedder,
    aspect_ratios_match,
    evaluate_near_duplicate,
    is_candidate_pair,
)
from mitodam.workers.face_embedder import (
    InsightFaceEngine,
    decode_scrfd_outputs,
    estimate_similarity_transform,
)
from mitodam.workers.siglip_embedder import AnchorScores


def _scores(**kw: float) -> AnchorScores:
    probs = {label: 0.0 for label in (
        "receipt_invoice", "passport_id", "handwriting", "illustration",
        "screenshot", "photo_camera",
    )}
    probs.update(kw)
    return AnchorScores(cosines={k: 0.0 for k in probs}, probabilities=probs)


def _db_with_files(tmp_path, n: int = 4):
    db = DatabaseManager(tmp_path / "phase2.db")
    db.initialize()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO volumes (serial_number, drive_letter, filesystem, total_bytes, free_bytes, last_seen_utc)"
            " VALUES ('TEST', 'C:', 'NTFS', 1000, 500, '2026-12-14T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO scan_runs (volume_id, root_path, status, started_utc, updated_utc)"
            " VALUES (1, '/x', 'completed', '2026-12-14T00:00:00Z', '2026-12-14T00:00:00Z')"
        )
        run_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        file_ids = []
        for i in range(n):
            conn.execute(
                "INSERT INTO files (run_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes) "
                "VALUES (?, ?, '', ?, '.jpg', 'PHOTO', 1000)",
                (run_id, f"IMG_{i}.jpg", f"IMG_{i}.jpg"),
            )
            file_ids.append(int(conn.execute("SELECT last_insert_rowid()").fetchone()[0]))
    return db, run_id, file_ids


def _unit(dim: int, idx: int, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = np.zeros(dim, dtype=np.float32)
    vec[idx] = 1.0
    if jitter:
        vec = vec + jitter * rng.standard_normal(dim).astype(np.float32)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def _det(vec: np.ndarray, model_tag: str = "insightface-buffalo-l-arcface512") -> dict:
    return {
        "bbox": [10.0, 10.0, 80.0, 80.0],
        "confidence": 0.95,
        "embedding": vec,
        "is_video_frame": False,
        "landmarks": [[30.0, 40.0], [60.0, 40.0], [45.0, 55.0], [35.0, 70.0], [55.0, 70.0]],
        "eyes_open_score": 0.9,
        "model_tag": model_tag,
    }


# --- People clustering / storage -------------------------------------


def test_people_clustering_threshold_and_stability(tmp_path) -> None:
    db, run_id, fids = _db_with_files(tmp_path)
    eng = PeopleIndexEngine(db)
    a1 = eng.record_file_detections(
        run_id=run_id, file_id=fids[0], rel_path="IMG_0.jpg",
        resolved_datetime="2026-01-01T00:00:00Z",
        detections=[_det(_unit(512, 0))],
    )
    # Near-identical embedding (cos ~0.99) joins the same person.
    a2 = eng.record_file_detections(
        run_id=run_id, file_id=fids[1], rel_path="IMG_1.jpg",
        resolved_datetime="2026-01-02T00:00:00Z",
        detections=[_det(_unit(512, 0, jitter=0.02, seed=1))],
    )
    # Orthogonal embedding (cos 0 < 0.45) is a different person.
    b = eng.record_file_detections(
        run_id=run_id, file_id=fids[2], rel_path="IMG_2.jpg",
        resolved_datetime="2026-01-03T00:00:00Z",
        detections=[_det(_unit(512, 1))],
    )
    assert a1 == a2 and b != a1
    # Re-recording the same file replaces, never duplicates, sightings.
    eng.record_file_detections(
        run_id=run_id, file_id=fids[1], rel_path="IMG_1.jpg",
        resolved_datetime="2026-01-02T00:00:00Z",
        detections=[_det(_unit(512, 0, jitter=0.02, seed=1))],
    )
    with db.read_cursor() as cur:
        faces = cur.execute("SELECT person_id, model_tag, eyes_open_score, landmarks_json FROM faces ORDER BY face_id").fetchall()
        persons = cur.execute("SELECT person_id, sightings_count, model_tag FROM persons ORDER BY person_id").fetchall()
        legacy = cur.execute("SELECT COUNT(*) FROM face_sightings").fetchone()[0]
    assert len(faces) == 3 and legacy == 3  # dual-write in sync
    assert all(f["model_tag"].startswith("insightface") for f in faces)
    assert all(f["eyes_open_score"] == pytest.approx(0.9) for f in faces)
    assert json.loads(faces[0]["landmarks_json"])[0] == [30.0, 40.0]
    assert len(persons) == 2
    # Naming persists to both tables.
    eng.label_person(a1[0], "Grandma")
    with db.read_cursor() as cur:
        assert cur.execute("SELECT display_name FROM persons WHERE person_id=?", (a1[0],)).fetchone()[0] == "Grandma"
        assert cur.execute("SELECT display_name FROM people_profiles WHERE person_id=?", (a1[0],)).fetchone()[0] == "Grandma"


def test_people_never_cluster_across_models(tmp_path) -> None:
    db, run_id, fids = _db_with_files(tmp_path)
    eng = PeopleIndexEngine(db)
    vec = _unit(512, 0)
    p1 = eng.record_file_detections(
        run_id=run_id, file_id=fids[0], rel_path="a.jpg", resolved_datetime=None,
        detections=[_det(vec, "insightface-buffalo-l-arcface512")],
    )
    # Identical vector, different model tag -> different person.
    p2 = eng.record_file_detections(
        run_id=run_id, file_id=fids[1], rel_path="b.jpg", resolved_datetime=None,
        detections=[_det(vec, "sface-128d")],
    )
    assert p1 != p2


def test_migration_on_pre_phase2_db(tmp_path) -> None:
    """A pre-Phase-2 DB (no faces/persons, no sharpness_score, no
    model_tag columns) gains them on initialize(), data preserved."""
    path = tmp_path / "old.db"
    db = DatabaseManager(path)
    db.initialize()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO volumes (serial_number, drive_letter, filesystem, total_bytes, free_bytes, last_seen_utc)"
            " VALUES ('TEST', 'C:', 'NTFS', 1000, 500, '2026-12-14T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO scan_runs (volume_id, root_path, status, started_utc, updated_utc)"
            " VALUES (1, '/x', 'completed', '2026-12-14T00:00:00Z', '2026-12-14T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO files (run_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes)"
            " VALUES (1, 'a.jpg', '', 'a.jpg', '.jpg', 'PHOTO', 10)"
        )
        # Roll back to the pre-Phase-2 shape.
        conn.execute("DROP TABLE faces")
        conn.execute("DROP TABLE persons")
        conn.execute("ALTER TABLE files DROP COLUMN sharpness_score")
        conn.execute("ALTER TABLE people_profiles DROP COLUMN model_tag")
        conn.execute("ALTER TABLE face_sightings DROP COLUMN model_tag")
        conn.execute("ALTER TABLE face_sightings DROP COLUMN landmarks_json")
        conn.execute("ALTER TABLE face_sightings DROP COLUMN eyes_open_score")

    db2 = DatabaseManager(path)
    db2.initialize()
    with db2.read_cursor() as cur:
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        file_cols = {r[1] for r in cur.execute("PRAGMA table_info(files)")}
        prof_cols = {r[1] for r in cur.execute("PRAGMA table_info(people_profiles)")}
        assert {"faces", "persons"} <= tables
        assert "sharpness_score" in file_cols
        assert "model_tag" in prof_cols
        assert cur.execute("SELECT rel_path FROM files WHERE file_id=1").fetchone()[0] == "a.jpg"


# --- Passport face gate ----------------------------------------------


def test_passport_face_gate() -> None:
    ocr = OcrResult(text="PASSPORT P<IND<<<<", word_count=2, mean_word_length=7.0)
    base = dict(ocr=ocr, ocr_attempted=True, has_camera_exif=False)
    one = evaluate_two_signal(_scores(passport_id=0.9), face_count=1, **base)
    assert one[0].status is VerdictStatus.CONFIRMED
    zero = evaluate_two_signal(_scores(passport_id=0.9), face_count=0, **base)
    assert zero[0].status is VerdictStatus.REJECTED
    group = evaluate_two_signal(_scores(passport_id=0.9), face_count=3, **base)
    assert group[0].status is VerdictStatus.REJECTED
    # Engine unavailable: never falsely confirm, even with OCR.
    unknown = evaluate_two_signal(_scores(passport_id=0.9), face_count=None, **base)
    assert unknown[0].status is VerdictStatus.AMBIGUOUS


# --- Sharpness --------------------------------------------------------


def test_sharpness_orders_sharp_above_blurred() -> None:
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    blurred = np.full((128, 128, 3), 128, dtype=np.uint8)
    # Box-blur the sharp image 8x8 for a realistic blurred variant.
    k = 8
    small = sharp.reshape(16, k, 16, k, 3).mean(axis=(1, 3))
    soft = np.repeat(np.repeat(small, k, axis=0), k, axis=1).astype(np.uint8)
    assert sharpness_score_rgb(sharp) > sharpness_score_rgb(soft) > 0
    assert sharpness_score_rgb(blurred) == 0.0
    assert laplacian_variance(np.zeros((4, 4))) == 0.0


# --- DINOv3 gating logic ----------------------------------------------


def test_dinov3_candidate_and_verdict_gating() -> None:
    assert is_candidate_pair(siglip_similarity=0.89, time_delta_seconds=None)
    assert is_candidate_pair(siglip_similarity=0.10, time_delta_seconds=5.0)
    assert not is_candidate_pair(siglip_similarity=0.88, time_delta_seconds=10.0)
    assert not is_candidate_pair(siglip_similarity=None, time_delta_seconds=None)

    ok = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=0.95, size_a=(4000, 3000), size_b=(2000, 1500),
    )
    assert ok.is_near_duplicate
    low = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=0.90, size_a=(4000, 3000), size_b=(2000, 1500),
    )
    assert not low.is_near_duplicate and low.reason == "cosine_below_threshold"
    crop = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=0.99, size_a=(4000, 3000), size_b=(3000, 3000),
    )
    assert not crop.is_near_duplicate and crop.reason == "aspect_ratio_mismatch"
    unavailable = evaluate_near_duplicate(
        siglip_similarity=0.95, time_delta_seconds=None,
        verifier_cosine=None, size_a=(4000, 3000), size_b=(2000, 1500),
    )
    assert not unavailable.is_near_duplicate  # never confirm without verifier
    assert aspect_ratios_match((1920, 1080), (1280, 720))
    assert not aspect_ratios_match(None, (1280, 720))


# --- SCRFD decode / alignment (synthetic) -----------------------------


def test_scrfd_decode_synthetic() -> None:
    # 640x640 input: stride 8 -> 80x80 grid, 2 anchors/cell.
    # Layout: scores(8,16,32), bboxes(8,16,32), kps(8,16,32).
    scores_all, bboxes_all, kps_all = [], [], []
    for stride in (8, 16, 32):
        cells = (640 // stride) ** 2 * 2
        scores_all.append(np.zeros((cells, 1), dtype=np.float32))
        bboxes_all.append(np.zeros((cells, 4), dtype=np.float32))
        kps_all.append(np.zeros((cells, 10), dtype=np.float32))
    # Plant one strong detection at stride 8, cell (y=10, x=10), anchor 0.
    idx = (10 * 80 + 10) * 2
    scores_all[0][idx, 0] = 0.99
    bboxes_all[0][idx] = [1.0, 1.0, 2.0, 2.0]  # distances in stride units
    boxes, scores, kps = decode_scrfd_outputs(
        scores_all + bboxes_all + kps_all, input_size=640, threshold=0.5
    )
    assert boxes.shape == (1, 4) and scores.shape == (1,) and kps.shape == (1, 5, 2)
    assert scores[0] == pytest.approx(0.99)
    # centre (80, 80); box = centre -/+ distances*stride
    assert boxes[0] == pytest.approx((72.0, 72.0, 96.0, 96.0), abs=1.0)


def test_similarity_transform_identity_and_scale() -> None:
    src = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]], dtype=np.float64)
    m = estimate_similarity_transform(src, src)
    assert np.allclose(m, [[1, 0, 0], [0, 1, 0]], atol=1e-6)
    m2 = estimate_similarity_transform(src, src * 2 + np.array([3.0, 4.0]))
    mapped = src @ m2[:, :2].T + m2[:, 2]
    assert np.allclose(mapped, src * 2 + np.array([3.0, 4.0]), atol=1e-6)


# --- Real models: lazy + shape (skip when absent) ---------------------


def test_face_engine_lazy_and_no_face_image() -> None:
    eng = InsightFaceEngine()
    if not eng.is_available:
        pytest.skip("InsightFace models/runtime unavailable")
    assert not eng.session_created  # probe only, no session at construct
    blank = np.full((480, 640, 3), 200, dtype=np.uint8)
    dets = eng.detect_rgb(blank)
    assert dets == []  # ran, found no face (not None = unavailable)
    assert eng.count_faces_rgb(blank) == 0


def test_dinov3_lazy_and_embedding_shape() -> None:
    eng = Dinov3Embedder(variant="small")
    if not eng.is_available:
        pytest.skip("DINOv3 model/runtime unavailable")
    assert not eng.session_created
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    vecs = eng.embed_rgb_batch([img, img])
    assert len(vecs) == 2 and vecs[0].shape == (384,)  # ViT-Small CLS
    assert float(vecs[0] @ vecs[1]) == pytest.approx(1.0, abs=1e-4)
    assert np.linalg.norm(vecs[0]) == pytest.approx(1.0, abs=1e-4)


def test_face_engine_disabled_by_env(monkeypatch) -> None:
    monkeypatch.setenv("MITODAM_FACE", "off")
    eng = InsightFaceEngine()
    assert not eng.is_available
    assert eng.detect_rgb(np.zeros((10, 10, 3), dtype=np.uint8)) is None
    assert eng.count_faces_rgb(np.zeros((10, 10, 3), dtype=np.uint8)) is None
