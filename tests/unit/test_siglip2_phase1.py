"""Phase 1 (Master Plan): SigLIP 2 semantic layer + two-signal Utilities.

Covers anchor scoring, two-signal gating (Signal 1 alone never confirms
receipt/passport/handwriting; both signals confirm; OCR-absent fallback
stays ambiguous), embedding storage/tagging, lazy loading, semantic
search back end, and classifier integration. Real-model tests skip
cleanly when the bundled SigLIP 2 model / onnxruntime is unavailable;
the gating logic is tested deterministically with synthetic scores.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.semantic_index import SemanticIndex
from mitodam.core.two_signal import VerdictStatus, evaluate_two_signal, needs_ocr
from mitodam.core.winrt_ocr import (
    OcrResult,
    WinRtOcrEngine,
    ocr_confirms_passport_id,
    ocr_confirms_receipt,
    ocr_supports_handwriting,
)
from mitodam.db.connection import DatabaseManager
from mitodam.workers.siglip_embedder import (
    ANCHOR_LABELS,
    AnchorScores,
    SiglipSemanticEngine,
    anchor_probability,
    load_anchor_matrix,
)


def _scores(**probs: float) -> AnchorScores:
    """AnchorScores with the given probabilities (cosines derived roughly)."""
    full = {label: 0.0 for label in ANCHOR_LABELS}
    full.update(probs)
    # Cosine consistent with the sigmoid for margin checks.
    import math

    cosines = {}
    for label, p in full.items():
        p = min(max(p, 1e-6), 1 - 1e-6)
        cosines[label] = (math.log(p / (1 - p)) + 16.772) / 112.669
    return AnchorScores(cosines=cosines, probabilities=full)


def _ocr(text: str) -> OcrResult:
    words = text.split()
    return OcrResult(
        text=text,
        word_count=len(words),
        mean_word_length=(sum(len(w) for w in words) / len(words)) if words else 0.0,
    )


# ---------------------------------------------------------------------------
# Anchors + scoring math
# ---------------------------------------------------------------------------

def test_anchor_matrix_loads_with_plan_labels() -> None:
    loaded = load_anchor_matrix()
    if loaded is None:
        pytest.skip("External SigLIP 2 ONNX anchor weights not present in cloud sandbox")
    labels, matrix = loaded
    assert labels == ANCHOR_LABELS
    assert matrix.shape == (7, 768)
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_anchor_probability_threshold_mapping() -> None:
    # Plan thresholds are sigmoid probabilities: p=0.25 at cos ~0.139.
    assert anchor_probability(0.139) == pytest.approx(0.25, abs=0.01)
    assert anchor_probability(0.0) < 0.001
    assert anchor_probability(0.30) > 0.99


# ---------------------------------------------------------------------------
# Two-signal gating (deterministic logic)
# ---------------------------------------------------------------------------

def test_receipt_signal1_alone_is_ambiguous_never_confirmed() -> None:
    verdicts = evaluate_two_signal(
        _scores(receipt_invoice=0.80), ocr=None, ocr_attempted=False, has_camera_exif=False
    )
    assert len(verdicts) == 1
    assert verdicts[0].utility_type == "receipt"
    assert verdicts[0].status is VerdictStatus.AMBIGUOUS


def test_receipt_both_signals_confirm() -> None:
    verdicts = evaluate_two_signal(
        _scores(receipt_invoice=0.80),
        ocr=_ocr("STORE TOTAL €12.50 IVA included"),
        ocr_attempted=True,
        has_camera_exif=False,
    )
    assert verdicts[0].status is VerdictStatus.CONFIRMED
    assert verdicts[0].verification_method == "siglip2+winrt_ocr"


def test_receipt_ocr_without_total_structure_is_rejected() -> None:
    # Menu-like OCR: items and prices but no total/currency evidence word.
    verdicts = evaluate_two_signal(
        _scores(receipt_invoice=0.80),
        ocr=_ocr("Pizza Margherita 9.00 Pasta 11.00"),
        ocr_attempted=True,
        has_camera_exif=False,
    )
    # Currency symbol absent and no TOTAL/IVA/TAX keyword -> rejected.
    assert verdicts[0].status is VerdictStatus.REJECTED


def test_passport_signal1_alone_ambiguous_and_ocr_confirms() -> None:
    alone = evaluate_two_signal(
        _scores(passport_id=0.90), ocr=None, ocr_attempted=False, has_camera_exif=False
    )
    assert alone[0].status is VerdictStatus.AMBIGUOUS

    both = evaluate_two_signal(
        _scores(passport_id=0.90),
        ocr=_ocr("PASSPORT SURNAME PILLA DATE OF BIRTH P<IND<<<<"),
        ocr_attempted=True,
        has_camera_exif=False,
        face_count=1,  # Phase 2 single-face gate
    )
    assert both[0].status is VerdictStatus.CONFIRMED
    # Privacy: the verdict carries no OCR text / MRZ anywhere.
    assert "PIL" not in repr(both[0]) and "P<" not in repr(both[0])


def test_handwriting_sparse_ocr_confirms_fluent_ocr_rejects() -> None:
    sparse = evaluate_two_signal(
        _scores(handwriting=0.70),
        ocr=_ocr("meet tue 5pm bring notes"),
        ocr_attempted=True,
        has_camera_exif=False,
    )
    assert sparse[0].status is VerdictStatus.CONFIRMED

    fluent_text = " ".join(["printed"] * 60)
    fluent = evaluate_two_signal(
        _scores(handwriting=0.70),
        ocr=_ocr(fluent_text),
        ocr_attempted=True,
        has_camera_exif=False,
    )
    assert fluent[0].status is VerdictStatus.REJECTED

    absent = evaluate_two_signal(
        _scores(handwriting=0.70), ocr=None, ocr_attempted=False, has_camera_exif=False
    )
    assert absent[0].status is VerdictStatus.AMBIGUOUS


def test_illustration_needs_margin_and_no_camera_exif() -> None:
    # Near-tie (synthetic sunset case): must not fire.
    tie = AnchorScores(
        cosines={**{label: 0.0 for label in ANCHOR_LABELS}, "illustration": 0.066, "photo_camera": 0.064},
        probabilities={**{label: 0.0 for label in ANCHOR_LABELS}, "illustration": 0.0002, "photo_camera": 0.0001},
    )
    assert evaluate_two_signal(tie, ocr=None, ocr_attempted=False, has_camera_exif=False) == []

    clear = _scores(illustration=0.60, photo_camera=0.01)
    confirmed = evaluate_two_signal(clear, ocr=None, ocr_attempted=False, has_camera_exif=False)
    assert confirmed[0].utility_type == "illustration"
    assert confirmed[0].status is VerdictStatus.CONFIRMED

    with_exif = evaluate_two_signal(clear, ocr=None, ocr_attempted=False, has_camera_exif=True)
    assert with_exif[0].status is VerdictStatus.REJECTED


def test_needs_ocr_only_for_document_candidates() -> None:
    assert needs_ocr(_scores(receipt_invoice=0.30))
    assert needs_ocr(_scores(passport_id=0.30))
    assert needs_ocr(_scores(handwriting=0.30))
    assert needs_ocr(_scores(), aspect_ratio=2.5)  # tall receipt shape
    assert not needs_ocr(_scores(photo_camera=0.99, illustration=0.90))


def test_ocr_pattern_checks() -> None:
    assert ocr_confirms_receipt(_ocr("TOTAL $8.50"))
    assert not ocr_confirms_receipt(_ocr("hello world"))
    assert not ocr_confirms_receipt(None)
    assert ocr_confirms_passport_id(_ocr("P<IND123456<<"))
    assert ocr_confirms_passport_id(_ocr("Identity Card"))
    assert not ocr_confirms_passport_id(_ocr("driver license photo"))
    assert ocr_supports_handwriting(_ocr("few short words"))
    assert not ocr_supports_handwriting(_ocr(" ".join(["word"] * 40)))
    assert not ocr_supports_handwriting(None)


@pytest.mark.skipif(sys.platform == "win32", reason="WinRT exists on Windows")
def test_winrt_ocr_absent_off_windows() -> None:
    engine = WinRtOcrEngine()
    assert engine.is_available is False
    assert engine.recognize("whatever.jpg") is None


# ---------------------------------------------------------------------------
# Real model: lazy load + embedding + anchor ranking (skips if unavailable)
# ---------------------------------------------------------------------------

def _lined_page() -> np.ndarray:
    im = Image.new("RGB", (224, 224), "white")
    d = ImageDraw.Draw(im)
    for i, y in enumerate(range(30, 200, 16)):
        d.line([(40, y), (40 + (120 if i % 3 else 80), y)], fill="black", width=3)
    return np.asarray(im)


def test_siglip_engine_lazy_and_embeds() -> None:
    engine = SiglipSemanticEngine()
    assert engine.session_created is False  # construction loads nothing
    if not engine.is_available:
        pytest.skip("SigLIP 2 model / onnxruntime unavailable in this environment")
    scored = engine.score_rgb_batch([_lined_page()])
    if not scored:
        pytest.skip("SigLIP 2 session could not be created in this environment")
    vec, scores = scored[0]
    assert engine.session_created is True
    assert vec.shape == (768,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-4)
    assert set(scores.probabilities) == set(ANCHOR_LABELS)
    # Relative ranking on the synthetic lined page: handwriting on top.
    assert scores.prob("handwriting") == max(scores.probabilities.values())
    assert engine.model_tag.startswith("siglip2-base-patch16-224-int8")


# ---------------------------------------------------------------------------
# Storage, search back end, migration
# ---------------------------------------------------------------------------

def _make_db_with_run(tmp_path: Path) -> tuple[DatabaseManager, int, list[int]]:
    db = DatabaseManager(tmp_path / "semantic.db")
    db.initialize()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO volumes (serial_number, drive_letter, filesystem, total_bytes, free_bytes, last_seen_utc)"
            " VALUES ('TEST', 'C:', 'NTFS', 1000, 500, '2026-12-14T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO scan_runs (volume_id, root_path, status, started_utc, updated_utc)"
            " VALUES (1, '/test', 'SCANNED', '2026-12-14T00:00:00Z', '2026-12-14T00:00:00Z')"
        )
        file_ids = []
        for i in range(3):
            cur = conn.execute(
                "INSERT INTO files (run_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes)"
                " VALUES (1, ?, '', ?, '.jpg', 'PHOTO', 100)",
                (f"img{i}.jpg", f"img{i}.jpg"),
            )
            file_ids.append(int(cur.lastrowid))
    return db, 1, file_ids


def test_semantic_storage_tagging_and_search(tmp_path: Path) -> None:
    db, run_id, file_ids = _make_db_with_run(tmp_path)
    try:
        index = SemanticIndex(db)
        rng = np.random.default_rng(7)
        base = rng.standard_normal(768).astype(np.float32)
        base /= np.linalg.norm(base)
        near = base + 0.01 * rng.standard_normal(768).astype(np.float32)
        near /= np.linalg.norm(near)
        far = rng.standard_normal(768).astype(np.float32)
        far /= np.linalg.norm(far)
        items = [
            (file_ids[0], base, _scores(receipt_invoice=0.90)),
            (file_ids[1], near, _scores(receipt_invoice=0.40)),
            (file_ids[2], far, _scores(receipt_invoice=0.05)),
        ]
        assert index.store_embeddings(run_id, "siglip2-test:CPUExecutionProvider", items) == 3

        tag, vec = index.get_embedding(file_ids[0])  # type: ignore[misc]
        assert tag == "siglip2-test:CPUExecutionProvider"
        assert vec.shape == (768,)
        assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=0.01)  # fp16 round-trip

        by_anchor = index.search_by_anchor(run_id, "receipt_invoice")
        assert [fid for fid, _p in by_anchor] == file_ids  # 0.90 > 0.40 > 0.05

        by_embedding = index.search_by_embedding(run_id, base)
        assert by_embedding[0][0] == file_ids[0]
        assert by_embedding[1][0] == file_ids[1]

        similar = index.similar_to_file(file_ids[0])
        assert similar and similar[0][0] == file_ids[1]
        assert all(fid != file_ids[0] for fid, _c in similar)

        # Model-tag filter: other-tag vectors never mix into search.
        assert index.search_by_embedding(run_id, base, model_tag="other-model") == []
    finally:
        db.close_all()


def test_verdict_storage_never_contains_ocr_text(tmp_path: Path) -> None:
    db, run_id, file_ids = _make_db_with_run(tmp_path)
    try:
        index = SemanticIndex(db)
        verdicts = evaluate_two_signal(
            _scores(passport_id=0.90),
            ocr=_ocr("PASSPORT P<INDSECRET123<<"),
            ocr_attempted=True,
            has_camera_exif=False,
            face_count=1,  # Phase 2 single-face gate
        )
        assert index.store_verdicts(run_id, file_ids[0], verdicts) == 1
        stored = index.get_verdicts(file_ids[0])
        assert stored[0]["utility_type"] == "passport_id"
        assert stored[0]["status"] == "confirmed"
        assert "SECRET" not in repr(stored)
        with db.read_cursor() as cur:
            cols = [r[1] for r in cur.execute("PRAGMA table_info(utility_verdicts)").fetchall()]
        assert not any("text" in c or "mrz" in c or "number" in c for c in cols)
    finally:
        db.close_all()


def test_migration_adds_semantic_tables_to_old_db(tmp_path: Path) -> None:
    # Simulate a pre-Phase-1 database: full schema minus the new tables,
    # then initialize() must add them back without data loss.
    db_path = tmp_path / "old.db"
    db = DatabaseManager(db_path)
    db.initialize()
    with db.transaction() as conn:
        conn.execute("DROP TABLE semantic_embeddings")
        conn.execute("DROP TABLE utility_verdicts")
    db.close_all()

    db = DatabaseManager(db_path)
    db.initialize()
    try:
        with db.read_cursor() as cur:
            tables = {
                r[0]
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        assert "semantic_embeddings" in tables
        assert "utility_verdicts" in tables
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# Classifier integration (fake Signal 1 + fake OCR, deterministic)
# ---------------------------------------------------------------------------

class _FakeSemanticEngine:
    """Deterministic Signal 1 double: every image scores receipt 0.80."""

    batch_size = 4
    is_available = True
    model_tag = "siglip2-fake:CPUExecutionProvider"

    def anchors(self):
        return ANCHOR_LABELS, np.zeros((6, 768), dtype=np.float32)

    def score_rgb_batch(self, rgb_list):
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0
        return [(vec, _scores(receipt_invoice=0.80)) for _ in rgb_list]


class _FakeOcr:
    def __init__(self, text: str | None) -> None:
        self._text = text

    def recognize(self, path):
        return _ocr(self._text) if self._text else None


def _scan_one_photo(tmp_path: Path) -> tuple[DatabaseManager, int]:
    drive = tmp_path / "drive"
    drive.mkdir()
    # No filename cue: only the two-signal path can file this as a receipt.
    Image.new("RGB", (300, 600), (250, 250, 250)).save(drive / "IMG_0001.jpg", format="JPEG")
    db = DatabaseManager(tmp_path / "gallery.db")
    db.initialize()
    scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "gallery.db")).scan(drive)
    return db, scan_res.run_id


def test_classifier_two_signal_confirmed_adds_receipt_tag(tmp_path: Path) -> None:
    db, run_id = _scan_one_photo(tmp_path)
    try:
        classifier = GalleryClassifier(
            db,
            semantic_engine=_FakeSemanticEngine(),  # type: ignore[arg-type]
            ocr_engine=_FakeOcr("SHOP TOTAL €9.99"),
        )
        counts = classifier.classify_run_smart_collections(run_id)
        assert counts["RECEIPTS"] == 1
        with db.read_cursor() as cur:
            emb = cur.execute("SELECT model_tag, dim, length(embedding) AS n FROM semantic_embeddings").fetchall()
            verdicts = cur.execute("SELECT utility_type, status FROM utility_verdicts").fetchall()
        assert len(emb) == 1
        assert emb[0]["dim"] == 768 and emb[0]["n"] == 1536  # fp16 blob
        assert [(v["utility_type"], v["status"]) for v in verdicts] == [("receipt", "confirmed")]
    finally:
        db.close_all()


def test_classifier_signal1_without_ocr_stays_ambiguous_no_tag(tmp_path: Path) -> None:
    db, run_id = _scan_one_photo(tmp_path)
    try:
        classifier = GalleryClassifier(
            db,
            semantic_engine=_FakeSemanticEngine(),  # type: ignore[arg-type]
            ocr_engine=_FakeOcr(None),  # Signal 2 absent (e.g. non-Windows)
        )
        counts = classifier.classify_run_smart_collections(run_id)
        assert counts["RECEIPTS"] == 0  # never falsely confirmed
        with db.read_cursor() as cur:
            verdicts = cur.execute("SELECT utility_type, status FROM utility_verdicts").fetchall()
        assert [(v["utility_type"], v["status"]) for v in verdicts] == [("receipt", "ambiguous")]
    finally:
        db.close_all()


def test_classifier_semantic_disabled_stores_nothing(tmp_path: Path) -> None:
    db, run_id = _scan_one_photo(tmp_path)
    try:
        classifier = GalleryClassifier(db, enable_semantic=False)
        classifier.classify_run_smart_collections(run_id)
        with db.read_cursor() as cur:
            n = cur.execute("SELECT COUNT(*) AS n FROM semantic_embeddings").fetchone()["n"]
        assert n == 0
    finally:
        db.close_all()
