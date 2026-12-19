"""Phase B workstream 3: large-library safety.

Pause/resume equivalence (scan + dedupe), DB WAL integrity after a
hard kill, Stage C parameter-order regression, and paging guards for
the streaming classify/metadata paths. Synthetic data only; nothing
here deletes or moves user files.
"""

from __future__ import annotations

import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanQueueRepository
from mitodam.workers.vision_embedder import AcceleratorInfo

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


def _make_db(path: Path) -> DatabaseManager:
    db = DatabaseManager(path)
    db.initialize()
    return db


def _scan_signature(db: DatabaseManager, run_id: int):
    with db.read_cursor() as cur:
        rows = cur.execute(
            "SELECT rel_path, category, size_bytes, is_sidecar, "
            "paired_master_id IS NOT NULL AS linked FROM files "
            "WHERE run_id = ? ORDER BY rel_path",
            (run_id,),
        ).fetchall()
    return [(r["rel_path"], r["category"], r["size_bytes"], r["is_sidecar"], r["linked"]) for r in rows]


def _group_signature(db: DatabaseManager, run_id: int):
    with db.read_cursor() as cur:
        groups = cur.execute(
            "SELECT group_id, match_type, keeper_file_id, file_count, "
            "reclaimable_bytes FROM duplicate_groups WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        sig = []
        for g in groups:
            members = cur.execute(
                "SELECT filename, is_keeper FROM files WHERE run_id = ? "
                "AND (dup_group_id = ? OR file_id = ?) ORDER BY filename",
                (run_id, g["group_id"], g["keeper_file_id"]),
            ).fetchall()
            keeper = cur.execute(
                "SELECT filename FROM files WHERE file_id = ?",
                (g["keeper_file_id"],),
            ).fetchone()
            sig.append((
                g["match_type"],
                tuple(m["filename"] for m in members),
                keeper["filename"] if keeper else None,
                g["file_count"],
                g["reclaimable_bytes"],
            ))
    return sorted(sig)


# ---------------------------------------------------------------- scan pause

def _build_scan_tree(root: Path) -> int:
    total = 0
    for d in range(30):
        folder = root / f"Folder_{d:02d}" / "nested"
        folder.mkdir(parents=True)
        for f in range(20):
            (folder / f"IMG_{d}_{f}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([d, f]) * 64)
            total += 1
        (folder / "IMG_0_0.xmp").write_bytes(b"<x:xmpmeta/>")
        total += 1
        (folder / "notes.txt").write_text("hello")
        total += 1
    return total


def test_scan_pause_resume_matches_uninterrupted(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    total = _build_scan_tree(root)
    settings = AppSettings(db_path=tmp_path / "x.db", scan_batch_size=100,
                           progress_emit_interval_ms=0)

    ref_db = _make_db(tmp_path / "ref.db")
    try:
        ref = DriveScanner(ref_db, settings).scan(root)
        assert ref.status == "SCANNED" and ref.files_indexed == total
        ref_sig = _scan_signature(ref_db, ref.run_id)
        ref_cats = dict(ref.category_counts)
    finally:
        ref_db.close_all()

    db_path = tmp_path / "paused.db"
    db = _make_db(db_path)
    pause = threading.Event()

    def on_progress(p) -> None:
        if p.files_indexed >= 150:
            pause.set()

    try:
        paused = DriveScanner(db, settings).scan(
            root, pause_event=pause, progress_callback=on_progress)
        assert paused.status == "PAUSED"
        assert 0 < paused.files_indexed < total
        assert ScanQueueRepository(db).pending_count(paused.run_id) > 0
        run_id = paused.run_id
    finally:
        db.close_all()

    # Resume in a fresh DB instance (app restart).
    db2 = DatabaseManager(db_path)
    try:
        final = DriveScanner(db2, settings).scan(root, run_id=run_id)
        assert final.status == "SCANNED"
        assert final.files_indexed == total
        assert dict(final.category_counts) == ref_cats
        assert _scan_signature(db2, run_id) == ref_sig
        assert ScanQueueRepository(db2).pending_count(run_id) == 0
        ok, problems = db2.integrity_check()
        assert ok, problems
    finally:
        db2.close_all()


def test_scan_pause_inside_single_large_directory(tmp_path: Path) -> None:
    root = tmp_path / "bigdir"
    root.mkdir()
    for i in range(3000):
        (root / f"f_{i:04d}.txt").write_bytes(b"x" * (10 + i % 50))
    settings = AppSettings(db_path=tmp_path / "x.db", scan_batch_size=100,
                           progress_emit_interval_ms=0)
    db_path = tmp_path / "big.db"
    db = _make_db(db_path)
    pause = threading.Event()
    try:
        paused = DriveScanner(db, settings).scan(
            root, pause_event=pause,
            progress_callback=lambda p: pause.set() if p.files_indexed >= 250 else None)
        assert paused.status == "PAUSED"
        assert 0 < paused.files_indexed < 3000
        run_id = paused.run_id
    finally:
        db.close_all()

    db2 = DatabaseManager(db_path)
    try:
        final = DriveScanner(db2, settings).scan(root, run_id=run_id)
        assert final.status == "SCANNED"
        assert final.files_indexed == 3000
        with db2.read_cursor() as cur:
            dup = cur.execute(
                "SELECT COUNT(*) FROM (SELECT rel_path FROM files "
                "WHERE run_id = ? GROUP BY rel_path HAVING COUNT(*) > 1)",
                (run_id,)).fetchone()[0]
        assert dup == 0
    finally:
        db2.close_all()


# -------------------------------------------------------------- dedupe pause

def _build_dedupe_corpus(root: Path) -> None:
    """Root-level files only (rel_path has no separator on any OS)."""
    from PIL import Image, ImageDraw

    root.mkdir(parents=True, exist_ok=True)
    # Exact duplicates (same bytes, many copies so hashing has steps)
    payload = b"EXACT-PAYLOAD-" * 8000
    for i in range(60):
        (root / f"exact_{i:02d}.bin").write_bytes(payload)
    (root / "unique.bin").write_bytes(b"different" * 5000)
    # Visual near-duplicates: hi-res original + resized copy
    img = Image.new("RGB", (640, 480), (30, 80, 140))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 60, 300, 380], fill=(240, 190, 60))
    draw.ellipse([320, 100, 580, 360], fill=(210, 60, 80))
    img.save(root / "sunset_hi.png")
    img.resize((320, 240)).save(root / "sunset_wa.jpg", quality=68)
    # Distinct images with unique dimensions (Stage B fingerprint work)
    for i in range(30):
        im = Image.new("RGB", (100 + i * 7, 80 + i * 5),
                       (i * 8 % 256, i * 5 % 256, i * 3 % 256))
        d = ImageDraw.Draw(im)
        d.rectangle([5, 5, 40 + i, 30 + i], fill=(255 - i * 4, 200, 50))
        im.save(root / f"distinct_{i:02d}.png")


def _reference_groups(tmp_path: Path, root: Path):
    db = _make_db(tmp_path / "ref_dedupe.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "ref_dedupe.db")).scan(root)
        summary = DeduplicationEngine(db).run_full_deduplication(
            scan.run_id, similarity_threshold=88.0)
        return summary, _group_signature(db, scan.run_id)
    finally:
        db.close_all()


def test_dedupe_pause_mid_exact_then_resume_matches_reference(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _build_dedupe_corpus(root)
    ref_summary, ref_sig = _reference_groups(tmp_path, root)
    assert ref_summary.exact_group_count >= 1

    db_path = tmp_path / "paused_dedupe.db"
    db = _make_db(db_path)
    pause = threading.Event()
    try:
        scan = DriveScanner(db, AppSettings(db_path=db_path)).scan(root)

        def on_progress(p) -> None:
            if p.stage == "EXACT_PARTIAL" and p.processed >= 1:
                pause.set()

        paused = DeduplicationEngine(db).run_full_deduplication(
            scan.run_id, similarity_threshold=88.0,
            pause_event=pause, progress_callback=on_progress)
        assert paused.paused is True
        assert paused.cancelled is False
        with db.read_cursor() as cur:
            status = cur.execute(
                "SELECT status FROM scan_runs WHERE run_id = ?",
                (scan.run_id,)).fetchone()[0]
        assert status == "DEDUPING_PAUSED"

        resumed = DeduplicationEngine(db).run_full_deduplication(
            scan.run_id, similarity_threshold=88.0)
        assert resumed.paused is False
        assert resumed.exact_group_count == ref_summary.exact_group_count
        assert resumed.visual_group_count == ref_summary.visual_group_count
        assert resumed.total_reclaimable_bytes == ref_summary.total_reclaimable_bytes
        assert _group_signature(db, scan.run_id) == ref_sig
        ok, problems = db.integrity_check()
        assert ok, problems
    finally:
        db.close_all()


def test_dedupe_pause_mid_visual_then_resume_matches_reference(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _build_dedupe_corpus(root)
    ref_summary, ref_sig = _reference_groups(tmp_path, root)

    db = _make_db(tmp_path / "paused_visual.db")
    pause = threading.Event()
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "paused_visual.db")).scan(root)

        def on_progress(p) -> None:
            if p.stage == "VISUAL_PHASH":
                pause.set()

        paused = DeduplicationEngine(db).run_full_deduplication(
            scan.run_id, similarity_threshold=88.0,
            pause_event=pause, progress_callback=on_progress)
        assert paused.paused is True

        resumed = DeduplicationEngine(db).run_full_deduplication(
            scan.run_id, similarity_threshold=88.0)
        assert resumed.exact_group_count == ref_summary.exact_group_count
        assert resumed.visual_group_count == ref_summary.visual_group_count
        assert _group_signature(db, scan.run_id) == ref_sig
    finally:
        db.close_all()


def test_dedupe_pause_preset_leaves_existing_groups_untouched(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    _build_dedupe_corpus(root)
    db = _make_db(tmp_path / "preset.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "preset.db")).scan(root)
        engine = DeduplicationEngine(db)
        first = engine.run_full_deduplication(scan.run_id, similarity_threshold=88.0)
        sig_before = _group_signature(db, scan.run_id)
        assert sig_before

        pause = threading.Event()
        pause.set()
        paused = engine.run_full_deduplication(
            scan.run_id, similarity_threshold=88.0, pause_event=pause)
        assert paused.paused is True
        assert _group_signature(db, scan.run_id) == sig_before
        assert first.exact_group_count >= 1
    finally:
        db.close_all()


# ------------------------------------------------- Stage C parameter order

class _FakeVision:
    batch_size = 8

    def __init__(self) -> None:
        self.accelerator_info = AcceleratorInfo(
            tier="CPU", backend="HYBRID_CV", provider_id="fake",
            display_label="Fake", model_name="fake-model-v1")
        self.embedded_ids: list[int] = []

    def ensure_session(self) -> bool:
        return True

    def embed_files_batch(self, batch_items):
        import numpy as np

        out = []
        for fid, _path, _is_video in batch_items:
            self.embedded_ids.append(int(fid))
            vec = np.zeros(512, dtype=np.float32)
            vec[0] = 1.0
            out.append((int(fid), vec.tobytes()))
        return out


def test_stage_c_includes_last_category_and_reuses_cache(tmp_path: Path) -> None:
    """Regression: Stage C bound (run_id, model_tag, *cats) against SQL
    ordered run_id/categories/model_tag — VIDEO never embedded and
    cached embeddings always looked stale."""
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"\xff\xd8\xff" + b"a" * 500)
    (root / "b.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"b" * 500)
    db = _make_db(tmp_path / "stagec.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "stagec.db")).scan(root)
        fake = _FakeVision()
        engine = DeduplicationEngine(db, vision_engine=fake)  # type: ignore[arg-type]
        embedded, _cand, _sample, _skipped = engine._extract_stage_c_embeddings(
            run_id=scan.run_id, root_path=str(root), categories=None,
            exact_groups=0, exact_bytes=0, cancel_event=None,
            progress_callback=None, candidate_file_ids=None)
        assert embedded == 2, "both PHOTO and VIDEO keepers must embed"
        assert len(fake.embedded_ids) == 2

        # Second pass: embeddings cached under the same model tag are
        # reused, not recomputed.
        fake.embedded_ids.clear()
        embedded2, *_ = engine._extract_stage_c_embeddings(
            run_id=scan.run_id, root_path=str(root), categories=None,
            exact_groups=0, exact_bytes=0, cancel_event=None,
            progress_callback=None, candidate_file_ids=None)
        assert embedded2 == 0
        assert fake.embedded_ids == []
    finally:
        db.close_all()


# ------------------------------------------------------------- DB integrity

def _run_child(code: str, *args: str) -> subprocess.Popen:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def test_kill_mid_transaction_rolls_back_and_db_intact(tmp_path: Path) -> None:
    db_path = tmp_path / "kill_tx.db"
    db = _make_db(db_path)
    db.close_all()

    code = """
import sys, time
from mitodam.db.connection import DatabaseManager
db = DatabaseManager(sys.argv[1])
db.initialize()
with db.transaction() as conn:
    conn.execute(
        "INSERT INTO volumes (serial_number, drive_letter, label, filesystem,"
        " partition_style, media_type, total_bytes, free_bytes, last_seen_utc)"
        " VALUES ('S1','X:','t','NTFS','GPT','SSD',1,1,'now')")
    print("READY", flush=True)
    time.sleep(60)
"""
    proc = _run_child(code, str(db_path))
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    db2 = DatabaseManager(db_path)
    try:
        ok, problems = db2.integrity_check()
        assert ok, problems
        with db2.read_cursor() as cur:
            n = cur.execute("SELECT COUNT(*) FROM volumes").fetchone()[0]
            mode = cur.execute("PRAGMA journal_mode").fetchone()[0]
        assert n == 0, "uncommitted transaction must roll back entirely"
        assert str(mode).lower() == "wal"
    finally:
        db2.close_all()


def test_kill_during_scan_then_resume_matches_uninterrupted(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    total = _build_scan_tree(root)
    settings = AppSettings(db_path=tmp_path / "x.db", scan_batch_size=100,
                           progress_emit_interval_ms=0)
    ref_db = _make_db(tmp_path / "ref.db")
    try:
        ref = DriveScanner(ref_db, settings).scan(root)
        ref_sig = _scan_signature(ref_db, ref.run_id)
    finally:
        ref_db.close_all()

    db_path = tmp_path / "killed.db"
    code = """
import sys, time
from pathlib import Path
from mitodam.config import AppSettings
from mitodam.core.drive_scanner import DriveScanner
from mitodam.db.connection import DatabaseManager
root, db_path = sys.argv[1], Path(sys.argv[2])
db = DatabaseManager(db_path)
db.initialize()
settings = AppSettings(db_path=db_path, scan_batch_size=100,
                       progress_emit_interval_ms=0)
def slow(_p):
    time.sleep(0.02)
res = DriveScanner(db, settings).scan(root, progress_callback=slow)
print("DONE", res.run_id, flush=True)
"""
    proc = _run_child(code, str(root), str(db_path))
    run_id = None
    try:
        # Wait until some batches are committed, then hard-kill.
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            if db_path.exists():
                try:
                    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                    try:
                        row = con.execute(
                            "SELECT run_id, (SELECT COUNT(*) FROM files) "
                            "FROM scan_runs ORDER BY run_id DESC LIMIT 1").fetchone()
                    finally:
                        con.close()
                    if row and row[1] >= 150:
                        run_id = int(row[0])
                        break
                except sqlite3.Error:
                    pass
            time.sleep(0.05)
        assert run_id is not None, "scan child never committed 150 files"
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()

    db2 = DatabaseManager(db_path)
    try:
        ok, problems = db2.integrity_check()
        assert ok, problems
        with db2.read_cursor() as cur:
            partial = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ?", (run_id,)).fetchone()[0]
            orphans = cur.execute(
                "SELECT COUNT(*) FROM files f LEFT JOIN scan_runs r "
                "ON f.run_id = r.run_id WHERE r.run_id IS NULL").fetchone()[0]
        assert 0 < partial < total
        assert orphans == 0
        # Clean resume from the BFS checkpoint to identical results.
        final = DriveScanner(db2, settings).scan(root, run_id=run_id)
        assert final.status == "SCANNED"
        assert final.files_indexed == total
        assert _scan_signature(db2, run_id) == ref_sig
        ok, problems = db2.integrity_check()
        assert ok, problems
    finally:
        db2.close_all()


# ------------------------------------------------------- paging guards

def test_classify_and_metadata_page_beyond_one_page(tmp_path: Path) -> None:
    root = tmp_path / "many"
    root.mkdir()
    n = 2100  # > 2000-row page size in both streaming paths
    for i in range(n):
        (root / f"doc_{i:04d}.txt").write_text(f"document {i}")
    db = _make_db(tmp_path / "many.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "many.db")).scan(root)
        assert scan.files_indexed == n

        counts = GalleryClassifier(db, enable_semantic=False).classify_run_smart_collections(
            scan.run_id, max_visual_scan=0)
        assert counts.get("DOCUMENTS", 0) == n
        with db.read_cursor() as cur:
            untagged = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND smart_tags IS NULL",
                (scan.run_id,)).fetchone()[0]
        assert untagged == 0

        summary = MetadataEngine(db).process_run_metadata(
            scan.run_id, repair_missing=False, fast_header_only=True)
        assert summary.processed_files == n
        with db.read_cursor() as cur:
            unresolved = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? "
                "AND resolved_datetime IS NULL", (scan.run_id,)).fetchone()[0]
        assert unresolved == 0
    finally:
        db.close_all()


@pytest.mark.parametrize("limit", [1, 5, 50])
def test_semantic_blocked_search_matches_brute_force(tmp_path: Path, limit: int) -> None:
    import numpy as np

    from mitodam.core.semantic_index import SemanticIndex
    from mitodam.workers.siglip_embedder import AnchorScores

    root = tmp_path / "sem"
    root.mkdir()
    for i in range(30):
        (root / f"f_{i:02d}.txt").write_text(str(i))
    db = _make_db(tmp_path / "sem.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "sem.db")).scan(root)
        with db.read_cursor() as cur:
            fids = [int(r[0]) for r in cur.execute(
                "SELECT file_id FROM files WHERE run_id = ? ORDER BY file_id",
                (scan.run_id,)).fetchall()]
        rng = np.random.default_rng(7)
        vecs = {}
        items = []
        for fid in fids:
            v = rng.standard_normal(768).astype(np.float32)
            v /= np.linalg.norm(v)
            vecs[fid] = v
            items.append((fid, v, AnchorScores(
                cosines={"receipt": 0.0},
                probabilities={"receipt": fid / 1000.0})))
        index = SemanticIndex(db)
        index.store_embeddings(scan.run_id, "test-model", items)

        query = vecs[fids[3]]
        got = index.search_by_embedding(scan.run_id, query, model_tag="test-model",
                                        limit=limit)
        brute = sorted(
            ((fid, float(np.dot(query, v))) for fid, v in vecs.items()),
            key=lambda t: -t[1])[:limit]
        assert [g[0] for g in got] == [b[0] for b in brute]
        for (_, gc), (_, bc) in zip(got, brute):
            assert gc == pytest.approx(bc, abs=2e-3)  # fp16 storage

        by_anchor = index.search_by_anchor(scan.run_id, "receipt",
                                           model_tag="test-model", limit=limit)
        assert [a[0] for a in by_anchor] == sorted(fids, reverse=True)[:limit]
    finally:
        db.close_all()


def test_dedupe_worker_pause_signal(tmp_path: Path) -> None:
    """Worker-level pause: preset pause stops before dedupe, emits
    `paused` (not completed/cancelled) so the UI can offer resume."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from mitodam.workers.pipeline_runner import DedupeOnlyWorker

    app = QApplication.instance() or QApplication([])
    root = tmp_path / "corpus"
    _build_dedupe_corpus(root)
    db = _make_db(tmp_path / "worker.db")
    try:
        scan = DriveScanner(db, AppSettings(db_path=tmp_path / "worker.db")).scan(root)
        worker = DedupeOnlyWorker(
            db, AppSettings(db_path=tmp_path / "worker.db"), scan.run_id)
        events: list[str] = []
        worker.paused.connect(lambda: events.append("paused"))
        worker.cancelled.connect(lambda: events.append("cancelled"))
        worker.completed.connect(lambda _r: events.append("completed"))
        worker.failed.connect(lambda e: events.append(f"failed:{e}"))
        worker.request_pause()
        worker.start()
        assert worker.wait(60_000)
        app.processEvents()
        assert events == ["paused"], events
    finally:
        db.close_all()
