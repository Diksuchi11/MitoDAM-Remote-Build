"""Benchmark & verification tests for the 3-Stage NPU/Hybrid Visual Identity Engine.

Validates:
  - Resized & JPEG-compressed variants
  - Cropped (15% border crop) variants
  - Rotated (90-degree & slight tilt) variants
  - Burst-sequence (shifted frame + subtle exposure tweak) variants
  - Distinct unrelated scenes stay cleanly separated (zero false positives)
  - Additive SQLite WAL migration on legacy schemas without data loss
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.db.connection import DatabaseManager
from mitodam.workers.vision_embedder import VisionEmbeddingEngine


def _make_rich_sunset_scene(size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Create a rich, textured sunset harbor scene with organic gradients & shapes."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.clip(220 - 0.25 * yy + 25 * np.sin(xx / 45.0), 0, 255)
    g = np.clip(115 - 0.12 * yy + 18 * np.cos(yy / 38.0), 0, 255)
    b = np.clip(70 + 0.28 * yy + 20 * np.sin((xx + yy) / 55.0), 0, 255)
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Sun + reflections + foreground lighthouse silhouettes
    draw.ellipse([w * 0.36, h * 0.20, w * 0.64, h * 0.56], fill=(255, 215, 95))
    draw.polygon([(0, h), (w * 0.28, h * 0.58), (w * 0.52, h)], fill=(42, 32, 58))
    draw.polygon([(w * 0.55, h), (w * 0.80, h * 0.50), (w, h)], fill=(34, 42, 68))
    draw.rectangle([w * 0.44, h * 0.64, w * 0.56, h * 0.72], fill=(255, 195, 85))
    return img


def _make_distinct_forest_checker(size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Create a visually distinct cool emerald/white architectural grid scene."""
    w, h = size
    img = Image.new("RGB", (w, h), (225, 245, 238))
    draw = ImageDraw.Draw(img)
    for y in range(0, h, 36):
        for x in range(0, w, 36):
            if ((x // 36) + (y // 36)) % 2 == 0:
                draw.rectangle([x, y, x + 28, y + 28], fill=(16, 128, 92))
            else:
                draw.ellipse([x + 6, y + 6, x + 22, y + 22], fill=(20, 82, 130))
    return img


def test_visual_identity_benchmark_cropped_rotated_burst_resized(tmp_path: Path) -> None:
    drive = tmp_path / "VisionBenchmark"
    drive.mkdir()

    base = _make_rich_sunset_scene((640, 480))
    orig_path = drive / "IMG_20250714_180000.png"
    base.save(orig_path)

    # 1. Resized & compressed WhatsApp variant
    resized_path = drive / "sunset_whatsapp_resized.jpg"
    base.resize((320, 240), Image.Resampling.LANCZOS).save(resized_path, quality=72)

    # 2. Cropped (~14% border crop) & slight color warmth edit
    cropped = base.crop((44, 34, 596, 446))
    cropped = ImageEnhance.Color(cropped).enhance(1.12)
    cropped_path = drive / "sunset_cropped_edited.jpg"
    cropped.save(cropped_path, quality=85)

    # 3. 90-degree rotated variant (Stage B pHash/dHash fails completely on 90° rotation; Stage C catches it!)
    rotated_path = drive / "sunset_rotated_90.jpg"
    base.rotate(90, expand=True).save(rotated_path, quality=88)

    # 4. Burst sequence variant (slight pan + brightness shift, 2 seconds later)
    burst = base.crop((20, 8, 636, 476)).resize((640, 480), Image.Resampling.BILINEAR)
    burst = ImageEnhance.Brightness(burst).enhance(1.06)
    burst_path = drive / "IMG_20250714_180002.jpg"
    burst.save(burst_path, quality=88)

    # 5. Completely distinct scene (MUST NOT match sunset group!)
    distinct_path = drive / "distinct_emerald_grid.png"
    _make_distinct_forest_checker((640, 480)).save(distinct_path)

    # Measure direct 512-D cosine similarities
    vision = VisionEmbeddingEngine()
    items = [
        (1, str(orig_path), False),
        (2, str(resized_path), False),
        (3, str(cropped_path), False),
        (4, str(rotated_path), False),
        (5, str(burst_path), False),
        (6, str(distinct_path), False),
    ]
    blobs = dict(vision.embed_files_batch(items))
    vecs = {fid: np.frombuffer(b, dtype=np.float32) for fid, b in blobs.items()}

    sim_resized = float(np.dot(vecs[1], vecs[2])) * 100.0
    sim_cropped = float(np.dot(vecs[1], vecs[3])) * 100.0
    sim_rotated = float(np.dot(vecs[1], vecs[4])) * 100.0
    sim_burst = float(np.dot(vecs[1], vecs[5])) * 100.0
    sim_distinct = float(np.dot(vecs[1], vecs[6])) * 100.0

    print(
        f"[Vision Benchmark ({vision.accelerator_info.display_label})] "
        f"Resized={sim_resized:.1f}% | Cropped={sim_cropped:.1f}% | "
        f"Rotated90={sim_rotated:.1f}% | Burst={sim_burst:.1f}% | Distinct={sim_distinct:.1f}%"
    )

    assert sim_resized >= 90.0
    assert sim_cropped >= 80.0
    assert sim_rotated >= 80.0
    assert sim_burst >= 88.0
    assert sim_distinct < 70.0

    # End-to-end 3-stage pipeline check at 80% threshold
    db = DatabaseManager(tmp_path / "bench.db")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "bench.db")).scan(drive)
        engine = DeduplicationEngine(db, vision_engine=vision)
        summary = engine.run_full_deduplication(scan_res.run_id, similarity_threshold=80.0)

        assert summary.visual_group_count == 1
        assert summary.visual_duplicate_files == 4  # All 4 sunset variants grouped with original!

        with db.read_cursor() as cur:
            grp = cur.execute(
                "SELECT group_id, match_reason, keeper_file_id, file_count FROM duplicate_groups WHERE run_id = ?",
                (scan_res.run_id,),
            ).fetchone()
            distinct_row = cur.execute(
                "SELECT dup_group_id, is_keeper FROM files WHERE run_id = ? AND filename = 'distinct_emerald_grid.png'",
                (scan_res.run_id,),
            ).fetchone()
            orig_row = cur.execute(
                "SELECT file_id, is_keeper FROM files WHERE run_id = ? AND filename = 'IMG_20250714_180000.png'",
                (scan_res.run_id,),
            ).fetchone()

        assert grp is not None
        assert int(grp["file_count"]) == 5
        assert grp["match_reason"]
        assert distinct_row["dup_group_id"] is None
        assert int(distinct_row["is_keeper"]) == 1
        assert int(orig_row["is_keeper"]) == 1

        # Verify Keep Both/All & Auto-Select Best Originals action helpers
        gid = int(grp["group_id"])
        engine.keep_all_in_group(scan_res.run_id, gid)
        with db.read_cursor() as cur:
            non_keepers = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND dup_group_id = ? AND is_keeper = 0",
                (scan_res.run_id, gid),
            ).fetchone()[0]
        assert int(non_keepers) == 0

        engine.auto_select_best_originals(scan_res.run_id, gid)
        with db.read_cursor() as cur:
            non_keepers_after = cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND dup_group_id = ? AND is_keeper = 0",
                (scan_res.run_id, gid),
            ).fetchone()[0]
        assert int(non_keepers_after) == 4
    finally:
        db.close_all()


def test_additive_sqlite_migration_preserves_existing_data(tmp_path: Path) -> None:
    """Verify upgrading an older MitoDAM v1 SQLite DB adds new columns cleanly without data loss."""
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE volumes (
            volume_id INTEGER PRIMARY KEY AUTOINCREMENT,
            serial_number TEXT NOT NULL UNIQUE,
            drive_letter TEXT NOT NULL,
            label TEXT, filesystem TEXT NOT NULL,
            partition_style TEXT, media_type TEXT,
            total_bytes INTEGER NOT NULL, free_bytes INTEGER NOT NULL,
            last_seen_utc TEXT NOT NULL
        );
        CREATE TABLE duplicate_groups (
            group_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            match_type TEXT NOT NULL,
            similarity_score REAL NOT NULL,
            keeper_file_id INTEGER,
            file_count INTEGER NOT NULL DEFAULT 0,
            reclaimable_bytes INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE files (
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            rel_path TEXT NOT NULL,
            parent_rel_dir TEXT NOT NULL,
            filename TEXT NOT NULL,
            extension TEXT NOT NULL,
            category TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            partial_blake3 BLOB,
            blake3_hash BLOB,
            phash INTEGER,
            dhash INTEGER,
            resolved_datetime TEXT,
            dup_group_id INTEGER,
            cluster_id INTEGER
        );
        INSERT INTO volumes (serial_number, drive_letter, label, filesystem, total_bytes, free_bytes, last_seen_utc)
        VALUES ('OLD-1111', 'D:\\', 'OldDrive', 'NTFS', 1000, 500, '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    db = DatabaseManager(db_path)
    db.initialize()
    try:
        with db.read_cursor() as cur:
            f_cols = {r[1] for r in cur.execute("PRAGMA table_info(files)").fetchall()}
            g_cols = {r[1] for r in cur.execute("PRAGMA table_info(duplicate_groups)").fetchall()}
            vol_cnt = cur.execute("SELECT COUNT(*) FROM volumes WHERE serial_number = 'OLD-1111'").fetchone()[0]
        assert "vision_embedding" in f_cols
        assert "embedding_model" in f_cols
        assert "match_reason" in g_cols
        assert int(vol_cnt) == 1
    finally:
        db.close_all()
