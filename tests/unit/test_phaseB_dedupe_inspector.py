"""Phase B workstream 2: dedupe gating, quarantine dry-run/rollback,
duplicate-inspector back-end, deterministic master selection.

Regression tests for defects found 2026-12-15:
- keeper score resolution term was unbounded (pixels/10000), so a blurry
  48MP upscale with no EXIF beat a sharp 12MP original by ~3500 points;
- Stage B LSH (8x8-bit bands) missed pairs whose hash differences touch
  every byte (sim 87.5, no shared band -> never Stage C embedded);
- auto-select over overlapping exact+visual groups was order-dependent
  and could leave two survivors;
- dry-run preview destination differed from executed destination when the
  quarantine target already existed on disk;
- rollback silently overwrote a new file created at the original path.
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine, compute_keeper_score
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.photo_quality import PhotoQualityMetrics
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.workers.hash_pool import uint64_to_signed64


# ---------------------------------------------------------------- helpers

def _q(sharp: float, exp: float = 90.0) -> PhotoQualityMetrics:
    return PhotoQualityMetrics(overall_score=sharp, sharpness_score=sharp, exposure_score=exp)


def _make_db(tmp_path: Path, root: Path) -> tuple[DatabaseManager, int]:
    db = DatabaseManager(tmp_path / "phaseb.db")
    db.initialize()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO volumes (serial_number, drive_letter, filesystem, total_bytes, "
            "free_bytes, last_seen_utc) VALUES ('PB', 'C', 'NTFS', 1000000, 500000, '2026-12-15T00:00:00Z')"
        )
        cur = conn.execute(
            "INSERT INTO scan_runs (volume_id, root_path, status, started_utc, updated_utc) "
            "VALUES (1, ?, 'DEDUPED', '2026-12-15T00:00:00Z', '2026-12-15T00:00:00Z')",
            (str(root),),
        )
        run_id = int(cur.lastrowid)
    return db, run_id


def _add_file(db: DatabaseManager, run_id: int, name: str, **kw) -> int:
    cols = {
        "rel_path": name, "parent_rel_dir": "", "filename": name,
        "extension": Path(name).suffix.lower(), "category": "PHOTO",
        "size_bytes": 100_000, "width": 4000, "height": 3000,
        "is_keeper": 1,
    }
    cols.update(kw)
    keys = ", ".join(cols)
    marks = ", ".join("?" for _ in cols)
    with db.transaction() as conn:
        cur = conn.execute(
            f"INSERT INTO files (run_id, {keys}) VALUES (?, {marks})",
            (run_id, *cols.values()),
        )
        return int(cur.lastrowid)


def _scene(path: Path, seed: int = 42, size: tuple[int, int] = (640, 480)) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size, (30, 80, 160))
    d = ImageDraw.Draw(img)
    for _ in range(24):
        x, y = rng.randrange(size[0] - 140), rng.randrange(size[1] - 120)
        d.ellipse(
            [x, y, x + rng.randrange(40, 140), y + rng.randrange(40, 120)],
            fill=tuple(rng.randrange(256) for _ in range(3)),
        )
    img.save(path, quality=95)
    return img


def _snapshot(root: Path) -> dict[str, str]:
    snap = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for fn in filenames:
            full = Path(dirpath) / fn
            snap[str(full.relative_to(root))] = hashlib.sha256(full.read_bytes()).hexdigest()
    return snap


# ------------------------------------------------------- master selection

def test_keeper_sharp_original_beats_blurry_upscale() -> None:
    base = dict(
        size_bytes=4_000_000, extension=".jpg",
        exif_datetime="2024-07-14T10:00:00", gps_lat=17.38,
        fs_mtime_utc="2024-07-14T10:00:00", rel_path="IMG_1.jpg",
        filename="IMG_1.jpg", camera_model="Cam",
    )
    sharp12 = compute_keeper_score(width=4000, height=3000, quality_metrics=_q(95), **base)
    blurry48 = compute_keeper_score(
        width=8000, height=6000, quality_metrics=_q(5),
        **{**base, "exif_datetime": None, "gps_lat": None,
           "camera_model": None, "size_bytes": 9_000_000},
    )
    assert sharp12 > blurry48


def test_keeper_resolution_and_exif_ordering() -> None:
    base = dict(
        size_bytes=4_000_000, extension=".jpg",
        exif_datetime="2024-07-14T10:00:00", gps_lat=17.38,
        fs_mtime_utc="2024-07-14T10:00:00", rel_path="IMG_1.jpg",
        filename="IMG_1.jpg", camera_model="Cam",
    )
    orig = compute_keeper_score(width=4000, height=3000, quality_metrics=_q(80), **base)
    half = compute_keeper_score(width=2000, height=1500, quality_metrics=_q(80), **base)
    assert orig > half + 50  # full-res original clearly beats half-resize
    no_exif = compute_keeper_score(
        width=4000, height=3000, quality_metrics=_q(80),
        **{**base, "exif_datetime": None, "gps_lat": None, "camera_model": None},
    )
    assert orig > no_exif  # EXIF completeness breaks same-res/sharpness ties


def test_auto_select_overlapping_groups_one_survivor(tmp_path: Path) -> None:
    """Exact {A,B} + visual {A,C} overlapping on A: exactly one survivor,
    regardless of group creation order (visual group inserted first)."""
    root = tmp_path / "drive"; root.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        _scene(root / name, seed=7)
    db, run_id = _make_db(tmp_path, root)
    try:
        # A: small copy; B: exact copy of A with cleaner name; C: full original.
        a = _add_file(db, run_id, "a.jpg", width=2000, height=1500, size_bytes=90_000)
        b = _add_file(db, run_id, "b.jpg", width=2000, height=1500, size_bytes=90_000)
        c = _add_file(db, run_id, "c.jpg", width=4000, height=3000, size_bytes=400_000,
                      exif_datetime="2024-07-14T10:00:00", gps_lat=17.38, camera_model="Cam")
        with db.transaction() as conn:
            # Visual group first (lower group_id) — the order that used to
            # resurrect A when the exact group was processed afterwards.
            gv = conn.execute(
                "INSERT INTO duplicate_groups (run_id, match_type, match_reason, "
                "similarity_score, keeper_file_id, file_count, reclaimable_bytes) "
                "VALUES (?, 'VISUAL', '90% Visual Match', 90.0, ?, 2, 90000)",
                (run_id, c),
            ).lastrowid
            ge = conn.execute(
                "INSERT INTO duplicate_groups (run_id, match_type, match_reason, "
                "similarity_score, keeper_file_id, file_count, reclaimable_bytes) "
                "VALUES (?, 'EXACT', '100% Exact Byte Match', 100.0, ?, 2, 90000)",
                (run_id, a),
            ).lastrowid
            conn.execute("UPDATE files SET dup_group_id=?, is_keeper=0 WHERE file_id=?", (gv, a))
            conn.execute("UPDATE files SET dup_group_id=?, is_keeper=0 WHERE file_id=?", (ge, b))
            conn.execute("UPDATE files SET dup_group_id=? WHERE file_id=?", (gv, c))
        eng = DeduplicationEngine(db, AppSettings(db_path=tmp_path / "phaseb.db"))
        eng.auto_select_best_originals(run_id)
        with db.read_cursor() as cur:
            keepers = [int(r[0]) for r in cur.execute(
                "SELECT file_id FROM files WHERE run_id=? AND is_keeper=1", (run_id,)
            ).fetchall()]
            total = cur.execute(
                "SELECT reclaimable_bytes FROM scan_runs WHERE run_id=?", (run_id,)
            ).fetchone()[0]
        assert keepers == [c]  # one survivor: the full-res EXIF original
        assert int(total) == 180_000  # both small copies, counted once each
        # Idempotent / deterministic on re-run.
        eng.auto_select_best_originals(run_id)
        with db.read_cursor() as cur:
            keepers2 = [int(r[0]) for r in cur.execute(
                "SELECT file_id FROM files WHERE run_id=? AND is_keeper=1", (run_id,)
            ).fetchall()]
        assert keepers2 == [c]
    finally:
        db.close_all()


# ------------------------------------------------------------ LSH gating

def test_lsh_candidate_spread_bit_differences(tmp_path: Path) -> None:
    """pHash/dHash differing by 1 bit in every byte (sim 87.5) share no
    8-bit band; the pair must still become Stage C candidates."""
    root = tmp_path / "drive"; root.mkdir()
    db, run_id = _make_db(tmp_path, root)
    try:
        diff = sum(1 << (8 * i) for i in range(8))  # hamming 8, every byte touched
        f1 = _add_file(db, run_id, "x.jpg", phash=uint64_to_signed64(0),
                       dhash=uint64_to_signed64(0))
        f2 = _add_file(db, run_id, "y.jpg", phash=uint64_to_signed64(diff),
                       dhash=uint64_to_signed64(diff))
        _add_file(db, run_id, "z.jpg", phash=uint64_to_signed64(0xAAAAAAAAAAAAAAAA),
                  dhash=uint64_to_signed64(0x5555555555555555))
        eng = DeduplicationEngine(db, AppSettings(db_path=tmp_path / "phaseb.db"))
        cand = eng._lsh_candidate_file_ids(run_id=run_id, threshold=88.0, categories=None)
        assert f1 in cand and f2 in cand
    finally:
        db.close_all()


def test_lsh_candidate_rotated_and_cropped_at_default_threshold(tmp_path: Path) -> None:
    """Rotated copies (companion dHash match) and cropped copies (Stage B
    sim ~80) must be Stage C candidates even at the shipped 97 threshold;
    the old gate floor + pHash-blended companion score excluded both."""
    root = tmp_path / "drive"; root.mkdir()
    db, run_id = _make_db(tmp_path, root)
    try:
        orig_ph, orig_dh = 0x0123456789ABCDEF, 0xFEDCBA9876543210
        rot_dh = 0x0F0F0F0F0F0F0F0F
        orig = _add_file(
            db, run_id, "orig.jpg",
            phash=uint64_to_signed64(orig_ph), dhash=uint64_to_signed64(orig_dh),
            dhash_rot90=uint64_to_signed64(rot_dh),
        )
        rotated = _add_file(
            db, run_id, "rotated.jpg",
            phash=uint64_to_signed64(orig_ph ^ 0xFFFFFFFF00000000),
            dhash=uint64_to_signed64(rot_dh ^ 0b101),  # hamming 2 from companion
        )
        # Cropped: ~13 weighted hash bits differ -> Stage B sim ~80.
        crop_ph = orig_ph ^ sum(1 << (4 * i) for i in range(10))
        crop_dh = orig_dh ^ sum(1 << (6 * i) for i in range(8))
        cropped = _add_file(
            db, run_id, "cropped.jpg",
            phash=uint64_to_signed64(crop_ph), dhash=uint64_to_signed64(crop_dh),
        )
        _add_file(db, run_id, "unrelated.jpg",
                  phash=uint64_to_signed64(0xAAAAAAAAAAAAAAAA),
                  dhash=uint64_to_signed64(0x5555555555555555))
        eng = DeduplicationEngine(db, AppSettings(db_path=tmp_path / "phaseb.db"))
        cand = eng._lsh_candidate_file_ids(run_id=run_id, threshold=97.0, categories=None)
        assert orig in cand and rotated in cand and cropped in cand
    finally:
        db.close_all()


# -------------------------------------------------------- inspector data

def test_inspector_groups_complete_preview(tmp_path: Path) -> None:
    root = tmp_path / "drive"; root.mkdir()
    for name in ("orig.jpg", "copy.jpg"):
        _scene(root / name, seed=11)
    db, run_id = _make_db(tmp_path, root)
    try:
        orig = _add_file(db, run_id, "orig.jpg", size_bytes=400_000,
                         exif_datetime="2024-07-14T10:00:00", gps_lat=17.38,
                         camera_model="Cam", keeper_score=300.0, sharpness_score=1234.5)
        copy = _add_file(db, run_id, "copy.jpg", width=2000, height=1500,
                         size_bytes=90_000, keeper_score=180.0)
        with db.transaction() as conn:
            gid = conn.execute(
                "INSERT INTO duplicate_groups (run_id, match_type, match_reason, "
                "similarity_score, keeper_file_id, file_count, reclaimable_bytes) "
                "VALUES (?, 'VISUAL', '93% Visual Match', 93.0, ?, 2, 90000)",
                (run_id, orig),
            ).lastrowid
            conn.execute("UPDATE files SET dup_group_id=?, is_keeper=1 WHERE file_id=?", (gid, orig))
            conn.execute("UPDATE files SET dup_group_id=?, is_keeper=0 WHERE file_id=?", (gid, copy))
        eng = DeduplicationEngine(db, AppSettings(db_path=tmp_path / "phaseb.db"))
        groups = eng.get_duplicate_inspector_groups(run_id)
        assert len(groups) == 1
        g = groups[0]
        assert g["group_id"] == gid and g["match_type"] == "VISUAL"
        assert g["similarity_score"] == 93.0 and g["keeper_file_id"] == orig
        assert g["component_master_file_id"] == orig
        members = g["members"]
        assert [m["file_id"] for m in members] == [orig, copy]  # master first
        master, dup = members
        assert master["is_master"] is True and master["will_quarantine"] is False
        assert master["quarantine_destination"] is None
        assert master["width"] == 4000 and master["height"] == 3000
        assert master["size_bytes"] == 400_000 and master["sharpness_score"] == 1234.5
        assert master["full_path"].endswith("orig.jpg") and master["keeper_reason"]
        assert dup["is_master"] is False and dup["will_quarantine"] is True
        assert dup["similarity_score"] == 93.0
        assert dup["quarantine_destination"] and "copy.jpg" in dup["quarantine_destination"]
        assert "_MitoDAM_Archive_Recovery" in dup["quarantine_destination"]
    finally:
        db.close_all()


# ------------------------------------------- dry-run / execute / rollback

def _drive_with_transforms(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    drive = tmp_path / "drive"; drive.mkdir()
    img = _scene(drive / "IMG_orig.jpg", seed=42)
    img.resize((320, 240)).save(drive / "IMG_resized.jpg", quality=68)          # resized+recompressed
    ImageEnhance.Brightness(img).enhance(1.25).save(drive / "IMG_bright.jpg", quality=85)
    img.crop((32, 24, 608, 456)).save(drive / "IMG_cropped.jpg", quality=85)
    img.transpose(Image.ROTATE_90).save(drive / "IMG_rotated.jpg", quality=85)
    shutil.copyfile(drive / "IMG_orig.jpg", drive / "IMG_orig (1).jpg")          # exact copy
    _scene(drive / "IMG_other.jpg", seed=99)                                      # distinct
    return drive, _snapshot(drive)


def test_dry_run_preview_matches_execute_and_moves_nothing(tmp_path: Path) -> None:
    drive, before = _drive_with_transforms(tmp_path)
    settings = AppSettings(db_path=tmp_path / "tx.db")
    db = DatabaseManager(settings.db_path); db.initialize()
    try:
        scan = DriveScanner(db, settings).scan(drive)
        DeduplicationEngine(db, settings).run_full_deduplication(
            scan.run_id, similarity_threshold=80.0)
        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(scan.run_id)
        assert dry.quarantine_count >= 2
        assert _snapshot(drive) == before  # dry-run moved nothing

        # A previous run already left a file at a quarantine destination:
        # the preview must show the destination execute will really use.
        with db.read_cursor() as cur:
            qplan = [dict(r) for r in cur.execute(
                "SELECT file_id, src_path, dst_path FROM plan_items "
                "WHERE run_id=? AND action_type='QUARANTINE'", (scan.run_id,)).fetchall()]
        blocker = Path(qplan[0]["dst_path"])
        blocker.parent.mkdir(parents=True, exist_ok=True)
        blocker.write_bytes(b"PRE-EXISTING FROM PREVIOUS RUN")
        tx.build_dry_run_plan(scan.run_id)
        with db.read_cursor() as cur:
            preview = {int(r["file_id"]): str(r["dst_path"]) for r in cur.execute(
                "SELECT file_id, dst_path FROM plan_items "
                "WHERE run_id=? AND action_type='QUARANTINE'", (scan.run_id,)).fetchall()}
        assert _snapshot(drive) == {**before, str(blocker.relative_to(drive)):
                                    hashlib.sha256(b"PRE-EXISTING FROM PREVIOUS RUN").hexdigest()}
        ex = tx.execute_plan(scan.run_id)
        assert ex.failed_count == 0
        with db.read_cursor() as cur:
            executed = {int(r["file_id"]): str(r["dst_path"]) for r in cur.execute(
                "SELECT p.file_id, t.dst_path FROM transaction_log t "
                "JOIN plan_items p ON p.plan_id=t.plan_id "
                "WHERE t.run_id=? AND t.action_type='QUARANTINE' AND t.status='COMMITTED'",
                (scan.run_id,)).fetchall()}
        assert executed == preview  # preview listed exactly what execute quarantined
        assert blocker.read_bytes() == b"PRE-EXISTING FROM PREVIOUS RUN"
    finally:
        db.close_all()


def test_quarantine_rollback_byte_for_byte_transforms(tmp_path: Path) -> None:
    drive, before = _drive_with_transforms(tmp_path)
    settings = AppSettings(db_path=tmp_path / "tx.db")
    db = DatabaseManager(settings.db_path); db.initialize()
    try:
        scan = DriveScanner(db, settings).scan(drive)
        DeduplicationEngine(db, settings).run_full_deduplication(
            scan.run_id, similarity_threshold=80.0)
        # Transaction-layer coverage for every transform kind, including any
        # the visual gate legitimately held back at this threshold: mark the
        # transform copies non-keeper (as a confirmed duplicate group would).
        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET is_keeper=0 WHERE run_id=? AND filename IN "
                "('IMG_resized.jpg','IMG_bright.jpg','IMG_cropped.jpg','IMG_rotated.jpg',"
                "'IMG_orig (1).jpg')",
                (scan.run_id,),
            )
            conn.execute(
                "UPDATE files SET is_keeper=1 WHERE run_id=? AND filename IN "
                "('IMG_orig.jpg','IMG_other.jpg')",
                (scan.run_id,),
            )
        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(scan.run_id)
        assert dry.quarantine_count >= 5  # 4 transforms + exact copy
        assert _snapshot(drive) == before
        ex = tx.execute_plan(scan.run_id)
        assert ex.failed_count == 0 and ex.committed_count >= 5
        assert (drive / "IMG_orig.jpg").exists() and (drive / "IMG_other.jpg").exists()
        rb = tx.rollback_run(scan.run_id)
        assert rb.failed_count == 0
        assert _snapshot(drive) == before  # paths + bytes restored exactly
    finally:
        db.close_all()


def test_rollback_never_overwrites_intervening_file(tmp_path: Path) -> None:
    drive, before = _drive_with_transforms(tmp_path)
    settings = AppSettings(db_path=tmp_path / "tx.db")
    db = DatabaseManager(settings.db_path); db.initialize()
    try:
        scan = DriveScanner(db, settings).scan(drive)
        DeduplicationEngine(db, settings).run_full_deduplication(
            scan.run_id, similarity_threshold=80.0)
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(scan.run_id)
        ex = tx.execute_plan(scan.run_id)
        assert ex.failed_count == 0 and ex.committed_count >= 1
        with db.read_cursor() as cur:
            row = cur.execute(
                "SELECT src_path, dst_path FROM transaction_log "
                "WHERE run_id=? AND action_type='QUARANTINE' AND status='COMMITTED' LIMIT 1",
                (scan.run_id,)).fetchone()
        src, dst = Path(row["src_path"]), Path(row["dst_path"])
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"NEW FILE CREATED AFTER QUARANTINE")
        rb = tx.rollback_run(scan.run_id)
        assert rb.failed_count == 1
        assert src.read_bytes() == b"NEW FILE CREATED AFTER QUARANTINE"  # not destroyed
        assert dst.exists()  # quarantined copy still safe in recovery
        # Removing the blocker lets a retry complete byte-for-byte.
        src.unlink()
        rb2 = tx.rollback_run(scan.run_id)
        assert rb2.failed_count == 0
        assert _snapshot(drive) == before
    finally:
        db.close_all()
