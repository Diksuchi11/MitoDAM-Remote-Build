"""Phase D parallel: date-repair confidence/audit, rename collisions,
semantic event clustering, universal taxonomy, synthetic pipeline
copy -> dry-run -> execute -> rollback byte-for-byte."""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

from mitodam.config import AppSettings
from mitodam.core.date_repair import (
    DateCandidate, plan_collision_safe_renames, resolve_capture_date)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.event_clustering import ClusterItem, cluster_event_items
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer, load_events_taxonomy
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager

UTC = timezone.utc
NOW = datetime(2026, 12, 18, tzinfo=UTC)


def C(src, y, m=6, d=15, hh=10):
    return DateCandidate(src, datetime(y, m, d, hh, tzinfo=UTC))


def test_precedence_exif_over_filename():
    r = resolve_capture_date([C("FILENAME", 2024), C("EXIF", 2024)], now=NOW)
    assert r.source == "EXIF" and r.confidence >= 0.95
    assert r.audit["rule"] == "precedence"


def test_wrong_camera_clock_filename_folder_agree():
    r = resolve_capture_date(
        [C("EXIF", 2019), C("FILENAME", 2024), C("FOLDER_DATE", 2024)], now=NOW)
    assert r.source == "FILENAME" and r.dt.year == 2024
    assert r.audit["rule"] == "wrong_camera_clock_filename_folder_agree"
    assert r.confidence <= 0.82


def test_lone_disagreement_never_overrides_exif():
    r = resolve_capture_date([C("EXIF", 2019), C("FILENAME", 2024)], now=NOW)
    assert r.source == "EXIF"


def test_insane_and_future_rejected_filesystem_fallback():
    r = resolve_capture_date(
        [C("EXIF", 1970), C("FILENAME", 2030), C("FILESYSTEM", 2025)], now=NOW)
    assert r.source == "FILESYSTEM" and r.confidence == 0.30
    assert len(r.audit["rejected"]) == 2


def test_no_candidate():
    r = resolve_capture_date([], now=NOW)
    assert r.dt is None and r.confidence == 0.0


def test_rename_collisions_disk_planned_case_reserved():
    plan = plan_collision_safe_renames(
        [("a", "20240615_100000.jpg"), ("b", "20240615_100000.JPG"),
         ("c", "20240615_100000.jpg"), ("d", "CON.jpg")],
        existing_names={"20240615_100000.jpg"})
    assert plan == {"a": "20240615_100000_01.jpg", "b": "20240615_100000_02.jpg",
                    "c": "20240615_100000_03.jpg", "d": "CON_file.jpg"}


def _item(i, minutes, lat=None, lon=None, tags=()):
    return ClusterItem(i, datetime(2024, 6, 15, 10, tzinfo=UTC)
                       + timedelta(minutes=minutes), lat, lon, tags)


def test_cluster_time_gap_and_semantic_split():
    items = [_item(1, 0, tags=("Wedding",)), _item(2, 30, tags=("Wedding",)),
             _item(3, 70, tags=("Birthday",)), _item(4, 400)]
    groups = cluster_event_items(items)
    assert [[i.file_id for i in g] for g in groups] == [[1, 2], [3], [4]]


def test_cluster_gps_jitter_same_minute_no_split_real_move_splits():
    rome, milan = (41.90, 12.49), (45.46, 9.19)
    jitter = [_item(1, 0, *rome), _item(2, 1, *milan)]
    assert len(cluster_event_items(jitter)) == 1
    moved = [_item(1, 0, *rome), _item(2, 60, *milan)]
    assert len(cluster_event_items(moved)) == 2


def test_taxonomy_universal_data_driven():
    tax = load_events_taxonomy()
    assert len(tax["events"]) >= 30
    universal = [e for e in tax["events"] if e.get("category")]
    assert len(universal) >= 15
    for e in universal:
        assert e["keywords"] and e["semantic_anchors"] and e["folder_name"]


def _photo(path: Path, colour, exif_dt=None, gps=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (320, 240), colour)
    exif = Image.Exif()
    if exif_dt:
        exif[36867] = exif_dt  # DateTimeOriginal
        exif[271] = "TestCam"
    if gps:
        exif[34853] = {1: "N", 2: (41.0, 54.0, 0.0), 3: "E", 4: (12.0, 29.0, 0.0)}
    img.save(path, exif=exif.tobytes() if exif_dt or gps else b"")


def _snapshot(root: Path):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_synthetic_pipeline_dry_execute_rollback(tmp_path):
    drive = tmp_path / "MediaDrive"
    _photo(drive / "DCIM" / "IMG_0001.jpg", (200, 30, 30),
           "2024:06:15 10:00:00", gps=True)
    _photo(drive / "DCIM" / "IMG_0002.jpg", (30, 200, 30),
           "2024:06:15 10:20:00", gps=True)
    _photo(drive / "Downloads" / "20240615_104500.jpg", (30, 30, 200))
    _photo(drive / "Windows" / "System32" / "wallpaper.jpg", (10, 10, 10),
           "2024:06:15 11:00:00")
    before = _snapshot(drive)
    db = DatabaseManager(tmp_path / "phaseD.db")
    db.initialize()
    settings = AppSettings(db_path=tmp_path / "phaseD.db")
    try:
        scan = DriveScanner(db, settings).scan(drive)
        MetadataEngine(db, settings).process_run_metadata(scan.run_id)
        org = EventOrganizer(db, settings,
                             gazetteer=OfflineGazetteer(tmp_path / "gaz.sqlite")
                             ).organize_run(scan.run_id)
        assert org.media_assigned >= 3
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(scan.run_id)
        assert _snapshot(drive) == before, "dry-run moved bytes"
        tx.execute_plan(scan.run_id)
        assert (drive / "Windows" / "System32" / "wallpaper.jpg").exists(), \
            "system file must never move"
        tx.rollback_run(scan.run_id)
        assert _snapshot(drive) == before, "rollback not byte-for-byte"
    finally:
        db.close_all()
