"""Unit tests for meter-based GPS precision, tight visual-neighbor timestamp repair & folder-mode KPIs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.metadata_engine import MetadataEngine
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer, haversine_meters
from mitodam.db.connection import DatabaseManager
from mitodam.workers.vision_embedder import embedding_to_blob


def test_meter_based_gps_clustering_and_legacy_km_compat(tmp_path: Path) -> None:
    # 1. Verify backward compatibility for legacy gps_split_km parameter
    legacy = AppSettings(gps_split_km=1.5)
    assert legacy.resolved_gps_split_meters == 1500.0
    modern = AppSettings(gps_split_meters=100.0)
    assert modern.resolved_gps_split_meters == 100.0

    # Two GPS points ~250 meters apart in Seattle (0.00225 deg latitude ≈ 250.2 m)
    lat_a, lon_a = 47.60620, -122.33210
    lat_b, lon_b = 47.60845, -122.33210
    dist_m = haversine_meters(lat_a, lon_a, lat_b, lon_b)
    assert 230.0 <= dist_m <= 270.0

    drive = tmp_path / "GeoMeterDrive"
    drive.mkdir()
    for name in ("IMG_20250810_140000.jpg", "IMG_20250810_140500.jpg"):
        img = Image.new("RGB", (320, 240), (60, 120, 180))
        img.save(drive / name, format="JPEG")

    db = DatabaseManager(tmp_path / "geo.db")
    db.initialize()
    gaz = OfflineGazetteer(tmp_path / "gaz.sqlite")
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "geo.db")).scan(drive)
        MetadataEngine(db, AppSettings(db_path=tmp_path / "geo.db")).process_run_metadata(scan_res.run_id)
        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET gps_lat = ?, gps_lon = ? WHERE run_id = ? AND filename = ?",
                (lat_a, lon_a, scan_res.run_id, "IMG_20250810_140000.jpg"),
            )
            conn.execute(
                "UPDATE files SET gps_lat = ?, gps_lon = ? WHERE run_id = ? AND filename = ?",
                (lat_b, lon_b, scan_res.run_id, "IMG_20250810_140500.jpg"),
            )

        # With 100 m split radius, 250 m separation splits cleanly into 2 clusters
        org_tight = EventOrganizer(
            db, AppSettings(db_path=tmp_path / "geo.db", gps_split_meters=100.0), gazetteer=gaz
        ).organize_run(scan_res.run_id)
        assert org_tight.clusters_created == 2

        # With 500 m split radius, 250 m separation stays in 1 single cluster
        org_wide = EventOrganizer(
            db, AppSettings(db_path=tmp_path / "geo.db", gps_split_meters=500.0), gazetteer=gaz
        ).organize_run(scan_res.run_id)
        assert org_wide.clusters_created == 1
    finally:
        db.close_all()


def test_tight_visual_neighbor_timestamp_prediction_and_manual_override(tmp_path: Path) -> None:
    drive = tmp_path / "VisualRepairDrive"
    drive.mkdir()

    # Two timestamped reference photos 3 hours apart + one undated photo visually matching the 10:00 photo
    for name, color in (
        ("IMG_20250615_100000.jpg", (40, 140, 210)),
        ("IMG_20250615_130000.jpg", (210, 90, 40)),
        ("undated_same_spot.jpg", (42, 142, 208)),
    ):
        img = Image.new("RGB", (320, 240), color)
        ImageDraw.Draw(img).ellipse([80, 60, 240, 180], fill=(245, 220, 120))
        img.save(drive / name, format="JPEG")

    settings = AppSettings(
        db_path=tmp_path / "repair.db",
        gps_split_meters=100.0,
        visual_neighbor_window_minutes=15.0,
    )
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        meta = MetadataEngine(db, settings)
        meta.process_run_metadata(scan_res.run_id, repair_missing=False)

        # Assign synthetic unit embeddings: undated photo matches the 10:00 reference (cosine ~ 0.99), not 13:00
        vec_morning = np.zeros(512, dtype=np.float32)
        vec_morning[0] = 1.0
        vec_target = np.zeros(512, dtype=np.float32)
        vec_target[0] = 0.99
        vec_target[1] = float(np.sqrt(1.0 - 0.99 * 0.99))
        vec_afternoon = np.zeros(512, dtype=np.float32)
        vec_afternoon[10] = 1.0

        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET vision_embedding = ?, fs_mtime_utc = '2025-06-15T10:00:00Z' WHERE filename = 'IMG_20250615_100000.jpg'",
                (embedding_to_blob(vec_morning),),
            )
            conn.execute(
                "UPDATE files SET vision_embedding = ?, fs_mtime_utc = '2025-06-15T13:00:00Z' WHERE filename = 'IMG_20250615_130000.jpg'",
                (embedding_to_blob(vec_afternoon),),
            )
            conn.execute(
                "UPDATE files SET vision_embedding = ?, fs_mtime_utc = '2025-06-15T10:03:00Z', timestamp_source = 'FILESYSTEM' WHERE filename = 'undated_same_spot.jpg'",
                (embedding_to_blob(vec_target),),
            )

        repaired_vis, repaired_fld = meta.repair_missing_timestamps(scan_res.run_id)
        assert repaired_vis == 1
        assert repaired_fld == 0

        with db.read_cursor() as cur:
            row = cur.execute(
                "SELECT file_id, resolved_datetime, timestamp_source FROM files WHERE filename = 'undated_same_spot.jpg'"
            ).fetchone()
        assert row is not None
        assert row["timestamp_source"] == "REPAIRED_VISUAL"
        # Anchored tightly 3 minutes after the 10:00:00 visual reference (not drifted to 11:30 or 13:00!)
        assert row["resolved_datetime"] == "2025-06-15T10:03:00Z"

        # Manual override afterward stays protected across re-runs
        fid = int(row["file_id"])
        meta.set_manual_timestamp(fid, "2025-06-15T10:01:45Z")
        meta.process_run_metadata(scan_res.run_id, repair_missing=True)
        with db.read_cursor() as cur:
            row2 = cur.execute(
                "SELECT resolved_datetime, timestamp_source FROM files WHERE file_id = ?",
                (fid,),
            ).fetchone()
        assert row2["timestamp_source"] == "MANUAL_EDIT"
        assert row2["resolved_datetime"] == "2025-06-15T10:01:45Z"
    finally:
        db.close_all()
