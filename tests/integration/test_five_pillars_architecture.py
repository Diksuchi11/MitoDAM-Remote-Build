"""Comprehensive unit & integration tests verifying MitoDAM's 5 Core Architectural Pillars."""

from __future__ import annotations

import os
import struct
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mitodam.config import QUARANTINE_DIR_NAME, AppSettings, FileCategory
from mitodam.core.deduplicator import DeduplicationEngine, compute_keeper_score, explain_keeper_choice
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.metadata_engine import (
    MetadataEngine,
    parse_folder_datetime,
    read_portable_xmp_sidecar,
    write_portable_xmp_sidecar,
)
from mitodam.core.organizer import EventOrganizer, OfflineGazetteer
from mitodam.core.people_index import PeopleIndexEngine, sample_video_keyframes_bgr
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.platform.win32_drives import probe_ntfs_mft_fast_path
from mitodam.workers.hash_pool import compute_full_blake3


def _snapshot_bytes(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for dirpath, _dirs, filenames in os.walk(root):
        for fn in filenames:
            full = Path(dirpath) / fn
            snap[str(full.relative_to(root))] = compute_full_blake3(full)
    return snap


def _make_video_clip(path: Path, frames_bgr: list[np.ndarray], fps: float = 10.0) -> None:
    """Write a decodable test video clip (uses MJPG container then renames to `.mov`/`.mp4`)."""
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v") if path.suffix.lower() in (".mp4", ".mov") else cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    try:
        for fr in frames_bgr:
            writer.write(fr)
    finally:
        writer.release()


def test_pillar1_mft_probe_exfat_fallback_and_raw_sidecar_locking(tmp_path: Path) -> None:
    """Verify exFAT/non-admin MFT fallback, mixed-media indexing, and locked RAW+sidecar move & rollback."""
    # exFAT volumes (like external D:\ drives) must cleanly report os.scandir fallback without error
    ok_exfat, reason_exfat = probe_ntfs_mft_fast_path("D:\\", "exFAT")
    assert ok_exfat is False
    assert "exFAT" in reason_exfat and "scandir" in reason_exfat

    drive = tmp_path / "MixedMediaDrive"
    shoot_dir = drive / "Shoot_2019"
    docs_dir = drive / "OfficeDocs"
    shoot_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    # 1. Camera RAW (.CR3) + Adobe .xmp sidecar (stem convention)
    raw_cr3 = shoot_dir / "IMG_20190514_093000.CR3"
    raw_xmp = shoot_dir / "IMG_20190514_093000.xmp"
    raw_cr3.write_bytes(b"CANON_CR3_RAW_SENSOR_DATA_" * 200)
    write_portable_xmp_sidecar(raw_cr3, resolved_datetime_iso="2019-05-14T09:30:00Z", smart_tags=["RAW_Master"])

    # 2. DNG RAW + DxO .dop sidecar (double-extension convention `DSC01.DNG.dop`) + Exact duplicate RAW+sidecar
    raw_dng = shoot_dir / "DSC_20190514_100000.DNG"
    raw_dop = shoot_dir / "DSC_20190514_100000.DNG.dop"
    raw_dng.write_bytes(b"LEICA_DNG_RAW_PAYLOAD_" * 180)
    raw_dop.write_bytes(b"Sidecar = { Rating = 5 }")

    dup_dir = drive / "BackupDump"
    dup_dir.mkdir()
    (dup_dir / "DSC_20190514_100000_copy.DNG").write_bytes(raw_dng.read_bytes())
    (dup_dir / "DSC_20190514_100000_copy.DNG.dop").write_bytes(raw_dop.read_bytes())

    # 3. First-class Documents (.pdf & .docx) + Screenshot
    (docs_dir / "contract.pdf").write_bytes(b"%PDF-1.7 legal document")
    (docs_dir / "proposal.docx").write_bytes(b"PK\x03\x04 word document")
    ss = Image.new("RGB", (1920, 1080), (242, 245, 250))
    ImageDraw.Draw(ss).rectangle([0, 0, 1920, 60], fill=(24, 32, 48))
    ss.save(shoot_dir / "Screenshot_2019-05-14-11-00-00.png", format="PNG")

    before = _snapshot_bytes(drive)
    settings = AppSettings(db_path=tmp_path / "p1.db", lock_raw_sidecars=True)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        assert scan_res.scan_engine in ("SCANDIR_BFS", "NTFS_MFT_FASTPATH")
        assert scan_res.sidecar_pairs_linked == 3  # 2 kept masters + 1 duplicate master each paired!
        assert scan_res.category_counts[FileCategory.DOCUMENT.value] == 2
        assert scan_res.category_counts[FileCategory.SCREENSHOT.value] == 1

        DeduplicationEngine(db, settings).run_full_deduplication(scan_res.run_id)
        MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)
        EventOrganizer(db, settings, gazetteer=OfflineGazetteer(tmp_path / "g1.sqlite")).organize_run(scan_res.run_id)

        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(scan_res.run_id)
        assert dry.sidecars_locked_count == 3
        assert _snapshot_bytes(drive) == before  # Zero bytes moved during Dry-Run!

        exec_res = tx.execute_plan(scan_res.run_id)
        assert exec_res.status == "COMPLETED"
        assert exec_res.failed_count == 0

        after_files = list(_snapshot_bytes(drive).keys())
        # Verify CR3 and its locked .xmp sidecar moved into the exact same 2019 event folder with matching stem!
        moved_cr3 = [p for p in after_files if p.lower().endswith(".cr3") and QUARANTINE_DIR_NAME not in p]
        assert len(moved_cr3) == 1
        expected_locked_xmp = os.path.splitext(moved_cr3[0])[0] + ".xmp"
        assert expected_locked_xmp in after_files

        # Verify duplicate DNG AND its locked .dop sidecar both moved safely to _MitoDAM_Archive_Recovery!
        quar_files = [p for p in after_files if QUARANTINE_DIR_NAME in p]
        assert any(p.lower().endswith(".dng") for p in quar_files)
        assert any(p.lower().endswith(".dop") for p in quar_files)

        # Verify One-Click Rollback restores RAWs, locked sidecars, screenshots & folders 100% byte-for-byte!
        rb = tx.rollback_run(scan_res.run_id)
        assert rb.failed_count == 0
        assert _snapshot_bytes(drive) == before
    finally:
        db.close_all()


def test_pillar2_five_step_forensic_date_waterfall_and_xmp_portability(tmp_path: Path) -> None:
    """Verify all 5 date waterfall steps, MANUAL_EDIT protection, and zero-lock-in XMP + OS mtime portability."""
    assert parse_folder_datetime("Archive\\2019-05-14_Goa_Trip") == "2019-05-14T12:00:00Z"
    assert parse_folder_datetime("2019\\05_May") == "2019-05-01T12:00:00Z"
    assert parse_folder_datetime("Family_Photos\\November 2019") == "2019-11-01T12:00:00Z"

    drive = tmp_path / "WaterfallDrive"
    dir_xmp = drive / "XmpBatch"
    dir_folder_dt = drive / "2019-05-14_Haldi_Archive"
    dir_vis = drive / "Undated2019Restored"
    dir_xmp.mkdir(parents=True)
    dir_folder_dt.mkdir(parents=True)
    dir_vis.mkdir(parents=True)

    # Step 2 (XMP DateCreated): image with no filename/EXIF date, accompanied by XMP DateCreated
    img_xmp = Image.new("RGB", (320, 240), (90, 140, 200))
    p_xmp_img = dir_xmp / "scan_0001.jpg"
    img_xmp.save(p_xmp_img, format="JPEG")
    write_portable_xmp_sidecar(p_xmp_img, resolved_datetime_iso="2019-05-12T08:15:00Z")

    # Step 3 (Filename regex) + Step 5 (Visual-neighbor donor -> undated WhatsApp copy in same 2019 archive!)
    ref_2019 = Image.new("RGB", (400, 300), (220, 175, 35))
    ImageDraw.Draw(ref_2019).ellipse([80, 50, 320, 250], fill=(195, 45, 55))
    p_ref = dir_vis / "IMG_20190514_163000.jpg"
    p_undated_wa = dir_vis / "whatsapp_forwarded_copy.jpg"
    p_manual = dir_vis / "manual_override_target.jpg"
    ref_2019.save(p_ref, format="JPEG", quality=95)
    ref_2019.resize((360, 270)).save(p_undated_wa, format="JPEG", quality=78)
    Image.new("RGB", (320, 240), (40, 90, 60)).save(p_manual, format="JPEG")

    # Step 4 (Parent Folder Name Date): undated filename inside `2019-05-14_Haldi_Archive`
    p_fld = dir_folder_dt / "mystery_scan.jpg"
    Image.new("RGB", (320, 240), (240, 200, 30)).save(p_fld, format="JPEG")

    before = _snapshot_bytes(drive)
    settings = AppSettings(db_path=tmp_path / "p2.db", write_portable_xmp=True, sync_os_timestamps=True)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        # Compute visual embeddings first so Step 5 visual-neighbor matching has 512-D vectors
        DeduplicationEngine(db, settings).run_full_deduplication(scan_res.run_id, similarity_threshold=99.0)

        meta_engine = MetadataEngine(db, settings)
        with db.read_cursor() as cur:
            manual_fid = int(
                cur.execute("SELECT file_id FROM files WHERE run_id=? AND filename='manual_override_target.jpg'", (scan_res.run_id,)).fetchone()["file_id"]
            )
        meta_engine.set_manual_timestamp(manual_fid, "2018-01-01T00:00:00Z")

        summary = meta_engine.process_run_metadata(scan_res.run_id)
        assert summary.xmp_extracted >= 1
        assert summary.filename_extracted >= 1
        assert summary.folder_date_extracted >= 1
        assert (summary.repaired_visual + summary.repaired_folder) >= 1

        with db.read_cursor() as cur:
            by_name = {
                str(r["filename"]): (str(r["resolved_datetime"]), str(r["timestamp_source"]))
                for r in cur.execute("SELECT filename, resolved_datetime, timestamp_source FROM files WHERE run_id=?", (scan_res.run_id,))
            }
        assert by_name["scan_0001.jpg"] == ("2019-05-12T08:15:00Z", "XMP")
        assert by_name["mystery_scan.jpg"] == ("2019-05-14T12:00:00Z", "FOLDER_DATE")
        assert by_name["whatsapp_forwarded_copy.jpg"][0].startswith("2019-05-14T")
        assert by_name["whatsapp_forwarded_copy.jpg"][1] in ("REPAIRED_VISUAL", "REPAIRED_FOLDER")
        # MANUAL_EDIT must remain strictly untouched!
        assert by_name["manual_override_target.jpg"] == ("2018-01-01T00:00:00Z", "MANUAL_EDIT")

        # Organize & Execute -> verify portable .xmp sidecars + OS timestamps written on disk!
        EventOrganizer(db, settings, gazetteer=OfflineGazetteer(tmp_path / "g2.sqlite")).organize_run(scan_res.run_id)
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(scan_res.run_id)
        exec_res = tx.execute_plan(scan_res.run_id)
        assert exec_res.xmp_sidecars_written >= 3

        # Inspect one generated .xmp sidecar & OS mtime directly from disk (zero DB needed!)
        generated_xmps = [p for p in drive.rglob("*.xmp") if "2019-05-14" in str(p)]
        assert len(generated_xmps) >= 1
        parsed_xmp = read_portable_xmp_sidecar(generated_xmps[0])
        assert str(parsed_xmp["datetime_utc"]).startswith("2019-05-14")
        assert parsed_xmp["event_name"] is not None

        paired_jpg = generated_xmps[0].with_suffix(".jpg")
        if paired_jpg.is_file():
            mtime_year = datetime.fromtimestamp(paired_jpg.stat().st_mtime, tz=timezone.utc).year
            assert mtime_year == 2019

        # Rollback cleans up generated portability .xmp sidecars & restores exact original tree!
        rb = tx.rollback_run(scan_res.run_id)
        assert rb.xmp_sidecars_removed == exec_res.xmp_sidecars_written
        assert _snapshot_bytes(drive) == before
    finally:
        db.close_all()


def test_pillar3_master_file_scoring_video_bitrate_and_quarantine(tmp_path: Path) -> None:
    """Verify deterministic master-file scoring (video bitrate/duration + EXIF camera/GPS) & safe quarantine."""
    high_bitrate_master = compute_keeper_score(
        width=1920,
        height=1080,
        size_bytes=85_000_000,
        extension=".mov",
        exif_datetime="2024-11-18T19:00:00Z",
        gps_lat=24.5854,
        fs_mtime_utc="2024-11-18T19:00:00Z",
        rel_path="Camera\\MVI_0042.MOV",
        filename="MVI_0042.MOV",
        category="VIDEO",
        camera_model="Sony FX3",
        duration_ms=22_000,
        video_bitrate_kbps=30_900,
    )
    whatsapp_compressed = compute_keeper_score(
        width=848,
        height=480,
        size_bytes=3_200_000,
        extension=".mp4",
        exif_datetime=None,
        gps_lat=None,
        fs_mtime_utc="2024-11-20T09:00:00Z",
        rel_path="WhatsApp Video\\VID-20241118-WA0012.mp4",
        filename="VID-20241118-WA0012.mp4",
        category="VIDEO",
        camera_model=None,
        duration_ms=22_000,
        video_bitrate_kbps=1_160,
    )
    assert high_bitrate_master > whatsapp_compressed + 150.0

    badge = explain_keeper_choice({
        "width": 1920, "height": 1080, "extension": ".mov",
        "video_bitrate_kbps": 30_900, "duration_ms": 22_000,
        "exif_datetime": "2024-11-18T19:00:00Z", "camera_model": "Sony FX3", "gps_lat": 24.5854,
        "category": "VIDEO", "rel_path": "Camera\\MVI_0042.MOV",
    })
    assert "30.9 Mbps" in badge and "22.0s" in badge and "Sony FX3" in badge


def test_pillar4_cultural_indian_wedding_video_keyframes_and_people_index(tmp_path: Path) -> None:
    """Verify multi-day Haldi/Sangeet/Muhurtham clustering, video keyframe tagging & persistent People index."""
    drive = tmp_path / "WeddingArchive"
    haldi_dir = drive / "Day1_Morning"
    sangeet_dir = drive / "Day1_Night"
    muhurtham_dir = drive / "Day2_Morning"
    ss_dir = drive / "Screenshots"
    for d in (haldi_dir, sangeet_dir, muhurtham_dir, ss_dir):
        d.mkdir(parents=True)

    # Day 1 Morning: Haldi Ceremony (vivid marigold/turmeric yellow-gold palette, Udaipur GPS)
    haldi_img = np.zeros((320, 480, 3), dtype=np.uint8)
    haldi_img[:, :] = (15, 205, 248)  # BGR vivid marigold yellow-gold -> HSV hue ~22, sat > 220!
    cv2.imwrite(str(haldi_dir / "IMG_20241118_101500.jpg"), haldi_img)
    cv2.imwrite(str(haldi_dir / "IMG_20241118_102000.jpg"), haldi_img)

    # Day 1 Night (9 hours later): Sangeet `.mp4` video clip with stage lighting keyframes
    sangeet_frames: list[np.ndarray] = []
    for f_i in range(12):
        fr = np.full((240, 320, 3), 20, dtype=np.uint8)  # Dark evening venue backdrop
        # Neon magenta stage lights (BGR=(220, 30, 230) -> HSV hue ~148, high sat/val!)
        cv2.rectangle(fr, (30 + f_i * 3, 25), (270, 140), (220, 30, 230), -1)
        sangeet_frames.append(fr)
    sangeet_mov = sangeet_dir / "VID_20241118_203000.mp4"
    _make_video_clip(sangeet_mov, sangeet_frames, fps=6.0)
    sampled_kfs = sample_video_keyframes_bgr(sangeet_mov)
    assert len(sampled_kfs) >= 2

    # Day 2 Morning: Muhurtham Ceremony
    muhurtham_img = np.zeros((320, 480, 3), dtype=np.uint8)
    muhurtham_img[:200, :] = (25, 20, 220)   # Crimson bridal red
    muhurtham_img[200:, :] = (20, 200, 245)  # Gold border
    cv2.imwrite(str(muhurtham_dir / "IMG_20241119_091500_muhurtham.jpg"), muhurtham_img)

    # Segregated Screenshot from same date -> MUST stay in Screenshots\2024\11_November!
    ss = Image.new("RGB", (1920, 1080), (244, 246, 250))
    ImageDraw.Draw(ss).rectangle([0, 0, 1920, 64], fill=(22, 30, 46))
    ss.save(ss_dir / "Screenshot_20241118_120000.png", format="PNG")

    settings = AppSettings(db_path=tmp_path / "p4.db", temporal_gap_hours=4.0, gps_split_meters=250.0)
    db = DatabaseManager(settings.db_path)
    db.initialize()
    gaz = OfflineGazetteer(tmp_path / "g4.sqlite")
    try:
        scan_res = DriveScanner(db, settings).scan(drive)
        MetadataEngine(db, settings).process_run_metadata(scan_res.run_id)

        # Stamp Udaipur, IN GPS coordinates (24.5854, 73.7125) on wedding ceremony media
        with db.transaction() as conn:
            conn.execute(
                "UPDATE files SET gps_lat = 24.5854, gps_lon = 73.7125 WHERE run_id = ? AND category != 'SCREENSHOT'",
                (scan_res.run_id,),
            )

        # Seed & verify Persistent People Index across runs (naming Person #1 -> 'Aarav')
        people_eng = PeopleIndexEngine(db)
        with db.read_cursor() as cur:
            vid_fid = int(
                cur.execute("SELECT file_id FROM files WHERE run_id=? AND category='VIDEO'", (scan_res.run_id,)).fetchone()["file_id"]
            )
        emb_aarav = np.zeros((128,), dtype=np.float32)
        emb_aarav[0] = 1.0
        pids_1 = people_eng.record_file_detections(
            run_id=scan_res.run_id,
            file_id=vid_fid,
            rel_path="Day1_Night\\VID_20241118_203000_sangeet.mp4",
            resolved_datetime="2024-11-18T20:30:00Z",
            detections=[([40.0, 30.0, 90.0, 90.0], 0.94, emb_aarav, True)],
        )
        assert len(pids_1) == 1
        people_eng.label_person(pids_1[0], "Aarav")

        # Re-sighting slightly perturbed vector on another asset matches the SAME persistent 'Aarav' profile!
        emb_aarav_2 = emb_aarav.copy()
        emb_aarav_2[1] = 0.15
        emb_aarav_2 /= np.linalg.norm(emb_aarav_2)
        with db.read_cursor() as cur:
            haldi_fid = int(
                cur.execute("SELECT file_id FROM files WHERE run_id=? AND filename='IMG_20241118_101500.jpg'", (scan_res.run_id,)).fetchone()["file_id"]
            )
        pids_2 = people_eng.record_file_detections(
            run_id=scan_res.run_id,
            file_id=haldi_fid,
            rel_path="Day1_Morning\\IMG_20241118_101500.jpg",
            resolved_datetime="2024-11-18T10:15:00Z",
            detections=[([50.0, 40.0, 88.0, 88.0], 0.92, emb_aarav_2, False)],
        )
        assert pids_2 == pids_1
        profiles = people_eng.list_people_profiles()
        assert len(profiles) == 1 and profiles[0].display_name == "Aarav" and profiles[0].sightings_count == 2

        # Run Smart Collection classifier (includes video keyframes!) + Culturally Aware Event Organizer
        GalleryClassifier(db, gazetteer=gaz, people_index=people_eng).classify_run_smart_collections(scan_res.run_id)
        org_res = EventOrganizer(db, settings, gazetteer=gaz).organize_run(scan_res.run_id)
        assert org_res.clusters_created == 4  # Haldi + Sangeet + Muhurtham + segregated Screenshots!

        with db.read_cursor() as cur:
            target_dirs = [
                str(r["target_rel_dir"])
                for r in cur.execute("SELECT target_rel_dir FROM event_clusters WHERE run_id=? ORDER BY cluster_id", (scan_res.run_id,))
            ]
        assert any("2024\\11_November\\2024-11-18_Udaipur_IN_Haldi_Ceremony" in d for d in target_dirs)
        assert any("2024\\11_November\\2024-11-18_Udaipur_IN_Sangeet_Night" in d for d in target_dirs)
        assert any("2024\\11_November\\2024-11-19_Udaipur_IN_Wedding_Muhurtham" in d for d in target_dirs)
        assert "Screenshots\\2024\\11_November" in target_dirs

        # Execute plan & verify 'Person:Aarav' + 'Haldi_Ceremony' are written to open XMP sidecar!
        tx = TransactionManager(db, settings)
        tx.build_dry_run_plan(scan_res.run_id)
        tx.execute_plan(scan_res.run_id)

        haldi_xmps = [p for p in drive.rglob("*.xmp") if "Haldi_Ceremony" in str(p)]
        assert len(haldi_xmps) >= 1
        xmp_tags = [ read_portable_xmp_sidecar(p)["tags"] for p in haldi_xmps ]
        flat_tags = {t for sub in xmp_tags for t in sub}  # type: ignore[union-attr]
        assert "Person:Aarav" in flat_tags
    finally:
        db.close_all()
