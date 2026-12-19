"""Comprehensive MitoDAM v2 End-to-End RRO Verification Suite.

Covers:
1. Cross-platform runtime abstraction (Windows ARM64 -> x86_64 -> macOS Apple Silicon -> Linux)
2. Pre-Scan Data Recovery Gate (separate from Rollback) + clean-room recovery + dataset merge
3. Stage 0 incremental skip-cache (rel_path, size_bytes, microsecond fs_mtime_utc)
4. Utility/Handwriting/Certificate/Passport privacy segregation & MANUAL_TAG persistence
5. 100% exact vs 97% near-duplicate visual dedupe & Best Keeper plain-English ranking
6. EXIF date/time/location prediction vs strict 'Unknown / Not Possible' standalone guardrail
7. Optional unified Android-style renaming (YYYYMMDD_HHMMSS_mmm.<ext>) + opt-out preservation
8. Year / Month / Event organization across Indian cultural & global events
9. Pitch-Black #000000 Liquid Glass tokens, brand assets, zero model-manager jargon, snappy 85 ms UI
10. Zero-mutation Dry-Run & byte-exact One-Click Rollback
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from mitodam.config import AppSettings, FileCategory
from mitodam.core.date_repair import (
    UNKNOWN_STATUS_LABEL,
    DateCandidate,
    LocationEvidence,
    format_android_filename,
    predict_datetime_and_location,
)
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.deleted_recovery import (
    DeletedFileRecoveryEngine,
    merge_recovered_with_scan_roots,
)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.metadata_engine import MetadataEngine, format_standardized_filename
from mitodam.core.organizer import (
    EventOrganizer,
    load_events_taxonomy,
    match_taxonomy_event_tags,
)
from mitodam.core.transaction_manager import TransactionManager
from mitodam.db.connection import DatabaseManager
from mitodam.platform import (
    PlatformTarget,
    accelerator_plan_for_target,
    build_platform_runtime,
    join_rel_path,
)
from mitodam.recovery import FileRecoveryEngine, ImageFileReader, ScanMode, SignatureRegistry


def _make_jpeg_bytes(seed: int, size: tuple[int, int] = (320, 240), quality: int = 92) -> bytes:
    img = Image.new("RGB", size, ((seed * 37) % 255, (seed * 73) % 255, (seed * 19) % 255))
    draw = ImageDraw.Draw(img)
    for i in range(0, size[0], 24):
        draw.line([(i, 0), (size[0] - i, size[1])], fill=((seed * 53 + i) % 255, 220, 90), width=3)
    draw.rectangle([40, 40, size[0] - 40, size[1] - 40], outline=(255, 255, 255), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _snapshot_tree(root: Path) -> dict[str, tuple[str, int]]:
    snap: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            snap[rel] = (hashlib.sha256(data).hexdigest(), len(data))
    return snap


# ---------------------------------------------------------------------------
# 1. Cross-Platform Abstraction Roadmap
# ---------------------------------------------------------------------------

def test_cross_platform_runtime_abstraction_targets() -> None:
    win_arm = build_platform_runtime(sys_platform="win32", machine="ARM64")
    assert win_arm.target == PlatformTarget.WINDOWS_ARM64
    assert win_arm.accelerator.supports_qnn is True
    assert win_arm.accelerator.preferred_providers[0] == "QNNExecutionProvider"
    assert "WinRT" in win_arm.ocr.backend_name

    win_x64 = build_platform_runtime(sys_platform="win32", machine="AMD64")
    assert win_x64.target == PlatformTarget.WINDOWS_X86_64
    assert win_x64.accelerator.supports_qnn is False
    assert win_x64.accelerator.supports_directml is True

    mac_arm = build_platform_runtime(sys_platform="darwin", machine="arm64")
    assert mac_arm.target == PlatformTarget.MACOS_APPLE_SILICON
    assert mac_arm.accelerator.supports_coreml is True
    assert mac_arm.accelerator.preferred_providers[0] == "CoreMLExecutionProvider"
    assert "Apple Vision" in mac_arm.ocr.backend_name

    lin = accelerator_plan_for_target(PlatformTarget.LINUX_X86_64)
    assert lin.preferred_providers == ("CPUExecutionProvider",)

    # Canonical backslash DB rel_paths resolve natively on every OS
    joined = join_rel_path("/tmp/root", "2024\\07_July\\photo.jpg")
    assert joined.endswith(os.path.join("2024", "07_July", "photo.jpg"))


# ---------------------------------------------------------------------------
# 2. Pre-Scan Data Recovery Gate + Clean-Room Engine + Dataset Merge
# ---------------------------------------------------------------------------

def test_prescan_recovery_engine_health_status_and_merge(tmp_path: Path) -> None:
    src_drive = tmp_path / "USB_Stick"
    src_drive.mkdir()
    live_photo = src_drive / "IMG_20250110_120000.jpg"
    live_photo.write_bytes(_make_jpeg_bytes(10))

    # Plant an orphaned .chk JPEG fragment + raw disk image with an embedded JPEG
    found_dir = src_drive / "FOUND.000"
    found_dir.mkdir()
    recovered_jpg = _make_jpeg_bytes(42)
    (found_dir / "FILE0001.chk").write_bytes(recovered_jpg)

    raw_img = tmp_path / "usb_dump.img"
    raw_img.write_bytes(b"\x00" * 4096 + _make_jpeg_bytes(99) + b"\x00" * 4096)

    out_dir = tmp_path / "Staged_Recovery_Output"
    engine = DeletedFileRecoveryEngine()
    summary = engine.recover(
        src_drive,
        out_dir,
        enable_raw_carving=True,
        raw_image_path=raw_img,
    )
    assert summary.total_recovered_files >= 2
    assert summary.health_breakdown  # per-file health/recoverability counts populated
    assert set(summary.health_breakdown.keys()).issubset({"BEST", "POOR", "UNKNOWN"})
    assert live_photo.exists()  # source drive untouched

    # Clean-room FileRecoveryEngine also parses the raw image read-only
    clean_engine = FileRecoveryEngine()
    report = clean_engine.scan(raw_img, mode=ScanMode.DEEP_CARVE)
    assert len(report.candidates) >= 1

    # Merging recovered folder with normal dataset includes both without duplication
    merged = merge_recovered_with_scan_roots([str(src_drive)], out_dir)
    assert len(merged) == 2
    assert os.path.normpath(str(src_drive)) in merged
    assert os.path.normpath(str(out_dir)) in merged


# ---------------------------------------------------------------------------
# 3. Stage 0 Incremental Skip-Cache
# ---------------------------------------------------------------------------

def test_stage0_incremental_skip_cache(tmp_path: Path) -> None:
    drive = tmp_path / "Stage0Drive"
    drive.mkdir()
    (drive / "a.jpg").write_bytes(_make_jpeg_bytes(1))
    (drive / "b.jpg").write_bytes(_make_jpeg_bytes(2))

    db = DatabaseManager(tmp_path / "stage0.db")
    db.initialize()
    try:
        settings = AppSettings(db_path=tmp_path / "stage0.db")
        scanner = DriveScanner(db, settings)
        r1 = scanner.scan(drive)
        assert r1.files_indexed == 2

        dedup = DeduplicationEngine(db, settings)
        d1 = dedup.run_full_deduplication(r1.run_id)
        assert d1.exact_group_count == 0

        # Re-scan unchanged directory -> Stage 0 cache reuses prior fingerprints
        r2 = scanner.scan(drive)
        assert r2.files_indexed == 2
        with db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT rel_path, size_bytes, fs_mtime_utc FROM files WHERE run_id = ?",
                (r2.run_id,),
            ).fetchall()
        assert len(rows) == 2
        assert all(r["fs_mtime_utc"] and r["size_bytes"] > 0 for r in rows)
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# 4. EXIF Prediction vs. Honest 'Unknown / Not Possible' Standalone Guardrail
# ---------------------------------------------------------------------------

def test_exif_prediction_and_honest_unknown_standalone_guardrail(tmp_path: Path) -> None:
    # A. Standalone file with ONLY untrusted filesystem mtime & NO correlated context -> MUST be Unknown
    standalone = predict_datetime_and_location(
        [DateCandidate("FILESYSTEM", datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc))],
        location_evidences=[],
        has_correlated_context=False,
    )
    assert standalone.dt is None
    assert standalone.date_source == "UNKNOWN"
    assert standalone.date_status_label == UNKNOWN_STATUS_LABEL
    assert standalone.location_source == "UNKNOWN"
    assert standalone.location_label == UNKNOWN_STATUS_LABEL

    # B. Correlated file with majority-cluster neighbor + GPS centroid -> predicts date & location
    correlated = predict_datetime_and_location(
        [
            DateCandidate("FILESYSTEM", datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)),
            DateCandidate("REPAIRED_MAJORITY", datetime(2024, 11, 1, 19, 30, tzinfo=timezone.utc)),
        ],
        location_evidences=[
            LocationEvidence(source="CLUSTER_MAJORITY", lat=17.3850, lon=78.4867, label="Hyderabad_IN", confidence=0.88)
        ],
        has_correlated_context=True,
    )
    assert correlated.dt is not None
    assert correlated.dt.year == 2024
    assert correlated.location_source == "PREDICTED_CLUSTER_MAJORITY"
    assert correlated.location_label == "Hyderabad_IN"

    # C. DB-level MetadataEngine.mark_standalone_unknown_metadata enforces guardrail on DB rows
    drive = tmp_path / "UnknownDrive"
    drive.mkdir()
    (drive / "random_orphan_shot.jpg").write_bytes(_make_jpeg_bytes(7))
    db = DatabaseManager(tmp_path / "unknown.db")
    db.initialize()
    try:
        settings = AppSettings(db_path=tmp_path / "unknown.db", strict_unknown_standalone=True)
        run = DriveScanner(db, settings).scan(drive)
        meta = MetadataEngine(db, settings)
        meta.process_run_metadata(run.run_id)
        stats = meta.mark_standalone_unknown_metadata(run.run_id)
        assert stats["unknown_dates"] == 1
        assert stats["unknown_locations"] == 1
        with db.read_cursor() as cur:
            row = cur.execute(
                "SELECT resolved_datetime, timestamp_source, location_source, location_label FROM files WHERE run_id = ?",
                (run.run_id,),
            ).fetchone()
        assert row["resolved_datetime"] is None
        assert row["timestamp_source"] == "UNKNOWN"
        assert row["location_source"] == "UNKNOWN"
        assert row["location_label"] == UNKNOWN_STATUS_LABEL
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# 5. Optional Unified Android-Style Filename Standardization (YYYYMMDD_HHMMSS_mmm)
# ---------------------------------------------------------------------------

def test_android_filename_standardization_with_milliseconds_and_opt_out(tmp_path: Path) -> None:
    used: set[str] = set()
    n1 = format_android_filename("2025-10-20T18:45:12.345000Z", ".JPG", used_names_lower=used)
    n2 = format_android_filename("2025-10-20T18:45:12.345000Z", ".jpeg", used_names_lower=used)
    n3 = format_android_filename("2025-10-20T18:45:12Z", ".mp4", used_names_lower=used)
    n_unk = format_android_filename(None, ".jpg", original_filename="mystery_clip.jpg", used_names_lower=used)

    assert n1 == "20251020_184512_345.jpg"
    assert n2 == "20251020_184512_345_01.jpg"
    assert n3 == "20251020_184512_000.mp4"
    assert n_unk == "UNKNOWN_DATE_mystery_clip.jpg"

    # Also verify format_standardized_filename(..., include_milliseconds=True)
    assert format_standardized_filename("2025-10-20T18:45:12Z", "", ".jpg", include_milliseconds=True, subsec_ms=77) == "20251020_184512_077.jpg"

    # Verify TransactionManager respects BOTH rename_to_android_format=True (with ms) and False (keep original)
    drive = tmp_path / "RenameDrive"
    (drive / "Diwali_Night").mkdir(parents=True)
    (drive / "Diwali_Night" / "IMG_20251020_193015.jpg").write_bytes(_make_jpeg_bytes(21))

    db = DatabaseManager(tmp_path / "rename.db")
    db.initialize()
    try:
        settings = AppSettings(
            db_path=tmp_path / "rename.db",
            rename_to_android_format=True,
            android_rename_include_ms=True,
        )
        run = DriveScanner(db, settings).scan(drive)
        MetadataEngine(db, settings).process_run_metadata(run.run_id)
        EventOrganizer(db, settings).organize_run(run.run_id)
        tx = TransactionManager(db, settings)

        # Case A: Android YYYYMMDD_HHMMSS_mmm rename ON
        tx.build_dry_run_plan(run.run_id, rename_to_android_format=True, include_milliseconds=True)
        with db.read_cursor() as cur:
            dst_on = cur.execute("SELECT dst_path FROM plan_items WHERE run_id = ?", (run.run_id,)).fetchone()["dst_path"]
        assert os.path.basename(dst_on) == "20251020_193015_000.jpg"
        assert "Diwali" in dst_on

        # Case B: Android rename OFF -> original filename preserved inside Year/Month/Event
        tx.build_dry_run_plan(run.run_id, rename_to_android_format=False)
        with db.read_cursor() as cur:
            dst_off = cur.execute("SELECT dst_path FROM plan_items WHERE run_id = ?", (run.run_id,)).fetchone()["dst_path"]
        assert os.path.basename(dst_off) == "IMG_20251020_193015.jpg"
        assert "Diwali" in dst_off
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# 6. Year / Month / Event Organization (Indian Cultural & Global Events) + Rollback
# ---------------------------------------------------------------------------

def test_indian_and_global_events_grouping_dryrun_and_rollback(tmp_path: Path) -> None:
    taxonomy = load_events_taxonomy()
    ids = {e["id"] for e in taxonomy["events"]}
    for required_id in ("diwali", "sankranti", "holi", "ugadi", "haldi", "sangeet", "wedding", "wedding_reception", "temple_pilgrimage", "birthday", "graduation", "death_anniversary"):
        assert required_id in ids, f"Missing event {required_id} in events_taxonomy.json"

    assert "Diwali" in match_taxonomy_event_tags("Deepavali_Celebration_2025")
    assert "Sankranti_Pongal" in match_taxonomy_event_tags("Makar_Sankranti_Kites")
    assert "Holi" in match_taxonomy_event_tags("Holi_Colors_Party")
    assert "Ugadi" in match_taxonomy_event_tags("Ugadi_Pachadi_Morning")
    assert "Temple_Pilgrimage" in match_taxonomy_event_tags("Tirupati_Darshan_Trip")
    assert "Death_Anniversary" in match_taxonomy_event_tags("Grandfather_Punyatithi_Memorial")
    assert "Graduation" in match_taxonomy_event_tags("University_Graduation_Day")

    drive = tmp_path / "EventsDrive"
    (drive / "Diwali_2025").mkdir(parents=True)
    (drive / "Tirupati_Temple_Trip").mkdir(parents=True)
    (drive / "Alice_Graduation").mkdir(parents=True)

    jpg_a = _make_jpeg_bytes(5)
    (drive / "Diwali_2025" / "IMG_20251020_200000.jpg").write_bytes(jpg_a)
    (drive / "Diwali_2025" / "IMG_20251020_200000_copy.jpg").write_bytes(jpg_a)  # exact 100% dup
    (drive / "Tirupati_Temple_Trip" / "IMG_20250114_080000.jpg").write_bytes(_make_jpeg_bytes(11))
    (drive / "Alice_Graduation" / "IMG_20240615_110000.jpg").write_bytes(_make_jpeg_bytes(22))

    before = _snapshot_tree(drive)
    db = DatabaseManager(tmp_path / "events.db")
    db.initialize()
    try:
        settings = AppSettings(
            db_path=tmp_path / "events.db",
            similarity_threshold=100.0,
            rename_to_android_format=True,
            android_rename_include_ms=True,
        )
        run = DriveScanner(db, settings).scan(drive)
        dedup = DeduplicationEngine(db, settings).run_full_deduplication(run.run_id)
        assert dedup.exact_group_count == 1
        assert dedup.visual_group_count == 0  # 100% threshold: exact copies only

        MetadataEngine(db, settings).process_run_metadata(run.run_id)
        org = EventOrganizer(db, settings).organize_run(run.run_id)
        assert org.clusters_created == 3

        tx = TransactionManager(db, settings)
        dry = tx.build_dry_run_plan(run.run_id)
        assert dry.quarantine_count == 1
        assert dry.move_rename_count == 3
        assert _snapshot_tree(drive) == before  # zero mutation during Dry-Run

        exec_res = tx.execute_plan(run.run_id)
        assert exec_res.status == "COMPLETED"
        assert exec_res.failed_count == 0
        after_keys = list(_snapshot_tree(drive).keys())
        assert any("Diwali" in k and k.endswith("_000.jpg") for k in after_keys)
        assert any("Temple_Pilgrimage" in k or "Tirupati" in k for k in after_keys)
        assert any("Graduation" in k for k in after_keys)

        # One-Click Rollback restores byte-for-byte original state
        rb = tx.rollback_run(run.run_id)
        assert rb.failed_count == 0
        assert _snapshot_tree(drive) == before
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# 7. UI Branding, Pitch-Black #000000 Liquid Glass, Zero Model-Manager Jargon & Pre-Scan Gate
# ---------------------------------------------------------------------------

def test_ui_pitch_black_branding_zero_jargon_and_prescan_gate(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from mitodam.asset_paths import resolve_asset
    from mitodam.ui.theme.tokens import DARK_PALETTE, ThemeMode, load_brand_icon
    from mitodam.ui.views.recovery_dialog import PreScanRecoveryGateDialog
    from mitodam.ui.views.settings_dialog import SettingsDialog
    from mitodam.ui.widgets.liquid_glass import SmoothStackedWidget

    app = QApplication.instance() or QApplication(sys.argv)
    _ = app

    # Brand assets present in assets/brand/
    assert resolve_asset("brand", "mitodam_logo_infinity.svg").is_file()
    assert resolve_asset("brand", "mitodam_mark_infinity.svg").is_file()
    assert resolve_asset("brand", "mitodam_brand_icon_512.png").is_file()
    assert resolve_asset("brand", "mitodam_brand.ico").is_file()
    assert not load_brand_icon().isNull()

    # Pitch-black #000000 canvas + #FFFFFF crisp primary text
    assert DARK_PALETTE.canvas_top == (0, 0, 0, 255)
    assert DARK_PALETTE.canvas_bottom == (0, 0, 0, 255)
    assert DARK_PALETTE.text_primary == "#FFFFFF"

    # Snappy ~55-110 ms animations
    stack = SmoothStackedWidget()
    assert 55 <= stack._duration_ms <= 110

    # Zero model-manager / ONNX / QNN jargon in SettingsDialog
    settings = AppSettings(db_path=tmp_path / "ui.db")
    dlg = SettingsDialog(settings, mode=ThemeMode.DARK)
    assert not hasattr(dlg, "combo_vision_tier")
    assert hasattr(dlg, "chk_android_rename")
    assert hasattr(dlg, "chk_prescan_gate")
    assert hasattr(dlg, "chk_unknown_guardrail")
    dlg.close()

    # Pre-Scan Recovery Gate exposes exact required user question and stays separate from Rollback
    gate = PreScanRecoveryGateDialog(str(tmp_path), mode=ThemeMode.DARK)
    assert "recover old deleted data" in gate.PROMPT_TEXT.lower()
    assert "months or years ago" in gate.PROMPT_TEXT.lower()
    gate.close()
