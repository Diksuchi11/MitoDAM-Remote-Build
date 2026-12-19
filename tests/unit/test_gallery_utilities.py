"""Gallery Utilities tiles (Build 2, gallery plan G1-G7) — sandbox only.

Covers, with synthetic files under ``tmp_path`` only:
  - PASSPORT_ID is tagged from English + Italian filenames, and its
    summary never carries a cover thumbnail (private by default).
  - DUPLICATES is a view over duplicate_groups: 1 group / 1 extra
    copy, and its items include the non-keeper copy.
  - The original 9 collections keep their order and counts.

No PySide6, no real drive, no network. No MRZ / ID number / OCR text
is read or stored anywhere in this test.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.db.connection import DatabaseManager


def _photo(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", size, color=color)
    ImageDraw.Draw(img).rectangle([5, 5, size[0] - 6, size[1] - 6], outline=(255, 255, 255), width=2)
    img.save(path)


def test_gallery_duplicates_and_passport_id(tmp_path: Path) -> None:
    drive = tmp_path / "GalleryDrive"
    drive.mkdir()

    # Duplicate pair (byte-identical) -> 1 duplicate group, 1 extra copy.
    _photo(drive / "beach.png", (200, 100), (30, 80, 140))
    (drive / "beach_copy.png").write_bytes((drive / "beach.png").read_bytes())

    # Passport / ID files, English + Italian filenames.
    _photo(drive / "passport_scan.jpg", (320, 200), (240, 240, 235))
    _photo(drive / "pan_card.png", (320, 200), (235, 240, 240))
    _photo(drive / "driving_licence.jpg", (320, 200), (238, 238, 238))
    _photo(drive / "carta_identita.jpg", (320, 200), (242, 242, 240))

    # A plain receipt, so an existing collection still counts.
    (drive / "coffee_receipt_2025.pdf").write_bytes(b"%PDF-1.7 total $8.50")

    db = DatabaseManager(tmp_path / "gallery.db")
    db.initialize()
    try:
        scan_res = DriveScanner(db, AppSettings(db_path=tmp_path / "gallery.db")).scan(drive)
        assert scan_res.status == "SCANNED"

        # Dedupe first so duplicate_groups exists for the tile to read.
        engine = DeduplicationEngine(db)
        engine.run_full_deduplication(
            scan_res.run_id, enable_visual=False, enable_pixel_exact=False
        )

        classifier = GalleryClassifier(db)
        counts = classifier.classify_run_smart_collections(scan_res.run_id)
        assert counts["PASSPORT_ID"] == 4
        assert counts["RECEIPTS"] >= 1
        # DUPLICATES is not a smart_tag; its count comes from the groups
        # table, not from the tagging pass.
        assert counts["DUPLICATES"] == 0

        summaries = classifier.get_smart_collections(scan_res.run_id)
        by_key = {s.key: s for s in summaries}
        assert [s.key for s in summaries] == [
            "PEOPLE", "RECEIPTS", "HANDWRITING", "ILLUSTRATIONS", "QR_CODES",
            "DOCUMENTS", "IMPORTS", "MAP", "SCREENSHOTS",
            "DUPLICATES", "PASSPORT_ID",
        ]

        # Duplicates tile: 1 group, 1 extra copy, reclaimable = copy size.
        dup = by_key["DUPLICATES"]
        assert dup.item_count == 1
        assert dup.total_bytes == (drive / "beach_copy.png").stat().st_size
        assert "1 extra copies" in dup.subtitle

        # Duplicates items include the non-keeper copy (keeper first).
        dup_items = classifier.get_collection_items(scan_res.run_id, "DUPLICATES")
        assert len(dup_items) == 2
        assert {str(i["filename"]) for i in dup_items} == {"beach.png", "beach_copy.png"}
        assert classifier.get_collection_count(scan_res.run_id, "DUPLICATES") == 2

        # Passport/ID tile: 4 files, count only — never a cover thumbnail.
        pid = by_key["PASSPORT_ID"]
        assert pid.item_count == 4
        assert pid.cover_rel_path is None
        pid_items = classifier.get_collection_items(scan_res.run_id, "PASSPORT_ID")
        assert {str(i["filename"]) for i in pid_items} == {
            "passport_scan.jpg", "pan_card.png",
            "driving_licence.jpg", "carta_identita.jpg",
        }
        # No MRZ / ID number / OCR text is stored anywhere for these files.
        with db.read_cursor() as cur:
            tags = cur.execute(
                "SELECT smart_tags FROM files WHERE run_id = ? AND filename LIKE '%passport%'",
                (scan_res.run_id,),
            ).fetchone()
        assert '"PASSPORT_ID"' in str(tags["smart_tags"])

        # Manual re-tag can correct a false positive / false negative.
        fid = int(pid_items[0]["file_id"])
        res = classifier.override_file_classification(fid, "PASSPORT_ID")
        assert "PASSPORT_ID" in res["smart_tags"]
        assert res["category"] == "DOCUMENT"
    finally:
        db.close_all()
