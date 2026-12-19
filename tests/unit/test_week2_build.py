"""Week 2 build package tests (BUILD_2026-12-10b) — sandbox only.

Covers, with synthetic files under ``tmp_path`` only:
  F2  one decode per file — ``decode_image_once`` is bit-identical to
      the separate pixel-hash + fingerprint calls, and Stage A2 now
      flushes fingerprints so Stage B does not decode those files again.
  F3  Stage C embeddings only on Stage B LSH candidates + a 1%
      sampled safety net of non-candidates.
  G1-G2  Gallery Duplicates + Passports/IDs tiles.
  RU  time-boxed raw carve with checkpoint + resume, progress as % of
      the drive (raw-image) bytes.
  Taxonomy  ``events_taxonomy.json`` loads and covers the required
      event types.

No PySide6, no cv2, no real drive, no network.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from mitodam.config import AppSettings
from mitodam.core.deduplicator import DeduplicationEngine
from mitodam.core.deleted_recovery import (
    CarveConfig,
    DeletedFileRecoveryEngine,
    carve_signatures_from_stream,
    read_carve_checkpoint,
)
from mitodam.core.drive_scanner import DriveScanner
from mitodam.db.connection import DatabaseManager
from mitodam.workers.hash_pool import (
    compute_image_fingerprint,
    compute_pixel_blake3,
    decode_image_once,
)


def _solid_image(path: Path, size: tuple[int, int], color: tuple[int, int, int]) -> None:
    img = Image.new("RGB", size, color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([5, 5, size[0] - 6, size[1] - 6], outline=(255, 255, 255), width=2)
    img.save(path)


# ---------------------------------------------------------------------------
# F2: one decode per file
# ---------------------------------------------------------------------------


def test_decode_image_once_bit_identical(tmp_path: Path) -> None:
    png = tmp_path / "a.png"
    _solid_image(png, (120, 90), (30, 80, 140))
    bmp = tmp_path / "a.bmp"
    _solid_image(bmp, (120, 90), (30, 80, 140))
    # RGBA with real transparency: pixel hash must take the RGBA path.
    rgba = tmp_path / "alpha.png"
    img = Image.new("RGBA", (64, 48), (10, 200, 90, 128))
    img.save(rgba)

    for p in (png, bmp, rgba):
        decoded = decode_image_once(p)
        assert decoded is not None
        assert decoded.pixel_blake3 == compute_pixel_blake3(p)
        fp = compute_image_fingerprint(p)
        assert fp is not None
        assert decoded.phash_s64 == fp.phash_s64
        assert decoded.dhash_s64 == fp.dhash_s64
        assert (decoded.width, decoded.height) == (fp.width, fp.height)

    # Same pixels across formats still share the pixel hash.
    assert decode_image_once(png).pixel_blake3 == decode_image_once(bmp).pixel_blake3


def test_stage_a2_flushes_fingerprints_so_stage_b_skips(tmp_path: Path) -> None:
    drive = tmp_path / "MediaDrive"
    drive.mkdir()

    _solid_image(drive / "pair_a.png", (200, 100), (30, 80, 140))
    (drive / "pair_a_copy.png").write_bytes((drive / "pair_a.png").read_bytes())
    _solid_image(drive / "pixel_a.png", (200, 100), (200, 60, 40))
    _solid_image(drive / "pixel_a.bmp", (200, 100), (200, 60, 40))
    _solid_image(drive / "other_200x100.png", (200, 100), (20, 160, 90))
    _solid_image(drive / "unique_300x200.png", (300, 200), (90, 90, 200))

    db = DatabaseManager(tmp_path / "dedupe.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "dedupe.db"))
        scan_res = scanner.scan(drive)
        assert scan_res.status == "SCANNED"

        engine = DeduplicationEngine(db)
        summary = engine.run_full_deduplication(
            scan_res.run_id,
            similarity_threshold=88.0,
            enable_visual=True,
            enable_pixel_exact=True,
        )

        # Accuracy identical to Build 1: byte pair + pixel pair grouped.
        assert summary.exact_group_count == 2
        assert summary.exact_pixel_group_count == 1
        # F2: A2 computed fingerprints for the 4 dimension-colliding
        # images in the same decode as the pixel hash.
        assert summary.stage_counts["exact_pixel_fingerprints_computed"] == 4
        # Stage B then only had to decode the one file A2 gated out
        # (unique dimensions) — the other 4 already had phash.
        assert summary.stage_counts["visual_fingerprint_newly_hashed"] == 1
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# F3: Stage C only on Stage B LSH candidates + 1% safety sample
# ---------------------------------------------------------------------------


def _noise_image(path: Path, seed: int, size: tuple[int, int] = (200, 100)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def test_stage_c_gated_on_lsh_candidates(tmp_path: Path) -> None:
    drive = tmp_path / "MediaDrive"
    drive.mkdir()

    # Near-duplicate pair: same noise image, one brightened. Different
    # bytes and different pixels, so only Stage B/C can group them.
    _noise_image(drive / "base.png", seed=7)
    bright = ImageEnhance.Brightness(Image.open(drive / "base.png")).enhance(1.15)
    bright.save(drive / "base_bright.png")

    # Five unrelated noise images: no Stage B candidate for any of them.
    for i in range(5):
        _noise_image(drive / f"other_{i}.png", seed=100 + i)

    db = DatabaseManager(tmp_path / "dedupe.db")
    db.initialize()
    try:
        scanner = DriveScanner(db, AppSettings(db_path=tmp_path / "dedupe.db"))
        scan_res = scanner.scan(drive)
        assert scan_res.status == "SCANNED"

        engine = DeduplicationEngine(db)
        summary = engine.run_full_deduplication(
            scan_res.run_id,
            similarity_threshold=88.0,
            enable_visual=True,
            enable_pixel_exact=True,
        )

        # F3 counts: the pair are candidates; the 1% safety net samples
        # exactly the first (lowest file_id) non-candidate. Phase B
        # (2026-12-15) widened the embedding gate floor to
        # clamp(threshold-22, 65, 75) after measurement showed the old
        # floor dropped cropped/rotated copies before Stage C; at 88 the
        # floor is 66, which also admits one of the five unrelated noise
        # images here. Precision is still decided by the cluster
        # threshold, so the extra candidate costs one embedding only.
        assert summary.stage_counts["visual_embedding_candidates"] == 3
        assert summary.stage_counts["visual_embedding_safety_sample"] == 1
        assert summary.stage_counts["visual_embedding_skipped_no_candidate"] == 3
        assert summary.stage_counts["visual_embedding_embedded"] == 4

        with db.read_cursor() as cur:
            rows = cur.execute(
                "SELECT filename, vision_embedding FROM files WHERE run_id = ?",
                (scan_res.run_id,),
            ).fetchall()
        by_name = {str(r["filename"]): r["vision_embedding"] for r in rows}
        # Both members of the candidate pair were embedded.
        assert by_name["base.png"] is not None
        assert by_name["base_bright.png"] is not None
        # Three of the five unrelated files were skipped entirely
        # (one extra candidate under the widened Phase B gate, above).
        assert sum(1 for v in by_name.values() if v is None) == 3

        # Accuracy preserved: the brightened near-duplicate still groups.
        assert summary.visual_group_count >= 1
    finally:
        db.close_all()


# ---------------------------------------------------------------------------
# RU: time-boxed raw carve — boundary fix, checkpoint + resume, % of drive
# ---------------------------------------------------------------------------

_CHUNK = 2 * 1024 * 1024


def _fake_jpeg(payload_len: int) -> bytes:
    # Phase C: real decodable JPEG padded with COM segments to size —
    # marker-only fakes no longer pass payload validation.
    import struct as _st
    from PIL import Image as _Im
    buf = io.BytesIO(); _Im.new("RGB", (64, 48), (200, 80, 40)).save(buf, format="JPEG")
    base = buf.getvalue()
    pad_total = max(0, payload_len + 6 - len(base))
    segs = b""
    while pad_total > 0:
        chunk = min(pad_total, 65531)
        if chunk < 4:
            chunk = 4
        segs += b"\xff\xfe" + _st.pack(">H", chunk - 2) + b"A" * (chunk - 4)
        pad_total -= chunk
    return base[:2] + segs + base[2:]


def _fake_png(payload_len: int) -> bytes:
    import struct as _st, zlib as _zl
    from PIL import Image as _Im
    buf = io.BytesIO(); _Im.new("RGB", (64, 48), (40, 80, 200)).save(buf, format="PNG")
    base = buf.getvalue()
    pad = max(0, payload_len + 20 - len(base))
    data = b"pad\x00" + b"B" * max(0, pad - 16)
    chunk = _st.pack(">I", len(data)) + b"tEXt" + data + _st.pack(">I", _zl.crc32(b"tEXt" + data) & 0xFFFFFFFF)
    return base[:-12] + chunk + base[-12:]


def test_carve_files_straddling_chunk_boundaries_and_large_file(tmp_path: Path) -> None:
    # JPEG starting 100 bytes before the first 2 MB boundary, so its
    # start AND its end marker straddle the boundary; a PNG starting
    # 4 bytes before the second boundary; and a 2.5 MB JPEG (larger
    # than one chunk — impossible for the old loop).
    raw = bytearray(b"\x00" * (_CHUNK - 100))
    raw += _fake_jpeg(3_000)  # straddles the 2 MB boundary
    raw += b"\x00" * (2 * _CHUNK - 4 - len(raw))  # pad to 4 bytes before 4 MB
    assert len(raw) == 2 * _CHUNK - 4
    raw += _fake_png(2_000)  # straddles the 4 MB boundary
    raw += b"\x00" * 1024
    raw += _fake_jpeg(2_500_000)  # > 2 MB single file
    raw += b"\x00" * 1024

    out_dir = tmp_path / "carved"
    pcts: list[int] = []
    result = carve_signatures_from_stream(
        io.BytesIO(bytes(raw)),
        out_dir,
        progress_callback=lambda cur, _tot, _msg: pcts.append(cur),
        config=CarveConfig(total_bytes=len(raw)),
    )
    assert result.truncated is False
    assert len(result) == 3
    sizes = sorted(r.size_bytes for r in result)
    assert sizes[0] == len(_fake_png(2_000))
    assert sizes[1] == len(_fake_jpeg(3_000))
    assert sizes[2] == len(_fake_jpeg(2_500_000))
    # Progress was % of the drive (total_bytes), not of an MB cap:
    # after the first 2 MB chunk of a ~6.7 MB drive it must read
    # 65 + 32 * (2 MB / total). The 0.15 s throttle means a fast
    # synthetic run emits only once — that is the mapping being checked.
    assert pcts and all(65 <= p <= 98 for p in pcts)
    assert pcts[0] == 65 + int(32 * (_CHUNK / len(raw)))
    # Every carved file was written whole and validates as its type
    # (JPEG/PNG payloads are marker-delimited, so size == payload).
    for rec in result:
        assert Path(rec.recovered_path).stat().st_size == rec.size_bytes


def test_carve_timebox_checkpoint_and_resume(tmp_path: Path) -> None:
    # Five JPEGs spread over ~6 MB of filler.
    parts: list[bytes] = []
    for _ in range(5):
        parts.append(b"\x00" * (1024 * 1024))
        parts.append(_fake_jpeg(2_000))
    raw = b"".join(parts) + b"\x00" * 1024

    out_dir = tmp_path / "carved"
    ckpt = tmp_path / "carve_checkpoint.json"

    # Time-box of ~0 ms: must stop early, keep partial results, and
    # write a checkpoint — never lose work silently.
    first = carve_signatures_from_stream(
        io.BytesIO(raw),
        out_dir,
        config=CarveConfig(deadline_seconds=0.0001, total_bytes=len(raw), checkpoint_path=ckpt),
    )
    assert first.truncated is True
    assert ckpt.exists()
    saved = json.loads(ckpt.read_text())
    assert saved["last_offset"] > 0
    assert read_carve_checkpoint(ckpt) == {"last_offset": saved["last_offset"]}

    # Resume from the checkpoint: completes, and no file is carved twice.
    resumed = carve_signatures_from_stream(
        io.BytesIO(raw),
        out_dir,
        config=CarveConfig(total_bytes=len(raw), resume_offset=saved["last_offset"]),
    )
    assert resumed.truncated is False
    offsets = [r.original_hint for r in first] + [r.original_hint for r in resumed]
    assert len(offsets) == 5
    assert len(set(offsets)) == 5


def test_recover_timebox_truncated_summary_and_resume(tmp_path: Path) -> None:
    src_drive = tmp_path / "SourceVolume"
    src_drive.mkdir()
    parts: list[bytes] = []
    for _ in range(4):
        parts.append(b"\x00" * (1024 * 1024))
        parts.append(_fake_jpeg(2_000))
    raw_img = tmp_path / "unallocated.img"
    raw_img.write_bytes(b"".join(parts) + b"\x00" * 1024)

    engine = DeletedFileRecoveryEngine()
    out_dir = tmp_path / "RecoveryOutput"

    # A ~1 ms time-box expires mid-carve: truncated, partial results
    # kept, checkpoint recorded on the summary.
    summary = engine.recover(
        src_drive,
        out_dir,
        enable_raw_carving=True,
        raw_image_path=raw_img,
        time_box_minutes=0.00002,  # ~1.2 ms
    )
    assert summary.truncated is True
    assert summary.checkpoint_path is not None
    assert Path(summary.checkpoint_path).exists()
    assert summary.total_bytes == raw_img.stat().st_size
    assert summary.scanned_bytes > 0
    assert summary.scanned_bytes < summary.total_bytes

    # Resume (full drive, no time limit): the same output folder reads
    # its checkpoint and finishes — all 4 JPEGs recovered in total.
    resumed = engine.recover(
        src_drive,
        out_dir,
        enable_raw_carving=True,
        raw_image_path=raw_img,
        time_box_minutes=None,
    )
    assert resumed.truncated is False
    # The resumed run only carves what was left; the first (truncated)
    # run's file is kept, not re-carved — 1 + 3 = all 4, no duplicates.
    all_offsets = [r.original_hint for r in summary.records] + [r.original_hint for r in resumed.records]
    assert len(all_offsets) == 4
    assert len(set(all_offsets)) == 4


# ---------------------------------------------------------------------------
# Events taxonomy data file
# ---------------------------------------------------------------------------

def test_rotation_companion_dhash_matches_rotated_copy(tmp_path: Path) -> None:
    """F3b: a 90°/270°-rotated copy's plain dHash equals the original's
    rotation-companion dHash exactly, so the LSH gate can see it."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_vision_identity_benchmark import _make_rich_sunset_scene

    from mitodam.workers.hash_pool import decode_image_once, hamming_distance_64

    base = _make_rich_sunset_scene((640, 480))
    base_path = tmp_path / "base.png"
    rot90_path = tmp_path / "rot90.jpg"
    rot270_path = tmp_path / "rot270.jpg"
    base.save(base_path)
    base.rotate(90, expand=True).save(rot90_path, quality=88)
    base.rotate(270, expand=True).save(rot270_path, quality=88)

    orig = decode_image_once(base_path)
    r90 = decode_image_once(rot90_path)
    r270 = decode_image_once(rot270_path)
    assert orig is not None and r90 is not None and r270 is not None

    # Plain dHash is blind to rotation (sanity: far apart).
    assert hamming_distance_64(orig.dhash_s64, r90.dhash_s64) > 10
    # ...but the companions match the rotated copies exactly.
    assert hamming_distance_64(orig.dhash_rot90_s64, r90.dhash_s64) == 0
    assert hamming_distance_64(orig.dhash_rot270_s64, r270.dhash_s64) == 0


def test_events_taxonomy_proof_set() -> None:
    from mitodam.core.organizer import load_events_taxonomy

    data = load_events_taxonomy()
    assert data["version"] == 1
    assert "NOT full 195-country coverage" in data["coverage_note"]
    events = {e["id"]: e for e in data["events"]}

    # Required new entries.
    for required in ("engagement", "death_anniversary", "movie_audio_launch", "passport_id"):
        assert required in events, required
    # Respectful/private handling — never celebration-style.
    assert events["death_anniversary"]["handling"] == "respectful_private"
    assert events["dia_de_los_muertos"]["handling"] == "respectful_private"
    # Passport/ID is tag-only: no MRZ / ID-number / OCR field is stored
    # — the handling note says so in words, and no such field exists.
    pid = events["passport_id"]
    assert pid["handling"] == "document_private"
    assert not (set(pid) & {"mrz", "id_number", "ocr_text", "document_number"})
    assert "no mrz" in pid["handling_note"].lower()

    # 5–6 non-Indian proof cultures beyond the Indian set.
    non_indian = {
        c.split(" (")[0]
        for e in events.values()
        for c in e["cultures"]
        if "India" not in c and c != "All countries"
    }
    assert len(non_indian) >= 5, non_indian

    # Every event is matchable: keywords + visual signals + a folder name.
    for e in events.values():
        assert e["keywords"] and e["visual_signals"] and e["folder_name"]
        assert e["handling"] in ("celebration", "respectful_private", "document_private", "neutral", "cultural")
