import hashlib, io, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from PIL import Image
from mitodam.core.deleted_recovery import (
    build_restore_preview, carve_signatures_from_stream, derive_recovery_quality,
    inspect_image_payload, parse_ftyp_container, RecoveredFileRecord)

def _jpg(seed=1, w=160, h=120):
    im = Image.new("RGB", (w, h), (seed * 40 % 256, 90, 160))
    b = io.BytesIO(); im.save(b, format="JPEG", quality=88); return b.getvalue()

def _png():
    im = Image.new("RGB", (80, 60), (10, 200, 90))
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()

def _mp4(brand=b"isom", n=5000):
    box = lambda t, p: struct.pack(">I", len(p) + 8) + t + p
    return box(b"ftyp", brand + struct.pack(">I", 512) + b"isomiso2") + box(b"mdat", b"\x07" * n) + box(b"moov", box(b"mvhd", b"\0" * 40))

def test_carve_all_formats_exact(tmp_path):
    payloads = [_jpg(1), _png(), _mp4(), _mp4(b"qt  "), _mp4(b"heic")]
    image = b"JUNK" * 500 + b"".join(p + b"\x00" * 777 for p in payloads) + b"TAIL" * 500
    img = tmp_path / "disk.img"; img.write_bytes(image)
    with open(img, "rb") as fh:
        res = carve_signatures_from_stream(fh, tmp_path / "out")
    got = {hashlib.sha256(Path(r.recovered_path).read_bytes()).hexdigest() for r in res}
    want = {hashlib.sha256(p).hexdigest() for p in payloads}
    assert want <= got
    exts = {Path(r.recovered_path).suffix for r in res}
    assert {".jpg", ".png", ".mp4", ".mov", ".heic"} <= exts

def test_small_png_not_dropped(tmp_path):
    png = _png(); assert len(png) < 512
    img = tmp_path / "d.img"; img.write_bytes(b"\0" * 100 + png + b"\0" * 100)
    with open(img, "rb") as fh:
        res = carve_signatures_from_stream(fh, tmp_path / "o")
    assert len(res) == 1 and Path(res[0].recovered_path).read_bytes() == png

def test_fake_jpeg_signature_rejected(tmp_path):
    fake = b"\xff\xd8\xff\xe0" + b"\x42" * 3000 + b"\xff\xd9"
    img = tmp_path / "d.img"; img.write_bytes(b"\0" * 64 + fake + b"\0" * 64)
    with open(img, "rb") as fh:
        res = carve_signatures_from_stream(fh, tmp_path / "o")
    assert len(res) == 0 and res.skipped_counts["invalid_payload"] >= 1

def test_partial_jpeg_kept_poor_not_best():
    data = _jpg(3); trunc = data[: len(data) // 2]
    status, w, h, _ = inspect_image_payload(trunc)
    assert status in ("partial", "invalid")
    rec = RecoveredFileRecord("RAW_CARVED", "x", "y.jpg", len(trunc), "PHOTO",
                              validated=False, footer_intact=False)
    assert derive_recovery_quality(rec) == "POOR"

def test_carved_complete_is_best():
    rec = RecoveredFileRecord("RAW_CARVED", "x", "y.jpg", 1000, "PHOTO",
                              validated=True, footer_intact=True)
    assert derive_recovery_quality(rec) == "BEST"

def test_ftyp_bounds_never_beyond_buffer():
    data = _mp4(n=9000)
    assert parse_ftyp_container(data[:100], 0)[0] == "incomplete"
    ext, end, brand = parse_ftyp_container(data + b"JUNKJUNK", 0)
    assert ext == ".mp4" and end == len(data)
    assert parse_ftyp_container(b"\0" * 64, 0) is None

def test_preview_zero_mutation_and_duplicate_skip(tmp_path):
    src = tmp_path / "rec.jpg"; src.write_bytes(_jpg(5))
    known = hashlib.sha256(src.read_bytes()).hexdigest()
    rec = RecoveredFileRecord("RAW_CARVED", "x", str(src), src.stat().st_size, "PHOTO", quality="BEST")
    dest = tmp_path / "restore"
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    manifest = build_restore_preview([rec], dest, known_hashes={known})
    after = sorted(str(p) for p in tmp_path.rglob("*"))
    assert before == after and not dest.exists()
    assert manifest["counts"]["skip_duplicate_known"] == 1
    manifest2 = build_restore_preview([rec], dest)
    assert manifest2["counts"]["restore"] == 1 and manifest2["dry_run"] is True
    json.dumps(manifest2)  # serialisable
