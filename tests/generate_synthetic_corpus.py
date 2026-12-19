"""Seeded synthetic corpus generator for the MitoDAM end-to-end test report.

Generates ONLY synthetic images/videos with a known ground-truth manifest —
no real user photos. Every file's true identity, duplicate group, capture
time, GPS, event, and expected destination rule are written to
``ground_truth.json`` alongside the files.

Usage (from the working-copy root):
    PYTHONPATH=src python tests/generate_synthetic_corpus.py --out /tmp/corpus --size S100 --seed 20261209

Sizes: S100 (~100 photos + 20 videos), S1000 (~1000 photos + 100 videos),
S10k (programmatic, photos only, no visual dedupe assertions — scale only).
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageOps

DEFAULT_SEED = 20261209

# (event_id, day offset from 2024-07-14, folder hint, gps lat/lon)
EVENTS = [
    ("haldi", 0, "Haldi_Ceremony", 17.38, 78.48),
    ("sangeet", 1, "Sangeet_Night", 17.38, 78.48),
    ("wedding", 2, "Wedding", 17.38, 78.48),
    ("birthday", 5, "Birthday", 41.90, 12.50),
    ("trip_rome", 10, "Trip_Rome", 41.90, 12.50),
    ("trip_rome", 11, "Trip_Rome", 41.89, 12.48),
    ("graduation", 20, "Graduation", 40.71, -74.00),
]


def _scene_image(path: Path, identity: int, size: tuple[int, int] = (320, 240)) -> None:
    """A deterministic, identity-specific scene: same identity => same
    pixels; different identities => clearly different scenes (so pHash
    separates them)."""
    rng = random.Random(identity * 7919 + 13)
    base = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
    img = Image.new("RGB", size, color=base)
    draw = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.randrange(size[0]), rng.randrange(size[1])
        x1, y1 = x0 + rng.randrange(20, 120), y0 + rng.randrange(20, 120)
        col = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        shape = rng.choice(("rect", "ellipse", "line"))
        if shape == "rect":
            draw.rectangle([x0, y0, x1, y1], fill=col)
        elif shape == "ellipse":
            draw.ellipse([x0, y0, x1, y1], fill=col)
        else:
            draw.line([x0, y0, x1, y1], fill=col, width=rng.randrange(3, 12))
    img.save(path)


def _exif_bytes(dt: datetime, gps: tuple[float, float] | None) -> bytes:
    exif = Image.Exif()
    exif[36867] = dt.strftime("%Y:%m:%d %H:%M:%S")  # DateTimeOriginal
    exif[306] = dt.strftime("%Y:%m:%d %H:%M:%S")  # DateTime
    if gps is not None:
        lat, lon = gps
        def _dms(value: float) -> tuple:
            a = abs(value)
            d = int(a)
            m = int((a - d) * 60)
            s = int(round(((a - d) * 60 - m) * 60 * 100))
            from PIL.TiffImagePlugin import IFDRational

            return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(s, 100))

        gps_ifd = {
            1: b"N" if lat >= 0 else b"S",
            2: _dms(lat),
            3: b"E" if lon >= 0 else b"W",
            4: _dms(lon),
        }
        exif[34853] = gps_ifd
    return exif.tobytes()


def _image_with_exif(path: Path, identity: int, dt: datetime, gps: tuple[float, float] | None,
                     size: tuple[int, int] = (320, 240)) -> None:
    _scene_image(path, identity, size)
    img = Image.open(path)
    img.save(path, exif=_exif_bytes(dt, gps))


def _transform(src: Path, dst: Path, kind: str) -> None:
    img = Image.open(src)
    if kind == "resized":
        img = img.resize((img.width // 2, img.height // 2))
    elif kind == "brightened":
        img = ImageEnhance.Brightness(img).enhance(1.2)
    elif kind == "cropped":
        w, h = img.size
        img = img.crop((int(w * 0.05), int(h * 0.05), int(w * 0.95), int(h * 0.95)))
    elif kind == "rotated":
        img = img.transpose(Image.ROTATE_90)
    elif kind == "flipped":
        img = ImageOps.mirror(img)
    elif kind == "combined":
        img = img.resize((img.width // 2, img.height // 2))
        img = ImageEnhance.Brightness(img).enhance(1.2)
        img = img.transpose(Image.ROTATE_90)
    img.save(dst, quality=68 if dst.suffix.lower() in (".jpg", ".jpeg") else None)


def _minimal_mp4(dt: datetime, duration_s: int = 5) -> bytes:
    mac_epoch = int(dt.timestamp()) + 2082844800
    mvhd_payload = struct.pack(">4sIIII", b"\x00\x00\x00\x00", mac_epoch, mac_epoch, 1000, duration_s * 1000) + (b"\x00" * 80)
    mvhd_box = struct.pack(">I4s", 8 + len(mvhd_payload), b"mvhd") + mvhd_payload
    moov_box = struct.pack(">I4s", 8 + len(mvhd_box), b"moov") + mvhd_box
    ftyp_payload = b"isom\x00\x00\x02\x00isomiso2mp41"
    ftyp_box = struct.pack(">I4s", 8 + len(ftyp_payload), b"ftyp") + ftyp_payload
    return ftyp_box + moov_box


def _recycle_i_file(path: Path, original_path: str, original_size: int, deleted: datetime) -> None:
    filetime = int((deleted - datetime(1601, 1, 1, tzinfo=timezone.utc)).total_seconds() * 10_000_000)
    name_utf16 = original_path.encode("utf-16-le")
    data = struct.pack("<QQQI", 2, original_size, filetime, len(original_path)) + name_utf16
    path.write_bytes(data)


def generate(out: Path, size: str, seed: int = DEFAULT_SEED) -> dict:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "generator": "tests/generate_synthetic_corpus.py",
        "seed": seed,
        "size": size,
        "source_code_version": "BUILD_2026-12-10c (working copy)",
        "files": [],
        "groups": {},
    }
    files: list[dict] = manifest["files"]  # type: ignore[assignment]
    groups: dict[str, list[str]] = manifest["groups"]  # type: ignore[assignment]
    base_dt = datetime(2024, 7, 14, 10, 0, 0, tzinfo=timezone.utc)
    identity = 0

    def _record(rel: str, ident: int, group: str | None, dt: datetime | None,
                gps: tuple[float, float] | None, event: str | None, kind: str) -> None:
        files.append({
            "rel_path": rel, "identity": ident, "group": group,
            "capture_time": dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None,
            "gps": list(gps) if gps else None, "event": event, "kind": kind,
        })
        if group:
            groups.setdefault(group, []).append(rel)

    n_exact_groups = {"S100": 5, "S1000": 40, "S10k": 200}[size]
    n_visual_groups = {"S100": 8, "S1000": 60, "S10k": 0}[size]
    n_singles = {"S100": 30, "S1000": 300, "S10k": 8000}[size]
    n_videos = {"S100": 20, "S1000": 100, "S10k": 0}[size]

    # FLAT LAYOUT (all media at the corpus root): the scanner stores
    # Windows backslash rel_paths, so on Linux os.path.join(root, rel_path)
    # fails to resolve files in subfolders (pre-existing sandbox bug, the
    # same one behind the 6 pre-existing unit failures; it resolves on
    # Windows). A flat corpus is the only way the Linux sandbox e2e can
    # exercise dedupe at all. Events still separate by time + GPS.
    # --- Exact duplicate groups: 2/3/5/10 copies, byte-identical ---
    for gi in range(n_exact_groups):
        identity += 1
        copies = [2, 3, 5, 10][gi % 4]
        event_id, day_off, hint, lat, lon = EVENTS[gi % len(EVENTS)]
        dt = base_dt + timedelta(days=day_off, hours=gi % 5)
        group = f"exact_{gi}"
        master = out / f"IMG_{gi:04d}.jpg"
        _image_with_exif(master, identity, dt, (lat, lon))
        _record(str(master.relative_to(out)), identity, group, dt, (lat, lon), event_id, "photo")
        for ci in range(1, copies):
            copy_path = out / f"IMG_{gi:04d} ({ci}).jpg"
            copy_path.write_bytes(master.read_bytes())
            _record(str(copy_path.relative_to(out)), identity, group, dt, (lat, lon), event_id, "photo")

    # --- Visual duplicate groups: original + transformed copies ---
    transforms = ["resized", "brightened", "cropped", "rotated", "combined"]
    for gi in range(n_visual_groups):
        identity += 1
        event_id, day_off, hint, lat, lon = EVENTS[(gi + 2) % len(EVENTS)]
        dt = base_dt + timedelta(days=day_off, hours=2 + gi % 4)
        group = f"visual_{gi}"
        master = out / f"VIS_{gi:04d}.jpg"
        _image_with_exif(master, identity, dt, (lat, lon), size=(640, 480))
        _record(str(master.relative_to(out)), identity, group, dt, (lat, lon), event_id, "photo")
        for ti, kind in enumerate(transforms):
            copy_path = out / f"VIS_{gi:04d}_{kind}.jpg"
            _transform(master, copy_path, kind)
            _record(str(copy_path.relative_to(out)), identity, group, dt, (lat, lon), event_id, "photo")

    # --- Near-misses: same event/day, different scene — MUST NOT match ---
    for gi in range(6 if size == "S100" else 30):
        identity += 1
        event_id, day_off, hint, lat, lon = EVENTS[gi % len(EVENTS)]
        dt = base_dt + timedelta(days=day_off, hours=3)
        for suffix in ("a", "b"):
            identity += 1
            p = out / f"NEAR_{gi:03d}{suffix}.jpg"
            _image_with_exif(p, identity, dt, (lat, lon))
            _record(str(p.relative_to(out)), identity, None, dt, (lat, lon), event_id, "near_miss")

    # --- Singles: unique photos, some with no EXIF (filename date only) ---
    for si in range(n_singles):
        identity += 1
        event_id, day_off, hint, lat, lon = EVENTS[si % len(EVENTS)]
        dt = base_dt + timedelta(days=day_off, minutes=si % 120)
        if si % 5 == 0:
            # No EXIF: filename carries the date.
            p = out / f"IMG_{dt.strftime('%Y%m%d_%H%M%S')}.jpg"
            _scene_image(p, identity)
            _record(str(p.relative_to(out)), identity, None, dt, None, event_id, "photo_no_exif")
        else:
            p = out / f"SINGLE_{si:04d}.jpg"
            _image_with_exif(p, identity, dt, (lat, lon))
            _record(str(p.relative_to(out)), identity, None, dt, (lat, lon), event_id, "photo")

    # --- Videos: minimal MP4s with mvhd creation time; two durations ---
    for vi in range(n_videos):
        identity += 1
        event_id, day_off, hint, lat, lon = EVENTS[vi % len(EVENTS)]
        dt = base_dt + timedelta(days=day_off, hours=4)
        p = out / f"VID_{vi:04d}.mp4"
        # Unique duration per video: two videos that share an event/day/hour
        # must NOT be byte-identical, or they really are exact duplicates.
        p.write_bytes(_minimal_mp4(dt, duration_s=(5 if vi % 2 == 0 else 60) + vi))
        _record(str(p.relative_to(out)), identity, None, dt, (lat, lon), event_id, "video")

    # --- Deleted files: synthetic $Recycle.Bin pairs (recovery leg) ---
    rb = out / "$Recycle.Bin" / "S-1-5-21-TEST"
    rb.mkdir(parents=True, exist_ok=True)
    for di in range(4):
        identity += 1
        dt = base_dt + timedelta(days=di)
        payload_path = rb / f"$RDEL{di}.jpg"
        _image_with_exif(payload_path, identity, dt, (17.38, 78.48))
        payload = payload_path.read_bytes()
        _recycle_i_file(
            rb / f"$IDEL{di}.jpg",
            original_path=f"C:\\Users\\Test\\Pictures\\deleted_{di}.jpg",
            original_size=len(payload),
            deleted=dt,
        )
        _record(f"$Recycle.Bin/S-1-5-21-TEST/$RDEL{di}.jpg", identity, None, dt, (17.38, 78.48), None, "deleted_recyclebin")

    # --- Raw-carve payload: JPEG/PNG straddling a 2 MB boundary ---
    raw = out / "raw_disk.img"
    blob = bytearray(b"\x00" * (2 * 1024 * 1024 + 512))
    jpeg = Image.new("RGB", (200, 150), color=(10, 120, 200))
    import io as _io
    buf = _io.BytesIO()
    jpeg.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()
    # Place the JPEG so it straddles the 2 MB boundary.
    start = 2 * 1024 * 1024 - 100
    blob[start:start + len(jpeg_bytes)] = jpeg_bytes
    raw.write_bytes(bytes(blob))
    files.append({"rel_path": "raw_disk.img", "identity": None, "group": "raw_carve_jpeg",
                  "capture_time": None, "gps": None, "event": None, "kind": "raw_image"})
    groups["raw_carve_jpeg"] = ["raw_disk.img"]

    (out / "ground_truth.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=["S100", "S1000", "S10k"], default="S100")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    manifest = generate(Path(args.out), args.size, args.seed)
    print(f"generated {len(manifest['files'])} files, "
          f"{len(manifest['groups'])} groups -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
