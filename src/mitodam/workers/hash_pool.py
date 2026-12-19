"""Adaptive multi-threaded Blake3 & perceptual hashing worker pool (ARM64 + x86_64)."""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, TypeVar

from mitodam.platform.win32_paths import to_long_path

try:
    import blake3 as _blake3_mod  # type: ignore[import-untyped]
    HAS_BLAKE3 = True
except ImportError:  # pragma: no cover - fallback only if blake3 wheel absent
    _blake3_mod = None
    HAS_BLAKE3 = False

# PIL / imagehash / cv2 are LAZY (first fingerprint use, background
# threads): eager imports put them — and imagehash's scipy/PyWavelets
# dependency tree — on the app-startup path.
from mitodam.lazy_imports import LazyModule, module_available

HAS_PILLOW = module_available("PIL")
Image = LazyModule("PIL.Image") if HAS_PILLOW else None  # type: ignore[assignment]
ImageOps = LazyModule("PIL.ImageOps") if HAS_PILLOW else None  # type: ignore[assignment]

HAS_IMAGEHASH = module_available("imagehash")
_imagehash_mod = LazyModule("imagehash") if HAS_IMAGEHASH else None  # type: ignore[assignment]

HAS_OPENCV = module_available("cv2")
cv2 = LazyModule("cv2") if HAS_OPENCV else None  # type: ignore[assignment]

T = TypeVar("T")
R = TypeVar("R")

PARTIAL_WINDOW_BYTES = 64 * 1024        # 64 KB per sample window (start / mid / end)
FULL_CHUNK_BYTES = 1024 * 1024          # 1 MB streaming read buffer
VIDEO_KEYFRAME_ANCHORS = (0.10, 0.35, 0.65, 0.85)


def uint64_to_signed64(val: int) -> int:
    """Convert unsigned 64-bit hash to signed 64-bit int for SQLite INTEGER storage."""
    val &= 0xFFFFFFFFFFFFFFFF
    return val - (1 << 64) if val >= (1 << 63) else val


def signed64_to_uint64(val: int) -> int:
    """Convert signed 64-bit int from SQLite back to unsigned 64-bit hash."""
    return val & 0xFFFFFFFFFFFFFFFF


def hamming_distance_64(a: int, b: int) -> int:
    """Fast Hamming distance between two 64-bit hashes (signed or unsigned)."""
    return ((a ^ b) & 0xFFFFFFFFFFFFFFFF).bit_count()


def _new_hasher():
    if HAS_BLAKE3 and _blake3_mod is not None:
        return _blake3_mod.blake3()
    return hashlib.blake2b(digest_size=32)


def compute_partial_blake3(path: str | Path, size_bytes: int | None = None) -> bytes:
    """Compute a fast partial Blake3 digest (first + middle + last 64KB windows).

    For files <= 192KB, hashes the entire file so partial == full semantics.
    """
    lp = to_long_path(path)
    if size_bytes is None:
        size_bytes = os.path.getsize(lp)
    hasher = _new_hasher()
    with open(lp, "rb") as fh:
        if size_bytes <= PARTIAL_WINDOW_BYTES * 3:
            while chunk := fh.read(PARTIAL_WINDOW_BYTES):
                hasher.update(chunk)
        else:
            # Start window
            hasher.update(fh.read(PARTIAL_WINDOW_BYTES))
            # Middle window
            mid_offset = max(0, (size_bytes // 2) - (PARTIAL_WINDOW_BYTES // 2))
            fh.seek(mid_offset)
            hasher.update(fh.read(PARTIAL_WINDOW_BYTES))
            # End window
            fh.seek(max(0, size_bytes - PARTIAL_WINDOW_BYTES))
            hasher.update(fh.read(PARTIAL_WINDOW_BYTES))
    return hasher.digest()


def compute_full_blake3(path: str | Path, chunk_size: int = FULL_CHUNK_BYTES) -> bytes:
    """Compute a full streaming 32-byte Blake3 digest with bounded RAM."""
    lp = to_long_path(path)
    hasher = _new_hasher()
    with open(lp, "rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.digest()


def compute_pixel_blake3(path: str | Path) -> bytes | None:
    """Compute a 100% Exact Pixel Blake3 digest over decoded EXIF-oriented pixels.

    Alpha-aware for laser precision:
      - Fully opaque images (including RGBA PNGs where every alpha == 255) normalize to RGB
        so identical opaque pixels match cleanly across PNG, BMP, TIFF, etc.
      - Images with real transparency (any alpha < 255) hash RGBA so different alpha masks
        never falsely collide.
    """
    if not (HAS_PILLOW and Image is not None and ImageOps is not None):
        return None
    lp = to_long_path(path)
    try:
        with Image.open(lp) as raw_img:
            oriented = ImageOps.exif_transpose(raw_img)
            w, h = oriented.size
            if w <= 0 or h <= 0:
                return None

            has_real_alpha = False
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                alpha_min, _alpha_max = rgba.getchannel("A").getextrema()
                if alpha_min < 255:
                    has_real_alpha = True
                    hasher = _new_hasher()
                    hasher.update(f"RGBA:{w}x{h}:".encode("ascii"))
                    hasher.update(rgba.tobytes())
                    return hasher.digest()

            rgb = oriented.convert("RGB")
            hasher = _new_hasher()
            hasher.update(f"RGB:{w}x{h}:".encode("ascii"))
            hasher.update(rgb.tobytes())
            return hasher.digest()
    except Exception:
        return None


@dataclass(slots=True)
class ImageFingerprint:
    width: int
    height: int
    phash_s64: int
    dhash_s64: int
    # F3b: rotation-companion dHashes — the dHash this image WOULD have
    # if it were rotated 90° CCW / 90° CW. A 90°-rotated copy's plain
    # dHash equals the original's companion exactly (verified: 0-bit
    # Hamming on the vision benchmark scene), so Stage B LSH can find
    # rotated pairs that plain pHash/dHash are blind to.
    dhash_rot90_s64: int = 0
    dhash_rot270_s64: int = 0


@dataclass(slots=True)
class DecodedImage:
    """All still-image artefacts from ONE Pillow decode (F2, week1-plan).

    The full-resolution pixel array is released before this returns —
    only the digests / dimensions are kept — so peak RAM does not grow
    with library size. Stage C's 512-px thumbnail is still loaded by
    its own lightweight call (see ``VisionEmbeddingEngine._load_rgb_for_file``);
    retaining every thumbnail between stages would break the 500 MB RAM
    budget, so F2 merges the two full-resolution decodes (A2 + B) and
    leaves the thumbnail load as-is.

    F3b adds the two rotation-companion dHashes (two in-memory
    transposes of the already-decoded image — no second decode, and
    far cheaper than the full-res pixel hash already computed here).
    """

    width: int
    height: int
    pixel_blake3: bytes
    phash_s64: int
    dhash_s64: int
    dhash_rot90_s64: int = 0
    dhash_rot270_s64: int = 0


@dataclass(slots=True)
class VideoFingerprint:
    width: int
    height: int
    duration_ms: int
    primary_phash_s64: int
    primary_dhash_s64: int
    keyframes_blob: bytes  # Packed pairs of (uint64 phash, uint64 dhash)
    bitrate_kbps: int = 0


def _pil_dhash64(img: "Image.Image") -> int:
    """Pure-Pillow 64-bit difference hash (dHash) fallback if imagehash is unavailable."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        row_start = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[row_start + col] < pixels[row_start + col + 1] else 0)
    return bits


def _pil_phash64(img: "Image.Image") -> int:
    """Compute 64-bit perceptual hash (uses imagehash.phash when installed, pure DCT fallback)."""
    if HAS_IMAGEHASH and _imagehash_mod is not None:
        return int(str(_imagehash_mod.phash(img, hash_size=8)), 16)
    # Pure-Python 32x32 2D DCT fallback (zero SciPy/PyWavelets requirement)
    import math

    gray = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    px = list(gray.getdata())
    rows = [px[r * 32 : (r + 1) * 32] for r in range(32)]
    cos_tbl = [
        [math.cos(((2 * x + 1) * u * math.pi) / 64.0) for x in range(32)]
        for u in range(8)
    ]
    # Separable 1D DCT on rows -> first 8 cols, then on cols -> top-left 8x8
    tmp = [
        [sum(rows[y][x] * cos_tbl[u][x] for x in range(32)) for u in range(8)]
        for y in range(32)
    ]
    dct_vals: list[float] = []
    for v in range(8):
        for u in range(8):
            val = sum(tmp[y][u] * cos_tbl[v][y] for y in range(32))
            dct_vals.append(val)
    # Exclude DC component (index 0) for median threshold
    ac = dct_vals[1:]
    median = sorted(ac)[len(ac) // 2]
    bits = 0
    for val in dct_vals:
        bits = (bits << 1) | (1 if val > median else 0)
    return bits


def _pil_dhash64_best(img: "Image.Image") -> int:
    if HAS_IMAGEHASH and _imagehash_mod is not None:
        return int(str(_imagehash_mod.dhash(img, hash_size=8)), 16)
    return _pil_dhash64(img)


def decode_image_once(path: str | Path) -> DecodedImage | None:
    """Open an image ONCE and compute pixel-blake3 + pHash + dHash (F2).

    Bit-identical to running :func:`compute_pixel_blake3` and
    :func:`compute_image_fingerprint` separately: the same
    ``ImageOps.exif_transpose`` image feeds both, the same alpha logic
    gates the RGB/RGBA pixel hash, and the same ``_pil_phash64`` /
    ``_pil_dhash64_best`` calls produce the fingerprints. The full-res
    pixel array is released before returning.
    """
    if not HAS_PILLOW or Image is None or ImageOps is None:
        return None
    lp = to_long_path(path)
    try:
        with Image.open(lp) as raw_img:
            oriented = ImageOps.exif_transpose(raw_img)
            w, h = oriented.size
            if w <= 0 or h <= 0:
                return None

            # Pixel hash — same logic as compute_pixel_blake3.
            has_real_alpha = False
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                alpha_min, _alpha_max = rgba.getchannel("A").getextrema()
                if alpha_min < 255:
                    has_real_alpha = True
                    hasher = _new_hasher()
                    hasher.update(f"RGBA:{w}x{h}:".encode("ascii"))
                    hasher.update(rgba.tobytes())
                    pixel_digest = hasher.digest()
            if not has_real_alpha:
                rgb = oriented.convert("RGB")
                hasher = _new_hasher()
                hasher.update(f"RGB:{w}x{h}:".encode("ascii"))
                hasher.update(rgb.tobytes())
                pixel_digest = hasher.digest()

            ph = _pil_phash64(oriented)
            dh = _pil_dhash64_best(oriented)
            # F3b rotation companions: dHash is blind to 90° rotation
            # (a rotated copy's dHash is ~23/64 bits from the original),
            # but dHash(transpose + flip) of the original EQUALS the
            # dHash of the rotated copy (0-bit Hamming, verified).
            # rot90 CCW = transpose + vertical flip;
            # rot270 CW = transpose + horizontal flip.
            dh90 = _pil_dhash64_best(
                oriented.transpose(Image.TRANSPOSE).transpose(Image.FLIP_TOP_BOTTOM)
            )
            dh270 = _pil_dhash64_best(
                oriented.transpose(Image.TRANSPOSE).transpose(Image.FLIP_LEFT_RIGHT)
            )
            return DecodedImage(
                width=int(w),
                height=int(h),
                pixel_blake3=pixel_digest,
                phash_s64=uint64_to_signed64(ph),
                dhash_s64=uint64_to_signed64(dh),
                dhash_rot90_s64=uint64_to_signed64(dh90),
                dhash_rot270_s64=uint64_to_signed64(dh270),
            )
    except Exception:
        return None


def compute_image_fingerprint(path: str | Path) -> ImageFingerprint | None:
    """Decode an image via Pillow and compute resolution + 64-bit pHash & dHash.

    Delegates to :func:`decode_image_once` so the values are identical
    to the one-decode path used by Stage A2.
    """
    decoded = decode_image_once(path)
    if decoded is None:
        return None
    return ImageFingerprint(
        width=decoded.width,
        height=decoded.height,
        phash_s64=decoded.phash_s64,
        dhash_s64=decoded.dhash_s64,
        dhash_rot90_s64=decoded.dhash_rot90_s64,
        dhash_rot270_s64=decoded.dhash_rot270_s64,
    )


def pack_video_keyframes(pairs: list[tuple[int, int]]) -> bytes:
    """Pack up to N (uint64 phash, uint64 dhash) pairs into a compact binary blob."""
    buf = bytearray()
    for ph, dh in pairs:
        buf.extend(struct.pack("<QQ", ph & 0xFFFFFFFFFFFFFFFF, dh & 0xFFFFFFFFFFFFFFFF))
    return bytes(buf)


def unpack_video_keyframes(blob: bytes | None) -> list[tuple[int, int]]:
    """Unpack binary keyframe blob back into (uint64 phash, uint64 dhash) pairs."""
    if not blob or len(blob) < 16:
        return []
    count = len(blob) // 16
    return [struct.unpack_from("<QQ", blob, i * 16) for i in range(count)]


def compute_video_fingerprint(path: str | Path) -> VideoFingerprint | None:
    """Extract 4 representative video keyframes with opencv-python-headless and hash them."""
    if not (HAS_OPENCV and HAS_PILLOW and cv2 is not None and Image is not None):
        return None
    lp = to_long_path(path)
    cap = cv2.VideoCapture(lp)
    if not cap.isOpened():
        # OpenCV on Windows sometimes prefers non-\\?\ paths for short paths
        cap.release()
        cap = cv2.VideoCapture(os.fspath(path))
        if not cap.isOpened():
            return None

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int((frame_count / fps) * 1000.0) if (fps > 0 and frame_count > 0) else 0

        pairs: list[tuple[int, int]] = []
        target_indices = (
            [max(0, min(frame_count - 1, int(frame_count * a))) for a in VIDEO_KEYFRAME_ANCHORS]
            if frame_count > 0
            else [0]
        )

        for idx in dict.fromkeys(target_indices):
            if frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            if width == 0 or height == 0:
                width, height = pil_img.size
            pairs.append((_pil_phash64(pil_img), _pil_dhash64_best(pil_img)))

        if not pairs:
            return None

        primary_ph, primary_dh = pairs[len(pairs) // 2]
        try:
            fsize = int(os.path.getsize(lp))
        except OSError:
            fsize = 0
        bitrate_kbps = int((fsize * 8) / max(1, duration_ms)) if (fsize > 0 and duration_ms > 0) else 0
        return VideoFingerprint(
            width=width,
            height=height,
            duration_ms=duration_ms,
            primary_phash_s64=uint64_to_signed64(primary_ph),
            primary_dhash_s64=uint64_to_signed64(primary_dh),
            keyframes_blob=pack_video_keyframes(pairs),
            bitrate_kbps=bitrate_kbps,
        )
    except Exception:
        return None
    finally:
        cap.release()


class AdaptiveHashPool:
    """Bounded thread pool tuned to storage topology (NVMe SSD vs. HDD/USB)."""

    def __init__(self, max_workers: int = 4) -> None:
        self.max_workers = max(1, min(max_workers, 16))

    def map_chunked(
        self,
        items: Iterable[T],
        worker_fn: Callable[[T], R],
        *,
        chunk_size: int = 256,
        cancel_event: threading.Event | None = None,
    ) -> Iterable[tuple[T, R | None, Exception | None]]:
        """Yield (item, result, error) lazily in bounded chunks to cap memory and honor cancellation."""
        batch: list[T] = []
        with ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="mitodam-hash") as pool:
            for item in items:
                if cancel_event is not None and cancel_event.is_set():
                    break
                batch.append(item)
                if len(batch) >= chunk_size:
                    yield from self._run_batch(pool, batch, worker_fn, cancel_event=cancel_event)
                    batch.clear()
                    if cancel_event is not None and cancel_event.is_set():
                        break
            if batch and not (cancel_event is not None and cancel_event.is_set()):
                yield from self._run_batch(pool, batch, worker_fn, cancel_event=cancel_event)

    @staticmethod
    def _run_batch(
        pool: ThreadPoolExecutor,
        batch: list[T],
        worker_fn: Callable[[T], R],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Iterable[tuple[T, R | None, Exception | None]]:
        futures = {pool.submit(worker_fn, item): item for item in batch}
        for fut in as_completed(futures):
            if cancel_event is not None and cancel_event.is_set():
                for pending in futures:
                    pending.cancel()
                break
            item = futures[fut]
            try:
                yield item, fut.result(), None
            except Exception as exc:
                yield item, None, exc
