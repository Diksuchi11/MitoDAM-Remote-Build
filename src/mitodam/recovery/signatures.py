"""Declarative, extensible file-signature registry and structural format classifier.

All magic bytes, container rules, and length parsers are derived strictly from
publicly documented open file-format specifications (JPEG/JFIF/EXIF, PNG, GIF,
BMP, TIFF, RIFF/WEBP/AVI/WAV, PDF, ZIP/OOXML/EPUB/ODF, ISO BMFF/MP4/MOV/HEIC,
SQLite3, EBML/MKV, FLAC, ID3/MP3, GZIP, 7-Zip, RAR5, OLE2, RTF).
"""

from __future__ import annotations

import io
import struct
import zipfile
from typing import Iterable

from mitodam.config import FileCategory

from .models import FileSignature, HealthFlag, SignatureMatch
from .storage import ReadOnlyBlockReader

_VALID_JPEG_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC4, 0xDB, 0xDD,
    0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xED, 0xEE, 0xFE,
})

_KNOWN_ISOBMFF_BOXES = frozenset({
    b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot",
    b"meta", b"uuid", b"styp", b"moof", b"mfra", b"sidx", b"pdin",
    b"udta", b"prft", b"emsg", b"jP  ",
})

DEFAULT_SIGNATURES: tuple[FileSignature, ...] = (
    # --- Images ---
    FileSignature(
        name="JPEG",
        extension=".jpg",
        mime_type="image/jpeg",
        category=FileCategory.PHOTO.value,
        header=b"\xff\xd8\xff",
        footer=b"\xff\xd9",
        min_size=128,
        max_size=32 * 1024 * 1024,
        length_parser="jpeg",
    ),
    FileSignature(
        name="PNG",
        extension=".png",
        mime_type="image/png",
        category=FileCategory.PHOTO.value,
        header=b"\x89PNG\r\n\x1a\n",
        footer=b"IEND",
        footer_extra_bytes=4,
        min_size=67,
        max_size=64 * 1024 * 1024,
        length_parser="png",
    ),
    FileSignature(
        name="GIF89a",
        extension=".gif",
        mime_type="image/gif",
        category=FileCategory.PHOTO.value,
        header=b"GIF89a",
        footer=b"\x00;",
        min_size=32,
        max_size=32 * 1024 * 1024,
    ),
    FileSignature(
        name="GIF87a",
        extension=".gif",
        mime_type="image/gif",
        category=FileCategory.PHOTO.value,
        header=b"GIF87a",
        footer=b"\x00;",
        min_size=32,
        max_size=32 * 1024 * 1024,
    ),
    FileSignature(
        name="BMP",
        extension=".bmp",
        mime_type="image/bmp",
        category=FileCategory.PHOTO.value,
        header=b"BM",
        min_size=54,
        max_size=64 * 1024 * 1024,
        length_parser="bmp",
    ),
    FileSignature(
        name="TIFF_LE",
        extension=".tif",
        mime_type="image/tiff",
        category=FileCategory.PHOTO.value,
        header=b"II*\x00",
        min_size=64,
        max_size=128 * 1024 * 1024,
    ),
    FileSignature(
        name="TIFF_BE",
        extension=".tif",
        mime_type="image/tiff",
        category=FileCategory.PHOTO.value,
        header=b"MM\x00*",
        min_size=64,
        max_size=128 * 1024 * 1024,
    ),
    FileSignature(
        name="WEBP",
        extension=".webp",
        mime_type="image/webp",
        category=FileCategory.PHOTO.value,
        header=b"RIFF",
        secondary_magic=((8, b"WEBP"),),
        min_size=32,
        max_size=64 * 1024 * 1024,
        length_parser="riff",
    ),
    FileSignature(
        name="PSD",
        extension=".psd",
        mime_type="image/vnd.adobe.photoshop",
        category=FileCategory.PHOTO.value,
        header=b"8BPS\x00\x01",
        min_size=64,
        max_size=256 * 1024 * 1024,
    ),
    # --- Documents ---
    FileSignature(
        name="PDF",
        extension=".pdf",
        mime_type="application/pdf",
        category=FileCategory.DOCUMENT.value,
        header=b"%PDF-",
        footer=b"%%EOF",
        min_size=64,
        max_size=128 * 1024 * 1024,
        length_parser="pdf",
    ),
    FileSignature(
        name="ZIP_CONTAINER",
        extension=".zip",
        mime_type="application/zip",
        category=FileCategory.ARCHIVE.value,
        header=b"PK\x03\x04",
        footer=b"PK\x05\x06",
        footer_extra_bytes=18,
        min_size=64,
        max_size=128 * 1024 * 1024,
        length_parser="zip",
        container_refiner="zip",
    ),
    FileSignature(
        name="OLE2_COMPOUND",
        extension=".doc",
        mime_type="application/x-ole-storage",
        category=FileCategory.DOCUMENT.value,
        header=b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",
        min_size=512,
        max_size=64 * 1024 * 1024,
    ),
    FileSignature(
        name="RTF",
        extension=".rtf",
        mime_type="application/rtf",
        category=FileCategory.DOCUMENT.value,
        header=b"{\\rtf",
        footer=b"}",
        min_size=32,
        max_size=32 * 1024 * 1024,
    ),
    # --- Video / Audio / Media ---
    FileSignature(
        name="ISO_BMFF",
        extension=".mp4",
        mime_type="video/mp4",
        category=FileCategory.VIDEO.value,
        header=b"ftyp",
        header_offset=4,
        min_size=32,
        max_size=512 * 1024 * 1024,
        length_parser="isobmff",
        container_refiner="isobmff",
    ),
    FileSignature(
        name="MKV_WEBM",
        extension=".mkv",
        mime_type="video/x-matroska",
        category=FileCategory.VIDEO.value,
        header=b"\x1a\x45\xdf\xa3",
        min_size=128,
        max_size=512 * 1024 * 1024,
    ),
    FileSignature(
        name="AVI",
        extension=".avi",
        mime_type="video/x-msvideo",
        category=FileCategory.VIDEO.value,
        header=b"RIFF",
        secondary_magic=((8, b"AVI "),),
        min_size=64,
        max_size=512 * 1024 * 1024,
        length_parser="riff",
    ),
    FileSignature(
        name="WAV",
        extension=".wav",
        mime_type="audio/wav",
        category=FileCategory.AUDIO.value,
        header=b"RIFF",
        secondary_magic=((8, b"WAVE"),),
        min_size=44,
        max_size=256 * 1024 * 1024,
        length_parser="riff",
    ),
    FileSignature(
        name="FLAC",
        extension=".flac",
        mime_type="audio/flac",
        category=FileCategory.AUDIO.value,
        header=b"fLaC",
        min_size=64,
        max_size=128 * 1024 * 1024,
    ),
    FileSignature(
        name="MP3_ID3",
        extension=".mp3",
        mime_type="audio/mpeg",
        category=FileCategory.AUDIO.value,
        header=b"ID3",
        min_size=128,
        max_size=64 * 1024 * 1024,
    ),
    # --- Databases & Archives ---
    FileSignature(
        name="SQLITE3",
        extension=".sqlite",
        mime_type="application/vnd.sqlite3",
        category=FileCategory.BACKUP.value,
        header=b"SQLite format 3\x00",
        min_size=512,
        max_size=256 * 1024 * 1024,
        length_parser="sqlite",
    ),
    FileSignature(
        name="GZIP",
        extension=".gz",
        mime_type="application/gzip",
        category=FileCategory.ARCHIVE.value,
        header=b"\x1f\x8b\x08",
        min_size=32,
        max_size=128 * 1024 * 1024,
    ),
    FileSignature(
        name="SEVEN_ZIP",
        extension=".7z",
        mime_type="application/x-7z-compressed",
        category=FileCategory.ARCHIVE.value,
        header=b"7z\xbc\xaf\x27\x1c",
        min_size=32,
        max_size=256 * 1024 * 1024,
    ),
    FileSignature(
        name="RAR5",
        extension=".rar",
        mime_type="application/vnd.rar",
        category=FileCategory.ARCHIVE.value,
        header=b"Rar!\x1a\x07\x01\x00",
        min_size=32,
        max_size=256 * 1024 * 1024,
    ),
)


def _has_large_interior_zero_gap(payload: bytes, *, threshold: int = 4096) -> bool:
    """Detect large contiguous zero-filled holes inside a carved payload (TRIM/fragmentation hint)."""
    if len(payload) < threshold + 64:
        return False
    zero_block = b"\x00" * threshold
    pos = payload.find(zero_block, 32, len(payload) - 32)
    return pos >= 0


class SignatureRegistry:
    """Extensible registry of file signatures with structural length and container refiners."""

    def __init__(self, signatures: Iterable[FileSignature] | None = None) -> None:
        self._signatures: list[FileSignature] = list(
            DEFAULT_SIGNATURES if signatures is None else signatures
        )

    @property
    def signatures(self) -> tuple[FileSignature, ...]:
        return tuple(self._signatures)

    def register(self, signature: FileSignature) -> None:
        """Register an additional custom `FileSignature` at runtime."""
        if not signature.header:
            raise ValueError("FileSignature.header must be non-empty")
        self._signatures.append(signature)

    def match_header_at_buffer(self, buf: bytes) -> FileSignature | None:
        """Check whether `buf` starts with a known signature (including secondary magic checks)."""
        buf_len = len(buf)
        for sig in self._signatures:
            end = sig.header_offset + len(sig.header)
            if buf_len < end:
                continue
            if buf[sig.header_offset : end] != sig.header:
                continue
            # Check secondary magic bytes (e.g. RIFF + WEBP/AVI/WAVE)
            ok = True
            for sec_off, sec_bytes in sig.secondary_magic:
                if buf_len < sec_off + len(sec_bytes) or buf[sec_off : sec_off + len(sec_bytes)] != sec_bytes:
                    ok = False
                    break
            if not ok:
                continue
            # Format-specific strict header sanity guards to prevent false positives
            if sig.name == "JPEG":
                if buf_len < 4 or buf[3] not in _VALID_JPEG_MARKERS:
                    continue
            elif sig.name == "BMP":
                if buf_len < 18:
                    continue
                bf_size = struct.unpack_from("<I", buf, 2)[0]
                reserved = struct.unpack_from("<I", buf, 6)[0]
                bf_off_bits = struct.unpack_from("<I", buf, 10)[0]
                dib_size = struct.unpack_from("<I", buf, 14)[0]
                if (
                    reserved != 0
                    or dib_size not in (12, 40, 52, 56, 108, 124)
                    or bf_size < 54
                    or bf_size > sig.max_size
                    or bf_off_bits < (14 + dib_size)
                    or bf_off_bits >= bf_size
                ):
                    continue
            elif sig.name == "PDF":
                if buf_len < 8 or buf[5:6] not in (b"1", b"2") or buf[6:7] != b"." or not (48 <= buf[7] <= 57):
                    continue
            elif sig.name == "ISO_BMFF":
                if buf_len < 12:
                    continue
                box_sz = struct.unpack_from(">I", buf, 0)[0]
                if box_sz < 16 or box_sz > 512 or (box_sz % 4) != 0:
                    continue
            elif sig.name == "ZIP_CONTAINER":
                if buf_len < 30:
                    continue
                ver_needed, _gp_flag, comp_method = struct.unpack_from("<HHH", buf, 4)
                fname_len = struct.unpack_from("<H", buf, 26)[0]
                if ver_needed == 0 or ver_needed > 63 or comp_method not in (0, 8, 9, 12, 14, 93, 98, 99) or fname_len == 0 or fname_len > 1024:
                    continue
            elif sig.name == "GZIP":
                if buf_len < 10 or (buf[3] & 0xE0) != 0:
                    continue
            elif sig.name == "MP3_ID3":
                if buf_len < 10 or buf[3] not in (2, 3, 4) or buf[4] != 0:
                    continue
                # Synchsafe 28-bit ID3 tag size must have MSB == 0 in all 4 bytes
                if any(b & 0x80 for b in buf[6:10]):
                    continue
            return sig
        return None

    def classify_at_offset(
        self,
        reader: ReadOnlyBlockReader,
        offset: int,
        *,
        max_inspect_bytes: int | None = None,
    ) -> SignatureMatch | None:
        """Inspect bytes at `offset` in `reader`, returning a refined `SignatureMatch` if valid."""
        head = reader.read_at(offset, 64)
        if not head:
            return None
        sig = self.match_header_at_buffer(head)
        if sig is None:
            return None

        cap = min(sig.max_size, max_inspect_bytes) if max_inspect_bytes is not None else sig.max_size
        remaining = max(0, reader.size_bytes - offset)
        bound = min(cap, remaining)
        if bound < sig.min_size:
            return SignatureMatch(
                signature_name=sig.name,
                extension=sig.extension,
                mime_type=sig.mime_type,
                category=sig.category,
                offset_bytes=offset,
                estimated_size=bound,
                confidence=0.35,
                footer_found=False,
                length_source="HEURISTIC",
                health_flags=(HealthFlag.TRUNCATED_AT_EOF,),
                notes=("Payload smaller than minimum valid format size.",),
            )

        parser = sig.length_parser
        if parser == "bmp":
            return self._parse_bmp(reader, offset, sig, bound)
        if parser == "riff":
            return self._parse_riff(reader, offset, sig, bound)
        if parser == "sqlite":
            return self._parse_sqlite(reader, offset, sig, bound)
        if parser == "png":
            return self._parse_png(reader, offset, sig, bound)
        if parser == "isobmff":
            return self._parse_isobmff(reader, offset, sig, bound)
        if parser == "zip":
            return self._parse_zip(reader, offset, sig, bound)
        if parser == "jpeg":
            return self._parse_jpeg(reader, offset, sig, bound)
        if parser == "pdf":
            return self._parse_pdf(reader, offset, sig, bound)
        return self._parse_generic_footer(reader, offset, sig, bound)

    def _parse_bmp(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        hdr = reader.read_at(offset, 54)
        bf_size = struct.unpack_from("<I", hdr, 2)[0]
        flags: list[HealthFlag] = []
        notes: list[str] = ["Exact size derived from BMP BITMAPFILEHEADER.bfSize."]
        conf = 0.92
        est = bf_size
        if bf_size > bound:
            est = bound
            flags.append(HealthFlag.TRUNCATED_AT_EOF)
            conf = 0.55
            notes.append(f"Declared BMP size ({bf_size} B) exceeds remaining readable image ({bound} B).")
        else:
            flags.append(HealthFlag.INTACT)
        return SignatureMatch(
            signature_name=sig.name,
            extension=sig.extension,
            mime_type=sig.mime_type,
            category=sig.category,
            offset_bytes=offset,
            estimated_size=est,
            confidence=conf,
            footer_found=False,
            length_source="STRUCTURAL",
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_riff(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        hdr = reader.read_at(offset, 12)
        chunk_sz = struct.unpack_from("<I", hdr, 4)[0]
        declared = 8 + chunk_sz
        flags: list[HealthFlag] = []
        notes: list[str] = [f"Exact size derived from RIFF container header ({declared} B)."]
        conf = 0.94
        est = declared
        if declared < sig.min_size or declared > sig.max_size:
            est = min(bound, sig.min_size)
            flags.append(HealthFlag.OVERWRITTEN_OR_CORRUPT)
            conf = 0.35
        elif declared > bound:
            est = bound
            flags.append(HealthFlag.TRUNCATED_AT_EOF)
            conf = 0.55
            notes.append(f"Declared RIFF size ({declared} B) exceeds readable image ({bound} B).")
        else:
            flags.append(HealthFlag.INTACT)
        return SignatureMatch(
            signature_name=sig.name,
            extension=sig.extension,
            mime_type=sig.mime_type,
            category=sig.category,
            offset_bytes=offset,
            estimated_size=est,
            confidence=conf,
            footer_found=False,
            length_source="STRUCTURAL",
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_sqlite(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        hdr = reader.read_at(offset, 100)
        if len(hdr) < 32:
            return SignatureMatch(
                sig.name, sig.extension, sig.mime_type, sig.category,
                offset, len(hdr), 0.4, False, "HEURISTIC", (HealthFlag.TRUNCATED_AT_EOF,),
            )
        raw_page_sz = struct.unpack_from(">H", hdr, 16)[0]
        page_sz = 65536 if raw_page_sz == 1 else raw_page_sz
        page_cnt = struct.unpack_from(">I", hdr, 28)[0]
        flags: list[HealthFlag] = []
        notes: list[str] = []
        if page_sz >= 512 and (page_sz & (page_sz - 1)) == 0 and page_cnt > 0:
            declared = page_sz * page_cnt
            notes.append(f"Exact SQLite3 size derived from header ({page_cnt} pages x {page_sz} B).")
            if declared <= bound:
                est = declared
                flags.append(HealthFlag.INTACT)
                conf = 0.95
            else:
                est = bound
                flags.append(HealthFlag.TRUNCATED_AT_EOF)
                conf = 0.55
        else:
            est = min(bound, max(page_sz if page_sz >= 512 else 4096, sig.min_size))
            flags.append(HealthFlag.SIZE_MISMATCH)
            conf = 0.65
            notes.append("SQLite3 page count was 0 or legacy format; bounded size estimate used.")
        return SignatureMatch(
            signature_name=sig.name,
            extension=sig.extension,
            mime_type=sig.mime_type,
            category=sig.category,
            offset_bytes=offset,
            estimated_size=est,
            confidence=conf,
            footer_found=False,
            length_source="STRUCTURAL",
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_png(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        """Walk PNG chunks structurally from `IHDR` to `IEND` per PNG specification."""
        pos = 8
        saw_ihdr = False
        saw_iend = False
        flags: list[HealthFlag] = []
        notes: list[str] = []
        chunks_walked = 0

        while pos + 12 <= bound and chunks_walked < 4096:
            chdr = reader.read_at(offset + pos, 8)
            if len(chdr) < 8:
                break
            chunk_len = struct.unpack_from(">I", chdr, 0)[0]
            chunk_type = chdr[4:8]
            if not all((65 <= b <= 90) or (97 <= b <= 122) for b in chunk_type):
                flags.append(HealthFlag.LIKELY_FRAGMENTED)
                notes.append(f"Invalid PNG chunk type {chunk_type!r} at +0x{pos:x} (possible fragmentation/overwrite).")
                break
            if chunks_walked == 0:
                saw_ihdr = chunk_type == b"IHDR"
                if not saw_ihdr:
                    flags.append(HealthFlag.OVERWRITTEN_OR_CORRUPT)
                    break
            next_pos = pos + 12 + chunk_len
            if next_pos > bound:
                flags.append(HealthFlag.TRUNCATED_AT_EOF)
                notes.append(f"PNG chunk {chunk_type.decode('ascii')} extends past readable boundary.")
                pos = bound
                break
            pos = next_pos
            chunks_walked += 1
            if chunk_type == b"IEND":
                saw_iend = True
                break

        if saw_ihdr and saw_iend:
            flags.append(HealthFlag.INTACT)
            notes.append(f"Validated {chunks_walked} PNG chunks structurally from IHDR to IEND.")
            conf = 0.98
            src = "STRUCTURAL"
        else:
            if not saw_iend and HealthFlag.TRUNCATED_AT_EOF not in flags and HealthFlag.LIKELY_FRAGMENTED not in flags:
                flags.append(HealthFlag.TRUNCATED_AT_EOF)
            conf = 0.45 if saw_ihdr else 0.25
            src = "HEURISTIC"

        return SignatureMatch(
            signature_name=sig.name,
            extension=sig.extension,
            mime_type=sig.mime_type,
            category=sig.category,
            offset_bytes=offset,
            estimated_size=max(pos, 8),
            confidence=conf,
            footer_found=saw_iend,
            length_source=src,
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_isobmff(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        """Walk ISO BMFF top-level boxes (`ftyp`, `moov`, `mdat`, ...) and refine brand."""
        head = reader.read_at(offset, 24)
        major_brand = head[8:12] if len(head) >= 12 else b""
        ext = ".mp4"
        mime = "video/mp4"
        cat = FileCategory.VIDEO.value
        if major_brand in (b"heic", b"heix", b"mif1", b"msf1"):
            ext, mime, cat = ".heic", "image/heic", FileCategory.PHOTO.value
        elif major_brand in (b"avif", b"avis"):
            ext, mime, cat = ".avif", "image/avif", FileCategory.PHOTO.value
        elif major_brand == b"qt  ":
            ext, mime, cat = ".mov", "video/quicktime", FileCategory.VIDEO.value
        elif major_brand in (b"M4A ", b"M4B "):
            ext, mime, cat = ".m4a", "audio/mp4", FileCategory.AUDIO.value

        pos = 0
        boxes = 0
        flags: list[HealthFlag] = []
        notes: list[str] = [f"ISO BMFF major brand: {major_brand.decode('ascii', errors='replace')!r}."]
        while pos + 8 <= bound and boxes < 256:
            bhdr = reader.read_at(offset + pos, 16)
            if len(bhdr) < 8:
                break
            box_sz = struct.unpack_from(">I", bhdr, 0)[0]
            box_type = bhdr[4:8]
            if box_type not in _KNOWN_ISOBMFF_BOXES:
                break
            if box_sz == 1:
                if len(bhdr) < 16:
                    break
                box_sz = struct.unpack_from(">Q", bhdr, 8)[0]
            elif box_sz == 0:
                pos = bound
                boxes += 1
                break
            if box_sz < 8 or pos + box_sz > bound:
                flags.append(HealthFlag.TRUNCATED_AT_EOF)
                pos = min(bound, pos + box_sz) if box_sz >= 8 else pos
                break
            pos += box_sz
            boxes += 1

        if boxes >= 2 and not flags:
            flags.append(HealthFlag.INTACT)
            conf = 0.93
        elif boxes >= 1:
            conf = 0.72
            if not flags:
                flags.append(HealthFlag.INTACT)
        else:
            conf = 0.40
            flags.append(HealthFlag.OVERWRITTEN_OR_CORRUPT)

        notes.append(f"Walked {boxes} top-level ISO BMFF box(es) ({pos} B).")
        return SignatureMatch(
            signature_name=sig.name,
            extension=ext,
            mime_type=mime,
            category=cat,
            offset_bytes=offset,
            estimated_size=max(pos, 16),
            confidence=conf,
            footer_found=False,
            length_source="STRUCTURAL",
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_zip(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        """Locate ZIP EOCD (`PK\\x05\\x06`) and refine OOXML/ODF/EPUB container subtype."""
        scan_cap = min(bound, 16 * 1024 * 1024)
        blob = reader.read_at(offset, scan_cap)
        eocd_pos = blob.find(b"PK\x05\x06")
        ext = sig.extension
        mime = sig.mime_type
        cat = sig.category
        flags: list[HealthFlag] = []
        notes: list[str] = []

        if eocd_pos >= 0 and eocd_pos + 22 <= len(blob):
            comment_len = struct.unpack_from("<H", blob, eocd_pos + 20)[0]
            total_sz = eocd_pos + 22 + comment_len
            if total_sz <= len(blob):
                archive_bytes = blob[:total_sz]
                footer_found = True
                conf = 0.94
                # Refine OOXML / EPUB / ODF containers without writing to disk
                try:
                    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
                        names = set(zf.namelist())
                        if "word/document.xml" in names:
                            ext, mime, cat = ".docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", FileCategory.DOCUMENT.value
                            notes.append("Container refined to OOXML Word (.docx) via word/document.xml.")
                        elif "xl/workbook.xml" in names:
                            ext, mime, cat = ".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", FileCategory.DOCUMENT.value
                            notes.append("Container refined to OOXML Excel (.xlsx) via xl/workbook.xml.")
                        elif "ppt/presentation.xml" in names:
                            ext, mime, cat = ".pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", FileCategory.DOCUMENT.value
                            notes.append("Container refined to OOXML PowerPoint (.pptx) via ppt/presentation.xml.")
                        elif "META-INF/container.xml" in names and "mimetype" in names:
                            ext, mime, cat = ".epub", "application/epub+zip", FileCategory.DOCUMENT.value
                            notes.append("Container refined to EPUB via META-INF/container.xml.")
                        elif "content.xml" in names and "mimetype" in names:
                            ext, mime, cat = ".odt", "application/vnd.oasis.opendocument.text", FileCategory.DOCUMENT.value
                            notes.append("Container refined to OpenDocument (.odt) via content.xml.")
                        else:
                            notes.append(f"Validated ZIP central directory ({len(names)} member(s)).")
                    flags.append(HealthFlag.INTACT)
                    conf = 0.97
                except zipfile.BadZipFile:
                    flags.append(HealthFlag.OVERWRITTEN_OR_CORRUPT)
                    conf = 0.55
                    notes.append("ZIP EOCD found but central directory failed validation.")
                return SignatureMatch(
                    signature_name=sig.name,
                    extension=ext,
                    mime_type=mime,
                    category=cat,
                    offset_bytes=offset,
                    estimated_size=total_sz,
                    confidence=conf,
                    footer_found=footer_found,
                    length_source="STRUCTURAL",
                    health_flags=tuple(flags),
                    notes=tuple(notes),
                )

        flags.append(HealthFlag.TRUNCATED_AT_EOF)
        notes.append("ZIP local header found without valid EOCD within scan window.")
        return SignatureMatch(
            signature_name=sig.name,
            extension=ext,
            mime_type=mime,
            category=cat,
            offset_bytes=offset,
            estimated_size=len(blob),
            confidence=0.45,
            footer_found=False,
            length_source="MAX_BOUND",
            health_flags=tuple(flags),
            notes=tuple(notes),
        )

    def _parse_jpeg(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        """Scan JPEG from SOI (`FF D8 FF`) to EOI (`FF D9`), checking zero-filled interior gaps."""
        scan_cap = min(bound, 16 * 1024 * 1024)
        blob = reader.read_at(offset, scan_cap)
        # Walk marker segments until SOS (0xDA), then locate EOI (0xFFD9)
        pos = 2
        eoi_pos = -1
        while pos + 4 <= len(blob):
            if blob[pos] != 0xFF:
                break
            marker = blob[pos + 1]
            if marker == 0xD9:
                eoi_pos = pos
                break
            if marker == 0xDA:
                # Start of Scan: search entropy-coded payload for EOI
                eoi_pos = blob.find(b"\xff\xd9", pos + 2)
                break
            if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
                pos += 2
                continue
            seg_len = struct.unpack_from(">H", blob, pos + 2)[0]
            if seg_len < 2 or pos + 2 + seg_len > len(blob):
                break
            pos += 2 + seg_len

        if eoi_pos < 0:
            # Fallback scan for EOI when non-standard/corrupt segment length prevented walk
            eoi_pos = blob.find(b"\xff\xd9", 4)

        flags: list[HealthFlag] = []
        notes: list[str] = []
        if eoi_pos > 2:
            est = eoi_pos + 2
            payload = blob[:est]
            if _has_large_interior_zero_gap(payload):
                flags.append(HealthFlag.TRIMMED_OR_ZERO_FILLED)
                flags.append(HealthFlag.LIKELY_FRAGMENTED)
                conf = 0.50
                notes.append("Large interior zero-filled cluster run detected inside JPEG span.")
            else:
                flags.append(HealthFlag.INTACT)
                conf = 0.94
                notes.append("Matched JPEG SOI and EOI markers.")
            return SignatureMatch(
                sig.name, sig.extension, sig.mime_type, sig.category,
                offset, est, conf, True, "FOOTER", tuple(flags), tuple(notes),
            )

        flags.append(HealthFlag.TRUNCATED_AT_EOF)
        notes.append("JPEG EOI (0xFFD9) not found within bounded scan window.")
        return SignatureMatch(
            sig.name, sig.extension, sig.mime_type, sig.category,
            offset, len(blob), 0.42, False, "MAX_BOUND", tuple(flags), tuple(notes),
        )

    def _parse_pdf(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        scan_cap = min(bound, 16 * 1024 * 1024)
        blob = reader.read_at(offset, scan_cap)
        eof_pos = blob.find(b"%%EOF", 5)
        flags: list[HealthFlag] = []
        notes: list[str] = []
        if eof_pos > 0:
            end = eof_pos + 5
            while end < len(blob) and blob[end : end + 1] in (b"\r", b"\n"):
                end += 1
            if _has_large_interior_zero_gap(blob[:end]):
                flags.append(HealthFlag.TRIMMED_OR_ZERO_FILLED)
                conf = 0.50
                notes.append("Large interior zero-filled run detected inside PDF span.")
            else:
                flags.append(HealthFlag.INTACT)
                conf = 0.93
                notes.append("Matched %PDF- header and %%EOF trailer.")
            return SignatureMatch(
                sig.name, sig.extension, sig.mime_type, sig.category,
                offset, end, conf, True, "FOOTER", tuple(flags), tuple(notes),
            )
        flags.append(HealthFlag.TRUNCATED_AT_EOF)
        notes.append("PDF %%EOF trailer not found within bounded scan window.")
        return SignatureMatch(
            sig.name, sig.extension, sig.mime_type, sig.category,
            offset, len(blob), 0.45, False, "MAX_BOUND", tuple(flags), tuple(notes),
        )

    def _parse_generic_footer(
        self, reader: ReadOnlyBlockReader, offset: int, sig: FileSignature, bound: int
    ) -> SignatureMatch:
        scan_cap = min(bound, 4 * 1024 * 1024)
        blob = reader.read_at(offset, scan_cap)
        if sig.footer:
            fpos = blob.find(sig.footer, len(sig.header) + sig.header_offset)
            if fpos >= 0 and fpos + len(sig.footer) + sig.footer_extra_bytes <= len(blob):
                est = fpos + len(sig.footer) + sig.footer_extra_bytes
                return SignatureMatch(
                    sig.name, sig.extension, sig.mime_type, sig.category,
                    offset, est, 0.85, True, "FOOTER", (HealthFlag.INTACT,),
                    (f"Matched {sig.name} header and footer.",),
                )
        return SignatureMatch(
            sig.name, sig.extension, sig.mime_type, sig.category,
            offset, min(len(blob), 256 * 1024), 0.60, False, "HEURISTIC",
            (HealthFlag.SIZE_MISMATCH,),
            (f"{sig.name} has no deterministic trailer in this pass; bounded heuristic size used.",),
        )
