"""iPhone Photos-style Collections & Utilities + Samsung Folder Segregation Classifier.

Collections & Utilities (100% Local-First):
  - People        (OpenCV Haar frontal face cascade where model is available; honest fallback status)
  - Receipts      (Receipt filename/folder cues + tall/narrow white-paper text-line heuristic)
  - Handwriting   (Handwriting/note/whiteboard cues + pen-stroke curvature/ink heuristic)
  - Illustrations (Digital art/vector/graphic cues + low-noise flat-fill/outline heuristic)
  - QR Codes      (OpenCV QRCodeDetector with safe fallback)
  - Documents     (Document file types + bright white-paper scanned page heuristic)
  - Imports       (External camera/phone/messaging import folders: DCIM, 100APPLE, Downloads, WhatsApp, etc.)
  - Map           (GPS coordinates + OfflineGazetteer reverse-geocoding into city/region pins)
  - Screenshots   (Dedicated FileCategory.SCREENSHOT segregated stream)
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from typing import TYPE_CHECKING

from mitodam.config import DATA_CONFIG_EXTENSIONS, FileCategory, PHOTO_EXTENSIONS, VIDEO_EXTENSIONS
from mitodam.core.handwriting_detector import (
    compute_handwriting_ink_score,
    compute_printed_document_score,
    document_card_signals_bgr,
    fast_handwriting_check,
    handwriting_ink_score_bgr,
    printed_document_score_bgr,
)
from mitodam.core.two_signal import (
    PASSPORT_THRESHOLD,
    UTILITY_TAG_MAP,
    VerdictStatus,
    evaluate_two_signal,
    needs_ocr,
)
from mitodam.db.connection import DatabaseManager
from mitodam.db.repositories import ScanRunRepository
from mitodam.lazy_imports import LazyModule, module_available
from mitodam.platform.win32_paths import to_long_path

# Heavy stacks (numpy/cv2 + the people/semantic/face engines, which pull
# numpy/PIL/cv2) are LAZY: GalleryClassifier is constructed when the main
# window is built, and eager imports put all of them on the startup path
# (seconds under x64-on-ARM Prism emulation — user report 14 Dec 2026).
# Engines now construct on first classification use, on background
# threads. Type-only imports keep annotations precise.
np = LazyModule("numpy")
HAS_OPENCV = module_available("cv2")
cv2 = LazyModule("cv2") if HAS_OPENCV else None  # type: ignore[assignment]

if TYPE_CHECKING:  # pragma: no cover
    from mitodam.core.organizer import OfflineGazetteer
    from mitodam.core.people_index import PeopleIndexEngine
    from mitodam.core.semantic_index import SemanticIndex
    from mitodam.core.winrt_ocr import OcrEngineProtocol
    from mitodam.workers.face_embedder import InsightFaceEngine
    from mitodam.workers.siglip_embedder import SiglipSemanticEngine

CLASSIFIER_VERSION = 36  # v0.3.6 geometry-first; bump forces reclassification of stale runs
_log = logging.getLogger("mitodam.classifier")

# iPhone Photos-style Collections & Utilities (exact ordered grid)
SMART_COLLECTION_KEYS: tuple[tuple[str, str, str], ...] = (
    ("PEOPLE", "People", "Faces & portraits"),
    ("RECEIPTS", "Receipts", "Bills, orders & invoices"),
    ("HANDWRITING", "Handwriting", "Notes, sketches & whiteboards"),
    ("ILLUSTRATIONS", "Illustrations", "Digital art, vectors & graphics"),
    ("QR_CODES", "QR Codes", "Detected QR & ticket codes"),
    ("DOCUMENTS", "Documents", "Document photos & scanned pages"),
    ("IMPORTS", "Imports", "Camera, phone & downloads"),
    ("MAP", "Map", "GPS locations & places"),
    ("SCREENSHOTS", "Screenshots", "Segregated screen captures"),
    ("DUPLICATES", "Duplicates", "Extra copies & space"),
    ("PASSPORT_ID", "Passports / IDs", "Passports, IDs & licences"),
)

# (?<![a-z])...(?![a-z]), not \b...\b: "_" is a regex word character, so
# \breceipt\b missed "coffee_receipt_2025.pdf". Letter-lookarounds treat
# _ - . and space as separators but still reject "billboard"/"syntax".
_RECEIPT_RE = re.compile(r"(?<![a-z])(receipts?|invoices?|bills?|expenses?)(?![a-z])", re.IGNORECASE)
# Passport / ID filename cues (English + Italian). Whole phrases only, and
# callers must ALSO require an image extension: a bare "license" (e.g. a
# software LICENSE.md/.txt) is never a passport, and neither is the word
# "visa" inside "revision" or "dl" inside another word. No MRZ, ID number or
# OCR text is ever read, stored or logged (gallery plan §1.11).
_PASSPORT_ID_RE = re.compile(
    r"(passport|aadhaar|aadhar|pan[\s_-]?card|voter[\s_-]?id|driving[\s_-]?licen[cs]e"
    r"|driver'?s[\s_-]?licen[cs]e|national[\s_-]?id|identity[\s_-]?card"
    r"|\bid[\s_-]?card|residence[\s_-]?permit|permesso[\s_-]?di[\s_-]?soggiorno|permesso"
    r"|carta[\s_-]?(d.?)?identit|patente|(?<![a-z])visa(?![a-z]))",
    re.IGNORECASE,
)
# Handwriting filename cues. Deliberately NO "notebook": the substring
# matched every Jupyter/code folder ("notebooks_v2_client.py") and tagged
# source files as handwriting. A notebook photo is recognised by the ink
# scorer (deep_handwriting_check), not by the word "notebook" in a path.
_HANDWRITING_RE = re.compile(r"(?<![a-z])(handwrit\w*|whiteboard|goodnotes|notability|homework|notepad|hand[\s_-]?notes?|class[\s_-]?notes?|lecture[\s_-]?notes?|meeting[\s_-]?notes?|study[\s_-]?notes?)(?![a-z])", re.IGNORECASE)

# Extensions that may carry a Passport/ID or Handwriting tag. Passport/ID
# is an image only; handwriting is an image (or a scanned-note PDF).
_PASSPORT_IMAGE_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
    ".heic", ".heif", ".avif", ".gif", ".jp2", ".jxl",
})
_HANDWRITING_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
    ".heic", ".heif", ".avif", ".gif", ".jp2", ".jxl", ".pdf",
})
# Receipts are images or PDFs. Documents are real office/paper files only —
# never code or config (.py/.qml/.json/.lock/.xml/...).
_RECEIPT_EXTS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
    ".heic", ".heif", ".avif", ".gif", ".pdf",
})
_REAL_DOCUMENT_EXTS: frozenset[str] = frozenset({
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".txt", ".md", ".odt", ".ods", ".odp",
})
# Software-shipped text files are recognised by name: a LICENSE.txt /
# README.md / CHANGELOG in an app or package folder is not a user
# document, however real its .txt/.md extension is. On a whole-C:\ scan
# there are thousands of these; counting them inflates Documents exactly
# as the 1,100 LICENSE "passports" inflated Passports/IDs. They are still
# scanned and inventoried — just recognised for what they are.
_SOFTWARE_TEXT_PREFIXES: tuple[str, ...] = (
    "license", "licence", "copying", "notice", "third-party-notices",
    "third_party_notices", "readme", "changelog", "changes", "history",
    "authors", "contributors", "code_of_conduct", "security",
)


def _is_software_text_file(filename: str) -> bool:
    stem = filename.rsplit(".", 1)[0].lower() if "." in filename else filename.lower()
    return any(
        stem == prefix or stem.startswith((prefix + "-", prefix + "_", prefix + "."))
        for prefix in _SOFTWARE_TEXT_PREFIXES
    )
_ILLUSTRATION_RE = re.compile(
    r"(?<![a-z])(illustrat\w*|artwork|vector|comic|anime|clipart|digital[\s_-]?art|svg|logo[\s_-]?design|drawing)(?![a-z])",
    re.IGNORECASE,
)
_IMPORT_FOLDER_TOKENS = frozenset({
    "dcim", "100apple", "101apple", "102apple", "100andro", "100canon", "100nikon",
    "downloads", "download", "whatsapp", "whatsapp images", "whatsapp video",
    "telegram", "import", "imports", "airdrop", "sd_card", "camera roll", "camera",
})
_ILLUSTRATION_EXTS = frozenset({".svg", ".psd", ".ai", ".eps"})

# Cultural & Ceremonial Scene Regexes (Pillar 4 — Indian wedding rituals, birthdays, festivals, travel)
_CULTURAL_SCENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Haldi_Ceremony", re.compile(r"\b(haldi|pithi|nalangu|manja|tel_baan|ubtan)\b", re.IGNORECASE)),
    ("Mehndi_Ceremony", re.compile(r"\b(mehndi|mehendi|henna)\b", re.IGNORECASE)),
    ("Sangeet_Night", re.compile(r"\b(sangeet|garba|dandiya|cocktail_night|musical_night)\b", re.IGNORECASE)),
    ("Wedding_Muhurtham", re.compile(r"\b(muhurtham|muhurat|pheras|baraat|vivah|kalyanam|anand_karaj|nikah|shaadi|wedding)\b", re.IGNORECASE)),
    ("Wedding_Reception", re.compile(r"\b(reception|walima)\b", re.IGNORECASE)),
    ("Birthday_Celebration", re.compile(r"\b(birthday|bday|cake_cutting)\b", re.IGNORECASE)),
    ("Festival_Celebration", re.compile(r"\b(diwali|deepavali|holi|pongal|onam|navratri|dussehra|eid|christmas|ganesh)\b", re.IGNORECASE)),
)


def infer_cultural_scene_tags_from_bgr(bgr: np.ndarray) -> set[str]:
    """Detect ceremonial lighting & color palettes (e.g. Haldi turmeric-gold, Sangeet stage lighting, Muhurtham crimson-gold)."""
    out: set[str] = set()
    if not (HAS_OPENCV and cv2 is not None) or bgr is None or bgr.size == 0:
        return out
    try:
        h, w = bgr.shape[:2]
        scale = min(1.0, 320.0 / max(1, w, h))
        work = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        vivid = (sat >= 105) & (val >= 70)
        vivid_frac = float(vivid.mean())
        if vivid_frac >= 0.28:
            # Marigold / turmeric yellow-orange (OpenCV Hue 15..33) -> Haldi signature
            yellow_gold = float((((hue >= 15) & (hue <= 33)) & vivid).mean())
            # Crimson / vermilion bridal red (OpenCV Hue 0..10 or 168..180) + gold -> Muhurtham signature
            crimson_red = float(((((hue <= 10) | (hue >= 168))) & vivid).mean())
            if yellow_gold >= 0.36 and crimson_red < 0.18:
                out.add("Haldi_Ceremony")
            elif crimson_red >= 0.24 and yellow_gold >= 0.10:
                out.add("Wedding_Muhurtham")

        # Low-key dark evening ambient with neon magenta/purple/amber stage lighting -> Sangeet signature
        dark_bg = float((val < 65).mean())
        stage_lights = float((((hue >= 125) & (hue <= 167)) & (sat >= 110) & (val >= 110)).mean())
        if dark_bg >= 0.38 and stage_lights >= 0.12:
            out.add("Sangeet_Night")
    except Exception:
        pass
    return out


def detect_cultural_scene_tags(
    path: str | Path,
    *,
    filename: str = "",
    parent_rel_dir: str = "",
    is_video: bool = False,
    inspect_pixels: bool = True,
) -> list[str]:
    """Combine folder/filename cultural cues with photo or video-keyframe visual palette cues."""
    tags: set[str] = set()
    combined_text = f"{parent_rel_dir} {filename}".replace("-", "_")
    for label, pat in _CULTURAL_SCENE_PATTERNS:
        if pat.search(combined_text):
            tags.add(label)

    if inspect_pixels and HAS_OPENCV and cv2 is not None and not tags:
        if is_video:
            from mitodam.core.people_index import sample_video_keyframes_bgr

            for frame in sample_video_keyframes_bgr(path, anchors=(0.25, 0.65), max_dim=360):
                tags.update(infer_cultural_scene_tags_from_bgr(frame))
        else:
            try:
                data = np.fromfile(to_long_path(path), dtype=np.uint8)
                if data.size > 0:
                    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if bgr is not None:
                        tags.update(infer_cultural_scene_tags_from_bgr(bgr))
            except Exception:
                pass
    return sorted(tags)


@dataclass(slots=True)
class SmartCollectionSummary:
    key: str
    title: str
    subtitle: str
    item_count: int
    total_bytes: int
    cover_rel_path: str | None = None
    status_note: str = ""


@dataclass(slots=True)
class FolderGroupSummary:
    folder_rel_dir: str
    display_name: str
    item_count: int
    total_bytes: int
    dominant_category: str
    cover_rel_path: str | None = None


class GalleryClassifier:
    """Modular local-first detector for iPhone Collections & Utilities + Samsung Folder Views."""

    def __init__(
        self,
        db: DatabaseManager,
        gazetteer: OfflineGazetteer | None = None,
        people_index: PeopleIndexEngine | None = None,
        semantic_engine: SiglipSemanticEngine | None = None,
        ocr_engine: OcrEngineProtocol | None = None,
        face_engine: InsightFaceEngine | None = None,
        enable_semantic: bool = True,
    ) -> None:
        self._db = db
        self._runs = ScanRunRepository(db)
        self._gazetteer = gazetteer
        # Engines are LAZY properties (below): GalleryClassifier is
        # constructed at main-window build, and constructing/importing
        # the people/semantic/face stacks there put numpy/cv2/PIL on
        # the startup path. Injected instances (tests) are used as-is.
        # enable_semantic=False restores the exact pre-Phase-1
        # filename/ink behaviour.
        self._people_obj = people_index
        self._semantic_obj = semantic_engine
        self._ocr_obj = ocr_engine
        self._face_engine_obj = face_engine
        self._semantic_index_obj = None
        self._enable_semantic = enable_semantic
        self._face_cascade_loaded = False
        self._face_cascade = None
        self._qr_detector_loaded = False
        self._qr_detector = None

    @property
    def _people(self):  # PeopleIndexEngine, constructed on first use
        if self._people_obj is None:
            from mitodam.core.people_index import PeopleIndexEngine

            self._people_obj = PeopleIndexEngine(self._db)
        return self._people_obj

    @property
    def _semantic(self):  # SiglipSemanticEngine (probe-only construction)
        if self._semantic_obj is None:
            from mitodam.workers.siglip_embedder import SiglipSemanticEngine

            self._semantic_obj = SiglipSemanticEngine()
        return self._semantic_obj

    @property
    def _ocr(self):  # OcrEngineProtocol (WinRT; absent off Windows)
        if self._ocr_obj is None:
            from mitodam.core.winrt_ocr import WinRtOcrEngine

            self._ocr_obj = WinRtOcrEngine()
        return self._ocr_obj

    @property
    def _face_engine(self):  # InsightFaceEngine, shared with People
        if self._face_engine_obj is None:
            self._face_engine_obj = self._people.face_engine
        return self._face_engine_obj

    @property
    def _semantic_index(self):  # SemanticIndex
        if self._semantic_index_obj is None:
            from mitodam.core.semantic_index import SemanticIndex

            self._semantic_index_obj = SemanticIndex(self._db)
        return self._semantic_index_obj

    def _get_gazetteer(self) -> OfflineGazetteer:
        if self._gazetteer is None:
            from mitodam.core.organizer import OfflineGazetteer

            self._gazetteer = OfflineGazetteer()
        return self._gazetteer

    def _get_face_cascade(self):
        if not self._face_cascade_loaded:
            self._face_cascade = self._load_face_cascade()
            self._face_cascade_loaded = True
        return self._face_cascade

    def _get_qr_detector(self):
        if not self._qr_detector_loaded:
            self._qr_detector = cv2.QRCodeDetector() if (HAS_OPENCV and cv2 is not None) else None
            self._qr_detector_loaded = True
        return self._qr_detector

    @staticmethod
    def _load_face_cascade():
        if not (HAS_OPENCV and cv2 is not None):
            return None
        try:
            haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
            if haar_dir:
                xml = Path(haar_dir) / "haarcascade_frontalface_default.xml"
                if xml.is_file():
                    clf = cv2.CascadeClassifier(str(xml))
                    if not clf.empty():
                        return clf
        except Exception:
            pass
        return None

    @property
    def face_detector_available(self) -> bool:
        if self._people.is_available:
            return True
        if not (HAS_OPENCV and cv2 is not None):
            return False
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        return bool(haar_dir and (Path(haar_dir) / "haarcascade_frontalface_default.xml").is_file())

    @property
    def qr_detector_available(self) -> bool:
        return bool(HAS_OPENCV and cv2 is not None)

    @staticmethod
    def _is_import_path(parent_rel_dir: str, filename: str, extension: str = "") -> bool:
        """True only for genuine camera/phone/download MEDIA.

        The extension gate matters: without it a source file inside a folder
        literally named "imports" (or "camera") was tagged as an Import.
        """
        if extension and extension.lower() not in PHOTO_EXTENSIONS and extension.lower() not in VIDEO_EXTENSIONS:
            return False
        if parent_rel_dir:
            segs = [s.strip().lower() for s in parent_rel_dir.replace("/", "\\").split("\\") if s.strip()]
            if any(seg in _IMPORT_FOLDER_TOKENS for seg in segs):
                return True
        low = filename.lower()
        return low.startswith(("img-", "img_", "pxl_", "dsc", "mvi_", "vid_", "whatsapp "))

    def detect_qr_code(self, path: str | Path, *, is_video: bool = False) -> str | None:
        """Detect QR codes locally using OpenCV QRCodeDetector across photos or video keyframes."""
        det = self._get_qr_detector()
        if det is None or cv2 is None:
            return None
        try:
            if is_video:
                from mitodam.core.people_index import sample_video_keyframes_bgr

                for bgr in sample_video_keyframes_bgr(path, anchors=(0.20, 0.60), max_dim=960):
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    decoded, points, _ = det.detectAndDecode(gray)
                    if decoded:
                        return str(decoded)[:120]
                    if points is not None and len(points) > 0:
                        return "QR_DETECTED"
                return None

            data = np.fromfile(to_long_path(path), dtype=np.uint8)
            if data.size == 0:
                return None
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                return None
            h, w = img.shape[:2]
            scale = min(1.0, 1200.0 / max(w, h))
            if scale < 1.0:
                img = cv2.resize(img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
            decoded, points, _ = det.detectAndDecode(img)
            if decoded:
                return str(decoded)[:120]
            if points is not None and len(points) > 0:
                return "QR_DETECTED"
        except Exception:
            pass
        return None

    def detect_people_count(self, path: str | Path, *, is_video: bool = False) -> int:
        """Detect faces locally via YuNet/SFace or Haar cascade on photos and video keyframes."""
        dets = self._people.detect_and_embed_file(path, is_video=is_video)
        if dets:
            return len(dets)
        if is_video:
            return 0
        cascade = self._get_face_cascade()
        if cascade is None or cv2 is None:
            return 0
        try:
            data = np.fromfile(to_long_path(path), dtype=np.uint8)
            if data.size == 0:
                return 0
            gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size == 0:
                return 0
            h, w = gray.shape[:2]
            scale = min(1.0, 640.0 / max(w, h))
            if scale < 1.0:
                gray = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(32, 32)
            )
            return int(len(faces)) if faces is not None else 0
        except Exception:
            return 0

    @staticmethod
    def analyze_utility_visual_signals(
        path: str | Path,
        *,
        filename: str,
        parent_rel_dir: str,
        extension: str,
        has_camera_exif: bool,
        has_faces: bool = False,
        is_screenshot: bool = False,
    ) -> set[str]:
        """Classify Receipts, Handwriting, Illustrations & Scanned Documents locally with strict false-positive guards."""
        tags: set[str] = set()
        ext_low = extension.lower()
        combined_name = f"{parent_rel_dir} {filename}"
        is_receipt_file = ext_low in _RECEIPT_EXTS
        is_handwriting_file = ext_low in _HANDWRITING_EXTS
        is_image_file = ext_low in _PASSPORT_IMAGE_EXTS

        # Filename cues are gated on file type: a .py/.md/.txt file is never
        # a receipt, a handwritten note or an illustration, whatever its name
        # or folder says ("syntax" contains "tax", "posters" contains "pos",
        # "notebooks_v2_client.py" contains "notebook").
        if is_receipt_file and _RECEIPT_RE.search(combined_name):
            tags.add("RECEIPTS")
            tags.add("DOCUMENTS")
        if is_handwriting_file and (
            fast_handwriting_check(filename, parent_rel_dir, ext_low)[0]
            or _HANDWRITING_RE.search(combined_name)
        ):
            tags.add("HANDWRITING")
        if ext_low in _ILLUSTRATION_EXTS or (
            is_image_file and not has_faces and not has_camera_exif
            and _ILLUSTRATION_RE.search(combined_name)
        ):
            tags.add("ILLUSTRATIONS")

        if not (HAS_OPENCV and cv2 is not None):
            return tags

        try:
            data = np.fromfile(to_long_path(path), dtype=np.uint8)
            if data.size < 128:
                return tags
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return tags
            orig_h, orig_w = bgr.shape[:2]

            # True UI screenshot guard (v0.3.5): a text-heavy screenshot
            # (chat/settings/app UI) has printed-text geometry and was
            # being vetoed into DOCUMENTS. Exact screen dimensions +
            # PNG + large flat UI areas = screenshot, not a document
            # photo. A screenshot-NAMED document photo (JPEG, camera
            # dimensions, paper texture) does not match and the
            # document veto below still applies to it.
            if is_screenshot and ext_low == ".png" and not has_camera_exif:
                _screen_dims = {
                    (1920, 1080), (1080, 1920), (2560, 1440), (1440, 2560),
                    (1366, 768), (1536, 864), (1280, 720), (720, 1280),
                    (1080, 2400), (2400, 1080), (1080, 2340), (1170, 2532),
                    (1290, 2796), (1440, 3120), (1440, 3200), (1080, 2160),
                    (2160, 1080), (2048, 2732), (1668, 2388), (1640, 2360),
                }
                if (orig_w, orig_h) in _screen_dims:
                    _gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    _dx = np.abs(np.diff(_gray.astype(np.int16), axis=1))
                    _dy = np.abs(np.diff(_gray.astype(np.int16), axis=0))
                    _flat = 0.5 * (float((_dx == 0).mean()) + float((_dy == 0).mean()))
                    if _flat >= 0.80:
                        tags.discard("DOCUMENTS")
                        tags.discard("HANDWRITING")
                        tags.discard("ILLUSTRATIONS")
                        tags.add("SCREENSHOTS")
                        return tags

            scale = min(1.0, 480.0 / max(1, orig_w, orig_h))
            if scale < 1.0:
                bgr = cv2.resize(bgr, (max(32, int(orig_w * scale)), max(32, int(orig_h * scale))), interpolation=cv2.INTER_AREA)

            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            bright_low_sat = float(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 180)).mean())
            edges = cv2.Canny(gray, 80, 180)
            edge_density = float((edges > 0).mean())

            # 1. PRINTED document/certificate FIRST (v0.3.2 user rule: an
            #    image of a certificate IS a document, never handwriting).
            #    Ink score alone filed his printed 10th/12th certificates
            #    as Handwriting (cert ink=0.92 synthetic). Printed glyph-row
            #    geometry wins; faces do NOT veto (certificates carry a
            #    portrait photo + stamps).
            # Single decode: geometry from the image already in hand.
            printed_score = printed_document_score_bgr(bgr)
            if printed_score >= 0.35 and "RECEIPTS" not in tags:  # signature on printed doc != handwriting
                tags.add("DOCUMENTS")
                tags.discard("HANDWRITING")
            elif "RECEIPTS" not in tags:
                ink_score = handwriting_ink_score_bgr(bgr)
                if ink_score >= 0.62:
                    tags.add("HANDWRITING")

            # 2. Printed Scanned Document & Tall Receipt Detection
            if bright_low_sat >= 0.56 and 0.015 <= edge_density <= 0.28:
                aspect_tall = orig_h / max(1, orig_w)
                if aspect_tall >= 1.60:
                    tags.add("RECEIPTS")
                    tags.add("DOCUMENTS")
                elif "HANDWRITING" not in tags:
                    tags.add("DOCUMENTS")

            # 2b. Passport / ID card shape (tag only, no text read).
            #     Bright white-paper card in landscape, ~1.4–1.6:1 (ISO
            #     ID-1 card ratio), with a portrait-photo region + a
            #     machine-readable-zone-like bottom band implied by the
            #     edge density. Never the MRZ text or any ID number.
            #     Shape alone NEVER tags: a filename cue (passport, driving
            #     licence, ...) is required, otherwise every bright
            #     landscape photo/card is misfiled as an ID.
            card = document_card_signals_bgr(bgr)
            if (
                "DOCUMENTS" in tags
                and "HANDWRITING" not in tags
                and "RECEIPTS" not in tags
                and 1.30 <= orig_w / max(1, orig_h) <= 1.80
                and (has_faces or _PASSPORT_ID_RE.search(filename)
                     or card["header_band"])
            ):
                tags.add("PASSPORT_ID")

            # 3. Strict Illustration / Vector / Cel-Shaded Digital Art Detection:
            #    NEVER tag camera photos, portraits/people, screenshots, handwriting, or receipts as illustrations!
            if (
                not has_camera_exif
                and not has_faces
                and not is_screenshot
                and "HANDWRITING" not in tags
                and "RECEIPTS" not in tags
                and bright_low_sat < 0.72
            ):
                dx = np.abs(np.diff(gray.astype(np.int16), axis=1))
                dy = np.abs(np.diff(gray.astype(np.int16), axis=0))
                flat_ratio = 0.5 * (float((dx == 0).mean()) + float((dy == 0).mean()))
                near_flat_ratio = 0.5 * (float((dx <= 2).mean()) + float((dy <= 2).mean()))
                vivid_ratio = float((hsv[:, :, 1] > 135).mean())

                # Color quantization concentration (4-bit per channel = 4096 bins)
                q_rgb = (bgr >> 4).astype(np.int32)
                bins = (q_rgb[:, :, 0] << 8) | (q_rgb[:, :, 1] << 4) | q_rgb[:, :, 2]
                counts = np.bincount(bins.ravel())
                top_k = np.sort(counts)[-12:] if counts.size >= 12 else counts
                top12_coverage = float(top_k.sum()) / max(1.0, float(bins.size))

                # Micro-grain check (real photos carry sensor/lighting micro-noise inside smooth regions)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                grain_std = float(np.abs(gray.astype(np.float32) - blurred.astype(np.float32)).mean())

                # Photographic skin-tone guard (prevents EXIF-stripped people portraits from matching Illustrations)
                ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
                skin_mask = (
                    (ycrcb[:, :, 0] > 70)
                    & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
                    & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
                )
                skin_ratio = float(skin_mask.mean())

                is_flat_vector = (
                    flat_ratio >= 0.68
                    and top12_coverage >= 0.80
                    and vivid_ratio >= 0.28
                    and edge_density >= 0.004
                    and skin_ratio < 0.14
                )
                is_cel_shaded_art = (
                    near_flat_ratio >= 0.72
                    and top12_coverage >= 0.72
                    and vivid_ratio >= 0.34
                    and edge_density >= 0.020
                    and grain_std < 6.5
                    and skin_ratio < 0.10
                )
                if is_flat_vector or is_cel_shaded_art:
                    tags.add("ILLUSTRATIONS")
        except Exception:
            pass
        return tags

    def _run_semantic_sweep(
        self,
        run_id: int,
        root_path: str,
        rows: list,
        *,
        max_visual_scan: int,
    ) -> tuple[dict[int, set[str]], int]:
        """Phase 1 Stage 1 sweep: SigLIP 2 embeddings + two-signal verdicts.

        Embeds image candidates (same visual-scan cap as the rest of the
        classifier), stores 768-d vectors + anchor scores, runs WinRT OCR
        only on Signal-1 document candidates, records verdicts, and
        returns ({file_id: confirmed smart_tags}, candidates_consumed)
        so the caller can stream rows in pages under one global cap.
        Ambiguous/rejected
        verdicts are stored for the Phase 3 review queue but add NO tag.
        Any failure (no model, no onnxruntime, no OCR) degrades to the
        existing filename/ink classification — never a crash, never a
        false confirmation. OCR text is transient and never stored.
        """
        confirmed_tags: dict[int, set[str]] = {}
        if max_visual_scan <= 0:
            return confirmed_tags, 0
        if not self._enable_semantic or not self._semantic.is_available:
            return confirmed_tags, 0
        anchors = self._semantic.anchors()
        if anchors is None:
            return confirmed_tags, 0

        candidates = []
        for r in rows:
            if '"MANUAL_TAG"' in str(r["smart_tags"] or ""):
                continue
            cat = str(r["category"])
            ext = str(r["extension"]).lower()
            if cat not in (
                FileCategory.PHOTO.value,
                FileCategory.SCREENSHOT.value,
                FileCategory.HANDWRITING.value,
                FileCategory.DOCUMENT.value,
            ):
                continue
            if ext not in _PASSPORT_IMAGE_EXTS:
                continue
            candidates.append(r)
            if len(candidates) >= max_visual_scan:
                break
        if not candidates:
            return confirmed_tags, 0

        from mitodam.core.photo_quality import sharpness_score_rgb
        from mitodam.workers.siglip_embedder import load_rgb_for_semantic

        # Decode in bounded chunks so a huge library never holds more
        # than one micro-batch of images in RAM.
        chunk_size = max(1, self._semantic.batch_size * 4)
        for start in range(0, len(candidates), chunk_size):
            chunk = candidates[start : start + chunk_size]
            decoded: list[tuple[object, np.ndarray]] = []
            for r in chunk:
                full_path = os.path.join(root_path, str(r["rel_path"]).replace("\\", "/"))
                rgb = load_rgb_for_semantic(full_path)
                if rgb is not None:
                    decoded.append((r, rgb))
            if not decoded:
                continue
            scored = self._semantic.score_rgb_batch([rgb for _r, rgb in decoded])
            if len(scored) != len(decoded):
                # Semantic layer unavailable mid-sweep: stop, keep the
                # filename/ink results. Nothing partial is confirmed.
                # Report the whole budget consumed so a paging caller
                # does not retry the sweep on later pages.
                return confirmed_tags, max_visual_scan
            store_items = []
            sharpness_updates: list[tuple[float, int]] = []
            for (r, rgb), (vec, scores) in zip(decoded, scored):
                fid = int(r["file_id"])
                store_items.append((fid, vec, scores))
                # Master Plan Step 1: Laplacian-variance sharpness at
                # decode time, stored for Best Photo / keeper ranking.
                sharpness_updates.append((sharpness_score_rgb(rgb), fid))
                height, width = rgb.shape[:2]
                aspect = (height / width) if width else None
                ocr_result = None
                ocr_attempted = False
                if needs_ocr(scores, aspect_ratio=aspect):
                    ocr_result = self._ocr.recognize(os.path.join(root_path, str(r["rel_path"]).replace("\\", "/")))
                    # OCR unavailable/failed -> Signal 2 absent -> ambiguous.
                    ocr_attempted = ocr_result is not None
                # Phase 2 passport face gate: run InsightFace only on
                # passport candidates (conditional, like OCR). None =
                # engine unavailable -> verdict stays ambiguous.
                face_count: int | None = None
                if scores.prob("passport_id") >= PASSPORT_THRESHOLD:
                    face_count = self._face_engine.count_faces_rgb(rgb)
                verdicts = evaluate_two_signal(
                    scores,
                    ocr=ocr_result,
                    ocr_attempted=ocr_attempted,
                    has_camera_exif=bool(r["camera_model"]),
                    aspect_ratio=aspect,
                    face_count=face_count,
                )
                if verdicts:
                    self._semantic_index.store_verdicts(run_id, fid, verdicts)
                for verdict in verdicts:
                    if verdict.status is VerdictStatus.CONFIRMED:
                        tag = UTILITY_TAG_MAP.get(verdict.utility_type)
                        if tag:
                            confirmed_tags.setdefault(fid, set()).add(tag)
                            if tag == "RECEIPTS":
                                confirmed_tags[fid].add("DOCUMENTS")
            self._semantic_index.store_embeddings(run_id, self._semantic.model_tag, store_items)
            if sharpness_updates:
                with self._db.transaction() as conn:
                    conn.executemany(
                        "UPDATE files SET sharpness_score = ? WHERE file_id = ?",
                        sharpness_updates,
                    )
        return confirmed_tags, len(candidates)

    def classify_run_smart_collections(
        self,
        run_id: int,
        *,
        max_visual_scan: int = 2000,
        progress_callback: Callable[[int, int], None] | None = None,
        enable_enrichment: bool = True,
        cancel_event=None,
    ) -> dict[str, int]:
        """Geometry-first classification (v0.3.6 root-cause fix).

        Phase 1 (deterministic, no models): filename/path/GPS/Imports +
        single-decode document geometry for EVERY image, flushed every
        100 files with live progress. Documents/Handwriting/Screenshots/
        Imports/Passports populate here even if every model is absent,
        slow or hung. Phase 2 (enrichment): QR, People/InsightFace,
        cultural scene, SigLIP+OCR two-signal — per-item error isolation,
        tags merged into Phase 1 results, flushed every 50. One failure
        or hang-prone stage can never again hold all results hostage:
        the old design ran SigLIP+per-image WinRT OCR first and flushed
        only every 500 files, so a 210-file folder persisted nothing.
        """
        import time as _time

        run = self._runs.get_run(run_id)
        if run is None:
            raise ValueError(f"Scan run_id={run_id} not found.")
        root_path = run.root_path
        started = _time.perf_counter()
        with self._db.read_cursor() as cur:
            total = int(cur.execute(
                "SELECT COUNT(*) FROM files WHERE run_id = ? AND is_keeper = 1 "
                "AND (is_sidecar = 0 OR paired_master_id IS NULL)", (run_id,),
            ).fetchone()[0])
        counts: dict[str, int] = {k: 0 for k, _, _ in SMART_COLLECTION_KEYS}
        # fid -> [tags, scene_tags, row-dict] for enrichment merge.
        state: dict[int, dict] = {}
        updates: list[tuple[str, str | None, int]] = []
        idx = 0
        last_file_id = 0
        cancelled = False
        _PAGE = 2000
        while not cancelled:
            with self._db.read_cursor() as cur:
                rows = cur.execute(
                    """
                    SELECT file_id, rel_path, parent_rel_dir, filename, extension, category,
                           is_screenshot, gps_lat, gps_lon, camera_model, resolved_datetime, smart_tags
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1
                      AND (is_sidecar = 0 OR paired_master_id IS NULL)
                      AND file_id > ?
                    ORDER BY file_id ASC LIMIT ?
                    """, (run_id, last_file_id, _PAGE)).fetchall()
            if not rows:
                break
            last_file_id = int(rows[-1]["file_id"])
            for r in rows:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                idx += 1
                fid = int(r["file_id"])
                existing = str(r["smart_tags"] or "")
                if '"MANUAL_TAG"' in existing:
                    try:
                        kept = set(json.loads(existing))
                    except (ValueError, TypeError):
                        kept = set()
                    state[fid] = {"tags": kept, "scene": [], "row": dict(r), "manual": True}
                    continue
                cat = str(r["category"]); rel_path = str(r["rel_path"])
                parent_rel = str(r["parent_rel_dir"]); filename = str(r["filename"])
                ext = str(r["extension"]).lower()
                full_path = os.path.join(root_path, rel_path.replace("\\", "/"))
                has_cam = bool(r["camera_model"])
                tags: set[str] = set()
                if (cat == FileCategory.SCREENSHOT.value or int(r["is_screenshot"] or 0)) and not has_cam:
                    tags.add("SCREENSHOTS")
                # NOTE: scan/metadata category HANDWRITING deliberately NOT
                # seeded — ink-based category is exactly what misfiled
                # certificates. Geometry below decides.
                if (cat == FileCategory.DOCUMENT.value and ext in _REAL_DOCUMENT_EXTS
                        and not _is_software_text_file(filename)):
                    tags.add("DOCUMENTS")
                    if _RECEIPT_RE.search(f"{parent_rel} {filename}"):
                        tags.add("RECEIPTS")
                if r["gps_lat"] is not None and r["gps_lon"] is not None:
                    tags.add("MAP")
                if self._is_import_path(f"{root_path}\\{parent_rel}", filename, ext):
                    tags.add("IMPORTS")
                if ext in _PASSPORT_IMAGE_EXTS and _PASSPORT_ID_RE.search(f"{parent_rel} {filename}"):
                    tags.add("PASSPORT_ID")
                if cat in (FileCategory.PHOTO.value, FileCategory.SCREENSHOT.value,
                           FileCategory.HANDWRITING.value):
                    try:
                        visual = self.analyze_utility_visual_signals(
                            full_path, filename=filename, parent_rel_dir=parent_rel,
                            extension=ext, has_camera_exif=has_cam, has_faces=False,
                            is_screenshot=("SCREENSHOTS" in tags))
                    except Exception:
                        _log.exception("geometry classify failed file_id=%s", fid)
                        visual = set()
                    tags.update(visual)
                    if "SCREENSHOTS" in visual:
                        tags.discard("DOCUMENTS")
                    elif "DOCUMENTS" in visual:
                        tags.discard("HANDWRITING")
                        tags.discard("SCREENSHOTS")
                    if has_cam:
                        tags.discard("SCREENSHOTS")
                state[fid] = {"tags": tags, "scene": [], "row": dict(r), "manual": False}
                updates.append((json.dumps(sorted(tags)), None, fid))
                if len(updates) >= 100:
                    self._flush_tags(updates); updates.clear()
                    _log.info("classifier heartbeat geometry %s/%s elapsed=%.1fs",
                              idx, total, _time.perf_counter() - started)
                    if progress_callback:
                        progress_callback(idx, total)
        if updates:
            self._flush_tags(updates); updates.clear()
        for st in state.values():
            for t in st["tags"]:
                if t in counts:
                    counts[t] += 1
        if progress_callback:
            progress_callback(total, total)
        _log.info("classifier v%s GEOMETRY run=%s files=%s counts=%s elapsed=%.2fs cancelled=%s",
                  CLASSIFIER_VERSION, run_id, total, counts,
                  _time.perf_counter() - started, cancelled)
        if cancelled or not enable_enrichment:
            return counts

        # ---- Phase 2 enrichment: QR / People / scene / semantic ----
        enrich_rows = [st["row"] for st in state.values() if not st["manual"]
                       and str(st["row"]["category"]) in (
                           FileCategory.PHOTO.value, FileCategory.SCREENSHOT.value,
                           FileCategory.HANDWRITING.value, FileCategory.VIDEO.value)]
        enrich_rows = enrich_rows[:max_visual_scan]
        done = 0
        for r in enrich_rows:
            if cancel_event is not None and cancel_event.is_set():
                break
            done += 1
            fid = int(r["file_id"]); st = state[fid]; tags = st["tags"]
            cat = str(r["category"]); rel_path = str(r["rel_path"])
            parent_rel = str(r["parent_rel_dir"]); filename = str(r["filename"])
            ext = str(r["extension"]).lower(); is_vid = cat == FileCategory.VIDEO.value
            full_path = os.path.join(root_path, rel_path.replace("\\", "/"))
            changed = False
            if done % 50 == 0:
                _log.info("classifier heartbeat enrichment %s/%s elapsed=%.1fs",
                          done, len(enrich_rows), _time.perf_counter() - started)
            try:
                if self._with_timeout(lambda: self.detect_qr_code(full_path, is_video=is_vid), 15) and "QR_CODES" not in tags:
                    tags.add("QR_CODES"); changed = True
            except Exception:
                _log.exception("qr enrich failed file_id=%s", fid)
            try:
                dets = self._with_timeout(
                    lambda: self._people.detect_and_embed_file(full_path, is_video=is_vid), 30)
                if dets:
                    self._people.record_file_detections(
                        run_id=run_id, file_id=fid, rel_path=rel_path,
                        resolved_datetime=str(r["resolved_datetime"]) if r["resolved_datetime"] else None,
                        detections=dets)
                    if "PEOPLE" not in tags:
                        tags.add("PEOPLE"); changed = True
                    # Face + document + card ratio => Passport/ID.
                    if ("DOCUMENTS" in tags and "PASSPORT_ID" not in tags
                            and ext in _PASSPORT_IMAGE_EXTS):
                        try:
                            from PIL import Image as _Im
                            with _Im.open(full_path) as _im:
                                _w, _h = _im.size
                            if 1.25 <= _w / max(1, _h) <= 1.85:
                                tags.add("PASSPORT_ID"); changed = True
                        except Exception:
                            pass
            except Exception:
                _log.exception("people enrich failed file_id=%s", fid)
            try:
                scene = detect_cultural_scene_tags(
                    full_path, filename=filename, parent_rel_dir=parent_rel,
                    is_video=is_vid, inspect_pixels=True)
                if scene:
                    st["scene"] = scene; changed = True
            except Exception:
                _log.exception("scene enrich failed file_id=%s", fid)
            if changed:
                updates.append((json.dumps(sorted(tags)),
                                json.dumps(st["scene"]) if st["scene"] else None, fid))
            if len(updates) >= 50:
                self._flush_tags(updates); updates.clear()
                if progress_callback:
                    progress_callback(total + done, total + len(enrich_rows))
        if updates:
            self._flush_tags(updates); updates.clear()
        # Semantic two-signal last; failure/hang risk isolated from counts
        # already persisted. Confirmed tags merged, never removing geometry.
        try:
            sem_rows = [st["row"] for st in state.values() if not st["manual"]]
            _sem = self._with_timeout(
                lambda: self._run_semantic_sweep(
                    run_id, root_path, sem_rows, max_visual_scan=max_visual_scan),
                max(180.0, len(sem_rows) * 2.0))
            confirmed, _used = _sem if _sem else ({}, 0)
            for fid, sem_tags in confirmed.items():
                st = state.get(fid)
                if st is None or st["manual"]:
                    continue
                before = set(st["tags"])
                st["tags"].update(sem_tags)
                if "DOCUMENTS" in sem_tags and "HANDWRITING" not in sem_tags:
                    st["tags"].discard("HANDWRITING")
                if st["tags"] != before:
                    updates.append((json.dumps(sorted(st["tags"])), None, fid))
            if updates:
                self._flush_tags(updates); updates.clear()
        except Exception:
            _log.exception("semantic sweep failed run=%s (geometry counts already saved)", run_id)
        counts = {k: 0 for k, _, _ in SMART_COLLECTION_KEYS}
        for st in state.values():
            for t in st["tags"]:
                if t in counts:
                    counts[t] += 1
        if progress_callback:
            progress_callback(total, total)
        _log.info("classifier v%s DONE run=%s files=%s counts=%s semantic_available=%s elapsed=%.2fs",
                  CLASSIFIER_VERSION, run_id, total, counts,
                  bool(getattr(self._semantic, "is_available", False)),
                  _time.perf_counter() - started)
        return counts

    @staticmethod
    def _with_timeout(fn, timeout_s: float):
        """Run fn in a daemon thread; None on timeout/error (watchdog).

        A hung model/OCR call can never stall indexing silently: the
        caller logs and moves on, geometry counts already persisted.
        """
        import threading as _th
        box: dict = {}
        def _run():
            try:
                box["v"] = fn()
            except Exception as exc:  # noqa: BLE001
                box["e"] = exc
        t = _th.Thread(target=_run, daemon=True)
        t.start(); t.join(timeout_s)
        if t.is_alive():
            _log.warning("classifier watchdog timeout after %.0fs; skipping stage", timeout_s)
            return None
        if "e" in box:
            raise box["e"]
        return box.get("v")

    def needs_reclassification(self, run_id: int) -> bool:
        """True when a run's tags predate the current classifier version."""
        try:
            with self._db.read_cursor() as cur:
                row = cur.execute(
                    "SELECT COUNT(*) FROM files WHERE run_id = ? AND is_keeper = 1 "
                    "AND COALESCE(classifier_version, 0) < ? "
                    "AND (smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%')",
                    (run_id, CLASSIFIER_VERSION)).fetchone()
            return bool(row and int(row[0]) > 0)
        except Exception:
            return False

    def _flush_tags(self, updates: list[tuple[str, str | None, int]]) -> None:
        with self._db.transaction() as conn:
            conn.executemany("UPDATE files SET smart_tags = ?, scene_tags = COALESCE(?, scene_tags), classifier_version = %d WHERE file_id = ?" % CLASSIFIER_VERSION, updates)

    def _infer_baseline_tags(self, rec: dict[str, object], root_path: str = "") -> set[str]:
        """Filename-only baseline tags with the same precision gates as the
        run classifier: no tag may fire on a code/config file, and no tag
        may fire on a substring ("notebook" in a .py path, "tax" in
        "syntax", "license" in LICENSE.md)."""
        tags: set[str] = set()
        if rec.get("smart_tags"):
            try:
                tags.update(json.loads(str(rec["smart_tags"])))
            except (ValueError, TypeError):
                pass
        cat = str(rec["category"])
        parent_rel = str(rec.get("parent_rel_dir") or "")
        filename = str(rec.get("filename") or "")
        ext = str(rec.get("extension") or "").lower()
        combined = f"{parent_rel} {filename}"

        if cat == FileCategory.SCREENSHOT.value or int(rec.get("is_screenshot") or 0):
            tags.add("SCREENSHOTS")
        if cat == FileCategory.HANDWRITING.value:
            tags.add("HANDWRITING")
        if (
            cat == FileCategory.DOCUMENT.value
            and ext in _REAL_DOCUMENT_EXTS
            and not _is_software_text_file(filename)
        ):
            tags.add("DOCUMENTS")
        if ext in _RECEIPT_EXTS and _RECEIPT_RE.search(combined):
            tags.add("RECEIPTS")
        if ext in _PASSPORT_IMAGE_EXTS and _PASSPORT_ID_RE.search(combined):
            tags.add("PASSPORT_ID")
        if ext in _HANDWRITING_EXTS and _HANDWRITING_RE.search(combined):
            tags.add("HANDWRITING")
        if ext in _ILLUSTRATION_EXTS or (
            ext in _PASSPORT_IMAGE_EXTS and _ILLUSTRATION_RE.search(combined)
        ):
            tags.add("ILLUSTRATIONS")
        if self._is_import_path(f"{root_path}\\{parent_rel}" if root_path else parent_rel, filename, ext):
            tags.add("IMPORTS")
        if rec.get("gps_lat") is not None and rec.get("gps_lon") is not None:
            tags.add("MAP")
        return tags

    # Gallery & Collections shows ONLY photos/videos sorted into
    # categories (v0.3.2 user rule). Non-media files (pdf/docx/xlsx/...)
    # never appear as Gallery tiles or counts; File Manager shows all.
    _MEDIA_EXT_SQL = (
        "LOWER(extension) IN ('.jpg','.jpeg','.png','.webp','.bmp','.gif','.tif','.tiff',"
        "'.heic','.heif','.avif','.jp2','.jxl','.mp4','.mov','.m4v','.mkv','.avi','.wmv',"
        "'.mts','.m2ts','.3gp','.3g2','.webm','.flv','.mpg','.mpeg','.vob','.ts')"
    )
    # Fast SQLite native predicate expressions for zero-Python-loop aggregation on 500K+ rows.
    # Rows marked with `"MANUAL_TAG"` strictly obey the user's manual override (ignoring filename fallbacks!).
    _COLLECTION_SQL: dict[str, str] = {
        "PEOPLE": "(smart_tags LIKE '%\"PEOPLE\"%')",
        "RECEIPTS": (
            "(smart_tags LIKE '%\"RECEIPTS\"%' "
            "OR ((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') AND "
            "LOWER(extension) IN ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', "
            "'.heic', '.heif', '.avif', '.gif', '.pdf') AND ("
            "LOWER(filename) LIKE '%receipt%' OR LOWER(filename) LIKE '%invoice%' "
            "OR LOWER(filename) LIKE '%expense%' OR LOWER(parent_rel_dir) LIKE '%receipt%' "
            "OR LOWER(parent_rel_dir) LIKE '%invoice%')))"
        ),
        "HANDWRITING": (
            # No '%notebook%' fallback: it matched every Jupyter/code folder
            # ("notebooks_v2_client.py"). Handwriting needs an image/PDF
            # with a real cue or ink score; code files never qualify.
            # v0.3.6: NO category fallback — ink-based category misfiled
            # certificates as Handwriting and was displayed as truth
            # while smart_tags was NULL. Geometry tags or filename cue only.
            "(smart_tags LIKE '%\"HANDWRITING\"%' "
            "OR ((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') AND "
            "LOWER(extension) IN ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', "
            "'.heic', '.heif', '.avif', '.gif', '.pdf') AND ("
            "LOWER(filename) LIKE '%handwrit%' OR LOWER(filename) LIKE '%whiteboard%' "
            "OR LOWER(filename) LIKE '%goodnotes%' "
            "OR LOWER(filename) LIKE '%notability%' OR LOWER(filename) LIKE '%homework%' "
            "OR LOWER(parent_rel_dir) LIKE '%handwrit%' OR LOWER(parent_rel_dir) LIKE '%whiteboard%' "
            "OR LOWER(parent_rel_dir) LIKE '%study notes%' "
            "OR LOWER(parent_rel_dir) LIKE '%class notes%')))"
        ),
        "ILLUSTRATIONS": (
            "(smart_tags LIKE '%\"ILLUSTRATIONS\"%' "
            "OR ((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') AND ("
            "LOWER(extension) IN ('.svg', '.psd', '.ai', '.eps') "
            "OR (LOWER(extension) IN ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff', "
            "'.heic', '.heif', '.avif') AND ("
            "LOWER(filename) LIKE '%illustrat%' OR LOWER(filename) LIKE '%artwork%' "
            "OR LOWER(filename) LIKE '%vector%' OR LOWER(filename) LIKE '%clipart%' "
            "OR LOWER(parent_rel_dir) LIKE '%illustrat%' OR LOWER(parent_rel_dir) LIKE '%artwork%' "
            "OR LOWER(parent_rel_dir) LIKE '%digital art%' OR LOWER(parent_rel_dir) LIKE '%vectors%')))))"
            " AND (smart_tags IS NULL OR smart_tags NOT LIKE '%\"PEOPLE\"%')"
        ),
        "QR_CODES": "(smart_tags LIKE '%\"QR_CODES\"%')",
        "DOCUMENTS": (
            # Document IMAGES only (certificate/page photos) via visual
            # smart_tag; media predicate applied by callers. PDF/DOCX by
            # format alone are NOT Gallery documents (v0.3.2).
            "(smart_tags LIKE '%\"DOCUMENTS\"%')"
        ),
        "IMPORTS": (
            # Media files only, in genuine camera/phone/download folders.
            # '%import%' matched "important" and '%download%' matched any
            # folder with "download" in its name; both are gone. The
            # Downloads folder itself is still covered by the DCIM /
            # camera-filename branches only when the file is real media.
            "(smart_tags LIKE '%\"IMPORTS\"%' "
            "OR ((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') AND "
            "LOWER(extension) IN ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif', '.tif', '.tiff', "
            "'.heic', '.heif', '.avif', '.jp2', '.jxl', '.psd', '.ico', "
            "'.mp4', '.mov', '.m4v', '.mkv', '.avi', '.wmv', '.mts', '.m2ts', "
            "'.3gp', '.3g2', '.webm', '.flv', '.mpg', '.mpeg', '.vob', '.ts') AND ("
            "LOWER(parent_rel_dir) LIKE '%dcim%' OR LOWER(parent_rel_dir) LIKE '%100apple%' "
            "OR LOWER(parent_rel_dir) LIKE '%whatsapp%' "
            "OR LOWER(parent_rel_dir) LIKE '%telegram%' OR LOWER(parent_rel_dir) LIKE '%\\downloads\\%' "
            "OR LOWER(parent_rel_dir) LIKE '%\\downloads' OR LOWER(parent_rel_dir) LIKE 'downloads\\%' "
            "OR LOWER(parent_rel_dir) = 'downloads' "
            "OR LOWER(filename) LIKE 'img\\_%' ESCAPE '\\' OR LOWER(filename) LIKE 'img-%' "
            "OR LOWER(filename) LIKE 'pxl\\_%' ESCAPE '\\' OR LOWER(filename) LIKE 'dsc%')))"
        ),
        "MAP": "((gps_lat IS NOT NULL AND gps_lon IS NOT NULL) OR smart_tags LIKE '%\"MAP\"%')",
        "SCREENSHOTS": ("((((category = 'SCREENSHOT' OR is_screenshot = 1) AND smart_tags IS NULL "
            "AND (camera_model IS NULL OR camera_model = '')) OR smart_tags LIKE '%\"SCREENSHOTS\"%') "
            "AND (camera_model IS NULL OR camera_model = ''))"),
        # G5: Passport/ID — tag match OR filename fallback (mirrors the
        # Receipts/Handwriting pattern). No ID content is ever stored.
        # Filename phrases only, on IMAGE files only: bare '%license%'
        # matched every software LICENSE.md/.txt (1,100 false passports),
        # and '%documents%id%' matched any file under Documents whose path
        # later contained "id" ("video", "hidden", ...). Both are gone.
        "PASSPORT_ID": (
            "(smart_tags LIKE '%\"PASSPORT_ID\"%' "
            "OR ((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') AND "
            "LOWER(extension) IN ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff', "
            "'.heic', '.heif', '.avif', '.gif', '.jp2', '.jxl') AND ("
            "LOWER(filename) LIKE '%passport%' OR LOWER(filename) LIKE '%aadhaar%' "
            "OR LOWER(filename) LIKE '%aadhar%' OR LOWER(filename) LIKE '%pan card%' "
            "OR LOWER(filename) LIKE '%pan_card%' OR LOWER(filename) LIKE '%pan-card%' "
            "OR LOWER(filename) LIKE '%voter%id%' OR LOWER(filename) LIKE '%driving%licen%' "
            "OR LOWER(filename) LIKE '%driver%licen%' OR LOWER(filename) LIKE '%national%id%' "
            "OR LOWER(filename) LIKE '%identity%card%' OR LOWER(filename) LIKE '%id card%' "
            "OR LOWER(filename) LIKE '%id_card%' OR LOWER(filename) LIKE '%id-card%' "
            "OR LOWER(filename) LIKE '%residence%permit%' OR LOWER(filename) LIKE '%patente%' "
            "OR LOWER(filename) LIKE '%carta%identit%')))"
        ),
        # G5: Duplicates — NOT a smart_tag. Used only by
        # get_collection_count / get_collection_items (which special-case
        # it, no is_keeper filter); get_smart_collections reads
        # duplicate_groups directly instead of this predicate.
        "DUPLICATES": "(dup_group_id IS NOT NULL)",
    }

    # Supported manual re-tagging options for Gallery & Folders UI
    MANUAL_RETAG_TARGETS: tuple[tuple[str, str], ...] = (
        ("PHOTO", "Photo"),
        ("SCREENSHOT", "Screenshot"),
        ("HANDWRITING", "Handwriting"),
        ("ILLUSTRATIONS", "Illustration"),
        ("DOCUMENTS", "Document"),
        ("RECEIPTS", "Receipt"),
        ("PASSPORT_ID", "Passport / ID"),
        ("OTHER", "Other / Data"),
    )

    def override_file_classification(self, file_id: int, target_key: str) -> dict[str, object]:
        """Persist a manual user category/utility override protected from future auto re-classification."""
        key_u = target_key.strip().upper()
        conflict_tags = {"SCREENSHOTS", "HANDWRITING", "ILLUSTRATIONS", "DOCUMENTS", "RECEIPTS"}

        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT file_id, category, is_screenshot, smart_tags FROM files WHERE file_id = ?",
                (file_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"file_id={file_id} not found.")

            tags: set[str] = set()
            if row["smart_tags"]:
                try:
                    tags.update(str(t) for t in json.loads(str(row["smart_tags"])))
                except (ValueError, TypeError):
                    pass

            # Clear conflicting utility tags while preserving factual tags (PEOPLE, MAP, QR_CODES, IMPORTS)
            tags.difference_update(conflict_tags)
            tags.add("MANUAL_TAG")

            new_cat = str(row["category"])
            new_is_ss = 0
            if key_u == "PHOTO":
                new_cat = FileCategory.PHOTO.value
            elif key_u in ("SCREENSHOT", "SCREENSHOTS"):
                new_cat = FileCategory.SCREENSHOT.value
                new_is_ss = 1
                tags.add("SCREENSHOTS")
            elif key_u == "HANDWRITING":
                new_cat = FileCategory.HANDWRITING.value
                tags.add("HANDWRITING")
            elif key_u in ("ILLUSTRATION", "ILLUSTRATIONS"):
                new_cat = FileCategory.PHOTO.value
                tags.add("ILLUSTRATIONS")
            elif key_u in ("DOCUMENT", "DOCUMENTS"):
                new_cat = FileCategory.DOCUMENT.value
                tags.add("DOCUMENTS")
            elif key_u in ("RECEIPT", "RECEIPTS"):
                new_cat = FileCategory.DOCUMENT.value
                tags.add("RECEIPTS")
                tags.add("DOCUMENTS")
            elif key_u in ("PASSPORT_ID", "PASSPORT", "ID"):
                # Like DOCUMENTS: category stays DOCUMENT, tag is added,
                # PEOPLE / MAP / QR_CODES are preserved (not cleared).
                new_cat = FileCategory.DOCUMENT.value
                tags.add("PASSPORT_ID")
            elif key_u == "OTHER":
                new_cat = FileCategory.OTHER.value
            else:
                raise ValueError(f"Unsupported manual target_key: {target_key}")

            tags_json = json.dumps(sorted(tags))
            conn.execute(
                """
                UPDATE files
                SET category = ?,
                    is_screenshot = ?,
                    screenshot_reason = CASE WHEN ? = 1 THEN 'MANUAL_TAG' ELSE NULL END,
                    smart_tags = ?
                WHERE file_id = ?
                """,
                (new_cat, new_is_ss, new_is_ss, tags_json, file_id),
            )
            return {
                "file_id": file_id,
                "category": new_cat,
                "is_screenshot": new_is_ss,
                "smart_tags": sorted(tags),
            }

    def _root_is_import(self, run_id: int) -> bool:
        """Scan root itself inside Downloads/DCIM/etc (root-blind SQL fix)."""
        try:
            run = self._runs.get_run(run_id)
            if run is None:
                return False
            segs = [x.strip().lower() for x in str(run.root_path).replace("/", "\\").split("\\") if x.strip()]
            return any(seg in _IMPORT_FOLDER_TOKENS for seg in segs)
        except Exception:
            return False

    def _collection_cond(self, run_id: int, key: str) -> str:
        cond = self._COLLECTION_SQL[key]
        if key == "IMPORTS" and self._root_is_import(run_id):
            # Whole scan root is in Downloads/DCIM: every keeper media
            # file is an import (media gate applied by callers).
            return "((smart_tags IS NULL OR smart_tags NOT LIKE '%\"MANUAL_TAG\"%') OR smart_tags LIKE '%\"IMPORTS\"%')"
        return cond

    def get_smart_collections(self, run_id: int) -> list[SmartCollectionSummary]:
        """Compute iPhone Photos-style Collections & Utilities summaries in a single SQL pass."""
        # G6: DUPLICATES is not a smart_tag and must count non-keepers
        # too, so it is excluded from the keeper-only SQL pass and read
        # from duplicate_groups below (same tables Dedupe Studio reads).
        select_parts: list[str] = []
        for key, _title, _sub in SMART_COLLECTION_KEYS:
            if key == "DUPLICATES":
                continue
            cond = f"({self._MEDIA_EXT_SQL} AND {self._collection_cond(run_id, key)})"
            select_parts.append(f"SUM(CASE WHEN {cond} THEN 1 ELSE 0 END) AS c_{key}")
            select_parts.append(f"COALESCE(SUM(CASE WHEN {cond} THEN size_bytes ELSE 0 END), 0) AS b_{key}")

        sql = (
            f"SELECT {', '.join(select_parts)} "
            "FROM files WHERE run_id = ? AND is_keeper = 1"
        )
        with self._db.read_cursor() as cur:
            row = cur.execute(sql, (run_id,)).fetchone()
            dup_row = cur.execute(
                """
                SELECT COUNT(*) AS groups,
                       COALESCE(SUM(file_count), 0) AS members,
                       COALESCE(SUM(reclaimable_bytes), 0) AS reclaimable
                FROM duplicate_groups WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()

        summaries: list[SmartCollectionSummary] = []
        for key, title, subtitle in SMART_COLLECTION_KEYS:
            if key == "DUPLICATES":
                groups = int(dup_row["groups"] or 0) if dup_row is not None else 0
                members = int(dup_row["members"] or 0) if dup_row is not None else 0
                reclaimable = int(dup_row["reclaimable"] or 0) if dup_row is not None else 0
                extra = max(0, members - groups)
                summaries.append(
                    SmartCollectionSummary(
                        key=key,
                        title=title,
                        subtitle=f"{extra} extra copies · reclaimable space",
                        item_count=groups,
                        total_bytes=reclaimable,
                        cover_rel_path=None,
                        status_note=(
                            "No duplicates found yet — run Scan & Find Duplicates"
                            if groups == 0
                            else ""
                        ),
                    )
                )
                continue
            cnt = int(row[f"c_{key}"] or 0) if row is not None else 0
            total_b = int(row[f"b_{key}"] or 0) if row is not None else 0
            note = ""
            if key == "PEOPLE":
                if not self.face_detector_available:
                    note = "Face model unavailable (hook ready)"
                elif cnt == 0:
                    note = "Run Smart Scan to index faces"
            elif key == "QR_CODES" and cnt == 0:
                note = "Run Smart Scan to detect QR codes" if self.qr_detector_available else "QR detector unavailable"
            elif key == "MAP" and cnt == 0:
                note = "GPS-tagged media appears here"
            elif key == "PASSPORT_ID" and cnt == 0:
                # Private by default: count only, never a cover thumbnail.
                note = "No ID documents found"

            summaries.append(
                SmartCollectionSummary(
                    key=key,
                    title=title,
                    subtitle=subtitle,
                    item_count=cnt,
                    total_bytes=total_b,
                    # PASSPORT_ID never gets a cover thumbnail (privacy).
                    cover_rel_path=None,
                    status_note=note,
                )
            )
        return summaries

    def get_collection_count(self, run_id: int, collection_key: str) -> int:
        """Return the exact total item count for a Collection/Utility (or 'ALL') with zero caps."""
        with self._db.read_cursor() as cur:
            if collection_key == "DUPLICATES":
                # G6: duplicates must count non-keepers too — keeper +
                # extra copies, no is_keeper filter.
                row = cur.execute(
                    f"SELECT COUNT(*) AS cnt FROM files WHERE run_id = ? AND dup_group_id IS NOT NULL AND {self._MEDIA_EXT_SQL}",
                    (run_id,),
                ).fetchone()
                return int(row["cnt"] or 0) if row else 0
            if collection_key == "ALL":
                row = cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1
                      AND category IN (?, ?, ?, ?)
                      AND LOWER(extension) NOT IN ('.json', '.xml', '.yaml', '.yml', '.log', '.ini', '.cfg', '.toml', '.plist')
                    """,
                    (
                        run_id,
                        FileCategory.PHOTO.value,
                        FileCategory.SCREENSHOT.value,
                        FileCategory.HANDWRITING.value,
                        FileCategory.VIDEO.value,
                    ),
                ).fetchone()
                return int(row["cnt"] or 0) if row else 0
            cond = self._collection_cond(run_id, collection_key) if collection_key in self._COLLECTION_SQL else None
            if not cond:
                return 0
            cond = f"({self._MEDIA_EXT_SQL} AND {cond})"
            row = cur.execute(
                f"SELECT COUNT(*) AS cnt FROM files WHERE run_id = ? AND is_keeper = 1 AND {cond}",
                (run_id,),
            ).fetchone()
            return int(row["cnt"] or 0) if row else 0

    def get_collection_items(
        self,
        run_id: int,
        collection_key: str,
        limit: int | None = 120,
        *,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        """Return paginated or full files belonging to a Collection/Utility (or 'ALL') with SQL LIMIT/OFFSET."""
        limit_sql = "LIMIT ? OFFSET ?" if limit is not None else ""
        with self._db.read_cursor() as cur:
            if collection_key == "DUPLICATES":
                # G6: keeper + extra copies, group by group, keeper first.
                dup_params: list[object] = [run_id]
                if limit is not None:
                    dup_params.extend([int(limit), max(0, int(offset))])
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes,
                           width, height, resolved_datetime, gps_lat, gps_lon, is_screenshot, smart_tags
                    FROM files
                    WHERE run_id = ? AND dup_group_id IS NOT NULL AND {self._MEDIA_EXT_SQL}
                    ORDER BY dup_group_id, keeper_score DESC
                    {limit_sql}
                    """,
                    tuple(dup_params),
                ).fetchall()
                return [dict(r) for r in rows]
            if collection_key == "ALL":
                params: list[object] = [
                    run_id,
                    FileCategory.PHOTO.value,
                    FileCategory.SCREENSHOT.value,
                    FileCategory.HANDWRITING.value,
                    FileCategory.VIDEO.value,
                ]
                if limit is not None:
                    params.extend([int(limit), max(0, int(offset))])
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes,
                           width, height, resolved_datetime, gps_lat, gps_lon, smart_tags
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1
                      AND category IN (?, ?, ?, ?)
                      AND LOWER(extension) NOT IN ('.json', '.xml', '.yaml', '.yml', '.log', '.ini', '.cfg', '.toml', '.plist')
                    ORDER BY file_id DESC
                    {limit_sql}
                    """,
                    tuple(params),
                ).fetchall()
                return [dict(r) for r in rows]

            cond = self._collection_cond(run_id, collection_key) if collection_key in self._COLLECTION_SQL else None
            if not cond:
                return []
            cond = f"({self._MEDIA_EXT_SQL} AND {cond})"
            c_params: list[object] = [run_id]
            if limit is not None:
                c_params.extend([int(limit), max(0, int(offset))])
            rows = cur.execute(
                f"""
                SELECT file_id, rel_path, parent_rel_dir, filename, extension, category, size_bytes,
                       width, height, resolved_datetime, gps_lat, gps_lon, is_screenshot, smart_tags
                FROM files
                WHERE run_id = ? AND is_keeper = 1 AND {cond}
                ORDER BY file_id DESC
                {limit_sql}
                """,
                tuple(c_params),
            ).fetchall()

        matched: list[dict[str, object]] = []
        gaz = self._get_gazetteer() if collection_key == "MAP" else None
        for r in rows:
            rec = dict(r)
            if collection_key == "MAP" and gaz is not None and rec.get("gps_lat") is not None and rec.get("gps_lon") is not None:
                rec["place_label"] = gaz.reverse_geocode(
                    float(rec["gps_lat"]),  # type: ignore[arg-type]
                    float(rec["gps_lon"]),  # type: ignore[arg-type]
                ) or f"{float(rec['gps_lat']):.2f}, {float(rec['gps_lon']):.2f}"
            matched.append(rec)
        return matched

    def get_folder_item_count(
        self,
        run_id: int,
        folder_rel_dir: str,
        *,
        category_filter: str | None = None,
    ) -> int:
        """Return exact total item count inside an indexed folder."""
        with self._db.read_cursor() as cur:
            if category_filter:
                row = cur.execute(
                    "SELECT COUNT(*) AS cnt FROM files WHERE run_id = ? AND is_keeper = 1 AND parent_rel_dir = ? AND category = ?",
                    (run_id, folder_rel_dir, category_filter),
                ).fetchone()
            else:
                row = cur.execute(
                    "SELECT COUNT(*) AS cnt FROM files WHERE run_id = ? AND is_keeper = 1 AND parent_rel_dir = ?",
                    (run_id, folder_rel_dir),
                ).fetchone()
        return int(row["cnt"] or 0) if row else 0

    def get_folder_groups(
        self,
        run_id: int,
        *,
        category_filter: str | None = None,
        limit: int | None = 500,
    ) -> list[FolderGroupSummary]:
        """Return Samsung Gallery-style actual folder cards via a single SQL GROUP BY query."""
        lim_sql = "LIMIT ?" if limit is not None else ""
        with self._db.read_cursor() as cur:
            if category_filter:
                params: list[object] = [run_id, category_filter]
                if limit is not None:
                    params.append(int(limit))
                rows = cur.execute(
                    f"""
                    SELECT
                        parent_rel_dir,
                        COUNT(*) AS item_count,
                        COALESCE(SUM(size_bytes), 0) AS total_bytes,
                        MIN(category) AS dominant_category,
                        MAX(CASE WHEN category IN ('PHOTO', 'SCREENSHOT', 'HANDWRITING') THEN rel_path END) AS cover_rel_path
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1 AND category = ?
                    GROUP BY parent_rel_dir
                    ORDER BY item_count DESC
                    {lim_sql}
                    """,
                    tuple(params),
                ).fetchall()
            else:
                params = [run_id]
                if limit is not None:
                    params.append(int(limit))
                rows = cur.execute(
                    f"""
                    SELECT
                        parent_rel_dir,
                        COUNT(*) AS item_count,
                        COALESCE(SUM(size_bytes), 0) AS total_bytes,
                        MAX(category) AS dominant_category,
                        MAX(CASE WHEN category IN ('PHOTO', 'SCREENSHOT', 'HANDWRITING') THEN rel_path END) AS cover_rel_path
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1
                    GROUP BY parent_rel_dir
                    ORDER BY item_count DESC
                    {lim_sql}
                    """,
                    tuple(params),
                ).fetchall()

        out: list[FolderGroupSummary] = []
        for r in rows:
            folder = str(r["parent_rel_dir"] or "")
            disp = os.path.basename(folder.rstrip("\\/")) if folder else "Drive Root"
            out.append(
                FolderGroupSummary(
                    folder_rel_dir=folder,
                    display_name=disp,
                    item_count=int(r["item_count"] or 0),
                    total_bytes=int(r["total_bytes"] or 0),
                    dominant_category=str(r["dominant_category"] or FileCategory.OTHER.value),
                    cover_rel_path=str(r["cover_rel_path"]) if r["cover_rel_path"] else None,
                )
            )
        return out

    def get_folder_items(
        self,
        run_id: int,
        folder_rel_dir: str,
        *,
        category_filter: str | None = None,
        limit: int | None = 240,
        offset: int = 0,
    ) -> list[dict[str, object]]:
        lim_sql = "LIMIT ? OFFSET ?" if limit is not None else ""
        with self._db.read_cursor() as cur:
            if category_filter:
                params: list[object] = [run_id, folder_rel_dir, category_filter]
                if limit is not None:
                    params.extend([int(limit), max(0, int(offset))])
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, filename, extension, category, size_bytes, width, height, resolved_datetime
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1 AND parent_rel_dir = ? AND category = ?
                    ORDER BY filename ASC
                    {lim_sql}
                    """,
                    tuple(params),
                ).fetchall()
            else:
                params = [run_id, folder_rel_dir]
                if limit is not None:
                    params.extend([int(limit), max(0, int(offset))])
                rows = cur.execute(
                    f"""
                    SELECT file_id, rel_path, filename, extension, category, size_bytes, width, height, resolved_datetime
                    FROM files
                    WHERE run_id = ? AND is_keeper = 1 AND parent_rel_dir = ?
                    ORDER BY filename ASC
                    {lim_sql}
                    """,
                    tuple(params),
                ).fetchall()
        return [dict(r) for r in rows]
