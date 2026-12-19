"""Signal 2 verification: Windows WinRT OCR (Windows.Media.Ocr), on-device.

Master Plan Phase 1: SigLIP 2 anchor scores are Signal 1; WinRT OCR is
Signal 2 for Receipts / Passports / Handwriting. OCR runs ONLY on
candidates Signal 1 (or a tall-receipt aspect ratio) flags — never on
every file.

Platform guard: WinRT exists only on Windows with the ``winrt-*``
packages installed (see requirements.txt, win32 markers). Everywhere
else — Linux sandbox, macOS, missing packages, no OCR language pack —
``recognize`` returns None, which the two-signal logic treats as
"Signal 2 absent": candidates stay *ambiguous*, never falsely
confirmed. Cross-platform fallback (Tesseract) is a later phase.

Privacy: OCR text is used transiently for pattern checks and is NEVER
stored, logged, or returned to the database. Callers receive the text
in memory, derive a verdict, and drop it. Passport numbers / MRZ
strings in particular must never be persisted (Master Plan Privacy
Lock) — the verdict table stores only utility_type + method + scores.

WinRT note: ``OcrWord`` exposes text + bounding rect, no per-word
confidence. Handwriting Signal 2 therefore uses token sparsity (few,
short fragmented tokens) rather than the plan's "low printed-word
confidence" wording — same intent, measurable with the real API.
"""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from mitodam.platform.win32_paths import to_long_path


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Transient OCR output. Never persist ``text`` (see module docstring)."""

    text: str
    word_count: int
    mean_word_length: float


class OcrEngineProtocol(Protocol):
    """Injectable OCR interface (real WinRT engine, or a test double)."""

    def recognize(self, path: str | Path) -> OcrResult | None:
        ...


def _result_from_text(text: str) -> OcrResult:
    words = text.split()
    mean_len = (sum(len(w) for w in words) / len(words)) if words else 0.0
    return OcrResult(text=text, word_count=len(words), mean_word_length=mean_len)


class WinRtOcrEngine:
    """Windows.Media.Ocr wrapper. Construction never imports winrt."""

    def __init__(self, timeout_s: float = 10.0) -> None:
        self._available: bool | None = None
        self._engine = None  # cached: creating OcrEngine per image was a stall risk
        self._timeout_s = timeout_s

    @property
    def is_available(self) -> bool:
        if self._available is None:
            self._available = self._probe()
        return self._available

    @staticmethod
    def _probe() -> bool:
        if sys.platform != "win32":
            return False
        try:
            from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-untyped]

            return OcrEngine.try_create_from_user_profile_languages() is not None
        except Exception:
            return False

    def recognize(self, path: str | Path) -> OcrResult | None:
        """OCR one image file. None = Signal 2 absent (never an error)."""
        if not self.is_available:
            return None
        try:
            # Hard per-item timeout: a stuck WinRT await must never stall
            # indexing indefinitely (v0.3.6 watchdog).
            return asyncio.run(asyncio.wait_for(
                self._recognize_async(Path(to_long_path(path))), self._timeout_s))
        except Exception:
            return None

    async def _recognize_async(self, path: Path) -> OcrResult | None:
        from winrt.windows.graphics.imaging import BitmapDecoder  # type: ignore[import-untyped]
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-untyped]
        from winrt.windows.storage import FileAccessMode, StorageFile  # type: ignore[import-untyped]

        if self._engine is None:
            self._engine = OcrEngine.try_create_from_user_profile_languages()
        engine = self._engine
        if engine is None:
            return None
        storage_file = await StorageFile.get_file_from_path_async(str(path))
        stream = await storage_file.open_async(FileAccessMode.READ)
        try:
            decoder = await BitmapDecoder.create_async(stream)
            bitmap = await decoder.get_software_bitmap_async()
            result = await engine.recognize_async(bitmap)
        finally:
            stream.close()
        if result is None:
            return None
        return _result_from_text(result.text or "")


# ---------------------------------------------------------------------------
# Signal 2 pattern checks (deterministic logic; OCR text never stored)
# ---------------------------------------------------------------------------

_RECEIPT_KEYWORD_RE = re.compile(
    r"(?i)\b(total|subtotal|iva|tax|receipt|invoice|amount\s+due|balance\s+due)\b"
)
_CURRENCY_RE = re.compile(r"[€$₹£]")
_MONEY_AMOUNT_RE = re.compile(r"\d+[.,]\d{2}\b")
_PASSPORT_KEYWORD_RE = re.compile(
    r"(?i)\b(passport|identity\s+card|date\s+of\s+birth|surname|nationality)\b"
)
_MRZ_RE = re.compile(r"(P<[A-Z<]|<<)")


def ocr_confirms_receipt(ocr: OcrResult | None) -> bool:
    """Receipt Signal 2: currency/total evidence AND a money amount.

    Rejects menus and plain letters, which lack total/tax line
    structures (Master Plan two-signal table).
    """
    if ocr is None or not ocr.text:
        return False
    has_total_evidence = bool(_RECEIPT_KEYWORD_RE.search(ocr.text) or _CURRENCY_RE.search(ocr.text))
    has_amount = bool(_MONEY_AMOUNT_RE.search(ocr.text))
    return has_total_evidence and has_amount


def ocr_confirms_passport_id(ocr: OcrResult | None) -> bool:
    """Passport/ID Signal 2: MRZ chevrons or ID header keywords.

    Only the boolean leaves this function — the matched text (which may
    contain a passport number or MRZ) is never stored or logged.
    """
    if ocr is None or not ocr.text:
        return False
    return bool(_MRZ_RE.search(ocr.text) or _PASSPORT_KEYWORD_RE.search(ocr.text))


def ocr_supports_handwriting(ocr: OcrResult | None) -> bool:
    """Handwriting Signal 2: sparse, fragmented printed tokens.

    WinRT OCR is a printed-text engine: on handwriting it returns few,
    short, fragmented tokens, while a clean printed page returns many
    full words. Starting-point thresholds (calibrate on real photos):
    at most 25 words and mean word length at most 6 characters. A page
    OCR reads fluently (>25 words) is printed matter, not handwriting.
    """
    if ocr is None:
        return False
    return ocr.word_count <= 25 and ocr.mean_word_length <= 6.0


def ocr_is_dense_printed(ocr: OcrResult | None) -> bool:
    """Dense, fluent printed text: a printed document/certificate page.

    Certificates and printed pages OCR into many full words; handwriting
    fragments. This is the Signal-2 evidence that an image is a printed
    DOCUMENT and must never be filed as Handwriting (v0.3.2 user rule:
    an image of a certificate IS a document).
    """
    if ocr is None:
        return False
    return ocr.word_count > 25 or (ocr.word_count >= 12 and ocr.mean_word_length >= 4.0)
