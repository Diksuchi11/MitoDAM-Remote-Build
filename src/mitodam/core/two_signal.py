"""Two-signal Utilities verification (Master Plan Phase 1/2 design).

Models perceive, deterministic logic decides. SigLIP 2 anchor scores are
Signal 1; WinRT OCR (or EXIF absence, for illustrations) is Signal 2.
A Utility is auto-filed from the semantic path ONLY when both signals
agree. Signal 1 alone records an *ambiguous* verdict — the borderline
queue the Phase 3 VLM later reviews — and never adds a Gallery tag.
Signal 2 absent (non-Windows, no OCR pack) likewise leaves candidates
ambiguous, never falsely confirmed.

This governs the *semantic* path. The pre-existing filename-cue rules
(classifier fix, 2026-12-12: whole-phrase cue + image-extension gate)
remain as an additional guard and their own filing path — a file
literally named ``passport.jpg`` was already filed before SigLIP 2
existed, and a LICENSE.md still never reaches this code because the
image-extension gate runs first.

Thresholds are the plan's starting points (Vision Pipeline §3B),
sigmoid probabilities, to be calibrated on the user's real photos:
receipt >= 0.25, passport >= 0.24, handwriting >= 0.25,
illustration > photo_camera, screenshot >= 0.25. One documented guard
beyond the plan text: illustration also needs a cosine margin over
photo_camera, because on near-tie synthetic images the bare ``>``
comparison fires on noise (measured 2026-12-14: sunset gradient
illustration cos 0.066 vs photo cos 0.064, both p ~ 0.0001).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from mitodam.core.winrt_ocr import (
    OcrResult,
    ocr_confirms_passport_id,
    ocr_confirms_receipt,
    ocr_is_dense_printed,
    ocr_supports_handwriting,
)
if TYPE_CHECKING:  # annotation only; eager import pulled numpy/cv2
    # into every startup via gallery_classifier -> two_signal.
    from mitodam.workers.siglip_embedder import AnchorScores

RECEIPT_THRESHOLD = 0.25
PASSPORT_THRESHOLD = 0.24
HANDWRITING_THRESHOLD = 0.25
SCREENSHOT_THRESHOLD = 0.25
DOCUMENT_THRESHOLD = 0.25
# Handwriting must beat the printed-document anchor by this cosine margin;
# a certificate page scores on both anchors, and the document reading wins
# ties/near-ties (v0.3.2: Handwriting contained his printed certificates).
HANDWRITING_DOCUMENT_COSINE_MARGIN = 0.02
# Tall narrow paper (thermal receipt shape) triggers OCR even when
# Signal 1 is below threshold (Vision Pipeline §3B).
RECEIPT_ASPECT_TRIGGER = 2.1
# Illustration guard: cosine margin over photo_camera (see docstring).
ILLUSTRATION_COSINE_MARGIN = 0.02


class VerdictStatus(Enum):
    CONFIRMED = "confirmed"    # both signals agree -> auto-file
    AMBIGUOUS = "ambiguous"    # Signal 1 fired, Signal 2 absent/inconclusive
    REJECTED = "rejected"      # Signal 1 fired, Signal 2 contradicts


@dataclass(frozen=True, slots=True)
class UtilityVerdict:
    utility_type: str          # receipt | passport_id | handwriting | illustration | screenshot
    status: VerdictStatus
    signal1_score: float       # SigLIP sigmoid probability
    verification_method: str   # e.g. siglip2+winrt_ocr, siglip2_only, siglip2+exif_absence
    confidence: float          # Signal 1 probability (calibration pending)


def _verdict(
    utility_type: str,
    status: VerdictStatus,
    score: float,
    method: str,
) -> UtilityVerdict:
    return UtilityVerdict(
        utility_type=utility_type,
        status=status,
        signal1_score=score,
        verification_method=method,
        confidence=score,
    )


def evaluate_two_signal(
    scores: AnchorScores,
    *,
    ocr: OcrResult | None,
    ocr_attempted: bool,
    has_camera_exif: bool,
    aspect_ratio: float | None = None,
    face_count: int | None = None,
) -> list[UtilityVerdict]:
    """Apply the two-signal rules to one image's anchor scores.

    ``ocr`` is the transient OCR result (never stored); ``ocr_attempted``
    distinguishes "OCR ran and found nothing" (Signal 2 contradicts ->
    rejected for receipt/passport) from "OCR unavailable" (ambiguous).
    ``face_count`` is the Phase 2 InsightFace single-face gate for
    passports (Vision Pipeline §3B: SigLIP >= 0.24 AND face count == 1):
    exactly one face is required to confirm; zero/multiple faces
    reject; ``None`` (face engine unavailable) stays ambiguous and
    never falsely confirms. Only utilities whose Signal 1 fired
    produce a verdict.
    """
    verdicts: list[UtilityVerdict] = []

    # --- Receipts -----------------------------------------------------
    receipt_score = scores.prob("receipt_invoice")
    tall_receipt_shape = aspect_ratio is not None and aspect_ratio > RECEIPT_ASPECT_TRIGGER
    if receipt_score >= RECEIPT_THRESHOLD or tall_receipt_shape:
        if ocr_confirms_receipt(ocr):
            verdicts.append(_verdict("receipt", VerdictStatus.CONFIRMED, receipt_score, "siglip2+winrt_ocr"))
        elif ocr_attempted:
            # OCR ran: no currency/total structure -> menu/letter, not a receipt.
            verdicts.append(_verdict("receipt", VerdictStatus.REJECTED, receipt_score, "siglip2+winrt_ocr"))
        else:
            verdicts.append(_verdict("receipt", VerdictStatus.AMBIGUOUS, receipt_score, "siglip2_only"))

    # --- Passports / IDs ----------------------------------------------
    # Phase 2 face gate: a passport/ID page carries exactly one face.
    # face_count == 1 is required to confirm; 0 or >1 rejects (group
    # photo / no portrait); None (face engine unavailable) stays
    # ambiguous even when OCR confirms — never falsely confirm.
    passport_score = scores.prob("passport_id")
    if passport_score >= PASSPORT_THRESHOLD:
        if face_count is not None and face_count != 1:
            verdicts.append(
                _verdict("passport_id", VerdictStatus.REJECTED, passport_score, "siglip2+face_gate")
            )
        elif face_count is None:
            verdicts.append(
                _verdict("passport_id", VerdictStatus.AMBIGUOUS, passport_score, "siglip2+face_gate_unavailable")
            )
        elif ocr_confirms_passport_id(ocr):
            verdicts.append(_verdict("passport_id", VerdictStatus.CONFIRMED, passport_score, "siglip2+face_gate+winrt_ocr"))
        elif ocr_attempted:
            verdicts.append(_verdict("passport_id", VerdictStatus.REJECTED, passport_score, "siglip2+face_gate+winrt_ocr"))
        else:
            verdicts.append(_verdict("passport_id", VerdictStatus.AMBIGUOUS, passport_score, "siglip2+face_gate"))

    # --- Printed documents / certificates (visual, not file format) -----
    # An image of a certificate IS a document. Document verdict fires when
    # the printed_document anchor wins, or OCR reads dense printed text.
    document_score = scores.prob("printed_document")
    handwriting_score = scores.prob("handwriting")
    dense_printed = ocr_is_dense_printed(ocr)
    document_anchor_wins = scores.cos("printed_document") >= scores.cos("handwriting")
    if document_score >= DOCUMENT_THRESHOLD or (dense_printed and document_score >= 0.10):
        if dense_printed or document_anchor_wins:
            verdicts.append(_verdict("document", VerdictStatus.CONFIRMED, document_score, "siglip2+winrt_ocr" if dense_printed else "siglip2_document_anchor"))
        elif ocr_attempted:
            verdicts.append(_verdict("document", VerdictStatus.REJECTED, document_score, "siglip2+winrt_ocr"))
        else:
            verdicts.append(_verdict("document", VerdictStatus.AMBIGUOUS, document_score, "siglip2_only"))

    # --- Handwriting ----------------------------------------------------
    # Requires the handwriting anchor to BEAT printed_document by a margin
    # AND OCR consistent with handwriting. Dense printed OCR or a winning
    # document anchor rejects handwriting outright (certificates!).
    if handwriting_score >= HANDWRITING_THRESHOLD:
        beats_document = scores.cos("handwriting") > scores.cos("printed_document") + HANDWRITING_DOCUMENT_COSINE_MARGIN
        if dense_printed or not beats_document:
            verdicts.append(_verdict("handwriting", VerdictStatus.REJECTED, handwriting_score, "siglip2_document_precedence"))
        elif ocr is not None and ocr_supports_handwriting(ocr):
            verdicts.append(_verdict("handwriting", VerdictStatus.CONFIRMED, handwriting_score, "siglip2+winrt_ocr"))
        elif ocr_attempted:
            verdicts.append(_verdict("handwriting", VerdictStatus.REJECTED, handwriting_score, "siglip2+winrt_ocr"))
        else:
            verdicts.append(_verdict("handwriting", VerdictStatus.AMBIGUOUS, handwriting_score, "siglip2_only"))

    # --- Illustrations --------------------------------------------------
    illustration_score = scores.prob("illustration")
    if (
        illustration_score > scores.prob("photo_camera")
        and scores.cos("illustration") > scores.cos("photo_camera") + ILLUSTRATION_COSINE_MARGIN
    ):
        if not has_camera_exif:
            verdicts.append(
                _verdict("illustration", VerdictStatus.CONFIRMED, illustration_score, "siglip2+exif_absence")
            )
        else:
            # Camera EXIF present: a photo of a poster/painting, not artwork.
            verdicts.append(
                _verdict("illustration", VerdictStatus.REJECTED, illustration_score, "siglip2+exif_absence")
            )

    # --- Screenshots ------------------------------------------------------
    screenshot_score = scores.prob("screenshot")
    if screenshot_score >= SCREENSHOT_THRESHOLD:
        if not has_camera_exif:
            verdicts.append(
                _verdict("screenshot", VerdictStatus.CONFIRMED, screenshot_score, "siglip2+exif_absence")
            )
        else:
            verdicts.append(
                _verdict("screenshot", VerdictStatus.REJECTED, screenshot_score, "siglip2+exif_absence")
            )

    return verdicts


def needs_ocr(scores: AnchorScores, *, aspect_ratio: float | None = None) -> bool:
    """True when Signal 1 flags a document candidate worth OCR (Signal 2).

    OCR is the expensive/conditional step: it runs only on receipt /
    passport / handwriting candidates, never on every photo.
    """
    if scores.prob("receipt_invoice") >= RECEIPT_THRESHOLD:
        return True
    if aspect_ratio is not None and aspect_ratio > RECEIPT_ASPECT_TRIGGER:
        return True
    if scores.prob("passport_id") >= PASSPORT_THRESHOLD:
        return True
    if scores.prob("handwriting") >= HANDWRITING_THRESHOLD:
        return True
    if scores.prob("printed_document") >= DOCUMENT_THRESHOLD:
        return True
    return False


# Semantic utility_type -> existing Gallery smart_tag (front end unchanged).
UTILITY_TAG_MAP: dict[str, str] = {
    "receipt": "RECEIPTS",
    "passport_id": "PASSPORT_ID",
    "handwriting": "HANDWRITING",
    "illustration": "ILLUSTRATIONS",
    "screenshot": "SCREENSHOTS",
    "document": "DOCUMENTS",
}
