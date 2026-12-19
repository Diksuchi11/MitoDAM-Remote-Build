"""v0.3.6: geometry-first classification on realistic camera photos.

Regression for user v0.3.5 failure: warped/shadowed certificate,
passport and ID photos with signatures were Handwriting 197, all other
collections 0, because (1) printed-score bright-paper hard gate zeroed
real photos, (2) SigLIP+OCR ran before geometry and tags flushed only
every 500 files, (3) Imports SQL was root-blind, (4) Gallery SQL
displayed ink category as Handwriting while smart_tags was NULL.
Models DISABLED here: geometry alone must populate collections.
"""
import time
from pathlib import Path

import cv2
import numpy as np

from mitodam.config import AppSettings
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import CLASSIFIER_VERSION, GalleryClassifier
from mitodam.core.handwriting_detector import (
    compute_printed_document_score,
    deep_handwriting_check,
)
from mitodam.core.organizer import OfflineGazetteer
from mitodam.db.connection import DatabaseManager

_RNG = np.random.default_rng(7)


def _warp_shadow(img, path):
    h, w = img.shape[:2]
    canvas = np.full((h + 260, w + 260, 3), (90, 80, 70), np.uint8)
    canvas = cv2.GaussianBlur(canvas, (51, 51), 0)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[150, 110], [w + 90, 170], [w + 130, h + 150], [90, h + 110]])
    m = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, m, (w + 260, h + 260))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (w + 260, h + 260))
    canvas[mask > 0] = warped[mask > 0]
    yy, xx = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]]
    shade = (0.72 + 0.28 * xx / canvas.shape[1]).astype(np.float32)
    canvas = (canvas.astype(np.float32) * shade[:, :, None]).astype(np.uint8)
    canvas = np.clip(canvas.astype(np.float32) + _RNG.normal(0, 5, canvas.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.GaussianBlur(canvas, (3, 3), 0), [cv2.IMWRITE_JPEG_QUALITY, 82])


def _signature(img, x, y, s=1.0):
    pts = [[int(x + t * 22 * s), int(y + np.sin(t * 2.1) * 16 * s - t * 2 * s)]
           for t in np.linspace(0, 6.28, 120)]
    cv2.polylines(img, [np.array(pts)], False, (60, 40, 120), 2, cv2.LINE_AA)


def _cert(path):
    img = np.full((900, 1270, 3), (245, 240, 220), np.uint8)
    cv2.rectangle(img, (40, 40), (1230, 860), (40, 60, 140), 4)
    cv2.putText(img, 'BOARD OF SECONDARY EDUCATION', (300, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30, 30, 90), 3)
    cv2.putText(img, 'CERTIFICATE', (500, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (30, 30, 90), 4)
    for i, line in enumerate(['This is to certify that the candidate has passed',
                              'the Secondary School Certificate examination',
                              'held in March with First Division',
                              'Register Number 18273645 Date of Birth 11-10-2000',
                              'Marks obtained in Mathematics Science Social Studies']):
        cv2.putText(img, line, (180, 330 + i * 62), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (40, 40, 40), 2)
    cv2.circle(img, (1080, 700), 75, (170, 60, 60), 3)
    cv2.rectangle(img, (90, 620), (240, 800), (200, 190, 180), -1)
    cv2.circle(img, (165, 690), 38, (150, 110, 90), -1)
    _signature(img, 760, 790)
    _warp_shadow(img, path)


def _passport(path):
    img = np.full((540, 856, 3), (235, 238, 240), np.uint8)
    cv2.rectangle(img, (0, 0), (856, 90), (30, 60, 130), -1)
    cv2.putText(img, 'REPUBLIC PASSPORT', (60, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.rectangle(img, (45, 130), (245, 400), (205, 195, 185), -1)
    cv2.circle(img, (145, 230), 55, (150, 110, 90), -1)
    for i, line in enumerate(['Surname PILLA', 'Given Names VENKATA DILEEP',
                              'Date of Birth 11 OCT 2000', 'Place of Birth VIJAYAWADA',
                              'Date of Expiry 04 MAR 2028']):
        cv2.putText(img, line, (300, 170 + i * 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (35, 35, 35), 2)
    _signature(img, 520, 455, 0.8)
    _warp_shadow(img, path)


def _handwriting(path):
    img = np.full((1000, 750, 3), (248, 246, 238), np.uint8)
    for y in range(120, 950, 64):
        cv2.line(img, (50, y), (700, y), (190, 190, 210), 1)
    for row in range(11):
        y, x = 105 + row * 64, 70
        while x < 620:
            pts = [[int(x + t * 3), int(y + np.sin(t * 0.9 + row) * 13)] for t in range(28)]
            cv2.polylines(img, [np.array(pts)], False, (50, 50, 130), 3, cv2.LINE_AA)
            x += 95
    _warp_shadow(img, path)


def _setup(tmp_path):
    drive = tmp_path / "Downloads" / "ALL FAMILY CERTIFICATES"
    drive.mkdir(parents=True)
    _cert(drive / "20180612_092658.jpg")
    _cert(drive / "20180802_080139.jpg")
    _passport(drive / "20180320_074956.jpg")
    _handwriting(drive / "notes_page.jpg")
    # true screenshot, exact screen dims, flat UI
    img = np.full((1080, 1920, 3), (245, 245, 248), np.uint8)
    cv2.rectangle(img, (0, 0), (1920, 90), (40, 40, 60), -1)
    for i in range(12):
        y = 150 + i * 72
        cv2.rectangle(img, (60, y), (1860, y + 54), (255, 255, 255), -1)
        cv2.putText(img, f'Option number {i} enabled value {i*7}', (100, y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    cv2.imwrite(str(drive / "Screenshot_20261218.png"), img)
    db = DatabaseManager(tmp_path / "db.sqlite"); db.initialize()
    scan = DriveScanner(db, AppSettings(db_path=tmp_path / "db.sqlite")).scan(drive)
    clf = GalleryClassifier(db, gazetteer=OfflineGazetteer(tmp_path / "gaz.sqlite"),
                            enable_semantic=False)
    return db, scan, clf, drive


def test_printed_score_real_photos_not_zeroed(tmp_path):
    _cert(tmp_path / "c.jpg"); _passport(tmp_path / "p.jpg"); _handwriting(tmp_path / "h.jpg")
    assert compute_printed_document_score(tmp_path / "c.jpg") >= 0.35
    assert compute_printed_document_score(tmp_path / "p.jpg") >= 0.35
    assert compute_printed_document_score(tmp_path / "h.jpg") < 0.35
    assert deep_handwriting_check(tmp_path / "c.jpg", filename="c.jpg",
                                  parent_rel_dir="", extension=".jpg")[0] is False
    assert deep_handwriting_check(tmp_path / "p.jpg", filename="p.jpg",
                                  parent_rel_dir="", extension=".jpg")[0] is False


def test_geometry_only_models_disabled(tmp_path):
    db, scan, clf, drive = _setup(tmp_path)
    # Pre-classification Gallery must not display ink category as truth,
    # and Imports must see Downloads in the scan root.
    pre = {c.key: c.item_count for c in clf.get_smart_collections(scan.run_id)}
    assert pre["IMPORTS"] >= 4, pre
    t0 = time.perf_counter()
    counts = clf.classify_run_smart_collections(scan.run_id, enable_enrichment=False)
    elapsed = time.perf_counter() - t0
    assert counts["DOCUMENTS"] >= 3, counts       # 2 certs + passport
    assert counts["HANDWRITING"] == 1, counts      # only true handwriting
    assert counts["IMPORTS"] >= 4, counts          # Downloads root
    assert counts["SCREENSHOTS"] <= 1, counts
    coll = {c.key: c.item_count for c in clf.get_smart_collections(scan.run_id)}
    assert coll["DOCUMENTS"] >= 3 and coll["HANDWRITING"] == 1, coll
    assert coll["IMPORTS"] >= 4, coll
    with db.read_cursor() as cur:
        ver = cur.execute("SELECT MIN(classifier_version) FROM files WHERE run_id=?",
                          (scan.run_id,)).fetchone()[0]
    assert ver == CLASSIFIER_VERSION == 36
    assert not clf.needs_reclassification(scan.run_id)
    print(f"geometry classify {elapsed:.2f}s counts={counts}")


def test_stale_run_forced_reclassification(tmp_path):
    db, scan, clf, drive = _setup(tmp_path)
    with db.transaction() as conn:
        conn.execute("UPDATE files SET category='HANDWRITING', smart_tags=NULL, "
                     "classifier_version=0 WHERE run_id=?", (scan.run_id,))
    assert clf.needs_reclassification(scan.run_id)
    pre = {c.key: c.item_count for c in clf.get_smart_collections(scan.run_id)}
    assert pre["HANDWRITING"] <= 1, pre  # stale category not displayed
    counts = clf.classify_run_smart_collections(scan.run_id, enable_enrichment=False)
    assert counts["DOCUMENTS"] >= 3 and counts["HANDWRITING"] == 1, counts


def test_animation_outer_curve():
    src = (Path(__file__).resolve().parents[2] / "src/mitodam/ui/splash_screen.py").read_text()
    path = src[src.index("_R_PATH = ("):src.index(")\n", src.index("_R_PATH = ("))]
    assert path.strip().startswith("_R_PATH = (\n    (_O_REL_X, _O_REL_Y)")
    assert path.rstrip().endswith("(_O_REL_X, _O_REL_Y),")
    assert "OUTER" in src or "outer curve" in src
