"""v0.3.2 user-reported defects: reflection arc, certificate-as-
handwriting, Gallery media-only, camera photo as screenshot."""
from __future__ import annotations
import math, os, random, sys
from pathlib import Path
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mitodam.core.gallery_classifier import GalleryClassifier
from mitodam.core.handwriting_detector import compute_printed_document_score, deep_handwriting_check
from mitodam.core.screenshot_detector import deep_screenshot_check
from mitodam.core.two_signal import VerdictStatus, evaluate_two_signal
from mitodam.core.winrt_ocr import OcrResult
from mitodam.workers.siglip_embedder import ANCHOR_LABELS, AnchorScores

def _font(sz):
    try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except Exception: return ImageFont.load_default()

def _cert(path):
    img = Image.new("RGB", (900, 640), "white"); d = ImageDraw.Draw(img)
    d.rectangle([20,20,880,620], outline=(180,30,60), width=6)
    d.text((240,50), "BOARD OF SECONDARY EDUCATION", fill="black", font=_font(28))
    for i in range(12):
        d.text((80,130+i*36), f"Subject {i+1}  Marks Obtained  {60+i}  Grade A  Maximum 100", fill="black", font=_font(20))
    d.rectangle([700,110,830,270], outline="black", width=3)
    d.ellipse([720,130,810,220], fill=(200,170,150))
    d.ellipse([90,500,220,600], outline=(30,30,180), width=4)
    img.save(path, quality=92)

def _hand(path):
    img = Image.new("RGB", (900,640), (250,248,240)); d = ImageDraw.Draw(img); random.seed(1)
    for row in range(8):
        y = 80+row*64
        pts = [(60+x, y+18*math.sin(x/23+row)+random.uniform(-4,4)) for x in range(0,760,8)]
        d.line(pts, fill=(30,30,120), width=3)
    img.save(path, quality=92)

def _scores(**probs):
    full = {l: 0.0 for l in ANCHOR_LABELS}; full.update(probs)
    cos = {l: (math.log(min(max(p,1e-6),1-1e-6)/(1-min(max(p,1e-6),1-1e-6)))+16.772)/112.669 for l,p in full.items()}
    return AnchorScores(cosines=cos, probabilities=full)

def _ocr(text):
    w = text.split()
    return OcrResult(text=text, word_count=len(w), mean_word_length=sum(len(x) for x in w)/max(1,len(w)))

def test_no_specular_arc_painted():
    src = (Path(__file__).resolve().parents[2]/"src/mitodam/ui/widgets/liquid_glass.py").read_text()
    body = src[src.index("def paint_liquid_glass_surface"):src.index("class AmbientGlassCanvas")]
    assert ".drawArc(" not in body
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage, QPainter, QColor
    from PySide6.QtCore import QRectF
    app = QApplication.instance() or QApplication([])
    from mitodam.ui.widgets.liquid_glass import paint_liquid_glass_surface, get_palette
    from mitodam.ui.theme import ThemeMode
    img = QImage(800, 500, QImage.Format.Format_ARGB32); img.fill(QColor(20,24,40))
    p = QPainter(img)
    paint_liquid_glass_surface(p, QRectF(10,10,780,480), get_palette(ThemeMode.LIQUID),
                               hover_factor=1.0, light_angle=1.2, light_strength=1.0)
    p.end()
    # No near-white arc pixels in the panel interior (bottom half).
    bright = sum(1 for y in range(300,470,4) for x in range(60,740,4)
                 if img.pixelColor(x,y).red()>235 and img.pixelColor(x,y).green()>235 and img.pixelColor(x,y).blue()>235)
    assert bright == 0

def test_certificate_is_document_not_handwriting(tmp_path):
    cert = tmp_path/"20181214_193341.jpg"; _cert(cert)
    assert compute_printed_document_score(cert) >= 0.55
    tags = GalleryClassifier.analyze_utility_visual_signals(
        cert, filename=cert.name, parent_rel_dir="ALL FAMILY CERTIFICATES",
        extension=".jpg", has_camera_exif=False, has_faces=True)
    assert "DOCUMENTS" in tags and "HANDWRITING" not in tags
    is_hw, _ = deep_handwriting_check(cert, filename=cert.name, parent_rel_dir="", extension=".jpg")
    assert not is_hw

def test_handwriting_scribble_is_handwriting(tmp_path):
    hand = tmp_path/"notes.jpg"; _hand(hand)
    assert compute_printed_document_score(hand) < 0.55
    tags = GalleryClassifier.analyze_utility_visual_signals(
        hand, filename=hand.name, parent_rel_dir="", extension=".jpg", has_camera_exif=False)
    assert "HANDWRITING" in tags and "DOCUMENTS" not in tags

def test_two_signal_document_precedence():
    dense = _ocr(" ".join(["certificate"]*40))
    v = {x.utility_type: x for x in evaluate_two_signal(
        _scores(handwriting=0.6, printed_document=0.55), ocr=dense, ocr_attempted=True, has_camera_exif=False)}
    assert v["document"].status is VerdictStatus.CONFIRMED
    assert v["handwriting"].status is VerdictStatus.REJECTED
    # Handwriting wins only beating document anchor + sparse OCR
    v = {x.utility_type: x for x in evaluate_two_signal(
        _scores(handwriting=0.8, printed_document=0.05), ocr=_ocr("a b c"), ocr_attempted=True, has_camera_exif=False)}
    assert v["handwriting"].status is VerdictStatus.CONFIRMED

def test_camera_photo_never_screenshot(tmp_path):
    # Natural-scene-like image, screenshot name + screen dimensions, camera EXIF
    img = Image.new("RGB", (1080,2400))
    px = img.load(); random.seed(2)
    for y in range(0,2400,4):
        for x in range(0,1080,4):
            c = (random.randint(40,120), random.randint(100,200), random.randint(60,160))
            for dy in range(4):
                for dx in range(4): px[x+dx,y+dy]=c
    p = tmp_path/"Screenshot_20261214.png"; img.save(p)
    is_ss, _ = deep_screenshot_check(p, filename=p.name, parent_rel_dir="Screenshots",
        extension=".png", width=1080, height=2400, has_camera_exif=True)
    assert not is_ss
    # two-signal screenshot veto with camera EXIF
    v = evaluate_two_signal(_scores(screenshot=0.9), ocr=None, ocr_attempted=False, has_camera_exif=True)
    assert not any(x.utility_type=="screenshot" and x.status is VerdictStatus.CONFIRMED for x in v)

def test_true_ui_screenshot_is_screenshot(tmp_path):
    img = Image.new("RGB", (1080,2400), (245,245,248)); d = ImageDraw.Draw(img)
    d.rectangle([0,0,1080,90], fill=(30,30,40))
    for i in range(14):
        y = 160+i*150
        d.rectangle([40,y,1040,y+110], fill="white", outline=(210,210,215))
        d.text((70,y+30), f"Message item number {i} from the app interface", fill="black", font=_font(34))
    p = tmp_path/"Screenshot_20261214.png"; img.save(p)
    is_ss, _ = deep_screenshot_check(p, filename=p.name, parent_rel_dir="Screenshots",
        extension=".png", width=1080, height=2400, has_camera_exif=False)
    assert is_ss

def test_gallery_media_only(tmp_path):
    from mitodam.config import AppSettings
    from mitodam.core.drive_scanner import DriveScanner
    from mitodam.db.connection import DatabaseManager
    root = tmp_path/"lib"; root.mkdir()
    _cert(root/"cert.jpg"); _hand(root/"hand.jpg")
    (root/"report.pdf").write_bytes(b"%PDF-1.4 fake")
    (root/"sheet.xlsx").write_bytes(b"PK fake")
    db = DatabaseManager(tmp_path/"t.db"); db.initialize()
    scan = DriveScanner(db, AppSettings()).scan(root)
    clf = GalleryClassifier(db)
    clf.classify_run_smart_collections(scan.run_id)
    docs = {r["filename"] for r in clf.get_collection_items(scan.run_id, "DOCUMENTS", limit=None)}
    assert "cert.jpg" in docs and "report.pdf" not in docs and "sheet.xlsx" not in docs
    all_names = {r["filename"] for r in clf.get_collection_items(scan.run_id, "ALL", limit=None)}
    assert "report.pdf" not in all_names and "cert.jpg" in all_names
    hw = {r["filename"] for r in clf.get_collection_items(scan.run_id, "HANDWRITING", limit=None)}
    assert "cert.jpg" not in hw
    summaries = {s.key: s.item_count for s in clf.get_smart_collections(scan.run_id)}
    assert summaries["DOCUMENTS"] == len(docs)
