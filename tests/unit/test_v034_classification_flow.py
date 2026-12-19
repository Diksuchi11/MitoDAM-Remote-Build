"""v0.3.4 urgent: real-flow classification (auto after scan, stale tags,
signature != handwriting, document photo != screenshot)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from mitodam.config import AppSettings
from mitodam.core.drive_scanner import DriveScanner
from mitodam.core.gallery_classifier import GalleryClassifier, CLASSIFIER_VERSION
from mitodam.core.organizer import OfflineGazetteer
from mitodam.db.connection import DatabaseManager

def _font(sz):
    try: return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", sz)
    except Exception: return ImageFont.load_default()

def _doc(path, title, sig=False, face=False, size=(900,640)):
    img=Image.new("RGB",size,"white"); d=ImageDraw.Draw(img)
    d.rectangle([15,15,size[0]-15,size[1]-15],outline=(160,30,60),width=5)
    d.text((size[0]//2-220,40),title,fill="black",font=_font(26))
    for i in range(10):
        d.text((70,120+i*38),f"Name Subject Marks {60+i} Grade A Maximum 100 Record {i}",fill="black",font=_font(19))
    if face:
        d.rectangle([size[0]-190,100,size[0]-60,260],outline="black",width=3)
        d.ellipse([size[0]-165,120,size[0]-85,210],fill=(200,170,150))
    if sig:  # small signature squiggle bottom-right: NOT handwriting content
        pts=[(size[0]-260+x, size[1]-70+int(14*((x//18)%2)*2-14)) for x in range(0,180,9)]
        d.line(pts,fill=(20,20,140),width=3)
    img.save(path,quality=92)

def _setup(tmp_path):
    drive=tmp_path/"Downloads"/"ALL FAMILY CERTIFICATES"
    drive.mkdir(parents=True)
    _doc(drive/"20181214_193341.jpg","BOARD OF SECONDARY EDUCATION",sig=True,face=True)
    _doc(drive/"id_card.jpg","IDENTITY CARD",face=True,size=(856,540))
    _doc(drive/"newspaper.jpg","DAILY NEWS HEADLINES TODAY")
    _doc(drive/"Screenshot_20261215.jpg","CERTIFICATE OF COMPLETION",sig=True)
    db=DatabaseManager(tmp_path/"db.sqlite"); db.initialize()
    scan=DriveScanner(db,AppSettings(db_path=tmp_path/"db.sqlite")).scan(tmp_path/"Downloads")
    clf=GalleryClassifier(db,gazetteer=OfflineGazetteer(tmp_path/"gaz.sqlite"))
    return db,scan,clf

def test_real_flow_documents_not_handwriting_or_screenshot(tmp_path):
    db,scan,clf=_setup(tmp_path)
    counts=clf.classify_run_smart_collections(scan.run_id)
    assert counts["DOCUMENTS"]>=3, counts
    assert counts["HANDWRITING"]==0, counts
    assert counts["SCREENSHOTS"]==0, counts
    assert counts["IMPORTS"]>=1, counts  # Downloads root recognised
    with db.read_cursor() as cur:
        ver=cur.execute("SELECT MIN(classifier_version) FROM files WHERE run_id=?",(scan.run_id,)).fetchone()[0]
    assert ver==CLASSIFIER_VERSION

def test_stale_handwriting_tag_recomputed(tmp_path):
    db,scan,clf=_setup(tmp_path)
    with db.transaction() as conn:
        conn.execute("UPDATE files SET category='HANDWRITING', smart_tags='[\"HANDWRITING\"]', classifier_version=0 WHERE run_id=?",(scan.run_id,))
    counts=clf.classify_run_smart_collections(scan.run_id)
    assert counts["HANDWRITING"]==0 and counts["DOCUMENTS"]>=3, counts
    # Gallery SQL must not resurrect stale category after classification
    coll={c.key:c.item_count for c in clf.get_smart_collections(scan.run_id)}
    if coll:
        assert coll.get("HANDWRITING",0)==0, coll

def test_auto_classify_wired_after_scan():
    src=(Path(__file__).resolve().parents[2]/"src/mitodam/ui/main_window.py").read_text()
    body=src[src.index("def _on_scan_completed"):src.index("def _confirm_find_duplicates")]
    assert "_run_smart_collections_scan(res.run_id)" in body
