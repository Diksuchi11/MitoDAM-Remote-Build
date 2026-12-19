"""v0.3.5: text-heavy true UI screenshot stays SCREENSHOTS, not DOCUMENTS."""
from PIL import Image, ImageDraw

from mitodam.core.gallery_classifier import GalleryClassifier


def test_text_heavy_ui_screenshot_not_document(tmp_path):
    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), (245, 247, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 64], fill=(24, 32, 48))
    d.rectangle([0, 64, 280, h], fill=(232, 237, 244))
    d.rectangle([320, 110, w - 60, 420], fill=(255, 255, 255), outline=(210, 218, 228))
    for row in range(140, 390, 26):
        for col in range(350, w - 160, 18):
            if (col // 18 + row) % 3 != 0:
                d.rectangle([col, row, col + 11, row + 12], fill=(25, 30, 40))
    p = tmp_path / "Screenshot_20261215_120000.png"
    img.save(p, format="PNG")
    tags = GalleryClassifier.analyze_utility_visual_signals(
        p, filename=p.name, parent_rel_dir="", extension=".png",
        has_camera_exif=False, is_screenshot=True,
    )
    assert "SCREENSHOTS" in tags
    assert "DOCUMENTS" not in tags
