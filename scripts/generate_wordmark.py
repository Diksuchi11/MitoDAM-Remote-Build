"""Generate MitoDAM SVG wordmark (font-4 recreation) from Outfit Bold glyphs.

Outfit (SIL OFL 1.1) recreates the AI-generated 'font 4' look: slightly
rounded stroke ends on M/t/o, clean geometric D/A. Glyphs are converted to
SVG paths with fontTools so the wordmark is a clean vector (no raster blur,
even letter spacing) usable at any size on every platform.
"""
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "assets" / "fonts"
LOGO = ROOT / "assets" / "logo"
WORD = "MitoDAM"
TRACKING = 18  # font units, even spacing

def glyph_paths(font_path, weight, word, tracking=TRACKING):
    font = TTFont(str(font_path))
    if "fvar" in font:
        instantiateVariableFont(font, {"wght": weight}, inplace=True)
    cmap = font.getBestCmap()
    glyphs = font.getGlyphSet()
    hmtx = font["hmtx"]
    upem = font["head"].unitsPerEm
    asc = font["hhea"].ascent
    desc = font["hhea"].descent
    paths, x = [], 0
    for ch in word:
        gname = cmap[ord(ch)]
        pen = SVGPathPen(glyphs)
        glyphs[gname].draw(pen)
        paths.append((ch, pen.getCommands(), x))
        x += hmtx[gname][0] + tracking
    total_w = x - tracking
    return paths, total_w, upem, asc, desc

def wordmark_svg():
    paths, total_w, upem, asc, desc = glyph_paths(FONTS/"Outfit-Variable.ttf", 700, WORD)
    h = asc - desc
    body = "\n".join(
        f'  <path transform="translate({x} 0)" d="{d}"/>' for _, d, x in paths)
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!-- MitoDAM wordmark: Outfit Bold 700 glyphs as vector paths (font-4 recreation).
     Outfit is SIL OFL 1.1; see assets/fonts/Outfit-OFL.txt -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-asc} {total_w} {h}" width="{total_w}" height="{h}">
  <defs>
    <linearGradient id="brand" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#5FD4DC"/>
      <stop offset="0.4" stop-color="#4C67A3"/>
      <stop offset="0.75" stop-color="#525099"/>
      <stop offset="1" stop-color="#A598DE"/>
    </linearGradient>
  </defs>
  <g fill="url(#brand)" transform="scale(1 -1)">
{body}
  </g>
</svg>
'''

if __name__ == "__main__":
    LOGO.mkdir(parents=True, exist_ok=True)
    out = LOGO / "mitodam-wordmark.svg"
    out.write_text(wordmark_svg(), encoding="utf-8")
    print(out, out.stat().st_size)

def render_pngs():
    """PNG wordmark renders (transparent + navy) and lockups under/beside."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def font(path, size, weight):
        f = ImageFont.truetype(str(path), size)
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
        return f

    def gradient_word(size, tracking_ratio=0.018):
        f = font(FONTS / "Outfit-Variable.ttf", size, 700)
        probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        tracking = int(size * tracking_ratio)
        tw = int(sum(probe.textlength(c, font=f) + tracking for c in WORD) - tracking)
        th = int(size * 1.25)
        mask = Image.new("L", (tw, th), 0)
        md = ImageDraw.Draw(mask)
        x = 0
        for c in WORD:
            md.text((x, 0), c, font=f, fill=255)
            x += probe.textlength(c, font=f) + tracking
        stops = [(0, (95, 212, 220)), (0.4, (76, 103, 163)),
                 (0.75, (82, 80, 153)), (1, (165, 152, 222))]
        xs = np.linspace(0, 1, tw)
        grad = np.zeros((th, tw, 3), dtype=np.uint8)
        for c in range(3):
            grad[:, :, c] = np.interp(xs, [s[0] for s in stops],
                                      [s[1][c] for s in stops])[None, :].repeat(th, 0)
        out = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        out.paste(Image.fromarray(grad), (0, 0), mask)
        return out.crop(out.getbbox())

    def tagline(size):
        f = font(FONTS / "Inter-Variable.ttf", size, 600)
        segs = [("R", (95, 212, 220)), ("EPAIR  •  ", (245, 247, 255)),
                ("R", (110, 150, 235)), ("ESTORE  •  ", (245, 247, 255)),
                ("O", (185, 165, 235)), ("RGANIZE", (245, 247, 255))]
        probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        tracking = int(size * 0.22)
        tw = int(sum(probe.textlength(c, font=f) + tracking
                     for t, _ in segs for c in t) - tracking)
        img = Image.new("RGBA", (tw, int(size * 1.5)), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        x = 0
        for t, col in segs:
            for c in t:
                d.text((x, 0), c, font=f, fill=col + (255,))
                x += probe.textlength(c, font=f) + tracking
        return img.crop(img.getbbox())

    navy = (13, 20, 42, 255)
    for size, name in ((512, "mitodam-wordmark-512.png"),
                       (1024, "mitodam-wordmark-1024.png")):
        wm = gradient_word(size)
        wm.save(LOGO / name)
    wm = gradient_word(512)
    bg = Image.new("RGBA", (wm.width + 160, wm.height + 160), navy)
    bg.alpha_composite(wm, (80, 80))
    bg.convert("RGB").save(LOGO / "mitodam-wordmark-navy.png")

    logo = Image.open(LOGO / "mitodam-logo-header.png").convert("RGBA")
    # Lockup under: logo, wordmark, tagline centred on navy.
    lg = logo.resize((760, int(760 * logo.height / logo.width)))
    wm = gradient_word(190)
    tg = tagline(52)
    W = 1400
    H = lg.height + wm.height + tg.height + 220
    img = Image.new("RGBA", (W, H), navy)
    y = 60
    img.alpha_composite(lg, ((W - lg.width) // 2, y)); y += lg.height + 30
    img.alpha_composite(wm, ((W - wm.width) // 2, y)); y += wm.height + 36
    img.alpha_composite(tg, ((W - tg.width) // 2, y))
    img.convert("RGB").save(LOGO / "mitodam-lockup-under.png")
    # Lockup beside: logo left, wordmark + tagline right.
    lg = logo.resize((620, int(620 * logo.height / logo.width)))
    wm = gradient_word(170)
    tg = tagline(44)
    W = lg.width + max(wm.width, tg.width) + 180
    H = max(lg.height, wm.height + tg.height + 90) + 120
    img = Image.new("RGBA", (W, H), navy)
    img.alpha_composite(lg, (50, (H - lg.height) // 2))
    x = lg.width + 90
    y = (H - wm.height - tg.height - 34) // 2
    img.alpha_composite(wm, (x, y))
    img.alpha_composite(tg, (x + 6, y + wm.height + 34))
    img.convert("RGB").save(LOGO / "mitodam-lockup-beside.png")
    print("png renders done")
