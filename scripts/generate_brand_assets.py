"""Derive MitoDAM brand assets from the final logo concept (15 Dec 2026).

Source (never modified): assets/logo/mitodam-logo-final-concept.webp
Concept: both R bent outward close to the central O; infinity feeling
(infinite cleaning, infinite memories) hiding R-R-O
(Repair - Restore - Organize).

Exports:
  assets/logo/mitodam-logo-splash.png   1024x640 transparent
  assets/logo/mitodam-logo-header.png    512x320 transparent
  assets/icons/mitodam_logo.png          512x512 navy squircle + mark
  assets/icons/mitodam.ico               16..256 multi-size
  installer/mitodam.ico                  copy of the above
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "logo" / "mitodam-logo-final-concept.webp"
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def _transparent_mark() -> Image.Image:
    """Crop the ribbon and key out the dark-navy background.

    Alpha is driven by distance from the sampled background colour so the
    glass ribbon's glow feathers naturally instead of hard-cutting.
    """
    img = Image.open(SRC).convert("RGB")
    a = np.asarray(img).astype(np.float32)
    h, w, _ = a.shape
    bg = np.median(
        np.concatenate([a[:40, :40].reshape(-1, 3), a[:40, -40:].reshape(-1, 3),
                        a[-40:, :40].reshape(-1, 3), a[-40:, -40:].reshape(-1, 3)]),
        axis=0,
    )
    dist = np.sqrt(((a - bg) ** 2).sum(axis=2))
    alpha = np.clip((dist - 18.0) / 90.0, 0.0, 1.0)
    alpha = (alpha * 255).astype(np.uint8)
    rgba = np.dstack([np.asarray(img), alpha])
    mark = Image.fromarray(rgba, "RGBA")
    bbox = mark.getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox()
    pad = 24
    bbox = (max(0, bbox[0] - pad), max(0, bbox[1] - pad),
            min(w, bbox[2] + pad), min(h, bbox[3] + pad))
    return mark.crop(bbox)


def _fit(mark: Image.Image, size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    m = mark.copy()
    m.thumbnail((size[0] - 16, size[1] - 16), Image.Resampling.LANCZOS)
    canvas.alpha_composite(m, ((size[0] - m.width) // 2, (size[1] - m.height) // 2))
    return canvas


def _icon_image(mark: Image.Image, size: int = 512) -> Image.Image:
    """Navy squircle backing (readable on light taskbars) + centred mark."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = int(size * 0.04)
    for i in range(size - 2 * pad):
        t = i / max(1, size - 2 * pad)
        col = (int(18 + 10 * t), int(28 + 6 * t), int(64 - 18 * t), 255)
        d.line([(pad, pad + i), (size - pad, pad + i)], fill=col)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [pad, pad, size - pad, size - pad], radius=int(size * 0.23), fill=255)
    img.putalpha(mask)
    m = _fit(mark, (int(size * 0.92), int(size * 0.62)))
    img.alpha_composite(m, ((size - m.width) // 2, (size - m.height) // 2))
    return img


def generate_all() -> list[Path]:
    mark = _transparent_mark()
    out: list[Path] = []
    logo_dir = ROOT / "assets" / "logo"
    icons_dir = ROOT / "assets" / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)

    splash = _fit(mark, (1024, 640))
    p = logo_dir / "mitodam-logo-splash.png"; splash.save(p, optimize=True); out.append(p)
    header = _fit(mark, (512, 320))
    p = logo_dir / "mitodam-logo-header.png"; header.save(p, optimize=True); out.append(p)

    icon = _icon_image(mark, 512)
    p = icons_dir / "mitodam_logo.png"; icon.save(p, optimize=True); out.append(p)
    ico = icons_dir / "mitodam.ico"
    icon.save(ico, format="ICO", sizes=ICO_SIZES); out.append(ico)
    inst = ROOT / "installer" / "mitodam.ico"
    shutil.copyfile(ico, inst); out.append(inst)
    return out


if __name__ == "__main__":
    for p in generate_all():
        print(f"{p} ({p.stat().st_size:,} bytes)")
