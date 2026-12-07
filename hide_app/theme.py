"""Design tokens, font loading, and low-level drawing helpers for HIDe."""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ── Colour palettes (RGB tuples) ─────────────────────────────────────────────

LIGHT = dict(
    bg       = (244, 248, 252),
    panel    = (255, 255, 255),
    panel_a  = 230,                # alpha for near-hand glass card
    ink      = ( 31,  42,  68),
    accent   = ( 40, 112, 122),
    coral    = (242, 165, 142),
    mint     = (220, 239, 234),
    sky      = (225, 236, 248),
    muted    = (140, 155, 175),
    border   = (214, 224, 238),
    hover    = (235, 242, 250),
    sel      = ( 40, 112, 122),
    sel_text = (255, 255, 255),
    shadow_a =  22,
    grid     = (214, 222, 234),
    hud_bg   = (255, 255, 255, 210),
    toast_bg = ( 31,  42,  68, 230),
    toast_fg = (255, 255, 255),
    free_halo= ( 40, 112, 122, 60),
    mouse_halo=(232, 110,  70, 60),
    cursor   = ( 40, 112, 122),
    predict  = (242, 165, 142),
    dot_cam  = ( 72, 180,  72),
)

DARK = dict(
    bg       = ( 20,  26,  38),
    panel    = ( 30,  40,  58),
    panel_a  = 220,
    ink      = (218, 228, 244),
    accent   = ( 68, 178, 190),
    coral    = (242, 165, 142),
    mint     = ( 44,  80,  72),
    sky      = ( 36,  56,  86),
    muted    = ( 96, 116, 148),
    border   = ( 48,  62,  88),
    hover    = ( 42,  56,  80),
    sel      = ( 68, 178, 190),
    sel_text = ( 20,  26,  38),
    shadow_a =  55,
    grid     = ( 38,  50,  66),
    hud_bg   = ( 30,  40,  58, 215),
    toast_bg = ( 68, 178, 190, 230),
    toast_fg = ( 20,  26,  38),
    free_halo= ( 68, 178, 190, 65),
    mouse_halo=(242, 165, 142, 65),
    cursor   = ( 68, 178, 190),
    predict  = (242, 165, 142),
    dot_cam  = ( 68, 190,  68),
)

# ── Font registry ─────────────────────────────────────────────────────────────

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]
_FONT_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
]

_font_path: Optional[str] = None
_font_bold_path: Optional[str] = None

def _pick_path(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

_font_path = _pick_path(_FONT_CANDIDATES)
_font_bold_path = _pick_path(_FONT_BOLD_CANDIDATES)

_font_cache: dict = {}

def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (size, bold)
    if key not in _font_cache:
        path = _font_bold_path if (bold and _font_bold_path) else _font_path
        if path:
            try:
                _font_cache[key] = ImageFont.truetype(path, size)
            except Exception:
                _font_cache[key] = ImageFont.load_default()
        else:
            _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


# ── Drawing helpers ───────────────────────────────────────────────────────────

def rgba(col, alpha=255):
    """Accept (r,g,b) or (r,g,b,a) and return (r,g,b,a)."""
    if len(col) == 4:
        return col
    return (*col, alpha)


def shadow_layer(w: int, h: int, radius: int, offset_y: int, alpha: int) -> Image.Image:
    """Create a soft drop-shadow RGBA image of size (w,h)."""
    pad = radius * 3
    big = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle(
        [pad + 2, pad + offset_y + 2, pad + w - 2, pad + h - 2 + offset_y],
        radius=radius, fill=(0, 0, 0, alpha)
    )
    big = big.filter(ImageFilter.GaussianBlur(radius * 0.9))
    out = big.crop((pad, pad, pad + w, pad + h))
    return out


def card(draw: ImageDraw.ImageDraw, rect, radius: int, th: dict,
         bg=None, border=True, shadow=True, alpha=255):
    """Draw a rounded card. rect=(x0,y0,x1,y1). th is the theme dict."""
    x0, y0, x1, y1 = [int(v) for v in rect]
    fill = rgba(bg or th["panel"], alpha)
    bord = rgba(th["border"])
    if shadow:
        # Simple shadow: slightly enlarged darker rect behind
        sh = rgba(th["panel"], th["shadow_a"])
        draw.rounded_rectangle(
            [x0 + 2, y0 + 3, x1 + 2, y1 + 3],
            radius=radius, fill=(0, 0, 0, th["shadow_a"])
        )
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill,
                            outline=rgba(th["border"]) if border else None, width=1)


def label(draw: ImageDraw.ImageDraw, text: str, xy, size: int, th: dict,
          col=None, bold=False, anchor="lt"):
    """Draw anti-aliased text."""
    draw.text(xy, text, font=font(size, bold), fill=rgba(col or th["ink"]), anchor=anchor)


def pill(draw: ImageDraw.ImageDraw, text: str, xy, size: int, th: dict,
         bg=None, fg=None):
    """Draw a small pill badge."""
    f = font(size)
    bbox = f.getbbox(text)
    tw, th_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = 6, 3
    x, y = int(xy[0]), int(xy[1])
    bg_col = rgba(bg or th["accent"], 220)
    fg_col = rgba(fg or th["sel_text"])
    draw.rounded_rectangle([x, y, x + tw + px * 2, y + th_h + py * 2],
                            radius=(th_h + py * 2) // 2, fill=bg_col)
    draw.text((x + px, y + py), text, font=f, fill=fg_col)


# ── Icon renderer ─────────────────────────────────────────────────────────────

_icon_cache: dict = {}

def icon(name: str, size: int, color) -> Image.Image:
    key = (name, size, color)
    if key in _icon_cache:
        return _icon_cache[key]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _draw_icon(d, name, size, rgba(color))
    _icon_cache[key] = img
    return img


def _draw_icon(d: ImageDraw.ImageDraw, name: str, s: int, col):
    h, q = s // 2, s // 4
    lw = max(2, s // 12)
    p = max(3, s // 7)   # padding

    if name == "brush":
        # Handle: angled line
        d.line([(p, s - p), (s - p - 2, p + 2)], fill=col, width=lw)
        # Bristle tip: filled ellipse
        d.ellipse([(s - p - lw * 2 - 2, p - lw), (s - p + 1, p + lw * 2 + 1)], fill=col)

    elif name == "pencil":
        # Diagonal body
        pts = [(p, s - p), (p + lw * 2, s - p), (s - p, p + lw * 2), (s - p - lw * 2, p)]
        d.polygon(pts, fill=col)
        # Tip triangle
        d.polygon([(s - p - lw * 2, p), (s - p, p + lw * 2), (s - p + 1, p - 1)], fill=col)
        # Eraser end (lighter)
        d.line([(p, s - p), (p + lw * 2, s - p)], fill=(*col[:3], 160), width=lw)

    elif name == "marker":
        # Fat diagonal stroke
        pts = [(p, s - p), (p + lw * 3, s - p + 1), (s - p + 1, p + lw * 3), (s - p, p)]
        d.polygon(pts, fill=col)
        # Wedge tip
        d.polygon([(s - p, p), (s - p - lw * 2, p), (s - p, p + lw * 2)], fill=col)

    elif name == "eraser":
        # Rounded rectangle
        d.rounded_rectangle([p, h - lw * 2, s - p, h + lw * 2 + 2], radius=lw, fill=col)

    elif name == "line":
        d.line([(p, s - p), (s - p, p)], fill=col, width=lw)
        # small circles at ends
        r = lw - 1
        d.ellipse([p - r, s - p - r, p + r, s - p + r], fill=col)
        d.ellipse([s - p - r, p - r, s - p + r, p + r], fill=col)

    elif name == "rect":
        d.rounded_rectangle([p, p, s - p, s - p], radius=2,
                             outline=col, width=lw)

    elif name == "ellipse":
        d.ellipse([p, p + lw, s - p, s - p - lw], outline=col, width=lw)

    elif name == "picker":
        # Circle (colour sample) + diagonal handle
        r = lw + 2
        d.ellipse([p, p, p + r * 2, p + r * 2], outline=col, width=lw)
        d.line([(p + r * 2 - 2, p + r * 2 - 2), (s - p, s - p)], fill=col, width=lw)

    elif name == "select":
        # Arrow cursor
        pts = [(p, p), (p, s - p - 4), (p + 4, s - p - 8), (p + 7, s - p),
               (p + 9, s - p - 2), (p + 6, s - p - 10), (p + 11, s - p - 10)]
        d.polygon(pts, fill=col)

    elif name == "move":
        # 4-way arrows (simple crosshair + arrowheads)
        d.line([(p, h), (s - p, h)], fill=col, width=lw)
        d.line([(h, p), (h, s - p)], fill=col, width=lw)
        for ax, ay, dx, dy in [
            (s - p, h, -lw * 2, -lw), (s - p, h, -lw * 2, lw),
            (p, h, lw * 2, -lw),     (p, h, lw * 2, lw),
            (h, p, -lw, lw * 2),     (h, p, lw, lw * 2),
            (h, s - p, -lw, -lw * 2),(h, s - p, lw, -lw * 2),
        ]:
            d.line([(ax, ay), (ax + dx, ay + dy)], fill=col, width=lw)

    elif name == "crop":
        # Two overlapping L brackets
        d.line([(p, p + lw * 2), (p, s - p), (p + lw * 2, s - p)], fill=col, width=lw)
        d.line([(s - p - lw * 2, p), (s - p, p), (s - p, s - p - lw * 2)], fill=col, width=lw)

    elif name == "text":
        # Capital A
        pts = [(h, p + 2), (p + 2, s - p), (p + 6, s - p),
               (h, p + lw * 3 + 4), (s - p - 6, s - p), (s - p - 2, s - p)]
        d.polygon([pts[0], pts[1], pts[2], pts[0]], fill=None)
        d.line([(h, p + 2), (p + 3, s - p)], fill=col, width=lw)
        d.line([(h, p + 2), (s - p - 3, s - p)], fill=col, width=lw)
        mid_y = int(h + (s - p - h) * 0.4)
        d.line([(h - lw * 2, mid_y), (h + lw * 2, mid_y)], fill=col, width=lw)

    elif name == "undo":
        # Left curved arrow
        cx, cy, r = h, h, h - p
        d.arc([cx - r, cy - r, cx + r, cy + r], start=30, end=270, fill=col, width=lw)
        # Arrowhead at end (30 degrees = right side)
        ex = int(cx + r * math.cos(math.radians(30)))
        ey = int(cy + r * math.sin(math.radians(30)))
        d.polygon([(ex, ey - lw * 2), (ex - lw * 2, ey + lw),
                   (ex + lw * 2, ey + lw)], fill=col)

    elif name == "redo":
        cx, cy, r = h, h, h - p
        d.arc([cx - r, cy - r, cx + r, cy + r], start=270, end=150, fill=col, width=lw)
        ex = int(cx + r * math.cos(math.radians(150)))
        ey = int(cy + r * math.sin(math.radians(150)))
        d.polygon([(ex, ey - lw * 2), (ex - lw * 2, ey + lw),
                   (ex + lw * 2, ey + lw)], fill=col)

    elif name == "clear":
        # X mark
        d.line([(p, p), (s - p, s - p)], fill=col, width=lw)
        d.line([(s - p, p), (p, s - p)], fill=col, width=lw)

    elif name == "save":
        # Down arrow into tray
        d.line([(h, p), (h, s - p - lw * 2)], fill=col, width=lw)
        d.polygon([(h - lw * 2, s - p - lw * 3),
                   (h + lw * 2, s - p - lw * 3),
                   (h, s - p - lw)], fill=col)
        d.line([(p, s - p), (s - p, s - p)], fill=col, width=lw)

    else:
        # Fallback: nothing (label will be drawn separately)
        pass


# ── PIL ↔ numpy helpers ───────────────────────────────────────────────────────

def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Convert RGBA PIL image to BGR numpy (OpenCV)."""
    arr = np.array(pil_img.convert("RGB"))
    return arr[:, :, ::-1]   # RGB → BGR


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert BGR numpy to RGB PIL Image."""
    return Image.fromarray(arr[:, :, ::-1])


def composite_rgba(base: Image.Image, overlay: Image.Image, xy=(0, 0)):
    """Alpha-composite overlay onto base at position xy."""
    if overlay.mode != "RGBA":
        overlay = overlay.convert("RGBA")
    base.paste(overlay, xy, overlay)
