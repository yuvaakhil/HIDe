"""Pure layout code: which buttons exist, and where. No OpenCV here, so it is easy to test."""
import math
from dataclasses import dataclass

from .config import (ALL_TOOLS, CANVAS, EXPAND_PX, H, NEAR_TOOLS, PALETTE, PANEL_W, PAL_H,
                     PAL_W, W)


@dataclass
class Button:
    id: str
    rect: tuple
    label: str = ""
    kind: str = "tool"       # tool | color | action | size | static
    value: object = None
    essential: str = ""      # which essential control this satisfies

    def contains(self, x, y):
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    @property
    def centre(self):
        x0, y0, x1, y1 = self.rect
        return ((x0 + x1) / 2, (y0 + y1) / 2)


def clamp(v, a, b):
    return max(a, min(b, v))


def near_target(hand_px, pinned_side_hint=None, left_handed=False):
    """Top-left of the palette placed beside a hand, kept on screen."""
    hx, hy = hand_px
    if left_handed:
        x = hx - 70 - PAL_W if hx - 70 - PAL_W > 10 else hx + 70
    else:
        x = hx + 70 if hx + 70 + PAL_W < W - 10 else hx - 70 - PAL_W
    return (clamp(x, 10, W - PAL_W - 10), clamp(hy - 60, 10, H - PAL_H - 10))


def dock_position(mouse_hand_x, left_handed=False):
    """Only the mouse hand is visible: dock on the opposite edge, where the free hand would be."""
    if left_handed:
        x = W - PAL_W - 14 if mouse_hand_x > W / 2 else 14
    else:
        x = 14 if mouse_hand_x > W / 2 else W - PAL_W - 14
    return (x, H // 2 - PAL_H // 2)


def _inflate(rect, m):
    return (rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m)


def build_layout(layout, near_xy=None, tools_side="left", expand_id=None, near_tools=None):
    """Return the visible buttons for 'min', 'near' or 'full'."""
    out = []
    if layout == "min":
        return out
    if layout == "near":
        px, py = int(near_xy[0]), int(near_xy[1])
        w, h, g = 44, 44, 6
        active_near_tools = near_tools if near_tools is not None else NEAR_TOOLS
        for i, t in enumerate(active_near_tools):
            x = px + g + i * (w + g)
            out.append(Button(t, (x, py + g, x + w, py + g + h), t, "tool", t,
                              essential="brush" if t == "brush" else "eraser" if t == "eraser" else ""))
        x = px + g + len(active_near_tools) * (w + g)
        out.append(Button("undo", (x, py + g, x + w, py + g + h), "undo", "action", "undo", "undo"))
        for i in range(6):
            x = px + g + i * (w + g)
            out.append(Button(f"color{i}", (x, py + 2 * g + h, x + w, py + 2 * g + h + 28), "", "color", i, "color"))
        out.append(Button("size-", (px + g, py + 3 * g + h + 28, px + g + 60, py + 3 * g + h + 60), "-", "size", -2, "size"))
        out.append(Button("size+", (px + g + 70, py + 3 * g + h + 28, px + g + 130, py + 3 * g + h + 60), "+", "size", 2, "size"))
        return _expand(out, expand_id)
    # full workspace: the tool panel sits on `tools_side`, the colour/layer panel opposite
    tx0 = 0 if tools_side == "left" else W - PANEL_W
    sx0 = W - PANEL_W if tools_side == "left" else 0
    for i, t in enumerate(ALL_TOOLS):
        col, row = i % 2, i // 2
        x, y = tx0 + 14 + col * 62, 80 + row * 56
        out.append(Button(t, (x, y, x + 52, y + 48), t, "tool", t,
                          essential="brush" if t == "brush" else "eraser" if t == "eraser" else ""))
    for j, (bid, lab) in enumerate([("undo", "undo"), ("redo", "redo"), ("clear", "clear"), ("save", "save")]):
        x, y = tx0 + 14 + (j % 2) * 62, 430 + (j // 2) * 50
        out.append(Button(bid, (x, y, x + 52, y + 40), lab, "action", bid, "undo" if bid == "undo" else ""))
    for i in range(len(PALETTE)):
        col, row = i % 2, i // 2
        x, y = sx0 + 14 + col * 62, 90 + row * 56
        out.append(Button(f"color{i}", (x, y, x + 52, y + 48), "", "color", i, "color"))
    out.append(Button("size-", (sx0 + 14, 340, sx0 + 74, 376), "size -", "size", -2, "size"))
    out.append(Button("size+", (sx0 + 80, 340, sx0 + 140, 376), "size +", "size", 2, "size"))
    for i, name in enumerate(["File", "Edit", "Image", "Layer", "Filter", "View"]):
        x = CANVAS[0] + i * 100
        out.append(Button(f"menu{i}", (x, 14, x + 92, 48), name, "static", None))
    for i, name in enumerate(["Layer: Color", "Layer: Sketch", "Layer: Paper"]):
        out.append(Button(f"layer{i}", (sx0 + 14, 400 + i * 40, sx0 + 140, 434 + i * 40), name, "static", None))
    return _expand(out, expand_id)


def _expand(buttons, expand_id):
    """Predicted target gets a larger effective width (Fitts' law, expanding targets)."""
    if expand_id:
        for b in buttons:
            if b.id == expand_id:
                b.rect = _inflate(b.rect, EXPAND_PX)
    return buttons


def mean_distance_to_essentials(buttons, pos, essentials):
    ds = []
    for e in essentials:
        c = [math.dist(b.centre, pos) for b in buttons if b.essential == e]
        if c:
            ds.append(min(c))
    return sum(ds) / len(ds) if ds else None
