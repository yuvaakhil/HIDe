"""Rendering with OpenCV."""
import time

import cv2
import numpy as np

from . import config as C
from .gestures import GestureTracker
from .layout import mean_distance_to_essentials

FONT = cv2.FONT_HERSHEY_SIMPLEX

LEGEND_LINES = [
    "fist: next colour",
    "peace: brush/eraser",
    "< swipe: undo",
    "swipe >: redo",
    "hold: click",
]


def text(img, s, xy, scale=0.45, col=C.MUTED, th=1):
    cv2.putText(img, s, xy, FONT, scale, col, th, cv2.LINE_AA)


def draw_button(img, b, app, hover):
    x0, y0, x1, y1 = [int(v) for v in b.rect]
    now = time.time()
    # Flash: treat as active while btn_flash entry is live
    flash = getattr(app, "btn_flash", {}).get(b.id, 0) > now
    active = ((b.kind == "tool" and b.value == app.tool) or
              (b.kind == "color" and b.value == app.color) or flash)
    predicted = b.id == app.expand_id
    magnetic = b.id == getattr(app, "magnetic_target", None) and not hover

    if b.kind == "color":
        cv2.rectangle(img, (x0, y0), (x1, y1), C.PALETTE[b.value], -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), C.ACCENT if active else C.LINE, 3 if active else 1)
    else:
        fill = C.ACCENT if active else (250, 244, 238)
        cv2.rectangle(img, (x0, y0), (x1, y1), fill, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), C.LINE, 1)
        dim = (b.kind == "tool" and b.value not in C.LIVE_TOOLS) or b.kind == "static"
        col = (255, 255, 255) if active else (180, 170, 160) if dim else C.INK
        sc = 0.42 if len(b.label) > 6 else 0.5
        (tw, th_h), _ = cv2.getTextSize(b.label, FONT, sc, 1)
        text(img, b.label, (x0 + (x1 - x0 - tw) // 2, y0 + (y1 - y0 + th_h) // 2), sc, col)
    if predicted:
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), C.PALETTE[0], 2)
    if hover:
        cv2.rectangle(img, (x0, y0), (x1, y1), C.PALETTE[2], 2)
    # Magnetic target: thicker teal border
    if magnetic:
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), C.ACCENT, 2)
    # Confirm pending: amber border (destructive action awaiting second click)
    confirm = getattr(app, "_confirm", {}).get(b.id, 0) > now
    if confirm:
        cv2.rectangle(img, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), C.PALETTE[2], 2)


def render(app):
    img = np.full((C.H, C.W, 3), C.BG, np.uint8)
    cv2.rectangle(img, (C.CANVAS[0] - 2, C.CANVAS[1] - 2), (C.CANVAS[2] + 2, C.CANVAS[3] + 2), C.LINE, 1)
    zoom = getattr(app, "zoom_scale", 1.0)
    if zoom > 1.0:
        ox, oy = app.zoom_offset
        ih, iw = app.canvas.img.shape[:2]
        vw = max(1, int(iw / zoom))
        vh = max(1, int(ih / zoom))
        ox, oy = max(0, min(int(ox), iw - vw)), max(0, min(int(oy), ih - vh))
        roi = app.canvas.img[oy:oy + vh, ox:ox + vw]
        cw, ch = C.CANVAS[2] - C.CANVAS[0], C.CANVAS[3] - C.CANVAS[1]
        img[C.CANVAS[1]:C.CANVAS[3], C.CANVAS[0]:C.CANVAS[2]] = cv2.resize(
            roi, (cw, ch), interpolation=cv2.INTER_LINEAR)
    else:
        img[C.CANVAS[1]:C.CANVAS[3], C.CANVAS[0]:C.CANVAS[2]] = app.canvas.img
    if app.layout == "full":
        for x0 in (0, C.W - C.PANEL_W):
            cv2.rectangle(img, (x0, 0), (x0 + C.PANEL_W, C.H), C.PANEL, -1)
        cv2.line(img, (C.PANEL_W, 0), (C.PANEL_W, C.H), C.LINE, 1)
        cv2.line(img, (C.W - C.PANEL_W, 0), (C.W - C.PANEL_W, C.H), C.LINE, 1)
        if app.free_side:
            tx = 8 if app.tools_side == "left" else C.W - C.PANEL_W + 8
            text(img, "free-hand side", (tx, 24), 0.4, C.PALETTE[0])
    cur = app.gcur
    for b in app.buttons:
        hover = cur is not None and b.contains(*cur) and b.kind != "static"
        draw_button(img, b, app, hover)

    if app.layout == "min":
        msg = {"manual": "Press T to open the toolbar"}.get(app.condition, "Bring a hand into view to open your tools")
        if app.condition != "static":
            text(img, msg, (C.CANVAS[0], C.H - 24), 0.55)
    for i, h in zip(app.ids, app.infos):
        role = app.roles.role(i)
        p = (int(h.center[0] * C.W), int(h.center[1] * C.H))
        cv2.circle(img, p, 24, C.PALETTE[0] if role == "free" else C.PALETTE[4], 2, cv2.LINE_AA)
        if app.is_smart():
            text(img, f"{role} hand", (p[0] - 34, p[1] + 42), 0.45, C.INK)
        # Debug overlay per hand
        if getattr(app, "debug", False):
            pose_str = str(h.pose) if h.pose else "none"
            text(img, f"pinch:{h.pinch_ratio:.3f}", (p[0] - 38, p[1] - 32), 0.42, C.PALETTE[2])
            text(img, f"pose:{pose_str}",           (p[0] - 38, p[1] - 18), 0.42, C.PALETTE[2])

    rec = getattr(app, "recording_mode", False)
    cursor_r = 16 if rec else 10
    cursor_r_down = 10 if rec else 6
    if cur is not None:
        c = (int(cur[0]), int(cur[1]))
        cv2.circle(img, c, cursor_r if not app.gdown else cursor_r_down,
                   C.ACCENT, 2 if not app.gdown else -1, cv2.LINE_AA)
        dp = getattr(app, "dwell_progress", 0.0)
        if dp > 0:
            sweep = int(360 * dp)
            cv2.ellipse(img, c, (22 if rec else 18, 22 if rec else 18), -90, 0, sweep,
                        C.PALETTE[0], 3 if rec else 2, cv2.LINE_AA)

    # ── Click feedback: expanding rings ──────────────────────────────────────
    now = time.time()
    for fx, fy, t0 in getattr(app, "click_fx", []):
        t = min(1.0, (now - t0) / 0.35)
        r = max(1, int(8 + t * 22))
        # Fade ACCENT toward BG to simulate transparency (OpenCV has no alpha)
        col = tuple(int(C.ACCENT[i] + (C.BG[i] - C.ACCENT[i]) * t) for i in range(3))
        cv2.circle(img, (int(fx), int(fy)), r, col, 2, cv2.LINE_AA)

    # ── Gesture legend ────────────────────────────────────────────────────────
    if getattr(app, "legend", False):
        if app.layout == "near" and app.anchor is not None:
            lx = int(app.anchor[0])
            ly = int(app.anchor[1]) + C.PAL_H
            leg_h = len(LEGEND_LINES) * 13 + 8
            cv2.rectangle(img, (lx, ly), (lx + C.PAL_W, ly + leg_h), C.PANEL, -1)
            cv2.rectangle(img, (lx, ly), (lx + C.PAL_W, ly + leg_h), C.LINE, 1)
            for i, line in enumerate(LEGEND_LINES):
                text(img, line, (lx + 6, ly + 4 + i * 13), 0.38, C.MUTED)
        elif app.layout == "full":
            tx0 = 0 if app.tools_side == "left" else C.W - C.PANEL_W
            ly = C.H - len(LEGEND_LINES) * 13 - 10
            cv2.line(img, (tx0 + 10, ly - 2), (tx0 + C.PANEL_W - 10, ly - 2), C.LINE, 1)
            for i, line in enumerate(LEGEND_LINES):
                text(img, line, (tx0 + 6, ly + i * 13), 0.38, C.MUTED)

    # ── Status badge ──────────────────────────────────────────────────────────
    bx = C.CANVAS[2] - 210
    by = C.CANVAS[1] + 6
    tracking_lost = not app.infos and app.counter.stable > 0
    badge_parts = []
    if getattr(app, "freeze_layout", False):
        badge_parts.append(("FROZEN", C.PALETTE[2]))
    zoom_sc = getattr(app, "zoom_scale", 1.0)
    if getattr(app, "zoom_enabled", False):
        badge_parts.append((f"ZOOM {zoom_sc:.1f}x", C.PALETTE[0]))
    if tracking_lost:
        badge_parts.append(("tracking lost", C.MUTED))
    else:
        hand_n = len(app.infos)
        label = f"hands:{hand_n}"
        if app.is_smart() and app.infos and app.ids:
            roles_str = " ".join(app.roles.role(i)[0] for i in app.ids)
            label += f" [{roles_str}]"
        badge_parts.append((label, C.INK))
    vs = getattr(app, "_voice_status", "")
    if vs:
        vs_col = C.PALETTE[3] if "listening" in vs else C.MUTED
        badge_parts.append((vs, vs_col))
    lv = getattr(app, "_last_voice", "")
    lv_t = getattr(app, "_last_voice_t", 0.0)
    if lv and time.time() - lv_t < 2.0:
        badge_parts.append((f"heard: {lv}", C.PALETTE[3]))
    for i, (msg, col) in enumerate(badge_parts):
        text(img, msg, (bx, by + i * 14), 0.4, col)

    frame = getattr(app.hands, "frame", None)
    if frame is not None:
        img[C.H - 160:C.H - 10, C.W - 210:C.W - 10] = cv2.resize(frame, (200, 150))
    pos = app.infos[0].center if app.infos else None
    d = mean_distance_to_essentials(app.buttons, (pos[0] * C.W, pos[1] * C.H), C.ESSENTIAL) if pos else None
    pid = app.expand_id or "-"
    hud = [f"condition: {app.condition}   participant: {app.participant}",
           f"hands raw/stable: {len(app.infos)}/{app.counter.stable}   layout: {app.layout}   controls: {len(app.buttons)}",
           f"hand->essentials: {'n/a' if d is None else f'{d:.0f}px'}   predicted target: {pid}",
           f"dropouts absorbed: {app.counter.dropouts}   layout shifts: {app.shifts}"]
    if not getattr(app, "gesture_draws", False):
        hud.append("pinch: clicks only  (G to let it draw)")
    if getattr(app, "zoom_enabled", False):
        hud.append(f"zoom: {getattr(app, 'zoom_scale', 1.0):.2f}x  (Y to toggle, pinch both hands)")
    if not rec:                                 # recording mode hides the debug HUD
        x0 = C.PANEL_W + 14 if app.layout == "full" else 14
        for i, line in enumerate(hud):
            text(img, line, (x0, C.H - 18 * len(hud) - 4 + i * 18), 0.42)
    if app.counter.pending is not None:
        cv2.rectangle(img, (0, 0), (int(C.W * app.counter.progress(time.time())), 4), C.PALETTE[0], -1)
    if time.time() < app.toast[1]:
        text(img, app.toast[0], (C.CANVAS[0], 62), 0.5, C.INK)
    if app.study:
        s = app.study
        text(img, f"Task {s.idx + 1}/6: {s.label}   {time.time() - s.t0:.1f}s", (C.CANVAS[0], 40), 0.6, C.ACCENT, 2)
    # Debug threshold line
    if getattr(app, "debug", False):
        text(img, (f"[D] PINCH_ON={C.PINCH_ON:.3f}  PINCH_OFF={C.PINCH_OFF:.3f}"
                   f"  SWIPE_DIST={GestureTracker.SWIPE_DIST:.2f}"
                   f"  SWIPE_WIN={GestureTracker.SWIPE_WIN:.2f}"),
             (14, 20), 0.42, C.PALETTE[2])
    # Recording mode: gesture caption at bottom centre of canvas
    if rec:
        caption, exp = getattr(app, "_rec_caption", ("", 0.0))
        if time.time() < exp and caption:
            (tw, th_h), _ = cv2.getTextSize(caption, FONT, 0.65, 2)
            cx = (C.CANVAS[0] + C.CANVAS[2]) // 2 - tw // 2
            text(img, caption, (cx, C.CANVAS[3] - 20), 0.65, C.INK, 2)
    # Calibration overlay
    calib = getattr(app, "_calib_state", None)
    if calib is not None:
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (C.W, C.H), (240, 236, 230), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
        phase = calib["phase"]
        total = 3.0 if phase == "open" else 2.0
        elapsed = min(1.0, (time.time() - calib["t0"]) / total)
        msg = "Hold an OPEN hand to the camera" if phase == "open" else "Now make a relaxed PINCH"
        (tw, _), _ = cv2.getTextSize(msg, FONT, 0.75, 2)
        text(img, msg, (C.W // 2 - tw // 2, C.H // 2 - 30), 0.75, C.INK, 2)
        bar_x0, bar_x1 = 150, C.W - 150
        cv2.rectangle(img, (bar_x0, C.H // 2 + 10), (bar_x1, C.H // 2 + 28), C.LINE, 1)
        cv2.rectangle(img, (bar_x0, C.H // 2 + 10),
                      (bar_x0 + int(elapsed * (bar_x1 - bar_x0)), C.H // 2 + 28), C.ACCENT, -1)
        if app.infos:
            live = f"pinch ratio: {app.infos[0].pinch_ratio:.3f}"
            text(img, live, (C.W // 2 - 60, C.H // 2 + 50), 0.5, C.MUTED)
    return img
