"""The HIDe application: hands + mouse -> adaptive drawing interface.

Conditions
  adaptive : hand COUNT drives the layout (0 min, 1 palette near hand, 2 full workspace)
  smart    : adaptive + idea 1 (mouse-hand vs free-hand roles) + idea 2 (reach prediction)
  static   : everything always visible
  manual   : the user opens/closes the full toolbar with T
"""
import json
import math
import os
import time

import cv2
import numpy as np

from . import config as C
from .canvas import Canvas
from .gestures import GestureTracker, OneEuroFilter, PinchFreezeBuffer, PinchState, magnetic_snap
from .hands import SimHands, WebcamHands
from .layout import (Button, build_layout, clamp, dock_position, mean_distance_to_essentials,
                     near_target)
from .logger import CursorTraceLog, EventLog
from .predictor import ReachDetector, TargetPredictor
from .roles import RoleEstimator
from .stability import StableCount
from .study import StudyRun, append_summary

WIN = "HIDe"


class App:
    def __init__(self, condition="smart", participant="P0", sim=False, cam=0, out="hide_out",
                 left_handed=False, trace_cursors=False):
        self.condition, self.participant, self.out = condition, participant, out
        self.hands = SimHands() if sim else WebcamHands(cam)
        self.sim = sim
        self.counter, self.roles = StableCount(), RoleEstimator()
        self.gestures, self.reach = GestureTracker(), ReachDetector()
        self.pred = {"mouse": TargetPredictor(), "gesture": TargetPredictor()}
        self.pinch = {}                                  # track id -> PinchState
        self.canvas = Canvas()
        self.tool, self.color, self.size = "brush", 5, 8
        self.layout, self.buttons = "min", []
        self.full_latched, self.manual_open = False, False
        self.mouse = (C.W // 2, C.H // 2)
        self.gcur = None                                 # smoothed gesture cursor (px)
        self.gdown = False
        self.anchor, self.follow = None, None
        self.still_since, self.prev_ref = 0.0, None
        self.shifts, self.infos, self.ids = 0, [], []
        self.tools_side, self.free_side = "left", ""
        self.expand_id, self.dock = None, False
        self.toast = ("", 0.0)
        self.study = None
        self.hand_pred = TargetPredictor()      # idea 2: where is the free hand heading?
        self.drag_src = None
        self.log = EventLog(out, participant)
        self.trace_log = CursorTraceLog(out, participant) if trace_cursors else None
        self.running = True
        self.debug = False                       # D key toggles the hand debug overlay
        self.dark  = False                       # K key toggles dark theme
        # Gesture cursor improvements
        self._eur_x = OneEuroFilter()            # One Euro filter, x axis
        self._eur_y = OneEuroFilter()            # One Euro filter, y axis
        self._freeze_buf = PinchFreezeBuffer()   # pre-pinch position history
        self.magnetic_target = None              # button id currently being snapped to
        self.gesture_draws = C.GESTURE_DRAWS    # G key: allow pinch to draw on canvas
        self.near_since = 0.0                    # when layout last entered "near"
        self.dwell = (None, 0.0)                 # (button_id, t_start) for active dwell
        self.dwell_done = None                   # button_id just activated by dwell/pinch
        self.dwell_progress = 0.0               # 0..1 fill progress for the UI ring
        self.click_fx = []                       # [(cx, cy, t_start)] expanding ring feedback
        self.btn_flash = {}                      # {button_id: expire_time}
        # Phase 1 state
        self._side_locked = False                # F1: panel sides fixed once full layout opens
        self._confirm = {}                       # F2: {button_id: confirm_expire_time}
        self.freeze_layout = False              # F5: F key freezes layout transitions
        self.legend = True                       # F4: L key toggles gesture legend
        # Phase 2 state
        self.left_handed = left_handed           # H key / --left flag
        self.recording_mode = False             # V key: clean demo view
        self._rec_caption = ("", 0.0)           # (text, expire_time) for recording caption
        self._calib_state = None                # None or {phase, t0, samples, open_ratio}
        self._load_calibration()
        # Phase 3 — feature 11: frequency-aware near palette
        self.tool_counts = {}                  # {tool_name: use_count}
        self._near_tools = list(C.NEAR_TOOLS)  # current top-4 for near palette
        self._load_tool_usage()
        # Phase 4 — feature 12: two-hand zoom
        self.zoom_enabled = False              # Y key
        self.zoom_scale = 1.0                  # 1.0–3.0
        self.zoom_offset = (0.0, 0.0)          # top-left of viewport in canvas img coords
        self._zoom_tracking = None             # {base_span, base_scale, base_offset} or None
        # Phase 4 — feature 13: voice feedback
        self._last_voice = ""                  # last recognised command name
        self._last_voice_t = 0.0               # time of last recognition
        self._voice_status = ""                # badge string set by VoiceListener
        self.voice_listener = None             # set by __main__ when --voice/--voice-open used

    # ------------------------------------------------------------- helpers
    def say(self, msg, secs=2.0):
        self.toast = (msg, time.time() + secs)

    def state(self):
        return {"color": self.color, "size": self.size, "tool": self.tool, "controls": len(self.buttons)}

    def is_smart(self):
        return self.condition == "smart"

    def log_event(self, event, target="", source="", dist="", predicted="", hit=""):
        self.log.write(participant=self.participant, condition=self.condition, layout=self.layout,
                       event=event, target=target, source=source, controls_on_screen=len(self.buttons),
                       hand_to_target_px=dist, predicted=predicted, pred_hit=hit,
                       hands_stable=self.counter.stable, free_side=self.free_side,
                       dropouts=self.counter.dropouts, layout_shifts=self.shifts)

    # ------------------------------------------------------------- pointer (mouse or gesture)
    def pointer_down(self, x, y, src, now):
        for b in self.buttons:
            if b.contains(x, y) and b.kind != "static":
                pid, conf = self.pred[src].predict(self.buttons)
                hit = "" if pid is None else int(pid == b.id)
                d = ""
                if self.infos:
                    hx, hy = self.infos[0].center
                    d = f"{math.dist(b.centre, (hx * C.W, hy * C.H)):.0f}"
                self.log_event("click", b.id, src, d, pid or "", hit)
                if self.study:
                    self.study.event("click", now, pid, hit == 1)
                self.press(b, now)
                if src == "gesture":
                    self.dwell_done = b.id
                return
        if src == "gesture" and not self.gesture_draws:
            return
        if self.in_canvas(x, y) and self.tool in C.LIVE_TOOLS:
            zx, zy = self._apply_zoom(x, y)
            if self.tool == "picker":
                self.pick(zx, zy)
            else:
                self.canvas.begin(zx, zy, self.tool, self.size, self.color)
                self.drag_src = src

    def pointer_move(self, x, y, src):
        if self.canvas.drag and self.drag_src == src:
            zx, zy = self._apply_zoom(x, y)
            self.canvas.move(zx, zy, self.tool, self.size, self.color)

    def pointer_up(self, src, now):
        if self.canvas.drag and self.drag_src == src:
            self.canvas.end()
            self.log_event("stroke", self.tool, src)
            if self.study:
                self.study.event("stroke", now)

    def in_canvas(self, x, y):
        return C.CANVAS[0] <= x <= C.CANVAS[2] and C.CANVAS[1] <= y <= C.CANVAS[3]

    def pick(self, x, y):
        px, py = self.canvas.local(x, y)
        px, py = clamp(px, 0, self.canvas.img.shape[1] - 1), clamp(py, 0, self.canvas.img.shape[0] - 1)
        px_col = self.canvas.img[py, px].astype(int)
        self.color = min(range(len(C.PALETTE)), key=lambda i: sum((a - b) ** 2 for a, b in zip(C.PALETTE[i], px_col)))

    def press(self, b, now):
        self.btn_flash[b.id] = now + 0.15       # 150 ms visual flash
        if b.kind == "tool":
            if b.value in C.LIVE_TOOLS:
                self.tool = b.value
                self.tool_counts[b.value] = self.tool_counts.get(b.value, 0) + 1
                self._update_near_tools()
            else:
                self.say(f"{b.value}: display only in this prototype")
        elif b.kind == "color":
            self.color = b.value
        elif b.kind == "size":
            self.size = clamp(self.size + b.value, 1, 60)
        elif b.kind == "action":
            if b.value == "undo":
                self.undo(now)
            elif b.value == "redo":
                self.canvas.redo()
            elif b.value in ("clear", "save"):
                if self._confirm.get(b.id, 0) > now:
                    self._confirm.pop(b.id, None)
                    if b.value == "clear":
                        self.canvas.clear()
                    else:
                        self.save()
                else:
                    self._confirm[b.id] = now + 2.0
                    self.say("click again to confirm")

    def undo(self, now):
        if self.canvas.undo() and self.study:
            self.study.event("undo", now)

    def save(self):
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, time.strftime("hide-%Y%m%d-%H%M%S.png"))
        cv2.imwrite(path, self.canvas.img)
        self.say(f"saved {path}")

    def on_mouse(self, event, x, y, flags, _):
        self.mouse = (x, y)
        now = time.time()
        if self.trace_log:
            self.trace_log.write(x, y, "mouse", now)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pointer_down(x, y, "mouse", now)
        elif event == cv2.EVENT_MOUSEMOVE:
            self.pointer_move(x, y, "mouse")
        elif event == cv2.EVENT_LBUTTONUP:
            self.pointer_up("mouse", now)

    def on_gesture(self, ev, now):
        caption = ""
        if ev == "fist":
            self.color = (self.color + 1) % len(C.PALETTE)
            self.say(f"fist: colour {C.PALETTE_NAMES[self.color]}")
            caption = f"fist: next colour"
        elif ev == "peace":
            self.tool = "brush" if self.tool == "eraser" else "eraser"
            self.say(f"peace: {self.tool}")
            caption = f"peace: {self.tool}"
        elif ev == "swipe_left":
            self.undo(now)
            self.say("swipe left: undo")
            caption = "swipe left: undo"
        elif ev == "swipe_right":
            self.canvas.redo()
            self.say("swipe right: redo")
            caption = "swipe right: redo"
        if caption:
            self._rec_caption = (caption, now + 1.5)
        self.log_event("gesture", ev, "gesture")

    # ------------------------------------------------------------- layout logic
    def layout_for(self):
        if self.condition == "static":
            return "full"
        if self.condition == "manual":
            return "full" if self.manual_open else "min"
        st = self.counter.stable
        if st == 2:
            self.full_latched = True            # two hands open the workspace...
        elif st == 0:
            self.full_latched = False           # ...only an empty camera view closes it
        return "full" if self.full_latched else "min" if st == 0 else "near"

    def free_hands(self):
        return [(i, h) for i, h in zip(self.ids, self.infos) if self.roles.role(i) == "free"]

    def near_position(self, now):
        """Top-left of the palette: follow the hand, then pin so it can be clicked."""
        if not self.infos:
            return self.anchor or (C.W // 2, C.H // 2)
        smart = self.is_smart()
        free = self.free_hands() if smart else []
        self.dock = False
        if smart and not free and self.infos:                       # only the mouse hand is visible
            self.dock = True
            return dock_position(self.infos[0].center[0] * C.W, left_handed=self.left_handed)
        src = free[0][1] if free else self.infos[0]
        ref = (src.center[0] * C.W, src.center[1] * C.H)
        if smart and self.hand_pred.kin.pos is not None:
            ref = self.hand_pred.lead_point(0.25)                  # open where the hand is heading
        tgt = near_target(ref, left_handed=self.left_handed)
        self.follow = tgt if self.follow is None else (self.follow[0] + (tgt[0] - self.follow[0]) * 0.25,
                                                       self.follow[1] + (tgt[1] - self.follow[1]) * 0.25)
        speed = math.dist(ref, self.prev_ref) if self.prev_ref else 99
        self.prev_ref = ref
        if speed > 4:
            self.still_since = now
        cur = [self.mouse] + ([self.gcur] if self.gcur else [])
        over = any(self.anchor and self.anchor[0] - 20 <= c[0] <= self.anchor[0] + C.PAL_W + 20
                   and self.anchor[1] - 20 <= c[1] <= self.anchor[1] + C.PAL_H + 20 for c in cur)
        if self.anchor is None:
            if (now - self.still_since > C.PIN_STILL_S or
                    now - self.near_since > C.PIN_AFTER_S):
                self.anchor = self.follow
        else:
            far = math.dist(ref, (self.anchor[0] + C.PAL_W / 2, self.anchor[1] + C.PAL_H / 2)) > C.UNPIN_DIST
            if far and not over:
                self.anchor, self.still_since = None, now
        return self.anchor or self.follow

    # ------------------------------------------------------------- one frame
    def step(self, now):
        mouse_norm = (self.mouse[0] / C.W, self.mouse[1] / C.H)
        self.infos = self.hands.read(now, mouse_norm)
        centers = [(h.center[0] * C.W, h.center[1] * C.H) for h in self.infos]
        self.ids = self.roles.update(now, self.mouse, centers)
        raw = len(self.infos)
        if self.infos and self.is_smart():
            free = self.free_hands()
            ref = free[0][1].center if free else self.infos[0].center
            self.hand_pred.update((ref[0] * C.W, ref[1] * C.H), now)
        # idea 2: a reach toward the screen skips the enter delay
        if self.is_smart() and self.reach.update(self.infos[0].palm_size if self.infos else None, now) \
                and self.counter.stable == 0 and self.condition != "static":
            self.counter.force(1)
        self.counter.update(raw, now)
        if self._calib_state is not None:
            self._run_calibration(now)
        self.update_gesture_pointer(now)
        self.update_zoom(now)
        # gesture shortcuts from the first free (or any) hand
        src = (self.free_hands() or list(zip(self.ids, self.infos)) or [(None, None)])[0][1]
        ev = self.gestures.update(src.pose if src else None, src.center[0] if src else None, now)
        if ev:
            self.on_gesture(ev, now)
        new = self.layout_for()
        if self.freeze_layout:
            new = self.layout          # freeze: ignore layout changes
        if new != self.layout:
            self.shifts += 1
            if self.study:
                self.study.shifts += 1
            self.layout = new
            self.log_event("layout", new)
            self.anchor, self.follow = None, None
            self._side_locked = False  # unlock side when layout changes
            if new == "near":
                self.near_since = now
        # layout parameters
        free = self.free_hands() if self.is_smart() else []
        self.free_side = ""
        if not self._side_locked:
            self.tools_side = "right" if self.left_handed else "left"
        if self.is_smart() and self.layout == "full":
            if not self._side_locked:
                if free:
                    self.free_side = "left" if free[0][1].center[0] < 0.5 else "right"
                else:
                    mouse_hands = [h for i, h in zip(self.ids, self.infos) if self.roles.role(i) == "mouse"]
                    if mouse_hands:
                        self.free_side = "left" if mouse_hands[0].center[0] > 0.5 else "right"
                default_side = "right" if self.left_handed else "left"
                # Left-handed mode uses the fixed default; role detection drives normal mode
                self.tools_side = default_side if self.left_handed else (self.free_side or default_side)
                self._side_locked = True   # lock after first full-layout computation
            else:
                if free:
                    self.free_side = "left" if free[0][1].center[0] < 0.5 else "right"
                elif self.infos:
                    mouse_hands = [h for i, h in zip(self.ids, self.infos) if self.roles.role(i) == "mouse"]
                    if mouse_hands:
                        self.free_side = "left" if mouse_hands[0].center[0] > 0.5 else "right"
        if self.layout == "near":
            near_xy = self.anchor if self.freeze_layout else self.near_position(now)
        else:
            near_xy = None
            if not self.freeze_layout:
                self.anchor, self.follow = None, None
        # idea 2: predicted target grows
        self.expand_id = None
        if self.is_smart():
            base = build_layout(self.layout, near_xy, self.tools_side,
                                near_tools=self._near_tools)
            best, bc = None, 0.0
            for s in ("mouse", "gesture"):
                pid, conf = self.pred[s].predict(base)
                if pid and conf > bc:
                    best, bc = pid, conf
            self.expand_id = best
        self.buttons = build_layout(self.layout, near_xy, self.tools_side, self.expand_id,
                                    near_tools=self._near_tools)
        if self.study:
            self.study.check(self.state(), now)
            if self.study.done:
                self.finish_study()
        self.pred["mouse"].update(self.mouse, now)
        # Clean up expired feedback state
        self.click_fx = [(x, y, t) for x, y, t in self.click_fx if now - t < 0.40]
        self.btn_flash = {k: v for k, v in self.btn_flash.items() if v > now}
        self._confirm = {k: v for k, v in self._confirm.items() if v > now}

    def update_gesture_pointer(self, now):
        free = self.free_hands()
        if self.condition == "static" or not self.infos or not free or self.layout == "min":
            if self.gdown:
                self.gdown = False
                self.pointer_up("gesture", now)
            self.gcur = None
            self.magnetic_target = None
            self._eur_x.reset()
            self._eur_y.reset()
            self.dwell = (None, 0.0)
            self.dwell_done = None
            self.dwell_progress = 0.0
            return
        if len(free) >= 2:                          # two free hands: left one points, right one clicks
            free.sort(key=lambda t: t[1].center[0])
            pointer, clicker = free[0][1].tip, free[1]
        else:
            pointer, clicker = free[0][1].knuckle, free[0]
        # a. One Euro filter replaces fixed 0.4 smoothing
        raw_x = pointer[0] * C.W
        raw_y = pointer[1] * C.H
        fx = self._eur_x.filter(raw_x, now)
        fy = self._eur_y.filter(raw_y, now)
        # b. Magnetic snap: pull cursor toward nearest button within 40 px
        (fx, fy), self.magnetic_target = magnetic_snap((fx, fy), self.buttons)
        # d. Pinch freeze: record history before pinch starts
        self._freeze_buf.update((fx, fy), now)
        self.gcur = (fx, fy)
        if self.trace_log:
            self.trace_log.write(fx, fy, "gesture", now)
        self.pred["gesture"].update(self.gcur, now)
        self.update_dwell(now)
        st = self.pinch.setdefault(clicker[0], PinchState())
        was_down = self.gdown
        down = st.update(clicker[1].pinch_ratio)
        if down and not was_down:
            # d. Use position from ~100 ms before pinch to avoid hand-close drift
            frozen = self._freeze_buf.frozen(now)
            click_pos = frozen if frozen is not None else self.gcur
            self.pointer_down(click_pos[0], click_pos[1], "gesture", now)
            # e. Expanding ring feedback at the click point
            self.click_fx.append((click_pos[0], click_pos[1], now))
        elif down and was_down:
            self.pointer_move(self.gcur[0], self.gcur[1], "gesture")
        elif not down and was_down:
            self.pointer_up("gesture", now)
        self.gdown = down

    def update_dwell(self, now):
        hov = next((b for b in self.buttons if b.contains(*self.gcur) and b.kind != "static"), None)
        hid = hov.id if hov else None
        if hid != self.dwell[0]:
            self.dwell = (hid, now)
            if hid != self.dwell_done:
                self.dwell_done = None
            self.dwell_progress = 0.0
        elif hid is not None and hid != self.dwell_done:
            self.dwell_progress = min(1.0, (now - self.dwell[1]) / C.DWELL_S)
            if self.dwell_progress >= 1.0:
                self.pointer_down(self.gcur[0], self.gcur[1], "gesture", now)
                self.pointer_up("gesture", now)
                self.dwell_done, self.dwell_progress = hid, 0.0

    # ------------------------------------------------------------- calibration
    def _run_calibration(self, now):
        calib = self._calib_state
        if calib["t0"] is None:
            calib["t0"] = now      # start timer on first step() call
        phase = calib["phase"]
        duration = 3.0 if phase == "open" else 2.0
        for h in self.infos:
            calib["samples"].append(h.pinch_ratio)
        if now - calib["t0"] >= duration:
            if not calib["samples"]:
                self.say("No hand detected — calibration cancelled")
                self._calib_state = None
                return
            mean_r = sum(calib["samples"]) / len(calib["samples"])
            if phase == "open":
                calib["open_ratio"] = mean_r
                calib["phase"] = "pinch"
                calib["t0"] = now
                calib["samples"] = []
                self.say("Now make a relaxed pinch...", 2.5)
            else:
                calib["pinch_ratio"] = mean_r
                o, p = calib["open_ratio"], mean_r
                if p < o:
                    # ON closer to pinch side, OFF closer to open side
                    new_on = 0.3 * o + 0.7 * p
                    new_off = 0.6 * o + 0.4 * p
                    C.PINCH_ON, C.PINCH_OFF = new_on, new_off
                    self._save_calibration(o, p)
                    self.say(f"Calibrated ON={new_on:.2f} OFF={new_off:.2f}")
                else:
                    self.say("Calibration failed: pinch ratio not smaller than open")
                self._calib_state = None

    def _save_calibration(self, open_ratio, pinch_ratio):
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, "calibration.json")
        data = {"PINCH_ON": C.PINCH_ON, "PINCH_OFF": C.PINCH_OFF,
                "open_ratio": open_ratio, "pinch_ratio": pinch_ratio}
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        except OSError:
            pass

    def _load_calibration(self):
        path = os.path.join(self.out, "calibration.json")
        try:
            with open(path) as f:
                data = json.load(f)
            on = float(data.get("PINCH_ON", C.PINCH_ON))
            off = float(data.get("PINCH_OFF", C.PINCH_OFF))
            if 0 < on < off < 1:
                C.PINCH_ON, C.PINCH_OFF = on, off
        except (OSError, ValueError, KeyError):
            pass

    # ------------------------------------------------------------- zoom (feature 12)
    def _apply_zoom(self, sx, sy):
        """Return 'fake' screen coords so canvas.local() yields the zoomed canvas position."""
        if self.zoom_scale <= 1.0:
            return sx, sy
        CX0, CY0, CX1, CY1 = C.CANVAS
        CW, CH = CX1 - CX0, CY1 - CY0
        img_h, img_w = self.canvas.img.shape[:2]
        ox, oy = self.zoom_offset
        vw, vh = img_w / self.zoom_scale, img_h / self.zoom_scale
        cx = (sx - CX0) / CW * vw + ox
        cy = (sy - CY0) / CH * vh + oy
        return cx + CX0, cy + CY0

    def update_zoom(self, now):
        """Scale the canvas viewport when both hands pinch and move apart."""
        if not self.zoom_enabled or len(self.infos) < 2:
            self._zoom_tracking = None
            return
        threshold = C.PINCH_ON * 1.3
        if not all(h.pinch_ratio < threshold for h in self.infos):
            self._zoom_tracking = None
            return
        h0, h1 = self.infos[0], self.infos[1]
        p0 = (h0.center[0] * C.W, h0.center[1] * C.H)
        p1 = (h1.center[0] * C.W, h1.center[1] * C.H)
        span = math.dist(p0, p1)
        if span < 50:
            self._zoom_tracking = None
            return
        if self._zoom_tracking is None:
            self._zoom_tracking = {"base_span": span, "base_scale": self.zoom_scale,
                                   "base_offset": self.zoom_offset}
            return
        t = self._zoom_tracking
        new_scale = clamp(t["base_scale"] * span / t["base_span"], 1.0, 3.0)
        if abs(new_scale - self.zoom_scale) < 0.005:
            return
        # Anchor viewport on the midpoint between hands
        mid_sx = (p0[0] + p1[0]) / 2 - C.CANVAS[0]
        mid_sy = (p0[1] + p1[1]) / 2 - C.CANVAS[1]
        CW, CH = C.CANVAS[2] - C.CANVAS[0], C.CANVAS[3] - C.CANVAS[1]
        img_h, img_w = self.canvas.img.shape[:2]
        base_ox, base_oy = t["base_offset"]
        base_vw = img_w / t["base_scale"]
        base_vh = img_h / t["base_scale"]
        mid_cx = mid_sx / CW * base_vw + base_ox
        mid_cy = mid_sy / CH * base_vh + base_oy
        new_vw = img_w / new_scale
        new_vh = img_h / new_scale
        new_ox = clamp(mid_cx - mid_sx / CW * new_vw, 0.0, max(0.0, img_w - new_vw))
        new_oy = clamp(mid_cy - mid_sy / CH * new_vh, 0.0, max(0.0, img_h - new_vh))
        self.zoom_scale = new_scale
        self.zoom_offset = (new_ox, new_oy)

    # ------------------------------------------------------------- tool usage (feature 11)
    def _update_near_tools(self):
        """Re-rank the near palette based on usage counts (hysteresis: needs ≥2 lead)."""
        order = {t: i for i, t in enumerate(C.NEAR_TOOLS)}
        scored = sorted(C.LIVE_TOOLS,
                        key=lambda t: (-self.tool_counts.get(t, 0), order.get(t, 999)))
        new_top4 = scored[:4]
        if set(new_top4) == set(self._near_tools):
            return
        entering = set(new_top4) - set(self._near_tools)
        leaving  = set(self._near_tools) - set(new_top4)
        if leaving:
            leaving_min = min(self.tool_counts.get(t, 0) for t in leaving)
            if not any(self.tool_counts.get(t, 0) >= leaving_min + 2 for t in entering):
                return  # change not significant enough yet
        self._near_tools = new_top4
        self._save_tool_usage()

    def _load_tool_usage(self):
        path = os.path.join(self.out, "tool-usage.json")
        try:
            with open(path) as f:
                data = json.load(f)
            self.tool_counts = {k: int(v) for k, v in data.get("counts", {}).items()}
            saved = data.get("near_tools", [])
            if len(saved) == 4 and all(t in C.LIVE_TOOLS for t in saved):
                self._near_tools = saved
        except (OSError, ValueError, KeyError):
            pass

    def _save_tool_usage(self):
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, "tool-usage.json")
        try:
            with open(path, "w") as f:
                json.dump({"counts": self.tool_counts, "near_tools": self._near_tools},
                          f, indent=2)
        except OSError:
            pass

    # ------------------------------------------------------------- study
    def start_study(self):
        if self.study:
            return
        self.tool, self.color, self.size = "brush", 5, 8
        self.canvas.reset()
        self.manual_open = False
        self.study = StudyRun(self.participant, self.condition, time.time())
        self.say("Study run started", 3.0)
        self.log_event("study_start")

    def finish_study(self):
        row = self.study.summary()
        path = append_summary(self.out, row)
        self.say(f"Run finished in {row['total_s']} s", 4.0)
        self.log_event("study_end", row["total_s"])
        self.study = None
        print("Summary row appended to", path)

    def set_condition(self, c):
        if self.study:
            self.say("Finish the run before changing condition")
            return
        self.condition, self.manual_open = c, False
        self.anchor = self.follow = None
        self.say(f"condition: {c}")
        self.log_event("condition", c)

    # ------------------------------------------------------------- keys
    def on_key(self, k):
        ch = chr(k).lower() if 0 < k < 256 else ""
        if k == 27 or ch == "q":
            self.running = False
        elif ch in "1234":
            self.set_condition(C.CONDITIONS["1234".index(ch)])
        elif ch == "t" and self.condition == "manual":
            self.manual_open = not self.manual_open
            self.log_event("toggle", "open" if self.manual_open else "close")
        elif ch == "z":
            self.undo(time.time())
        elif ch == "c":
            self.canvas.clear()
        elif ch == "s":
            self.save()
        elif ch == "r":
            self.start_study()
        elif ch == "d":
            self.debug = not self.debug
        elif ch == "g":
            self.gesture_draws = not self.gesture_draws
            self.say("pinch draws on canvas" if self.gesture_draws
                     else "pinch only clicks buttons (mouse draws)")
        elif ch == "x" and self.layout == "full":
            self.tools_side = "right" if self.tools_side == "left" else "left"
            self.free_side = "right" if self.tools_side == "left" else "left"
            self.shifts += 1
            self.log_event("swap_sides", self.tools_side)
            self.say(f"tools: {self.tools_side}")
        elif ch == "f":
            self.freeze_layout = not self.freeze_layout
            self.log_event("freeze", "on" if self.freeze_layout else "off")
            self.say(f"layout {'frozen' if self.freeze_layout else 'unfrozen'}")
        elif ch == "l":
            self.legend = not self.legend
        elif ch == "k":
            if self._calib_state is None:
                self._calib_state = {"phase": "open", "t0": None, "samples": []}
                self.say("Calibration: hold open hand...", 3.0)
            else:
                self._calib_state = None
                self.say("Calibration cancelled")
        elif ch == "h":
            self.left_handed = not self.left_handed
            self._side_locked = False         # recompute panel side
            self.say(f"left-handed: {'on' if self.left_handed else 'off'}")
        elif ch == "v":
            self.recording_mode = not self.recording_mode
            self.say(f"recording view: {'on' if self.recording_mode else 'off'}")
        elif ch == "y":
            self.zoom_enabled = not self.zoom_enabled
            if not self.zoom_enabled:
                self.zoom_scale = 1.0
                self.zoom_offset = (0.0, 0.0)
                self._zoom_tracking = None
            self.say(f"zoom: {'on (pinch both hands to zoom)' if self.zoom_enabled else 'off'}")
        elif ch == "b":
            vl = self.voice_listener
            if vl is not None and vl.ptt:
                vl.toggle_ptt()
        elif self.sim:
            h = self.hands
            if ch == "=":
                h.count = min(2, h.count + 1)
            elif ch == "-":
                h.count = max(0, h.count - 1)
            elif ch == "m":
                h.mouse_only = not h.mouse_only
            elif ch == "p":
                h.pinch = not h.pinch
            elif ch in "wasd":
                h.move_free({"a": -0.04, "d": 0.04}.get(ch, 0), {"w": -0.04, "s": 0.04}.get(ch, 0))

    # ------------------------------------------------------------- render + loop
    def run(self):
        from .ui import render
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        while self.running:
            self.step(time.time())
            cv2.imshow(WIN, render(self))
            self.on_key(cv2.waitKey(1) & 0xFF)
        self.hands.close()
        self.log.close()
        if self.trace_log:
            self.trace_log.close()
            print("Cursor trace written to", self.trace_log.path)
        cv2.destroyAllWindows()
        print("Log written to", self.log.path)
