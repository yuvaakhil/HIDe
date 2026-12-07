"""Hand description and gesture recognition from 21 MediaPipe landmarks.

Pointing   : index knuckle (one hand) or index tip (two free hands) moves the cursor.
Click      : thumb and index pinch (with hysteresis).
Shortcuts  : fist -> next colour, peace sign -> brush/eraser, swipe left/right -> undo/redo.
"""
import math
from collections import deque
from dataclasses import dataclass

from . import config as _conf
from .config import PINCH_OFF, PINCH_ON  # kept for backward-compat imports


@dataclass
class HandInfo:
    center: tuple          # palm centre, normalised 0..1, mirrored like the screen
    tip: tuple             # index fingertip
    knuckle: tuple         # index MCP joint (stable while pinching)
    palm_size: float       # wrist to middle MCP, normalised
    pinch_ratio: float     # thumb-index distance / palm size
    pose: object = None    # 'fist' | 'peace' | None


def _d(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def pinch_ratio(lm):
    return _d(lm[4], lm[8]) / (_d(lm[0], lm[9]) or 1e-6)


def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y - 0.02          # image y grows downward


def classify_pose(lm):
    """Static pose: 'fist', 'peace' or None. A pinch is never a pose (it is the click)."""
    if pinch_ratio(lm) < _conf.PINCH_ON:
        return None
    idx, mid = finger_up(lm, 8, 6), finger_up(lm, 12, 10)
    ring, pinky = finger_up(lm, 16, 14), finger_up(lm, 20, 18)
    if idx and mid and not ring and not pinky:
        return "peace"
    if not (idx or mid or ring or pinky) and all(lm[t].y > lm[p].y for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))):
        return "fist"
    return None


def describe_hand(lm, mirror=False):
    """Build a HandInfo. Set mirror=True if the landmarks come from an unflipped frame."""
    fx = (lambda v: 1 - v) if mirror else (lambda v: v)
    p = [lm[0], lm[5], lm[17]]
    return HandInfo(
        center=(fx(sum(q.x for q in p) / 3), sum(q.y for q in p) / 3),
        tip=(fx(lm[8].x), lm[8].y), knuckle=(fx(lm[5].x), lm[5].y),
        palm_size=_d(lm[0], lm[9]), pinch_ratio=pinch_ratio(lm), pose=classify_pose(lm))


class PinchState:
    """Pinch with hysteresis so the click does not chatter near the threshold.
    Reads PINCH_ON / PINCH_OFF from the config module so calibration updates
    take effect without recreating instances.
    """

    def __init__(self):
        self.down = False

    def update(self, ratio):
        if self.down and ratio > _conf.PINCH_OFF:
            self.down = False
        elif not self.down and ratio < _conf.PINCH_ON:
            self.down = True
        return self.down


class GestureTracker:
    """Turns poses and wrist motion into discrete events (fires on the rising edge)."""
    COOLDOWN = 0.8
    SWIPE_DIST = 0.22          # fraction of image width within SWIPE_WIN seconds
    SWIPE_WIN = 0.35

    def __init__(self):
        self.last_pose = None
        self.trail = []
        self.cool_until = 0.0

    def update(self, pose, wrist_x, now):
        ev = None
        if wrist_x is None:
            self.trail = []
        else:
            self.trail = [(t, x) for t, x in self.trail if now - t < self.SWIPE_WIN] + [(now, wrist_x)]
        if now >= self.cool_until:
            if pose and pose != self.last_pose:
                ev = pose
            elif pose is None and len(self.trail) > 3:
                dx = self.trail[-1][1] - self.trail[0][1]
                ev = "swipe_left" if dx < -self.SWIPE_DIST else "swipe_right" if dx > self.SWIPE_DIST else None
            if ev:
                self.cool_until = now + self.COOLDOWN
                self.trail = []
        self.last_pose = pose
        return ev


# ── One Euro Filter ───────────────────────────────────────────────────────────

def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptive low-pass filter for real-time cursor tracking.

    Low lag at high speeds, low jitter at low speeds.
    Parameters: min_cutoff (jitter/smoothness), beta (lag at speed), d_cutoff.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = None          # type: float | None
        self._dx: float = 0.0
        self._t = None          # type: float | None

    def filter(self, x: float, t: float) -> float:
        if self._t is None:
            self._x, self._t = x, t
            return x
        dt = max(1e-6, t - self._t)
        # Smooth derivative
        dx_raw = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx_raw + (1.0 - a_d) * self._dx
        # Adaptive cutoff → less lag when moving fast
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x

    def reset(self):
        self._x = None
        self._dx = 0.0
        self._t = None


# ── Pinch freeze buffer ───────────────────────────────────────────────────────

class PinchFreezeBuffer:
    """Short history of cursor positions so a click can use the pre-pinch location.

    When a pinch starts the hand closes, displacing the cursor slightly.
    frozen(t) returns the position from `delay` seconds before t, so the
    click lands where the user was pointing before they started closing.
    """

    def __init__(self, delay: float = 0.10, window: float = 0.25):
        self.delay = delay
        self.window = window
        self._hist: deque = deque()   # (t, x, y)

    def update(self, xy: tuple, t: float) -> None:
        self._hist.append((t, xy[0], xy[1]))
        while self._hist and t - self._hist[0][0] > self.window:
            self._hist.popleft()

    def frozen(self, t: float):
        """Return (x, y) from `delay` seconds before t, or None."""
        target = t - self.delay
        result = None
        for bt, bx, by in self._hist:
            if bt <= target:
                result = (bx, by)
            else:
                break
        return result


# ── Magnetic snap ─────────────────────────────────────────────────────────────

def magnetic_snap(pos: tuple, buttons, radius: float = 40.0):
    """Pull pos toward the nearest button centre within radius pixels.

    Returns (new_pos, button_id) where button_id is None if no snap occurred.
    The pull is proportional to proximity: 50 % pull at the button centre.
    """
    cx, cy = pos
    best_dist = radius
    best_btn = None
    for b in buttons:
        if b.kind == "static":
            continue
        d = math.hypot(b.centre[0] - cx, b.centre[1] - cy)
        if d < best_dist:
            best_dist = d
            best_btn = b
    if best_btn is None:
        return pos, None
    bx, by = best_btn.centre
    pull = (1.0 - best_dist / radius) * 0.5
    return ((cx + (bx - cx) * pull, cy + (by - cy) * pull), best_btn.id)
