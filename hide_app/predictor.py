"""Idea 2: reach prediction.

TargetPredictor : from cursor velocity, which button is the user heading for? The predicted
                  button is enlarged (larger effective width W in Fitts' law).
lead_point      : where the hand will be shortly, so the palette opens where it is heading.
ReachDetector   : the palm growing in the image means the hand moves toward the camera/screen.
"""
import math
from collections import deque


class Kinematics:
    def __init__(self, alpha=0.4):
        self.alpha, self.pos, self.t, self.vel = alpha, None, None, (0.0, 0.0)

    def update(self, pos, now):
        if self.pos is not None and now > self.t:
            dt = now - self.t
            v = ((pos[0] - self.pos[0]) / dt, (pos[1] - self.pos[1]) / dt)
            a = self.alpha
            self.vel = (self.vel[0] * (1 - a) + v[0] * a, self.vel[1] * (1 - a) + v[1] * a)
        self.pos, self.t = pos, now

    @property
    def speed(self):
        return math.hypot(*self.vel)


class TargetPredictor:
    MIN_SPEED = 180        # px/s below this we make no prediction
    MIN_COS = 0.93         # about 21 degrees
    HORIZON = 0.8          # s: a target farther than speed*HORIZON is out of reach

    def __init__(self, n_stable=1, margin=0.0, min_speed=None):
        """
        n_stable : require the same candidate button for this many consecutive predict()
                   calls before committing.  1 = current behaviour (fire immediately).
        margin   : best candidate's cosine must beat second-best by at least this much;
                   0.0 = no margin check.
        min_speed: override MIN_SPEED threshold (pixels/s); None uses class default.
        """
        self.kin = Kinematics()
        self.n_stable = max(1, int(n_stable))
        self.margin = float(margin)
        self._eff_min_speed = float(min_speed) if min_speed is not None else self.MIN_SPEED
        self._candidate = None
        self._stable_n = 0

    def update(self, pos, now):
        self.kin.update(pos, now)

    def predict(self, buttons):
        """Return (button_id, confidence) or (None, 0.0)."""
        if self.kin.pos is None or self.kin.speed < self._eff_min_speed:
            self._candidate = None
            self._stable_n = 0
            return None, 0.0
        vx, vy = self.kin.vel
        sp = self.kin.speed

        # Collect all candidates above angular threshold
        cands = []
        for b in buttons:
            if b.kind == "static":
                continue
            cx, cy = b.centre
            dx, dy = cx - self.kin.pos[0], cy - self.kin.pos[1]
            dist = math.hypot(dx, dy)
            if dist < 20 or dist > sp * self.HORIZON + 60:
                continue
            cos = (vx * dx + vy * dy) / (sp * dist)
            if cos >= self.MIN_COS:
                cands.append((cos, dist, b.id))

        if not cands:
            self._candidate = None
            self._stable_n = 0
            return None, 0.0

        # Best: highest cosine, tie-break by closest distance
        cands.sort(key=lambda c: (-c[0], c[1]))
        best_cos, _, best_id = cands[0]

        # Margin check: best must beat second-best by at least self.margin
        if self.margin > 0.0 and len(cands) >= 2:
            if cands[0][0] - cands[1][0] < self.margin:
                self._candidate = None
                self._stable_n = 0
                return None, 0.0

        # Stability: same candidate for n_stable consecutive calls
        if best_id == self._candidate:
            self._stable_n += 1
        else:
            self._candidate = best_id
            self._stable_n = 1

        if self._stable_n >= self.n_stable:
            return best_id, best_cos
        return None, 0.0

    def lead_point(self, lead=0.25):
        x, y = self.kin.pos
        return x + self.kin.vel[0] * lead, y + self.kin.vel[1] * lead


class ReachDetector:
    """Fires when the palm size grows quickly (hand moving toward the camera)."""

    def __init__(self, rate=0.6, window=0.35):
        self.rate, self.window, self.hist = rate, window, deque()

    def update(self, palm, now):
        if palm is None:
            self.hist.clear()
            return False
        self.hist.append((now, palm))
        while self.hist and now - self.hist[0][0] > self.window:
            self.hist.popleft()
        if len(self.hist) < 3:
            return False
        dt = self.hist[-1][0] - self.hist[0][0]
        return dt > 0.1 and (self.hist[-1][1] - self.hist[0][1]) / self.hist[0][1] / dt > self.rate
