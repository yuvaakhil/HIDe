"""Idea 1: which visible hand is on the mouse, and which is free?

The mouse hand moves together with the cursor. For every tracked hand we correlate its
motion over a short window with the mouse motion; the hand with the highest sustained
correlation is the mouse hand, any other hand is the free hand.
"""
import math
from collections import deque


class Track:
    def __init__(self, tid, pos, now):
        self.id, self.pos, self.seen = tid, pos, now
        self.hist = deque()
        self.score = 0.0


class RoleEstimator:
    WINDOW = 0.7          # seconds of motion compared
    MIN_MOUSE = 25        # px the mouse must travel in the window to be informative
    MIN_HAND = 12         # px the hand must travel
    TIMEOUT = 0.6         # drop a track unseen this long
    MATCH = 220           # px, frame-to-frame matching radius
    THRESH = 0.35         # minimum smoothed cosine to call a hand the mouse hand

    def __init__(self, window=None, use_vel=False, hysteresis=0.0):
        """
        window     : override WINDOW (seconds of history to compare).  None = class default.
        use_vel    : if True, correlate per-frame velocity vectors instead of cumulative
                     displacement over the window.  Tracks recent direction changes better.
        hysteresis : require this much improvement in score before switching the mouse_id
                     to a different track.  0.0 = switch whenever any track is better (default).
        """
        self.tracks = {}
        self.next_id = 1
        self.mouse_hist = deque()
        self.mouse_id = None
        self._window = float(window) if window is not None else self.WINDOW
        self._use_vel = bool(use_vel)
        self._hysteresis = float(hysteresis)

    # -- helpers
    @staticmethod
    def _disp(hist):
        return hist[-1][1] - hist[0][1], hist[-1][2] - hist[0][2]

    def _trim(self, hist, now):
        while hist and now - hist[0][0] > self._window:
            hist.popleft()

    def update(self, now, mouse_xy, points):
        """points: list of (x, y) in screen px. Returns a track id per point."""
        self.mouse_hist.append((now, mouse_xy[0], mouse_xy[1]))
        self._trim(self.mouse_hist, now)
        ids, used = [], set()
        for p in points:
            best, bd = None, self.MATCH
            for t in self.tracks.values():
                if t.id in used:
                    continue
                d = math.dist(p, t.pos)
                if d < bd:
                    best, bd = t, d
            if best is None:
                best = Track(self.next_id, p, now)
                self.next_id += 1
                self.tracks[best.id] = best
            used.add(best.id)
            best.pos, best.seen = p, now
            best.hist.append((now, p[0], p[1]))
            self._trim(best.hist, now)
            ids.append(best.id)
        for tid in [t.id for t in self.tracks.values() if now - t.seen > self.TIMEOUT]:
            del self.tracks[tid]
            if tid == self.mouse_id:
                self.mouse_id = None
        self._correlate()
        return ids

    def _correlate(self):
        if len(self.mouse_hist) < 3:
            return

        if self._use_vel and len(self.mouse_hist) >= 2:
            # Correlate most-recent step velocity vectors
            mx = self.mouse_hist[-1][1] - self.mouse_hist[-2][1]
            my = self.mouse_hist[-1][2] - self.mouse_hist[-2][2]
        else:
            mx, my = self._disp(self.mouse_hist)

        mm = math.hypot(mx, my)
        min_m = self.MIN_MOUSE / (self._window / 0.033) if self._use_vel else self.MIN_MOUSE

        if mm >= min_m:
            for t in self.tracks.values():
                if len(t.hist) < 3:
                    continue
                if self._use_vel and len(t.hist) >= 2:
                    hx = t.hist[-1][1] - t.hist[-2][1]
                    hy = t.hist[-1][2] - t.hist[-2][2]
                else:
                    hx, hy = self._disp(t.hist)
                hm = math.hypot(hx, hy)
                min_h = self.MIN_HAND / (self._window / 0.033) if self._use_vel else self.MIN_HAND
                if hm >= min_h:
                    cos = (mx * hx + my * hy) / (mm * hm)
                    t.score = 0.7 * t.score + 0.3 * cos
                else:
                    t.score *= 0.97

        best = max(self.tracks.values(), key=lambda t: t.score, default=None)
        if best is not None and best.score > self.THRESH:
            if self.mouse_id is None or best.id == self.mouse_id:
                self.mouse_id = best.id
            elif self._hysteresis > 0.0:
                current = self.tracks.get(self.mouse_id)
                current_score = current.score if current is not None else 0.0
                if best.score > current_score + self._hysteresis:
                    self.mouse_id = best.id
            else:
                self.mouse_id = best.id

    def role(self, tid):
        return "mouse" if tid == self.mouse_id else "free"
