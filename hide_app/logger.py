"""Event log: one CSV row per click, stroke, gesture or layout change.

A second file, CursorTraceLog, records sampled cursor positions for offline
replay analysis via analyze_prediction.py --replay.  Enable it by passing
trace=True (or --trace on the command line).
"""
import csv
import os
import time

COLUMNS = ["t_s", "participant", "condition", "layout", "event", "target", "source",
           "controls_on_screen", "hand_to_target_px", "predicted", "pred_hit", "hands_stable",
           "free_side", "dropouts", "layout_shifts"]

TRACE_COLUMNS = ["t_s", "participant", "source", "x", "y"]


class EventLog:
    def __init__(self, out_dir, participant):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"hide-log-{participant}-{time.strftime('%Y%m%d-%H%M%S')}.csv")
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS)
        self.w.writeheader()
        self.t0 = time.time()

    def write(self, **row):
        row.setdefault("t_s", f"{time.time() - self.t0:.3f}")
        self.w.writerow({k: row.get(k, "") for k in COLUMNS})
        self.f.flush()

    def close(self):
        self.f.close()


class CursorTraceLog:
    """Writes sampled (x, y, source) positions at most 20 Hz per source.

    Produces hide-cursor-<participant>-<timestamp>.csv alongside the event log.
    Feed these files to ``analyze_prediction.py --replay`` for offline accuracy
    measurement.
    """
    MIN_INTERVAL = 0.05  # 20 Hz max per source

    def __init__(self, out_dir, participant):
        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = os.path.join(out_dir, f"hide-cursor-{participant}-{stamp}.csv")
        self.participant = participant
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=TRACE_COLUMNS)
        self.w.writeheader()
        self.t0 = time.time()
        self._last = {}  # source -> last write time

    def write(self, x, y, source, now=None):
        if now is None:
            now = time.time()
        if now - self._last.get(source, -1) < self.MIN_INTERVAL:
            return
        self._last[source] = now
        self.w.writerow({
            "t_s": f"{now - self.t0:.3f}",
            "participant": self.participant,
            "source": source,
            "x": f"{x:.1f}",
            "y": f"{y:.1f}",
        })
        self.f.flush()

    def close(self):
        self.f.close()
