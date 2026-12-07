"""A within-subject study run: six timed tasks per condition, summary CSV for analysis."""
import csv
import os
import time

TASKS = [
    ("Pick the coral colour", lambda s: s["color"] == 0),
    ("Paint one stroke", None),                       # completed by the 'stroke' event
    ("Set the brush size to 30 or more", lambda s: s["size"] >= 30),
    ("Select the eraser", lambda s: s["tool"] == "eraser"),
    ("Select the ellipse tool", lambda s: s["tool"] == "ellipse"),
    ("Undo once", None),                              # completed by the 'undo' event
]
EVENT_FOR_TASK = {1: "stroke", 5: "undo"}
SUMMARY_COLUMNS = (["participant", "condition", "total_s"] + [f"task{i + 1}_s" for i in range(len(TASKS))]
                   + ["layout_shifts", "mean_controls", "pred_hit_rate", "clicks"])


class StudyRun:
    def __init__(self, participant, condition, now=None):
        self.participant, self.condition = participant, condition
        self.t0 = self.last = now if now is not None else time.time()
        self.idx, self.times = 0, []
        self.shifts = 0
        self.ctl_sum = self.ctl_n = 0
        self.preds = self.hits = self.clicks = 0
        self.done = False

    @property
    def label(self):
        return TASKS[self.idx][0] if not self.done else "Run finished"

    def _complete(self, now):
        self.times.append(now - self.last)
        self.last = now
        self.idx += 1
        if self.idx >= len(TASKS):
            self.done = True

    def check(self, state, now):
        """Call each frame with a dict(color, size, tool). Completes state-based tasks."""
        self.ctl_sum += state.get("controls", 0)
        self.ctl_n += 1
        while not self.done and TASKS[self.idx][1] is not None and TASKS[self.idx][1](state):
            self._complete(now)

    def event(self, name, now, predicted=None, hit=None):
        if name == "click":
            self.clicks += 1
            if predicted:
                self.preds += 1
                self.hits += 1 if hit else 0
        if not self.done and EVENT_FOR_TASK.get(self.idx) == name:
            self._complete(now)

    def summary(self):
        row = {"participant": self.participant, "condition": self.condition,
               "total_s": f"{sum(self.times):.2f}", "layout_shifts": self.shifts,
               "mean_controls": f"{self.ctl_sum / max(1, self.ctl_n):.1f}",
               "pred_hit_rate": f"{self.hits / self.preds:.2f}" if self.preds else "",
               "clicks": self.clicks}
        for i in range(len(TASKS)):
            row[f"task{i + 1}_s"] = f"{self.times[i]:.2f}" if i < len(self.times) else ""
        return row


def append_summary(out_dir, row):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "study-summary.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return path
