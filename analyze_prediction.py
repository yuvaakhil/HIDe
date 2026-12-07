#!/usr/bin/env python3
"""Offline analysis of TargetPredictor accuracy from HIDe event logs.

Usage
-----
    python analyze_prediction.py                          # reads hide_out/
    python analyze_prediction.py --log-dir my_logs
    python analyze_prediction.py --replay                 # needs hide-cursor-*.csv

Columns used from hide-log-*.csv:
  event      -- "click" rows are examined
  predicted  -- the button id the predictor chose (empty = no prediction)
  pred_hit   -- "1" if the prediction matched the actual click target

For --replay, hide-cursor-<participant>-<timestamp>.csv files must exist in
the log directory.  Generate them by running the app with --trace.
"""
import argparse
import csv
import glob
import os
import sys


# ---------------------------------------------------------------------------
def load_csv_rows(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def prediction_stats(rows):
    clicks     = [r for r in rows if r.get("event") == "click"]
    with_pred  = [r for r in clicks if r.get("predicted", "").strip()]
    hits       = [r for r in with_pred if r.get("pred_hit", "").strip() == "1"]
    total      = len(clicks)
    return {
        "total_clicks":      total,
        "predicted_clicks":  len(with_pred),
        "coverage":          f"{len(with_pred) / total:.3f}" if total else "n/a",
        "hit_count":         len(hits),
        "hit_rate":          f"{len(hits) / len(with_pred):.3f}" if with_pred else "n/a",
        "mean_confidence":   "n/a",   # not stored in the event log
    }


def print_table(stats):
    print(f"{'Total clicks':<26}: {stats['total_clicks']}")
    print(f"{'Clicks with prediction':<26}: {stats['predicted_clicks']}"
          f"  (coverage {stats['coverage']})")
    print(f"{'Prediction hits':<26}: {stats['hit_count']}"
          f"  (hit rate {stats['hit_rate']})")
    print(f"{'Mean confidence':<26}: {stats['mean_confidence']}")


# ---------------------------------------------------------------------------
def replay_traces(log_dir):
    """Feed cursor trace CSVs through TargetPredictor, compare to logged clicks."""
    # make hide_app importable when called from project root
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from hide_app.predictor import TargetPredictor
    from hide_app.layout import build_layout

    trace_rows = load_csv_rows(os.path.join(log_dir, "hide-cursor-*.csv"))
    if not trace_rows:
        print("\n[replay] No cursor trace files found in", log_dir)
        print("  Run the app with --trace to generate hide-cursor-*.csv files.")
        return None

    log_rows = load_csv_rows(os.path.join(log_dir, "hide-log-*.csv"))
    click_map = {}
    for r in log_rows:
        if r.get("event") == "click":
            try:
                click_map[float(r["t_s"])] = r
            except (KeyError, ValueError):
                pass

    pred = TargetPredictor()
    hits, total = 0, 0
    click_times = sorted(click_map)
    ci = 0

    for row in trace_rows:
        try:
            t = float(row["t_s"])
            x, y = float(row["x"]), float(row["y"])
        except (KeyError, ValueError):
            continue
        pred.update((x, y), t)
        while ci < len(click_times) and click_times[ci] <= t:
            cr = click_map[click_times[ci]]
            lname = cr.get("layout", "full")
            bs = build_layout(lname if lname in ("full", "near") else "full")
            pid, _ = pred.predict(bs)
            if pid is not None:
                total += 1
                if pid == cr.get("target", ""):
                    hits += 1
            ci += 1

    rate = hits / total if total else 0.0
    print(f"\n[replay] Prediction accuracy: {rate:.1%}  ({hits}/{total} clicks matched)")
    return rate


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Offline TargetPredictor accuracy from HIDe logs")
    ap.add_argument("--log-dir", default="hide_out",
                    help="folder containing hide-log-*.csv (default: hide_out)")
    ap.add_argument("--out", default="hide_out/prediction-accuracy.csv",
                    help="where to save the summary CSV")
    ap.add_argument("--replay", action="store_true",
                    help="re-feed cursor traces through TargetPredictor (needs --trace output)")
    args = ap.parse_args()

    rows = load_csv_rows(os.path.join(args.log_dir, "hide-log-*.csv"))
    if not rows:
        print(f"No logs found in {args.log_dir}")
        return 1

    stats = prediction_stats(rows)
    print_table(stats)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats.keys()))
        w.writeheader()
        w.writerow(stats)
    print(f"\nSaved to {args.out}")

    if args.replay:
        replay_traces(args.log_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
