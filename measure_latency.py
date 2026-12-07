"""
System latency and throughput measurement for HIDe.

Reports:
  * Frames per second (FPS) of the app step loop.
  * Per-frame processing time (mean / median / p95) over 30 s.
  * Layout-change delay: time from hand-count change to stable layout update.

Uses the simulator (--sim flag on the app) so no real camera is needed, though the numbers
will be slightly optimistic compared to webcam operation because MediaPipe is not running.
The output clearly states whether measurements came from a real camera or the simulator.

ALL TIMING NUMBERS ARE MEASURED ON THE CURRENT MACHINE using the simulator.
They are labelled "measured (simulator)" throughout.
"""
import argparse
import csv
import os
import sys
import time

MEASUREMENT_DURATION_S = 30
FPS_SAMPLE_S = 5


def _percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(len(s) * p / 100)
    return s[min(idx, len(s) - 1)]


def measure_step_timing(duration_s=MEASUREMENT_DURATION_S, use_sim=True):
    """Return timing stats. source='simulator' always (no real camera path here)."""
    from hide_app.app import App

    app = App("smart", "LATENCY_TEST", sim=True, out="hide_out/eval/latency_tmp")
    app.hands.count = 1

    frame_times = []
    t0 = time.perf_counter()
    t  = t0

    while time.perf_counter() - t0 < duration_s:
        t_before = time.perf_counter()
        app.step(t_before)
        t_after  = time.perf_counter()
        frame_times.append((t_after - t_before) * 1000)   # ms
        t += 0.033  # simulate ~30 fps

    n = len(frame_times)
    return {
        "source":           "simulator  (no real camera)",
        "n_frames":         n,
        "duration_s":       round(duration_s, 1),
        "fps_measured":     round(n / duration_s, 1),
        "step_mean_ms":     round(sum(frame_times) / n, 3),
        "step_median_ms":   round(_percentile(frame_times, 50), 3),
        "step_p95_ms":      round(_percentile(frame_times, 95), 3),
        "step_max_ms":      round(max(frame_times), 3),
    }


def measure_layout_delay(n_transitions=200):
    """Measure delay from hand-count change to stable layout update.

    Returns list of (from_count, to_count, delay_ms) for each transition.
    All MEASURED on this machine using the simulator.
    """
    from hide_app.app import App

    transitions = []
    app = App("adaptive", "LATENCY_TEST2", sim=True, out="hide_out/eval/latency_tmp")

    dt = 0.005   # 5 ms per step — faster than real-time to collect samples quickly
    t  = 0.0
    # Drive layout from 0→1 and 1→0 transitions
    for i in range(n_transitions):
        target = 1 if i % 2 == 0 else 0
        app.hands.count = target
        layout_before = app.layout
        t_start = t
        # Advance time until layout changes
        max_wait = 2.0
        changed = False
        while t - t_start < max_wait:
            app.step(t)
            if app.layout != layout_before:
                delay_ms = (t - t_start) * 1000
                transitions.append({
                    "from_count": 1 - target,
                    "to_count":   target,
                    "delay_ms":   round(delay_ms, 1),
                })
                changed = True
                break
            t += dt
        if not changed:
            t += dt
        else:
            # Let it settle briefly
            for _ in range(10):
                app.step(t); t += dt

    return transitions


def summarise_delays(transitions):
    if not transitions:
        return {}
    # Split by direction
    enter = [r["delay_ms"] for r in transitions if r["to_count"] > r["from_count"]]
    leave = [r["delay_ms"] for r in transitions if r["to_count"] < r["from_count"]]

    def stats(vals):
        if not vals:
            return {}
        return {
            "mean_ms":   round(sum(vals) / len(vals), 1),
            "median_ms": round(_percentile(vals, 50), 1),
            "p95_ms":    round(_percentile(vals, 95), 1),
            "n":         len(vals),
        }

    return {"enter": stats(enter), "leave": stats(leave)}


def save_csv(step_stats, delay_summary, raw_delays, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # Step timing
    p1 = os.path.join(out_dir, "latency_step.csv")
    with open(p1, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(step_stats.keys()))
        w.writeheader()
        w.writerow(step_stats)

    # Raw layout delays
    p2 = os.path.join(out_dir, "latency_delays.csv")
    if raw_delays:
        with open(p2, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(raw_delays[0].keys()))
            w.writeheader()
            w.writerows(raw_delays)

    return p1, p2


def try_save_chart(step_stats, delay_summary, raw_delays, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Frame time CDF approximation
    ax = axes[0]
    vals = [step_stats["step_mean_ms"], step_stats["step_median_ms"],
            step_stats["step_p95_ms"],  step_stats["step_max_ms"]]
    labels = ["mean", "p50", "p95", "max"]
    ax.barh(labels, vals, color="#8899cc")
    ax.set_xlabel("ms per step")
    ax.set_title(f"Step time [{step_stats['source']}]")
    ax.axvline(1000 / 30, color="red", linestyle="--", linewidth=1, label="30fps budget")
    ax.legend(fontsize=8)

    # Layout delay distribution
    ax2 = axes[1]
    enter_ds = [r["delay_ms"] for r in raw_delays if r["to_count"] > r["from_count"]]
    leave_ds = [r["delay_ms"] for r in raw_delays if r["to_count"] < r["from_count"]]
    if enter_ds:
        ax2.hist(enter_ds, bins=20, alpha=0.6, color="#6699bb", label="enter (0→1)")
    if leave_ds:
        ax2.hist(leave_ds, bins=20, alpha=0.6, color="#bb7733", label="leave (1→0)")
    ax2.set_xlabel("layout change delay (ms)")
    ax2.set_ylabel("count")
    ax2.set_title("Layout change delay [measured simulator]")
    ax2.legend()

    fig.tight_layout()
    p = os.path.join(out_dir, "latency.png")
    fig.savefig(p, dpi=120)
    import matplotlib.pyplot as _plt
    _plt.close(fig)
    return p


def _probe_camera(cam_index=0):
    """Return True if a real camera is available at cam_index."""
    try:
        import cv2
        cap = cv2.VideoCapture(cam_index)
        ok = cap.isOpened()
        cap.release()
        return ok
    except Exception:
        return False


def measure_real_camera_latency(cam_index=0, n_frames=200):
    """Measure per-stage latency with a real webcam.

    Returns list of dicts: {capture_ms, landmarks_ms, layout_ms, total_ms}.
    Requires opencv-python and mediapipe.
    """
    import cv2
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {cam_index}")

    from hide_app.app import App
    app = App("smart", "LATENCY_REAL", sim=False, out="hide_out/eval/latency_tmp")

    rows = []
    with mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                        min_detection_confidence=0.5) as hands:
        for _ in range(n_frames):
            t0 = time.perf_counter()
            ret, frame = cap.read()
            t1 = time.perf_counter()
            if not ret:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            t2 = time.perf_counter()
            app.step(t2)
            t3 = time.perf_counter()
            rows.append({
                "capture_ms":   round((t1 - t0) * 1000, 2),
                "landmarks_ms": round((t2 - t1) * 1000, 2),
                "layout_ms":    round((t3 - t2) * 1000, 2),
                "total_ms":     round((t3 - t0) * 1000, 2),
            })

    cap.release()
    return rows


def _stats(vals):
    if not vals:
        return dict(mean=0.0, median=0.0, p95=0.0, n=0)
    return dict(
        mean=round(sum(vals) / len(vals), 2),
        median=round(_percentile(vals, 50), 2),
        p95=round(_percentile(vals, 95), 2),
        n=len(vals),
    )


def save_real_latency_csv(rows, out_dir):
    """Save per-frame real-camera latency to latency_real.csv."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "latency_real.csv")
    if not rows:
        return path
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def run(seed=7, duration_s=MEASUREMENT_DURATION_S, n_transitions=100):
    """Run measurements. Returns (step_stats, delay_summary, raw_delays)."""
    step_stats  = measure_step_timing(duration_s=duration_s)
    raw_delays  = measure_layout_delay(n_transitions=n_transitions)
    delay_sum   = summarise_delays(raw_delays)
    return step_stats, delay_sum, raw_delays


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",         default="hide_out/eval")
    ap.add_argument("--duration",    type=float, default=MEASUREMENT_DURATION_S,
                    help="seconds to measure step timing")
    ap.add_argument("--transitions", type=int,   default=100,
                    help="number of layout transitions to measure")
    ap.add_argument("--seed",        type=int,   default=7)
    ap.add_argument("--latency",     action="store_true",
                    help="measure real-webcam per-stage latency (capture→landmarks→layout)")
    ap.add_argument("--cam",         type=int,   default=0,
                    help="webcam index for --latency (default 0)")
    a = ap.parse_args()

    if a.latency:
        print("=== Real-webcam latency (--latency) ===")
        if not _probe_camera(a.cam):
            print(f"No camera detected at index {a.cam}.")
            print("To measure real-webcam latency when a camera is connected, run:")
            print(f"  python measure_latency.py --latency --cam {a.cam} --out {a.out}")
            print("Requirements: pip install opencv-python mediapipe")
            return
        print(f"Camera {a.cam} detected — measuring {200} frames …")
        try:
            real_rows = measure_real_camera_latency(cam_index=a.cam, n_frames=200)
        except Exception as exc:
            print(f"Error: {exc}")
            print("Run:  python measure_latency.py --latency --cam 0")
            return
        for stage in ("capture_ms", "landmarks_ms", "layout_ms", "total_ms"):
            s = _stats([r[stage] for r in real_rows])
            print(f"  {stage:<14}: mean={s['mean']}  median={s['median']}  p95={s['p95']}  n={s['n']}")
        p = save_real_latency_csv(real_rows, a.out)
        print(f"CSV → {p}")
        return

    print(f"Measuring step timing for {a.duration:.0f} s …")
    step_stats = measure_step_timing(duration_s=a.duration)
    print(f"Measuring layout delay over {a.transitions} transitions …")
    raw_delays = measure_layout_delay(n_transitions=a.transitions)
    delay_sum  = summarise_delays(raw_delays)

    print("\n=== Step timing [measured simulator] ===")
    for k, v in step_stats.items():
        print(f"  {k:<22}: {v}")

    print("\n=== Layout change delay [measured simulator] ===")
    for direction, stats in delay_sum.items():
        print(f"  {direction}:  " + "  ".join(f"{k}={v}" for k, v in stats.items()))

    p1, p2 = save_csv(step_stats, delay_sum, raw_delays, a.out)
    print(f"\nCSV → {p1}, {p2}")

    png = try_save_chart(step_stats, delay_sum, raw_delays, a.out)
    if png:
        print(f"Chart→ {png}")
    else:
        print("Chart skipped (matplotlib not available)")

    print(f"\nNOTE: Numbers are measured (simulator). Real webcam would be slower "
          f"due to MediaPipe inference time (~5–30 ms/frame on CPU).")
    print("To measure real-webcam latency, run:  python measure_latency.py --latency --cam 0")


if __name__ == "__main__":
    main()
