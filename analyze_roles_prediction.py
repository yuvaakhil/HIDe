"""
Accuracy of RoleEstimator and TargetPredictor on synthetic ground-truth traces.

ALL RESULTS ARE SIMULATED. Ground truth is known because we generate the data.
Fixed seed (--seed, default 7) makes every number reproducible.

RoleEstimator synthetic traces
-------------------------------
* Mouse moves along a straight path; mouse hand closely tracks it with added Gaussian noise.
* Free hand moves along an independent path with the same noise level.
* We sweep noise levels (sigma in px per step) and record:
  - accuracy: fraction of frames where RoleEstimator.role(mouse_id) == "mouse".
  - time_to_first_ms: ms until the first correct decision (mouse_id correctly identified).

TargetPredictor synthetic reaches
-----------------------------------
* Cursor starts at a random position and moves toward a randomly chosen target button.
* Noise is added to the velocity at each step.
* We sweep noise levels and button distances and record:
  - hit_rate:        fraction of reaches where the correct button is predicted.
  - coverage:        fraction of reaches where any button is predicted.
  - false_enlarge:   fraction of reaches where a wrong button is predicted.
"""
import argparse
import csv
import math
import os
import random
import time

from hide_app import config as C
from hide_app.layout import build_layout
from hide_app.predictor import TargetPredictor
from hide_app.roles import RoleEstimator

# ---------------------------------------------------------------------------
# Synthetic trace helpers
# ---------------------------------------------------------------------------

NOISE_LEVELS_PX = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0]
N_TRIALS        = 50
TRACE_LEN       = 80       # frames
FPS             = 30.0
DT              = 1.0 / FPS
SCREEN_W        = C.W
SCREEN_H        = C.H


def _rand_path(rng, n, start, end):
    """Straight path from start to end with n steps."""
    sx, sy = start; ex, ey = end
    return [(sx + (ex - sx) * i / (n - 1), sy + (ey - sy) * i / (n - 1))
            for i in range(n)]


def _add_noise(path, sigma, rng):
    return [(x + rng.gauss(0, sigma), y + rng.gauss(0, sigma)) for x, y in path]


# ---------------------------------------------------------------------------
# Sweep 1: RoleEstimator accuracy
# ---------------------------------------------------------------------------

def sweep_roles(noise_levels=NOISE_LEVELS_PX, n_trials=N_TRIALS, seed=7):
    """Return rows with accuracy and time-to-first-decision. All SIMULATED."""
    rows = []
    for sigma in noise_levels:
        correct_total = 0
        frame_total   = 0
        t2f_ms_list   = []

        for trial in range(n_trials):
            rng   = random.Random(seed + trial * 7919 + int(sigma * 100))
            roles = RoleEstimator()

            mouse_start = (rng.uniform(400, 900), rng.uniform(200, 500))
            mouse_end   = (rng.uniform(100, 1200), rng.uniform(100, 600))
            free_start  = (rng.uniform(100, 400),  rng.uniform(100, 500))
            free_end    = (rng.uniform(100, 500),   rng.uniform(100, 600))

            mouse_path  = _rand_path(rng, TRACE_LEN, mouse_start, mouse_end)
            free_path   = _rand_path(rng, TRACE_LEN, free_start,  free_end)

            noisy_mouse = _add_noise(mouse_path, sigma, rng)
            noisy_free  = _add_noise(free_path,  sigma, rng)

            first_correct_ms = None
            correct = 0

            for f in range(TRACE_LEN):
                now       = f * DT
                mouse_xy  = mouse_path[f]  # true mouse position (noiseless for RoleEstimator)
                hand_pxs  = [noisy_mouse[f], noisy_free[f]]

                ids = roles.update(now, mouse_xy, hand_pxs)

                # Ground truth: hand 0 is the mouse hand
                if len(ids) >= 1 and roles.role(ids[0]) == "mouse":
                    correct += 1
                    if first_correct_ms is None:
                        first_correct_ms = f * DT * 1000

            correct_total += correct
            frame_total   += TRACE_LEN
            if first_correct_ms is not None:
                t2f_ms_list.append(first_correct_ms)

        accuracy    = correct_total / frame_total if frame_total else 0.0
        mean_t2f_ms = sum(t2f_ms_list) / len(t2f_ms_list) if t2f_ms_list else -1.0
        rows.append({
            "noise_sigma_px":        sigma,
            "accuracy":              round(accuracy, 4),
            "pct_trials_decided":    round(len(t2f_ms_list) / n_trials, 3),
            "time_to_first_ms":      round(mean_t2f_ms, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Sweep 2: TargetPredictor accuracy
# ---------------------------------------------------------------------------

def _full_buttons():
    return [b for b in build_layout("full") if b.kind != "static"]


FULL_BTNS = _full_buttons()


def sweep_predictor(noise_levels=NOISE_LEVELS_PX, n_trials=N_TRIALS, seed=7):
    """Return rows with hit_rate, coverage, false_enlarge, hit_rate_among_predicted,
    time_before_arrival_ms. All SIMULATED."""
    rows = []
    reach_frames = 40
    for sigma in noise_levels:
        hit_total   = 0
        any_total   = 0
        false_total = 0
        trial_total = 0
        tba_ms_list = []  # time-before-arrival for correct predictions

        rng = random.Random(seed + int(sigma * 97))
        for _ in range(n_trials):
            # Pick a random target button
            target_btn = rng.choice(FULL_BTNS)
            tx, ty     = target_btn.centre
            # Start somewhere on the canvas away from target
            angle = rng.uniform(0, 2 * math.pi)
            dist  = rng.uniform(200, 600)
            sx    = tx + dist * math.cos(angle)
            sy    = ty + dist * math.sin(angle)
            sx    = max(C.CANVAS[0], min(C.CANVAS[2], sx))
            sy    = max(C.CANVAS[1], min(C.CANVAS[3], sy))

            pred  = TargetPredictor()
            predicted_id = None
            pred_frame   = None

            for f in range(reach_frames):
                t   = f * DT
                frac = f / max(reach_frames - 1, 1)
                x   = sx + (tx - sx) * frac + rng.gauss(0, sigma)
                y   = sy + (ty - sy) * frac + rng.gauss(0, sigma)
                pred.update((x, y), t)
                pid, _ = pred.predict(FULL_BTNS)
                if pid is not None:
                    predicted_id = pid
                    pred_frame   = f
                    break

            trial_total += 1
            if predicted_id is not None:
                any_total += 1
                if predicted_id == target_btn.id:
                    hit_total += 1
                    # Time remaining until cursor would reach target
                    frames_left = (reach_frames - 1 - pred_frame)
                    tba_ms_list.append(frames_left * DT * 1000)
                else:
                    false_total += 1

        mean_tba_ms = round(sum(tba_ms_list) / len(tba_ms_list), 1) if tba_ms_list else 0.0
        rows.append({
            "noise_sigma_px":          sigma,
            "hit_rate":                round(hit_total  / trial_total, 4),
            "coverage":                round(any_total  / trial_total, 4),
            "false_enlarge":           round(false_total / trial_total, 4),
            "hit_rate_among_predicted": round(hit_total / any_total, 4) if any_total else 0.0,
            "time_before_arrival_ms":  mean_tba_ms,
        })
    return rows


# ---------------------------------------------------------------------------
# Save / print helpers
# ---------------------------------------------------------------------------

def save_csv(data, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"roles_pred_{name}.csv")
    if not data:
        return path
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
    return path


def save_predictor_eval_csv(pred_rows, out_dir):
    """Save noise=0 and noise=40 predictor rows to hide_out/eval/predictor.csv."""
    os.makedirs(out_dir, exist_ok=True)
    filtered = [r for r in pred_rows if r["noise_sigma_px"] in (0.0, 40.0)]
    path = os.path.join(out_dir, "predictor.csv")
    if not filtered:
        return path
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filtered[0].keys()))
        w.writeheader()
        w.writerows(filtered)
    return path


def try_save_charts(roles_rows, pred_rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    paths = []

    xs = [r["noise_sigma_px"] for r in roles_rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, [r["accuracy"] for r in roles_rows], "o-", color="#8899cc", label="accuracy")
    ax.plot(xs, [r["pct_trials_decided"] for r in roles_rows], "s--", color="#cc8844",
            label="% trials with any decision")
    ax.set_xlabel("Noise sigma (px)"); ax.set_ylabel("Rate")
    ax.set_title("RoleEstimator accuracy vs noise [SIMULATED]"); ax.legend()
    p = os.path.join(out_dir, "roles_accuracy.png")
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    xs = [r["noise_sigma_px"] for r in pred_rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, [r["hit_rate"]      for r in pred_rows], "o-",  color="#447799", label="hit rate")
    ax.plot(xs, [r["coverage"]      for r in pred_rows], "s--", color="#668833", label="coverage")
    ax.plot(xs, [r["false_enlarge"] for r in pred_rows], "^:",  color="#bb5533", label="false enlarge")
    ax.set_xlabel("Noise sigma (px)"); ax.set_ylabel("Rate")
    ax.set_title("TargetPredictor accuracy vs noise [SIMULATED]"); ax.legend()
    p = os.path.join(out_dir, "predictor_accuracy.png")
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    return paths


def run(seed=7):
    """Return (roles_rows, pred_rows). All SIMULATED."""
    roles_rows = sweep_roles(seed=seed)
    pred_rows  = sweep_predictor(seed=seed)
    return roles_rows, pred_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",    default="hide_out/eval")
    ap.add_argument("--seed",   type=int, default=7)
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    a = ap.parse_args()

    roles_rows, pred_rows = run(seed=a.seed)

    print("\n=== RoleEstimator accuracy vs noise [SIMULATED] ===")
    print(f"{'sigma_px':>9}  {'accuracy':>9}  {'decided%':>9}  {'t2first_ms':>11}")
    for r in roles_rows:
        print(f"{r['noise_sigma_px']:>9.1f}  {r['accuracy']:>9.4f}  "
              f"{r['pct_trials_decided']:>9.3f}  {r['time_to_first_ms']:>11.1f}")

    print("\n=== TargetPredictor accuracy vs noise [SIMULATED] ===")
    print(f"{'sigma_px':>9}  {'hit_rate':>9}  {'coverage':>9}  {'false_enl':>10}  "
          f"{'hit_among_pred':>15}  {'tba_ms':>8}")
    for r in pred_rows:
        print(f"{r['noise_sigma_px']:>9.1f}  {r['hit_rate']:>9.4f}  "
              f"{r['coverage']:>9.4f}  {r['false_enlarge']:>10.4f}  "
              f"{r['hit_rate_among_predicted']:>15.4f}  {r['time_before_arrival_ms']:>8.1f}")

    p1 = save_csv(roles_rows, "roles",     a.out)
    p2 = save_csv(pred_rows,  "predictor", a.out)
    p3 = save_predictor_eval_csv(pred_rows, a.out)
    print(f"\nCSV → {p1}, {p2}")
    print(f"Eval CSV (noise=0 & 40) → {p3}")

    pngs = try_save_charts(roles_rows, pred_rows, a.out)
    if pngs:
        print("Charts→", ", ".join(pngs))
    else:
        print("Charts skipped (matplotlib not available)")


if __name__ == "__main__":
    main()
