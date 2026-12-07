"""
Parameter sensitivity analysis for HIDe — three sweeps.

ALL RESULTS ARE SIMULATED / PREDICTED. No users, no camera, no real data.
Fixed seed (--seed, default 7) makes every number reproducible.

Sweeps
------
1. EXPAND_PX (0, 5, 10, 20):
   For each value, compute Fitts ID for the predicted target button (eraser, brush, undo,
   color0) across a grid of free-hand positions. Report mean, min and max Fitts ID.

2. DWELL_S (0.4, 0.6, 0.8, 1.0, 1.2):
   Model pointer tremor as Gaussian drift (sigma configurable, default 4 px/s).
   Dwell timer resets if the pointer moves more than RESET_THRESHOLD px (default 10)
   from where it started. Simulate 1000 trials per parameter set and report:
   * P(reset) — probability the dwell resets before completing.
   * E[T]     — expected selection time (seconds): includes reset attempts.

3. PINCH_ON / PINCH_OFF grid:
   Generate noisy pinch-ratio signals (Gaussian noise, sigma configurable).
   True pinch: ratio drawn around PINCH_ON - 0.08.
   True open:  ratio drawn around PINCH_OFF + 0.08.
   Apply hysteresis and report false-pinch rate and missed-pinch rate.
"""
import argparse
import csv
import math
import os
import random

from hide_app import config as C
from hide_app.layout import build_layout, near_target

# ---------------------------------------------------------------------------
# Sweep 1: EXPAND_PX vs Fitts ID
# ---------------------------------------------------------------------------

EXPAND_PX_GRID = [0, 5, 10, 20]
HAND_POSITIONS = [(x, y) for x in range(400, 1100, 150) for y in range(100, 620, 120)]
_SWEEP1_TARGETS = ["brush", "eraser", "undo", "color0"]


def _fitts_id(dist, width):
    return math.log2(dist / width + 1)


def _inflate_rect(rect, m):
    return (rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m)


def _btn_centre(buttons, bid):
    for b in buttons:
        if b.id == bid:
            return b.centre
    return None


def _btn_width(buttons, bid):
    for b in buttons:
        if b.id == bid:
            x0, y0, x1, y1 = b.rect
            return (x1 - x0 + y1 - y0) / 2.0
    return 44.0


def sweep_expand_px(expand_grid=EXPAND_PX_GRID):
    rows = []
    for expand_px in expand_grid:
        ids_all = []
        for hx, hy in HAND_POSITIONS:
            nt = near_target((hx, hy))
            buttons = build_layout("near", near_xy=nt)
            # Apply expansion to each target
            for bid in _SWEEP1_TARGETS:
                for b in buttons:
                    if b.id == bid:
                        w_base = 44.0
                        w_eff  = w_base + 2 * expand_px
                        cx, cy = b.centre
                        dist   = math.dist((hx, hy), (cx, cy))
                        ids_all.append(_fitts_id(max(dist, 1.0), w_eff))
        mean_id = sum(ids_all) / len(ids_all) if ids_all else 0.0
        rows.append({
            "expand_px": expand_px,
            "mean_fitts_id": round(mean_id, 3),
            "min_fitts_id":  round(min(ids_all), 3),
            "max_fitts_id":  round(max(ids_all), 3),
        })
    return rows


# ---------------------------------------------------------------------------
# Sweep 2: DWELL_S with tremor model
# ---------------------------------------------------------------------------

DWELL_GRID       = [0.4, 0.6, 0.8, 1.0, 1.2]
TREMOR_SIGMA_PXS = 4.0    # px/s standard deviation of pointer drift
RESET_THRESH_PX  = 10.0   # drift this far from start → reset
SIM_FPS          = 60
N_TRIALS_DWELL   = 1000


def _dwell_trial(rng, dwell_s, sigma_px_s, reset_thresh, fps):
    """Return selection time (s) for one dwell trial."""
    dt = 1.0 / fps
    sigma_step = sigma_px_s * math.sqrt(dt)
    max_attempts = 50
    for _ in range(max_attempts):
        x, y = 0.0, 0.0
        for step in range(int(dwell_s * fps) + 1):
            x += rng.gauss(0, sigma_step)
            y += rng.gauss(0, sigma_step)
            if math.hypot(x, y) > reset_thresh:
                break  # reset
        else:
            # Completed dwell without reset
            return step / fps
    # Very rarely, every attempt resets; return a large value
    return dwell_s * max_attempts


def sweep_dwell_s(dwell_grid=DWELL_GRID, sigma=TREMOR_SIGMA_PXS,
                  reset_thresh=RESET_THRESH_PX, n_trials=N_TRIALS_DWELL, seed=7):
    rows = []
    for dwell_s in dwell_grid:
        rng = random.Random(seed)
        reset_count = 0
        total_time  = 0.0
        for _ in range(n_trials):
            # Simulate repeated attempts until success
            attempts = 0
            t_total  = 0.0
            dt       = 1.0 / SIM_FPS
            sigma_s  = sigma * math.sqrt(dt)
            success  = False
            for _ in range(200):
                attempts += 1
                x = y = 0.0
                reset = False
                for step in range(int(dwell_s * SIM_FPS) + 1):
                    x += rng.gauss(0, sigma_s)
                    y += rng.gauss(0, sigma_s)
                    t_total += dt
                    if math.hypot(x, y) > reset_thresh:
                        reset = True
                        break
                if not reset:
                    success = True
                    break
            if attempts > 1:
                reset_count += 1
            total_time += t_total

        rows.append({
            "dwell_s":        dwell_s,
            "p_reset":        round(reset_count / n_trials, 3),
            "pct_reset":      round(reset_count / n_trials * 100, 1),
            "expected_time_s": round(total_time / n_trials, 3),
            "tremor_sigma":   sigma,
            "reset_thresh_px": reset_thresh,
            "n_trials":       n_trials,
        })
    return rows


# ---------------------------------------------------------------------------
# Sweep 3: PINCH_ON / PINCH_OFF sensitivity
# ---------------------------------------------------------------------------

PINCH_ON_GRID  = [0.20, 0.25, 0.28, 0.32, 0.36]
PINCH_OFF_GRID = [0.35, 0.38, 0.42, 0.46, 0.50]
N_TRIALS_PINCH = 2000
PINCH_NOISE    = 0.05   # sigma of Gaussian noise on ratio


def sweep_pinch(pinch_on_grid=PINCH_ON_GRID, pinch_off_grid=PINCH_OFF_GRID,
                noise_sigma=PINCH_NOISE, n_trials=N_TRIALS_PINCH, seed=7):
    """Simulate pinch ratio signals and measure false and missed pinch rates."""
    rows = []
    for pinch_on in pinch_on_grid:
        for pinch_off in pinch_off_grid:
            if pinch_off <= pinch_on:
                continue  # skip invalid hysteresis pairs
            rng          = random.Random(seed)
            false_pinch  = 0
            missed_pinch = 0
            for _ in range(n_trials):
                # Simulate a true open→pinch→open cycle
                # True open phase: 20 frames around (pinch_off + 0.1)
                # True pinch phase: 20 frames around (pinch_on - 0.08)
                is_pinched = False
                detected   = False

                for _ in range(20):
                    ratio = rng.gauss(pinch_off + 0.1, noise_sigma)
                    if is_pinched:
                        if ratio > pinch_off:
                            is_pinched = False
                    else:
                        if ratio < pinch_on:
                            is_pinched = True  # false pinch during open
                            false_pinch += 1

                true_pinch_start = True
                for frame in range(20):
                    ratio = rng.gauss(pinch_on - 0.08, noise_sigma)
                    if not is_pinched:
                        if ratio < pinch_on:
                            is_pinched = True
                            detected   = True
                    else:
                        if ratio > pinch_off:
                            is_pinched = False

                if not detected:
                    missed_pinch += 1

            rows.append({
                "pinch_on":         pinch_on,
                "pinch_off":        pinch_off,
                "false_pinch_rate": round(false_pinch / n_trials, 4),
                "missed_pinch_rate": round(missed_pinch / n_trials, 4),
                "noise_sigma":      noise_sigma,
            })
    return rows


# ---------------------------------------------------------------------------
# Save / print helpers
# ---------------------------------------------------------------------------

def save_csv(data, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"sensitivity_{name}.csv")
    if not data:
        return path
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
    return path


def save_dwell_eval_csv(dwell_rows, out_dir):
    """Write hide_out/eval/dwell.csv: dwell_s, pct_reset, n_trials (0.8 s is explicit)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dwell.csv")
    fields = ["dwell_s", "pct_reset", "n_trials", "expected_time_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(dwell_rows)
    return path


def try_save_charts(expand_rows, dwell_rows, pinch_rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return []

    paths = []
    # Expand chart
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["expand_px"] for r in expand_rows],
            [r["mean_fitts_id"] for r in expand_rows], "o-", color="#6688aa")
    ax.fill_between([r["expand_px"] for r in expand_rows],
                    [r["min_fitts_id"] for r in expand_rows],
                    [r["max_fitts_id"] for r in expand_rows], alpha=0.2, color="#6688aa")
    ax.set_xlabel("EXPAND_PX"); ax.set_ylabel("Fitts ID (bits)")
    ax.set_title("EXPAND_PX vs mean Fitts ID [SIMULATED]")
    p = os.path.join(out_dir, "sensitivity_expand.png")
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    # Dwell chart
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax2 = ax1.twinx()
    xs = [r["dwell_s"] for r in dwell_rows]
    ax1.plot(xs, [r["p_reset"] for r in dwell_rows], "s--", color="#cc8844", label="P(reset)")
    ax2.plot(xs, [r["expected_time_s"] for r in dwell_rows], "o-", color="#447799", label="E[T]")
    ax1.set_xlabel("DWELL_S"); ax1.set_ylabel("P(reset)", color="#cc8844")
    ax2.set_ylabel("E[selection time] (s)", color="#447799")
    ax1.set_title("DWELL_S sensitivity [SIMULATED]")
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2)
    p = os.path.join(out_dir, "sensitivity_dwell.png")
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    # Pinch heatmap (false pinch rate)
    on_vals  = sorted(set(r["pinch_on"]  for r in pinch_rows))
    off_vals = sorted(set(r["pinch_off"] for r in pinch_rows))
    for metric, title in [("false_pinch_rate", "False pinch rate"),
                           ("missed_pinch_rate", "Missed pinch rate")]:
        mat = np.zeros((len(on_vals), len(off_vals)))
        mat[:] = np.nan
        for r in pinch_rows:
            i = on_vals.index(r["pinch_on"])
            j = off_vals.index(r["pinch_off"])
            mat[i, j] = r[metric]
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(mat, aspect="auto", cmap="Reds")
        ax.set_xticks(range(len(off_vals))); ax.set_xticklabels([f"{v:.2f}" for v in off_vals])
        ax.set_yticks(range(len(on_vals)));  ax.set_yticklabels([f"{v:.2f}" for v in on_vals])
        ax.set_xlabel("PINCH_OFF"); ax.set_ylabel("PINCH_ON")
        ax.set_title(f"{title} [SIMULATED]")
        # Mark default
        di = on_vals.index(C.PINCH_ON)  if C.PINCH_ON  in on_vals  else -1
        dj = off_vals.index(C.PINCH_OFF) if C.PINCH_OFF in off_vals else -1
        if di >= 0 and dj >= 0:
            ax.add_patch(plt.Rectangle((dj - 0.5, di - 0.5), 1, 1, fill=False,
                                       edgecolor="blue", lw=2.5))
        for i in range(len(on_vals)):
            for j in range(len(off_vals)):
                v = mat[i, j]
                if not math.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        slug = metric.replace("_rate", "")
        p = os.path.join(out_dir, f"sensitivity_pinch_{slug}.png")
        fig.savefig(p, dpi=120); plt.close(fig); paths.append(p)

    return paths


def run(seed=7):
    """Return (expand_rows, dwell_rows, pinch_rows). All numbers SIMULATED."""
    expand_rows = sweep_expand_px()
    dwell_rows  = sweep_dwell_s(seed=seed)
    pinch_rows  = sweep_pinch(seed=seed)
    return expand_rows, dwell_rows, pinch_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",  default="hide_out/eval")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    expand_rows, dwell_rows, pinch_rows = run(seed=a.seed)

    print("\n=== Sensitivity: EXPAND_PX vs Fitts ID [SIMULATED] ===")
    print(f"{'expand_px':>10}  {'mean_id':>8}  {'min_id':>7}  {'max_id':>7}")
    for r in expand_rows:
        mark = " ◄ DEFAULT" if r["expand_px"] == C.EXPAND_PX else ""
        print(f"{r['expand_px']:>10}  {r['mean_fitts_id']:>8.3f}  "
              f"{r['min_fitts_id']:>7.3f}  {r['max_fitts_id']:>7.3f}{mark}")

    print("\n=== Sensitivity: DWELL_S with tremor (sigma=4 px/s) [SIMULATED] ===")
    print(f"{'dwell_s':>8}  {'P(reset)':>9}  {'E[T] (s)':>10}")
    for r in dwell_rows:
        mark = " ◄ DEFAULT" if abs(r["dwell_s"] - C.DWELL_S) < 0.01 else ""
        print(f"{r['dwell_s']:>8.1f}  {r['p_reset']:>9.3f}  {r['expected_time_s']:>10.3f}{mark}")

    print(f"\n=== Sensitivity: PINCH hysteresis [SIMULATED]  "
          f"(noise σ={PINCH_NOISE}, n={N_TRIALS_PINCH}) ===")
    default_rows = [r for r in pinch_rows
                    if abs(r["pinch_on"] - C.PINCH_ON) < 0.01
                    and abs(r["pinch_off"] - C.PINCH_OFF) < 0.01]
    if default_rows:
        dr = default_rows[0]
        print(f"  Default PINCH_ON={C.PINCH_ON}, PINCH_OFF={C.PINCH_OFF}: "
              f"false={dr['false_pinch_rate']:.4f}  missed={dr['missed_pinch_rate']:.4f}")
    p1 = save_csv(expand_rows, "expand", a.out)
    p2 = save_csv(dwell_rows,  "dwell",  a.out)
    p3 = save_csv(pinch_rows,  "pinch",  a.out)
    p4 = save_dwell_eval_csv(dwell_rows, a.out)
    print(f"\nCSV → {p1}, {p2}, {p3}")
    print(f"Dwell eval CSV → {p4}")

    pngs = try_save_charts(expand_rows, dwell_rows, pinch_rows, a.out)
    if pngs:
        print("Charts→", ", ".join(pngs))
    else:
        print("Charts skipped (matplotlib not available)")


if __name__ == "__main__":
    main()
