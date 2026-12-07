"""
Hysteresis ablation by simulation — StableCount grid sweep.

ALL RESULTS ARE SIMULATED. No users, no camera, no real hand data.
Uses a seeded random number generator for full reproducibility (--seed, default 7).

Simulation model:
  * Base signal: hand present (1) for PRESENT_S seconds, absent (0) for ABSENT_S seconds,
    repeated for TRIAL_DURATION_S seconds.
  * Dropouts: short random intervals where the signal drops to 0 while the hand is truly
    present. Duration uniformly sampled from [50, 400] ms, probability DROP_PROB per frame.
  * False detections: short spurious 1-counts during truly-absent periods, same parameters.
  * Frame rate: 30 fps (matches a typical webcam).

Metrics reported for each (ENTER_MS, EXIT_MS) pair:
  * shifts/min: layout changes per minute of simulated time.
  * absorbed: dropouts absorbed (signal returned to true value before stable changed).
  * wrong_collapses: stable went to 0 while true signal was 1.
  * enter_delay_ms: mean delay from true 0→1 event to stable changing.
  * exit_delay_ms: mean delay from true 1→0 event to stable changing.

The defaults (ENTER_MS=220, EXIT_MS=900) are highlighted in the output.
"""
import argparse
import csv
import math
import os
import random

ENTER_MS_GRID = [0, 100, 220, 400]
EXIT_MS_GRID  = [0, 300, 900, 1500]

FPS             = 30
FRAME_S         = 1.0 / FPS
TRIAL_S         = 60.0          # seconds of simulated time per trial
N_TRIALS        = 20            # independent seeded trials per cell
PRESENT_S       = 4.0           # hand present for this long
ABSENT_S        = 2.0           # hand absent for this long
DROP_PROB       = 0.03          # P(dropout starts | truly present, no current dropout)
DROP_DURATION   = (0.05, 0.40)  # seconds
FALSE_PROB      = 0.01          # P(false detect starts | truly absent)
FALSE_DURATION  = (0.05, 0.20)


# ---------------------------------------------------------------------------
# Parameterised StableCount (copied logic so we can sweep enter/exit_ms freely)
# ---------------------------------------------------------------------------

class _StableCount:
    def __init__(self, enter_ms, exit_ms):
        self.stable   = 0
        self.pending  = None
        self.since    = 0.0
        self.dropouts = 0
        self._enter   = enter_ms
        self._exit    = exit_ms

    def update(self, raw, now):
        if raw == self.stable:
            if self.pending is not None and self.pending < self.stable:
                self.dropouts += 1
            self.pending = None
            return self.stable
        if self.pending != raw:
            self.pending, self.since = raw, now
        need = self._enter if raw > self.stable else self._exit
        if (now - self.since) * 1000 >= need:
            self.stable, self.pending = raw, None
        return self.stable


# ---------------------------------------------------------------------------
# Signal generator
# ---------------------------------------------------------------------------

def _generate_signal(rng, duration_s, fps):
    """Return list of (time_s, raw_count, true_count)."""
    frames   = int(duration_s * fps)
    signal   = []
    phase    = 1          # 1 = present, 0 = absent
    phase_t  = 0.0        # time since last true transition
    phase_dur = PRESENT_S

    dropout_until = -1.0
    false_until   = -1.0

    for f in range(frames):
        t = f / fps

        # Advance true phase
        phase_t += FRAME_S
        if phase_t >= phase_dur:
            phase     = 1 - phase
            phase_t   = 0.0
            phase_dur = PRESENT_S if phase == 1 else ABSENT_S

        true_count = phase

        # Determine raw (noisy) count
        if phase == 1:
            if t < dropout_until:
                raw = 0
            else:
                if rng.random() < DROP_PROB:
                    dur = rng.uniform(*DROP_DURATION)
                    dropout_until = t + dur
                raw = 0 if t < dropout_until else 1
        else:
            if t < false_until:
                raw = 1
            else:
                if rng.random() < FALSE_PROB:
                    dur = rng.uniform(*FALSE_DURATION)
                    false_until = t + dur
                raw = 1 if t < false_until else 0

        signal.append((t, raw, true_count))

    return signal


# ---------------------------------------------------------------------------
# Metric computation for one (enter_ms, exit_ms, seed) cell
# ---------------------------------------------------------------------------

def _run_cell(enter_ms, exit_ms, signal):
    sc  = _StableCount(enter_ms, exit_ms)
    shifts        = 0
    wrong_collapse = 0
    enter_delays   = []
    exit_delays    = []

    prev_stable  = 0
    prev_true    = 0
    true_changed = {}  # true_value -> time it changed to that

    for t, raw, true in signal:
        if true != prev_true:
            true_changed[true] = t
            prev_true = true

        stable = sc.update(raw, t)

        if stable != prev_stable:
            shifts += 1
            # wrong collapse: stable went to 0 but true was 1
            if stable == 0 and true == 1:
                wrong_collapse += 1
            # measure response delay
            if stable == 1 and 1 in true_changed:
                enter_delays.append((t - true_changed[1]) * 1000)
            if stable == 0 and 0 in true_changed:
                exit_delays.append((t - true_changed[0]) * 1000)
            prev_stable = stable

    duration_min = signal[-1][0] / 60.0 if signal else 1.0
    return {
        "shifts_per_min": shifts / duration_min,
        "absorbed":       sc.dropouts,
        "wrong_collapses": wrong_collapse,
        "enter_delay_ms": (sum(enter_delays) / len(enter_delays)) if enter_delays else 0.0,
        "exit_delay_ms":  (sum(exit_delays)  / len(exit_delays))  if exit_delays  else 0.0,
    }


# ---------------------------------------------------------------------------
# Full grid sweep
# ---------------------------------------------------------------------------

def run(seed=7, n_trials=N_TRIALS):
    """Return list of result dicts. All numbers are SIMULATED."""
    rows = []
    for enter_ms in ENTER_MS_GRID:
        for exit_ms in EXIT_MS_GRID:
            agg = {k: [] for k in
                   ("shifts_per_min", "absorbed", "wrong_collapses",
                    "enter_delay_ms", "exit_delay_ms")}
            for trial in range(n_trials):
                rng    = random.Random(seed + trial * 1000 + enter_ms * 10 + exit_ms)
                signal = _generate_signal(rng, TRIAL_S, FPS)
                m      = _run_cell(enter_ms, exit_ms, signal)
                for k in agg:
                    agg[k].append(m[k])
            row = {
                "enter_ms":        enter_ms,
                "exit_ms":         exit_ms,
                "shifts_per_min":  round(sum(agg["shifts_per_min"])  / n_trials, 2),
                "absorbed":        round(sum(agg["absorbed"])        / n_trials, 1),
                "wrong_collapses": round(sum(agg["wrong_collapses"]) / n_trials, 2),
                "enter_delay_ms":  round(sum(agg["enter_delay_ms"])  / n_trials, 1),
                "exit_delay_ms":   round(sum(agg["exit_delay_ms"])   / n_trials, 1),
            }
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

DEFAULTS = (220, 900)


def print_table(rows):
    hdr = f"{'enter_ms':>9}  {'exit_ms':>8}  {'shifts/min':>11}  {'absorbed':>9}  {'wrong_col':>10}  {'enter_dly_ms':>13}  {'exit_dly_ms':>12}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mark = " ◄ DEFAULT" if (r["enter_ms"], r["exit_ms"]) == DEFAULTS else ""
        print(f"{r['enter_ms']:>9}  {r['exit_ms']:>8}  {r['shifts_per_min']:>11.2f}  "
              f"{r['absorbed']:>9.1f}  {r['wrong_collapses']:>10.2f}  "
              f"{r['enter_delay_ms']:>13.1f}  {r['exit_delay_ms']:>12.1f}{mark}")


def save_csv(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "noise.csv")
    fields = ["enter_ms", "exit_ms", "shifts_per_min", "absorbed",
              "wrong_collapses", "enter_delay_ms", "exit_delay_ms"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def try_save_chart(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    exits  = sorted(set(r["exit_ms"]  for r in rows))
    enters = sorted(set(r["enter_ms"] for r in rows))

    for metric, title, fmt in [
        ("shifts_per_min",  "Layout shifts per minute [SIMULATED]", ".1f"),
        ("wrong_collapses", "Wrong collapses per trial [SIMULATED]", ".2f"),
    ]:
        grid = np.array([[
            next(r[metric] for r in rows if r["enter_ms"] == en and r["exit_ms"] == ex)
            for ex in exits] for en in enters])

        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(grid, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(exits)));  ax.set_xticklabels([str(e) for e in exits])
        ax.set_yticks(range(len(enters))); ax.set_yticklabels([str(e) for e in enters])
        ax.set_xlabel("EXIT_MS"); ax.set_ylabel("ENTER_MS")
        ax.set_title(title)
        # Highlight default cell
        di = enters.index(DEFAULTS[0]); dj = exits.index(DEFAULTS[1])
        ax.add_patch(plt.Rectangle((dj - 0.5, di - 0.5), 1, 1, fill=False,
                                   edgecolor="blue", lw=2.5))
        for i in range(len(enters)):
            for j in range(len(exits)):
                ax.text(j, i, format(grid[i, j], fmt), ha="center", va="center",
                        fontsize=9, color="black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fname = os.path.join(out_dir, f"noise_{metric}.png")
        fig.savefig(fname, dpi=120)
        plt.close(fig)

    return os.path.join(out_dir, "noise_shifts_per_min.png")


TRADEOFF = (
    "Trade-off: larger EXIT_MS reduces layout flickering (fewer shifts/min and wrong "
    "collapses when a hand briefly disappears) at the cost of a slower response when the "
    "hand truly leaves; the default EXIT_MS=900 ms absorbs most single-frame dropouts while "
    "keeping exit latency under one second."
)


def save_noise_params_txt(seed, out_dir):
    """Write every simulation parameter, its value, and meaning to noise_params.txt."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "noise_params.txt")
    lines = [
        "Noise / Hysteresis Simulation Parameters — HIDe Evaluation",
        "===========================================================",
        f"Random seed          : {seed}",
        "",
        "Signal model:",
        f"  PRESENT_S          : {PRESENT_S} s   — hand truly present for this duration per cycle",
        f"  ABSENT_S           : {ABSENT_S} s   — hand truly absent for this duration per cycle",
        f"  FPS                : {FPS} fps  — simulated frame rate (matches typical webcam)",
        f"  TRIAL_S            : {TRIAL_S} s   — simulated duration per trial",
        f"  N_TRIALS           : {N_TRIALS}      — independent seeded trials averaged per cell",
        "",
        "Dropout model (while hand is present):",
        f"  DROP_PROB          : {DROP_PROB}   — P(dropout event starts | present, no dropout active)",
        f"  DROP_DURATION      : {DROP_DURATION} s — uniform range for dropout event duration",
        "",
        "False-detection model (while hand is absent):",
        f"  FALSE_PROB         : {FALSE_PROB}  — P(spurious detection starts | absent, none active)",
        f"  FALSE_DURATION     : {FALSE_DURATION} s — uniform range for false-detection duration",
        "",
        "Swept parameters:",
        f"  ENTER_MS_GRID      : {ENTER_MS_GRID} ms",
        f"  EXIT_MS_GRID       : {EXIT_MS_GRID} ms",
        "",
        "Metrics per cell (averaged over N_TRIALS trials):",
        "  shifts_per_min     — layout changes per simulated minute",
        "  absorbed           — dropouts resolved before stable count changed",
        "  wrong_collapses    — stable went to 0 while true signal was 1",
        "  enter_delay_ms     — mean delay from true 0→1 to stable changing",
        "  exit_delay_ms      — mean delay from true 1→0 to stable changing",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def print_exit_comparison(rows):
    """Print side-by-side comparison of exit_ms=0 vs exit_ms=900 at enter_ms=220."""
    r0   = next((r for r in rows if r["enter_ms"] == 220 and r["exit_ms"] == 0),   None)
    r900 = next((r for r in rows if r["enter_ms"] == 220 and r["exit_ms"] == 900), None)
    if not r0 or not r900:
        return
    print("\n=== 0 ms vs 900 ms exit-delay comparison (enter_ms=220) ===")
    print(f"{'metric':<22}  {'exit=0 ms':>10}  {'exit=900 ms':>12}")
    print("-" * 48)
    for key, label in [
        ("shifts_per_min",  "shifts/min"),
        ("wrong_collapses", "wrong_collapses/min"),
        ("absorbed",        "absorbed dropouts"),
        ("exit_delay_ms",   "exit_delay_ms"),
    ]:
        print(f"  {label:<20}  {r0[key]:>10.2f}  {r900[key]:>12.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",     default="hide_out/eval")
    ap.add_argument("--seed",    type=int, default=7)
    ap.add_argument("--trials",  type=int, default=N_TRIALS)
    a = ap.parse_args()

    rows = run(seed=a.seed, n_trials=a.trials)

    print("\n=== Noise / Hysteresis Ablation [SIMULATED] ===")
    print_table(rows)
    print(f"\n{TRADEOFF}")

    print_exit_comparison(rows)

    csv_path   = save_csv(rows, a.out)
    params_path = save_noise_params_txt(a.seed, a.out)
    print(f"\nCSV    → {csv_path}")
    print(f"Params → {params_path}")

    png = try_save_chart(rows, a.out)
    if png:
        print(f"Chart  → {png} (and noise_wrong_collapses.png)")
    else:
        print("Chart skipped (matplotlib not available)")


if __name__ == "__main__":
    main()
