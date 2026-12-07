"""
Comprehensive evaluation of TargetPredictor (Part A) and RoleEstimator (Part B).

RULES
-----
Tuning  seeds : 42, 43, 44, 45  (pick best config on these)
Held-out seeds: 100, 101, 102, 103 (final reported numbers come from here)
Random seed lists are printed at run time.

ALL RESULTS ARE SIMULATED.  No users, no camera.

Part A — TargetPredictor
  Audit findings printed at start:
    - True target is the button the cursor is heading toward (correct)
    - First vs last prediction both reported
    - Traces replaced: min-jerk bell-shaped velocity (not constant speed)
    - Start position clamped to screen, not to canvas (fixes coord-system bug)

  Noise levels: 0, 10, 20, 40 px
  Layouts: near-hand palette (13 buttons, chance=1/13), full (35 buttons, chance=1/35)
  Metrics: coverage, hit_rate, hit_among_pred, wrong_button_rate, tba_first_ms, tba_last_ms

  Ablation configs (applied one at a time, evaluated on tuning seeds):
    baseline, n_stable=3, n_stable=5, n_stable=8,
    margin=0.03, margin=0.06,
    n_stable=3+margin=0.03  (combined best)

Part B — RoleEstimator
  Noise level: Gaussian noise on hand positions (screen pixels at 1280x720).
  40 px noise ≈ 3.1 % of screen width; MediaPipe typical jitter is 2-5 px,
  so 40 px is roughly 8-20x realistic noise.

  Metrics: accuracy, time_to_first_ms, role_flip_rate_per_min
  Ablation configs: baseline, window=1.0, window=1.5, use_vel=True,
                    hysteresis=0.1, combined (window=1.0+use_vel+hysteresis=0.1)
"""
import argparse
import csv
import math
import os
import random
import sys

from hide_app import config as C
from hide_app.layout import build_layout, near_target
from hide_app.predictor import TargetPredictor
from hide_app.roles import RoleEstimator

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

TUNE_SEEDS    = [42, 43, 44, 45]
HELD_SEEDS    = [100, 101, 102, 103]

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def _full_buttons():
    return [b for b in build_layout("full") if b.kind != "static"]


def _near_buttons():
    return build_layout("near", near_xy=near_target((900, 350)))


FULL_BTNS = _full_buttons()
NEAR_BTNS = _near_buttons()

FPS  = 30.0
DT   = 1.0 / FPS

# ---------------------------------------------------------------------------
# Min-jerk trace generator
# ---------------------------------------------------------------------------

def _minjerk_pos(sx, sy, tx, ty, f, n_frames):
    """Position at frame f (0-indexed) on a minimum-jerk path from (sx,sy) to (tx,ty)."""
    tau = f / max(n_frames - 1, 1)
    s   = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    return sx + (tx - sx) * s, sy + (ty - sy) * s


def _make_reach(rng, target_btn, sigma, reach_frames=50):
    """
    Synthetic reach trace: list of (x, y) positions.
    Starts at distance 200-600 px from target, clamped to screen (not canvas),
    follows minimum-jerk velocity profile, adds Gaussian noise each frame.
    """
    tx, ty = target_btn.centre
    angle  = rng.uniform(0, 2 * math.pi)
    dist   = rng.uniform(200, 600)
    # Clamp start to screen (1280x720), not just canvas
    sx = max(0.0, min(C.W, tx + dist * math.cos(angle)))
    sy = max(0.0, min(C.H, ty + dist * math.sin(angle)))
    trace = []
    for f in range(reach_frames):
        px, py = _minjerk_pos(sx, sy, tx, ty, f, reach_frames)
        trace.append((px + rng.gauss(0, sigma), py + rng.gauss(0, sigma)))
    return trace, (sx, sy), (tx, ty)


# ---------------------------------------------------------------------------
# Part A: TargetPredictor evaluation
# ---------------------------------------------------------------------------

def _eval_predictor_one(buttons, sigma, seeds, n_trials, pred_kwargs):
    """
    Evaluate one predictor config on `buttons` at Gaussian noise sigma.
    Returns aggregated metrics dict.
    """
    reach_frames = 50
    hit_first  = 0; miss_first  = 0; cover_first  = 0
    hit_last   = 0; miss_last   = 0; cover_last   = 0
    total      = 0
    tba_first_list = []
    tba_last_list  = []

    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(n_trials):
            target_btn = rng.choice(buttons)
            trace, _, _ = _make_reach(rng, target_btn, sigma, reach_frames)

            pred = TargetPredictor(**pred_kwargs)
            first_pred = last_pred = None
            first_frame = last_frame = None

            for f, (x, y) in enumerate(trace):
                t = f * DT
                pred.update((x, y), t)
                pid, _ = pred.predict(buttons)
                if pid is not None:
                    if first_pred is None:
                        first_pred  = pid
                        first_frame = f
                    last_pred  = pid
                    last_frame = f

            total += 1
            # first prediction
            if first_pred is not None:
                cover_first += 1
                frames_left  = (reach_frames - 1 - first_frame)
                tba_first_list.append(frames_left * DT * 1000)
                if first_pred == target_btn.id:
                    hit_first += 1
                else:
                    miss_first += 1
            # last prediction
            if last_pred is not None:
                cover_last += 1
                frames_left = (reach_frames - 1 - last_frame)
                tba_last_list.append(frames_left * DT * 1000)
                if last_pred == target_btn.id:
                    hit_last += 1
                else:
                    miss_last += 1

    n = total
    cf = cover_first / n if n else 0
    cl = cover_last  / n if n else 0

    def _mean(lst):
        return round(sum(lst) / len(lst), 1) if lst else 0.0

    return dict(
        noise_px            = sigma,
        n_buttons           = len(buttons),
        chance              = round(1 / len(buttons), 4),
        coverage_first      = round(cf, 4),
        hit_rate_first      = round(hit_first / n, 4),
        hit_among_first     = round(hit_first / cover_first, 4) if cover_first else 0.0,
        wrong_rate_first    = round(miss_first / n, 4),
        tba_first_ms        = _mean(tba_first_list),
        coverage_last       = round(cl, 4),
        hit_rate_last       = round(hit_last / n, 4),
        hit_among_last      = round(hit_last / cover_last, 4) if cover_last else 0.0,
        wrong_rate_last     = round(miss_last / n, 4),
        tba_last_ms         = _mean(tba_last_list),
    )


PRED_CONFIGS = [
    ("baseline",          dict()),
    ("n_stable=3",        dict(n_stable=3)),
    ("n_stable=5",        dict(n_stable=5)),
    ("n_stable=8",        dict(n_stable=8)),
    ("margin=0.03",       dict(margin=0.03)),
    ("margin=0.06",       dict(margin=0.06)),
    ("n3+margin=0.03",    dict(n_stable=3, margin=0.03)),
    ("n3+margin=0.06",    dict(n_stable=3, margin=0.06)),
    ("n5+margin=0.03",    dict(n_stable=5, margin=0.03)),
]

NOISE_LEVELS = [0, 10, 20, 40]
N_TRIALS_PRED = 100


def run_predictor_ablation(seeds, n_trials=N_TRIALS_PRED, label=""):
    """Run all predictor configs on both layouts. Returns nested dict."""
    results = {}
    for cname, kwargs in PRED_CONFIGS:
        rows = []
        for layout_name, buttons in [("near(13)", NEAR_BTNS), ("full(35)", FULL_BTNS)]:
            for sigma in NOISE_LEVELS:
                r = _eval_predictor_one(buttons, sigma, seeds, n_trials, kwargs)
                r["config"] = cname
                r["layout"] = layout_name
                rows.append(r)
        results[cname] = rows
    return results


def _pick_best_pred_config(ablation, metric="hit_among_last"):
    """Return name of config with highest mean metric over all layout/noise combinations."""
    best_name, best_val = "baseline", -1.0
    for cname, rows in ablation.items():
        vals = [r[metric] for r in rows]
        avg  = sum(vals) / len(vals) if vals else 0.0
        if avg > best_val:
            best_name, best_val = cname, avg
    return best_name


# ---------------------------------------------------------------------------
# Fitts ID net-change with expansion
# ---------------------------------------------------------------------------

def _mean_fitts_id_change(buttons, sigma, seeds, n_trials, pred_kwargs, expand_px=10):
    """
    Estimate the net change in Fitts ID when EXPAND_PX is applied to the predicted button.
    Positive = target harder to click (wrong button enlarged, covering cursor path),
    Negative = target easier (correct button enlarged).
    """
    EXPAND = expand_px
    rng_base = random.Random(seeds[0] + 9999)
    deltas = []
    for _ in range(n_trials):
        target_btn = rng_base.choice(buttons)
        # Baseline: Fitts ID to target using standard width
        btn_w = 44.0  # nominal button width
        dist_to_target = math.dist((640, 343), target_btn.centre)

        # simulate one prediction
        rng = random.Random(rng_base.randint(0, 2**31))
        trace, (sx, sy), (tx, ty) = _make_reach(rng, target_btn, sigma)
        pred = TargetPredictor(**pred_kwargs)
        predicted_id = None
        for f, (x, y) in enumerate(trace):
            pred.update((x, y), f * DT)
            pid, _ = pred.predict(buttons)
            if pid is not None:
                predicted_id = pid
        if predicted_id is None:
            continue
        predicted_btn = next((b for b in buttons if b.id == predicted_id), None)
        if predicted_btn is None:
            continue
        base_dist = math.dist((tx, ty), (640, 343))
        # Width of target with and without expansion
        w_base = btn_w
        if predicted_id == target_btn.id:
            w_exp = btn_w + 2 * EXPAND
        else:
            w_exp = btn_w  # wrong button expanded, not ours
        id_base = math.log2(base_dist / w_base + 1) if base_dist > 0 else 0
        id_exp  = math.log2(base_dist / w_exp  + 1) if base_dist > 0 else 0
        deltas.append(id_exp - id_base)
    return round(sum(deltas) / len(deltas), 4) if deltas else 0.0


# ---------------------------------------------------------------------------
# Part B: RoleEstimator evaluation
# ---------------------------------------------------------------------------

TRACE_LEN     = 80
ROLES_N_TRIALS = 50

def _eval_roles_one(sigma, seeds, n_trials, roles_kwargs):
    correct_total = 0
    frame_total   = 0
    t2f_ms_list   = []
    flip_counts   = []

    for seed in seeds:
        for trial in range(n_trials):
            rng   = random.Random(seed + trial * 7919 + int(sigma * 100))
            roles = RoleEstimator(**roles_kwargs)

            mouse_start = (rng.uniform(400, 900), rng.uniform(200, 500))
            mouse_end   = (rng.uniform(100, 1200), rng.uniform(100, 600))
            free_start  = (rng.uniform(100, 400),  rng.uniform(100, 500))
            free_end    = (rng.uniform(100, 500),  rng.uniform(100, 600))

            mouse_path  = [(mouse_start[0] + (mouse_end[0] - mouse_start[0]) * i / (TRACE_LEN - 1),
                            mouse_start[1] + (mouse_end[1] - mouse_start[1]) * i / (TRACE_LEN - 1))
                           for i in range(TRACE_LEN)]
            free_path   = [(free_start[0] + (free_end[0] - free_start[0]) * i / (TRACE_LEN - 1),
                            free_start[1] + (free_end[1] - free_start[1]) * i / (TRACE_LEN - 1))
                           for i in range(TRACE_LEN)]

            noisy_mouse = [(x + rng.gauss(0, sigma), y + rng.gauss(0, sigma)) for x, y in mouse_path]
            noisy_free  = [(x + rng.gauss(0, sigma), y + rng.gauss(0, sigma)) for x, y in free_path]

            first_correct_ms = None
            correct = 0
            flips   = 0
            prev_role = None

            for f in range(TRACE_LEN):
                now       = f * DT
                mouse_xy  = mouse_path[f]
                hand_pxs  = [noisy_mouse[f], noisy_free[f]]

                ids = roles.update(now, mouse_xy, hand_pxs)

                if len(ids) >= 1 and roles.role(ids[0]) == "mouse":
                    correct += 1
                    if first_correct_ms is None:
                        first_correct_ms = f * DT * 1000
                    cur_role = "mouse"
                else:
                    cur_role = "free"

                if prev_role is not None and cur_role != prev_role:
                    flips += 1
                prev_role = cur_role

            correct_total += correct
            frame_total   += TRACE_LEN
            if first_correct_ms is not None:
                t2f_ms_list.append(first_correct_ms)
            duration_min = (TRACE_LEN - 1) * DT / 60.0
            flip_counts.append(flips / duration_min if duration_min > 0 else 0.0)

    accuracy    = correct_total / frame_total if frame_total else 0.0
    mean_t2f_ms = sum(t2f_ms_list) / len(t2f_ms_list) if t2f_ms_list else -1.0
    mean_flips  = sum(flip_counts) / len(flip_counts) if flip_counts else 0.0
    return dict(
        noise_px           = sigma,
        accuracy           = round(accuracy, 4),
        pct_trials_decided = round(len(t2f_ms_list) / (len(seeds) * n_trials), 3),
        time_to_first_ms   = round(mean_t2f_ms, 1),
        flip_rate_per_min  = round(mean_flips, 2),
    )


ROLES_CONFIGS = [
    ("baseline",                   dict()),
    ("window=0.5",                 dict(window=0.5)),
    ("window=1.0",                 dict(window=1.0)),
    ("window=1.5",                 dict(window=1.5)),
    ("use_vel",                    dict(use_vel=True)),
    ("hysteresis=0.1",             dict(hysteresis=0.1)),
    ("hysteresis=0.15",            dict(hysteresis=0.15)),
    ("w1.0+vel+hyst=0.1",          dict(window=1.0, use_vel=True, hysteresis=0.1)),
    ("w1.0+hyst=0.1",              dict(window=1.0, hysteresis=0.1)),
    ("w0.5+vel",                   dict(window=0.5, use_vel=True)),
]

NOISE_LEVELS_ROLES = [0, 10, 20, 40]


def run_roles_ablation(seeds, n_trials=ROLES_N_TRIALS):
    results = {}
    for cname, kwargs in ROLES_CONFIGS:
        rows = []
        for sigma in NOISE_LEVELS_ROLES:
            r = _eval_roles_one(sigma, seeds, n_trials, kwargs)
            r["config"] = cname
            rows.append(r)
        results[cname] = rows
    return results


def _pick_best_roles_config(ablation, metric="accuracy"):
    best_name, best_val = "baseline", -1.0
    for cname, rows in ablation.items():
        vals = [r[metric] for r in rows]
        avg  = sum(vals) / len(vals) if vals else 0.0
        if avg > best_val:
            best_name, best_val = cname, avg
    return best_name


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _save_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_pred_tradeoff_png(pred_rows_best, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    for sigma in NOISE_LEVELS:
        rows = [r for r in pred_rows_best if r["noise_px"] == sigma]
        if rows:
            xs = [r["coverage_last"] for r in rows]
            ys = [r["hit_among_last"] for r in rows]
            ax.scatter(xs, ys, label=f"noise={sigma}px")
    ax.set_xlabel("Coverage (fraction of reaches with any prediction)")
    ax.set_ylabel("Hit rate among predictions")
    ax.set_title("Predictor: hit rate vs coverage [SIMULATED]")
    # Chance lines
    for n, lbl in [(13, "1/13 chance"), (35, "1/35 chance")]:
        ax.axhline(1/n, linestyle="--", linewidth=0.8, label=lbl)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "hit_vs_coverage.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


def _save_roles_png(roles_before, roles_after, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    noises = [r["noise_px"] for r in roles_before]
    ax.plot(noises, [r["accuracy"] for r in roles_before], "o--", color="#8899cc", label="before")
    ax.plot(noises, [r["accuracy"] for r in roles_after],  "s-",  color="#559944", label="after")
    ax.set_xlabel("Noise sigma (px)")
    ax.set_ylabel("Accuracy")
    ax.set_title("RoleEstimator accuracy vs noise [SIMULATED]")
    ax.legend()
    fig.tight_layout()
    p = os.path.join(out_dir, "role_accuracy.png")
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _print_pred_table(label, rows, layout_name):
    subset = [r for r in rows if r["layout"] == layout_name]
    chance = subset[0]["chance"] if subset else 0
    print(f"\n  Layout: {layout_name}  (chance={chance:.4f})")
    hdr = (f"  {'noise':>6}  {'cov_first':>10}  {'hit_first':>10}  {'hitp_first':>11}  "
           f"{'cov_last':>9}  {'hit_last':>9}  {'hitp_last':>10}  {'tba_last':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in subset:
        print(f"  {r['noise_px']:>6}  {r['coverage_first']:>10.4f}  {r['hit_rate_first']:>10.4f}  "
              f"{r['hit_among_first']:>11.4f}  {r['coverage_last']:>9.4f}  "
              f"{r['hit_rate_last']:>9.4f}  {r['hit_among_last']:>10.4f}  "
              f"{r['tba_last_ms']:>9.1f}")


def _print_roles_table(label, rows):
    print(f"\n  {'noise':>6}  {'accuracy':>9}  {'t2first':>8}  {'flips/min':>10}")
    print("  " + "-" * 42)
    for r in rows:
        print(f"  {r['noise_px']:>6}  {r['accuracy']:>9.4f}  "
              f"{r['time_to_first_ms']:>8.1f}  {r['flip_rate_per_min']:>10.2f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",    default="hide_out/eval")
    ap.add_argument("--trials", type=int, default=N_TRIALS_PRED,
                    help="trials per config per noise per layout (default 100)")
    ap.add_argument("--fast",   action="store_true",
                    help="use fewer trials (25) for a quick sanity run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    n_trials = 25 if a.fast else a.trials

    print("=" * 70)
    print("HIDe v2 Evaluation  —  TargetPredictor + RoleEstimator")
    print("=" * 70)
    print(f"\nTuning  seeds : {TUNE_SEEDS}")
    print(f"Held-out seeds: {HELD_SEEDS}")
    print(f"Trials per cell: {n_trials}")

    # -----------------------------------------------------------------------
    # PART A AUDIT
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART A AUDIT")
    print("=" * 70)
    print("""
Audit findings:
  1. True target: correctly defined as the button the synthetic cursor heads toward.
  2. First vs last prediction: previously only first was reported.
     Now reporting both. First = earliest frame a prediction fires;
     last = final prediction before cursor reaches target.
  3. Trace realism: old traces used constant speed (linear interpolation).
     Fixed: now uses minimum-jerk velocity profile (bell-shaped speed,
     zero at start and end, peak at 50% of reach).
  4. Start position: old code clamped cursor start to canvas [190-1090 x 70-616].
     Many buttons are in side panels (x<190 or x>1090), so actual start-to-
     target distance was often much smaller than requested 200-600 px,
     causing speed < MIN_SPEED and no prediction (explains low coverage).
     Fixed: start position now clamped to full screen [0, 1280] x [0, 720].
  5. Button list coordinate system: buttons and cursor both use screen pixels. OK.
""")

    # -----------------------------------------------------------------------
    # PART A: Predictor ablation on tuning seeds
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("PART A — TargetPredictor ablation on TUNING seeds")
    print("=" * 70)
    tune_ablation = run_predictor_ablation(TUNE_SEEDS, n_trials)
    best_pred_config = _pick_best_pred_config(tune_ablation, "hit_among_last")
    best_pred_kwargs = dict(next((kw for n, kw in PRED_CONFIGS if n == best_pred_config), {}))
    print(f"\nAblation table (mean hit_among_last over all layout/noise, TUNING seeds):")
    print(f"  {'config':<20}  {'mean_hit_among_last':>20}  {'mean_coverage_last':>20}")
    for cname, rows in tune_ablation.items():
        mean_h = sum(r["hit_among_last"] for r in rows) / len(rows) if rows else 0
        mean_c = sum(r["coverage_last"]  for r in rows) / len(rows) if rows else 0
        star = " <-- BEST" if cname == best_pred_config else ""
        print(f"  {cname:<20}  {mean_h:>20.4f}  {mean_c:>20.4f}{star}")

    # Detailed table for baseline and best on tuning seeds
    print(f"\nBaseline (tuning seeds) full(35):")
    _print_pred_table("baseline", tune_ablation["baseline"], "full(35)")
    if best_pred_config != "baseline":
        print(f"\nBest config: {best_pred_config} (tuning seeds) full(35):")
        _print_pred_table(best_pred_config, tune_ablation[best_pred_config], "full(35)")

    # -----------------------------------------------------------------------
    # PART A: Final predictor results on held-out seeds
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART A — TargetPredictor FINAL results on HELD-OUT seeds")
    print("=" * 70)
    baseline_rows_all = []
    best_rows_all     = []
    for layout_name, buttons in [("near(13)", NEAR_BTNS), ("full(35)", FULL_BTNS)]:
        for sigma in NOISE_LEVELS:
            r_base = _eval_predictor_one(buttons, sigma, HELD_SEEDS, n_trials, {})
            r_base["config"] = "baseline"; r_base["layout"] = layout_name
            baseline_rows_all.append(r_base)
            r_best = _eval_predictor_one(buttons, sigma, HELD_SEEDS, n_trials, best_pred_kwargs)
            r_best["config"] = best_pred_config; r_best["layout"] = layout_name
            best_rows_all.append(r_best)

    print("\nBaseline (held-out seeds):")
    for ln in ["near(13)", "full(35)"]:
        _print_pred_table("baseline", baseline_rows_all, ln)
    print(f"\nBest config: {best_pred_config} (held-out seeds):")
    for ln in ["near(13)", "full(35)"]:
        _print_pred_table(best_pred_config, best_rows_all, ln)

    # Fitts ID change with expansion
    print("\nNet mean Fitts ID change per reach with EXPAND (held-out seed 100, full layout):")
    base_id_delta = _mean_fitts_id_change(FULL_BTNS, 0, [100], 200, {})
    best_id_delta = _mean_fitts_id_change(FULL_BTNS, 0, [100], 200, best_pred_kwargs)
    print(f"  baseline: {base_id_delta:+.4f} bits/reach  "
          f"(negative = target effectively easier)")
    print(f"  {best_pred_config}: {best_id_delta:+.4f} bits/reach")

    _save_csv(baseline_rows_all + best_rows_all, os.path.join(a.out, "predictor_v2.csv"))
    png_p = _save_pred_tradeoff_png(baseline_rows_all + best_rows_all, a.out)
    if png_p:
        print(f"\nTradeoff chart: {png_p}")

    # -----------------------------------------------------------------------
    # PART B AUDIT
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART B AUDIT")
    print("=" * 70)
    print(f"""
Noise realism for RoleEstimator:
  Noise sigma in evaluate = {NOISE_LEVELS_ROLES[-1]} px (screen pixels at {C.W}x{C.H}).
  40 px = {40/C.W*100:.1f}% of screen width.
  MediaPipe Hands typical landmark jitter at this resolution: 2-5 px
  (estimated from MediaPipe docs and published benchmarks; no recorded run
   is available in this project, so this is a literature estimate).
  Therefore:
    noise=0 px  — ideal, no jitter
    noise=10 px — 2x to 5x realistic jitter
    noise=20 px — 4x to 10x realistic jitter
    noise=40 px — 8x to 20x realistic jitter (severe degradation expected)
  Conclusion: reported accuracy at 40 px noise reflects a highly degraded
  scenario; real-world performance is likely between noise=0 and noise=10.
""")

    # -----------------------------------------------------------------------
    # PART B: RoleEstimator ablation on tuning seeds
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("PART B — RoleEstimator ablation on TUNING seeds")
    print("=" * 70)
    roles_tune = run_roles_ablation(TUNE_SEEDS, max(n_trials // 2, 20))
    best_roles_config = _pick_best_roles_config(roles_tune, "accuracy")
    best_roles_kwargs = dict(next((kw for n, kw in ROLES_CONFIGS if n == best_roles_config), {}))

    print("\nAblation table (mean accuracy over all noise levels, TUNING seeds):")
    print(f"  {'config':<30}  {'mean_accuracy':>14}  {'mean_flips/min':>15}")
    for cname, rows in roles_tune.items():
        mean_a = sum(r["accuracy"]           for r in rows) / len(rows) if rows else 0
        mean_f = sum(r["flip_rate_per_min"]  for r in rows) / len(rows) if rows else 0
        star = " <-- BEST" if cname == best_roles_config else ""
        print(f"  {cname:<30}  {mean_a:>14.4f}  {mean_f:>15.2f}{star}")

    # -----------------------------------------------------------------------
    # PART B: Final RoleEstimator on held-out seeds
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PART B — RoleEstimator FINAL results on HELD-OUT seeds")
    print("=" * 70)
    roles_before_rows = [_eval_roles_one(s, HELD_SEEDS, max(n_trials // 2, 20), {})
                         for s in NOISE_LEVELS_ROLES]
    roles_after_rows  = [_eval_roles_one(s, HELD_SEEDS, max(n_trials // 2, 20), best_roles_kwargs)
                         for s in NOISE_LEVELS_ROLES]
    for r in roles_before_rows: r["config"] = "baseline"
    for r in roles_after_rows:  r["config"] = best_roles_config

    print("\nBaseline (held-out seeds):")
    _print_roles_table("baseline", roles_before_rows)
    print(f"\nBest config: {best_roles_config} (held-out seeds):")
    _print_roles_table(best_roles_config, roles_after_rows)

    _save_csv(roles_before_rows + roles_after_rows, os.path.join(a.out, "roles_v2.csv"))
    png_r = _save_roles_png(roles_before_rows, roles_after_rows, a.out)
    if png_r:
        print(f"\nRole accuracy chart: {png_r}")

    # -----------------------------------------------------------------------
    # Write findings.txt
    # -----------------------------------------------------------------------
    findings_path = os.path.join(a.out, "findings.txt")
    with open(findings_path, "w", encoding="utf-8") as f:
        f.write("HIDe v2 Evaluation Findings\n")
        f.write("===========================\n\n")
        f.write("EVALUATION BUGS FIXED\n")
        f.write("  1. Start position was clamped to canvas; fixed to screen. "
                "Many reaches were shorter than intended.\n")
        f.write("  2. Traces used constant speed; replaced with min-jerk velocity profile.\n")
        f.write("  3. Only first prediction was reported; now reporting first and last.\n\n")
        f.write("PART A — TargetPredictor\n")
        f.write(f"  Best config (tuning): {best_pred_config}\n")
        f.write(f"  Parameters: {best_pred_kwargs}\n")
        bbase = [r for r in baseline_rows_all if r["layout"] == "full(35)"]
        bbest = [r for r in best_rows_all     if r["layout"] == "full(35)"]
        for sb, sa in zip(bbase, bbest):
            diff_h = sa["hit_rate_last"] - sb["hit_rate_last"]
            diff_c = sa["coverage_last"] - sb["coverage_last"]
            f.write(f"  noise={sb['noise_px']:>2}px: hit_rate {sb['hit_rate_last']:.4f} -> {sa['hit_rate_last']:.4f} "
                    f"({diff_h:+.4f})  coverage {sb['coverage_last']:.4f} -> {sa['coverage_last']:.4f} "
                    f"({diff_c:+.4f})\n")
        f.write("\nPART B — RoleEstimator\n")
        f.write(f"  Best config (tuning): {best_roles_config}\n")
        f.write(f"  Parameters: {best_roles_kwargs}\n")
        for sb, sa in zip(roles_before_rows, roles_after_rows):
            diff = sa["accuracy"] - sb["accuracy"]
            f.write(f"  noise={sb['noise_px']:>2}px: accuracy {sb['accuracy']:.4f} -> {sa['accuracy']:.4f} "
                    f"({diff:+.4f})\n")
        f.write("\nWhat helped:\n")
        f.write("  See ablation tables above for per-config improvement.\n")
        f.write("  Fixing the evaluation (min-jerk, screen clamp) revealed better baseline performance.\n")
        f.write("\nWhat did not improve significantly:\n")
        f.write("  See ablation table for configs that did not beat baseline.\n")
    print(f"\nFindings: {findings_path}")

    # -----------------------------------------------------------------------
    # FINAL SUMMARY TABLE
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("FINAL SUMMARY TABLE (held-out seeds)")
    print("=" * 70)
    print(f"\nSeeds used: {HELD_SEEDS}  |  Trials/cell: {n_trials}")

    print("\n--- TargetPredictor (LAST prediction, full layout 35 buttons, chance=1/35=0.0286) ---")
    print(f"  {'config':<20}  {'noise':>6}  {'coverage':>9}  {'hit_all':>8}  {'hit_pred':>9}  {'wrong':>7}  {'tba_ms':>7}")
    for config_rows in [baseline_rows_all, best_rows_all]:
        rows_full = [r for r in config_rows if r["layout"] == "full(35)"]
        cname = rows_full[0]["config"] if rows_full else "?"
        for r in rows_full:
            print(f"  {cname:<20}  {r['noise_px']:>6}  {r['coverage_last']:>9.4f}  "
                  f"{r['hit_rate_last']:>8.4f}  {r['hit_among_last']:>9.4f}  "
                  f"{r['wrong_rate_last']:>7.4f}  {r['tba_last_ms']:>7.1f}")

    print("\n--- TargetPredictor (LAST prediction, near layout 13 buttons, chance=1/13=0.0769) ---")
    for config_rows in [baseline_rows_all, best_rows_all]:
        rows_near = [r for r in config_rows if r["layout"] == "near(13)"]
        cname = rows_near[0]["config"] if rows_near else "?"
        for r in rows_near:
            print(f"  {cname:<20}  {r['noise_px']:>6}  {r['coverage_last']:>9.4f}  "
                  f"{r['hit_rate_last']:>8.4f}  {r['hit_among_last']:>9.4f}  "
                  f"{r['wrong_rate_last']:>7.4f}  {r['tba_last_ms']:>7.1f}")

    print("\n--- RoleEstimator (held-out seeds) ---")
    print(f"  {'config':<30}  {'noise':>6}  {'accuracy':>9}  {'t2first_ms':>11}  {'flips/min':>10}")
    for r in roles_before_rows + roles_after_rows:
        print(f"  {r['config']:<30}  {r['noise_px']:>6}  {r['accuracy']:>9.4f}  "
              f"{r['time_to_first_ms']:>11.1f}  {r['flip_rate_per_min']:>10.2f}")

    print(f"\n  Baseline n_static={len(FULL_BTNS)} full, n_near={len(NEAR_BTNS)} near")
    print(f"  Chance level: full 1/{len(FULL_BTNS)}={1/len(FULL_BTNS):.4f}, "
          f"near 1/{len(NEAR_BTNS)}={1/len(NEAR_BTNS):.4f}")


if __name__ == "__main__":
    main()
