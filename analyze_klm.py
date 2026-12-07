"""
Keystroke-Level Model (KLM) time predictions for the 6 HIDe study tasks × 4 conditions.

ALL RESULTS ARE SIMULATED / PREDICTED from layout geometry and standard KLM literature
constants. No users were involved and no user data was collected or used.

Assumptions (documented here and in the README):
* Cursor start: canvas centre (640, 343 px).
* Free-hand position for near layout: (900, 350 px), mid-right of canvas.
* Fitts constants  a=0.1 s, b=0.15 s/bit  (Card, Moran & Newell 1980, Table 8.1).
* Button effective width W = 44 px (matches layout grid).
* B / K operator (button click / keystroke): 0.2 s.
* H operator (hand-to-device or home): 0.4 s.
* M operator (mental preparation): 1.2 s, scaled by
    Hick(n_cond) / Hick(n_static)  where  Hick(n) = log2(n+1)
  — fewer visible controls in the near layout reduce decision time.
* Size task: 3 × size+ presses to advance from default brush size (~12) to >= 30.
* Ellipse is not in NEAR_TOOLS, so adaptive/smart must first open the full layout
  (second hand appears), adding one ENTER_MS delay on top of the initial delay.
* Manual condition adds one K (T-key press, 0.2 s) + ENTER_MS before the first action.
* Adaptive / smart add ENTER_MS (220 ms by default) before the first layout action.
* No dwell-to-click overhead is modelled (normal pointing + click assumed).
"""
import argparse
import csv
import math
import os
import sys

from hide_app import config as C
from hide_app.layout import build_layout, near_target

# ---------------------------------------------------------------------------
# KLM constants (parameters)
# ---------------------------------------------------------------------------
KLM_A = 0.1          # Fitts intercept (s)
KLM_B = 0.15         # Fitts slope (s/bit)
KLM_K = 0.2          # keystroke / button click (s)
KLM_H = 0.4          # hand switch / home (s)
KLM_M_BASE = 1.2     # mental preparation base (s)

CURSOR_START = (640, 343)      # canvas centre
HAND_POS     = (900, 350)      # typical free-hand position in near layout


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fitts_id(dist, width=44.0):
    return math.log2(dist / width + 1)


def fitts_mt(dist, width=44.0, a=KLM_A, b=KLM_B):
    return a + b * fitts_mt_id(dist, width)


def fitts_mt_id(dist, width=44.0, a=KLM_A, b=KLM_B):
    return a + b * fitts_id(dist, width)


def _pt(dist, width=44.0):
    """Fitts pointing time (seconds)."""
    return KLM_A + KLM_B * fitts_id(dist, width)


def dist_to(start, centre):
    return math.dist(start, centre)


def _button_centre(buttons, bid):
    for b in buttons:
        if b.id == bid:
            return b.centre
    return None


def _n_interactive(buttons):
    return sum(1 for b in buttons if b.kind != "static")


def hick(n):
    return math.log2(n + 1)


def _m_scaled(n_cond, n_static):
    return KLM_M_BASE * (hick(n_cond) / hick(n_static))


# ---------------------------------------------------------------------------
# Build reference layouts once
# ---------------------------------------------------------------------------

def _full_buttons():
    return build_layout("full", tools_side="left")


def _near_buttons(hand_px):
    return build_layout("near", near_xy=near_target(hand_px))


FULL_BTNS = _full_buttons()
NEAR_BTNS = _near_buttons(HAND_POS)
N_STATIC_FULL = _n_interactive(FULL_BTNS)
N_NEAR         = _n_interactive(NEAR_BTNS)


def _p(buttons, bid, start=CURSOR_START):
    """Return Fitts pointing time from start to button bid."""
    c = _button_centre(buttons, bid)
    if c is None:
        raise ValueError(f"Button {bid!r} not in layout")
    return _pt(dist_to(start, c))


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------
# Each task is a list of (op_type, value) pairs:
#   ('M', scale)     mental prep (1.2 * scale)
#   ('P', seconds)   pointing (Fitts time)
#   ('B', n)         n button clicks  (n * 0.2 s)
#   ('H', 1)         hand switch      (0.4 s)
#   ('delay', s)     fixed delay (layout appear, etc.)

def _task_ops(task_id, condition, m_scale_full, m_scale_near,
              enter_s, ellipse_enter_s):
    """Return (ops_list, description) for the given task×condition."""

    # Pointing times in full and near layouts
    def pf(bid):   return _p(FULL_BTNS, bid)
    def pn(bid):   return _p(NEAR_BTNS, bid)

    is_full  = condition in ("static", "manual")
    is_near  = condition in ("adaptive", "smart")
    ms_full  = m_scale_full
    ms_near  = m_scale_near
    enter    = enter_s
    ellipse_e = ellipse_enter_s

    # For full-layout conditions, enter is 0 (static) or manual_overhead (manual).
    full_prefix = [("delay", enter)] if (is_full and enter > 0) else []
    near_prefix = [("delay", enter)]

    if task_id == "pick_coral":
        if is_full:
            ops = full_prefix + [("M", ms_full), ("P", pf("color0")), ("B", 1)]
        else:
            ops = near_prefix + [("M", ms_near), ("P", pn("color0")), ("B", 1)]

    elif task_id == "paint_stroke":
        # Point to canvas, draw stroke (press + drag + release)
        # Canvas centre is CURSOR_START so pointing distance ≈ 0; use 50 px minimum
        canvas_p = _pt(50)
        if is_full:
            ops = full_prefix + [("M", ms_full), ("P", canvas_p), ("B", 1), ("P", canvas_p), ("B", 1)]
        else:
            ops = near_prefix + [("M", ms_near), ("P", canvas_p), ("B", 1), ("P", canvas_p), ("B", 1)]

    elif task_id == "set_size":
        # 3 × (point to size+ then click)
        if is_full:
            ps = pf("size+")
            ops = full_prefix + [("M", ms_full)] + [("P", ps), ("B", 1)] * 3
        else:
            ps = pn("size+")
            ops = near_prefix + [("M", ms_near)] + [("P", ps), ("B", 1)] * 3

    elif task_id == "choose_eraser":
        if is_full:
            ops = full_prefix + [("M", ms_full), ("P", pf("eraser")), ("B", 1)]
        else:
            ops = near_prefix + [("M", ms_near), ("P", pn("eraser")), ("B", 1)]

    elif task_id == "choose_ellipse":
        # Ellipse is not in NEAR_TOOLS; adaptive/smart must open full layout (second hand)
        if is_full:
            ops = full_prefix + [("M", ms_full), ("P", pf("ellipse")), ("B", 1)]
        else:
            ops = near_prefix + [("delay", ellipse_e),
                                  ("M", ms_full), ("P", pf("ellipse")), ("B", 1)]

    elif task_id == "undo":
        if is_full:
            ops = full_prefix + [("M", ms_full), ("P", pf("undo")), ("B", 1)]
        else:
            ops = near_prefix + [("M", ms_near), ("P", pn("undo")), ("B", 1)]

    else:
        raise ValueError(f"Unknown task {task_id!r}")

    return ops


def _ops_time(ops):
    t = 0.0
    for kind, val in ops:
        if kind == "M":
            t += KLM_M_BASE * val
        elif kind in ("P", "delay"):
            t += val
        elif kind == "B":
            t += val * KLM_K
        elif kind == "H":
            t += val * KLM_H
    return t


def _ops_breakdown(ops):
    """Return per-operator-class subtotals (seconds) for one sequence of ops."""
    b = dict(pointing_s=0.0, clicks_s=0.0, mental_s=0.0,
             hand_switch_s=0.0, hand_appear_s=0.0, dwell_s=0.0)
    for kind, val in ops:
        if kind == "P":
            b["pointing_s"] += val
        elif kind == "B":
            b["clicks_s"] += val * KLM_K
        elif kind == "M":
            b["mental_s"] += KLM_M_BASE * val
        elif kind == "H":
            b["hand_switch_s"] += val * KLM_H
        elif kind == "delay":
            b["hand_appear_s"] += val
    b["total_s"] = sum(b.values())
    return {k: round(v, 3) for k, v in b.items()}


TASKS = [
    ("pick_coral",    "Pick coral colour"),
    ("paint_stroke",  "Paint a stroke"),
    ("set_size",      "Set size >= 30"),
    ("choose_eraser", "Choose eraser"),
    ("choose_ellipse","Choose ellipse tool"),
    ("undo",          "Undo"),
]

CONDITIONS = ["static", "manual", "adaptive", "smart"]


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run(enter_ms=C.ENTER_MS, seed=7):
    """Return results dict. Seed is accepted for API compatibility."""
    enter_s = enter_ms / 1000.0

    # Manual condition adds K press (T) + ENTER delay
    manual_overhead = KLM_K + enter_s

    m_full = 1.0                            # Hick scale for full layout (reference)
    m_near = hick(N_NEAR) / hick(N_STATIC_FULL)

    cond_overhead = {
        "static":   0.0,
        "manual":   manual_overhead,
        "adaptive": enter_s,
        "smart":    enter_s,
    }

    rows = []
    BREAKDOWN_KEYS = ["pointing_s", "clicks_s", "mental_s",
                      "hand_switch_s", "hand_appear_s", "dwell_s", "total_s"]
    for task_id, task_label in TASKS:
        row = {"task": task_label}
        for cond in CONDITIONS:
            ops = _task_ops(task_id, cond,
                            m_scale_full=m_full,
                            m_scale_near=m_near,
                            enter_s=cond_overhead[cond],
                            ellipse_enter_s=enter_s)
            t = _ops_time(ops)
            row[cond] = round(t, 3)
            bd = _ops_breakdown(ops)
            for k in BREAKDOWN_KEYS:
                row[f"{cond}_{k}"] = bd[k]
        rows.append(row)

    # Totals
    totals = {"task": "TOTAL (simulated)"}
    for cond in CONDITIONS:
        totals[cond] = round(sum(r[cond] for r in rows), 3)
        for k in BREAKDOWN_KEYS:
            totals[f"{cond}_{k}"] = round(sum(r[f"{cond}_{k}"] for r in rows), 3)
    rows.append(totals)

    return {
        "rows": rows,
        "n_static": N_STATIC_FULL,
        "n_near": N_NEAR,
        "m_near_scale": round(m_near, 3),
        "enter_s": enter_s,
        "breakdown_keys": BREAKDOWN_KEYS,
    }


def print_table(rows):
    hdr = f"{'Task':<28}" + "".join(f"{c:>10}" for c in CONDITIONS)
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        line = f"{r['task']:<28}" + "".join(f"{r[c]:>10.3f}" for c in CONDITIONS)
        print(line)


def save_csv(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "klm.csv")
    BREAKDOWN_KEYS = ["pointing_s", "clicks_s", "mental_s",
                      "hand_switch_s", "hand_appear_s", "dwell_s", "total_s"]
    extra = [f"{c}_{k}" for c in CONDITIONS for k in BREAKDOWN_KEYS]
    all_fields = ["task"] + CONDITIONS + extra
    # Only include fields present in rows (older callers may not have breakdown)
    sample = rows[0] if rows else {}
    fields = [f for f in all_fields if f in sample or f == "task"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def save_constants_txt(result, out_dir):
    """Write every KLM operator constant, its value, and source to klm_constants.txt."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "klm_constants.txt")
    lines = [
        "KLM Operator Constants — HIDe Evaluation",
        "==========================================",
        f"Source: Card, Moran & Newell (1980), Table 8.1 (unless noted)",
        "",
        f"KLM_A (Fitts intercept)   = {KLM_A} s",
        f"KLM_B (Fitts slope)       = {KLM_B} s/bit",
        f"KLM_K (button click)      = {KLM_K} s   [B/K operator]",
        f"KLM_H (hand switch/home)  = {KLM_H} s   [H operator]",
        f"KLM_M_BASE (mental prep)  = {KLM_M_BASE} s   [M operator, unscaled]",
        "",
        "Derived parameters:",
        f"  Cursor start            = {CURSOR_START} px (canvas centre)",
        f"  Free-hand position      = {HAND_POS} px (mid-right of canvas)",
        f"  Button effective width  = 44 px",
        f"  N_full (interactive)    = {result['n_static']} controls",
        f"  N_near (interactive)    = {result['n_near']} controls",
        f"  M-scale near            = {result['m_near_scale']}",
        f"    (= Hick(N_near)/Hick(N_full) = log2({result['n_near']}+1)/log2({result['n_static']}+1))",
        f"  ENTER_MS delay          = {round(result['enter_s']*1000)} ms",
        "",
        "Operator mapping:",
        "  P (pointing)   = KLM_A + KLM_B * log2(D/W + 1)   [Fitts' law]",
        "  B (click)      = KLM_K = 0.2 s",
        "  M (mental)     = KLM_M_BASE * Hick_scale",
        "  H (hand)       = KLM_H = 0.4 s",
        "  delay          = fixed overhead (layout appear / keyboard toggle)",
        "  dwell          = 0.0 s (not modelled; standard P+B assumed)",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def try_save_chart(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    task_rows = [r for r in rows if r["task"] != "TOTAL (simulated)"]
    labels = [r["task"] for r in task_rows]
    x = np.arange(len(labels))
    w = 0.18
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#8899cc", "#99bb88", "#ddaa77", "#cc8899"]
    for i, cond in enumerate(CONDITIONS):
        vals = [r[cond] for r in task_rows]
        ax.bar(x + (i - 1.5) * w, vals, w, label=cond, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("KLM-predicted task completion times [SIMULATED]")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "klm.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


ASSUMPTIONS = [
    f"Cursor start: canvas centre {CURSOR_START}",
    f"Free-hand position (near layout): {HAND_POS}",
    f"Fitts constants: a={KLM_A} s, b={KLM_B} s/bit  (Card, Moran & Newell 1980)",
    f"Button width W=44 px; B/K=0.2 s; H=0.4 s; M_base=1.2 s",
    "M scaled by Hick(n_cond)/Hick(n_static) — fewer controls → faster decision",
    "Size task: 3 × size+ clicks to reach brush size ≥ 30 (from default ~12)",
    "Ellipse task: near-layout conditions add one extra ENTER_MS delay (second hand needed)",
    "Manual condition adds K (T-key) + ENTER_MS overhead before first action",
    "No dwell-to-click overhead; standard pointing + click assumed",
    "ALL RESULTS ARE SIMULATED / PREDICTED — no user data collected or used",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="hide_out/eval", help="output directory")
    ap.add_argument("--enter-ms", type=int, default=C.ENTER_MS)
    ap.add_argument("--seed", type=int, default=7, help="random seed (unused here)")
    a = ap.parse_args()

    result = run(enter_ms=a.enter_ms, seed=a.seed)
    rows = result["rows"]

    print("\n=== KLM Predicted Task Completion Times [SIMULATED] ===")
    print_table(rows)
    print(f"\nControls visible — full: {result['n_static']}, near: {result['n_near']}")
    print(f"Hick M-scale for near layout: {result['m_near_scale']:.3f}")

    # % change vs static (totals row)
    totals = rows[-1]
    s_ref = totals["static"]
    print("\n=== Totals and % change vs static ===")
    print(f"{'Condition':<12}  {'Total (s)':>10}  {'vs static':>10}")
    for cond in CONDITIONS:
        t = totals[cond]
        pct = (t - s_ref) / s_ref * 100 if s_ref else 0.0
        mark = f"{pct:+.1f}%" if cond != "static" else "  reference"
        print(f"  {cond:<10}  {t:>10.3f}  {mark:>10}")

    csv_path = save_csv(rows, a.out)
    const_path = save_constants_txt(result, a.out)
    print(f"\nCSV       → {csv_path}")
    print(f"Constants → {const_path}")

    png_path = try_save_chart(rows, a.out)
    if png_path:
        print(f"Chart     → {png_path}")
    else:
        print("Chart skipped (matplotlib not available)")

    print("\nAssumptions:")
    for line in ASSUMPTIONS:
        print(f"  • {line}")


if __name__ == "__main__":
    main()
