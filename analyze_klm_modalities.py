"""
KLM analysis — multi-modality extension.

Adds to the existing four conditions (static, manual, adaptive, smart) four new ones:

  voice_ptt   : push-to-talk (B-key to open, word utterance, recogniser latency, B-key to mute)
  voice_open  : always-listening (utterance + recogniser latency, no key presses)
  gesture     : free-hand pose or swipe
  dwell       : Fitts pointing + 0.8 s dwell (no click)

Applicable tasks:
  voice_ptt / voice_open : pick_coral, choose_eraser, choose_ellipse, undo
  gesture                : pick_coral (fist→next colour), choose_eraser (peace), undo (swipe left)
                           NOTE: fist picks the NEXT colour only; coral is not guaranteed.
                           choose_ellipse has no gesture support → n/a.
  dwell                  : all pointing tasks except paint_stroke (requires drag, not dwell).
  paint_stroke and set_size >=30 : n/a for voice and gesture; set_size is VERY slow by dwell.

CONSTANTS (all sourced or labelled ASSUMPTION):
  K      = 0.28 s   keyboard keystroke,   Card Moran Newell 1980, avg typist
  M      = 1.35 s   mental preparation,   Card Moran Newell 1980
  H      = 0.40 s   hand switch/home,     Card Moran Newell 1980
  B      = 0.10 s   mouse button press,   Card Moran Newell 1980 (note: existing code uses 0.20 s full click)
  U      = 0.80 s   one-word utterance,   ASSUMPTION
  recog  = 0.046 s  recogniser latency,   measured from synthetic speech simulation (earlier session)
  G      = 0.40 s   gesture formation,    ASSUMPTION
  dwell  = 0.80 s   dwell threshold,      read from config.py (C.DWELL_S)
  GESTURE_COOLDOWN  = 0.80 s   read from GestureTracker.COOLDOWN (gestures.py)
  GESTURE_SWIPE_WIN = 0.35 s   read from GestureTracker.SWIPE_WIN (gestures.py)

Outputs:
  hide_out/eval/klm_modalities.csv      — task × condition table
  hide_out/eval/klm_constants.txt       — updated with all new constants
  hide_out/eval/klm_modalities.png      — grouped bar chart
  hide_out/eval/klm_voice_sensitivity.png — U and G sensitivity curves

ALL RESULTS ARE SIMULATED.  No users, no camera.
"""
import argparse
import csv
import math
import os

from hide_app import config as C
from hide_app.gestures import GestureTracker
from analyze_klm import (
    _p, _pt, _n_interactive, hick, _ops_time,
    FULL_BTNS, NEAR_BTNS, N_STATIC_FULL, N_NEAR,
    KLM_A, KLM_B, KLM_K, KLM_H, KLM_M_BASE,
    CURSOR_START, HAND_POS,
    TASKS, CONDITIONS, run as klm_run,
)

# ---------------------------------------------------------------------------
# New modality constants
# ---------------------------------------------------------------------------

KLM_K_KEY     = 0.28    # keyboard keystroke K — Card Moran Newell 1980, avg typist
KLM_B_CLICK   = 0.10    # mouse button press B — Card Moran Newell 1980 (existing analysis uses 0.20 for full click)
KLM_M_NEW     = 1.35    # mental prep M — Card Moran Newell 1980
KLM_U_DEFAULT = 0.80    # one-word utterance — ASSUMPTION
KLM_RECOG_S   = 0.046   # recogniser latency — measured, synthetic speech simulation
KLM_G_DEFAULT = 0.40    # gesture formation time — ASSUMPTION

# Read from class constants in gestures.py (not guessed)
_gt = GestureTracker
GESTURE_COOLDOWN  = _gt.COOLDOWN    # 0.8 s between events
GESTURE_SWIPE_WIN = _gt.SWIPE_WIN   # 0.35 s detection window for swipe

# Read from config.py
DWELL_S = C.DWELL_S   # 0.8 s
ENTER_S = C.ENTER_MS / 1000.0

MODALITIES = ["voice_ptt", "voice_open", "gesture", "dwell"]
ALL_CONDITIONS = CONDITIONS + MODALITIES  # for the combined CSV

VOICE_TASKS   = {"pick_coral", "choose_eraser", "choose_ellipse", "undo"}
GESTURE_TASKS = {"pick_coral", "choose_eraser", "undo"}   # ellipse has no gesture
DWELL_NA      = {"paint_stroke"}                           # requires drag; n/a for dwell

# ---------------------------------------------------------------------------
# Modality time calculators (return total_s and human-readable ops string)
# ---------------------------------------------------------------------------

def _m_near():
    return hick(N_NEAR) / hick(N_STATIC_FULL)


def voice_ptt(task_id, U=KLM_U_DEFAULT):
    """K_KEY + U + recog + K_KEY. n/a for tasks without voice command."""
    if task_id not in VOICE_TASKS:
        return None, "n/a"
    t   = 2 * KLM_K_KEY + U + KLM_RECOG_S
    ops = f"K_KEY({KLM_K_KEY:.2f}) + U({U:.2f}) + recog({KLM_RECOG_S:.3f}) + K_KEY({KLM_K_KEY:.2f})"
    return round(t, 3), ops


def voice_open(task_id, U=KLM_U_DEFAULT):
    """U + recog. n/a for tasks without voice command."""
    if task_id not in VOICE_TASKS:
        return None, "n/a"
    t   = U + KLM_RECOG_S
    ops = f"U({U:.2f}) + recog({KLM_RECOG_S:.3f})"
    return round(t, 3), ops


def gesture(task_id, G=KLM_G_DEFAULT):
    """
    Gesture KLM:
      fist (colour)  : G only (fires on rising edge of pose, no hold required)
      peace (eraser) : G only
      swipe (undo)   : G + SWIPE_WIN (swipe takes the full detection window)
    n/a for tasks without a gesture mapping.
    """
    if task_id not in GESTURE_TASKS:
        return None, "n/a"
    if task_id == "undo":
        t   = G + GESTURE_SWIPE_WIN
        ops = f"G({G:.2f}) + swipe_win({GESTURE_SWIPE_WIN:.2f})"
    else:
        t   = G
        ops = f"G({G:.2f})"
    return round(t, 3), ops


def dwell(task_id):
    """
    Dwell: same path as 'smart' but each B click replaced by DWELL_S.
    paint_stroke requires a drag → n/a.
    """
    if task_id in DWELL_NA:
        return None, "n/a"

    mn = _m_near()

    def pf(bid): return _p(FULL_BTNS, bid)
    def pn(bid): return _p(NEAR_BTNS, bid)

    if task_id == "pick_coral":
        p = pn("color0")
        t = ENTER_S + KLM_M_BASE * mn + p + DWELL_S
        ops = (f"delay({ENTER_S:.3f}) + M({KLM_M_BASE*mn:.3f}) + "
               f"P({p:.3f}) + dwell({DWELL_S})")

    elif task_id == "set_size":
        ps = pn("size+")
        t  = ENTER_S + KLM_M_BASE * mn + 3 * (ps + DWELL_S)
        ops = (f"delay({ENTER_S:.3f}) + M({KLM_M_BASE*mn:.3f}) + "
               f"3*(P({ps:.3f}) + dwell({DWELL_S}))")

    elif task_id == "choose_eraser":
        p = pn("eraser")
        t = ENTER_S + KLM_M_BASE * mn + p + DWELL_S
        ops = (f"delay({ENTER_S:.3f}) + M({KLM_M_BASE*mn:.3f}) + "
               f"P({p:.3f}) + dwell({DWELL_S})")

    elif task_id == "choose_ellipse":
        # ellipse not in NEAR_TOOLS; full layout needed (extra ENTER_S)
        p = pf("ellipse")
        t = ENTER_S + ENTER_S + KLM_M_BASE * 1.0 + p + DWELL_S
        ops = (f"delay({ENTER_S:.3f}) + delay_full({ENTER_S:.3f}) + M({KLM_M_BASE:.3f}) + "
               f"P({p:.3f}) + dwell({DWELL_S})")

    elif task_id == "undo":
        p = pn("undo")
        t = ENTER_S + KLM_M_BASE * mn + p + DWELL_S
        ops = (f"delay({ENTER_S:.3f}) + M({KLM_M_BASE*mn:.3f}) + "
               f"P({p:.3f}) + dwell({DWELL_S})")

    else:
        return None, "n/a"

    return round(t, 3), ops


# ---------------------------------------------------------------------------
# Combined run
# ---------------------------------------------------------------------------

def run(U=KLM_U_DEFAULT, G=KLM_G_DEFAULT):
    """Return rows list (one per task + TOTAL) with existing + new conditions."""
    base = klm_run()
    base_map = {r["task"]: r for r in base["rows"]}
    task_label_map = {label: tid for tid, label in TASKS}

    funcs = {
        "voice_ptt":  lambda tid: voice_ptt(tid, U=U),
        "voice_open": lambda tid: voice_open(tid, U=U),
        "gesture":    lambda tid: gesture(tid, G=G),
        "dwell":      lambda tid: dwell(tid),
    }

    rows = []
    for task_id, task_label in TASKS:
        base_row = base_map.get(task_label, {})
        row = {"task": task_label}
        # Existing conditions
        for cond in CONDITIONS:
            row[cond] = base_row.get(cond)
        # New conditions
        for mod, fn in funcs.items():
            t, ops_str = fn(task_id)
            row[mod]       = t
            row[f"{mod}_ops"] = ops_str
        rows.append(row)

    # Totals (sum only non-None values per condition)
    totals = {"task": "TOTAL (simulated)"}
    for cond in CONDITIONS:
        totals[cond] = round(sum(r[cond] for r in rows if r[cond] is not None), 3)
    for mod in MODALITIES:
        applicable = [r[mod] for r in rows if r[mod] is not None]
        totals[mod] = round(sum(applicable), 3)
        totals[f"{mod}_ops"] = f"sum of {len(applicable)} applicable tasks"
    rows.append(totals)

    return {
        "rows":    rows,
        "base":    base,
        "U":       U,
        "G":       G,
    }


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

U_SWEEP = [0.4, 0.6, 0.8, 1.0, 1.2]
G_SWEEP = [0.2, 0.4, 0.6]


def _breakeven(task_id, baseline_t, modality):
    """
    Return U* or G* at which modality time equals baseline_t.
    voice_ptt : 2*K_KEY + U + RECOG = baseline → U* = baseline - 2*K_KEY - RECOG
    voice_open: U + RECOG            = baseline → U* = baseline - RECOG
    gesture(fist/peace): G            = baseline → G* = baseline
    gesture(undo/swipe): G+SWIPE_WIN = baseline → G* = baseline - SWIPE_WIN
    """
    if modality == "voice_ptt":
        return round(baseline_t - 2 * KLM_K_KEY - KLM_RECOG_S, 3)
    elif modality == "voice_open":
        return round(baseline_t - KLM_RECOG_S, 3)
    elif modality == "gesture":
        if task_id == "undo":
            return round(baseline_t - GESTURE_SWIPE_WIN, 3)
        else:
            return round(baseline_t, 3)
    return None


def sensitivity(base_rows):
    """
    Returns sensitivity_rows: each row is a task × modality entry with:
      - times at each U/G value
      - break-even U vs static, U vs smart, G vs static, G vs smart
    """
    task_map = {r["task"]: r for r in base_rows if r["task"] != "TOTAL (simulated)"}

    result = []
    for task_id, task_label in TASKS:
        static_t = task_map.get(task_label, {}).get("static")
        smart_t  = task_map.get(task_label, {}).get("smart")

        # Voice_ptt sensitivity over U
        if task_id in VOICE_TASKS and static_t is not None:
            row = {"task": task_label, "modality": "voice_ptt"}
            for U in U_SWEEP:
                t, _ = voice_ptt(task_id, U=U)
                row[f"U={U}"] = t
            row["breakeven_vs_static"] = _breakeven(task_id, static_t, "voice_ptt")
            row["breakeven_vs_smart"]  = _breakeven(task_id, smart_t,  "voice_ptt") if smart_t else None
            row["static_t"] = static_t
            row["smart_t"]  = smart_t
            result.append(row)

        # Voice_open sensitivity over U
        if task_id in VOICE_TASKS and static_t is not None:
            row = {"task": task_label, "modality": "voice_open"}
            for U in U_SWEEP:
                t, _ = voice_open(task_id, U=U)
                row[f"U={U}"] = t
            row["breakeven_vs_static"] = _breakeven(task_id, static_t, "voice_open")
            row["breakeven_vs_smart"]  = _breakeven(task_id, smart_t,  "voice_open") if smart_t else None
            row["static_t"] = static_t
            row["smart_t"]  = smart_t
            result.append(row)

        # Gesture sensitivity over G
        if task_id in GESTURE_TASKS and static_t is not None:
            row = {"task": task_label, "modality": "gesture"}
            for G in G_SWEEP:
                t, _ = gesture(task_id, G=G)
                row[f"G={G}"] = t
            row["breakeven_vs_static"] = _breakeven(task_id, static_t, "gesture")
            row["breakeven_vs_smart"]  = _breakeven(task_id, smart_t,  "gesture") if smart_t else None
            row["static_t"] = static_t
            row["smart_t"]  = smart_t
            result.append(row)

    return result


# ---------------------------------------------------------------------------
# Save + charts
# ---------------------------------------------------------------------------

def save_modalities_csv(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "klm_modalities.csv")
    all_conds = CONDITIONS + MODALITIES
    extra_ops = [f"{m}_ops" for m in MODALITIES]
    fields    = ["task"] + all_conds + extra_ops
    actual    = [f for f in fields if any(f in r for r in rows)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=actual, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def save_sensitivity_csv(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "klm_sensitivity.csv")
    if not rows:
        return path
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def save_constants_txt(out_dir):
    """Append new modality constants to klm_constants.txt."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "klm_constants.txt")
    lines = [
        "",
        "--- Modality extension constants (analyze_klm_modalities.py) ---",
        "",
        f"K_KEY  = {KLM_K_KEY} s   keyboard keystroke; Card Moran Newell 1980, avg typist",
        f"K_CLICK_FULL = {KLM_K:.2f} s   full mouse click (press+release); existing analysis",
        f"B_PRESS = {KLM_B_CLICK} s   mouse button press only; Card Moran Newell 1980",
        f"M_NEW  = {KLM_M_NEW} s   mental preparation; Card Moran Newell 1980",
        f"  (existing analysis uses M_BASE={KLM_M_BASE} s; dwell condition inherits 1.2 s)",
        f"H      = {KLM_H} s   hand switch/home; Card Moran Newell 1980",
        f"U      = {KLM_U_DEFAULT} s   one-word utterance; ASSUMPTION",
        f"  sensitivity sweep: U in {U_SWEEP} s",
        f"recog  = {KLM_RECOG_S} s   recogniser latency; measured, synthetic speech simulation",
        f"G      = {KLM_G_DEFAULT} s   gesture formation; ASSUMPTION",
        f"  sensitivity sweep: G in {G_SWEEP} s",
        f"dwell  = {DWELL_S} s   dwell threshold; read from config.py (C.DWELL_S={C.DWELL_S})",
        f"GESTURE_COOLDOWN  = {GESTURE_COOLDOWN} s   read from GestureTracker.COOLDOWN in gestures.py",
        f"GESTURE_SWIPE_WIN = {GESTURE_SWIPE_WIN} s   read from GestureTracker.SWIPE_WIN in gestures.py",
        "",
        "Task applicability:",
        f"  voice_ptt / voice_open : pick_coral, choose_eraser, choose_ellipse, undo",
        f"  gesture                : pick_coral (fist=next colour, NOT guaranteed coral),",
        f"                           choose_eraser (peace), undo (swipe_left)",
        f"                           choose_ellipse has no gesture -> n/a",
        f"  dwell                  : all pointing tasks except paint_stroke (needs drag)",
        f"  paint_stroke, set_size : n/a for voice and gesture",
    ]
    mode = "a" if os.path.exists(path) else "w"
    with open(path, mode, encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def try_modalities_chart(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    task_rows = [r for r in rows if r["task"] != "TOTAL (simulated)"]
    labels = [r["task"] for r in task_rows]
    x  = np.arange(len(labels))
    all_conds = CONDITIONS + MODALITIES
    n  = len(all_conds)
    w  = 0.10
    fig, ax = plt.subplots(figsize=(14, 5))
    colors = [
        "#8899cc", "#99bb88", "#ddaa77", "#cc8899",  # existing 4
        "#66aadd", "#44cc99", "#ee9966", "#aa77bb",  # new 4
    ]
    for i, cond in enumerate(all_conds):
        vals = []
        for r in task_rows:
            v = r.get(cond)
            vals.append(v if v is not None else 0.0)
        offset = (i - (n - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=cond, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("KLM-predicted task completion times — all modalities [SIMULATED]\n"
                 "(0 shown for n/a tasks; see CSV for actual n/a)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    path = os.path.join(out_dir, "klm_modalities.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def try_sensitivity_chart(sens_rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: voice sensitivity (U sweep)
    ax = axes[0]
    voice_rows = [r for r in sens_rows if r["modality"] in ("voice_ptt", "voice_open")]
    for r in voice_rows:
        ys = [r.get(f"U={u}") for u in U_SWEEP]
        label = f"{r['modality']} / {r['task'][:12]}"
        ax.plot(U_SWEEP, ys, marker="o", label=label)
    # Overlay static times as horizontal dashes
    seen_tasks = set()
    for r in voice_rows:
        if r["task"] not in seen_tasks:
            ax.axhline(r["static_t"], linestyle="--", linewidth=0.7,
                       color="gray", label=f"static {r['task'][:12]}")
            seen_tasks.add(r["task"])
    ax.set_xlabel("Utterance time U (s)")
    ax.set_ylabel("Predicted time (s)")
    ax.set_title("Voice sensitivity to utterance length [SIMULATED]")
    ax.legend(fontsize=6)

    # Right: gesture sensitivity (G sweep)
    ax2 = axes[1]
    gest_rows = [r for r in sens_rows if r["modality"] == "gesture"]
    for r in gest_rows:
        ys = [r.get(f"G={g}") for g in G_SWEEP]
        ax2.plot(G_SWEEP, ys, marker="s", label=f"{r['task'][:16]}")
    seen_tasks2 = set()
    for r in gest_rows:
        if r["task"] not in seen_tasks2:
            ax2.axhline(r["static_t"], linestyle="--", linewidth=0.7,
                        color="gray", label=f"static {r['task'][:12]}")
            seen_tasks2.add(r["task"])
    ax2.set_xlabel("Gesture formation time G (s)")
    ax2.set_ylabel("Predicted time (s)")
    ax2.set_title("Gesture sensitivity to formation time [SIMULATED]")
    ax2.legend(fontsize=7)

    fig.tight_layout()
    path = os.path.join(out_dir, "klm_voice_sensitivity.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_summary(rows, base_rows):
    """Print one summary table that can be pasted."""
    task_map_base = {r["task"]: r for r in base_rows if r["task"] != "TOTAL (simulated)"}

    print("\n" + "=" * 90)
    print("KLM Multi-Modality Summary [SIMULATED, held-out seeds, U=0.80s, G=0.40s]")
    print("=" * 90)
    print(f"{'Task':<26}  {'static':>7}  {'manual':>7}  {'smart':>7}  "
          f"{'v_ptt':>7}  {'v_open':>7}  {'gesture':>8}  {'dwell':>7}")
    print("-" * 90)

    for task_id, task_label in TASKS:
        base = task_map_base.get(task_label, {})
        row  = next((r for r in rows if r["task"] == task_label), {})
        s  = base.get("static")
        m  = base.get("manual")
        sm = base.get("smart")

        def _fmt(v, ref=None):
            if v is None:
                return "   n/a "
            s = f"{v:7.3f}"
            if ref is not None and v > ref:
                s += "*"  # slower than static
            return s

        vp  = row.get("voice_ptt")
        vo  = row.get("voice_open")
        ge  = row.get("gesture")
        dw  = row.get("dwell")
        print(f"  {task_label:<24}  {s:7.3f}  {m:7.3f}  {sm:7.3f}  "
              f"{_fmt(vp, s)}  {_fmt(vo, s)}  {_fmt(ge, s):>8}  {_fmt(dw, s)}")

    print("-" * 90)
    total = next((r for r in rows if r["task"] == "TOTAL (simulated)"), {})
    base_total = next((r for r in base_rows if r["task"] == "TOTAL (simulated)"), {})
    print(f"  {'TOTAL (applicable tasks)':<24}  "
          f"{base_total.get('static', 0):7.3f}  "
          f"{base_total.get('manual', 0):7.3f}  "
          f"{base_total.get('smart', 0):7.3f}  "
          f"{total.get('voice_ptt', 0) or 0:7.3f}  "
          f"{total.get('voice_open', 0) or 0:7.3f}  "
          f"{total.get('gesture', 0) or 0:>8.3f}  "
          f"{total.get('dwell', 0) or 0:7.3f}")
    print("* = slower than static\n")
    print("NOTE: v_ptt/v_open totals are over voice-applicable tasks only;")
    print("      gesture total is over gesture-applicable tasks only;")
    print("      dwell total excludes paint_stroke (n/a).")
    print("NOTE: gesture 'pick_coral' fires fist=NEXT colour; NOT guaranteed to be coral.")

    # Per-condition subtotals vs static (applicable tasks only)
    print("\n--- Change vs static (applicable tasks only) ---")
    # For voice/gesture, compare on the same 4 tasks as voice
    voice_tasks_labels = {t[1] for t in TASKS if t[0] in VOICE_TASKS}
    gest_tasks_labels  = {t[1] for t in TASKS if t[0] in GESTURE_TASKS}
    dwell_tasks_labels = {t[1] for t in TASKS if t[0] not in DWELL_NA}
    task_rows_only = [r for r in rows if r["task"] != "TOTAL (simulated)"]

    def _total_for(cond, task_set):
        return sum(r.get(cond) or 0 for r in task_rows_only if r["task"] in task_set)

    def _pct(val, ref):
        return (val - ref) / ref * 100 if ref else 0

    for modality, task_set, label in [
        ("static",     voice_tasks_labels, "static (voice tasks)"),
        ("smart",      voice_tasks_labels, "smart  (voice tasks)"),
        ("voice_ptt",  voice_tasks_labels, "voice_ptt"),
        ("voice_open", voice_tasks_labels, "voice_open"),
        ("static",     gest_tasks_labels,  "static (gesture tasks)"),
        ("smart",      gest_tasks_labels,  "smart  (gesture tasks)"),
        ("gesture",    gest_tasks_labels,  "gesture"),
        ("static",     dwell_tasks_labels, "static (dwell tasks)"),
        ("smart",      dwell_tasks_labels, "smart  (dwell tasks)"),
        ("dwell",      dwell_tasks_labels, "dwell"),
    ]:
        # For existing conditions, draw from base_rows
        if modality in CONDITIONS:
            t = sum(r.get(modality) or 0 for r in base_rows
                    if r["task"] in task_set and r["task"] != "TOTAL (simulated)")
        else:
            t = _total_for(modality, task_set)
        # reference = static for same task set
        ref_key = "static (voice tasks)" if "voice" in label else (
                  "static (gesture tasks)" if "gesture" in label else
                  "static (dwell tasks)")
        print(f"  {label:<30}  {t:7.3f} s")


def print_sensitivity(sens_rows, base_rows):
    task_map_base = {r["task"]: r for r in base_rows if r["task"] != "TOTAL (simulated)"}

    print("\n" + "=" * 90)
    print("SENSITIVITY — Break-even utterance time U and gesture formation time G")
    print("= Positive U* or G* means the modality COULD be faster than the reference")
    print("= Negative means the modality is ALWAYS slower (even with zero formation time)")
    print("=" * 90)

    # Voice sensitivity table
    print("\nVoice break-even U* (seconds):")
    print(f"  {'Task':<24}  {'vs static':>10}  {'vs smart':>10}  {'always slower?':>14}")
    for r in sens_rows:
        if r["modality"] not in ("voice_ptt", "voice_open"):
            continue
        be_s = r.get("breakeven_vs_static")
        be_m = r.get("breakeven_vs_smart")
        slower_s = " YES" if be_s is not None and be_s <= 0 else " no"
        slower_m = " YES" if be_m is not None and be_m <= 0 else " no"
        be_s_str = f"{be_s:.3f}" if be_s is not None else "n/a"
        be_m_str = f"{be_m:.3f}" if be_m is not None else "n/a"
        mod_lbl  = r["modality"]
        print(f"  {r['task'][:18]:<18} [{mod_lbl:<10}]  "
              f"{be_s_str:>10}  {be_m_str:>10}  {slower_s}/{slower_m} (vs static/smart)")

    print(f"\n  Sweep: U in {U_SWEEP} s")
    print(f"  {'Task':<24}" + "".join(f"  U={u:.1f}" for u in U_SWEEP))
    for r in sens_rows:
        if r["modality"] not in ("voice_ptt", "voice_open"):
            continue
        vals = [r.get(f"U={u}") for u in U_SWEEP]
        vals_str = "".join(f"  {v:5.3f}" if v is not None else "    n/a" for v in vals)
        print(f"  {r['task'][:18]:<18} [{r['modality']:<10}]{vals_str}")

    # Gesture sensitivity table
    print(f"\nGesture break-even G* (seconds):")
    print(f"  {'Task':<24}  {'vs static':>10}  {'vs smart':>10}  {'always slower?':>14}")
    for r in sens_rows:
        if r["modality"] != "gesture":
            continue
        be_s = r.get("breakeven_vs_static")
        be_m = r.get("breakeven_vs_smart")
        slower_s = " YES" if be_s is not None and be_s <= 0 else " no"
        slower_m = " YES" if be_m is not None and be_m <= 0 else " no"
        be_s_str = f"{be_s:.3f}" if be_s is not None else "n/a"
        be_m_str = f"{be_m:.3f}" if be_m is not None else "n/a"
        print(f"  {r['task'][:24]:<24}  {be_s_str:>10}  {be_m_str:>10}  "
              f"{slower_s}/{slower_m} (vs static/smart)")

    print(f"\n  Sweep: G in {G_SWEEP} s")
    print(f"  {'Task':<24}" + "".join(f"  G={g:.1f}" for g in G_SWEEP))
    for r in sens_rows:
        if r["modality"] != "gesture":
            continue
        vals = [r.get(f"G={g}") for g in G_SWEEP]
        vals_str = "".join(f"  {v:5.3f}" if v is not None else "    n/a" for v in vals)
        print(f"  {r['task'][:24]:<24}{vals_str}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",    default="hide_out/eval")
    ap.add_argument("--U",      type=float, default=KLM_U_DEFAULT,
                    help=f"utterance time (default {KLM_U_DEFAULT} s)")
    ap.add_argument("--G",      type=float, default=KLM_G_DEFAULT,
                    help=f"gesture formation time (default {KLM_G_DEFAULT} s)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Loaded constants:")
    print(f"  K_KEY={KLM_K_KEY} s, U={a.U} s, recog={KLM_RECOG_S} s, G={a.G} s")
    print(f"  DWELL_S={DWELL_S} s (from config.py)")
    print(f"  GESTURE_COOLDOWN={GESTURE_COOLDOWN} s, SWIPE_WIN={GESTURE_SWIPE_WIN} s (from gestures.py)")

    result     = run(U=a.U, G=a.G)
    rows       = result["rows"]
    base_rows  = result["base"]["rows"]

    # Summary
    print_summary(rows, base_rows)

    # Sensitivity
    sens_rows = sensitivity(base_rows)
    print_sensitivity(sens_rows, base_rows)

    # Save outputs
    csv1 = save_modalities_csv(rows, a.out)
    csv2 = save_sensitivity_csv(sens_rows, a.out)
    con  = save_constants_txt(a.out)
    print(f"\nCSV (modalities)  -> {csv1}")
    print(f"CSV (sensitivity) -> {csv2}")
    print(f"Constants         -> {con}")

    p1 = try_modalities_chart(rows, a.out)
    p2 = try_sensitivity_chart(sens_rows, a.out)
    if p1: print(f"Chart             -> {p1}")
    if p2: print(f"Chart             -> {p2}")
    if not (p1 and p2): print("Charts skipped (matplotlib not available)")


if __name__ == "__main__":
    main()
