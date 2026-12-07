#!/usr/bin/env python3
"""Fitts' ID and Hick value analysis across hand positions and layouts.

Outputs
-------
  hide_out/models.csv   — Fitts ID and distances for a grid of hand positions
  hide_out/models.png   — heat-map comparison (requires matplotlib)

Theory
------
  Fitts ID  = log2(D/W + 1)   D = distance to nearest essential button (px)
                                W = typical button width (44 px)
  Hick      = log2(n + 1)      n = number of choices visible

Layouts compared at each grid position (x, y):
  static    — full workspace always shown at screen edges
  near-hand — palette placed next to the hand via near_target()
"""
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hide_app.layout import build_layout, mean_distance_to_essentials, near_target
from hide_app import config as C

X_GRID = [200, 400, 600, 800, 1000]
Y_GRID = [200, 350, 500]
BTN_WIDTH = 44.0  # typical button width in pixels


def fitts_id(dist, width=BTN_WIDTH):
    """Fitts' movement-time index: ID = log2(D/W + 1)."""
    return math.log2(dist / width + 1) if dist and dist > 0 else 0.0


def hick_value(n):
    """Hick–Hyman law: H = log2(n + 1)."""
    return math.log2(n + 1)


def run_analysis():
    full_buttons = build_layout("full")
    sample_near  = build_layout("near", near_target((600, 360)))

    hick = {
        "min":  round(hick_value(0), 3),
        "near": round(hick_value(len(sample_near)), 3),
        "full": round(hick_value(len(full_buttons)), 3),
    }

    rows = []
    for x in X_GRID:
        for y in Y_GRID:
            pos = (float(x), float(y))
            # Static: always the full layout at screen edges
            d_static = mean_distance_to_essentials(full_buttons, pos, C.ESSENTIAL)
            id_static = fitts_id(d_static)
            # Near-hand: palette beside this hand position
            near_buttons = build_layout("near", near_target(pos))
            d_near   = mean_distance_to_essentials(near_buttons, pos, C.ESSENTIAL)
            id_near  = fitts_id(d_near)
            rows.append({
                "x":           x,
                "y":           y,
                "d_static_px": f"{d_static:.1f}" if d_static is not None else "n/a",
                "id_static":   f"{id_static:.3f}",
                "d_near_px":   f"{d_near:.1f}"   if d_near   is not None else "n/a",
                "id_near":     f"{id_near:.3f}",
                "hick_near":   hick["near"],
                "hick_full":   hick["full"],
            })
    return rows, hick


def print_table(rows, hick):
    print(f"Hick log2(n+1):  min={hick['min']}  "
          f"near={hick['near']}  full={hick['full']}\n")
    print(f"{'x':>5} {'y':>5}  {'D_static':>9} {'ID_static':>10}  "
          f"{'D_near':>8} {'ID_near':>8}")
    print("-" * 60)
    for r in rows:
        print(f"{r['x']:>5} {r['y']:>5}  {r['d_static_px']:>9} {r['id_static']:>10}  "
              f"{r['d_near_px']:>8} {r['id_near']:>8}")


def save_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV saved to {path}")


def try_save_chart(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — chart skipped")
        return

    xs = sorted(set(r["x"] for r in rows))
    ys = sorted(set(r["y"] for r in rows))

    def grid(key):
        return np.array([
            [float(next(r for r in rows if r["x"] == x and r["y"] == y)[key])
             for x in xs]
            for y in ys
        ])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, key, title in [
        (axes[0], "id_static", "Static layout"),
        (axes[1], "id_near",   "Near-hand layout"),
    ]:
        data = grid(key)
        im = ax.imshow(data, origin="upper",
                       extent=[min(xs), max(xs), max(ys), min(ys)],
                       aspect="auto", cmap="YlOrRd", vmin=0)
        ax.set_title(title)
        ax.set_xlabel("Hand X (px)")
        ax.set_ylabel("Hand Y (px)")
        plt.colorbar(im, ax=ax, label="Fitts ID")
    fig.suptitle("Fitts' movement-time index by hand position")
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=100)
    print(f"Chart saved to {path}")


def main():
    rows, hick = run_analysis()
    print_table(rows, hick)
    save_csv(rows, "hide_out/models.csv")
    try_save_chart(rows, "hide_out/models.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
