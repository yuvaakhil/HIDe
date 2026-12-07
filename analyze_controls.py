"""
Control-count analysis for HIDe — no camera, no users, no data.

Counts interactive and static controls in each layout variant by calling
the layout code directly. Reports by kind: tool, action, color, size,
menu (static), layer (static), and total.

Expected totals (from layout geometry):
  minimal  : 0
  one-hand : 13
  full     : 35
"""
import argparse
import csv
import os

from hide_app.layout import build_layout, near_target


def _count_by_kind(buttons):
    counts = {}
    for b in buttons:
        counts[b.kind] = counts.get(b.kind, 0) + 1
    return counts


def count_layouts(hand_pos=(900, 350)):
    """Return rows with per-kind counts for min, near (one-hand), and full layouts."""
    rows = []

    # Minimal (0 hands)
    min_btns = build_layout("min")
    mc = _count_by_kind(min_btns)
    rows.append({
        "layout": "minimal",
        "tools":   mc.get("tool", 0),
        "actions": mc.get("action", 0),
        "colors":  mc.get("color", 0),
        "size":    mc.get("size", 0),
        "menus":   mc.get("static", 0),   # 'menu*' buttons have kind="static"
        "layers":  0,                      # no layer buttons in min
        "total":   len(min_btns),
    })

    # Near / one-hand (1 hand)
    near_btns = build_layout("near", near_xy=near_target(hand_pos))
    nc = _count_by_kind(near_btns)
    rows.append({
        "layout": "one-hand",
        "tools":   nc.get("tool", 0),
        "actions": nc.get("action", 0),
        "colors":  nc.get("color", 0),
        "size":    nc.get("size", 0),
        "menus":   nc.get("static", 0),
        "layers":  0,
        "total":   len(near_btns),
    })

    # Full (2 hands)
    full_btns = build_layout("full", tools_side="left")
    fc = _count_by_kind(full_btns)
    # Distinguish menus (menu*) from layers (layer*) — both have kind="static"
    menus  = sum(1 for b in full_btns if b.id.startswith("menu"))
    layers = sum(1 for b in full_btns if b.id.startswith("layer"))
    rows.append({
        "layout": "full",
        "tools":   fc.get("tool", 0),
        "actions": fc.get("action", 0),
        "colors":  fc.get("color", 0),
        "size":    fc.get("size", 0),
        "menus":   menus,
        "layers":  layers,
        "total":   len(full_btns),
    })

    return rows


def print_table(rows):
    hdr = f"{'layout':<12}  {'tools':>6}  {'actions':>8}  {'colors':>7}  " \
          f"{'size':>5}  {'menus':>6}  {'layers':>7}  {'total':>6}"
    print(hdr)
    print("-" * len(hdr))
    expected = {"minimal": 0, "one-hand": 13, "full": 35}
    for r in rows:
        exp = expected.get(r["layout"])
        note = ""
        if exp is not None and r["total"] != exp:
            note = f"  ← DIFFERS from expected {exp}"
        elif exp is not None:
            note = f"  (matches expected {exp})"
        print(f"{r['layout']:<12}  {r['tools']:>6}  {r['actions']:>8}  "
              f"{r['colors']:>7}  {r['size']:>5}  {r['menus']:>6}  "
              f"{r['layers']:>7}  {r['total']:>6}{note}")


def save_csv(rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "controls.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def run():
    """Return rows dict. Pure layout geometry — no users, no camera."""
    rows = count_layouts()
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="hide_out/eval")
    a = ap.parse_args()

    rows = count_layouts()

    print("\n=== Control Counts by Layout [from layout code] ===")
    print_table(rows)

    csv_path = save_csv(rows, a.out)
    print(f"\nCSV → {csv_path}")


if __name__ == "__main__":
    main()
