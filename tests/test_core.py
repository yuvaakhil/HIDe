import math
from collections import namedtuple

from hide_app import config as C
from hide_app.gestures import (GestureTracker, OneEuroFilter, PinchFreezeBuffer,
                                PinchState, classify_pose, describe_hand, magnetic_snap)
from hide_app.layout import build_layout, dock_position
from hide_app.predictor import ReachDetector, TargetPredictor
from hide_app.roles import RoleEstimator
from hide_app.stability import StableCount
from hide_app.study import StudyRun

P = namedtuple("P", "x y")


def hand(**over):
    lm = [P(.5, .9)] * 21
    lm = list(lm)
    lm[0], lm[9] = P(.5, .9), P(.5, .6)
    for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        lm[t], lm[p] = P(.5, .65), P(.5, .7)          # all fingers up
    lm[4] = P(.3, .8)
    for k, v in over.items():
        lm[int(k[1:])] = v
    return lm


def test_stability_hysteresis_and_dropouts():
    s = StableCount()
    t = 0.0
    for _ in range(20):
        s.update(2, t); t += 0.02
    assert s.stable == 2
    s.update(1, t); t += 0.3                 # a short dip
    s.update(2, t)
    assert s.stable == 2 and s.dropouts == 1
    s.update(0, t); t += 1.0
    assert s.update(0, t) == 0


def test_force_skips_enter_delay():
    s = StableCount()
    s.force(1)
    assert s.stable == 1


def test_poses():
    assert classify_pose(hand()) is None                      # open hand: no pose
    peace = hand(**{"p16": P(.5, .8), "p20": P(.5, .8)})
    peace[16], peace[20] = P(.5, .8), P(.5, .8)       # ring, pinky curled below pip
    assert classify_pose(peace) == "peace"
    fist = hand()
    for t, p in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fist[t], fist[p] = P(.5, .8), P(.5, .7)
    assert classify_pose(fist) == "fist"
    pinch = hand()
    pinch[4], pinch[8] = P(.5, .66), P(.51, .66)
    assert classify_pose(pinch) is None and describe_hand(pinch).pinch_ratio < C.PINCH_ON


def test_pinch_hysteresis():
    s = PinchState()
    assert not s.update(0.35)
    assert s.update(0.2)
    assert s.update(0.35)                    # still down: between ON and OFF
    assert not s.update(0.5)


def test_swipe_and_cooldown():
    g = GestureTracker()
    ev = [g.update(None, 0.8 - i * 0.05, i * 0.03) for i in range(10)]
    assert "swipe_left" in ev
    assert g.update("fist", .5, 0.3) is None          # inside the cooldown
    g2 = GestureTracker()
    assert [g2.update("fist" if i > 2 else None, .5, i) for i in range(5)][3] == "fist"


def test_roles_mouse_hand_follows_cursor():
    r = RoleEstimator()
    t = 0.0
    for i in range(40):
        t += 0.03
        mouse = (400 + i * 8, 300 + i * 3)
        ids = r.update(t, mouse, [(200, 360), (mouse[0] + 40, mouse[1] + 20)])
    assert r.role(ids[0]) == "free" and r.role(ids[1]) == "mouse"


def test_roles_unknown_is_free():
    r = RoleEstimator()
    ids = r.update(0.0, (100, 100), [(300, 300)])
    assert r.role(ids[0]) == "free"


def test_predictor_picks_target_ahead():
    bs = build_layout("full")
    target = next(b for b in bs if b.id == "color2")
    pred = TargetPredictor()
    start = (target.centre[0] - 400, target.centre[1])
    t = 0.0
    for i in range(10):
        t += 0.02
        pred.update((start[0] + i * 12, start[1]), t)         # 600 px/s toward the target
    pid, conf = pred.predict(bs)
    assert pid is not None and conf > 0.9
    assert math.dist(next(b for b in bs if b.id == pid).centre, target.centre) < 120
    still = TargetPredictor()
    still.update((10, 10), 0.0), still.update((10, 10), 0.1)
    assert still.predict(bs) == (None, 0.0)


def test_reach_detector():
    r = ReachDetector()
    out = [r.update(0.10 + i * 0.02, i * 0.05) for i in range(8)]
    assert any(out)
    assert not any(ReachDetector().update(0.2, i * 0.05) for i in range(8))


def test_layout_mirroring_and_expansion():
    left = {b.id: b for b in build_layout("full", tools_side="left")}
    right = {b.id: b for b in build_layout("full", tools_side="right")}
    assert left["brush"].rect[0] < C.PANEL_W and right["brush"].rect[0] > C.W - C.PANEL_W
    assert left["color0"].rect[0] > C.W - C.PANEL_W and right["color0"].rect[0] < C.PANEL_W
    for b in list(left.values()) + list(right.values()):     # side panels never overlap the canvas
        if not b.id.startswith("menu"):
            assert b.rect[2] <= C.CANVAS[0] or b.rect[0] >= C.CANVAS[2], b.id
    plain = {b.id: b for b in build_layout("full")}
    big = {b.id: b for b in build_layout("full", expand_id="color3")}
    assert (big["color3"].rect[2] - big["color3"].rect[0]) == (plain["color3"].rect[2] - plain["color3"].rect[0]) + 2 * C.EXPAND_PX
    assert build_layout("min") == []
    assert dock_position(1000)[0] < 100 and dock_position(100)[0] > 900


def test_study_run():
    s = StudyRun("P1", "smart", now=0.0)
    s.check({"color": 0, "size": 8, "tool": "brush", "controls": 20}, 1.0)
    assert s.idx == 1
    s.event("stroke", 2.0)
    s.check({"color": 0, "size": 40, "tool": "brush", "controls": 20}, 3.0)
    s.check({"color": 0, "size": 40, "tool": "eraser", "controls": 20}, 4.0)
    s.check({"color": 0, "size": 40, "tool": "ellipse", "controls": 20}, 5.0)
    s.event("undo", 6.0)
    assert s.done and abs(sum(s.times) - 6.0) < 1e-9
    assert s.summary()["total_s"] == "6.00"


# ── One Euro Filter ───────────────────────────────────────────────────────────

def test_one_euro_converges_to_constant():
    f = OneEuroFilter()
    for i in range(50):
        v = f.filter(100.0, i * 0.033)
    assert abs(v - 100.0) < 0.5, f"did not converge: {v}"


def test_one_euro_low_lag_at_speed():
    """With high beta the filter should stay close to a fast-moving ramp."""
    f = OneEuroFilter(beta=0.5)
    vals = [f.filter(i * 10.0, i * 0.033) for i in range(20)]
    # True position at step 19 = 190 px.  After warm-up, lag should be < 30 %.
    assert vals[-1] > 190 * 0.70, f"too much lag: {vals[-1]:.1f} vs true 190"


def test_one_euro_less_lag_than_fixed_alpha():
    """One Euro should track a ramp better than the original fixed-0.4 smoother."""
    eur = OneEuroFilter(beta=0.1)
    fixed_x = 0.0
    n = 30
    for i in range(1, n + 1):
        true_x = i * 10.0
        t = i * 0.033
        eur.filter(true_x, t)
        fixed_x = fixed_x + (true_x - fixed_x) * 0.4
    true_final = n * 10.0
    eur_lag = abs(true_final - eur.filter(true_final, (n + 1) * 0.033))
    fixed_lag = abs(true_final - fixed_x)
    assert eur_lag < fixed_lag, f"One Euro lag {eur_lag:.1f} >= fixed-0.4 lag {fixed_lag:.1f}"


def test_one_euro_reset():
    f = OneEuroFilter()
    f.filter(50.0, 0.0)
    f.filter(50.0, 0.1)
    f.reset()
    v = f.filter(0.0, 0.2)
    assert v == 0.0   # first call after reset returns the value directly


# ── Pinch freeze buffer ───────────────────────────────────────────────────────

def test_pinch_freeze_returns_delayed_position():
    buf = PinchFreezeBuffer(delay=0.10)
    buf.update((100, 200), 0.00)
    buf.update((110, 210), 0.05)
    buf.update((120, 220), 0.10)
    buf.update((130, 230), 0.15)
    # At t=0.20, 0.10 s ago is t=0.10 → (120, 220)
    result = buf.frozen(0.20)
    assert result == (120, 220)


def test_pinch_freeze_no_history():
    assert PinchFreezeBuffer().frozen(1.0) is None


def test_pinch_freeze_no_entry_before_delay():
    buf = PinchFreezeBuffer(delay=0.50)
    buf.update((10, 20), 0.0)
    # Only 0.1 s has passed but delay=0.5 — no entry old enough
    assert buf.frozen(0.1) is None


# ── Magnetic snap ─────────────────────────────────────────────────────────────

def test_magnetic_snap_pulls_toward_button():
    bs = build_layout("full")
    target = next(b for b in bs if b.id == "brush")
    bx, by = target.centre
    pos = (bx + 30, by)   # 30 px to the right, within 40 px radius
    new_pos, bid = magnetic_snap(pos, bs)
    assert bid == "brush"
    assert new_pos[0] < pos[0]              # pulled leftward toward button


def test_magnetic_snap_no_snap_when_far():
    bs = build_layout("full")
    pos = (600.0, 300.0)   # middle of canvas, far from buttons
    new_pos, bid = magnetic_snap(pos, bs)
    assert bid is None
    assert new_pos == pos


def test_magnetic_snap_at_centre_stays_put():
    bs = build_layout("full")
    target = next(b for b in bs if b.id == "eraser")
    pos = target.centre
    new_pos, bid = magnetic_snap(pos, bs)
    assert bid == "eraser"
    assert abs(new_pos[0] - pos[0]) < 1e-9  # at centre → no displacement


# ── Phase 3: Fitts / Hick model tests ────────────────────────────────────────

def test_near_hand_fitts_id_lower_than_static_at_centre():
    """Near-hand layout should have a lower Fitts ID than static at the screen centre."""
    import math
    from hide_app.layout import near_target

    pos = (600.0, 360.0)
    W = 44.0  # typical button width

    full_bs = build_layout("full")
    from hide_app.layout import mean_distance_to_essentials
    d_static = mean_distance_to_essentials(full_bs, pos, C.ESSENTIAL)
    id_static = math.log2(d_static / W + 1) if d_static else 0

    near_bs = build_layout("near", near_target(pos))
    d_near = mean_distance_to_essentials(near_bs, pos, C.ESSENTIAL)
    id_near = math.log2(d_near / W + 1) if d_near else 0

    assert id_near < id_static, (
        f"Near-hand ID ({id_near:.3f}) should be lower than static ID ({id_static:.3f})"
    )


def test_near_tools_param_changes_palette():
    """build_layout('near') with custom near_tools renders different buttons."""
    from hide_app.layout import near_target
    custom = ["marker", "line", "rect", "ellipse"]
    pos = (600, 360)
    default_bs = build_layout("near", near_target(pos))
    custom_bs  = build_layout("near", near_target(pos), near_tools=custom)
    default_ids = {b.id for b in default_bs if b.kind == "tool"}
    custom_ids  = {b.id for b in custom_bs  if b.kind == "tool"}
    assert default_ids != custom_ids
    assert custom_ids == set(custom)
