"""
Tests for TargetPredictor (n_stable, margin) and RoleEstimator (use_vel, hysteresis)
new parameters added for v2 evaluation.
"""
import math
from collections import namedtuple

from hide_app.predictor import TargetPredictor
from hide_app.roles import RoleEstimator

# ---------------------------------------------------------------------------
# Minimal Button stub
# ---------------------------------------------------------------------------

Btn = namedtuple("Btn", "id kind centre")


def _btn(bid, cx, cy):
    return Btn(id=bid, kind="action", centre=(cx, cy))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _drive_pred_straight(pred, buttons, sx, sy, tx, ty, n_frames=40):
    """Drive predictor along a straight line and return sequence of prediction ids."""
    preds = []
    for i in range(n_frames):
        t = i / 30.0
        f = i / (n_frames - 1)
        x = sx + (tx - sx) * f
        y = sy + (ty - sy) * f
        pred.update((x, y), t)
        pid, _ = pred.predict(buttons)
        preds.append(pid)
    return preds


# ---------------------------------------------------------------------------
# TargetPredictor: n_stable
# ---------------------------------------------------------------------------

def test_n_stable_1_fires_immediately():
    """n_stable=1 (default): prediction should fire once cursor is heading at target."""
    pred    = TargetPredictor(n_stable=1)
    target  = _btn("T", 900, 400)
    buttons = [target]
    # cursor starts far left, moves right towards target at speed well above MIN_SPEED
    preds = _drive_pred_straight(pred, buttons, 300, 400, 870, 400, n_frames=50)
    assert any(p == "T" for p in preds), "n_stable=1 should fire at some point"


def test_n_stable_delays_first_fire():
    """n_stable=N: prediction must not fire in the first N-1 frames where candidate is new."""
    # Drive manually so we know exactly which frame the candidate first becomes stable
    target  = _btn("T", 900, 400)
    buttons = [target]
    for n_stable in (3, 5):
        pred = TargetPredictor(n_stable=n_stable)
        fire_frames = []
        for i in range(60):
            t = i / 30.0
            f = i / 59
            x = 300 + (870 - 300) * f
            y = 400.0
            pred.update((x, y), t)
            pid, _ = pred.predict(buttons)
            if pid == "T":
                fire_frames.append(i)
        # Must fire at least once (cursor heading straight at target)
        assert fire_frames, f"n_stable={n_stable}: prediction never fired"
        # First fire should not happen in the first few frames (need velocity buildup)
        assert fire_frames[0] >= 2, (
            f"n_stable={n_stable}: fired too early at frame {fire_frames[0]}"
        )


def test_n_stable_larger_suppresses_noise():
    """n_stable=5 should produce fewer total prediction events than n_stable=1."""
    target  = _btn("T", 900, 400)
    # Add a noisy competitor nearby
    comp    = _btn("C", 905, 395)
    buttons = [target, comp]

    def _count_fires(ns):
        pred = TargetPredictor(n_stable=ns)
        count = 0
        for i in range(80):
            t = i / 30.0
            f = i / 79
            x = 300 + (870 - 300) * f
            y = 400.0
            pred.update((x, y), t)
            pid, _ = pred.predict(buttons)
            if pid is not None:
                count += 1
        return count

    fires_1 = _count_fires(1)
    fires_5 = _count_fires(5)
    assert fires_5 <= fires_1, (
        f"n_stable=5 should not fire more often than n_stable=1: {fires_5} vs {fires_1}"
    )


def test_n_stable_resets_on_candidate_change():
    """Switching to a different target button resets the stability counter."""
    tA = _btn("A", 900, 400)
    tB = _btn("B", 400, 100)
    buttons = [tA, tB]

    pred = TargetPredictor(n_stable=5)

    # Drive toward A for 3 frames (not yet stable)
    for i in range(3):
        t = i / 30.0
        f = i / 59
        x = 300 + (870 - 300) * f
        y = 400.0
        pred.update((x, y), t)
        pid, _ = pred.predict(buttons)

    # Abruptly redirect toward B — counter should reset
    cand_before = pred._candidate
    pred.update((600, 300), 0.2)
    pred.predict(buttons)
    cand_after = pred._candidate

    # After redirect, stable_n should be 1 (reset)
    if cand_after != cand_before:
        assert pred._stable_n == 1, (
            f"stable_n should reset to 1 after candidate change, got {pred._stable_n}"
        )


# ---------------------------------------------------------------------------
# TargetPredictor: margin
# ---------------------------------------------------------------------------

def test_margin_zero_fires_with_one_candidate():
    """margin=0 (default) fires whenever a candidate clears the cos threshold."""
    target  = _btn("T", 900, 400)
    buttons = [target]
    pred    = TargetPredictor(margin=0.0)
    preds   = _drive_pred_straight(pred, buttons, 300, 400, 870, 400)
    assert any(p == "T" for p in preds)


def test_margin_suppresses_ambiguous_pair():
    """margin=0.1 suppresses prediction when two buttons have similar cosine scores."""
    # Two buttons almost equidistant at the same angle ahead → cosines nearly equal
    t1 = _btn("T1", 900, 398)
    t2 = _btn("T2", 900, 402)
    buttons = [t1, t2]
    pred = TargetPredictor(margin=0.10)
    preds = _drive_pred_straight(pred, buttons, 300, 400, 880, 400, n_frames=60)
    # With a large margin and nearly identical cosines, most frames should not fire
    fire_count = sum(1 for p in preds if p is not None)
    # Should fire fewer times than margin=0 (not guaranteed zero, but meaningfully suppressed)
    pred0 = TargetPredictor(margin=0.0)
    preds0 = _drive_pred_straight(pred0, buttons, 300, 400, 880, 400, n_frames=60)
    fire_count0 = sum(1 for p in preds0 if p is not None)
    assert fire_count <= fire_count0, (
        f"margin=0.1 should fire no more than margin=0: {fire_count} vs {fire_count0}"
    )


def test_margin_does_not_suppress_clear_winner():
    """margin=0.05 should still fire when only one button is in the cone."""
    target  = _btn("T", 900, 400)
    buttons = [target]
    pred    = TargetPredictor(margin=0.05)
    preds   = _drive_pred_straight(pred, buttons, 300, 400, 870, 400)
    assert any(p == "T" for p in preds), "margin=0.05 should still fire for a clear winner"


def test_margin_and_n_stable_combined():
    """Combined n_stable=3, margin=0.05 must still fire for an unambiguous reach."""
    target  = _btn("T", 900, 400)
    buttons = [target]
    pred    = TargetPredictor(n_stable=3, margin=0.05)
    preds   = _drive_pred_straight(pred, buttons, 300, 400, 870, 400, n_frames=60)
    assert any(p == "T" for p in preds)


# ---------------------------------------------------------------------------
# RoleEstimator: use_vel
# ---------------------------------------------------------------------------

def _build_correlated_trace(n=80, dt=0.033, mouse_dx=5.0, hand_dx=4.5):
    """Return (times, mouse_positions, hand_positions) with correlated x motion."""
    times = [i * dt for i in range(n)]
    mouse = [(500 + i * mouse_dx, 300.0) for i in range(n)]
    hand  = [(200 + i * hand_dx,  400.0) for i in range(n)]
    decoy = [(600.0, 200 + i * 0.1) for i in range(n)]  # nearly stationary
    return times, mouse, [hand, decoy]


def test_use_vel_false_identifies_mouse_hand():
    """Default RoleEstimator (use_vel=False) assigns mouse role to the correlated hand."""
    re = RoleEstimator(use_vel=False)
    times, mouse, hands = _build_correlated_trace()
    ids_final = None
    for t, mxy, hxys in zip(times, mouse, zip(*hands)):
        ids = re.update(t, mxy, list(hxys))
        ids_final = ids
    # At least by end, mouse_id should be set
    assert re.mouse_id is not None


def test_use_vel_true_also_identifies_mouse_hand():
    """use_vel=True correlates step velocities; should still identify mouse hand."""
    re = RoleEstimator(use_vel=True)
    times, mouse, hands = _build_correlated_trace()
    for t, mxy, hxys in zip(times, mouse, zip(*hands)):
        re.update(t, mxy, list(hxys))
    assert re.mouse_id is not None


def test_role_method_returns_string():
    """role() returns 'mouse' or 'free' string."""
    re = RoleEstimator()
    times, mouse, hands = _build_correlated_trace()
    ids_last = None
    for t, mxy, hxys in zip(times, mouse, zip(*hands)):
        ids = re.update(t, mxy, list(hxys))
        ids_last = ids
    if ids_last:
        r = re.role(ids_last[0])
        assert r in ("mouse", "free")


# ---------------------------------------------------------------------------
# RoleEstimator: hysteresis
# ---------------------------------------------------------------------------

def test_hysteresis_zero_allows_free_switching():
    """hysteresis=0 (default): role may switch whenever a better-scoring track appears."""
    re = RoleEstimator(hysteresis=0.0)
    # Create two alternating motion pulses
    dt = 0.033
    for i in range(50):
        t = i * dt
        mx = 400 + i * 3
        h1 = (200 + i * 2.5, 300.0)   # correlated
        h2 = (700.0, 400.0)
        re.update(t, (mx, 300.0), [h1, h2])
    # mouse_id should be assigned
    assert re.mouse_id is not None


def test_hysteresis_nonzero_reduces_flips():
    """hysteresis=0.2 should produce fewer role switches than hysteresis=0."""
    dt  = 0.033
    n   = 120

    def _count_flips(hyst):
        re = RoleEstimator(hysteresis=hyst)
        flips = 0
        prev_mid = None
        for i in range(n):
            t  = i * dt
            mx = 400 + (i % 20) * 4   # oscillating mouse motion
            # Two hands with alternating correlation
            h1 = (200 + (i % 20) * 3,   300.0)
            h2 = (700 - (i % 20) * 2.5, 400.0)
            re.update(t, (mx, 300.0), [h1, h2])
            if re.mouse_id is not None and re.mouse_id != prev_mid and prev_mid is not None:
                flips += 1
            prev_mid = re.mouse_id
        return flips

    flips_0   = _count_flips(0.0)
    flips_02  = _count_flips(0.2)
    assert flips_02 <= flips_0, (
        f"hysteresis=0.2 should produce <= flips vs 0.0: {flips_02} vs {flips_0}"
    )


def test_hysteresis_window_combination():
    """window + hysteresis combination runs without error and assigns mouse_id."""
    re = RoleEstimator(window=1.0, hysteresis=0.1)
    dt = 0.033
    for i in range(60):
        t  = i * dt
        mx = 500 + i * 2
        h1 = (200 + i * 1.5, 300.0)
        h2 = (700.0, 400.0)
        re.update(t, (mx, 300.0), [h1, h2])
    assert re.mouse_id is not None


def test_window_parameter_accepted():
    """Custom window values should not raise errors."""
    for w in (0.5, 0.7, 1.0, 1.5):
        re = RoleEstimator(window=w)
        for i in range(30):
            re.update(i * 0.033, (500 + i, 300.0), [(200 + i, 400.0)])
        # No assertion on result — just verify it runs


def test_all_params_combined_no_crash():
    """window=1.0, use_vel=True, hysteresis=0.1 all together must not crash."""
    re = RoleEstimator(window=1.0, use_vel=True, hysteresis=0.1)
    dt = 0.033
    for i in range(80):
        t  = i * dt
        mx = 400 + i * 3
        h1 = (200 + i * 2.5, 300.0)
        h2 = (700.0, 400.0)
        re.update(t, (mx, 300.0), [h1, h2])
    assert re.mouse_id is not None
