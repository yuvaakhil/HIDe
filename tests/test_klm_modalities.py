"""
Tests for analyze_klm_modalities.py using injected fake constants.
No users, no camera.
"""
import math
import pytest

# ---------------------------------------------------------------------------
# Bring in the functions under test with monkey-patchable constants
# ---------------------------------------------------------------------------
import analyze_klm_modalities as M   # gives us access to module-level constants


# Helper: round to 3 dp for tolerance-free comparison
def r3(v):
    return round(v, 3)


# ---------------------------------------------------------------------------
# voice_ptt
# ---------------------------------------------------------------------------

class TestVoicePtt:
    def test_applicable_tasks_return_time(self):
        for tid in ["pick_coral", "choose_eraser", "choose_ellipse", "undo"]:
            t, ops = M.voice_ptt(tid, U=0.8)
            assert t is not None and t > 0
            assert "K_KEY" in ops

    def test_na_tasks_return_none(self):
        for tid in ["paint_stroke", "set_size"]:
            t, ops = M.voice_ptt(tid, U=0.8)
            assert t is None
            assert ops == "n/a"

    def test_formula(self):
        # time = 2*K_KEY + U + RECOG
        U = 0.8
        expected = r3(2 * M.KLM_K_KEY + U + M.KLM_RECOG_S)
        t, _ = M.voice_ptt("pick_coral", U=U)
        assert r3(t) == expected

    def test_varies_with_U(self):
        t1, _ = M.voice_ptt("pick_coral", U=0.4)
        t2, _ = M.voice_ptt("pick_coral", U=1.2)
        assert t1 < t2

    def test_ptt_slower_than_open_by_two_keystrokes(self):
        U = 0.8
        t_ptt,  _ = M.voice_ptt("undo", U=U)
        t_open, _ = M.voice_open("undo", U=U)
        assert r3(t_ptt - t_open) == r3(2 * M.KLM_K_KEY)


# ---------------------------------------------------------------------------
# voice_open
# ---------------------------------------------------------------------------

class TestVoiceOpen:
    def test_applicable(self):
        for tid in ["pick_coral", "choose_eraser", "choose_ellipse", "undo"]:
            t, ops = M.voice_open(tid, U=0.6)
            assert t is not None and t > 0

    def test_na(self):
        t, _ = M.voice_open("paint_stroke")
        assert t is None

    def test_formula(self):
        U = 1.0
        expected = r3(U + M.KLM_RECOG_S)
        t, _ = M.voice_open("pick_coral", U=U)
        assert r3(t) == expected


# ---------------------------------------------------------------------------
# gesture
# ---------------------------------------------------------------------------

class TestGesture:
    def test_applicable(self):
        for tid in ["pick_coral", "choose_eraser", "undo"]:
            t, ops = M.gesture(tid, G=0.4)
            assert t is not None and t > 0

    def test_na_ellipse(self):
        t, _ = M.gesture("choose_ellipse")
        assert t is None

    def test_na_paint_stroke(self):
        t, _ = M.gesture("paint_stroke")
        assert t is None

    def test_fist_peace_formula(self):
        G = 0.4
        t, _ = M.gesture("pick_coral", G=G)
        assert r3(t) == r3(G)
        t2, _ = M.gesture("choose_eraser", G=G)
        assert r3(t2) == r3(G)

    def test_swipe_adds_swipe_window(self):
        G = 0.4
        t, _ = M.gesture("undo", G=G)
        assert r3(t) == r3(G + M.GESTURE_SWIPE_WIN)

    def test_varies_with_G(self):
        t1, _ = M.gesture("pick_coral", G=0.2)
        t2, _ = M.gesture("pick_coral", G=0.6)
        assert t1 < t2


# ---------------------------------------------------------------------------
# dwell
# ---------------------------------------------------------------------------

class TestDwell:
    def test_applicable(self):
        for tid in ["pick_coral", "set_size", "choose_eraser", "choose_ellipse", "undo"]:
            t, ops = M.dwell(tid)
            assert t is not None and t > 0
            assert "dwell" in ops

    def test_na_paint_stroke(self):
        t, _ = M.dwell("paint_stroke")
        assert t is None

    def test_includes_dwell_s(self):
        t, ops = M.dwell("pick_coral")
        # Must include at least one dwell period
        assert t >= M.DWELL_S

    def test_set_size_includes_three_dwell_periods(self):
        t, ops = M.dwell("set_size")
        # 3 × DWELL_S is the minimum contribution
        assert t >= 3 * M.DWELL_S

    def test_dwell_slower_than_smart(self):
        """Dwell adds 0.8 s where smart adds ~0.2 s click; dwell should always be slower."""
        from analyze_klm import run as klm_run
        base = klm_run()
        base_map = {r["task"]: r for r in base["rows"]}
        from analyze_klm import TASKS
        for task_id, task_label in TASKS:
            td, _ = M.dwell(task_id)
            if td is None:
                continue
            smart_t = base_map.get(task_label, {}).get("smart")
            if smart_t is not None:
                assert td > smart_t, (
                    f"dwell({task_label})={td:.3f} should exceed smart={smart_t:.3f}"
                )


# ---------------------------------------------------------------------------
# sensitivity / break-even
# ---------------------------------------------------------------------------

class TestBreakeven:
    def _base_rows(self):
        from analyze_klm import run as klm_run
        return klm_run()["rows"]

    def test_voice_ptt_breakeven_vs_static_pick_coral(self):
        base_rows = self._base_rows()
        sens = M.sensitivity(base_rows)
        row = next(r for r in sens if r["modality"] == "voice_ptt" and "coral" in r["task"].lower())
        static_t = row["static_t"]
        expected_U = r3(static_t - 2 * M.KLM_K_KEY - M.KLM_RECOG_S)
        assert r3(row["breakeven_vs_static"]) == expected_U

    def test_voice_open_breakeven_always_closer_than_ptt(self):
        """voice_open break-even U* is always higher than voice_ptt U* (less overhead)."""
        base_rows = self._base_rows()
        sens = M.sensitivity(base_rows)
        for tid in ["pick_coral", "choose_eraser", "undo"]:
            task_label = next(t[1] for t in M.TASKS if t[0] == tid)
            ptt  = next((r for r in sens if r["modality"] == "voice_ptt"  and r["task"] == task_label), None)
            opn  = next((r for r in sens if r["modality"] == "voice_open" and r["task"] == task_label), None)
            if ptt and opn:
                assert opn["breakeven_vs_static"] >= ptt["breakeven_vs_static"]

    def test_gesture_breakeven_vs_static_is_static_time(self):
        """For fist/peace (no swipe_win), G* = static_time exactly."""
        base_rows = self._base_rows()
        sens = M.sensitivity(base_rows)
        for tid in ["pick_coral", "choose_eraser"]:
            task_label = next(t[1] for t in M.TASKS if t[0] == tid)
            row = next((r for r in sens if r["modality"] == "gesture" and r["task"] == task_label), None)
            if row:
                assert r3(row["breakeven_vs_static"]) == r3(row["static_t"])

    def test_gesture_undo_breakeven_less_than_static(self):
        """Swipe adds SWIPE_WIN, so G* = static_time - SWIPE_WIN < static_time."""
        base_rows = self._base_rows()
        sens = M.sensitivity(base_rows)
        row = next((r for r in sens if r["modality"] == "gesture" and "undo" in r["task"].lower()), None)
        if row:
            assert row["breakeven_vs_static"] < row["static_t"]


# ---------------------------------------------------------------------------
# run() integration
# ---------------------------------------------------------------------------

class TestRunIntegration:
    def test_run_returns_rows(self):
        result = M.run()
        assert "rows" in result
        assert len(result["rows"]) == len(M.TASKS) + 1  # tasks + TOTAL

    def test_all_conditions_present(self):
        result = M.run()
        from analyze_klm import CONDITIONS
        all_conds = list(CONDITIONS) + M.MODALITIES
        for cond in all_conds:
            for row in result["rows"]:
                assert cond in row, f"Condition {cond!r} missing from row {row['task']!r}"

    def test_na_tasks_have_none(self):
        result = M.run()
        rows = {r["task"]: r for r in result["rows"] if r["task"] != "TOTAL (simulated)"}
        from analyze_klm import TASKS
        for task_id, task_label in TASKS:
            if task_id == "paint_stroke":
                assert rows[task_label]["voice_ptt"] is None
                assert rows[task_label]["voice_open"] is None
                assert rows[task_label]["gesture"] is None
                assert rows[task_label]["dwell"] is None
            if task_id == "set_size":
                assert rows[task_label]["voice_ptt"] is None
                assert rows[task_label]["voice_open"] is None
                assert rows[task_label]["gesture"] is None

    def test_voice_ptt_always_slower_than_voice_open_for_same_task(self):
        result = M.run()
        rows = {r["task"]: r for r in result["rows"] if r["task"] != "TOTAL (simulated)"}
        for task_id, task_label in M.TASKS:
            if task_id in M.VOICE_TASKS:
                ptt  = rows[task_label]["voice_ptt"]
                opn  = rows[task_label]["voice_open"]
                assert ptt > opn, (
                    f"{task_label}: voice_ptt={ptt:.3f} should > voice_open={opn:.3f}"
                )

    def test_u_parameter_propagates(self):
        r1 = M.run(U=0.4)
        r2 = M.run(U=1.2)
        rows1 = {r["task"]: r for r in r1["rows"] if r["task"] != "TOTAL (simulated)"}
        rows2 = {r["task"]: r for r in r2["rows"] if r["task"] != "TOTAL (simulated)"}
        from analyze_klm import TASKS
        for _, label in TASKS:
            vp1 = rows1[label]["voice_ptt"]
            vp2 = rows2[label]["voice_ptt"]
            if vp1 is not None and vp2 is not None:
                assert vp2 > vp1

    def test_existing_conditions_unchanged(self):
        """The existing static/manual/adaptive/smart values must not change."""
        from analyze_klm import run as klm_run, TASKS
        base = klm_run()
        result = M.run()
        base_map   = {r["task"]: r for r in base["rows"]}
        result_map = {r["task"]: r for r in result["rows"]}
        for _, label in TASKS:
            for cond in ["static", "manual", "adaptive", "smart"]:
                b = base_map.get(label, {}).get(cond)
                n = result_map.get(label, {}).get(cond)
                assert b == n, (
                    f"{label}/{cond}: base={b} != new={n}. Existing results must not change."
                )
