"""
Run all HIDe evaluation scripts and write hide_out/eval/summary.md.

Usage:
    python run_all_eval.py              # runs all simulation-only tasks
    python run_all_eval.py --latency    # also runs measure_latency.py (~30 s)
    python run_all_eval.py --voice      # also runs analyze_voice.py (needs pyttsx3+vosk, ~10 min)
    python run_all_eval.py --seed 42    # different random seed

All key numbers are reproduced from scratch; delete hide_out/eval/ and re-run to regenerate.
See README section "Reproducing the evaluation" for details.

Outputs (all under hide_out/eval/):
  klm.csv / klm_constants.txt  -- KLM times and operator constants
  predictor.csv                -- TargetPredictor at noise=0 and noise=40
  dwell.csv                    -- Dwell reset-rate sweep
  noise_params.txt             -- Noise simulation parameters
  controls.csv                 -- Control counts per layout
  latency_real.csv             -- Real-webcam latency (if --latency + camera)
"""
import argparse
import os
import sys
import time

OUT_DIR = "hide_out/eval"


def _run_script(name, fn, kwargs):
    t0 = time.time()
    try:
        result = fn(**kwargs)
        return result, time.time() - t0, None
    except Exception as e:
        import traceback
        return None, time.time() - t0, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",     default=OUT_DIR)
    ap.add_argument("--seed",    type=int, default=7)
    ap.add_argument("--latency", action="store_true",
                    help="also run measure_latency.py (adds ~30 s)")
    ap.add_argument("--voice", action="store_true",
                    help="also run analyze_voice.py (needs pyttsx3 + vosk model, adds ~10 min)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    kw = {"seed": a.seed}

    # 1. KLM
    print("=== [1/7] analyze_klm.py ===")
    import analyze_klm
    analyze_klm.OUT_DIR = a.out
    klm_res, klm_t, klm_err = _run_script("klm", analyze_klm.run, kw)
    if klm_res:
        analyze_klm.save_csv(klm_res["rows"], a.out)
        analyze_klm.save_constants_txt(klm_res, a.out)
        analyze_klm.try_save_chart(klm_res["rows"], a.out)
        analyze_klm.print_table(klm_res["rows"])
        totals = klm_res["rows"][-1]
        s_ref = totals["static"]
        for cond in analyze_klm.CONDITIONS:
            t = totals[cond]
            pct = (t - s_ref) / s_ref * 100 if s_ref else 0.0
            print(f"  {cond}: {t:.3f} s  ({pct:+.1f}% vs static)")
        print(f"  done in {klm_t:.1f}s")
    else:
        print(f"  ERROR: {klm_err}")

    # 2. Noise ablation
    print("\n=== [2/7] analyze_noise.py ===")
    import analyze_noise
    noise_res, noise_t, noise_err = _run_script("noise", analyze_noise.run, kw)
    if noise_res:
        analyze_noise.save_csv(noise_res, a.out)
        analyze_noise.save_noise_params_txt(a.seed, a.out)
        analyze_noise.try_save_chart(noise_res, a.out)
        analyze_noise.print_exit_comparison(noise_res)
        print(f"  {len(noise_res)} cells -- done in {noise_t:.1f}s")
    else:
        print(f"  ERROR: {noise_err}")

    # 3. Sensitivity
    print("\n=== [3/7] analyze_sensitivity.py ===")
    import analyze_sensitivity
    sens_res, sens_t, sens_err = _run_script("sens", analyze_sensitivity.run, kw)
    if sens_res:
        expand_rows, dwell_rows, pinch_rows = sens_res
        analyze_sensitivity.save_csv(expand_rows, "expand", a.out)
        analyze_sensitivity.save_csv(dwell_rows,  "dwell",  a.out)
        analyze_sensitivity.save_csv(pinch_rows,  "pinch",  a.out)
        analyze_sensitivity.save_dwell_eval_csv(dwell_rows, a.out)
        analyze_sensitivity.try_save_charts(expand_rows, dwell_rows, pinch_rows, a.out)
        for r in dwell_rows:
            mark = " [DEFAULT]" if abs(r["dwell_s"] - 0.8) < 0.01 else ""
            print(f"  dwell={r['dwell_s']:.1f}s  pct_reset={r['pct_reset']:.1f}%  "
                  f"n={r['n_trials']}{mark}")
        print(f"  done in {sens_t:.1f}s")
    else:
        print(f"  ERROR: {sens_err}")

    # 4. Roles + predictor
    print("\n=== [4/7] analyze_roles_prediction.py ===")
    import analyze_roles_prediction as arp
    rp_res, rp_t, rp_err = _run_script("rp", arp.run, kw)
    if rp_res:
        roles_rows, pred_rows = rp_res
        arp.save_csv(roles_rows, "roles",     a.out)
        arp.save_csv(pred_rows,  "predictor", a.out)
        arp.save_predictor_eval_csv(pred_rows, a.out)
        arp.try_save_charts(roles_rows, pred_rows, a.out)
        for r in [p for p in pred_rows if p["noise_sigma_px"] in (0.0, 40.0)]:
            print(f"  noise={r['noise_sigma_px']:.0f}px  hit={r['hit_rate']:.4f}  "
                  f"coverage={r['coverage']:.4f}  hit_among_pred={r['hit_rate_among_predicted']:.4f}  "
                  f"tba={r['time_before_arrival_ms']:.1f}ms")
        print(f"  done in {rp_t:.1f}s")
    else:
        print(f"  ERROR: {rp_err}")

    # 5. Control counts
    print("\n=== [5/7] analyze_controls.py ===")
    import analyze_controls as ac
    ctrl_res, ctrl_t, ctrl_err = _run_script("controls", ac.run, {})
    if ctrl_res:
        ctrl_rows = ctrl_res["rows"]
        ac.save_csv(ctrl_rows, a.out)
        ac.print_table(ctrl_rows)
        print(f"  done in {ctrl_t:.1f}s")
    else:
        ctrl_rows = None
        print(f"  ERROR: {ctrl_err}")

    # 6. Latency (optional)
    lat_res = lat_err = None
    if a.latency:
        print("\n=== [6/7] measure_latency.py ===")
        import measure_latency as ml
        if ml._probe_camera(0):
            print("  Real camera found -- measuring webcam latency ...")
            try:
                real_rows = ml.measure_real_camera_latency(cam_index=0, n_frames=200)
                ml.save_real_latency_csv(real_rows, a.out)
                for stage in ("capture_ms", "landmarks_ms", "layout_ms", "total_ms"):
                    s = ml._stats([r[stage] for r in real_rows])
                    print(f"    {stage:<14}: mean={s['mean']}  median={s['median']}  p95={s['p95']}")
            except Exception as exc:
                print(f"  Real-camera measurement failed: {exc}")
        else:
            print("  No camera detected. To measure real-webcam latency, run:")
            print("    python measure_latency.py --latency --cam 0")
        lat_res, lat_t, lat_err = _run_script(
            "lat", ml.run,
            {"seed": a.seed, "duration_s": 30, "n_transitions": 100})
        if lat_res:
            step_stats, delay_sum, raw_delays = lat_res
            ml.save_csv(step_stats, delay_sum, raw_delays, a.out)
            ml.try_save_chart(step_stats, delay_sum, raw_delays, a.out)
            print(f"  Simulator: FPS={step_stats['fps_measured']}  "
                  f"step_p95={step_stats['step_p95_ms']} ms  -- done in {lat_t:.1f}s")
        else:
            print(f"  ERROR: {lat_err}")
    else:
        print("\n[6/7] measure_latency.py -- skipped (pass --latency to include simulator timing)")

    # 7. Voice (optional)
    voice_res = voice_err = None
    if a.voice:
        print("\n=== [7/7] analyze_voice.py ===")
        import analyze_voice as av
        voice_res, voice_t, voice_err = _run_script(
            "voice", av.run,
            {"seed": a.seed, "out_dir": os.path.join(a.out, "voice"), "verbose": True})
        if voice_res:
            av.save_csvs(voice_res, os.path.join(a.out, "voice"))
            av.try_save_charts(voice_res, os.path.join(a.out, "voice"))
            s = voice_res["lat_summary"]
            print(f"  voices={voice_res['n_voices']}  "
                  f"accuracy_summary see voice_summary.csv  "
                  f"lat_mean={s['mean_ms']} ms  -- done in {voice_t:.1f}s")
        else:
            print(f"  ERROR: {voice_err}")
    else:
        print("\n[7/7] analyze_voice.py -- skipped (pass --voice to run)")

    # -------------------------------------------------------------------------
    # Print final summary table
    # -------------------------------------------------------------------------
    print("\n" + "=" * 68)
    print("FINAL SUMMARY TABLE  (seed={})".format(a.seed))
    print("=" * 68)

    # KLM totals
    if klm_res:
        totals = klm_res["rows"][-1]
        s_ref  = totals["static"]
        print("\n[Task 1 -- KLM Predicted Total Time (s), 6 tasks summed]")
        for cond in analyze_klm.CONDITIONS:
            t   = totals[cond]
            pct = (t - s_ref) / s_ref * 100 if s_ref else 0.0
            print(f"  {cond:<10}: {t:.3f} s  ({pct:+.1f}% vs static)")

    # Predictor at noise=0 and noise=40
    if rp_res:
        _, pred_rows = rp_res
        print("\n[Task 2 -- TargetPredictor (noise=0 and noise=40 px)]")
        print(f"  {'noise_px':>8}  {'hit_rate':>9}  {'coverage':>9}  "
              f"{'hit_among_pred':>15}  {'tba_ms':>8}")
        for r in [p for p in pred_rows if p["noise_sigma_px"] in (0.0, 40.0)]:
            print(f"  {r['noise_sigma_px']:>8.0f}  {r['hit_rate']:>9.4f}  "
                  f"{r['coverage']:>9.4f}  {r['hit_rate_among_predicted']:>15.4f}  "
                  f"{r['time_before_arrival_ms']:>8.1f}")

    # Dwell reset rate
    if sens_res:
        _, dwell_rows, _ = sens_res
        print("\n[Task 3 -- Dwell reset rate (tremor sigma=4 px/s, thresh=10 px)]")
        print(f"  {'dwell_s':>8}  {'pct_reset':>10}  {'n_trials':>8}")
        for r in dwell_rows:
            mark = " [DEFAULT]" if abs(r["dwell_s"] - 0.8) < 0.01 else ""
            print(f"  {r['dwell_s']:>8.1f}  {r['pct_reset']:>10.1f}%  {r['n_trials']:>8}{mark}")

    # Noise 0ms vs 900ms
    if noise_res:
        r0   = next((r for r in noise_res if r["enter_ms"]==220 and r["exit_ms"]==0),   None)
        r900 = next((r for r in noise_res if r["enter_ms"]==220 and r["exit_ms"]==900), None)
        print("\n[Task 4 -- Noise model  exit_ms=0 vs exit_ms=900 (enter_ms=220)]")
        print(f"  {'metric':<22}  {'exit=0':>8}  {'exit=900':>10}")
        if r0 and r900:
            for key, label in [("shifts_per_min","shifts/min"),
                                ("wrong_collapses","wrong_collapses"),
                                ("exit_delay_ms","exit_delay_ms")]:
                print(f"  {label:<22}  {r0[key]:>8.2f}  {r900[key]:>10.2f}")

    # Control counts
    if ctrl_res:
        print("\n[Task 5 -- Control counts per layout]")
        print(f"  {'layout':<12}  {'tools':>6}  {'actions':>8}  {'colors':>7}  "
              f"{'size':>5}  {'menus':>6}  {'layers':>7}  {'total':>6}")
        expected = {"minimal": 0, "one-hand": 13, "full": 35}
        for r in ctrl_res["rows"]:
            exp  = expected.get(r["layout"])
            note = ""
            if exp is not None and r["total"] != exp:
                note = f"  <- DIFFERS from expected {exp}"
            elif exp is not None:
                note = f"  (matches {exp})"
            print(f"  {r['layout']:<12}  {r['tools']:>6}  {r['actions']:>8}  "
                  f"{r['colors']:>7}  {r['size']:>5}  {r['menus']:>6}  "
                  f"{r['layers']:>7}  {r['total']:>6}{note}")

    # Latency
    print("\n[Task 6 -- Real-webcam latency]")
    if a.latency and lat_res:
        step_stats, _, _ = lat_res
        print(f"  Simulator step p95: {step_stats['step_p95_ms']} ms")
    else:
        print("  No camera detected. Run:  python measure_latency.py --latency --cam 0")

    print("\n" + "=" * 68)

    # -------------------------------------------------------------------------
    # Write summary.md
    # -------------------------------------------------------------------------
    md_path = os.path.join(a.out, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:

        f.write("# HIDe Evaluation Summary\n\n")
        f.write(f"> **Reproducibility:** `python run_all_eval.py --seed {a.seed}`  \n")
        f.write("> All simulation results use this fixed seed.  \n")
        f.write("> All numbers labelled **simulated** or **measured (simulator)** unless otherwise stated.\n\n")

        # 1. KLM
        f.write("## 1. KLM Predicted Task Completion Times (simulated)\n\n")
        if klm_res:
            rows = klm_res["rows"]
            f.write(f"Controls visible -- full: {klm_res['n_static']}, near: {klm_res['n_near']}  \n")
            f.write(f"Hick M-scale for near layout: {klm_res['m_near_scale']}  \n\n")
            # Table
            f.write("| Task | static | manual | adaptive | smart |\n")
            f.write("|------|-------:|-------:|---------:|------:|\n")
            for r in rows:
                f.write(f"| {r['task']} | {r['static']} | {r['manual']} | {r['adaptive']} | {r['smart']} |\n")
            f.write("\n*All times in seconds (predicted). Fitts a=0.1 s, b=0.15 s/bit.*\n\n")
        else:
            f.write(f"**ERROR:** {klm_err}\n\n")

        # 2. Noise
        f.write("## 2. Hysteresis Ablation (simulated)\n\n")
        if noise_res:
            default = next((r for r in noise_res if r["enter_ms"]==220 and r["exit_ms"]==900), None)
            f.write("| enter_ms | exit_ms | shifts/min | absorbed | wrong_col | enter_dly_ms | exit_dly_ms |\n")
            f.write("|--------:|--------:|-----------:|---------:|----------:|-------------:|------------:|\n")
            for r in noise_res:
                mark = " [DEFAULT]" if (r["enter_ms"], r["exit_ms"]) == (220, 900) else ""
                f.write(f"| {r['enter_ms']} | {r['exit_ms']} | {r['shifts_per_min']} | "
                        f"{r['absorbed']} | {r['wrong_collapses']} | "
                        f"{r['enter_delay_ms']} | {r['exit_delay_ms']} |{mark}\n")
            f.write(f"\n{analyze_noise.TRADEOFF}\n\n")
        else:
            f.write(f"**ERROR:** {noise_err}\n\n")

        # 3. Sensitivity
        f.write("## 3. Parameter Sensitivity (simulated)\n\n")
        if sens_res:
            expand_rows, dwell_rows, pinch_rows = sens_res
            f.write("### EXPAND_PX vs Fitts ID\n\n")
            f.write("| expand_px | mean_id | min_id | max_id |\n")
            f.write("|----------:|--------:|-------:|-------:|\n")
            for r in expand_rows:
                f.write(f"| {r['expand_px']} | {r['mean_fitts_id']} | "
                        f"{r['min_fitts_id']} | {r['max_fitts_id']} |\n")
            f.write("\n### DWELL_S with tremor (sigma=4 px/s)\n\n")
            f.write("| dwell_s | P(reset) | E[T] (s) |\n")
            f.write("|--------:|---------:|---------:|\n")
            for r in dwell_rows:
                f.write(f"| {r['dwell_s']} | {r['p_reset']} | {r['expected_time_s']} |\n")
            f.write("\n### PINCH hysteresis (default row)\n\n")
            default_pinch = next(
                (r for r in pinch_rows
                 if abs(r["pinch_on"] - 0.28) < 0.01 and abs(r["pinch_off"] - 0.42) < 0.01),
                None)
            if default_pinch:
                f.write(f"Default PINCH_ON=0.28 / PINCH_OFF=0.42: "
                        f"false_pinch={default_pinch['false_pinch_rate']:.4f}, "
                        f"missed_pinch={default_pinch['missed_pinch_rate']:.4f}\n\n")
        else:
            f.write(f"**ERROR:** {sens_err}\n\n")

        # 4. Roles + predictor
        f.write("## 4. Algorithmic Accuracy on Synthetic Traces (simulated)\n\n")
        if rp_res:
            roles_rows, pred_rows = rp_res
            f.write("### RoleEstimator\n\n")
            f.write("| noise_px | accuracy | decided% | t2first_ms |\n")
            f.write("|--------:|--------:|--------:|----------:|\n")
            for r in roles_rows:
                f.write(f"| {r['noise_sigma_px']} | {r['accuracy']} | "
                        f"{r['pct_trials_decided']} | {r['time_to_first_ms']} |\n")
            f.write("\n### TargetPredictor\n\n")
            f.write("| noise_px | hit_rate | coverage | false_enlarge |\n")
            f.write("|--------:|--------:|--------:|-------------:|\n")
            for r in pred_rows:
                f.write(f"| {r['noise_sigma_px']} | {r['hit_rate']} | "
                        f"{r['coverage']} | {r['false_enlarge']} |\n")
            f.write("\n")
        else:
            f.write(f"**ERROR:** {rp_err}\n\n")

        # 5. Latency
        f.write("## 5. System Latency (measured simulator)\n\n")
        if lat_res:
            step_stats, delay_sum, _ = lat_res
            f.write(f"Source: {step_stats['source']}  \n")
            f.write(f"Duration: {step_stats['duration_s']} s, "
                    f"frames: {step_stats['n_frames']}  \n\n")
            f.write(f"| metric | value |\n|--------|------:|\n")
            for k in ("fps_measured", "step_mean_ms", "step_median_ms", "step_p95_ms", "step_max_ms"):
                f.write(f"| {k} | {step_stats[k]} |\n")
            f.write("\n| direction | mean_ms | median_ms | p95_ms | n |\n")
            f.write("|-----------|--------:|----------:|-------:|--:|\n")
            for d, s in delay_sum.items():
                if s:
                    f.write(f"| {d} | {s.get('mean_ms','')} | {s.get('median_ms','')} | "
                            f"{s.get('p95_ms','')} | {s.get('n','')} |\n")
            f.write("\n*Real webcam would be slower due to MediaPipe inference (~5-30 ms/frame on CPU).*\n\n")
        elif lat_err:
            f.write(f"**ERROR:** {lat_err}\n\n")
        else:
            f.write("Not run (pass `--latency` to include).\n\n")

        # 6. Voice
        f.write("## 6. Voice Command Evaluation (simulated speech)\n\n")
        if voice_res and voice_res.get("rows"):
            vr = voice_res
            f.write(f"Voices: {', '.join(vr['voices'])}  \n")
            f.write(f"Command vocab: {vr['n_commands']} words  |  "
                    f"Non-command phrases: {vr['n_noncommand']}  |  Seed: {vr['seed']}  \n\n")
            f.write("| voice | rate | snr | n | accuracy | wrong | miss |\n")
            f.write("|-------|------|-----|--:|--------:|------:|-----:|\n")
            for r in vr["rows"]:
                f.write(f"| {r['voice']} | {r['rate']} | {r['snr']} | {r['n_clips']} | "
                        f"{r['accuracy']} | {r['wrong_rate']} | {r['miss_rate']} |\n")
            s = vr["lat_summary"]
            f.write(f"\nLatency: mean={s['mean_ms']} ms  median={s['median_ms']} ms  "
                    f"p95={s['p95_ms']} ms  (n={s['n']})\n\n")
            f.write("*All speech is SYNTHETIC (pyttsx3/SAPI5). No real recordings made.*\n\n")
        elif voice_err:
            f.write(f"**ERROR:** {voice_err}\n\n")
        else:
            f.write("Not run (pass `--voice` to include).\n\n")

        f.write("---\n\n")
        f.write("*Generated by `run_all_eval.py`. "
                "Delete `hide_out/eval/` and re-run to regenerate.*\n")

    print(f"\n=== Summary written: {md_path} ===")

    # Print any errors
    errors = [(n, e) for n, e in [
        ("klm", klm_err), ("noise", noise_err), ("sens", sens_err),
        ("rp", rp_err), ("controls", ctrl_err), ("lat", lat_err),
        ("voice", voice_err)] if e]
    if errors:
        print(f"\n{len(errors)} script(s) had errors:")
        for name, err in errors:
            print(f"\n--- {name} ---\n{err}")
    else:
        print("All scripts completed without errors.")


if __name__ == "__main__":
    main()
