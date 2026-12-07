"""
Participant-free voice command evaluation using synthetic speech.

ALL SPEECH IS SYNTHETIC — rendered by pyttsx3/SAPI5, NOT recorded from real people.
All numbers are labelled "simulated speech" throughout.
Fixed seed (--seed, default 7) makes every number reproducible.

Method
------
1. Each command word (brush, eraser, …, coral, …) and each non-command phrase is rendered
   to a 16 kHz mono WAV by every installed English SAPI5 voice at three speaking rates
   (slow=120 wpm, normal=150 wpm, fast=200 wpm).
2. White noise and room noise (low-pass-filtered noise + random clicks) are added at
   SNRs of clean (∞ dB), 20 dB, 10 dB and 5 dB using a seeded RNG.
3. Each noisy clip is fed to the same offline Vosk recogniser (grammar-restricted to the
   app vocabulary) that the app uses, then through parse_command.
4. Metrics are collected per (voice, rate, SNR): command accuracy, wrong-command rate,
   miss rate; false-trigger rate on non-command phrases and on silence/noise clips;
   and Vosk processing latency (mean / median / p95).
5. A confusion matrix is produced at 10 dB SNR across all voices and rates.

Outputs in hide_out/eval/voice/:
  voice_summary.csv       — per-(voice, rate, snr) accuracy, wrong, miss
  voice_false_triggers.csv — false-trigger rate on non-commands and silence
  voice_latency.csv       — per-clip latency numbers
  voice_confusion_10db.csv — confusion matrix at 10 dB
  voice_accuracy.png      — accuracy vs SNR, one line per voice
  voice_latency.png       — latency histogram
  voice_confusion.png     — confusion matrix heat-map at 10 dB

Requirements
------------
  pip install pyttsx3 vosk numpy     (all present on this machine)
  Vosk model in models/vosk-model-small-en-us-0.15/

Do NOT record or save any real person's voice.
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import wave

import numpy as np

# ---------------------------------------------------------------------------
# App vocabulary (via hide_app.voice so we share the same parse logic)
# ---------------------------------------------------------------------------
try:
    from hide_app.voice import (COMMANDS, _GRAMMAR_WORDS, _GRAMMAR_WORDS_WITH_UNK,
                                 parse_command, accept_result, find_model, PALETTE_NAMES)
except ImportError:
    sys.path.insert(0, os.path.dirname(__file__))
    from hide_app.voice import (COMMANDS, _GRAMMAR_WORDS, _GRAMMAR_WORDS_WITH_UNK,
                                 parse_command, accept_result, find_model, PALETTE_NAMES)

COMMAND_VOCAB = list(COMMANDS.keys()) + list(PALETTE_NAMES)   # 17 words
SAMPLE_RATE   = 16000

NON_COMMAND_PHRASES = [
    "hello world",
    "how are you today",
    "open the file now",
    "music playing now",
    "next presentation slide",
]

SILENCE_DURATION_S = 1.5    # pure silence / noise-only clips

RATES = [
    ("slow",   120),
    ("normal", 150),
    ("fast",   200),
]

SNR_LEVELS = [None, 20, 10, 5]   # None = clean (no noise added)
CONFUSION_SNR = 10               # SNR for confusion matrix
CONF_SWEEP = [0.5, 0.65, 0.8, 0.9]   # VOICE_MIN_CONF values to sweep


# ---------------------------------------------------------------------------
# TTS synthesis
# ---------------------------------------------------------------------------

def list_voices():
    """Return list of dicts {id, name, lang} for installed English voices."""
    try:
        import pyttsx3
    except ImportError:
        return []
    e = pyttsx3.init()
    voices = []
    for v in e.getProperty("voices"):
        langs = [str(l) for l in (v.languages or [])]
        if any("en" in l.lower() for l in langs) or "english" in v.name.lower():
            voices.append({"id": v.id, "name": v.name, "lang": langs})
    e.stop()
    return voices


def _short_name(voice_name):
    """Extract a short label: last word of the name before 'Desktop'."""
    parts = voice_name.split()
    if "Desktop" in parts:
        idx = parts.index("Desktop")
        return parts[idx - 1] if idx > 0 else parts[0]
    return parts[-1] if parts else voice_name


def _wav_to_16k(path):
    """Load a WAV file and return 16 kHz mono int16 array, or None on error."""
    if not os.path.exists(path) or os.path.getsize(path) < 44:
        return None
    try:
        with wave.open(path, "rb") as wf:
            channels  = wf.getnchannels()
            orig_rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            nframes   = wf.getnframes()
            raw       = wf.readframes(nframes)
    except Exception:
        return None

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16)
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) * 256
    else:
        return None

    if channels == 2:
        samples = samples[::2]

    if orig_rate != SAMPLE_RATE:
        n_orig   = len(samples)
        n_target = int(n_orig * SAMPLE_RATE / orig_rate)
        if n_target < 1:
            return None
        indices  = np.linspace(0, n_orig - 1, n_target)
        samples  = np.interp(indices, np.arange(n_orig),
                             samples.astype(np.float32)).astype(np.int16)

    pad = np.zeros(int(0.3 * SAMPLE_RATE), dtype=np.int16)
    return np.concatenate([pad, samples, pad])


def render_word(engine, voice_id, rate, text, tmpdir):
    """Render one text clip. Used by tests; production code uses render_batch."""
    path = os.path.join(tmpdir, "_tts_tmp.wav")
    if os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass
    try:
        engine.setProperty("voice", voice_id)
        engine.setProperty("rate",  rate)
        engine.save_to_file(text, path)
        engine.runAndWait()
    except Exception as e:
        print(f"  [TTS error] voice={voice_id!r} rate={rate} text={text!r}: {e}")
        return None
    return _wav_to_16k(path)


def render_batch(voice_id, rate_wpm, texts, tmpdir):
    """Render all texts for one voice+rate with a fresh engine per batch.

    Returns {text: int16_array_or_None}.
    Fresh engine per batch avoids pyttsx3 event-loop hang on reuse.
    """
    import pyttsx3
    paths = {}
    for i, text in enumerate(texts):
        safe = "".join(c if c.isalnum() else "_" for c in text)[:20]
        paths[text] = os.path.join(tmpdir, f"clip_{i:04d}_{safe}.wav")

    engine = pyttsx3.init()
    try:
        engine.setProperty("voice", voice_id)
        engine.setProperty("rate",  rate_wpm)
        for text, path in paths.items():
            engine.save_to_file(text, path)
        engine.runAndWait()
    except Exception as e:
        print(f"  [TTS batch error] voice={voice_id!r} rate={rate_wpm}: {e}")
    finally:
        try:
            engine.stop()
        except Exception:
            pass

    return {text: _wav_to_16k(path) for text, path in paths.items()}


# ---------------------------------------------------------------------------
# Noise generation
# ---------------------------------------------------------------------------

def _rms(x):
    return math.sqrt(float(np.mean(x.astype(np.float64) ** 2)))


def _scale_to_snr(signal_f64, noise_f64, snr_db):
    """Return noise scaled so signal/noise power ratio = snr_db."""
    sig_pwr   = np.mean(signal_f64 ** 2)
    noise_pwr = np.mean(noise_f64  ** 2)
    if sig_pwr < 1e-12 or noise_pwr < 1e-12:
        return noise_f64
    snr_lin   = 10 ** (snr_db / 10.0)
    return noise_f64 * math.sqrt(sig_pwr / (snr_lin * noise_pwr))


def _white_noise(n, rng):
    return rng.standard_normal(n).astype(np.float64)


def _lowpass(x, cutoff_hz, sr):
    """Single-pole IIR low-pass (EMA approximation)."""
    rc    = 1.0 / (2 * math.pi * cutoff_hz)
    dt    = 1.0 / sr
    alpha = dt / (rc + dt)
    y     = np.empty_like(x)
    y[0]  = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y


def _room_noise(n, rng):
    """Low-pass filtered noise + occasional short random clicks."""
    base   = _lowpass(_white_noise(n, rng), 400, SAMPLE_RATE)
    # Add clicks: ~3 per second on average
    n_clicks = max(1, int(n / SAMPLE_RATE * 3))
    for _ in range(n_clicks):
        pos    = rng.integers(0, max(1, n - 10))
        length = rng.integers(2, 10)
        base[pos:pos + length] += rng.standard_normal(length) * 3.0
    return base


def add_noise(signal_i16, snr_db, noise_type, rng):
    """Return noisy int16 array. noise_type in ('white', 'room')."""
    if snr_db is None:
        return signal_i16.copy()
    sig_f = signal_i16.astype(np.float64)
    n     = len(sig_f)
    if noise_type == "white":
        noise = _white_noise(n, rng)
    else:
        noise = _room_noise(n, rng)
    scaled = _scale_to_snr(sig_f, noise, snr_db)
    noisy  = np.clip(sig_f + scaled, -32768, 32767).astype(np.int16)
    return noisy


def measure_actual_snr(signal_i16, noisy_i16):
    """Verify SNR for the test."""
    sig   = signal_i16.astype(np.float64)
    noisy = noisy_i16.astype(np.float64)
    noise = noisy - sig
    sp = np.mean(sig   ** 2)
    np_ = np.mean(noise ** 2)
    if sp < 1e-12 or np_ < 1e-12:
        return None
    return 10 * math.log10(sp / np_)


# ---------------------------------------------------------------------------
# Vosk offline recogniser
# ---------------------------------------------------------------------------

def _load_vosk_model(model_path=None):
    """Load Vosk model. Returns model or None."""
    mp = find_model(model_path)
    if mp is None:
        return None, None
    try:
        import vosk
        model = vosk.Model(mp)
        return model, mp
    except Exception as e:
        print(f"[voice_eval] Model load error: {e}")
        return None, None


def recognize_offline(audio_i16, model, chunk_samples=4000,
                      use_unk=False, min_conf=None):
    """Feed int16 audio to Vosk offline. Returns (text_or_empty, latency_s).

    use_unk=True  : grammar includes [unk]; result is "" when Vosk emits [unk]
    min_conf      : reject single-word result whose confidence < min_conf; "" on reject
                    also rejects multi-word results (commands are single words)
    """
    import vosk
    grammar_words = _GRAMMAR_WORDS_WITH_UNK if use_unk else _GRAMMAR_WORDS
    grammar = json.dumps(grammar_words)
    rec = vosk.KaldiRecognizer(model, SAMPLE_RATE, grammar)
    if min_conf is not None:
        rec.SetWords(True)
    audio_bytes = audio_i16.tobytes()
    chunk_bytes = chunk_samples * 2
    t0 = time.perf_counter()
    for i in range(0, len(audio_bytes), chunk_bytes):
        rec.AcceptWaveform(audio_bytes[i:i + chunk_bytes])
    final = json.loads(rec.FinalResult())
    latency = time.perf_counter() - t0

    text = final.get("text", "").strip().lower()

    # [unk] rejection
    if use_unk and text == "[unk]":
        return "", latency

    # Confidence / multi-word filtering
    if min_conf is not None:
        words_data = final.get("result", [])
        if words_data:
            if len(words_data) > 1:
                return "", latency
            if words_data[0].get("conf", 1.0) < min_conf:
                return "", latency

    return text, latency


# ---------------------------------------------------------------------------
# Single-configuration evaluator
# ---------------------------------------------------------------------------

def _run_config(voices, model, rendered, seed, use_unk, min_conf, verbose, label):
    """Run one (use_unk, min_conf) configuration over all clips.

    Returns the same dict shape as the old run():
    {rows, false_rows, latencies_s, lat_summary, confusion}.
    Uses a fresh seeded RNG so each config sees identical noise sequences.
    """
    rng = np.random.default_rng(seed)
    silence_i16 = np.zeros(int(SILENCE_DURATION_S * SAMPLE_RATE), dtype=np.int16)
    rows = []
    false_rows = []
    latencies = []
    confusion = {}

    # Command clips
    total_runs = len(voices) * len(RATES) * len(SNR_LEVELS) * len(COMMAND_VOCAB)
    done = 0
    if verbose:
        print(f"\n[{label}] {total_runs} command passes …")

    for v in voices:
        vname = _short_name(v["name"])
        for rate_name, rate_wpm in RATES:
            for snr_db in SNR_LEVELS:
                snr_key = "clean" if snr_db is None else f"{snr_db}dB"
                correct = wrong = miss = n = 0
                for word in COMMAND_VOCAB:
                    clean_audio = rendered.get((v["id"], rate_wpm, word))
                    if clean_audio is None:
                        continue
                    noisy = add_noise(clean_audio, snr_db, "room", rng)
                    text, lat = recognize_offline(noisy, model,
                                                  use_unk=use_unk, min_conf=min_conf)
                    name, _ = parse_command(text)
                    n += 1
                    latencies.append(lat)
                    if name == word:
                        correct += 1
                    elif name is not None:
                        wrong += 1
                    else:
                        miss += 1
                    if snr_db == CONFUSION_SNR:
                        pred = name if name else "miss"
                        confusion[(word, pred)] = confusion.get((word, pred), 0) + 1
                    done += 1
                    if verbose and done % 100 == 0:
                        print(f"  {done}/{total_runs} …")
                rows.append({
                    "voice":      vname,
                    "rate":       rate_name,
                    "snr":        snr_key,
                    "n_clips":    n,
                    "accuracy":   round(correct / n, 4) if n else 0.0,
                    "wrong_rate": round(wrong   / n, 4) if n else 0.0,
                    "miss_rate":  round(miss    / n, 4) if n else 0.0,
                })

    # Non-command phrases
    if verbose:
        print(f"  non-command false-trigger test …")
    for snr_db in SNR_LEVELS:
        snr_key = "clean" if snr_db is None else f"{snr_db}dB"
        triggers = n = 0
        for v in voices:
            for rate_name, rate_wpm in RATES:
                for phrase in NON_COMMAND_PHRASES:
                    clean_audio = rendered.get((v["id"], rate_wpm, phrase))
                    if clean_audio is None:
                        continue
                    noisy = add_noise(clean_audio, snr_db, "room", rng)
                    text, lat = recognize_offline(noisy, model,
                                                  use_unk=use_unk, min_conf=min_conf)
                    name, _ = parse_command(text)
                    n += 1
                    latencies.append(lat)
                    if name is not None:
                        triggers += 1
        false_rows.append({
            "phrase_type":        "non_command",
            "snr":                snr_key,
            "n_clips":            n,
            "false_trigger_rate": round(triggers / n, 4) if n else 0.0,
        })

    # Silence/noise clips
    for snr_db in SNR_LEVELS:
        snr_key = "clean" if snr_db is None else f"{snr_db}dB"
        triggers = 0
        for noise_type in ("white", "room"):
            noisy = add_noise(silence_i16, snr_db, noise_type, rng)
            text, lat = recognize_offline(noisy, model,
                                           use_unk=use_unk, min_conf=min_conf)
            name, _ = parse_command(text)
            latencies.append(lat)
            if name is not None:
                triggers += 1
        false_rows.append({
            "phrase_type":        "silence",
            "snr":                snr_key,
            "n_clips":            2,
            "false_trigger_rate": round(triggers / 2, 4),
        })

    lat_arr = sorted(latencies)
    n_lat = len(lat_arr)
    lat_summary = {
        "mean_ms":   round(1000 * sum(lat_arr) / n_lat, 1) if n_lat else 0.0,
        "median_ms": round(1000 * lat_arr[n_lat // 2], 1)  if n_lat else 0.0,
        "p95_ms":    round(1000 * lat_arr[int(n_lat * 0.95)], 1) if n_lat else 0.0,
        "n":         n_lat,
    }
    return {
        "rows": rows, "false_rows": false_rows,
        "latencies_s": latencies, "lat_summary": lat_summary,
        "confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def run(seed=7, model_path=None, out_dir="hide_out/eval/voice", verbose=True):
    """Run voice evaluation: old config + [unk]+confidence sweep.

    Old results are preserved in out_dir/before/.
    New default results (conf=0.8) overwrite out_dir/*.csv/png.
    Sweep comparison goes to voice_conf_sweep.csv + voice_tradeoff.png.
    All speech is synthetic. No real recordings are created or saved.
    """
    voices = list_voices()
    if not voices:
        return {"error": "No pyttsx3 voices found", "voices": [], "rows": []}

    model, model_dir = _load_vosk_model(model_path)
    has_model = model is not None

    if verbose:
        print(f"\nVoices ({len(voices)}): " +
              ", ".join(_short_name(v["name"]) for v in voices))
        print(f"Rates: " + ", ".join(f"{n}={r}wpm" for n, r in RATES))
        print(f"SNR levels: clean, 20 dB, 10 dB, 5 dB")
        print(f"Command vocab: {len(COMMAND_VOCAB)} words")
        print(f"Non-command phrases: {len(NON_COMMAND_PHRASES)}")
        print(f"Seed: {seed}")
        print(f"Conf sweep: {CONF_SWEEP}")
        if has_model:
            print(f"Vosk model: {model_dir}")
        else:
            print("Vosk model: NOT FOUND — recognition tests will be skipped")
        print()

    # Render TTS clips once (shared across all configurations)
    tmpdir = tempfile.mkdtemp(prefix="hide_voice_eval_")
    rendered = {}
    total_clips = len(voices) * len(RATES) * (len(COMMAND_VOCAB) + len(NON_COMMAND_PHRASES))
    if verbose:
        print(f"Rendering {total_clips} TTS clips …")

    for v in voices:
        for rate_name, rate_wpm in RATES:
            all_texts = COMMAND_VOCAB + NON_COMMAND_PHRASES
            batch = render_batch(v["id"], rate_wpm, all_texts, tmpdir)
            for text, audio in batch.items():
                rendered[(v["id"], rate_wpm, text)] = audio
            ok = sum(1 for a in batch.values() if a is not None)
            if verbose:
                print(f"  {_short_name(v['name'])} {rate_name}: {ok}/{len(all_texts)} OK …")

    shutil.rmtree(tmpdir, ignore_errors=True)

    if verbose:
        total_ok = sum(1 for a in rendered.values() if a is not None)
        print(f"  Rendered: {total_ok}/{total_clips} OK")

    # Preserve old results before overwriting
    before_dir = os.path.join(out_dir, "before")
    if os.path.isfile(os.path.join(out_dir, "voice_summary.csv")):
        os.makedirs(before_dir, exist_ok=True)
        for fname in os.listdir(out_dir):
            src = os.path.join(out_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(before_dir, fname))
        if verbose:
            print(f"  Old results preserved in {before_dir}")

    if not has_model:
        return {
            "voices": [_short_name(v["name"]) for v in voices],
            "n_voices": len(voices), "n_commands": len(COMMAND_VOCAB),
            "n_noncommand": len(NON_COMMAND_PHRASES), "seed": seed,
            "has_model": False, "model_path": None,
            "rows": [], "false_rows": [], "latencies_s": [], "confusion": {},
            "lat_summary": {"mean_ms": 0, "median_ms": 0, "p95_ms": 0, "n": 0},
            "sweep": {},
        }

    # Run old config (no [unk], no confidence filter)
    old_res = _run_config(voices, model, rendered, seed,
                          use_unk=False, min_conf=None,
                          verbose=verbose, label="old: no [unk], no conf filter")

    # Run new configs: [unk] + each confidence threshold
    sweep_results = {}
    for conf in CONF_SWEEP:
        sweep_results[conf] = _run_config(
            voices, model, rendered, seed,
            use_unk=True, min_conf=conf,
            verbose=verbose, label=f"new: [unk]+conf>={conf}")

    # Default new config = conf=0.8
    default_conf = 0.8
    new_res = sweep_results.get(default_conf, sweep_results[CONF_SWEEP[-1]])

    voice_names = [_short_name(v["name"]) for v in voices]
    return {
        "voices":       voice_names,
        "n_voices":     len(voices),
        "n_commands":   len(COMMAND_VOCAB),
        "n_noncommand": len(NON_COMMAND_PHRASES),
        "seed":         seed,
        "has_model":    has_model,
        "model_path":   model_dir,
        # Main result = new default (conf=0.8) for backward compat with run_all_eval.py
        "rows":         new_res["rows"],
        "false_rows":   new_res["false_rows"],
        "latencies_s":  new_res["latencies_s"],
        "lat_summary":  new_res["lat_summary"],
        "confusion":    new_res["confusion"],
        # Extra
        "old":          old_res,
        "sweep":        sweep_results,
    }


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_csvs(result, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    # Summary
    if result["rows"]:
        p = os.path.join(out_dir, "voice_summary.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["voice","rate","snr","n_clips",
                                              "accuracy","wrong_rate","miss_rate"])
            w.writeheader(); w.writerows(result["rows"])
        paths["summary"] = p

    # False triggers
    if result["false_rows"]:
        p = os.path.join(out_dir, "voice_false_triggers.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["phrase_type","snr","n_clips","false_trigger_rate"])
            w.writeheader(); w.writerows(result["false_rows"])
        paths["false"] = p

    # Latency
    lats = result["latencies_s"]
    if lats:
        p = os.path.join(out_dir, "voice_latency.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["latency_s"])
            for l in lats: w.writerow([round(l, 5)])
        paths["latency"] = p

    # Confusion matrix
    conf = result["confusion"]
    if conf:
        all_true  = COMMAND_VOCAB
        all_pred  = COMMAND_VOCAB + ["miss"]
        p = os.path.join(out_dir, "voice_confusion_10db.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true \\ pred"] + all_pred)
            for t in all_true:
                w.writerow([t] + [conf.get((t, p2), 0) for p2 in all_pred])
        paths["confusion"] = p

    return paths


def try_save_charts(result, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    rows = result["rows"]
    if rows:
        # Accuracy vs SNR, one line per (voice, rate)
        snr_order = ["clean", "20dB", "10dB", "5dB"]
        fig, ax = plt.subplots(figsize=(8, 5))
        for voice in result["voices"]:
            for rate_name, _ in RATES:
                subset = [r for r in rows if r["voice"] == voice and r["rate"] == rate_name]
                if not subset:
                    continue
                snr_vals  = [snr_order.index(r["snr"]) for r in subset
                             if r["snr"] in snr_order]
                acc_vals  = [r["accuracy"] for r in subset
                             if r["snr"] in snr_order]
                if snr_vals:
                    ax.plot(snr_vals, acc_vals, "o-", label=f"{voice}/{rate_name}",
                            linewidth=1.5, markersize=5)
        ax.set_xticks(range(len(snr_order)))
        ax.set_xticklabels(snr_order)
        ax.set_xlabel("SNR level")
        ax.set_ylabel("Command accuracy")
        ax.set_title("Voice command accuracy vs SNR [simulated speech]")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "voice_accuracy.png")
        fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig)
        paths.append(p)

    # Latency histogram
    lats = result["latencies_s"]
    if lats:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist([l * 1000 for l in lats], bins=40, color="#6688aa", edgecolor="white")
        s = result["lat_summary"]
        ax.axvline(s["mean_ms"],   color="red",    linestyle="--", linewidth=1.5,
                   label=f"mean {s['mean_ms']} ms")
        ax.axvline(s["p95_ms"],    color="orange", linestyle=":",  linewidth=1.5,
                   label=f"p95  {s['p95_ms']} ms")
        ax.set_xlabel("Processing latency (ms)")
        ax.set_ylabel("Count")
        ax.set_title("Vosk offline processing latency [simulated speech]")
        ax.legend()
        p = os.path.join(out_dir, "voice_latency.png")
        fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig)
        paths.append(p)

    # Confusion matrix heat-map
    conf = result["confusion"]
    if conf:
        import numpy as np
        all_true = COMMAND_VOCAB
        all_pred = COMMAND_VOCAB + ["miss"]
        mat = np.array([[conf.get((t, p2), 0) for p2 in all_pred]
                        for t in all_true], dtype=float)
        # Normalise rows
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        mat_norm = mat / row_sums

        fig, ax = plt.subplots(figsize=(12, 7))
        im = ax.imshow(mat_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(all_pred)))
        ax.set_xticklabels(all_pred, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(all_true)))
        ax.set_yticklabels(all_true, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion matrix at {CONFUSION_SNR} dB SNR [simulated speech]")
        for i in range(len(all_true)):
            for j in range(len(all_pred)):
                v = int(mat[i, j])
                if v > 0:
                    ax.text(j, i, str(v), ha="center", va="center",
                            fontsize=6, color="black" if mat_norm[i, j] < 0.6 else "white")
        fig.colorbar(im, ax=ax, label="Fraction")
        fig.tight_layout()
        p = os.path.join(out_dir, "voice_confusion.png")
        fig.savefig(p, dpi=130); plt.close(fig)
        paths.append(p)

    return paths


def save_sweep_csv(result, out_dir):
    """Write voice_conf_sweep.csv comparing old vs each new conf threshold."""
    old = result.get("old")
    sweep = result.get("sweep", {})
    if old is None or not sweep:
        return None

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "voice_conf_sweep.csv")
    fieldnames = ["config", "use_unk", "min_conf", "snr",
                  "accuracy", "miss_rate", "wrong_rate", "false_trigger_noncommand"]

    def _agg(res, snr_key):
        cmd_rows = [r for r in res["rows"] if r["snr"] == snr_key]
        nc_rows  = [r for r in res["false_rows"]
                    if r["snr"] == snr_key and r["phrase_type"] == "non_command"]
        if not cmd_rows:
            return None
        acc  = sum(r["accuracy"]   for r in cmd_rows) / len(cmd_rows)
        miss = sum(r["miss_rate"]  for r in cmd_rows) / len(cmd_rows)
        wrg  = sum(r["wrong_rate"] for r in cmd_rows) / len(cmd_rows)
        ft   = (sum(r["false_trigger_rate"] for r in nc_rows) / len(nc_rows)
                if nc_rows else 0.0)
        return round(acc, 4), round(miss, 4), round(wrg, 4), round(ft, 4)

    snr_keys = ["clean", "20dB", "10dB", "5dB"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for snr_key in snr_keys:
            vals = _agg(old, snr_key)
            if vals:
                w.writerow({"config": "old", "use_unk": False, "min_conf": "none",
                             "snr": snr_key, "accuracy": vals[0], "miss_rate": vals[1],
                             "wrong_rate": vals[2], "false_trigger_noncommand": vals[3]})
        for conf, res in sweep.items():
            for snr_key in snr_keys:
                vals = _agg(res, snr_key)
                if vals:
                    w.writerow({"config": f"conf={conf}", "use_unk": True,
                                 "min_conf": conf, "snr": snr_key,
                                 "accuracy": vals[0], "miss_rate": vals[1],
                                 "wrong_rate": vals[2],
                                 "false_trigger_noncommand": vals[3]})
    return path


def try_save_tradeoff_chart(result, out_dir):
    """Chart: accuracy vs false-trigger-rate across conf thresholds, per SNR."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    old = result.get("old")
    sweep = result.get("sweep", {})
    if old is None or not sweep:
        return None

    snr_keys = ["clean", "20dB", "10dB", "5dB"]
    colors = ["#4477aa", "#66aa44", "#dd7733", "#cc3344"]
    configs = ["old"] + [f"conf={c}" for c in sorted(sweep.keys())]
    all_res = {"old": old, **{f"conf={c}": r for c, r in sweep.items()}}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric, ylabel in [
        (axes[0], "accuracy",             "Command accuracy (avg across voices/rates)"),
        (axes[1], "false_trigger_noncommand", "False-trigger rate on non-commands"),
    ]:
        for snr_key, color in zip(snr_keys, colors):
            vals = []
            for cfg in configs:
                res = all_res[cfg]
                rows = [r for r in res["rows"] if r["snr"] == snr_key]
                nc   = [r for r in res["false_rows"]
                        if r["snr"] == snr_key and r["phrase_type"] == "non_command"]
                if metric == "accuracy":
                    v = sum(r["accuracy"] for r in rows) / len(rows) if rows else 0.0
                else:
                    v = (sum(r["false_trigger_rate"] for r in nc) / len(nc)
                         if nc else 0.0)
                vals.append(v)
            ax.plot(range(len(configs)), vals, "o-", label=snr_key,
                    color=color, linewidth=1.8, markersize=6)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels(configs, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlabel("Configuration (VOICE_MIN_CONF)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Command accuracy vs conf threshold [simulated speech]")
    axes[1].set_title("False-trigger rate vs conf threshold [simulated speech]")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "voice_tradeoff.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def print_summary(result):
    rows = result["rows"]
    if not rows:
        if not result["has_model"]:
            print("  Vosk model not found — recognition skipped.")
        return

    print(f"\n{'voice':<10}  {'rate':<8}  {'SNR':<8}  "
          f"{'n':>5}  {'accuracy':>9}  {'wrong':>7}  {'miss':>7}")
    print("-" * 70)
    for r in rows:
        print(f"{r['voice']:<10}  {r['rate']:<8}  {r['snr']:<8}  "
              f"{r['n_clips']:>5}  {r['accuracy']:>9.4f}  "
              f"{r['wrong_rate']:>7.4f}  {r['miss_rate']:>7.4f}")

    if result["false_rows"]:
        print(f"\n{'type':<15}  {'SNR':<8}  {'n':>4}  {'false_trigger':>14}")
        print("-" * 50)
        for r in result["false_rows"]:
            print(f"{r['phrase_type']:<15}  {r['snr']:<8}  "
                  f"{r['n_clips']:>4}  {r['false_trigger_rate']:>14.4f}")

    s = result["lat_summary"]
    print(f"\nLatency (n={s['n']}):  "
          f"mean={s['mean_ms']} ms  median={s['median_ms']} ms  p95={s['p95_ms']} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",         default="hide_out/eval/voice")
    ap.add_argument("--seed",        type=int, default=7)
    ap.add_argument("--vosk-model",  default=None)
    a = ap.parse_args()

    t0 = time.time()
    result = run(seed=a.seed, model_path=a.vosk_model, out_dir=a.out)

    print(f"\n=== Voice Command Evaluation [simulated speech, seed={a.seed}] ===")
    print(f"Voices: {result['n_voices']}  "
          f"({', '.join(result['voices']) if result['voices'] else 'none'})")
    print(f"Command vocab: {result['n_commands']} words  |  "
          f"Non-command phrases: {result['n_noncommand']}")
    if result.get("model_path"):
        print(f"Vosk model: {result['model_path']}")
    else:
        print("Vosk model: NOT FOUND")

    # Print old + new default summary
    old = result.get("old")
    if old:
        print("\n--- Old (no [unk], no conf filter) ---")
        print_summary(old)
    print("\n--- New default (conf=0.8) ---")
    print_summary(result)

    # Print sweep summary
    sweep = result.get("sweep", {})
    if sweep:
        print("\n--- Conf sweep: mean accuracy / false-trigger @ 10dB SNR ---")
        print(f"  {'config':<18}  {'cmd_acc':>8}  {'false_trig':>10}")
        for lbl, res in [("old", old)] + [(f"conf={c}", r)
                                           for c, r in sorted(sweep.items())]:
            if res is None:
                continue
            cmd_rows = [r2 for r2 in res["rows"]    if r2["snr"] == "10dB"]
            nc_rows  = [r2 for r2 in res["false_rows"]
                        if r2["snr"] == "10dB" and r2["phrase_type"] == "non_command"]
            acc = (sum(r2["accuracy"] for r2 in cmd_rows) / len(cmd_rows)
                   if cmd_rows else float("nan"))
            ft  = (sum(r2["false_trigger_rate"] for r2 in nc_rows) / len(nc_rows)
                   if nc_rows else float("nan"))
            print(f"  {lbl:<18}  {acc:>8.4f}  {ft:>10.4f}")

    # Save main (new default) results
    os.makedirs(a.out, exist_ok=True)
    csv_paths = save_csvs(result, a.out)
    png_paths = try_save_charts(result, a.out)

    # Save sweep results
    sweep_csv = save_sweep_csv(result, a.out)
    tradeoff_png = try_save_tradeoff_chart(result, a.out)

    # Save old results to before/
    old = result.get("old")
    if old:
        before_dir = os.path.join(a.out, "before")
        save_csvs({**result, **old,
                   "rows": old["rows"], "false_rows": old["false_rows"],
                   "latencies_s": old["latencies_s"], "lat_summary": old["lat_summary"],
                   "confusion": old["confusion"]}, before_dir)

    all_csvs = list(csv_paths.values())
    if sweep_csv:
        all_csvs.append(sweep_csv)
    all_pngs = list(png_paths) if png_paths else []
    if tradeoff_png:
        all_pngs.append(tradeoff_png)

    if all_csvs:
        print("\nCSVs  → " + ", ".join(all_csvs))
    if all_pngs:
        print("Charts→ " + ", ".join(all_pngs))
    else:
        print("Charts skipped (matplotlib not available)")

    print(f"\nTotal time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
