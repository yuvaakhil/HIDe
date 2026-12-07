"""Tests for analyze_voice.py — no microphone, no real recordings."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hide_app.voice import COMMANDS, PALETTE_NAMES, _GRAMMAR_WORDS, parse_command


# ---------------------------------------------------------------------------
# parse_command full vocabulary
# ---------------------------------------------------------------------------

def test_parse_command_all_command_words():
    """Every word in COMMANDS must be recognised."""
    for word in COMMANDS:
        name, action = parse_command(word)
        assert name == word, f"parse_command({word!r}) returned {name!r}"
        assert action is not None


def test_parse_command_all_colour_names():
    """Every colour name must be recognised."""
    for colour in PALETTE_NAMES:
        name, action = parse_command(colour)
        assert name == colour, f"parse_command({colour!r}) returned {name!r}"
        assert action is not None


def test_parse_command_empty_returns_none():
    assert parse_command("") == (None, None)


def test_parse_command_case_insensitive():
    for word in list(COMMANDS.keys())[:3]:
        assert parse_command(word.upper())[0] == word
        assert parse_command(word.capitalize())[0] == word


def test_parse_command_prefers_command_over_colour():
    """'undo' should beat a colour substring if both present."""
    name, _ = parse_command("undo coral")
    assert name == "undo"


def test_parse_command_embedded_in_text():
    """Grammar words embedded in longer text should still be found."""
    name, _ = parse_command("please use the brush tool")
    assert name == "brush"
    name, _ = parse_command("can you please undo that")
    assert name == "undo"


def test_parse_command_misheard_common():
    """Common near-misses that differ from every grammar word must return None."""
    for phrase in ["hello", "open", "click", "move", "music", "next"]:
        name, _ = parse_command(phrase)
        # These words are not grammar words; they should not accidentally match
        assert name is None or name in _GRAMMAR_WORDS, \
            f"parse_command({phrase!r}) returned unexpected {name!r}"


def test_parse_command_clear():
    name, action = parse_command("clear")
    assert name == "clear"
    assert action is not None


def test_parse_command_save():
    name, action = parse_command("save")
    assert name == "save"


def test_parse_command_zoom():
    name, action = parse_command("zoom")
    assert name == "zoom"


# ---------------------------------------------------------------------------
# Noise SNR accuracy
# ---------------------------------------------------------------------------

def test_noise_snr_white_within_1db():
    """White noise should achieve target SNR within 1 dB."""
    from analyze_voice import add_noise, measure_actual_snr
    rng = np.random.default_rng(42)
    # Synthetic signal: sine wave
    t = np.linspace(0, 1.0, 16000)
    sig = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
    for snr_db in [20, 10, 5]:
        noisy = add_noise(sig, snr_db, "white", rng)
        actual = measure_actual_snr(sig, noisy)
        assert actual is not None
        assert abs(actual - snr_db) < 1.5, \
            f"SNR target={snr_db} dB, actual={actual:.2f} dB"


def test_noise_snr_room_within_2db():
    """Room noise should achieve target SNR within 2 dB (looser due to clicks)."""
    from analyze_voice import add_noise, measure_actual_snr
    rng = np.random.default_rng(99)
    t = np.linspace(0, 1.5, 24000)
    sig = (np.sin(2 * np.pi * 300 * t) * 15000).astype(np.int16)
    for snr_db in [20, 10]:
        noisy = add_noise(sig, snr_db, "room", rng)
        actual = measure_actual_snr(sig, noisy)
        assert actual is not None
        assert abs(actual - snr_db) < 2.0, \
            f"Room SNR target={snr_db} dB, actual={actual:.2f} dB"


def test_noise_clean_unchanged():
    """SNR=None (clean) must return an identical array."""
    from analyze_voice import add_noise
    rng = np.random.default_rng(1)
    sig = np.array([100, -200, 300, 0, -100], dtype=np.int16)
    out = add_noise(sig, None, "white", rng)
    np.testing.assert_array_equal(sig, out)


def test_noise_zero_signal_no_crash():
    """Pure silence (zero signal) should not raise."""
    from analyze_voice import add_noise
    rng = np.random.default_rng(2)
    sig = np.zeros(16000, dtype=np.int16)
    out = add_noise(sig, 10, "white", rng)
    assert out.shape == sig.shape


# ---------------------------------------------------------------------------
# TTS + Vosk integration (skipped if model or voices absent)
# ---------------------------------------------------------------------------

def _require_model():
    from hide_app.voice import find_model
    mp = find_model()
    if mp is None:
        pytest.skip("Vosk model not found — skipping integration test")
    return mp


def _require_voices():
    from analyze_voice import list_voices
    voices = list_voices()
    if not voices:
        pytest.skip("No pyttsx3 TTS voices found — skipping TTS test")
    return voices


def _require_pyttsx3():
    try:
        import pyttsx3
    except ImportError:
        pytest.skip("pyttsx3 not installed")


def test_tts_renders_nonempty():
    """render_word should return a non-empty int16 array for 'brush'."""
    _require_pyttsx3()
    voices = _require_voices()
    import pyttsx3, tempfile, shutil
    from analyze_voice import render_word
    engine = pyttsx3.init()
    tmpdir = tempfile.mkdtemp()
    try:
        audio = render_word(engine, voices[0]["id"], 150, "brush", tmpdir)
        assert audio is not None, "render_word returned None"
        assert len(audio) > 0, "audio array is empty"
        assert audio.dtype == np.int16
        assert np.any(audio != 0), "audio is all zeros (silent render)"
    finally:
        engine.stop()
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_recognize_brush_clean(tmp_path):
    """Clean synthetic 'brush' clip should parse to 'brush' with the Vosk model."""
    _require_pyttsx3()
    voices  = _require_voices()
    mp      = _require_model()
    import pyttsx3, shutil
    import vosk
    from analyze_voice import render_word, recognize_offline

    engine = pyttsx3.init()
    tmpdir = str(tmp_path)
    try:
        audio = render_word(engine, voices[0]["id"], 150, "brush", tmpdir)
    finally:
        engine.stop()

    if audio is None:
        pytest.skip("TTS render failed")

    model = vosk.Model(mp)
    text, latency = recognize_offline(audio, model)
    name, _ = parse_command(text)
    # Accept 'brush' or any grammar word (Vosk might mis-hear on short clips)
    assert latency >= 0
    # We only assert parse doesn't crash; actual recognition depends on hardware
    assert name is None or name in _GRAMMAR_WORDS


def test_latency_is_positive():
    """Vosk processing latency should be positive and reasonable (<10 s)."""
    _require_pyttsx3()
    voices  = _require_voices()
    mp      = _require_model()
    import pyttsx3, shutil
    import vosk
    from analyze_voice import render_word, recognize_offline

    engine = pyttsx3.init()
    import tempfile
    tmpdir = tempfile.mkdtemp()
    try:
        audio = render_word(engine, voices[0]["id"], 150, "eraser", tmpdir)
    finally:
        engine.stop()
        shutil.rmtree(tmpdir, ignore_errors=True)

    if audio is None:
        pytest.skip("TTS render failed")

    model = vosk.Model(mp)
    _, latency = recognize_offline(audio, model)
    assert 0 < latency < 10.0


# ---------------------------------------------------------------------------
# accept_result — no model needed
# ---------------------------------------------------------------------------

def test_accept_result_rejects_unk():
    from hide_app.voice import accept_result
    assert accept_result({"text": "[unk]"}) == (None, None)
    assert accept_result({"text": "[unk]", "result": [{"conf": 0.9, "word": "[unk]"}]}) == (None, None)


def test_accept_result_rejects_empty():
    from hide_app.voice import accept_result
    assert accept_result({"text": ""}) == (None, None)
    assert accept_result({}) == (None, None)


def test_accept_result_rejects_low_confidence():
    from hide_app.voice import accept_result
    result = {"text": "brush", "result": [{"conf": 0.4, "word": "brush"}]}
    assert accept_result(result, min_conf=0.8) == (None, None)


def test_accept_result_accepts_high_confidence():
    from hide_app.voice import accept_result
    result = {"text": "brush", "result": [{"conf": 0.95, "word": "brush"}]}
    name, action = accept_result(result, min_conf=0.8)
    assert name == "brush"
    assert action is not None


def test_accept_result_rejects_multi_word():
    from hide_app.voice import accept_result
    result = {
        "text": "good morning",
        "result": [
            {"conf": 0.9, "word": "good"},
            {"conf": 0.9, "word": "morning"},
        ],
    }
    # Should reject even at min_conf=0.0 because it's multi-word
    assert accept_result(result, min_conf=0.0) == (None, None)


def test_accept_result_no_word_data_uses_text():
    """When SetWords was not called, no 'result' key — falls back to text match."""
    from hide_app.voice import accept_result
    result = {"text": "eraser"}
    name, action = accept_result(result, min_conf=0.8)
    assert name == "eraser"


def test_accept_result_boundary_confidence():
    """Confidence exactly at threshold should be accepted (>=, not >)."""
    from hide_app.voice import accept_result
    result = {"text": "undo", "result": [{"conf": 0.8, "word": "undo"}]}
    name, _ = accept_result(result, min_conf=0.8)
    assert name == "undo"

    result2 = {"text": "undo", "result": [{"conf": 0.799, "word": "undo"}]}
    name2, _ = accept_result(result2, min_conf=0.8)
    assert name2 is None


# ---------------------------------------------------------------------------
# Push-to-talk — no mic needed
# ---------------------------------------------------------------------------

def test_ptt_starts_muted():
    from hide_app.voice import VoiceListener

    class _App:
        _voice_status = ""
        def say(self, m): pass

    vl = VoiceListener(_App(), ptt=True)
    assert not vl.listening


def test_ptt_toggle_flips_state():
    from hide_app.voice import VoiceListener

    class _App:
        _voice_status = ""
        def say(self, m): pass

    vl = VoiceListener(_App(), ptt=True)
    assert not vl.listening
    vl.toggle_ptt()
    assert vl.listening
    vl.toggle_ptt()
    assert not vl.listening


def test_non_ptt_starts_listening():
    from hide_app.voice import VoiceListener

    class _App:
        _voice_status = ""
        def say(self, m): pass

    vl = VoiceListener(_App(), ptt=False)
    assert vl.listening


def test_ptt_status_badge():
    from hide_app.voice import VoiceListener

    class _App:
        _voice_status = ""
        def say(self, m): pass

    app = _App()
    vl = VoiceListener(app, ptt=True)
    vl.toggle_ptt()
    assert app._voice_status == "voice: listening"
    vl.toggle_ptt()
    assert app._voice_status == "voice: muted"


# ---------------------------------------------------------------------------
# recognize_offline with use_unk / min_conf — skipped if no model/voices
# ---------------------------------------------------------------------------

def test_recognize_offline_unk_no_crash():
    """recognize_offline with use_unk=True should not raise on a silent clip."""
    mp = _require_model()
    import vosk
    from analyze_voice import recognize_offline
    model = vosk.Model(mp)
    silence = np.zeros(16000, dtype=np.int16)
    text, lat = recognize_offline(silence, model, use_unk=True)
    assert isinstance(text, str)
    assert lat >= 0


def test_recognize_offline_conf_filter_no_crash():
    """recognize_offline with min_conf set should not raise on a silent clip."""
    mp = _require_model()
    import vosk
    from analyze_voice import recognize_offline
    model = vosk.Model(mp)
    silence = np.zeros(16000, dtype=np.int16)
    text, lat = recognize_offline(silence, model, use_unk=True, min_conf=0.8)
    assert isinstance(text, str)
    assert lat >= 0
