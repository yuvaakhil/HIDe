"""Voice commands using vosk (primary) or SpeechRecognition (online fallback).

Enable in the app:
    python -m hide_app --voice
    python -m hide_app --voice --mic 2 --vosk-model models/vosk-model-small-en-us-0.15

Standalone diagnostic:
    python -m hide_app --voice-test
    python -m hide_app --voice-test --mic 2

Supported keywords
  tools   : brush  eraser  pencil  marker
  actions : undo  redo  clear  save  zoom
  colours : coral  rose  amber  mint  sky  teal  plum  ink
"""
import json
import os
import sys
import threading
import time

# ---------------------------------------------------------------------------
# Command table
# ---------------------------------------------------------------------------

COMMANDS = {
    "brush":  lambda app: setattr(app, "tool", "brush"),
    "eraser": lambda app: setattr(app, "tool", "eraser"),
    "pencil": lambda app: setattr(app, "tool", "pencil"),
    "marker": lambda app: setattr(app, "tool", "marker"),
    "undo":   lambda app: app.undo(0),
    "redo":   lambda app: app.canvas.redo(),
    "clear":  lambda app: app.canvas.clear(),
    "save":   lambda app: app.save(),
    "zoom":   lambda app: app.on_key(ord("y")),
}

# Build colour commands and grammar word list at import time.
# Relative import works when used as a package; absolute fallback for scripts.
try:
    from .config import PALETTE_NAMES
except ImportError:
    try:
        from hide_app.config import PALETTE_NAMES
    except ImportError:
        PALETTE_NAMES = ["coral", "rose", "amber", "mint", "sky", "teal", "plum", "ink"]

_COLOR_COMMANDS = {
    name: (lambda app, _i=i: setattr(app, "color", _i))
    for i, name in enumerate(PALETTE_NAMES)
}

_GRAMMAR_WORDS = list(COMMANDS.keys()) + list(PALETTE_NAMES)
# [unk] lets Vosk emit an unknown-word token instead of forcing a nearest-match.
_GRAMMAR_WORDS_WITH_UNK = _GRAMMAR_WORDS + ["[unk]"]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def parse_command(text):
    """Return (name, action) for the first recognised keyword, else (None, None)."""
    text = text.lower()
    for name, action in COMMANDS.items():
        if name in text:
            return name, action
    for name, action in _COLOR_COMMANDS.items():
        if name in text:
            return name, action
    return None, None


def accept_result(result_dict, min_conf=0.8):
    """Filter a Vosk FinalResult dict; return (name, action) or (None, None).

    Rejects:
    - empty text or Vosk's [unk] token (unknown speech)
    - multi-word utterances (commands are always single words)
    - single word with confidence < min_conf (when word data is available)
    """
    text = result_dict.get("text", "").strip().lower()
    if not text or text == "[unk]":
        return None, None
    words = result_dict.get("result", [])
    if words:
        if len(words) > 1:
            return None, None
        conf = words[0].get("conf", 1.0)
        if conf < min_conf:
            return None, None
    return parse_command(text)


def find_model(explicit_path=None):
    """Return path to a Vosk model directory, or None.

    Search order:
      1. explicit_path argument
      2. HIDE_VOSK_MODEL environment variable
      3. ./models/  (any subdirectory)
      4. vosk-model-* directly in CWD or package root
    """
    to_check = []
    if explicit_path:
        to_check.append(os.path.abspath(explicit_path))
    env = os.environ.get("HIDE_VOSK_MODEL", "")
    if env:
        to_check.append(env)

    roots = list(dict.fromkeys([
        os.getcwd(),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ]))
    for root in roots:
        models_dir = os.path.join(root, "models")
        if os.path.isdir(models_dir):
            for name in sorted(os.listdir(models_dir)):
                to_check.append(os.path.join(models_dir, name))
        try:
            for name in sorted(os.listdir(root)):
                if name.lower().startswith("vosk"):
                    to_check.append(os.path.join(root, name))
        except OSError:
            pass

    for p in to_check:
        if p and os.path.isdir(p):
            return p
    return None


def load_default_mic():
    """Return saved mic index from hide_out/voice.json, or None."""
    for path in [
        os.path.join(os.getcwd(), "hide_out", "voice.json"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "hide_out", "voice.json"),
    ]:
        try:
            with open(path) as f:
                data = json.load(f)
            idx = data.get("mic_index")
            if isinstance(idx, int):
                return idx
        except (OSError, ValueError, KeyError):
            pass
    return None


def list_input_devices():
    """Return [(index, name, is_default)] for input devices. Empty list on failure."""
    try:
        import sounddevice as sd
        devs = sd.query_devices()
        default_in = (sd.default.device[0]
                      if isinstance(sd.default.device, (list, tuple))
                      else sd.default.device)
        return [(i, d["name"], i == default_in)
                for i, d in enumerate(devs) if d["max_input_channels"] > 0]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# VoiceListener
# ---------------------------------------------------------------------------

class VoiceListener:
    """Listens on a microphone and fires app commands from recognised speech.

    Uses Vosk with a grammar-restricted recogniser ([unk] token + confidence
    filtering) for speed and accuracy.  Falls back to SpeechRecognition if
    Vosk or its model is unavailable.

    Push-to-talk (ptt=True): starts muted; call toggle_ptt() to open/close.
    App can call toggle_ptt() from its B-key handler.
    """

    def __init__(self, app, mic_index=None, model_path=None, ptt=False):
        self.app = app
        self.mic_index = mic_index if mic_index is not None else load_default_mic()
        self.model_path = model_path
        self.ptt = ptt
        self.listening = not ptt   # always on when not PTT; starts muted in PTT mode
        self._thread = None
        self._running = False
        self._new_rec = False      # signal to rebuild recognizer after unmute

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def toggle_ptt(self):
        """Toggle push-to-talk listening state. No-op when ptt=False."""
        self.listening = not self.listening
        if self.listening:
            self._new_rec = True   # fresh recognizer to discard buffered audio
            self._status("voice: listening")
        else:
            self._status("voice: muted")

    # ---- internal helpers --------------------------------------------------

    def _status(self, msg):
        self.app._voice_status = msg

    def _fire(self, result_dict):
        try:
            from .config import VOICE_MIN_CONF
        except ImportError:
            VOICE_MIN_CONF = 0.8
        name, action = accept_result(result_dict, min_conf=VOICE_MIN_CONF)
        if action:
            self.app._last_voice = name
            self.app._last_voice_t = time.time()
            self.app.say(f"voice: {name}")
            action(self.app)

    # ---- main thread -------------------------------------------------------

    def _run(self):
        # --- try Vosk primary engine ---
        try:
            import vosk
            import sounddevice as sd
        except ImportError as e:
            tag = "no vosk" if "vosk" in str(e).lower() else "no sd"
            self._status(f"voice: {tag}")
            print(f"[voice] Import error: {e}")
            print("[voice] Install with: pip install vosk sounddevice")
            self._try_sr_fallback()
            return

        model_dir = find_model(self.model_path)
        if model_dir is None:
            self._status("voice: no model")
            print("[voice] No Vosk model found.")
            print("[voice] Run  python -m hide_app --voice-test  for setup instructions.")
            self._try_sr_fallback()
            return

        try:
            model = vosk.Model(model_dir)
        except Exception as e:
            self._status("voice: bad model")
            print(f"[voice] Model load error: {e}")
            self._try_sr_fallback()
            return

        def _make_rec():
            grammar = json.dumps(_GRAMMAR_WORDS_WITH_UNK)
            r = vosk.KaldiRecognizer(model, 16000, grammar)
            r.SetWords(True)
            return r

        rec = _make_rec()
        init_status = "voice: muted" if self.ptt else "voice: listening"

        try:
            with sd.RawInputStream(device=self.mic_index, samplerate=16000,
                                   blocksize=8000, dtype="int16", channels=1) as stream:
                self._status(init_status)
                print(f"[voice] Vosk listening (model: {os.path.basename(model_dir)}, "
                      f"ptt={'on' if self.ptt else 'off'})")
                while self._running:
                    data, _ = stream.read(4000)
                    if self._new_rec:
                        rec = _make_rec()
                        self._new_rec = False
                    if not self.listening:
                        continue
                    if rec.AcceptWaveform(bytes(data)):
                        result = json.loads(rec.Result())
                        text = result.get("text", "").strip()
                        if text:
                            print(f"[voice] heard: {text!r}")
                            self._fire(result)
        except Exception as e:
            self._status("voice: no mic")
            print(f"[voice] Microphone error: {e}")
            print(f"[voice] Use --mic INDEX to choose a device (--voice-test lists them)")

    def _try_sr_fallback(self):
        """Attempt SpeechRecognition (Google online) if Vosk is unavailable."""
        try:
            import speech_recognition as sr
        except ImportError:
            print("[voice] No fallback engine (pip install SpeechRecognition to enable).")
            return

        print("[voice] Falling back to SpeechRecognition (online Google API).")
        self._status("voice: SR")
        r = sr.Recognizer()
        mic_kwargs = {} if self.mic_index is None else {"device_index": self.mic_index}
        try:
            mic = sr.Microphone(**mic_kwargs)
        except Exception as e:
            self._status("voice: no mic")
            print(f"[voice] Microphone error: {e}")
            return

        self._status("voice: SR listening")
        with mic as source:
            try:
                r.adjust_for_ambient_noise(source, duration=1)
            except Exception:
                pass

        while self._running:
            try:
                with mic as source:
                    audio = r.listen(source, timeout=5, phrase_time_limit=4)
                text = r.recognize_google(audio)
                print(f"[voice] SR heard: {text!r}")
                self._fire(text)
            except sr.WaitTimeoutError:
                pass
            except sr.UnknownValueError:
                pass
            except sr.RequestError as e:
                self._status("voice: SR offline")
                print(f"[voice] SpeechRecognition error: {e}")
            except Exception as e:
                print(f"[voice] SR unexpected error: {e}")


# ---------------------------------------------------------------------------
# --voice-test standalone diagnostic
# ---------------------------------------------------------------------------

def voice_test(mic_index=None, model_path=None):
    """Check prerequisites, list devices, open mic for 10 s. Return 0=PASS 1=FAIL.

    If mic_index is None, tries the saved default from hide_out/voice.json.
    """
    if mic_index is None:
        mic_index = load_default_mic()
    SEP = "=" * 52

    print(SEP)
    print("HIDe voice command diagnostic")
    print(SEP)

    failures = []
    vosk_ok = sd_ok = sr_ok = False

    # 1. Package check
    print("\n[1] Packages")
    try:
        import vosk
        print("    [OK] vosk")
        vosk_ok = True
    except ImportError as e:
        print(f"    [FAIL] vosk: {e}")
        print("           → pip install vosk")
        failures.append("vosk not installed  (pip install vosk)")

    try:
        import sounddevice as sd
        print("    [OK] sounddevice")
        sd_ok = True
    except ImportError as e:
        print(f"    [FAIL] sounddevice: {e}")
        print("           → pip install sounddevice")
        failures.append("sounddevice not installed  (pip install sounddevice)")

    try:
        import speech_recognition as _sr
        print("    [OK] SpeechRecognition  (online fallback)")
        sr_ok = True
    except ImportError:
        print("    [ - ] SpeechRecognition not installed  (optional online fallback)")

    # 2. Input devices
    print("\n[2] Input devices")
    if sd_ok:
        devs = list_input_devices()
        if devs:
            for idx, name, is_def in devs:
                tag = " ← default" if is_def else ""
                print(f"    [{idx}] {name}{tag}")
        else:
            print("    (none found — check OS audio settings)")
            failures.append("no audio input devices found")
    else:
        print("    (sounddevice unavailable)")

    # 3. Model
    print("\n[3] Vosk model")
    model_dir = find_model(model_path)
    if model_dir:
        print(f"    [OK] {model_dir}")
    else:
        print("    [FAIL] No model found")
        print("           → Download from https://alphacephei.com/vosk/models")
        print("           → Recommended: vosk-model-small-en-us-0.15  (~40 MB)")
        print("           → Unzip into  <project>/models/  so the path is:")
        print("               models\\vosk-model-small-en-us-0.15\\")
        print("           → Or set:  set HIDE_VOSK_MODEL=C:\\path\\to\\model")
        print("           → Or pass: --vosk-model PATH")
        failures.append(
            "model folder not found: "
            "put vosk-model-small-en-us-0.15 in ./models/"
        )

    if failures:
        print(f"\n{SEP}")
        print("FAIL")
        for f in failures:
            print(f"  •  {f}")
        print(SEP)
        return 1

    # 4. Load model + grammar
    print("\n[4] Model load + grammar")
    import vosk, sounddevice as sd
    try:
        model = vosk.Model(model_dir)
        grammar = json.dumps(_GRAMMAR_WORDS)
        rec = vosk.KaldiRecognizer(model, 16000, grammar)
        print(f"    [OK] loaded  ({len(_GRAMMAR_WORDS)} grammar words: {', '.join(_GRAMMAR_WORDS[:5])}…)")
    except Exception as e:
        print(f"    [FAIL] {e}")
        print(f"\n{SEP}\nFAIL\n  •  model load error: {e}\n{SEP}")
        return 1

    # 5. Microphone test — 10 seconds
    mic_idx = mic_index
    if mic_idx is None:
        default = sd.default.device
        mic_idx = default[0] if isinstance(default, (list, tuple)) else default
    print(f"\n[5] Microphone test  (device {mic_idx})  —  10 seconds")
    print("    Say any command word: brush, eraser, undo, coral, …")
    print("    Level bar  █ = loud   ░ = quiet\n")

    try:
        import numpy as np
        have_np = True
    except ImportError:
        have_np = False

    mic_ok = True
    try:
        with sd.RawInputStream(device=mic_idx, samplerate=16000, blocksize=4000,
                               dtype="int16", channels=1) as stream:
            t0 = time.time()
            while time.time() - t0 < 10:
                data, _ = stream.read(4000)
                if have_np:
                    import numpy as np
                    samples = np.frombuffer(bytes(data), dtype=np.int16)
                    rms = float(np.sqrt(np.mean(samples.astype(float) ** 2)))
                    level = min(40, int(rms / 32768 * 200))
                    bar = "█" * level + "░" * (40 - level)
                else:
                    bar = "░" * 40
                elapsed = time.time() - t0
                print(f"\r    [{bar}] {elapsed:4.1f}s  ", end="", flush=True)
                if rec.AcceptWaveform(bytes(data)):
                    result = json.loads(rec.Result())
                    text = result.get("text", "").strip()
                    if text:
                        name, _ = parse_command(text)
                        cmd = f" → command: \"{name}\"" if name else " → (no match)"
                        print(f"\n    Heard: \"{text}\"{cmd}")
            print()
    except Exception as e:
        print(f"\n    [FAIL] {e}")
        failures.append(f"microphone error: {e}")
        mic_ok = False

    print(SEP)
    if failures:
        print("FAIL")
        for f in failures:
            print(f"  •  {f}")
    else:
        print("PASS")
        print("  Voice commands are ready.")
        print("  Run:  python -m hide_app --voice")
        if mic_index is not None:
            print(f"  with: --mic {mic_index}")
    print(SEP)
    return 0 if not failures else 1
