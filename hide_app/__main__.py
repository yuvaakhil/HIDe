import argparse
import sys

from .app import App
from .config import CONDITIONS


def main():
    ap = argparse.ArgumentParser(prog="hide_app",
                                 description="HIDe: hand-aware adaptive interface")
    ap.add_argument("--sim", action="store_true",
                    help="no webcam; keyboard simulates hands (see README)")
    ap.add_argument("--cam", type=int, default=0, help="webcam index")
    ap.add_argument("--condition", choices=CONDITIONS, default="smart")
    ap.add_argument("--participant", default="P0")
    ap.add_argument("--out", default="hide_out",
                    help="folder for logs, summaries and saved images")
    ap.add_argument("--left", action="store_true",
                    help="left-handed mode: tools on right, palette left of hand")
    ap.add_argument("--voice", action="store_true",
                    help="enable voice in push-to-talk mode (B key toggles listening)")
    ap.add_argument("--voice-open", action="store_true",
                    help="enable voice in always-listening mode (no PTT)")
    ap.add_argument("--voice-test", action="store_true",
                    help="check voice prerequisites, list mics, record 10 s, then exit")
    ap.add_argument("--mic", type=int, default=None, metavar="INDEX",
                    help="microphone device index (see --voice-test for a list)")
    ap.add_argument("--vosk-model", default=None, metavar="PATH",
                    help="path to Vosk model directory (default: auto-detect in ./models/)")
    ap.add_argument("--trace", action="store_true",
                    help="write cursor-trace CSV for offline --replay analysis")
    a = ap.parse_args()

    if a.voice_test:
        from .voice import voice_test
        sys.exit(voice_test(mic_index=a.mic, model_path=a.vosk_model))

    app = App(a.condition, a.participant, a.sim, a.cam, a.out,
              left_handed=a.left, trace_cursors=a.trace)
    if a.voice or a.voice_open:
        from .voice import VoiceListener
        ptt = a.voice and not a.voice_open   # --voice → PTT; --voice-open → always-on
        vl = VoiceListener(app, mic_index=a.mic, model_path=a.vosk_model, ptt=ptt)
        app.voice_listener = vl              # B key uses this
        vl.start()
    app.run()


if __name__ == "__main__":
    main()
