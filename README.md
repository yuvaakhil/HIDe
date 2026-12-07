# HIDe: Hand-Interaction Dependent Interface Adaptation

A drawing application whose interface adapts to the number and roles of the user's hands, tracked live by webcam using MediaPipe Hands. Research prototype for CSE 518 (HCI), Stony Brook University.

---

## What it does

The interface has three layouts, chosen by how many hands the camera sees:

| Hands visible | Layout |
|---|---|
| 0 | Minimal — canvas only |
| 1 | Near-hand palette — a compact colour/tool strip appears beside the free hand; it pins in place once the hand is still so it can be clicked |
| 2 | Full workspace — complete toolbar and colour palette; stays open until no hands are seen |

Buttons can be selected by mouse, by pinch (thumb + index), or by dwell (hold the cursor over a button for 0.8 s; a progress ring fills while you wait).

| 0 hands — minimal | 1 hand — near palette | 2 hands — full workspace |
|---|---|---|
| ![0 hands](docs/screens/0hands.png) | ![1 hand](docs/screens/1hand.png) | ![2 hands](docs/screens/2hands.png) |

**Two research ideas (active in the `smart` condition):**

1. **Hand-role estimation** (`roles.py`): the hand whose motion correlates with the mouse cursor is classified as the *mouse hand*; the other is the *free hand*. The near-hand palette docks beside the free hand; the full workspace mirrors so tools are on the free hand's side. Gestures use the free hand only.
2. **Reach prediction** (`predictor.py`): cursor velocity predicts which button the user is heading for; that button is enlarged by 10 px per side (larger effective width in Fitts' law). The palette opens where the hand is heading, and a fast reach toward the camera skips the 220 ms enter delay.

**Gesture shortcuts** (free hand only):
- Fist → cycle to next colour
- Peace sign → toggle brush / eraser
- Swipe left / right → undo / redo

**Optional offline voice commands** (`voice.py`): single-word commands recognised by Vosk with a grammar-restricted recogniser (`[unk]` token rejects non-command speech; confidence threshold 0.8). Push-to-talk by default (B key toggles listening). See the Voice section below.

---

## Requirements and install

**Python 3.9–3.11** (tested on 3.9.13 on Windows 11).

```
pip install -r requirements.txt
```

Packages installed:

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture and image display |
| `mediapipe` | Hand landmark detection |
| `numpy` | Numeric arrays |
| `vosk` | Offline speech recognition (optional, for `--voice`) |
| `sounddevice` | Microphone capture (optional, for `--voice`) |
| `scipy`, `pandas` | Statistical analysis scripts |
| `matplotlib` | Chart output for evaluation scripts |
| `pytest` | Test suite |

### Vosk model (required for voice only)

The speech recogniser needs a model file that is **not included in the repository** (it is 40 MB and binary). Download and place it as follows:

```powershell
# PowerShell, from the project root
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip" `
  -OutFile "models\model.zip" -UseBasicParsing
Expand-Archive -Path "models\model.zip" -DestinationPath "models" -Force
Remove-Item "models\model.zip"
```

Expected layout after download:

```
hide-project/
  models/
    vosk-model-small-en-us-0.15/
      am/
      conf/
      graph/
      ivector/
```

Alternatively, set the `HIDE_VOSK_MODEL` environment variable to the model directory path, or pass `--vosk-model PATH` on the command line.

---

## How to run

```bash
# No camera — keyboard simulates hands
python -m hide_app --sim

# Real webcam
python -m hide_app

# Choose a condition at startup
python -m hide_app --condition smart

# Left-handed mode
python -m hide_app --left

# Voice commands — push-to-talk (B key toggles, starts muted)
python -m hide_app --voice

# Voice commands — always listening
python -m hide_app --voice-open

# Record cursor traces for offline replay
python -m hide_app --trace
```

### Key bindings

| Key | Action |
|-----|--------|
| `1` | Condition: adaptive (hand count only) |
| `2` | Condition: smart (hand count + roles + reach prediction) |
| `3` | Condition: static (always show full layout) |
| `4` | Condition: manual (press T to open toolbar) |
| `T` | Toggle toolbar (manual condition only) |
| `R` | Start a timed study run (6 tasks) |
| `G` | Toggle gesture-draws (default: pinch only clicks buttons, not canvas) |
| `B` | Toggle voice listening on/off (push-to-talk, when `--voice` is active) |
| `D` | Toggle debug overlay |
| `Z` | Undo |
| `C` | Clear canvas (requires a second press within 2 s to confirm) |
| `S` | Save PNG screenshot |
| `X` | Swap tool/colour panel sides (full layout) |
| `F` | Freeze layout (ignore hand-count changes) |
| `L` | Toggle gesture legend overlay |
| `K` | Start pinch calibration (5 s open, 2 s pinch) |
| `H` | Toggle left-handed mode |
| `V` | Recording view (clean demo, no debug HUD) |
| `Y` | Toggle two-hand zoom (pinch both hands and spread) |
| `Q` / Esc | Quit |

**Simulator keys** (only with `--sim`): `=`/`-` add/remove a hand, `M` show only the mouse hand, `P` toggle pinch, `W/A/S/D` move the free hand. The mouse is always the mouse hand.

### Voice commands

| Keyword | Action |
|---------|--------|
| `brush` / `pencil` / `marker` / `eraser` | Select tool |
| `undo` / `redo` | Undo or redo |
| `clear` | Clear canvas (requires second press) |
| `save` | Save PNG |
| `zoom` | Toggle two-hand zoom |
| `coral` / `rose` / `amber` / `mint` / `sky` / `teal` / `plum` / `ink` | Select colour |

The recogniser is grammar-restricted to these words plus `[unk]` (which absorbs non-command speech). Only single-word results with Vosk confidence >= 0.8 are accepted.

**Finding your microphone index:**

```bash
python -m hide_app --voice-test          # lists all input devices
python -m hide_app --voice-test --mic 1  # test mic index 1
```

The working index is saved to `hide_out/voice.json` and used automatically on the next run.

**Troubleshooting:**

| Symptom | Fix |
|---------|-----|
| `Blocking API not supported [PaErrorCode -9999]` | That mic uses WDM-KS; try another index |
| Level bar stays flat | Windows mic permission not granted for Python |
| `voice: no model` badge | Put the model folder in `models/` or set `HIDE_VOSK_MODEL` |

---

## Code structure

```
hide-project/
├── hide_app/               # Application package
│   ├── __init__.py         # Package marker
│   ├── __main__.py         # Entry point: argument parsing, starts App
│   ├── app.py              # Main loop: webcam/sim -> gesture -> layout -> render
│   ├── canvas.py           # Drawing canvas: strokes, undo stack, zoom transform
│   ├── config.py           # All tunable constants (layout dims, timing, thresholds)
│   ├── gestures.py         # Pose classification (fist/peace), pinch state, swipe, One Euro filter
│   ├── hands.py            # WebcamHands (MediaPipe) and SimHands (keyboard simulator)
│   ├── layout.py           # Layout geometry: build_layout(), near_target(), Button dataclass
│   ├── logger.py           # EventLog and CursorTraceLog CSV writers
│   ├── predictor.py        # TargetPredictor (reach prediction), ReachDetector, Kinematics
│   ├── roles.py            # RoleEstimator: identifies which hand drives the mouse
│   ├── stability.py        # StableCount: hand-count hysteresis (prevents flicker)
│   ├── study.py            # StudyRun: 6 timed tasks, timing logic, summary CSV
│   ├── theme.py            # Design tokens, colour palette, drawing helpers (OpenCV)
│   ├── ui.py               # Rendering: draws buttons, cursor ring, dwell, status badge
│   └── voice.py            # VoiceListener: Vosk + grammar, PTT mode, mic detection
│
├── tests/                  # Test suite (150 tests)
│   ├── test_core.py        # Unit tests for gestures, layout, predictor, roles, stability, study
│   ├── test_app_sim.py     # Integration tests running the app under --sim
│   ├── test_eval.py        # Tests for evaluation scripts (KLM, noise, latency, sensitivity)
│   ├── test_voice_eval.py  # Tests for voice evaluation script
│   ├── test_predictor_roles_v2.py  # Tests for v2 predictor/roles parameters (n_stable, margin, hysteresis)
│   └── test_klm_modalities.py      # Tests for multi-modality KLM analysis
│
├── hide_out/               # App output (session logs, screenshots) — not committed
│   └── eval/               # Evaluation results (CSV and PNG) — committed
│
├── docs/screens/           # Layout screenshots for documentation
│   ├── min.png             # Zero-hand minimal layout
│   ├── near.png            # One-hand near-palette layout
│   ├── full.png            # Two-hand full workspace layout
│   └── dark.png            # Dark theme screenshot
│
├── models/                 # Vosk model directory — NOT committed (download separately)
│
├── analyze.py              # Statistical analysis of study-summary.csv (RM-ANOVA, t-tests)
├── analyze_klm.py          # KLM predictions: 6 tasks x 4 conditions (static/manual/adaptive/smart)
├── analyze_klm_modalities.py  # KLM extended: voice_ptt, voice_open, gesture, dwell conditions
├── analyze_models.py       # Fitts ID and Hick value grid over hand positions
├── analyze_noise.py        # StableCount parameter sweep (ENTER_MS x EXIT_MS)
├── analyze_prediction.py   # Hit rate and coverage from event logs; --replay for cursor traces
├── analyze_roles_prediction.py  # RoleEstimator and TargetPredictor accuracy vs noise (v1)
├── analyze_sensitivity.py  # Sensitivity sweeps: EXPAND_PX, DWELL_S, PINCH_ON/OFF
├── analyze_v2.py           # v2 ablation: min-jerk traces, n_stable, margin, hysteresis
├── analyze_voice.py        # Voice accuracy, latency, false-trigger sweep (synthetic speech)
├── analyze_controls.py     # Count interactive controls per layout
├── measure_latency.py      # Step time and layout-change delay (simulator; --latency for webcam)
├── run_all_eval.py         # Runs all evaluation scripts and prints a summary table
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Where things live:**
- Layout geometry: `hide_app/layout.py`
- Hand-count hysteresis: `hide_app/stability.py`
- Hand-role estimation: `hide_app/roles.py`
- Reach prediction (target predictor): `hide_app/predictor.py`
- Gesture recognition (poses, pinch, swipe): `hide_app/gestures.py`
- Voice commands: `hide_app/voice.py`
- Event logger / CSV writer: `hide_app/logger.py`

---

## Evaluation

All results are analytical (KLM formula) or simulated (seeded random, synthetic hand traces, layout geometry). **No participants were involved. No user data was collected or used.**

### Reproduce all results

```bash
python run_all_eval.py              # all scripts (~5 s)
python run_all_eval.py --latency    # also run simulator latency measurement (~35 s)
```

Output goes to `hide_out/eval/`. Each script can also be run individually:

| Script | Command | Output files |
|--------|---------|-------------|
| KLM (4 conditions) | `python analyze_klm.py` | `klm.csv`, `klm.png`, `klm_constants.txt` |
| KLM (all modalities) | `python analyze_klm_modalities.py` | `klm_modalities.csv`, `klm_sensitivity.csv`, `klm_modalities.png`, `klm_voice_sensitivity.png` |
| Noise / hysteresis | `python analyze_noise.py` | `noise.csv`, `noise_*.png`, `noise_params.txt` |
| Sensitivity | `python analyze_sensitivity.py` | `sensitivity_*.csv`, `sensitivity_*.png`, `dwell.csv` |
| Predictor + roles v1 | `python analyze_roles_prediction.py` | `roles_pred_*.csv`, `predictor_accuracy.png`, `roles_accuracy.png`, `predictor.csv` |
| Predictor + roles v2 | `python analyze_v2.py` | `predictor_v2.csv`, `roles_v2.csv`, `hit_vs_coverage.png`, `role_accuracy.png`, `findings.txt` |
| Voice accuracy | `python analyze_voice.py` | `voice/voice_*.csv`, `voice/*.png` |
| Control counts | `python analyze_controls.py` | `controls.csv` |
| Latency (simulator) | `python measure_latency.py` | `latency_step.csv`, `latency_delays.csv`, `latency.png` |
| Latency (webcam) | `python measure_latency.py --latency --cam 0` | `latency_real.csv` |

### What the evaluation covers

- **KLM (Keystroke-Level Model)**: Fitts' law pointing times and Hick's law mental-prep scaling for 6 tasks × 4 conditions (static, manual, adaptive, smart) plus 4 modalities (voice push-to-talk, voice always-on, gesture, dwell). Constants from Card, Moran & Newell (1980); not fitted to users. Utterance time U = 0.80 s and gesture formation time G = 0.40 s are labelled assumptions. Recogniser latency = 0.046 s is measured from synthetic speech.
- **Noise simulation**: Gaussian position noise at sigma = 0, 10, 20, 40 px applied to synthetic hand traces; predictor and role estimator accuracy evaluated at each level.
- **Sensitivity sweeps**: EXPAND_PX (Fitts ID change), DWELL_S (reset rate), PINCH_ON/OFF thresholds (false/missed pinch rates).
- **Heuristic evaluation**: conducted by one evaluator (the author) using Nielsen's 10 heuristics; not a user study.
- **Voice evaluation**: synthetic speech (pyttsx3 TTS) used for all voice tests; no real microphone recordings collected.

---

## Tests

```bash
pytest -q           # run all tests
pytest tests/ -v    # verbose
```

Expected: **150 tests passing**.

---

## Known limitations

- No user participants. All quantitative results are analytical predictions (KLM) or simulations. They indicate relative ordering of conditions and modalities, not absolute task times.
- Voice evaluation uses synthetic TTS, not real microphone input. Recognition accuracy on real speech will differ.
- Real-webcam landmark jitter has not been measured in this project; the noise sweep uses assumed Gaussian noise levels that are estimated to be 2–20 × typical MediaPipe jitter.
- Gesture thresholds (`PINCH_ON/OFF`, `GestureTracker.SWIPE_*`) are tuned for the development machine's lighting and camera. They may need adjustment for other setups.
- Role detection requires the mouse to move for approximately one second before assigning roles; until then, all visible hands count as free.
- Two-hand zoom and voice commands were developed and tested with simulated input only; behaviour with a real webcam and microphone is untested.

---

## Author

Yuva Akhil Pattela  
CSE 518 — Human-Computer Interaction  
Stony Brook University
