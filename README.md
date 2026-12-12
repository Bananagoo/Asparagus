# ME-320 Sensing Lab (V1)

Laptop + Arduino Uno sensing software for the ME-320 rail-mounted asparagus harvester.
A Logitech C270 webcam looks at a spear from the side. The laptop measures the spear's
height and decides whether it is black, then reports **ELIGIBLE / REJECT / UNKNOWN** to an
Arduino Uno, which acknowledges the result and shows it on an (optional) 16×2 LCD.

> **Status: experimental V1.** The software runs end to end on a Mac with simulated
> data, and the real C270 has been opened and measured. **Height and colour accuracy has
> not been validated on real spears**, the calibration board has not yet been printed,
> and the firmware has been compiled but **not yet run on a physical Uno**. See
> [What has been verified](#what-has-been-verified). No result ever triggers an actuator.

Authoritative requirements: [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) ·
Serial protocol: [`docs/SERIAL_PROTOCOL.md`](docs/SERIAL_PROTOCOL.md) ·
Firmware: [`arduino/README.md`](arduino/README.md)

## Contents

1. [Purpose and competition rules](#1-purpose-and-competition-rules)
2. [What V1 does and does not do](#2-what-v1-does-and-does-not-do)
3. [Hardware overview and power cautions](#3-hardware-overview-and-power-cautions)
4. [Setup on a fresh M1 Mac](#4-setup-on-a-fresh-m1-mac)
5. [Running the app](#5-running-the-app)
6. [The calibration board](#6-the-calibration-board)
7. [Operator workflow (test day)](#7-operator-workflow-test-day)
8. [How the decision is made](#8-how-the-decision-is-made)
9. [Debugging and tuning the algorithm](#9-debugging-and-tuning-the-algorithm)
10. [Arduino and LCD](#10-arduino-and-lcd)
11. [Validating with real spears](#11-validating-with-real-spears)
12. [Troubleshooting](#12-troubleshooting)
13. [Repository layout](#13-repository-layout)
14. [Development: tests and lint](#14-development-tests-and-lint)
15. [Limitations](#15-limitations)
16. [What has been verified](#what-has-been-verified)

---

## 1. Purpose and competition rules

The robot is pushed by hand along a rail, stops at a spear, and must decide **on its own**
whether to harvest it. Relevant rules from the spec:

| Rule | Value |
| --- | --- |
| Spear length (above the removable base junction) | 60–100 mm, steps as small as 2.5 mm |
| Eligible | **black AND strictly longer than 80 mm**. 80.0 mm is *not* eligible |
| Diameter | 10 mm |
| Base junction | 37 mm above the tabletop |
| Health | black = healthy, any other PLA colour = reject |
| Scoring | +10 correct harvest, **−10 harvesting a short or non-black spear**, +10 correct detection |
| Time / actuators | 5 min run; ≤ 3 actuators; start > 10 mm from the spear; only stationary attempts |

Because a wrong harvest costs as much as a right one earns, the software is deliberately
conservative: when in doubt it says **UNKNOWN**, and it never harvests by itself.

## 2. What V1 does and does not do

**Does:**
- Live C270 feed at 1280×720 (macOS AVFoundation), with the actual resolution and FPS reported.
- Board calibration from the four ArUco markers on the team's A4 sheet: a homography
  fitted to all 16 marker corners, reprojection error, and accept/reject.
- Black PLA reference swatch selected by dragging a box; empty-backdrop lighting reference.
- **Experimental** spear segmentation, tip and base-junction finding, height in mm with a
  ± uncertainty, black / non-black / UNKNOWN colour, and a rule-based decision.
- A minimal run view for test day, plus debug panels showing every intermediate step.
- Sends each result to an Arduino Uno over USB serial (ACKs, sequence numbers, timeouts,
  disconnect detection). The firmware works with or without an LCD.
- Full demo mode with simulated camera, board, spears and Arduino.

**Does not (yet):**
- Move anything. There is no gripper or actuator control: the firmware refuses `HARVEST`,
  and `ELIGIBLE` is a classification, not a command.
- Guarantee accuracy. Thresholds were tuned on simulated images only.
- Correct lens distortion (no checkerboard/ChArUco intrinsic calibration, by decision).
- Lock camera exposure or white balance (macOS rarely allows it; the app compensates
  with a backdrop reference instead).
- Handle bundling, sorting or depositing.

## 3. Hardware overview and power cautions

```
 Logitech C270 ──USB──► MacBook (M1) ──USB──► Arduino Uno ──I²C (optional)──► 16×2 LCD
  (on the rail,         Python app:           firmware: ACK + display        GND→GND  VCC→5V
   side-on view)        calibrate, measure,   actuators: DISABLED            SDA→A4   SCL→A5
                        decide, report        (no pins assigned)
```

- **C270 → Mac:** plug it straight into a USB port (or a powered hub). It is a fixed-focus
  720p/30 fps camera.
- **Mac → Uno:** USB-B cable. The Mac's USB powers the Uno and carries serial data.
- **Uno → LCD (optional, provisional):** a common PCF8574 I²C backpack is supported. The
  team's LCD model is **not yet chosen**, so check its voltage and address before wiring
  (see [§10](#10-arduino-and-lcd)).
- **Actuators: not designed yet.** No motor, servo, driver or pin is assumed anywhere.

**Power cautions:**
- Never power motors or servos from Uno I/O pins or the Uno's 5 V pin.
- Use a separate supply with a proper driver and a common ground. The course supply is
  3–6 V at 1 A initially, and a 3 A supply may be available. Size it for stall current.
- Keep `ENABLE_ACTUATORS 0` in the firmware until the mechanism, wiring and safe states
  are designed and bench-tested.

## 4. Setup on a fresh M1 Mac

Everything Python is managed by **[uv](https://docs.astral.sh/uv/)**: it installs
Python 3.12, creates `.venv`, and installs exactly the versions pinned in `uv.lock`.

```bash
# 1. Install uv (once). See https://docs.astral.sh/uv/getting-started/installation/
curl -LsSf https://astral.sh/uv/install.sh | sh        # or: brew install uv
# open a new terminal so `uv` is on your PATH

# 2. Get the code
git clone https://github.com/Bananagoo/Asparagus.git
cd Asparagus

# 3. Install Python 3.12 + dependencies into .venv (uses uv.lock)
uv sync

# 4. Check everything works (no camera or Arduino needed)
uv run pytest
uv run me320-sensing --demo
```

Dependencies (see `pyproject.toml`): `opencv-contrib-python` (OpenCV with ArUco),
`numpy`, `pyside6-essentials` (Qt GUI), `pyserial`. Development only: `pytest`, `ruff`.

**Optional tools:**
- **Arduino:** `brew install arduino-cli`, then `arduino-cli core install arduino:avr`
  (see [§10](#10-arduino-and-lcd)), or use the Arduino IDE.
- **A C++ compiler** for the firmware host tests: `xcode-select --install` (usually
  already installed). Without one, those tests are skipped.

## 5. Running the app

| Command | What it does |
| --- | --- |
| `uv run me320-sensing --demo` | GUI with **simulated** camera, board, spears and Arduino |
| `uv run me320-sensing` | GUI with the real camera (saved index, default 0) |
| `uv run me320-sensing --camera 1` | GUI with camera index 1 |
| `uv run me320-sensing --probe-camera --camera 0 --save captures/test.png` | Open the camera, print open time / resolution / measured FPS / burst latency, save a frame |
| `uv run me320-sensing --calibrate-image captures/board.png` | Check board calibration on a saved photo; writes `*_calibration.png` and `*_rectified.png` |
| `uv run me320-sensing --analyze-demo [DIR]` | Run detection on all simulated scenes and print a table (optionally save overlays) |
| `uv run me320-sensing --export-demo DIR` | Save the simulated frames as PNGs |

**Files the app writes** (all git-ignored, local to your machine):

| Path | Contents |
| --- | --- |
| `calibration_data/board_calibration.json` | Last real calibration (board + swatch + backdrop). Saved automatically. Demo mode never overwrites it |
| `calibration_data/settings.json` | Parameters, saved with *Save settings* |
| `logs/detections.csv` | One row per detection: time, decision, height ± uncertainty, colour, base source, reasons, warnings, timing |
| `captures/` | Snapshots and saved bursts (`burst_<time>/frame_N.png` + `result.txt`) |

### Testing the three motors (swing, gripper, buncher)

1. Start the UI: `uv run me320-sensing` with the real Arduino plugged in, or
   `uv run me320-sensing --demo` to try it against the simulated one.
2. Real board only: upload the current firmware first (see [§10](#10-arduino-and-lcd)).
   Older firmware does not know the `HOLD` command that **Power on here** sends.
3. On the **1 Calibration** tab click **Connect Arduino** (the Uno resets, about 2 s).
4. Open the **2 Testing** tab, *Move the motors by hand*. Each motor has one row:
   - **Power on here** powers only that motor, holding the angle typed in the box. Type
     the angle the motor is sitting at so it stays still; any other angle makes it jump
     there at full speed.
   - Once powered, use the presets (each shows its angle, e.g. Swing: **Rest 0°** /
     **Wait 140°** / **At spear 163°** / **Release 50°**; Gripper: **Open 120°** /
     **Close 170°**; Buncher: **Rest 0°** / **Release bunch 60°**), a typed angle +
     **Go**, or the ±1° / ±5° / ±10° nudge buttons. The caption over the nudges says
     which way each motor goes (gripper: ◀ opens / closes ▶; swing: ◀ to rest / to
     spear ▶; buncher: ◀ back to rest / releases ▶).
   - **BUNCH** (Buncher row, also on the Run tab) runs the bunch routine: 0° → 60° in
     10° steps, hold 3 s, then back. **STOP ARM** (or **Esc**) aborts it.
   - A refused action (motor limp, arm busy) says why in the status bar.
   - **All motors off (limp)** lets every motor go limp again.
   - **Tools → LED test** lights both LEDs red, green, blue, then switches them off.
   - Pick angles, speeds, settle times and the bunch settings are edited on the
     **3 Run** tab under **Pick routine**; each change is used by the next pick and saved
     by itself.
5. The offline tests for all of this: `uv run pytest`.

### Demo walkthrough (5 minutes, no hardware)

1. `uv run me320-sensing --demo`.
2. Click **Use demo calibration**, or do steps 1–3 yourself (step 2 opens the swatch
   drag dialog: drag a box inside the black square).
3. Press **Ctrl+D** to open the debug panels. In *Camera*, pick a **SIMULATED scene**
   (e.g. `black-short`, `boundary-80`, `nonblack-long`, `uncertain`).
4. Press **Space** (or DETECT). Watch the result, the LCD line, and the *Algorithm* tab.

Demo scenes and expected outcomes:

| Scene | Truth | Expected |
| --- | --- | --- |
| `dark-healthy-long` | black, 92.5 mm, visible joint | ELIGIBLE |
| `black-short` | black, 77.5 mm, flush joint (37 mm datum used) | REJECT |
| `nonblack-long` | green, 92.5 mm | REJECT |
| `uncertain` | black, 81 mm, light at 55 %, blur, glare | UNKNOWN (lighting changed too much) |
| `boundary-80` | black, exactly 80.0 mm | REJECT (never ELIGIBLE) |
| `boundary-82.5` | black, 82.5 mm | ELIGIBLE |

Every simulated frame is stamped **SIMULATED**. Demo results show that the code works,
**not** that it is accurate (no lens distortion, perfect lighting, spears exactly in the
board plane).

## 6. The calibration board

The team's sheet is [`docs/calibration/ME320_Calibration_Board_A4.pdf`](docs/calibration/ME320_Calibration_Board_A4.pdf)
(unchanged; SHA-256 `f4afc767…936fe9`). Its drawing was checked against the design values:

| Feature | Position (mm from the *uncut* sheet's top-left, y downward) |
| --- | --- |
| ArUco `DICT_4X4_50` markers, 24 × 24 mm | ID 0 (18, 29) · ID 1 (168, 29) · ID 2 (18, 219) · ID 3 (168, 219) |
| 100 mm reference line | y = 128 (spear 100 mm, table z = 137) |
| 80 mm threshold line | y = 148 (spear 80 mm, table z = 117) |
| Zero line = spear base junction | y = 228 (table z = 37) |
| Cut line = tabletop | y = 265 (table z = 0) |
| Print-check bar | 50 mm |

### Making it

1. **Print at A4, 100% / "Actual size"**, never "fit to page". Use a laser printer if possible.
2. **Measure the 50 mm print-check bar with a ruler.** If it isn't 50.0 mm, reprint.
   The software **cannot** detect a uniformly scaled print: a 94% print fits the markers
   perfectly and makes every measurement 6% wrong.
3. Glue the sheet flat onto a **rigid backer** (foam board or acrylic). Avoid bubbles, waves
   and a glossy laminate (glare).
4. **Cut along the red dashed line** (y = 265 mm). This edge becomes the bottom of the board
   and sits flush on the table.
5. Check with a ruler: **37 mm** from the cut edge to the zero line, **80 mm** from the
   zero line to the threshold line.
6. **Glue the 3D-printed black PLA swatch** in the blank area **above the 100 mm line**,
   at least ~4 mm clear of every marker and its white border. Use a matte face, and the
   same filament as healthy spears if possible.
7. Keep all four markers fully visible: no tape, fingers or clamps over them.

### Placing it

- The board must stand **in the same plane as the spears' centre lines**, not against their
  front faces. Spears are 10 mm wide, so the plane is 5 mm behind their front surface. A
  board 5 mm off this plane at 250 mm camera distance causes about 1.6 mm of height error,
  which is more than half the 2.5 mm step. A simple jig that puts the board in the same
  spot every run is worth building.
- **Cut edge flush on the tabletop**, board vertical, facing the camera.
- The camera's view should include all four markers, the 100 mm line, the swatch and the
  zero line, with as much of the image used as possible.

## 7. Operator workflow (test day)

```
 ┌─ once per run ────────────────────────────────────────────────────────────┐
 │ 1. Start app, connect camera (+ Arduino). Check the status lights.          │
 │ 2. Place the board in the spear plane → "1. Calibrate board"               │
 │ 3. "2. Select black PLA swatch" → drag a box inside the swatch             │
 │ 4. Remove the board (leave the backdrop) → "3. … capture backdrop"         │
 │    Calibration light turns green: READY                                     │
 └───────────────────────────────────────────────────────────────────────────┘
 ┌─ per spear ───────────────────────────────────────────────────────────────┐
 │ 5. Slide the robot to the spear and STOP (no motion during capture)        │
 │ 6. Press SPACE (DETECT). The app waits until the image is still, takes 5    │
 │    frames, measures, decides (~0.4 s on the simulator)                      │
 │ 7. Read ELIGIBLE / REJECT / UNKNOWN on the laptop or the LCD               │
 │ 8. (future) A harvest needs a separate, explicit, enabled actuator command │
 └───────────────────────────────────────────────────────────────────────────┘
```

- The calibration is saved automatically and reloaded at startup, but **recalibrate every
  run**: the camera mount, lighting and board placement change between runs.
- If the app says the calibration "does not match camera" (different resolution or camera
  index), recalibrate. If only the index changed and it is definitely the same C270, use
  **Acknowledge: same camera, new index**.
- If the lighting changes a lot (for example, room lights switched), redo step 4 (and
  ideally 2–3). The app reports `lighting changed` and returns colour UNKNOWN beyond 1.5×.

## 8. How the decision is made

Pseudocode (the real code is `decision.decide()`; demo and real mode use the same function):

```
if calibration missing/invalid or doesn't match the camera:     UNKNOWN  (never harvest)
if no spear found in ≥ 3 of 5 frames, or spear moved:           UNKNOWN
if segmentation confidence < 0.5:                               UNKNOWN
colour = vote over frames (needs ≥ 2/3 agreement):
    no swatch / no backdrop reference / light changed > 1.5×  → UNKNOWN
    L* within 8 of the swatch AND chroma ≤ 12                 → BLACK
    L* ≥ 15 above the swatch OR chroma ≥ 20                   → NON_BLACK
    in between                                                → UNKNOWN (deliberate gap)
if colour is UNKNOWN or its confidence < 0.6:                   UNKNOWN
if colour is NON_BLACK:                                         REJECT
if height uncertainty > 5 mm:                                   UNKNOWN
if height − uncertainty > 80.0:                                 ELIGIBLE
else:                                                           REJECT
```

- **Strict > 80 mm with a safety margin:** a black spear measured at 81.0 ± 1.5 mm is
  **REJECT** (lower bound 79.5). 80.0 mm can never be ELIGIBLE.
- **Height** = base junction − tip, both measured in board millimetres through the
  calibration. The junction is searched only within **±2 mm** of the board's zero line
  (a visible neck/gap or colour step). If none is clear, the board's zero line (37 mm) is
  used and **±1.0 mm** is added to the uncertainty.
- **Uncertainty** is a deliberately conservative *sum* of: tip-edge localisation, base,
  calibration (2× reprojection RMS), depth (height × depth variation / camera distance,
  placeholders 2 mm / 250 mm: **measure yours**), and frame-to-frame spread.
- **ELIGIBLE ≠ harvest.** The Arduino gets a `RESULT` report only. The actuator test
  button is separate, OFF at every start, and the V1 firmware refuses `HARVEST` anyway.
- Every UNKNOWN or REJECT shows its reason in the run view, the log and the CSV.

## 9. Debugging and tuning the algorithm

Press **Ctrl+D** (or *Debug panels*) to show dockable panels. Drag them anywhere, or
pop them out; *View* toggles each one.

| Panel | Shows |
| --- | --- |
| **Camera** | Live feed with calibration and last-detection overlays, camera index / connect, snapshot, *Load image…* (analyse a saved photo), demo scene picker |
| **Algorithm** | *Result* overlay · *Rectified view* (board-aligned, with the ±2 mm band, tip and base) · *Mask* (pixels classed as spear) · per-frame table (x, tip, joint, cue, width, dL\*, C\*, lighting gain) · uncertainty terms, reasons, warnings, timings |
| **Parameters** | Every detection, colour and decision setting, editable live. **Re-analyse last burst** re-runs the same frames with new settings. *Save settings* writes `calibration_data/settings.json` |
| **Arduino** | Port, connect, Ping, LCD test, Send status, LCD preview, last TX/RX, actuator test (off) |
| **Log** | Everything, timestamped. Detections also go to `logs/detections.csv` |

**Tuning loop:** detect a known spear → *File → Save last burst frames* → adjust a
parameter → **Re-analyse last burst** → compare. Saved bursts can be reloaded later with
*Load image…*.

Useful parameters to look at first: `search x min/max mm` (where spears can appear),
`foreground delta e` (spear vs backdrop contrast), `junction band mm`,
`datum uncertainty mm`, `camera distance mm` / `depth variation mm` (**set these from
real measurements**), and the colour limits.

## 10. Arduino and LCD

The full guide is [`arduino/README.md`](arduino/README.md). Short version:

```bash
brew install arduino-cli
arduino-cli core update-index && arduino-cli core install arduino:avr
arduino-cli board list                                    # find /dev/cu.usbmodem…
arduino-cli compile --fqbn arduino:avr:uno arduino/me320_harvester
arduino-cli upload -p /dev/cu.usbmodemXXXX --fqbn arduino:avr:uno arduino/me320_harvester
```

Then in the app: Ctrl+D → **Arduino** → choose the `usbmodem` port → **Connect** →
**LCD test**. The Uno reboots when the port opens; the app waits about 2 s for `READY`.

- **Serial-only (default):** no LCD needed. The firmware echoes what it would display as
  `INFO,lcd:…`, which appears in the LCD preview and the log.
- **I²C LCD (optional):** install `LiquidCrystal I2C@1.1.2` (Frank de Brabander), set
  `USE_I2C_LCD 1`, and wire GND/5V/SDA→A4/SCL→A5. Find the address with an I²C scanner
  (`0x27` and `0x3F` are common examples, not guarantees).

Protocol example (full spec in [`docs/SERIAL_PROTOCOL.md`](docs/SERIAL_PROTOCOL.md)):

```
→ HELLO,1                               ← READY,1
→ RESULT,17,82.5,BLACK,ELIGIBLE,0.94    ← INFO,lcd:H 82.5 BLACK|ELIGIBLE c0.94   ← ACK,17,OK
→ RESULT,17,82.5,BLACK,ELIGIBLE,0.94    ← ACK,17,DUP            (retransmit: not applied twice)
→ RESULT,18,NA,UNKNOWN,UNKNOWN,0.00     ← ACK,18,OK             (height not measured)
→ HARVEST,19                            ← ERROR,19,ACTUATORS_DISABLED
```

## 11. Validating with real spears

The algorithm is unvalidated until this is done. Suggested procedure:

1. **Make reference spears:** black PLA at **77.5, 80.0, 82.5 mm** (plus e.g. 60 and
   100 mm), and non-black ones (dark grey, brown, dark blue, green, red, white) at about
   90 mm. Measure each with calipers and write the true length on it.
2. **Measure the setup:** camera-to-spear distance, and how much it varies between spear
   positions along the rail. Enter these as `camera distance mm` and
   `depth variation mm` in *Parameters*, then *Save settings*.
3. **Calibrate** (§7), then for each spear: place it at **left, centre and right** of the
   image, and under **normal, dimmer and brighter** light. Press DETECT about 5 times per
   placement. Save a burst for anything surprising.
4. **Analyse `logs/detections.csv`:** for each spear and placement, compare
   `height_mm` with the true length. Check that the true value lies inside
   `± uncertainty_mm`, and look for systematic offsets by x position (depth or lens
   effects).
5. **Pass criteria (suggested):** 77.5 and 80.0 are **never ELIGIBLE**; non-black is
   **never BLACK**; 82.5 is ELIGIBLE in most placements. If 82.5 is often REJECT because
   the uncertainty is too wide, improve the setup (depth jig, lighting, closer camera)
   before loosening any threshold.
6. Record what was tested and the results in the repo (e.g. a `docs/validation/` note)
   so the team knows what is actually verified.

## 12. Troubleshooting

**Camera**

| Symptom | Fix |
| --- | --- |
| "Could not open camera" / "delivered no frames" | **System Settings → Privacy & Security → Camera**: enable the app you launched from (Terminal, iTerm, VS Code…), then **quit and reopen that app**. The first launch may show a permission prompt: allow it and try again |
| Wrong camera opens (FaceTime / iPhone) | Indices depend on what is connected: the built-in camera is usually 0, so the C270 is often **1**. iPhones (Continuity Camera) and virtual cameras (Zoom, OBS) also take numbers. Try `--probe-camera --camera N` and watch for the C270's light |
| Camera busy | Quit Zoom, FaceTime, Photo Booth, browsers using the camera, or another copy of this app |
| Opening takes ~3–4 s | Normal for the C270 on macOS. The app keeps the camera open, so you only pay this once |
| Resolution warning / "does not match camera" | The camera delivered a different size than when you calibrated: recalibrate |
| Exposure / white balance won't lock | Expected: AVFoundation usually doesn't expose these for the C270. The log shows what the driver reports; the backdrop reference compensates |

**Arduino / serial**

| Symptom | Fix |
| --- | --- |
| Port not listed | Use a data USB cable (not charge-only), click *Refresh*. On macOS use `/dev/cu.usbmodem…` (CH340 clones: `/dev/cu.usbserial-…`) |
| "Could not open … another app" | Only one program can use the port. Close the Arduino IDE Serial Monitor, `arduino-cli monitor`, or another app window |
| "No READY" | Wrong port, sketch not uploaded, or baud mismatch (must be 115200). Re-upload `arduino/me320_harvester` |
| Board resets when connecting | Normal for an Uno: opening the port reboots it. The app waits for `READY` (up to 4 s) |
| Upload fails | Disconnect in the app first (it holds the port), then upload |
| Arduino light says LOST | Cable unplugged or board reset. Reconnect in the Arduino panel |
| LCD blank / boxes | Turn the contrast potentiometer on the backpack; check 5 V/GND; check the I²C address with a scanner; check `USE_I2C_LCD 1` was uploaded |

**Python / uv**

| Symptom | Fix |
| --- | --- |
| `uv: command not found` | Open a new terminal after installing, or `brew install uv` |
| Wrong Python | `uv sync` installs Python 3.12 automatically (`.python-version`). Don't use system `pip` |
| Firmware host tests skipped | Install the compiler: `xcode-select --install` |

## 13. Repository layout

```
README.md                  this guide
pyproject.toml, uv.lock    dependencies (uv); .python-version pins 3.12
docs/
  PROJECT_SPEC.md          authoritative requirements
  SERIAL_PROTOCOL.md       laptop ↔ Uno protocol: grammar, errors, state machine
  calibration/ME320_Calibration_Board_A4.pdf   the team's board (original, unmodified)
arduino/
  README.md                flashing, optional LCD, safety
  me320_harvester/         Uno sketch (.ino) + protocol core (protocol.h/.cpp)
  host_test/host_main.cpp  builds the protocol core on the Mac for tests
src/me320_sensing/
  main.py                  CLI entry point (`me320-sensing`)
  config.py                board constants (from the PDF) and tunable settings
  models.py                small result types (ColorClass, Decision, estimates)
  decision.py              the ELIGIBLE / REJECT / UNKNOWN rule and the harvest gate
  calibration.py           board geometry, ArUco detection, homography, swatch, save/load
  detection.py             EXPERIMENTAL spear segmentation, tip/junction, height, pipeline
  color.py                 colour statistics and black / non-black classification
  camera.py                webcam (AVFoundation), background frame grabber, image sources
  demo.py                  deterministic SIMULATED board and spear scenes
  serial_link.py           protocol pack/parse and ArduinoLink (ports, ACKs, retries)
  arduino_sim.py           SIMULATED Arduino (Python mirror of protocol.cpp)
  storage.py               JSON / settings / CSV helpers
  ui.py                    main window: run view, workflow, background tasks
  ui_debug.py              debug panels (camera, algorithm, parameters, Arduino, log)
  ui_widgets.py            image view with ROI drag, swatch dialog, settings form
tests/                     offline tests: no camera, no Arduino, no network
```

## 14. Development: tests and lint

```bash
uv run pytest                 # 252 offline tests, ~30 s (GUI tests run offscreen)
uv run ruff check .           # lint
uv run ruff format --check .  # formatting (use `uv run ruff format .` to fix)
```

- Tests never open the real camera or a real serial port. They use fakes, the simulated
  camera, board and spears, and the simulated Arduino.
- `tests/test_firmware_host.py` compiles the real firmware protocol core with the Mac's
  C++ compiler and checks it **byte for byte** against the Python simulator (edge cases plus
  3000 fuzzed lines).
- Add dependencies with `uv add <pkg>` (or `uv add --dev <pkg>`) and commit `uv.lock`.

## 15. Limitations

- **Accuracy is unvalidated.** All thresholds were tuned on simulated frames. Real
  performance must be measured (§11) before trusting any decision.
- **Depth (board-plane) error:** the calibration is exact only in the board's plane. A
  spear nearer to or farther from the camera appears larger or smaller. The uncertainty
  includes a depth term, but its inputs are placeholders until measured. An apparent stem
  width far from 10 mm raises a warning only (no correction).
- **No lens-distortion correction** (no intrinsic calibration in V1). The C270's
  distortion is mild but not zero, especially near the image edges.
- **Base junction:** with a base the same width and colour as the spear, the joint is often
  invisible. The 37 mm board datum is then used (±1.0 mm). A real joint more than 2 mm
  from the board's zero line is ignored *without warning*, so check the board/base
  alignment physically.
- **Lighting:** the C270's auto exposure and white balance can't be locked on macOS.
  Compensation assumes a mostly uniform brightness change seen on the backdrop. Changes in
  light direction or colour are only partly handled. A fixed grey card on the robot would
  be more robust.
- **Colour:** tested against black, dark grey, brown, dark blue, green and red in
  simulation only. Very dark non-black filaments may come out UNKNOWN (safe, but costs
  detection points).
- **The C270 is fixed-focus.** Very close spears may be soft. Find the sharpest working
  distance.
- **Hardware not yet chosen:** LCD model and address, actuators, drivers and power.
  The firmware has never run on a physical Uno.

## What has been verified

| Item | How | Result |
| --- | --- | --- |
| Calibration PDF geometry | Decoded the PDF's drawing commands; rasterised markers decoded with OpenCV | Matches the spec: markers IDs 0–3 at stated positions, lines at y = 128/148/228/265, 50 mm bar |
| Real C270 on the M1 Mac | `--probe-camera` | Opens in ~3.5 s, 1280×720, ~29.4 fps measured, 5-frame burst 0.17 s |
| Pipeline on simulated scenes | `uv run pytest`, `--analyze-demo` | Heights within ~0.15 mm of truth; 77.5/80.0 never ELIGIBLE; dim light / dark grey never BLACK |
| GUI | Offscreen tests and screenshots | Full workflow, ~0.4 s press-to-result (simulated) |
| Firmware | `arduino-cli compile` (Uno), host build vs Python simulator | Compiles (18% flash / 38% RAM; with LCD 27% / 50%); identical behaviour on 65 hand-written edge cases (78 lines) and 3000 fuzzed lines |
| **Not verified** | — | Printed board; real spears and lighting; GUI with the real camera; swatch drag with a mouse; firmware on a physical Uno; any LCD; reset timing; actuators (none exist) |
