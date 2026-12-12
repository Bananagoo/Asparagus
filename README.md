# ME-320 Sensing Lab

Laptop and Arduino Uno software for the ME-320 asparagus-harvesting robot. A webcam
looks at a 3D-printed spear standing in front of a printed **calibration mat**. The laptop
measures the spear's height and decides whether it is black. Two RGB LEDs on the robot
show the result, and three servo motors (swing, gripper, buncher) pick the spear when it
is valid.

> **Status, 2026-12-12.** The mat pipeline, the pick routine, the direction captions and
> the operator screens have so far run **only against simulated camera frames and a
> simulated Arduino**. They have **not yet been run on the robot** with the real camera,
> the printed mat or the real motors. The LED pins and the servo pins were checked on the
> robot earlier (see [`docs/SETUP_GROUND_TRUTH.md`](docs/SETUP_GROUND_TRUTH.md)). For the
> first session on the robot, follow [`docs/LAB_CHECKLIST.md`](docs/LAB_CHECKLIST.md).

Other documents: [`docs/LAB_CHECKLIST.md`](docs/LAB_CHECKLIST.md) (Monday's checklist) ·
[`docs/SETUP_GROUND_TRUTH.md`](docs/SETUP_GROUND_TRUTH.md) (pins, angles, what was seen
on the robot) · [`docs/SERIAL_PROTOCOL.md`](docs/SERIAL_PROTOCOL.md) (laptop to Arduino
messages) · [`arduino/README.md`](arduino/README.md) (flashing the Uno) ·
[`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md) (original requirements).

## Contents

1. [What the system does](#1-what-the-system-does)
2. [Hardware and wiring](#2-hardware-and-wiring)
3. [Install](#3-install)
4. [Running the app](#4-running-the-app)
5. [The calibration mat](#5-the-calibration-mat)
6. [Operator workflow, tab by tab](#6-operator-workflow-tab-by-tab)
7. [How height and colour are decided](#7-how-height-and-colour-are-decided)
8. [Files the app writes](#8-files-the-app-writes)
9. [Troubleshooting](#9-troubleshooting)
10. [Repository layout](#10-repository-layout)
11. [Development: tests and lint](#11-development-tests-and-lint)
12. [Limitations and what has been verified](#12-limitations-and-what-has-been-verified)

---

## 1. What the system does

The robot is pushed along a rail and stops in front of a spear. The operator presses
**Space**. The app then:

1. swings the arm out of the camera's view (when the arm is enabled),
2. waits until the picture is still, takes a short burst of frames,
3. finds the calibration mat, measures the spear's height and judges its colour,
4. lights the two LEDs: **top LED = height**, **bottom LED = colour** (green = OK,
   red = not OK),
5. picks the spear if it is valid, otherwise swings back to wait.

**Competition rule as the app applies it:** only **black** spears **taller than 80 mm**
are picked. Spears come in 2.5 mm steps, so 80.0 mm is rejected and **82.5 mm is the
shortest picked**. The app compares the measured height with a **pass line at 81.25 mm**,
halfway between the two, so a measurement may be up to 1.25 mm off either way without
changing the answer.

Each spear gets one of three words:

| Word | Meaning | Picked? |
| --- | --- | --- |
| **ELIGIBLE** | black and taller than 81.25 mm | yes (Run tab, Arm enabled) |
| **REJECT** | not black, or not taller than 81.25 mm | no |
| **UNKNOWN** | the app could not tell (see [§7](#7-how-height-and-colour-are-decided)) | never |

A wrong pick costs as much as a right one earns, so when in doubt the app says UNKNOWN
and does not pick.

## 2. Hardware and wiring

```
 webcam ──USB──► laptop ──USB──► Arduino Uno ──► 2 RGB LEDs (D2-D7)
                                     │
                                     └── signal wires ──► 3 servos (D10, D11, D12)
                                                             ▲
                      separate 5-6 V servo supply ───────────┘  (ground shared with the Uno)
```

Pins (from [`docs/SETUP_GROUND_TRUTH.md`](docs/SETUP_GROUND_TRUTH.md), checked on the
robot 2026-11-26):

| What | Uno pin |
| --- | --- |
| Bottom LED (colour): red / green / blue | D2 / D3 / D4 |
| Top LED (height): red / green / blue | D5 / D6 / D7 |
| Motor 1, swing | D11 |
| Motor 2, gripper | D12 |
| Motor 3, buncher | D10 |

Both blue LED channels use a purple wire (D4 and D7): trace them before trusting them.

**Servo power.** The three MG995 servos run from a **separate 5-6 V supply**, never from
the Uno's 5 V pin. The supply's ground must be connected to the Uno's ground (common
ground), or the signal means nothing to the servos. On **2026-12-11 the motors did
nothing until the servo supply was fixed**: if the motors do not move, the servo supply
and its ground are the **first thing to check**, before the software.

The Uno must run the sketch in `arduino/me320_harvester/` (see
[`arduino/README.md`](arduino/README.md)).

## 3. Install

Everything Python is managed by **[uv](https://docs.astral.sh/uv/)**. It installs
Python 3.12 and exactly the package versions in `uv.lock`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once (or: brew install uv); then open a new terminal
git clone https://github.com/Bananagoo/Asparagus.git
cd Asparagus
uv sync                                             # Python 3.12 + dependencies into .venv
uv run me320-sensing --demo                         # check it starts (no hardware needed)
```

Do not use `pip` or the system Python.

## 4. Running the app

| Command | What it does |
| --- | --- |
| `uv run me320-sensing` | The app with the real camera (saved camera number, default 0) |
| `uv run me320-sensing --rotate 90` | Turns every camera frame 90° clockwise. **The camera as mounted needed 90 on 2026-12-11.** Also settable on the Setup tab |
| `uv run me320-sensing --camera 1` | Use camera number 1 (the built-in camera is often 0, so a USB webcam is often 1) |
| `uv run me320-sensing --demo` | Simulated camera, mat, spears and Arduino: for practice, no hardware |
| `uv run me320-sensing --probe-camera --camera 1 --save captures/test.png` | Opens the camera, prints its resolution and frame rate, saves one frame, exits |

The options combine, e.g. `uv run me320-sensing --camera 1 --rotate 90`. The camera number
and rotation are written to `calibration_data/settings.json` the next time the settings
are saved (any pick-routine or mat edit saves them), so starting with the options every
time is the safe habit.

In demo mode every frame is stamped **SIMULATED**, the Arduino is simulated, and the
camera dock (**Ctrl+D**) has a scene picker: black spears of 60, 77.5, 80, 82.5, 90 and
100 mm, spears of other colours, a covered black box, an empty mat and no mat.

## 5. The calibration mat

The mat is an 80 x 120 mm card that stays behind the spear for the whole run. It has six
square markers in its side margins (the app finds the mat from them in every frame), a
heavy **80 mm line** with ticks in the margins, a plain **grey zone** in the middle where
the spear stands, and six **colour boxes** at the top (black first).

**Making it**

1. Print [`docs/calibration/ME320_Calibration_Mat_A4.pdf`](docs/calibration/ME320_Calibration_Mat_A4.pdf)
   at **100 % / actual size**, never "fit to page". Use **matte** paper.
2. Measure the **50 mm bar** with a ruler. If it is not 50.0 mm, reprint: the app cannot
   detect a scaled print.
3. **Cut on the dashed line.**
4. If you have them, glue **real PLA chips** over the colour boxes (printed ink does not
   look like PLA). The **black chip matters most**: do it first, with a **matte** face.
   Keep the chips inside their boxes and off the markers.
5. Glue the mat flat on something rigid.

**Mounting it**

- Mount it **level**, behind the spear, facing the camera, so that seen from the camera
  the **tip of an 80 mm spear touches the 80 mm line**.
- The spear must stand **inside the grey zone** and reach the **bottom of the mat** (the
  spear enters the grey zone from its bottom edge).
- Keep all six markers in view, with nothing over them.
- Check it: an 80.0 mm black spear must read **REJECT** with a red height LED, and an
  82.5 mm one **ELIGIBLE**. If the readings are all off by the same amount, stand the
  80.0 mm spear on the mat and press **Zero on this spear** on the Setup tab (it sets the
  **80 mm line nudge** for you).

**Magnification.** The mat is farther from the camera than the spear, so the spear looks
bigger on it by a factor k = (camera-to-mat distance) / (camera-to-spear distance). By
default the app measures k from each spear's width (spears are 9 mm wide). Once both
distances are measured, type k in on the Setup tab (**Mat magnification**): this is
recommended, because glare along the side of a spear makes it look narrower and so
throws off a k measured from its width. A mat with ticks spaced for that k can be printed:

```bash
uv run python -m me320_sensing.mat OUT.pdf --magnification K
```

## 6. Operator workflow, tab by tab

The window has the live camera on the left and, on the right, the **result panel**
(ELIGIBLE / REJECT / UNKNOWN, the height, the colour, the reason) above three tabs. The
top bar always shows the Camera, Mat and Arduino status, the **Arm enabled** box and the
**STOP ARM** button. **Help → Shortcuts and workflow** shows the keys and the steps.

| Key | Action |
| --- | --- |
| **Space** | Detect. It picks only on the **Run** tab with **Arm enabled** ticked; on the other tabs it only measures and lights the LEDs |
| **Esc** | **STOP ARM**: halts all three motors where they are, even mid-pick or mid-bunch |
| **Ctrl+D** | Show or hide the **Advanced panels** |

### Tab 1: Setup

- **Connect camera**, **Rotate camera 90°** (shows the current rotation; the rectangle is
  cleared because it was set on the picture the other way up), **Connect Arduino** (finds
  the Uno by itself; the Uno restarts, about 2 s).
- **Find mat**: looks for the mat in the whole picture and puts the analysed **rectangle**
  around it. It should say **6/6 markers**. Only what is inside the rectangle is analysed,
  so the background, hands and the arm outside it do not matter.
- **Adjust rectangle…**: drag a new rectangle on a frozen frame. OK is only offered if the
  mat is found inside it. **Reset rectangle** forgets it.
- **80 mm line nudge** (mm, + moves the line down the mat) and **Mat magnification**
  (0 = measure from each spear). Both are saved by themselves.
- **Known spear height** and **Zero on this spear**: with a spear of exactly that height
  standing on the mat, three bursts are measured and the line nudge is set so that it
  reads true. Nothing changes if the spear cannot be measured, the three readings
  disagree by more than 0.5 mm, or the nudge needed is more than 5 mm. It does not light
  the LEDs or move the arm.
- If a detection cannot read the mat's markers (soft focus, glare), it uses the position
  from the last **Find mat**, but only if at least two markers confirm the mat has not
  moved. Otherwise the result is UNKNOWN and says to press Find mat again.
- The tab title gets a ✓ once the mat is found.

### Tab 2: Testing

- **DETECT ONLY (Space)**: measures and lights the LEDs. The arm never moves from here.
- **Move the motors by hand**, one row per motor:
  - **Power on here**: powers only that motor, holding the angle typed in its box. Type
    the angle it is **sitting at**, or it jumps there at full speed.
  - Preset buttons (each shows its angle), a typed angle + **Go**, and nudges of
    ±1°, ±5°, ±10°.
  - The caption above the nudges says which way the motor goes: gripper **◀ opens /
    closes ▶**, swing **◀ to rest / to spear ▶**, buncher **◀ back to rest / releases ▶**.
    These were reported by the team and **have not been checked on the robot**. If one is
    wrong, correct it in the `DIRECTIONS` table near the top of `src/me320_sensing/ui.py`.
  - **BUNCH** (buncher row) runs the bunch routine.
  - **All motors off (limp)** lets every motor go limp and unticks Arm enabled.
- **Tools**: **LED test** (both LEDs red, green, blue, then off, about 0.6 s each),
  **Re-analyse last burst**, **Save snapshot**, **Save last burst**, **Advanced…**.

A refused action (motor limp, arm busy, no Arduino) says why in the status bar at the
bottom of the window.

### Tab 3: Run

- A line at the top lists what is missing for a full run, in amber (for example
  "Arduino not connected: LEDs and arm will not move"), or says **✓ Ready** in green
  when the camera, the mat, the Arduino and Arm enabled are all OK. A run can be started
  anyway.
- **Start run / Stop run** and a timer. Each spear judged during a run is saved and
  listed in the table (time, height, colour, outcome, pick time). Outcomes are coloured:
  harvested green, rejected grey, unsure or failed amber.
- **DETECT (Space)**, which reads **DETECT & PICK** when Arm enabled is ticked: swing out
  of view, measure, LEDs, then pick a valid spear or swing back to wait.
- **BUNCH**: the bunch routine.
- **Pick routine** (folds away): every move of the pick with its angle box and a **Go**
  button that moves that motor there now, the timing settings and the bunch settings.
  An edit applies to the next pick and is saved by itself. **Reset routine to defaults**
  asks first.

**Arm enabled** (top bar) powers each limp motor straight into the start pose: swing 140,
gripper 170 (closed), buncher 0. A motor already powered stays where it is. It is always
off when the app starts.

**Default pick routine** (team, 2026-12-12; not yet run by this software on the robot):

| Step | Motor | Angle | Setting name |
| --- | --- | --- | --- |
| Start pose | Swing | 140 | `swing_wait_deg` |
| Start pose | Gripper | 170 (closed) | `grip_start_deg` |
| 0. Swing out of view before measuring | Swing | 0 | `swing_rest_deg` |
| 1. Swing in front of the spear | Swing | 140 | `swing_approach_deg` |
| 2. Open the gripper | Gripper | 120 | `grip_open_deg` |
| 3. Advance onto the spear | Swing | 163 | `swing_spear_deg` |
| 4. Close the gripper | Gripper | 170 | `grip_closed_deg` |
| 5. Pull away | Swing | 100 | `swing_shake_out_deg` |
| 6. Swing back, shakes a stuck spear loose | Swing | 150 | `swing_shake_back_deg` |
| 7. Swing to release | Swing | 50 | `swing_release_deg` |
| 8. Open to drop the spear | Gripper | 140 | `grip_release_deg` |
| 9. Back to wait | Swing | 140 | same as the start pose |

A spear that is not picked only gets step 9. Default timing: swing 5 ms per degree,
gripper and buncher 3 ms per degree; pause 0.10 s after a swing, 0.60 s after closing,
0.15 s after opening.

**BUNCH** (default): buncher from 0 up to 60 in 10° steps with 0.2 s after each, hold
3 s, then back down the same way. The buncher must be powered.

**STOP ARM / Esc** halts the motors where they are. A pick or bunch that is stopped sends
no further moves, and a detection stopped during the swing out of view measures nothing.

**Advanced panels** (Ctrl+D or View menu): *Camera* (camera number, connect, load a saved
image, overlays, demo scene picker), *Algorithm* (the mat-aligned view, the spear mask,
per-frame numbers, the reasons), *Parameters* (Detection, Colour, Decision, Mat and Arm
settings, editable live; settings only the old boards used are not shown), *Log*, and
*Arduino* (choose a port by hand, Ping, LCD test, Send status, last message sent and
received).

## 7. How height and colour are decided

**Height.** The app finds the six markers, straightens the grey zone of the mat, and
finds the spear rising from the bottom of the zone and its tip. The mat's line is where
the tip of an 80 mm spear appears, so the height is 80 mm plus the distance from the line
to the tip, divided by the magnification k. k comes from how wide the 9 mm spear looks
on the mat, or from the Setup tab if it was typed in. The app also works out a ± figure
from the edge sharpness, the spread between frames, the magnification and the mat fit.

**Colour.** The app compares the spear's lightness with the mat's own **black box** and
its **grey zone**, both read from the same frame, so a change of exposure affects all
three alike. Close to the black box and not coloured: black. Clearly lighter or clearly
coloured: not black. In between there is a deliberate gap: unsure.

**UNKNOWN** means the app will not risk a pick. The reason is shown under the result,
for example:

- the mat was not found (markers hidden, out of focus, badly lit, outside the rectangle),
- no spear was found, or it was found in too few frames, or it moved during the burst,
- the spear looks too wide or too narrow to be a 9 mm spear in front of the mat,
- the colour is unsure (between the limits, the black box covered or glaring),
- the height is too uncertain (± more than 1.25 mm) to tell 80 from 82.5 mm.

Even for an UNKNOWN the LEDs show the best estimate (each red or green), but the arm never
picks it. Every result and its reasons go to the log and to `logs/detections.csv`.

## 8. Files the app writes

All are local to the laptop and ignored by git.

| Path | Contents |
| --- | --- |
| `calibration_data/settings.json` | All settings: pick routine, mat rectangle, line nudge, magnification, camera number and rotation, parameters. Routine and mat edits are saved by themselves; Advanced → Parameters → *Save settings* saves the rest. In demo mode the rectangle found on simulated frames is not saved |
| `logs/detections.csv` | One row per detection: time, decision, height ± uncertainty, colour, reasons, warnings, timing |
| `logs/runs/run_<date>_<time>/run.json`, `spears.csv` | One folder per timed run: one row per spear (`sim_run_…` in demo mode). Colours are written as `BLACK`, `NON_BLACK`, `UNKNOWN` |
| `captures/` | Snapshots (`snapshot_<time>.png`) and saved bursts (`burst_<time>/frame_N.png` and `result.txt`) |

`calibration_data/board_calibration.json` from the old boards is never read or changed.

## 9. Troubleshooting

| Symptom | What to check |
| --- | --- |
| Motors do nothing | **The servo supply first**: is it on, 5-6 V at a servo connector, and is its ground connected to the Uno's ground? (2026-12-11: this was the cause.) Then: Arduino connected, motor powered (Power on here, or Arm enabled) |
| A motor jumps when powered | The angle in its box was not where it was sitting. Type the angle it sits at, then Power on here |
| **Mat: not found** | Focus, exposure (paper not blown out to white), even lighting, all six markers in view and not covered, the rectangle around the whole mat (Reset rectangle, then Find mat) |
| Every black spear is UNKNOWN | Glare on the spear or on the black box, a missing or glossy black chip, lighting too dark or too bright. Check the reason under the result and the Algorithm panel |
| A direction caption is wrong (e.g. "closes" opens) | Correct the `DIRECTIONS` table near the top of `src/me320_sensing/ui.py` |
| New default angles or settings do not show up | An old `calibration_data/settings.json` overrides the defaults. Delete it (or edit it) and restart |
| The picture is on its side | Rotate camera 90° on the Setup tab, or start with `--rotate 90` |
| "Could not open camera" | macOS: System Settings → Privacy & Security → Camera: allow the terminal app, then quit and reopen it. Close other apps using the camera. Try another `--camera N` |
| Arduino not found / port busy | Data USB cable; close the Arduino IDE serial monitor (only one program can use the port); choose the port by hand in Advanced → Arduino |
| Arduino: LOST | Cable unplugged or the Uno reset: Connect Arduino again |
| Detect says NOT STEADY | The picture kept moving. Hold the robot still, or tick *Override* under the camera (judges anyway and warns) |

## 10. Repository layout

```
README.md                   this guide
docs/
  LAB_CHECKLIST.md          tick-box checklist for the first session on the robot
  SETUP_GROUND_TRUTH.md     pins, angles and what was seen on the robot
  SERIAL_PROTOCOL.md        laptop <-> Uno messages
  PROJECT_SPEC.md           original requirements
  calibration/ME320_Calibration_Mat_A4.pdf     the mat (in use)
  calibration/ME320_Calibration_Board_A4.pdf   old board v1 (not used by the app)
  calibration/ME320_Calibration_Board_v2_A4.pdf old board v2 (not used by the app)
arduino/
  me320_harvester/          the Uno sketch: serial protocol, LEDs, servos
  led_test/                 sketch that lights one LED pin at a time
  host_test/                builds the protocol core on the laptop for tests
src/me320_sensing/
  main.py                   command line (`me320-sensing`)
  ui.py                     main window: Setup, Testing, Run tabs
  ui_debug.py, ui_widgets.py  Advanced panels and shared widgets
  mat.py                    the calibration mat's layout; writes the PDF
  mat_detection.py          finding the mat, measuring the spear, colour (EXPERIMENTAL)
  mat_sim.py                simulated mat scenes for demo mode and tests
  decision.py               ELIGIBLE / REJECT / UNKNOWN rule
  harvest.py                LED verdicts, pick and bunch routines
  serial_link.py            talking to the Uno; arduino_sim.py simulates it
  camera.py                 webcam reading in the background
  runs.py, storage.py       timed runs, settings and CSV files
  config.py                 all settings and their defaults
  calibration.py, detection.py, board_v2.py, boards.py, demo.py, color.py
                            old printed-board pipeline; parts are reused by the mat code
tests/                      offline tests: no camera, no Arduino, no network
```

The old printed boards (v1 and v2) and their code are still in the repository, and some
command-line tools still use them (`--calibrate-image`, `--analyze-demo`,
`--export-demo`), but the app's screens no longer use them.

## 11. Development: tests and lint

```bash
uv run pytest                     # 730 offline tests, 3-4 minutes on an idle laptop; GUI tests offscreen
uv run ruff check src tests       # lint
uv run ruff format --check src tests
```

- Tests never open a real camera or serial port: they use simulated frames and the
  simulated Arduino.
- `tests/test_firmware_host.py` compiles the firmware's protocol code with the laptop's
  C++ compiler and checks it against the Python simulator (skipped without a compiler:
  `xcode-select --install`).
- Ask before adding a dependency; add it with `uv add` and commit `uv.lock`.

## 12. Limitations and what has been verified

**Verified on the robot** (dated in [`docs/SETUP_GROUND_TRUTH.md`](docs/SETUP_GROUND_TRUTH.md)
and `config.py`): the LED pins and colours (2026-11-26), which pin drives which servo
(2026-11-26), and that the gripper needs more than 0.15 s to close (2026-11-26). Reported for 2026-12-11: the
motors only moved once the servo supply was fixed, and the camera as mounted needed a
90° rotation.

**Verified only in simulation:** everything about the calibration mat (finding it,
the height, the colour, the decision), the pick routine and BUNCH as sequences of
commands, the Run tab and run files, and the screens. This shows the software does what
it is meant to on simulated frames, **not** that it is accurate on the real robot.

**Not verified at all yet:** the printed mat on the robot; real spears, real lighting,
the real camera through the mat pipeline; the 2026-12-12 pick and bunch angles; the
direction captions; the line placement.

**Known weak spots** (expect trouble here first):

- **Hard shadows near the tip**: the app now refuses (UNKNOWN) when something dark that
  is not spear-coloured sits right at the tip, so expect UNKNOWN, not a wrong height.
- **Glare covering the tip of a glossy black spear** hides where it ends: UNKNOWN.
- **Glare along the side of a spear** makes it look narrower. With **Mat magnification**
  left at 0 this can read the spear up to about 0.5 mm too tall in simulation (more on
  light colours). Type the magnification in to remove this.
- **Nearly-black colours**: a neutral dark grey only slightly lighter than the mat's
  black box is still called black. Dark blue, brown and green read unsure or not black.
- **The 80 mm line is placed by eye** when the mat is mounted: any error is a fixed
  offset on every reading until it is removed with the line nudge.
- **Auto exposure is not locked**: the camera may change brightness between frames. The
  colour check uses the mat's own boxes to cancel this, but large changes can still give
  UNKNOWN.
- No lens-distortion correction; the camera may be soft very close up.
