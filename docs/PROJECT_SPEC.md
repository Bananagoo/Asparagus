# ME-320 Asparagus Harvester — Project Specification

**Status:** V1 software handoff, 11 November 2026  
**Authority:** Updated 2026 course/project clarifications supplied by the team; this document records the current engineering requirements and design decisions. Where two statements conflict, flag the issue rather than silently inventing a resolution.

## 1. Objective

Build a rail-mounted robot that independently detects the length and health of a simulated asparagus spear, harvests only eligible spears, and eventually sorts/deposits them. The robot is repositioned manually along a horizontal rail, but detection and an initiated harvesting attempt must run autonomously while stationary. The competition lasts **5 minutes**.

**Immediate V1 scope:** Camera calibration, detection, length estimation, black/non-black classification, local test GUI, Arduino serial messaging, Arduino LCD reporting, and a safe actuator-control interface. **V1 is not assumed to have a working gripper or bundler.**

## 2. Competition rules and physical constraints

| Item | Current requirement |
| --- | --- |
| Removable spear length | 60–100 mm; possible increments as fine as 2.5 mm (e.g. 77.5, 80, 82.5 mm) |
| Eligible length | **Strictly > 80 mm**; 80.0 mm is *not* eligible |
| Diameter | 10 mm, nominally uniform across all spears |
| Health color | Black = healthy; any other printable PLA color = reject. Organizers will not deliberately use nearly indistinguishable shades of black. |
| Fixed spear origin | Removable spear starts **37 mm above tabletop** (team's measured/established physical datum); calibrate against this height. |
| Mount | Underside of a linear rail; team selects rail height of 20, 25 or 30 cm relative to top of asparagus base |
| Positioning | Robot slides manually between targets; stop at each target before detection/harvest. No rail movement during a harvest attempt. |
| Initial clearance | No mechanism may be closer than 10 mm to the target before an autonomous attempt starts. |
| Actuator limit | At most **3 actuators** in the gripper/system mechanism as constrained by the course. |
| Compressed envelope | 25 × 20 × 20 cm; mechanism can extend outside it while operating. |
| Mounting time | Team has 1 minute to attach to the rail. |
| Harvest physics | Must snap the spaghetti connector for a successful harvest; touching without snapping is allowed. |
| Bundling | A bundle contains at least 6 spears, held together (not just 6 loose in a bag). Robot must place them into the bundler, not a person. |
| Deposit | At end of row on table; after entering the deposit area, robot cannot be repositioned there. |
| Power | Initial course supply 3–6 V, 1 A; 3 A or bench supply may be available if justified. Don't power motors directly from Uno I/O. |

Competition scoring as supplied: +10 for correct harvest of ripe healthy spear; −10 for harvesting short or diseased spear; +10 for correct detection of both length and color; +5 per spear deposited sorted without band or +12 per spear sorted and bundled in groups of at least 6. There are older/general references to green/white sorting and newer explicit **black = healthy, other colors = reject** classification. **Treat black/non-black as the V1 sensing requirement; ask staff to confirm any additional sorting/color categorization before implementing it.**

## 3. Hardware architecture

1. **Camera:** Logitech C270 HD USB webcam, fixed to a rod/support on the top rail and viewing the asparagus approximately horizontally, side-on. Target should occupy as much usable image height as practical without clipping (including tip and base junction). Webcam is connected via USB directly to the laptop.
2. **Laptop:** macOS on Apple M1. Python captures images, calibrates geometry, detects spear and color, estimates height and confidence, and sends measurements to Arduino via USB serial.
3. **Controller:** Arduino Uno receives serial messages, displays length/health/decision on an LCD, and eventually controls up to three actuators. The LCD model and wiring are **not yet specified**; make that configurable and document a provisional standard I²C 16×2 display as an option rather than asserting it is the team's actual hardware.
4. **Lighting:** Diffuse white LED mounted on robot if practicable; SPOT ambient light varies. Test whether camera exposure/white balance can be locked with the macOS camera driver. Do not assume all camera controls are supported.
5. **Background:** A light, matte backdrop may be held behind the target during calibration/testing; whether available consistently in the competition must be tested. The camera may be shifted horizontally relative to an individual asparagus after each manual repositioning. Camera height and orientation relative to robot should be stable; depth from the camera to different spears is not yet quantified.

### Data/control flow

```text
Logitech C270 --USB--> macOS Python/OpenCV
                             |
                   CALIBRATION / DETECTION
                             |
                 geometry + color + confidence
                             |
                     rule-based decision
                             |
                       USB serial
                             v
                         Arduino Uno
                         /         \
                    LCD status   actuator interface
```

**Safety invariant:** Without valid calibration, confident classification, and an explicit per-attempt trigger, V1 must never request harvesting. If the serial connection drops, results are ambiguous, or anything times out, show an error/unknown status and keep actuation disabled. A measured length alone must never trigger the robot. Arduino should reject stale/malformed/duplicate commands.

## 4. The calibration board — authoritative physical layout

The repo initially contains the **final chosen A4 calibration PDF**; find it rather than replacing it. The team's latest version has **no dedicated 20 × 20 mm PLA box**. A separately 3D-printed **black PLA reference swatch** will be glued in available blank space **above the 100 mm reference line**, avoiding the ArUco markers and their white margins. Swatch location/size must be selected or configured during calibration; don't assume a predefined pixel ROI.

The PDF was generated as an **A4 portrait (210 × 297 mm)** printable target with coordinates measured in millimeters from the **uncut sheet's top-left**. Intended geometry from its generator:

| Feature | Dimensions/positions on original A4 sheet |
| --- | --- |
| ArUco dictionary | `DICT_4X4_50` |
| Marker IDs | 0, 1, 2, 3 |
| Marker outer squares | 24 × 24 mm (including black border), uncut-paper top-left coordinates: ID 0 `(18,29)`, ID 1 `(168,29)`, ID 2 `(18,219)`, ID 3 `(168,219)` |
| Zero-height line | `y = 228 mm` from top of uncut paper, representing table `z = 37 mm` |
| 80 mm line | `y = 148 mm` from top; physical `z = 117 mm` above table |
| 100 mm line | `y = 128 mm` from top; physical `z = 137 mm` above table |
| Cutting line | `y = 265 mm` from top; **cut here** so final lower board edge sits on table |
| Zero-to-cut spacing | `265 - 228 = 37 mm` |
| Print-check bar | 50 mm nominal width |

The printer must be set to **A4 / 100% / Actual Size**, not fit-to-page. Verify the printed 50 mm bar, 37 mm offset, and 80 mm separation with a physical ruler after glue and cutting. The PDF itself is the drawing to inspect. The above values are design-intent coordinates, **not a claim of validated print or vision accuracy**.

**Calibration caveats:** Four planar fiducials provide a transformation *on the paper plane*. They do **not** automatically correct lens distortion or size differences when asparagus are at another camera depth. A one-time checkerboard/ChArUco intrinsic camera calibration is recommended, plus a per-run board alignment/calibration. `calibration.json` should include calibrated camera index/resolution, marker observations, frame size, physical reference mapping, color swatch sample, timestamps/quality metrics, and limitations. Reject calibration with missing markers, poor geometry, excessive reprojection error, incorrect resolution, or invalid swatch ROI.

**Important:** A homography derived from the board should not be blindly treated as accurate for a stem away from the board plane. Measure the actual camera-to-stem distance variation and validate with known 77.5/80/82.5 mm specimens across multiple horizontal positions before trusting autonomous decisions. Consider a fixed mechanical camera-depth reference and conservative uncertainty margin.

## 5. Sensing requirements and desired decision policy

### Geometric measurement

- Detect the removable 10 mm-wide stem in a well-defined camera region; find the **top of the spear** and the correct **base junction**. The fixed 37 mm tabletop offset is the fallback datum only when mechanically and geometrically justified.
- Estimate height in mm, report confidence/uncertainty, and visibly mark detected tip, base, and measured region in the UI.
- Measure entire physical spear length, **not** the combined fixed support or 20 mm aluminum extrusion.
- Display the raw estimate (for inspection) but **authorize harvest only if `estimated_height_mm - uncertainty_mm > 80.0`** and other conditions pass. This is a proposed conservative V1 safety rule, not an official competition threshold.
- If insufficient segmentation quality, missing junction, unknown depth, or other unverified assumptions threaten accuracy, return `UNKNOWN / NO HARVEST` rather than inventing precision.

### Color/health

- Healthy = black PLA; any other filament color = reject. Include a calibrated black-PLA swatch captured under illumination similar to the spear. The swatch's paper backdrop is not a replacement for the PLA sample.
- Sample stem pixels away from outlines, specular highlights, and shadows. Use calibrated relative intensity/color features with inspectable thresholds (e.g. HSV/Lab/normalized RGB), not an unexplained ML model.
- Allow the tester to inspect threshold metrics, adjust thresholds in the GUI, and save them. Lighting may vary after per-run calibration; detect exposure shifts and report uncertainty.
- Do not guarantee arbitrary filament colors can be classified solely by a black patch; test a range of dark and colored PLA samples.

### Decision truth table

| Calibration | Spear detected | Color | Lower-bound height | Result |
| --- | --- | --- | --- | --- |
| Invalid/missing | any | any | any | `UNKNOWN`, never harvest |
| Valid | no/uncertain | any | any | `UNKNOWN`, never harvest |
| Valid | yes | non-black | any | `REJECT` |
| Valid | yes | black | `<= 80 mm` | `REJECT` |
| Valid | yes | black | `> 80 mm` | `ELIGIBLE` (requires explicit attempt trigger and actuation enabling) |
| Valid | yes | uncertain | any | `UNKNOWN`, never harvest |

Take a short multi-frame burst after the mechanism stops; report median length, uncertainty/spread, and majority/confidence color, rather than trusting one noisy frame. Log the raw metrics for reproducibility.

## 6. Communication and user interface

- **Laptop GUI:** Simple macOS-native-feeling desktop interface: live camera view with overlays; Connect/Disconnect camera; Calibrate from sheet; select/snapshot black-PLA ROI; detect/test once; preview results; serial connection and LCD test; save images/CSV logs; parameter/settings display; and visible status/error messages. Avoid a complex web stack or cloud service.
- **Serial:** Laptop sends one newline-terminated, versioned, parseable result packet containing sequence ID, height mm, classification, decision, confidence/status. Arduino responds with an ACK or error. Explicitly distinguish `ELIGIBLE` classification from a separate `HARVEST` actuator request. Do not rely on Python's Arduino Serial Monitor being open concurrently on the same port.
- **LCD:** Arduino displays rounded measured height, health/unknown, and decision, with an indication when disconnected or uncalibrated. The exact library/pinout depends on the eventual LCD module.
- **Actuators:** In V1, provide clearly isolated functions and optional explicit demonstration commands, but use a **safe disabled-by-default hardware mode**. Do not assume motor models, drivers, pin assignments, positions, timings, or a physically working gripper. Never simulate successful harvesting on hardware.

## 7. Development and validation

- Machine: **macOS Apple Silicon (M1)**. Use **`uv`** for Python/interpreter/dependency management and lock file. Prefer Python 3.12 unless a dependency requires an adjustment. Use OpenCV, NumPy, PySerial, and a lightweight desktop UI framework such as PySide6.
- Keep all laptop code, Arduino sketch(es), calibration documents, tests, and user instructions in one Git repository. Clean, readable, typed Python; concise modules; no unnecessary frameworks or abstract interfaces.
- Include a **simulation/offline mode** using synthetic frames or checked-in test fixtures, so GUI and decision-flow tests work with no webcam or Arduino.
- Maintain tests for threshold boundary (`80.0` rejects, `82.5` potentially eligible), marker coordinate mapping, zero = table +37 mm, malformed serial data, camera-loss behavior, and no-actuation safety.
- Expose what was **verified on real hardware** versus what was developed with mocks. The coding agent cannot claim physical measurement accuracy without actual photos and validation data.

## 8. Open questions to measure on the actual hardware

1. Physical C270 camera-to-stem distance and its variation across the rail/positions; field of view and sharpness at the selected distance.
2. True resolution/frame rate, exposure and white-balance controls supported by macOS AVFoundation for this particular webcam.
3. Actual LCD model, voltage, interface (I²C or parallel), address, wiring and suitable library.
4. Motor/servo model(s), power budget, drivers and pins — required before real actuator control.
5. Reliable segmentation of black PLA against the real competition background; feasibility of backdrop during each attempt.
6. Whether the competition allows calibration before the five-minute timer starts and how the placement fits within one-minute mounting procedure.
7. Whether any color sorting beyond binary healthy-black/non-black remains required in final judging.
8. Physical marker and reference measurements after printing/gluing/cutting; black PLA swatch actual position.

## 9. Expected repository outputs for V1

- `README.md` with quick start, macOS camera permission troubleshooting, hardware and software architecture, calibration procedure, decision flow, Arduino wiring/status, code layout, verification and limitations.
- `pyproject.toml`, `.python-version`, committed `uv.lock` and `.gitignore`.
- `src/` Python application and clear command to launch GUI (`uv run ...`).
- `arduino/` sketch and serial protocol document.
- `tests/` with offline deterministic tests and synthetic fixtures.
- `docs/PROJECT_SPEC.md` (this document) and the original calibration PDF preserved in the repository.

**Priority:** Reliable, honest, inspectable measurements and a safe manual test workflow over aggressive automation. V1 should be useful immediately on an M1 Mac, while leaving clean extension points for motors and bundling.
