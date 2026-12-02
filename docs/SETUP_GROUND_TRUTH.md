# Setup ground truth

What is physically built and wired on the robot. This is the reference the firmware and
software should match.

> **Status:** LED pin mapping **verified on hardware 2026-11-26** with
> `arduino/led_test/`. Items under [Not yet recorded](#not-yet-recorded) are still open.

## Status LEDs

Two RGB LEDs on the Arduino Uno, one digital pin per colour channel.

### LED 1: bottom LED, shows **colour** result

| Channel | Position on LED | Wire colour | Uno pin |
| --- | --- | --- | --- |
| Red | bottom | white | D2 |
| Green | middle | green | D3 |
| Blue | top | purple | D4 |

### LED 2: top LED, shows **height** result

| Channel | Position on LED | Wire colour | Uno pin |
| --- | --- | --- | --- |
| Red | bottom | grey | D5 |
| Green | middle | yellow | D6 |
| Blue | top | purple | D7 |

**Watch out:** both blue channels use a purple wire (D4 and D7). Trace each one to its
LED before trusting it.

**Meaning** (decided 2026-11-26; always red or green once a spear is judged, blue unused):

| LED | Green | Red |
| --- | --- | --- |
| LED 2, top (height) | taller than 80 mm | 80 mm or shorter |
| LED 1, bottom (colour) | black | any other colour |

Exactly 80.0 mm is red, following the competition rule "strictly longer than 80 mm".

**Polarity:** pin HIGH = channel on (each pin lit a single colour in the test).

## Verification

Each pin driven HIGH one at a time with `arduino/led_test/led_test.ino`.

| Pin | Expected | Observed | OK? |
| --- | --- | --- | --- |
| D2 | LED 1 (bottom) red | as expected | ☑ |
| D3 | LED 1 (bottom) green | as expected | ☑ |
| D4 | LED 1 (bottom) blue | as expected | ☑ |
| D5 | LED 2 (top) red | as expected | ☑ |
| D6 | LED 2 (top) green | as expected | ☑ |
| D7 | LED 2 (top) blue | as expected | ☑ |

## Motors (servo positions)

Three MG995 servos on an external 5-6 V supply, ground shared with the Uno. Pins were
verified on the robot on 2026-11-26 by moving one servo at a time: the range test
sketch labels them the other way round (swing 12, gripper 11), which is wrong for
this wiring. Angles are as reported by the team.

### Motor 1: swing, pin D11

| Command | Position |
| --- | --- |
| 0 | **Rest / start.** Swung towards the camera |
| 98 | Aligned with the asparagus (measured at one spear position) |
| 180 | **Release.** Swung away from the camera, perpendicular to the rail |

### Motor 2: gripper, pin D12

| Command | Position |
| --- | --- |
| 10 | Fully open |
| 172 | Closed on a 9 mm spear (tested grip) |
| 180 | Fully closed (not used: stalls against a spear) |

### Motor 3: buncher, pin D10 (added 2026-12-02, not yet tested)

Same servo model as the other two. Angles are placeholders until tested on the robot
from the Testing tab; the firmware powers it up at 0.

| Command | Position |
| --- | --- |
| 0 | Rest (placeholder) |
| 90 | Bunch (placeholder) |

### Pick sequence

From rest (swing 0, gripper open at 10):

1. Swing to 98 (at the spear).
2. Close the gripper to 172.
3. Swing to 180 (away from the camera).
4. Open the gripper to 10 (release).
5. Swing back to 0 (rest).

## Spear and camera

- Spears measure **9 mm** wide on the robot (the spec says 10 mm).
- The camera is mounted rolled 90 degrees: up in the world is right in the image.
- With the gripper at rest the camera sees about 100 mm of width and spear heights of
  roughly 45-235 mm (estimated from one frame on 2026-11-26). The base junction and the
  tabletop are out of view.
- Calibration board: `docs/calibration/ME320_Calibration_Board_v2_A4.pdf`.

## Not yet recorded

- Whether 98 (aligned) is the same for every spear position along the rail.
- LED resistor values, and where the common leg is connected.
