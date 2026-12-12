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
this wiring.

The swing and gripper angles below are the pick routine of **2026-12-12**, as reported
by the team; **not yet re-verified by this software on the robot**. They replace the
2026-11-26 angles (swing 0 / 98 / 180, gripper 10 / 172). Each angle is its own
setting (Run tab → Pick routine, or Advanced → Parameters → Arm); the setting
name is given in brackets.

### Motor 1: swing, pin D11

| Command | Position |
| --- | --- |
| 0 | **Rest.** Out of the camera's view; swung here before measuring (`swing_rest_deg`) |
| 50 | **Release.** Where the spear is dropped (`swing_release_deg`) |
| 100 | Pulled away from the spear after gripping (`swing_shake_out_deg`) |
| 140 | **Start / wait.** Also in front of the spear (`swing_wait_deg`, `swing_approach_deg`) |
| 150 | Swung back after pulling away: shakes a stuck spear loose (`swing_shake_back_deg`) |
| 163 | Advanced onto the spear (`swing_spear_deg`) |

### Motor 2: gripper, pin D12

| Command | Position |
| --- | --- |
| 120 | Open, ready to grip (`grip_open_deg`) |
| 140 | Open to drop the spear; left here after a pick (`grip_release_deg`) |
| 170 | **Start.** Closed; also closed on the spear (`grip_start_deg`, `grip_closed_deg`) |
| 180 | Fully closed (not used: stalls against a spear; reported 2026-11-26) |

### Motor 3: buncher, pin D10 (added 2026-12-02)

Same servo model as the other two. The firmware powers it up at 0. The angle goes **up
to release** the bunch. The routine below is as reported by the team on **2026-12-12**;
**not yet verified by this software on the robot**.

| Command | Position |
| --- | --- |
| 0 | **Rest.** Holds the bunch (`bunch_rest_deg`) |
| 60 | **Open.** Releases the bunch (`bunch_open_deg`) |

**BUNCH** (Run tab, and the Testing tab's buncher row) runs:

1. From 0 up to 60 in 10° steps (`bunch_step_deg`), pausing 0.2 s after each step
   (`bunch_step_pause_s`).
2. Hold at 60 for 3 s (`bunch_hold_s`).
3. Back down to 0 in the same 10° steps and pauses.

If the step does not divide the range, the last step is shorter and still lands exactly
on the target. The buncher must be powered; the arm is held busy throughout, and
**STOP ARM** (Esc) stops it with the remaining steps not sent.

### Detect and pick (2026-12-12)

Start / wait pose: swing 140, gripper 170 (closed), buncher 0. Ticking **Arm enabled**
powers each limp motor straight into this pose (a motor already powered stays where it
is). The operator aligns the robot and presses detect on the Run tab.

1. Swing to 0, out of the camera's view. The gripper does not move.
2. Measure (the image must be still first), light the LEDs, decide.
3. Not picked: swing back to 140 (wait).

   Picked:

   1. Swing to 140 (in front of the spear).
   2. Open the gripper to 120.
   3. Swing to 163 (onto the spear).
   4. Close the gripper to 170.
   5. Swing to 100 (pull away).
   6. Swing to 150 (swing back: shakes a stuck spear loose).
   7. Swing to 50 (release position).
   8. Open the gripper to 140 (drop the spear).
   9. Swing to 140 (wait for the next spear).

   It ends at swing 140, gripper 140: the gripper is left at 140 on purpose, as the next
   pick opens it to 120 anyway.

If the swing out of view fails or is stopped (STOP ARM), nothing is measured or picked
and the arm stays where it is.

## Spear and camera

- Spears measure **9 mm** wide on the robot (the spec says 10 mm).
- The camera is mounted rolled 90 degrees: up in the world is right in the image.
- With the gripper at rest the camera sees about 100 mm of width and spear heights of
  roughly 45-235 mm (estimated from one frame on 2026-11-26). The base junction and the
  tabletop are out of view.
- Calibration mat: `docs/calibration/ME320_Calibration_Mat_A4.pdf`, mounted behind the
  spear for the whole trial so that the tip of an 80 mm spear touches its line. The app
  finds it in every frame (Setup tab → Find mat) and analyses only the rectangle around
  it; nothing else in the picture matters. The older printed boards (`..._Board_A4.pdf`,
  `..._Board_v2_A4.pdf`) are no longer used by the operator screens.
- Pass rule: spears come in 2.5 mm steps; 80.0 mm is rejected and 82.5 mm is the shortest
  picked, so the app compares the measured height with 81.25 mm. Only black spears are
  picked; the top LED shows the height verdict, the bottom LED the colour verdict.

## Software state 2026-12-12

How to run the software: [`../README.md`](../README.md). Steps for the first session on
the robot: [`LAB_CHECKLIST.md`](LAB_CHECKLIST.md).

Not yet run on the robot: the 2026-12-12 pick and bunch routines, the calibration mat
(printed, mounted, measured through the camera) and the direction captions over the
Testing tab's nudge buttons. So far they have run only against simulated camera frames
and a simulated Arduino.

## Not yet recorded

- Whether 163 (onto the spear) is the same for every spear position along the rail.
- LED resistor values, and where the common leg is connected.
