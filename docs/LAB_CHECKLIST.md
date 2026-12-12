# Lab checklist: first session on the robot

Work through it in order. Each step says what to look for and what to do if it fails.
Keep a finger near **Esc** (STOP ARM) whenever a motor is powered. Background:
[`../README.md`](../README.md).

## 0. Before leaving

- [ ] Mat printed at 100 % on matte paper; the 50 mm bar measures 50.0 mm; cut on the
      dashed line. *Not 50.0 mm: reprint with "actual size".*
- [ ] PLA chips for the colour boxes (black at least, matte), and glue.
- [ ] Black spears of **80.0 mm** and **82.5 mm**, one spear of each other colour, a ruler.
- [ ] On the lab laptop: delete `calibration_data/settings.json` or check it, so old saved
      angles do not override the new defaults. *Keep a copy if it holds angles you trust.*

## 1. Power and wiring

- [ ] Servo supply on; **5-6 V** measured at a servo connector.
- [ ] Servo supply ground connected to the Uno's ground.
- *Motors dead later on: come back here first (on 2026-12-11 this was the cause).*

## 2. Start, connect, LEDs

- [ ] `uv run me320-sensing --rotate 90` (add `--camera N` if the wrong camera opens).
- [ ] Setup tab: **Connect camera**: the picture is upright. *Not upright: Rotate camera 90°
      until it is.*
- [ ] **Connect Arduino**: the pill says **Arduino: OK**. *Not found: USB cable, close the
      Arduino IDE serial monitor, or choose the port in Advanced → Arduino.*
- [ ] Testing tab → **LED test**: both LEDs red, green, blue, then off. *A wrong colour:
      check the wires against the pin table in the README.*

## 3. Mat

- [ ] Mount the mat level behind the spear position; the spear stands inside the grey
      zone and reaches the bottom of the mat.
- [ ] **Find mat**: **6/6 markers**. *Fewer: uncover the markers, improve focus and
      lighting, then Find mat again.*
- [ ] **Adjust rectangle…** if it misses part of the mat or includes hands or the arm.
- [ ] The picture is sharp and the white paper is not blown out to pure white. *Blown
      out: dim or move the light.*

## 4. Line check (height)

- [ ] An **80.0 mm** black spear with its tip touching the line reads **REJECT**, red top
      (height) LED.
- [ ] An **82.5 mm** black spear reads **ELIGIBLE**.
- [ ] 10 readings (Testing tab, Space) of each spear at **left, centre and right** of the
      grey zone. Write the heights down. The two groups should be about **2.5 mm apart**.
- [ ] If both groups are off by the same amount: stand the **80.0 mm** black spear at
      the centre of the grey zone, check **Known spear height** says 80.0 (Setup tab) and
      press **Zero on this spear**. The line nudge is set for you. Repeat a few readings
      of both spears. *Groups not 2.5 mm apart, or scattered by more than about 1 mm:
      note it, do not pick yet.*
- [ ] Measure with a ruler: camera lens to the spear, and camera lens to the mat. Divide
      mat distance by spear distance and type it into **Mat magnification** (Setup tab),
      then press **Zero on this spear** again. *This stops glare on the side of a spear
      from changing the height reading. Leave it at 0 only if the distances cannot be
      measured.*

## 5. Colour check

- [ ] Each colour once: **only black** gives a **green bottom (colour) LED**.
- [ ] 20 readings of a black spear under the normal lights. Count the UNKNOWNs and note
      each reason (shown under the result). *Many UNKNOWNs: glare, the black chip, or
      lighting; see the README's troubleshooting table.*

## 6. Shadow check

- [ ] Cast a shadow just above the tip of an 80 mm spear: it must **not** read above
      **81.25 mm**. *If it does: note it; avoid hard light from that side.*

## 7. Motors, one at a time (Testing tab)

For each of swing, gripper, buncher:

- [ ] Type the angle the motor is **sitting at**, then **Power on here**: it must not jump.
- [ ] Nudge **+1°** and **-1°**. Check the caption: gripper **+ closes**, swing **+ goes
      towards the spear**, buncher **+ releases**. *Caption wrong: note which, do not
      change the angles yet.*

## 8. Arm enabled and the routine (hands clear)

- [ ] Press **All motors off (limp)** first: a motor still powered from step 7 stays where
      it is when Arm enabled is ticked.
- [ ] Tick **Arm enabled**: swing goes to **140**, gripper to **170** (at full speed).
      *A motor goes somewhere else: STOP ARM, untick, note it.*
- [ ] Run tab → Pick routine: press each row's **Go**, slowly, in order. Adjust any angle
      in its box (saved by itself).

## 9. One full pick

- [ ] A tall black spear in place, Run tab, **DETECT & PICK (Space)**, finger on **Esc**.
      Swing out, measure, LEDs green, pick, drop, back to 140.

## 10. BUNCH

- [ ] **BUNCH**: buncher opens to 60 in steps, holds 3 s, comes back to 0.

## 11. Timed run

- [ ] Run tab line says **✓ Ready**. **Start run**, a few spears, **Stop run**. The table
      and `logs/runs/` hold every spear.

## Notes

| Item | Value |
| --- | --- |
| Date | |
| Camera to mat distance (mm) | |
| Camera to spear distance (mm) | |
| 80.0 mm readings: left / centre / right | |
| 82.5 mm readings: left / centre / right | |
| Line nudge set (mm) | |
| Black spear: UNKNOWNs out of 20, reasons | |
| Angles changed (setting: old → new) | |
| Wrong direction captions | |
| Anything that failed | |
