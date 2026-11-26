"""What the laptop tells the Arduino after a detection: LED colours and the pick.

The Arduino only sets LEDs and moves servos to the angles it is given. The verdicts
and the order of moves live here, so they can be changed without re-flashing.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from me320_sensing.config import HARVEST_THRESHOLD_MM, HarvestSettings
from me320_sensing.detection import SpearAnalysis
from me320_sensing.models import ColorClass


@dataclass(frozen=True)
class Verdict:
    """The two yes/no answers shown on the LEDs. There is no "unsure": once a spear
    is found each LED is red or green, from the best estimate."""

    spear_found: bool
    height_ok: bool  # strictly taller than the threshold
    color_ok: bool  # classified black

    @property
    def top_led(self) -> str:  # height
        return "OFF" if not self.spear_found else ("G" if self.height_ok else "R")

    @property
    def bottom_led(self) -> str:  # colour
        return "OFF" if not self.spear_found else ("G" if self.color_ok else "R")

    @property
    def harvest(self) -> bool:
        return self.spear_found and self.height_ok and self.color_ok


def verdict(analysis: SpearAnalysis, threshold_mm: float = HARVEST_THRESHOLD_MM) -> Verdict:
    if analysis.height is None:
        return Verdict(False, False, False)
    return Verdict(
        spear_found=True,
        height_ok=analysis.height.height_mm > threshold_mm,
        color_ok=analysis.color.color is ColorClass.BLACK,
    )


def alignment(slot_offset_mm: float | None, tolerance_mm: float) -> tuple[str, bool]:
    """(text, aligned) for the spear's position against the slot the gripper closes on.

    Guidance only: a spear is measured and judged wherever it stands in the view.
    """
    if slot_offset_mm is None:
        return "", True
    off = abs(slot_offset_mm)
    if off <= tolerance_mm:
        return f"In the slot ✓ ({off:.1f} mm off)", True
    side = "right" if slot_offset_mm > 0 else "left"
    return f"⚠ {off:.1f} mm {side} of the slot: the gripper may miss", False


@dataclass(frozen=True)
class Step:
    servo: str
    angle: int
    ms_per_deg: int
    settle_s: float  # pause after the firmware reports arrival, before the next move
    what: str


def pick_steps(hs: HarvestSettings) -> list[Step]:
    """One pick, starting and ending at rest (swing at rest angle, gripper open)."""
    swing, grip = hs.swing_ms_per_deg, hs.grip_ms_per_deg
    return [
        Step("SWING", hs.swing_spear_deg, swing, hs.settle_after_swing_s, "swing to the spear"),
        Step("GRIP", hs.grip_closed_deg, grip, hs.settle_after_close_s, "close the gripper"),
        Step("SWING", hs.swing_release_deg, swing, hs.settle_after_swing_s, "swing to release"),
        Step("GRIP", hs.grip_open_deg, grip, hs.settle_after_open_s, "open the gripper"),
        Step("SWING", hs.swing_rest_deg, swing, 0.0, "return to rest"),
    ]


def run_pick(
    link,
    hs: HarvestSettings,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
) -> float:
    """Run one pick through `link` (an ArduinoLink). Returns the seconds it took.

    Each move waits for the firmware's DONE. A refused, stopped or unfinished move
    raises LinkError and the remaining moves are not sent: the arm stays where it is.
    """
    t0 = time.perf_counter()
    for step in pick_steps(hs):
        if log:
            log(f"Pick: {step.what} ({step.servo} -> {step.angle})")
        link.move_servo(step.servo, step.angle, step.ms_per_deg)
        if step.settle_s > 0:
            sleep(step.settle_s)
    return time.perf_counter() - t0
