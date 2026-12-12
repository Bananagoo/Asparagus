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
from me320_sensing.serial_link import LinkError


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
    field: str = ""  # the HarvestSettings field holding the angle, if there is one


@dataclass(frozen=True)
class RoutineMove:
    """One move of the detect-and-pick cycle. The steps sent to the arm and the Run
    tab's routine editor are both built from the tables below, so they cannot drift."""

    number: str  # as shown in the editor
    servo: str
    field: str  # HarvestSettings field holding the angle
    settle: str | None  # HarvestSettings field holding the pause after it; None: no pause
    what: str  # log text
    description: str  # editor text


SPEED_FIELDS = {"SWING": "swing_ms_per_deg", "GRIP": "grip_ms_per_deg", "BUNCH": "bunch_ms_per_deg"}
_SWING, _CLOSE, _OPEN = "settle_after_swing_s", "settle_after_close_s", "settle_after_open_s"

# Where Arm enabled puts each limp motor. Not sent as moves (HOLD), so no settle.
START_POSE = (
    RoutineMove("Start", "SWING", "swing_wait_deg", None, "start pose", "Start pose: swing"),
    RoutineMove("Start", "GRIP", "grip_start_deg", None, "start pose", "Start pose: gripper"),
)
# Before measuring: swing to rest so the arm is out of the camera's picture. The settle
# gives the swing time to really get there (DONE can come early) before the still-wait.
CLEAR_VIEW = (
    RoutineMove(
        "0",
        "SWING",
        "swing_rest_deg",
        _SWING,
        "swing out of the camera's view",
        "Swing out of view before measuring",
    ),
)
# One pick (agreed 2026-12-12), from the swing at rest to the wait pose. It ends with
# the gripper at the release angle, not closed: the next pick opens it.
PICK = (
    RoutineMove(
        "1",
        "SWING",
        "swing_approach_deg",
        _SWING,
        "in front of the spear",
        "Swing in front of the spear",
    ),
    RoutineMove("2", "GRIP", "grip_open_deg", _OPEN, "open the gripper", "Open the gripper"),
    RoutineMove(
        "3", "SWING", "swing_spear_deg", _SWING, "onto the spear", "Advance onto the spear"
    ),
    RoutineMove("4", "GRIP", "grip_closed_deg", _CLOSE, "close the gripper", "Close the gripper"),
    RoutineMove("5", "SWING", "swing_shake_out_deg", _SWING, "pull away", "Pull away"),
    RoutineMove(
        "6",
        "SWING",
        "swing_shake_back_deg",
        _SWING,
        "swing back (shake loose)",
        "Swing back, shakes a stuck spear loose",
    ),
    RoutineMove("7", "SWING", "swing_release_deg", _SWING, "swing to release", "Swing to release"),
    RoutineMove(
        "8", "GRIP", "grip_release_deg", _OPEN, "open: drop the spear", "Open to drop the spear"
    ),
    RoutineMove("9", "SWING", "swing_wait_deg", None, "back to the wait pose", "Back to wait"),
)
# After a spear that is not picked: the same move as the pick's last step.
WAIT_POSE = (PICK[-1],)
# Every row of the routine editor, in the order the arm does them.
ROUTINE = START_POSE + CLEAR_VIEW + PICK


def _steps(hs: HarvestSettings, moves: tuple[RoutineMove, ...]) -> list[Step]:
    return [
        Step(
            m.servo,
            getattr(hs, m.field),
            getattr(hs, SPEED_FIELDS[m.servo]),
            getattr(hs, m.settle) if m.settle else 0.0,
            m.what,
            m.field,
        )
        for m in moves
    ]


def clear_view_steps(hs: HarvestSettings) -> list[Step]:
    """Before measuring: swing to rest so the arm is out of the camera's picture."""
    return _steps(hs, CLEAR_VIEW)


def wait_pose_steps(hs: HarvestSettings) -> list[Step]:
    """After a spear that is not picked: swing back to the wait pose."""
    return _steps(hs, WAIT_POSE)


def pick_steps(hs: HarvestSettings) -> list[Step]:
    """One pick (agreed 2026-12-12), from the swing at rest to the wait pose."""
    return _steps(hs, PICK)


def _ramp(start: int, target: int, step: int) -> list[int]:
    """Angles after `start` up to and including `target`, `step` apart. The last
    increment is shorter when the distance is not a multiple of the step."""
    if start == target:
        return []
    if step <= 0:
        return [target]
    sign = 1 if target > start else -1
    return [*range(start + sign * step, target, sign * step), target]


def bunch_steps(hs: HarvestSettings) -> tuple[list[Step], list[Step]]:
    """The bunch routine (team, 2026-12-12) as (opening steps, closing steps): rest up
    to open in small increments, then back down the same way. Small steps with a
    pause keep the bunch from being flung."""
    rate, pause = hs.bunch_ms_per_deg, hs.bunch_step_pause_s
    up = _ramp(hs.bunch_rest_deg, hs.bunch_open_deg, hs.bunch_step_deg)
    down = _ramp(hs.bunch_open_deg, hs.bunch_rest_deg, hs.bunch_step_deg)
    return (
        [Step("BUNCH", a, rate, pause, "bunch: opening") for a in up],
        [Step("BUNCH", a, rate, pause, "bunch: back to rest") for a in down],
    )


def run_steps(
    link,
    steps: list[Step],
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> float:
    """Send `steps` through `link` (an ArduinoLink). Returns the seconds it took.

    Each move waits for the firmware's DONE. A refused, stopped or unfinished move
    raises LinkError and the remaining moves are not sent: the arm stays where it is.
    `stopped` is checked before each move, because a STOP that lands during a pause
    between moves stops nothing on the Arduino.
    """
    t0 = time.perf_counter()
    for step in steps:
        if stopped is not None and stopped():
            raise LinkError("stopped by the operator: the remaining moves were not sent")
        if log:
            log(f"Arm: {step.what} ({step.servo} -> {step.angle})")
        link.move_servo(step.servo, step.angle, step.ms_per_deg)
        if step.settle_s > 0:
            sleep(step.settle_s)
    return time.perf_counter() - t0


def run_bunch(
    link,
    hs: HarvestSettings,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> float:
    """Open the buncher in steps, hold it open, step back to rest (see run_steps).
    Returns the seconds it took."""
    t0 = time.perf_counter()
    up, down = bunch_steps(hs)
    run_steps(link, up, sleep, log, stopped)
    if stopped is not None and stopped():
        raise LinkError("stopped by the operator: the remaining moves were not sent")
    sleep(hs.bunch_hold_s)
    run_steps(link, down, sleep, log, stopped)
    return time.perf_counter() - t0


def run_led_test(link, sleep: Callable[[float], None] = time.sleep, hold_s: float = 0.6) -> None:
    """Both LEDs red, green, blue, then off: a quick check of every channel."""
    for colour in ("R", "G", "B"):
        link.set_leds(colour, colour)
        sleep(hold_s)
    link.set_leds("OFF", "OFF")


def run_pick(
    link,
    hs: HarvestSettings,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> float:
    """Run one pick (see run_steps). Returns the seconds the pick took."""
    return run_steps(link, pick_steps(hs), sleep, log, stopped)


def clear_view(
    link,
    hs: HarvestSettings,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> float:
    """Swing the arm out of the picture before measuring (see run_steps)."""
    return run_steps(link, clear_view_steps(hs), sleep, log, stopped)


def return_to_wait(
    link,
    hs: HarvestSettings,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    stopped: Callable[[], bool] | None = None,
) -> float:
    """Swing back to the wait pose when the spear is not picked (see run_steps)."""
    return run_steps(link, wait_pose_steps(hs), sleep, log, stopped)
