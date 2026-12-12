"""LED verdicts and the pick sequence, against the SIMULATED Arduino (no hardware)."""

import pytest

from me320_sensing.arduino_sim import SimulatedSerial
from me320_sensing.config import HarvestSettings, SerialSettings
from me320_sensing.detection import SpearAnalysis
from me320_sensing.harvest import (
    clear_view,
    clear_view_steps,
    pick_steps,
    return_to_wait,
    run_pick,
    verdict,
    wait_pose_steps,
)
from me320_sensing.models import (
    ColorClass,
    ColorEstimate,
    Decision,
    DecisionResult,
    HeightEstimate,
)
from me320_sensing.serial_link import ArduinoLink, LinkError

FAST = SerialSettings(ready_timeout_s=0.3, ack_timeout_s=0.2)


def analysis(height_mm: float | None, color: ColorClass) -> SpearAnalysis:
    height = None if height_mm is None else HeightEstimate(height_mm, 2.5, 0.9)
    decision = DecisionResult(Decision.UNKNOWN, ("test",))
    return SpearAnalysis(decision, height, ColorEstimate(color, 0.9))


@pytest.mark.parametrize(
    ("height_mm", "color", "top", "bottom", "harvest"),
    [
        (92.5, ColorClass.BLACK, "G", "G", True),
        (80.1, ColorClass.BLACK, "G", "G", True),
        (80.0, ColorClass.BLACK, "R", "G", False),  # strictly longer than 80 mm
        (77.5, ColorClass.BLACK, "R", "G", False),
        (92.5, ColorClass.NON_BLACK, "G", "R", False),
        (92.5, ColorClass.UNKNOWN, "G", "R", False),  # not confirmed black: red
        (60.0, ColorClass.NON_BLACK, "R", "R", False),
    ],
)
def test_led_verdicts(height_mm, color, top, bottom, harvest):
    v = verdict(analysis(height_mm, color))
    assert v.spear_found
    assert (v.top_led, v.bottom_led) == (top, bottom)
    assert v.harvest is harvest


def test_no_spear_turns_both_leds_off_and_never_harvests():
    v = verdict(analysis(None, ColorClass.UNKNOWN))
    assert not v.spear_found
    assert (v.top_led, v.bottom_led) == ("OFF", "OFF")
    assert v.harvest is False


# The pick agreed with the team on 2026-12-12 (docs/SETUP_GROUND_TRUTH.md).
AGREED_PICK = [
    ("SWING", 140),  # in front of the spear
    ("GRIP", 120),  # open
    ("SWING", 163),  # onto the spear
    ("GRIP", 170),  # close
    ("SWING", 100),  # pull away
    ("SWING", 150),  # swing back: shakes a stuck spear loose
    ("SWING", 50),  # release position
    ("GRIP", 140),  # open: drop the spear
    ("SWING", 140),  # wait for the next spear
]
# Which settings field holds the angle of each pick step, in order.
PICK_FIELDS = [
    "swing_approach_deg",
    "grip_open_deg",
    "swing_spear_deg",
    "grip_closed_deg",
    "swing_shake_out_deg",
    "swing_shake_back_deg",
    "swing_release_deg",
    "grip_release_deg",
    "swing_wait_deg",
]


def test_pick_steps_follow_the_agreed_sequence():
    steps = [(s.servo, s.angle) for s in pick_steps(HarvestSettings())]
    assert steps == AGREED_PICK


def test_start_pose_and_clear_view_defaults():
    hs = HarvestSettings()
    assert (hs.swing_wait_deg, hs.grip_start_deg, hs.bunch_rest_deg) == (140, 170, 0)
    assert [(s.servo, s.angle) for s in clear_view_steps(hs)] == [("SWING", 0)]
    assert [(s.servo, s.angle) for s in wait_pose_steps(hs)] == [("SWING", 140)]


@pytest.mark.parametrize("index", range(len(PICK_FIELDS)))
def test_each_pick_step_follows_only_its_own_setting(index):
    field = PICK_FIELDS[index]
    hs = HarvestSettings(**{field: 7})
    angles = [s.angle for s in pick_steps(hs)]
    expected = [angle for _servo, angle in AGREED_PICK]
    expected[index] = 7
    assert angles == expected


def test_clear_view_and_wait_pose_follow_their_settings():
    hs = HarvestSettings(swing_rest_deg=5, swing_wait_deg=135)
    assert [s.angle for s in clear_view_steps(hs)] == [5]
    assert [s.angle for s in wait_pose_steps(hs)] == [135]
    assert [s.angle for s in pick_steps(hs)][-1] == 135  # the pick ends in the wait pose


def test_pick_steps_settle_after_each_kind_of_move():
    hs = HarvestSettings(
        settle_after_swing_s=0.11, settle_after_close_s=0.22, settle_after_open_s=0.33
    )
    assert [s.settle_s for s in pick_steps(hs)] == [
        0.11,  # swing in front of the spear
        0.33,  # open
        0.11,  # onto the spear
        0.22,  # close
        0.11,
        0.11,
        0.11,
        0.33,  # open: drop
        0.0,  # last move: nothing follows
    ]


def enabled_link():
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = ArduinoLink(FAST, None, lambda *_: serial_obj)
    link.open("fake")
    link.enable_actuators(True)
    return link, serial_obj.firmware


def test_run_pick_sends_every_move_and_ends_in_the_wait_pose():
    link, firmware = enabled_link()
    pauses = []
    seconds = run_pick(link, HarvestSettings(), sleep=pauses.append)
    assert [(name, angle) for name, angle, _rate in firmware.moves] == AGREED_PICK
    assert firmware.servo == {"SWING": 140, "GRIP": 140, "BUNCH": 0}
    assert seconds >= 0
    assert all(p > 0 for p in pauses) and sum(pauses) < 2.0  # no long built-in waits


def test_run_pick_uses_the_configured_angles_and_speeds():
    link, firmware = enabled_link()
    hs = HarvestSettings(swing_spear_deg=95, grip_closed_deg=168, swing_ms_per_deg=7)
    run_pick(link, hs, sleep=lambda _s: None)
    assert firmware.moves[2] == ("SWING", 95, 7)
    assert firmware.moves[3][:2] == ("GRIP", 168)
    assert firmware.moves[3][2] == hs.grip_ms_per_deg


def test_clear_view_and_return_to_wait_send_one_swing_each():
    link, firmware = enabled_link()
    clear_view(link, HarvestSettings(), sleep=lambda _s: None)
    return_to_wait(link, HarvestSettings(), sleep=lambda _s: None)
    hs = HarvestSettings()
    assert firmware.moves == [
        ("SWING", 0, hs.swing_ms_per_deg),
        ("SWING", 140, hs.swing_ms_per_deg),
    ]
    assert firmware.servo["GRIP"] == 10  # the gripper is not moved


def test_run_pick_stops_at_the_first_refused_move():
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = ArduinoLink(FAST, None, lambda *_: serial_obj)
    link.open("fake")  # not enabled
    with pytest.raises(LinkError, match="ACTUATORS_DISABLED"):
        run_pick(link, HarvestSettings(), sleep=lambda _s: None)
    assert serial_obj.firmware.moves == []


def test_run_pick_sends_nothing_after_a_refused_move_part_way():
    # Only the swing is powered: the first gripper move (step 2) is refused.
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = ArduinoLink(FAST, None, lambda *_: serial_obj)
    link.open("fake")
    link.hold_servo("SWING", 140)
    with pytest.raises(LinkError, match="ACTUATORS_DISABLED"):
        run_pick(link, HarvestSettings(), sleep=lambda _s: None)
    assert [m[:2] for m in serial_obj.firmware.moves] == [("SWING", 140)]


# ---- slot alignment: guidance for the gripper, never part of the verdict


def test_alignment_text_says_which_way_the_spear_is_off():
    from me320_sensing.harvest import alignment

    assert alignment(None, 2.0) == ("", True)  # no slot on this board
    assert alignment(0.8, 2.0) == ("In the slot ✓ (0.8 mm off)", True)
    assert alignment(-1.9, 2.0) == ("In the slot ✓ (1.9 mm off)", True)
    text, ok = alignment(8.2, 2.0)
    assert not ok and "8.2 mm right of the slot" in text
    text, ok = alignment(-25.0, 2.0)
    assert not ok and "25.0 mm left of the slot" in text


# ---- the routine editor's table: every move the arm makes has a row


def test_every_step_of_the_cycle_has_a_row_in_the_routine_editor():
    from me320_sensing.harvest import ROUTINE

    rows = {(m.servo, m.field) for m in ROUTINE}
    hs = HarvestSettings()
    for steps in (clear_view_steps(hs), pick_steps(hs), wait_pose_steps(hs)):
        for step in steps:
            assert (step.servo, step.field) in rows
            assert step.angle == getattr(hs, step.field)
    # Rows in the order the arm does them: start pose, 0 (clear the view), 1-9.
    assert [m.number for m in ROUTINE] == ["Start", "Start", *map(str, range(10))]


# ---- bunch routine (team, 2026-12-12)

BUNCH_UP = [10, 20, 30, 40, 50, 60]
BUNCH_DOWN = [50, 40, 30, 20, 10, 0]


def test_bunch_defaults():
    hs = HarvestSettings()
    assert (hs.bunch_rest_deg, hs.bunch_open_deg, hs.bunch_step_deg) == (0, 60, 10)
    assert (hs.bunch_step_pause_s, hs.bunch_hold_s) == (0.2, 3.0)


def test_bunch_steps_up_holds_and_steps_back_down():
    from me320_sensing.harvest import run_bunch

    link, firmware = enabled_link()
    pauses = []
    run_bunch(link, HarvestSettings(), sleep=pauses.append)
    hs = HarvestSettings()
    assert firmware.moves == [("BUNCH", a, hs.bunch_ms_per_deg) for a in BUNCH_UP + BUNCH_DOWN]
    assert pauses == [0.2] * 6 + [3.0] + [0.2] * 6
    assert firmware.servo["BUNCH"] == 0
    assert firmware.servo["SWING"] == 0 and firmware.servo["GRIP"] == 10  # not moved


def test_bunch_with_a_step_that_does_not_divide_the_range_lands_exactly():
    from me320_sensing.harvest import bunch_steps

    up, down = bunch_steps(HarvestSettings(bunch_step_deg=25))
    assert [s.angle for s in up] == [25, 50, 60]
    assert [s.angle for s in down] == [35, 10, 0]


def test_a_stop_part_way_through_the_bunch_sends_nothing_more():
    from me320_sensing.harvest import run_bunch

    link, firmware = enabled_link()
    with pytest.raises(LinkError, match="stopped"):
        run_bunch(
            link, HarvestSettings(), sleep=lambda _s: None, stopped=lambda: len(firmware.moves) >= 3
        )
    assert [m[1] for m in firmware.moves] == [10, 20, 30]


def test_a_stop_during_the_hold_sends_nothing_more():
    from me320_sensing.harvest import run_bunch

    link, firmware = enabled_link()
    stop = []

    def sleep(seconds):
        if seconds == 3.0:
            stop.append(True)  # STOP ARM pressed while the bunch is held open

    with pytest.raises(LinkError, match="stopped"):
        run_bunch(link, HarvestSettings(), sleep=sleep, stopped=lambda: bool(stop))
    assert [m[1] for m in firmware.moves] == BUNCH_UP


def test_led_test_lights_red_green_blue_then_off():
    from me320_sensing.harvest import run_led_test

    link, firmware = enabled_link()
    sent = []
    handle = firmware.handle_line
    firmware.handle_line = lambda line: (sent.append(line), handle(line))[1]
    pauses = []
    run_led_test(link, sleep=pauses.append)
    leds = [line.split(",", 2)[2] for line in sent if line.startswith("LEDS,")]
    assert leds == ["R,R", "G,G", "B,B", "OFF,OFF"]
    assert pauses == [0.6, 0.6, 0.6]
    assert firmware.leds == ("OFF", "OFF")


# ------------------------------------------------ STOP during a pause (2026-12-12)


def test_a_stop_during_a_pause_of_the_pick_sends_no_later_move():
    """The firmware has nothing to stop while the laptop is pausing between two moves,
    so the pick itself must give up: every later move stays unsent."""
    link, firmware = enabled_link()
    stop = {"pressed": False}

    def pause(_seconds):
        if len(firmware.moves) == 4:  # the pause after the gripper closes
            stop["pressed"] = True

    with pytest.raises(LinkError, match="stopped by the operator"):
        run_pick(link, HarvestSettings(), sleep=pause, stopped=lambda: stop["pressed"])
    assert len(firmware.moves) == 4


@pytest.mark.parametrize("routine", [clear_view, return_to_wait])
def test_a_stop_before_the_swing_keeps_the_arm_where_it_is(routine):
    link, firmware = enabled_link()
    with pytest.raises(LinkError, match="stopped by the operator"):
        routine(link, HarvestSettings(), sleep=lambda _s: None, stopped=lambda: True)
    assert firmware.moves == []
