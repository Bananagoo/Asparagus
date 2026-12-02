"""LED verdicts and the pick sequence, against the SIMULATED Arduino (no hardware)."""

import pytest

from me320_sensing.arduino_sim import SimulatedSerial
from me320_sensing.config import HarvestSettings, SerialSettings
from me320_sensing.detection import SpearAnalysis
from me320_sensing.harvest import pick_steps, run_pick, verdict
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


def test_pick_steps_follow_the_agreed_sequence():
    steps = [(s.servo, s.angle) for s in pick_steps(HarvestSettings())]
    assert steps == [
        ("SWING", 98),  # to the spear
        ("GRIP", 172),  # close on it
        ("SWING", 180),  # away from the camera
        ("GRIP", 10),  # release
        ("SWING", 0),  # back to rest
    ]


def enabled_link():
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = ArduinoLink(FAST, None, lambda *_: serial_obj)
    link.open("fake")
    link.enable_actuators(True)
    return link, serial_obj.firmware


def test_run_pick_sends_every_move_and_ends_at_rest():
    link, firmware = enabled_link()
    pauses = []
    seconds = run_pick(link, HarvestSettings(), sleep=pauses.append)
    assert [(name, angle) for name, angle, _rate in firmware.moves] == [
        ("SWING", 98),
        ("GRIP", 172),
        ("SWING", 180),
        ("GRIP", 10),
        ("SWING", 0),
    ]
    assert firmware.servo == {"SWING": 0, "GRIP": 10, "BUNCH": 0}
    assert seconds >= 0
    assert all(p > 0 for p in pauses) and sum(pauses) < 1.0  # no long built-in waits


def test_run_pick_uses_the_configured_angles_and_speeds():
    link, firmware = enabled_link()
    hs = HarvestSettings(swing_spear_deg=95, grip_closed_deg=170, swing_ms_per_deg=7)
    run_pick(link, hs, sleep=lambda _s: None)
    assert firmware.moves[0] == ("SWING", 95, 7)
    assert firmware.moves[1][:2] == ("GRIP", 170)


def test_run_pick_stops_at_the_first_refused_move():
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = ArduinoLink(FAST, None, lambda *_: serial_obj)
    link.open("fake")  # not enabled
    with pytest.raises(LinkError, match="ACTUATORS_DISABLED"):
        run_pick(link, HarvestSettings(), sleep=lambda _s: None)
    assert serial_obj.firmware.moves == []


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
