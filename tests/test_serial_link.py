"""ArduinoLink tests with fake serial ports (no hardware, no real port access)."""

import threading

import pytest

from me320_sensing.arduino_sim import SimulatedSerial
from me320_sensing.config import SerialSettings
from me320_sensing.models import ColorClass, Decision
from me320_sensing.serial_link import (
    SIMULATED_PORT,
    ArduinoLink,
    LinkDisconnected,
    LinkError,
    ReplyKind,
    StatusState,
    list_ports,
)

FAST = SerialSettings(ready_timeout_s=0.3, ack_timeout_s=0.2)


def link_with(serial_obj, logs=None) -> ArduinoLink:
    return ArduinoLink(FAST, (logs.append if logs is not None else None), lambda *_: serial_obj)


def test_open_handshake_and_result():
    logs = []
    link = link_with(SimulatedSerial(), logs)
    link.open("fake")
    assert link.connected
    r = link.send_result(82.5, ColorClass.BLACK, Decision.ELIGIBLE, 0.94)
    assert (r.kind, r.seq, r.detail) == (ReplyKind.ACK, 1, "OK")
    assert link.lcd == ("H 82.5 BLACK", "ELIGIBLE c0.94")
    assert link.last_tx == "RESULT,1,82.5,BLACK,ELIGIBLE,0.94"
    assert link.last_rx == "ACK,1,OK"
    assert any("booted" in m for m in logs)


def test_sequence_numbers_increase():
    link = link_with(SimulatedSerial())
    link.open("fake")
    seqs = [link.ping().seq, link.display_test().seq, link.send_status(StatusState.IDLE).seq]
    assert seqs == [1, 2, 3]


def test_unknown_result_is_sent_as_na():
    link = link_with(SimulatedSerial())
    link.open("fake")
    link.send_result(None, ColorClass.UNKNOWN, Decision.UNKNOWN, 0.0)
    assert link.last_tx.startswith("RESULT,1,NA,UNKNOWN,UNKNOWN")
    assert link.lcd == ("H --.- UNKNOWN", "UNKNOWN c0.00")


class LosesFirstAck(SimulatedSerial):
    """The first RESULT's reply is lost on the wire."""

    dropped = False

    def write(self, data):
        n = super().write(data)
        if data.startswith(b"RESULT") and not self.dropped:
            self.dropped = True
            self._rx.clear()
        return n


def test_lost_ack_retransmits_and_gets_dup():
    serial_obj = LosesFirstAck()
    logs = []
    link = link_with(serial_obj, logs)
    link.open("fake")
    r = link.send_result(90.0, ColorClass.BLACK, Decision.ELIGIBLE, 0.9)
    assert (r.kind, r.seq, r.detail) == (ReplyKind.ACK, 1, "DUP")  # applied once only
    assert any("retransmitting" in m for m in logs)


class Silent(SimulatedSerial):
    def __init__(self):
        super().__init__()
        self._rx.clear()

    def write(self, data):
        return len(data)


def test_wrong_sketch_or_port_fails_open_with_hint():
    link = link_with(Silent())
    with pytest.raises(LinkError, match="No READY"):
        link.open("fake")
    assert not link.connected


class NoBootReset(SimulatedSerial):
    """Board did not reboot on open (no boot lines) but answers HELLO."""

    def __init__(self):
        super().__init__()
        self._rx.clear()


def test_open_works_without_boot_reset():
    link = link_with(NoBootReset())
    link.open("fake")
    assert link.ping().kind is ReplyKind.ACK


class NoisyBoot(SimulatedSerial):
    def __init__(self):
        super().__init__()
        self._rx.appendleft("garbage\x00\xff\r\n")
        self._rx.appendleft("\xfe\xfe\r\n")

    def readline(self):
        if self._rx:
            return self._rx.popleft().encode("latin-1")
        return super().readline()


def test_boot_noise_is_ignored():
    logs = []
    link = link_with(NoisyBoot(), logs)
    link.open("fake")
    assert link.ping().kind is ReplyKind.ACK
    assert any("malformed" in m for m in logs)


class WrongVersion(SimulatedSerial):
    def write(self, data):
        if data.startswith(b"HELLO"):
            self._rx.append("READY,2\r\n")
            return len(data)
        return super().write(data)


def test_protocol_version_mismatch():
    with pytest.raises(LinkError, match="protocol"):
        link_with(WrongVersion()).open("fake")


def test_open_failure_mentions_other_apps():
    def busy(*_):
        raise OSError("[Errno 16] Resource busy")

    link = ArduinoLink(FAST, opener=busy)
    with pytest.raises(LinkError, match="another app"):
        link.open("/dev/cu.usbmodem1101")


class Unplugged(SimulatedSerial):
    alive = True

    def write(self, data):
        if not self.alive:
            raise OSError("[Errno 6] Device not configured")
        return super().write(data)


def test_unplug_is_reported_as_disconnect():
    serial_obj = Unplugged()
    link = link_with(serial_obj)
    link.open("fake")
    serial_obj.alive = False
    with pytest.raises(LinkDisconnected):
        link.ping()
    assert not link.connected
    with pytest.raises(LinkError, match="not connected"):
        link.ping()


class Recorder(SimulatedSerial):
    def __init__(self):
        super().__init__()
        self.sent = []

    def write(self, data):
        self.sent.append(data)
        return super().write(data)


def test_harvest_not_sent_unless_enabled_and_refused_by_firmware():
    serial_obj = Recorder()
    link = link_with(serial_obj)
    link.open("fake")
    with pytest.raises(LinkError, match="disabled"):
        link.send_harvest(actuators_enabled=False)
    assert not any(b"HARVEST" in d for d in serial_obj.sent)
    r = link.send_harvest(actuators_enabled=True)
    assert (r.kind, r.detail) == (ReplyKind.ERROR, "ACTUATORS_DISABLED")


def test_concurrent_requests_are_serialised():
    link = link_with(SimulatedSerial())
    link.open("fake")
    replies = []
    threads = [threading.Thread(target=lambda: replies.append(link.ping())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.seq for r in replies) == list(range(1, 9))
    assert all(r.detail == "OK" for r in replies)


def test_reconnect_resets_sequence():
    link = ArduinoLink(FAST, opener=lambda *_: SimulatedSerial())  # fresh port per open
    link.open("fake")
    link.ping()
    link.ping()
    link.open("fake")
    assert link.ping().seq == 1


def test_list_ports_includes_simulated():
    ports = list_ports()
    assert ports[-1].device == SIMULATED_PORT
    assert all(isinstance(p.likely_arduino, bool) for p in ports)


def test_failed_open_leaves_no_port():
    link = link_with(Silent())
    with pytest.raises(LinkError):
        link.open("fake")
    assert link.port is None


# ------------------------------------------------ LEDs and servos (added 2026-11-26)


def actuator_link(logs=None):
    serial_obj = SimulatedSerial(actuators_enabled=True)
    link = link_with(serial_obj, logs)
    link.open("fake")
    return link, serial_obj.firmware


def test_set_leds():
    link, firmware = actuator_link()
    reply = link.set_leds("G", "R")
    assert (reply.kind, reply.detail) == (ReplyKind.ACK, "OK")
    assert link.last_tx == "LEDS,1,G,R"
    assert firmware.leds == ("G", "R")
    with pytest.raises(ValueError):
        link.set_leds("GREEN", "R")


def test_servo_is_refused_until_enabled():
    link, firmware = actuator_link()
    with pytest.raises(LinkError, match="ACTUATORS_DISABLED"):
        link.move_servo("SWING", 98, ms_per_deg=4)
    assert firmware.moves == []


def test_enable_puts_servos_at_rest_then_moves_wait_for_done():
    logs = []
    link, firmware = actuator_link(logs)
    assert link.enable_actuators(True).detail == "OK"
    assert firmware.servo == {"SWING": 0, "GRIP": 10, "BUNCH": 0}
    done = link.move_servo("SWING", 98, ms_per_deg=4)
    assert done.detail == "servo:SWING,98,DONE"
    assert link.last_tx == "SERVO,2,SWING,98,4"
    assert firmware.moves == [("SWING", 98, 4)]
    link.move_servo("GRIP", 172, ms_per_deg=3)
    assert firmware.servo == {"SWING": 98, "GRIP": 172, "BUNCH": 0}
    link.enable_actuators(False)
    assert firmware.servo == {"SWING": None, "GRIP": None, "BUNCH": None}


@pytest.mark.parametrize(
    ("name", "angle", "rate"),
    [("SWING", 181, 4), ("SWING", -1, 4), ("GRIP", 181, 3), ("ARM", 90, 3), ("SWING", 90, 100)],
)
def test_bad_servo_requests_are_rejected_before_sending(name, angle, rate):
    link, firmware = actuator_link()
    link.enable_actuators(True)
    with pytest.raises(ValueError):
        link.move_servo(name, angle, ms_per_deg=rate)
    assert firmware.moves == []


def test_bunch_servo_rests_at_zero_and_moves():
    link, firmware = actuator_link()
    link.enable_actuators(True)
    assert firmware.servo["BUNCH"] == 0
    done = link.move_servo("BUNCH", 90, ms_per_deg=3)
    assert done.detail == "servo:BUNCH,90,DONE"
    assert firmware.moves == [("BUNCH", 90, 3)]
    link.enable_actuators(False)
    assert firmware.servo["BUNCH"] is None


def test_link_remembers_where_each_servo_was_last_reported():
    link, _firmware = actuator_link()
    assert link.servo_angles == {"SWING": None, "GRIP": None, "BUNCH": None}  # limp
    link.enable_actuators(True)
    assert link.servo_angles == {"SWING": 0, "GRIP": 10, "BUNCH": 0}
    link.move_servo("BUNCH", 37, ms_per_deg=3)
    assert link.servo_angles == {"SWING": 0, "GRIP": 10, "BUNCH": 37}
    link.enable_actuators(False)
    assert link.servo_angles == {"SWING": None, "GRIP": None, "BUNCH": None}


def test_hold_powers_one_servo_at_the_given_angle_without_moving_the_others():
    link, firmware = actuator_link()
    link.hold_servo("BUNCH", 40)
    assert link.last_tx == "HOLD,1,BUNCH,40"
    assert firmware.servo == {"SWING": None, "GRIP": None, "BUNCH": 40}
    assert link.servo_angles == {"SWING": None, "GRIP": None, "BUNCH": 40}
    link.move_servo("BUNCH", 41, ms_per_deg=3)
    with pytest.raises(LinkError, match="ACTUATORS_DISABLED"):
        link.move_servo("SWING", 5, ms_per_deg=4)
    with pytest.raises(LinkError, match="ALREADY_ON"):
        link.hold_servo("BUNCH", 90)
    assert firmware.servo["BUNCH"] == 41
    with pytest.raises(ValueError):
        link.hold_servo("GRIP", 181)


def test_enable_leaves_a_held_servo_where_it_is():
    link, firmware = actuator_link()
    link.hold_servo("BUNCH", 40)
    link.enable_actuators(True)
    assert firmware.servo == {"SWING": 0, "GRIP": 10, "BUNCH": 40}
    assert link.servo_angles == {"SWING": 0, "GRIP": 10, "BUNCH": 40}
    link.enable_actuators(False)
    assert firmware.servo == {"SWING": None, "GRIP": None, "BUNCH": None}


class NeverFinishes(SimulatedSerial):
    """A servo that accepts the move but never reports DONE (stalled or unplugged)."""

    def write(self, data: bytes) -> int:
        n = super().write(data)
        self._rx = type(self._rx)(line for line in self._rx if ",DONE" not in line)
        return n


def test_move_that_never_finishes_times_out():
    link = link_with(NeverFinishes(actuators_enabled=True))
    link.open("fake")
    link.enable_actuators(True)
    with pytest.raises(LinkError, match="did not finish"):
        link.move_servo("SWING", 98, ms_per_deg=1, settle_timeout_s=0.2)


class StopsMidMove(SimulatedSerial):
    """Reports STOPPED instead of DONE, as the firmware does after a STOP."""

    def write(self, data: bytes) -> int:
        n = super().write(data)
        self._rx = type(self._rx)(line.replace("98,DONE", "40,STOPPED") for line in self._rx)
        return n


def test_a_stopped_move_is_reported_as_an_error():
    link = link_with(StopsMidMove(actuators_enabled=True))
    link.open("fake")
    link.enable_actuators(True)
    with pytest.raises(LinkError, match="stopped at 40"):
        link.move_servo("SWING", 98, ms_per_deg=4)


def test_stop_is_sent_even_while_a_move_holds_the_link():
    link, _firmware = actuator_link()
    link.enable_actuators(True)
    with link._lock:  # a move in progress on another thread
        link.stop()
    assert link.last_tx.startswith("STOP,")
    assert link.stop().detail == "OK"  # and normally, with its acknowledgement


def test_simulated_port_has_servos_available():
    link = ArduinoLink(FAST)
    link.open(SIMULATED_PORT)
    link.enable_actuators(True)
    assert link.move_servo("GRIP", 172, ms_per_deg=3).detail.endswith("DONE")


def test_no_request_can_slip_in_before_the_handshake_finishes(monkeypatch):
    """Found 2026-11-26: ENABLE sent in the pause between the Uno's boot READY and
    HELLO was accepted, then silently undone by HELLO, so the first pick was refused."""
    import time

    link = link_with(SimulatedSerial(actuators_enabled=True))
    lock_free_during_pause = []

    def spy_sleep(_seconds):
        free = link._lock.acquire(blocking=False)
        if free:
            link._lock.release()
        lock_free_during_pause.append(free)

    monkeypatch.setattr(time, "sleep", spy_sleep)
    link.open("fake")
    assert lock_free_during_pause and not any(lock_free_during_pause)
