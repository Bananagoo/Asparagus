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
