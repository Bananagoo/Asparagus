import math

import pytest

from me320_sensing.models import ColorClass, Decision
from me320_sensing.serial_link import (
    MAX_LINE_CHARS,
    MAX_SEQ,
    Command,
    ProtocolError,
    ReplyKind,
    StatusState,
    next_seq,
    pack_display_test,
    pack_harvest,
    pack_hello,
    pack_ping,
    pack_result,
    pack_status,
    parse_command,
    parse_reply,
)

# ------------------------------------------------------------- packing


def test_pack_result_example():
    line = pack_result(17, 82.5, ColorClass.BLACK, Decision.ELIGIBLE, 0.94)
    assert line == b"RESULT,17,82.5,BLACK,ELIGIBLE,0.94\n"


def test_pack_result_unknown_height_is_na():
    assert pack_result(3, None, ColorClass.UNKNOWN, Decision.UNKNOWN, 0.0) == (
        b"RESULT,3,NA,UNKNOWN,UNKNOWN,0.00\n"
    )
    assert b",NA," in pack_result(3, math.nan, ColorClass.UNKNOWN, Decision.UNKNOWN, 0.0)


def test_pack_result_boundary_value_keeps_one_decimal():
    assert b",80.0," in pack_result(1, 80.0, ColorClass.BLACK, Decision.REJECT, 0.5)


def test_pack_result_clamps_confidence():
    assert pack_result(1, 70.0, ColorClass.BLACK, Decision.REJECT, 1.7).endswith(b",1.00\n")
    assert pack_result(1, 70.0, ColorClass.BLACK, Decision.REJECT, math.nan).endswith(b",0.00\n")


@pytest.mark.parametrize("height", [-1.0, 1000.0])
def test_pack_result_rejects_out_of_range_height(height):
    with pytest.raises(ValueError):
        pack_result(1, height, ColorClass.BLACK, Decision.REJECT, 0.5)


@pytest.mark.parametrize("height", [math.inf, -math.inf])
def test_pack_result_non_finite_height_is_na(height):
    assert b",NA," in pack_result(1, height, ColorClass.BLACK, Decision.REJECT, 0.5)


@pytest.mark.parametrize("seq", [0, -1, MAX_SEQ + 1, 1.5, True])
def test_bad_sequence_numbers_rejected(seq):
    with pytest.raises(ValueError):
        pack_ping(seq)


def test_longest_result_fits_uno_buffer():
    line = pack_result(MAX_SEQ, 999.9, ColorClass.NON_BLACK, Decision.ELIGIBLE, 1.0)
    assert len(line) - 1 <= MAX_LINE_CHARS


def test_other_packets():
    assert pack_hello() == b"HELLO,1\n"
    assert pack_ping(5) == b"PING,5\n"
    assert pack_display_test(6) == b"DISPLAY_TEST,6\n"
    assert pack_status(7, StatusState.UNCALIBRATED) == b"STATUS,7,UNCALIBRATED\n"
    assert pack_harvest(8) == b"HARVEST,8\n"


def test_next_seq_wraps_and_skips_zero():
    assert next_seq(1) == 2
    assert next_seq(MAX_SEQ) == 1


# ------------------------------------------------------- reply parsing


@pytest.mark.parametrize(
    ("line", "kind", "seq", "detail"),
    [
        (b"READY,1\n", ReplyKind.READY, 0, "1"),
        (b"ACK,17,OK\r\n", ReplyKind.ACK, 17, "OK"),
        (b"ACK,17,DUP\n", ReplyKind.ACK, 17, "DUP"),
        (b"ERROR,17,BAD_PACKET\n", ReplyKind.ERROR, 17, "BAD_PACKET"),
        (b"ERROR,0,TOO_LONG\n", ReplyKind.ERROR, 0, "TOO_LONG"),
        (b"ERROR,9,ACTUATORS_DISABLED\n", ReplyKind.ERROR, 9, "ACTUATORS_DISABLED"),
        (b"INFO,lcd=none, serial-only\n", ReplyKind.INFO, 0, "lcd=none, serial-only"),
    ],
)
def test_parse_valid_replies(line, kind, seq, detail):
    r = parse_reply(line)
    assert (r.kind, r.seq, r.detail) == (kind, seq, detail)


@pytest.mark.parametrize(
    "line",
    [
        b"",
        b"\n",
        b"\r\n",
        b"ACK\n",
        b"ACK,17\n",
        b"ACK,17,OK,extra\n",
        b"ACK,,OK\n",
        b"ACK,-3,OK\n",
        b"ACK,0,OK\n",  # 0 reserved for ERROR only
        b"ACK,1234567,OK\n",
        b"ACK,17,MAYBE\n",
        b"ack,17,OK\n",  # case-sensitive
        b"ERROR,17,SOMETHING\n",
        b"READY,one\n",
        b"HARVEST_DONE,17\n",
        b"ACK,1\x007,OK\n",  # embedded NUL
        b"ACK,17,OK\xff\n",  # non-ASCII
        b"A" * (MAX_LINE_CHARS + 1) + b"\n",
        b"ACK,17,OK" + b"\x01" + b"\n",
    ],
)
def test_parse_malformed_replies_raise(line):
    with pytest.raises(ProtocolError):
        parse_reply(line)


# ----------------------------------------------------- command parsing


def test_result_round_trip():
    line = pack_result(42, 77.5, ColorClass.NON_BLACK, Decision.REJECT, 0.81)
    cmd = parse_command(line)
    assert cmd.command is Command.RESULT
    assert cmd.seq == 42
    assert cmd.fields == ("77.5", "NON_BLACK", "REJECT", "0.81")


@pytest.mark.parametrize(
    "line",
    [
        b"RESULT,1,82.5,BLACK,ELIGIBLE\n",  # missing field
        b"RESULT,1,82.5,BLACK,ELIGIBLE,0.9,x\n",  # extra field
        b"RESULT,1,abc,BLACK,ELIGIBLE,0.9\n",
        b"RESULT,1,nan,BLACK,ELIGIBLE,0.9\n",
        b"RESULT,1,-5,BLACK,ELIGIBLE,0.9\n",
        b"RESULT,1,82.5,GREEN,ELIGIBLE,0.9\n",
        b"RESULT,1,82.5,BLACK,HARVEST,0.9\n",
        b"RESULT,1,82.5,BLACK,ELIGIBLE,1.5\n",
        b"RESULT,0,82.5,BLACK,ELIGIBLE,0.9\n",
        b"STATUS,1,HAPPY\n",
        b"FIRE,1\n",
        b"PING\n",
        b"HELLO,x\n",
    ],
)
def test_parse_malformed_commands_raise(line):
    with pytest.raises(ProtocolError):
        parse_command(line)


# ------------------------------------------------ LEDs and servos (added 2026-11-26)


def test_actuator_packets():
    from me320_sensing import serial_link as sl

    assert sl.pack_leds(1, "G", "R") == b"LEDS,1,G,R\n"
    assert sl.pack_leds(2, "OFF", "B") == b"LEDS,2,OFF,B\n"
    assert sl.pack_enable(3, True) == b"ENABLE,3,1\n"
    assert sl.pack_enable(4, False) == b"ENABLE,4,0\n"
    assert sl.pack_servo(5, "SWING", 98, 4) == b"SERVO,5,SWING,98,4\n"
    assert sl.pack_servo(6, "GRIP", 172, 0) == b"SERVO,6,GRIP,172,0\n"
    assert sl.pack_stop(7) == b"STOP,7\n"


@pytest.mark.parametrize(
    "call",
    [
        lambda sl: sl.pack_leds(1, "X", "R"),
        lambda sl: sl.pack_leds(1, "g", "R"),
        lambda sl: sl.pack_servo(1, "SWING", 181, 4),
        lambda sl: sl.pack_servo(1, "SWING", 90.5, 4),
        lambda sl: sl.pack_servo(1, "GRIP", -1, 3),
        lambda sl: sl.pack_servo(1, "ELBOW", 90, 3),
        lambda sl: sl.pack_servo(1, "SWING", 90, 100),
        lambda sl: sl.pack_servo(1, "SWING", 90, -1),
    ],
)
def test_bad_actuator_packets_are_rejected(call):
    from me320_sensing import serial_link as sl

    with pytest.raises(ValueError):
        call(sl)


def test_bunch_servo_packets():
    from me320_sensing import serial_link as sl

    assert sl.pack_servo(1, "BUNCH", 90, 3) == b"SERVO,1,BUNCH,90,3\n"
    assert sl.pack_servo(2, "BUNCH", 0, 0) == b"SERVO,2,BUNCH,0,0\n"
    assert sl.parse_command(b"SERVO,3,BUNCH,0,3\n").fields == ("BUNCH", "0", "3")
    with pytest.raises(ValueError):
        sl.pack_servo(4, "BUNCH", 181, 3)


def test_actuator_commands_parse():
    from me320_sensing import serial_link as sl

    parsed = sl.parse_command(b"SERVO,5,SWING,98,4\n")
    assert (parsed.command, parsed.seq, parsed.fields) == (
        sl.Command.SERVO,
        5,
        ("SWING", "98", "4"),
    )
    assert sl.parse_command(b"LEDS,1,G,R\n").fields == ("G", "R")
    for bad in (b"SERVO,5,SWING,98\n", b"LEDS,1,G\n", b"ENABLE,1,2\n", b"SERVO,1,GRIP,181,3\n"):
        with pytest.raises(sl.ProtocolError):
            sl.parse_command(bad)


def test_hold_packet():
    from me320_sensing import serial_link as sl

    assert sl.pack_hold(5, "BUNCH", 40) == b"HOLD,5,BUNCH,40\n"
    assert sl.parse_command("HOLD,5,BUNCH,40").fields == ("BUNCH", "40")
    with pytest.raises(ValueError):
        sl.pack_hold(6, "GRIP", 181)
    assert sl.pack_hold(6, "GRIP", 0) == b"HOLD,6,GRIP,0\n"
    with pytest.raises(sl.ProtocolError):
        sl.parse_command("HOLD,5,BUNCH,181")
